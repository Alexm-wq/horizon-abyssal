#![cfg(feature = "state-digest")]
//! Per-level-tick state digest to `HORIZON_STATE_DIGEST` (`_DETAIL=1` adds per-entity lines), and the
//! shared state dump to `HORIZON_STATE_DUMP`: JSONL in the format vanilla's StateDumpAgent writes
//! (docs/shared-state-dump.md), so the two engines' ticks can be diffed field by field.
use super::{
    Dim, FallingBlock, Game, boats,
    entity::{Entity as _, EntityHandle, entity_lists_of, with_entity},
    fireworks, general, minecarts, tnt, trident,
};
use horizon_client::join_seq::JoinSeq;
use horizon_core::{geometry::Vec3, random::LegacyRandom};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

struct Sink {
    out: std::io::BufWriter<std::fs::File>,
    detail: bool,
    nanos: u128,
    lines: u64,
}

fn sink() -> Option<&'static Mutex<Sink>> {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("HORIZON_STATE_DIGEST")?;
        let file = std::fs::File::create(&path).ok()?;
        Some(Mutex::new(Sink {
            out: std::io::BufWriter::new(file),
            detail: std::env::var("HORIZON_STATE_DIGEST_DETAIL").is_ok_and(|v| v == "1"),
            nanos: 0,
            lines: 0,
        }))
    })
    .as_ref()
}

fn dump_sink() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    static SINK: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("HORIZON_STATE_DUMP")?;
        match std::fs::File::create(&path) {
            Ok(file) => Some(Mutex::new(std::io::BufWriter::new(file))),
            Err(err) => {
                eprintln!(
                    "HORIZON_STATE_DUMP: cannot open {}: {err}",
                    std::path::Path::new(&path).display()
                );
                None
            }
        }
    })
    .as_ref()
}

/// Set once a dump write or flush has failed, so the loss is reported once, not per tick.
static DUMP_FAILED: AtomicBool = AtomicBool::new(false);

/// `JoinSeq::upcoming()` at `digest-sync`: join numbers are hashed relative to it, as the counter is process-wide.
static JOIN_BASE: AtomicU64 = AtomicU64::new(0);

fn relative(seq: u64) -> u64 {
    seq.wrapping_sub(JOIN_BASE.load(Ordering::Relaxed))
}

/// Set by `digest-sync` on the integrated server. The join counter is one per process, and the window's own
/// client world joins entities into it between the server thread's joins, so its numbers are not
/// reproducible there. The digest then hashes the entity's place in the join-order walk instead, which keeps the order.
static RANKED_JOINS: AtomicBool = AtomicBool::new(false);

/// What the digest records of a join number: the number relative to the sync, or the entity's rank in the walk.
fn join_key(seq: u64, rank: u64) -> u64 {
    if RANKED_JOINS.load(Ordering::Relaxed) {
        rank
    } else {
        relative(seq)
    }
}

fn hasher() -> DefaultHasher {
    DefaultHasher::new()
}

fn vec3(h: &mut impl Hasher, v: Vec3) {
    v.x.to_bits().hash(h);
    v.y.to_bits().hash(h);
    v.z.to_bits().hash(h);
}

fn random_words(r: &LegacyRandom) -> (u64, Option<u64>) {
    (r.state(), r.cached_gaussian().map(f64::to_bits))
}

/// Health, own random and kind fields the `Entity` trait does not expose.
trait DigestParts {
    fn health_bits(&self) -> Option<u64> {
        None
    }
    fn own_random(&self) -> Option<&LegacyRandom> {
        None
    }
    fn extra(&self) -> i64 {
        0
    }
}

impl DigestParts for horizon_client::mobs::Mob {
    fn health_bits(&self) -> Option<u64> {
        Some(u64::from(self.health.to_bits()))
    }
    fn own_random(&self) -> Option<&LegacyRandom> {
        Some(&self.random)
    }
}
impl DigestParts for horizon_client::entities::ItemEntity {
    fn health_bits(&self) -> Option<u64> {
        Some(self.health as u64)
    }
    fn own_random(&self) -> Option<&LegacyRandom> {
        Some(&self.random)
    }
    fn extra(&self) -> i64 {
        (i64::from(self.stack.count) << 32) | i64::from(self.age as u32)
    }
}
impl DigestParts for boats::Boat {
    fn own_random(&self) -> Option<&LegacyRandom> {
        Some(&self.random)
    }
}
impl DigestParts for minecarts::Minecart {
    fn health_bits(&self) -> Option<u64> {
        Some(u64::from(self.damage.to_bits()))
    }
    fn own_random(&self) -> Option<&LegacyRandom> {
        Some(&self.random)
    }
}
impl DigestParts for horizon_client::entities::ArmorStand {
    fn health_bits(&self) -> Option<u64> {
        Some(u64::from(self.health.to_bits()))
    }
}
impl DigestParts for tnt::PrimedTnt {
    fn extra(&self) -> i64 {
        i64::from(self.fuse)
    }
}
impl DigestParts for FallingBlock {}
impl DigestParts for horizon_client::entities::ExperienceOrb {
    fn health_bits(&self) -> Option<u64> {
        Some(self.health as u64)
    }
    fn extra(&self) -> i64 {
        i64::from(self.value)
    }
}
impl DigestParts for horizon_client::projectiles::Projectile {
    fn own_random(&self) -> Option<&LegacyRandom> {
        self.arrow.as_ref().map(|_| &*self.random.0)
    }
}
impl DigestParts for fireworks::Rocket {}
impl DigestParts for general::GeneralRow {}
impl DigestParts for trident::ThrownTrident {
    fn own_random(&self) -> Option<&LegacyRandom> {
        Some(&self.random)
    }
}

impl Game<'_> {
    /// The end of one level's tick: append its digest line.
    pub(super) fn state_digest_tick(&mut self, dim: Dim, running: Option<bool>) {
        // The digest and the dump are independent sinks: either env var alone turns its half on.
        let dumping = dump_sink().is_some();
        let mut sink = sink().map(|sink| sink.lock().unwrap());
        if sink.is_none() && !dumping {
            return;
        }
        let start = Instant::now();
        let detail = sink.as_ref().is_some_and(|sink| sink.detail);
        let mut details = String::new();
        let mut dump_entities: Vec<serde_json::Value> = Vec::new();
        let (mut entities, mut randoms) = (hasher(), hasher());
        let (mut count, mut with_random) = (0u64, 0u64);
        let mut visit = |handle: EntityHandle, seq: JoinSeq| {
            with_entity!(self, handle, e => {
                let mut one = hasher();
                std::mem::discriminant(&handle).hash(&mut one);
                e.native_type().hash(&mut one);
                e.id().hash(&mut one);
                join_key(seq.get(), count).hash(&mut one);
                vec3(&mut one, e.position());
                vec3(&mut one, e.velocity());
                let [yaw, pitch] = e.rotation();
                yaw.to_bits().hash(&mut one);
                pitch.to_bits().hash(&mut one);
                e.health_bits().hash(&mut one);
                e.is_removed().hash(&mut one);
                e.extra().hash(&mut one);
                let one = one.finish();
                one.hash(&mut entities);
                count += 1;
                let random = e.own_random().map(random_words);
                if dumping {
                    let (p, v) = (e.position(), e.velocity());
                    let health = if e.is_living() {
                        e.health_bits().map(|bits| num(f64::from(f32::from_bits(bits as u32))))
                    } else {
                        None
                    };
                    dump_entities.push(serde_json::json!({
                        "health": health.unwrap_or(serde_json::Value::Null),
                        "id": e.id(),
                        "motion": [num(v.x), num(v.y), num(v.z)],
                        "pos": [num(p.x), num(p.y), num(p.z)],
                        "random": e.own_random().map_or(serde_json::Value::Null, random_json),
                        "rotation": [num(f64::from(e.rotation()[0])), num(f64::from(e.rotation()[1]))],
                        "type": e.native_type().into_owned(),
                        "uuid": self.persist.uuid_of(e.id()).map(uuid_string),
                    }));
                }
                if let Some(words) = random {
                    e.id().hash(&mut randoms);
                    words.hash(&mut randoms);
                    with_random += 1;
                }
                if detail {
                    let (p, v) = (e.position(), e.velocity());
                    details.push_str(&format!(
                        "  e {} {} id={} join={} pos={:?} vel={:?} rot={:?} health={:?} removed={} extra={} random={:?}\n",
                        count - 1,
                        e.native_type(),
                        e.id(),
                        join_key(seq.get(), count - 1),
                        [p.x, p.y, p.z],
                        [v.x, v.y, v.z],
                        e.rotation(),
                        e.health_bits(),
                        e.is_removed(),
                        e.extra(),
                        random,
                    ));
                }
            })
        };
        let walk = entity_lists_of!(self).walk_in_join_order(&mut visit);
        let walk_error = walk.err().map(|e| format!("{e:?}"));
        if walk_error.is_some() {
            // The join-order walk refused the lists; hash them list by list instead.
            for handle in self.entity_handles() {
                visit(handle, JoinSeq::UNJOINED);
            }
        }

        let mut block_entities = hasher();
        let tickers = self.world.block_entities.ticker_slots();
        let mut be_count = 0u64;
        for &(pos, slot) in tickers.iter() {
            let Some(e) = self.world.block_entities.get(&pos) else {
                continue;
            };
            let name = self.data_block_name([pos.0, pos.1, pos.2]);
            let tag = horizon_client::save::block_entity_encode::encode(pos, e, &name);
            let mut one = hasher();
            pos.hash(&mut one);
            slot.hash(&mut one);
            name.hash(&mut one);
            tag.hash(&mut one);
            let one = one.finish();
            one.hash(&mut block_entities);
            be_count += 1;
            if detail {
                details.push_str(&format!("  be {pos:?} slot={slot} {name} {one:016x}\n"));
            }
        }

        let level_random = random_words(&self.world.random);
        let next_join = join_key(JoinSeq::upcoming().get(), count);
        let mut ticks = hasher();
        let block_ticks = sorted_ticks(&self.block_ticks.blocks);
        let fluid_ticks = sorted_ticks(&self.block_ticks.fluids);
        block_ticks.hash(&mut ticks);
        fluid_ticks.hash(&mut ticks);

        let line = format!(
            "tick={} dim={} run={} entities={count}:{:016x} randoms={with_random}:{:016x} \
             block_entities={be_count}:{:016x} level_random={:012x}/{:?}/{} counters={}/{} \
             scheduled={}/{}:{:016x}{}\n",
            self.world.game_time,
            dim.id(),
            match running {
                Some(true) => "1",
                Some(false) => "0",
                None => "-",
            },
            entities.finish(),
            randoms.finish(),
            block_entities.finish(),
            level_random.0,
            level_random.1,
            self.block_ticks.random_tick_value,
            self.next_entity,
            next_join,
            block_ticks.len(),
            fluid_ticks.len(),
            ticks.finish(),
            walk_error.map_or(String::new(), |e| format!(" walk_error={e}")),
        );
        if let Some(sink) = &mut sink {
            sink.nanos += start.elapsed().as_nanos();
            sink.lines += 1;
            let (nanos, lines) = (sink.nanos, sink.lines);
            let _ = sink.out.write_all(line.as_bytes());
            let _ = sink.out.write_all(details.as_bytes());
            let _ = writeln!(sink.out, "  cost_total_ns={nanos} lines={lines}");
            let _ = sink.out.flush();
        }
        drop(sink);

        if dumping {
            let bes: Vec<_> = self.world.block_entities.entries().collect();
            let modelled: std::collections::HashSet<(i32, i32, i32)> =
                bes.iter().map(|(pos, _)| **pos).collect();
            let table = &self.res.behaviours().table;
            let block_ticks = dump_ticks(&block_ticks, |kind| {
                if (kind as usize) < table.block_count() && kind <= u32::from(u16::MAX) {
                    table
                        .info(horizon_world::level::states::BlockId(kind as u16))
                        .name
                        .to_string()
                } else {
                    format!("block#{kind}")
                }
            });
            let fluid_ticks = dump_ticks(&fluid_ticks, |kind| {
                horizon_world::fluid::FluidKind::from_tick_id(kind)
                    .map(|fluid| fluid.name().to_string())
                    .unwrap_or_else(|| format!("fluid#{kind}"))
            });
            let mut be_rows: Vec<((i32, i32, i32), serde_json::Value)> = bes
                .iter()
                .map(|(pos, e)| {
                    let name = self.data_block_name([pos.0, pos.1, pos.2]);
                    let mut tag =
                        horizon_client::save::block_entity_encode::encode(**pos, e, &name);
                    // Transient machine state a save overlays on the encode (world/persist.rs):
                    // the hopper's transfer cooldown and the comparator's output signal.
                    if let horizon_core::nbt::Tag::Compound(c) = &mut tag {
                        if name == "minecraft:hopper"
                            && let Some(state) = self.hoppers.get(pos)
                        {
                            c.insert(
                                "TransferCooldown".into(),
                                horizon_core::nbt::Tag::Int(state.cooldown),
                            );
                        }
                        if name == "minecraft:comparator"
                            && let Some(output) = self.block_ticks.comparator_outputs.get(
                                &horizon_core::position::BlockPos {
                                    x: pos.0,
                                    y: pos.1,
                                    z: pos.2,
                                },
                            )
                        {
                            c.insert("OutputSignal".into(), horizon_core::nbt::Tag::Int(*output));
                        }
                    }
                    let (id, data) = be_bookkeeping(&tag);
                    (
                        **pos,
                        serde_json::json!({"data": data, "pos": [pos.0, pos.1, pos.2], "type": id}),
                    )
                })
                .collect();
            // A loaded comparator may have no modelled block entity: its saved compound stays in
            // the chunk's extras and only its signal is loaded (into `comparator_outputs`), which
            // save prep (`attach_save_data`) merges back. Mirror that here or the dump omits it.
            for (pos, output) in &self.block_ticks.comparator_outputs {
                let at = (pos.x, pos.y, pos.z);
                if modelled.contains(&at)
                    || self.data_block_name([pos.x, pos.y, pos.z]) != "minecraft:comparator"
                {
                    continue;
                }
                let mut tag = self
                    .world
                    .chunks
                    .get_chunk(pos.x >> 4, pos.z >> 4)
                    .and_then(|chunk| chunk.saved.as_deref())
                    .and_then(|saved| {
                        saved.block_entities.iter().find(|tag| {
                            let tagged = [tag.get("x"), tag.get("y"), tag.get("z")]
                                .map(|v| horizon_client::save::number(v).unwrap_or(0) as i32);
                            tagged == [pos.x, pos.y, pos.z]
                                && be_bookkeeping(tag).0 == "minecraft:comparator"
                        })
                    })
                    .cloned()
                    .unwrap_or_else(|| {
                        horizon_core::nbt::Tag::compound([
                            (
                                "id",
                                horizon_core::nbt::Tag::String("minecraft:comparator".into()),
                            ),
                            ("x", horizon_core::nbt::Tag::Int(pos.x)),
                            ("y", horizon_core::nbt::Tag::Int(pos.y)),
                            ("z", horizon_core::nbt::Tag::Int(pos.z)),
                        ])
                    });
                if let horizon_core::nbt::Tag::Compound(c) = &mut tag {
                    c.insert("OutputSignal".into(), horizon_core::nbt::Tag::Int(*output));
                }
                let (id, data) = be_bookkeeping(&tag);
                be_rows.push((
                    at,
                    serde_json::json!({"data": data, "pos": [pos.x, pos.y, pos.z], "type": id}),
                ));
            }
            be_rows.sort_by_key(|(pos, _)| *pos);
            let line = serde_json::json!({
                "block_entities": be_rows.into_iter().map(|(_, row)| row).collect::<Vec<_>>(),
                // `next_entity` holds the last assigned id (allocation increments then assigns);
                // the dump's counter is the next value, as vanilla's `ENTITY_COUNTER + 1` is.
                "counters": {"next_entity": self.next_entity.wrapping_add(1)},
                "dimension": dim.id(),
                "entities": dump_entities,
                "level_random": random_json(&self.world.random),
                "rand_value": self.block_ticks.random_tick_value,
                "scheduled_ticks": {"block": block_ticks, "fluid": fluid_ticks},
                "tick": self.world.game_time,
                "version": 1,
            });
            if let Some(sink) = dump_sink() {
                let mut sink = sink.lock().unwrap();
                let result = sink
                    .write_all(format!("{line}\n").as_bytes())
                    .and_then(|()| sink.flush());
                if let Err(err) = result
                    && !DUMP_FAILED.swap(true, Ordering::Relaxed)
                {
                    eprintln!("HORIZON_STATE_DUMP: writing the dump failed: {err}");
                }
            }
        }
    }

    /// The integrated server's `digest-sync` calls this: see `RANKED_JOINS`.
    pub(super) fn state_digest_rank_joins(&self) {
        RANKED_JOINS.store(true, Ordering::Relaxed);
    }

    /// `digest-sync U E S`: the command harness's `sync_randoms`, from a dedicated server's console or the integrated server's owner console (`horizon-ctl command`).
    pub(super) fn state_digest_sync(&mut self, args: &[&str]) -> Result<(), String> {
        let [u, e, s] = args else {
            return Err("digest-sync UNIQUIFIER ENTITY_ID LEVEL_SEED".into());
        };
        let num = |v: &str| v.parse::<i64>().map_err(|err| format!("{v}: {err}"));
        let (u, e, s) = (num(u)?, num(e)?, num(s)?);
        horizon_client::random_source::set_thread_uniquifier(u)?;
        self.next_entity = u32::try_from(e).map_err(|err| err.to_string())?;
        horizon_core::random::RandomSource::set_seed(&mut self.world.random, s);
        JOIN_BASE.store(JoinSeq::upcoming().get(), Ordering::Relaxed);
        Ok(())
    }
}

fn num(value: f64) -> serde_json::Value {
    serde_json::Number::from_f64(value).map_or(serde_json::Value::Null, serde_json::Value::Number)
}

/// A legacy random's state, as vanilla's LegacyRandomSource exposes it: the scrambled seed and the pending gaussian's bits.
fn random_json(random: &LegacyRandom) -> serde_json::Value {
    serde_json::json!({
        "cached_gaussian_bits": random.cached_gaussian().map(f64::to_bits),
        "state": random.state(),
    })
}

/// A saved UUID's four ints (`UUIDUtil.uuidFromIntArray`) as a UUID string.
fn uuid_string(words: [i32; 4]) -> String {
    let uuid = words
        .iter()
        .fold(0u128, |uuid, w| (uuid << 32) | u128::from(*w as u32));
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        (uuid >> 96) as u32,
        (uuid >> 80) as u16,
        (uuid >> 64) as u16,
        (uuid >> 48) as u16,
        uuid & 0xffff_ffff_ffff
    )
}

/// A block entity's saved payload without the `id`/`x`/`y`/`z` bookkeeping (vanilla's `saveWithoutMetadata`):
/// the type, and the payload as shared-dump JSON. `keepPacked` is Horizon's chunk-save bookkeeping, not state.
fn be_bookkeeping(tag: &horizon_core::nbt::Tag) -> (String, serde_json::Value) {
    use horizon_core::nbt::Tag;
    let id = match tag.get("id") {
        Some(Tag::String(id)) => id.to_string_lossy(),
        _ => String::new(),
    };
    let data = match tag {
        Tag::Compound(map) => {
            let kept: horizon_core::nbt::Compound = map
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.to_string_lossy().as_str(),
                        "id" | "x" | "y" | "z" | "keepPacked"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            tag_json(&Tag::Compound(kept))
        }
        other => tag_json(other),
    };
    (id, data)
}

/// A saved tag as shared-dump JSON (docs/shared-state-dump.md): the numeric type survives as a `$`-key.
fn tag_json(tag: &horizon_core::nbt::Tag) -> serde_json::Value {
    use horizon_core::nbt::Tag;
    match tag {
        Tag::End => serde_json::json!({"$end": null}),
        Tag::Byte(value) => serde_json::json!({"$b": value}),
        Tag::Short(value) => serde_json::json!({"$s": value}),
        Tag::Int(value) => serde_json::json!({"$i": value}),
        Tag::Long(value) => serde_json::json!({"$l": value}),
        Tag::Float(bits) => serde_json::json!({"$f": num(f64::from(f32::from_bits(*bits)))}),
        Tag::Double(bits) => serde_json::json!({"$d": num(f64::from_bits(*bits))}),
        Tag::String(value) => serde_json::json!({"$str": value.to_string_lossy()}),
        Tag::List(values) => {
            serde_json::json!({"$list": values.iter().map(tag_json).collect::<Vec<_>>()})
        }
        Tag::Compound(map) => serde_json::json!({
            "$c": map.iter().map(|(key, value)| (key.to_string_lossy(), tag_json(value))).collect::<serde_json::Map<String, serde_json::Value>>()
        }),
        // The bytes are signed on the wire (vanilla's byte[]); the tag holds their bits.
        Tag::ByteArray(values) => {
            serde_json::json!({"$ba": values.iter().map(|v| *v as i8).collect::<Vec<_>>()})
        }
        Tag::IntArray(values) => serde_json::json!({"$ia": values}),
        Tag::LongArray(values) => serde_json::json!({"$la": values}),
    }
}

/// Queued ticks as dump JSON, sorted by `(trigger_tick, type, pos, priority, sub_tick_order)`: the order the
/// vanilla agent writes, so the lists compare element by element.
fn dump_ticks(
    rows: &[(i64, u32, [i32; 3], i8, i64)],
    name: impl Fn(u32) -> String,
) -> Vec<serde_json::Value> {
    let mut named: Vec<(i64, String, [i32; 3], i8, i64)> = rows
        .iter()
        .map(|&(trigger, kind, pos, priority, sub)| (trigger, name(kind), pos, priority, sub))
        .collect();
    named.sort();
    named
        .iter()
        .map(|(trigger, kind, pos, priority, sub)| {
            serde_json::json!({
                "pos": pos,
                "priority": priority,
                "sub_tick_order": sub,
                "trigger_tick": trigger,
                "type": kind,
            })
        })
        .collect()
}

/// Every queued tick of `ticks`, in a fixed order.
fn sorted_ticks(ticks: &horizon_core::ticks::LevelTicks) -> Vec<(i64, u32, [i32; 3], i8, i64)> {
    let mut all: Vec<_> = ticks
        .all_queued()
        .map(|t| {
            (
                t.trigger_tick,
                t.kind.0,
                [t.pos.x, t.pos.y, t.pos.z],
                t.priority as i8,
                t.sub_tick_order,
            )
        })
        .collect();
    all.sort_unstable();
    all
}

#[cfg(test)]
mod tests {
    use super::{be_bookkeeping, tag_json};
    use horizon_core::nbt::{Compound, Tag};

    #[test]
    fn tag_json_keeps_each_numeric_type() {
        let tag = Tag::Compound(Compound::from_iter([
            ("b".into(), Tag::Byte(-2)),
            ("s".into(), Tag::Short(300)),
            ("i".into(), Tag::Int(-70000)),
            ("l".into(), Tag::Long(5_000_000_000)),
            ("f".into(), Tag::Float(1.5f32.to_bits())),
            ("d".into(), Tag::Double(2.5f64.to_bits())),
            ("nan".into(), Tag::Double(f64::NAN.to_bits())),
            ("text".into(), Tag::String("stone".into())),
            ("list".into(), Tag::List(vec![Tag::Int(1), Tag::Int(2)])),
            ("bytes".into(), Tag::ByteArray(vec![1, 0xff])),
            ("ints".into(), Tag::IntArray(vec![3])),
            ("longs".into(), Tag::LongArray(vec![4])),
        ]));
        assert_eq!(
            serde_json::to_string(&tag_json(&tag)).unwrap(),
            "{\"$c\":{\"b\":{\"$b\":-2},\"bytes\":{\"$ba\":[1,-1]},\"d\":{\"$d\":2.5},\"f\":{\"$f\":1.5},\
             \"i\":{\"$i\":-70000},\"ints\":{\"$ia\":[3]},\"l\":{\"$l\":5000000000},\"list\":{\"$list\":[{\"$i\":1},{\"$i\":2}]},\
             \"longs\":{\"$la\":[4]},\"nan\":{\"$d\":null},\"s\":{\"$s\":300},\"text\":{\"$str\":\"stone\"}}}"
        );
    }

    #[test]
    fn block_entity_bookkeeping_is_stripped() {
        let tag = Tag::compound([
            ("id", Tag::String("minecraft:chest".into())),
            ("x", Tag::Int(1)),
            ("y", Tag::Int(2)),
            ("z", Tag::Int(3)),
            ("keepPacked", Tag::Byte(0)),
            ("Items", Tag::List(vec![])),
        ]);
        let (id, data) = be_bookkeeping(&tag);
        assert_eq!(id, "minecraft:chest");
        assert_eq!(
            serde_json::to_string(&data).unwrap(),
            "{\"$c\":{\"Items\":{\"$list\":[]}}}"
        );
    }
}
