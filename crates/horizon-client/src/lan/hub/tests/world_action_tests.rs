//! The anticheat's `dig`, `place`, `fast_use` and `inventory` checks on packets as a client sends
//! them: each cheat's packets, and the honest client's twin that stays clean.
use super::pending_move_tests::{InboxItem, standing};
use super::*;
use horizon_anticheat::Check;
use horizon_core::geometry::{Axis, VoxelShape};
use horizon_core::nbt::Tag;
use horizon_world::{
    block_collision::BlockCollisionRegistry,
    collision::CachedCollisionRegistry,
    registry::{BlockRegistry, BlockStateId},
};
use std::sync::Arc;

const STONE: BlockStateId = BlockStateId(1);
const WATER: BlockStateId = BlockStateId(2);
const FEET: [f64; 3] = [0.5, 64.0, 0.5];

fn shape_tag(shape: &VoxelShape) -> Tag {
    let sizes = shape.sizes();
    let mut bits = Vec::new();
    for z in 0..sizes[2] {
        for y in 0..sizes[1] {
            for x in 0..sizes[0] {
                bits.push(u8::from(shape.is_full(x as i32, y as i32, z as i32)));
            }
        }
    }
    let (min, max) = shape.discrete_bounds();
    let mut fields = vec![
        ("occupied", Tag::ByteArray(bits)),
        ("cube", Tag::Byte(i8::from(shape.is_cube()))),
        (
            "cube_axes",
            Tag::Byte(
                shape
                    .cube_coordinate_axes()
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (i, on)| mask | (i8::from(*on) << i)),
            ),
        ),
        ("discrete_min", Tag::IntArray(min.to_vec())),
        ("discrete_max", Tag::IntArray(max.to_vec())),
    ];
    for (axis, name) in [(Axis::X, "x"), (Axis::Y, "y"), (Axis::Z, "z")] {
        fields.push((
            name,
            Tag::LongArray(
                shape
                    .coordinates(axis)
                    .iter()
                    .map(|v| v.to_bits() as i64)
                    .collect(),
            ),
        ));
    }
    Tag::compound(fields)
}

/// Air, stone and water, stone a full cube.
pub(super) fn air_and_stone() -> (BlockRegistry, Tag) {
    let states = vec![
        Tag::compound([("id", Tag::String("minecraft:air".into()))]),
        Tag::compound([("id", Tag::String("minecraft:stone".into()))]),
        Tag::compound([
            ("id", Tag::String("minecraft:water".into())),
            (
                "properties",
                Tag::compound([("level", Tag::String("0".into()))]),
            ),
        ]),
    ];
    let registry = BlockRegistry::from_nbt(&Tag::compound([
        ("DataVersion", Tag::Int(horizon_world::DATA_VERSION)),
        ("states", Tag::List(states.clone())),
        (
            "defaults",
            Tag::compound([
                ("minecraft:air", Tag::Int(0)),
                ("minecraft:stone", Tag::Int(1)),
                ("minecraft:water", Tag::Int(2)),
            ]),
        ),
    ]))
    .unwrap();
    let table = Tag::compound([
        ("DataVersion", Tag::Int(horizon_world::DATA_VERSION)),
        ("states", Tag::List(states)),
        (
            "shapes",
            Tag::List(vec![
                shape_tag(&VoxelShape::empty()),
                shape_tag(&VoxelShape::block()),
            ]),
        ),
        ("cached_shapes", Tag::IntArray(vec![0, 1, 0])),
    ]);
    (registry, table)
}

/// The anticheat's defaults, writing no log and no strikes file.
pub(super) fn quiet() -> horizon_anticheat::Config {
    horizon_anticheat::Config {
        log: String::new(),
        strikes: String::new(),
        ..horizon_anticheat::Config::default()
    }
}

fn tick_end() -> S {
    S::ClientTickEnd(horizon_protocol::packets::Empty)
}

fn dig(action: i32, pos: [i32; 3]) -> S {
    S::PlayerAction(play::PlayerAction {
        action,
        pos,
        direction: 1,
        sequence: 1,
    })
}

fn use_on(pos: [i32; 3], face: i32, cursor: [f32; 3]) -> S {
    S::UseItemOn(play::UseItemOn {
        hand: 0,
        pos,
        face,
        cursor,
        inside: false,
        world_border: false,
        sequence: 1,
    })
}

fn look(yaw: f32, pitch: f32) -> S {
    S::MovePlayerRot(play::MovePlayerRot {
        yaw,
        pitch,
        flags: 1,
    })
}

/// The yaw and pitch from the standing eyes at `FEET` to `to`, as vanilla's look numbers them.
fn looking_at(to: [f64; 3]) -> (f32, f32) {
    let eye = [FEET[0], FEET[1] + 1.62, FEET[2]];
    let d: [f64; 3] = std::array::from_fn(|k| to[k] - eye[k]);
    let yaw = (-d[0]).atan2(d[2]).to_degrees();
    let pitch = (-d[1]).atan2(d[0].hypot(d[2])).to_degrees();
    (yaw as f32, pitch as f32)
}

/// A guest standing at `FEET`, looking along `+z`, with the anticheat on.
fn player() -> Hub {
    let mut hub = standing(false, Vec::new());
    hub.set_anticheat(quiet());
    hub.encoder = stone_table();
    hub.guests.update(0, |g| {
        g.position = FEET;
        g.first_good = FEET;
        g.last_reported = (FEET, [0.0, 0.0]);
    });
    hub
}

/// The hub's state table, knowing stone isn't air and water holds a fluid.
pub(super) fn stone_table() -> ChunkEncoder {
    let states: [(Arc<str>, bool); 3] = [
        ("minecraft:air".into(), false),
        ("minecraft:stone".into(), false),
        ("minecraft:water".into(), true),
    ];
    ChunkEncoder::new(
        states,
        &horizon_protocol::registry::Builtin::default(),
        &[],
        &[],
    )
}

/// Guest 0 of `hub` sends `packets`, in a world with stone at `stone` and at each block it uses or
/// starts to dig, as its client sees them (the chunks around the player held), drained until its
/// inbox is empty. The events the hub handed on.
fn send(hub: &mut Hub, packets: Vec<S>, stone: &[[i32; 3]]) -> Vec<HostEvent> {
    let mut blocks = stone.to_vec();
    blocks.extend(packets.iter().filter_map(|p| match p {
        S::UseItemOn(u) => Some(u.pos),
        S::PlayerAction(a) if a.action == 0 => Some(a.pos),
        _ => None,
    }));
    send_in(hub, packets, &blocks)
}

/// `send`, with stone only at `stone`. Each STOP handed to the game breaks its block, as the game
/// does with one it accepts, before the next drain.
fn send_in(hub: &mut Hub, packets: Vec<S>, stone: &[[i32; 3]]) -> Vec<HostEvent> {
    send_wet(hub, packets, stone, &[])
}

/// `send_in`, with water at `water`.
fn send_wet(
    hub: &mut Hub,
    packets: Vec<S>,
    stone: &[[i32; 3]],
    water: &[[i32; 3]],
) -> Vec<HostEvent> {
    send_world(hub, packets, stone, water, false)
}

/// `send_in` for a player whose START breaks its block at once (haste and Efficiency on stone).
fn send_instamining(hub: &mut Hub, packets: Vec<S>, stone: &[[i32; 3]]) -> Vec<HostEvent> {
    send_world(hub, packets, stone, &[], true)
}

/// Guest 0 of `hub` sends `packets` in a world with stone at `stone` and water at `water`. The
/// game's part runs after each drain, in the order the hub handed the packets on, as the game
/// does: a START on a block is judged by `dig`'s sight on the blocks as the actions before it
/// left them (a refused one isn't among the events returned), and breaks its block when
/// `instant`; a STOP breaks its block; a tick end is the game's.
fn send_world(
    hub: &mut Hub,
    packets: Vec<S>,
    stone: &[[i32; 3]],
    water: &[[i32; 3]],
    instant: bool,
) -> Vec<HostEvent> {
    let (registry, table) = air_and_stone();
    let cached = CachedCollisionRegistry::from_nbt(&table, &registry).unwrap();
    let collision = BlockCollisionRegistry::new(Arc::new(cached)).unwrap();
    let mut world = World::new(BlockStateId(0), 0);
    for x in -2..=1 {
        for z in -2..=1 {
            world
                .chunks
                .insert((x, z), Arc::new(crate::chunk::Chunk::empty(x, z)));
        }
    }
    for &[x, y, z] in stone {
        world.set(x, y, z, STONE).unwrap();
    }
    for &[x, y, z] in water {
        world.set(x, y, z, WATER).unwrap();
    }
    hub.guests.update(0, |g| {
        g.inbox
            .extend(packets.into_iter().map(InboxItem::uncredited))
    });
    let (mut next_entity, border) = (2, crate::worldborder::WorldBorder::default());
    let mut ctx = TickCtx {
        sea_level: 63,
        world: &mut world,
        entities: &[],
        next_entity: &mut next_entity,
        spawn: [0.5, 64.0, 0.5],
        spawn_angle: [0.0; 2],
        spawn_dimension: "minecraft:overworld",
        difficulty: 2,
        difficulty_locked: false,
        clock_rate: 1.0,
        tick_rate: 20.0,
        tick_frozen: false,
        tick_steps: Default::default(),
        collision: Some(&collision),
        border: &border,
        streaming: None,
    };
    let mut events = Vec::new();
    for _ in 0..20 {
        if hub.guests[0].inbox.is_empty() {
            break;
        }
        let heard = hub.drain_packets(&mut ctx);
        let mut broken = Vec::new();
        for event in heard {
            let breaks = match &event {
                HostEvent::Packet(conn, p) => match &**p {
                    S::PlayerAction(a) if a.action == 0 => {
                        let [x, y, z] = a.pos;
                        if ctx.world.block(x, y, z) == BlockStateId(0) {
                            false
                        } else {
                            let (_, refused) =
                                hub.anticheat_dig_sight(*conn, a.pos, ctx.world, Some(&collision));
                            if refused {
                                continue;
                            }
                            instant
                        }
                    }
                    S::PlayerAction(a) => a.action == 3,
                    _ => false,
                },
                HostEvent::TickEnd(conn) => {
                    hub.client_tick_end(*conn);
                    false
                }
                _ => false,
            };
            if let (true, HostEvent::Packet(_, p)) = (breaks, &event)
                && let S::PlayerAction(a) = &**p
            {
                let [x, y, z] = a.pos;
                ctx.world.set(x, y, z, BlockStateId(0)).unwrap();
                broken.push((x, y, z));
            }
            events.push(event);
        }
        hub.anticheat_blocks_changed(&broken);
        hub.ticks += 1;
    }
    events
}

/// The check's level for guest 0, to a tenth: levels decay while the ticks are drained.
fn level(hub: &Hub, check: Check) -> f32 {
    let config = &hub.anticheat.as_deref().unwrap().config;
    (hub.guests[0].anticheat.vl(config, check, hub.ticks) * 10.0).round() / 10.0
}

/// A turn to the centre of block `pos`.
fn aim(pos: [i32; 3]) -> S {
    let (yaw, pitch) = looking_at(pos.map(|v| f64::from(v) + 0.5));
    look(yaw, pitch)
}

/// The block actions the game was handed.
fn handed(events: &[HostEvent]) -> Vec<[i32; 3]> {
    events
        .iter()
        .filter_map(|e| match e {
            HostEvent::Packet(_, p) => match &**p {
                S::PlayerAction(a) => Some(a.pos),
                S::UseItemOn(u) => Some(u.pos),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// A nuker digs several blocks in one client tick; vanilla's client digs the one its tick picked,
/// clicks queued in one tick included, and the next block a tick later.
#[test]
fn a_second_block_dug_in_one_client_tick_flags_and_is_dropped() {
    let (a, b) = ([0, 63, 1], [1, 63, 1]);
    let mut honest = player();
    let events = send(
        &mut honest,
        vec![
            aim(a),
            dig(0, a),
            dig(0, a),
            dig(3, a),
            tick_end(),
            aim(b),
            dig(0, b),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&honest, Check::Dig), 0.0);
    assert_eq!(handed(&events), [a, a, a, b]);

    let mut nuker = player();
    let events = send(
        &mut nuker,
        vec![
            aim(a),
            dig(0, a),
            dig(3, a),
            dig(0, b),
            dig(3, b),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&nuker, Check::Dig), 2.0);
    assert_eq!(
        handed(&events),
        [a, a],
        "the second block's actions were dropped"
    );
}

/// An ABORT names the dig it ends, so a new block's START after it is one block for the tick.
#[test]
fn an_abort_of_the_last_dig_is_not_a_second_block() {
    let mut honest = player();
    send(
        &mut honest,
        vec![
            aim([0, 63, 1]),
            dig(0, [0, 63, 1]),
            tick_end(),
            dig(2, [0, 63, 1]),
            aim([1, 63, 1]),
            dig(0, [1, 63, 1]),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&honest, Check::Dig), 0.0);
}

#[test]
fn a_second_block_used_in_one_client_tick_flags() {
    let top = [0.5, 1.0, 0.5];
    let (yaw, pitch) = looking_at([0.5, 64.0, 1.5]);
    let mut honest = player();
    // Two clicks queued in one tick use the tick's pick twice.
    send(
        &mut honest,
        vec![
            look(yaw, pitch),
            use_on([0, 63, 1], 1, top),
            use_on([0, 63, 1], 1, top),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&honest, Check::Place), 0.0);

    let mut cheat = player();
    send(
        &mut cheat,
        vec![
            look(yaw, pitch),
            use_on([0, 63, 1], 1, top),
            use_on([0, 63, 2], 1, top),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&cheat, Check::Place), 1.0);
}

#[test]
fn a_block_out_of_reach_flags_and_one_in_reach_does_not() {
    let mut honest = player();
    // 3.5 blocks away, at eye height.
    send(
        &mut honest,
        vec![aim([4, 65, 0]), dig(0, [4, 65, 0]), tick_end()],
        &[],
    );
    assert_eq!(level(&honest, Check::Dig), 0.0);

    let mut cheat = player();
    // 7.5 blocks away: past the 4.5 of the range by 3.
    let events = send(&mut cheat, vec![dig(0, [8, 65, 0]), tick_end()], &[]);
    assert_eq!(level(&cheat, Check::Dig), 1.0);
    assert!(handed(&events).is_empty());
}

/// Digging the ore behind a wall two blocks thick: no eye sees it. Behind one block the near miss
/// only logs, and a wall the server changed lately (the client may not have it yet) is left out.
#[test]
fn a_dig_behind_two_solid_blocks_flags() {
    let target = [4, 65, 0];
    let wall = |thick: i32| -> Vec<[i32; 3]> {
        let mut cells = Vec::new();
        for x in 2..2 + thick {
            for y in 60..72 {
                for z in -4..=4 {
                    cells.push([x, y, z]);
                }
            }
        }
        cells
    };
    let mut cheat = player();
    send(
        &mut cheat,
        vec![aim(target), dig(0, target), tick_end()],
        &wall(2),
    );
    assert_eq!(level(&cheat, Check::Dig), 1.0);

    let mut one = player();
    send(
        &mut one,
        vec![aim(target), dig(0, target), tick_end()],
        &wall(1),
    );
    assert_eq!(level(&one, Check::Dig), 0.0);

    let mut changed = player();
    let cells: Vec<(i32, i32, i32)> = wall(2).iter().map(|c| (c[0], c[1], c[2])).collect();
    changed.anticheat_blocks_changed(&cells);
    send(
        &mut changed,
        vec![aim(target), dig(0, target), tick_end()],
        &wall(2),
    );
    assert_eq!(level(&changed, Check::Dig), 0.0);
}

/// A tunnel: the client digs the next block as soon as its own break shows, before the server's
/// break of the block in front reaches the hub's world.
#[test]
fn a_dig_past_blocks_the_client_just_broke_is_clean() {
    let mut honest = player();
    let wall = [[2, 65, 0], [3, 65, 0], [2, 66, 0], [3, 66, 0]];
    let mut packets = Vec::new();
    for b in wall {
        packets.extend([aim(b), dig(0, b), dig(3, b), tick_end()]);
    }
    packets.extend([aim([4, 65, 0]), dig(0, [4, 65, 0]), tick_end()]);
    // Every eye but the ones through the tunnel is behind solid blocks.
    let mut stone: Vec<[i32; 3]> = Vec::new();
    for x in 2..=3 {
        for y in 60..72 {
            for z in -4..=4 {
                stone.push([x, y, z]);
            }
        }
    }
    send(&mut honest, packets, &stone);
    assert_eq!(level(&honest, Check::Dig), 0.0);
}

/// Digs started and aborted on the blocks of a wall break nothing: the block behind it is still
/// out of sight.
#[test]
fn a_dig_past_blocks_only_started_flags() {
    let mut cheat = player();
    let wall = [[2, 65, 0], [3, 65, 0], [2, 66, 0], [3, 66, 0]];
    let mut packets = Vec::new();
    for b in wall {
        packets.extend([aim(b), dig(0, b), dig(2, b), tick_end()]);
    }
    packets.extend([aim([4, 65, 0]), dig(0, [4, 65, 0]), tick_end()]);
    let mut stone: Vec<[i32; 3]> = Vec::new();
    for x in 2..=3 {
        for y in 60..72 {
            for z in -4..=4 {
                stone.push([x, y, z]);
            }
        }
    }
    send(&mut cheat, packets, &stone);
    assert!(level(&cheat, Check::Dig) > 0.0);
}

/// Blocks in a line along +x from the eyes, each behind the ones before it.
const LINE: [[i32; 3]; 4] = [[2, 65, 0], [3, 65, 0], [4, 65, 0], [5, 65, 0]];

/// A still player instamining a line, its ticks after the first heard in one burst (no move
/// between them): each START comes after the block before it broke in the game, so none is
/// behind walls. The same STARTs with nothing broken before them flag.
#[test]
fn a_still_instaminers_burst_is_clean() {
    let mut honest = player();
    let mut packets = vec![aim(LINE[0])];
    for b in LINE {
        packets.extend([dig(0, b), tick_end()]);
    }
    let events = send_instamining(&mut honest, packets.clone(), &LINE);
    assert_eq!(level(&honest, Check::Dig), 0.0);
    assert_eq!(handed(&events), LINE.to_vec());

    let mut cheat = player();
    send(&mut cheat, packets, &LINE);
    assert!(level(&cheat, Check::Dig) > 0.0);
}

/// Two digs in a line under a 14-tick lag spike, then a START on the block behind them: the
/// game broke both before it judges the third.
#[test]
fn digs_in_a_line_under_a_lag_spike_are_clean() {
    let mut honest = player();
    let mut packets = vec![aim(LINE[0])];
    for b in &LINE[..2] {
        packets.push(dig(0, *b));
        packets.extend((0..5).map(|_| tick_end()));
        packets.extend([dig(3, *b), tick_end()]);
    }
    packets.extend([dig(0, LINE[2]), tick_end()]);
    send(&mut honest, packets, &LINE);
    assert_eq!(level(&honest, Check::Dig), 0.0);
}

/// Placing against the bottom of the block under the feet: the eyes are 1.6 above that face.
#[test]
fn a_use_on_a_face_the_eyes_are_behind_flags() {
    let below = [0, 63, 0];
    let mut honest = player();
    let (yaw, pitch) = looking_at([0.5, 64.0, 0.5]);
    send(
        &mut honest,
        vec![
            use_on(below, 1, [0.5, 1.0, 0.5]),
            look(yaw, pitch),
            tick_end(),
        ],
        &[below],
    );
    assert_eq!(level(&honest, Check::Place), 0.0);

    let mut cheat = player();
    send(
        &mut cheat,
        vec![
            use_on(below, 0, [0.5, 0.0, 0.5]),
            look(yaw, pitch),
            tick_end(),
        ],
        &[below],
    );
    assert_eq!(level(&cheat, Check::Place), 1.0);
}

/// A scaffold places on the side of the block behind and under it while it looks ahead; a bridging
/// player looks at the face it clicks, and turns there in the same tick.
#[test]
fn a_placement_off_the_ticks_look_flags() {
    let behind = [0, 63, -1];
    let cursor = [0.5, 0.5, 1.0];
    let hit = [0.5, 63.5, 0.0];
    let mut honest = player();
    let (yaw, pitch) = looking_at(hit);
    send(
        &mut honest,
        vec![use_on(behind, 3, cursor), look(yaw, pitch), tick_end()],
        &[behind],
    );
    assert_eq!(level(&honest, Check::Place), 0.0);

    let mut scaffold = player();
    send(
        &mut scaffold,
        vec![use_on(behind, 3, cursor), look(0.0, 0.0), tick_end()],
        &[behind],
    );
    assert_eq!(level(&scaffold, Check::Place), 1.0);
}

/// A player crawling under a low ceiling or swimming while the server still has it standing places
/// on the face ahead of its low eyes, looking straight ahead: clean. The same from the open, where
/// it stands, is a placement off its look.
#[test]
fn a_placement_from_low_eyes_while_the_server_has_it_standing_is_clean() {
    let ahead = [0, 64, 1];
    let ceiling = [0, 65, 0];
    let cursor = [0.5, 0.4, 0.0];
    let mut crawling = player();
    send(
        &mut crawling,
        vec![use_on(ahead, 2, cursor), look(0.0, 0.0), tick_end()],
        &[ceiling],
    );
    assert_eq!(level(&crawling, Check::Place), 0.0);

    // The first tick of a swim: the same placement from eyes in water.
    let mut swimming = player();
    send_wet(
        &mut swimming,
        vec![use_on(ahead, 2, cursor), look(0.0, 0.0), tick_end()],
        &[ahead],
        &[[0, 64, 0], [0, 65, 0]],
    );
    assert_eq!(level(&swimming, Check::Place), 0.0);

    let mut standing = player();
    send(
        &mut standing,
        vec![use_on(ahead, 2, cursor), look(0.0, 0.0), tick_end()],
        &[],
    );
    assert_eq!(level(&standing, Check::Place), 1.0);
}

/// A burst of STARTs on a block behind walls in one client tick is judged once: one flag, and none
/// of them reaches the game.
#[test]
fn a_burst_of_starts_on_one_block_is_judged_once() {
    let mut cheat = player();
    let target = [4, 65, 0];
    let mut stone: Vec<[i32; 3]> = Vec::new();
    for x in 2..=3 {
        for y in 60..72 {
            for z in -4..=4 {
                stone.push([x, y, z]);
            }
        }
    }
    let mut packets = vec![aim(target)];
    packets.extend((0..50).map(|_| dig(0, target)));
    packets.push(tick_end());
    let events = send(&mut cheat, packets, &stone);
    assert_eq!(level(&cheat, Check::Dig), 1.0);
    assert!(handed(&events).is_empty());
}

/// A client from before 1.21.2 sends no tick ends: its digs of blocks one after another are not
/// blocks of one tick.
#[test]
fn an_older_clients_digs_without_tick_ends_are_not_one_tick() {
    let mut old = player();
    old.guests.update(0, |g| {
        g.sender.older_client = Some(horizon_protocol::adapter::ServerVersion::V1_21_1);
    });
    let mut packets = Vec::new();
    for b in [[0, 63, 1], [0, 63, 2], [1, 63, 1]] {
        packets.extend([aim(b), dig(0, b), dig(3, b)]);
    }
    send(&mut old, packets, &[[0, 63, 1], [0, 63, 2], [1, 63, 1]]);
    assert_eq!(level(&old, Check::Dig), 0.0);
}

/// A client from before 1.21.2 stays in one client tick: a verdict on a block isn't kept for
/// it, so a block seen clearly once is judged again once walls stand before it.
#[test]
fn an_older_clients_verdicts_are_not_kept() {
    let mut old = player();
    old.guests.update(0, |g| {
        g.sender.older_client = Some(horizon_protocol::adapter::ServerVersion::V1_21_1);
    });
    let target = [4, 65, 0];
    send(&mut old, vec![aim(target), dig(0, target)], &[]);
    assert_eq!(level(&old, Check::Dig), 0.0);
    let mut walls = vec![target];
    for x in 2..=3 {
        for y in 60..72 {
            for z in -4..=4 {
                walls.push([x, y, z]);
            }
        }
    }
    send(&mut old, vec![dig(0, target)], &walls);
    assert!(level(&old, Check::Dig) > 0.0);
}

/// Solid blocks another change put up earlier in this server tick and not sent yet: the client
/// doesn't have them, so they hide nothing. Sent ones do.
#[test]
fn blocks_changed_this_tick_and_not_sent_are_not_walls() {
    let target = [4, 65, 0];
    let (registry, table) = air_and_stone();
    let cached = CachedCollisionRegistry::from_nbt(&table, &registry).unwrap();
    let collision = BlockCollisionRegistry::new(Arc::new(cached)).unwrap();
    let refused = |fresh: bool| {
        let mut hub = player();
        let mut world = World::new(BlockStateId(0), 0);
        for x in -2..=1 {
            for z in -2..=1 {
                world
                    .chunks
                    .insert((x, z), Arc::new(crate::chunk::Chunk::empty(x, z)));
            }
        }
        let mut walls = Vec::new();
        for x in 2..=3 {
            for y in 60..72 {
                for z in -4..=4 {
                    walls.push((x, y, z));
                }
            }
        }
        for &(x, y, z) in walls.iter().chain([&(4, 65, 0)]) {
            world.set(x, y, z, STONE).unwrap();
        }
        world.block_log = fresh.then_some(walls);
        let conn = hub.guests[0].conn;
        hub.anticheat_dig_sight(conn, target, &world, Some(&collision))
            .1
    };
    assert!(!refused(true));
    assert!(refused(false));
}

/// Fast break: the client's STOP right after START, a fifth of the way through stone with a
/// diamond pickaxe, is refused; after its five ticks it isn't.
#[test]
fn a_stop_before_the_block_could_be_dug_is_refused() {
    let best = 8.0 / 1.5 / 30.0;
    let pos = [0, 63, 1];
    let conn = |hub: &Hub| hub.guests[0].conn;
    let mut honest = player();
    let c = conn(&honest);
    honest.anticheat_dig_started(c, pos, best);
    for _ in 0..4 {
        honest.client_tick_end(c);
    }
    let (_, refused) = honest.anticheat_dig_stopped(c, pos, best);
    assert!(!refused);
    assert_eq!(level(&honest, Check::Dig), 0.0);

    let mut cheat = player();
    let c = conn(&cheat);
    cheat.anticheat_dig_started(c, pos, best);
    cheat.client_tick_end(c);
    let (_, refused) = cheat.anticheat_dig_stopped(c, pos, best);
    assert!(refused);
    assert_eq!(level(&cheat, Check::Dig), 1.0);
    // A STOP of another block than the dig's is not timed.
    cheat.anticheat_dig_started(c, pos, best);
    let (_, refused) = cheat.anticheat_dig_stopped(c, [5, 63, 5], best);
    assert!(!refused);
}

/// A speed-mine: every block's STOP at 85 % of the best speed. The first ones only log; from the
/// fourth in a row each flags. An honest dig between two early ones starts the count again.
#[test]
fn early_stops_block_after_block_flag_dig() {
    let best = 1.0 / 13.0;
    let pos = [0, 63, 1];
    // STOP after `ticks` client ticks of the dig (13 is the honest one); whether it was refused.
    let mine = |hub: &mut Hub, ticks: u32| {
        let c = hub.guests[0].conn;
        hub.anticheat_dig_started(c, pos, best);
        for _ in 0..ticks - 1 {
            hub.client_tick_end(c);
        }
        hub.anticheat_dig_stopped(c, pos, best).1
    };
    let mut honest = player();
    for k in 0..12 {
        mine(&mut honest, if k % 2 == 0 { 11 } else { 13 });
    }
    assert_eq!(level(&honest, Check::Dig), 0.0);

    let mut cheat = player();
    for _ in 0..3 {
        assert!(!mine(&mut cheat, 11));
    }
    assert_eq!(level(&cheat, Check::Dig), 0.0);
    mine(&mut cheat, 11);
    assert_eq!(level(&cheat, Check::Dig), 1.0);
    mine(&mut cheat, 11);
    assert_eq!(level(&cheat, Check::Dig), 2.0);
}

/// Vanilla's pick hits only blocks with an outline: a use on air (an air place) is logged, and
/// passed on (an older ghost block is used as air too). A use on the block the client placed a
/// tick before, which the server hasn't placed yet, isn't.
#[test]
fn a_use_on_air_is_logged_but_not_on_a_block_just_placed() {
    // `place`'s log slot for a use on air.
    let logged = |hub: &Hub| hub.guests[0].anticheat.world.logged[10].is_some();
    let top = [0.5, 1.0, 0.5];
    let (floor, placed) = ([0, 63, 1], [0, 64, 1]);
    let mut honest = player();
    send_in(
        &mut honest,
        vec![
            aim(floor),
            use_on(floor, 1, top),
            tick_end(),
            aim(placed),
            use_on(placed, 1, top),
            tick_end(),
        ],
        &[floor],
    );
    assert_eq!(level(&honest, Check::Place), 0.0);
    assert!(!logged(&honest));

    let mut cheat = player();
    let events = send_in(
        &mut cheat,
        vec![aim(placed), use_on(placed, 1, top), tick_end()],
        &[floor],
    );
    assert_eq!(level(&cheat, Check::Place), 0.0);
    assert!(logged(&cheat));
    assert_eq!(handed(&events), [placed]);
}

/// Placements at a face's very corners and edges, looking at the point clicked: the top of the
/// block in front and the near side of one a step further, as a bridger reaches for them.
#[test]
fn placements_at_a_faces_corners_and_edges_are_clean() {
    let (front, further) = ([0, 63, 1], [0, 64, 2]);
    let at = |pos: [i32; 3], cursor: [f32; 3]| -> [f64; 3] {
        std::array::from_fn(|k| f64::from(pos[k]) + f64::from(cursor[k]))
    };
    let mut packets = Vec::new();
    for (pos, face, cursor) in [
        (front, 1, [0.0, 1.0, 0.0]),
        (front, 1, [0.999, 1.0, 0.999]),
        (front, 1, [0.0, 1.0, 0.999]),
        (front, 1, [0.5, 1.0, 0.0]),
        (further, 2, [0.0, 0.0, 0.0]),
        (further, 2, [0.999, 0.999, 0.0]),
        (further, 2, [0.5, 0.001, 0.0]),
    ] {
        let (yaw, pitch) = looking_at(at(pos, cursor));
        packets.extend([look(yaw, pitch), use_on(pos, face, cursor), tick_end()]);
    }
    let mut honest = player();
    send(&mut honest, packets, &[]);
    assert_eq!(level(&honest, Check::Place), 0.0);
}

/// Creative players and spectators aren't judged.
#[test]
fn creative_digging_is_not_judged() {
    let mut creative = player();
    creative.guests.update(0, |g| g.change_game_mode(1));
    send(
        &mut creative,
        vec![
            dig(0, [0, 63, 1]),
            dig(0, [1, 63, 1]),
            dig(0, [20, 63, 1]),
            tick_end(),
        ],
        &[],
    );
    assert_eq!(level(&creative, Check::Dig), 0.0);
}

fn click(slot: i16) -> S {
    S::ContainerClick(play::ContainerClick {
        container: 0,
        state: 0,
        slot,
        button: 0,
        input: 1,
        changed: Vec::new(),
        carried: None,
    })
}

fn input(flags: u8) -> S {
    S::PlayerInput(play::PlayerInput { flags })
}

/// A player walking opens its inventory and clicks in the same tick, before its input lets go of
/// the keys; then it shift-clicks on. One clicking on while it still walks has no screen open.
#[test]
fn clicks_while_walking_on_flag_inventory() {
    let mut honest = player();
    let mut packets = vec![
        input(1),
        tick_end(),
        click(9),
        tick_end(),
        input(0),
        tick_end(),
    ];
    for slot in 10..20 {
        packets.extend([click(slot), tick_end()]);
    }
    send(&mut honest, packets, &[]);
    assert_eq!(level(&honest, Check::Inventory), 0.0);

    let mut cheat = player();
    let mut packets = vec![input(1), tick_end()];
    for slot in 9..12 {
        packets.extend([click(slot), tick_end(), tick_end()]);
    }
    send(&mut cheat, packets, &[]);
    assert_eq!(level(&cheat, Check::Inventory), 2.0);
}

#[test]
fn an_item_used_in_every_tick_for_three_seconds_flags_fast_use() {
    let use_item = || {
        S::UseItem(play::UseItem {
            hand: 0,
            sequence: 1,
            yaw: 0.0,
            pitch: 0.0,
        })
    };
    let mut honest = player();
    // Holding the use key: a use every 4 ticks.
    let mut packets = Vec::new();
    for t in 0..120 {
        if t % 4 == 0 {
            packets.push(use_item());
        }
        packets.push(tick_end());
    }
    send(&mut honest, packets, &[]);
    assert_eq!(level(&honest, Check::FastUse), 0.0);

    let mut cheat = player();
    let packets = (0..60).flat_map(|_| [use_item(), tick_end()]).collect();
    send(&mut cheat, packets, &[]);
    assert_eq!(level(&cheat, Check::FastUse), 1.0);
}

#[test]
fn recent_block_changes_expire_with_combat_geometry_disabled() {
    let mut hub = player();
    let mut cfg = horizon_anticheat::Config::default();
    cfg.reach.enabled = false;
    cfg.wall.enabled = false;
    cfg.aim.enabled = false;
    hub.set_anticheat(cfg);
    hub.ticks = 1;
    hub.geometry_changed(&[(0, 64, 0)], &[]);
    assert!(hub.geometry_changed_since([0, 64, 0], 1));

    hub.ticks = 1 + horizon_anticheat::combat_geometry::CHANGES_KEPT + 1;
    let _ = hub.anticheat_tick(20.0);
    assert!(!hub.geometry_changed_since([0, 64, 0], 0));
}
