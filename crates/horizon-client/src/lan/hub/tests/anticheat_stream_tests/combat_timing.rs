//! `combat` across ticks, through the hub with the moves and the replay around the attacks: the
//! click rate, targets far apart, attacks in states no vanilla client attacks in, and a critical
//! hit's fall the client's moves didn't make. Honest fights (fast hands, lag, jumps and falls,
//! shields and axes, mobs and players) never flag or log; the cheats act or log as each rule says.
use super::*;
use crate::lan::entity::EntityState;
use horizon_anticheat::combat::Hint;

/// Every hint, for counting.
const HINTS: [Hint; 8] = [
    Hint::Held(0, 0),
    Hint::Busy(0),
    Hint::Regular(0, 0),
    Hint::Swap(0.0),
    Hint::Using,
    Hint::Container,
    Hint::Sleeping,
    Hint::FakeCrit,
];

fn hints(bench: &Bench, hint: Hint) -> u32 {
    bench.hub.guests[0].anticheat.combat.hints(hint)
}

fn any_hints(bench: &Bench) -> Vec<(Hint, u32)> {
    HINTS
        .iter()
        .map(|&h| (h, hints(bench, h)))
        .filter(|&(_, n)| n > 0)
        .collect()
}

/// The hints of the states a vanilla client's screens and keys stop attacks in.
fn state_hints(bench: &Bench) -> Vec<(Hint, u32)> {
    let mut hints = any_hints(bench);
    hints.retain(|(h, _)| matches!(h, Hint::Using | Hint::Container | Hint::Sleeping));
    hints
}

/// [`any_hints`] but the busy clicking one, which a drag clicker's strokes give.
fn hints_but_busy(bench: &Bench) -> Vec<(Hint, u32)> {
    let mut hints = any_hints(bench);
    hints.retain(|(h, _)| !matches!(h, Hint::Busy(..)));
    hints
}

/// The yaw that faces entity `target` (a mob of the bench's, or a guest) from where the client is:
/// a hand aims before it clicks.
fn aim(bench: &Bench, target: i32) -> Option<f32> {
    let at = match bench.entities.iter().find(|e| e.id == target) {
        Some(e) => e.position,
        None => {
            bench
                .hub
                .guests
                .iter()
                .find(|g| g.entity_id == target)?
                .position
        }
    };
    let p = bench.client.position;
    let (dx, dz) = (at[0] - p.x, at[2] - p.z);
    Some((-dx).atan2(dz).to_degrees() as f32)
}

/// A mob at `at` (its feet), moving at `velocity`.
fn mob(id: i32, at: [f64; 3], velocity: [f64; 3]) -> EntityState {
    EntityState {
        id,
        kind: "minecraft:zombie".into(),
        position: at,
        velocity,
        ..EntityState::default()
    }
}

/// Another player in the world, entity `id`, at `at`.
fn add_player(bench: &mut Bench, conn: u32, id: i32, at: [f64; 3]) {
    let (tx, _rx) = std::sync::mpsc::channel();
    let mut other = crate::lan::guest::Guest::new(
        crate::lan::Joined {
            conn,
            uuid: u128::from(conn),
            name: format!("P{conn}"),
            properties: Vec::new(),
            info: horizon_protocol::packets::configuration::ClientInformation::new(8),
            brand: "vanilla".into(),
            sender: crate::lan::PlayerSender::new(tx, std::sync::Arc::default()),
            latency: std::sync::Arc::new(std::sync::atomic::AtomicI32::new(0)),
            address: "127.0.0.1:25565".parse().unwrap(),
            expected: false,
        },
        id,
        at,
        8,
    );
    other.placed = true;
    other.dimension = "minecraft:overworld".into();
    bench.hub.guests.push(other);
}

fn attack(id: i32) -> S {
    S::Attack(play::Attack { id })
}

fn swing() -> S {
    S::Punch(Empty)
}

/// An item stack of `item`, one of it.
fn stack(item: &str) -> crate::items::ItemStack {
    crate::items::ItemStack::new(item, 1)
}

/// A packet stream held back by a connection: `delay` ticks of ping, and now and then a burst
/// (a lost packet's resend holds everything behind it) of up to `burst` ticks, let go at once.
struct Link {
    unheard: Vec<S>,
    held: u64,
}

impl Link {
    fn new() -> Self {
        Self {
            unheard: Vec::new(),
            held: 0,
        }
    }

    /// The client's packets of one tick; the ones the server hears now, if any.
    fn send(&mut self, rng: &mut Rng, packets: Vec<S>, burst: u64) -> Option<Vec<S>> {
        self.unheard.extend(packets);
        if self.held == 0 && burst > 0 && rng.chance(0.04) {
            self.held = 1 + rng.below(burst);
        }
        if self.held > 0 {
            self.held -= 1;
            return None;
        }
        Some(std::mem::take(&mut self.unheard))
    }
}

/// A hand clicking: the client ticks of its next clicks, as jitter clicking (`cps` with a fifth
/// as spread), butterfly clicking (two fingers, each click now and then counted twice), or drag
/// clicking (strokes of one to three seconds at 25 to 45 a second, the finger lifted a fifth of a
/// second to a second and a half between them).
struct Hand {
    cps: f64,
    butterfly: bool,
    /// The drag stroke's end, in milliseconds, if the hand drags.
    stroke: Option<f64>,
    next_ms: f64,
}

impl Hand {
    fn new(rng: &mut Rng) -> Self {
        let drag = rng.chance(0.3);
        Self {
            cps: [8.0, 12.0, 16.0, 20.0][rng.below(4) as usize],
            butterfly: !drag && rng.chance(0.4),
            stroke: drag.then_some(0.0),
            next_ms: 0.0,
        }
    }

    /// The clicks that fall in client tick `tick`.
    fn clicks(&mut self, rng: &mut Rng, tick: u64) -> u32 {
        let end = (tick + 1) as f64 * 50.0;
        let unit = |rng: &mut Rng| rng.below(1000) as f64 / 1000.0;
        let mut n = 0;
        while self.next_ms < end {
            if let Some(stroke) = self.stroke
                && self.next_ms >= stroke
            {
                if stroke > 0.0 {
                    self.next_ms += 200.0 + 1300.0 * unit(rng);
                }
                self.cps = 25.0 + 20.0 * unit(rng);
                self.stroke = Some(self.next_ms + 1000.0 + 2000.0 * unit(rng));
                continue;
            }
            n += 1;
            let normal = (0..12).map(|_| unit(rng)).sum::<f64>() - 6.0;
            let mean = if self.butterfly { 2000.0 } else { 1000.0 } / self.cps;
            if self.butterfly {
                n += 1;
            }
            let spread = if self.stroke.is_some() { 0.3 } else { 0.2 };
            self.next_ms += mean * (1.0 + spread * normal).max(0.3);
        }
        n
    }
}

/// Honest fights through the hub, with the replay on as the live server has it: hands clicking up
/// to 20 a second (jitter and butterfly) or dragging at 25 to 45 in strokes, swinging before or after each attack, on mobs and
/// players that move, while the player walks, sprints, jumps for critical hits and falls off
/// ledges (a mace's fall), sweeps, blocks with a shield and lets go to hit with an axe, over 20 to
/// 300 ms of ping with bursts. `combat` never flags and never logs.
#[test]
fn honest_fights_never_flag_or_log_combat() {
    let Some(f) = fixture() else {
        return;
    };
    let (mut attacks, mut falling, mut blocks, mut busy) = (0u32, 0u32, 0u32, 0u32);
    let mut drags = 0u32;
    for seed in seeds(2) {
        let mut rng = Rng::new(seed);
        let yard = rng.pick(&[Yard::Bare, Yard::Shapes, Yard::Cliffs]);
        let mut world = scene(f, yard, &mut rng);
        let mut left = steps(1500);
        while left > 0 {
            let length = left.min(200 + rng.below(300) as usize);
            left -= length;
            let high = rng.chance(0.3);
            let start = place(f, &world, &mut rng, high);
            let mut bench = Bench::new(f, &mut world, start);
            bench.hub.set_anticheat(recording());
            bench.hub.guests.update(0, |g| {
                g.record
                    .get_or_insert_default()
                    .teleported([start.x, start.y, start.z], false);
                g.offhand = Some(stack("minecraft:shield"));
                g.inventory[0] = Some(stack("minecraft:iron_axe"));
            });
            // In front of where the player starts, never more than 90 degrees apart from there.
            add_player(&mut bench, 2, 40, [start.x + 1.5, start.y, start.z + 2.0]);
            bench.entities = vec![
                mob(7, [start.x, start.y, start.z + 2.5], [0.05, 0.0, 0.0]),
                mob(8, [start.x - 1.5, start.y, start.z + 2.0], [0.1, 0.0, 0.0]),
            ];
            let mut pilot = Pilot::new(&mut rng);
            let mut hand = Hand::new(&mut rng);
            drags += u32::from(hand.stroke.is_some());
            let swings_first = rng.chance(0.3);
            let burst = rng.pick(&[0, 6, 20]);
            let mut link = Link::new();
            // A shield raised for some ticks now and then: no attack while it is up.
            let mut shield = 0u64;
            let mut target = 7;
            // The teleport the client last accepted: while the link holds its accept back, the
            // bench's client sees the teleport still waiting, where a real one accepts it once.
            let mut accepted = None;
            for i in 0..length {
                let at = format!("seed {seed}, tick {i}, {}", bench.around());
                let (input, mut yaw) = pilot.next(&mut rng);
                let clicks = if shield == 0 {
                    // A target held a while, then another.
                    if rng.chance(0.05) {
                        target = rng.pick(&[7, 8, 40]);
                    }
                    hand.clicks(&mut rng, i as u64)
                } else {
                    // handleKeybinds throws the attack key's clicks away while an item is in use.
                    hand.clicks(&mut rng, i as u64);
                    0
                };
                // Minecraft.tick picks the target under the crosshair: the hand aims at it.
                if clicks > 0
                    && let Some(aimed) = aim(&bench, target)
                {
                    yaw = aimed;
                }
                let (mut packets, grounded) = bench.step(input, yaw, Claim::Honest, 0);
                packets.retain(|p| match p {
                    S::AcceptTeleportation(a) => accepted.replace(a.id) != Some(a.id),
                    _ => true,
                });
                let mut tick = Vec::new();
                // Minecraft.handleKeybinds: attacks first, then the use key.
                if shield == 0 {
                    for _ in 0..clicks {
                        attacks += 1;
                        falling += u32::from(!grounded && bench.client.velocity.y < 0.0);
                        if swings_first {
                            tick.extend([swing(), attack(target)]);
                        } else {
                            tick.extend([attack(target), swing()]);
                        }
                    }
                    if rng.chance(0.02) {
                        shield = 5 + rng.below(30);
                        blocks += 1;
                        tick.push(S::UseItem(play::UseItem {
                            hand: 1,
                            sequence: i as i32,
                            yaw,
                            pitch: 0.0,
                        }));
                    }
                } else {
                    shield -= 1;
                    if shield == 0 {
                        // Let go (RELEASE_USE_ITEM), then the axe in the next tick's keys.
                        tick.push(S::PlayerAction(play::PlayerAction {
                            action: 6,
                            pos: [0, 0, 0],
                            direction: 0,
                            sequence: 0,
                        }));
                    }
                }
                tick.extend(packets);
                let Some(heard) = link.send(&mut rng, tick, burst) else {
                    continue;
                };
                bench.serve(heard);
                // The game's tick: the shield in use as the server has it, and the replay.
                let using = bench.hub.guests[0].heard_use.is_some();
                bench
                    .hub
                    .guests
                    .update(0, |g| g.living_flags = i8::from(using) * 3);
                for e in &mut bench.entities {
                    e.position[0] += e.velocity[0];
                    if (e.position[0] - start.x).abs() > 2.0 {
                        e.velocity[0] = -e.velocity[0];
                    }
                }
                bench.replay();
                assert_eq!(bench.level(Check::Combat), 0.0, "{at}");
                assert!(bench.kicked().is_none(), "{at}: {:?}", bench.kicked());
                assert_eq!(hints_but_busy(&bench), vec![], "{at}");
            }
            busy += hints(&bench, Hint::Busy(0));
        }
    }
    println!(
        "honest fights: {attacks} attacks, {falling} falling, {blocks} shield blocks, {busy} busy hints, {drags} drag fights"
    );
    assert!(attacks > 0 && falling > 0 && blocks > 0 && drags > 0);
}

/// A person flicking between a mob in front and a player running past behind them, aiming where
/// their client draws the player: a ping late, three ticks of its catch-up and the ticks' phases
/// more, at the edge of its box that trails. Never off the look, however fast the player runs.
#[test]
fn a_flick_onto_a_running_player_drawn_late_never_flags() {
    let Some(f) = fixture() else {
        return;
    };
    for speed in [0.28f64, 0.4] {
        for lag in [0u64, 3, 6] {
            let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
            let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
            let mut bench = Bench::new(f, &mut world, start);
            bench.hub.set_anticheat(recording());
            bench.hub.guests.update(0, |g| {
                g.record
                    .get_or_insert_default()
                    .teleported([start.x, start.y, start.z], false);
            });
            let (x, y, z) = (start.x, start.y, start.z);
            bench.entities = vec![mob(7, [x, y, z + 2.5], [0.0; 3])];
            add_player(&mut bench, 2, 40, [x - 3.0, y, z - 3.0]);
            let mut runner = ([x - 3.0, y, z - 3.0], speed);
            let mut drawn = std::collections::VecDeque::from([runner.0]);
            for tick in 0..200u64 {
                let now = bench.hub.ticks;
                // Where the client draws the runner: a ping, three ticks of catch-up and two
                // ticks of phase behind where the server has it.
                let late = drawn[drawn.len().saturating_sub(1 + lag as usize + 5)];
                let behind = tick % 2 == 1;
                let yaw = if behind {
                    let p = bench.client.position;
                    // The trailing edge of its box.
                    let edge = late[0] - 0.3 * runner.1.signum();
                    (-(edge - p.x)).atan2(late[2] - p.z).to_degrees() as f32
                } else {
                    0.0
                };
                let (mut packets, _) = bench.step(0, yaw, Claim::Honest, tick);
                let target = if behind { 40 } else { 7 };
                packets.splice(1..1, [attack(target), swing()]);
                if let Some(S::Pong(p)) = packets.iter_mut().find(|p| matches!(p, S::Pong(_))) {
                    p.id = now.saturating_sub(lag) as u32 as i32;
                }
                bench.serve(packets);
                // The runner sprints along behind the player, turning at either end.
                if (runner.0[0] - x).abs() > 3.0 {
                    runner.1 = -runner.1;
                }
                runner.0[0] += runner.1;
                let (at, v) = (runner.0, runner.1);
                bench.hub.guests.update(1, |g| {
                    g.position = at;
                    g.known_movement = [v, 0.0, 0.0];
                });
                drawn.push_back(at);
                bench.replay();
                let row = format!("speed {speed}, ping {lag}, tick {tick}");
                assert_eq!(bench.level(Check::Combat), 0.0, "{row}");
            }
        }
    }
}

/// A player sprinting past behind, 150 ms of ping away: a multi aura hitting it and a mob in
/// front in one tick is still wide and kicked within a few ticks, and an aura swapping to it each
/// tick (turning to it) still logs its swaps. The look's longer window doesn't loosen either.
#[test]
fn targets_far_apart_stay_wide_against_a_sprinting_player_at_150_ms() {
    let Some(f) = fixture() else {
        return;
    };
    for case in ["one tick", "swaps"] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        bench.hub.set_anticheat(recording());
        bench.hub.guests.update(0, |g| {
            g.record
                .get_or_insert_default()
                .teleported([start.x, start.y, start.z], false);
        });
        let (x, y, z) = (start.x, start.y, start.z);
        bench.entities = vec![mob(7, [x, y, z + 2.5], [0.0; 3])];
        add_player(&mut bench, 2, 40, [x, y, z - 3.5]);
        let (lag, mut runner) = (3u64, (x, 0.28f64));
        let (mut first_level, mut kicked) = (None, None);
        for tick in 0..120u64 {
            let now = bench.hub.ticks;
            let behind = tick % 2 == 1;
            let yaw = if case == "swaps" && behind {
                180.0
            } else {
                0.0
            };
            let (mut packets, _) = bench.step(0, yaw, Claim::Honest, tick);
            let attacks = match case {
                "one tick" if tick > 0 => vec![attack(7), swing(), attack(40), swing()],
                "swaps" => vec![attack(if behind { 40 } else { 7 }), swing()],
                _ => Vec::new(),
            };
            packets.splice(1..1, attacks);
            if let Some(S::Pong(p)) = packets.iter_mut().find(|p| matches!(p, S::Pong(_))) {
                p.id = now.saturating_sub(lag) as u32 as i32;
            }
            bench.serve(packets);
            // Sprinting to and fro behind the player.
            if (runner.0 + runner.1 - x).abs() > 1.0 {
                runner.1 = -runner.1;
            }
            runner.0 += runner.1;
            let (rx, v) = runner;
            bench.hub.guests.update(1, |g| {
                g.position = [rx, y, z - 3.5];
                g.known_movement = [v, 0.0, 0.0];
            });
            bench.replay();
            let level = bench.level(Check::Combat);
            if level > 0.0 {
                first_level.get_or_insert(level);
            }
            if bench.kicked().is_some() {
                kicked = Some(tick);
                break;
            }
        }
        let swaps = hints(&bench, Hint::Swap(0.0));
        println!(
            "sprinting player at 150 ms, {case}: first level {first_level:?}, kicked at tick {kicked:?}, {swaps} swap hints"
        );
        if case == "one tick" {
            assert!(first_level.is_some_and(|l| l >= 5.0), "{first_level:?}");
            assert!(kicked.is_some_and(|t| t < 10), "{kicked:?}");
        } else {
            assert!(swaps > 0, "no swap hint");
            assert_eq!(kicked, None);
        }
    }
}

/// Knockback that lifts the player (a hit from a mob or from a player, ClientboundSetEntityMotion),
/// then an attack on the way down: a fall the server's push made, which the replay plays, or takes
/// from the client where it was excused (a push next to another entity). Never a fake crit.
#[test]
fn a_fall_from_knockback_never_logs_a_fake_crit() {
    let Some(f) = fixture() else {
        return;
    };
    for (from, excused) in [
        ("mob", false),
        ("mob", true),
        ("player", false),
        ("player", true),
    ] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        bench.hub.set_anticheat(recording());
        bench.hub.guests.update(0, |g| {
            g.record
                .get_or_insert_default()
                .teleported([start.x, start.y, start.z], false);
        });
        let target = if from == "mob" {
            bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
            7
        } else {
            add_player(&mut bench, 2, 40, [start.x, start.y, start.z + 2.5]);
            40
        };
        let (mut pushed, mut since, mut falling) = (None, 99u64, 0u32);
        for tick in 0..600u64 {
            // The client takes the push before its tick (handleSetEntityMotion).
            if let Some(v) = pushed.take() {
                let [x, y, z]: [f64; 3] = v;
                bench.client.velocity = Vec3::new(x, y, z);
                since = 0;
            }
            let (mut packets, grounded) = bench.step(0, 0.0, Claim::Honest, tick);
            since += 1;
            if !grounded && bench.client.velocity.y < 0.0 && since < 14 {
                falling += 1;
                packets.splice(1..1, [attack(target), swing()]);
                since = 99;
            }
            bench.serve(packets);
            if tick % 30 == 10 {
                // Knocked back and up, a little different each time.
                let k = (tick / 30) as f64;
                let v = horizon_protocol::buf::LpVec3::quantize([
                    0.2 + 0.05 * (k % 4.0),
                    0.36 + 0.02 * (k % 3.0),
                    -0.3,
                ]);
                bench.hub.guests.update(0, |g| {
                    let id = g.entity_id;
                    g.send(&play::Clientbound::SetEntityMotion(play::SetEntityMotion {
                        id,
                        velocity: v,
                    }));
                });
                pushed = Some(v);
            }
            bench.replay();
            if excused && since <= 2 {
                bench.hub.guests.update(0, |g| {
                    if let Some(replay) = g.replay.as_deref_mut() {
                        replay.excuse();
                    }
                });
            }
            let at = format!("{from}, excused {excused}, tick {tick}");
            assert_eq!(bench.level(Check::Combat), 0.0, "{at}");
            assert_eq!(hints_but_busy(&bench), vec![], "{at}");
        }
        println!("knockback from a {from}, excused {excused}: {falling} falling attacks");
        assert!(falling > 10, "{from}: {falling}");
    }
}

/// The worker's cooldown jumps (13 ticks between attacks while jumping, some on the ground and
/// some falling), and the same under a ceiling two blocks up (a head hitter's short hops) and off a
/// ledge: real falls the replay makes too, never a fake critical hit.
#[test]
fn real_jumps_head_hitters_and_ledges_never_log_a_fake_crit() {
    let Some(f) = fixture() else {
        return;
    };
    let stone = state(f, "minecraft:stone", false).unwrap();
    for case in ["open", "head hitter", "ledge"] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        match case {
            "head hitter" => {
                for x in 10..32 {
                    for z in 10..32 {
                        world.set(x, FLOOR + 2, z, stone).unwrap();
                    }
                }
            }
            // A raised floor whose edge the player walks off.
            "ledge" => {
                for x in 15..26 {
                    for z in 15..26 {
                        world.set(x, FLOOR, z, stone).unwrap();
                    }
                }
            }
            _ => {}
        }
        let start = if case == "ledge" {
            Vec3::new(20.5, start.y + 1.0, 20.5)
        } else {
            start
        };
        let mut bench = Bench::new(f, &mut world, start);
        bench.hub.set_anticheat(recording());
        bench.hub.guests.update(0, |g| {
            g.record
                .get_or_insert_default()
                .teleported([start.x, start.y, start.z], false);
        });
        bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
        let (mut since, mut grounded_attacks, mut falling_attacks) = (13u32, 0u32, 0u32);
        for tick in 0..400u64 {
            // A ledge: walk forward off the raised floor, then back up a few times over.
            let input = match case {
                "ledge" => FORWARD | if tick % 80 < 8 { JUMP } else { 0 },
                _ => JUMP,
            };
            let yaw = if case == "ledge" && (tick / 40) % 2 == 1 {
                180.0
            } else {
                0.0
            };
            let (mut packets, grounded) = bench.step(input, yaw, Claim::Honest, tick);
            since += 1;
            let falls = !grounded && bench.client.velocity.y < 0.0;
            if since >= 13 || (case == "ledge" && falls) {
                since = 0;
                grounded_attacks += u32::from(grounded);
                falling_attacks += u32::from(falls);
                packets.splice(1..1, [attack(7), swing()]);
            }
            bench.serve(packets);
            bench.replay();
            assert_eq!(bench.level(Check::Combat), 0.0, "{case}, tick {tick}");
            assert_eq!(hints_but_busy(&bench), vec![], "{case}, tick {tick}");
        }
        println!("{case}: {grounded_attacks} grounded, {falling_attacks} falling attacks");
        assert!(falling_attacks > 0, "{case}: no falling attacks");
    }
}

/// Fake critical hits: a hop of `lift` blocks the client says it made off the ground, then down
/// to the ground's height still said off it (a tick each: Horizon takes one position a tick), and
/// the attack in the next tick, every 15 ticks, standing still. The replay stood all along, so each
/// logs; the combat level stays where it was.
#[test]
fn a_critical_hits_fall_the_client_never_made_logs() {
    let Some(f) = fixture() else {
        return;
    };
    for lift in [0.0001, 0.01, 0.0625, 0.2, 0.42] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        bench.hub.set_anticheat(recording());
        bench.hub.guests.update(0, |g| {
            g.record
                .get_or_insert_default()
                .teleported([start.x, start.y, start.z], false);
        });
        bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
        let (mut first, mut crits) = (None, 0u32);
        for tick in 0..300u64 {
            let (mut packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
            let [x, y, z] = [start.x, start.y, start.z];
            let mv = |dy: f64| {
                S::MovePlayerPos(play::MovePlayerPos {
                    x,
                    y: y + dy,
                    z,
                    flags: 0,
                })
            };
            let moves = |p: &S| {
                matches!(
                    p,
                    S::MovePlayerPos(_)
                        | S::MovePlayerPosRot(_)
                        | S::MovePlayerRot(_)
                        | S::MovePlayerStatus(_)
                )
            };
            match tick % 15 {
                13 | 14 => {
                    packets.retain(|p| !moves(p));
                    let dy = if tick % 15 == 13 { lift } else { 0.0 };
                    packets.insert(packets.len() - 1, mv(dy));
                    // The client's next tick tells the ground again.
                    bench.told.2 = false;
                }
                0 if tick > 0 => {
                    crits += 1;
                    packets.splice(1..1, [attack(7), swing()]);
                }
                _ => {}
            }
            bench.serve(packets);
            bench.replay();
            if hints(&bench, Hint::FakeCrit) > 0 {
                first.get_or_insert(tick);
            }
        }
        let n = hints(&bench, Hint::FakeCrit);
        println!(
            "fake crit lift {lift}: {crits} sent, {n} logged, first by tick {first:?}, combat level {}",
            bench.level(Check::Combat)
        );
        // The first tick may still be the replay's start.
        assert!(n + 1 >= crits, "lift {lift}: {n} of {crits}");
        assert_eq!(bench.level(Check::Combat), 0.0, "lift {lift}");
        assert!(bench.kicked().is_none());
    }
}

/// An auto clicker's rate, swung for, on one target: logged once it has held 25 a second for
/// longer than a drag stroke lasts, never flagged or kicked; at 20 a second, not logged either.
#[test]
fn an_auto_clicker_past_any_hand_logs_and_is_never_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    for cps in [20.0, 25.5, 30.0, 40.0] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
        let (mut logged, mut sent) = (None, 0.0f64);
        for tick in 0..400u64 {
            let (mut packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
            let due = ((tick + 1) as f64 * cps / 20.0).floor() - sent;
            for _ in 0..due as u32 {
                packets.splice(1..1, [attack(7), swing()]);
            }
            sent += due;
            bench.serve(packets);
            if hints(&bench, Hint::Held(0, 0)) > 0 {
                logged.get_or_insert(tick);
            }
            assert_eq!(bench.level(Check::Combat), 0.0, "{cps}/s, tick {tick}");
            assert!(bench.kicked().is_none(), "{cps}/s");
        }
        println!("auto clicker {cps}/s: held rate logged at tick {logged:?}, never kicked");
        if cps <= 20.0 {
            assert_eq!(logged, None, "{cps}");
        } else {
            assert!(logged.is_some_and(|t| t < 200), "{cps}: {logged:?}");
        }
    }
}

/// Clicking in bursts with pauses between, swung for, on one target, for a minute: a drag
/// clicker's chained strokes (two seconds at 30 a second with a 0.3 s reset, 1.5 s at 35 with
/// 0.5 s, two seconds at 40 with a second) and an auto clicker's bursts (two seconds on and one off
/// at 30 and 40 a second, one on and one off at 40) alike are never flagged or kicked. Their bursts
/// add up and log, the auto clicker's within half a minute.
#[test]
fn clicking_in_bursts_logs_and_is_never_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    let rows = [
        ("drag", 30.0, 40u64, 6u64),
        ("drag", 35.0, 30, 10),
        ("drag", 40.0, 40, 20),
        ("auto clicker", 30.0, 40, 20),
        ("auto clicker", 40.0, 40, 20),
        ("auto clicker", 40.0, 20, 20),
    ];
    for (who, cps, on, off) in rows {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
        let (mut logged, mut sent) = (None, 0.0f64);
        for tick in 0..1200u64 {
            let (mut packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
            let phase = tick % (on + off);
            if phase < on {
                let due = ((phase + 1) as f64 * cps / 20.0).floor() - sent;
                for _ in 0..due as u32 {
                    packets.splice(1..1, [attack(7), swing()]);
                }
                sent += due;
            } else {
                sent = 0.0;
            }
            bench.serve(packets);
            if hints(&bench, Hint::Busy(0)) > 0 {
                logged.get_or_insert(tick);
            }
            let row = format!("{who} {cps}/s {on} on {off} off, tick {tick}");
            assert_eq!(bench.level(Check::Combat), 0.0, "{row}");
            assert!(bench.kicked().is_none(), "{row}");
        }
        let held = hints(&bench, Hint::Held(0, 0));
        println!(
            "{who} bursts {cps}/s, {on} ticks on, {off} off: busy logged at tick {logged:?}, {held} held, never kicked"
        );
        assert_eq!(held, 0, "{who} {cps}/s {on} on {off} off");
        if who == "auto clicker" {
            assert!(
                logged.is_some_and(|t| t < 600),
                "{cps}/s {on} on {off} off: {logged:?}"
            );
        }
    }
}

/// An aura that ends a client tick between its two attacks hits one target a tick, front then back,
/// without turning: each swap behind is off the look its tick reported, and it is kicked within a
/// second. A person flicking round to the target behind, the look reported, never flags.
#[test]
fn a_swap_the_reported_look_doesnt_face_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    for flick in [false, true] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        let (x, y, z) = (start.x, start.y, start.z);
        bench.entities = vec![
            mob(7, [x, y, z + 2.5], [0.0; 3]),
            mob(8, [x, y, z - 2.5], [0.0; 3]),
        ];
        let (packets, _) = bench.step(0, 0.0, Claim::Honest, 0);
        bench.serve(packets);
        let (mut flagged, mut kicked) = (None, None);
        for tick in 1..100u64 {
            if flick {
                // One target a tick, turned to it first: front, then a flick round to the back.
                let (target, yaw) = if tick % 2 == 0 { (7, 0.0) } else { (8, 180.0) };
                let (mut packets, _) = bench.step(0, yaw, Claim::Honest, tick);
                packets.splice(1..1, [attack(target), swing()]);
                bench.serve(packets);
            } else {
                let (mut packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
                packets.splice(
                    1..1,
                    [
                        attack(7),
                        swing(),
                        S::ClientTickEnd(Empty),
                        attack(8),
                        swing(),
                    ],
                );
                bench.serve(packets);
            }
            if bench.level(Check::Combat) > 0.0 {
                flagged.get_or_insert(tick);
            }
            if bench.kicked().is_some() {
                kicked = Some(tick);
                break;
            }
        }
        println!(
            "swap off the look, flick {flick}: flagged at tick {flagged:?}, kicked at tick {kicked:?}"
        );
        if flick {
            assert_eq!((flagged, kicked), (None, None));
        } else {
            assert!(kicked.is_some_and(|t| t < 20), "{kicked:?}");
        }
    }
}

/// A multi aura hitting two entities a tick, swung for: on two side by side it is the old foul
/// (weight 1); on one in front and one behind, five times that, and kicked within a few ticks.
/// The same for a player behind.
#[test]
fn two_targets_far_apart_in_one_tick_are_kicked_fast() {
    let Some(f) = fixture() else {
        return;
    };
    for case in ["side by side", "front and back", "player behind"] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        let (x, y, z) = (start.x, start.y, start.z);
        bench.entities = vec![mob(7, [x, y, z + 2.5], [0.0; 3])];
        let second = match case {
            "side by side" => {
                bench.entities.push(mob(8, [x + 1.0, y, z + 2.5], [0.0; 3]));
                8
            }
            "front and back" => {
                bench.entities.push(mob(8, [x, y, z - 2.5], [0.0; 3]));
                8
            }
            _ => {
                add_player(&mut bench, 2, 40, [x, y, z - 2.5]);
                40
            }
        };
        let (mut first_level, mut kicked) = (None, None);
        // A tick before the aura: the client is one that ends its ticks.
        let (packets, _) = bench.step(0, 0.0, Claim::Honest, 0);
        bench.serve(packets);
        for tick in 1..60u64 {
            let (mut packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
            packets.splice(1..1, [attack(7), swing(), attack(second), swing()]);
            bench.serve(packets);
            // The first pair may be heard a drain late (an attack holds the move queued behind it).
            let level = bench.level(Check::Combat);
            if level > 0.0 {
                first_level.get_or_insert(level);
            }
            if bench.kicked().is_some() {
                kicked = Some(tick);
                break;
            }
        }
        println!("multi aura {case}: first level {first_level:?}, kicked at tick {kicked:?}");
        let wide = case != "side by side";
        // Each wide pair weighs 5, a narrow one 1 (the first heard may come with the next).
        let first = first_level.unwrap_or(0.0);
        assert!(
            if wide {
                first >= 5.0
            } else {
                (1.0..5.0).contains(&first)
            },
            "{case}: {first_level:?}"
        );
        let within = if wide { 6 } else { 31 };
        assert!(kicked.is_some_and(|t| t < within), "{case}: {kicked:?}");
    }
}

/// Kill auras that a vanilla client's screens and keys would stop, after the client heard of the
/// state: attacks with a shield up, a container open, in bed. Each logs; none flags. The
/// same attacks before the client could have heard (in flight when the state began), or after it
/// let go (the release, the close in the same batch), don't log.
#[test]
fn attacks_a_vanilla_clients_screens_and_keys_stop_log() {
    let Some(f) = fixture() else {
        return;
    };
    // "dropped": a shield raised in the main hand, then dropped (DROP_ITEM), and an attack in the
    // same batch, which the server hears before its game drops the shield and ends the use.
    for case in ["shield", "dropped", "container", "bed"] {
        for honest in [true, false] {
            if case == "dropped" && !honest {
                continue;
            }
            let shield = case == "shield" || case == "dropped";
            let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
            let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
            let mut bench = Bench::new(f, &mut world, start);
            bench.hub.set_anticheat(recording());
            bench.hub.guests.update(0, |g| {
                g.record
                    .get_or_insert_default()
                    .teleported([start.x, start.y, start.z], false);
                if case == "dropped" {
                    g.inventory[g.selected] = Some(stack("minecraft:shield"));
                } else {
                    g.offhand = Some(stack("minecraft:shield"));
                }
            });
            bench.entities = vec![mob(7, [start.x, start.y, start.z + 2.5], [0.0; 3])];
            // The state begins on the server's tick 30 and ends on its tick 90.
            let (begin, end) = (bench.hub.ticks + 30, bench.hub.ticks + 90);
            // A client 4 ticks behind: what it sends was made with what it heard 4 ticks ago.
            let lag = 4;
            let mut first = None;
            for tick in 0..140u64 {
                let now = bench.hub.ticks;
                let (packets, _) = bench.step(0, 0.0, Claim::Honest, tick);
                // The client has the state from the tick its pong shows on, the screen open from
                // its next tick; a shield is up from the client's own use on.
                let has_it = if shield {
                    now > begin && now < end + lag
                } else {
                    now > begin + lag && now < end + lag
                };
                let mut stream = Vec::new();
                let attacks = if honest { !has_it } else { true };
                if attacks {
                    stream.extend([attack(7), swing()]);
                }
                if shield && now == begin {
                    stream.push(S::UseItem(play::UseItem {
                        hand: i32::from(case == "shield"),
                        sequence: 1,
                        yaw: 0.0,
                        pitch: 0.0,
                    }));
                }
                if now == end + lag {
                    match case {
                        "shield" | "dropped" => stream.insert(
                            0,
                            S::PlayerAction(play::PlayerAction {
                                action: if case == "shield" { 6 } else { 5 },
                                pos: [0, 0, 0],
                                direction: 0,
                                sequence: 0,
                            }),
                        ),
                        "container" => stream
                            .insert(0, S::ContainerClose(play::ContainerClose { container: 1 })),
                        _ => {}
                    }
                }
                stream.extend(packets);
                // The pong the client sends answers the ping of 4 ticks ago.
                if let Some(S::Pong(p)) = stream.iter_mut().find(|p| matches!(p, S::Pong(_))) {
                    p.id = now.saturating_sub(lag) as u32 as i32;
                }
                bench.serve(stream);
                // The game's part, after the packets: the state as it has it.
                let ends_by_packet = shield || case == "container";
                let server_on =
                    now + 1 >= begin && now + 1 < end + if ends_by_packet { lag } else { 0 };
                bench.hub.guests.update(0, |g| match case {
                    "shield" => g.living_flags = i8::from(g.heard_use.is_some()) * 3,
                    "dropped" => g.living_flags = i8::from(g.heard_use.is_some()),
                    "container" => {
                        if server_on && g.menu.is_none() {
                            g.menu_generation += 1;
                            g.menu = Some(crate::lan::menu::Menu {
                                window: 1,
                                kind: 2,
                                registry_id: "minecraft:generic_9x3".into(),
                                pos: Some((20, FLOOR, 22)),
                                slots: crate::lan::menu::Slots::Block((20, FLOOR, 22)),
                                size: 27,
                                state: 0,
                                sent: Vec::new(),
                                drag: None,
                                sent_data: Vec::new(),
                                hidden: Vec::new(),
                                mod_type: None,
                                craft: None,
                                links: Vec::new(),
                                asks_still_valid: false,
                            });
                        } else if !server_on {
                            g.menu = None;
                        }
                    }
                    _ => g.sleeping = server_on,
                });
                bench.replay();
                if !state_hints(&bench).is_empty() {
                    first.get_or_insert(tick);
                }
                assert_eq!(
                    bench.level(Check::Combat),
                    0.0,
                    "{case}, honest {honest}, tick {tick}"
                );
            }
            let logged = state_hints(&bench);
            println!("{case}, honest {honest}: {logged:?}, first by tick {first:?}");
            let hint = match case {
                "shield" | "dropped" => Hint::Using,
                "container" => Hint::Container,
                _ => Hint::Sleeping,
            };
            if honest {
                assert_eq!(logged, vec![], "{case}");
            } else {
                assert!(hints(&bench, hint) > 0, "{case}: {logged:?}");
                assert!(logged.iter().all(|&(h, _)| h == hint), "{case}: {logged:?}");
            }
        }
    }
}

/// An auto clicker at one exact interval logs; an aura that swaps each tick to a target behind
/// the player, turning to it, logs. Neither flags.
#[test]
fn an_exact_clicker_and_a_swapping_aura_log() {
    let Some(f) = fixture() else {
        return;
    };
    for case in ["every 3 ticks", "swap behind"] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let start = Vec3::new(20.5, f64::from(FLOOR), 20.5);
        let mut bench = Bench::new(f, &mut world, start);
        let (x, y, z) = (start.x, start.y, start.z);
        bench.entities = vec![
            mob(7, [x, y, z + 2.5], [0.0; 3]),
            mob(8, [x, y, z - 2.5], [0.0; 3]),
        ];
        let mut first = None;
        for tick in 0..200u64 {
            let id = match case {
                "every 3 ticks" => (tick % 3 == 0).then_some(7),
                _ => Some(if tick % 2 == 0 { 7 } else { 8 }),
            };
            // The swapping aura turns to each target, reporting the look it picked it with.
            let yaw = if id == Some(8) { 180.0 } else { 0.0 };
            let (mut packets, _) = bench.step(0, yaw, Claim::Honest, tick);
            if let Some(id) = id {
                packets.splice(1..1, [attack(id), swing()]);
            }
            bench.serve(packets);
            if !any_hints(&bench).is_empty() {
                first.get_or_insert(tick);
            }
        }
        let logged = any_hints(&bench);
        println!("{case}: {logged:?}, first by tick {first:?}");
        let hint = if case == "swap behind" {
            Hint::Swap(0.0)
        } else {
            Hint::Regular(0, 0)
        };
        assert!(hints(&bench, hint) > 0, "{case}: {logged:?}");
        assert_eq!(bench.level(Check::Combat), 0.0, "{case}");
    }
}
