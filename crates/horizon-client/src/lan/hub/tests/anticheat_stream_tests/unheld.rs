//! `ground` on claims of the ground nothing holds that the main rule lets stand: a client held a
//! little above the floor or on water, still or moving, is kicked; a client on a block the server
//! doesn't have, however late it hears of it, is not flagged.

use super::*;

/// The server keeps a record of guest 0's pongs, as it does while the replay records.
fn recorded(bench: &mut Bench) {
    let body = Box::new(bench.client.clone());
    bench.hub.guests.update(0, |g| {
        g.placed = true;
        g.record.get_or_insert_default();
        g.motion = Some(body);
    });
}

/// Server tick `i` of a client held at `at`, moved `step` across a tick (back and forth): its
/// pong `lag` ticks late, its position each tick it moves (or each twentieth when it doesn't), a
/// turn of the head on the others when `turning`, each claiming the ground.
fn hold(bench: &mut Bench, at: Vec3, step: f64, i: u64, lag: u64, turning: bool) {
    let mut packets = vec![S::Pong(Ping {
        id: bench.hub.ticks.saturating_sub(lag) as u32 as i32,
    })];
    let leg = (i / 40).is_multiple_of(2);
    let z = at.z
        + step
            * if leg {
                (i % 40) as f64
            } else {
                (40 - i % 40) as f64
            };
    if step > 0.0 || i.is_multiple_of(20) {
        packets.push(S::MovePlayerPos(play::MovePlayerPos {
            x: at.x,
            y: at.y,
            z,
            flags: 1,
        }));
    } else if turning {
        packets.push(S::MovePlayerRot(play::MovePlayerRot {
            yaw: i as f32,
            pitch: 0.0,
            flags: 1,
        }));
    }
    packets.push(S::ClientTickEnd(Empty));
    bench.serve(packets);
    bench.hub.anticheat_ping();
}

/// A pool two deep under the floor's height.
fn pool(f: &Vanilla) -> World {
    let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
    let water = state(f, "minecraft:water", false).unwrap();
    for x in 2..EDGE - 1 {
        for z in 2..EDGE - 1 {
            for y in FLOOR - 2..FLOOR {
                world.set(x, y, z, water).unwrap();
            }
        }
    }
    world
}

/// Held from 0.08 of a block up to a block over the floor, or on the water at the floor's height,
/// still or walking, with a record of its pongs or without: the claims stand through the grace,
/// then weigh until the kick, in about twenty seconds. Before, those made still, and those made
/// walking under half a block up, all stood.
#[test]
fn a_client_held_over_the_floor_or_on_water_claiming_the_ground_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    let mut slowest = 0;
    for water in [false, true] {
        let mut world = if water {
            pool(f)
        } else {
            scene(f, Yard::Bare, &mut Rng::new(0))
        };
        let heights: &[f64] = if water {
            &[0.0]
        } else {
            &[0.08, 0.1, 0.25, 0.5, 1.0]
        };
        for &height in heights {
            for (step, turning) in [(0.0, false), (0.0, true), (0.2, false)] {
                for record in [true, false] {
                    let at = Vec3::new(20.5, f64::from(FLOOR) + height, 10.5);
                    let mut bench = Bench::new(f, &mut world, at);
                    if record {
                        recorded(&mut bench);
                    }
                    let kicked = (0..800u64).find(|&i| {
                        hold(&mut bench, at, step, i, 1, turning);
                        bench.kicked().is_some()
                    });
                    let case = format!(
                        "water {water}, {height} up, step {step}, turning {turning}, record {record}"
                    );
                    let Some(kicked) = kicked else {
                        panic!("{case}: not kicked, level {}", bench.level(Check::Ground));
                    };
                    // The main rule flags a moving claim with nothing at all under it from the
                    // first; these weigh only after their grace.
                    let unheld = step == 0.0 || (!water && height < 0.6);
                    assert!(
                        !unheld || kicked >= 40,
                        "{case}: kicked in its grace, at {kicked}"
                    );
                    slowest = slowest.max(kicked);
                }
            }
        }
    }
    println!("unheld claims kicked by tick {slowest}");
}

/// A client on a block the server doesn't have, still, turning its head (a claim each tick): its
/// pongs `lag` ticks late, it hears the blocks under it that much after its first claim, and
/// falls. None of its claims is flagged, a second late or three.
#[test]
fn a_client_on_a_block_the_server_lacks_is_not_flagged_however_late_it_hears() {
    let Some(f) = fixture() else {
        return;
    };
    for lag in [0, 6, 20, 60] {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        // The block it stands on is at the floor's height, which the server has as air.
        let at = Vec3::new(20.5, f64::from(FLOOR) + 1.0, 10.5);
        let mut bench = Bench::new(f, &mut world, at);
        recorded(&mut bench);
        for i in 0..=lag {
            hold(&mut bench, at, 0.0, i, lag, true);
        }
        for i in 0..60 {
            bench.tick(0, 0.0, Claim::Honest, i);
            bench.hub.anticheat_ping();
        }
        let level = bench.level(Check::Ground);
        assert_eq!(
            (bench.kicked(), level),
            (None, 0.0),
            "lag {lag}: {}",
            bench.around()
        );
        assert!(bench.hub.guests[0].on_ground, "lag {lag}: landed");
    }
}

/// A client held a quarter block over the floor claiming the ground with every turn of its head,
/// its packets heard each tick or in bursts of a second's worth: the claims weigh as the server
/// ticks they cover, not by how many came, so the bursts take as long to the kick.
#[test]
fn claims_that_arrive_together_weigh_as_the_ticks_they_cover() {
    let Some(f) = fixture() else {
        return;
    };
    let at = Vec3::new(20.5, f64::from(FLOOR) + 0.25, 10.5);
    let kicked = |burst: u64| {
        let mut world = scene(f, Yard::Bare, &mut Rng::new(0));
        let mut bench = Bench::new(f, &mut world, at);
        recorded(&mut bench);
        let mut held = Vec::new();
        (0..2000u64).find(|&i| {
            let id = bench.hub.ticks as u32 as i32;
            held.extend([
                S::Pong(Ping { id }),
                S::MovePlayerRot(play::MovePlayerRot {
                    yaw: i as f32,
                    pitch: 0.0,
                    flags: 1,
                }),
                S::ClientTickEnd(Empty),
            ]);
            let heard = if (i + 1).is_multiple_of(burst) {
                std::mem::take(&mut held)
            } else {
                Vec::new()
            };
            bench.serve(heard);
            bench.hub.anticheat_ping();
            bench.kicked().is_some()
        })
    };
    let (steady, bursts) = (kicked(1), kicked(20));
    let (Some(steady), Some(bursts)) = (steady, bursts) else {
        panic!("kicked each tick at {steady:?}, in bursts at {bursts:?}");
    };
    assert!(
        bursts + 20 >= steady,
        "kicked each tick at {steady}, in bursts at {bursts}"
    );
}
