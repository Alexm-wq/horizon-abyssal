//! The `movement` check's rules ([`crate::lan::prediction::movement`]): each kind of client it is
//! for is kicked, at the default thresholds, and the same play done as vanilla does it counts
//! nothing. The honest fuzz (`fuzz::an_honest_client_is_never_flagged_wherever_it_goes`) holds its
//! level under 1 everywhere else.
use super::fuzz::{Cheat, FLOOR, Flight, Sim, Terrain, fixture, fly, room, scene};
use super::*;
use crate::lan::fuzz_rng::Rng;

/// The tick each `cheat` from tick 20 on in `sim` is kicked at by `movement` (None: never in 700
/// ticks), from a few starts: on the floor of a [`room`] at `in_room`, else anywhere.
fn kicked(sim: &mut Sim<'_>, seed: u64, cheat: Cheat, in_room: bool) -> Vec<Option<usize>> {
    kicked_or_counted(sim, seed, cheat, in_room)
        .into_iter()
        .map(|(kicked, _)| kicked)
        .collect()
}

/// [`kicked`], with the `movement` level each start came to.
fn kicked_or_counted(
    sim: &mut Sim<'_>,
    seed: u64,
    cheat: Cheat,
    in_room: bool,
) -> Vec<(Option<usize>, f32)> {
    let mut rng = Rng::new(seed);
    (0..3)
        .map(|_| {
            let at = if in_room {
                Vec3::new(rng.range(10.0, 36.0), f64::from(FLOOR), 4.0)
            } else {
                sim.place(&mut rng)
            };
            let flown = fly(sim, &mut rng, &Flight::of(at, 700, Some(cheat)));
            if flown.movement_kick.is_none() {
                println!(
                    "{cheat:?} from {at:?} not kicked: {:.1} across, movement {:.1} {:?}, {} over, prediction {:.1}, blatant {:.1}",
                    flown.across, flown.movement, flown.moves, flown.over, flown.prediction, flown.blatant
                );
            }
            (flown.movement_kick, flown.movement)
        })
        .collect()
}

/// Each start kicked within `ticks`; where `slow` ground holds the walk to a crawl or a stop
/// (cobwebs, berry bushes, powder snow, a wall, a full step a walk without a jump stands at), some
/// start counted.
fn kicked_where_it_got_anywhere(runs: &[(Option<usize>, f32)], ticks: usize, slow: bool) -> bool {
    if slow {
        runs.iter().any(|&(_, level)| level > 0.0)
    } else {
        runs.iter()
            .all(|&(kicked, _)| kicked.is_some_and(|k| k <= ticks))
    }
}

fn all_within(kicks: &[Option<usize>], ticks: usize) -> bool {
    kicks.iter().all(|k| k.is_some_and(|k| k <= ticks))
}

/// On the ground and in hops: a lie the blatant check's 0.25 blocks a tick doesn't reach, a speed
/// 15 to 20% above vanilla's, a sprint the server wasn't told of, and the hop that holds its jump
/// under a two-block ceiling. Each is kicked within 30 s of its start.
#[test]
fn speed_below_the_blatant_line_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    let mut open = Sim {
        f,
        world: room(f, "minecraft:stone", None),
    };
    let mut low = Sim {
        f,
        world: room(f, "minecraft:stone", Some(2)),
    };
    for (seed, cheat) in [
        Cheat::Speed(0.3),
        Cheat::Speed(0.42),
        Cheat::Boost(1.15, false),
        Cheat::Boost(1.2, true),
        Cheat::Sprint(false),
        Cheat::Sprint(true),
        Cheat::Hop,
    ]
    .into_iter()
    .enumerate()
    {
        let sim = if matches!(cheat, Cheat::Hop) {
            &mut low
        } else {
            &mut open
        };
        let kicks = kicked(sim, 0x5EED + seed as u64, cheat, true);
        println!("{cheat:?}: kicked at {kicks:?}");
        assert!(all_within(&kicks, 620), "{cheat:?}: {kicks:?}");
    }
}

/// The same lie where the ground slows or speeds a player: a quarter faster on ice, packed and
/// blue ice under a low ceiling, and on steps; twice as fast on soul sand, honey, slime, mud,
/// cobwebs and powder snow (their slowdown left out). Kicked within 35 s, and counted where the
/// ground holds it to a crawl.
#[test]
fn speed_on_slow_and_slippery_ground_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    for (t, terrain) in [
        Terrain::Ice,
        Terrain::Headhitter,
        Terrain::Soft,
        Terrain::Steps,
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = Rng::new(0x1CE + t as u64);
        let mut sim = Sim {
            f,
            world: scene(f, terrain, &mut rng),
        };
        let soft = terrain == Terrain::Soft;
        let times = if soft { 2.0 } else { 1.25 };
        for cheat in [Cheat::Boost(times, false), Cheat::Boost(times, true)] {
            let runs = kicked_or_counted(&mut sim, 0x1CE5 + t as u64, cheat, false);
            println!("{terrain:?}, {cheat:?}: kicked at, level {runs:?}");
            let slow = soft || terrain == Terrain::Steps;
            assert!(
                kicked_where_it_got_anywhere(&runs, 720, slow),
                "{terrain:?}, {cheat:?}: {runs:?}"
            );
        }
    }
}

/// A client that keeps its speed while the server has it eating, drinking, blocking or drawing
/// a bow, on every ground the no-slow cases walk: kicked within its first few uses, and counted
/// where the ground holds it to a crawl.
#[test]
fn no_slowdown_while_using_an_item_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    for (t, terrain) in [
        Terrain::Flat,
        Terrain::Ice,
        Terrain::Headhitter,
        Terrain::Steps,
        Terrain::Soft,
        Terrain::Climb,
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = Rng::new(0x4E4F + t as u64);
        let mut sim = Sim {
            f,
            world: scene(f, terrain, &mut rng),
        };
        let runs = kicked_or_counted(&mut sim, 0x4E4F5 + t as u64, Cheat::NoSlow, false);
        println!("{terrain:?}: no slowdown kicked at, level {runs:?}");
        let slow = matches!(terrain, Terrain::Soft | Terrain::Steps);
        assert!(
            kicked_where_it_got_anywhere(&runs, 400, slow),
            "{terrain:?}: {runs:?}"
        );
    }
}

/// A push the server sent: a client that takes it counts nothing, one that ignores it (an
/// anti-knockback) is counted on the tick it should have moved, held in a burst or not.
#[test]
fn an_ignored_push_is_counted_and_a_taken_one_is_not() {
    for burst in [None, Some((20, 35))] {
        let push = |taken| Push {
            tick: 25,
            velocity: [0.3, 0.42, -0.5],
            heard: true,
            excused: false,
            taken,
        };
        let run = || Run {
            burst,
            ..Run::walk()
        };
        let Some(taken) = steps_in(run(), |_, _, honest| honest, Some(push(true))) else {
            return;
        };
        let counted = |steps: &[Step]| {
            steps
                .iter()
                .map(|s| s.over.movement)
                .fold((0, 0.0), |(n, ahead), m| (n + m.pushes, ahead + m.ahead))
        };
        assert_eq!(counted(&taken), (0, 0.0), "taken, burst {burst:?}");
        let ignored = steps_in(run(), |_, _, honest| honest, Some(push(false))).unwrap();
        assert_eq!(counted(&ignored).0, 1, "ignored, burst {burst:?}");
        // A third of it (an anti-knockback at 30%) is too little; four fifths only logs; nearly
        // all of it is a client in step.
        for (share, counts, partial) in [(0.3, 1, 0), (0.8, 0, 1), (0.97, 0, 0)] {
            let cheat = |i: usize, before: Vec3, honest: Vec3| {
                if i == 25 {
                    let v = horizon_protocol::buf::LpVec3::quantize([0.3, 0.42, -0.5]);
                    let lost = 1.0 - share;
                    Vec3::new(
                        honest.x - v[0] * lost,
                        honest.y - v[1] * lost,
                        honest.z - v[2] * lost,
                    )
                } else {
                    let _ = before;
                    honest
                }
            };
            let steps = steps_in(run(), cheat, Some(push(true))).unwrap();
            let partials: u32 = steps.iter().map(|s| s.over.movement.partial).sum();
            assert_eq!(
                (counted(&steps).0, partials),
                (counts, partial),
                "{share} taken, burst {burst:?}"
            );
        }
    }
}

/// A mob's knockback the client handled before the ping of the tick that sent it: taken a tick
/// before the replay applies it counts nothing; ignored, it still counts.
#[test]
fn a_push_taken_a_tick_early_is_taken() {
    let push = |taken| Push {
        tick: 25,
        velocity: [0.3, 0.42, -0.5],
        heard: true,
        excused: false,
        taken,
    };
    let run = || Run {
        push_early: true,
        ..Run::walk()
    };
    let Some(early) = steps_in(run(), |_, _, honest| honest, Some(push(true))) else {
        return;
    };
    let pushes = |steps: &[Step]| -> (u32, u32) {
        steps.iter().fold((0, 0), |(n, partial), s| {
            (
                n + s.over.movement.pushes,
                partial + s.over.movement.partial,
            )
        })
    };
    assert_eq!(pushes(&early), (0, 0));
    let ignored = steps_in(run(), |_, _, honest| honest, Some(push(false))).unwrap();
    assert_eq!(pushes(&ignored).0, 1);
}

/// A push on a tick the client attacked: the attack's own slowdown cuts its speed across, which
/// isn't judged then, but a client that drops the lift still counts.
#[test]
fn a_push_on_an_attack_tick_is_judged_up() {
    let push = |taken| Push {
        tick: 25,
        velocity: [0.3, 0.42, -0.5],
        heard: true,
        excused: false,
        taken,
    };
    let run = || Run {
        attack_at: Some(25),
        ..Run::walk()
    };
    let pushes = |steps: &[Step]| steps.iter().map(|s| s.over.movement.pushes).sum::<u32>();
    let Some(taken) = steps_in(run(), |_, _, honest| honest, Some(push(true))) else {
        return;
    };
    assert_eq!(pushes(&taken), 0);
    let ignored = steps_in(run(), |_, _, honest| honest, Some(push(false))).unwrap();
    assert_eq!(pushes(&ignored), 1);
}

/// A tick on the ground that climbs a block (a step hack), where vanilla steps 0.6 at most: the
/// walk's own half-slab step counts nothing.
#[test]
fn a_step_higher_than_vanillas_is_counted() {
    let Some(honest) = steps_in(Run::walk(), |_, _, honest| honest, None) else {
        return;
    };
    assert!(
        honest.iter().all(|s| !s.over.movement.counted()),
        "honest walk"
    );
    let up = steps_in(
        Run::walk(),
        |i, _, honest| {
            if i >= 10 {
                Vec3::new(honest.x, honest.y + 1.0, honest.z)
            } else {
                honest
            }
        },
        None,
    )
    .unwrap();
    assert_eq!(
        up[10].over.movement.steps,
        1,
        "{:?}",
        up[10].played.describe()
    );
}

/// More than 25 client ticks with no position: vanilla's client sends one every 20 ticks however
/// still it stands, so only a client that holds its moves back (a blink) goes that long.
#[test]
fn ticks_with_no_position_for_longer_than_vanillas_reminder_are_counted() {
    let Some(f) = fixture() else {
        return;
    };
    let body = PlayerMotion::new(&f.motion, Vec3::new(0.5, f64::from(FLOOR), 0.5)).unwrap();
    for (sent_every, counted) in [(20, 0), (40, 2)] {
        let mut record = Record::default();
        record.teleported([0.5, f64::from(FLOOR), 0.5], false);
        let mut replay = Replay::new(&body, &record.take_restart().unwrap());
        let mut unsent = 0;
        for i in 1..=80u64 {
            record.pong(i, i);
            let position = (i % sent_every == 0).then_some([0.5, f64::from(FLOOR), 0.5]);
            record.moved(position, None, 1);
            record.tick_end(0, false);
            let over = replay
                .catch_up_with(&record, &body, 0.03, 0.25, |b, _, _| {
                    b.ground.on_ground = true;
                    Ok(())
                })
                .unwrap();
            unsent += over.movement.unsent;
        }
        assert_eq!(unsent, counted, "a position every {sent_every} ticks");
    }
}

/// A sprint told with the backward key held and not the forward one, which vanilla's client stops
/// before its tick moves: kicked within seconds. Sprinting forward is every honest flight's.
#[test]
fn a_backward_sprint_is_kicked() {
    let Some(f) = fixture() else {
        return;
    };
    let mut sim = Sim {
        f,
        world: room(f, "minecraft:stone", None),
    };
    let kicks = kicked(&mut sim, 31, Cheat::BackSprint, true);
    assert!(all_within(&kicks, 120), "{kicks:?}");
}

/// A step hack (step height 1.25) walking up a stair of twelve full blocks: every step counts, and
/// it is kicked before the top. The same stair walked with vanilla's step stops at the first.
#[test]
fn a_step_hack_counts_on_every_step_of_a_stair() {
    let Some(f) = fixture() else {
        return;
    };
    let mut world = room(f, "minecraft:stone", None);
    let stone = f.assets.registry.default_state("minecraft:stone").unwrap();
    let (ox, oz) = super::fuzz::origin();
    for step in 1..=12 {
        for x in 15..26 {
            for z in 10 + 2 * step..12 + 2 * step {
                for y in FLOOR..FLOOR + step {
                    world.set(x + ox, y, z + oz, stone).unwrap();
                }
            }
        }
    }
    let mut sim = Sim { f, world };
    let at = Vec3::new(20.5 + f64::from(ox), f64::from(FLOOR), 8.5 + f64::from(oz));
    let flown = fly(
        &mut sim,
        &mut Rng::new(3),
        &Flight::of(at, 200, Some(Cheat::StepUp(1.25))),
    );
    println!(
        "step hack: {} steps counted, up {:.1}, kicked at {:?}, movement {:.1}, {:?}",
        flown.moves.steps, flown.up, flown.movement_kick, flown.movement, flown.moves
    );
    assert!(flown.up >= 8.0, "it climbed {:.1}", flown.up);
    assert!(flown.moves.steps >= 8, "{} steps", flown.moves.steps);
    assert!(flown.movement_kick.is_some());
}
