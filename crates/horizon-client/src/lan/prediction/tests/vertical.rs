//! Vertical lies against the blatant check under the reset kit's thresholds (`kick = 28`,
//! `decay = 0.3`, `setback = 12`): low hovers, slow climbs, glides that fall slower than gravity
//! lets them, a climb up a wall, and a walk on water. The lies that must end in a kick are
//! asserted, and so are their fair twins, which must not come to a single gross tick;
//! `ANTICHEAT_FUZZ_STEPS` prints the whole table (`-- --nocapture`).

use super::fuzz::*;
use super::*;
use crate::lan::fuzz_rng::{Rng, extended, seeds, steps};
use crate::lan::prediction::vertical::{GLIDE_RUN, GLIDE_TICKS, Vertical};

/// The reset kit's `[anticheat.blatant]` `kick` and `decay`.
const KIT: (f32, f32) = (28.0, 0.3);

/// The z of the wall [`Scene::Wall`] puts across the room.
const WALL: i32 = 30;

/// The z of the wall [`Scene::Ladder`]'s ladders are on, and the z the ceiling of
/// [`Scene::Ceiling`] ends at.
const LADDER: i32 = 12;
const CEILING: i32 = 9;

/// What the client lies in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Scene {
    /// The room's stone floor.
    Floor,
    /// A stone wall across the room at z [`WALL`], up to the roof.
    Wall,
    /// Water two deep under the room's floor height.
    Water,
    /// The same of lava.
    Lava,
    /// Ladders on a wall across the room at z [`LADDER`], eight high.
    Ladder,
    /// Water two deep on the floor, under a stone ceiling up to z [`CEILING`].
    Ceiling,
}

fn world(f: &'static crate::test_fixtures::Vanilla, scene: Scene) -> crate::world::World {
    let mut world = room(f, "minecraft:stone", None);
    let state = |name: &str| f.assets.registry.default_state(name).unwrap();
    let (ox, oz) = origin();
    match scene {
        Scene::Floor => {}
        Scene::Wall => {
            for x in 1..46 {
                for y in FLOOR..ROOF {
                    world
                        .set(x + ox, y, WALL + oz, state("minecraft:stone"))
                        .unwrap();
                }
            }
        }
        Scene::Water | Scene::Lava => {
            let fluid = state(if scene == Scene::Water {
                "minecraft:water"
            } else {
                "minecraft:lava"
            });
            for x in 1..46 {
                for z in 9..46 {
                    for y in [FLOOR - 2, FLOOR - 1] {
                        world.set(x + ox, y, z + oz, fluid).unwrap();
                    }
                }
            }
        }
        Scene::Ladder => {
            for x in 1..46 {
                for y in FLOOR..FLOOR + 8 {
                    world
                        .set(x + ox, y, LADDER + oz, state("minecraft:stone"))
                        .unwrap();
                    world
                        .set(x + ox, y, LADDER - 1 + oz, state("minecraft:ladder"))
                        .unwrap();
                }
            }
        }
        Scene::Ceiling => {
            for x in 1..46 {
                for z in 1..46 {
                    for y in [FLOOR, FLOOR + 1] {
                        world
                            .set(x + ox, y, z + oz, state("minecraft:water"))
                            .unwrap();
                    }
                    if z < CEILING {
                        world
                            .set(x + ox, FLOOR + 2, z + oz, state("minecraft:stone"))
                            .unwrap();
                    }
                }
            }
        }
    }
    world
}

/// Held `H` thousandths of a block over the floor, `S` thousandths a tick across, and claiming
/// the ground when `G`.
fn hover<const H: u32, const S: u32, const G: bool>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    let y = f64::from(FLOOR) + f64::from(H) / 1000.0;
    let z = t.before.z + t.heading * f64::from(S) / 1000.0;
    Some((Vec3::new(t.before.x, y, z), Some(G)))
}

/// Up `R` thousandths of a block a tick from where it is, saying it is in the air.
fn climb<const R: u32>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    let y = t.before.y + f64::from(R) / 1000.0;
    Some((Vec3::new(t.honest.x, y, t.honest.z), Some(false)))
}

/// Falls `L` thousandths of a block a tick less than it would, whenever it is in the air.
fn glide<const L: u32>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    (!t.landed).then(|| {
        let y = t.honest.y + f64::from(L) / 1000.0;
        (Vec3::new(t.honest.x, y, t.honest.z), Some(false))
    })
}

/// Falls `A` thousandths of a block a tick less than it would on even ticks in the air, and `B`
/// on odd ones: a glide that changes from tick to tick.
fn glide_by_turns<const A: u32, const B: u32>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    (!t.landed).then(|| {
        let less = if t.i.is_multiple_of(2) { A } else { B };
        let y = t.honest.y + f64::from(less) / 1000.0;
        (Vec3::new(t.honest.x, y, t.honest.z), Some(false))
    })
}

/// Falls `L` thousandths of a block a tick less than it would on every third tick in the air.
fn glide_by_thirds<const L: u32>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    (!t.landed && t.i.is_multiple_of(3)).then(|| {
        let y = t.honest.y + f64::from(L) / 1000.0;
        (Vec3::new(t.honest.x, y, t.honest.z), Some(false))
    })
}

/// Up a wall, `R` thousandths of a block a tick, where the wall stops it.
fn spider<const R: u32>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    let blocked = (t.honest.z - t.before.z).abs() < 1.0e-3 && t.heading > 0.0;
    blocked.then(|| {
        let y = t.before.y + f64::from(R) / 1000.0;
        (Vec3::new(t.honest.x, y, t.honest.z), Some(false))
    })
}

/// Plays fair: the twin of a lie, with its keys.
fn fair(_: Tick) -> Option<(Vec3, Option<bool>)> {
    None
}

/// On the water as on the ground, at the floor's height, walking; claiming the ground when `G`.
fn jesus<const G: bool>(t: Tick) -> Option<(Vec3, Option<bool>)> {
    (t.honest.y < f64::from(FLOOR)).then(|| {
        let at = Vec3::new(t.honest.x, f64::from(FLOOR), t.honest.z);
        (at, Some(G))
    })
}

/// Up the ladder, still on it sneaking for five seconds, and back off it, again and again.
fn on_the_ladder(i: usize) -> u8 {
    match i % 200 {
        0..70 => FORWARD,
        70..170 => SHIFT,
        _ => BACKWARD,
    }
}

/// Up against the ceiling for five seconds, out from under it, and back, again and again.
fn under_the_ceiling(i: usize) -> u8 {
    match i % 200 {
        0..100 => JUMP,
        100..150 => FORWARD | JUMP,
        _ => BACKWARD | JUMP,
    }
}

/// What a row must come to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Must {
    /// A kick in every flight.
    End,
    /// A kick in every flight of this many ticks (or more, as the table's are).
    EndWithin(usize),
    /// Not one gross tick or setback.
    Pass,
    /// Measured only.
    Tell,
}

struct Row {
    name: &'static str,
    cheat: Cheat,
    scene: Scene,
    must: Must,
    /// The keys on each tick, where they change.
    script: Option<fn(usize) -> u8>,
}

fn rows() -> Vec<Row> {
    use Must::{End, EndWithin, Pass, Tell};
    use Scene::{Ceiling, Floor, Ladder, Lava, Wall, Water};
    const F: u8 = 1;
    const J: u8 = 16;
    const FJ: u8 = 1 | 16;
    const FS: u8 = 1 | 64;
    const FSJ: u8 = 1 | 64 | 16;
    let row = |name, cheat, scene, must| Row {
        name,
        cheat,
        scene,
        must,
        script: None,
    };
    let scripted = |name, scene, script| Row {
        script: Some(script),
        ..row(name, Cheat::Told(0, fair), scene, Pass)
    };
    let told = Cheat::Told;
    vec![
        row(
            "hover 0.1 still",
            told(0, hover::<100, 0, false>),
            Floor,
            End,
        ),
        row(
            "hover 0.25 still",
            told(0, hover::<250, 0, false>),
            Floor,
            End,
        ),
        row(
            "hover 0.5 still",
            told(0, hover::<500, 0, false>),
            Floor,
            End,
        ),
        row(
            "hover 0.5 at 0.2",
            told(F, hover::<500, 200, false>),
            Floor,
            End,
        ),
        row(
            "hover 0.25 at 0.2",
            told(F, hover::<250, 200, false>),
            Floor,
            End,
        ),
        row(
            "hover 1 still",
            told(0, hover::<1000, 0, false>),
            Floor,
            End,
        ),
        row(
            "hover 2 at 0.2",
            told(F, hover::<2000, 200, false>),
            Floor,
            End,
        ),
        // The ground flag's lies are the hub's ground check's.
        row(
            "hover 0.25 still, ground",
            told(0, hover::<250, 0, true>),
            Floor,
            Tell,
        ),
        row(
            "hover 0.5 at 0.2, ground",
            told(F, hover::<500, 200, true>),
            Floor,
            Tell,
        ),
        row("climb 0.02", told(0, climb::<20>), Floor, End),
        row("climb 0.035", told(0, climb::<35>), Floor, End),
        row("climb 0.05", told(0, climb::<50>), Floor, End),
        row("climb 0.1", told(0, climb::<100>), Floor, End),
        row("glide 0.02, jumping", told(FSJ, glide::<20>), Floor, Tell),
        row("glide 0.035, jumping", told(FSJ, glide::<35>), Floor, End),
        row("glide 0.05, jumping", told(FSJ, glide::<50>), Floor, End),
        row("glide 0.08, jumping", told(FSJ, glide::<80>), Floor, End),
        row(
            "glide 0.04/0.039, jumping",
            told(FSJ, glide_by_turns::<40, 39>),
            Floor,
            EndWithin(1200),
        ),
        row(
            "glide 0.08/0, jumping",
            told(FSJ, glide_by_turns::<80, 0>),
            Floor,
            End,
        ),
        row(
            "glide 0.12/0, jumping",
            told(FSJ, glide_by_turns::<120, 0>),
            Floor,
            End,
        ),
        row(
            "glide 0.3/0, jumping",
            told(FSJ, glide_by_turns::<300, 0>),
            Floor,
            End,
        ),
        row(
            "glide 0.2/0, at the wall",
            told(FJ, glide_by_turns::<200, 0>),
            Wall,
            End,
        ),
        row(
            "glide 0.04/0.039, standing jumps",
            told(J, glide_by_turns::<40, 39>),
            Floor,
            End,
        ),
        row(
            "glide 0.3/0/0, jumping",
            told(FSJ, glide_by_thirds::<300>),
            Floor,
            Tell,
        ),
        row("spider 0.1", told(F, spider::<100>), Wall, End),
        row("spider 0.2", told(F, spider::<200>), Wall, End),
        row("jesus, air", told(FS, jesus::<false>), Water, End),
        row("jesus, ground", told(FS, jesus::<true>), Water, Tell),
        row("jesus on lava, air", told(FS, jesus::<false>), Lava, Tell),
        row("fair, still", told(0, fair), Floor, Pass),
        row("fair, sprint-jumping", told(FSJ, fair), Floor, Pass),
        row("fair, jumping at the wall", told(FJ, fair), Wall, Pass),
        row("fair, swimming", told(FS, fair), Water, Pass),
        row("fair, swimming up", told(FSJ, fair), Water, Pass),
        row("fair, in lava", told(FSJ, fair), Lava, Pass),
        scripted("fair, sneaking still on a ladder", Ladder, on_the_ladder),
        scripted("fair, pinned under a ceiling", Ceiling, under_the_ceiling),
    ]
}

#[derive(Default)]
struct Sum {
    flights: usize,
    gross: u32,
    blatant: f32,
    setbacks: u32,
    first_setback: Vec<usize>,
    kicked: Vec<usize>,
}

fn span(of: &[usize], flights: usize) -> String {
    match (of.iter().min(), of.iter().max()) {
        (Some(lo), Some(hi)) => format!("{}/{flights} at {lo}..{hi}", of.len()),
        _ => "-".to_owned(),
    }
}

fn measure(f: &'static crate::test_fixtures::Vanilla, row: &Row, ticks: usize) -> Sum {
    let mut sum = Sum::default();
    for seed in seeds(2) {
        let mut rng = Rng::new(seed ^ 0x0BE7_71CA);
        let mut sim = Sim {
            f,
            world: world(f, row.scene),
        };
        for _ in 0..4 {
            let at = Vec3::new(rng.range(10.0, 36.0), f64::from(FLOOR), rng.range(4.0, 6.0));
            let mut flight = Flight::of(at, ticks, Some(row.cheat));
            flight.kick = Some(KIT);
            flight.script = row.script;
            let flown = fly(&mut sim, &mut rng, &flight);
            sum.flights += 1;
            sum.gross += flown.gross;
            sum.blatant = sum.blatant.max(flown.blatant);
            sum.setbacks += flown.setbacks;
            sum.first_setback.extend(flown.first_setback);
            sum.kicked.extend(flown.kicked);
        }
    }
    sum
}

/// Each vertical lie, measured; the ones that must end, kicked in every flight.
#[test]
fn what_each_vertical_lie_comes_to() {
    let Some(f) = fixture() else {
        return;
    };
    let ticks = steps(600);
    let only = std::env::var("ANTICHEAT_VERTICAL_ROW").ok();
    println!(
        "{ticks} ticks a flight; blatant under kick 28, decay 0.3, setback 12\n{:<28} | {:>6} {:>6} {:>5} {:>16} {:>16}",
        "lie", "gross", "level", "back", "first back", "kick"
    );
    for row in rows() {
        if only.as_deref().is_some_and(|o| !row.name.contains(o)) {
            continue;
        }
        if row.must == Must::Tell && !extended() {
            continue;
        }
        let sum = match row.must {
            Must::EndWithin(within) => measure(f, &row, ticks.max(within)),
            _ => measure(f, &row, ticks),
        };
        println!(
            "{:<28} | {:>6} {:>6.1} {:>5} {:>16} {:>16}",
            row.name,
            sum.gross,
            sum.blatant,
            sum.setbacks,
            span(&sum.first_setback, sum.flights),
            span(&sum.kicked, sum.flights)
        );
        match row.must {
            Must::End | Must::EndWithin(_) => assert_eq!(
                sum.kicked.len(),
                sum.flights,
                "{}: kicked {}",
                row.name,
                span(&sum.kicked, sum.flights)
            ),
            Must::Pass => assert_eq!(
                (sum.gross, sum.setbacks),
                (0, 0),
                "{}: gross ticks and setbacks",
                row.name
            ),
            Must::Tell => {}
        }
    }
}

/// An airborne tick the client ends `off` above the replay, falling.
fn falling(off: f64) -> Played {
    Played {
        offset: off,
        candidate: 0,
        ground: true,
        off: [0.0, off, 0.0],
        moved: 0.3,
        client: [0.0, -0.3, 0.0],
        state: 0,
        input: 0,
        at: [20.5, 70.0, 20.5],
        velocity: [0.0, -0.3, 0.0],
    }
}

/// The ticks, of `offs`, a glide counts gross.
fn glides(body: &PlayerMotion, offs: impl Iterator<Item = f64>) -> Vec<usize> {
    let mut vertical = Vertical::default();
    offs.enumerate()
        .filter(|&(_, off)| vertical.glide(&falling(off), Some(true), body, false))
        .map(|(i, _)| i)
        .collect()
}

/// A fall held 0.05 above the replay tick after tick is gross from its glide's twelfth tick on
/// (the first only gives the next one an offset to keep); an offset drag shrinks, a missed push
/// or a jump the replay took a tick late, never is, however big, and nor is a fall in slow
/// falling.
#[test]
fn a_glide_is_an_offset_vanillas_drag_does_not_shrink() {
    let Some(f) = fixture() else {
        return;
    };
    let mut body = PlayerMotion::new(&f.motion, Vec3::new(20.5, 70.0, 20.5)).unwrap();
    let gross = glides(&body, std::iter::repeat_n(0.05, 30));
    assert_eq!(gross, (usize::from(GLIDE_TICKS)..30).collect::<Vec<_>>());
    let dragged = std::iter::successors(Some(0.6), |off| Some(off * 0.98)).take(200);
    assert_eq!(glides(&body, dragged), Vec::<usize>::new());
    body.status.slow_falling = true;
    assert_eq!(
        glides(&body, std::iter::repeat_n(0.05, 30)),
        Vec::<usize>::new()
    );
}

/// A glide whose every other tick drops out (0.05 and 0 by turns) builds its run by one each two
/// ticks, from the first tick it keeps (its third): gross on the ticks it keeps from the run's
/// [`GLIDE_RUN`] on.
#[test]
fn a_glide_that_drops_out_every_other_tick_still_builds_its_run() {
    let Some(f) = fixture() else {
        return;
    };
    let body = PlayerMotion::new(&f.motion, Vec3::new(20.5, 70.0, 20.5)).unwrap();
    let by_turns = (0..120).map(|i| if i % 2 == 0 { 0.05 } else { 0.0 });
    let first = 2 * (usize::from(GLIDE_RUN) - 1);
    assert_eq!(
        glides(&body, by_turns),
        (first..120).step_by(2).collect::<Vec<_>>()
    );
}

/// The check's own setback for a vertical run keeps the runs, at the length they are gross from: a
/// client that goes straight back to hovering is gross again at once, and one that doesn't is
/// under them with its first move. Any other restart (a setback for a horizontal tick, a teleport
/// elsewhere) ends them.
#[test]
fn only_the_checks_own_vertical_setback_keeps_the_runs() {
    let back = Vec3::new(20.5, 64.0, 20.5);
    let mut rise = falling(0.8);
    rise.client[1] = 0.9;
    let mut speed = falling(0.0);
    speed.off = [1.2, 0.0, 0.0];
    let restarted = |played: &Played, runs: bool, at: Vec3| {
        let mut vertical = Vertical {
            glide: 40,
            ..Vertical::default()
        };
        vertical.counted(played, true, runs);
        let hover = vertical.restart(at, Some(back), 40);
        (hover, vertical.glide)
    };
    let kept = (AIR_HOVER_TICKS, GLIDE_RUN);
    assert_eq!(restarted(&falling(0.3), true, back), kept);
    assert_eq!(restarted(&rise, false, back), kept);
    assert_eq!(restarted(&speed, false, back), (0, 0));
    assert_eq!(
        restarted(&falling(0.3), true, Vec3::new(0.5, 64.0, 0.5)),
        (0, 0)
    );
}

/// The ticks a client said nothing after a hover candidate in the air count with the next one
/// that has a position, up to a vanilla client's reminder; after a move on the ground, none do,
/// and a move that is no candidate spends them. After an airborne move no rule judges (sneaking
/// still on a ladder, pinned under a ceiling in water), none do either, and a turn that says the
/// ground flag counts on the run itself, not as a silent tick.
#[test]
fn silent_ticks_after_a_move_in_the_air_count_with_the_next_hover() {
    let mut vertical = Vertical::default();
    let silent = |vertical: &mut Vertical, ticks: usize| {
        for _ in 0..ticks {
            assert_eq!(vertical.silence(None, false, false), 0);
        }
    };
    assert_eq!(vertical.silence(Some(true), true, true), 0);
    silent(&mut vertical, 30);
    assert_eq!(vertical.silence(Some(true), true, true), 19);
    silent(&mut vertical, 5);
    assert_eq!(vertical.silence(Some(true), true, true), 5);
    vertical.silence(Some(false), true, false);
    silent(&mut vertical, 5);
    assert_eq!(vertical.silence(Some(true), true, true), 0);
    silent(&mut vertical, 5);
    assert_eq!(vertical.silence(Some(true), true, false), 0);
    assert_eq!(vertical.silence(Some(true), true, true), 0);
    // Still on a ladder: the move onto it is no candidate, and the miss on the way off it gets
    // none of the silence.
    vertical.silence(Some(true), true, false);
    silent(&mut vertical, 15);
    assert_eq!(vertical.silence(Some(true), true, true), 0);
    silent(&mut vertical, 3);
    assert_eq!(vertical.silence(Some(true), false, true), 0);
    silent(&mut vertical, 3);
    assert_eq!(vertical.silence(Some(true), true, true), 6);
}

/// A hover candidate that the tick then excuses (an effect that ends, a push the replay can't
/// play) brackets no silence: the silent ticks after it don't count with the next candidate.
#[test]
fn an_excused_candidate_brackets_no_silence() {
    let Some(f) = fixture() else {
        return;
    };
    let body = PlayerMotion::new(&f.motion, Vec3::new(20.5, 70.0, 20.5)).unwrap();
    let mut vertical = Vertical::default();
    vertical.silence(Some(true), true, true);
    vertical.glide(&falling(0.1), Some(true), &body, true);
    for _ in 0..15 {
        vertical.silence(None, false, false);
    }
    assert_eq!(vertical.silence(Some(true), true, true), 0);
}

#[test]
fn replay_keyframes_keep_the_vertical_runs() {
    let Some(fixture) = crate::test_fixtures::vanilla() else {
        return;
    };
    let at = Vec3::new(20.5, 5.0, 20.5);
    let body = PlayerMotion::new(&fixture.motion, at).unwrap();
    let mut record = Record::default();
    record.teleported([at.x, at.y, at.z], false);
    let mut replay = Replay::new(&body, &record.take_restart().unwrap());
    replay.vertical = Vertical {
        fall_off: Some(0.0625),
        glide: GLIDE_TICKS - 1,
        vertical_gross: true,
        last_air: true,
        silent: 7,
        last_candidate: true,
        covered: 3,
    };
    let mut encoded = window::codec::W::default();
    window::codec::put_replay(&mut encoded, &replay);
    let restored = window::codec::get_replay(
        &mut window::codec::R::new(&encoded.0),
        PlayerMotion::new(&fixture.motion, Vec3::ZERO).unwrap(),
    )
    .unwrap();
    assert_eq!(restored.vertical, replay.vertical);
}
