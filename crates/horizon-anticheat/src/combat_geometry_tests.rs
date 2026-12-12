//! Reach, wall and aim against a vanilla client's view, played over a network.
//!
//! The simulation plays a server and one attacker's client tick by tick. The server moves a target
//! (a strafing, circling or knocked-back player, a wandering mob, a ridden horse), records its box
//! each tick, sends its path every `UPDATE_INTERVAL` ticks and a ping after each tick. The client
//! hears them over a link with latency, jitter, loss (a TCP resend) and stalls, answers each ping,
//! shows the target as vanilla's `SteppedInterpolationHandler` plays it back, and attacks from its
//! eyes when the box it shows is within its reach. The server hears the pongs, the attacks and the
//! tick ends over a link of its own, and judges each attack as the hub does. The honest client's
//! reach is vanilla's 3; a cheat's is more.

use super::*;
use crate::{Check, Config, Player};
use std::collections::VecDeque;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

fn player_box(feet: Vec3, width: f64, height: f64) -> Hitbox {
    let h = width / 2.0;
    Hitbox::new(
        [feet[0] - h, feet[1], feet[2] - h],
        [feet[0] + h, feet[1] + height, feet[2] + h],
    )
}

// ---- Unit rules -------------------------------------------------------------------------------

#[test]
fn a_box_is_reached_from_its_nearest_point() {
    let b = player_box([0.0, 64.0, 0.0], 0.6, 1.8);
    assert_eq!(b.distance([0.0, 65.0, 0.0]), 0.0);
    assert!((b.distance([3.3, 65.62, 0.0]) - 3.0).abs() < 1e-9);
    // Above the head: straight down to its top.
    assert!((b.distance([0.0, 68.8, 0.0]) - 3.0).abs() < 1e-9);
}

#[test]
fn the_window_follows_the_last_answered_ping() {
    // Heard up to tick 100, showing 3 behind: back by the slack too.
    assert_eq!(
        window(Some(100), 105, 3),
        (100 - 3 - SLACK_TICKS, 100 + SLACK_TICKS)
    );
    // No answer (no record): all of it.
    let oldest = 205 - (KEPT_TICKS - SLACK_TICKS);
    assert_eq!(window(None, 205, 3), (oldest, 205));
    // One so old the history doesn't reach back: the oldest kept, never all of it.
    assert_eq!(window(Some(120), 205, 3), (oldest, oldest));
}

/// A move of up to 64 blocks the client slides the target along (`handleEntityPositionSync`); a
/// longer one it snaps to.
#[test]
fn a_track_sweeps_each_tick_to_the_next_but_not_across_a_snap() {
    let mut t = Track::default();
    t.record(10, player_box([0.0, 64.0, 0.0], 0.6, 1.8));
    t.record(11, player_box([1.0, 64.0, 0.0], 0.6, 1.8));
    t.record(12, player_box([50.0, 64.0, 0.0], 0.6, 1.8));
    t.record(13, player_box([150.0, 64.0, 0.0], 0.6, 1.8));
    let swept = t.swept(11, 11);
    // The tick before the window and the one in it, as one box.
    assert_eq!(swept.len(), 1);
    assert!((swept[0].min[0] + 0.3).abs() < 1e-9 && (swept[0].max[0] - 1.3).abs() < 1e-9);
    let slide = t.swept(12, 12);
    assert_eq!(slide.len(), 1, "49 blocks: slid along");
    assert!(slide[0].distance([25.0, 65.0, 0.0]) == 0.0);
    let snap = t.swept(13, 13);
    assert_eq!(snap.len(), 2, "100 blocks: both ends, nothing between");
    assert!(snap.iter().all(|b| b.distance([100.0, 65.0, 0.0]) > 40.0));
    // Nothing recorded yet for the window: nothing to judge.
    assert!(t.swept(0, 5).is_empty());
}

#[test]
fn a_track_grows_each_box_to_the_size_it_had_around_the_window() {
    let mut t = Track::default();
    // Crouching a few ticks before: the client may still show the taller box.
    t.record(10, player_box([0.0, 64.0, 0.0], 0.6, 1.8));
    t.record(11, player_box([0.0, 64.0, 0.0], 0.6, 1.5));
    t.record(12, player_box([0.0, 64.0, 0.0], 0.6, 1.5));
    let swept = t.swept(12, 12);
    assert!(swept.iter().all(|b| (b.max[1] - 65.8).abs() < 1e-9));
}

#[test]
fn a_shrunken_range_is_held_while_the_client_may_not_know() {
    let mut s = State::default();
    assert_eq!(s.range(5.0, 100), 5.0);
    // Creative to survival: 5 is held for a while.
    assert_eq!(s.range(3.0, 150), 5.0);
    assert_eq!(s.range(3.0, 200), 5.0);
    assert_eq!(s.range(3.0, 201), 3.0);
    assert_eq!(s.range(3.0, 500), 3.0);
}

#[test]
fn reach_tiers() {
    let c = crate::ReachConfig::default();
    assert_eq!(judge_reach(3.0, 3.0, &c), Reach::Fine);
    assert_eq!(judge_reach(3.05, 3.0, &c), Reach::Fine);
    assert!(matches!(judge_reach(3.3, 3.0, &c), Reach::Subtle(_)));
    assert!(matches!(judge_reach(3.6, 3.0, &c), Reach::Blatant(_, w) if (w - 1.2).abs() < 1e-5));
    assert!(matches!(judge_reach(9.0, 3.0, &c), Reach::Blatant(_, 5.0)));
    assert_eq!(judge_reach(f64::NAN, 3.0, &c), Reach::Fine);
}

/// A world of cells: full blocks at `solid`, those in `changed` sent lately.
fn cells<'a>(solid: &'a [[i32; 3]], changed: &'a [[i32; 3]]) -> impl FnMut([i32; 3]) -> Cell + 'a {
    move |c| {
        if changed.contains(&c) {
            Cell::Changed
        } else if solid.contains(&c) {
            Cell::Solid
        } else {
            Cell::Open
        }
    }
}

/// One pair of eyes and boxes.
fn one(eyes: &[Vec3], boxes: &[Hitbox]) -> Vec<Pair> {
    vec![Pair {
        eyes: eyes.to_vec(),
        boxes: boxes.to_vec(),
    }]
}

fn wall_x(x: i32) -> Vec<[i32; 3]> {
    let mut v = Vec::new();
    for y in 60..72 {
        for z in -6..6 {
            v.push([x, y, z]);
        }
    }
    v
}

#[test]
fn a_wall_between_blocks_the_sight_and_a_gap_or_a_corner_does_not() {
    let eye = [[0.5, 65.62, 0.5]];
    let target = [player_box([3.5, 64.0, 0.5], 0.6, 1.8)];
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&[], &[])),
        Sight::Clear
    );
    let wall = wall_x(2);
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&wall, &[])),
        Sight::Blocked
    );
    // Two blocks thick: still blocked.
    let thick: Vec<_> = wall.iter().copied().chain(wall_x(1)).collect();
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&thick, &[])),
        Sight::Blocked
    );
    // A block of it sent lately: the client may not have had it.
    let hole = [[2, 65, 0]];
    let rest: Vec<_> = wall.iter().copied().filter(|c| *c != hole[0]).collect();
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&wall, &hole)),
        Sight::Changed
    );
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&rest, &[])),
        Sight::Clear
    );
    // A wall that ends where the target's box still peeks out past its end.
    let short: Vec<_> = wall.iter().copied().filter(|c| c[2] <= 0).collect();
    let beside = [player_box([3.5, 64.0, 1.2], 0.6, 1.8)];
    assert_eq!(
        sight(&one(&eye, &beside), &mut cells(&short, &[])),
        Sight::Clear
    );
}

#[test]
fn the_eyes_block_and_the_targets_own_do_not_count() {
    // Eyes in a block (a crawl, a glitch) and a mob half in a wall.
    let eye = [[0.5, 65.62, 0.5]];
    let target = [player_box([2.2, 64.0, 0.5], 0.6, 1.8)];
    let blocks = [[0, 65, 0], [2, 64, 0], [2, 65, 0]];
    assert_eq!(
        sight(&one(&eye, &target), &mut cells(&blocks, &[])),
        Sight::Clear
    );
}

#[test]
fn a_look_points_at_a_box_or_says_how_far_off_it_is() {
    let eye = [[0.0, 65.62, 0.0]];
    // Yaw 0 looks along +z.
    let target = [player_box([0.0, 64.0, 3.0], 0.6, 1.8)];
    let a = aim(&eye, &target, look(0.0, 0.0), 0.0);
    assert!(a.hits);
    let behind = aim(&eye, &target, look(180.0, 0.0), 0.0);
    assert!(!behind.hits && behind.off > 140.0, "{behind:?}");
    let aside = aim(&eye, &target, look(-30.0, 0.0), 0.0);
    assert!(
        !aside.hits && aside.off > 15.0 && aside.off < 30.0,
        "{aside:?}"
    );
    // Straight at the middle: the look from the eyes to it.
    let middle = look(0.0, 13.5);
    assert!(
        off_center(eye[0], target[0], middle) < 1.0,
        "{}",
        off_center(eye[0], target[0], middle)
    );
}

#[test]
fn attacks_get_the_look_of_their_ticks_end_whichever_comes_first() {
    let judged = || Judged {
        pairs: one(&[[0.0; 3]], &[player_box([0.0, 0.0, 2.0], 0.6, 1.8)]),
    };
    // The game judges before the tick ends.
    let mut s = State::default();
    s.heard(7, (1, 5), 5);
    assert_eq!(s.to_judge(7, 5), Some((1, 5)));
    assert!(s.judged(7, judged()).is_empty());
    let ready = s.tick_end(Some(4), Some((10.0, 5.0)));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].look, Some(((10.0, 5.0), None)));
    // The tick ends first.
    s.heard(8, (2, 6), 6);
    assert!(s.tick_end(Some(5), Some((20.0, 0.0))).is_empty());
    let ready = s.judged(8, judged());
    assert_eq!(ready[0].look, Some(((20.0, 0.0), Some((10.0, 5.0)))));
    // An attack the game never judged goes once stale.
    s.heard(9, (3, 6), 6);
    assert_eq!(s.to_judge(9, 6 + STALE + 1), None);
}

#[test]
fn a_backlog_puts_the_client_further_behind_for_a_while() {
    let mut lag = Lag::default();
    for t in 0..20 {
        lag.client_tick(Some(t));
    }
    let steady = lag.behind(Some(19));
    assert_eq!(
        steady, UPDATE_INTERVAL,
        "caught up after the join's backlog"
    );
    // Twelve ticks heard at once after a stall.
    // Heard of before the tick's pick: all of them still to play.
    assert!(
        lag.behind(Some(31)) >= steady + 12,
        "{} {}",
        lag.behind(Some(31)),
        steady
    );
    lag.client_tick(Some(31));
    assert!(
        lag.behind(Some(31)) >= steady + 10,
        "{} {}",
        lag.behind(Some(31)),
        steady
    );
    for t in 32..60 {
        lag.client_tick(Some(t));
    }
    assert_eq!(lag.behind(Some(59)), steady);
}

// ---- The simulation ---------------------------------------------------------------------------

/// One direction of a connection: in order, each packet `one_way` ms late, give or take `jitter`,
/// a lost one resent (late by a resend timeout, and those behind it with it), now and then a
/// stall that holds everything back.
struct Link {
    one_way: f64,
    jitter: f64,
    loss: f64,
    stall: f64,
    last: f64,
}

impl Link {
    fn arrival(&mut self, sent: f64, rng: &mut Rng) -> f64 {
        let mut delay = self.one_way + rng.range(-self.jitter, self.jitter);
        if rng.chance(self.loss) {
            delay += 200.0 + 2.0 * self.one_way;
        }
        if rng.chance(self.stall) {
            delay += rng.range(150.0, 900.0);
        }
        let at = (sent + delay.max(1.0)).max(self.last);
        self.last = at;
        at
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Down {
    /// The path since the last update: the positions of these ticks.
    Path(u64, Vec3),
    Ping(u64),
}

#[derive(Clone, Copy, Debug)]
enum Up {
    Pong(u64),
    /// From these feet: the move before the attack put the server's copy there.
    Attack(Vec3, f64, f64),
    TickEnd((f32, f32)),
}

/// `SteppedInterpolationHandler` with one step a server tick.
#[derive(Default)]
struct Shown {
    pos: Vec3,
    /// The server tick `pos` is from, between two steps' ticks when it is between them.
    tick: f64,
    end: (f64, Vec3),
    last_step: (f64, Vec3),
    steps: VecDeque<(f64, Vec3)>,
    current: f64,
    remaining: f64,
    speed: f64,
    /// `LinearInterpolationHandler(3)` (boats, minecarts): toward the newest position only, in 3
    /// ticks, never falling behind it.
    linear: bool,
}

impl Shown {
    fn new(tick: f64, at: Vec3) -> Self {
        Self {
            pos: at,
            tick,
            end: (tick, at),
            last_step: (tick, at),
            speed: 1.0,
            ..Self::default()
        }
    }
    /// `startInterpolating` with a stepped path.
    fn path(&mut self, steps: &[(f64, Vec3)]) {
        if self.linear {
            self.end = *steps.last().unwrap();
            self.remaining = UPDATE_INTERVAL as f64;
            return;
        }
        if self.steps.is_empty() {
            self.last_step = (self.tick, self.pos);
            self.current = 1.0;
        }
        for &s in steps {
            self.steps.push_back(s);
            self.remaining += 1.0;
        }
        self.end = *steps.last().unwrap();
    }
    /// `doInterpolate`, once a client tick, while there is something to play.
    fn tick(&mut self) {
        if self.linear {
            if self.remaining >= 1.0 {
                let a = 1.0 / self.remaining;
                self.tick += (self.end.0 - self.tick) * a;
                self.pos = std::array::from_fn(|i| self.pos[i] + (self.end.1[i] - self.pos[i]) * a);
                self.remaining -= 1.0;
            }
            return;
        }
        if self.steps.is_empty() {
            return;
        }
        let mut target = self.end;
        while let Some(&step) = self.steps.front() {
            if self.current < 1.0 {
                let a = self.current;
                let (t0, p0) = self.last_step;
                target = (
                    t0 + (step.0 - t0) * a,
                    std::array::from_fn(|i| p0[i] + (step.1[i] - p0[i]) * a),
                );
                break;
            }
            self.current -= 1.0;
            self.last_step = step;
            self.steps.pop_front();
        }
        (self.tick, self.pos) = target;
        let n = UPDATE_INTERVAL as f64;
        let wanted = (self.remaining / n).max(1.0);
        self.speed += (wanted - self.speed) / n;
        let ticks = if self.speed < self.remaining {
            self.speed
        } else {
            self.speed = 1.0;
            self.remaining
        };
        self.current += ticks;
        self.remaining -= ticks;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Motion {
    /// A player strafing left and right, closing in and backing off.
    Strafe,
    /// Circling the attacker.
    Circle,
    /// A mob wandering.
    Wander,
    /// On a horse, fast.
    Ridden,
    /// An enderman teleporting 9 to 13 blocks across the attacker every 2 seconds: the client
    /// slides it past.
    Hop,
}

struct Scenario {
    seed: u64,
    latency_ms: f64,
    motion: Motion,
    /// The attacker rides a boat or minecart it doesn't steer: its client plays it back
    /// linearly, late too.
    passenger: bool,
    /// The reach the client attacks from.
    reach: f64,
    /// The client attacks without turning to the target.
    no_turn: bool,
    ticks: u64,
    /// Where the fight is.
    origin: Vec3,
}

#[derive(Debug, Default)]
struct Outcome {
    attacks: u32,
    subtle: u32,
    blatant: u32,
    max_over: f64,
    first_flag: Option<u64>,
    kick: Option<u64>,
    aim_blatant: u32,
    aim_subtle: u32,
    /// Attacks whose shown tick fell outside their window.
    outside: u32,
    /// The most the shown tick was behind, and ahead of, the last tick the client answered for.
    lag_max: f64,
    ahead_max: f64,
    /// The most the shown tick was behind by more than the estimate.
    excess_max: f64,
    /// The least and most the shown tick was behind the estimate without its interval.
    rel: (f64, f64),
}

fn target_size(motion: Motion) -> (f64, f64) {
    match motion {
        Motion::Wander => (0.6, 1.95),
        Motion::Ridden => (1.3964844, 1.6 + 1.8),
        Motion::Hop => (0.6, 2.9),
        _ => (0.6, 1.8),
    }
}

fn play(s: &Scenario) -> Outcome {
    let mut rng = Rng(s.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x5DEE_CE66);
    let jitter = s.latency_ms * rng.range(0.1, 0.5) / 2.0;
    let mut down = Link {
        one_way: s.latency_ms / 2.0,
        jitter,
        loss: rng.range(0.0, 0.02),
        stall: rng.range(0.0, 0.004),
        last: 0.0,
    };
    let mut up = Link {
        one_way: s.latency_ms / 2.0,
        jitter,
        loss: rng.range(0.0, 0.02),
        stall: rng.range(0.0, 0.004),
        last: 0.0,
    };
    let phase = rng.range(1.0, 49.0);
    let (width, height) = target_size(s.motion);
    let config = Config::default();
    const TARGET: i32 = 1;
    const SELF: i32 = 2;

    // The server.
    let mut tracks = Tracks::default();
    let mut state = State::default();
    let mut player = Player::default();
    let mut seen: Option<u64> = None;
    let o = s.origin;
    let mut target: Vec3 = [o[0], o[1] + 64.0, o[2] + 2.5];
    let mut velocity = [0.0f64; 3];
    let mut boat: Vec3 = [o[0], o[1] + 64.0, o[2]];
    let mut strafe = 1.0;
    let mut path: Vec<(u64, Vec3)> = Vec::new();
    let mut own_path: Vec<(u64, Vec3)> = Vec::new();
    let mut inbox: VecDeque<(f64, Up)> = VecDeque::new();

    // The client.
    let mut outbox: VecDeque<(f64, Down)> = VecDeque::new();
    let mut shown: Option<Shown> = None;
    let mut shown_self: Option<Shown> = None;
    let mut me: Vec3 = [o[0], o[1] + 64.0, o[2]];
    let mut look = (0.0f32, 0.0f32);
    let mut cooldown = 0u32;
    let mut frozen_until = 0.0f64;
    let mut missed = 0u32;

    let mut out = Outcome {
        rel: (f64::INFINITY, f64::NEG_INFINITY),
        ..Outcome::default()
    };
    for tick in 1..=s.ticks {
        let now = tick as f64 * 50.0;
        // The server hears what came in since its last tick, in order.
        while inbox.front().is_some_and(|(at, _)| *at <= now) {
            let (_, packet) = inbox.pop_front().unwrap();
            match packet {
                Up::Pong(t) => seen = Some(seen.map_or(t, |s| s.max(t))),
                Up::Attack(feet, shown_tick, remaining) => {
                    out.attacks += 1;
                    let behind = state.lag.behind(seen);
                    let w = window(seen, tick, behind);
                    // How the window sits around the tick the client showed.
                    let seen_now = seen.unwrap_or(0) as f64;
                    out.lag_max = out.lag_max.max(seen_now - shown_tick);
                    out.excess_max = out.excess_max.max(seen_now - shown_tick - behind as f64);
                    // Where the shown tick sits against the estimate without its interval.
                    let estimate = behind as f64 - UPDATE_INTERVAL as f64;
                    let rel = seen_now - shown_tick - estimate;
                    out.rel = (out.rel.0.min(rel), out.rel.1.max(rel));
                    out.ahead_max = out.ahead_max.max(shown_tick - seen_now);
                    if shown_tick < w.0 as f64 - 1.0 || shown_tick > w.1 as f64 {
                        out.outside += 1;
                        if std::env::var_os("GEOMETRY_SIM_DEBUG").is_some() {
                            println!(
                                "outside: tick {tick} seen {seen:?} shown {shown_tick:.2} window {w:?} behind {behind} client remaining {remaining:.2} lag {:?}",
                                state.lag
                            );
                        }
                    }
                    state.heard(TARGET, w, tick);
                    let w = state.to_judge(TARGET, tick).unwrap();
                    let feet = if s.passenger {
                        let at = own_path.last().unwrap().1;
                        [at[0], at[1] + 0.5, at[2]]
                    } else {
                        feet
                    };
                    let own = tracks
                        .get(SELF)
                        .filter(|_| s.passenger)
                        .map(|t| (t, state.lag.behind(seen)));
                    let pairs = tracks.get(TARGET).map_or_else(Vec::new, |t| {
                        pairs(w, t, own, &[feet], &eye_heights(1.62, 1.8), 0.3, 1.8)
                    });
                    if pairs.is_empty() {
                        state.forget(TARGET);
                        continue;
                    }
                    let d = reach_pairs(&pairs);
                    let range = state.range(3.0, tick);
                    match judge_reach(d, range, &config.reach) {
                        Reach::Fine => {}
                        Reach::Subtle(over) => {
                            out.subtle += 1;
                            out.max_over = out.max_over.max(over);
                        }
                        Reach::Blatant(over, weight) => {
                            out.blatant += 1;
                            out.max_over = out.max_over.max(over);
                            out.first_flag.get_or_insert(tick);
                            let v = player.flag(&config, Check::Reach, weight, tick);
                            if v.kick && out.kick.is_none() {
                                out.kick = Some(tick);
                            }
                        }
                    }
                    for h in state.judged(TARGET, Judged { pairs }) {
                        judge_aim(&h, &mut out);
                    }
                }
                Up::TickEnd(l) => {
                    for h in state.tick_end(seen, Some(l)) {
                        judge_aim(&h, &mut out);
                    }
                }
            }
        }
        // The server's tick: the target moves.
        let toward = [me[0] - target[0], 0.0, me[2] - target[2]];
        let dist = (toward[0] * toward[0] + toward[2] * toward[2])
            .sqrt()
            .max(1e-6);
        let (ux, uz) = (toward[0] / dist, toward[2] / dist);
        match s.motion {
            Motion::Strafe => {
                if rng.chance(0.08) {
                    strafe = -strafe;
                }
                let close = if dist > 2.6 {
                    0.12
                } else if dist < 1.6 {
                    -0.12
                } else {
                    0.0
                };
                target[0] += -uz * 0.28 * strafe + ux * close;
                target[2] += ux * 0.28 * strafe + uz * close;
            }
            Motion::Circle => {
                let a = (target[2] - me[2]).atan2(target[0] - me[0]) + 0.12;
                target = [me[0] + 2.4 * a.cos(), o[1] + 64.0, me[2] + 2.4 * a.sin()];
            }
            Motion::Wander => {
                if dist > 2.5 {
                    target[0] += ux * 0.23;
                    target[2] += uz * 0.23;
                } else {
                    target[0] += rng.range(-0.15, 0.15);
                    target[2] += rng.range(-0.15, 0.15);
                }
            }
            Motion::Ridden => {
                let a = tick as f64 * 0.05;
                target = [me[0] + 3.5 * a.cos(), o[1] + 64.0, me[2] + 3.5 * a.sin()];
            }
            Motion::Hop => {
                if tick % 40 == 39 {
                    // Through the attacker and on, passing up to a block or two beside it.
                    let (far, side) = (rng.range(6.0, 10.0), rng.range(-2.0, 2.0));
                    target[0] = me[0] + ux * far - uz * side;
                    target[2] = me[2] + uz * far + ux * side;
                }
            }
        }
        // Knockback from the hits it took, and gravity back to the ground.
        for i in 0..3 {
            target[i] += velocity[i];
        }
        velocity[0] *= 0.6;
        velocity[2] *= 0.6;
        velocity[1] = if target[1] > o[1] + 64.0 {
            velocity[1] - 0.08
        } else {
            0.0
        };
        target[1] = target[1].max(o[1] + 64.0);
        if rng.chance(0.03) {
            // A hit landed: knocked away from the attacker.
            velocity = [-ux * 0.4, 0.36, -uz * 0.4];
        }
        if s.passenger {
            boat[0] += 0.3 * (tick as f64 * 0.02).cos();
            boat[2] += 0.3 * (tick as f64 * 0.02).sin();
            own_path.push((tick, boat));
            tracks.record(tick, SELF, player_box(boat, 0.6, 1.8));
        }
        tracks.record(tick, TARGET, player_box(target, width, height));
        path.push((tick, target));
        if tick % UPDATE_INTERVAL == 0 || tick == 1 {
            let from = path.len().saturating_sub(UPDATE_INTERVAL as usize);
            for &(t, p) in &path[from..] {
                outbox.push_back((down.arrival(now, &mut rng), Down::Path(t, p)));
            }
            if s.passenger {
                let from = own_path.len().saturating_sub(UPDATE_INTERVAL as usize);
                for &(t, p) in &own_path[from..] {
                    // The boat's path, sent as the rider's, marked by a tick far off.
                    outbox.push_back((down.arrival(now, &mut rng), Down::Path(t + (1 << 40), p)));
                }
            }
        }
        outbox.push_back((down.arrival(now, &mut rng), Down::Ping(tick)));

        // The client's tick, a little after the server's; now and then a frame holds it back.
        let at = now + phase;
        if at < frozen_until {
            missed += 1;
            continue;
        }
        if rng.chance(0.002) {
            frozen_until = at + rng.range(100.0, 600.0);
        }
        // After a hitch, `Minecraft.runTick` catches up with up to 10 ticks in one frame, having
        // handled the packets once before them.
        let catch_up = (missed + 1).min(10);
        missed = 0;
        // `runAllTasks`: everything that came in, in order.
        let mut steps: Vec<(f64, Vec3)> = Vec::new();
        let mut own_steps: Vec<(f64, Vec3)> = Vec::new();
        while outbox.front().is_some_and(|(t, _)| *t <= at) {
            match outbox.pop_front().unwrap().1 {
                Down::Path(t, p) if t >= 1 << 40 => own_steps.push(((t - (1 << 40)) as f64, p)),
                Down::Path(t, p) => steps.push((t as f64, p)),
                Down::Ping(t) => inbox.push_back((up.arrival(at, &mut rng), Up::Pong(t))),
            }
        }
        if !steps.is_empty() {
            match shown.as_mut() {
                Some(sh) => sh.path(&steps),
                None => {
                    let (t, p) = *steps.last().unwrap();
                    shown = Some(Shown::new(t, p));
                }
            }
        }
        if !own_steps.is_empty() {
            match shown_self.as_mut() {
                Some(sh) => sh.path(&own_steps),
                None => {
                    let (t, p) = *own_steps.last().unwrap();
                    shown_self = Some(Shown {
                        linear: true,
                        ..Shown::new(t, p)
                    });
                }
            }
        }
        for _ in 0..catch_up {
            let Some(sh) = shown.as_ref() else {
                break;
            };
            // The attacker: its own moves (a passenger: where its client shows the boat).
            if s.passenger {
                if let Some(b) = shown_self.as_ref() {
                    me = [b.pos[0], b.pos[1] + 0.5, b.pos[2]];
                }
            } else {
                let tx = sh.pos[0] - me[0];
                let tz = sh.pos[2] - me[2];
                let d = (tx * tx + tz * tz).sqrt().max(1e-6);
                // Fighting near the edge of its reach.
                let gap = player_box(sh.pos, width, height).distance([me[0], me[1] + 1.62, me[2]]);
                let step = if gap > s.reach - 0.05 {
                    0.2
                } else if gap < s.reach - 0.6 {
                    -0.2
                } else {
                    0.0
                };
                me[0] += tx / d * step + rng.range(-0.05, 0.05);
                me[2] += tz / d * step + rng.range(-0.05, 0.05);
            }
            // `pick(1.0F)` from the eyes, then `handleKeybinds`.
            let shown_box = player_box(sh.pos, width, height);
            let eye = [me[0], me[1] + 1.62, me[2]];
            let distance = shown_box.distance(eye);
            cooldown = cooldown.saturating_sub(1);
            let attacked = distance <= s.reach && cooldown == 0 && rng.chance(0.5);
            if attacked {
                cooldown = 2;
                inbox.push_back((
                    up.arrival(at, &mut rng),
                    Up::Attack(me, sh.tick, sh.remaining),
                ));
                if !s.no_turn {
                    // A point of the box the look's line meets within the reach.
                    let mut p = shown_box.center();
                    for _ in 0..8 {
                        let q: Vec3 =
                            std::array::from_fn(|i| rng.range(shown_box.min[i], shown_box.max[i]));
                        let d: Vec3 = std::array::from_fn(|i| q[i] - eye[i]);
                        if shown_box.clip(eye, d).is_some_and(|t| {
                            t * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= s.reach
                        }) {
                            p = q;
                            break;
                        }
                    }
                    let d: Vec3 = std::array::from_fn(|i| p[i] - eye[i]);
                    let yaw = (-d[0].atan2(d[2])).to_degrees() as f32;
                    let pitch =
                        (-(d[1]).atan2((d[0] * d[0] + d[2] * d[2]).sqrt())).to_degrees() as f32;
                    look = (yaw, pitch);
                }
            } else if s.no_turn {
                // Looking away from the target.
                let d = [sh.pos[0] - me[0], sh.pos[2] - me[2]];
                look = (((-d[0].atan2(d[1])).to_degrees() + 150.0) as f32, 0.0);
            }
            // The entities' tick: the shown target steps along its path.
            if let Some(sh) = shown.as_mut() {
                sh.tick();
            }
            if let Some(sh) = shown_self.as_mut() {
                sh.tick();
            }
            inbox.push_back((up.arrival(at, &mut rng), Up::TickEnd(look)));
        }
    }
    out
}

fn judge_aim(h: &Heard, out: &mut Outcome) {
    let (Some((at, previous)), Some(j)) = (h.look, h.judged.as_ref()) else {
        return;
    };
    let a = aim_looks(&j.pairs, at, previous, 0.3);
    if !a.hits {
        if a.off > crate::AimConfig::default().angle {
            out.aim_blatant += 1;
        } else {
            out.aim_subtle += 1;
        }
    }
}

/// Ticks a scenario plays: `GEOMETRY_SIM_TICKS`, else few enough to keep `cargo test` fast.
fn sim_ticks() -> u64 {
    std::env::var("GEOMETRY_SIM_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_200)
}

fn sim_seeds() -> u64 {
    std::env::var("GEOMETRY_SIM_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6)
}

const LATENCIES: [f64; 7] = [20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0];
/// The world's middle and its far corner (the border is at 29,999,984).
const ORIGINS: [Vec3; 2] = [[0.0; 3], [29_999_980.0, 0.0, -29_999_980.0]];
const MOTIONS: [Motion; 5] = [
    Motion::Strafe,
    Motion::Circle,
    Motion::Wander,
    Motion::Ridden,
    Motion::Hop,
];

#[test]
fn an_honest_client_is_never_flagged_at_any_latency() {
    let mut total = Outcome {
        rel: (f64::INFINITY, f64::NEG_INFINITY),
        ..Outcome::default()
    };
    let mut failed = Vec::new();
    for (seed, origin) in (1..=sim_seeds()).flat_map(|s| ORIGINS.map(|o| (s, o))) {
        for latency_ms in LATENCIES {
            for motion in MOTIONS {
                for passenger in [false, true] {
                    let s = Scenario {
                        seed: seed * 1000
                            + latency_ms as u64
                            + 7 * motion as u64
                            + passenger as u64,
                        latency_ms,
                        motion,
                        passenger,
                        reach: 3.0,
                        no_turn: false,
                        ticks: sim_ticks(),
                        origin,
                    };
                    let o = play(&s);
                    if !(o.blatant == 0
                        && o.subtle == 0
                        && o.aim_blatant == 0
                        && o.aim_subtle == 0
                        && o.outside == 0)
                    {
                        failed.push(format!(
                            "seed {seed} at {origin:?}, {latency_ms} ms, {motion:?}, passenger {passenger}: {o:?}"
                        ));
                    }
                    total.attacks += o.attacks;
                    total.lag_max = total.lag_max.max(o.lag_max);
                    total.ahead_max = total.ahead_max.max(o.ahead_max);
                    total.excess_max = total.excess_max.max(o.excess_max);
                    total.rel = (total.rel.0.min(o.rel.0), total.rel.1.max(o.rel.1));
                }
            }
        }
    }
    println!("{total:?}");
    assert!(
        failed.is_empty(),
        "{} of them:\n{}",
        failed.len(),
        failed.join("\n")
    );
    assert!(total.attacks > 1000, "{total:?}");
}

/// A client attacking from past vanilla's 3 blocks, near the edge of its own reach, at a
/// strafing player: from 4.5 on it is kicked, from 4 flagged, at every latency. (Less is logged
/// when the client showed the target no nearer at any tick it may have been showing.)
#[test]
fn a_reach_cheat_is_flagged_and_kicked() {
    for (reach, kicked) in [(4.0, false), (4.5, true), (5.0, true), (6.0, true)] {
        for latency_ms in LATENCIES {
            let s = Scenario {
                seed: 4,
                latency_ms,
                motion: Motion::Strafe,
                passenger: false,
                reach,
                no_turn: false,
                ticks: 2_400,
                origin: [0.0; 3],
            };
            let o = play(&s);
            assert!(
                o.first_flag.is_some(),
                "reach {reach}, {latency_ms} ms: {o:?}"
            );
            assert!(
                !kicked || o.kick.is_some(),
                "reach {reach}, {latency_ms} ms: {o:?}"
            );
        }
    }
}

#[test]
fn an_attack_without_turning_to_the_target_is_flagged() {
    let s = Scenario {
        seed: 5,
        latency_ms: 150.0,
        motion: Motion::Strafe,
        passenger: false,
        reach: 3.0,
        no_turn: true,
        ticks: 1_200,
        origin: [0.0; 3],
    };
    let o = play(&s);
    assert!(o.aim_blatant > 0 && o.blatant == 0, "{o:?}");
}

/// Prints how soon each cheat is flagged and kicked (`cargo test -- --ignored --nocapture`).
#[test]
#[ignore = "manual"]
fn reach_cheat_table() {
    for reach in [3.2, 3.4, 3.6, 4.0, 4.5, 5.0, 6.0] {
        for latency_ms in LATENCIES {
            let mut row = Vec::new();
            for seed in 1..=8 {
                let s = Scenario {
                    seed,
                    latency_ms,
                    motion: MOTIONS[seed as usize % 4],
                    passenger: false,
                    reach,
                    no_turn: false,
                    ticks: 6_000,
                    origin: [0.0; 3],
                };
                let o = play(&s);
                row.push(format!(
                    "{}/{}",
                    o.first_flag.map_or("-".into(), |t| t.to_string()),
                    o.kick.map_or("-".into(), |t| t.to_string())
                ));
            }
            println!(
                "reach {reach} {latency_ms} ms: flag/kick ticks {}",
                row.join(" ")
            );
        }
    }
}

/// A driver's server seat is where its last server tick put it; a move since has carried the
/// client's seat on with the vehicle, and turned it with the vehicle.
#[test]
fn a_driver_is_judged_from_its_seat_on_the_vehicles_last_move_too() {
    let seat = Some(Seat {
        vehicle: [10.0, 64.0, 0.0],
        yaw: 0.0,
        feet: [10.0, 64.8, 0.0],
    });
    assert_eq!(
        driver_feet([10.0, 64.8, 0.0], seat, Some(([13.5, 64.0, 0.0], 0.0))),
        vec![[10.0, 64.8, 0.0], [13.5, 64.8, 0.0]]
    );
    assert_eq!(
        driver_feet([10.0, 64.8, 0.0], seat, Some(([10.0, 64.0, 0.0], 0.0))),
        vec![[10.0, 64.8, 0.0]],
        "not moved since"
    );
    // Half a block forward (+z at yaw 0); turned to face west (yaw 90, -x), then about.
    let camel = Some(Seat {
        vehicle: [0.0, 64.0, 0.0],
        yaw: 0.0,
        feet: [0.0, 65.0, 0.5],
    });
    let west = driver_feet([0.0, 65.0, 0.5], camel, Some(([0.0, 64.0, 0.0], 90.0)));
    let about = driver_feet([0.0, 65.0, 0.5], camel, Some(([0.0, 64.0, 0.0], 180.0)));
    let near = |a: Vec3, b: Vec3| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-9);
    assert!(near(west[1], [-0.5, 65.0, 0.0]), "{west:?}");
    assert!(near(about[1], [0.0, 65.0, -0.5]), "{about:?}");
}

/// On foot every eye goes with every box, at most one box for each of the window's runs; a
/// passenger's eyes over a run go only with the target's boxes over that run.
#[test]
fn a_long_window_is_judged_in_a_few_runs() {
    let mut target = Track::default();
    let mut own = Track::default();
    for t in 0..=80 {
        target.record(t, player_box([t as f64 * 0.5, 64.0, 0.0], 0.6, 1.8));
        own.record(t, player_box([t as f64 * 0.5, 64.0, 30.0], 0.6, 1.8));
    }
    assert_eq!(runs((3, 80)).len(), 8);
    assert_eq!(runs((5, 5)), vec![(5, 5)]);
    let foot = pairs((3, 80), &target, None, &[[0.0; 3]], &[1.62], 0.3, 1.8);
    assert_eq!(foot.len(), 1);
    assert!(foot[0].boxes.len() <= 8, "{}", foot[0].boxes.len());
    let riding = pairs(
        (3, 80),
        &target,
        Some((&own, 0)),
        &[[0.0; 3]],
        &[1.62],
        0.3,
        1.8,
    );
    assert_eq!(riding.len(), 8);
    for p in &riding {
        // 30 blocks off to the side throughout: never nearer than that to its own run's boxes.
        assert!(reach(&p.eyes, &p.boxes) > 29.0);
        // The run's eyes are as far along as its boxes.
        let (e, b) = (p.eyes[0][0], p.boxes[0].center()[0]);
        assert!((e - b).abs() < 6.0, "{e} {b}");
    }
    // The target shown up to 20 ticks further behind: each run also goes with the two before it.
    let lagged = pairs(
        (3, 80),
        &target,
        Some((&own, 20)),
        &[[0.0; 3]],
        &[1.62],
        0.3,
        1.8,
    );
    let last = lagged.last().unwrap();
    assert!(last.boxes[0].min[0] <= 0.5 * 58.0, "{:?}", last.boxes[0]);
}

/// Past the lines one attack may cost, with none clear, the sight is not judged.
#[test]
fn too_many_blocked_lines_leave_the_sight_unjudged() {
    // In stone: every line goes through the core of the block next to the eyes.
    let eyes: Vec<Vec3> = (0..40)
        .map(|i| [0.5, 65.3 + i as f64 * 0.01, 0.5])
        .collect();
    let boxes: Vec<Hitbox> = (0..8)
        .map(|i| player_box([6.5, 64.0, -3.0 + i as f64 * 0.8], 0.6, 1.8))
        .collect();
    let mut stone = |_| Cell::Solid;
    assert_eq!(sight(&one(&eyes, &boxes), &mut stone), Sight::Unjudged);
    assert_eq!(
        sight(&one(&eyes[..2], &boxes[..2]), &mut stone),
        Sight::Blocked
    );
}

/// A small player's eyes: its scale from its box, its crouch and stand from that.
#[test]
fn a_scaled_players_eye_heights_are_scaled() {
    assert_eq!(eye_heights(1.62, 1.8), vec![1.62, 1.27]);
    let half = eye_heights(0.81, 0.9);
    assert!(half.iter().any(|h| (h - 0.635).abs() < 1e-9), "{half:?}");
    let swim = eye_heights(0.4, 0.6);
    assert!(swim.iter().any(|h| (h - 1.62).abs() < 1e-9), "{swim:?}");
}

/// More attacks at once than are held: the game then has attacks the checks never heard of.
#[test]
fn attacks_past_those_held_are_known_of() {
    let mut s = State::default();
    for _ in 0..HELD {
        s.heard(7, (1, 5), 5);
    }
    assert!(!s.overflowed(5));
    s.heard(7, (1, 5), 5);
    assert!(s.overflowed(5));
    assert!(!s.overflowed(5 + STALE + 1));
}

/// A rider drives once the server took its move; off and on again (or onto another vehicle), it
/// drives only after a move there.
#[test]
fn a_mount_or_a_dismount_forgets_the_moves_made() {
    let mut s = State::default();
    s.rides(Some(5));
    s.drove = Some((5, 100));
    assert!(s.drives(5, 110));
    s.rides(Some(5));
    assert!(s.drives(5, 110), "still on it");
    s.rides(None);
    s.rides(Some(5));
    assert!(!s.drives(5, 110), "back on it, no move since");
    assert!(!s.drives(5, 100 + DROVE_KEPT + 1));
}

/// A target strafing round a passenger at sprint speed (0.28 a tick on a circle of radius `r`
/// about `centre`), shown up to 20 ticks behind: each of the target's runs keeps a box of its own,
/// so no box fills in the inside of the curve.
#[test]
fn a_curving_target_keeps_a_box_for_each_run() {
    let judged = |r: f64, centre: [f64; 2]| {
        let mut target = Track::default();
        let mut own = Track::default();
        for t in 0..=140u64 {
            let a = (t as f64 - 100.0) * 0.28 / r;
            let at = [centre[0] + r * a.cos(), 64.0, centre[1] + r * a.sin()];
            target.record(t, player_box(at, 0.6, 1.8));
            own.record(t, player_box([0.0, 64.0, 0.0], 0.6, 1.8));
        }
        let p = pairs(
            (100, 129),
            &target,
            Some((&own, 20)),
            &[],
            &[1.62],
            0.3,
            1.8,
        );
        reach_pairs(&p)
    };
    // Never nearer than 3.78 to the eyes over the window: flagged (one box over the whole curve
    // came within 0.01).
    let far = judged(4.0, [0.75, 0.5]);
    assert!((3.5..=3.78).contains(&far), "{far}");
    // Within 3.0 all along: fine.
    let near = judged(3.3, [0.0, 0.0]);
    assert!(near <= 3.0, "{near}");
}
