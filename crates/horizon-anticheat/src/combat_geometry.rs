//! Combat geometry (docs/anticheat.md): whether an attack could reach its target, see it, and point
//! at it, against where the server had the target while the attacker's client was showing it.
//!
//! Vanilla 26.3's client picks its target in `Minecraft.tick` (`pick(1.0F)`), just before
//! `handleKeybinds` sends ServerboundAttackPacket, and only after its own movement packet of the
//! tick before: the attacker's position on the server when the attack is heard is the one its
//! client picked from. The pick (`Player.raycastHitResult`) runs from the eyes along the look,
//! stops at the first block outline, and finds an entity box within the attack range in front of
//! that block. What the client shows of another entity follows the path the server sent it
//! (`SteppedInterpolationHandler`): the client plays the server's positions back, a few ticks late,
//! faster while it has a backlog. So the box it hit lies on the path the server's own box took
//! between ticks the client had heard of. The server pings at the end of each tick and the client
//! answers in order (`Hub::anticheat_ping`), so the last answer before an attack says which ticks
//! those were.
//!
//! Each server tick the hub records every box near a player ([`Tracks`]). An attack is judged
//! against the boxes of its target over the ticks the client could have been showing
//! ([`window`]), each swept to the next one, as large as the box was over that time:
//! - reach: the eyes no nearer than the attack range to any of them;
//! - sight: every line from the eyes to them through a block that has a full collision box and
//!   that the server sent before the client's window (a block placed or broken later the client
//!   may not have had);
//! - aim: the look sent at the end of the attack's client tick misses all of them.
//!
//! The checks are written from vanilla 26.3's own rules, never from another anticheat's code.

use std::collections::{HashMap, VecDeque};

pub type Vec3 = [f64; 3];

/// An axis-aligned box, like vanilla's `AABB`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hitbox {
    pub min: Vec3,
    pub max: Vec3,
}

impl Hitbox {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// The box both boxes fit in.
    pub fn union(self, other: Self) -> Self {
        Self {
            min: std::array::from_fn(|i| self.min[i].min(other.min[i])),
            max: std::array::from_fn(|i| self.max[i].max(other.max[i])),
        }
    }

    pub fn inflate(self, by: f64) -> Self {
        Self {
            min: self.min.map(|v| v - by),
            max: self.max.map(|v| v + by),
        }
    }

    pub fn center(self) -> Vec3 {
        std::array::from_fn(|i| (self.min[i] + self.max[i]) / 2.0)
    }

    /// The distance from `p` to the box (0 inside), as `AABB.distanceToSqr`'s root.
    pub fn distance(self, p: Vec3) -> f64 {
        let d: [f64; 3] = std::array::from_fn(|i| p[i] - p[i].clamp(self.min[i], self.max[i]));
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }

    /// Where the line from `from` along `dir` enters the box, as a multiple of `dir` from 0 up;
    /// 0 when it starts inside.
    pub fn clip(self, from: Vec3, dir: Vec3) -> Option<f64> {
        let (mut near, mut far) = (0.0f64, f64::INFINITY);
        for i in 0..3 {
            if dir[i].abs() < 1e-12 {
                if from[i] < self.min[i] || from[i] > self.max[i] {
                    return None;
                }
                continue;
            }
            let (a, b) = (
                (self.min[i] - from[i]) / dir[i],
                (self.max[i] - from[i]) / dir[i],
            );
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if near > far {
                return None;
            }
        }
        Some(near)
    }

    /// The [`SAMPLE_POINTS`] points a line from the eyes is tried to: the middle, the corners and
    /// the faces' middles, a hair inside so a line along a block's edge still counts.
    fn sample_points(self) -> impl Iterator<Item = Vec3> {
        let lo = self.min.map(|v| v + EDGE);
        let hi = self.max.map(|v| v - EDGE);
        let mid = self.center();
        let pick = move |c: [u8; 3]| -> Vec3 {
            std::array::from_fn(|i| match c[i] {
                0 => lo[i].min(mid[i]),
                1 => mid[i],
                _ => hi[i].max(mid[i]),
            })
        };
        // The middle first: it is the one most often in sight.
        let corners = (0..8u8).map(|n| [(n & 1) * 2, ((n >> 1) & 1) * 2, ((n >> 2) & 1) * 2]);
        let faces = [
            [0, 1, 1],
            [2, 1, 1],
            [1, 0, 1],
            [1, 2, 1],
            [1, 1, 0],
            [1, 1, 2],
        ];
        std::iter::once([1, 1, 1])
            .chain(faces)
            .chain(corners)
            .map(pick)
    }
}

/// The points of a box lines are tried to ([`Hitbox::sample_points`]).
const SAMPLE_POINTS: usize = 15;

/// How far inside its box a line is aimed, and how much smaller than a whole block a block it
/// crosses is taken: lines that only graze an edge are in sight.
const EDGE: f64 = 0.05;

/// Server ticks of boxes kept for each entity: the longest window ([`window`]) with room.
pub const KEPT_TICKS: u64 = 80;

/// The most ticks a vanilla client lags behind a position it heard of, before a backlog: it plays
/// an entity's path back `EntityType.updateInterval` ticks late, 3 for mobs (2 for players,
/// mannequins and allays: 3 is the longer).
pub const UPDATE_INTERVAL: u64 = 3;

/// Ticks added to either end of a window: a path reaches the client before the ping of its tick,
/// and the client shows a point between two ticks.
pub const SLACK_TICKS: u64 = 3;

/// A step longer than this between two ticks the client snaps to, showing no box between the two
/// ends (`ClientPacketListener.handleEntityPositionSync`: a move over 64 blocks is too big to
/// interpolate; a shorter one, a teleport's too, slides along). 64 from where the client shows the
/// target, which may be a few ticks behind: 8 more.
const TELEPORT: f64 = 72.0;

#[derive(Clone, Copy, Debug)]
struct Sample {
    tick: u64,
    hitbox: Hitbox,
}

/// One entity's boxes, the last [`KEPT_TICKS`] server ticks.
#[derive(Clone, Debug, Default)]
pub struct Track {
    samples: VecDeque<Sample>,
}

impl Track {
    pub fn record(&mut self, tick: u64, hitbox: Hitbox) {
        match self.samples.back_mut() {
            Some(last) if last.tick == tick => last.hitbox = hitbox,
            Some(last) if last.tick > tick => {
                // A clock that went back (a restarted hub): start again.
                self.samples.clear();
                self.samples.push_back(Sample { tick, hitbox });
            }
            _ => self.samples.push_back(Sample { tick, hitbox }),
        }
        while self
            .samples
            .front()
            .is_some_and(|s| s.tick + KEPT_TICKS < tick)
        {
            self.samples.pop_front();
        }
    }

    pub fn latest(&self) -> Option<(u64, Hitbox)> {
        self.samples.back().map(|s| (s.tick, s.hitbox))
    }

    /// The boxes the client may have shown while it had heard of server ticks `from` to `to`:
    /// each recorded box in that time with the one before it, each swept to the next, and each as
    /// wide and as tall as the box got around then (a pose or a size reaches the client sooner
    /// than the path it is played along). Empty when none was recorded then.
    pub fn swept(&self, from: u64, to: u64) -> Vec<Hitbox> {
        let boxes = self.grown(from, to);
        if boxes.len() == 1 {
            return boxes;
        }
        let mut out = Vec::with_capacity(boxes.len());
        for pair in boxes.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if distance(a.center(), b.center()) <= TELEPORT {
                out.push(a.union(b));
            } else {
                out.extend([a, b]);
            }
        }
        out
    }

    /// [`Track::swept`] in one box for each stretch between moves the client snaps to.
    pub fn hull(&self, from: u64, to: u64) -> Vec<Hitbox> {
        let mut out: Vec<Hitbox> = Vec::new();
        let mut last: Option<Hitbox> = None;
        for b in self.grown(from, to) {
            match (out.last_mut(), last) {
                (Some(run), Some(l)) if distance(l.center(), b.center()) <= TELEPORT => {
                    *run = run.union(b);
                }
                _ => out.push(b),
            }
            last = Some(b);
        }
        out
    }

    /// The recorded boxes from the one before `from` to `to`, each grown to the size around them.
    fn grown(&self, from: u64, to: u64) -> Vec<Hitbox> {
        let s = &self.samples;
        let start = s.partition_point(|x| x.tick < from);
        let end = s.partition_point(|x| x.tick <= to);
        let first = start.saturating_sub(1);
        if first >= end {
            return Vec::new();
        }
        // The largest size around the window.
        let (lo, hi) = (from.saturating_sub(20), to + SLACK_TICKS);
        let mut size = [0.0f64; 3];
        for x in s.iter().filter(|x| x.tick >= lo && x.tick <= hi) {
            for (i, v) in size.iter_mut().enumerate() {
                *v = v.max(x.hitbox.max[i] - x.hitbox.min[i]);
            }
        }
        let grown = |b: Hitbox| {
            let c = b.center();
            let half = |i: usize| size[i].max(b.max[i] - b.min[i]) / 2.0;
            Hitbox::new(
                [c[0] - half(0), b.min[1], c[2] - half(2)],
                [
                    c[0] + half(0),
                    b.min[1] + size[1].max(b.max[1] - b.min[1]),
                    c[2] + half(2),
                ],
            )
        };
        s.range(first..end).map(|x| grown(x.hitbox)).collect()
    }
}

/// The boxes of the entities near players, by entity id.
#[derive(Clone, Debug, Default)]
pub struct Tracks {
    tracks: HashMap<i32, Track>,
    pruned: u64,
}

impl Tracks {
    pub fn record(&mut self, tick: u64, id: i32, hitbox: Hitbox) {
        self.tracks.entry(id).or_default().record(tick, hitbox);
    }

    /// Drops the tracks recorded nothing for in [`KEPT_TICKS`], once a second.
    pub fn prune(&mut self, tick: u64) {
        if tick < self.pruned + 20 {
            return;
        }
        self.pruned = tick;
        self.tracks
            .retain(|_, t| t.latest().is_some_and(|(at, _)| at + KEPT_TICKS >= tick));
    }

    pub fn get(&self, id: i32) -> Option<&Track> {
        self.tracks.get(&id)
    }

    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }
}

/// Server ticks a block change is remembered for.
pub const CHANGES_KEPT: u64 = 100;
/// Most changes remembered: past it, every block counts as changed until they age out.
const CHANGES_MAX: usize = 200_000;

/// The blocks the server sent players lately, by the tick it sent them.
#[derive(Clone, Debug, Default)]
pub struct Changes {
    blocks: HashMap<[i32; 3], u64>,
    order: VecDeque<(u64, [i32; 3])>,
    columns: HashMap<(i32, i32), u64>,
    column_order: VecDeque<(u64, (i32, i32))>,
    /// Too many changes to remember: every block counts as changed up to this tick.
    flooded: u64,
}

impl Changes {
    pub fn changed(&mut self, tick: u64, pos: [i32; 3]) {
        if self.order.len() >= CHANGES_MAX {
            self.flooded = tick + CHANGES_KEPT;
            return;
        }
        self.blocks.insert(pos, tick);
        self.order.push_back((tick, pos));
    }

    /// A whole column was sent again (`World::edit_runs`).
    pub fn column_changed(&mut self, tick: u64, column: (i32, i32)) {
        self.columns.insert(column, tick);
        self.column_order.push_back((tick, column));
    }

    pub fn expire(&mut self, tick: u64) {
        let old = |at: u64| at + CHANGES_KEPT < tick;
        while let Some(&(at, pos)) = self.order.front().filter(|(at, _)| old(*at)) {
            self.order.pop_front();
            if self.blocks.get(&pos) == Some(&at) {
                self.blocks.remove(&pos);
            }
        }
        while let Some(&(at, c)) = self.column_order.front().filter(|(at, _)| old(*at)) {
            self.column_order.pop_front();
            if self.columns.get(&c) == Some(&at) {
                self.columns.remove(&c);
            }
        }
    }

    /// Whether the block at `pos` was sent at tick `since` or later (or may have been).
    pub fn since(&self, pos: [i32; 3], since: u64) -> bool {
        (self.flooded > 0 && self.flooded >= since)
            || self.blocks.get(&pos).is_some_and(|&at| at >= since)
            || self
                .columns
                .get(&(pos[0] >> 4, pos[2] >> 4))
                .is_some_and(|&at| at >= since)
    }
}

/// The server's side of the checks: the boxes and the block changes.
#[derive(Clone, Debug, Default)]
pub struct World {
    pub tracks: Tracks,
    pub changes: Changes,
}

/// How far behind the ticks it has heard of a client shows other entities: vanilla's
/// `SteppedInterpolationHandler` played over the ticks the client heard of in each of its own,
/// as one entity's path, with the update interval at most. A client that hears of several ticks at
/// once plays them back over several of its own, a little faster.
#[derive(Clone, Debug)]
pub struct Lag {
    seen: Option<u64>,
    /// `InterpolationData.remainingTicks` and `interpolationSpeed`.
    remaining: f32,
    speed: f32,
    /// The backlog of the last few client ticks, the most of which counts.
    recent: [f32; 4],
}

impl Default for Lag {
    fn default() -> Self {
        Self {
            seen: None,
            remaining: 0.0,
            speed: 1.0,
            recent: [0.0; 4],
        }
    }
}

impl Lag {
    /// A client tick ended, having heard of server ticks up to `seen`.
    pub fn client_tick(&mut self, seen: Option<u64>) {
        let heard = match (self.seen, seen) {
            (Some(was), Some(now)) if now >= was => (now - was) as f32,
            (_, None) => {
                *self = Self::default();
                return;
            }
            // The first answer, or a record that started again: how much the client had heard of
            // at once before it isn't known (a join's backlog), so as much as is kept.
            _ => KEPT_TICKS as f32,
        };
        self.seen = seen;
        let steps = UPDATE_INTERVAL as f32;
        self.remaining = (self.remaining + heard).min(KEPT_TICKS as f32);
        // `InterpolationData.advance(1, steps)`.
        let target = (self.remaining / steps).max(1.0);
        self.speed += (target - self.speed) / steps;
        if self.speed < self.remaining {
            self.remaining -= self.speed;
        } else {
            self.remaining = 0.0;
            self.speed = 1.0;
        }
        self.recent.rotate_right(1);
        self.recent[0] = self.remaining;
    }

    /// Ticks behind `seen`, the last one heard of, that the client may be showing in the tick
    /// under way: what it had still to play at the end of the last ones, the ticks heard of since
    /// (it plays them only after its pick), and an update interval (the path comes that often).
    /// Before a tick has ended with an answer, as much as is kept.
    pub fn behind(&self, seen: Option<u64>) -> u64 {
        let most = self.recent.iter().fold(self.remaining, |a, &b| a.max(b));
        let since = match (self.seen, seen) {
            (Some(was), Some(now)) => now.saturating_sub(was),
            _ => KEPT_TICKS,
        };
        (most.ceil() as u64).saturating_add(since) + UPDATE_INTERVAL
    }
}

/// The server ticks whose boxes an attack heard at server tick `now` is judged against: from what
/// the client had heard of (`seen`, the last ping it answered) back by how far behind it shows
/// entities, within the history kept. A client answers each ping before it attacks (the same
/// stream, in order), so an old answer means it shows old positions: they are judged, never the
/// whole history. Without answers (the record off), the whole history is.
pub fn window(seen: Option<u64>, now: u64, behind: u64) -> (u64, u64) {
    let oldest = now.saturating_sub(KEPT_TICKS - SLACK_TICKS);
    match seen {
        Some(seen) if seen <= now => (
            seen.saturating_sub(behind + SLACK_TICKS).max(oldest),
            (seen + SLACK_TICKS).max(oldest),
        ),
        _ => (oldest, now),
    }
}

/// The nearest any of the eyes gets to any of the boxes.
pub fn reach(eyes: &[Vec3], boxes: &[Hitbox]) -> f64 {
    eyes.iter()
        .flat_map(|&e| boxes.iter().map(move |b| b.distance(e)))
        .fold(f64::INFINITY, f64::min)
}

/// Eyes judged together with boxes: the client showed its player at one of the eyes while it
/// showed the target in one of the boxes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pair {
    pub eyes: Vec<Vec3>,
    pub boxes: Vec<Hitbox>,
}

/// The nearest any pair's eyes get to its boxes.
pub fn reach_pairs(pairs: &[Pair]) -> f64 {
    pairs
        .iter()
        .map(|p| reach(&p.eyes, &p.boxes))
        .fold(f64::INFINITY, f64::min)
}

/// Runs of ticks a window is judged in, at most this many: the work of an attack stays bounded
/// however long the window is, the boxes of a long one hulled.
const RUNS: u64 = 8;

/// `window` cut into at most [`RUNS`] runs of ticks, oldest first.
pub fn runs(window: (u64, u64)) -> Vec<(u64, u64)> {
    let (from, to) = window;
    if to < from {
        return Vec::new();
    }
    let len = (to - from + 1).div_ceil(RUNS);
    (0..RUNS)
        .map(|i| from + i * len)
        .take_while(|&a| a <= to)
        .map(|a| (a, (a + len - 1).min(to)))
        .collect()
}

/// The eyes and boxes an attack is judged by, its target's `target` over `window`.
/// - An attacker on foot or driving its vehicle picked from where the server has its feet, one of
///   `feet` (its own moves come before its attack): every eye against every box.
/// - A passenger's client shows its vehicle late, as it shows the target, from the same stream:
///   its own boxes `passenger.0` over each run of the window go with the target's over that run.
///   A vehicle is played back linearly (boats, minecarts) and never falls behind its newest
///   position, where a player or a mob is played back stepped and falls up to `passenger.1` ticks
///   behind after a burst: a run goes with the target's runs that many ticks before it too.
///
/// Players are `half` wide and `height` tall, their eyes `heights` over their feet. Empty when the
/// target has no box over the window.
pub fn pairs(
    window: (u64, u64),
    target: &Track,
    passenger: Option<(&Track, u64)>,
    feet: &[Vec3],
    heights: &[f64],
    half: f64,
    height: f64,
) -> Vec<Pair> {
    let runs = runs(window);
    if let Some((own, behind)) = passenger.filter(|(t, _)| !t.grown(window.0, window.1).is_empty())
    {
        let len = runs.first().map_or(1, |&(a, b)| b - a + 1);
        let back = behind.div_ceil(len) as usize;
        // Each of the target's runs a box of its own, so a curving target's box doesn't fill in
        // beside its path; past the lines one attack may cost, a run's in one box.
        let mut out: Vec<(usize, Pair)> = runs
            .iter()
            .enumerate()
            .map(|(j, &(a, b))| {
                let boxes = (j.saturating_sub(back)..=j)
                    .flat_map(|r| target.hull(runs[r].0, runs[r].1 + 1))
                    .collect();
                let eyes = corner_eyes(&own.hull(a, b + 1), heights, half, height);
                (j, Pair { eyes, boxes })
            })
            .collect();
        let lines: usize = out
            .iter()
            .map(|(_, p)| p.eyes.len() * p.boxes.len() * SAMPLE_POINTS)
            .sum();
        if lines > MAX_LINES {
            for (j, p) in &mut out {
                p.boxes = target.hull(runs[j.saturating_sub(back)].0, runs[*j].1 + 1);
            }
        }
        return out
            .into_iter()
            .map(|(_, p)| p)
            .filter(|p| !p.eyes.is_empty() && !p.boxes.is_empty())
            .collect();
    }
    let boxes: Vec<Hitbox> = runs.iter().flat_map(|&(a, b)| target.hull(a, b)).collect();
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut eyes: Vec<Vec3> = feet
        .iter()
        .flat_map(|f| heights.iter().map(move |h| [f[0], f[1] + h, f[2]]))
        .collect();
    dedup(&mut eyes);
    vec![Pair { eyes, boxes }]
}

/// The eyes of a player `half` wide and `height` tall anywhere in each of `boxes`: at its corners.
fn corner_eyes(boxes: &[Hitbox], heights: &[f64], half: f64, height: f64) -> Vec<Vec3> {
    let mut eyes = Vec::new();
    for b in boxes {
        for x in [b.min[0] + half, b.max[0] - half] {
            for z in [b.min[2] + half, b.max[2] - half] {
                for y in [b.min[1], b.max[1] - height] {
                    eyes.extend(heights.iter().map(|h| [x, y + h, z]));
                }
            }
        }
    }
    dedup(&mut eyes);
    eyes
}

fn dedup(points: &mut Vec<Vec3>) {
    let mut seen = Vec::with_capacity(points.len());
    points.retain(|p| {
        let fresh = !seen.contains(p);
        if fresh {
            seen.push(*p);
        }
        fresh
    });
}

/// Where a rider sat on its vehicle at the end of a server tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seat {
    /// The vehicle's position and yaw.
    pub vehicle: Vec3,
    pub yaw: f32,
    /// The rider's feet.
    pub feet: Vec3,
}

/// Where a driver's client picked from. The server seats its rider in its own tick, while the
/// client sits on the vehicle where its last move put it: a move heard in the same tick as the
/// attack has moved and turned the vehicle but not yet the server's seat. So `feet`, and the feet
/// `seat` had on the vehicle carried to where the vehicle is now, `vehicle` (its position and
/// yaw): moved with it, and turned about it with its yaw (`getPassengerAttachmentPoint` turns
/// the seat with the vehicle's yaw: a camel's driver sits half a block forward).
pub fn driver_feet(feet: Vec3, seat: Option<Seat>, vehicle: Option<(Vec3, f32)>) -> Vec<Vec3> {
    let mut out = vec![feet];
    if let (Some(seat), Some((now, yaw))) = (seat, vehicle) {
        let off: Vec3 = std::array::from_fn(|i| seat.feet[i] - seat.vehicle[i]);
        let turn = f64::from(yaw - seat.yaw).to_radians();
        let (sin, cos) = turn.sin_cos();
        let off = if turn == 0.0 {
            off
        } else {
            [
                off[0] * cos - off[2] * sin,
                off[1],
                off[2] * cos + off[0] * sin,
            ]
        };
        let moved: Vec3 = std::array::from_fn(|i| now[i] + off[i]);
        if moved != feet {
            out.push(moved);
        }
    }
    out
}

/// The eye heights to try for an attacker whose eyes are `eye` over its feet in a box `height`
/// tall. Its pose (standing, 1.62 of 1.8; crouching, 1.27 of 1.5; swimming, crawling or gliding,
/// 0.4 of 0.6) and its scale come from the two. The client's pose may be a tick from the
/// server's: standing or crouching, both; from 0.4, also standing up.
pub fn eye_heights(eye: f64, height: f64) -> Vec<f64> {
    let ratio = if height > 0.0 { eye / height } else { 0.9 };
    let scale = if ratio > 0.875 {
        height / 1.8
    } else if ratio > 0.75 {
        height / 1.5
    } else {
        height / 0.6
    };
    let mut heights = vec![eye];
    for h in [1.27 * scale, 1.62 * scale] {
        if heights.iter().all(|e| (e - h).abs() > 1e-9) {
            heights.push(h);
        }
    }
    heights
}

/// What the server knows of a block on a line from the eyes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    /// Not a full block, or not known (an unloaded chunk, a shape that depends on more than the
    /// state).
    Open,
    /// A full block, sent to the players before the window.
    Solid,
    /// A full block now, but the server sent a change of it lately: the client may not have had it.
    Changed,
}

/// Whether the target was in sight from the eyes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sight {
    Clear,
    /// Only past blocks the client may not have had.
    Changed,
    /// Every line went through a full block the client had.
    Blocked,
    /// More lines than one attack may cost, none of them clear: not judged.
    Unjudged,
}

/// Lines tried at most for one attack.
const MAX_LINES: usize = 4000;

/// Whether any line from one of a pair's eyes to one of its boxes misses every full block. The
/// blocks the eyes are in, and those the box it is aimed at overlaps, don't count (an eye in a
/// block, a mob in a wall). The lines go round every box and eye a point at a time, the middles
/// first, so a capped attack has tried each box alike.
pub fn sight(pairs: &[Pair], cell: &mut impl FnMut([i32; 3]) -> Cell) -> Sight {
    let mut cache: HashMap<[i32; 3], Cell> = HashMap::new();
    let mut lookup = |c: [i32; 3]| *cache.entry(c).or_insert_with(|| cell(c));
    let targets: Vec<(&Pair, Hitbox, Vec<Vec3>)> = pairs
        .iter()
        .flat_map(|p| {
            p.boxes
                .iter()
                .rev()
                .map(move |&b| (p, b, b.sample_points().collect()))
        })
        .collect();
    let mut changed = false;
    let mut lines = 0;
    for k in 0..SAMPLE_POINTS {
        for (pair, b, points) in &targets {
            for &from in &pair.eyes {
                lines += 1;
                if lines > MAX_LINES {
                    return Sight::Unjudged;
                }
                match line(from, points[k], b, &mut lookup) {
                    Cell::Open => return Sight::Clear,
                    Cell::Changed => changed = true,
                    Cell::Solid => {}
                }
            }
        }
    }
    if changed {
        Sight::Changed
    } else {
        Sight::Blocked
    }
}

/// What the line from `from` to `to` passes: `Solid` if any full block the client had,
/// else `Changed` if any changed one, else `Open`. Steps through the cells it crosses
/// (Amanatides and Woo).
fn line(from: Vec3, to: Vec3, target: &Hitbox, cell: &mut impl FnMut([i32; 3]) -> Cell) -> Cell {
    let dir: Vec3 = std::array::from_fn(|i| to[i] - from[i]);
    let mut at: [i32; 3] = from.map(|v| v.floor() as i32);
    let end: [i32; 3] = to.map(|v| v.floor() as i32);
    let step: [i32; 3] = dir.map(|d| if d > 0.0 { 1 } else { -1 });
    let mut next: [f64; 3] = std::array::from_fn(|i| {
        if dir[i] == 0.0 {
            f64::INFINITY
        } else {
            let edge = f64::from(at[i]) + if dir[i] > 0.0 { 1.0 } else { 0.0 };
            (edge - from[i]) / dir[i]
        }
    });
    let delta: [f64; 3] = dir.map(|d| {
        if d == 0.0 {
            f64::INFINITY
        } else {
            (1.0 / d).abs()
        }
    });
    let eye_cell = at;
    let mut seen = Cell::Open;
    // At most every cell of a line a few blocks long.
    for _ in 0..64 {
        if at != eye_cell && !overlaps(target, at) {
            match cell(at) {
                Cell::Open => {}
                c => {
                    // Only a line through the block's core, not its edge.
                    let core = Hitbox::new(
                        at.map(|v| f64::from(v) + EDGE),
                        at.map(|v| f64::from(v) + 1.0 - EDGE),
                    );
                    if core.clip(from, dir).is_some_and(|t| t <= 1.0) {
                        if c == Cell::Solid {
                            return Cell::Solid;
                        }
                        seen = Cell::Changed;
                    }
                }
            }
        }
        if at == end {
            break;
        }
        let axis = if next[0] <= next[1] && next[0] <= next[2] {
            0
        } else if next[1] <= next[2] {
            1
        } else {
            2
        };
        if next[axis] > 1.0 {
            break;
        }
        at[axis] += step[axis];
        next[axis] += delta[axis];
    }
    seen
}

fn overlaps(b: &Hitbox, cell: [i32; 3]) -> bool {
    (0..3).all(|i| b.max[i] > f64::from(cell[i]) && b.min[i] < f64::from(cell[i] + 1))
}

/// `Entity.calculateViewVector(xRot, yRot)`: the look of `yaw` and `pitch`, in degrees.
pub fn look(yaw: f32, pitch: f32) -> Vec3 {
    let p = f64::from(pitch).to_radians();
    let y = -f64::from(yaw).to_radians();
    let (h, i) = (y.cos(), y.sin());
    let (j, k) = (p.cos(), p.sin());
    [i * j, -k, h * j]
}

/// The angle between two looks, in degrees.
pub fn angle(a: Vec3, b: Vec3) -> f64 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
        * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if len == 0.0 {
        return 0.0;
    }
    (dot / len).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Where a look pointed, for an attack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aim {
    /// The look's line from one of the eyes goes through one of the boxes, grown by the slack.
    pub hits: bool,
    /// The smallest angle, in degrees, between the look and a line from an eye to a point of a box
    /// grown by the slack.
    pub off: f64,
}

/// Whether the look `dir` from the eyes points at the boxes, and how far off it is when it
/// doesn't. Only in front: a box behind the eyes is missed.
pub fn aim(eyes: &[Vec3], boxes: &[Hitbox], dir: Vec3, slack: f64) -> Aim {
    let hits = eyes.iter().any(|&e| {
        boxes
            .iter()
            .any(|b| b.inflate(slack).clip(e, dir).is_some())
    });
    let off = if hits {
        0.0
    } else {
        eyes.iter()
            .flat_map(|&e| {
                boxes.iter().flat_map(move |b| {
                    b.inflate(slack)
                        .sample_points()
                        .map(move |p| angle(dir, std::array::from_fn(|i| p[i] - e[i])))
                })
            })
            .fold(f64::INFINITY, f64::min)
    };
    Aim { hits, off }
}

/// [`aim`] over the pairs for an attack whose client tick ended with the rotation `look`,
/// `previous` the tick before's: any of `look`, `previous`, and `look`'s yaw with `previous`'s
/// pitch. The client picks with the rotation its tick's move sends; the other two are a margin.
pub fn aim_looks(
    pairs: &[Pair],
    look_at: (f32, f32),
    previous: Option<(f32, f32)>,
    slack: f64,
) -> Aim {
    let mut looks = vec![look_at];
    if let Some(was) = previous {
        looks.extend([was, (look_at.0, was.1)]);
    }
    looks
        .iter()
        .flat_map(|&(yaw, pitch)| {
            pairs
                .iter()
                .map(move |p| aim(&p.eyes, &p.boxes, look(yaw, pitch), slack))
        })
        .fold(
            Aim {
                hits: false,
                off: f64::INFINITY,
            },
            |a, b| Aim {
                hits: a.hits || b.hits,
                off: a.off.min(b.off),
            },
        )
}

/// The angle, in degrees, between the look `dir` from `eye` and the line to the middle of `b`.
pub fn off_center(eye: Vec3, b: Hitbox, dir: Vec3) -> f64 {
    let c = b.center();
    angle(dir, std::array::from_fn(|i| c[i] - eye[i]))
}

fn distance(a: Vec3, b: Vec3) -> f64 {
    let d: Vec3 = std::array::from_fn(|i| a[i] - b[i]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// What the server worked out of an attack, for the look that comes with its client tick's end.
#[derive(Clone, Debug, PartialEq)]
pub struct Judged {
    pub pairs: Vec<Pair>,
}

/// An attack heard, waiting to be judged.
#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    pub target: i32,
    /// The server tick it was heard at.
    pub at: u64,
    /// The server ticks the client may have been showing ([`window`]).
    pub window: (u64, u64),
    /// The look at the end of the attack's client tick, and the one of the tick before.
    pub look: Option<((f32, f32), Option<(f32, f32)>)>,
    pub judged: Option<Judged>,
}

/// Attacks held at most, waiting for their tick's end or for the game: a client catching up sends
/// at most 10 ticks' at once (`Minecraft.runTick`), one attack each.
const HELD: usize = 40;
/// Server ticks a vehicle's move makes its rider a driver for ([`State::drives`]).
const DROVE_KEPT: u64 = 20;
/// Server ticks after it was heard an attack the game never judged is dropped.
const STALE: u64 = 40;
/// Server ticks an attack range is held after it shrank: the client hears of a smaller one (a game
/// mode, an attribute) a round trip later.
const RANGE_HELD: u64 = 100;

/// One player's state for the checks.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub lag: Lag,
    heard: VecDeque<Heard>,
    /// Attacks of the client tick under way (the latest ones in `heard`).
    this_tick: usize,
    /// The look the last client tick ended with.
    last_look: Option<(f32, f32)>,
    /// The largest attack range lately and the server tick it last was.
    range: Option<(f64, u64)>,
    /// The server tick an attack last went unheld: more than [`HELD`] at once.
    overflowed: Option<u64>,
    /// Where it sat on its vehicle as the server last seated it ([`driver_feet`]).
    pub seat: Option<Seat>,
    /// The vehicle the server last took a move of its client's for, and the server tick: only a
    /// client that moves its vehicle drives it (a minecart's rider, a pig's without its stick, a
    /// boat's second seat are passengers).
    pub drove: Option<(u32, u64)>,
    /// The vehicle it was last seen on ([`State::rides`]).
    riding: Option<u32>,
}

impl State {
    /// ServerboundAttackPacket on `target`, heard at server tick `at`, which the client could have
    /// shown as it was in `window`.
    pub fn heard(&mut self, target: i32, window: (u64, u64), at: u64) {
        if self.heard.len() == HELD {
            self.overflowed = Some(at);
            self.heard.pop_front();
            self.this_tick = self.this_tick.min(self.heard.len());
        }
        self.heard.push_back(Heard {
            target,
            at,
            window,
            look: None,
            judged: None,
        });
        self.this_tick += 1;
    }

    /// ServerboundClientTickEndPacket, the client having heard of server ticks up to `seen` and
    /// looking at `look`: the attacks of the tick get their look. The ones the game has judged
    /// already are handed back for their aim.
    pub fn tick_end(&mut self, seen: Option<u64>, look: Option<(f32, f32)>) -> Vec<Heard> {
        self.lag.client_tick(seen);
        let previous = self.last_look;
        self.last_look = look.or(previous);
        let start = self.heard.len() - self.this_tick.min(self.heard.len());
        self.this_tick = 0;
        if let Some(look) = look {
            for h in self.heard.range_mut(start..) {
                h.look = Some((look, previous));
            }
        }
        self.take_ready()
    }

    /// The window of the oldest attack on `target` the game hasn't judged yet, at server tick
    /// `now`. One heard so long ago that the game can't have it still is dropped.
    pub fn to_judge(&mut self, target: i32, now: u64) -> Option<(u64, u64)> {
        while let Some(at) = self
            .heard
            .iter()
            .position(|h| h.judged.is_none() && h.at + STALE < now)
        {
            self.remove(at);
        }
        self.heard
            .iter()
            .find(|h| h.target == target && h.judged.is_none())
            .map(|h| h.window)
    }

    /// It is on `vehicle` (or on none): a mount or a dismount since it was last seen forgets the
    /// moves it made, so it drives its vehicle only after a move on it.
    pub fn rides(&mut self, vehicle: Option<u32>) {
        if vehicle != self.riding {
            self.riding = vehicle;
            self.drove = None;
        }
    }

    /// Whether it drives `vehicle` at server tick `now`: the server took a move of its client's
    /// for it lately. A driver's client sends one every tick before its attack, in the same
    /// stream; 20 ticks leave room for a stall between the two.
    pub fn drives(&self, vehicle: u32, now: u64) -> bool {
        self.drove
            .is_some_and(|(v, at)| v == vehicle && at + DROVE_KEPT >= now)
    }

    /// Whether an attack went unheld lately, at server tick `now`: the game then has attacks the
    /// checks never heard of.
    pub fn overflowed(&self, now: u64) -> bool {
        self.overflowed.is_some_and(|at| at + STALE >= now)
    }

    /// The game judged that attack: handed back for its aim when its look is in.
    pub fn judged(&mut self, target: i32, judged: Judged) -> Vec<Heard> {
        if let Some(h) = self
            .heard
            .iter_mut()
            .find(|h| h.target == target && h.judged.is_none())
        {
            h.judged = Some(judged);
        }
        self.take_ready()
    }

    /// An attack the game dropped before judging it (out of the vanilla range, a refused hand).
    pub fn forget(&mut self, target: i32) {
        if let Some(at) = self
            .heard
            .iter()
            .position(|h| h.target == target && h.judged.is_none())
        {
            self.remove(at);
        }
    }

    fn remove(&mut self, at: usize) -> Option<Heard> {
        // One of the tick under way.
        if at + self.this_tick >= self.heard.len() {
            self.this_tick = self.this_tick.saturating_sub(1);
        }
        self.heard.remove(at)
    }

    /// The attacks judged and with their look (never one of the tick under way: it has none yet).
    fn take_ready(&mut self) -> Vec<Heard> {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.heard.len() {
            let h = &self.heard[i];
            if h.judged.is_some() && h.look.is_some() {
                ready.extend(self.remove(i));
            } else {
                i += 1;
            }
        }
        ready
    }

    /// The attack range to judge with at server tick `tick`, the range being `now`: the largest
    /// the player had in the last [`RANGE_HELD`] ticks.
    pub fn range(&mut self, now: f64, tick: u64) -> f64 {
        match self.range {
            Some((held, at)) if held > now && at + RANGE_HELD >= tick => held,
            _ => {
                self.range = Some((now, tick));
                now
            }
        }
    }
}

/// What an attack's reach comes to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reach {
    Fine,
    /// Past the range by less than `margin`: logged.
    Subtle(f64),
    /// Past the range by `margin` or more: flagged, with a weight from 1 to 5.
    Blatant(f64, f32),
}

/// An attack from `distance` with attack range `range`.
pub fn judge_reach(distance: f64, range: f64, config: &crate::ReachConfig) -> Reach {
    let over = distance - range;
    // Not a number measures nothing.
    if over.is_nan() || over <= config.subtle {
        Reach::Fine
    } else if over < config.margin {
        Reach::Subtle(over)
    } else {
        let weight = (1.0 + 2.0 * (over - config.margin)).clamp(1.0, 5.0) as f32;
        Reach::Blatant(over, weight)
    }
}

#[cfg(test)]
#[path = "combat_geometry_tests.rs"]
mod tests;
