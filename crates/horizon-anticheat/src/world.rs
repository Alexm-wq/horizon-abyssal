//! Digging and placing as vanilla's client does them (docs/anticheat.md): the `dig` and `place`
//! checks.
//!
//! Vanilla's client acts on blocks only from `Minecraft.handleKeybinds`, once a client tick, on that
//! tick's `hitResult`. `Minecraft.tick` picks it once (`pick(1.0F)`) just before the keys are
//! handled, from the eyes at the position the client last sent, along the look it sends at the end of
//! the same tick (`LocalPlayer.sendPosition`). So every START, STOP or CHANGE of a dig and every use
//! on a block in one client tick names the same block, within the player's block interaction range,
//! on a face the eyes are in front of, with nothing solid between, and on the look ray of that tick.
//! An ABORT names the dig it ends, not the pick, and isn't counted.
//!
//! The digging time is vanilla's too: `MultiPlayerGameMode.continueDestroyBlock` adds the block's
//! destroy progress once a client tick and sends STOP when the sum reaches 1. The client tick that
//! sent START may add the first share (`startAttack` then `continueAttack`), so a STOP heard after `n`
//! client tick ends since START has `(n + 1) × progress ≥ 1` for the client's own per-tick progress.
//! The server can't play the ground and the water the client had on each tick, so it compares with
//! the best progress the player could have had (on the ground, out of water, no mining fatigue).
//! 26.3's server breaks such a block anyway: a STOP under 70 % leaves a delayed destroy that
//! `ServerPlayerGameMode.tick` finishes with the dig's start tick in place of the ticks spent.
//!
//! Everything is counted in client ticks (ServerboundClientTickEndPacket), so latency, jitter and a
//! burst of packets heard at once change nothing; a sped-up client is the timer check's.

/// Eye heights of a player's poses: standing, crouching, and swimming, crawling or gliding. The
/// server's pose for the player may be a tick off the client's, so the rules take the one that
/// favours the player.
pub const EYE_HEIGHTS: [f64; 3] = [1.62, 1.27, 0.4];

/// The block targets of the client tick being heard.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Targets {
    first: Option<[i32; 3]>,
    /// Other blocks targeted in the same tick (at most a few are kept: one is already a foul).
    others: Vec<[i32; 3]>,
    /// The tick's sight verdicts: the block, whether for a placement, and whether it was dropped.
    /// A block is judged once a tick, however often it is named.
    judged: Vec<([i32; 3], bool, bool)>,
}

impl Targets {
    /// The tick's first block, if it has one yet.
    pub fn first(&self) -> Option<[i32; 3]> {
        self.first
    }

    /// A dig action or a use on block `pos`: None on the tick's first block, else Some, with how
    /// many other blocks the tick has targeted, this one counted. Every action on another block
    /// counts, so none of them goes through.
    pub fn target(&mut self, pos: [i32; 3]) -> Option<u32> {
        let first = *self.first.get_or_insert(pos);
        if first == pos {
            return None;
        }
        if !self.others.contains(&pos) && self.others.len() < 64 {
            self.others.push(pos);
        }
        Some(self.others.len() as u32)
    }

    /// Whether block `pos` was dropped when the tick judged it (`place`: for a placement), if it
    /// was judged.
    pub fn verdict(&self, pos: [i32; 3], place: bool) -> Option<bool> {
        self.judged
            .iter()
            .find(|&&(p, k, _)| p == pos && k == place)
            .map(|&(_, _, dropped)| dropped)
    }

    /// The tick's verdict on block `pos`.
    pub fn judge(&mut self, pos: [i32; 3], place: bool, dropped: bool) {
        if self.judged.len() < 64 {
            self.judged.push((pos, place, dropped));
        }
    }

    /// ServerboundClientTickEndPacket: the next tick picks its block again.
    pub fn tick_end(&mut self) {
        self.first = None;
        self.others.clear();
        self.judged.clear();
    }
}

/// A player's mining speed inputs: its `mining_efficiency` and `block_break_speed` attributes and
/// its haste factor (haste or conduit power).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speeds {
    pub efficiency: f64,
    pub break_speed: f64,
    pub haste: f32,
}

impl Speeds {
    /// Each input at its larger.
    pub fn max(self, other: Self) -> Self {
        Self {
            efficiency: self.efficiency.max(other.efficiency),
            break_speed: self.break_speed.max(other.break_speed),
            haste: self.haste.max(other.haste),
        }
    }
}

/// The most client ticks a speed input is remembered after the server changed it. The server
/// updates the equipment attributes (`LivingEntity.detectEquipmentUpdates`, server only) and
/// effects, and the client mines at the old ones until the update reaches it, a round trip of
/// client ticks later: [`speed_window`].
pub const SPEED_WINDOW: u64 = 40;

/// Client ticks a speed input is remembered for a player whose round trip is `ping_ms`: the
/// round trip in ticks and 6 more, at most [`SPEED_WINDOW`].
pub fn speed_window(ping_ms: i32) -> u64 {
    (u64::try_from(ping_ms).unwrap_or(0).div_ceil(50) + 6).min(SPEED_WINDOW)
}

/// The most server ticks the speeds before a change are kept while the client hasn't answered
/// a ping sent after it.
pub const PONG_CAP: u64 = 200;

/// How long the speeds a player had before a change still count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Heard {
    /// Until the client answered the ping of the server tick the change was noted in, or a later
    /// one (each tick's ping goes out after that tick's packets, the attribute and effect updates
    /// among them), at most [`PONG_CAP`] server ticks: `answered` is the highest server tick
    /// whose ping the player answered, `now` the server tick now.
    Answered { answered: u64, now: u64 },
    /// Without pings: for that many client ticks ([`speed_window`]).
    Window(u64),
}

/// The speed inputs a player had lately, each with when it was first seen.
#[derive(Clone, Debug, Default)]
pub struct SpeedMemory {
    /// Each input set, with the client tick (in the game's order) and the server tick it was
    /// first seen at.
    held: Vec<(u64, u64, Speeds)>,
}

impl SpeedMemory {
    /// The inputs at the end of client tick `tick`, heard in server tick `server_tick`.
    pub fn note(&mut self, tick: u64, server_tick: u64, speeds: Speeds) {
        if self.held.last().is_some_and(|&(_, _, last)| last == speeds) {
            return;
        }
        self.held.push((tick, server_tick, speeds));
        // A set is kept while the one after it began within either limit.
        while self.held.len() > 1
            && self.held[1].0 + SPEED_WINDOW < tick
            && self.held[1].1 + PONG_CAP < server_tick
        {
            self.held.remove(0);
        }
        if self.held.len() > 64 {
            self.held.remove(0);
        }
    }

    /// The largest of each input that still counts at client tick `now`: the one held now, and
    /// each one before a change its client may not have had yet (`heard`).
    pub fn best(&self, now: u64, heard: Heard) -> Option<Speeds> {
        let mut best: Option<Speeds> = None;
        for (k, &(_, _, speeds)) in self.held.iter().enumerate() {
            let gone = self
                .held
                .get(k + 1)
                .is_some_and(|&(tick, server_tick, _)| match heard {
                    Heard::Answered { answered, now } => {
                        answered >= server_tick || server_tick + PONG_CAP < now
                    }
                    Heard::Window(window) => tick + window < now,
                });
            if !gone {
                best = Some(best.map_or(speeds, |b| b.max(speeds)));
            }
        }
        best
    }
}

/// Verdicts of one client tick, in the game's order: a block named again in the same tick gets
/// the first one.
#[derive(Clone, Debug, Default)]
pub struct Verdicts {
    tick: u64,
    judged: Vec<([i32; 3], bool)>,
}

impl Verdicts {
    /// Whether block `pos` was refused when client tick `tick` judged it, if it was.
    pub fn verdict(&self, tick: u64, pos: [i32; 3]) -> Option<bool> {
        if self.tick != tick {
            return None;
        }
        self.judged
            .iter()
            .find(|&&(p, _)| p == pos)
            .map(|&(_, refused)| refused)
    }

    /// Client tick `tick`'s verdict on block `pos`.
    pub fn judge(&mut self, tick: u64, pos: [i32; 3], refused: bool) {
        if self.tick != tick {
            self.tick = tick;
            self.judged.clear();
        }
        if self.judged.len() < 64 {
            self.judged.push((pos, refused));
        }
    }
}

/// A dig the server accepted, for its time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dig {
    pub pos: [i32; 3],
    /// The client tick ends heard before its START.
    pub start: u64,
    /// The best progress a tick the player had at its START.
    pub best: f32,
}

/// How much of the block a dig could have broken by its STOP: `ends` client tick ends since START,
/// the tick of START counted too, at `best` progress a tick. A vanilla client's STOP comes at 1 or
/// more.
pub fn dig_done(ends: u64, best: f32) -> f32 {
    (ends as f32 + 1.0) * best
}

/// The world actions of one player.
#[derive(Clone, Debug, Default)]
pub struct Actions {
    /// Client tick ends heard, in the order the hub reads the packets.
    pub ticks: u64,
    /// Client tick ends the game has handled, in the order it handles the packets.
    pub game_ticks: u64,
    pub targets: Targets,
    /// The dig the game started, with its time.
    pub dig: Option<Dig>,
    /// Timed STOPs in a row that came before `fast_break_log` of the block.
    pub fast_digs: u32,
    /// The mining speed inputs of the last client ticks, for `fast_break`.
    pub speeds: SpeedMemory,
    /// The highest server tick whose ping the client answered.
    pub answered: Option<u64>,
    /// The sight verdicts on the STARTs of the client tick the game is at.
    pub dug: Verdicts,
    /// Looks to judge at the end of the tick: the eyes' feet, the eye height the server has, and
    /// what the tick's pick hit (a point, or a block).
    pub looks: Vec<Look>,
    /// Blocks the client used or placed against lately, with the hub tick: its client may have
    /// them as it predicted them, so a use on one that is air on the server is no news. Walls
    /// count only the changes the game made, never these.
    pub own: Vec<([i32; 3], u64)>,
    /// Client ticks in a row that used an item.
    pub use_streak: u32,
    used_this_tick: bool,
    /// When a log-only line was last written for each kind, in client ticks: `dig`'s at 0 to 4,
    /// `place`'s at 5 to 10, `inventory`'s at 15.
    pub logged: [Option<u64>; 16],
}

/// What a tick's pick hit, to judge against the look the client sends at the tick's end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub feet: [f64; 3],
    pub eye: Eye,
    pub hit: Hit,
    /// A placement (the `place` check's), not a dig.
    pub place: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    Point([f64; 3]),
    Block([i32; 3]),
}

impl Actions {
    /// Whether a log-only line of `kind` may be written now: at most one a second (20 client ticks).
    pub fn may_log(&mut self, kind: usize) -> bool {
        let now = self.ticks;
        let slot = &mut self.logged[kind % 16];
        if slot.is_some_and(|t| now < t + 20) {
            return false;
        }
        *slot = Some(now);
        true
    }

    /// The client used block `pos` or placed at it: its client may have it as it predicted it.
    pub fn own_change(&mut self, pos: [i32; 3], hub_tick: u64) {
        self.own.retain(|&(p, t)| p != pos && hub_tick < t + 100);
        if self.own.len() >= 64 {
            self.own.remove(0);
        }
        self.own.push((pos, hub_tick));
    }

    pub fn owns(&self, pos: [i32; 3]) -> bool {
        self.own.iter().any(|&(p, _)| p == pos)
    }

    /// A use of an item (on a block or not) in the tick being heard.
    pub fn used(&mut self) {
        self.used_this_tick = true;
    }

    /// A client tick end heard: the tick's targets are done. Returns the run of ticks in a row that
    /// used an item, when this tick made it reach `streak`.
    pub fn tick_end(&mut self, streak: u32) -> Option<u32> {
        self.ticks += 1;
        self.targets.tick_end();
        self.use_streak = if self.used_this_tick {
            self.use_streak.saturating_add(1)
        } else {
            0
        };
        self.used_this_tick = false;
        (streak > 0 && self.use_streak == streak).then_some(self.use_streak)
    }
}

/// A player's eye height on the server, and whether its client may be in a low pose (swimming or
/// crawling) the server doesn't have it in yet: in water or under a low ceiling, where a client
/// takes one on its own, a tick or more ahead of the server.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub height: f64,
    pub low: bool,
}

impl From<f64> for Eye {
    fn from(height: f64) -> Self {
        Self { height, low: false }
    }
}

/// The eyes of a player whose feet are at `feet`, for each pose it may be in on its client: the
/// server's eye height for it, standing and crouching, and the low poses too when the server has
/// it in one or it may be in one (a client enters and leaves them on its own, a tick apart from
/// the server).
pub fn eyes(feet: [f64; 3], eye: impl Into<Eye>) -> impl Iterator<Item = [f64; 3]> {
    let eye = eye.into();
    let low = eye.height < 1.0 || eye.low;
    std::iter::once(eye.height)
        .chain(EYE_HEIGHTS.into_iter().filter(move |&h| low || h > 1.0))
        .map(move |h| [feet[0], feet[1] + h, feet[2]])
}

/// How far `eye` is from the nearest point of block `pos`'s cube, as
/// `Player.isWithinBlockInteractionRange` measures.
pub fn block_distance(eye: [f64; 3], pos: [i32; 3]) -> f64 {
    (0..3)
        .map(|k| {
            let lo = f64::from(pos[k]);
            (lo - eye[k]).max(eye[k] - lo - 1.0).max(0.0).powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

/// How far past `range` block `pos` is from the nearest of the player's eyes (below 0: in reach).
pub fn reach_over(feet: [f64; 3], eye: impl Into<Eye>, pos: [i32; 3], range: f64) -> f64 {
    eyes(feet, eye)
        .map(|e| block_distance(e, pos))
        .fold(f64::INFINITY, f64::min)
        - range
}

/// How far behind the plane of `face` (a unit direction) through `hit` the best of the player's eyes
/// is: 0 or below for an eye in front of it, as every eye whose look hit that face is.
pub fn face_behind(feet: [f64; 3], eye: impl Into<Eye>, hit: [f64; 3], face: [i32; 3]) -> f64 {
    eyes(feet, eye)
        .map(|e| {
            -(0..3)
                .map(|k| (e[k] - hit[k]) * f64::from(face[k]))
                .sum::<f64>()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Vanilla's `Entity.calculateViewVector` for a look of `yaw` and `pitch` degrees.
pub fn view_vector(yaw: f32, pitch: f32) -> [f64; 3] {
    let f = f64::from(pitch).to_radians();
    let g = -f64::from(yaw).to_radians();
    let (cos_g, sin_g) = (g.cos(), g.sin());
    let (cos_f, sin_f) = (f.cos(), f.sin());
    [sin_g * cos_f, -sin_f, cos_g * cos_f]
}

/// How far `point` is from the ray from `eye` along `look` (a unit vector); a point behind the eye
/// counts its whole distance.
pub fn ray_miss_point(eye: [f64; 3], look: [f64; 3], point: [f64; 3]) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|k| point[k] - eye[k]);
    let t = (0..3).map(|k| d[k] * look[k]).sum::<f64>().max(0.0);
    (0..3)
        .map(|k| (d[k] - t * look[k]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Whether the ray from `eye` along `look` passes through block `pos`'s cube grown by `grow` on
/// every side, ahead of the eye.
fn ray_hits_box(eye: [f64; 3], look: [f64; 3], pos: [i32; 3], grow: f64) -> bool {
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for k in 0..3 {
        let lo = f64::from(pos[k]) - grow;
        let hi = f64::from(pos[k]) + 1.0 + grow;
        if look[k].abs() < 1e-12 {
            if eye[k] < lo || eye[k] > hi {
                return false;
            }
            continue;
        }
        let (a, b) = ((lo - eye[k]) / look[k], (hi - eye[k]) / look[k]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far {
            return false;
        }
    }
    true
}

/// How far the ray from `eye` along `look` passes from block `pos`'s cube: 0 through it, else how
/// much the cube has to grow (to within a hundredth of a block, at most 8) for the ray to touch it.
pub fn ray_miss_block(eye: [f64; 3], look: [f64; 3], pos: [i32; 3]) -> f64 {
    if ray_hits_box(eye, look, pos, 0.0) {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 8.0);
    if !ray_hits_box(eye, look, pos, hi) {
        return hi;
    }
    while hi - lo > 0.01 {
        let mid = (lo + hi) / 2.0;
        if ray_hits_box(eye, look, pos, mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// How far the tick's pick `hit` lies off the look `look` from the best of the eyes: 0 for a vanilla
/// client.
pub fn look_miss(feet: [f64; 3], eye: impl Into<Eye>, look: [f64; 3], hit: Hit) -> f64 {
    eyes(feet, eye)
        .map(|e| match hit {
            Hit::Point(p) => ray_miss_point(e, look, p),
            Hit::Block(b) => ray_miss_block(e, look, b),
        })
        .fold(f64::INFINITY, f64::min)
}

/// How many different solid cells the segment from `eye` to `to` passes through by more than a hair,
/// leaving out the eye's own cell and `target` (the cell `to` lies on). `solid` says which cells
/// would have stopped the client's pick (a full cube the client had).
pub fn walls(
    eye: [f64; 3],
    to: [f64; 3],
    target: [i32; 3],
    mut solid: impl FnMut([i32; 3]) -> bool,
) -> u32 {
    const STEP: f64 = 0.05;
    const HAIR: f64 = 0.01;
    let d: [f64; 3] = std::array::from_fn(|k| to[k] - eye[k]);
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !length.is_finite() || length > 16.0 {
        return 0;
    }
    let own = eye.map(|v| v.floor() as i32);
    let mut seen: Vec<[i32; 3]> = Vec::new();
    let steps = ((length - 2.0 * HAIR) / STEP).floor().max(0.0) as u32;
    for s in 1..=steps {
        let t = f64::from(s) * STEP / length;
        let p: [f64; 3] = std::array::from_fn(|k| eye[k] + d[k] * t);
        let cell = p.map(|v| v.floor() as i32);
        if cell == own || cell == target || seen.contains(&cell) {
            continue;
        }
        // A ray along a block's edge or face (an honest one past a corner) touches it, never in.
        let inside = (0..3).all(|k| {
            let f = p[k] - f64::from(cell[k]);
            f > HAIR && f < 1.0 - HAIR
        });
        if inside && solid(cell) {
            seen.push(cell);
        }
    }
    seen.len() as u32
}

/// Points of block `pos` a pick may have hit: its centre, its face centres and its corners a little
/// inside, for a dig, whose packet names no point.
pub fn block_points(pos: [i32; 3]) -> impl Iterator<Item = [f64; 3]> + Clone {
    let base = pos.map(f64::from);
    let corners =
        (0..8).map(move |c| [0, 1, 2].map(|k| base[k] + if c >> k & 1 == 1 { 0.95 } else { 0.05 }));
    let faces = (0..6).map(move |f| {
        let mut p = base.map(|v| v + 0.5);
        p[f / 2] = base[f / 2] + if f % 2 == 1 { 0.999 } else { 0.001 };
        p
    });
    std::iter::once(base.map(|v| v + 0.5))
        .chain(faces)
        .chain(corners)
}

/// The fewest walls between any of the player's eyes and any of `points` (see [`walls`]); stops at
/// the first clear sight.
pub fn fewest_walls(
    feet: [f64; 3],
    eye: impl Into<Eye>,
    points: impl Iterator<Item = [f64; 3]> + Clone,
    target: [i32; 3],
    mut solid: impl FnMut([i32; 3]) -> bool,
) -> u32 {
    let mut fewest = u32::MAX;
    for e in eyes(feet, eye) {
        for p in points.clone() {
            fewest = fewest.min(walls(e, p, target, &mut solid));
            if fewest == 0 {
                return 0;
            }
        }
    }
    fewest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A swap from an Efficiency V tool: its efficiency is remembered for the window, then
    /// forgotten.
    #[test]
    fn a_speed_is_remembered_for_the_window_after_it_changed() {
        let fast = Speeds {
            efficiency: 26.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let slow = Speeds {
            efficiency: 0.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let mut memory = SpeedMemory::default();
        for t in 0..10 {
            memory.note(t, t, fast);
        }
        for t in 10..60 {
            memory.note(t, t, slow);
            let expected = if t <= 10 + SPEED_WINDOW { 26.0 } else { 0.0 };
            let best = memory.best(t, Heard::Window(SPEED_WINDOW)).unwrap();
            assert_eq!(best.efficiency, expected, "tick {t}");
        }
    }

    /// A fast tool held for one tick in every 39 is remembered only for the player's round trip
    /// and 6 ticks: on a 100 ms round trip, 8 ticks.
    #[test]
    fn a_speed_held_now_and_then_is_remembered_for_the_round_trip() {
        let fast = Speeds {
            efficiency: 26.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let slow = Speeds {
            efficiency: 0.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let window = speed_window(100);
        assert_eq!(window, 8);
        assert_eq!(speed_window(5000), SPEED_WINDOW);
        let mut memory = SpeedMemory::default();
        let mut lowest = f64::INFINITY;
        let heard = Heard::Window(window);
        for t in 0..400 {
            memory.note(t, t, if t % 39 == 0 { fast } else { slow });
            lowest = lowest.min(memory.best(t, heard).unwrap().efficiency);
            if t % 39 > 9 {
                assert_eq!(memory.best(t, heard).unwrap().efficiency, 0.0, "tick {t}");
            }
        }
        assert_eq!(lowest, 0.0);
    }

    /// With pings, the speeds before a change count until the client answers a ping sent after
    /// it, however long that takes, at most 200 server ticks.
    #[test]
    fn a_speed_counts_until_the_ping_after_its_change_is_answered() {
        let fast = Speeds {
            efficiency: 26.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let slow = Speeds {
            efficiency: 0.0,
            break_speed: 1.0,
            haste: 1.0,
        };
        let mut memory = SpeedMemory::default();
        memory.note(0, 100, fast);
        // The switch, noted in server tick 110; the client then hears nothing for a second.
        memory.note(10, 110, slow);
        let efficiency = |answered, now| {
            let heard = Heard::Answered { answered, now };
            memory.best(now - 100, heard).unwrap().efficiency
        };
        assert_eq!(efficiency(109, 130), 26.0);
        assert_eq!(efficiency(109, 310), 26.0);
        assert_eq!(efficiency(110, 131), 0.0);
        assert_eq!(efficiency(109, 311), 0.0);
    }

    #[test]
    fn one_block_a_tick_is_clean_and_a_second_one_is_counted() {
        let mut t = Targets::default();
        assert_eq!(t.target([0, 64, 0]), None);
        // START, CHANGE, STOP and a use on the same block, as one pick.
        for _ in 0..4 {
            assert_eq!(t.target([0, 64, 0]), None);
        }
        assert_eq!(t.target([1, 64, 0]), Some(1));
        // Its STOP too: nothing of a second block goes through.
        assert_eq!(t.target([1, 64, 0]), Some(1));
        assert_eq!(t.target([2, 64, 0]), Some(2));
        t.tick_end();
        // The next tick picks again.
        assert_eq!(t.target([5, 64, 5]), None);
    }

    /// Stone (hardness 1.5) with a diamond pickaxe (speed 8): 8 / 1.5 / 30 a tick, so a vanilla
    /// client needs 5 ticks with START's own share: its STOP comes after 5 tick ends, or 4 when the
    /// click's tick added the first share.
    #[test]
    fn a_vanilla_digs_time_is_done_and_a_quick_one_is_not() {
        let best = 8.0 / 1.5 / 30.0;
        assert!(dig_done(4, best) >= 0.88);
        assert!(dig_done(5, best) >= 1.0);
        // STOP right after START: under a fifth of the block.
        assert!(dig_done(0, best) < 0.2);
        // Obsidian by hand: hours; a second of digging is nothing.
        assert!(dig_done(20, 1.0 / 50.0 / 100.0) < 0.01);
    }

    #[test]
    fn reach_is_measured_from_the_best_eye_to_the_cube() {
        let feet = [0.5, 64.0, 0.5];
        // The block 3 below the feet: its top is 3.62 below the eyes.
        assert!(reach_over(feet, 1.62, [0, 61, 0], 4.5) < 0.0);
        // 5 below is out of reach standing, but in reach of a swimmer's eyes.
        assert!(reach_over(feet, 1.62, [0, 59, 0], 4.5) > 0.0);
        assert!(reach_over(feet, 0.4, [0, 59, 0], 4.5) < 0.0);
        // Standing on the server, maybe swimming on its client.
        let swimming = Eye {
            height: 1.62,
            low: true,
        };
        assert!(reach_over(feet, swimming, [0, 59, 0], 4.5) < 0.0);
        assert!((block_distance([0.5, 65.62, 0.5], [0, 70, 0]) - 4.38).abs() < 1e-9);
        // 10 blocks along x: 9.5 from every eye.
        assert!((reach_over(feet, 1.62, [10, 65, 0], 4.5) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn the_eyes_are_in_front_of_the_face_they_hit() {
        let feet = [0.5, 64.0, 0.5];
        // The top of the block below the feet, seen from above.
        assert!(face_behind(feet, 1.62, [0.5, 64.0, 0.5], [0, 1, 0]) <= 0.0);
        // Its bottom face: every eye is 0.4 or more above the plane.
        assert!(face_behind(feet, 1.62, [0.5, 63.0, 0.5], [0, -1, 0]) >= 1.4);
        // The west face of a block east of the player: in front; its east face, behind.
        assert!(face_behind(feet, 1.62, [3.0, 64.5, 0.5], [-1, 0, 0]) <= 0.0);
        assert!(face_behind(feet, 1.62, [4.0, 64.5, 0.5], [1, 0, 0]) >= 3.0);
    }

    #[test]
    fn the_look_ray_runs_through_what_the_tick_picked() {
        let feet = [0.5, 64.0, 0.5];
        // Looking straight down at the block under the feet.
        let down = view_vector(0.0, 90.0);
        assert!(look_miss(feet, 1.62, down, Hit::Block([0, 63, 0])) < 1e-9);
        assert!(look_miss(feet, 1.62, down, Hit::Point([0.5, 64.0, 0.5])) < 1e-6);
        // Looking straight ahead (yaw 0 is +z): the block under the feet is far off the ray.
        let ahead = view_vector(0.0, 0.0);
        assert!((ahead[2] - 1.0).abs() < 1e-9);
        assert!(look_miss(feet, 1.62, ahead, Hit::Point([0.5, 64.0, 0.5])) > 1.26);
        assert!(look_miss(feet, 1.62, ahead, Hit::Block([0, 62, 1])) > 1.2);
        assert!(look_miss(feet, 1.62, ahead, Hit::Block([0, 63, 0])) >= 1.26);
        // Ahead, the block 3 along +z at eye height is on the ray.
        assert!(look_miss(feet, 1.62, ahead, Hit::Block([0, 65, 3])) < 1e-9);
    }

    #[test]
    fn walls_count_the_solid_cells_the_sight_crosses() {
        let eye = [0.5, 65.62, 0.5];
        let target = [5, 65, 0];
        let hit = [5.0, 65.5, 0.5];
        let wall_at = |x: i32| move |c: [i32; 3]| c == [x, 65, 0];
        assert_eq!(walls(eye, hit, target, |_| false), 0);
        assert_eq!(walls(eye, hit, target, wall_at(3)), 1);
        assert_eq!(walls(eye, hit, target, |c| c[0] == 2 || c[0] == 3), 2);
        // The target itself and the eye's cell hide nothing.
        assert_eq!(
            walls(eye, hit, target, |c| c == target || c == [0, 65, 0]),
            0
        );
        // A sight along the top of a row of blocks only touches them.
        let skim = walls([0.5, 65.0, 0.5], [5.0, 65.0, 0.5], target, |c| c[1] == 64);
        assert_eq!(skim, 0);
    }

    #[test]
    fn a_dig_behind_a_wall_is_seen_from_no_eye() {
        let feet = [0.5, 64.0, 0.5];
        let target = [4, 64, 0];
        // A wall of stone at x = 2, two blocks high and wide around the target's row.
        let wall = |c: [i32; 3]| c[0] == 2 && (62..=67).contains(&c[1]) && (-2..=2).contains(&c[2]);
        assert!(fewest_walls(feet, 1.62, block_points(target), target, wall) >= 1);
        let thick = |c: [i32; 3]| (2..=3).contains(&c[0]) && (60..=70).contains(&c[1]);
        assert!(fewest_walls(feet, 1.62, block_points(target), target, thick) >= 2);
        // A wall only to the side leaves the face in sight.
        let beside = |c: [i32; 3]| c[2] == 3;
        assert_eq!(
            fewest_walls(feet, 1.62, block_points(target), target, beside),
            0
        );
    }

    #[test]
    fn uses_every_tick_make_a_streak() {
        let mut a = Actions::default();
        for _ in 0..59 {
            a.used();
            assert_eq!(a.tick_end(60), None);
        }
        a.used();
        assert_eq!(a.tick_end(60), Some(60));
        // A tick without a use ends it.
        assert_eq!(a.tick_end(60), None);
        assert_eq!(a.use_streak, 0);
    }

    #[test]
    fn log_lines_come_once_a_second() {
        let mut a = Actions::default();
        assert!(a.may_log(1));
        assert!(!a.may_log(1));
        assert!(a.may_log(2));
        for _ in 0..20 {
            a.tick_end(0);
        }
        assert!(a.may_log(1));
    }
}
