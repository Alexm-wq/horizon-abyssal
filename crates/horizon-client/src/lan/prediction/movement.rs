//! The `movement` check's rules on the replay's ticks ([`Replay::judge_movement`]): what a client
//! may only do with a modified game, measured against what vanilla's movement made of its own keys.
//!
//! - **Ahead**: each judged tick with a direction key held that the client went farther across
//!   than the replay, by at least [`MIN_AHEAD`], adds that much. The replay goes on from where the client said, so a client that
//!   lies a little each tick (a few percent of speed, no slowdown while using an item or in a
//!   cobweb, more speed on ice, soul sand or honey, a hop or a strafe faster than vanilla's) is
//!   never far off on any one tick, and is counted here for every tick it keeps it up.
//! - **Push**: a push the server sent (ClientboundSetEntityMotionPacket, an explosion's knockback)
//!   that the client's next tick took less than [`TAKEN`] of, along the push. One it took less
//!   than [`PARTIAL`] of, short by at least [`MIN_SHORT`], is a partial push: it only logs.
//! - **Step**: a tick on the ground, with no push, that climbed more than vanilla's step (0.6
//!   blocks) above where the replay ended.
//! - **Backward sprint**: a sprint said on [`SPRINT_TICKS`] ticks in a row with the backward key
//!   held and not the forward one, out of water. `LocalPlayer.aiStep` stops a sprint with no
//!   forward impulse before the tick moves, and the client says STOP with that tick's keys
//!   (`sendChanges`: the input, the sprint, then the move), so vanilla never says both. Horizon's
//!   own client may sprint with a controller stick pushed forward too little to set the forward
//!   flag, or sideways, but never with the stick back far enough to set the backward one. The
//!   replay plays such ticks walking.
//! - **Unsent**: more than [`UNSENT_TICKS`] client ticks without a position. Vanilla's client sends
//!   one at least every 20 ticks (`LocalPlayer.sendPosition`'s reminder), standing still or not: a
//!   client that holds its moves back to send them later (a blink) goes longer.
//!
//! Only ticks the replay can judge count: none excused or in the drift after an excuse, none in
//! water, gliding, swimming, flying or riding, none in the first [`WARMUP`] ticks of a replay
//! started again from lost history (the ground and sneak it started from are guesses), and none in
//! or just after a burst of ticks heard together with an item in use (the replay can't tell which
//! of them the server's use slowed).
use super::record::Change;
use super::{Over, Played, Replay};

/// The least a tick must go farther across than the replay to count as ahead, in blocks (a tenth
/// of a block a second): below it is float noise.
pub const MIN_AHEAD: f64 = 0.005;
/// The most one entity or player near a player moves it across in a tick, in blocks
/// (`Entity.push`: 0.05 on each axis, from the overlap after the move, `LivingEntity.aiStep`).
pub const ENTITY_PUSH: f64 = 0.075;
/// The least push, in blocks a tick, that is judged.
pub const MIN_PUSH: f64 = 0.1;
/// The least share of a push along itself that a client takes.
pub const TAKEN: f64 = 0.6;
/// The share of a push below which a tick short of it by [`MIN_SHORT`] is a partial push.
pub const PARTIAL: f64 = 0.9;
/// The least a partial push falls short, in blocks: the prediction's own tolerance.
pub const MIN_SHORT: f64 = 0.03;
/// The most a tick ending on the ground may climb above the replay (vanilla's step is 0.6).
pub const STEP: f64 = 0.65;
/// The most client ticks in a row without a position.
pub const UNSENT_TICKS: u32 = 25;
/// The most one catch-up weighs.
pub const MOST_WEIGHT: f32 = 4.0;
/// The ticks at the start of a replay that aren't judged.
pub const WARMUP: u8 = 40;
/// The ticks after a burst with an item in use that aren't judged.
const AFTER_USE: u8 = 20;
/// Ticks in a row of a backward sprint before it counts, and between two counts while it goes on.
pub const SPRINT_TICKS: u32 = 3;
const SPRINT_EVERY: u32 = 10;

/// What the replay keeps for the rules.
#[derive(Clone, Debug, Default)]
pub struct Movement {
    warmup: u8,
    /// The push the next tick takes, if one came since the last tick played.
    push: Option<[f64; 3]>,
    /// Client ticks since the last one with a position.
    unsent: u32,
    /// Ticks still unjudged after a burst with an item in use (what it left the replay's velocity
    /// off by dies out).
    unsure: u8,
    /// Ticks in a row the client said it sprinted backward.
    backward: u32,
    /// Ticks left whose pushes aren't judged after the client attacked.
    attacked: u8,
    /// How far the last tick played landed from the replay ([`Played::off`]).
    last_off: Option<[f64; 3]>,
}

/// What the client's packets told of a tick played.
#[derive(Clone, Copy, Debug)]
pub struct Heard {
    /// A move with a position.
    pub position: bool,
    /// An attack ([`super::record::ClientTick::attacked`]).
    pub attacked: bool,
    /// One of several ticks heard together.
    pub burst: bool,
}

/// What a catch-up's ticks came to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MovementOver {
    /// Blocks gone farther across than the replay, and on how many ticks.
    pub ahead: f64,
    pub ahead_ticks: u32,
    /// Pushes taken less than [`TAKEN`], the least share taken, and the least any of them fell
    /// short across, in blocks (infinite for one short only upward, where no entity pushes).
    pub pushes: u32,
    pub taken: f64,
    pub push_short: f64,
    /// Pushes taken less than [`PARTIAL`] but not less than [`TAKEN`] (log only).
    pub partial: u32,
    /// Counts of a backward sprint ([`SPRINT_TICKS`] in a row, then one every [`SPRINT_EVERY`]).
    pub sprints: u32,
    /// Ticks that stepped higher than [`STEP`].
    pub steps: u32,
    /// Runs of [`UNSENT_TICKS`] ticks without a position.
    pub unsent: u32,
    /// The tick that went farthest ahead, or the last one that broke another rule.
    pub worst: Option<Played>,
}

impl MovementOver {
    /// Whether any rule counted.
    pub fn counted(&self) -> bool {
        *self != Self::default()
    }

    /// What it weighs on the check's level: 2 for each rule broken, and the blocks ahead when the
    /// speed rule acts (`speed_acts`), at most [`MOST_WEIGHT`].
    pub fn weight(&self, speed_acts: bool) -> f32 {
        let broken = self.pushes + self.steps + self.unsent + self.sprints;
        let ahead = if speed_acts { self.ahead as f32 } else { 0.0 };
        (ahead + 2.0 * broken as f32).min(MOST_WEIGHT)
    }

    /// What only logs: the blocks ahead while the speed rule doesn't act, and 2 for each partial
    /// push.
    pub fn shadow(&self, speed_acts: bool) -> f32 {
        let ahead = if speed_acts { 0.0 } else { self.ahead as f32 };
        ahead + 2.0 * self.partial as f32
    }

    /// What a turn the game excuses keeps: what the client's packets say whatever is around it (a
    /// position not sent, a backward sprint). When only `crowd` non-solid entities and players
    /// excused it ([`super::excuse::entities_only`]), also its steps (no such entity lifts a
    /// player), and its pushes if each fell short across by more than all of them could push.
    pub fn excused(&self, crowd: Option<u32>) -> Self {
        let mut kept = Self {
            unsent: self.unsent,
            sprints: self.sprints,
            ..Self::default()
        };
        if let Some(crowd) = crowd {
            kept.steps = self.steps;
            if self.push_short > ENTITY_PUSH * f64::from(crowd) {
                (kept.pushes, kept.taken, kept.push_short) =
                    (self.pushes, self.taken, self.push_short);
            }
        }
        if kept.counted() {
            kept.worst = self.worst;
        }
        kept
    }

    /// What the log says of it.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.ahead_ticks > 0 {
            let ticks = if self.ahead_ticks == 1 {
                "tick"
            } else {
                "ticks"
            };
            parts.push(format!(
                "went {:.3} blocks farther across than its keys allow ({} {ticks})",
                self.ahead, self.ahead_ticks
            ));
        }
        if self.pushes > 0 {
            parts.push(format!(
                "took {:.0}% of the server's push ({} pushes)",
                self.taken * 100.0,
                self.pushes
            ));
        }
        if self.partial > 0 {
            parts.push(format!(
                "took less than {:.0}% of the server's push ({} pushes, log only)",
                PARTIAL * 100.0,
                self.partial
            ));
        }
        if self.sprints > 0 {
            parts.push(format!("sprinted backward ({} times)", self.sprints));
        }
        if self.steps > 0 {
            parts.push(format!(
                "stepped up higher than a step ({} ticks)",
                self.steps
            ));
        }
        if self.unsent > 0 {
            parts.push(format!(
                "sent no position for {UNSENT_TICKS} ticks ({} times)",
                self.unsent
            ));
        }
        parts.join(", ")
    }
}

impl Movement {
    /// A replay started again from history the record no longer kept: what the client keeps that
    /// no move shows (the ground under it, its sneak) is unknown for a while.
    pub fn lost_history() -> Self {
        Self {
            warmup: WARMUP,
            ..Self::default()
        }
    }

    /// Whether the tick about to be played, with `keys` and the client's `said` sprint, sprints
    /// backward (out of water: a swimming sprint stops by other rules, `shouldStopSwimSprinting`).
    pub fn backward_sprint(
        &mut self,
        said: bool,
        keys: crate::sprint::Keys,
        body: &crate::motion::PlayerMotion,
    ) -> bool {
        let water = body.swimming || body.fluids.was_touching_water;
        let backward = said && keys.backward && !keys.forward && !water;
        self.backward = if backward { self.backward + 1 } else { 0 };
        backward
    }

    /// A change of the server's reaches the replay, with the body's velocity before it.
    pub fn pushed(&mut self, change: Change, before: horizon_core::geometry::Vec3) {
        let push = match change {
            Change::Velocity(v) => [v[0] - before.x, v[1] - before.y, v[2] - before.z],
            Change::Knockback(k) => k,
            _ => return,
        };
        let sum = self
            .push
            .map_or(push, |p| [p[0] + push[0], p[1] + push[1], p[2] + push[2]]);
        self.push = Some(sum);
    }
}

fn across(v: [f64; 3]) -> f64 {
    v[0].hypot(v[2])
}

/// How much farther across than the replay the client went on `p`.
fn ahead(p: &Played) -> f64 {
    let replay = [p.client[0] - p.off[0], 0.0, p.client[2] - p.off[2]];
    across(p.client) - across(replay)
}

impl Replay {
    /// The rules on a tick just played. `judged`: not excused, nor in the drift after an excuse.
    pub(super) fn judge_movement(
        &mut self,
        played: &Played,
        heard: Heard,
        judged: bool,
        over: &mut Over,
    ) {
        let Heard {
            position: has_position,
            attacked,
            burst,
        } = heard;
        const EXCLUDED: u8 =
            Played::WATER | Played::GLIDING | Played::SWIMMING | Played::FLYING | Played::RIDING;
        let m = &mut self.movement;
        let out = &mut over.movement;
        let off_before = m.last_off.replace(played.off);
        m.unsent = if has_position { 0 } else { m.unsent + 1 };
        if m.unsent > UNSENT_TICKS {
            m.unsent = 0;
            out.unsent += 1;
            out.worst = Some(*played);
        }
        let push = m.push.take();
        // An attack's own slowdown takes 0.4 of what the tick and the next move across: their
        // pushes are judged up only.
        if attacked {
            m.attacked = 2;
        }
        let attacking = m.attacked > 0;
        m.attacked = m.attacked.saturating_sub(1);
        if m.warmup > 0 {
            m.warmup -= 1;
            return;
        }
        if burst && (self.using.is_some() || self.use_window > 0) {
            m.unsure = AFTER_USE;
        }
        if m.unsure > 0 {
            m.unsure -= 1;
            return;
        }
        if !judged || played.state & EXCLUDED != 0 {
            return;
        }
        let client = played.client;
        let ahead = ahead(played);
        // With no direction key told the blatant check's slide rule judges it: honest clients
        // slide faster than the replay for a few ticks now and then (`super::SLIDE`).
        let keys = played.input & 0b1111 != 0;
        if has_position && keys && ahead >= MIN_AHEAD {
            out.ahead += ahead;
            out.ahead_ticks += 1;
            if out.worst.is_none_or(|w| self::ahead(&w) < ahead) {
                out.worst = Some(*played);
            }
        }
        let since = m.backward.checked_sub(SPRINT_TICKS);
        if since.is_some_and(|n| n.is_multiple_of(SPRINT_EVERY)) {
            out.sprints += 1;
            out.worst = Some(*played);
        }
        // A tick with no position is one the client moved less than 2.0E-4 in
        // (`LocalPlayer.sendPosition`): a push it stood through counts as any other.
        if let Some(p) = push {
            // Across and up apart: a client may drop either (an anti-knockback that keeps the
            // lift, or the other way round). Each: its size, and how far short of it the client
            // fell along it (the replay applied it).
            //
            // A client may take a push a tick before the replay does: the server sends a mob's
            // knockback as it happens, ahead of the ping that ends its tick, so the client can
            // handle it before it answers that ping. A push the tick before went along by
            // [`TAKEN`] of it, across and up alike, was taken then (the replay's push on top of
            // the velocity it left can't be measured against).
            let (off, early) = (played.off, off_before.unwrap_or_default());
            let across_p = p[0].hypot(p[2]);
            let along = |o: [f64; 3]| (o[0] * p[0] + o[2] * p[2]) / across_p;
            let up = |o: [f64; 3]| o[1] * p[1].signum();
            let parts = [
                (across_p, -along(off), along(early), true),
                (p[1].abs(), -up(off), up(early), false),
            ];
            // An attack's own slowdown cuts only the attacker's speed across.
            let judged = || {
                parts
                    .into_iter()
                    .filter(|&(size, .., across)| size >= MIN_PUSH && !(across && attacking))
            };
            let taken_early = judged().all(|(size, _, early, _)| early >= TAKEN * size);
            let least = judged()
                .filter(|_| !taken_early)
                .map(|(size, short, _, across)| (1.0 - short / size, short, across))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((taken, short, across)) = least {
                let short_across = if across { short } else { f64::INFINITY };
                if taken < TAKEN {
                    out.pushes += 1;
                    (out.taken, out.push_short) = if out.pushes == 1 {
                        (taken, short_across)
                    } else {
                        (out.taken.min(taken), out.push_short.min(short_across))
                    };
                    out.worst = Some(*played);
                } else if taken < PARTIAL && short >= MIN_SHORT {
                    out.partial += 1;
                }
            }
        }
        // A push this tick (a wind charge under the feet) may lift it more than a step.
        if push.is_none()
            && has_position
            && played.state & Played::GROUND != 0
            && client[1] > STEP
            && played.off[1] > 0.4
        {
            out.steps += 1;
            out.worst = Some(*played);
        }
    }
}
