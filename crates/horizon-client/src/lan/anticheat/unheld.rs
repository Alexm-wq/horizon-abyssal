//! `ground` on claims the main rule ([`Hub::anticheat_ground`]) lets stand: a claim made standing
//! still while the server has the player at rest, and one with a block somewhere in the band under
//! the feet (any block there stops the main rule judging, whatever its shape). Such a claim is
//! unheld when the blocks' own shapes hold nothing under the feet: a client held a little above a
//! floor, still or moving, or standing on a fluid.
//!
//! An honest client claims it only on a block the server doesn't have (one it predicted placing,
//! one gone on the server it hasn't heard of yet): it is told the blocks under it at the first such
//! claim, and falls once that arrives. So the claims are weighed only after the client has answered
//! for [`GRACE`] server ticks past the first one (the replay's record of its pongs; the server's
//! own ticks where nothing records, twice as many), however late its packets come (but no longer
//! than [`UNANSWERED`] ticks), and from then on by the server ticks since the unheld claim before,
//! so a client that sends one a second weighs as much as one that sends one a tick, and claims
//! that arrive together after a stall weigh as the stall did, not by how many there are: the
//! others heard on the same server tick are dropped without weighing.
//!
//! Not judged at all: shapes that depend on the entity (scaffolding, powder snow), what the main
//! rule doesn't judge (boats and the other carriers, moving pistons, unloaded chunks, creative,
//! spectators, gliders), a riding player, and one still loading in.

use super::GroundRefusal;
use crate::collisions::SceneCollisions;
use crate::lan::hub::{HostEvent, Hub, TickCtx};
use horizon_anticheat::Check;
use horizon_core::geometry::{Aabb, Vec3};

/// Server ticks the client answers for after the first unheld claim before the claims weigh.
const GRACE: u64 = 40;

/// Server ticks after the first unheld claim from which the claims weigh, answered or not: a
/// client that keeps its pongs back is not given the grace for good. A frozen client sends nothing
/// meanwhile, and the first claims after it come after it heard the blocks.
const UNANSWERED: u64 = 200;

/// Server ticks between two unheld claims after which the second starts anew: ten times the
/// longest a vanilla client goes without a position.
const GAP: u64 = 200;

/// The level an unheld claim weighs for each server tick since the unheld claim before it, and the
/// most ticks one claim weighs: 4 a second against the check's decay of 2.
const WEIGHT: f32 = 0.2;
const MOST: u64 = 100;

/// How far under the feet the probe looks for a shape, and how much wider than the body it is
/// (an edge the client stands a hair off).
const PROBE: f64 = 0.06;
const WIDER: f64 = 0.03;

impl Hub {
    /// Guest `i`'s claim of the ground at `to`, before the main rule: `Some` with the verdict when
    /// it is an unheld claim past its grace that the main rule wouldn't flag itself; None to leave
    /// it to the main rule. `stands`: the move's own collision stood on something.
    pub(super) fn unheld_claim(
        &mut self,
        i: usize,
        to: [f64; 3],
        stands: bool,
        still: bool,
        ctx: &TickCtx,
        events: &mut Vec<HostEvent>,
    ) -> Option<Option<GroundRefusal>> {
        let held = if stands {
            Some(true)
        } else {
            let from = self.guests[i].position;
            let start = self.shapes_hold(i, [from[0], to[1], from[2]], ctx);
            self.shapes_hold(i, to, ctx)
                .zip(start)
                .map(|(here, start)| here || start)
        };
        if held != Some(false) {
            self.guests.update(i, |g| g.anticheat.unheld = None);
            return None;
        }
        // What the main rule makes of the claim: it flags a move, and a still claim in a fall at a
        // spot not dropped before, with nothing at all in the band under it; it lets stand, and
        // tells the client nothing, a still claim at rest and any with a block in that band.
        let still_at_rest = still && !self.falling(i);
        let main = self.ground_holds(i, to, ctx);
        let judged = main.is_some()
            && !still_at_rest
            && (!still || self.guests[i].anticheat.ground_refused != Some(to));
        let unsent = still_at_rest || main.is_none();
        let ticks = self.ticks;
        let (since, last) = match self.guests[i].anticheat.unheld {
            Some((since, last)) if ticks.saturating_sub(last) <= GAP => (since, last),
            _ => {
                // The first: told the blocks under it at once, as a ghost block's client must be.
                if unsent {
                    self.send_blocks_under_claim(i, to, false, ctx);
                }
                (ticks, ticks)
            }
        };
        let answered = match self.guests[i].record.as_deref() {
            Some(record) => {
                record.seen().is_some_and(|seen| seen >= since + GRACE)
                    || ticks >= since + UNANSWERED
            }
            None => ticks >= since + 2 * GRACE,
        };
        self.guests
            .update(i, |g| g.anticheat.unheld = Some((since, ticks)));
        if !answered || judged {
            return None;
        }
        let weighs = ticks.saturating_sub(last).min(MOST);
        if weighs > 0 {
            let detail = format!(
                "claims the ground over nothing for {:.1} s at {:.2} {:.2} {:.2}",
                ticks.saturating_sub(since) as f64 / 20.0,
                to[0],
                to[1],
                to[2]
            );
            self.flag(i, Check::Ground, WEIGHT * weighs as f32, &detail, events);
        }
        let ac = self.anticheat.as_deref()?;
        if ac.config.ground.setback == 0.0 {
            return Some(None);
        }
        // Dropped, weighed or not: a claim dropped again (`GroundRefusal::Again`) would count toward
        // vanilla's floating kick, which a burst's would reach at once.
        Some(Some(if self.guests[i].left_reason.is_empty() {
            GroundRefusal::Dropped
        } else {
            GroundRefusal::Kicked
        }))
    }

    /// Whether the blocks' own shapes hold guest `i`'s feet at `to`; None: not judged.
    fn shapes_hold(&self, i: usize, to: [f64; 3], ctx: &TickCtx) -> Option<bool> {
        let g = &self.guests[i];
        // Loading in, until the server stops waiting (`Hub::hover_excused`): a client that never
        // says it loaded is not excused for good.
        let loading = g.loading && self.ticks < g.loading_exempt_until;
        if g.creative() || g.spectator() || g.fall_flying || g.vehicle.is_some() || loading {
            return None;
        }
        let binding = ctx.collision?;
        if !ctx.world.loaded(to[0].floor() as i32, to[2].floor() as i32) {
            return None;
        }
        let half = f64::from(g.dimensions().width) / 2.0 + WIDER;
        // A fence or a wall reaches a half block up out of its cell.
        let lo = [to[0] - half, to[1] - 1.5 - PROBE, to[2] - half].map(|v| v.floor() as i32);
        let hi = [to[0] + half, to[1], to[2] + half].map(|v| v.floor() as i32);
        for x in lo[0]..=hi[0] {
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    let state = ctx.world.block(x, y, z);
                    if binding.has_context_rule(state) && !self.encoder.has_fluid(state.0) {
                        return None;
                    }
                }
            }
        }
        if ctx
            .entities
            .iter()
            .any(|e| super::carries_player(&e.kind, e.position, to))
            || super::near_moving_piston(&ctx.world.moving_pistons, to)
        {
            return None;
        }
        let feet = Aabb::new(
            Vec3::new(to[0] - half, to[1], to[2] - half),
            Vec3::new(to[0] + half, to[1] + 0.1, to[2] + half),
        );
        let mut scene = SceneCollisions {
            world: ctx.world,
            binding,
            subject: None,
        };
        let down = Vec3::new(0.0, -PROBE, 0.0);
        // A support probe, as `ground_holds`'s: it asks the blocks, it moves nothing.
        #[allow(clippy::disallowed_methods)]
        let held = scene
            .resolve(feet, down, 0.0, false)
            .is_ok_and(|done| done.y > down.y);
        Some(held)
    }
}
