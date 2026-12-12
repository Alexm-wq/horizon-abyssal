//! `combat` beyond the tick being heard ([`horizon_anticheat::combat::Context`]): where the targets
//! are, the states the server has the player in, and the replay's ticks for a critical hit's fall.
use super::super::entity::EntityState;
use super::super::guest::Guest;
use super::super::hub::Hub;
use horizon_anticheat::combat::{Foul, Hint, Replayed, Seen};

/// The items whose use ends only when the client lets go (or the server ends it, which the
/// server's own flag shows at once): no use of theirs ends by itself on one side before the other.
const HELD_USES: [&str; 5] = [
    "minecraft:shield",
    "minecraft:bow",
    "minecraft:crossbow",
    "minecraft:trident",
    "minecraft:spyglass",
];

/// What a target's position may be off from where the server has it, in blocks, besides its own
/// speed over the client's ping: the middle of a box taken as 0.9 above its feet.
const TARGET_SLACK: f64 = 0.6;
/// Server ticks besides the ping that a target may have moved since the client picked it, for
/// targets far apart ([`Foul::WideTargets`], the swap hint): the tick of the attack and the next.
const PICK_TICKS: u64 = 2;
/// Ticks more for the look ([`Seen::size`]): a client draws others where they were, catching up
/// over three ticks (`LivingEntity.lerpSteps`), and both sides tick in their own phase. Only the
/// look gets them: a client aiming where it draws a running player is a person, and far-apart
/// targets keep their tighter window.
const DRAWN_TICKS: u64 = 3;
/// The ping, in server ticks, taken for a client the replay doesn't record (300 ms).
const UNKNOWN_PING: u64 = 6;
/// The jump key in ServerboundPlayerInputPacket's flags.
const JUMP: u8 = 16;
/// How much farther than a player's box a mob's may reach from its middle, in blocks, for the look
/// ([`Seen::size`]): the widest common ones (a horse, a spider, an iron golem, a ravager) are
/// within it.
const MOB_SLACK: f64 = 1.0;
/// Entities whose box may reach much farther (a ghast is four blocks wide, a slime and a painting
/// up to that, an interaction any size): their slack is [`BIG_SLACK`].
const BIG: [&str; 9] = [
    "minecraft:ghast",
    "minecraft:happy_ghast",
    "minecraft:ender_dragon",
    "minecraft:wither",
    "minecraft:giant",
    "minecraft:slime",
    "minecraft:magma_cube",
    "minecraft:painting",
    "minecraft:interaction",
];
const BIG_SLACK: f64 = 3.0;

impl Hub {
    /// Where the server has entity `target` for guest `i`'s attack, with how far it may have moved
    /// since the guest's client saw it: its speed over the client's ping and [`PICK_TICKS`] more, and
    /// [`DRAWN_TICKS`] more of it for the look.
    fn combat_seen(&self, i: usize, target: i32, entities: &[EntityState]) -> Option<Seen> {
        let g = &self.guests[i];
        let ping = g
            .record
            .as_deref()
            .and_then(|r| r.seen())
            .map_or(UNKNOWN_PING, |seen| self.ticks.saturating_sub(seen))
            .min(40);
        let (at, velocity, size) = if let Some(other) = self
            .guests
            .iter()
            .find(|o| o.entity_id == target && o.conn != g.conn && o.dimension == g.dimension)
        {
            (other.position, other.known_movement, 0.0)
        } else {
            let e = entities.iter().find(|e| e.id == target)?;
            let size = if BIG.contains(&e.kind.as_str()) {
                BIG_SLACK
            } else {
                MOB_SLACK
            };
            (e.position, e.velocity, size)
        };
        let speed =
            (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2])
                .sqrt()
                .min(4.0);
        let slack = speed * (ping + PICK_TICKS) as f64 + TARGET_SLACK;
        let size = size + speed * DRAWN_TICKS as f64;
        let at = [at[0], at[1] + 0.9, at[2]];
        at.iter()
            .all(|v| v.is_finite())
            .then_some(Seen { at, slack, size })
    }

    /// Guest `i`'s attack on `target` as `combat` judges it beyond the tick: the tick's own foul
    /// (`foul`, from [`horizon_anticheat::combat::Attacks`]) made wide where its two targets are
    /// far apart. The hints it gives are logged.
    pub(super) fn combat_attack(
        &mut self,
        i: usize,
        target: i32,
        foul: Option<Foul>,
        entities: &[EntityState],
    ) -> Option<Foul> {
        let seen = self.combat_seen(i, target, entities);
        let now = self.ticks;
        let mut hints = Vec::new();
        let foul = self.guests.update(i, |g| {
            let eye_height = if g.sneaking { 1.27 } else { 1.62 };
            let eye = [g.position[0], g.position[1] + eye_height, g.position[2]];
            let foul = foul.map(|f| g.anticheat.combat.widen(f, seen, eye, now));
            let yaw = g.yaw;
            g.anticheat.combat.given(yaw);
            let m = g.known_movement;
            let moved = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().min(10.0);
            g.anticheat
                .combat
                .attack(target, seen, eye, moved, now, &mut hints);
            let using = held_use(g) && g.living_flags & 1 != 0;
            g.anticheat.combat.attacked_in(using, now, &mut hints);
            // Player.canCriticalAttack: off the ground, as the server has the player.
            if !g.on_ground
                && let Some(record) = g.record.as_deref()
            {
                g.anticheat.combat.falling_attack(record.ended());
            }
            foul
        });
        for hint in hints {
            self.combat_hint(i, hint);
        }
        foul
    }

    /// ServerboundClientTickEndPacket from guest `i`, for `combat`: the states the server has the
    /// player in, and the attacks the replay has played the ticks of since. The tick's wide swap
    /// its look doesn't face is the foul.
    pub(super) fn combat_tick_end(&mut self, i: usize) -> Option<Foul> {
        let now = self.ticks;
        let mut hints = Vec::new();
        let foul = self.guests.update(i, |g| {
            let seen = g.record.as_deref().and_then(|r| r.seen());
            let states = [
                g.menu.as_ref().map(|_| g.menu_generation),
                g.sleeping.then_some(0),
            ];
            let using = g.heard_use.is_some();
            let foul = g
                .anticheat
                .combat
                .tick_end(seen, states, using, now, &mut hints);
            if let (Some(record), Some(replay)) = (g.record.as_deref(), g.replay.as_deref()) {
                let (played, kept) = (replay.played(), &replay.ticks);
                let tick = |n: u64| {
                    let back = usize::try_from(played.checked_sub(n)?).ok()?;
                    let p = kept.get(kept.len().checked_sub(back + 1)?)?;
                    let replay_ground = p.state & super::super::prediction::Played::GROUND != 0;
                    // `ground` is the two agreeing about the ground.
                    let said_ground = replay_ground == p.ground;
                    Some(Replayed {
                        replay_ground,
                        said_air: !said_ground,
                        client_dy: p.client[1],
                        offset: p.offset,
                        jump: p.input & JUMP != 0,
                    })
                };
                let excused = replay.excused();
                g.anticheat
                    .combat
                    .judge_crits(played, record.ended(), excused, tick, &mut hints);
            }
            foul
        });
        for hint in hints {
            self.combat_hint(i, hint);
        }
        foul
    }

    /// ServerboundMovePlayerPacket with a turn from guest `i`: the look its tick reports, for
    /// [`Foul::OffLook`].
    pub(in crate::lan) fn combat_turned(&mut self, i: usize, yaw: f32) {
        if self.anticheat.is_some() {
            self.guests.update(i, |g| g.anticheat.combat.turned(yaw));
        }
    }

    /// A [`Hint`] for guest `i`: a line in the log, at most one each five seconds of each kind.
    fn combat_hint(&mut self, i: usize, hint: Hint) {
        let now = self.ticks;
        if !self.guests[i].left_reason.is_empty() {
            return;
        }
        let (write, name) = self.guests.update(i, |g| {
            (g.anticheat.combat.hinted(hint, now), g.name.clone())
        });
        if write && let Some(ac) = self.anticheat.as_deref_mut() {
            ac.write_log(&format!(
                "{name} would fail combat: {}; log only",
                hint.describe()
            ));
        }
    }
}

/// Whether a drop (ServerboundPlayerActionPacket's DROP_ALL_ITEMS or DROP_ITEM, `action` 4 or 5)
/// from guest `g` ends the use the hub heard: every item of [`HELD_USES`] stacks to one, so a drop
/// from the main hand in use leaves it empty, and the client stops using it
/// (`LivingEntity.updatingUsingItem`).
pub(in crate::lan) fn drop_ends_use(g: &Guest, action: i32) -> bool {
    matches!(action, 4 | 5) && g.heard_use == Some(false) && held_use(g)
}

/// The client said it uses an item it lets go of itself (a shield, a bow...) and hasn't let go.
fn held_use(g: &Guest) -> bool {
    let stack = match g.heard_use {
        Some(true) => g.offhand.as_ref(),
        Some(false) => g.inventory.get(g.selected).and_then(Option::as_ref),
        None => return false,
    };
    stack.is_some_and(|s| HELD_USES.contains(&&*s.item))
}
