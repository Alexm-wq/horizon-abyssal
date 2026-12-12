//! The `movement` check on the hub: what the replay's ticks counted
//! ([`super::prediction::movement`]), weighed on the player's level. Small counts add up until
//! they weigh [`AT_ONCE`] before they are flagged, so a client a little ahead does not write a line
//! for every tick. Without `speed_acts` the speed rule weighs a shadow score instead, which only
//! writes "would be kicked" lines.
use super::guest::Guest;
use super::hub::{HostEvent, Hub};
use super::prediction::movement::MovementOver;
use horizon_anticheat::Check;

/// The weight flagged at once.
const AT_ONCE: f32 = 0.5;
/// Server ticks after the client stops watching through another entity, or loads its level,
/// during which positionless ticks still don't count: the catch-up that held them may come that
/// much later, and a client that loaded sends its next position when it moves or at its reminder.
const QUIET_TICKS: u64 = 40;
/// The most server ticks a load keeps the unsent rule quiet: a client that never says it loaded
/// (ServerboundPlayerLoadedPacket) doesn't hold its positions back for good.
const MOST_LOADING_TICKS: u64 = 600;

/// Each server tick, for guest `g` at hub tick `tick`: whether its client sends no positions now.
pub(super) fn quiet(g: &mut Guest, tick: u64) {
    let m = &mut g.anticheat.movement;
    let loading = g.loading || m.level_loading;
    m.loading_since = loading.then(|| m.loading_since.unwrap_or(tick));
    let loads = m
        .loading_since
        .is_some_and(|since| tick - since <= MOST_LOADING_TICKS);
    if g.watching || loads {
        m.quiet_until = tick + QUIET_TICKS + 1;
    }
}

impl Hub {
    /// Guest `i`'s catch-up counted `m` in `dimension`.
    pub(super) fn anticheat_movement(
        &mut self,
        i: usize,
        m: &MovementOver,
        dimension: &str,
        events: &mut Vec<HostEvent>,
    ) {
        let now = self.ticks as f64 * 50.0;
        // Vanilla's client sends no position while the camera is another entity or its level
        // loads ([`horizon_anticheat::movement::State::quiet_until`]), and moves with no push
        // (an explosion's) before it has loaded.
        let g = &self.guests[i];
        let quiet = g.watching || self.ticks < g.anticheat.movement.quiet_until;
        let m = &if quiet {
            MovementOver {
                unsent: 0,
                pushes: 0,
                partial: 0,
                ..*m
            }
        } else {
            *m
        };
        let Some(ac) = self.anticheat.as_deref_mut() else {
            return;
        };
        if !ac.config.runs(Check::Movement)
            || !m.counted()
            || !self.guests[i].left_reason.is_empty()
        {
            return;
        }
        let c = &ac.config.movement;
        let (acts, kick, decay) = (c.speed_acts, c.kick, c.decay);
        let (weight, would) = self.guests.update(i, |g| {
            let state = &mut g.anticheat.movement;
            let shadow = m.shadow(acts);
            let would = (shadow > 0.0)
                .then(|| state.shadow(shadow, kick, decay, now))
                .flatten();
            (state.pend(m.weight(acts), AT_ONCE, decay, now), would)
        });
        let worst = m.worst.map_or(String::new(), |p| {
            format!("; {}, dim {dimension}", p.describe())
        });
        if let Some(level) = would {
            let name = &self.guests[i].name;
            ac.write_log(&format!(
                "{name} would be kicked by movement's log-only rules (level {level:.1} of {kick}): {}{worst}; log only",
                m.describe()
            ));
        }
        if let Some(weight) = weight {
            let detail = format!("{}{worst}", m.describe());
            self.flag(i, Check::Movement, weight, &detail, events);
        }
    }
}
