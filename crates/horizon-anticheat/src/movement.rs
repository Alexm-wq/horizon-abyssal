//! `movement`'s state for one player (horizon-client's `lan::prediction::movement` has the rules):
//! the weight its small counts add up to before a flag, and the shadow score of its speed rule.
//!
//! The speed rule (a client farther across than its keys allow, tick after tick) acts only with
//! `speed_acts`: until then it weighs a shadow score with the check's own `kick` and `decay`, and a
//! score that reaches the kick is a line in the log ("would be kicked"), at most once a minute.

/// What the hub keeps of `movement` for a player.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// Weight counted and not yet flagged ([`State::pend`]).
    pending: f32,
    /// When `pending` last changed, in milliseconds of the server's clock.
    pending_at: f64,
    /// The server tick before which the unsent and push rules don't count: the client sends no
    /// position while it watches through another entity (`LocalPlayer.sendPosition`,
    /// `isControlledCamera`) or before it has loaded its level (`sendChanges`, `hasClientLoaded`),
    /// only its tick ends, and takes no push before then.
    pub quiet_until: u64,
    /// The client is loading the level the server moved it to (a level change's respawn, which
    /// keeps the player and its `loading` off), until its ServerboundPlayerLoadedPacket.
    pub level_loading: bool,
    /// The server tick the client started loading (`loading` or `level_loading`), while it does.
    pub loading_since: Option<u64>,
    shadow: f32,
    /// When the shadow score last changed, and when it last said it would kick, in milliseconds
    /// of the server's clock.
    shadow_at: f64,
    said: Option<f64>,
}

/// Milliseconds between two "would be kicked" lines for one player.
const SAID_EVERY_MS: f64 = 60_000.0;

impl State {
    /// Adds `weight` to the weight not yet flagged at `now` (milliseconds of the server's clock),
    /// which loses `decay` a second as the level does. Some(weight) once it reaches `at_once`, which
    /// starts it again.
    pub fn pend(&mut self, weight: f32, at_once: f32, decay: f32, now: f64) -> Option<f32> {
        let seconds = ((now - self.pending_at) / 1000.0).max(0.0) as f32;
        let weight = if weight > 0.0 { weight } else { 0.0 };
        self.pending = (self.pending - decay * seconds).max(0.0) + weight;
        self.pending_at = now;
        (self.pending >= at_once).then(|| std::mem::take(&mut self.pending))
    }

    /// Adds `weight` to the shadow score at `now` (milliseconds of the server's clock), which loses
    /// `decay` a second. Some(score) when it reaches `kick` and hasn't said so for a minute.
    pub fn shadow(&mut self, weight: f32, kick: f32, decay: f32, now: f64) -> Option<f32> {
        let seconds = ((now - self.shadow_at) / 1000.0).max(0.0) as f32;
        let weight = if weight > 0.0 { weight } else { 0.0 };
        self.shadow = ((self.shadow - decay * seconds).max(0.0) + weight).min(200.0);
        self.shadow_at = now;
        let due = self.said.is_none_or(|at| now - at >= SAID_EVERY_MS);
        (kick > 0.0 && self.shadow >= kick && due).then(|| {
            self.said = Some(now);
            self.shadow
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shadow_says_it_would_kick_once_a_minute() {
        let mut s = State::default();
        assert_eq!(s.shadow(4.0, 8.0, 0.25, 0.0), None);
        // Four seconds later one level is gone: 3 + 4 is still short.
        assert_eq!(s.shadow(4.0, 8.0, 0.25, 4_000.0), None);
        assert_eq!(s.shadow(2.0, 8.0, 0.25, 4_000.0), Some(9.0));
        assert_eq!(s.shadow(4.0, 8.0, 0.25, 5_000.0), None);
        assert!(s.shadow(4.0, 8.0, 0.25, 64_000.0).is_none());
        assert!(s.shadow(8.0, 8.0, 0.25, 64_000.0).is_some());
        // NaN weighs nothing.
        let mut s = State::default();
        assert_eq!(s.shadow(f32::NAN, 8.0, 0.25, 0.0), None);
    }

    #[test]
    fn small_counts_flag_together_unless_they_die_out_between() {
        let mut s = State::default();
        assert_eq!(s.pend(0.3, 0.5, 0.25, 0.0), None);
        assert_eq!(s.pend(0.3, 0.5, 0.25, 0.0), Some(0.6));
        // Starts again; two seconds lose 0.5, so 0.3 then 0.3 apart never get there.
        assert_eq!(s.pend(0.3, 0.5, 0.25, 0.0), None);
        assert_eq!(s.pend(0.3, 0.5, 0.25, 2_000.0), None);
        assert_eq!(s.pend(0.3, 0.5, 0.25, 4_000.0), None);
    }
}
