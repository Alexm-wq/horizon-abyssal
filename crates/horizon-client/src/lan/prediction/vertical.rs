//! The blatant check's vertical rules beside the sustained hover ([`super::Replay`]'s
//! `air_hover_ticks`): a client that holds itself a little above where vanilla's movement puts it,
//! one that falls slower than gravity lets it, and one whose own setbacks keep finding it at it.
//!
//! - A low hover: the hover rule needs the client 0.55 above the replay, which a client held
//!   half a block over the ground never is (the replay lands first). A tick whose own move is
//!   about level (held, a slow climb, a slow sink) and ends [`LOW_HOVER`] or more above the replay
//!   goes on the hover's run too; on a fluid's surface, where the replay sinks into it,
//!   [`LOW_HOVER_FLUID`].
//! - A glide: in the air vanilla's vertical speed follows `v' = (v - g) * 0.98`, so a client and a
//!   replay that differ in it come together by 2 % a tick, whatever went wrong between them (a
//!   jump a tick early, a push missed). A client that ends [`GLIDE`] or more above the replay on
//!   tick after tick without that offset shrinking is pushed up by something the replay doesn't
//!   have: [`GLIDE_TICKS`] such ticks make a run, and each one from then on is gross. The run
//!   goes up two for such a tick and down one for any other move, so a lie that changes from tick
//!   to tick (every other tick shrinking, or under [`GLIDE`]) still builds it, where more than a
//!   third of the airborne moves keep their offset.
//! - Silent ticks: a still client sends its position once in 20 ticks, and nothing between, so a
//!   hover held still came to a candidate a second, and took the run ten seconds to start and its
//!   gross ticks one a second after that. A vanilla client in the air always falls, and with it
//!   sends its position each tick: the ticks it said nothing after a move in the air are ticks it
//!   held still in the air. A candidate with a position counts those before it (up to
//!   [`SILENT_MOST`]) on the hover's run, and, once the run is gross, as gross ticks too, where
//!   the move before the silence was a candidate as well: a held hover is bracketed by its
//!   reminders, and a still state the rules don't judge (sneaking on a ladder, pinned under a
//!   ceiling in water) lends its silence to no single miss of the replay's on the way out of it.
//!   A tick without a position that still says the ground flag (a turn) is judged on the run
//!   itself, so it is not silent.
//! - The check's own setback: a setback for one of these runs starts the replay again at the
//!   setback's point, which used to end the run too, so a client that went straight back to it
//!   was given the whole run again each time, and some never reached the kick. The run is kept
//!   through that restart (and only that one): a client that goes back to hovering is gross again
//!   at once, and one that doesn't ends the run as any other move does.

use horizon_core::geometry::Vec3;

use super::Played;
use super::window::codec::{R, W};
use crate::motion::PlayerMotion;

/// The least a nearly level airborne move may end above the replay to go on the hover's run.
const LOW_HOVER: f64 = 0.05;

/// The same on a fluid's surface (the replay in water or lava at the end of the tick).
const LOW_HOVER_FLUID: f64 = 0.1;

/// The client's own vertical move that counts as nearly level: held up, a slow climb or sink.
const LEVEL_DOWN: f64 = -0.1;
const LEVEL_UP: f64 = 0.15;

/// The least a glide tick ends above the replay, and how much less than the tick before it may
/// end there and still go on the run: an offset vanilla's drag shrinks loses 2 % of itself a tick,
/// more than this for any offset of [`GLIDE`] or more.
const GLIDE: f64 = 0.03;
const GLIDE_SLACK: f64 = 2.0e-4;

/// Glide ticks in a row from which they are gross.
pub(super) const GLIDE_TICKS: u8 = 12;

/// The glide run: up [`GLIDE_UP`] for a glide tick, down one for any other move, gross from
/// [`GLIDE_RUN`], and never over [`GLIDE_MOST`], so the ticks after a long glide are soon under it.
const GLIDE_UP: u8 = 2;
pub(super) const GLIDE_RUN: u8 = GLIDE_TICKS * GLIDE_UP;
const GLIDE_MOST: u8 = 2 * GLIDE_RUN;

/// The most silent ticks a candidate counts: a vanilla client's reminder comes on the twentieth.
const SILENT_MOST: u8 = 19;

/// What the replay's body is doing that changes its fall: none of these rules judge it.
fn exempt(body: &PlayerMotion) -> bool {
    body.status.slow_falling
        || body.status.levitation.is_some()
        || body.on_climbable
        || body.in_powder_snow
        || body.stuck_multiplier != Vec3::ZERO
}

/// Not the body's own movement, or not its legs': none of these rules judge it.
const EXCLUDED: u8 = Played::GLIDING | Played::SWIMMING | Played::FLYING | Played::RIDING;

/// Whether an airborne move (`said_air`) is a low hover: about level, and ending well above the
/// replay. A candidate for the hover's run beside `is_air_hover_candidate`.
pub(super) fn low_hover(played: &Played, said_air: bool, body: &PlayerMotion) -> bool {
    let fluid = played.state & Played::WATER != 0 || body.is_in_lava();
    let least = if fluid { LOW_HOVER_FLUID } else { LOW_HOVER };
    said_air
        && !exempt(body)
        && played.state & EXCLUDED == 0
        && (LEVEL_DOWN..LEVEL_UP).contains(&played.client[1])
        && played.off[1] >= least
}

/// Whether a gross airborne tick was vertical: a climb faster than any jump (`is_gross_air_fly`'s
/// rise).
fn rises(played: &Played) -> bool {
    played.client[1] >= 0.65 && played.off[1] >= 0.55
}

/// One replay's vertical runs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertical {
    /// The last move's vertical offset, where it was an airborne tick a glide could go on from.
    pub(crate) fall_off: Option<f64>,
    /// The glide run ([`GLIDE_RUN`]).
    pub(crate) glide: u8,
    /// The last gross tick was vertical: the setback it brings is one [`Vertical::restart`] keeps
    /// the runs through.
    pub(crate) vertical_gross: bool,
    /// The last move said the client was in the air, and the ticks since it without a position
    /// that said nothing else.
    pub(crate) last_air: bool,
    pub(crate) silent: u8,
    /// The last move with a ground flag was a hover candidate.
    pub(crate) last_candidate: bool,
    /// The silent ticks the tick being played counts ([`Vertical::silence`]).
    pub(crate) covered: u8,
}

impl Vertical {
    /// For a replay keyframe ([`super::window::codec`]).
    pub(crate) fn put(&self, w: &mut W) {
        w.opt(self.fall_off, W::f64);
        w.u8(self.glide);
        w.bool(self.vertical_gross);
        w.bool(self.last_air);
        w.u8(self.silent);
        w.bool(self.last_candidate);
        w.u8(self.covered);
    }

    pub(crate) fn get(r: &mut R) -> Result<Self, String> {
        Ok(Self {
            fall_off: r.opt(R::f64)?,
            glide: r.u8()?,
            vertical_gross: r.bool()?,
            last_air: r.bool()?,
            silent: r.u8()?,
            last_candidate: r.bool()?,
            covered: r.u8()?,
        })
    }

    /// A played tick: whether it is a gross glide tick. `said_air` is the move's ground flag (None
    /// without a move), `exempted` whether the tick was excused.
    pub(super) fn glide(
        &mut self,
        played: &Played,
        said_air: Option<bool>,
        body: &PlayerMotion,
        exempted: bool,
    ) -> bool {
        // An excused tick brackets no silence, even one that was a hover candidate.
        if exempted {
            self.silent = 0;
            self.last_candidate = false;
        }
        let Some(said_air) = said_air else {
            return false;
        };
        let airborne = said_air
            && !exempt(body)
            && played.state & (EXCLUDED | Played::GROUND | Played::WATER) == 0
            && !body.is_in_lava()
            && played.client[1] < 0.65;
        let off = played.off[1];
        let candidate =
            airborne && off >= GLIDE && self.fall_off.is_some_and(|last| off >= last - GLIDE_SLACK);
        self.fall_off = (airborne && !exempted).then_some(off);
        self.glide = if exempted {
            0
        } else if candidate {
            (self.glide + GLIDE_UP).min(GLIDE_MOST)
        } else {
            self.glide.saturating_sub(1)
        };
        candidate && self.glide >= GLIDE_RUN
    }

    /// A played tick (`said_air` its move's ground flag, `position` whether it had one, `hover`
    /// whether it is a hover candidate): the silent ticks before it the hover's run counts, which
    /// [`Vertical::counted`] counts gross too.
    pub(super) fn silence(&mut self, said_air: Option<bool>, position: bool, hover: bool) -> u8 {
        self.covered = 0;
        if position {
            if hover && self.last_air && self.last_candidate {
                self.covered = self.silent.min(SILENT_MOST);
            }
            self.silent = 0;
        } else if self.last_air && said_air.is_none() {
            self.silent = self.silent.saturating_add(1);
        }
        if let Some(air) = said_air {
            self.last_air = air;
            self.last_candidate = hover;
            if !air {
                self.silent = 0;
            }
        }
        self.covered
    }

    /// A tick was counted gross; `runs`: by the hover or glide run (`hover_fly`, the glide this
    /// returned). Returns the silent ticks before it counted gross with it: a gross tick of the
    /// hover's run counts them.
    pub(super) fn counted(&mut self, played: &Played, gross_air: bool, runs: bool) -> u32 {
        self.vertical_gross = gross_air && (runs || rises(played));
        if runs { u32::from(self.covered) } else { 0 }
    }

    /// The replay starts again at `at`: the hover run it keeps (`hover`, or none). A restart at
    /// `setback`, the point a run of vertical gross ticks sends the client back to, is the
    /// check's own setback, and keeps both runs, though no longer than they need to be gross
    /// (one move that isn't brings them under); any other ends them.
    pub(super) fn restart(&mut self, at: Vec3, setback: Option<Vec3>, hover: u8) -> u8 {
        let own = self.vertical_gross && setback == Some(at);
        self.fall_off = None;
        self.vertical_gross = false;
        (self.last_air, self.silent, self.covered) = (false, 0, 0);
        self.last_candidate = false;
        if own {
            self.glide = self.glide.min(GLIDE_RUN);
            hover.min(super::AIR_HOVER_TICKS)
        } else {
            self.glide = 0;
            0
        }
    }
}
