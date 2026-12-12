//! The hub's side of reach, wall and aim (`horizon_anticheat::combat_geometry`): which server ticks
//! an attack's client could have been showing its target at, the boxes and the block changes of
//! each tick, and the flags. The game works out the distances and the lines of sight with its own
//! entities and blocks, and hands them in ([`Hub::anticheat_geometry`]).
use super::hub::{HostEvent, Hub};
use horizon_anticheat::Check;
use horizon_anticheat::combat_geometry::{self as geo, Heard, Hitbox, Judged, Pair, Reach, Sight};

/// Blocks a look may miss a box by and still point at it: a rider's look turns with a turning
/// vehicle between the client's pick and the rotation it sends.
const AIM_SLACK: f64 = 0.3;
/// Degrees from a box's middle a look counts as straight onto it.
const SNAP_CENTER: f64 = 1.0;

/// What the game worked out of a guest's attack.
#[derive(Clone, Debug, PartialEq)]
pub struct Attack {
    pub target: i32,
    /// The attack range with the held item, before vanilla's 3-block buffer
    /// (`AttackRange.maxReach` plus its hitbox margin).
    pub range: f64,
    /// Where the client may have picked from, with the target's boxes over the attack's window
    /// ([`Hub::geometry_pairs`]).
    pub pairs: Vec<Pair>,
    pub sight: Sight,
}

impl Hub {
    /// Whether reach, wall or aim runs.
    pub fn geometry_runs(&self) -> bool {
        self.anticheat.as_deref().is_some_and(|ac| {
            [Check::Reach, Check::Wall, Check::Aim]
                .iter()
                .any(|&c| ac.config.runs(c))
        })
    }

    /// ServerboundAttackPacket on `target`, handed to the game: the ticks its client could have
    /// been showing the target at, from the last ping it answered.
    pub fn geometry_heard(&mut self, i: usize, target: i32) {
        if !self.geometry_runs() {
            return;
        }
        let now = self.ticks;
        self.guests.update(i, |g| {
            let seen = g.record.as_deref().and_then(|r| r.seen());
            let state = &mut g.anticheat.geometry;
            let window = geo::window(seen, now, state.lag.behind(seen));
            state.heard(target, window, now);
        });
    }

    /// ServerboundClientTickEndPacket, after the record ended the tick: the look the tick ended
    /// with goes to its attacks.
    pub fn geometry_tick_end(&mut self, i: usize, events: &mut Vec<HostEvent>) {
        if !self.geometry_runs() {
            return;
        }
        let ready = self.guests.update(i, |g| {
            let record = g.record.as_deref();
            let seen = record.and_then(|r| r.seen());
            let look = record
                .and_then(|r| r.ticks().next_back())
                .map(|t| (t.yaw, t.pitch));
            g.anticheat.geometry.tick_end(seen, look)
        });
        for heard in ready {
            self.geometry_aim(i, &heard, events);
        }
    }

    /// The window of guest `conn`'s oldest attack on `target` the game hasn't judged.
    pub fn geometry_window(&mut self, conn: u32, target: i32) -> Option<(u64, u64)> {
        let now = self.ticks;
        let i = self.guests.iter().position(|g| g.conn == conn)?;
        self.guests
            .update(i, |g| g.anticheat.geometry.to_judge(target, now))
    }

    /// The eyes and boxes for an attack on `target` over `window` (`combat_geometry::pairs`):
    /// from `feet`, or for a passenger from the boxes of its own entity `passenger.0`, its client up
    /// to `passenger.1` ticks behind. Empty when the target has none recorded then.
    #[allow(clippy::too_many_arguments)]
    pub fn geometry_pairs(
        &self,
        target: i32,
        window: (u64, u64),
        passenger: Option<(i32, u64)>,
        feet: &[[f64; 3]],
        heights: &[f64],
        half: f64,
        height: f64,
    ) -> Vec<Pair> {
        let Some(tracks) = self.anticheat.as_deref().map(|ac| &ac.geometry.tracks) else {
            return Vec::new();
        };
        let Some(track) = tracks.get(target) else {
            return Vec::new();
        };
        let own = passenger.and_then(|(id, behind)| tracks.get(id).map(|t| (t, behind)));
        geo::pairs(window, track, own, feet, heights, half, height)
    }

    /// Whether guest `i`'s reach, wall or aim level is at its setback: its attacks are dropped.
    pub fn geometry_at_setback(&self, i: usize) -> bool {
        let Some(ac) = self.anticheat.as_deref() else {
            return false;
        };
        let g = &self.guests[i];
        [Check::Reach, Check::Wall, Check::Aim].iter().any(|&c| {
            let setback = ac.config.actions(c).setback;
            ac.config.runs(c)
                && setback > 0.0
                && g.anticheat.vl(&ac.config, c, self.ticks) >= setback
        })
    }

    /// An attack of guest `conn`'s with nothing heard to judge it by: dropped at a setback, or
    /// when attacks went unheld lately (more at once than are held): never let through unjudged.
    pub fn geometry_drops_unheard(&self, conn: u32) -> bool {
        self.guests
            .iter()
            .position(|g| g.conn == conn)
            .is_some_and(|i| {
                self.geometry_at_setback(i)
                    || self.guests[i].anticheat.geometry.overflowed(self.ticks)
            })
    }

    /// Whether the block at `pos` was sent to the players at server tick `since` or later.
    pub fn geometry_changed_since(&self, pos: [i32; 3], since: u64) -> bool {
        self.anticheat
            .as_deref()
            .is_some_and(|ac| ac.geometry.changes.since(pos, since))
    }

    /// Guest `conn`'s attack the game dropped before judging it.
    pub fn geometry_forget(&mut self, conn: u32, target: i32) {
        if let Some(i) = self.guests.iter().position(|g| g.conn == conn) {
            self.guests
                .update(i, |g| g.anticheat.geometry.forget(target));
        }
    }

    /// The end of a server tick: the boxes of the entities near players, by entity id.
    pub fn geometry_record(&mut self, boxes: impl IntoIterator<Item = (i32, Hitbox)>) {
        let tick = self.ticks;
        let Some(ac) = self.anticheat.as_deref_mut() else {
            return;
        };
        for (id, b) in boxes {
            ac.geometry.tracks.record(tick, id, b);
        }
        ac.geometry.tracks.prune(tick);
        ac.geometry.changes.expire(tick);
    }

    /// The blocks the tick sent the players, one by one and as whole columns: those in the columns
    /// around a player.
    pub(super) fn geometry_changed(&mut self, blocks: &[(i32, i32, i32)], columns: &[(i32, i32)]) {
        let tick = self.ticks;
        if blocks.is_empty() && columns.is_empty()
            || !self.anticheat.as_deref().is_some_and(|ac| {
                ac.config.runs(Check::Wall)
                    || ac.config.runs(Check::Dig)
                    || ac.config.runs(Check::Place)
            })
        {
            return;
        }
        let mut near = std::collections::HashSet::new();
        for g in self.guests.iter().filter(|g| g.placed) {
            let (cx, cz) = (
                (g.position[0].floor() as i32) >> 4,
                (g.position[2].floor() as i32) >> 4,
            );
            // Two columns: a glider reaching a block changed a few ticks before its attack.
            for dx in -2..=2 {
                for dz in -2..=2 {
                    near.insert((cx + dx, cz + dz));
                }
            }
        }
        let Some(ac) = self.anticheat.as_deref_mut() else {
            return;
        };
        for &(x, y, z) in blocks
            .iter()
            .filter(|p| near.contains(&(p.0 >> 4, p.2 >> 4)))
        {
            ac.geometry.changes.changed(tick, [x, y, z]);
        }
        for &c in columns.iter().filter(|c| near.contains(c)) {
            ac.geometry.changes.column_changed(tick, c);
        }
    }

    /// The game's findings on guest `conn`'s attack: reach and wall flag, and aim once the look of
    /// the attack's tick is in. Whether the attack is dropped, and what the game has to do.
    pub fn anticheat_geometry(&mut self, conn: u32, attack: Attack) -> (bool, Vec<HostEvent>) {
        let mut events = Vec::new();
        let Some(i) = self.guests.iter().position(|g| g.conn == conn) else {
            return (false, events);
        };
        let Some(ac) = self.anticheat.as_deref() else {
            return (false, events);
        };
        let reach_config = ac.config.reach.clone();
        let (reach, wall) = (ac.config.runs(Check::Reach), ac.config.runs(Check::Wall));
        let tick = self.ticks;
        let target = attack.target;
        let mut dropped = false;
        if reach && !attack.pairs.is_empty() {
            let range = self
                .guests
                .update(i, |g| g.anticheat.geometry.range(attack.range, tick));
            let distance = geo::reach_pairs(&attack.pairs);
            let said = |over: f64| {
                format!(
                    "attacked entity {target} from {distance:.2} blocks, {over:.2} past its range of {range:.2} (lag-compensated)"
                )
            };
            match geo::judge_reach(distance, range, &reach_config) {
                Reach::Fine => {}
                Reach::Subtle(over) => {
                    let detail = format!("subtle: {}", said(over));
                    dropped |= self.flag(i, Check::Reach, 0.0, &detail, &mut events);
                }
                Reach::Blatant(over, weight) => {
                    dropped |= self.flag(i, Check::Reach, weight, &said(over), &mut events);
                }
            }
        }
        if wall && attack.sight == Sight::Blocked {
            let detail = format!("attacked entity {target} with every line to it through blocks");
            dropped |= self.flag(i, Check::Wall, 2.0, &detail, &mut events);
        } else if wall && attack.sight == Sight::Unjudged {
            let detail = format!("subtle: attacked entity {target}, too many lines to judge");
            self.flag(i, Check::Wall, 0.0, &detail, &mut events);
        }
        // Dropped while the level is still at the setback, flagged by this attack or not.
        dropped |= self.geometry_at_setback(i);
        let judged = Judged {
            pairs: attack.pairs,
        };
        let ready = self
            .guests
            .update(i, |g| g.anticheat.geometry.judged(target, judged));
        for heard in ready {
            self.geometry_aim(i, &heard, &mut events);
        }
        (dropped, events)
    }

    /// `aim` for an attack judged and with its look.
    fn geometry_aim(&mut self, i: usize, heard: &Heard, events: &mut Vec<HostEvent>) {
        let (Some(((yaw, pitch), previous)), Some(judged)) = (heard.look, heard.judged.as_ref())
        else {
            return;
        };
        let Some(ac) = self.anticheat.as_deref() else {
            return;
        };
        if !ac.config.runs(Check::Aim) || judged.pairs.is_empty() {
            return;
        }
        let (most, snap) = (ac.config.aim.angle, ac.config.aim.snap);
        let target = heard.target;
        let dir = geo::look(yaw, pitch);
        let aim = geo::aim_looks(&judged.pairs, (yaw, pitch), previous, AIM_SLACK);
        if !aim.hits {
            let off = aim.off;
            if off > most {
                let detail = format!("attacked entity {target} {off:.0} degrees off its look");
                self.flag(i, Check::Aim, 2.0, &detail, events);
            } else {
                let detail =
                    format!("subtle: attacked entity {target} {off:.1} degrees off its look");
                self.flag(i, Check::Aim, 0.0, &detail, events);
            }
            return;
        }
        let Some((was_yaw, was_pitch)) = previous else {
            return;
        };
        let turn = geo::angle(geo::look(was_yaw, was_pitch), dir);
        let centered = judged
            .pairs
            .iter()
            .filter_map(|p| p.eyes.first().map(|&e| (e, &p.boxes)))
            .flat_map(|(e, boxes)| boxes.iter().map(move |&b| geo::off_center(e, b, dir)))
            .fold(f64::INFINITY, f64::min);
        if turn > snap && centered < SNAP_CENTER {
            let detail = format!(
                "subtle: turned {turn:.0} degrees in one tick onto entity {target}'s middle ({centered:.2} off)"
            );
            self.flag(i, Check::Aim, 0.0, &detail, events);
        }
    }
}
