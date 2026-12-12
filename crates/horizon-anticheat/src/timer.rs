//! The timer check's balance: how far a client's ticks are behind (positive) or ahead (negative) of the
//! server's clock, in milliseconds.
//!
//! The server adds the wall-clock time of each of its ticks, and every ServerboundClientTickEndPacket
//! takes away the length of one tick at the server's tick rate (vanilla's client ticks at that rate,
//! `TickRateManager.millisecondsPerTick`). The balance is capped at `max_lag_ms` *after* the tick's
//! packets are counted: a slow server tick that handles a second of packets at once also added that
//! second, and a quiet connection banks at most `max_lag_ms` for the burst that ends a lag spike.

use crate::TimerConfig;

/// Wall-clock window between counted timer flags, in milliseconds (10 seconds).
const FLAG_WINDOW_MS: f64 = 10_000.0;

/// How far, in milliseconds, a client's spent time may sit behind the send time of the first
/// ping it answered since its last tick end ([`Clock`]).
pub const CLOCK_SLACK_MS: f64 = 250.0;
/// The most the client's ticks may fall behind the server's clock once it has answered no ping
/// for that long (a client that never answers), besides its silences.
pub const CLOCK_STALE_MS: f64 = 10_000.0;
/// A wait between two tick ends heard at least this long is a silence (a stall, a frozen
/// frame): its backlog is the client's time, not saved up.
const CLOCK_GAP_MS: f64 = 1_000.0;
/// Tick ends heard with no ping answered before [`Clock::unanswered`] says so: 10 s of them.
pub const CLOCK_UNANSWERED: u32 = 200;
/// The most silence kept: the keep-alive drops a client silent for 30 s.
const CLOCK_MOST_SILENCE_MS: f64 = 30_000.0;
/// Tick ends after a tick-rate change during which [`Clock`] starts again at each: the ticks still
/// on their way were the old rate's.
const CLOCK_GRACE: u32 = 40;
/// Milliseconds of counted surplus that weigh 1 on the timer's level.
pub const CLOCK_UNIT_MS: f64 = 80.0;
/// The most one second of counted surplus weighs.
pub const CLOCK_MOST_WEIGHT: f32 = 3.0;

#[derive(Clone, Debug)]
pub struct Balance {
    pub ms: f64,
    window_ms: f64,
}

impl Default for Balance {
    fn default() -> Self {
        Self {
            ms: 0.0,
            window_ms: FLAG_WINDOW_MS,
        }
    }
}

impl Balance {
    /// The start of a server tick that came `elapsed_ms` after the previous one.
    pub fn elapse(&mut self, elapsed_ms: f64, config: &TimerConfig) {
        self.ms = self.ms.min(config.max_lag_ms) + elapsed_ms;
        self.window_ms = (self.window_ms + elapsed_ms).min(FLAG_WINDOW_MS);
    }

    /// Consumes the 10-second flag window if ready, returning whether this flag should count.
    pub fn take_flag_window(&mut self) -> bool {
        if self.window_ms >= FLAG_WINDOW_MS {
            self.window_ms = 0.0;
            true
        } else {
            false
        }
    }

    /// One client tick ended, at a tick rate of `tick_rate` a second. Some(how far ahead, in ms) when the
    /// client is further ahead than the tolerance; the balance starts again from zero then, so a
    /// sustained speed-up is flagged again each time it gets that far ahead.
    pub fn tick_end(&mut self, tick_rate: f32, config: &TimerConfig) -> Option<f64> {
        self.ms -= 1000.0 / f64::from(tick_rate.max(1.0));
        if self.ms < -config.tolerance_ms {
            let ahead = -self.ms;
            self.ms = 0.0;
            return Some(ahead);
        }
        None
    }

    /// The tick rate changed or the player arrived: start again.
    pub fn reset(&mut self) {
        self.ms = 0.0;
        self.window_ms = FLAG_WINDOW_MS;
    }
}

/// The timer's acting rule: the time a client's ticks have spent, on the server's clock, held
/// against what the server knows the client had reached.
///
/// Each tick end adds one tick at the server's rate (`TickRateManager.millisecondsPerTick`). The
/// client answers the ping at the end of every server tick (ClientboundPingPacket) before it runs
/// the ticks its frame owes (`Minecraft.runTick`: the packets, then up to 10 ticks), so it had
/// reached at least the send time of the first ping it answered since its last tick end: the
/// spent time is raised to that less [`CLOCK_SLACK_MS`] when it is behind, and a client can't save
/// a pause for a burst. A client's ticks are never earlier than its clock lets them be, and each
/// reaches the server after it was sent, so an honest client's spent time stays at or below the
/// server's clock however its latency rises, falls, stalls or catches up; what goes over it is
/// counted, once (the spent time goes back to the clock).
///
/// A client that has answered no ping for [`CLOCK_STALE_MS`] is held to that far behind the clock
/// instead, plus its latest silence (no tick end heard for
/// [`CLOCK_GAP_MS`]), which runs down as time goes by: a stall's backlog arrives at once, and is
/// the client's time. It starts that far behind at its first tick end, so a backlog
/// from before it was heard counts nothing.
#[derive(Clone, Debug)]
pub struct Clock {
    /// The time the client's ticks have spent, in milliseconds of the server's clock.
    spent: Option<f64>,
    /// The send time of the first ping answered since the last tick end.
    anchor: Option<f64>,
    /// The send time of the newest ping answered so far: older answers are out of order and
    /// ignored (vanilla answers pings in arrival order over TCP).
    last_pong: Option<f64>,
    /// Tick ends left that start again ([`CLOCK_GRACE`]).
    grace: u32,
    /// When the last tick end was heard.
    heard: Option<f64>,
    /// The latest silence heard ([`CLOCK_GAP_MS`]), less the time since, in milliseconds.
    silence: f64,
    /// Tick ends heard since the client last answered a ping the hub matched.
    unanswered: u32,
    /// When a tick end last came with an answered ping.
    answered: Option<f64>,
    /// Surplus counted and not yet flagged, in milliseconds.
    pending: f64,
    /// Milliseconds of the server's clock since the last flag.
    since_flag_ms: f64,
}

impl Default for Clock {
    fn default() -> Self {
        Self {
            spent: None,
            anchor: None,
            last_pong: None,
            grace: 0,
            heard: None,
            silence: 0.0,
            unanswered: 0,
            answered: None,
            pending: 0.0,
            since_flag_ms: 1000.0,
        }
    }
}

impl Clock {
    /// The client answered a ping the server sent at `sent_ms` (milliseconds of its clock).
    /// Answers to pings no newer than the last one taken are ignored: vanilla answers pings in
    /// order over TCP.
    pub fn pong(&mut self, sent_ms: f64) {
        if !sent_ms.is_finite() || self.last_pong.is_some_and(|last| sent_ms <= last) {
            return;
        }
        self.last_pong = Some(sent_ms);
        if self.anchor.is_none() {
            self.anchor = Some(sent_ms);
        }
    }

    /// One client tick ended, heard at `now_ms`, at the server's tick rate of `tick_rate` a second.
    pub fn tick_end(&mut self, now_ms: f64, tick_rate: f32) {
        let tick = 1000.0 / f64::from(tick_rate).max(1.0);
        let anchor = self.anchor.take();
        if !tick.is_finite() || !now_ms.is_finite() {
            return;
        }
        if let Some(heard) = self.heard {
            let wait = (now_ms - heard).max(0.0);
            // A silence is credited to the backlog that follows it, not added to the last one's:
            // a client that sends its ticks in batches gets no more than its latest wait.
            let left = (self.silence - wait).max(0.0);
            self.silence = if wait >= CLOCK_GAP_MS {
                left.max(wait.min(CLOCK_MOST_SILENCE_MS))
            } else {
                left
            };
        }
        self.heard = Some(now_ms);
        self.unanswered = if anchor.is_some() {
            0
        } else {
            self.unanswered.saturating_add(1)
        };
        if self.grace > 0 {
            self.grace -= 1;
            self.spent = None;
        }
        // An answer says how far the client had got, however late it comes (a backed-up upload
        // holds the answers and the ticks alike); only a client that has answered nothing for
        // a while is held to the stale floor.
        if anchor.is_some() {
            self.answered = Some(now_ms);
        }
        let answering = self
            .answered
            .is_some_and(|at| now_ms - at <= CLOCK_STALE_MS);
        let stale = now_ms - CLOCK_STALE_MS - self.silence;
        let floor = match anchor {
            Some(anchor) => anchor - CLOCK_SLACK_MS,
            None if answering => f64::NEG_INFINITY,
            None => stale,
        };
        let spent = self.spent.unwrap_or(floor.max(stale)).max(floor) + tick;
        if spent > now_ms {
            self.pending += spent - now_ms;
            self.spent = Some(now_ms);
        } else {
            self.spent = Some(spent);
        }
    }

    /// After a tick end: Some(tick ends) when the client has sent [`CLOCK_UNANSWERED`] of them
    /// with no ping answered in time, and again every minute's worth after; a log line, which
    /// nothing else weighs (a connection stalled only towards the client sends no answers
    /// either).
    pub fn unanswered(&self) -> Option<u32> {
        let n = self.unanswered;
        (n >= CLOCK_UNANSWERED && (n - CLOCK_UNANSWERED).is_multiple_of(1200)).then_some(n)
    }

    /// `elapsed_ms` of the server's clock went by. Some(surplus, in milliseconds) at most once a
    /// second, when some was counted since the last.
    pub fn elapse(&mut self, elapsed_ms: f64) -> Option<f64> {
        let ms = if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            elapsed_ms
        } else {
            0.0
        };
        self.since_flag_ms = (self.since_flag_ms + ms).min(1000.0);
        if self.pending > 0.0 && self.since_flag_ms >= 1000.0 {
            self.since_flag_ms = 0.0;
            // At most what one flag can weigh: the rest waits for the next second, so a backlog
            // heard at once weighs as much as the same surplus heard bit by bit.
            let most = f64::from(CLOCK_MOST_WEIGHT) * CLOCK_UNIT_MS;
            let surplus = self.pending.min(most);
            self.pending -= surplus;
            return Some(surplus);
        }
        None
    }

    /// The weight `surplus` milliseconds put on the timer's level: one for each
    /// [`CLOCK_UNIT_MS`], at most [`CLOCK_MOST_WEIGHT`].
    pub fn weight(surplus: f64) -> f32 {
        ((surplus / CLOCK_UNIT_MS) as f32).clamp(0.0, CLOCK_MOST_WEIGHT)
    }

    /// The tick rate changed: start again, and again for a while, as the old rate's ticks arrive.
    pub fn reset(&mut self) {
        *self = Self {
            grace: CLOCK_GRACE,
            since_flag_ms: self.since_flag_ms,
            ..Self::default()
        };
    }
}

/// A client and its connection, as the server hears them ([`Clock`]'s tests and the timer fuzz).
#[cfg(test)]
pub(crate) mod sim {
    /// What a server tick heard, in order.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Heard {
        /// A pong to the ping sent at this time.
        Pong(f64),
        TickEnd,
    }

    /// Times are milliseconds from the start. Each closure takes the time it is asked at.
    pub struct Model<'a> {
        pub seconds: f64,
        /// One-way delay of a packet sent then, to the client and to the server. Each direction
        /// keeps its order (a stream).
        pub down: &'a mut dyn FnMut(f64) -> f64,
        pub up: &'a mut dyn FnMut(f64) -> f64,
        /// How many times as fast as the clock the client's game runs.
        pub speed: &'a mut dyn FnMut(f64) -> f64,
        /// How long the client's frame starting then takes.
        pub frame: &'a mut dyn FnMut(f64) -> f64,
        /// How long the server's tick starting then works before its ping goes out.
        pub work: &'a mut dyn FnMut(f64) -> f64,
        /// The most ticks a frame runs (vanilla's 10); the rest are dropped.
        pub catch_up: u32,
        /// How long after a ping reaches it the client answers (vanilla: at once; infinite:
        /// never).
        pub answer: f64,
    }

    /// The oldest ping the hub still matches an answer to: its ledger keeps them for the
    /// keep-alive's 30 s.
    const MATCHED_MS: f64 = 30_000.0;

    /// Each server tick's start and what it heard by then.
    pub fn run(m: Model<'_>) -> Vec<(f64, Vec<Heard>)> {
        let end = m.seconds * 1000.0;
        // The server's ticks: their starts, and their pings' send times.
        let (mut starts, mut pings) = (Vec::new(), Vec::new());
        let mut t = 0.0;
        while t < end {
            let work = (m.work)(t).max(0.0);
            starts.push(t);
            pings.push(t + work);
            t = (t + 50.0).max(t + work);
        }
        let mut last = f64::NEG_INFINITY;
        let reached: Vec<f64> = pings
            .iter()
            .map(|&s| {
                last = last.max(s + (m.down)(s).max(0.0));
                last
            })
            .collect();
        // The client's frames: the pings that reached it, then the ticks it owes.
        let mut sent = Vec::new();
        let (mut frame, mut owed, mut next_ping) = (0.0_f64, 0.0_f64, 0);
        let mut previous = 0.0;
        while frame < end {
            while next_ping < reached.len() && reached[next_ping] + m.answer <= frame {
                sent.push((frame, Heard::Pong(pings[next_ping])));
                next_ping += 1;
            }
            owed += (frame - previous) * (m.speed)(frame) / 50.0;
            let ticks = owed.floor();
            owed -= ticks;
            for _ in 0..(ticks as u32).min(m.catch_up) {
                sent.push((frame, Heard::TickEnd));
            }
            previous = frame;
            frame += (m.frame)(frame).max(1.0);
        }
        let mut last = f64::NEG_INFINITY;
        let arrived: Vec<(f64, Heard)> = sent
            .into_iter()
            .map(|(at, h)| {
                last = last.max(at + (m.up)(at).max(0.0));
                (last, h)
            })
            .collect();
        let mut next = 0;
        starts
            .into_iter()
            .map(|start| {
                let mut heard = Vec::new();
                while next < arrived.len() && arrived[next].0 <= start {
                    heard.push(arrived[next].1);
                    next += 1;
                }
                (start, heard)
            })
            .collect()
    }

    /// [`run`] heard by a [`super::Clock`]: each flag's time and surplus, those after the run's end
    /// included.
    pub fn counted(m: Model<'_>) -> Vec<(f64, f64)> {
        let mut clock = super::Clock::default();
        let (mut previous, mut flags) = (0.0, Vec::new());
        for (start, heard) in run(m) {
            if let Some(surplus) = clock.elapse(start - previous) {
                flags.push((start, surplus));
            }
            previous = start;
            for h in heard {
                match h {
                    Heard::Pong(sent) if start - sent <= MATCHED_MS => clock.pong(sent),
                    Heard::Pong(_) => {}
                    Heard::TickEnd => clock.tick_end(start, 20.0),
                }
            }
        }
        // What is still waiting is flagged in the seconds after (a flag weighs at most so much).
        while let Some(surplus) = clock.elapse(1000.0) {
            previous += 1000.0;
            flags.push((previous, surplus));
        }
        flags
    }

    /// A small deterministic random source.
    pub fn rand(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed.max(1);
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `seconds` of server ticks of `server_ms` each, with `per_tick` client ticks handled in each.
    fn run(b: &mut Balance, server_ms: f64, per_tick: f64, seconds: f64) -> usize {
        run_at(b, 20.0, server_ms, per_tick, seconds)
    }

    /// [`run`] at the tick rate `rate` (`/tick rate`), which the client's ticks follow.
    fn run_at(b: &mut Balance, rate: f32, server_ms: f64, per_tick: f64, seconds: f64) -> usize {
        let c = TimerConfig::default();
        let mut owed = 0.0;
        let mut flags = 0;
        for _ in 0..(seconds * 1000.0 / server_ms) as usize {
            b.elapse(server_ms, &c);
            owed += per_tick;
            while owed >= 1.0 {
                owed -= 1.0;
                flags += usize::from(b.tick_end(rate, &c).is_some());
            }
        }
        flags
    }

    /// At another tick rate a vanilla client ticks at the rate the server sent it, and each of its
    /// ticks is worth `1000 / rate` ms: never flagged on time, flagged again and again 1.5 times as fast.
    #[test]
    fn the_balance_follows_the_tick_rate() {
        for rate in [10.0_f32, 60.0] {
            let tick_ms = 1000.0 / f64::from(rate);
            assert_eq!(
                run_at(&mut Balance::default(), rate, tick_ms, 1.0, 600.0),
                0,
                "on time at {rate}"
            );
            // Half a tick ahead every server tick: 75 flags in a minute at 10 a second, 94 at 60.
            let flags = run_at(&mut Balance::default(), rate, tick_ms, 1.5, 60.0);
            assert!(flags >= 50, "1.5 times as fast at {rate}: {flags} flags");
        }
        // The rate counts: at 10 a second, a client sending 20 ticks a second is twice as fast.
        assert!(run_at(&mut Balance::default(), 10.0, 100.0, 2.0, 60.0) >= 50);
    }

    #[test]
    fn a_vanilla_client_is_never_flagged() {
        let mut b = Balance::default();
        assert_eq!(run(&mut b, 50.0, 1.0, 600.0), 0);
        // A server that runs at 10 ticks a second handles two client ticks in each.
        assert_eq!(run(&mut b, 100.0, 2.0, 600.0), 0);
    }

    #[test]
    fn a_slow_server_tick_with_its_backlog_is_not_flagged() {
        let (mut b, c) = (Balance::default(), TimerConfig::default());
        b.elapse(3000.0, &c);
        for _ in 0..60 {
            assert_eq!(b.tick_end(20.0, &c), None);
        }
    }

    #[test]
    fn a_short_network_stall_is_not_flagged() {
        let (mut b, c) = (Balance::default(), TimerConfig::default());
        // 800 ms with nothing arriving, then the 16 ticks sent meanwhile.
        for _ in 0..16 {
            b.elapse(50.0, &c);
        }
        b.elapse(50.0, &c);
        for _ in 0..17 {
            assert_eq!(b.tick_end(20.0, &c), None);
        }
    }

    /// A quiet connection banks at most `max_lag_ms` (1000) and the tick that ends the stall: with
    /// the tolerance (300), the ticks sent during a stall of up to 1.35 s are not flagged, and those
    /// of a longer one are (docs/anticheat.md, the timer row).
    #[test]
    fn a_stall_banks_at_most_max_lag_ms() {
        let flagged = |ticks: usize| {
            let (mut b, c) = (Balance::default(), TimerConfig::default());
            // `ticks` server ticks with nothing arriving, then the client ticks sent meanwhile.
            for _ in 0..ticks {
                b.elapse(50.0, &c);
            }
            (0..ticks).any(|_| b.tick_end(20.0, &c).is_some())
        };
        assert!(!flagged(26), "a 1.3 s stall");
        assert!(flagged(28), "a 1.4 s stall");
    }

    #[test]
    fn a_sped_up_client_is_flagged_again_and_again() {
        let mut b = Balance::default();
        // 10 % faster: 5 ms ahead each tick, 300 ms after 3 s, so close to 20 flags a minute.
        let flags = run(&mut b, 50.0, 1.1, 60.0);
        assert!((15..=20).contains(&flags), "{flags}");
        // Twice as fast: a flag every 7 ticks.
        assert!(run(&mut Balance::default(), 50.0, 2.0, 10.0) >= 25);
    }

    #[test]
    fn a_pause_cant_be_saved_for_a_burst() {
        let (mut b, c) = (Balance::default(), TimerConfig::default());
        for _ in 0..200 {
            b.elapse(50.0, &c);
        }
        let flagged = (0..60).any(|_| b.tick_end(20.0, &c).is_some());
        assert!(flagged);
    }

    use super::sim::{Model, counted, rand};

    /// An honest client at 60 frames a second, `down` and `up` its connection's delays, `work` the
    /// server's ticks': the surplus counted.
    fn honest(
        seconds: f64,
        down: &mut dyn FnMut(f64) -> f64,
        up: &mut dyn FnMut(f64) -> f64,
        frame: &mut dyn FnMut(f64) -> f64,
        work: &mut dyn FnMut(f64) -> f64,
    ) -> f64 {
        let flags = counted(Model {
            seconds,
            down,
            up,
            speed: &mut |_| 1.0,
            frame,
            work,
            catch_up: 10,
            answer: 0.0,
        });
        flags.iter().map(|f| f.1).sum()
    }

    fn steady(ms: f64) -> impl FnMut(f64) -> f64 {
        move |_| ms
    }

    /// An honest client is never counted, however its packets reach the server and whatever its
    /// frames or the server's ticks take:
    /// - steady latency from 20 to 300 ms each way with jitter, and a route that changes;
    /// - seconds of latency for most of a minute that clear slowly (a full upload buffer);
    /// - stalls of either direction or both, from 1 to 25 s, with the backlog at once;
    /// - frames frozen for up to 2 s (vanilla runs 10 of the ticks owed and drops the rest),
    ///   and 5 or 10 frames a second;
    /// - server ticks that stall 2.6 s every 15 s (an autosave), and bursts of loss.
    #[test]
    fn an_honest_client_is_never_counted() {
        let mut fps60 = steady(1000.0 / 60.0);
        let mut quick = steady(5.0);
        for base in [10.0, 40.0, 75.0, 150.0] {
            let (mut a, mut b) = (rand(base as u64), rand(base as u64 + 1));
            let surplus = honest(
                300.0,
                &mut |_| base + a() * base,
                &mut |_| base + b() * base,
                &mut fps60,
                &mut quick,
            );
            assert_eq!(surplus, 0.0, "{base} ms each way");
        }
        let route = |t: f64| if t < 60_000.0 { 150.0 } else { 10.0 };
        assert_eq!(
            honest(
                180.0,
                &mut { route },
                &mut { route },
                &mut fps60,
                &mut quick
            ),
            0.0,
            "route"
        );
        // Latency up to `peak` for 45 s, clearing over `clears` (the review's cases).
        for (peak, clears) in [(1_500.0, 10_000.0), (2_000.0, 8_000.0), (3_000.0, 20_000.0)] {
            let spike = move |t: f64| {
                let (from, high) = (20_000.0, 65_000.0);
                if t < from {
                    40.0
                } else if t < high {
                    peak
                } else {
                    let gone = ((t - high) / clears).min(1.0);
                    peak + (40.0 - peak) * gone
                }
            };
            for both in [false, true] {
                let mut down = move |t: f64| if both { spike(t) } else { 40.0 };
                assert_eq!(
                    honest(150.0, &mut down, &mut { spike }, &mut fps60, &mut quick),
                    0.0,
                    "{peak} ms clearing over {clears}, both ways {both}"
                );
            }
        }
        // Stalls: everything sent during one arrives at its end.
        for stall in [1_000.0, 5_000.0, 20_000.0, 25_000.0] {
            let held = move |t: f64| {
                let from = 30_000.0;
                if (from..from + stall).contains(&t) {
                    from + stall - t + 40.0
                } else {
                    40.0
                }
            };
            for (down_held, up_held) in [(true, true), (false, true), (true, false)] {
                let mut down = move |t: f64| if down_held { held(t) } else { 40.0 };
                let mut up = move |t: f64| if up_held { held(t) } else { 40.0 };
                assert_eq!(
                    honest(90.0, &mut down, &mut up, &mut fps60, &mut quick),
                    0.0,
                    "{stall} ms stall, down {down_held}, up {up_held}"
                );
            }
        }
        // Frozen frames, and slow ones.
        for freeze in [300.0, 600.0, 2_000.0] {
            let mut frame = move |t: f64| {
                if t % 10_000.0 < 1000.0 / 60.0 {
                    freeze
                } else {
                    1000.0 / 60.0
                }
            };
            let surplus = honest(
                120.0,
                &mut steady(30.0),
                &mut steady(30.0),
                &mut frame,
                &mut quick,
            );
            assert_eq!(surplus, 0.0, "{freeze} ms frozen");
        }
        for fps in [5.0, 10.0] {
            let mut frame = steady(1000.0 / fps);
            let surplus = honest(
                120.0,
                &mut steady(20.0),
                &mut steady(20.0),
                &mut frame,
                &mut quick,
            );
            assert_eq!(surplus, 0.0, "{fps} fps");
        }
        // A backed-up upload (a big upload, a throttled mobile link): latency rising smoothly to
        // `peak` (half a second a second, so no tick end waits a second), held 20 s, drained
        // over 5 s. Its answers come as late as its ticks.
        for peak in [8_000.0, 12_000.0, 15_000.0, 20_000.0] {
            let rising = move |t: f64| {
                let (from, top) = (20_000.0, 20_000.0 + peak / 0.5);
                if t < from {
                    40.0
                } else if t < top {
                    40.0 + (t - from) * 0.5
                } else if t < top + 20_000.0 {
                    peak
                } else {
                    let gone = ((t - top - 20_000.0) / 5_000.0).min(1.0);
                    peak + (40.0 - peak) * gone
                }
            };
            // Both ways only while the round trip stays within the keep-alive's 30 s: past it
            // the client is dropped.
            for both in [false, true]
                .into_iter()
                .filter(|&b| !b || 2.0 * peak < 30_000.0)
            {
                let mut down = move |t: f64| if both { rising(t) } else { 40.0 };
                assert_eq!(
                    honest(150.0, &mut down, &mut { rising }, &mut fps60, &mut quick),
                    0.0,
                    "latency rising to {peak} ms, both ways {both}"
                );
            }
        }
        // A client that answers no pings at all, on time.
        let flags = counted(Model {
            seconds: 120.0,
            down: &mut steady(80.0),
            up: &mut steady(80.0),
            speed: &mut |_| 1.0,
            frame: &mut fps60,
            work: &mut quick,
            catch_up: 10,
            answer: f64::INFINITY,
        });
        assert!(flags.is_empty(), "no answers: {flags:?}");
        // Latency of 6 s each way for a minute, clearing over 5 s; and heavy loss, up to 5 s of
        // retransmission each way every 8 s.
        let slow = |t: f64| {
            if (20_000.0..80_000.0).contains(&t) {
                6_000.0
            } else if (80_000.0..85_000.0).contains(&t) {
                6_000.0 + (40.0 - 6_000.0) * (t - 80_000.0) / 5_000.0
            } else {
                40.0
            }
        };
        assert_eq!(
            honest(150.0, &mut { slow }, &mut { slow }, &mut fps60, &mut quick),
            0.0,
            "6 s latency"
        );
        for seed in [13, 14] {
            let lossy = |seed: u64| {
                let mut r = rand(seed);
                let mut until = 0.0;
                move |t: f64| {
                    if t % 8_000.0 < 20.0 {
                        until = t + r() * 5_000.0;
                    }
                    if t < until { until - t + 80.0 } else { 80.0 }
                }
            };
            let (mut down, mut up) = (lossy(seed), lossy(seed + 100));
            assert_eq!(
                honest(300.0, &mut down, &mut up, &mut fps60, &mut quick),
                0.0,
                "heavy loss, seed {seed}"
            );
        }
        // An autosave every 15 s.
        let mut save = |t: f64| if t % 15_000.0 < 50.0 { 2_600.0 } else { 5.0 };
        let mut r = rand(9);
        let mut jitter = move |_| 80.0 + r() * 120.0;
        let mut r2 = rand(10);
        let mut jitter2 = move |_| 80.0 + r2() * 120.0;
        assert_eq!(
            honest(600.0, &mut jitter, &mut jitter2, &mut fps60, &mut save),
            0.0,
            "autosave"
        );
        // A burst of loss every 5 s: up to 1.2 s of retransmission each way.
        let mut r = rand(11);
        let mut until = 0.0;
        let mut loss = move |t: f64| {
            if t % 5_000.0 < 20.0 {
                until = t + r() * 1_200.0;
            }
            if t < until { until - t + 50.0 } else { 50.0 }
        };
        let mut r = rand(12);
        let mut until2 = 0.0;
        let mut loss2 = move |t: f64| {
            if t % 5_000.0 < 20.0 {
                until2 = t + r() * 1_200.0;
            }
            if t < until2 { until2 - t + 50.0 } else { 50.0 }
        };
        assert_eq!(
            honest(600.0, &mut loss, &mut loss2, &mut fps60, &mut quick),
            0.0,
            "loss"
        );
    }

    /// A client whose game runs `speed` times as fast at each moment, 80 ms each way: the surplus.
    fn sped_up(seconds: f64, speed: &mut dyn FnMut(f64) -> f64) -> f64 {
        sped_up_answering(seconds, 0.0, speed)
    }

    /// [`sped_up`], answering each ping `answer` ms after it arrives.
    fn sped_up_answering(seconds: f64, answer: f64, speed: &mut dyn FnMut(f64) -> f64) -> f64 {
        let flags = counted(Model {
            seconds,
            down: &mut steady(80.0),
            up: &mut steady(80.0),
            speed,
            frame: &mut steady(1000.0 / 60.0),
            work: &mut steady(5.0),
            catch_up: u32::MAX,
            answer,
        });
        flags.iter().map(|f| f.1).sum()
    }

    /// A client that answers no pings is held [`CLOCK_STALE_MS`] behind the clock, and one that
    /// answers each 4 s late that far behind its answers: sped up, it is counted for all but that.
    #[test]
    fn a_client_that_withholds_its_answers_is_still_counted() {
        for answer in [f64::INFINITY, 4_000.0] {
            let surplus = sped_up_answering(120.0, answer, &mut |_| 1.5);
            let expected = 120_000.0 * 0.5 - CLOCK_STALE_MS;
            assert!(
                surplus >= expected - 1_500.0,
                "answering after {answer} ms: {surplus} of {expected}"
            );
        }
    }

    /// A client that answers no pings and holds its packets for a second at a time saves up no
    /// more than its latest wait: slowed to half for 40 s, it is counted for the double speed
    /// after, less 11 s.
    #[test]
    fn a_withholding_client_that_sends_in_batches_saves_up_its_latest_wait_only() {
        let cycle = 60_000.0;
        let flags = counted(Model {
            seconds: 180.0,
            down: &mut steady(80.0),
            // Held to the next whole second.
            up: &mut |t: f64| (t / 1_000.0).floor() * 1_000.0 + 1_000.0 - t + 80.0,
            speed: &mut |t: f64| if t % cycle < 40_000.0 { 0.5 } else { 2.0 },
            frame: &mut steady(1000.0 / 60.0),
            work: &mut steady(5.0),
            catch_up: u32::MAX,
            answer: f64::INFINITY,
        });
        let surplus: f64 = flags.iter().map(|f| f.1).sum();
        // 20 s ahead in each fast stretch, less the 10 s held and a second's wait.
        assert!(surplus >= 3.0 * 7_000.0, "{surplus}");
    }

    /// A sped-up client is counted for all it runs ahead, less the slack and its latency, and one
    /// that slows down to save up for a burst saves nothing: the review's cycles.
    #[test]
    fn a_sped_up_client_is_counted_for_its_surplus() {
        for factor in [1.03, 1.1, 1.5] {
            let surplus = sped_up(120.0, &mut |_| factor);
            let expected = 120_000.0 * (factor - 1.0);
            assert!(
                (expected - 1_500.0..=expected).contains(&surplus),
                "{factor}: {surplus} of {expected}"
            );
        }
        for (slow, slow_s, fast, fast_s) in [
            (0.5, 14.0, 2.0, 7.0),
            (0.5, 10.0, 3.0, 2.5),
            (0.7, 20.0, 1.6, 10.0),
        ] {
            let cycle = (slow_s + fast_s) * 1000.0;
            let surplus = sped_up(120.0, &mut |t| {
                if t % cycle < slow_s * 1000.0 {
                    slow
                } else {
                    fast
                }
            });
            // Every fast stretch counts what it runs ahead, less the slack and the latency.
            let per_cycle = fast_s * 1000.0 * (fast - 1.0) - 800.0;
            let cycles = (120_000.0 / cycle).floor();
            assert!(
                surplus >= per_cycle * cycles,
                "{slow} for {slow_s} s, {fast} for {fast_s} s: {surplus}"
            );
        }
    }
}
