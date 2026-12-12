//! Seeded property fuzz of the anticheat's state machine: the violation levels ([`Player`]), the
//! settings ([`Config`]), the strikes ([`Strikes`]) and the timer's balance ([`timer::Balance`]).
//!
//! Every run is a fixed stream per seed, so a failure names the seed and step that rerun it.
//! `cargo test` plays a short stream; `ANTICHEAT_FUZZ_STEPS=50000` plays the long one, and
//! `ANTICHEAT_FUZZ_SEEDS=1,2,3` plays other seeds than the built-in ones.

use super::*;
use crate::timer::Balance;
use std::fmt::Write as _;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// In `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

/// Steps a seed plays: `ANTICHEAT_FUZZ_STEPS`, else few enough to keep `cargo test` fast.
fn steps() -> usize {
    std::env::var("ANTICHEAT_FUZZ_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2_000)
}

/// The seeds played: `ANTICHEAT_FUZZ_SEEDS` (comma-separated), else the built-in ones.
fn seeds() -> Vec<u64> {
    let given: Vec<u64> = std::env::var("ANTICHEAT_FUZZ_SEEDS")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_default();
    if given.is_empty() {
        vec![1, 2, 3, 5, 8, 13, 0xC0FFEE, 0x5EED_2026]
    } else {
        given
    }
}

/// Thresholds and decays an owner may write, the edges included.
const LEVELS: [f32; 12] = [
    0.0,
    0.0,
    1.0e-30,
    0.02,
    0.5,
    1.0,
    2.0,
    12.0,
    35.0,
    200.0,
    1.0e30,
    f32::MAX,
];

/// A flag's weights: the ones the hub gives (1, 2, 5, 15, a catch-up's sum), and what must never
/// break the level whoever calls.
const WEIGHTS: [f32; 14] = [
    0.0,
    1.0e-6,
    0.5,
    1.0,
    2.0,
    5.0,
    15.0,
    200.0,
    1.0e30,
    f32::MAX,
    f32::INFINITY,
    f32::NAN,
    -1.0,
    f32::NEG_INFINITY,
];

fn random_config(rng: &mut Rng) -> Config {
    let mut c = Config::default();
    let level = |rng: &mut Rng| rng.pick(&LEVELS);
    macro_rules! thresholds {
        ($($field:ident),*) => {$(
            c.$field.setback = level(rng);
            c.$field.alert = level(rng);
            c.$field.kick = level(rng);
            c.$field.decay = level(rng);
            c.$field.ban_after = rng.below(4) as u32;
        )*};
    }
    thresholds!(timer, ground, prediction, blatant, combat);
    c.check().expect("every level here is a number from 0 up");
    c
}

/// The most a check's level may be: [`MAX_VL`], or its highest threshold when that is above it.
fn cap(config: &Config, check: Check) -> f32 {
    let a = config.actions(check);
    MAX_VL.max(a.setback).max(a.alert).max(a.kick)
}

/// Any flags at any pace, with any thresholds: a level is a number from 0 to its cap, it only falls
/// between two flags, the verdict is what the thresholds say of it, and alerts come at most once a
/// second.
#[test]
fn a_level_is_always_a_number_from_0_to_its_cap() {
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let mut config = random_config(&mut rng);
        let mut p = Player::default();
        let mut tick = 0u64;
        let mut alerted = [None::<u64>; CHECKS];
        for step in 0..steps() {
            let at = format!("seed {seed}, step {step}");
            if rng.chance(0.002) {
                // `server.toml` read again by a restart: the levels are new too.
                config = random_config(&mut rng);
                p = Player::default();
                alerted = [None; CHECKS];
            }
            // A burst in one tick, the next tick, a second, a lag burst, a long pause.
            tick += rng.pick(&[0, 0, 1, 1, 1, 2, 20, 100, 1_200, 72_000, 1_728_000]);
            let check = rng.pick(Check::ALL);
            let a = config.actions(check);
            let cap = cap(&config, check);
            let before = p.vl(&config, check, tick);
            assert!((0.0..=cap).contains(&before), "{at}: level {before}");
            let weight = rng.pick(&WEIGHTS);
            let v = p.flag(&config, check, weight, tick);
            assert!((0.0..=cap).contains(&v.vl), "{at}: {weight} gave {}", v.vl);
            if weight.is_nan() || weight <= 0.0 {
                assert!(v.vl <= before, "{at}: {weight} raised {before} to {}", v.vl);
            }
            assert_eq!(v.setback, a.setback > 0.0 && v.vl >= a.setback, "{at}");
            assert_eq!(v.kick, a.kick > 0.0 && v.vl >= a.kick, "{at}");
            if v.alert {
                assert!(a.alert > 0.0 && v.vl >= a.alert, "{at}");
                let last = alerted[check as usize].replace(tick);
                assert!(
                    last.is_none_or(|t| tick >= t + 20),
                    "{at}: two alerts in a second"
                );
            }
            // Read again later, the level has only fallen, by `decay` a second.
            let later = tick + rng.pick(&[0, 1, 19, 20, 600, 72_000]);
            let after = p.vl(&config, check, later);
            assert!(
                (0.0..=v.vl).contains(&after),
                "{at}: {} rose to {after}",
                v.vl
            );
            let seconds = (later - tick) as f32 / 20.0;
            let expected = (v.vl - a.decay * seconds).max(0.0);
            assert!(
                (after - expected).abs() <= 1.0e-3 * v.vl.max(1.0),
                "{at}: {after}, not {expected}"
            );
        }
    }
}

/// What an owner may write for a number, right or wrong.
const NUMBERS: [&str; 16] = [
    "0",
    "1",
    "2.5",
    "12",
    "35",
    "200",
    "1e30",
    "3.4028235e38",
    "1e39",
    "1e-50",
    "-1",
    "-0.0",
    "nan",
    "inf",
    "-inf",
    "+nan",
];

/// Any `[anticheat]` an owner may write, numbers that are not numbers included (`nan`, `inf`, one
/// past what a level holds): it is refused with an error, or read as settings every level and
/// tolerance of which is a number in its range, and a player flagged under them keeps a level that
/// is one too.
#[test]
fn settings_are_refused_or_hold_only_numbers_in_range() {
    let keys = ["setback", "alert", "kick", "decay"];
    let own = [
        ("timer", "tolerance_ms"),
        ("timer", "max_lag_ms"),
        ("prediction", "tolerance"),
        ("blatant", "speed"),
    ];
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let (mut read, mut refused) = (0, 0);
        for step in 0..steps() / 4 {
            let mut text = String::from("[server]\nport = 25565\n[anticheat]\n");
            if rng.chance(0.2) {
                let _ = writeln!(text, "alert_level = {}", rng.below(8));
            }
            for &check in Check::ALL {
                if rng.chance(0.5) {
                    continue;
                }
                let _ = writeln!(text, "[anticheat.{}]", check.name());
                for key in keys {
                    if rng.chance(0.4) {
                        let _ = writeln!(text, "{key} = {}", rng.pick(&NUMBERS));
                    }
                }
                if rng.chance(0.2) {
                    let _ = writeln!(
                        text,
                        "ban_after = {}",
                        rng.pick(&["0", "2", "-1", "4294967296"])
                    );
                }
                for (table, key) in own {
                    if table == check.name() && rng.chance(0.4) {
                        let _ = writeln!(text, "{key} = {}", rng.pick(&NUMBERS));
                    }
                }
            }
            let at = format!("seed {seed}, step {step}:\n{text}");
            let Ok(c) = Config::from_server_toml(&text) else {
                refused += 1;
                continue;
            };
            read += 1;
            assert!(c.alert_level <= 4, "{at}");
            let mut p = Player::default();
            for &check in Check::ALL {
                let a = c.actions(check);
                for v in [a.setback, a.alert, a.kick, a.decay] {
                    assert!(v.is_finite() && v >= 0.0, "{at}");
                }
                for (tick, weight) in [(0, 1.0), (1, 5.0), (40, 15.0), (41, f32::MAX)] {
                    let v = p.flag(&c, check, weight, tick);
                    assert!((0.0..=cap(&c, check)).contains(&v.vl), "{at}");
                }
            }
            for ms in [c.timer.tolerance_ms, c.timer.max_lag_ms] {
                assert!(ms.is_finite() && ms >= 0.0, "{at}");
            }
            for above_0 in [c.prediction.tolerance, c.blatant.speed] {
                assert!(above_0.is_finite() && above_0 > 0.0, "{at}");
            }
        }
        assert!(
            read > 0 && refused > 0,
            "seed {seed}: {read} read, {refused} refused"
        );
    }
}

/// Any kicks of any players by any checks, under a `ban_after` that changes between them: the count
/// is the kicks since the last ban, the kick that reaches `ban_after` bans and starts the count
/// again, and a count at its limit stays there.
#[test]
fn strikes_count_the_kicks_since_the_last_ban() {
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let mut strikes = Strikes::default();
        let mut counts = std::collections::HashMap::<(u64, usize), u32>::new();
        for step in 0..steps() {
            let (player, check) = (rng.below(6), rng.pick(Check::ALL));
            let ban_after = rng.pick(&[0, 0, 1, 2, 3, 5, u32::MAX]);
            let count = counts.entry((player, check as usize)).or_default();
            *count += 1;
            let ban = ban_after > 0 && *count >= ban_after;
            let got = strikes.kick(&player.to_string(), check, ban_after);
            assert_eq!(got, (*count, ban), "seed {seed}, step {step}");
            if ban {
                *count = 0;
            }
            assert_eq!(strikes.0[&player.to_string()][check.name()], *count);
        }
    }
    // A count read from a file at its limit: no overflow, and it bans as any count that high.
    let mut strikes = Strikes::default();
    let at_limit = BTreeMap::from([("ground".to_owned(), u32::MAX)]);
    strikes.0.insert("a".into(), at_limit);
    assert_eq!(strikes.kick("a", Check::Ground, 0), (u32::MAX, false));
    assert_eq!(strikes.kick("a", Check::Ground, 2), (u32::MAX, true));
    assert_eq!(strikes.kick("a", Check::Ground, 2), (1, false));
}

/// A client on time, as the hub hears it: the server's ticks take what they take (on time, slow, a
/// lag burst of seconds, 5 a second for a while and back), and each one hears the client ticks that
/// real time allowed since the last. Returns the flags.
fn on_time(rng: &mut Rng, config: &TimerConfig, ticks: usize, stalls: bool, at: &str) -> usize {
    let rate = 20.0_f32;
    let tick_ms = 1000.0 / f64::from(rate);
    let mut b = Balance::default();
    // The client's ticks real time has allowed, and those the server has heard.
    let (mut clock, mut heard) = (0.0_f64, 0u64);
    // Milliseconds the connection still holds the client's packets back.
    let mut stalled = 0.0_f64;
    let mut slow = 0usize;
    let mut flags = 0;
    for _ in 0..ticks {
        if slow == 0 && rng.chance(0.01) {
            slow = rng.below(200) as usize;
        }
        let elapsed = if slow > 0 {
            // 5 ticks a second for a while.
            slow -= 1;
            200.0
        } else if rng.chance(0.02) {
            // A lag burst: up to 8 seconds in one tick.
            rng.range(50.0, 8_000.0)
        } else {
            // On time, give or take the scheduler.
            rng.range(45.0, 55.0)
        };
        clock += elapsed;
        b.elapse(elapsed, config);
        if stalls && stalled <= 0.0 && rng.chance(0.03) {
            // Nothing arrives for up to the lag the check banks and its tolerance, less what was
            // already on its way when the stall began (two ticks, and the one under way).
            stalled = rng.range(0.0, config.max_lag_ms + config.tolerance_ms - 160.0);
        }
        if stalled > 0.0 {
            stalled -= elapsed;
            if stalled > 0.0 {
                continue;
            }
        }
        let due = (clock / tick_ms).floor() as u64;
        // What arrives may still be a tick or two short (packets on their way).
        let arrived = due.saturating_sub(rng.below(3)).max(heard);
        for _ in heard..arrived {
            if let Some(ahead) = b.tick_end(rate, config) {
                assert!(ahead.is_finite(), "{at}");
                flags += 1;
            }
        }
        heard = arrived;
        assert!(b.ms.is_finite(), "{at}: balance {}", b.ms);
    }
    flags
}

/// A client on time is never flagged, whatever the server's ticks take: slow ones, lag bursts of
/// seconds, 5 ticks a second for ten seconds and back to 20.
#[test]
fn slow_server_ticks_and_lag_bursts_never_trip_the_timer() {
    let config = TimerConfig::default();
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let at = format!("seed {seed}");
        assert_eq!(on_time(&mut rng, &config, steps(), false, &at), 0, "{at}");
    }
}

/// A connection that holds the client's packets back for up to `max_lag_ms + tolerance_ms` (1.3 s,
/// less the packets already on their way) and then hands them over at once, again and again, on a
/// server whose own ticks lag: never flagged. What a stall loses to the cap is not added up from
/// one stall to the next.
#[test]
fn stalls_within_the_bank_never_trip_the_timer() {
    let config = TimerConfig::default();
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let at = format!("seed {seed}");
        assert_eq!(on_time(&mut rng, &config, steps(), true, &at), 0, "{at}");
    }
}

/// A client `factor` times as fast as the clock is flagged, at any tick rate, about once for every
/// `tolerance_ms` it gets ahead; the hub counts one of those flags per ten seconds of the clock.
#[test]
fn a_sped_up_client_is_flagged_at_any_tick_rate() {
    let config = TimerConfig::default();
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        for round in 0..(steps() / 400).max(4) {
            let rate = rng.pick(&[5.0_f32, 10.0, 20.0, 40.0, 100.0]);
            let factor = rng.range(1.05, 3.0);
            let tick_ms = 1000.0 / f64::from(rate);
            let mut b = Balance::default();
            let seconds = 120.0;
            let (mut owed, mut flags, mut counted) = (0.0, 0u32, 0u32);
            for _ in 0..(seconds * 1000.0 / tick_ms) as usize {
                b.elapse(tick_ms, &config);
                owed += factor;
                while owed >= 1.0 {
                    owed -= 1.0;
                    if b.tick_end(rate, &config).is_some() {
                        flags += 1;
                        counted += u32::from(b.take_flag_window());
                    }
                }
            }
            let at = format!("seed {seed}, round {round}: {factor} times as fast at {rate}");
            // It gets `tolerance_ms` ahead every `tolerance_ms / (factor - 1)` ms, a tick more.
            let most = seconds * 1000.0 * (factor - 1.0) / config.tolerance_ms;
            let least = seconds * 1000.0 * (factor - 1.0) / (config.tolerance_ms + 2.0 * tick_ms);
            assert!(
                f64::from(flags) >= least.floor() - 1.0 && f64::from(flags) <= most.ceil(),
                "{at}: {flags} flags, not {least} to {most}"
            );
            assert!(
                (1..=13).contains(&counted),
                "{at}: {counted} counted in 120 s"
            );
        }
    }
}

/// Whatever the hub hands the balance (a tick rate of 0 or below, NaN or infinite, no time or days
/// between two ticks, settings at their edges), nothing panics and the balance stays a number.
#[test]
fn the_balance_stays_a_number_at_the_edges() {
    let rates = [
        0.0_f32,
        -5.0,
        0.5,
        1.0,
        5.0,
        20.0,
        1.0e6,
        f32::INFINITY,
        f32::NAN,
        f32::MAX,
    ];
    let waits = [0.0, 1.0e-9, 50.0, 200.0, 1.0e3, 8.64e7, 1.0e15];
    let edges = [0.0, 1.0e-9, 300.0, 1.0e3, 1.0e12];
    for seed in seeds() {
        let mut rng = Rng::new(seed);
        let mut config = TimerConfig::default();
        let mut b = Balance::default();
        for step in 0..steps() {
            if rng.chance(0.01) {
                config.tolerance_ms = rng.pick(&edges);
                config.max_lag_ms = rng.pick(&edges);
                b.reset();
            }
            b.elapse(rng.pick(&waits), &config);
            for _ in 0..rng.below(4) {
                if let Some(ahead) = b.tick_end(rng.pick(&rates), &config) {
                    assert!(
                        ahead > config.tolerance_ms,
                        "seed {seed}, step {step}: {ahead}"
                    );
                    assert_eq!(b.ms, 0.0);
                }
            }
            let _ = rng.chance(0.3) && b.take_flag_window();
            assert!(b.ms.is_finite(), "seed {seed}, step {step}: {}", b.ms);
        }
    }
}

/// A client a few percent faster than the clock (a timer cheat that stays small), with the timer's
/// default thresholds, 80 ms each way give or take 40, at 60 frames a second: from 1.1 times as
/// fast it is kicked within 30 s, from 1.03 within 3 minutes, from 1.02 within 5; at 1.01 times, a
/// slower clock than any game's, never in 20 minutes. Printed with `--nocapture`.
#[test]
fn a_sped_up_client_is_kicked_within_seconds_to_minutes() {
    use crate::timer::sim::{Model, counted, rand};
    let config = Config::default();
    for (factor, within) in [
        (1.01_f64, None),
        (1.02, Some(300.0)),
        (1.03, Some(180.0)),
        (1.05, Some(90.0)),
        (1.10, Some(30.0)),
        (1.15, Some(25.0)),
        (1.30, Some(15.0)),
        (1.50, Some(12.0)),
        (3.00, Some(10.0)),
    ] {
        let (mut a, mut b) = (rand(factor.to_bits()), rand(factor.to_bits() + 1));
        let flags = counted(Model {
            seconds: 1200.0,
            down: &mut |_| 40.0 + 80.0 * a(),
            up: &mut |_| 40.0 + 80.0 * b(),
            speed: &mut |_| factor,
            frame: &mut |_| 1000.0 / 60.0,
            work: &mut |_| 5.0,
            catch_up: u32::MAX,
            answer: 0.0,
        });
        let mut player = Player::default();
        let (mut first, mut kicked) = (None, None);
        for (at, surplus) in flags {
            let tick = (at / 50.0) as u64;
            let verdict = player.flag(
                &config,
                Check::Timer,
                crate::timer::Clock::weight(surplus),
                tick,
            );
            first.get_or_insert(at / 1000.0);
            if verdict.kick {
                kicked = Some(at / 1000.0);
                break;
            }
        }
        println!("timer {factor}: first counted at {first:?} s, kicked at {kicked:?} s");
        match within {
            Some(most) => assert!(
                kicked.is_some_and(|s| s <= most),
                "{factor}: kicked at {kicked:?} s, not within {most} s"
            ),
            None => assert_eq!(kicked, None, "{factor}"),
        }
    }
}

/// A client twice as fast that answers no pings and holds its packets for 25 s at a time: each
/// batch's surplus weighs over the seconds after it, and it is kicked within 40 s.
#[test]
fn a_withholding_client_sending_long_batches_is_kicked() {
    use crate::timer::sim::{Model, counted};
    let config = Config::default();
    let flags = counted(Model {
        seconds: 120.0,
        down: &mut |_| 80.0,
        up: &mut |t: f64| (t / 25_000.0).floor() * 25_000.0 + 25_000.0 - t + 80.0,
        speed: &mut |_| 2.0,
        frame: &mut |_| 1000.0 / 60.0,
        work: &mut |_| 5.0,
        catch_up: u32::MAX,
        answer: f64::INFINITY,
    });
    let mut player = Player::default();
    let kicked = flags.into_iter().find_map(|(at, surplus)| {
        let weight = crate::timer::Clock::weight(surplus);
        let verdict = player.flag(&config, Check::Timer, weight, (at / 50.0) as u64);
        verdict.kick.then_some(at / 1000.0)
    });
    assert!(kicked.is_some_and(|s| s <= 40.0), "kicked at {kicked:?} s");
}

/// A client that answers every second ping at once and holds the others 28.95 s (within the 30 s
/// ledger, landing on the same tick ahead of the fresh answer), sending a held answer before each
/// tick end, banking at 0.6× for 80 s and then speeding up: out-of-order answers are ignored, so
/// it cannot bank and is kicked within 15 s of speeding up.
#[test]
fn a_client_holding_old_answers_for_a_burst_is_kicked() {
    use crate::timer::Clock;
    let config = Config::default();
    let (down, up, hold, bank_ms, end_ms) = (80.0, 80.0, 28_950.0, 80_000.0, 140_000.0);
    for factor in [1.2_f64, 2.0] {
        let mut clock = Clock::default();
        let mut player = Player::default();
        let mut pings = Vec::new();
        let mut t = 0.0;
        while t < end_ms {
            pings.push(t + 5.0);
            t += 50.0;
        }
        // Even pings answered at once; odd pings held 29 s and sent ahead of fresh answers.
        let mut sent: Vec<(f64, Option<f64>)> = Vec::new();
        let (mut frame, mut previous, mut owed) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut next_even, mut next_odd) = (0usize, 1usize);
        while frame < end_ms {
            while next_odd < pings.len() && pings[next_odd] + down + hold <= frame {
                sent.push((frame + up, Some(pings[next_odd])));
                next_odd += 2;
            }
            while next_even < pings.len() && pings[next_even] + down <= frame {
                sent.push((frame + up, Some(pings[next_even])));
                next_even += 2;
            }
            let speed = if frame < bank_ms { 0.6 } else { factor };
            owed += (frame - previous) * speed / 50.0;
            let ticks = owed.floor();
            owed -= ticks;
            for _ in 0..ticks as u32 {
                sent.push((frame + up, None));
            }
            previous = frame;
            frame += 1000.0 / 60.0;
        }
        let mut next = 0usize;
        let mut previous = 0.0;
        let mut kicked = None;
        let mut start = 0.0;
        while start < end_ms {
            if let Some(surplus) = clock.elapse(start - previous) {
                let verdict = player.flag(
                    &config,
                    Check::Timer,
                    Clock::weight(surplus),
                    (start / 50.0) as u64,
                );
                if verdict.kick {
                    kicked = Some((start - bank_ms) / 1000.0);
                    break;
                }
            }
            previous = start;
            while next < sent.len() && sent[next].0 <= start {
                match sent[next].1 {
                    Some(ping_sent) if start - ping_sent <= 30_000.0 => clock.pong(ping_sent),
                    Some(_) => {}
                    None => clock.tick_end(start, 20.0),
                }
                next += 1;
            }
            start += 50.0;
        }
        assert!(
            kicked.is_some_and(|s| (0.0..=15.0).contains(&s)),
            "{factor}: kicked {kicked:?} s after speed-up"
        );
    }
}
