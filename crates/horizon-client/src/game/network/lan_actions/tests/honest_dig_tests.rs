//! A guest's digs against the anticheat's `dig` timing, at the speeds the game mines at: haste II
//! and an Efficiency V diamond pickaxe on obsidian, its STOP sent on the client tick vanilla's
//! client sends it, never flags; the same dig stopped early block after block does. Shears take
//! leaves in one hit, which isn't timed.
use super::world_parity_tests::{CONN, guest_server};
use super::*;
use horizon_anticheat::Check;
use horizon_protocol::packets::play::{PlayerAction, Serverbound, SetCarriedItem};

const TARGET: [i32; 3] = [9, 200, 9];

/// START (0), ABORT (2) or STOP (3); 26.3 numbers CHANGE_DESTROY_DIRECTION 1.
fn dig(action: i32, sequence: i32) -> Serverbound {
    Serverbound::PlayerAction(PlayerAction {
        action,
        pos: TARGET,
        direction: 1,
        sequence,
    })
}

fn level(game: &Game<'_>) -> f32 {
    let hub = &game.lan.as_ref().unwrap().hub;
    let config = &hub.anticheat.as_deref().unwrap().config;
    hub.guests[0].anticheat.vl(config, Check::Dig, hub.ticks)
}

/// The guest digs `TARGET` (set to `block` first), sending STOP after `ends` client tick ends.
fn dig_for(game: &mut Game<'_>, block: &str, ends: u32, sequence: &mut i32) {
    // A setblock of the block already there fails, as vanilla's does.
    game.run_command(&format!("setblock 9 200 9 {block}"));
    let air = game
        .pack
        .assets
        .registry
        .default_state("minecraft:air")
        .unwrap();
    assert_ne!(game.world.block(9, 200, 9), air);
    *sequence += 1;
    game.lan_guest_packet(CONN, dig(0, *sequence));
    for _ in 0..ends {
        game.lan.as_mut().unwrap().hub.client_tick_end(CONN);
    }
    *sequence += 1;
    game.lan_guest_packet(CONN, dig(3, *sequence));
}

/// The guest with the anticheat on, out of spawn protection, standing on the floor.
fn miner(resources: &mut Option<std::sync::Arc<crate::game::Resources>>) -> Game<'_> {
    let mut game = guest_server(resources);
    game.lan
        .as_mut()
        .unwrap()
        .hub
        .set_anticheat(horizon_anticheat::Config {
            log: String::new(),
            strikes: String::new(),
            ..horizon_anticheat::Config::default()
        });
    // Out of spawn protection's reach, where a guest may dig.
    assert!(game.run_command("setworldspawn 1000 64 1000"));
    // Standing on the floor, as its moves would have it.
    game.lan
        .as_mut()
        .unwrap()
        .hub
        .guests
        .update(0, |g| g.on_ground = true);
    game
}

/// `miner` with haste II and an Efficiency V diamond pickaxe.
fn hasted_miner(resources: &mut Option<std::sync::Arc<crate::game::Resources>>) -> Game<'_> {
    let mut game = miner(resources);
    assert!(game.run_command("effect give WorldGuest minecraft:haste 600 1"));
    assert!(game.run_command("item replace entity WorldGuest hotbar.0 with diamond_pickaxe"));
    assert!(game.run_command("enchant WorldGuest minecraft:efficiency 5"));
    // The guest's tick takes up the pickaxe's enchantment (LivingEntity.collectEquipmentChanges).
    game.tick_guests();
    game
}

#[test]
#[ignore = "daily"]
fn digs_at_the_clients_pace_with_haste_and_efficiency_are_never_flagged() {
    // Diamond pickaxe 8, Efficiency V +26, haste II ×1.4: 47.6 over obsidian's 50 hardness ×30
    // is 0.0317 a tick, so the client's progress reaches 1 in its 32nd tick (31 ends after START).
    let mut resources = None;
    let mut game = hasted_miner(&mut resources);
    let mut sequence = 0;
    for _ in 0..8 {
        dig_for(&mut game, "obsidian", 31, &mut sequence);
    }
    assert_eq!(level(&game), 0.0, "honest");
    // Stopped at 27 of the 32 ticks, block after block (a speed-mine): the fourth in a row flags.
    for _ in 0..4 {
        dig_for(&mut game, "obsidian", 26, &mut sequence);
    }
    assert!(level(&game) >= 1.0, "speed-mine {}", level(&game));
}

/// Obsidian at each haste and Efficiency level, its STOP on the client tick vanilla's client sends
/// it: never flagged.
#[test]
#[ignore = "daily"]
fn digs_at_each_haste_and_efficiency_level_are_never_flagged() {
    let mut resources = None;
    let mut game = miner(&mut resources);
    let mut sequence = 0;
    for haste in [0, 1, 2] {
        // Each level replaces the one before (a stronger amplifier wins).
        if haste > 0 {
            let amplifier = haste - 1;
            assert!(game.run_command(&format!(
                "effect give WorldGuest minecraft:haste 600 {amplifier}"
            )));
        }
        for efficiency in [0, 1, 3, 5] {
            assert!(
                game.run_command("item replace entity WorldGuest hotbar.0 with diamond_pickaxe")
            );
            if efficiency > 0 {
                assert!(game.run_command(&format!(
                    "enchant WorldGuest minecraft:efficiency {efficiency}"
                )));
            }
            game.tick_guests();
            // Mining speed 8, plus level² + 1 with Efficiency, ×(1 + 0.2 × haste level), over
            // obsidian's hardness 50 ×30 a tick: STOP in the tick it reaches 1.
            let speed = 8.0
                + if efficiency > 0 {
                    efficiency * efficiency + 1
                } else {
                    0
                } as f32;
            let per_tick = speed * (1.0 + 0.2 * haste as f32) / 50.0 / 30.0;
            let ticks = (1.0 / per_tick).ceil() as u32;
            for _ in 0..3 {
                dig_for(&mut game, "obsidian", ticks - 1, &mut sequence);
            }
            assert_eq!(level(&game), 0.0, "haste {haste} efficiency {efficiency}");
        }
    }
}

#[test]
#[ignore = "daily"]
fn leaves_taken_by_shears_in_one_hit_are_not_flagged() {
    let mut resources = None;
    let mut game = hasted_miner(&mut resources);
    assert!(game.run_command("item replace entity WorldGuest hotbar.0 with shears"));
    game.tick_guests();
    let mut sequence = 0;
    for _ in 0..20 {
        game.run_command("setblock 9 200 9 oak_leaves");
        sequence += 1;
        game.lan_guest_packet(CONN, dig(0, sequence));
        let timed = game.lan.as_ref().unwrap().hub.guests[0]
            .anticheat
            .world
            .dig
            .is_some();
        assert!(!timed, "a one-hit dig isn't timed");
        game.tick_guests();
        game.lan.as_mut().unwrap().hub.client_tick_end(CONN);
        let air = game
            .pack
            .assets
            .registry
            .default_state("minecraft:air")
            .unwrap();
        assert_eq!(game.world.block(9, 200, 9), air, "broken in one hit");
    }
    assert_eq!(level(&game), 0.0);
}

/// Stone dug just after a switch from an Efficiency V diamond pickaxe to a plain one: the server
/// takes up the new tool's attributes at once, its client only when they arrive (a round trip
/// later, its ping), mining at the old speed till then. Digs in that while are not flagged (26.3's server
/// finishes them with its delayed destroy); the same quick digs long after the switch are.
#[test]
#[ignore = "daily"]
fn digs_at_the_old_speed_right_after_a_tool_switch_are_never_flagged() {
    let mut resources = None;
    let mut game = miner(&mut resources);
    assert!(game.run_command("item replace entity WorldGuest hotbar.0 with diamond_pickaxe"));
    assert!(game.run_command("enchant WorldGuest minecraft:efficiency 5"));
    assert!(game.run_command("item replace entity WorldGuest hotbar.1 with diamond_pickaxe"));
    let carry = |slot| Serverbound::SetCarriedItem(SetCarriedItem { slot });
    let mut sequence = 0;
    // Diamond pickaxe 8 + 26 over stone's 1.5 ×30 is 0.756 a tick: the client's progress reaches 1
    // in its second tick (one end after START). Plain, it takes six.
    for lag in [0, 1, 3, 6] {
        // The round trip the lag is: the client hears of the switch `lag` ticks after it.
        game.lan.as_ref().unwrap().hub.guests[0]
            .latency
            .store(lag * 50, std::sync::atomic::Ordering::Relaxed);
        game.lan_guest_packet(CONN, carry(0));
        for _ in 0..2 {
            game.tick_guests();
            game.lan.as_mut().unwrap().hub.client_tick_end(CONN);
        }
        game.lan_guest_packet(CONN, carry(1));
        for _ in 0..lag {
            game.tick_guests();
            game.lan.as_mut().unwrap().hub.client_tick_end(CONN);
        }
        for _ in 0..3 {
            dig_for(&mut game, "stone", 1, &mut sequence);
        }
        assert_eq!(level(&game), 0.0, "{lag} ticks of lag");
    }
    // Long after the switch, the same two-tick digs are a third of the plain pickaxe's six.
    for _ in 0..80 {
        game.tick_guests();
        game.lan.as_mut().unwrap().hub.client_tick_end(CONN);
    }
    dig_for(&mut game, "stone", 1, &mut sequence);
    assert!(level(&game) >= 1.0, "fast break {}", level(&game));
}

/// One server tick with the guest's client tick: the game ticks the guest, the client's tick ends
/// and, unless its downstream stalls, it answers the tick's ping.
fn server_tick(game: &mut Game<'_>, answers: bool) {
    game.tick_guests();
    let hub = &mut game.lan.as_mut().unwrap().hub;
    hub.client_tick_end(CONN);
    if answers {
        let id = hub.ticks as i32;
        hub.anticheat_pong(0, id);
    }
    hub.ticks += 1;
}

/// A switch from an Efficiency V diamond pickaxe to a plain one, then a second in which the
/// client hears nothing (a downstream stall) while its ticks still arrive: it mines at the old
/// speed all along, and its two-tick stone digs are clean however long its ping was before. Two
/// ticks after it answers the ping sent after the switch, the same digs flag.
#[test]
#[ignore = "daily"]
fn digs_at_the_old_speed_through_a_stall_after_a_tool_switch_are_never_flagged() {
    let mut resources = None;
    let mut game = miner(&mut resources);
    assert!(game.lan.as_ref().unwrap().hub.recording());
    assert!(game.run_command("item replace entity WorldGuest hotbar.0 with diamond_pickaxe"));
    assert!(game.run_command("enchant WorldGuest minecraft:efficiency 5"));
    assert!(game.run_command("item replace entity WorldGuest hotbar.1 with diamond_pickaxe"));
    let carry = |slot| Serverbound::SetCarriedItem(SetCarriedItem { slot });
    game.lan_guest_packet(CONN, carry(0));
    for _ in 0..3 {
        server_tick(&mut game, true);
    }
    game.lan_guest_packet(CONN, carry(1));
    for _ in 0..20 {
        server_tick(&mut game, false);
    }
    let mut sequence = 0;
    for _ in 0..3 {
        dig_for(&mut game, "stone", 1, &mut sequence);
    }
    assert_eq!(level(&game), 0.0, "stalled");
    // The stall ends: every ping is answered.
    for _ in 0..2 {
        server_tick(&mut game, true);
    }
    dig_for(&mut game, "stone", 1, &mut sequence);
    assert!(level(&game) >= 1.0, "fast break {}", level(&game));
}
