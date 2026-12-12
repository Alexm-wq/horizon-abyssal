//! Vanilla's server-side refusals of a guest's block use and inventory click:
//! `ServerGamePacketListenerImpl.handleUseItemOn` uses nothing while a teleport waits for the
//! client's accept (`awaitingPositionFromClient`), and `handleContainerClick` takes a click only
//! on the window of the player's `containerMenu`, so one on the inventory (0) while a chest is
//! open does nothing.
use super::*;
use horizon_client::chunk::Chunk;
use horizon_client::lan::menu::Slots;
use horizon_client::lan::{Joined, NetConfig, PlayerSender, guest::Guest, hub::HubConfig};
use horizon_core::position::ChunkPos;
use horizon_protocol::packets::{
    configuration::ClientInformation,
    play::{ContainerClick, Serverbound, UseItemOn},
};
use std::sync::{Arc, atomic::AtomicI32, mpsc};

pub(super) const CONN: u32 = 2;
/// The stone the guest stands on, the stone beside it it builds on, and the cell above that.
const BESIDE: [i32; 3] = [9, 199, 8];
const PLACED: [i32; 3] = [9, 200, 8];
const CHEST: (i32, i32, i32) = (9, 200, 9);

/// A dedicated server with one guest (`CONN`) standing on a stone floor, holding stone.
pub(super) fn guest_server(resources: &mut Option<Arc<crate::game::Resources>>) -> Game<'_> {
    let mut game = crate::game::game_tests::tests::server_game(resources);
    game.options.execution_role = crate::game::execution_role::ExecutionRole::DedicatedServer;
    game.build_registries();
    game.set_allow_commands(true);
    game.block_ticks
        .add_empty_chunk(ChunkPos::new(0, 0))
        .unwrap();
    game.world
        .chunks
        .insert((1, 0), Arc::new(Chunk::empty(1, 0)));
    assert!(game.run_command("fill 0 199 0 15 199 15 stone"));
    game.lan_host(
        crate::game::lan::LanSettings {
            port: 0,
            guest_commands: true,
            force_game_mode: false,
        },
        NetConfig {
            announce: false,
            ..NetConfig::loopback(0, "world-parity-test".into(), 2)
        },
        HubConfig {
            default_game_mode: 0,
            guest_commands: true,
            force_game_mode: false,
            hardcore: false,
            view_distance: 2,
            simulation_distance: 2,
            dimension: "minecraft:overworld".into(),
            allow_flight: false,
            seed: 0,
            max_players: 2,
            integrated: false,
            levels: Default::default(),
            level_seeds: Default::default(),
        },
    )
    .unwrap();
    let (tx, _rx) = mpsc::channel();
    let mut guest = Guest::new(
        Joined {
            conn: CONN,
            uuid: 424,
            name: "WorldGuest".into(),
            properties: Vec::new(),
            info: ClientInformation::new(2),
            brand: "test".into(),
            sender: PlayerSender::new(tx, Arc::default()),
            latency: Arc::new(AtomicI32::new(0)),
            address: "127.0.0.1:25565".parse().unwrap(),
            expected: false,
        },
        CONN as i32,
        [8.5, 200.0, 8.5],
        2,
    );
    guest.dimension = "minecraft:overworld".into();
    guest.placed = true;
    guest.loaded = true;
    guest.selected = 0;
    guest.inventory[0] = Some(ItemStack::new("minecraft:stone", 16));
    game.lan.as_mut().unwrap().hub.guests.push(guest);
    game
}

fn state(game: &Game<'_>, pos: [i32; 3]) -> u32 {
    game.world.block(pos[0], pos[1], pos[2]).0
}

/// The top face of `BESIDE`, clicked from where the guest stands.
fn build_on_top(sequence: i32) -> Serverbound {
    Serverbound::UseItemOn(UseItemOn {
        hand: 0,
        pos: BESIDE,
        face: 1,
        cursor: [0.5, 1.0, 0.5],
        inside: false,
        world_border: false,
        sequence,
    })
}

#[test]
#[ignore = "daily"]
fn a_use_on_a_block_waits_for_the_teleports_accept() {
    let mut resources = None;
    let mut game = guest_server(&mut resources);
    let registry = game.pack.assets.registry;
    let air = registry.default_state("minecraft:air").unwrap().0;
    let stone = registry.default_state("minecraft:stone").unwrap().0;
    let awaiting = |game: &mut Game<'_>, on: bool| {
        game.lan.as_mut().unwrap().hub.guests.update(0, |g| {
            g.awaiting_teleport = on.then_some((1, [8.5, 200.0, 8.5]));
        });
    };
    awaiting(&mut game, true);
    game.lan_guest_packet(CONN, build_on_top(1));
    assert_eq!(
        state(&game, PLACED),
        air,
        "nothing is placed before the accept"
    );
    awaiting(&mut game, false);
    game.lan_guest_packet(CONN, build_on_top(2));
    assert_eq!(state(&game, PLACED), stone, "accepted, the same use places");
}

fn click_slot(container: i32, slot: i16) -> Serverbound {
    Serverbound::ContainerClick(ContainerClick {
        container,
        state: 0,
        slot,
        button: 0,
        input: 0,
        changed: Vec::new(),
        carried: None,
    })
}

#[test]
#[ignore = "daily"]
fn an_inventory_click_with_a_chest_open_does_nothing() {
    let mut resources = None;
    let mut game = guest_server(&mut resources);
    assert!(game.run_command("setblock 9 200 9 chest"));
    let diamonds = || Some(ItemStack::new("minecraft:diamond", 5));
    let host = game.lan.as_mut().unwrap();
    host.hub.guests.update(0, |g| g.inventory[9] = diamonds());
    host.hub.open_container(
        CONN,
        "minecraft:generic_9x3",
        horizon_core::nbt::Tag::String("chest".into()),
        CHEST,
        Slots::Block(CHEST),
        vec![None; 27],
        None,
    );
    assert!(host.hub.guests[0].menu.is_some());
    let guest = |game: &Game<'_>| {
        let g = &game.lan.as_ref().unwrap().hub.guests[0];
        (g.inventory[9].clone(), g.carried.clone())
    };
    // Slot 9 of the inventory's window: its first slot above the hotbar.
    game.lan_guest_packet(CONN, click_slot(0, 9));
    assert_eq!(
        guest(&game),
        (diamonds(), None),
        "the chest's window is open"
    );
    game.guest_close_all(CONN);
    game.lan_guest_packet(CONN, click_slot(0, 9));
    assert_eq!(
        guest(&game),
        (None, diamonds()),
        "with it closed, the click picks up"
    );
}
