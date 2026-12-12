//! A vanilla client's block actions against the `dig` and `place` checks: each client tick picks
//! once (`Minecraft.tick`'s `pick(1.0F)`) from the eyes at the position it last sent, along its
//! look, and sends what `MultiPlayerGameMode` sends for that pick: speed-bridging backwards at a
//! sneak's edge, god-bridging diagonally, towering up, instamining a wall with haste and spamming
//! clicks, each heard in bursts as a slow or jittery connection delivers them. None may flag.
use super::pending_move_tests::{InboxItem, standing};
use super::world_action_tests::{air_and_stone, quiet, stone_table};
use super::*;
use horizon_anticheat::Check;
use horizon_world::{
    block_collision::BlockCollisionRegistry, collision::CachedCollisionRegistry,
    registry::BlockStateId,
};
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

const STONE: BlockStateId = BlockStateId(1);

/// A small deterministic generator, so a failing seed can be played again.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// What a pick hit: the block, the face's index (`Direction`'s 3D data value) and the point.
#[derive(Clone, Copy, Debug)]
struct Pick {
    pos: [i32; 3],
    face: i32,
    point: [f64; 3],
}

/// The first full cube of `solid` the ray from `eye` along `dir` enters within `range`
/// (`BlockGetter.clip` for full cubes).
fn pick(solid: &BTreeSet<[i32; 3]>, eye: [f64; 3], dir: [f64; 3], range: f64) -> Option<Pick> {
    let mut cell = eye.map(|v| v.floor() as i32);
    let step = dir.map(|d| if d > 0.0 { 1 } else { -1 });
    let mut t_max = [0.0f64; 3];
    let mut t_delta = [f64::INFINITY; 3];
    for k in 0..3 {
        if dir[k] != 0.0 {
            let next = if dir[k] > 0.0 {
                f64::from(cell[k] + 1)
            } else {
                f64::from(cell[k])
            };
            t_max[k] = (next - eye[k]) / dir[k];
            t_delta[k] = 1.0 / dir[k].abs();
        } else {
            t_max[k] = f64::INFINITY;
        }
    }
    loop {
        let k = (0..3)
            .min_by(|&a, &b| t_max[a].partial_cmp(&t_max[b]).unwrap())
            .unwrap();
        let t = t_max[k];
        if t > range {
            return None;
        }
        cell[k] += step[k];
        t_max[k] += t_delta[k];
        if solid.contains(&cell) {
            // Entered across the face toward the eye.
            let face = match (k, step[k]) {
                (0, 1) => 4,
                (0, _) => 5,
                (1, 1) => 0,
                (1, _) => 1,
                (2, 1) => 2,
                _ => 3,
            };
            let point = std::array::from_fn(|i| eye[i] + dir[i] * t);
            return Some(Pick {
                pos: cell,
                face,
                point,
            });
        }
    }
}

fn beside(p: Pick) -> [i32; 3] {
    let n = match p.face {
        0 => [0, -1, 0],
        1 => [0, 1, 0],
        2 => [0, 0, -1],
        3 => [0, 0, 1],
        4 => [-1, 0, 0],
        _ => [1, 0, 0],
    };
    std::array::from_fn(|k| p.pos[k] + n[k])
}

/// A vanilla client: its position (as it last sent it), look, pose, and its world as it predicts it.
struct Client {
    feet: [f64; 3],
    yaw: f32,
    pitch: f32,
    sneaking: bool,
    world: BTreeSet<[i32; 3]>,
    /// This client tick's packets and the blocks it placed (`true`) or broke, and the ticks not
    /// yet heard.
    tick: Vec<S>,
    changes: Vec<([i32; 3], bool)>,
    pending: VecDeque<(Vec<S>, Vec<([i32; 3], bool)>)>,
    sequence: i32,
}

impl Client {
    fn new(feet: [f64; 3], world: BTreeSet<[i32; 3]>) -> Self {
        Self {
            feet,
            yaw: 0.0,
            pitch: 0.0,
            sneaking: false,
            world,
            tick: Vec::new(),
            changes: Vec::new(),
            pending: VecDeque::new(),
            sequence: 0,
        }
    }

    fn eye(&self) -> [f64; 3] {
        let h = if self.sneaking { 1.27 } else { 1.62 };
        [self.feet[0], self.feet[1] + h, self.feet[2]]
    }

    fn pick(&self) -> Option<Pick> {
        let dir = horizon_anticheat::world::view_vector(self.yaw, self.pitch);
        pick(&self.world, self.eye(), dir, 4.5)
    }

    /// `clicks` uses of the tick's pick (clicks queued in one tick use the same pick); the first
    /// that finds air beside it places there.
    fn place(&mut self, p: Pick, clicks: u32) {
        for _ in 0..clicks {
            self.sequence += 1;
            let cursor = std::array::from_fn(|k| (p.point[k] - f64::from(p.pos[k])) as f32);
            self.tick.push(S::UseItemOn(play::UseItemOn {
                hand: 0,
                pos: p.pos,
                face: p.face,
                cursor,
                inside: false,
                world_border: false,
                sequence: self.sequence,
            }));
            let to = beside(p);
            if self.world.insert(to) {
                self.changes.push((to, true));
            }
        }
    }

    /// An instamine of the tick's pick: START, and the block is gone on the client.
    fn instamine(&mut self, p: Pick) {
        self.sequence += 1;
        self.tick.push(S::PlayerAction(play::PlayerAction {
            action: 0,
            pos: p.pos,
            direction: p.face as u8,
            sequence: self.sequence,
        }));
        if self.world.remove(&p.pos) {
            self.changes.push((p.pos, false));
        }
    }

    /// The end of the client tick: the move to `feet` with the tick's look (`sendPosition`), then
    /// ServerboundClientTickEndPacket.
    fn end(&mut self, feet: [f64; 3], on_ground: bool) {
        self.feet = feet;
        self.tick.push(S::MovePlayerPosRot(play::MovePlayerPosRot {
            x: feet[0],
            y: feet[1],
            z: feet[2],
            yaw: self.yaw,
            pitch: self.pitch,
            flags: u8::from(on_ground),
        }));
        self.tick
            .push(S::ClientTickEnd(horizon_protocol::packets::Empty));
        self.pending.push_back((
            std::mem::take(&mut self.tick),
            std::mem::take(&mut self.changes),
        ));
    }
}

/// The server: a hub with the guest standing at `feet`, and the server's world.
struct Server {
    hub: Hub,
    /// The heard ticks' packet counts and block changes, applied once the hub handed the tick on.
    heard: VecDeque<(usize, Vec<([i32; 3], bool)>)>,
    /// Each check's highest level, and whether the guest was ever set back (which would leave
    /// its actions unjudged until it accepts).
    peak: Vec<f32>,
    set_back: bool,
    world: World,
    collision: BlockCollisionRegistry<'static>,
}

impl Server {
    fn new(feet: [f64; 3], blocks: &BTreeSet<[i32; 3]>) -> Self {
        let (registry, table) = air_and_stone();
        let registry: &'static _ = Box::leak(Box::new(registry));
        let cached = CachedCollisionRegistry::from_nbt(&table, registry).unwrap();
        let collision = BlockCollisionRegistry::new(Arc::new(cached)).unwrap();
        let mut world = World::new(BlockStateId(0), 0);
        for x in -3..=3 {
            for z in -3..=8 {
                world
                    .chunks
                    .insert((x, z), Arc::new(crate::chunk::Chunk::empty(x, z)));
            }
        }
        for &[x, y, z] in blocks {
            world.set(x, y, z, STONE).unwrap();
        }
        let mut hub = standing(false, Vec::new());
        hub.set_anticheat(quiet());
        // The hub's state table knows stone isn't air, so standing on it is no floating.
        hub.encoder = stone_table();
        hub.guests.update(0, |g| {
            g.position = feet;
            g.first_good = feet;
            g.last_reported = (feet, [0.0, 0.0]);
        });
        Self {
            hub,
            heard: VecDeque::new(),
            peak: vec![0.0; Check::ALL.len()],
            set_back: false,
            world,
            collision,
        }
    }

    /// One server tick hears `ticks` of the client's ticks (a burst, or nothing), then the game
    /// applies the blocks placed and broken in the ticks the hub handed on.
    fn hear(&mut self, client: &mut Client, ticks: usize) {
        let n = ticks.min(client.pending.len());
        for (packets, changes) in client.pending.drain(..n) {
            self.heard.push_back((packets.len(), changes));
            self.hub.guests.update(0, |g| {
                g.inbox
                    .extend(packets.into_iter().map(InboxItem::uncredited))
            });
        }
        let before = self.hub.guests[0].inbox.len();
        let (mut next_entity, border) = (2, crate::worldborder::WorldBorder::default());
        let mut ctx = TickCtx {
            sea_level: 63,
            world: &mut self.world,
            entities: &[],
            next_entity: &mut next_entity,
            spawn: [0.5, 64.0, 0.5],
            spawn_angle: [0.0; 2],
            spawn_dimension: "minecraft:overworld",
            difficulty: 2,
            difficulty_locked: false,
            clock_rate: 1.0,
            tick_rate: 20.0,
            tick_frozen: false,
            tick_steps: Default::default(),
            collision: Some(&self.collision),
            border: &border,
            streaming: None,
        };
        let events = self.hub.drain_packets(&mut ctx);
        // The packets read off the front of the inbox: the game takes them in order, a START on
        // a block judged by `dig`'s sight on the blocks the ticks before it left, and each tick's
        // changes made at its tick end; a part-read tick's are made too, its actions read before
        // its move.
        let mut read = before - self.hub.guests[0].inbox.len();
        let mut changed = Vec::new();
        for event in events {
            match event {
                HostEvent::Packet(conn, p) => {
                    if let S::PlayerAction(a) = &*p
                        && a.action == 0
                        && self.world_has(a.pos)
                    {
                        let world = &self.world;
                        let collision = Some(&self.collision);
                        let _ = self.hub.anticheat_dig_sight(conn, a.pos, world, collision);
                    }
                }
                HostEvent::TickEnd(conn) => {
                    let (count, changes) = self.heard.pop_front().unwrap();
                    read -= count;
                    for ([x, y, z], placed) in changes {
                        let state = if placed { STONE } else { BlockStateId(0) };
                        self.world.set(x, y, z, state).unwrap();
                        changed.push((x, y, z));
                    }
                    self.hub.client_tick_end(conn);
                }
                _ => {}
            }
        }
        while let Some((count, _)) = self.heard.front_mut() {
            if read == 0 {
                break;
            }
            let take = read.min(*count);
            read -= take;
            *count -= take;
            let (count, changes) = self.heard.pop_front().unwrap();
            for ([x, y, z], placed) in changes {
                let state = if placed { STONE } else { BlockStateId(0) };
                self.world.set(x, y, z, state).unwrap();
                changed.push((x, y, z));
            }
            if count > 0 {
                self.heard.push_front((count, Vec::new()));
            }
        }
        self.hub.anticheat_blocks_changed(&changed);
        for (k, &check) in Check::ALL.iter().enumerate() {
            self.peak[k] = self.peak[k].max(self.level(check));
        }
        self.set_back |= self.hub.guests[0].awaiting_teleport.is_some();
        self.hub.ticks += 1;
    }

    /// Everything the client sent, heard in bursts of 0 to 3 ticks, and now and then a lag spike's
    /// backlog of up to 20.
    fn hear_all(&mut self, client: &mut Client, rng: &mut Rng) {
        while !client.pending.is_empty() || !self.hub.guests[0].inbox.is_empty() {
            let ticks = if rng.below(20) == 0 {
                10 + rng.below(11)
            } else {
                rng.below(4)
            };
            self.hear(client, ticks as usize);
        }
    }

    fn world_has(&self, [x, y, z]: [i32; 3]) -> bool {
        self.world.block(x, y, z) != BlockStateId(0)
    }

    fn level(&self, check: Check) -> f32 {
        let config = &self.hub.anticheat.as_deref().unwrap().config;
        self.hub.guests[0]
            .anticheat
            .vl(config, check, self.hub.ticks)
    }

    fn clean(&self, what: &str) {
        let peaks: Vec<_> = Check::ALL
            .iter()
            .zip(&self.peak)
            .filter(|(_, l)| **l > 0.0)
            .map(|(c, l)| format!("{} {l}", c.name()))
            .collect();
        for check in [Check::Dig, Check::Place, Check::FastUse, Check::Inventory] {
            let k = Check::ALL.iter().position(|c| *c == check).unwrap();
            assert_eq!(self.peak[k], 0.0, "{what}: {peaks:?}");
        }
        assert!(!self.set_back, "{what}: set back, {peaks:?}");
        assert!(
            self.hub.guests[0].left_reason.is_empty(),
            "{what}: kicked ({})",
            self.hub.guests[0].left_reason
        );
    }
}

/// A floor of stone under `x` from `-3` to `3` and `z` from `-3` to `0`, its top at y 64.
fn floor() -> BTreeSet<[i32; 3]> {
    let mut blocks = BTreeSet::new();
    for x in -3..=3 {
        for z in -3..=0 {
            blocks.insert([x, 63, z]);
        }
    }
    blocks
}

/// Bridging backwards along +z off the floor's edge: crouched at the edge (the feet at most 0.3
/// past it), looking down and back at the edge's face, clicking 1 to 3 times a tick when the pick
/// finds the face, then walking onto the new block. `god`: no crouch, a diagonal look, walking on.
/// `scaffold`: the look sent is turned away from the one the client picked with, as a scaffold
/// cheat places while it shows the server another look.
fn bridge(seed: u64, god: bool, scaffold: bool) -> Server {
    let mut rng = Rng(seed * 0x9e37_79b9 + 1);
    let blocks = floor();
    let start = [0.5, 64.0, 0.7];
    let mut server = Server::new(start, &blocks);
    let mut client = Client::new(start, blocks);
    client.sneaking = !god;
    let mut edge = 1.0;
    for _ in 0..400 {
        // The look, turned between ticks: back toward -z and down, with a hand's jitter.
        client.yaw = 180.0 + if god { 45.0 } else { 0.0 } + (rng.unit() as f32 - 0.5) * 6.0;
        client.pitch = if god { 76.0 } else { 80.0 } + (rng.unit() as f32 - 0.5) * 6.0;
        let mut feet = client.feet;
        if let Some(p) = client.pick()
            && p.face != 1
            && rng.below(4) != 0
        {
            let clicks = 1 + rng.below(3) as u32;
            client.place(p, clicks);
            if scaffold {
                client.pitch = 0.0;
            }
            if beside(p)[2] as f64 >= edge {
                edge = f64::from(beside(p)[2]) + 1.0;
            }
        }
        // Backwards, at most to 0.29 past the edge (a sneak stops at 0.3), faster upright.
        let speed = if god { 0.2 } else { 0.06 + rng.unit() * 0.06 };
        feet[2] = (feet[2] + speed).min(edge + 0.29);
        client.end(feet, true);
    }
    server.hear_all(&mut client, &mut rng);
    assert!(edge > 10.0, "seed {seed}: the bridge only reached {edge}");
    server
}

#[test]
fn speed_bridging_is_never_flagged() {
    for seed in 1..=24 {
        bridge(seed, false, false).clean(&format!("bridge seed {seed}"));
    }
}

#[test]
fn god_bridging_is_never_flagged() {
    for seed in 1..=24 {
        bridge(seed, true, false).clean(&format!("god bridge seed {seed}"));
    }
}

/// The same bridge with a scaffold's look flags `place`: the honest runs above are judged.
#[test]
fn the_same_bridge_with_a_scaffolds_look_flags() {
    for seed in 1..=4 {
        let server = bridge(seed, false, true);
        let k = Check::ALL.iter().position(|c| *c == Check::Place).unwrap();
        assert!(server.peak[k] > 0.0, "seed {seed}");
    }
}

/// Towering: jumping and placing under the feet, looking straight down, once the jump's top is
/// past a block's height.
#[test]
fn towering_up_is_never_flagged() {
    for seed in 1..=12 {
        let mut rng = Rng(seed);
        let blocks = floor();
        let start = [0.5, 64.0, -1.5];
        let mut server = Server::new(start, &blocks);
        let mut client = Client::new(start, blocks);
        let mut ground = 64.0;
        for _ in 0..30 {
            // vanilla's jump: 0.42 up, gravity 0.08, drag 0.98, until it lands on what is there.
            let mut v = 0.42;
            let mut y = ground;
            loop {
                client.pitch = 90.0 - rng.unit() as f32 * 2.0;
                client.yaw = rng.unit() as f32 * 360.0;
                y += v;
                v = (v - 0.08) * 0.98;
                if let Some(p) = client.pick()
                    && y >= ground + 1.0
                    && p.face == 1
                    && beside(p)[1] as f64 == ground
                {
                    client.place(p, 1 + rng.below(2) as u32);
                }
                let top = client.world.contains(&[0, ground as i32, -2]);
                if v < 0.0 && top && y <= ground + 1.0 {
                    ground += 1.0;
                    client.end([0.5, ground, -1.5], true);
                    break;
                }
                if v < 0.0 && y <= ground {
                    client.end([0.5, ground, -1.5], true);
                    break;
                }
                client.end([0.5, y, -1.5], false);
            }
        }
        server.hear_all(&mut client, &mut rng);
        assert!(ground >= 90.0, "seed {seed}: towered to {ground}");
        server.clean(&format!("tower seed {seed}"));
    }
}

/// Haste II and Efficiency V take stone in one hit: sweeping the look across a wall breaks a block
/// a tick, each a START alone, with clicks queued on the same pick now and then.
#[test]
fn instamining_a_wall_with_haste_is_never_flagged() {
    for seed in 1..=12 {
        instamine(seed, false).clean(&format!("instamine seed {seed}"));
    }
}

/// The same sweep breaking the block beside each pick too, as a nuker, flags `dig`.
#[test]
fn the_same_sweep_breaking_two_blocks_a_tick_flags() {
    for seed in 1..=4 {
        let server = instamine(seed, true);
        let k = Check::ALL.iter().position(|c| *c == Check::Dig).unwrap();
        assert!(server.peak[k] > 0.0, "seed {seed}");
    }
}

fn instamine(seed: u64, nuker: bool) -> Server {
    {
        let mut rng = Rng(seed + 100);
        let mut blocks = floor();
        for x in -3..=3 {
            for y in 64..68 {
                for z in 2..6 {
                    blocks.insert([x, y, z]);
                }
            }
        }
        let start = [0.5, 64.0, 0.5];
        let mut server = Server::new(start, &blocks);
        let mut client = Client::new(start, blocks);
        let mut broke = 0;
        for t in 0..200 {
            client.yaw = ((t as f32 * 7.0) % 120.0) - 60.0 + (rng.unit() as f32 - 0.5) * 4.0;
            client.pitch = ((t as f32 * 3.0) % 70.0) - 40.0;
            if let Some(p) = client.pick()
                && p.pos[2] >= 2
            {
                // A queued second click finds air on the client (startAttack digs no air).
                client.instamine(p);
                broke += 1;
                let next = [p.pos[0] + 1, p.pos[1], p.pos[2]];
                if nuker && client.world.contains(&next) {
                    client.instamine(Pick { pos: next, ..p });
                }
            }
            let feet = client.feet;
            client.end(feet, true);
        }
        server.hear_all(&mut client, &mut rng);
        assert!(broke > 30, "seed {seed}: broke {broke}");
        server
    }
}

/// A chest's worth of shift-clicks and hotbar keys, with the screen opened while walking (its first
/// click before the input that lets go of the keys), then more of it standing; heard in bursts.
#[test]
fn shift_click_spam_and_hotbar_keys_are_never_flagged() {
    for seed in 1..=12 {
        let mut rng = Rng(seed + 200);
        let start = [0.5, 64.0, -1.5];
        let blocks = floor();
        let mut server = Server::new(start, &blocks);
        let mut client = Client::new(start, blocks);
        for round in 0..6 {
            // Walking a while, then E and a click in the same tick.
            client
                .tick
                .push(S::PlayerInput(play::PlayerInput { flags: 1 }));
            for _ in 0..10 {
                let feet = client.feet;
                client.end(feet, true);
            }
            let click = |slot: i16, input: i32, button: i8| {
                S::ContainerClick(play::ContainerClick {
                    container: 0,
                    state: 0,
                    slot,
                    button,
                    input,
                    changed: Vec::new(),
                    carried: None,
                })
            };
            client.tick.push(click(9, 1, 0));
            let feet = client.feet;
            client.end(feet, true);
            client
                .tick
                .push(S::PlayerInput(play::PlayerInput { flags: 0 }));
            for t in 0..40 {
                // A shift-drag across slots, several a tick, or number keys (SWAP).
                for k in 0..rng.below(6) {
                    let slot = 9 + ((t * 3 + k + round) % 27) as i16;
                    if rng.below(3) == 0 {
                        client.tick.push(click(slot, 2, rng.below(9) as i8));
                    } else {
                        client.tick.push(click(slot, 1, 0));
                    }
                }
                let feet = client.feet;
                client.end(feet, true);
            }
        }
        server.hear_all(&mut client, &mut rng);
        server.clean(&format!("clicks seed {seed}"));
    }
}
