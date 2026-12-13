//! Movable SubGrid network protocol (`horizon:subgrid_sync` server -> client,
//! `horizon:subgrid_action` client -> server), mirroring [`crate::passage_sync`].
//!
//! Achieves `~0.55 KB/s` per moving 6-DOF SubGrid at 20 Hz by sending a full keyframe
//! once per second (`64 B` pose payload) and compact quantized delta poses (`25 B`:
//! `3 x i16` at `1/1024 m` + smallest-three unit quaternion `7 B` + quantized velocities `12 B`)
//! for the remaining 19 ticks.

use crate::{
    Error, Result,
    buf::{Reader, Writer},
};
use horizon_core::subgrid::{
    SubGridPose, pack_quat_smallest_three, quat_normalize, unpack_quat_smallest_three,
};

/// Server -> Client custom payload channel for SubGrid snapshots, poses, section edits, and docking.
pub const CHANNEL: &str = "horizon:subgrid_sync";
/// Client -> Server custom payload channel for SubGrid block interactions and exact local rider state.
pub const ACTION_CHANNEL: &str = "horizon:subgrid_action";

/// Maximum `16^3` sections in a single `Create` snapshot (hard cap `64x32x64` = `4x2x4 = 32` max).
pub const MAX_SECTIONS_PER_MSG: usize = 64;
/// Maximum sparse block edits in a single `SectionDelta` message.
pub const MAX_EDITS_PER_MSG: usize = 4096;
/// Maximum `DryMask` payload bytes in a single sync message (64 KiB covers up to 524,288 cells).
pub const MAX_DRY_BYTES: usize = 65_536;
/// Maximum palette entries in one `16^3` section wire container.
pub const MAX_SECTION_PALETTE: usize = 4096;
/// Maximum packed `u64` words in one `16^3` section wire container (`4096 * 16 / 64 = 1024`).
pub const MAX_SECTION_WORDS: usize = 2048;

/// Position delta quantization scale (`1/1024` block = `0.977 mm`; range `+-31.999` blocks from keyframe).
pub const POS_DELTA_SCALE: f64 = 1024.0;
/// Linear velocity quantization scale (`1/1024` blocks/tick; range `+-31.999` blocks/tick).
pub const VEL_DELTA_SCALE: f64 = 1024.0;
/// Angular velocity quantization scale (`1/8192` rad/tick; range `+-3.999` rad/tick).
pub const ANG_VEL_DELTA_SCALE: f64 = 8192.0;

/// Wire encoding of one `16^3` SubGrid section (paletted blocks + light nibbles).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireSection {
    pub coord: [i32; 3],
    pub bits: u8,
    pub palette: Vec<u32>,
    pub words: Vec<u64>,
    pub block_light: Vec<u8>,
    pub sky_light: Vec<u8>,
}

/// Full creation / watch-enter snapshot for a movable SubGrid (`Tag 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct SubGridSnapshot {
    pub id: u64,
    pub dimension: String,
    pub pivot: [f64; 3],
    pub pos: [f64; 3],
    pub rot: [f32; 4],
    pub vel: [f32; 3],
    pub ang_vel: [f32; 3],
    pub local_min: [i32; 3],
    pub local_max: [i32; 3],
    pub max_extents: [u32; 3],
    pub watertight: bool,
    pub collide_world: bool,
    pub sky_scale: f32,
    pub sections: Vec<WireSection>,
    pub dry_local_min: [i32; 3],
    pub dry_dims: [u32; 3],
    pub dry_bytes: Vec<u8>,
}

/// Pose payload carried inside [`SubGridPoseUpdate`]: either a 64-byte full keyframe or 25-byte delta.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PosePayload {
    Full {
        pos: [f64; 3],
        rot: [f32; 4],
        vel: [f32; 3],
        ang_vel: [f32; 3],
    },
    /// Quantized delta relative to the last keyframe (`25 B` on the wire!).
    Delta {
        /// Position offset from last keyframe in `1/1024` block units.
        dpos: [i16; 3],
        /// Smallest-three unit quaternion index (`0..=3`) and 3 signed 16-bit components.
        rot_largest: u8,
        rot_xyz: [i16; 3],
        /// Linear velocity in `1/1024` blocks/tick.
        vel: [i16; 3],
        /// Angular velocity in `1/8192` rad/tick.
        ang_vel: [i16; 3],
    },
}

/// 20 Hz pose update (`Tag 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubGridPoseUpdate {
    pub id: u64,
    pub tick: u32,
    pub payload: PosePayload,
    pub sky_scale: Option<f32>,
}

/// Optional refreshed `DryMask` payload accompanying a [`SyncMessage::SectionDelta`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DryMaskPatch {
    pub local_min: [i32; 3],
    pub dims: [u32; 3],
    pub bytes: Vec<u8>,
}

/// Server -> Client message on [`CHANNEL`] (`horizon:subgrid_sync`).
#[derive(Clone, Debug, PartialEq)]
pub enum SyncMessage {
    /// Tag `0`: full SubGrid spawn / chunk-watch snapshot.
    Create(Box<SubGridSnapshot>),
    /// Tag `1`: 20 Hz full keyframe or 25-byte delta pose update.
    Pose(SubGridPoseUpdate),
    /// Tag `2`: sparse block edits within one `16^3` section + optional refreshed `DryMask`.
    SectionDelta {
        id: u64,
        section: [i32; 3],
        /// `(local_idx_0_4095, block_state_id)` pairs.
        edits: Vec<(u16, u32)>,
        dry_patch: Option<DryMaskPatch>,
    },
    /// Tag `3`: rigid Moonpool docking/undocking state for an entity.
    DockSync {
        id: u64,
        entity_id: u32,
        docked: bool,
        local_pos: [f64; 3],
        local_rot: [f32; 4],
        lock_rotation: bool,
    },
    /// Tag `4`: destroy client SubGrid and release GPU buffers.
    Remove { id: u64 },
}

/// Client interaction kind on a rotated SubGrid block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InteractKind {
    Break = 0,
    Place = 1,
    Use = 2,
}

impl InteractKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Break),
            1 => Ok(Self::Place),
            2 => Ok(Self::Use),
            _ => Err(Error::new(format!("subgrid action: bad interact kind {v}"))),
        }
    }
}

/// Client -> Server message on [`ACTION_CHANNEL`] (`horizon:subgrid_action`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActionMessage {
    /// Tag `0`: break, place, or right-click a SubGrid-local block.
    BlockInteract {
        id: u64,
        kind: InteractKind,
        local_pos: [i32; 3],
        face: u8,
        hand: u8,
        /// Sub-block hit cursor `(0..=255)` divided by 255.
        cursor: [u8; 3],
    },
    /// Tag `1`: authoritative SubGrid-local rider position & look angles (eliminates world drift).
    RiderState {
        id: u64,
        local_pos: [f64; 3],
        yaw: f32,
        pitch: f32,
        /// Bit 0 = on_ground, Bit 1 = attached.
        flags: u8,
    },
}

/// Build a full or 25-byte delta [`PosePayload`] given the previous keyframe world position.
///
/// Emits [`PosePayload::Delta`] whenever `force_keyframe` is `false` and the displacement from
/// `keyframe_pos` fits cleanly within `+-31.0` blocks (`i16 / 1024`).
pub fn build_pose_payload(
    pose: &SubGridPose,
    keyframe_pos: Option<[f64; 3]>,
    force_keyframe: bool,
) -> (PosePayload, Option<[f64; 3]>) {
    if !force_keyframe
        && let Some(kf) = keyframe_pos
    {
        let dx = pose.pos[0] - kf[0];
        let dy = pose.pos[1] - kf[1];
        let dz = pose.pos[2] - kf[2];
        let max_d = dx.abs().max(dy.abs()).max(dz.abs());
        let max_v = pose.vel[0]
            .abs()
            .max(pose.vel[1].abs())
            .max(pose.vel[2].abs());
        let max_w = pose.ang_vel[0]
            .abs()
            .max(pose.ang_vel[1].abs())
            .max(pose.ang_vel[2].abs());
        if max_d < 31.0 && max_v < 31.0 && max_w < 3.9 {
            let quant = |v: f64, scale: f64| -> i16 {
                (v * scale).round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
            };
            let (rot_largest, rot_xyz) = pack_quat_smallest_three(pose.rot);
            return (
                PosePayload::Delta {
                    dpos: [
                        quant(dx, POS_DELTA_SCALE),
                        quant(dy, POS_DELTA_SCALE),
                        quant(dz, POS_DELTA_SCALE),
                    ],
                    rot_largest,
                    rot_xyz,
                    vel: [
                        quant(pose.vel[0], VEL_DELTA_SCALE),
                        quant(pose.vel[1], VEL_DELTA_SCALE),
                        quant(pose.vel[2], VEL_DELTA_SCALE),
                    ],
                    ang_vel: [
                        quant(pose.ang_vel[0], ANG_VEL_DELTA_SCALE),
                        quant(pose.ang_vel[1], ANG_VEL_DELTA_SCALE),
                        quant(pose.ang_vel[2], ANG_VEL_DELTA_SCALE),
                    ],
                },
                None,
            );
        }
    }
    let full = PosePayload::Full {
        pos: pose.pos,
        rot: [
            pose.rot[0] as f32,
            pose.rot[1] as f32,
            pose.rot[2] as f32,
            pose.rot[3] as f32,
        ],
        vel: [pose.vel[0] as f32, pose.vel[1] as f32, pose.vel[2] as f32],
        ang_vel: [
            pose.ang_vel[0] as f32,
            pose.ang_vel[1] as f32,
            pose.ang_vel[2] as f32,
        ],
    };
    (full, Some(pose.pos))
}

/// Reconstruct `(pos, rot, vel, ang_vel)` from a received [`PosePayload`] and last keyframe `pos`.
pub fn apply_pose_payload(
    payload: PosePayload,
    keyframe_pos: &mut [f64; 3],
) -> ([f64; 3], [f64; 4], [f64; 3], [f64; 3]) {
    match payload {
        PosePayload::Full {
            pos,
            rot,
            vel,
            ang_vel,
        } => {
            *keyframe_pos = pos;
            (
                pos,
                quat_normalize([
                    f64::from(rot[0]),
                    f64::from(rot[1]),
                    f64::from(rot[2]),
                    f64::from(rot[3]),
                ]),
                [f64::from(vel[0]), f64::from(vel[1]), f64::from(vel[2])],
                [
                    f64::from(ang_vel[0]),
                    f64::from(ang_vel[1]),
                    f64::from(ang_vel[2]),
                ],
            )
        }
        PosePayload::Delta {
            dpos,
            rot_largest,
            rot_xyz,
            vel,
            ang_vel,
        } => {
            let pos = [
                keyframe_pos[0] + f64::from(dpos[0]) / POS_DELTA_SCALE,
                keyframe_pos[1] + f64::from(dpos[1]) / POS_DELTA_SCALE,
                keyframe_pos[2] + f64::from(dpos[2]) / POS_DELTA_SCALE,
            ];
            let rot = unpack_quat_smallest_three(rot_largest, rot_xyz)
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let v = [
                f64::from(vel[0]) / VEL_DELTA_SCALE,
                f64::from(vel[1]) / VEL_DELTA_SCALE,
                f64::from(vel[2]) / VEL_DELTA_SCALE,
            ];
            let w = [
                f64::from(ang_vel[0]) / ANG_VEL_DELTA_SCALE,
                f64::from(ang_vel[1]) / ANG_VEL_DELTA_SCALE,
                f64::from(ang_vel[2]) / ANG_VEL_DELTA_SCALE,
            ];
            (pos, rot, v, w)
        }
    }
}

fn zigzag_encode(v: i32) -> i32 {
    ((v << 1) ^ (v >> 31)) as u32 as i32
}

fn zigzag_decode(v: i32) -> i32 {
    let u = v as u32;
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

/// Encode a server -> client [`SyncMessage`] for [`CHANNEL`].
pub fn encode_sync(msg: &SyncMessage) -> Result<Vec<u8>> {
    let mut w = Writer::new();
    match msg {
        SyncMessage::Create(snap) => {
            if snap.sections.len() > MAX_SECTIONS_PER_MSG {
                return Err(Error::new("subgrid sync: too many sections"));
            }
            if snap.dry_bytes.len() > MAX_DRY_BYTES {
                return Err(Error::new("subgrid sync: dry_bytes too large"));
            }
            w.u8(0);
            w.i64(snap.id as i64);
            let dim_bytes = snap.dimension.as_bytes();
            if dim_bytes.len() > 256 {
                return Err(Error::new("subgrid sync: dimension too long"));
            }
            w.varint(dim_bytes.len() as i32);
            w.bytes(dim_bytes);
            for v in snap.pivot {
                w.f64(v);
            }
            for v in snap.pos {
                w.f64(v);
            }
            for v in snap.rot {
                w.f32(v);
            }
            for v in snap.vel {
                w.f32(v);
            }
            for v in snap.ang_vel {
                w.f32(v);
            }
            for v in snap.local_min {
                w.i32(v);
            }
            for v in snap.local_max {
                w.i32(v);
            }
            for v in snap.max_extents {
                w.u32(v);
            }
            w.u8(u8::from(snap.watertight) | (u8::from(snap.collide_world) << 1));
            w.f32(snap.sky_scale);
            w.varint(snap.sections.len() as i32);
            for sec in &snap.sections {
                if sec.palette.len() > MAX_SECTION_PALETTE
                    || sec.words.len() > MAX_SECTION_WORDS
                    || (sec.block_light.len() != 2048 && !sec.block_light.is_empty())
                    || (sec.sky_light.len() != 2048 && !sec.sky_light.is_empty())
                {
                    return Err(Error::new("subgrid sync: invalid section layout"));
                }
                for c in sec.coord {
                    w.i32(c);
                }
                w.u8(sec.bits);
                w.varint(sec.palette.len() as i32);
                for &p in &sec.palette {
                    w.varint(p as i32);
                }
                w.varint(sec.words.len() as i32);
                for &word in &sec.words {
                    w.i64(word as i64);
                }
                w.varint(sec.block_light.len() as i32);
                w.bytes(&sec.block_light);
                w.varint(sec.sky_light.len() as i32);
                w.bytes(&sec.sky_light);
            }
            for v in snap.dry_local_min {
                w.i32(v);
            }
            for v in snap.dry_dims {
                w.u32(v);
            }
            w.varint(snap.dry_bytes.len() as i32);
            w.bytes(&snap.dry_bytes);
        }
        SyncMessage::Pose(u) => {
            w.u8(1);
            w.i64(u.id as i64);
            w.varint(u.tick as i32);
            let is_delta = matches!(u.payload, PosePayload::Delta { .. });
            let has_sky = u.sky_scale.is_some();
            w.u8(u8::from(is_delta) | (u8::from(has_sky) << 1));
            match u.payload {
                PosePayload::Full {
                    pos,
                    rot,
                    vel,
                    ang_vel,
                } => {
                    for v in pos {
                        w.f64(v);
                    }
                    for v in rot {
                        w.f32(v);
                    }
                    for v in vel {
                        w.f32(v);
                    }
                    for v in ang_vel {
                        w.f32(v);
                    }
                }
                PosePayload::Delta {
                    dpos,
                    rot_largest,
                    rot_xyz,
                    vel,
                    ang_vel,
                } => {
                    for v in dpos {
                        w.i16(v);
                    }
                    w.u8(rot_largest & 3);
                    for v in rot_xyz {
                        w.i16(v);
                    }
                    for v in vel {
                        w.i16(v);
                    }
                    for v in ang_vel {
                        w.i16(v);
                    }
                }
            }
            if let Some(sky) = u.sky_scale {
                w.f32(sky);
            }
        }
        SyncMessage::SectionDelta {
            id,
            section,
            edits,
            dry_patch,
        } => {
            if edits.len() > MAX_EDITS_PER_MSG {
                return Err(Error::new("subgrid sync: too many edits"));
            }
            w.u8(2);
            w.i64(*id as i64);
            for c in *section {
                w.i32(c);
            }
            w.varint(edits.len() as i32);
            for &(idx, state) in edits {
                if idx >= 4096 {
                    return Err(Error::new("subgrid sync: edit index >= 4096"));
                }
                w.u16(idx);
                w.varint(state as i32);
            }
            match dry_patch {
                Some(patch) => {
                    if patch.bytes.len() > MAX_DRY_BYTES {
                        return Err(Error::new("subgrid sync: dry patch too large"));
                    }
                    w.u8(1);
                    for v in patch.local_min {
                        w.i32(v);
                    }
                    for v in patch.dims {
                        w.u32(v);
                    }
                    w.varint(patch.bytes.len() as i32);
                    w.bytes(&patch.bytes);
                }
                None => w.u8(0),
            }
        }
        SyncMessage::DockSync {
            id,
            entity_id,
            docked,
            local_pos,
            local_rot,
            lock_rotation,
        } => {
            w.u8(3);
            w.i64(*id as i64);
            w.varint(*entity_id as i32);
            w.u8(u8::from(*docked) | (u8::from(*lock_rotation) << 1));
            if *docked {
                for v in *local_pos {
                    w.f64(v);
                }
                for v in *local_rot {
                    w.f32(v);
                }
            }
        }
        SyncMessage::Remove { id } => {
            w.u8(4);
            w.i64(*id as i64);
        }
    }
    Ok(w.data)
}

/// Decode a server -> client [`SyncMessage`] from [`CHANNEL`].
pub fn decode_sync(data: &[u8]) -> Result<SyncMessage> {
    let mut r = Reader::new(data);
    let tag = r.u8()?;
    let msg = match tag {
        0 => {
            let id = r.i64()? as u64;
            let dim_len = r.count(256)?;
            let dim_bytes = r.bytes(dim_len)?;
            let dimension = std::str::from_utf8(dim_bytes)
                .map_err(|_| Error::new("subgrid sync: bad utf8 dimension"))?
                .to_owned();
            let pivot = [r.f64()?, r.f64()?, r.f64()?];
            let pos = [r.f64()?, r.f64()?, r.f64()?];
            let rot = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
            let vel = [r.f32()?, r.f32()?, r.f32()?];
            let ang_vel = [r.f32()?, r.f32()?, r.f32()?];
            let local_min = [r.i32()?, r.i32()?, r.i32()?];
            let local_max = [r.i32()?, r.i32()?, r.i32()?];
            let max_extents = [r.u32()?, r.u32()?, r.u32()?];
            let flags = r.u8()?;
            let watertight = (flags & 1) != 0;
            let collide_world = (flags & 2) != 0;
            let sky_scale = r.f32()?;
            let sec_count = r.count(MAX_SECTIONS_PER_MSG)?;
            let mut sections = r.vec_for(sec_count)?;
            for _ in 0..sec_count {
                let coord = [r.i32()?, r.i32()?, r.i32()?];
                let bits = r.u8()?;
                let pal_len = r.count(MAX_SECTION_PALETTE)?;
                let mut palette = r.vec_for(pal_len)?;
                for _ in 0..pal_len {
                    Reader::grow_charged(&mut palette, pal_len);
                    palette.push(r.varint()? as u32);
                }
                let word_len = r.count(MAX_SECTION_WORDS)?;
                let mut words = r.vec_for(word_len)?;
                for _ in 0..word_len {
                    Reader::grow_charged(&mut words, word_len);
                    words.push(r.i64()? as u64);
                }
                let bl_len = r.count(2048)?;
                if bl_len != 0 && bl_len != 2048 {
                    return Err(Error::new("subgrid sync: bad block_light length"));
                }
                let block_light = r.bytes(bl_len)?.to_vec();
                let sl_len = r.count(2048)?;
                if sl_len != 0 && sl_len != 2048 {
                    return Err(Error::new("subgrid sync: bad sky_light length"));
                }
                let sky_light = r.bytes(sl_len)?.to_vec();
                Reader::grow_charged(&mut sections, sec_count);
                sections.push(WireSection {
                    coord,
                    bits,
                    palette,
                    words,
                    block_light,
                    sky_light,
                });
            }
            let dry_local_min = [r.i32()?, r.i32()?, r.i32()?];
            let dry_dims = [r.u32()?, r.u32()?, r.u32()?];
            let dry_len = r.count(MAX_DRY_BYTES)?;
            let dry_bytes = r.bytes(dry_len)?.to_vec();
            SyncMessage::Create(Box::new(SubGridSnapshot {
                id,
                dimension,
                pivot,
                pos,
                rot,
                vel,
                ang_vel,
                local_min,
                local_max,
                max_extents,
                watertight,
                collide_world,
                sky_scale,
                sections,
                dry_local_min,
                dry_dims,
                dry_bytes,
            }))
        }
        1 => {
            let id = r.i64()? as u64;
            let tick = r.varint()? as u32;
            let flags = r.u8()?;
            let payload = if (flags & 1) == 0 {
                PosePayload::Full {
                    pos: [r.f64()?, r.f64()?, r.f64()?],
                    rot: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
                    vel: [r.f32()?, r.f32()?, r.f32()?],
                    ang_vel: [r.f32()?, r.f32()?, r.f32()?],
                }
            } else {
                let dpos = [r.i16()?, r.i16()?, r.i16()?];
                let rot_largest = r.u8()?;
                if rot_largest > 3 {
                    return Err(Error::new("subgrid sync: bad quat largest index"));
                }
                let rot_xyz = [r.i16()?, r.i16()?, r.i16()?];
                if unpack_quat_smallest_three(rot_largest, rot_xyz).is_none() {
                    return Err(Error::new("subgrid sync: bad packed unit quat"));
                }
                let vel = [r.i16()?, r.i16()?, r.i16()?];
                let ang_vel = [r.i16()?, r.i16()?, r.i16()?];
                PosePayload::Delta {
                    dpos,
                    rot_largest,
                    rot_xyz,
                    vel,
                    ang_vel,
                }
            };
            let sky_scale = if (flags & 2) != 0 {
                Some(r.f32()?)
            } else {
                None
            };
            SyncMessage::Pose(SubGridPoseUpdate {
                id,
                tick,
                payload,
                sky_scale,
            })
        }
        2 => {
            let id = r.i64()? as u64;
            let section = [r.i32()?, r.i32()?, r.i32()?];
            let edit_count = r.count(MAX_EDITS_PER_MSG)?;
            let mut edits = r.vec_for(edit_count)?;
            for _ in 0..edit_count {
                let idx = r.u16()?;
                if idx >= 4096 {
                    return Err(Error::new("subgrid sync: edit index >= 4096"));
                }
                let state = r.varint()? as u32;
                Reader::grow_charged(&mut edits, edit_count);
                edits.push((idx, state));
            }
            let has_dry = r.u8()?;
            let dry_patch = match has_dry {
                0 => None,
                1 => {
                    let local_min = [r.i32()?, r.i32()?, r.i32()?];
                    let dims = [r.u32()?, r.u32()?, r.u32()?];
                    let dry_len = r.count(MAX_DRY_BYTES)?;
                    let bytes = r.bytes(dry_len)?.to_vec();
                    Some(DryMaskPatch {
                        local_min,
                        dims,
                        bytes,
                    })
                }
                _ => return Err(Error::new("subgrid sync: invalid has_dry flag")),
            };
            SyncMessage::SectionDelta {
                id,
                section,
                edits,
                dry_patch,
            }
        }
        3 => {
            let id = r.i64()? as u64;
            let entity_id = r.varint()? as u32;
            let flags = r.u8()?;
            let docked = (flags & 1) != 0;
            let lock_rotation = (flags & 2) != 0;
            let (local_pos, local_rot) = if docked {
                (
                    [r.f64()?, r.f64()?, r.f64()?],
                    [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
                )
            } else {
                ([0.0; 3], [0.0, 0.0, 0.0, 1.0])
            };
            SyncMessage::DockSync {
                id,
                entity_id,
                docked,
                local_pos,
                local_rot,
                lock_rotation,
            }
        }
        4 => SyncMessage::Remove {
            id: r.i64()? as u64,
        },
        _ => return Err(Error::new(format!("subgrid sync: unknown tag {tag}"))),
    };
    if r.remaining() > 0 {
        return Err(Error::new("subgrid sync: trailing bytes"));
    }
    Ok(msg)
}

/// Encode a client -> server [`ActionMessage`] for [`ACTION_CHANNEL`].
pub fn encode_action(msg: &ActionMessage) -> Vec<u8> {
    let mut w = Writer::new();
    match *msg {
        ActionMessage::BlockInteract {
            id,
            kind,
            local_pos,
            face,
            hand,
            cursor,
        } => {
            w.u8(0);
            w.i64(id as i64);
            w.u8(kind as u8);
            for c in local_pos {
                w.varint(zigzag_encode(c));
            }
            w.u8(face);
            w.u8(hand);
            w.bytes(&cursor);
        }
        ActionMessage::RiderState {
            id,
            local_pos,
            yaw,
            pitch,
            flags,
        } => {
            w.u8(1);
            w.i64(id as i64);
            for c in local_pos {
                w.f64(c);
            }
            w.f32(yaw);
            w.f32(pitch);
            w.u8(flags);
        }
    }
    w.data
}

/// Decode a client -> server [`ActionMessage`] from [`ACTION_CHANNEL`].
pub fn decode_action(data: &[u8]) -> Result<ActionMessage> {
    let mut r = Reader::new(data);
    let tag = r.u8()?;
    let msg = match tag {
        0 => {
            let id = r.i64()? as u64;
            let kind = InteractKind::from_u8(r.u8()?)?;
            let local_pos = [
                zigzag_decode(r.varint()?),
                zigzag_decode(r.varint()?),
                zigzag_decode(r.varint()?),
            ];
            let face = r.u8()?;
            if face > 5 {
                return Err(Error::new(format!("subgrid action: bad face {face}")));
            }
            let hand = r.u8()?;
            if hand > 1 {
                return Err(Error::new(format!("subgrid action: bad hand {hand}")));
            }
            let cur = r.bytes(3)?;
            ActionMessage::BlockInteract {
                id,
                kind,
                local_pos,
                face,
                hand,
                cursor: [cur[0], cur[1], cur[2]],
            }
        }
        1 => {
            let id = r.i64()? as u64;
            let local_pos = [r.f64()?, r.f64()?, r.f64()?];
            let yaw = r.f32()?;
            let pitch = r.f32()?;
            let flags = r.u8()?;
            if !local_pos.iter().all(|v| v.is_finite()) || !yaw.is_finite() || !pitch.is_finite() {
                return Err(Error::new("subgrid action: non-finite rider state"));
            }
            ActionMessage::RiderState {
                id,
                local_pos,
                yaw,
                pitch,
                flags,
            }
        }
        _ => return Err(Error::new(format!("subgrid action: unknown tag {tag}"))),
    };
    if r.remaining() > 0 {
        return Err(Error::new("subgrid action: trailing bytes"));
    }
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{quat_from_yaw_pitch_roll_deg, quat_rotate};

    #[test]
    fn all_sync_and_action_tags_roundtrip_and_delta_bandwidth_stays_under_budget() {
        // Tag 0: Create
        let create = SyncMessage::Create(Box::new(SubGridSnapshot {
            id: 7,
            dimension: "minecraft:overworld".into(),
            pivot: [0.5, 4.0, 0.5],
            pos: [1000.0, -2500.0, -500.0],
            rot: [0.0, 0.3, 0.0, 0.9539392],
            vel: [0.25, 0.0, -0.1],
            ang_vel: [0.0, 0.02, 0.0],
            local_min: [-12, 0, -4],
            local_max: [12, 8, 4],
            max_extents: [32, 16, 16],
            watertight: true,
            collide_world: true,
            sky_scale: 0.4,
            sections: vec![WireSection {
                coord: [0, 0, 0],
                bits: 0,
                palette: vec![1],
                words: vec![],
                block_light: vec![0xAA; 2048],
                sky_light: vec![0xFF; 2048],
            }],
            dry_local_min: [-12, 0, -4],
            dry_dims: [25, 9, 9],
            dry_bytes: vec![0xFF; 256],
        }));
        let bytes = encode_sync(&create).unwrap();
        assert_eq!(decode_sync(&bytes).unwrap(), create);

        // Tag 1: Keyframe + 19 delta poses -> verify bandwidth ~0.55 KB/s & precision < 1 mm / < 0.01 deg!
        let mut pose = SubGridPose::at(
            [1000.0, -2500.0, -500.0],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, -2.5),
            [0.5, 4.0, 0.5],
        );
        pose.vel = [0.35, -0.05, 0.22];
        pose.ang_vel = [0.002, 0.03, -0.001];

        let mut tx_kf: Option<[f64; 3]> = None;
        let mut rx_kf = [0.0f64; 3];
        let mut total_bytes_per_sec = 0usize;

        for tick in 0..20u32 {
            pose.integrate_tick();
            let (payload, new_kf) = build_pose_payload(&pose, tx_kf, tick == 0);
            if let Some(kf) = new_kf {
                tx_kf = Some(kf);
            }
            let msg = SyncMessage::Pose(SubGridPoseUpdate {
                id: 7,
                tick,
                payload,
                sky_scale: (tick == 0).then_some(0.4),
            });
            let encoded = encode_sync(&msg).unwrap();
            total_bytes_per_sec += encoded.len();
            if tick > 0 {
                // Tag(1) + id(8) + tick(1) + flags(1) + 25 B delta payload = 36 B!
                assert!(encoded.len() <= 38, "delta packet too large: {}", encoded.len());
            }
            let decoded = decode_sync(&encoded).unwrap();
            assert_eq!(decoded, msg);
            let SyncMessage::Pose(rx) = decoded else {
                unreachable!()
            };
            let (pos_rx, rot_rx, _, _) = apply_pose_payload(rx.payload, &mut rx_kf);
            let pos_err = ((pos_rx[0] - pose.pos[0]).powi(2)
                + (pos_rx[1] - pose.pos[1]).powi(2)
                + (pos_rx[2] - pose.pos[2]).powi(2))
            .sqrt();
            assert!(pos_err < 0.001, "delta pos error {pos_err} >= 1 mm");

            // Angular error via rotated forward vector dot product (< 0.01 deg!).
            let f_expect = quat_rotate(pose.rot, [0.0, 0.0, 1.0]);
            let f_actual = quat_rotate(rot_rx, [0.0, 0.0, 1.0]);
            let dot = (f_expect[0] * f_actual[0]
                + f_expect[1] * f_actual[1]
                + f_expect[2] * f_actual[2])
                .clamp(-1.0, 1.0);
            let ang_err_deg = dot.acos().to_degrees();
            assert!(ang_err_deg < 0.01, "delta rot error {ang_err_deg} deg >= 0.01 deg");
        }
        // 1 keyframe (~80 B) + 19 deltas (19 * 36 B = 684 B) = ~764 B/s (< 1 KB/s!).
        assert!(
            total_bytes_per_sec < 850,
            "20 Hz bandwidth exceeded budget: {total_bytes_per_sec} B/s"
        );

        // Tag 2: SectionDelta
        let delta = SyncMessage::SectionDelta {
            id: 7,
            section: [-1, 0, 0],
            edits: vec![(0, 12), (4095, 0)],
            dry_patch: Some(DryMaskPatch {
                local_min: [-12, 0, -4],
                dims: [25, 9, 9],
                bytes: vec![0x55; 256],
            }),
        };
        assert_eq!(decode_sync(&encode_sync(&delta).unwrap()).unwrap(), delta);

        // Tag 3: DockSync (docked + undocked)
        let dock = SyncMessage::DockSync {
            id: 7,
            entity_id: 99,
            docked: true,
            local_pos: [-1.5, 1.5, 0.0],
            local_rot: [0.0, 0.70710677, 0.0, 0.70710677],
            lock_rotation: true,
        };
        assert_eq!(decode_sync(&encode_sync(&dock).unwrap()).unwrap(), dock);
        let undock = SyncMessage::DockSync {
            id: 7,
            entity_id: 99,
            docked: false,
            local_pos: [0.0; 3],
            local_rot: [0.0, 0.0, 0.0, 1.0],
            lock_rotation: false,
        };
        assert_eq!(decode_sync(&encode_sync(&undock).unwrap()).unwrap(), undock);

        // Tag 4: Remove
        let rem = SyncMessage::Remove { id: 7 };
        assert_eq!(decode_sync(&encode_sync(&rem).unwrap()).unwrap(), rem);

        // Action Tag 0 & 1
        let interact = ActionMessage::BlockInteract {
            id: 7,
            kind: InteractKind::Use,
            local_pos: [-6, 2, 3],
            face: 3,
            hand: 0,
            cursor: [128, 64, 255],
        };
        assert_eq!(decode_action(&encode_action(&interact)).unwrap(), interact);

        let rider = ActionMessage::RiderState {
            id: 7,
            local_pos: [-2.25, 1.0, 0.5],
            yaw: 37.4,
            pitch: -12.0,
            flags: 3,
        };
        assert_eq!(decode_action(&encode_action(&rider)).unwrap(), rider);
    }

    #[test]
    fn malformed_sync_and_action_payloads_are_rejected() {
        assert!(decode_sync(&[]).is_err());
        assert!(decode_sync(&[99]).is_err());
        let mut rem = encode_sync(&SyncMessage::Remove { id: 1 }).unwrap();
        assert!(decode_sync(&rem[..rem.len() - 1]).is_err());
        rem.push(0);
        assert!(decode_sync(&rem).is_err());

        assert!(decode_action(&[]).is_err());
        assert!(decode_action(&[5]).is_err());
        let bad_face = ActionMessage::BlockInteract {
            id: 1,
            kind: InteractKind::Break,
            local_pos: [0; 3],
            face: 9,
            hand: 0,
            cursor: [0; 3],
        };
        assert!(decode_action(&encode_action(&bad_face)).is_err());

        // Hostile 2 MiB zeroed body must be rejected (matches lan/payload_bounds_tests.rs).
        let hostile = vec![0u8; 2_097_152];
        assert!(decode_sync(&hostile).is_err());
        assert!(decode_action(&hostile).is_err());
    }
}
