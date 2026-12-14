//! Movable 360-degree / 6-DOF voxel Sub-Grids (`LevelRef::create_subgrid` / `SubGridRef`):
//! authoritative server store, native Mod API host implementation, Layer 3 camera fog override,
//! tick integration with hull-vs-world sliding & Moonpool docking, local-frame rider carry,
//! and renderer GPU synchronization.

use super::Game;
use horizon_client::blocks::{BlockFacts, Fluid};
use horizon_client::fast_hash::{FxHashMap, FxHashSet};
use horizon_client::fog::FogType;
use horizon_client::sprint::Keys;
use horizon_client::world::World;
use horizon_client_gameplay::rider_carry::{RiderCarryState, RiderTickOutcome};
use horizon_client_gameplay::subgrid_collide::{
    resolve_external_contacts_against_subgrids, resolve_external_velocity_response,
};
use horizon_gameplay::dim::Dim;
use horizon_core::geometry::{Direction, ShapeOp, Vec3 as CoreVec3, VoxelShape};
use horizon_core::paletted::PalettedContainer;
use horizon_core::position::BlockPos;
use horizon_core::subgrid::{
    DryMask, MAX_SUBGRID_EXTENTS, SubGridId as CoreSubGridId, SubGridPose as CoreSubGridPose,
    quat_normalize, quat_rotate,
};
use horizon_protocol::packets::{configuration::CustomPayload, play::Serverbound as S};
use horizon_protocol::subgrid_sync::{
    self, ActionMessage, DryMaskPatch, InteractKind, SubGridPoseUpdate, SubGridSnapshot,
    SyncMessage, WireSection, apply_pose_payload, build_pose_payload,
};
use horizon_world::block_collision::BlockCollisionRegistry;
use horizon_world::collision_context::CollisionContext;
use horizon_world::fluid::{FluidKind, FluidState};
use horizon_world::registry::BlockStateId;
use horizon_world::subgrid::{
    DEFAULT_SUBGRID_BLOCK_STRATEGY, SubGrid, SubGridSection,
    collide::SubGridShapeProvider,
    dock::{compute_docked_transforms, undock_with_release_velocity},
    persist::{load_all_subgrids_from_dir, save_all_subgrids_in_dir},
    raycast::{SubGridRayHit, SubGridRayShapeProvider, clip_subgrids},
    section_and_index,
    store::SubGridStore,
    world_contact::{SolidWorldQuery, step_subgrid_world_contact},
};
use horizon_world::world_ray::{RayBlockMode, RayFluidMode};
use mod_api::{
    DimensionKey, EntityRef, LevelRef, SubGridError, SubGridId, SubGridPose, SubGridRef,
    SubGridSpec, Vec3,
};
use std::path::{Path, PathBuf};

/// Maximum simultaneous movable Sub-Grids per level.
const MAX_SUBGRIDS_PER_LEVEL: usize = 64;

/// Pending rigid Moonpool dock/undock update to flush to LAN clients.
#[derive(Clone, Copy)]
struct PendingDockSync {
    grid_id: CoreSubGridId,
    entity_id: u32,
    docked: bool,
    local_pos: [f64; 3],
    local_rot: [f32; 4],
    lock_rotation: bool,
}

/// World-level registry of active movable Sub-Grids, rider carry state, LAN sync, and GPU tracking.
#[derive(Default)]
pub(crate) struct SubGrids {
    pub(crate) store: SubGridStore,
    /// Map each live Sub-Grid ID to its owning [`DimensionKey`] for fast `LevelRef` validation.
    owners: FxHashMap<CoreSubGridId, DimensionKey>,
    /// Tracks which Sub-Grid IDs have been removed since the last renderer sync.
    pending_gpu_removals: Vec<CoreSubGridId>,
    /// Tracks last uploaded `SubGrid::version` per ID so unchanged DryMasks are not cloned.
    uploaded_versions: FxHashMap<CoreSubGridId, u64>,
    /// Last partial-tick interpolation factor used by the frame camera (read by `camera_fog_type`).
    pub(crate) last_alpha: f64,
    /// Local player's active SubGrid rider carry attachment (`0.000 mm` jitter & zero-snag movement).
    pub(crate) rider_carry: RiderCarryState,
    /// Last tick's carried world-up yaw delta (degrees) for smooth sub-tick camera yaw lerp.
    pub(crate) last_rider_yaw_delta: f32,
    /// Local-frame vertical velocity (blocks/tick) while riding a SubGrid.
    pub(crate) rider_vertical_vel: f64,
    /// Monotonic tick counter driving 1 Hz keyframe / 19 Hz delta poses (~0.55 KB/s).
    sync_tick: u32,
    /// Per LAN guest connection ID: which SubGrid IDs have already received a full `Create` snapshot.
    guest_known: FxHashMap<u32, FxHashSet<CoreSubGridId>>,
    /// Server-side last keyframe world position per SubGrid for 25-byte delta pose encoding.
    tx_keyframes: FxHashMap<CoreSubGridId, [f64; 3]>,
    /// Client-side last keyframe world position per SubGrid for 25-byte delta pose decoding.
    rx_keyframes: FxHashMap<CoreSubGridId, [f64; 3]>,
    /// Sparse block edits pending `SectionDelta` broadcast: `(grid_id, sec_coord) -> [(idx, state)]`.
    pending_edits: FxHashMap<(CoreSubGridId, [i32; 3]), Vec<(u16, u32)>>,
    /// SubGrid IDs whose `DryMask` changed (e.g. airlock override) and need a `SectionDelta` dry patch.
    pending_dry_sync: FxHashSet<CoreSubGridId>,
    /// Queued Moonpool `DockSync` messages.
    pending_docks: Vec<PendingDockSync>,
    /// Queued SubGrid `Remove` messages for LAN guests.
    pending_lan_removals: Vec<CoreSubGridId>,
}

impl SubGrids {
    pub(in crate::game) fn retire_level(&mut self, key: DimensionKey) {
        let doomed: Vec<CoreSubGridId> = self
            .owners
            .iter()
            .filter_map(|(&id, &dim)| (dim == key).then_some(id))
            .collect();
        for id in doomed {
            if self.rider_carry.attached_id() == Some(id) {
                self.rider_carry.clear();
                self.last_rider_yaw_delta = 0.0;
                self.rider_vertical_vel = 0.0;
            }
            self.owners.remove(&id);
            self.store.remove(id);
            self.uploaded_versions.remove(&id);
            self.tx_keyframes.remove(&id);
            self.rx_keyframes.remove(&id);
            self.pending_dry_sync.remove(&id);
            self.pending_gpu_removals.push(id);
            self.pending_lan_removals.push(id);
            for known in self.guest_known.values_mut() {
                known.remove(&id);
            }
        }
    }

    pub(in crate::game) fn retire_world(&mut self) {
        for id in self.owners.keys().copied() {
            self.pending_gpu_removals.push(id);
        }
        self.owners.clear();
        self.store.clear();
        self.uploaded_versions.clear();
        self.last_alpha = 1.0;
        self.rider_carry.clear();
        self.last_rider_yaw_delta = 0.0;
        self.rider_vertical_vel = 0.0;
        self.sync_tick = 0;
        self.guest_known.clear();
        self.tx_keyframes.clear();
        self.rx_keyframes.clear();
        self.pending_edits.clear();
        self.pending_dry_sync.clear();
        self.pending_docks.clear();
        self.pending_lan_removals.clear();
    }

    fn count_in_dimension(&self, key: DimensionKey) -> usize {
        self.owners.values().filter(|&&dim| dim == key).count()
    }
}

/// [`SubGridRayShapeProvider`] backed by Horizon's exact [`BlockCollisionRegistry`] + [`BlockFacts`].
struct RegistrySubGridRayShapes<'a> {
    collision: &'a BlockCollisionRegistry<'a>,
    facts: &'a BlockFacts,
}

impl SubGridRayShapeProvider for RegistrySubGridRayShapes<'_> {
    fn fluid_state(&self, state: BlockStateId) -> FluidState {
        match self.facts.get(state).fluid {
            Fluid::Water => FluidState::WATER,
            Fluid::Lava => FluidState::new(FluidKind::Lava, 8, false),
            Fluid::None | Fluid::Modded => FluidState::EMPTY,
        }
    }

    fn block_shape(
        &self,
        state: BlockStateId,
        _pos: BlockPos,
        _mode: RayBlockMode,
    ) -> VoxelShape {
        if state.0 == 0 || self.facts.is_air(state) {
            return VoxelShape::empty();
        }
        let info = self.facts.get(state);
        if info.fluid != Fluid::None && !info.waterlogged && !info.full_collision {
            return VoxelShape::empty();
        }
        if let Ok(Some(shape)) = self.collision.cached_shapes().cached_shape(state) {
            return shape.clone();
        }
        if !info.outline.is_empty() {
            let mut shape = VoxelShape::empty();
            for b in info.outline.iter() {
                let aabb = horizon_core::geometry::Aabb::new(
                    CoreVec3::new(b[0], b[1], b[2]),
                    CoreVec3::new(b[3], b[4], b[5]),
                );
                if let Ok(part) = VoxelShape::from_box(aabb)
                    && let Ok(joined) = shape.join_unoptimized(&part, ShapeOp::OR)
                {
                    shape = joined;
                }
            }
            return shape;
        }
        VoxelShape::block()
    }

    fn interaction_shape(&self, state: BlockStateId, _pos: BlockPos) -> VoxelShape {
        self.collision
            .cached_shapes()
            .interaction_shape(state)
            .cloned()
            .unwrap_or_else(VoxelShape::empty)
    }

    fn fluid_shape(&self, fluid: FluidState, _pos: BlockPos) -> VoxelShape {
        if fluid.kind() == FluidKind::Empty {
            VoxelShape::empty()
        } else {
            VoxelShape::block()
        }
    }
}

/// Resolve the per-dimension SubGrid save directory under `world_root` (`<world>/subgrids/`
/// for Overworld, `DIM-1/subgrids/` for Nether, `DIM1/subgrids/` for End, or
/// `dimensions/<ns>/<path>/subgrids/` for custom dimensions).
fn subgrid_save_dir(world_root: &Path, dimension: &str) -> PathBuf {
    match dimension {
        "minecraft:overworld" => world_root.join("subgrids"),
        "minecraft:the_nether" => world_root.join("DIM-1").join("subgrids"),
        "minecraft:the_end" => world_root.join("DIM1").join("subgrids"),
        other => {
            let (ns, path) = other.split_once(':').unwrap_or(("minecraft", other));
            world_root
                .join("dimensions")
                .join(ns)
                .join(path)
                .join("subgrids")
        }
    }
}

fn direction_to_u8(dir: Direction) -> u8 {
    match dir {
        Direction::Down => 0,
        Direction::Up => 1,
        Direction::North => 2,
        Direction::South => 3,
        Direction::West => 4,
        Direction::East => 5,
    }
}

fn u8_to_direction(v: u8) -> Direction {
    match v {
        0 => Direction::Down,
        1 => Direction::Up,
        2 => Direction::North,
        3 => Direction::South,
        4 => Direction::West,
        _ => Direction::East,
    }
}

fn snapshot_from_subgrid(sg: &SubGrid) -> SubGridSnapshot {
    let mut sec_keys: Vec<[i32; 3]> = sg.sections.keys().copied().collect();
    sec_keys.sort_unstable();
    let sections = sec_keys
        .into_iter()
        .map(|coord| {
            let sec = &sg.sections[&coord];
            let (bits, palette, words) = sec.blocks.to_wire();
            WireSection {
                coord,
                bits,
                palette,
                words: words.to_vec(),
                block_light: sec.block_light.to_vec(),
                sky_light: sec.sky_light.to_vec(),
            }
        })
        .collect();
    SubGridSnapshot {
        id: sg.id.raw(),
        dimension: sg.dimension.clone(),
        pivot: sg.pose.pivot,
        pos: sg.pose.pos,
        rot: [
            sg.pose.rot[0] as f32,
            sg.pose.rot[1] as f32,
            sg.pose.rot[2] as f32,
            sg.pose.rot[3] as f32,
        ],
        vel: [
            sg.pose.vel[0] as f32,
            sg.pose.vel[1] as f32,
            sg.pose.vel[2] as f32,
        ],
        ang_vel: [
            sg.pose.ang_vel[0] as f32,
            sg.pose.ang_vel[1] as f32,
            sg.pose.ang_vel[2] as f32,
        ],
        local_min: sg.local_min,
        local_max: sg.local_max,
        max_extents: sg.max_extents,
        watertight: sg.watertight,
        collide_world: sg.collide_world,
        sky_scale: sg.ambient_sky_scale,
        sections,
        dry_local_min: sg.dry_mask.local_min,
        dry_dims: sg.dry_mask.dims,
        dry_bytes: sg.dry_mask.to_le_bytes(),
    }
}

/// [`SubGridShapeProvider`] backed by Horizon's exact [`BlockCollisionRegistry`] + [`BlockFacts`].
struct RegistrySubGridShapes<'a> {
    collision: &'a BlockCollisionRegistry<'a>,
    facts: &'a BlockFacts,
}

impl SubGridShapeProvider for RegistrySubGridShapes<'_> {
    #[inline]
    fn is_empty_shape(&self, state: BlockStateId) -> bool {
        if state.0 == 0 {
            return true;
        }
        if self.facts.get(state).fluid != Fluid::None {
            return true;
        }
        !self.collision.may_collide(state)
    }

    fn collision_shape(
        &self,
        state: BlockStateId,
        _position: BlockPos,
        _context: &CollisionContext<'_>,
    ) -> VoxelShape {
        if self.is_empty_shape(state) {
            return VoxelShape::empty();
        }
        if let Ok(Some(shape)) = self.collision.cached_shapes().cached_shape(state) {
            return shape.clone();
        }
        if facts_is_solid(self.facts, state) {
            VoxelShape::block()
        } else {
            VoxelShape::empty()
        }
    }
}

/// [`SolidWorldQuery`] reading Horizon's Overworld chunks for hull-vs-world sliding deflection.
struct WorldSolidQuery<'a> {
    world: &'a World,
    facts: &'a BlockFacts,
}

impl SolidWorldQuery for WorldSolidQuery<'_> {
    #[inline]
    fn is_solid_world(&self, block: [i32; 3]) -> bool {
        let state = self.world.block(block[0], block[1], block[2]);
        facts_is_solid(self.facts, state)
    }
}

/// Convert a unit quaternion into Minecraft entity `(yaw_deg, pitch_deg)`.
fn quat_to_minecraft_yaw_pitch(q: [f64; 4]) -> (f32, f32) {
    let fwd = quat_rotate(q, [0.0, 0.0, 1.0]);
    let yaw = (-fwd[0]).atan2(fwd[2]).to_degrees() as f32;
    let pitch = (-fwd[1]).clamp(-1.0, 1.0).asin().to_degrees() as f32;
    (yaw, pitch)
}

fn vec3_to_arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn arr_to_vec3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

fn all_finite(vals: &[f64]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

fn validate_quat(q: [f64; 4]) -> Result<[f64; 4], SubGridError> {
    if !all_finite(&q) {
        return Err(SubGridError::NotFinite);
    }
    let norm2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if norm2 <= 1e-12 {
        return Err(SubGridError::BadRotation);
    }
    Ok(quat_normalize(q))
}

fn facts_is_hull_seal(facts: &BlockFacts, state: BlockStateId) -> bool {
    if state.0 == 0 {
        return false;
    }
    let info = facts.get(state);
    if info.fluid != Fluid::None {
        return false;
    }
    let name = info.name.as_ref();
    if matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air" | "minecraft:bubble_column"
    ) {
        return false;
    }
    if info.full_collision || info.can_occlude || info.solid_render {
        return true;
    }
    // Acrylic / glass / stained glass / tinted glass / ice / barriers / hatches seal hulls too.
    name.contains("glass")
        || name.contains("ice")
        || name.contains("barrier")
        || name.contains("door")
        || name.contains("trapdoor")
}

fn facts_is_solid(facts: &BlockFacts, state: BlockStateId) -> bool {
    if state.0 == 0 {
        return false;
    }
    let info = facts.get(state);
    info.fluid == Fluid::None && (info.full_collision || info.solid_render || info.can_occlude)
}

/// Compute the world-space axis-aligned bounding box of a [`SubGrid`]'s occupied blocks
/// inflated by `pad` blocks in every direction, or `None` if empty.
fn subgrid_world_aabb(sg: &SubGrid, pad: f64) -> Option<([f64; 3], [f64; 3])> {
    if !sg.has_blocks {
        return None;
    }
    let xs = [f64::from(sg.local_min[0]), f64::from(sg.local_max[0] + 1)];
    let ys = [f64::from(sg.local_min[1]), f64::from(sg.local_max[1] + 1)];
    let zs = [f64::from(sg.local_min[2]), f64::from(sg.local_max[2] + 1)];
    let mut wmin = [f64::INFINITY; 3];
    let mut wmax = [f64::NEG_INFINITY; 3];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let w = sg.pose.local_to_world([x, y, z]);
                for a in 0..3 {
                    wmin[a] = wmin[a].min(w[a]);
                    wmax[a] = wmax[a].max(w[a]);
                }
            }
        }
    }
    Some((
        [wmin[0] - pad, wmin[1] - pad, wmin[2] - pad],
        [wmax[0] + pad, wmax[1] + pad, wmax[2] + pad],
    ))
}

/// Check whether an entity box `[min, max]` overlaps any solid Overworld block.
fn world_aabb_hits_solid(
    world: &World,
    facts: &BlockFacts,
    min: [f64; 3],
    max: [f64; 3],
) -> bool {
    let x0 = (min[0] + 1e-4).floor() as i32;
    let x1 = (max[0] - 1e-4).floor() as i32;
    let y0 = (min[1] + 1e-4).floor() as i32;
    let y1 = (max[1] - 1e-4).floor() as i32;
    let z0 = (min[2] + 1e-4).floor() as i32;
    let z1 = (max[2] - 1e-4).floor() as i32;
    for bz in z0..=z1 {
        for by in y0..=y1 {
            for bx in x0..=x1 {
                if facts_is_solid(facts, world.block(bx, by, bz)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Apply a SubGrid exterior pushback vector `push` to an entity AABB `[min, max]` without shoving
/// the entity into solid Overworld terrain (falls back to axis-wise clear push when pinned near a cliff).
fn clamp_push_against_world(
    world: &World,
    facts: &BlockFacts,
    min: [f64; 3],
    max: [f64; 3],
    push: [f64; 3],
) -> [f64; 3] {
    let cand_min = [min[0] + push[0], min[1] + push[1], min[2] + push[2]];
    let cand_max = [max[0] + push[0], max[1] + push[1], max[2] + push[2]];
    if !world_aabb_hits_solid(world, facts, cand_min, cand_max) {
        return push;
    }
    // Try each axis independently so a swimmer pressed near a rock wall still slides free along clear axes.
    let mut cur_min = min;
    let mut cur_max = max;
    let mut applied = [0.0; 3];
    for a in 0..3 {
        if push[a].abs() <= 1e-9 {
            continue;
        }
        let mut try_min = cur_min;
        let mut try_max = cur_max;
        try_min[a] += push[a];
        try_max[a] += push[a];
        if !world_aabb_hits_solid(world, facts, try_min, try_max) {
            cur_min = try_min;
            cur_max = try_max;
            applied[a] = push[a];
        }
    }
    applied
}

/// Update `sg.submerged` with 1-block waterline hysteresis from loaded Overworld chunks,
/// marking all sections dirty when the submerged state flips so exterior fluid seam culling updates.
fn update_subgrid_submerged(world: &World, facts: &BlockFacts, sg: &mut SubGrid) {
    if !sg.watertight {
        sg.submerged = false;
        return;
    }
    let Some((wmin, wmax)) = subgrid_world_aabb(sg, 0.0) else {
        return;
    };
    let cx_w = 0.5 * (wmin[0] + wmax[0]);
    let cz_w = 0.5 * (wmin[2] + wmax[2]);
    let chunk_key = ((cx_w.floor() as i32) >> 4, (cz_w.floor() as i32) >> 4);
    if !world.chunks.contains_key(&chunk_key) {
        // Chunk not resident yet — preserve existing submerged state instead of flickering.
        return;
    }
    let is_water_at = |x: f64, y: f64, z: f64| -> bool {
        let bx = x.floor() as i32;
        let by = y.floor() as i32;
        let bz = z.floor() as i32;
        facts.get(world.block(bx, by, bz)).fluid == Fluid::Water
    };
    let keel_y = wmin[1] + 0.5;
    let mid_y = 0.5 * (wmin[1] + wmax[1]);
    let samples_enter = [
        (cx_w, keel_y, cz_w),
        (cx_w, mid_y, cz_w),
        (wmin[0] - 0.5, keel_y, cz_w),
        (wmax[0] + 0.5, keel_y, cz_w),
        (cx_w, keel_y, wmin[2] - 0.5),
        (cx_w, keel_y, wmax[2] + 0.5),
    ];
    let next_submerged = if sg.submerged {
        // Hysteresis: remain submerged until even 0.5 blocks below the keel is clear of water.
        let low_y = wmin[1] - 0.5;
        samples_enter
            .iter()
            .any(|&(x, y, z)| is_water_at(x, y, z) || is_water_at(x, low_y, z))
    } else {
        samples_enter.iter().any(|&(x, y, z)| is_water_at(x, y, z))
    };
    if next_submerged != sg.submerged {
        sg.submerged = next_submerged;
        for (&sec_coord, sec_data) in &mut sg.sections {
            sec_data.mesh_gen = sec_data.mesh_gen.wrapping_add(1);
            sg.dirty_sections.insert(sec_coord);
        }
    }
}

impl Game<'_> {
    fn check_subgrid_level(&self, level: LevelRef) -> Result<(), SubGridError> {
        self.native_level_world_result(level)?;
        Ok(())
    }

    fn resolve_subgrid(&self, handle: SubGridRef) -> Result<&SubGrid, SubGridError> {
        self.check_subgrid_level(handle.level())?;
        let core_id = CoreSubGridId(handle.id().raw());
        let owner = self
            .subgrids
            .owners
            .get(&core_id)
            .copied()
            .ok_or(SubGridError::NotFound)?;
        if owner != handle.level().dimension() {
            return Err(SubGridError::NotFound);
        }
        self.subgrids
            .store
            .get(core_id)
            .ok_or(SubGridError::NotFound)
    }

    fn resolve_subgrid_mut(&mut self, handle: SubGridRef) -> Result<&mut SubGrid, SubGridError> {
        self.check_subgrid_level(handle.level())?;
        let core_id = CoreSubGridId(handle.id().raw());
        let owner = self
            .subgrids
            .owners
            .get(&core_id)
            .copied()
            .ok_or(SubGridError::NotFound)?;
        if owner != handle.level().dimension() {
            return Err(SubGridError::NotFound);
        }
        self.subgrids
            .store
            .get_mut(core_id)
            .ok_or(SubGridError::NotFound)
    }

    /// `LevelRef::create_subgrid`
    pub(super) fn level_create_subgrid(
        &mut self,
        level: LevelRef,
        spec: SubGridSpec,
    ) -> Result<SubGridRef, SubGridError> {
        self.check_subgrid_level(level)?;
        let origin = vec3_to_arr(spec.origin);
        let pivot = vec3_to_arr(spec.pivot);
        if !all_finite(&origin) || !all_finite(&pivot) {
            return Err(SubGridError::NotFinite);
        }
        let rot = validate_quat(spec.rot)?;
        for i in 0..3 {
            if spec.max_extents[i] == 0 || spec.max_extents[i] > MAX_SUBGRID_EXTENTS[i] {
                return Err(SubGridError::BadExtents {
                    max: MAX_SUBGRID_EXTENTS,
                });
            }
        }
        let dim = level.dimension();
        if self.subgrids.count_in_dimension(dim) >= MAX_SUBGRIDS_PER_LEVEL {
            return Err(SubGridError::LevelFull {
                limit: MAX_SUBGRIDS_PER_LEVEL as u32,
            });
        }
        let pose = CoreSubGridPose::at(origin, rot, pivot);
        let core_id = self.subgrids.store.create(
            level.dimension_id(),
            pose,
            spec.max_extents,
            spec.watertight,
            spec.collide_world,
        );
        self.subgrids.owners.insert(core_id, dim);
        Ok(SubGridRef::new(level, SubGridId::from_raw(core_id.raw())))
    }

    /// `LevelRef::subgrid`
    pub(super) fn level_subgrid(&self, level: LevelRef, id: SubGridId) -> Option<SubGridRef> {
        self.check_subgrid_level(level).ok()?;
        let core_id = CoreSubGridId(id.raw());
        let &owner = self.subgrids.owners.get(&core_id)?;
        (owner == level.dimension() && self.subgrids.store.get(core_id).is_some())
            .then_some(SubGridRef::new(level, id))
    }

    /// `LevelRef::subgrid_dry_contains`
    pub(super) fn level_subgrid_dry_contains(&self, level: LevelRef, world_pos: Vec3) -> bool {
        if self.check_subgrid_level(level).is_err() {
            return false;
        }
        let p = vec3_to_arr(world_pos);
        if !all_finite(&p) {
            return false;
        }
        self.subgrids
            .store
            .dry_contains_world(level.dimension_id(), p, 1.0)
    }

    /// `SubGridRef::pose`
    pub(super) fn sub_grid_pose(&self, sub_grid: SubGridRef) -> Option<SubGridPose> {
        let sg = self.resolve_subgrid(sub_grid).ok()?;
        Some(SubGridPose {
            pos: arr_to_vec3(sg.pose.pos),
            rot: sg.pose.rot,
            vel: arr_to_vec3(sg.pose.vel),
            ang_vel: arr_to_vec3(sg.pose.ang_vel),
            pivot: arr_to_vec3(sg.pose.pivot),
        })
    }

    /// `SubGridRef::block_state`
    pub(super) fn sub_grid_block_state(
        &self,
        sub_grid: SubGridRef,
        local: [i32; 3],
    ) -> Option<BlockStateId> {
        let sg = self.resolve_subgrid(sub_grid).ok()?;
        Some(sg.get_block(local))
    }

    /// `SubGridRef::dry_contains`
    pub(super) fn sub_grid_dry_contains(&self, sub_grid: SubGridRef, world_pos: Vec3) -> bool {
        let p = vec3_to_arr(world_pos);
        if !all_finite(&p) {
            return false;
        }
        self.resolve_subgrid(sub_grid)
            .is_ok_and(|sg| sg.dry_contains_world(p, 1.0))
    }

    /// `SubGridRef::set_pose`
    pub(super) fn sub_grid_set_pose(
        &mut self,
        sub_grid: SubGridRef,
        pos: Vec3,
        rot: [f64; 4],
    ) -> Result<(), SubGridError> {
        let p = vec3_to_arr(pos);
        if !all_finite(&p) {
            return Err(SubGridError::NotFinite);
        }
        let q = validate_quat(rot)?;
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.pose.set_target(p, q);
        Ok(())
    }

    /// `SubGridRef::set_velocity`
    pub(super) fn sub_grid_set_velocity(
        &mut self,
        sub_grid: SubGridRef,
        vel: Vec3,
        ang_vel: Vec3,
    ) -> Result<(), SubGridError> {
        let v = vec3_to_arr(vel);
        let w = vec3_to_arr(ang_vel);
        if !all_finite(&v) || !all_finite(&w) {
            return Err(SubGridError::NotFinite);
        }
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.pose.vel = v;
        sg.pose.ang_vel = w;
        Ok(())
    }

    /// `SubGridRef::set_block`
    pub(super) fn sub_grid_set_block(
        &mut self,
        sub_grid: SubGridRef,
        local: [i32; 3],
        state: BlockStateId,
    ) -> Result<bool, SubGridError> {
        let core_id = CoreSubGridId(sub_grid.id().raw());
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        let old = sg
            .set_block(local, state)
            .map_err(|_| SubGridError::OutOfBounds)?;
        if old != state {
            let (sec, idx) = section_and_index(local);
            self.subgrids
                .pending_edits
                .entry((core_id, sec))
                .or_default()
                .push((idx as u16, state.0));
            self.subgrids.pending_dry_sync.insert(core_id);
        }
        Ok(old != state)
    }

    /// `SubGridRef::set_dry_cell_override`
    pub(super) fn sub_grid_set_dry_cell_override(
        &mut self,
        sub_grid: SubGridRef,
        local: [i32; 3],
        dry: Option<bool>,
    ) -> Result<(), SubGridError> {
        let core_id = CoreSubGridId(sub_grid.id().raw());
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.set_dry_cell_override(local, dry);
        self.subgrids.pending_dry_sync.insert(core_id);
        Ok(())
    }

    /// `SubGridRef::dock_entity`
    pub(super) fn sub_grid_dock_entity(
        &mut self,
        sub_grid: SubGridRef,
        entity: EntityRef,
        local_pos: Vec3,
        local_rot: [f64; 4],
        lock_rotation: bool,
    ) -> Result<(), SubGridError> {
        let lp = vec3_to_arr(local_pos);
        if !all_finite(&lp) {
            return Err(SubGridError::NotFinite);
        }
        let lr = validate_quat(local_rot)?;
        let eid = entity.id();
        if eid == 0 {
            return Err(SubGridError::InvalidEntity);
        }
        let core_id = CoreSubGridId(sub_grid.id().raw());
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.dock_entity(u64::from(eid), lp, lr, lock_rotation);
        self.subgrids.pending_docks.push(PendingDockSync {
            grid_id: core_id,
            entity_id: eid,
            docked: true,
            local_pos: lp,
            local_rot: [lr[0] as f32, lr[1] as f32, lr[2] as f32, lr[3] as f32],
            lock_rotation,
        });
        Ok(())
    }

    /// `SubGridRef::undock_entity`
    pub(super) fn sub_grid_undock_entity(
        &mut self,
        sub_grid: SubGridRef,
        entity: EntityRef,
    ) -> bool {
        let eid = entity.id();
        let core_id = CoreSubGridId(sub_grid.id().raw());
        let release = match self.resolve_subgrid_mut(sub_grid) {
            Ok(sg) => undock_with_release_velocity(sg, u64::from(eid)),
            Err(_) => return false,
        };
        let Some(release) = release else {
            return false;
        };
        self.subgrids.pending_docks.push(PendingDockSync {
            grid_id: core_id,
            entity_id: eid,
            docked: false,
            local_pos: [0.0; 3],
            local_rot: [0.0, 0.0, 0.0, 1.0],
            lock_rotation: false,
        });
        if let Some(mob) = self.mobs.iter_mut().find(|m| !m.removed && m.id == eid) {
            let (yaw, pitch) = quat_to_minecraft_yaw_pitch(release.world_rot);
            mob.position = CoreVec3::new(
                release.world_pos[0],
                release.world_pos[1],
                release.world_pos[2],
            );
            mob.velocity = CoreVec3::new(
                release.release_vel[0],
                release.release_vel[1],
                release.release_vel[2],
            );
            mob.no_gravity = false;
            mob.yaw = yaw;
            mob.body_yaw = yaw;
            mob.head_yaw = yaw;
            mob.head_pitch = pitch;
            mob.needs_sync = true;
        }
        true
    }

    /// `SubGridRef::destroy`
    pub(super) fn sub_grid_destroy(&mut self, sub_grid: SubGridRef) -> bool {
        if self.check_subgrid_level(sub_grid.level()).is_err() {
            return false;
        }
        let core_id = CoreSubGridId(sub_grid.id().raw());
        let Some(&owner) = self.subgrids.owners.get(&core_id) else {
            return false;
        };
        if owner != sub_grid.level().dimension() {
            return false;
        }
        self.subgrids.owners.remove(&core_id);
        self.subgrids.store.remove(core_id);
        self.subgrids.uploaded_versions.remove(&core_id);
        self.subgrids.tx_keyframes.remove(&core_id);
        self.subgrids.rx_keyframes.remove(&core_id);
        self.subgrids.pending_dry_sync.remove(&core_id);
        self.subgrids.pending_gpu_removals.push(core_id);
        self.subgrids.pending_lan_removals.push(core_id);
        for known in self.subgrids.guest_known.values_mut() {
            known.remove(&core_id);
        }
        true
    }

    /// Authoritative 20 Hz SubGrid simulation tick:
    /// 1. Ensures dirty `DryMask` / `hull_samples` are rebuilt before collision sweeps.
    /// 2. Integrates 6-DOF pose `(vel, ang_vel)` with speculative hull-vs-Overworld sliding deflection.
    /// 3. Samples ambient Overworld skylight into `ambient_sky_scale` (zero relighting cost per tick).
    /// 4. Clamps all Moonpool-docked entities rigidly to their 6-DOF quaternion local poses.
    pub(in crate::game) fn tick_subgrids(&mut self) {
        if self.subgrids.store.is_empty() {
            return;
        }
        let active_dim = self.dim.id();
        let facts = self.res.facts();
        let solid_world = WorldSolidQuery {
            world: &self.world,
            facts,
        };
        let mut docked_updates = Vec::new();

        for sg in self.subgrids.store.iter_mut() {
            if sg.dimension != active_dim {
                continue;
            }
            if sg.dry_dirty {
                sg.rebuild_dry_and_hull(
                    |s| facts_is_hull_seal(facts, s),
                    |s| facts_is_solid(facts, s),
                );
            }
            step_subgrid_world_contact(sg, &solid_world);
            update_subgrid_submerged(&self.world, facts, sg);
            let px = sg.pose.pos[0].floor() as i32;
            let py = sg.pose.pos[1].floor() as i32;
            let pz = sg.pose.pos[2].floor() as i32;
            let sky = (self.world.light(px, py, pz) >> 4) & 0x0F;
            sg.ambient_sky_scale = f32::from(sky) / 15.0;

            if !sg.docked.is_empty() {
                docked_updates.extend(compute_docked_transforms(sg, 1.0));
            }
        }

        for xform in docked_updates {
            let eid = xform.entity_id as u32;
            if let Some(mob) = self.mobs.iter_mut().find(|m| !m.removed && m.id == eid) {
                let (yaw, pitch) = quat_to_minecraft_yaw_pitch(xform.rot);
                mob.previous = mob.position;
                mob.position = CoreVec3::new(xform.pos[0], xform.pos[1], xform.pos[2]);
                mob.velocity = CoreVec3::ZERO;
                mob.no_gravity = true;
                mob.fall_distance = 0.0;
                mob.previous_yaw = mob.yaw;
                mob.previous_body_yaw = mob.body_yaw;
                mob.previous_head_yaw = mob.head_yaw;
                mob.previous_head_pitch = mob.head_pitch;
                mob.yaw = yaw;
                mob.body_yaw = yaw;
                mob.head_yaw = yaw;
                mob.head_pitch = pitch;
                mob.needs_sync = true;
            }
        }
    }

    /// Execute one 20 Hz frame-coherent rider carry + local-frame movement tick for the local player.
    ///
    /// Returns `true` when the player is riding a SubGrid (and local-space movement already ran,
    /// so conflicting Overworld `MotionWorld` movement should be skipped for this tick).
    pub(in crate::game) fn tick_player_subgrid_carry(
        &mut self,
        keys: Keys,
        dead: bool,
        riding: bool,
        sleeping: bool,
    ) -> bool {
        self.subgrids.last_rider_yaw_delta = 0.0;
        if self.subgrids.store.is_empty() || dead || riding || sleeping {
            if dead || riding || sleeping {
                self.subgrids.rider_carry.clear();
                self.subgrids.rider_vertical_vel = 0.0;
            }
            return false;
        }
        let active_dim = self.dim.id();
        let facts = self.res.facts();
        for sg in self.subgrids.store.iter_mut() {
            if sg.dimension == active_dim && sg.dry_dirty {
                sg.rebuild_dry_and_hull(
                    |s| facts_is_hull_seal(facts, s),
                    |s| facts_is_solid(facts, s),
                );
            }
        }

        let Some(p) = self.player.as_ref() else {
            return false;
        };
        let feet_world = [p.position.x, p.position.y, p.position.z];
        let half_width = f64::from(p.dimensions.width) * 0.5;
        let height = f64::from(p.dimensions.height);
        let eye_height = f64::from(p.dimensions.eye_height);
        let was_on_ground = p.ground.on_ground;
        let flying = p.flying;
        let sprinting = keys.sprint && !keys.sprint_suppressed;

        if !self.subgrids.rider_carry.is_riding()
            && self
                .subgrids
                .rider_carry
                .try_attach(&self.subgrids.store, active_dim, feet_world, half_width, height)
                .is_none()
        {
            return false;
        }

        // Check whether the rider is currently submerged in SubGrid-local fluid (e.g. flooded airlock).
        let (in_local_water, eye_in_local_water) =
            if let Some(att) = self.subgrids.rider_carry.attachment
                && let Some(sg) = self.subgrids.store.get(att.subgrid_id)
            {
                let feet_cell = [
                    att.local_feet[0].floor() as i32,
                    (att.local_feet[1] + 0.1).floor() as i32,
                    att.local_feet[2].floor() as i32,
                ];
                let eye_cell = [
                    att.local_feet[0].floor() as i32,
                    (att.local_feet[1] + eye_height).floor() as i32,
                    att.local_feet[2].floor() as i32,
                ];
                (
                    facts.get(sg.get_block(feet_cell)).fluid == Fluid::Water,
                    facts.get(sg.get_block(eye_cell)).fluid == Fluid::Water,
                )
            } else {
                (false, false)
            };

        let [strafe_left, forward] = keys.direction();
        let yaw_rad = f64::from(self.yaw).to_radians();
        let fwd_x = -yaw_rad.sin();
        let fwd_z = yaw_rad.cos();
        let left_x = yaw_rad.cos();
        let left_z = yaw_rad.sin();
        let mut wx = f64::from(forward) * fwd_x + f64::from(strafe_left) * left_x;
        let mut wz = f64::from(forward) * fwd_z + f64::from(strafe_left) * left_z;
        let horiz_len = (wx * wx + wz * wz).sqrt();
        if horiz_len > 1.0 {
            wx /= horiz_len;
            wz /= horiz_len;
        }
        let move_speed = if flying {
            0.40
        } else if in_local_water {
            0.12
        } else if keys.shift {
            0.065
        } else if sprinting {
            0.28
        } else {
            0.215
        };
        let wish_world = [wx * move_speed, 0.0, wz * move_speed];

        let vert_local = if flying {
            let up = if keys.jump { 0.35 } else { 0.0 };
            let dn = if keys.shift { -0.35 } else { 0.0 };
            self.subgrids.rider_vertical_vel = up + dn;
            self.subgrids.rider_vertical_vel
        } else if in_local_water {
            let v = if keys.jump {
                0.12
            } else if keys.shift {
                -0.10
            } else {
                (self.subgrids.rider_vertical_vel * 0.8 - 0.02).clamp(-0.12, 0.15)
            };
            self.subgrids.rider_vertical_vel = v;
            v
        } else if was_on_ground && keys.jump {
            self.subgrids.rider_vertical_vel = 0.42;
            0.42
        } else if was_on_ground {
            self.subgrids.rider_vertical_vel = 0.0;
            -0.08
        } else {
            let v = (self.subgrids.rider_vertical_vel - 0.08) * 0.98;
            self.subgrids.rider_vertical_vel = v;
            v
        };

        let shapes = RegistrySubGridShapes {
            collision: self.collision,
            facts,
        };
        let outcome = self.subgrids.rider_carry.tick_rider(
            &self.subgrids.store,
            &shapes,
            wish_world,
            vert_local,
            was_on_ground && !keys.jump && !in_local_water && !flying,
            half_width,
            height,
            0.6,
            wish_world,
        );

        let Some(player) = self.player.as_mut() else {
            return false;
        };
        match outcome {
            RiderTickOutcome::NotRiding => false,
            RiderTickOutcome::Carried {
                feet_world,
                delta_yaw_deg,
                on_ground,
                hit_ceiling,
                ..
            } => {
                player.position = CoreVec3::new(feet_world[0], feet_world[1], feet_world[2]);
                player.velocity = CoreVec3::new(
                    wish_world[0],
                    self.subgrids.rider_vertical_vel,
                    wish_world[2],
                );
                self.yaw += delta_yaw_deg;
                player.yaw = self.yaw;
                player.head_yaw = self.yaw;
                self.subgrids.last_rider_yaw_delta = delta_yaw_deg;
                player.ground.on_ground = on_ground;
                if on_ground || hit_ceiling {
                    self.subgrids.rider_vertical_vel = 0.0;
                }
                if on_ground || in_local_water || flying {
                    player.fall_distance = 0.0;
                }
                // Watertight dry-cabin buoyancy suppression: only local SubGrid water triggers swimming!
                player.fluids.was_touching_water = in_local_water;
                player.fluids.was_eye_in_water = eye_in_local_water;
                player.swimming = in_local_water && sprinting && !flying;
                if !eye_in_local_water {
                    player.air = player.air.max(300);
                }
                player.health.advance_clock();
                true
            }
            RiderTickOutcome::Detached {
                feet_world,
                inherited_world_vel,
                ..
            } => {
                player.position = CoreVec3::new(feet_world[0], feet_world[1], feet_world[2]);
                player.velocity = CoreVec3::new(
                    inherited_world_vel[0],
                    inherited_world_vel[1],
                    inherited_world_vel[2],
                );
                self.subgrids.rider_vertical_vel = 0.0;
                false
            }
        }
    }

    /// Push a non-riding external player out of any rotated SubGrid exterior hull blocks they touch,
    /// cancelling inward hull-relative velocity cleanly so swimmers slide around hulls without clipping.
    pub(in crate::game) fn push_external_player_from_subgrids(&mut self) {
        if self.subgrids.store.is_empty() || self.subgrids.rider_carry.is_riding() {
            return;
        }
        let Some(p) = self.player.as_ref() else {
            return;
        };
        if p.spectator {
            return;
        }
        let hw = f64::from(p.dimensions.width) * 0.5;
        let h = f64::from(p.dimensions.height);
        let mut pmin = [p.position.x - hw, p.position.y, p.position.z - hw];
        let mut pmax = [p.position.x + hw, p.position.y + h, p.position.z + hw];
        let mut pos = [p.position.x, p.position.y, p.position.z];
        let mut vel = [p.velocity.x, p.velocity.y, p.velocity.z];

        let facts = self.res.facts();
        let shapes = RegistrySubGridShapes {
            collision: self.collision,
            facts,
        };
        let hits = resolve_external_contacts_against_subgrids(
            &self.subgrids.store,
            self.dim.id(),
            &shapes,
            pmin,
            pmax,
            None,
        );
        if hits.is_empty() {
            return;
        }
        let mut on_roof_any = false;
        for hit in hits {
            let safe_push = clamp_push_against_world(&self.world, facts, pmin, pmax, hit.pushback);
            for a in 0..3 {
                pos[a] += safe_push[a];
                pmin[a] += safe_push[a];
                pmax[a] += safe_push[a];
            }
            let (next_vel, on_roof) =
                resolve_external_velocity_response(vel, hit.hull_vel, hit.normal, true);
            vel = next_vel;
            on_roof_any |= on_roof;
        }
        if let Some(player) = self.player.as_mut() {
            player.position = CoreVec3::new(pos[0], pos[1], pos[2]);
            player.velocity = CoreVec3::new(vel[0], vel[1], vel[2]);
            if on_roof_any {
                player.ground.on_ground = true;
                player.fall_distance = 0.0;
            }
        }
    }

    /// Resolve every non-docked mob / fish / free mini-sub against active SubGrid exterior hulls
    /// after `tick_mobs()` so wildlife and free vehicles physically deflect around moving submarines
    /// without clipping through armor walls or being flung.
    pub(in crate::game) fn push_mobs_from_subgrids(&mut self) {
        if self.subgrids.store.is_empty() || self.mobs.is_empty() {
            return;
        }
        let active_dim = self.dim.id();
        let mut union_min = [f64::INFINITY; 3];
        let mut union_max = [f64::NEG_INFINITY; 3];
        let mut has_active_grid = false;
        let mut docked_ids: FxHashSet<u32> = FxHashSet::default();

        for sg in self.subgrids.store.in_dimension(active_dim) {
            if let Some((gmin, gmax)) = subgrid_world_aabb(sg, 3.0) {
                has_active_grid = true;
                for a in 0..3 {
                    union_min[a] = union_min[a].min(gmin[a]);
                    union_max[a] = union_max[a].max(gmax[a]);
                }
            }
            for &eid in sg.docked.keys() {
                docked_ids.insert(eid as u32);
            }
        }
        if !has_active_grid {
            return;
        }

        // Also skip any mob currently riding a docked vehicle.
        if !docked_ids.is_empty() {
            let extra_riders: Vec<u32> = self
                .mobs
                .iter()
                .filter(|m| {
                    !m.removed
                        && m.extra
                            .vehicle_body
                            .is_some_and(|(veh_id, _, _)| docked_ids.contains(&veh_id))
                })
                .map(|m| m.id)
                .collect();
            docked_ids.extend(extra_riders);
        }

        let facts = self.res.facts();
        let shapes = RegistrySubGridShapes {
            collision: self.collision,
            facts,
        };

        for mob in &mut self.mobs {
            if mob.removed
                || mob.no_physics
                || mob.extra.vehicle_body.is_some()
                || docked_ids.contains(&mob.id)
            {
                continue;
            }
            let bounds = mob.bounds();
            let bmin = bounds.min_position();
            let bmax = bounds.max_position();
            if bmax.x < union_min[0]
                || bmin.x > union_max[0]
                || bmax.y < union_min[1]
                || bmin.y > union_max[1]
                || bmax.z < union_min[2]
                || bmin.z > union_max[2]
            {
                continue;
            }

            let mut mmin = [bmin.x, bmin.y, bmin.z];
            let mut mmax = [bmax.x, bmax.y, bmax.z];
            let hits = resolve_external_contacts_against_subgrids(
                &self.subgrids.store,
                active_dim,
                &shapes,
                mmin,
                mmax,
                None,
            );
            if hits.is_empty() {
                continue;
            }

            let mut pos = [mob.position.x, mob.position.y, mob.position.z];
            let mut vel = [mob.velocity.x, mob.velocity.y, mob.velocity.z];
            let mut moved_sq = 0.0f64;
            let mut horiz_moved_sq = 0.0f64;
            for hit in hits {
                let safe_push =
                    clamp_push_against_world(&self.world, facts, mmin, mmax, hit.pushback);
                moved_sq += safe_push[0] * safe_push[0]
                    + safe_push[1] * safe_push[1]
                    + safe_push[2] * safe_push[2];
                horiz_moved_sq += safe_push[0] * safe_push[0] + safe_push[2] * safe_push[2];
                for a in 0..3 {
                    pos[a] += safe_push[a];
                    mmin[a] += safe_push[a];
                    mmax[a] += safe_push[a];
                }
                let (next_vel, _) =
                    resolve_external_velocity_response(vel, hit.hull_vel, hit.normal, false);
                vel = next_vel;
            }

            mob.position = CoreVec3::new(pos[0], pos[1], pos[2]);
            mob.velocity = CoreVec3::new(vel[0], vel[1], vel[2]);
            if horiz_moved_sq > 1e-10 {
                mob.horizontal_collision = true;
            }
            if moved_sq > 1e-10 {
                mob.needs_sync = true;
            }
        }
    }

    /// Frame-coherent sub-tick camera eye evaluated from the exact same `(P_alpha, R_alpha)`
    /// as [`SubGridGpu`] (`0.000 mm` relative camera-to-hull jitter).
    pub(in crate::game) fn subgrid_rider_camera_eye(
        &self,
        alpha: f64,
        eye_height: f64,
    ) -> Option<[f64; 3]> {
        self.subgrids
            .rider_carry
            .rider_camera_eye(&self.subgrids.store, alpha, eye_height)
    }

    /// Last tick's carried SubGrid yaw rotation delta (degrees) for smooth sub-tick yaw interpolation.
    pub(in crate::game) fn subgrid_rider_yaw_delta(&self) -> f32 {
        if self.subgrids.rider_carry.is_riding() {
            self.subgrids.last_rider_yaw_delta
        } else {
            0.0
        }
    }

    /// Dual-space crosshair raycast against all movable SubGrids in the active dimension,
    /// returning the hit ONLY when it is strictly closer than any Overworld block hit.
    pub(in crate::game) fn pick_subgrid_closer_than_world(
        &self,
        alpha: f64,
    ) -> Option<SubGridRayHit> {
        if self.subgrids.store.is_empty() {
            return None;
        }
        let (origin, dir) = self.aim()?;
        let reach = self.block_reach;
        let end = [
            origin[0] + dir[0] * reach,
            origin[1] + dir[1] * reach,
            origin[2] + dir[2] * reach,
        ];
        let shapes = RegistrySubGridRayShapes {
            collision: self.collision,
            facts: self.res.facts(),
        };
        let sg_hit = clip_subgrids(
            &self.subgrids.store,
            self.dim.id(),
            &shapes,
            origin,
            end,
            alpha,
            RayBlockMode::Outline,
            RayFluidMode::None,
            256,
        )?;
        let sg_dist = sg_hit.t * reach;
        if let Some(world_hit) = self.pick() {
            let d = [
                world_hit.point[0] - origin[0],
                world_hit.point[1] - origin[1],
                world_hit.point[2] - origin[2],
            ];
            let world_dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if world_dist <= sg_dist {
                return None;
            }
        }
        Some(sg_hit)
    }

    /// Transform the hit SubGrid block's local outline wireframe edges into world space at
    /// `alpha` so both native `vs_line` and resource-pack `CoreLines` draw a rotated 3D box!
    pub(in crate::game) fn subgrid_outline_edges(
        &self,
        hit: &SubGridRayHit,
        alpha: f64,
    ) -> Vec<[f64; 6]> {
        let Some(sg) = self.subgrids.store.get(hit.id) else {
            return Vec::new();
        };
        let state = sg.get_block(hit.local_pos);
        let facts = self.res.facts().get(state);
        let p = hit.local_pos.map(f64::from);
        let transform_edge = |e: &[f64; 6]| -> [f64; 6] {
            let a = sg
                .pose
                .local_to_world_interpolated(alpha, [p[0] + e[0], p[1] + e[1], p[2] + e[2]]);
            let b = sg
                .pose
                .local_to_world_interpolated(alpha, [p[0] + e[3], p[1] + e[4], p[2] + e[5]]);
            [a[0], a[1], a[2], b[0], b[1], b[2]]
        };
        if let Some(edges) = self
            .collision
            .cached_shapes()
            .context_outline_edges(state, self.outline_context_kind())
        {
            return edges.iter().map(transform_edge).collect();
        }
        if !facts.outline_edges.is_empty() {
            return facts.outline_edges.iter().map(transform_edge).collect();
        }
        horizon_client::blocks::cube_edges()
            .iter()
            .map(transform_edge)
            .collect()
    }

    /// Handle a left-click break against a rotated SubGrid block (local or remote client).
    pub(in crate::game) fn try_attack_subgrid_block(&mut self) -> bool {
        if self.subgrids.store.is_empty() || !self.may_build() {
            return false;
        }
        let Some(hit) = self.pick_subgrid_closer_than_world(1.0) else {
            return false;
        };
        if self.remote.is_some() {
            let cursor = [
                ((hit.local_hit[0] - f64::from(hit.local_pos[0])).clamp(0.0, 1.0) * 255.0) as u8,
                ((hit.local_hit[1] - f64::from(hit.local_pos[1])).clamp(0.0, 1.0) * 255.0) as u8,
                ((hit.local_hit[2] - f64::from(hit.local_pos[2])).clamp(0.0, 1.0) * 255.0) as u8,
            ];
            let data = subgrid_sync::encode_action(&ActionMessage::BlockInteract {
                id: hit.id.raw(),
                kind: InteractKind::Break,
                local_pos: hit.local_pos,
                face: direction_to_u8(hit.face),
                hand: 0,
                cursor,
            });
            self.send(S::CustomPayload(CustomPayload {
                channel: subgrid_sync::ACTION_CHANNEL.into(),
                data,
            }));
            self.swing_arm();
            return true;
        }
        let acted = self.apply_subgrid_block_interact(
            hit.id,
            InteractKind::Break,
            hit.local_pos,
            hit.face,
            0,
        );
        if acted {
            self.swing_arm();
        }
        acted
    }

    /// Handle a right-click use or block placement against a rotated SubGrid block.
    pub(in crate::game) fn try_use_subgrid_block(&mut self) -> bool {
        if self.subgrids.store.is_empty() {
            return false;
        }
        let Some(hit) = self.pick_subgrid_closer_than_world(1.0) else {
            return false;
        };
        let held_places_block = self.held().is_some_and(|stack| {
            self.res
                .items()
                .get(&stack.item)
                .and_then(|i| i.block)
                .or_else(|| self.pack.assets.registry.default_state(&stack.item))
                .is_some_and(|s| s.0 != 0)
        });
        let can_toggle_use = self.subgrids.store.get(hit.id).is_some_and(|sg| {
            let cur = sg.get_block(hit.local_pos);
            self.pack.assets.registry.state(cur).is_some_and(|desc| {
                desc.properties.contains_key("open") || desc.properties.contains_key("powered")
            })
        });
        let kind = if held_places_block && self.may_build() {
            InteractKind::Place
        } else if can_toggle_use {
            InteractKind::Use
        } else {
            return false;
        };
        if self.remote.is_some() {
            let cursor = [
                ((hit.local_hit[0] - f64::from(hit.local_pos[0])).clamp(0.0, 1.0) * 255.0) as u8,
                ((hit.local_hit[1] - f64::from(hit.local_pos[1])).clamp(0.0, 1.0) * 255.0) as u8,
                ((hit.local_hit[2] - f64::from(hit.local_pos[2])).clamp(0.0, 1.0) * 255.0) as u8,
            ];
            let data = subgrid_sync::encode_action(&ActionMessage::BlockInteract {
                id: hit.id.raw(),
                kind,
                local_pos: hit.local_pos,
                face: direction_to_u8(hit.face),
                hand: 0,
                cursor,
            });
            self.send(S::CustomPayload(CustomPayload {
                channel: subgrid_sync::ACTION_CHANNEL.into(),
                data,
            }));
            self.swing_arm();
            return true;
        }
        let acted = self.apply_subgrid_block_interact(hit.id, kind, hit.local_pos, hit.face, 0);
        if acted {
            self.swing_arm();
        }
        acted
    }

    /// Authoritatively validate world-space reach and execute a Break / Place / Use action on a
    /// SubGrid block, triggering incremental `16^3` remeshing, local relighting, `DryMask`
    /// update, and `SectionDelta` LAN broadcast.
    fn apply_subgrid_block_interact(
        &mut self,
        id: CoreSubGridId,
        kind: InteractKind,
        local_pos: [i32; 3],
        face: Direction,
        _hand: u8,
    ) -> bool {
        let Some(eye) = self.eye_position() else {
            return false;
        };
        let reach_limit = self.block_reach + 1.5;
        let world_center = {
            let Some(sg) = self.subgrids.store.get(id) else {
                return false;
            };
            if sg.dimension != self.dim.id() {
                return false;
            }
            let wc = sg.pose.local_to_world([
                f64::from(local_pos[0]) + 0.5,
                f64::from(local_pos[1]) + 0.5,
                f64::from(local_pos[2]) + 0.5,
            ]);
            let d = [wc[0] - eye[0], wc[1] - eye[1], wc[2] - eye[2]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > reach_limit * reach_limit {
                return false;
            }
            wc
        };

        match kind {
            InteractKind::Break => {
                if !self.may_build() {
                    return false;
                }
                let old_state = {
                    let Some(sg) = self.subgrids.store.get_mut(id) else {
                        return false;
                    };
                    let cur = sg.get_block(local_pos);
                    if cur.0 == 0 {
                        return false;
                    }
                    if sg.set_block(local_pos, BlockStateId(0)).is_err() {
                        return false;
                    }
                    cur
                };
                let (sec, idx) = section_and_index(local_pos);
                self.subgrids
                    .pending_edits
                    .entry((id, sec))
                    .or_default()
                    .push((idx as u16, 0));
                self.subgrids.pending_dry_sync.insert(id);
                let sound = self.res.facts().get(old_state).sounds.break_sound.clone();
                if !sound.is_empty() {
                    self.audio.play(&sound, Some(world_center), 1.0, 0.8);
                }
                true
            }
            InteractKind::Place => {
                if !self.may_build() {
                    return false;
                }
                let place_state = self
                    .held()
                    .and_then(|stack| {
                        self.res
                            .items()
                            .get(&stack.item)
                            .and_then(|i| i.block)
                            .or_else(|| self.pack.assets.registry.default_state(&stack.item))
                    })
                    .filter(|s| s.0 != 0);
                let Some(place_state) = place_state else {
                    return false;
                };
                let n = face.normal();
                let target = [local_pos[0] + n[0], local_pos[1] + n[1], local_pos[2] + n[2]];
                let placed = {
                    let Some(sg) = self.subgrids.store.get_mut(id) else {
                        return false;
                    };
                    let existing = sg.get_block(target);
                    if existing.0 != 0 && self.res.facts().get(existing).fluid == Fluid::None {
                        return false;
                    }
                    sg.set_block(target, place_state).is_ok()
                };
                if !placed {
                    return false;
                }
                if !self.creative
                    && let Some(slot) = self.inventory.get_mut(self.selected)
                    && let Some(stack) = slot.as_mut()
                {
                    if stack.count > 1 {
                        stack.count -= 1;
                    } else {
                        *slot = None;
                    }
                }
                let (sec, idx) = section_and_index(target);
                self.subgrids
                    .pending_edits
                    .entry((id, sec))
                    .or_default()
                    .push((idx as u16, place_state.0));
                self.subgrids.pending_dry_sync.insert(id);
                let sound = self.res.facts().get(place_state).sounds.place.clone();
                if !sound.is_empty() {
                    self.audio.play(&sound, Some(world_center), 1.0, 0.8);
                }
                true
            }
            InteractKind::Use => {
                // Toggle open/powered states on doors, trapdoors, hatches, and levers if present.
                let cur = match self.subgrids.store.get(id) {
                    Some(sg) => sg.get_block(local_pos),
                    None => return false,
                };
                let toggled = self.pack.assets.registry.state(cur).and_then(|desc| {
                    let (prop, next_val) = if let Some(v) = desc.properties.get("open") {
                        ("open", if v == "true" { "false" } else { "true" })
                    } else if let Some(v) = desc.properties.get("powered") {
                        ("powered", if v == "true" { "false" } else { "true" })
                    } else {
                        return None;
                    };
                    let mut next = desc.clone();
                    next.properties.insert(prop.to_owned(), next_val.to_owned());
                    self.pack.assets.registry.id(&next)
                });
                if let Some(next_state) = toggled
                    && let Some(sg) = self.subgrids.store.get_mut(id)
                    && sg.set_block(local_pos, next_state).is_ok()
                {
                    let (sec, idx) = section_and_index(local_pos);
                    self.subgrids
                        .pending_edits
                        .entry((id, sec))
                        .or_default()
                        .push((idx as u16, next_state.0));
                    self.subgrids.pending_dry_sync.insert(id);
                    return true;
                }
                false
            }
        }
    }

    /// Server-side 20 Hz LAN synchronization (`horizon:subgrid_sync`):
    /// sends `Create` to newly joined guests, `Remove` for destroyed grids, `SectionDelta` for
    /// sparse edits / airlock `DryMask` changes, `DockSync` for Moonpool clamps, and compact
    /// `~0.55 KB/s` keyframe+delta `Pose` packets!
    pub(in crate::game) fn flush_subgrids_lan(&mut self) {
        let Some(host) = self.lan.as_ref() else {
            self.subgrids.pending_edits.clear();
            self.subgrids.pending_dry_sync.clear();
            self.subgrids.pending_docks.clear();
            self.subgrids.pending_lan_removals.clear();
            return;
        };
        if host.hub.guests.is_empty() {
            self.subgrids.guest_known.clear();
            self.subgrids.pending_edits.clear();
            self.subgrids.pending_dry_sync.clear();
            self.subgrids.pending_docks.clear();
            self.subgrids.pending_lan_removals.clear();
            return;
        }
        let active_conns: FxHashSet<u32> = host.hub.guests.iter().map(|g| g.conn).collect();
        self.subgrids
            .guest_known
            .retain(|conn, _| active_conns.contains(conn));

        // 1. Broadcast removals.
        for id in self.subgrids.pending_lan_removals.drain(..) {
            let msg = SyncMessage::Remove { id: id.raw() };
            for g in host.hub.guests.iter() {
                g.send_subgrid_sync(&msg);
            }
        }

        // 2. Ensure every guest in a SubGrid's dimension has received its `Create` snapshot.
        let active_dim = self.dim.id();
        for sg in self.subgrids.store.in_dimension(active_dim) {
            let mut snap_cache: Option<SyncMessage> = None;
            for g in host.hub.guests.iter() {
                if g.dimension.as_str() != sg.dimension {
                    continue;
                }
                let known = self.subgrids.guest_known.entry(g.conn).or_default();
                if known.insert(sg.id) {
                    let msg = snap_cache.get_or_insert_with(|| {
                        SyncMessage::Create(Box::new(snapshot_from_subgrid(sg)))
                    });
                    g.send_subgrid_sync(msg);
                }
            }
        }

        // 3. Flush sparse `SectionDelta` edits + optional `DryMask` patch.
        let mut dry_synced: FxHashSet<CoreSubGridId> = FxHashSet::default();
        for ((grid_id, sec), edits) in self.subgrids.pending_edits.drain() {
            let Some(sg) = self.subgrids.store.get(grid_id) else {
                continue;
            };
            let include_dry =
                self.subgrids.pending_dry_sync.contains(&grid_id) && dry_synced.insert(grid_id);
            let dry_patch = include_dry.then(|| DryMaskPatch {
                local_min: sg.dry_mask.local_min,
                dims: sg.dry_mask.dims,
                bytes: sg.dry_mask.to_le_bytes(),
            });
            let msg = SyncMessage::SectionDelta {
                id: grid_id.raw(),
                section: sec,
                edits,
                dry_patch,
            };
            for g in host.hub.guests.iter() {
                if g.dimension.as_str() == sg.dimension {
                    g.send_subgrid_sync(&msg);
                }
            }
        }
        // Flush any dry-only overrides (e.g. open outer hatch override with no block edit).
        for grid_id in self.subgrids.pending_dry_sync.drain() {
            if dry_synced.contains(&grid_id) {
                continue;
            }
            let Some(sg) = self.subgrids.store.get(grid_id) else {
                continue;
            };
            let msg = SyncMessage::SectionDelta {
                id: grid_id.raw(),
                section: [0; 3],
                edits: Vec::new(),
                dry_patch: Some(DryMaskPatch {
                    local_min: sg.dry_mask.local_min,
                    dims: sg.dry_mask.dims,
                    bytes: sg.dry_mask.to_le_bytes(),
                }),
            };
            for g in host.hub.guests.iter() {
                if g.dimension.as_str() == sg.dimension {
                    g.send_subgrid_sync(&msg);
                }
            }
        }

        // 4. Flush Moonpool `DockSync` messages.
        for dock in self.subgrids.pending_docks.drain(..) {
            let Some(sg) = self.subgrids.store.get(dock.grid_id) else {
                continue;
            };
            let msg = SyncMessage::DockSync {
                id: dock.grid_id.raw(),
                entity_id: dock.entity_id,
                docked: dock.docked,
                local_pos: dock.local_pos,
                local_rot: dock.local_rot,
                lock_rotation: dock.lock_rotation,
            };
            for g in host.hub.guests.iter() {
                if g.dimension.as_str() == sg.dimension {
                    g.send_subgrid_sync(&msg);
                }
            }
        }

        // 5. Broadcast 20 Hz pose updates (keyframe every 20th tick / 1 Hz, 25 B delta otherwise!).
        let tick = self.subgrids.sync_tick;
        self.subgrids.sync_tick = self.subgrids.sync_tick.wrapping_add(1);
        let force_keyframe = tick.is_multiple_of(20);
        for sg in self.subgrids.store.in_dimension(active_dim) {
            let prev_kf = self.subgrids.tx_keyframes.get(&sg.id).copied();
            let (payload, new_kf) = build_pose_payload(&sg.pose, prev_kf, force_keyframe);
            if let Some(kf) = new_kf {
                self.subgrids.tx_keyframes.insert(sg.id, kf);
            }
            let msg = SyncMessage::Pose(SubGridPoseUpdate {
                id: sg.id.raw(),
                tick,
                payload,
                sky_scale: force_keyframe.then_some(sg.ambient_sky_scale),
            });
            for g in host.hub.guests.iter() {
                if g.dimension.as_str() == sg.dimension {
                    g.send_subgrid_sync(&msg);
                }
            }
        }
    }

    /// Client-side handler for `horizon:subgrid_sync` payloads from the server.
    pub(in crate::game) fn remote_subgrid_sync(&mut self, data: &[u8]) {
        let msg = match subgrid_sync::decode_sync(data) {
            Ok(m) => m,
            Err(e) => {
                log::debug!("Horizon: bad subgrid_sync payload: {e}");
                return;
            }
        };
        match msg {
            SyncMessage::Create(snap) => {
                let core_id = CoreSubGridId(snap.id);
                let mut pose = CoreSubGridPose::at(
                    snap.pos,
                    quat_normalize([
                        f64::from(snap.rot[0]),
                        f64::from(snap.rot[1]),
                        f64::from(snap.rot[2]),
                        f64::from(snap.rot[3]),
                    ]),
                    snap.pivot,
                );
                pose.vel = [
                    f64::from(snap.vel[0]),
                    f64::from(snap.vel[1]),
                    f64::from(snap.vel[2]),
                ];
                pose.ang_vel = [
                    f64::from(snap.ang_vel[0]),
                    f64::from(snap.ang_vel[1]),
                    f64::from(snap.ang_vel[2]),
                ];
                let mut sg = SubGrid::new(
                    core_id,
                    snap.dimension.clone(),
                    pose,
                    snap.max_extents,
                    snap.watertight,
                    snap.collide_world,
                );
                sg.ambient_sky_scale = snap.sky_scale;
                for ws in snap.sections {
                    if let Ok(blocks) = PalettedContainer::from_wire(
                        DEFAULT_SUBGRID_BLOCK_STRATEGY,
                        ws.bits,
                        ws.palette,
                        ws.words,
                    ) {
                        let mut section = SubGridSection::from_blocks(blocks);
                        if ws.block_light.len() == 2048 {
                            section.block_light.copy_from_slice(&ws.block_light);
                        }
                        if ws.sky_light.len() == 2048 {
                            section.sky_light.copy_from_slice(&ws.sky_light);
                        }
                        sg.sections.insert(ws.coord, section);
                        sg.dirty_sections.insert(ws.coord);
                    }
                }
                sg.recompute_bounds();
                if let Some(mask) =
                    DryMask::from_le_bytes(snap.dry_local_min, snap.dry_dims, &snap.dry_bytes)
                {
                    sg.dry_mask = mask;
                    sg.dry_dirty = false;
                } else {
                    sg.dry_dirty = sg.has_blocks;
                }
                sg.light_dirty = false;
                self.subgrids.uploaded_versions.remove(&core_id);
                self.subgrids.rx_keyframes.insert(core_id, snap.pos);
                let dim_key = Dim::from_id(&snap.dimension).key();
                self.subgrids.owners.insert(core_id, dim_key);
                self.subgrids.store.insert(sg);
            }
            SyncMessage::Pose(u) => {
                let core_id = CoreSubGridId(u.id);
                let Some(sg) = self.subgrids.store.get_mut(core_id) else {
                    return;
                };
                let kf = self
                    .subgrids
                    .rx_keyframes
                    .entry(core_id)
                    .or_insert(sg.pose.pos);
                let (pos, rot, vel, ang_vel) = apply_pose_payload(u.payload, kf);
                sg.pose.set_target(pos, rot);
                sg.pose.vel = vel;
                sg.pose.ang_vel = ang_vel;
                if let Some(sky) = u.sky_scale {
                    sg.ambient_sky_scale = sky;
                }
            }
            SyncMessage::SectionDelta {
                id,
                section,
                edits,
                dry_patch,
            } => {
                let core_id = CoreSubGridId(id);
                let Some(sg) = self.subgrids.store.get_mut(core_id) else {
                    return;
                };
                let bx = section[0] << 4;
                let by = section[1] << 4;
                let bz = section[2] << 4;
                for (idx, state) in edits {
                    let lx = bx + i32::from(idx & 15);
                    let lz = bz + i32::from((idx >> 4) & 15);
                    let ly = by + i32::from((idx >> 8) & 15);
                    let _ = sg.set_block([lx, ly, lz], BlockStateId(state));
                }
                if let Some(patch) = dry_patch
                    && let Some(mask) =
                        DryMask::from_le_bytes(patch.local_min, patch.dims, &patch.bytes)
                {
                    sg.dry_mask = mask;
                    sg.dry_dirty = false;
                    sg.version = sg.version.wrapping_add(1);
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
                let core_id = CoreSubGridId(id);
                let Some(sg) = self.subgrids.store.get_mut(core_id) else {
                    return;
                };
                if docked {
                    sg.dock_entity(
                        u64::from(entity_id),
                        local_pos,
                        [
                            f64::from(local_rot[0]),
                            f64::from(local_rot[1]),
                            f64::from(local_rot[2]),
                            f64::from(local_rot[3]),
                        ],
                        lock_rotation,
                    );
                } else {
                    sg.undock_entity(u64::from(entity_id));
                }
            }
            SyncMessage::Remove { id } => {
                let core_id = CoreSubGridId(id);
                if self.subgrids.rider_carry.attached_id() == Some(core_id) {
                    self.subgrids.rider_carry.clear();
                    self.subgrids.last_rider_yaw_delta = 0.0;
                    self.subgrids.rider_vertical_vel = 0.0;
                }
                self.subgrids.owners.remove(&core_id);
                self.subgrids.store.remove(core_id);
                self.subgrids.uploaded_versions.remove(&core_id);
                self.subgrids.rx_keyframes.remove(&core_id);
                self.subgrids.pending_gpu_removals.push(core_id);
            }
        }
    }

    /// Server-side handler for `horizon:subgrid_action` payloads sent by LAN guests.
    pub(in crate::game) fn guest_subgrid_action(&mut self, conn: u32, data: &[u8]) {
        let msg = match subgrid_sync::decode_action(data) {
            Ok(m) => m,
            Err(e) => {
                log::debug!("Horizon: bad subgrid_action payload from conn {conn}: {e}");
                return;
            }
        };
        match msg {
            ActionMessage::BlockInteract {
                id,
                kind,
                local_pos,
                face,
                hand,
                ..
            } => {
                let dir = u8_to_direction(face);
                let acted = self
                    .as_guest(conn, |g| {
                        g.apply_subgrid_block_interact(
                            CoreSubGridId(id),
                            kind,
                            local_pos,
                            dir,
                            hand,
                        )
                    })
                    .unwrap_or(false);
                if acted
                    && let Some(gi) = self.guest_index(conn)
                    && let Some(host) = self.lan.as_mut()
                {
                    host.hub.send_inventory(gi);
                }
            }
            ActionMessage::RiderState {
                id,
                local_pos,
                yaw,
                pitch,
                ..
            } => {
                let world_pos = self
                    .subgrids
                    .store
                    .get(CoreSubGridId(id))
                    .map(|sg| sg.pose.local_to_world(local_pos));
                if let Some(pos) = world_pos
                    && let Some(host) = self.lan.as_mut()
                {
                    let _ = host.hub.update_guest(conn, |g| {
                        g.position = pos;
                        g.yaw = yaw;
                        g.pitch = pitch;
                    });
                }
            }
        }
    }

    /// Persist all live SubGrids to atomic gzipped `<world>/subgrids/<id>.nbt` files.
    pub(in crate::game) fn save_subgrids_to_disk(&self) {
        if self.world_root.as_os_str().is_empty() || self.remote.is_some() {
            return;
        }
        let mut by_dim: FxHashMap<&str, Vec<&SubGrid>> = FxHashMap::default();
        for sg in self.subgrids.store.iter() {
            by_dim.entry(sg.dimension.as_str()).or_default().push(sg);
        }
        // Always include the active dimension so destroyed grids are pruned on disk.
        by_dim.entry(self.dim.id()).or_default();
        for (dim, grids) in by_dim {
            let dir = subgrid_save_dir(&self.world_root, dim);
            if let Err(e) = save_all_subgrids_in_dir(&dir, grids) {
                log::warn!("Horizon: failed to save subgrids for {dim}: {e}");
            }
        }
    }

    /// Load persisted `<world>/subgrids/<id>.nbt` files on world open and restore them into
    /// `self.subgrids.store` (regenerating `DryMask` and `hull_samples` cleanly).
    pub(in crate::game) fn load_subgrids_from_disk(&mut self) {
        if self.world_root.as_os_str().is_empty() || self.remote.is_some() {
            return;
        }
        for dim in Dim::all() {
            let dim_id = dim.id();
            let dir = subgrid_save_dir(&self.world_root, dim_id);
            match load_all_subgrids_from_dir(&dir) {
                Ok(loaded) => {
                    for sg in loaded {
                        let id = sg.id;
                        let dim_key = Dim::from_id(&sg.dimension).key();
                        self.subgrids.owners.insert(id, dim_key);
                        self.subgrids.store.insert(sg);
                    }
                }
                Err(e) => {
                    log::warn!("Horizon: failed to load subgrids for {dim_id}: {e}");
                }
            }
        }
    }

    /// Layer 3 watertight ocean suppression (`Camera.getFluidInCamera` override in `fov.rs`):
    ///
    /// 1. If the camera lies inside a SubGrid-local fluid block (e.g. a flooded airlock),
    ///    return `Some(FogType::Water)` / `Some(FogType::Lava)`.
    /// 2. Else if the camera lies inside any watertight SubGrid's `DryMask`, return
    ///    `Some(FogType::Atmospheric)` so Overworld underwater fog & tint vanish inside dry cabins.
    /// 3. Else return `None` to fall through to vanilla Overworld fluid fog.
    pub(in crate::game) fn subgrid_camera_fog_type(
        &self,
        camera: [f64; 3],
        facts: &BlockFacts,
    ) -> Option<FogType> {
        if self.subgrids.store.is_empty() {
            return None;
        }
        let dim = self.dim.id();
        let alpha = self.subgrids.last_alpha;
        if let Some((_, _, state)) = self.subgrids.store.local_block_at_world(dim, camera, alpha) {
            let info = facts.get(state);
            match info.fluid {
                Fluid::Water => return Some(FogType::Water),
                Fluid::Lava => return Some(FogType::Lava),
                _ => {
                    if info.name.as_ref() == "minecraft:powder_snow" {
                        return Some(FogType::PowderSnow);
                    }
                }
            }
        }
        if self.subgrids.store.dry_contains_world(dim, camera, alpha) {
            return Some(FogType::Atmospheric);
        }
        None
    }

    /// Synchronize dirty SubGrid `DryMask`s, local lighting, section meshes, and poses to the GPU
    /// [`horizon_client::gfx::Renderer`] before a world frame renders.
    pub(in crate::game) fn sync_subgrids_to_renderer(&mut self, alpha: f64) {
        self.subgrids.last_alpha = alpha;
        let has_removals = !self.subgrids.pending_gpu_removals.is_empty();
        if self.subgrids.store.is_empty() && !has_removals {
            return;
        }
        let facts = self.res.facts();
        let active_dim = self.dim.id();

        // Rebuild any dirty DryMasks and local light maps on SubGrids in the active dimension.
        let mut to_upload_sections: Vec<(
            CoreSubGridId,
            [i32; 3],
            u32,
            Option<horizon_client::mesher::SectionMesh>,
        )> = Vec::new();
        let mut pose_updates: Vec<(
            CoreSubGridId,
            CoreSubGridPose,
            bool,
            f32,
            Option<horizon_core::subgrid::DryMask>,
        )> = Vec::new();

        for sg in self.subgrids.store.iter_mut() {
            if sg.dimension != active_dim {
                continue;
            }
            if sg.dry_dirty {
                sg.rebuild_dry_and_hull(
                    |s| facts_is_hull_seal(facts, s),
                    |s| facts_is_solid(facts, s),
                );
            }
            if sg.light_dirty {
                sg.rebuild_local_light(
                    |s| facts.get(s).emission,
                    |s| facts.get(s).dampening,
                );
            }
            update_subgrid_submerged(&self.world, facts, sg);
            let version_changed = self
                .subgrids
                .uploaded_versions
                .get(&sg.id)
                .copied()
                != Some(sg.version);
            let mask_opt = version_changed.then(|| sg.dry_mask.clone());
            if version_changed {
                self.subgrids.uploaded_versions.insert(sg.id, sg.version);
            }
            pose_updates.push((sg.id, sg.pose, sg.watertight, sg.ambient_sky_scale, mask_opt));

            if !sg.dirty_sections.is_empty() {
                let dirty: Vec<[i32; 3]> = sg.dirty_sections.drain().collect();
                for sec in dirty {
                    if let Some(sec_data) = sg.sections.get(&sec) {
                        let mesh = self.streaming.mesh_subgrid_section(sg, sec);
                        to_upload_sections.push((sg.id, sec, sec_data.mesh_gen, Some(mesh)));
                    } else {
                        to_upload_sections.push((sg.id, sec, 0, None));
                    }
                }
            }
        }

        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        renderer.set_subgrid_alpha(alpha);
        for id in self.subgrids.pending_gpu_removals.drain(..) {
            renderer.remove_subgrid(id);
        }
        for (id, pose, watertight, sky_scale, dry_mask) in pose_updates {
            renderer.upsert_subgrid_pose(id, pose, watertight, sky_scale, dry_mask);
        }
        for (id, sec, mesh_gen, mesh) in to_upload_sections {
            match mesh {
                Some(mesh) => renderer.upload_subgrid_section(id, sec, mesh_gen, &mesh),
                None => renderer.remove_subgrid_section(id, sec),
            }
        }
    }
}
