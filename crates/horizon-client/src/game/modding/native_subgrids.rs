//! Movable 360-degree / 6-DOF voxel Sub-Grids (`LevelRef::create_subgrid` / `SubGridRef`):
//! authoritative server store, native Mod API host implementation, Layer 3 camera fog override,
//! and renderer GPU synchronization.

use super::Game;
use horizon_client::blocks::{BlockFacts, Fluid};
use horizon_client::fast_hash::FxHashMap;
use horizon_client::fog::FogType;
use horizon_core::subgrid::{
    MAX_SUBGRID_EXTENTS, SubGridId as CoreSubGridId, SubGridPose as CoreSubGridPose,
    quat_normalize,
};
use horizon_world::registry::BlockStateId;
use horizon_world::subgrid::{SubGrid, store::SubGridStore};
use mod_api::{
    DimensionKey, EntityRef, LevelRef, SubGridError, SubGridId, SubGridPose, SubGridRef,
    SubGridSpec, Vec3,
};

/// Maximum simultaneous movable Sub-Grids per level.
const MAX_SUBGRIDS_PER_LEVEL: usize = 64;

/// World-level registry of active movable Sub-Grids and GPU upload tracking.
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
}

impl SubGrids {
    pub(in crate::game) fn retire_level(&mut self, key: DimensionKey) {
        let doomed: Vec<CoreSubGridId> = self
            .owners
            .iter()
            .filter_map(|(&id, &dim)| (dim == key).then_some(id))
            .collect();
        for id in doomed {
            self.owners.remove(&id);
            self.store.remove(id);
            self.uploaded_versions.remove(&id);
            self.pending_gpu_removals.push(id);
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
    }

    fn count_in_dimension(&self, key: DimensionKey) -> usize {
        self.owners.values().filter(|&&dim| dim == key).count()
    }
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
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        let old = sg
            .set_block(local, state)
            .map_err(|_| SubGridError::OutOfBounds)?;
        Ok(old != state)
    }

    /// `SubGridRef::set_dry_cell_override`
    pub(super) fn sub_grid_set_dry_cell_override(
        &mut self,
        sub_grid: SubGridRef,
        local: [i32; 3],
        dry: Option<bool>,
    ) -> Result<(), SubGridError> {
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.set_dry_cell_override(local, dry);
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
        let sg = self.resolve_subgrid_mut(sub_grid)?;
        sg.dock_entity(u64::from(eid), lp, lr, lock_rotation);
        Ok(())
    }

    /// `SubGridRef::undock_entity`
    pub(super) fn sub_grid_undock_entity(
        &mut self,
        sub_grid: SubGridRef,
        entity: EntityRef,
    ) -> bool {
        self.resolve_subgrid_mut(sub_grid)
            .is_ok_and(|sg| sg.undock_entity(u64::from(entity.id())).is_some())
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
        self.subgrids.pending_gpu_removals.push(core_id);
        true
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
