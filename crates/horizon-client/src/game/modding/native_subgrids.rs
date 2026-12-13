//! Movable 360-degree / 6-DOF voxel Sub-Grids (`LevelRef::create_subgrid` / `SubGridRef`):
//! authoritative server store, native Mod API host implementation, Layer 3 camera fog override,
//! tick integration with hull-vs-world sliding & Moonpool docking, local-frame rider carry,
//! and renderer GPU synchronization.

use super::Game;
use horizon_client::blocks::{BlockFacts, Fluid};
use horizon_client::fast_hash::FxHashMap;
use horizon_client::fog::FogType;
use horizon_client::sprint::Keys;
use horizon_client::world::World;
use horizon_client_gameplay::rider_carry::{RiderCarryState, RiderTickOutcome};
use horizon_client_gameplay::subgrid_collide::resolve_external_against_subgrids;
use horizon_core::geometry::{Vec3 as CoreVec3, VoxelShape};
use horizon_core::position::BlockPos;
use horizon_core::subgrid::{
    MAX_SUBGRID_EXTENTS, SubGridId as CoreSubGridId, SubGridPose as CoreSubGridPose,
    quat_normalize, quat_rotate,
};
use horizon_world::block_collision::BlockCollisionRegistry;
use horizon_world::collision_context::CollisionContext;
use horizon_world::registry::BlockStateId;
use horizon_world::subgrid::{
    SubGrid,
    collide::SubGridShapeProvider,
    dock::{compute_docked_transforms, undock_with_release_velocity},
    store::SubGridStore,
    world_contact::{SolidWorldQuery, step_subgrid_world_contact},
};
use mod_api::{
    DimensionKey, EntityRef, LevelRef, SubGridError, SubGridId, SubGridPose, SubGridRef,
    SubGridSpec, Vec3,
};

/// Maximum simultaneous movable Sub-Grids per level.
const MAX_SUBGRIDS_PER_LEVEL: usize = 64;

/// World-level registry of active movable Sub-Grids, rider carry state, and GPU upload tracking.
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
        self.rider_carry.clear();
        self.last_rider_yaw_delta = 0.0;
        self.rider_vertical_vel = 0.0;
    }

    fn count_in_dimension(&self, key: DimensionKey) -> usize {
        self.owners.values().filter(|&&dim| dim == key).count()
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
        let eid = entity.id();
        let release = match self.resolve_subgrid_mut(sub_grid) {
            Ok(sg) => undock_with_release_velocity(sg, u64::from(eid)),
            Err(_) => return false,
        };
        let Some(release) = release else {
            return false;
        };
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
        self.subgrids.pending_gpu_removals.push(core_id);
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

    /// Push a non-riding external player out of any rotated SubGrid exterior hull blocks they touch.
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
        let pmin = [p.position.x - hw, p.position.y, p.position.z - hw];
        let pmax = [p.position.x + hw, p.position.y + h, p.position.z + hw];
        let shapes = RegistrySubGridShapes {
            collision: self.collision,
            facts: self.res.facts(),
        };
        let contact = resolve_external_against_subgrids(
            &self.subgrids.store,
            self.dim.id(),
            &shapes,
            pmin,
            pmax,
            None,
        );
        if contact.hit_subgrid.is_some()
            && let Some(player) = self.player.as_mut()
        {
            player.position = CoreVec3::new(
                player.position.x + contact.pushback[0],
                player.position.y + contact.pushback[1],
                player.position.z + contact.pushback[2],
            );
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
