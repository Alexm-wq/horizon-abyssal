//! Dual-space local-frame entity collision against movable [`SubGrid`] volumes.
//!
//! Riders standing inside or on a rotated SubGrid resolve a local-upright AABB
//! (`0.6 x 1.8 x 0.6`, `max_step = 0.6`) via Horizon's exact `resolve_world_movement`,
//! eliminating corner snagging through 1-block doorways at arbitrary 360-degree yaw/pitch
//! and eliminating tangential gravity slip on pitched decks.

use super::SubGrid;
use crate::block_collision_scan::{BlockCollisionWorld, CollisionBlock, CollisionScanError};
use crate::collision_context::CollisionContext;
use crate::entity_obstruction::EntityIdentity;
use crate::registry::BlockStateId;
use crate::world_movement::{EntityMovementWorld, MovementRequest, resolve_world_movement};
use horizon_core::geometry::{Aabb, Vec3, VoxelShape};
use horizon_core::position::{BlockPos, ChunkPos};
use horizon_core::subgrid::{add3, quat_inv_rotate, quat_rotate, sub3};
use std::convert::Infallible;

/// Shape provider mapping a SubGrid local block state to its [`VoxelShape`].
pub trait SubGridShapeProvider {
    /// Whether `state` always produces an empty collision shape (e.g. air, water, grass).
    fn is_empty_shape(&self, state: BlockStateId) -> bool;
    /// Return the block-local `[0..1]^3` collision [`VoxelShape`] for `state`.
    fn collision_shape(
        &self,
        state: BlockStateId,
        position: BlockPos,
        context: &CollisionContext<'_>,
    ) -> VoxelShape;
}

/// Simple full-cube shape provider where any block matching `is_solid` is a unit `1x1x1` cube.
pub struct SolidCubeShapes<F> {
    pub is_solid: F,
}

impl<F: Fn(BlockStateId) -> bool> SubGridShapeProvider for SolidCubeShapes<F> {
    #[inline]
    fn is_empty_shape(&self, state: BlockStateId) -> bool {
        state.0 == 0 || !(self.is_solid)(state)
    }

    #[inline]
    fn collision_shape(
        &self,
        state: BlockStateId,
        _position: BlockPos,
        _context: &CollisionContext<'_>,
    ) -> VoxelShape {
        if self.is_empty_shape(state) {
            VoxelShape::empty()
        } else {
            VoxelShape::from_cube([1, 1, 1], &[true]).expect("unit cube VoxelShape")
        }
    }
}

/// Adapter exposing a [`SubGrid`]'s sparse `16^3` sections as a [`BlockCollisionWorld`] and
/// [`EntityMovementWorld`] in SubGrid-local coordinates.
pub struct SubGridCollisionWorld<'a, P> {
    pub grid: &'a SubGrid,
    pub shapes: &'a P,
}

impl<'a, P> SubGridCollisionWorld<'a, P> {
    pub fn new(grid: &'a SubGrid, shapes: &'a P) -> Self {
        Self { grid, shapes }
    }
}

impl<P: SubGridShapeProvider> BlockCollisionWorld for SubGridCollisionWorld<'_, P> {
    type Error = Infallible;
    type Chunk = (i32, i32);

    fn collision_chunk(&mut self, position: ChunkPos) -> Result<Option<Self::Chunk>, Self::Error> {
        Ok(Some((position.x, position.z)))
    }

    fn collision_block(
        &mut self,
        _chunk: Self::Chunk,
        position: BlockPos,
    ) -> Result<CollisionBlock, Self::Error> {
        let state = self.grid.get_block([position.x, position.y, position.z]);
        Ok(CollisionBlock {
            state,
            large_collision_shape: false,
            moving_piston: false,
            empty_shape: self.shapes.is_empty_shape(state),
        })
    }

    fn is_suffocating(
        &mut self,
        _chunk: Self::Chunk,
        block: CollisionBlock,
        _position: BlockPos,
    ) -> Result<bool, Self::Error> {
        Ok(!block.empty_shape)
    }

    fn context_shape(
        &mut self,
        block: CollisionBlock,
        position: BlockPos,
        context: &CollisionContext<'_>,
    ) -> Result<VoxelShape, Self::Error> {
        Ok(self.shapes.collision_shape(block.state, position, context))
    }

    fn section_is_empty(
        &mut self,
        chunk: Self::Chunk,
        section_y: i32,
    ) -> Result<bool, Self::Error> {
        Ok(!self
            .grid
            .sections
            .contains_key(&[chunk.0, section_y, chunk.1]))
    }

    fn may_reach_out(
        &mut self,
        _chunk: Self::Chunk,
        _section_y: i32,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
}

impl<P: SubGridShapeProvider> EntityMovementWorld for SubGridCollisionWorld<'_, P> {
    type Error = Infallible;

    fn entity_collisions(
        &mut self,
        _entity: EntityIdentity,
        _bounds: Aabb,
    ) -> Result<Vec<VoxelShape>, Self::Error> {
        Ok(Vec::new())
    }

    fn movement_border(
        &mut self,
        _entity: EntityIdentity,
        _bounds: Aabb,
    ) -> Result<Option<VoxelShape>, Self::Error> {
        Ok(None)
    }
}

/// Outcome of resolving a rider's tick displacement inside a [`SubGrid`]'s local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalMoveResult {
    pub feet_local: [f64; 3],
    pub feet_world: [f64; 3],
    pub actual_delta_local: [f64; 3],
    pub actual_delta_world: [f64; 3],
    pub on_ground: bool,
    pub hit_horizontal: bool,
    pub hit_ceiling: bool,
}

/// Resolve an entity's local-space displacement `delta_local` inside `grid` using a
/// local-upright AABB `[feet_local.x +- half_width, feet_local.y .. feet_local.y + height, feet_local.z +- half_width]`.
///
/// Using local-upright bounds + pure local `-Y` deck gravity guarantees:
/// 1. Zero snagging when walking through 1-block corridors/doorways at `37.4 deg` yaw / `12 deg` pitch.
/// 2. Zero tangential gravity slip (`< 1e-6` over 100 idle ticks) on pitched decks!
#[allow(clippy::too_many_arguments)]
pub fn resolve_local_rider_movement<P: SubGridShapeProvider>(
    grid: &SubGrid,
    shapes: &P,
    feet_local: [f64; 3],
    half_width: f64,
    height: f64,
    delta_local: [f64; 3],
    on_ground: bool,
    max_step: f32,
) -> Result<LocalMoveResult, CollisionScanError<Infallible>> {
    let bounds = Aabb::new(
        Vec3::new(
            feet_local[0] - half_width,
            feet_local[1],
            feet_local[2] - half_width,
        ),
        Vec3::new(
            feet_local[0] + half_width,
            feet_local[1] + height,
            feet_local[2] + half_width,
        ),
    );
    let mut world = SubGridCollisionWorld::new(grid, shapes);
    let req = MovementRequest {
        entity: EntityIdentity(1),
        context: CollisionContext::empty(false),
        bounds,
        movement: Vec3::new(delta_local[0], delta_local[1], delta_local[2]),
        max_step,
        on_ground,
        candidate_budget: 4096,
    };
    let moved = resolve_world_movement(&mut world, req)?;
    let actual_delta_local = [moved.x, moved.y, moved.z];
    let new_feet_local = add3(feet_local, actual_delta_local);
    let new_feet_world = grid.pose.local_to_world(new_feet_local);
    let old_feet_world = grid.pose.local_to_world(feet_local);
    let actual_delta_world = sub3(new_feet_world, old_feet_world);

    let hit_x = (delta_local[0] - actual_delta_local[0]).abs() > 1e-7;
    let hit_z = (delta_local[2] - actual_delta_local[2]).abs() > 1e-7;
    let hit_y = (delta_local[1] - actual_delta_local[1]).abs() > 1e-7;

    Ok(LocalMoveResult {
        feet_local: new_feet_local,
        feet_world: new_feet_world,
        actual_delta_local,
        actual_delta_world,
        on_ground: hit_y && delta_local[1] < 0.0,
        hit_horizontal: hit_x || hit_z,
        hit_ceiling: hit_y && delta_local[1] > 0.0,
    })
}

/// Convert a world-space player walk intent `wish_world` and deck-normal gravity `gravity_y`
/// into SubGrid-local displacement without inducing tangential slope drift when grounded.
pub fn rider_local_displacement(
    grid: &SubGrid,
    wish_world: [f64; 3],
    vertical_vel_local: f64,
    on_ground: bool,
) -> [f64; 3] {
    let mut d = quat_inv_rotate(grid.pose.rot, wish_world);
    if on_ground {
        // Keep walking tangent to the SubGrid deck and apply vertical gravity purely along local -Y
        // so standing idle on a 12-degree pitched deck never slides downhill.
        d[1] = vertical_vel_local;
    } else {
        d[1] += vertical_vel_local;
    }
    d
}

/// External non-rider (e.g. swimmer or mob outside the submarine) collision against a rotated
/// [`SubGrid`] hull: OBB broad-phase -> local AABB narrow-phase -> world pushback vector.
///
/// Returns `Some(world_pushback)` if the entity's AABB `[min, max]` penetrates solid SubGrid blocks.
pub fn external_entity_pushback<P: SubGridShapeProvider>(
    grid: &SubGrid,
    shapes: &P,
    entity_min: [f64; 3],
    entity_max: [f64; 3],
) -> Option<[f64; 3]> {
    let obb = grid.obb(1.0)?;
    if !obb.inflated(0.1).intersects_aabb(entity_min, entity_max) {
        return None;
    }
    let center_w = [
        0.5 * (entity_min[0] + entity_max[0]),
        0.5 * (entity_min[1] + entity_max[1]),
        0.5 * (entity_min[2] + entity_max[2]),
    ];
    let half_w = [
        0.5 * (entity_max[0] - entity_min[0]),
        0.5 * (entity_max[1] - entity_min[1]),
        0.5 * (entity_max[2] - entity_min[2]),
    ];
    let radius = half_w[0].max(half_w[2]);
    let center_l = grid.pose.world_to_local(center_w);
    let local_min = [
        center_l[0] - radius,
        center_l[1] - half_w[1],
        center_l[2] - radius,
    ];
    let local_max = [
        center_l[0] + radius,
        center_l[1] + half_w[1],
        center_l[2] + radius,
    ];

    let bx0 = local_min[0].floor() as i32;
    let bx1 = local_max[0].floor() as i32;
    let by0 = local_min[1].floor() as i32;
    let by1 = local_max[1].floor() as i32;
    let bz0 = local_min[2].floor() as i32;
    let bz1 = local_max[2].floor() as i32;

    let mut total_push = [0.0f64; 3];
    let mut hit = false;
    for bz in bz0..=bz1 {
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                let st = grid.get_block([bx, by, bz]);
                if shapes.is_empty_shape(st) {
                    continue;
                }
                let bmin = [f64::from(bx), f64::from(by), f64::from(bz)];
                let bmax = [bmin[0] + 1.0, bmin[1] + 1.0, bmin[2] + 1.0];
                let ox = (local_max[0].min(bmax[0])) - (local_min[0].max(bmin[0]));
                let oy = (local_max[1].min(bmax[1])) - (local_min[1].max(bmin[1]));
                let oz = (local_max[2].min(bmax[2])) - (local_min[2].max(bmin[2]));
                if ox <= 0.0 || oy <= 0.0 || oz <= 0.0 {
                    continue;
                }
                hit = true;
                // Push out along the minimum penetration axis of this solid hull cell.
                let bcenter = [bmin[0] + 0.5, bmin[1] + 0.5, bmin[2] + 0.5];
                if ox <= oy && ox <= oz {
                    let sign = if center_l[0] >= bcenter[0] { 1.0 } else { -1.0 };
                    let p = sign * ox;
                    if p.abs() > total_push[0].abs() {
                        total_push[0] = p;
                    }
                } else if oy <= ox && oy <= oz {
                    let sign = if center_l[1] >= bcenter[1] { 1.0 } else { -1.0 };
                    let p = sign * oy;
                    if p.abs() > total_push[1].abs() {
                        total_push[1] = p;
                    }
                } else {
                    let sign = if center_l[2] >= bcenter[2] { 1.0 } else { -1.0 };
                    let p = sign * oz;
                    if p.abs() > total_push[2].abs() {
                        total_push[2] = p;
                    }
                }
            }
        }
    }
    hit.then(|| quat_rotate(grid.pose.rot, total_push))
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{SubGridId, SubGridPose, quat_from_yaw_pitch_roll_deg};

    const HULL: BlockStateId = BlockStateId(1);

    fn shapes() -> SolidCubeShapes<fn(BlockStateId) -> bool> {
        SolidCubeShapes {
            is_solid: |s| s == HULL,
        }
    }

    /// Build a rotated 37.4 deg yaw / 12 deg pitch corridor with a 1-block-wide doorway at x = 0, z = 0.
    fn rotated_corridor_subgrid() -> SubGrid {
        let pose = SubGridPose::at(
            [50.0, -200.0, -30.0],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0),
            [0.5, 2.0, 0.5],
        );
        let mut sg = SubGrid::new(
            SubGridId(1),
            "minecraft:overworld",
            pose,
            [32, 16, 16],
            true,
            true,
        );
        // Floor at y = 0, ceiling at y = 4, side walls at z = -1 and z = +1 (1-block-wide corridor at z = 0!).
        for x in -6..=6 {
            for z in -1..=1 {
                sg.set_block([x, 0, z], HULL).unwrap();
                sg.set_block([x, 4, z], HULL).unwrap();
                if z != 0 {
                    for y in 1..=3 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        // 1-block-wide, 2-block-tall doorway frame at x = 0 (y = 3 lintel).
        sg.set_block([0, 3, 0], HULL).unwrap();
        sg
    }

    #[test]
    fn player_walks_through_1_block_doorway_at_37_4_yaw_12_pitch_without_snagging() {
        let sg = rotated_corridor_subgrid();
        let sh = shapes();
        let mut feet = [-4.5, 1.0, 0.5]; // standing on floor y = 1.0, centered in 1-block doorway z in [0..1]
        for _tick in 0..45 {
            let res = resolve_local_rider_movement(
                &sg,
                &sh,
                feet,
                0.3,
                1.8,
                [0.2, -0.08, 0.0], // walk +X with normal deck gravity
                true,
                0.6,
            )
            .unwrap();
            assert!(!res.hit_horizontal, "snagged at local feet {:?}", res.feet_local);
            assert!(res.on_ground, "lost ground at local feet {:?}", res.feet_local);
            feet = res.feet_local;
        }
        // Walked cleanly from x = -4.5 through the x = 0 doorway all the way to x = +4.5!
        assert!(feet[0] > 4.4, "expected x > 4.4, got {}", feet[0]);
        assert!((feet[1] - 1.0).abs() < 1e-6);
        assert!((feet[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn idle_player_on_12_deg_pitched_deck_has_zero_slip_over_100_ticks() {
        let sg = rotated_corridor_subgrid();
        let sh = shapes();
        let start = [-2.5, 1.0, 0.5];
        let mut feet = start;
        for _ in 0..100 {
            let d = rider_local_displacement(&sg, [0.0; 3], -0.08, true);
            let res = resolve_local_rider_movement(&sg, &sh, feet, 0.3, 1.8, d, true, 0.6).unwrap();
            assert!(res.on_ground);
            feet = res.feet_local;
        }
        let drift = ((feet[0] - start[0]).powi(2)
            + (feet[1] - start[1]).powi(2)
            + (feet[2] - start[2]).powi(2))
        .sqrt();
        assert!(
            drift < 1e-6,
            "idle player slipped on 12-deg deck: drift = {drift}"
        );
    }

    #[test]
    fn external_swimmer_pushed_out_of_rotated_hull() {
        let sg = rotated_corridor_subgrid();
        let sh = shapes();
        // Place swimmer penetrating the side wall at local (0.5, 2.0, 1.2) -> inside solid z = 1 block.
        let p_w = sg.pose.local_to_world([0.5, 2.0, 1.2]);
        let push = external_entity_pushback(
            &sg,
            &sh,
            [p_w[0] - 0.3, p_w[1] - 0.4, p_w[2] - 0.3],
            [p_w[0] + 0.3, p_w[1] + 0.4, p_w[2] + 0.3],
        )
        .expect("swimmer penetrating hull wall must receive pushback");
        let len = (push[0] * push[0] + push[1] * push[1] + push[2] * push[2]).sqrt();
        assert!(len > 0.05, "expected meaningful pushback, got {push:?}");
    }
}
