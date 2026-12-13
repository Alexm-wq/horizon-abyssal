//! Dual-space Amanatides-Woo DDA block raycast against rotated [`SubGrid`] volumes
//! and [`DryAwareRayWorld`] for suppressing Overworld ocean hits inside watertight hulls.

use super::{SubGrid, store::SubGridStore};
use crate::fluid::{FluidKind, FluidState};
use crate::registry::BlockStateId;
use crate::world_ray::{RayBlockMode, RayFluidMode, RayWorld, clip_world};
use horizon_core::geometry::{BlockHit, Direction, Vec3, VoxelShape};
use horizon_core::position::BlockPos;
use horizon_core::subgrid::{SubGridId, quat_rotate};
use std::convert::Infallible;

/// Shape & fluid provider for raycasting against a [`SubGrid`]'s local blocks.
pub trait SubGridRayShapeProvider {
    fn fluid_state(&self, state: BlockStateId) -> FluidState;
    fn block_shape(&self, state: BlockStateId, pos: BlockPos, mode: RayBlockMode) -> VoxelShape;
    fn interaction_shape(&self, state: BlockStateId, pos: BlockPos) -> VoxelShape;
    fn fluid_shape(&self, fluid: FluidState, pos: BlockPos) -> VoxelShape;
}

/// Simple unit-cube ray shape provider for tests and headless servers without client tables.
pub struct SolidCubeRayShapes<FS, FW> {
    pub is_solid: FS,
    pub is_water: FW,
}

impl<FS, FW> SubGridRayShapeProvider for SolidCubeRayShapes<FS, FW>
where
    FS: Fn(BlockStateId) -> bool,
    FW: Fn(BlockStateId) -> bool,
{
    fn fluid_state(&self, state: BlockStateId) -> FluidState {
        if (self.is_water)(state) {
            FluidState::WATER
        } else {
            FluidState::EMPTY
        }
    }

    fn block_shape(&self, state: BlockStateId, _pos: BlockPos, _mode: RayBlockMode) -> VoxelShape {
        if state.0 == 0 || !(self.is_solid)(state) {
            VoxelShape::empty()
        } else {
            VoxelShape::block()
        }
    }

    fn interaction_shape(&self, _state: BlockStateId, _pos: BlockPos) -> VoxelShape {
        VoxelShape::empty()
    }

    fn fluid_shape(&self, fluid: FluidState, _pos: BlockPos) -> VoxelShape {
        if fluid.kind() == FluidKind::Empty {
            VoxelShape::empty()
        } else {
            VoxelShape::block()
        }
    }
}

/// A hit against a block inside a movable [`SubGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubGridRayHit {
    pub id: SubGridId,
    pub local_pos: [i32; 3],
    /// Hit face in SubGrid-local cardinal coordinates.
    pub face: Direction,
    /// Unit hit face normal rotated into world space (`R_alpha * face.normal()`).
    pub world_normal: [f64; 3],
    /// Exact hit point in world space (`P_alpha + R_alpha * (local_hit - pivot)`).
    pub world_hit: [f64; 3],
    /// Exact hit point in SubGrid-local coordinates.
    pub local_hit: [f64; 3],
    /// Normalized fraction `[0.0 ..= 1.0]` along `(world_start .. world_end)`.
    /// Directly comparable with Overworld `t` because rigid transforms preserve lengths.
    pub t: f64,
    pub inside: bool,
}

/// Merged crosshair hit result comparing Overworld blocks against all movable [`SubGrid`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HitTarget {
    World { hit: BlockHit, t: f64 },
    SubGrid(SubGridRayHit),
}

impl HitTarget {
    #[inline]
    pub fn t(&self) -> f64 {
        match *self {
            Self::World { t, .. } => t,
            Self::SubGrid(h) => h.t,
        }
    }
}

/// [`RayWorld`] adapter exposing a [`SubGrid`]'s sparse `16^3` sections in local coordinates
/// directly to Horizon's exact [`clip_world`] DDA!
pub struct SubGridRayWorld<'a, P> {
    pub grid: &'a SubGrid,
    pub shapes: &'a P,
}

impl<P: SubGridRayShapeProvider> RayWorld for SubGridRayWorld<'_, P> {
    type Error = Infallible;
    type Block = BlockStateId;
    type Fluid = FluidState;

    fn block_state(&mut self, p: BlockPos) -> Result<Self::Block, Self::Error> {
        Ok(self.grid.get_block([p.x, p.y, p.z]))
    }

    fn fluid_state(&mut self, p: BlockPos) -> Result<Self::Fluid, Self::Error> {
        let state = self.grid.get_block([p.x, p.y, p.z]);
        Ok(self.shapes.fluid_state(state))
    }

    fn block_shape(
        &mut self,
        state: Self::Block,
        p: BlockPos,
        mode: RayBlockMode,
    ) -> Result<VoxelShape, Self::Error> {
        Ok(self.shapes.block_shape(state, p, mode))
    }

    fn interaction_shape(
        &mut self,
        state: Self::Block,
        p: BlockPos,
    ) -> Result<VoxelShape, Self::Error> {
        Ok(self.shapes.interaction_shape(state, p))
    }

    fn fluid_is_source(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(state.is_source())
    }

    fn fluid_is_empty(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(state.kind() == FluidKind::Empty)
    }

    fn fluid_is_water(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(matches!(
            state.kind(),
            FluidKind::Water | FluidKind::FlowingWater
        ))
    }

    fn fluid_shape(&mut self, state: Self::Fluid, p: BlockPos) -> Result<VoxelShape, Self::Error> {
        Ok(self.shapes.fluid_shape(state, p))
    }
}

/// Wrapper around an Overworld [`RayWorld`] that suppresses Overworld fluid hits inside any
/// watertight [`SubGrid`]'s [`DryMask`] (Blueprint §4.1 Layer 4 raycast occlusion).
pub struct DryAwareRayWorld<'a, W> {
    pub inner: W,
    pub store: &'a SubGridStore,
    pub dimension: &'a str,
    pub alpha: f64,
}

impl<W> RayWorld for DryAwareRayWorld<'_, W>
where
    W: RayWorld<Fluid = FluidState>,
{
    type Error = W::Error;
    type Block = W::Block;
    type Fluid = FluidState;

    fn block_state(&mut self, p: BlockPos) -> Result<Self::Block, Self::Error> {
        self.inner.block_state(p)
    }

    fn fluid_state(&mut self, p: BlockPos) -> Result<Self::Fluid, Self::Error> {
        let center = [
            f64::from(p.x) + 0.5,
            f64::from(p.y) + 0.5,
            f64::from(p.z) + 0.5,
        ];
        if self
            .store
            .dry_contains_world(self.dimension, center, self.alpha)
        {
            return Ok(FluidState::EMPTY);
        }
        self.inner.fluid_state(p)
    }

    fn block_shape(
        &mut self,
        state: Self::Block,
        p: BlockPos,
        mode: RayBlockMode,
    ) -> Result<VoxelShape, Self::Error> {
        self.inner.block_shape(state, p, mode)
    }

    fn interaction_shape(
        &mut self,
        state: Self::Block,
        p: BlockPos,
    ) -> Result<VoxelShape, Self::Error> {
        self.inner.interaction_shape(state, p)
    }

    fn fluid_is_source(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(state.is_source())
    }

    fn fluid_is_empty(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(state.kind() == FluidKind::Empty)
    }

    fn fluid_is_water(&mut self, state: Self::Fluid) -> Result<bool, Self::Error> {
        Ok(matches!(
            state.kind(),
            FluidKind::Water | FluidKind::FlowingWater
        ))
    }

    fn fluid_shape(&mut self, state: Self::Fluid, p: BlockPos) -> Result<VoxelShape, Self::Error> {
        self.inner.fluid_shape(state, p)
    }
}

/// Raycast segment `(world_start .. world_end)` against a single rotated [`SubGrid`] at
/// interpolation factor `alpha` (`1.0` on authoritative ticks, `camera_alpha` on client frames).
#[allow(clippy::too_many_arguments)]
pub fn clip_subgrid<P: SubGridRayShapeProvider>(
    grid: &SubGrid,
    shapes: &P,
    world_start: [f64; 3],
    world_end: [f64; 3],
    alpha: f64,
    block_mode: RayBlockMode,
    fluid_mode: RayFluidMode,
    max_visits: usize,
) -> Option<SubGridRayHit> {
    let obb = grid.obb(alpha)?;
    obb.inflated(0.1).intersects_segment(world_start, world_end)?;

    let ls = grid.pose.world_to_local_interpolated(alpha, world_start);
    let le = grid.pose.world_to_local_interpolated(alpha, world_end);
    let d_local = [le[0] - ls[0], le[1] - ls[1], le[2] - ls[2]];
    let seg_len_sq = d_local[0] * d_local[0] + d_local[1] * d_local[1] + d_local[2] * d_local[2];
    if seg_len_sq <= 1e-18 {
        return None;
    }

    let mut ray_world = SubGridRayWorld { grid, shapes };
    let res = clip_world(
        &mut ray_world,
        Vec3::new(ls[0], ls[1], ls[2]),
        Vec3::new(le[0], le[1], le[2]),
        block_mode,
        fluid_mode,
        max_visits,
    )
    .ok()?;
    if res.miss {
        return None;
    }

    let hit = res.hit;
    let local_hit = [hit.location.x, hit.location.y, hit.location.z];
    let dh = [local_hit[0] - ls[0], local_hit[1] - ls[1], local_hit[2] - ls[2]];
    let t = ((dh[0] * dh[0] + dh[1] * dh[1] + dh[2] * dh[2]) / seg_len_sq)
        .sqrt()
        .clamp(0.0, 1.0);
    let world_hit = grid.pose.local_to_world_interpolated(alpha, local_hit);
    let (_, q_alpha) = grid.pose.interpolated(alpha);
    let n = hit.direction.normal();
    let world_normal = quat_rotate(q_alpha, [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])]);

    Some(SubGridRayHit {
        id: grid.id,
        local_pos: [hit.block.x, hit.block.y, hit.block.z],
        face: hit.direction,
        world_normal,
        world_hit,
        local_hit,
        t,
        inside: hit.inside,
    })
}

/// Raycast segment `(world_start .. world_end)` against all active [`SubGrid`]s in `dimension`,
/// returning the nearest hit (smallest normalized `t`).
#[allow(clippy::too_many_arguments)]
pub fn clip_subgrids<P: SubGridRayShapeProvider>(
    store: &SubGridStore,
    dimension: &str,
    shapes: &P,
    world_start: [f64; 3],
    world_end: [f64; 3],
    alpha: f64,
    block_mode: RayBlockMode,
    fluid_mode: RayFluidMode,
    max_visits: usize,
) -> Option<SubGridRayHit> {
    let mut best: Option<SubGridRayHit> = None;
    for grid in store.in_dimension(dimension) {
        if let Some(hit) = clip_subgrid(
            grid,
            shapes,
            world_start,
            world_end,
            alpha,
            block_mode,
            fluid_mode,
            max_visits,
        ) && best.is_none_or(|b| hit.t < b.t)
        {
            best = Some(hit);
        }
    }
    best
}

/// Merge an Overworld ray hit and a SubGrid ray hit by exact normalized parameter `t`.
#[inline]
pub fn merge_world_and_subgrid_hit(
    world_hit: Option<(BlockHit, f64)>,
    subgrid_hit: Option<SubGridRayHit>,
) -> Option<HitTarget> {
    match (world_hit, subgrid_hit) {
        (Some((hit, tw)), Some(sg)) => {
            if sg.t < tw {
                Some(HitTarget::SubGrid(sg))
            } else {
                Some(HitTarget::World { hit, t: tw })
            }
        }
        (Some((hit, t)), None) => Some(HitTarget::World { hit, t }),
        (None, Some(sg)) => Some(HitTarget::SubGrid(sg)),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{SubGridPose, quat_from_yaw_pitch_roll_deg, quat_rotate};

    const HULL: BlockStateId = BlockStateId(1);
    const GLASS: BlockStateId = BlockStateId(2);
    const CONSOLE: BlockStateId = BlockStateId(3);
    const WATER: BlockStateId = BlockStateId(4);

    struct OceanWorldWithRock {
        rock_x: i32,
    }

    impl RayWorld for OceanWorldWithRock {
        type Error = Infallible;
        type Block = BlockStateId;
        type Fluid = FluidState;

        fn block_state(&mut self, p: BlockPos) -> Result<BlockStateId, Infallible> {
            if p.x >= self.rock_x {
                Ok(HULL)
            } else {
                Ok(WATER)
            }
        }

        fn fluid_state(&mut self, p: BlockPos) -> Result<FluidState, Infallible> {
            if p.x >= self.rock_x {
                Ok(FluidState::EMPTY)
            } else {
                Ok(FluidState::WATER)
            }
        }

        fn block_shape(
            &mut self,
            state: BlockStateId,
            _p: BlockPos,
            _mode: RayBlockMode,
        ) -> Result<VoxelShape, Infallible> {
            Ok(if state == HULL {
                VoxelShape::block()
            } else {
                VoxelShape::empty()
            })
        }

        fn interaction_shape(
            &mut self,
            _state: BlockStateId,
            _p: BlockPos,
        ) -> Result<VoxelShape, Infallible> {
            Ok(VoxelShape::empty())
        }

        fn fluid_is_source(&mut self, state: FluidState) -> Result<bool, Infallible> {
            Ok(state.is_source())
        }

        fn fluid_is_empty(&mut self, state: FluidState) -> Result<bool, Infallible> {
            Ok(state.kind() == FluidKind::Empty)
        }

        fn fluid_is_water(&mut self, state: FluidState) -> Result<bool, Infallible> {
            Ok(matches!(
                state.kind(),
                FluidKind::Water | FluidKind::FlowingWater
            ))
        }

        fn fluid_shape(
            &mut self,
            state: FluidState,
            _p: BlockPos,
        ) -> Result<VoxelShape, Infallible> {
            Ok(if state.kind() == FluidKind::Empty {
                VoxelShape::empty()
            } else {
                VoxelShape::block()
            })
        }
    }

    fn build_submerged_bridge(yaw_deg: f64, pitch_deg: f64) -> SubGridStore {
        let mut store = SubGridStore::new();
        let pose = SubGridPose::at(
            [100.0, -500.0, 200.0],
            quat_from_yaw_pitch_roll_deg(yaw_deg, pitch_deg, 0.0),
            [0.5, 2.0, 0.5],
        );
        let id = store.create("minecraft:overworld", pose, [16, 8, 16], true, true);
        let sg = store.get_mut(id).unwrap();
        for x in -4..=4 {
            for y in 0..=4 {
                for z in -3..=3 {
                    if x == -4 || x == 4 || y == 0 || y == 4 || z == -3 || z == 3 {
                        let st = if x == 4 && (1..=3).contains(&y) {
                            GLASS
                        } else {
                            HULL
                        };
                        sg.set_block([x, y, z], st).unwrap();
                    }
                }
            }
        }
        // Bridge console inside cabin at [2, 1, 0].
        sg.set_block([2, 1, 0], CONSOLE).unwrap();
        sg.rebuild_dry_and_hull(
            |s| s == HULL || s == GLASS,
            |s| s == HULL || s == GLASS || s == CONSOLE,
        );
        store
    }

    #[test]
    fn dual_space_raycast_hits_rotated_console_and_ignores_dry_overworld_water_at_all_angles() {
        let shapes = SolidCubeRayShapes {
            is_solid: |s| s == HULL || s == GLASS || s == CONSOLE,
            is_water: |s| s == WATER,
        };
        for &(yaw, pitch) in &[
            (0.0, 0.0),
            (37.4, 12.0),
            (95.0, -8.5),
            (180.0, 5.0),
        ] {
            let store = build_submerged_bridge(yaw, pitch);
            let sg = store.get(SubGridId(1)).unwrap();

            // Aim from bridge interior [0.5, 1.5, 0.5] directly at console [2, 1, 0]'s -X face.
            let eye_w = sg.pose.local_to_world([0.5, 1.5, 0.5]);
            let end_w = sg.pose.local_to_world([6.5, 1.5, 0.5]);
            let seg_len = ((end_w[0] - eye_w[0]).powi(2)
                + (end_w[1] - eye_w[1]).powi(2)
                + (end_w[2] - eye_w[2]).powi(2))
            .sqrt();

            // World ray (with Fluid::Any) runs inside DryAwareRayWorld so suppressed ocean water inside
            // the dry bridge does NOT occlude the bridge console!
            let mut dry_world = DryAwareRayWorld {
                inner: OceanWorldWithRock { rock_x: 1000 },
                store: &store,
                dimension: "minecraft:overworld",
                alpha: 1.0,
            };
            let world_res = clip_world(
                &mut dry_world,
                Vec3::new(eye_w[0], eye_w[1], eye_w[2]),
                Vec3::new(end_w[0], end_w[1], end_w[2]),
                RayBlockMode::Outline,
                RayFluidMode::Any,
                256,
            )
            .unwrap();
            let world_opt = (!world_res.miss).then(|| {
                let d = world_res
                    .hit
                    .location
                    .subtract(Vec3::new(eye_w[0], eye_w[1], eye_w[2]));
                let tw = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt() / seg_len;
                (world_res.hit, tw)
            });

            let sg_hit = clip_subgrids(
                &store,
                "minecraft:overworld",
                &shapes,
                eye_w,
                end_w,
                1.0,
                RayBlockMode::Outline,
                RayFluidMode::None,
                256,
            )
            .expect("must hit rotated console block");

            let merged = merge_world_and_subgrid_hit(world_opt, Some(sg_hit))
                .expect("merged hit must exist");
            let HitTarget::SubGrid(hit) = merged else {
                panic!("dry Overworld water occluded SubGrid console at yaw={yaw} pitch={pitch}");
            };
            assert_eq!(hit.local_pos, [2, 1, 0]);
            assert_eq!(hit.face, Direction::West); // -X face!
            // Expected t: distance from x=0.5 to x=2.0 is 1.5 out of 6.0 -> t = 0.25.
            assert!((hit.t - 0.25).abs() < 1e-6, "t={}, expected 0.25", hit.t);
            let expect_n = quat_rotate(sg.pose.rot, [-1.0, 0.0, 0.0]);
            for axis in 0..3 {
                assert!(
                    (hit.world_normal[axis] - expect_n[axis]).abs() < 1e-9,
                    "world_normal mismatch at yaw={yaw} pitch={pitch}"
                );
            }
        }
    }
}
