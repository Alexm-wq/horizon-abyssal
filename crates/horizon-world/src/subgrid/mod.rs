//! 360-degree / 6-DOF movable voxel [`SubGrid`] storage, sparse `16^3` sections,
//! watertight [`DryMask`] management, local lighting, and docked-entity state.

pub mod collide;
pub mod dock;
pub mod dry_mask;
pub mod persist;
pub mod raycast;
pub mod store;
pub mod world_contact;

use crate::registry::{BlockRegistry, BlockStateId};
use horizon_core::fast_hash::{FxHashMap, FxHashSet};
use horizon_core::obb::Obb;
use horizon_core::paletted::{PalettedContainer, Strategy};
use horizon_core::subgrid::{
    DRY_MASK_EPSILON, DryMask, MAX_SUBGRID_EXTENTS, SubGridId, SubGridPose, quat_mul,
    quat_normalize,
};
use std::fmt;

/// Default block palette strategy (`16`-bit global palette matching vanilla 26.3).
pub const DEFAULT_SUBGRID_BLOCK_STRATEGY: Strategy = Strategy::blocks(16);

/// Error returned when a block edit would exceed a [`SubGrid`]'s configured `max_extents`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubGridBoundsError {
    pub local: [i32; 3],
    pub max_extents: [u32; 3],
}

impl fmt::Display for SubGridBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "local block {:?} would exceed subgrid max_extents {:?}",
            self.local, self.max_extents
        )
    }
}

impl std::error::Error for SubGridBoundsError {}

/// Compute section coordinate `[sx, sy, sz]` and within-section index `(ly << 8) | (lz << 4) | lx`.
#[inline]
pub const fn section_and_index(local: [i32; 3]) -> ([i32; 3], usize) {
    let sec = [local[0] >> 4, local[1] >> 4, local[2] >> 4];
    let idx = (((local[1] & 15) << 8) | ((local[2] & 15) << 4) | (local[0] & 15)) as usize;
    (sec, idx)
}

#[inline]
fn get_nibble(buf: &[u8; 2048], idx: usize) -> u8 {
    (buf[idx >> 1] >> ((idx & 1) << 2)) & 0x0F
}

#[inline]
fn set_nibble(buf: &mut [u8; 2048], idx: usize, val: u8) {
    let v = val & 0x0F;
    let shift = (idx & 1) << 2;
    let byte = &mut buf[idx >> 1];
    *byte = (*byte & !(0x0F << shift)) | (v << shift);
}

/// Sparse `16 x 16 x 16` section inside a [`SubGrid`].
#[derive(Clone, Debug)]
pub struct SubGridSection {
    /// Block states indexed by `(ly << 8) | (lz << 4) | lx`, matching Horizon `Chunk::Section`.
    pub blocks: PalettedContainer,
    /// Vanilla 4-bit nibble-packed block light (0..=15).
    pub block_light: [u8; 2048],
    /// Vanilla 4-bit nibble-packed sky light (0..=15).
    pub sky_light: [u8; 2048],
    /// Monotonically increasing generation counter incremented on block/light change.
    pub mesh_gen: u32,
    /// Number of non-air (`id != 0`) blocks currently stored in this section.
    pub non_air_count: u16,
}

impl SubGridSection {
    /// Create an all-air section with default full sky light (`15`) and zero block light.
    pub fn new(strategy: Strategy) -> Self {
        Self {
            blocks: PalettedContainer::new(strategy, 0),
            block_light: [0u8; 2048],
            sky_light: [0xFFu8; 2048],
            mesh_gen: 1,
            non_air_count: 0,
        }
    }

    /// Create a section from an existing [`PalettedContainer`], recounting non-air blocks.
    pub fn from_blocks(blocks: PalettedContainer) -> Self {
        let mut non_air = 0u16;
        if blocks.bits() == 0 {
            if blocks.get(0) != 0 {
                non_air = 4096;
            }
        } else {
            let mut tmp = [0u32; 4096];
            blocks.unpack(&mut tmp);
            for &id in &tmp {
                if id != 0 {
                    non_air = non_air.saturating_add(1);
                }
            }
        }
        Self {
            blocks,
            block_light: [0u8; 2048],
            sky_light: [0xFFu8; 2048],
            mesh_gen: 1,
            non_air_count: non_air,
        }
    }

    #[inline]
    pub fn get_block(&self, idx: usize) -> BlockStateId {
        BlockStateId(self.blocks.get(idx))
    }

    #[inline]
    pub fn set_block(&mut self, idx: usize, state: BlockStateId) -> BlockStateId {
        let old = self.blocks.set(idx, state.0);
        if old == 0 && state.0 != 0 {
            self.non_air_count = self.non_air_count.saturating_add(1);
        } else if old != 0 && state.0 == 0 {
            self.non_air_count = self.non_air_count.saturating_sub(1);
        }
        if old != state.0 {
            self.mesh_gen = self.mesh_gen.wrapping_add(1);
        }
        BlockStateId(old)
    }

    #[inline]
    pub fn block_light(&self, idx: usize) -> u8 {
        get_nibble(&self.block_light, idx)
    }

    #[inline]
    pub fn set_block_light(&mut self, idx: usize, val: u8) {
        set_nibble(&mut self.block_light, idx, val);
    }

    #[inline]
    pub fn sky_light(&self, idx: usize) -> u8 {
        get_nibble(&self.sky_light, idx)
    }

    #[inline]
    pub fn set_sky_light(&mut self, idx: usize, val: u8) {
        set_nibble(&mut self.sky_light, idx, val);
    }

    /// Pack `(sky << 4) | block` for all 4,096 cells to feed Horizon's `Light::from_slice`.
    pub fn pack_combined_light(&self) -> [u8; 4096] {
        let mut out = [0u8; 4096];
        for (i, slot) in out.iter_mut().enumerate() {
            let sky = get_nibble(&self.sky_light, i);
            let blk = get_nibble(&self.block_light, i);
            *slot = (sky << 4) | blk;
        }
        out
    }
}

/// Entity rigidly clamped to a [`SubGrid`] (e.g. a Mini-Sub inside a Leviathan Moonpool).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockedLocalPose {
    /// Local coordinates inside the SubGrid where the docked entity is clamped.
    pub local_pos: [f64; 3],
    /// Relative unit quaternion `[x, y, z, w]` (`R_entity = R_subgrid * local_rot`).
    pub local_rot: [f64; 4],
    /// When `true`, the entity's orientation tracks the SubGrid's full 3D quaternion.
    pub lock_rotation: bool,
}

impl DockedLocalPose {
    pub fn new(local_pos: [f64; 3], local_rot: [f64; 4], lock_rotation: bool) -> Self {
        Self {
            local_pos,
            local_rot: quat_normalize(local_rot),
            lock_rotation,
        }
    }
}

/// Authoritative movable 3D voxel Sub-Grid volume.
#[derive(Clone, Debug)]
pub struct SubGrid {
    pub id: SubGridId,
    pub dimension: String,
    pub pose: SubGridPose,
    pub max_extents: [u32; 3],
    pub watertight: bool,
    pub collide_world: bool,
    pub block_strategy: Strategy,
    /// Sparse `16^3` sections keyed by section coordinates `[sx, sy, sz]`.
    pub sections: FxHashMap<[i32; 3], SubGridSection>,
    /// Inclusive tight local block bounds when `has_blocks == true`.
    pub local_min: [i32; 3],
    pub local_max: [i32; 3],
    pub has_blocks: bool,
    /// Compact 3D watertight ocean-suppression mask (`dry = 1` suppresses world water).
    pub dry_mask: DryMask,
    /// Mod-controlled per-cell dry overrides (e.g. open outer airlock hatch = `false`).
    pub dry_overrides: FxHashMap<[i32; 3], bool>,
    /// Sections needing GPU re-mesh after block, light, or airlock-seam edits.
    pub dirty_sections: FxHashSet<[i32; 3]>,
    pub dry_dirty: bool,
    pub light_dirty: bool,
    /// Local-space exterior hull surface block centers (`r = 0.5` spheres) for hull-vs-Overworld collision.
    pub hull_samples: Vec<[f64; 3]>,
    /// Local-space inset outer edge/corner point samples covering 45-degree yaw/pitch hull corners.
    pub hull_corner_samples: Vec<[f64; 3]>,
    /// Whether this watertight SubGrid is currently submerged in Overworld water (gates exterior fluid seam culling).
    pub submerged: bool,
    /// Rigidly docked entities (e.g. Mini-Sub clamped in Moonpool).
    pub docked: FxHashMap<u64, DockedLocalPose>,
    /// Ambient Overworld sky light scale `[0.0, 1.0]` sampled at the SubGrid's world position.
    pub ambient_sky_scale: f32,
    /// Monotonically incremented whenever blocks or dry overrides change.
    pub version: u64,
}

impl SubGrid {
    /// Construct a new empty [`SubGrid`] clamped to [`MAX_SUBGRID_EXTENTS`].
    pub fn new(
        id: SubGridId,
        dimension: impl Into<String>,
        pose: SubGridPose,
        max_extents: [u32; 3],
        watertight: bool,
        collide_world: bool,
    ) -> Self {
        Self::with_strategy(
            id,
            dimension,
            pose,
            max_extents,
            watertight,
            collide_world,
            DEFAULT_SUBGRID_BLOCK_STRATEGY,
        )
    }

    pub fn with_strategy(
        id: SubGridId,
        dimension: impl Into<String>,
        pose: SubGridPose,
        max_extents: [u32; 3],
        watertight: bool,
        collide_world: bool,
        block_strategy: Strategy,
    ) -> Self {
        let clamped_extents = [
            max_extents[0].clamp(1, MAX_SUBGRID_EXTENTS[0]),
            max_extents[1].clamp(1, MAX_SUBGRID_EXTENTS[1]),
            max_extents[2].clamp(1, MAX_SUBGRID_EXTENTS[2]),
        ];
        Self {
            id,
            dimension: dimension.into(),
            pose,
            max_extents: clamped_extents,
            watertight,
            collide_world,
            block_strategy,
            sections: FxHashMap::default(),
            local_min: [0; 3],
            local_max: [-1; 3],
            has_blocks: false,
            dry_mask: DryMask::empty(),
            dry_overrides: FxHashMap::default(),
            dirty_sections: FxHashSet::default(),
            dry_dirty: false,
            light_dirty: false,
            hull_samples: Vec::new(),
            hull_corner_samples: Vec::new(),
            submerged: watertight,
            docked: FxHashMap::default(),
            ambient_sky_scale: 1.0,
            version: 1,
        }
    }

    /// Read block state at SubGrid-local coordinates `local` (returns air `BlockStateId(0)` outside sections).
    #[inline]
    pub fn get_block(&self, local: [i32; 3]) -> BlockStateId {
        let (sec, idx) = section_and_index(local);
        self.sections
            .get(&sec)
            .map_or(BlockStateId(0), |s| s.get_block(idx))
    }

    /// Write block state at SubGrid-local coordinates `local`.
    ///
    /// Enforces `max_extents`, updates tight bounds, marks the edited section (and any
    /// 6-adjacent neighbor sections when editing on a `0` or `15` section boundary) dirty,
    /// and flags `dry_dirty` + `light_dirty`.
    pub fn set_block(
        &mut self,
        local: [i32; 3],
        state: BlockStateId,
    ) -> Result<BlockStateId, SubGridBoundsError> {
        if state.0 != 0 {
            let (new_min, new_max) = if self.has_blocks {
                (
                    [
                        self.local_min[0].min(local[0]),
                        self.local_min[1].min(local[1]),
                        self.local_min[2].min(local[2]),
                    ],
                    [
                        self.local_max[0].max(local[0]),
                        self.local_max[1].max(local[1]),
                        self.local_max[2].max(local[2]),
                    ],
                )
            } else {
                (local, local)
            };
            for axis in 0..3 {
                let span = (i64::from(new_max[axis]) - i64::from(new_min[axis]) + 1) as u64;
                if span > u64::from(self.max_extents[axis]) {
                    return Err(SubGridBoundsError {
                        local,
                        max_extents: self.max_extents,
                    });
                }
            }
            self.local_min = new_min;
            self.local_max = new_max;
            self.has_blocks = true;
        } else if !self.has_blocks {
            return Ok(BlockStateId(0));
        }

        let (sec, idx) = section_and_index(local);
        let old = if state.0 == 0 {
            let Some(section) = self.sections.get_mut(&sec) else {
                return Ok(BlockStateId(0));
            };
            let prev = section.set_block(idx, state);
            if section.non_air_count == 0 {
                self.sections.remove(&sec);
            }
            prev
        } else {
            let strategy = self.block_strategy;
            let section = self
                .sections
                .entry(sec)
                .or_insert_with(|| SubGridSection::new(strategy));
            section.set_block(idx, state)
        };

        if old == state {
            return Ok(old);
        }

        if state.0 == 0
            && (local[0] == self.local_min[0]
                || local[0] == self.local_max[0]
                || local[1] == self.local_min[1]
                || local[1] == self.local_max[1]
                || local[2] == self.local_min[2]
                || local[2] == self.local_max[2])
        {
            self.recompute_bounds();
        }

        self.mark_dirty_with_neighbors(local, sec);
        self.dry_dirty = true;
        self.light_dirty = true;
        self.version = self.version.wrapping_add(1);
        Ok(old)
    }

    fn mark_dirty_with_neighbors(&mut self, local: [i32; 3], sec: [i32; 3]) {
        self.dirty_sections.insert(sec);
        let lx = local[0] & 15;
        let ly = local[1] & 15;
        let lz = local[2] & 15;
        if lx == 0 {
            self.dirty_sections.insert([sec[0] - 1, sec[1], sec[2]]);
        } else if lx == 15 {
            self.dirty_sections.insert([sec[0] + 1, sec[1], sec[2]]);
        }
        if ly == 0 {
            self.dirty_sections.insert([sec[0], sec[1] - 1, sec[2]]);
        } else if ly == 15 {
            self.dirty_sections.insert([sec[0], sec[1] + 1, sec[2]]);
        }
        if lz == 0 {
            self.dirty_sections.insert([sec[0], sec[1], sec[2] - 1]);
        } else if lz == 15 {
            self.dirty_sections.insert([sec[0], sec[1], sec[2] + 1]);
        }
    }

    /// Recompute tight `[local_min ..= local_max]` across all non-air blocks.
    pub fn recompute_bounds(&mut self) {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let mut any = false;
        let mut tmp = [0u32; 4096];
        for (&sec, section) in &self.sections {
            if section.non_air_count == 0 {
                continue;
            }
            section.blocks.unpack(&mut tmp);
            let bx = sec[0] << 4;
            let by = sec[1] << 4;
            let bz = sec[2] << 4;
            for (i, &id) in tmp.iter().enumerate() {
                if id != 0 {
                    let lx = bx + (i & 15) as i32;
                    let lz = bz + ((i >> 4) & 15) as i32;
                    let ly = by + ((i >> 8) & 15) as i32;
                    min[0] = min[0].min(lx);
                    min[1] = min[1].min(ly);
                    min[2] = min[2].min(lz);
                    max[0] = max[0].max(lx);
                    max[1] = max[1].max(ly);
                    max[2] = max[2].max(lz);
                    any = true;
                }
            }
        }
        self.has_blocks = any;
        if any {
            self.local_min = min;
            self.local_max = max;
        } else {
            self.local_min = [0; 3];
            self.local_max = [-1; 3];
        }
    }

    /// Set or clear an explicit dry-mask override for local cell `local`.
    ///
    /// Used by airlocks (`Druckschleuse` `FloodedOuterOpen`) to clear `dry = 0` on
    /// open outer hatch doorway cells while keeping the main cabin `dry = 1`.
    pub fn set_dry_cell_override(&mut self, local: [i32; 3], dry: Option<bool>) {
        let changed = match dry {
            Some(v) => self.dry_overrides.insert(local, v) != Some(v),
            None => self.dry_overrides.remove(&local).is_some(),
        };
        if changed {
            self.dry_dirty = true;
            let (sec, _) = section_and_index(local);
            self.mark_dirty_with_neighbors(local, sec);
            self.version = self.version.wrapping_add(1);
        }
    }

    /// Rebuild `dry_mask` (when `watertight`) and `hull_samples` using the supplied hull-seal
    /// and solid predicates.
    pub fn rebuild_dry_and_hull(
        &mut self,
        is_seal: impl Fn(BlockStateId) -> bool,
        is_solid: impl Fn(BlockStateId) -> bool,
    ) {
        if !self.has_blocks {
            self.dry_mask = DryMask::empty();
            self.hull_samples.clear();
            self.hull_corner_samples.clear();
            self.dry_dirty = false;
            return;
        }
        let dx = (self.local_max[0] - self.local_min[0] + 1) as usize;
        let dy = (self.local_max[1] - self.local_min[1] + 1) as usize;
        let dz = (self.local_max[2] - self.local_min[2] + 1) as usize;
        let mut grid = vec![BlockStateId(0); dx * dy * dz];
        let mut unpacked = [0u32; 4096];
        for (&sec, section) in &self.sections {
            if section.non_air_count == 0 {
                continue;
            }
            let bx = sec[0] << 4;
            let by = sec[1] << 4;
            let bz = sec[2] << 4;
            let x0 = self.local_min[0].max(bx);
            let x1 = self.local_max[0].min(bx + 15);
            let y0 = self.local_min[1].max(by);
            let y1 = self.local_max[1].min(by + 15);
            let z0 = self.local_min[2].max(bz);
            let z1 = self.local_max[2].min(bz + 15);
            if x0 > x1 || y0 > y1 || z0 > z1 {
                continue;
            }
            section.blocks.unpack(&mut unpacked);
            for lz in z0..=z1 {
                let sz = ((lz - bz) << 4) as usize;
                let gz = (lz - self.local_min[2]) as usize * dy;
                for ly in y0..=y1 {
                    let sy = ((ly - by) << 8) as usize;
                    let row = (gz + (ly - self.local_min[1]) as usize) * dx;
                    for lx in x0..=x1 {
                        let id = unpacked[sy | sz | (lx - bx) as usize];
                        if id != 0 {
                            grid[row + (lx - self.local_min[0]) as usize] = BlockStateId(id);
                        }
                    }
                }
            }
        }
        let lmin = self.local_min;
        let get = |p: [i32; 3]| {
            let x = (p[0] - lmin[0]) as usize;
            let y = (p[1] - lmin[1]) as usize;
            let z = (p[2] - lmin[2]) as usize;
            grid[(z * dy + y) * dx + x]
        };
        let mask = if self.watertight {
            dry_mask::compute_dry_mask(
                get,
                self.local_min,
                self.local_max,
                &self.dry_overrides,
                is_seal,
            )
        } else {
            DryMask::empty()
        };
        let (samples, corners) = dry_mask::compute_exterior_hull_samples(
            get,
            self.local_min,
            self.local_max,
            self.watertight.then_some(&mask),
            is_solid,
        );
        self.dry_mask = mask;
        self.hull_samples = samples;
        self.hull_corner_samples = corners;
        self.dry_dirty = false;
    }

    /// Convenience rebuild using [`dry_mask::registry_hull_seal`] for both seal and hull sampling.
    pub fn rebuild_dry_and_hull_with_registry(&mut self, registry: &BlockRegistry) {
        self.rebuild_dry_and_hull(
            |s| dry_mask::registry_hull_seal(registry, s),
            |s| dry_mask::registry_hull_seal(registry, s),
        );
    }

    /// Recompute local block and sky lighting across all sections and bump section `mesh_gen`.
    pub fn rebuild_local_light(
        &mut self,
        emission: impl Fn(BlockStateId) -> u8,
        opacity: impl Fn(BlockStateId) -> u8,
    ) {
        if !self.has_blocks {
            self.light_dirty = false;
            return;
        }
        // Pad lighting domain by 1 block around tight bounds so light reaches exterior faces.
        let lmin = [
            self.local_min[0] - 1,
            self.local_min[1] - 1,
            self.local_min[2] - 1,
        ];
        let lmax = [
            self.local_max[0] + 1,
            self.local_max[1] + 1,
            self.local_max[2] + 1,
        ];
        let (blk, sky) =
            dry_mask::compute_local_light_grid(|p| self.get_block(p), lmin, lmax, emission, opacity);
        let dx = (lmax[0] - lmin[0] + 1) as usize;
        let dy = (lmax[1] - lmin[1] + 1) as usize;

        for (&sec, section) in &mut self.sections {
            section.block_light.fill(0);
            section.sky_light.fill(0xFF);
            let bx = sec[0] << 4;
            let by = sec[1] << 4;
            let bz = sec[2] << 4;
            for ly in 0..16 {
                let wy = by + ly;
                if wy < lmin[1] || wy > lmax[1] {
                    continue;
                }
                let gy = (wy - lmin[1]) as usize;
                for lz in 0..16 {
                    let wz = bz + lz;
                    if wz < lmin[2] || wz > lmax[2] {
                        continue;
                    }
                    let gz = (wz - lmin[2]) as usize;
                    for lx in 0..16 {
                        let wx = bx + lx;
                        if wx < lmin[0] || wx > lmax[0] {
                            continue;
                        }
                        let gx = (wx - lmin[0]) as usize;
                        let gi = (gz * dy + gy) * dx + gx;
                        let si = ((ly << 8) | (lz << 4) | lx) as usize;
                        section.set_block_light(si, blk[gi]);
                        section.set_sky_light(si, sky[gi]);
                    }
                }
            }
            section.mesh_gen = section.mesh_gen.wrapping_add(1);
            self.dirty_sections.insert(sec);
        }
        self.light_dirty = false;
    }

    /// World-space [`Obb`] enclosing this SubGrid's blocks at interpolation factor `alpha`.
    pub fn obb(&self, alpha: f64) -> Option<Obb> {
        if !self.has_blocks {
            return None;
        }
        let (p, q) = self.pose.interpolated(alpha);
        Some(Obb::from_pose_block_bounds(
            p,
            q,
            self.pose.pivot,
            self.local_min,
            self.local_max,
        ))
    }

    /// Whether world point `world_pos` lies inside this SubGrid's watertight [`DryMask`]
    /// (with `DRY_MASK_EPSILON = 1/1024` outward dilation matching the GPU shader).
    pub fn dry_contains_world(&self, world_pos: [f64; 3], alpha: f64) -> bool {
        if !self.watertight || self.dry_mask.is_empty() {
            return false;
        }
        if let Some(obb) = self.obb(alpha) {
            if !obb.inflated(0.05).contains_point(world_pos) {
                return false;
            }
        }
        let local = self.pose.world_to_local_interpolated(alpha, world_pos);
        self.dry_mask
            .contains_point_dilated(local, DRY_MASK_EPSILON)
    }

    /// Sample the local block at `world_pos` if it falls inside this SubGrid's tight bounds.
    pub fn local_block_at_world(
        &self,
        world_pos: [f64; 3],
        alpha: f64,
    ) -> Option<([i32; 3], BlockStateId)> {
        if !self.has_blocks {
            return None;
        }
        let local = self.pose.world_to_local_interpolated(alpha, world_pos);
        let cell = [
            local[0].floor() as i32,
            local[1].floor() as i32,
            local[2].floor() as i32,
        ];
        if cell[0] < self.local_min[0]
            || cell[0] > self.local_max[0]
            || cell[1] < self.local_min[1]
            || cell[1] > self.local_max[1]
            || cell[2] < self.local_min[2]
            || cell[2] > self.local_max[2]
        {
            return None;
        }
        Some((cell, self.get_block(cell)))
    }

    /// Rigidly clamp an entity (`entity_id`) to local pose `(local_pos, local_rot)`.
    pub fn dock_entity(
        &mut self,
        entity_id: u64,
        local_pos: [f64; 3],
        local_rot: [f64; 4],
        lock_rotation: bool,
    ) {
        self.docked.insert(
            entity_id,
            DockedLocalPose::new(local_pos, local_rot, lock_rotation),
        );
    }

    /// Release a docked entity and return its last local pose (if it was docked here).
    pub fn undock_entity(&mut self, entity_id: u64) -> Option<DockedLocalPose> {
        self.docked.remove(&entity_id)
    }

    /// Compute the authoritative or interpolated world `(pos, rot)` for a docked entity.
    pub fn docked_world_pose(&self, entity_id: u64, alpha: f64) -> Option<([f64; 3], [f64; 4])> {
        let docked = self.docked.get(&entity_id)?;
        let (p, q) = self.pose.interpolated(alpha);
        let world_pos = self.pose.local_to_world_interpolated(alpha, docked.local_pos);
        let world_rot = if docked.lock_rotation {
            quat_normalize(quat_mul(q, docked.local_rot))
        } else {
            docked.local_rot
        };
        let _ = p;
        Some((world_pos, world_rot))
    }

    /// Release velocity `vel + ang_vel x (world_pos - pose.pos)` for an entity detaching at `local_pos`.
    pub fn release_velocity_at_local(&self, local_pos: [f64; 3]) -> [f64; 3] {
        let world_pos = self.pose.local_to_world(local_pos);
        self.pose.point_velocity(world_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::quat_from_yaw_pitch_roll_deg;
    use std::time::Instant;

    const AIR: BlockStateId = BlockStateId(0);
    const HULL: BlockStateId = BlockStateId(1);
    const GLASS: BlockStateId = BlockStateId(2);
    const WATER: BlockStateId = BlockStateId(3);

    fn is_seal(id: BlockStateId) -> bool {
        id == HULL || id == GLASS
    }

    /// Build a closed 25x9x9 Leviathan hull spanning `x in -12..=12, y in 0..=8, z in -4..=4`
    /// with a forward acrylic glass bridge and an internal airlock bulkhead at `x = 9`.
    fn build_leviathan_hull() -> SubGrid {
        let pose = SubGridPose::at(
            [100.0, -500.0, 200.0],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0),
            [0.5, 4.0, 0.5],
        );
        let mut sg = SubGrid::new(
            SubGridId(1),
            "minecraft:overworld",
            pose,
            [32, 16, 16],
            true,
            true,
        );
        for x in -12..=12 {
            for y in 0..=8 {
                for z in -4..=4 {
                    let shell = x == -12 || x == 12 || y == 0 || y == 8 || z == -4 || z == 4;
                    if shell {
                        let st = if x == -12 && (2..=6).contains(&y) && (-2..=2).contains(&z) {
                            GLASS
                        } else {
                            HULL
                        };
                        sg.set_block([x, y, z], st).unwrap();
                    }
                }
            }
        }
        // Internal airlock bulkhead at x = 9 sealing chamber (x = 10..=11) from main cabin (x = -11..=8).
        for y in 1..=7 {
            for z in -3..=3 {
                sg.set_block([9, y, z], HULL).unwrap();
            }
        }
        sg
    }

    #[test]
    fn leviathan_watertight_dry_mask_speed_and_airlock_override() {
        let mut sg = build_leviathan_hull();
        let t0 = Instant::now();
        sg.rebuild_dry_and_hull(is_seal, is_seal);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let budget_ms = if cfg!(debug_assertions) { 20.0 } else { 0.5 };
        assert!(
            elapsed_ms < budget_ms,
            "DryMask flood-fill unexpectedly slow: {elapsed_ms:.3} ms (budget {budget_ms} ms)"
        );
        // 25 * 9 * 9 = 2025 cells -> 64 u32 words = 256 bytes!
        assert_eq!(sg.dry_mask.words.len() * 4, 256);
        // Every shell and interior cell is dry = 1.
        assert!(sg.dry_mask.get([0, 4, 0])); // main cabin center
        assert!(sg.dry_mask.get([-12, 4, 0])); // acrylic glass viewport
        assert!(sg.dry_mask.get([10, 4, 0])); // airlock chamber
        assert!(sg.dry_mask.get([12, 4, 0])); // outer hatch
        // World-space check inside rotated Leviathan cabin is dry, outside is wet.
        let cabin_world = sg.pose.local_to_world([0.5, 4.5, 0.5]);
        let outside_world = sg.pose.local_to_world([0.5, 11.5, 0.5]);
        assert!(sg.dry_contains_world(cabin_world, 1.0));
        assert!(!sg.dry_contains_world(outside_world, 1.0));

        // Open outer hatch at [12, 2..=3, 0] via AirlockState::FloodedOuterOpen:
        // fill chamber with SubGrid-local water and clear dry override on outer doorway.
        sg.set_block([10, 2, 0], WATER).unwrap();
        sg.set_block([11, 2, 0], WATER).unwrap();
        sg.set_dry_cell_override([12, 2, 0], Some(false));
        sg.set_dry_cell_override([12, 3, 0], Some(false));
        sg.rebuild_dry_and_hull(is_seal, is_seal);
        assert!(!sg.dry_mask.get([12, 2, 0])); // open outer hatch lets ocean join
        assert!(!sg.dry_mask.get([12, 3, 0]));
        assert!(sg.dry_mask.get([10, 2, 0])); // flooded chamber retains local water
        assert!(sg.dry_mask.get([0, 4, 0])); // main cabin stays 100% dry!

        // Even if outer hatch blocks are physically removed (set to AIR), BFS stops at
        // the closed inner bulkhead x = 9 so main cabin NEVER floods!
        sg.set_dry_cell_override([12, 2, 0], None);
        sg.set_dry_cell_override([12, 3, 0], None);
        sg.set_block([12, 2, 0], AIR).unwrap();
        sg.set_block([12, 3, 0], AIR).unwrap();
        sg.rebuild_dry_and_hull(is_seal, is_seal);
        assert!(!sg.dry_mask.get([12, 2, 0]));
        assert!(!sg.dry_mask.get([10, 2, 0])); // chamber connected to ocean
        assert!(sg.dry_mask.get([9, 2, 0])); // inner bulkhead seals
        assert!(sg.dry_mask.get([0, 4, 0])); // main cabin stays 100% dry!
        assert!(sg.dry_mask.get([8, 2, 0])); // immediately behind inner bulkhead stays dry!
    }

    #[test]
    fn subgrid_local_lighting_propagates_interior_lamp_and_exterior_sky() {
        let mut sg = build_leviathan_hull();
        const LAMP: BlockStateId = BlockStateId(10);
        sg.set_block([0, 7, 0], LAMP).unwrap();
        sg.rebuild_local_light(
            |s| if s == LAMP { 15 } else { 0 },
            |s| if s == HULL { 15 } else { 0 },
        );
        let (sec, idx) = section_and_index([0, 5, 0]);
        let blk = sg.sections[&sec].block_light(idx);
        assert_eq!(blk, 13, "lamp at y=7 should give block light 13 at y=5");
    }

    #[test]
    fn subgrid_rejects_edit_beyond_max_extents() {
        let mut sg = SubGrid::new(
            SubGridId(9),
            "minecraft:overworld",
            SubGridPose::default(),
            [4, 4, 4],
            true,
            true,
        );
        sg.set_block([0, 0, 0], HULL).unwrap();
        sg.set_block([3, 3, 3], HULL).unwrap();
        let err = sg.set_block([4, 0, 0], HULL).unwrap_err();
        assert_eq!(err.local, [4, 0, 0]);
    }
}
