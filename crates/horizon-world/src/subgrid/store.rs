//! Dimension-indexed storage for active [`SubGrid`] instances.

use super::SubGrid;
use crate::registry::BlockStateId;
use horizon_core::fast_hash::FxHashMap;
use horizon_core::subgrid::{SubGridId, SubGridPose};

/// Registry of all live [`SubGrid`]s across open dimensions.
#[derive(Clone, Debug, Default)]
pub struct SubGridStore {
    grids: FxHashMap<SubGridId, SubGrid>,
    by_dimension: FxHashMap<String, Vec<SubGridId>>,
    next_id: u64,
}

impl SubGridStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate a fresh monotonically increasing [`SubGridId`] (starting at 1).
    pub fn allocate_id(&mut self) -> SubGridId {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        SubGridId(self.next_id)
    }

    /// Create and insert a new empty [`SubGrid`], returning its assigned [`SubGridId`].
    pub fn create(
        &mut self,
        dimension: impl Into<String>,
        pose: SubGridPose,
        max_extents: [u32; 3],
        watertight: bool,
        collide_world: bool,
    ) -> SubGridId {
        let id = self.allocate_id();
        let grid = SubGrid::new(id, dimension, pose, max_extents, watertight, collide_world);
        self.insert(grid);
        id
    }

    /// Insert or replace a [`SubGrid`] with an explicit ID (used by persistence load and LAN sync).
    pub fn insert(&mut self, grid: SubGrid) -> Option<SubGrid> {
        let id = grid.id;
        let dim = grid.dimension.clone();
        if id.0 > self.next_id {
            self.next_id = id.0;
        }
        let prev = self.grids.insert(id, grid);
        if let Some(ref old) = prev
            && old.dimension != dim
            && let Some(list) = self.by_dimension.get_mut(&old.dimension)
        {
            list.retain(|&g| g != id);
        }
        let list = self.by_dimension.entry(dim).or_default();
        if !list.contains(&id) {
            list.push(id);
        }
        prev
    }

    /// Remove and return a [`SubGrid`] by ID.
    pub fn remove(&mut self, id: SubGridId) -> Option<SubGrid> {
        let removed = self.grids.remove(&id)?;
        if let Some(list) = self.by_dimension.get_mut(&removed.dimension) {
            list.retain(|&g| g != id);
            if list.is_empty() {
                self.by_dimension.remove(&removed.dimension);
            }
        }
        Some(removed)
    }

    /// Remove all SubGrids belonging to `dimension`.
    pub fn retire_dimension(&mut self, dimension: &str) {
        if let Some(ids) = self.by_dimension.remove(dimension) {
            for id in ids {
                self.grids.remove(&id);
            }
        }
    }

    /// Clear all SubGrids (preserves `next_id` so old handles are never reused).
    pub fn clear(&mut self) {
        self.grids.clear();
        self.by_dimension.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.grids.len()
    }

    #[inline]
    pub fn get(&self, id: SubGridId) -> Option<&SubGrid> {
        self.grids.get(&id)
    }

    #[inline]
    pub fn get_mut(&mut self, id: SubGridId) -> Option<&mut SubGrid> {
        self.grids.get_mut(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &SubGrid> {
        self.grids.values()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut SubGrid> {
        self.grids.values_mut()
    }

    /// Iterate all [`SubGrid`]s active in `dimension`.
    pub fn in_dimension<'a>(&'a self, dimension: &str) -> impl Iterator<Item = &'a SubGrid> {
        self.by_dimension
            .get(dimension)
            .into_iter()
            .flat_map(|ids| ids.iter().filter_map(|id| self.grids.get(id)))
    }

    /// Whether any watertight [`SubGrid`] in `dimension` marks `world_pos` dry at interpolation `alpha`.
    pub fn dry_contains_world(&self, dimension: &str, world_pos: [f64; 3], alpha: f64) -> bool {
        self.in_dimension(dimension)
            .any(|sg| sg.dry_contains_world(world_pos, alpha))
    }

    /// Sample the first non-air SubGrid-local block covering `world_pos` in `dimension`.
    pub fn local_block_at_world(
        &self,
        dimension: &str,
        world_pos: [f64; 3],
        alpha: f64,
    ) -> Option<(SubGridId, [i32; 3], BlockStateId)> {
        for sg in self.in_dimension(dimension) {
            if let Some((cell, state)) = sg.local_block_at_world(world_pos, alpha)
                && state.0 != 0
            {
                return Some((sg.id, cell, state));
            }
        }
        None
    }
}
