//! Dual-space SubGrid collision bridge for gameplay movement ticks:
//! resolves external entity collisions against every active [`SubGrid`] in a dimension
//! and coordinates with [`crate::rider_carry::RiderCarryState`].

use horizon_core::subgrid::{SubGridId, add3};
use horizon_world::subgrid::{
    collide::{SubGridShapeProvider, external_entity_pushback},
    store::SubGridStore,
};

/// Result of resolving an external (non-riding) entity AABB against all SubGrids in a dimension.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExternalSubGridContact {
    pub hit_subgrid: Option<SubGridId>,
    pub pushback: [f64; 3],
}

/// Resolve an external entity's world AABB `[min, max]` against all active SubGrids in `dimension`,
/// returning the accumulated world-space pushback vector (if any).
pub fn resolve_external_against_subgrids<P: SubGridShapeProvider>(
    store: &SubGridStore,
    dimension: &str,
    shapes: &P,
    mut min: [f64; 3],
    mut max: [f64; 3],
    skip_subgrid: Option<SubGridId>,
) -> ExternalSubGridContact {
    let mut out = ExternalSubGridContact::default();
    for grid in store.in_dimension(dimension) {
        if skip_subgrid == Some(grid.id) {
            continue;
        }
        if let Some(push) = external_entity_pushback(grid, shapes, min, max) {
            out.hit_subgrid = Some(grid.id);
            out.pushback = add3(out.pushback, push);
            min = add3(min, push);
            max = add3(max, push);
        }
    }
    out
}
