//! Dual-space SubGrid collision bridge for gameplay movement ticks:
//! resolves external entity collisions against every active [`SubGrid`] in a dimension,
//! computes hull-relative velocity cancellation, and coordinates with
//! [`crate::rider_carry::RiderCarryState`].

use horizon_core::subgrid::{SubGridId, add3, cross3, dot3, scale3, sub3};
use horizon_world::subgrid::{
    collide::{SubGridShapeProvider, external_entity_contact},
    store::SubGridStore,
};

/// Result of resolving an external (non-riding) entity AABB against a single active [`SubGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExternalSubGridHit {
    pub grid_id: SubGridId,
    pub pushback: [f64; 3],
    pub normal: [f64; 3],
    pub contact_point: [f64; 3],
    /// Rigid-body surface velocity of the SubGrid at `contact_point`: `vel + ang_vel x (p - pos)`.
    pub hull_vel: [f64; 3],
}

/// Aggregated result of resolving an external (non-riding) entity AABB against all SubGrids in a dimension.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExternalSubGridContact {
    pub hit_subgrid: Option<SubGridId>,
    pub pushback: [f64; 3],
}

/// Resolve an external entity's world AABB `[min, max]` against every active SubGrid in `dimension`,
/// returning one [`ExternalSubGridHit`] per contacted SubGrid (sequentially advancing `[min, max]`
/// after each pushback so multi-grid normals never cancel into nonsense).
pub fn resolve_external_contacts_against_subgrids<P: SubGridShapeProvider>(
    store: &SubGridStore,
    dimension: &str,
    shapes: &P,
    mut min: [f64; 3],
    mut max: [f64; 3],
    skip_subgrid: Option<SubGridId>,
) -> Vec<ExternalSubGridHit> {
    let mut hits = Vec::new();
    for grid in store.in_dimension(dimension) {
        if skip_subgrid == Some(grid.id) {
            continue;
        }
        if let Some(contact) = external_entity_contact(grid, shapes, min, max) {
            let lever = sub3(contact.contact_point, grid.pose.pos);
            let hull_vel = add3(grid.pose.vel, cross3(grid.pose.ang_vel, lever));
            hits.push(ExternalSubGridHit {
                grid_id: grid.id,
                pushback: contact.pushback,
                normal: contact.normal,
                contact_point: contact.contact_point,
                hull_vel,
            });
            min = add3(min, contact.pushback);
            max = add3(max, contact.pushback);
        }
    }
    hits
}

/// Cancel ONLY the inward normal component of an external entity's velocity relative to a moving
/// SubGrid surface (`v_rel = vel - hull_vel`) with zero elastic bounce and a speed cap so repeated
/// contacts against a turning bow can never pump or fling entities.
///
/// Returns `(next_vel, standing_on_exterior_roof)`.
pub fn resolve_external_velocity_response(
    vel: [f64; 3],
    hull_vel: [f64; 3],
    normal: [f64; 3],
    apply_deck_friction: bool,
) -> ([f64; 3], bool) {
    let speed_before = dot3(vel, vel).sqrt();
    let hull_speed = dot3(hull_vel, hull_vel).sqrt();
    let v_rel = sub3(vel, hull_vel);
    let vn = dot3(v_rel, normal);

    let mut next_vel = if vn < 0.0 {
        sub3(vel, scale3(normal, vn))
    } else {
        vel
    };

    let on_roof = normal[1] > 0.7;
    if apply_deck_friction && on_roof {
        let v_rel_after = sub3(next_vel, hull_vel);
        let vn_after = dot3(v_rel_after, normal);
        let v_tan = sub3(v_rel_after, scale3(normal, vn_after));
        next_vel = sub3(next_vel, scale3(v_tan, 0.6));
    }

    let cap = speed_before.hypot(hull_speed) + 0.05;
    let next_speed = dot3(next_vel, next_vel).sqrt();
    if next_speed > cap && next_speed > 1e-9 {
        next_vel = scale3(next_vel, cap / next_speed);
    }

    (next_vel, on_roof)
}

/// Resolve an external entity's world AABB `[min, max]` against all active SubGrids in `dimension`,
/// returning the accumulated world-space pushback vector (if any).
pub fn resolve_external_against_subgrids<P: SubGridShapeProvider>(
    store: &SubGridStore,
    dimension: &str,
    shapes: &P,
    min: [f64; 3],
    max: [f64; 3],
    skip_subgrid: Option<SubGridId>,
) -> ExternalSubGridContact {
    let mut out = ExternalSubGridContact::default();
    for hit in resolve_external_contacts_against_subgrids(store, dimension, shapes, min, max, skip_subgrid) {
        out.hit_subgrid = Some(hit.grid_id);
        out.pushback = add3(out.pushback, hit.pushback);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{SubGridPose, quat_from_yaw_pitch_roll_deg};
    use horizon_world::registry::BlockStateId;
    use horizon_world::subgrid::collide::SolidCubeShapes;

    const HULL: BlockStateId = BlockStateId(1);

    fn hull_shapes() -> SolidCubeShapes<fn(BlockStateId) -> bool> {
        SolidCubeShapes {
            is_solid: |s| s == HULL,
        }
    }

    fn build_hull_store(vel: [f64; 3], ang_vel: [f64; 3], yaw_deg: f64) -> SubGridStore {
        let mut store = SubGridStore::default();
        let mut pose = SubGridPose::at(
            [0.0, -50.0, 0.0],
            quat_from_yaw_pitch_roll_deg(yaw_deg, 0.0, 0.0),
            [0.5, 2.0, 0.5],
        );
        pose.vel = vel;
        pose.ang_vel = ang_vel;
        let id = store.create("minecraft:overworld", pose, [16, 8, 16], true, true);
        let sg = store.get_mut(id).unwrap();
        for x in -3..=3 {
            for y in 0..=4 {
                for z in -2..=2 {
                    if x == -3 || x == 3 || y == 0 || y == 4 || z == -2 || z == 2 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);
        store
    }

    #[test]
    fn external_swimmer_pushback_cancels_inward_velocity_and_preserves_slide() {
        let store = build_hull_store([0.0; 3], [0.0; 3], 0.0);
        let sh = hull_shapes();
        // Swimmer outside +Z wall (wall covers local z in [2..3], world z in [1.5..2.5]) swimming diagonally (-Z into wall, +X along wall).
        let min = [-0.3, -50.5, 2.2];
        let max = [0.3, -49.5, 2.8];
        let hits = resolve_external_contacts_against_subgrids(
            &store,
            "minecraft:overworld",
            &sh,
            min,
            max,
            None,
        );
        assert_eq!(hits.len(), 1);
        let hit = hits[0];
        assert!(hit.pushback[2] > 0.25, "expected outward +Z pushback, got {:?}", hit.pushback);
        assert!(hit.normal[2] > 0.99);

        let swimmer_vel = [0.25, 0.0, -0.30];
        let (next_vel, on_roof) =
            resolve_external_velocity_response(swimmer_vel, hit.hull_vel, hit.normal, true);
        assert!(!on_roof);
        assert!(
            next_vel[2].abs() < 1e-6,
            "inward normal velocity must be cancelled: {next_vel:?}"
        );
        assert!(
            (next_vel[0] - 0.25).abs() < 1e-6,
            "tangential slide along hull must be preserved: {next_vel:?}"
        );
    }

    #[test]
    fn moving_submarine_deflects_fish_around_hull_without_flinging() {
        // Submarine surging +Z at 0.45 m/tick and yawing gently while sweeping onto a stationary fish!
        let store = build_hull_store([0.0, 0.0, 0.45], [0.0, 0.02, 0.0], 0.0);
        let sh = hull_shapes();
        // Stationary fish overlapping the moving +Z bow/starboard hull wall.
        let fish_min = [1.5, -50.2, 2.15];
        let fish_max = [2.1, -49.7, 2.75];
        let hits = resolve_external_contacts_against_subgrids(
            &store,
            "minecraft:overworld",
            &sh,
            fish_min,
            fish_max,
            None,
        );
        assert_eq!(hits.len(), 1);
        let hit = hits[0];
        assert!(hit.pushback[2] > 0.2, "fish must be pushed clear of moving hull: {:?}", hit.pushback);

        let fish_vel = [0.02, 0.0, -0.05];
        let (next_vel, _) =
            resolve_external_velocity_response(fish_vel, hit.hull_vel, hit.normal, false);
        // Fish should now move outward with the hull normal velocity (no re-clip!) and NEVER be flung!
        let v_rel_n = dot3(sub3(next_vel, hit.hull_vel), hit.normal);
        assert!(
            v_rel_n >= -1e-6,
            "fish still moving inward relative to hull: v_rel_n={v_rel_n}"
        );
        let fish_speed = dot3(fish_vel, fish_vel).sqrt();
        let hull_speed = dot3(hit.hull_vel, hit.hull_vel).sqrt();
        let next_speed = dot3(next_vel, next_vel).sqrt();
        assert!(
            next_speed <= fish_speed.hypot(hull_speed) + 0.051,
            "fish was flung above speed cap: next_speed={next_speed}, hull_speed={hull_speed}"
        );
    }
}
