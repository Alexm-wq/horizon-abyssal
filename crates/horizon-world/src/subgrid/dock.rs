//! Rigid 6-DOF Moonpool docking (e.g. Mini-Sub clamped inside a Leviathan submarine).

use super::SubGrid;
use horizon_core::subgrid::{quat_mul, quat_normalize};

/// World-space rigid pose of a docked entity computed from its parent [`SubGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockedWorldTransform {
    pub entity_id: u64,
    pub pos: [f64; 3],
    pub rot: [f64; 4],
}

/// Authoritative world pose and inherited rigid-body release velocity when undocking an entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UndockRelease {
    pub entity_id: u64,
    pub world_pos: [f64; 3],
    pub world_rot: [f64; 4],
    /// Inherited velocity `vel + ang_vel x (world_pos - grid_pos)` so release is seamless.
    pub release_vel: [f64; 3],
}

/// Compute rigid world transforms for every entity currently docked to `grid` at interpolation `alpha`.
///
/// Pass `alpha = 1.0` on authoritative simulation ticks, and `alpha = partial_tick` when rendering
/// docked entities so a Mini-Sub inside a turning/pitching Moonpool has zero relative lag.
pub fn compute_docked_transforms(grid: &SubGrid, alpha: f64) -> Vec<DockedWorldTransform> {
    if grid.docked.is_empty() {
        return Vec::new();
    }
    let (_, q_alpha) = grid.pose.interpolated(alpha);
    let mut out = Vec::with_capacity(grid.docked.len());
    for (&entity_id, docked) in &grid.docked {
        let pos = grid.pose.local_to_world_interpolated(alpha, docked.local_pos);
        let rot = if docked.lock_rotation {
            quat_normalize(quat_mul(q_alpha, docked.local_rot))
        } else {
            docked.local_rot
        };
        out.push(DockedWorldTransform {
            entity_id,
            pos,
            rot,
        });
    }
    out
}

/// Release `entity_id` from `grid`'s Moonpool clamp and compute its exact tangential release velocity.
pub fn undock_with_release_velocity(grid: &mut SubGrid, entity_id: u64) -> Option<UndockRelease> {
    let docked = grid.undock_entity(entity_id)?;
    let world_pos = grid.pose.local_to_world(docked.local_pos);
    let world_rot = if docked.lock_rotation {
        quat_normalize(quat_mul(grid.pose.rot, docked.local_rot))
    } else {
        docked.local_rot
    };
    let release_vel = grid.pose.point_velocity(world_pos);
    Some(UndockRelease {
        entity_id,
        world_pos,
        world_rot,
        release_vel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{
        SubGridId, SubGridPose, quat_from_yaw_pitch_roll_deg, quat_rotate, sub3,
    };

    #[test]
    fn moonpool_docked_mini_sub_tracks_6dof_pose_with_sub_micrometer_error_and_release_vel() {
        let mut pose = SubGridPose::at(
            [1000.0, -1500.0, -500.0],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0),
            [0.5, 4.0, 0.5],
        );
        pose.vel = [0.35, -0.08, -0.22];
        pose.ang_vel = [0.0, 0.03, 0.01]; // turning + pitching simultaneously!
        let mut sg = SubGrid::new(
            SubGridId(7),
            "minecraft:overworld",
            pose,
            [32, 16, 16],
            true,
            true,
        );
        let bay_local = [4.5, 1.5, 0.5];
        let bay_rot = quat_from_yaw_pitch_roll_deg(90.0, 0.0, 0.0);
        sg.dock_entity(42, bay_local, bay_rot, true);

        for _ in 0..60 {
            sg.pose.integrate_tick();
            for &alpha in &[0.0, 0.25, 0.5, 0.75, 1.0] {
                let xforms = compute_docked_transforms(&sg, alpha);
                assert_eq!(xforms.len(), 1);
                let x = xforms[0];
                let expected_pos = sg.pose.local_to_world_interpolated(alpha, bay_local);
                let err = sub3(x.pos, expected_pos);
                let dist = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
                assert!(dist < 1e-12, "docked pose drift {dist}");
                // Verify orientation locks onto R_alpha * bay_rot.
                let (_, q_a) = sg.pose.interpolated(alpha);
                let fwd_actual = quat_rotate(x.rot, [0.0, 0.0, 1.0]);
                let fwd_expect = quat_rotate(quat_mul(q_a, bay_rot), [0.0, 0.0, 1.0]);
                for i in 0..3 {
                    assert!((fwd_actual[i] - fwd_expect[i]).abs() < 1e-12);
                }
            }
        }

        let release = undock_with_release_velocity(&mut sg, 42).unwrap();
        assert!(sg.docked.is_empty());
        let expected_v = sg.pose.point_velocity(release.world_pos);
        for i in 0..3 {
            assert!((release.release_vel[i] - expected_v[i]).abs() < 1e-12);
        }
    }
}
