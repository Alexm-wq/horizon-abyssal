//! Hull-vs-Overworld speculative substep collision sweep with canyon-wall sliding
//! deflection and bow/stern restoring torque.

use super::SubGrid;
use horizon_core::subgrid::{
    add3, cross3, dot3, local_to_world_at, quat_from_rotvec, quat_mul, quat_normalize, scale3, sub3,
};

/// Minimal solid-terrain query trait implemented by Overworld chunk storage (or headless fixtures).
pub trait SolidWorldQuery {
    /// Returns `true` when world block `[x, y, z]` is solid terrain that blocks submarine hulls.
    fn is_solid_world(&self, block: [i32; 3]) -> bool;
}

/// Summary of hull-vs-world contacts resolved during a single tick step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HullContactResult {
    pub had_contact: bool,
    pub contact_count: u32,
    pub average_normal: [f64; 3],
    pub total_pushout: [f64; 3],
    pub substeps: u32,
}

/// Restitution factor applied along contact normals on submarine hull wall collisions.
const HULL_RESTITUTION: f64 = 0.15;
/// Angular bow-deflection torque gain when grazing a solid canyon wall.
const BOW_DEFLECTION_GAIN: f64 = 0.008;
/// Maximum angular speed per tick (radians/tick) from deflection torque.
const MAX_DEFLECTION_ANG_VEL: f64 = 0.15;

#[inline]
fn len3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

/// Outward separation normal and penetration depth for point `w` inside solid block `b = floor(w)`.
fn block_pushout(w: [f64; 3], b: [i32; 3], world: &impl SolidWorldQuery) -> Option<([f64; 3], f64)> {
    let fx = w[0] - f64::from(b[0]);
    let fy = w[1] - f64::from(b[1]);
    let fz = w[2] - f64::from(b[2]);

    // Distances to the 6 faces of unit block `b`, prioritizing open (non-solid) neighbor faces
    // so a hull point slightly inside a wall pushes cleanly out into the open ocean/air.
    let candidates: [([f64; 3], f64, [i32; 3]); 6] = [
        ([-1.0, 0.0, 0.0], fx, [b[0] - 1, b[1], b[2]]),
        ([1.0, 0.0, 0.0], 1.0 - fx, [b[0] + 1, b[1], b[2]]),
        ([0.0, -1.0, 0.0], fy, [b[0], b[1] - 1, b[2]]),
        ([0.0, 1.0, 0.0], 1.0 - fy, [b[0], b[1] + 1, b[2]]),
        ([0.0, 0.0, -1.0], fz, [b[0], b[1], b[2] - 1]),
        ([0.0, 0.0, 1.0], 1.0 - fz, [b[0], b[1], b[2] + 1]),
    ];

    let mut best_open: Option<([f64; 3], f64)> = None;
    let mut best_any: Option<([f64; 3], f64)> = None;
    for (n, depth, nb) in candidates {
        if best_any.is_none_or(|(_, d)| depth < d) {
            best_any = Some((n, depth));
        }
        if !world.is_solid_world(nb) && best_open.is_none_or(|(_, d)| depth < d) {
            best_open = Some((n, depth));
        }
    }
    best_open.or(best_any)
}

/// Integrate `grid.pose` forward by one 20 Hz tick (`vel`, `ang_vel`) with speculative substep
/// hull-vs-Overworld collision resolution.
///
/// - Snapshots `prev_pos` and `prev_rot` once at tick start for smooth render interpolation.
/// - Sweeps in `N = ceil((|vel| + |ang_vel| * r_max) / 0.25).clamp(1, 8)` substeps when
///   `grid.collide_world && !grid.hull_samples.is_empty()`.
/// - Prevents tunneling through 1-block canyon walls, slides linear velocity cleanly along
///   the contact tangent (`restitution = 0.15`), and applies gentle bow deflection torque.
pub fn step_subgrid_world_contact(
    grid: &mut SubGrid,
    world: &impl SolidWorldQuery,
) -> HullContactResult {
    grid.pose.snapshot_prev();

    let speed = len3(grid.pose.vel);
    let ang_speed = len3(grid.pose.ang_vel);
    if !grid.collide_world || grid.hull_samples.is_empty() {
        grid.pose.pos = add3(grid.pose.pos, grid.pose.vel);
        let dq = quat_from_rotvec(grid.pose.ang_vel);
        grid.pose.rot = quat_normalize(quat_mul(dq, grid.pose.rot));
        return HullContactResult {
            substeps: 1,
            ..Default::default()
        };
    }

    let r_max = grid
        .hull_samples
        .iter()
        .map(|&s| len3(sub3(s, grid.pose.pivot)))
        .fold(1.0f64, f64::max);
    let sweep_dist = speed + ang_speed * r_max;
    let substeps = ((sweep_dist / 0.25).ceil() as u32).clamp(1, 8);
    let inv_n = 1.0 / f64::from(substeps);

    let mut summary = HullContactResult {
        substeps,
        ..Default::default()
    };
    let mut normal_sum = [0.0f64; 3];

    for _ in 0..substeps {
        let step_vel = scale3(grid.pose.vel, inv_n);
        let step_ang = scale3(grid.pose.ang_vel, inv_n);
        let dq = quat_from_rotvec(step_ang);
        let mut p_cand = add3(grid.pose.pos, step_vel);
        let q_cand = quat_normalize(quat_mul(dq, grid.pose.rot));

        let mut step_normal = [0.0f64; 3];
        let mut step_contact_pos = [0.0f64; 3];
        let mut step_contacts = 0u32;

        // Iterative depenetration (up to 4 micro-passes) so oblique corners never tunnel.
        for _iter in 0..4 {
            let mut max_push = [0.0f64; 3];
            let mut iter_hits = 0u32;

            for &sample in &grid.hull_samples {
                let w = local_to_world_at(p_cand, q_cand, grid.pose.pivot, sample);
                let b = [
                    w[0].floor() as i32,
                    w[1].floor() as i32,
                    w[2].floor() as i32,
                ];
                if !world.is_solid_world(b) {
                    continue;
                }
                if let Some((n, depth)) = block_pushout(w, b, world) {
                    iter_hits += 1;
                    let push = scale3(n, depth + 1e-4);
                    for axis in 0..3 {
                        if push[axis].abs() > max_push[axis].abs() {
                            max_push[axis] = push[axis];
                        }
                    }
                    step_normal = add3(step_normal, n);
                    step_contact_pos = add3(step_contact_pos, w);
                    step_contacts += 1;
                }
            }
            if iter_hits == 0 {
                break;
            }
            p_cand = add3(p_cand, max_push);
            summary.total_pushout = add3(summary.total_pushout, max_push);
        }

        grid.pose.pos = p_cand;
        grid.pose.rot = q_cand;

        if step_contacts > 0 {
            summary.had_contact = true;
            summary.contact_count = summary.contact_count.saturating_add(step_contacts);
            let n_len = len3(step_normal);
            if n_len > 1e-9 {
                let n_avg = scale3(step_normal, 1.0 / n_len);
                normal_sum = add3(normal_sum, n_avg);

                // Slide linear velocity along wall tangent with light restitution.
                let vn = dot3(grid.pose.vel, n_avg);
                if vn < 0.0 {
                    grid.pose.vel = sub3(
                        grid.pose.vel,
                        scale3(n_avg, (1.0 + HULL_RESTITUTION) * vn),
                    );
                }

                // Gentle restoring bow/stern deflection torque away from canyon wall.
                let c_avg = scale3(step_contact_pos, 1.0 / f64::from(step_contacts));
                let lever = sub3(c_avg, grid.pose.pos);
                let lever_len = len3(lever).max(1.0);
                let torque = scale3(
                    cross3(lever, n_avg),
                    BOW_DEFLECTION_GAIN * (-vn).max(0.05) / lever_len,
                );
                let next_ang = add3(grid.pose.ang_vel, torque);
                let next_len = len3(next_ang);
                grid.pose.ang_vel = if next_len > MAX_DEFLECTION_ANG_VEL {
                    scale3(next_ang, MAX_DEFLECTION_ANG_VEL / next_len)
                } else {
                    next_ang
                };
            }
        }
    }

    let n_total = len3(normal_sum);
    if n_total > 1e-9 {
        summary.average_normal = scale3(normal_sum, 1.0 / n_total);
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::BlockStateId;
    use horizon_core::subgrid::{SubGridId, SubGridPose, quat_from_yaw_pitch_roll_deg};

    const HULL: BlockStateId = BlockStateId(1);

    /// Solid vertical canyon wall at `x >= 20`.
    struct CanyonWall {
        wall_x: i32,
    }
    impl SolidWorldQuery for CanyonWall {
        fn is_solid_world(&self, block: [i32; 3]) -> bool {
            block[0] >= self.wall_x
        }
    }

    #[test]
    fn fast_submarine_slides_along_canyon_wall_without_tunneling() {
        // Submarine yawed 30 degrees toward a solid wall at x = 20, moving at 1.2 blocks/tick (24 m/s!).
        let pose = SubGridPose {
            vel: [0.8, 0.0, 0.9], // oblique impact into +X wall while moving +Z along the canyon
            ..SubGridPose::at(
                [14.0, -200.0, 0.0],
                quat_from_yaw_pitch_roll_deg(30.0, 0.0, 0.0),
                [0.5, 2.0, 0.5],
            )
        };
        let mut sg = SubGrid::new(
            SubGridId(1),
            "minecraft:overworld",
            pose,
            [16, 8, 8],
            true,
            true,
        );
        for x in -4..=4 {
            for y in 0..=4 {
                for z in -2..=2 {
                    if x == -4 || x == 4 || y == 0 || y == 4 || z == -2 || z == 2 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);
        assert!(!sg.hull_samples.is_empty());

        let wall = CanyonWall { wall_x: 20 };
        let mut contacted = false;
        let start_z = sg.pose.pos[2];

        for _tick in 0..30 {
            let res = step_subgrid_world_contact(&mut sg, &wall);
            if res.had_contact {
                contacted = true;
            }
            // Invariant: NO exterior hull sample may ever tunnel past x = 20!
            for &sample in &sg.hull_samples {
                let w = sg.pose.local_to_world(sample);
                assert!(
                    w[0] <= 20.05,
                    "hull sample tunneled into solid canyon wall: w={w:?}"
                );
            }
        }
        assert!(contacted, "expected oblique canyon wall contact");
        // Submarine slid smoothly forward along +Z instead of wedging!
        assert!(
            sg.pose.pos[2] > start_z + 15.0,
            "submarine wedged instead of sliding along wall: z={}",
            sg.pose.pos[2]
        );
    }
}
