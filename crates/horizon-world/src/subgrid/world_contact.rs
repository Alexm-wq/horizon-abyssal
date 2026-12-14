//! Hull-vs-Overworld speculative substep collision sweep with linear canyon-wall sliding
//! deflection and rotational binary-search backoff + angular velocity projection.

use super::SubGrid;
use horizon_core::subgrid::{
    add3, cross3, dot3, local_to_world_at, quat_from_rotvec, quat_mul, quat_normalize, scale3,
    slerp_shortest, sub3,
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
    pub rotational_blocked: bool,
    pub stuck: bool,
}

/// Inscribed sphere radius around each exterior hull block center (rests flush face-on!).
const HULL_SPHERE_RADIUS: f64 = 0.5;
/// Tiny numerical separation skin (1 mm) so grazing hulls rest cleanly outside rock faces.
const HULL_SKIN: f64 = 1e-3;
/// Maximum linear depenetration distance applied in a single substep (prevents huge teleport pops).
const MAX_LIN_FIX_PER_SUBSTEP: f64 = 0.35;
/// Restitution factor applied along contact normals on submarine hull wall collisions.
const HULL_RESTITUTION: f64 = 0.15;
/// Angular bow-deflection torque gain when grazing a solid canyon wall linearly.
const BOW_DEFLECTION_GAIN: f64 = 0.008;
/// Maximum angular speed per tick (radians/tick) from deflection torque.
const MAX_DEFLECTION_ANG_VEL: f64 = 0.15;
/// Binary search iterations for safe rotation substep backoff (`1/64` precision).
const ROT_SEARCH_ITERS: u32 = 6;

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

/// Rotation-invariant pushout for a sphere `(c, r)` against solid world cells `[b, b+1]^3`.
///
/// Returns `Some((normal, penetration_depth))` for the deepest overlapping world block.
fn sphere_pushout(
    c: [f64; 3],
    r: f64,
    world: &impl SolidWorldQuery,
) -> Option<([f64; 3], f64)> {
    let reach = r + HULL_SKIN;
    let x0 = (c[0] - reach).floor() as i32;
    let x1 = (c[0] + reach).floor() as i32;
    let y0 = (c[1] - reach).floor() as i32;
    let y1 = (c[1] + reach).floor() as i32;
    let z0 = (c[2] - reach).floor() as i32;
    let z1 = (c[2] + reach).floor() as i32;

    let mut deepest: Option<([f64; 3], f64)> = None;
    for bz in z0..=z1 {
        let zmin = f64::from(bz);
        let zmax = zmin + 1.0;
        let qz = c[2].clamp(zmin, zmax);
        let dz = c[2] - qz;
        for by in y0..=y1 {
            let ymin = f64::from(by);
            let ymax = ymin + 1.0;
            let qy = c[1].clamp(ymin, ymax);
            let dy = c[1] - qy;
            for bx in x0..=x1 {
                let xmin = f64::from(bx);
                let xmax = xmin + 1.0;
                let qx = c[0].clamp(xmin, xmax);
                let dx = c[0] - qx;
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq >= reach * reach {
                    continue;
                }
                let b = [bx, by, bz];
                if !world.is_solid_world(b) {
                    continue;
                }
                let (n, depth) = if dist_sq > 1e-12 {
                    let dist = dist_sq.sqrt();
                    ([dx / dist, dy / dist, dz / dist], reach - dist)
                } else if let Some((bn, bd)) = block_pushout(c, b, world) {
                    (bn, bd + reach)
                } else {
                    continue;
                };
                if deepest.is_none_or(|(_, best_d)| depth > best_d) {
                    deepest = Some((n, depth));
                }
            }
        }
    }
    deepest
}

/// Fast-path boolean overlap test for a sphere `(c, r)` against solid world blocks
/// (strict `< r`, ignoring the 1 mm skin so a hull grazing at `SKIN` distance rotates away freely).
#[inline]
fn sphere_hits_solid(c: [f64; 3], r: f64, world: &impl SolidWorldQuery) -> bool {
    let x0 = (c[0] - r).floor() as i32;
    let x1 = (c[0] + r).floor() as i32;
    let y0 = (c[1] - r).floor() as i32;
    let y1 = (c[1] + r).floor() as i32;
    let z0 = (c[2] - r).floor() as i32;
    let z1 = (c[2] + r).floor() as i32;
    let r2 = r * r;
    for bz in z0..=z1 {
        let zmin = f64::from(bz);
        let dz = c[2] - c[2].clamp(zmin, zmin + 1.0);
        for by in y0..=y1 {
            let ymin = f64::from(by);
            let dy = c[1] - c[1].clamp(ymin, ymin + 1.0);
            for bx in x0..=x1 {
                let xmin = f64::from(bx);
                let dx = c[0] - c[0].clamp(xmin, xmin + 1.0);
                if dx * dx + dy * dy + dz * dz < r2 && world.is_solid_world([bx, by, bz]) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` if ANY exterior hull sphere or inset edge/corner sample at `(pos, rot)`
/// penetrates solid Overworld terrain (early-outs on first hit).
fn any_hull_hit(
    grid: &SubGrid,
    pos: [f64; 3],
    rot: [f64; 4],
    world: &impl SolidWorldQuery,
) -> bool {
    let pivot = grid.pose.pivot;
    for &sample in &grid.hull_samples {
        let w = local_to_world_at(pos, rot, pivot, sample);
        if sphere_hits_solid(w, HULL_SPHERE_RADIUS, world) {
            return true;
        }
    }
    for &corner in &grid.hull_corner_samples {
        let w = local_to_world_at(pos, rot, pivot, corner);
        let b = [w[0].floor() as i32, w[1].floor() as i32, w[2].floor() as i32];
        if world.is_solid_world(b) {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct AxisBins {
    pos: [f64; 3],
    neg: [f64; 3],
    normal_sum: [f64; 3],
    contact_pos_sum: [f64; 3],
    hits: u32,
}

impl AxisBins {
    #[inline]
    fn record(&mut self, w: [f64; 3], n: [f64; 3], depth: f64) {
        self.hits += 1;
        let push = scale3(n, depth);
        for a in 0..3 {
            if push[a] > self.pos[a] {
                self.pos[a] = push[a];
            } else if -push[a] > self.neg[a] {
                self.neg[a] = -push[a];
            }
        }
        self.normal_sum = add3(self.normal_sum, n);
        self.contact_pos_sum = add3(self.contact_pos_sum, w);
    }

    #[inline]
    fn pinched_axes(&self) -> [bool; 3] {
        // Require real interpenetration beyond resting `HULL_SKIN` so a hull grazing
        // a tight canyon or dock width never false-triggers a freeze.
        let thr = HULL_SKIN + 1e-3;
        [
            self.pos[0] > thr && self.neg[0] > thr,
            self.pos[1] > thr && self.neg[1] > thr,
            self.pos[2] > thr && self.neg[2] > thr,
        ]
    }

    #[inline]
    fn combined_push(&self) -> [f64; 3] {
        [
            self.pos[0] - self.neg[0],
            self.pos[1] - self.neg[1],
            self.pos[2] - self.neg[2],
        ]
    }
}

/// Evaluate all hull sphere & corner sample pushouts at `(pos, rot)`.
fn evaluate_hull_bins(
    grid: &SubGrid,
    pos: [f64; 3],
    rot: [f64; 4],
    world: &impl SolidWorldQuery,
) -> AxisBins {
    let pivot = grid.pose.pivot;
    let mut bins = AxisBins::default();
    for &sample in &grid.hull_samples {
        let w = local_to_world_at(pos, rot, pivot, sample);
        if let Some((n, depth)) = sphere_pushout(w, HULL_SPHERE_RADIUS, world) {
            bins.record(w, n, depth);
        }
    }
    for &corner in &grid.hull_corner_samples {
        let w = local_to_world_at(pos, rot, pivot, corner);
        let b = [w[0].floor() as i32, w[1].floor() as i32, w[2].floor() as i32];
        if world.is_solid_world(b)
            && let Some((n, depth)) = block_pushout(w, b, world)
        {
            bins.record(w, n, depth + HULL_SKIN);
        }
    }
    bins
}

/// Collect blocked `(world_contact_point, outward_normal)` pairs at `(pos, rot)` for angular
/// velocity projection when a rotational substep is blocked by rock.
fn collect_blocked_contacts(
    grid: &SubGrid,
    pos: [f64; 3],
    rot: [f64; 4],
    world: &impl SolidWorldQuery,
    out: &mut Vec<([f64; 3], [f64; 3])>,
) {
    out.clear();
    let pivot = grid.pose.pivot;
    for &sample in &grid.hull_samples {
        let w = local_to_world_at(pos, rot, pivot, sample);
        if let Some((n, _depth)) = sphere_pushout(w, HULL_SPHERE_RADIUS, world) {
            out.push((w, n));
        }
    }
    for &corner in &grid.hull_corner_samples {
        let w = local_to_world_at(pos, rot, pivot, corner);
        let b = [w[0].floor() as i32, w[1].floor() as i32, w[2].floor() as i32];
        if world.is_solid_world(b)
            && let Some((n, _depth)) = block_pushout(w, b, world)
        {
            out.push((w, n));
        }
    }
}

/// Integrate `grid.pose` forward by one 20 Hz tick (`vel`, `ang_vel`) with speculative substep
/// hull-vs-Overworld collision resolution:
///
/// - Snapshots `prev_pos` and `prev_rot` once at tick start for smooth render interpolation.
/// - Sweeps in `N = ceil((|vel| + |ang_vel| * r_max) / 0.25).clamp(1, 8)` substeps when
///   `grid.collide_world && !grid.hull_samples.is_empty()`.
/// - **Phase 1 (Linear):** Iterative 6-bin depenetration with per-substep budget and pinch
///   detection, sliding linear velocity cleanly along wall tangents (`restitution = 0.15`) and
///   proposing gentle bow deflection torque before Phase 2 validates it.
/// - **Phase 2 (Rotational):** Tests candidate rotation `q_cand`; if any bow/stern/keel hull
///   sample enters solid rock, binary-searches (`6` iterations) the largest collision-free
///   rotation fraction `t_rot in [0, 1]`, commits `q_safe` with zero violent position teleport,
///   and runs two Gauss-Seidel passes removing inward angular velocity components!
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
    let mut blocked_buf: Vec<([f64; 3], [f64; 3])> = Vec::new();

    for _ in 0..substeps {
        // --- Phase 1: Linear translation + bounded depenetration at current orientation ---
        let step_vel = scale3(grid.pose.vel, inv_n);
        let mut p_cand = add3(grid.pose.pos, step_vel);
        let q_cur = grid.pose.rot;

        let mut step_normal = [0.0f64; 3];
        let mut step_contact_pos = [0.0f64; 3];
        let mut step_contacts = 0u32;
        let mut fixed_dist = 0.0f64;
        let mut pinched = [false; 3];

        for _iter in 0..4 {
            let bins = evaluate_hull_bins(grid, p_cand, q_cur, world);
            if bins.hits == 0 {
                break;
            }
            let bp = bins.pinched_axes();
            for a in 0..3 {
                pinched[a] |= bp[a];
            }
            step_normal = add3(step_normal, bins.normal_sum);
            step_contact_pos = add3(step_contact_pos, bins.contact_pos_sum);
            step_contacts = step_contacts.saturating_add(bins.hits);

            let mut push = bins.combined_push();
            let push_len = len3(push);
            if push_len <= 1e-9 {
                break;
            }
            let room = MAX_LIN_FIX_PER_SUBSTEP - fixed_dist;
            if room <= 0.0 {
                break;
            }
            if push_len > room {
                push = scale3(push, room / push_len);
            }
            p_cand = add3(p_cand, push);
            fixed_dist += len3(push);
            summary.total_pushout = add3(summary.total_pushout, push);
        }

        if step_contacts > 0 {
            summary.had_contact = true;
            summary.contact_count = summary.contact_count.saturating_add(step_contacts);
            let any_pinched = pinched[0] || pinched[1] || pinched[2];
            if any_pinched {
                // Zero ONLY the pinched axis/axes so the submarine can still slide or ascend out along free axes!
                for a in 0..3 {
                    if pinched[a] {
                        grid.pose.vel[a] = 0.0;
                    }
                }
                summary.stuck = true;
            }
            let n_len = len3(step_normal);
            if n_len > 1e-9 {
                let n_avg = scale3(step_normal, 1.0 / n_len);
                normal_sum = add3(normal_sum, n_avg);

                // Always run tangential slide on free axes (skipping restitution when pinched).
                let vn = dot3(grid.pose.vel, n_avg);
                if vn < 0.0 {
                    let bounce = if any_pinched { 0.0 } else { HULL_RESTITUTION };
                    grid.pose.vel = sub3(grid.pose.vel, scale3(n_avg, (1.0 + bounce) * vn));
                }

                // Gentle bow/stern steering assist computed BEFORE Phase 2 validates it (skipped when pinched).
                if !any_pinched {
                    let c_avg = scale3(step_contact_pos, 1.0 / f64::from(step_contacts));
                    let lever = sub3(c_avg, p_cand);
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

        // --- Phase 2: Rotational sweep with binary-search backoff & angular projection ---
        let step_ang = scale3(grid.pose.ang_vel, inv_n);
        let q_next = if dot3(step_ang, step_ang) <= 1e-18 {
            q_cur
        } else {
            let dq = quat_from_rotvec(step_ang);
            let q_cand = quat_normalize(quat_mul(dq, q_cur));
            if !any_hull_hit(grid, p_cand, q_cand, world) {
                q_cand
            } else {
                // Binary search largest collision-free rotation fraction in [0, 1].
                let (mut lo, mut hi) = (0.0f64, 1.0f64);
                for _ in 0..ROT_SEARCH_ITERS {
                    let mid = 0.5 * (lo + hi);
                    let q_mid = slerp_shortest(q_cur, q_cand, mid);
                    if any_hull_hit(grid, p_cand, q_mid, world) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let q_safe = slerp_shortest(q_cur, q_cand, lo);
                let q_hit = slerp_shortest(q_cur, q_cand, hi);
                summary.rotational_blocked = true;
                summary.had_contact = true;

                collect_blocked_contacts(grid, p_cand, q_hit, world, &mut blocked_buf);
                summary.contact_count = summary
                    .contact_count
                    .saturating_add(blocked_buf.len() as u32);
                for &(_w, n) in &blocked_buf {
                    normal_sum = add3(normal_sum, n);
                }

                // Two Gauss-Seidel passes removing inward angular velocity along each contact's
                // rotational leverage axis: dot(ang_vel x r, n) = dot(ang_vel, r x n).
                for _ in 0..2 {
                    for &(w_hit, n_hit) in &blocked_buf {
                        let lever = sub3(w_hit, p_cand);
                        let axis = cross3(lever, n_hit);
                        let axis_len = len3(axis);
                        if axis_len < 1e-6 {
                            continue;
                        }
                        let uaxis = scale3(axis, 1.0 / axis_len);
                        let w_proj = dot3(grid.pose.ang_vel, uaxis);
                        if w_proj < 0.0 {
                            grid.pose.ang_vel = sub3(grid.pose.ang_vel, scale3(uaxis, w_proj));
                        }
                    }
                }
                grid.pose.ang_vel = scale3(grid.pose.ang_vel, 0.9);
                q_safe
            }
        };

        grid.pose.pos = p_cand;
        grid.pose.rot = q_next;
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
            // Invariant: NO exterior hull block face (center + r=0.5) may ever tunnel past x = 20!
            for &sample in &sg.hull_samples {
                let w = sg.pose.local_to_world(sample);
                assert!(
                    w[0] + HULL_SPHERE_RADIUS <= 20.05,
                    "hull block face tunneled into solid canyon wall: center={w:?}"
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

    #[test]
    fn rotating_bow_into_solid_cliff_stops_cleanly_without_tunneling() {
        // 25-block-long Leviathan hull (z in -12..=12, x in -2..=2, y in 0..=4) oriented along Z,
        // resting 0.6 blocks clear of a vertical rock cliff at x >= 4.
        let start_pos = [0.4, -120.0, 0.0];
        let pose = SubGridPose::at(
            start_pos,
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 2.0, 0.5],
        );
        let mut sg = SubGrid::new(
            SubGridId(2),
            "minecraft:overworld",
            pose,
            [16, 16, 32],
            true,
            true,
        );
        for z in -12..=12 {
            for y in 0..=4 {
                for x in -2..=2 {
                    if z == -12 || z == 12 || y == 0 || y == 4 || x == -2 || x == 2 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);
        assert!(
            !sg.hull_corner_samples.is_empty(),
            "expected edge/corner samples on 25-block hull"
        );

        let cliff = CanyonWall { wall_x: 4 };
        let mut blocked_any = false;
        // Command continuous positive yaw (+Y rotation swings +Z bow toward +X cliff!).
        for _tick in 0..20 {
            sg.pose.vel = [0.0; 3];
            sg.pose.ang_vel = [0.0, 0.04, 0.0];
            let res = step_subgrid_world_contact(&mut sg, &cliff);
            if res.rotational_blocked {
                blocked_any = true;
            }
            // Invariant 1: ZERO exterior hull spheres or corners may penetrate x >= 4!
            for &sample in &sg.hull_samples {
                let w = sg.pose.local_to_world(sample);
                assert!(
                    w[0] + HULL_SPHERE_RADIUS <= 4.02,
                    "rotating bow sphere penetrated cliff: w={w:?}"
                );
            }
            for &corner in &sg.hull_corner_samples {
                let w = sg.pose.local_to_world(corner);
                assert!(w[0] <= 4.02, "rotating bow corner penetrated cliff: w={w:?}");
            }
            // Invariant 2: Rotation backoff MUST NOT violently teleport the ship's center sideways!
            let drift = len3(sub3(sg.pose.pos, start_pos));
            assert!(
                drift < 0.05,
                "rotational contact violently shifted hull center by {drift:.4} blocks!"
            );
        }
        assert!(blocked_any, "expected bow rotation to be blocked by cliff");

        // Now reverse steering away from the cliff (-Y yaw): rotation must succeed immediately!
        sg.pose.vel = [0.0; 3];
        sg.pose.ang_vel = [0.0, -0.04, 0.0];
        let away = step_subgrid_world_contact(&mut sg, &cliff);
        assert!(
            !away.rotational_blocked,
            "reversing yaw away from cliff should not be blocked!"
        );
    }

    #[test]
    fn submarine_slides_cleanly_through_tight_hull_width_canyon_without_freezing() {
        /// Narrow canyon with solid walls at `x < -3` and `x >= 2` (exact 5-block channel width
        /// matching hull `x in -2..=2` -> both walls graze at `HULL_SKIN` simultaneously!).
        struct NarrowChannel;
        impl SolidWorldQuery for NarrowChannel {
            fn is_solid_world(&self, b: [i32; 3]) -> bool {
                b[0] < -3 || b[0] >= 2
            }
        }
        let pose = SubGridPose {
            vel: [0.0, 0.0, 0.5],
            ..SubGridPose::at([0.0, -80.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.5, 2.0, 0.5])
        };
        let mut sg = SubGrid::new(
            SubGridId(3),
            "minecraft:overworld",
            pose,
            [16, 8, 16],
            true,
            true,
        );
        for x in -2..=2 {
            for y in 0..=3 {
                for z in -2..=2 {
                    if x == -2 || x == 2 || y == 0 || y == 3 || z == -2 || z == 2 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);

        for _ in 0..20 {
            let res = step_subgrid_world_contact(&mut sg, &NarrowChannel);
            assert!(
                !res.stuck,
                "grazing channel walls at skin distance must NOT freeze submarine"
            );
        }
        assert!(
            sg.pose.pos[2] > 9.5,
            "submarine froze in tight hull-width channel: z={}",
            sg.pose.pos[2]
        );
    }
}
