//! Oriented Bounding Box (OBB) broad-phase & 15-axis Separating Axis Theorem (SAT) tests
//! for 360-degree / 6-DOF movable voxel Sub-Grids.

use crate::subgrid::{add3, dot3, mat3_from_quat, mat3_mul_vec, scale3, sub3};

/// Oriented bounding box in world `f64` coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb {
    /// World-space box center.
    pub center: [f64; 3],
    /// Orthonormal column axes `[right, up, forward]` in world space.
    pub axes: [[f64; 3]; 3],
    /// Positive half-extents along each local axis.
    pub half_extents: [f64; 3],
}

impl Obb {
    /// Construct an OBB covering inclusive local block bounds `[local_min ..= local_max]`
    /// (i.e. continuous local volume `[local_min .. local_max + 1]`) under rigid pose `(pos, rot, pivot)`.
    pub fn from_pose_block_bounds(
        pos: [f64; 3],
        rot: [f64; 4],
        pivot: [f64; 3],
        local_min: [i32; 3],
        local_max: [i32; 3],
    ) -> Self {
        let local_center = [
            0.5 * (f64::from(local_min[0]) + f64::from(local_max[0]) + 1.0),
            0.5 * (f64::from(local_min[1]) + f64::from(local_max[1]) + 1.0),
            0.5 * (f64::from(local_min[2]) + f64::from(local_max[2]) + 1.0),
        ];
        let half_extents = [
            0.5 * (f64::from(local_max[0]) - f64::from(local_min[0]) + 1.0).max(0.0),
            0.5 * (f64::from(local_max[1]) - f64::from(local_min[1]) + 1.0).max(0.0),
            0.5 * (f64::from(local_max[2]) - f64::from(local_min[2]) + 1.0).max(0.0),
        ];
        let axes = mat3_from_quat(rot);
        let center = add3(pos, mat3_mul_vec(axes, sub3(local_center, pivot)));
        Self {
            center,
            axes,
            half_extents,
        }
    }

    /// Inflate half-extents uniformly by `margin` blocks (e.g. for raycast/broad-phase guard).
    #[inline]
    pub fn inflated(self, margin: f64) -> Self {
        Self {
            half_extents: [
                self.half_extents[0] + margin,
                self.half_extents[1] + margin,
                self.half_extents[2] + margin,
            ],
            ..self
        }
    }

    /// Bounding sphere `(center, radius)` enclosing the OBB.
    #[inline]
    pub fn bounding_sphere(&self) -> ([f64; 3], f64) {
        let r = (self.half_extents[0] * self.half_extents[0]
            + self.half_extents[1] * self.half_extents[1]
            + self.half_extents[2] * self.half_extents[2])
            .sqrt();
        (self.center, r)
    }

    /// Conservative world-space AABB `(min, max)` enclosing the OBB.
    pub fn world_aabb(&self) -> ([f64; 3], [f64; 3]) {
        let mut ext = [0.0f64; 3];
        for row in 0..3 {
            ext[row] = self.axes[0][row].abs() * self.half_extents[0]
                + self.axes[1][row].abs() * self.half_extents[1]
                + self.axes[2][row].abs() * self.half_extents[2];
        }
        (sub3(self.center, ext), add3(self.center, ext))
    }

    /// Full 15-axis Separating Axis Theorem (SAT) overlap test against a world AABB `[min, max]`.
    pub fn intersects_aabb(&self, min: [f64; 3], max: [f64; 3]) -> bool {
        let a_center = [
            0.5 * (min[0] + max[0]),
            0.5 * (min[1] + max[1]),
            0.5 * (min[2] + max[2]),
        ];
        let a_ext = [
            0.5 * (max[0] - min[0]),
            0.5 * (max[1] - min[1]),
            0.5 * (max[2] - min[2]),
        ];
        let t = sub3(self.center, a_center);
        let b = self.axes;
        let be = self.half_extents;
        const EPS: f64 = 1e-9;

        // Abs rotation matrix R[i][j] = |e_i . b_j| = |b[j][i]|
        let mut abs_r = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                abs_r[i][j] = b[j][i].abs() + EPS;
            }
        }

        // 1. World AABB axes e_0, e_1, e_2
        for i in 0..3 {
            let rb = be[0] * abs_r[i][0] + be[1] * abs_r[i][1] + be[2] * abs_r[i][2];
            if t[i].abs() > a_ext[i] + rb {
                return false;
            }
        }

        // 2. OBB local axes b_0, b_1, b_2
        for j in 0..3 {
            let proj_t = dot3(t, b[j]).abs();
            let ra = a_ext[0] * abs_r[0][j] + a_ext[1] * abs_r[1][j] + a_ext[2] * abs_r[2][j];
            if proj_t > ra + be[j] {
                return false;
            }
        }

        // 3. 9 cross-product axes e_i x b_j
        // e_0 x b_j = (0, -b[j][2], b[j][1])
        for j in 0..3 {
            let proj_t = (t[2] * b[j][1] - t[1] * b[j][2]).abs();
            let ra = a_ext[1] * abs_r[2][j] + a_ext[2] * abs_r[1][j];
            let rb = be[(j + 1) % 3] * abs_r[0][(j + 2) % 3]
                + be[(j + 2) % 3] * abs_r[0][(j + 1) % 3];
            if proj_t > ra + rb {
                return false;
            }
        }
        // e_1 x b_j = (b[j][2], 0, -b[j][0])
        for j in 0..3 {
            let proj_t = (t[0] * b[j][2] - t[2] * b[j][0]).abs();
            let ra = a_ext[0] * abs_r[2][j] + a_ext[2] * abs_r[0][j];
            let rb = be[(j + 1) % 3] * abs_r[1][(j + 2) % 3]
                + be[(j + 2) % 3] * abs_r[1][(j + 1) % 3];
            if proj_t > ra + rb {
                return false;
            }
        }
        // e_2 x b_j = (-b[j][1], b[j][0], 0)
        for j in 0..3 {
            let proj_t = (t[1] * b[j][0] - t[0] * b[j][1]).abs();
            let ra = a_ext[0] * abs_r[1][j] + a_ext[1] * abs_r[0][j];
            let rb = be[(j + 1) % 3] * abs_r[2][(j + 2) % 3]
                + be[(j + 2) % 3] * abs_r[2][(j + 1) % 3];
            if proj_t > ra + rb {
                return false;
            }
        }

        true
    }

    /// Slab intersection of directed line segment `start -> end` against this OBB.
    /// Returns `Some((t_enter, t_exit))` clamped to `[0.0, 1.0]` when overlapping.
    pub fn intersects_segment(&self, start: [f64; 3], end: [f64; 3]) -> Option<(f64, f64)> {
        let p0 = sub3(start, self.center);
        let d = sub3(end, start);
        let mut t_min = 0.0f64;
        let mut t_max = 1.0f64;
        for i in 0..3 {
            let e = dot3(self.axes[i], p0);
            let f = dot3(self.axes[i], d);
            let h = self.half_extents[i];
            if f.abs() > 1e-12 {
                let mut t1 = (-h - e) / f;
                let mut t2 = (h - e) / f;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            } else if e < -h || e > h {
                return None;
            }
        }
        Some((t_min, t_max))
    }

    /// Point containment check in OBB local frame.
    #[inline]
    pub fn contains_point(&self, point: [f64; 3]) -> bool {
        let p = sub3(point, self.center);
        for i in 0..3 {
            if dot3(p, self.axes[i]).abs() > self.half_extents[i] {
                return false;
            }
        }
        true
    }

    /// World-space point on a segment at parameter `t`.
    #[inline]
    pub fn segment_point(start: [f64; 3], end: [f64; 3], t: f64) -> [f64; 3] {
        add3(start, scale3(sub3(end, start), t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subgrid::quat_from_yaw_pitch_roll_deg;

    #[test]
    fn rotated_obb_sat_rejects_corner_false_positives_and_hits_hull() {
        let rot = quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0);
        let obb = Obb::from_pose_block_bounds([0.0, 100.0, 0.0], rot, [0.5, 4.0, 0.5], [-12, 0, -4], [12, 8, 4]);
        // Inside center -> overlaps.
        assert!(obb.intersects_aabb([-0.3, 99.5, -0.3], [0.3, 101.3, 0.3]));
        // Inside world AABB corner, but outside the rotated 37.4-deg hull -> SAT rejects!
        let (wmin, wmax) = obb.world_aabb();
        let corner_min = [wmin[0], wmax[1] - 0.5, wmin[2]];
        let corner_max = [wmin[0] + 0.5, wmax[1], wmin[2] + 0.5];
        assert!(!obb.intersects_aabb(corner_min, corner_max));
        // Ray piercing center hits; ray far off misses.
        assert!(obb.intersects_segment([0.0, 100.0, -30.0], [0.0, 100.0, 30.0]).is_some());
        assert!(obb.intersects_segment([0.0, 130.0, -30.0], [0.0, 130.0, 30.0]).is_none());
    }
}
