//! 360-degree / 6-DOF movable voxel Sub-Grid math primitives, camera-relative `f64 -> f32`
//! transform builders, and the compact 3D `DryMask` bitset for watertight ocean suppression.
//!
//! All rigid-body world translations are evaluated in `f64` and subtracted against the `f64`
//! camera position BEFORE narrowing to `f32`, preserving sub-millimetre precision at
//! `x = +-100_000, y = -4096`.

/// Opaque unique identifier for a movable voxel [`SubGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SubGridId(pub u64);

impl SubGridId {
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Hard engine cap per axis for a single SubGrid (`64 x 32 x 64` blocks).
pub const MAX_SUBGRID_EXTENTS: [u32; 3] = [64, 32, 64];

/// Maximum simultaneous SubGrid dry volumes bound to the GPU water-suppression buffer.
pub const MAX_GPU_DRY_VOLUMES: usize = 16;

/// Outward dilation epsilon (`1 / 1024` block, ~1 mm) matching `terrain.wgsl::world_water_suppressed`.
pub const DRY_MASK_EPSILON: f64 = 1.0 / 1024.0;

/// Double-precision 6-DOF rigid-body pose with previous-tick state for smooth render interpolation.
///
/// A local point `l` maps to world space as:
/// `world(l) = pos + R(rot) * (l - pivot)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubGridPose {
    pub pos: [f64; 3],
    pub prev_pos: [f64; 3],
    /// Unit quaternion `[x, y, z, w]` (invariant: `||rot|| == 1.0`).
    pub rot: [f64; 4],
    pub prev_rot: [f64; 4],
    /// Linear velocity (blocks per 20 Hz tick).
    pub vel: [f64; 3],
    /// World-space angular velocity vector (radians per 20 Hz tick; axis * angle).
    pub ang_vel: [f64; 3],
    /// Local-space pivot / center of rotation (e.g. `[0.5, 4.0, 0.5]` for 25x9x9 Leviathan).
    pub pivot: [f64; 3],
}

impl Default for SubGridPose {
    fn default() -> Self {
        Self::identity([0.0; 3], [0.0; 3])
    }
}

impl SubGridPose {
    /// Stationary pose at `pos` with identity orientation and local `pivot`.
    #[inline]
    pub const fn identity(pos: [f64; 3], pivot: [f64; 3]) -> Self {
        Self {
            pos,
            prev_pos: pos,
            rot: [0.0, 0.0, 0.0, 1.0],
            prev_rot: [0.0, 0.0, 0.0, 1.0],
            vel: [0.0; 3],
            ang_vel: [0.0; 3],
            pivot,
        }
    }

    /// Stationary pose with explicit normalized orientation.
    #[inline]
    pub fn at(pos: [f64; 3], rot: [f64; 4], pivot: [f64; 3]) -> Self {
        let rot = quat_normalize(rot);
        Self {
            pos,
            prev_pos: pos,
            rot,
            prev_rot: rot,
            vel: [0.0; 3],
            ang_vel: [0.0; 3],
            pivot,
        }
    }

    /// Snapshot current pose into `prev_pos` / `prev_rot` before a tick step.
    #[inline]
    pub fn snapshot_prev(&mut self) {
        self.prev_pos = self.pos;
        self.prev_rot = self.rot;
    }

    /// Snap pose immediately (sets both current and previous state so interpolation has no smear).
    #[inline]
    pub fn snap(&mut self, pos: [f64; 3], rot: [f64; 4]) {
        let rot = quat_normalize(rot);
        self.pos = pos;
        self.prev_pos = pos;
        self.rot = rot;
        self.prev_rot = rot;
    }

    /// Update current target pose for the new tick while keeping previous tick pose for interpolation.
    #[inline]
    pub fn set_target(&mut self, pos: [f64; 3], rot: [f64; 4]) {
        self.prev_pos = self.pos;
        self.prev_rot = self.rot;
        self.pos = pos;
        self.rot = quat_normalize(rot);
    }

    /// Integrate one 20 Hz tick from `vel` and `ang_vel` (snapshots `prev_pos` / `prev_rot` first).
    pub fn integrate_tick(&mut self) {
        self.snapshot_prev();
        self.pos = [
            self.pos[0] + self.vel[0],
            self.pos[1] + self.vel[1],
            self.pos[2] + self.vel[2],
        ];
        let dq = quat_from_rotvec(self.ang_vel);
        self.rot = quat_normalize(quat_mul(dq, self.rot));
    }

    /// Interpolated `(P_alpha, R_alpha)` at partial tick `alpha in [0.0, 1.0]`.
    #[inline]
    pub fn interpolated(&self, alpha: f64) -> ([f64; 3], [f64; 4]) {
        let a = alpha.clamp(0.0, 1.0);
        let p = [
            self.prev_pos[0] + (self.pos[0] - self.prev_pos[0]) * a,
            self.prev_pos[1] + (self.pos[1] - self.prev_pos[1]) * a,
            self.prev_pos[2] + (self.pos[2] - self.prev_pos[2]) * a,
        ];
        let q = slerp_shortest(self.prev_rot, self.rot, a);
        (p, q)
    }

    /// Transform local coordinates to authoritative world coordinates.
    #[inline]
    pub fn local_to_world(&self, local: [f64; 3]) -> [f64; 3] {
        local_to_world_at(self.pos, self.rot, self.pivot, local)
    }

    /// Transform authoritative world coordinates to local coordinates.
    #[inline]
    pub fn world_to_local(&self, world: [f64; 3]) -> [f64; 3] {
        world_to_local_at(self.pos, self.rot, self.pivot, world)
    }

    /// Transform local coordinates using interpolated `(P_alpha, R_alpha)`.
    #[inline]
    pub fn local_to_world_interpolated(&self, alpha: f64, local: [f64; 3]) -> [f64; 3] {
        let (p, q) = self.interpolated(alpha);
        local_to_world_at(p, q, self.pivot, local)
    }

    /// Transform world coordinates using interpolated `(P_alpha, R_alpha)`.
    #[inline]
    pub fn world_to_local_interpolated(&self, alpha: f64, world: [f64; 3]) -> [f64; 3] {
        let (p, q) = self.interpolated(alpha);
        world_to_local_at(p, q, self.pivot, world)
    }

    /// Rigid-body world velocity at a world-space point: `vel + ang_vel x (world_point - pos)`.
    #[inline]
    pub fn point_velocity(&self, world_point: [f64; 3]) -> [f64; 3] {
        let r = sub3(world_point, self.pos);
        add3(self.vel, cross3(self.ang_vel, r))
    }

    /// World-up yaw delta in degrees carried between `prev_rot` and `rot`.
    #[inline]
    pub fn tick_delta_yaw_deg(&self) -> f64 {
        let dq = quat_mul(self.rot, quat_conj(self.prev_rot));
        world_up_yaw_deg(dq)
    }

    /// Camera-relative column-major `4x4` `f32` model matrix for a local `16^3` section whose
    /// local origin is `section_origin = [sx * 16, sy * 16, sz * 16]`.
    ///
    /// Computes `t_sec = (P_alpha - camera) + R_alpha * (section_origin - pivot)` in `f64`
    /// before narrowing to `f32` so world coordinates at `+-100_000` cancel cleanly.
    pub fn section_model_cam_rel(
        &self,
        alpha: f64,
        camera: [f64; 3],
        section_origin: [f64; 3],
    ) -> [[f32; 4]; 4] {
        let (p_a, r_a) = self.interpolated(alpha);
        let m = mat3_from_quat(r_a);
        let rel_origin = sub3(section_origin, self.pivot);
        let rot_origin = mat3_mul_vec(m, rel_origin);
        let t = add3(sub3(p_a, camera), rot_origin);
        mat4_from_mat3_translation(m, t)
    }

    /// Camera-relative column-major `4x4` `f32` model matrix mapping SubGrid-local coordinates
    /// directly to camera-relative world coordinates (e.g. rotated wireframe outline edges).
    pub fn volume_model_cam_rel(&self, alpha: f64, camera: [f64; 3]) -> [[f32; 4]; 4] {
        self.section_model_cam_rel(alpha, camera, [0.0; 3])
    }

    /// Camera-relative column-major `4x4` `f32` inverse matrix mapping camera-relative world
    /// coordinates `p_cam` back into SubGrid-local coordinates for GPU `DryMask` sampling.
    ///
    /// `t_vol = (P_alpha - camera) - R_alpha * pivot` in `f64`,
    /// `Minv_vol = [ R_alpha^T | -R_alpha^T * t_vol ]`.
    pub fn volume_inv_model_cam_rel(&self, alpha: f64, camera: [f64; 3]) -> [[f32; 4]; 4] {
        let (p_a, r_a) = self.interpolated(alpha);
        let m = mat3_from_quat(r_a);
        let mt = mat3_transpose(m);
        let t_vol = sub3(sub3(p_a, camera), mat3_mul_vec(m, self.pivot));
        let inv_t = neg3(mat3_mul_vec(mt, t_vol));
        mat4_from_mat3_translation(mt, inv_t)
    }
}

/// Compact 3D per-cell watertight suppression bitset (`bit 1 = suppresses Overworld water`).
///
/// For a `25 x 9 x 9` Leviathan (`2,025` cells), `words` is only `64` `u32`s (`256` bytes!).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DryMask {
    pub local_min: [i32; 3],
    pub dims: [u32; 3],
    pub words: Vec<u32>,
}

impl DryMask {
    /// Empty mask covering zero cells.
    pub const fn empty() -> Self {
        Self {
            local_min: [0; 3],
            dims: [0; 3],
            words: Vec::new(),
        }
    }

    /// Zero-initialized mask covering `[local_min .. local_min + dims)`.
    pub fn new(local_min: [i32; 3], dims: [u32; 3]) -> Self {
        let cells = (dims[0] as usize)
            .saturating_mul(dims[1] as usize)
            .saturating_mul(dims[2] as usize);
        Self {
            local_min,
            dims,
            words: vec![0u32; cells.div_ceil(32)],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dims[0] == 0 || self.dims[1] == 0 || self.dims[2] == 0 || self.words.is_empty()
    }

    /// Total cell count (`dims.x * dims.y * dims.z`).
    #[inline]
    pub fn cell_count(&self) -> usize {
        (self.dims[0] as usize)
            .saturating_mul(self.dims[1] as usize)
            .saturating_mul(self.dims[2] as usize)
    }

    #[inline]
    fn index(&self, local: [i32; 3]) -> Option<usize> {
        let dx = local[0].checked_sub(self.local_min[0])?;
        let dy = local[1].checked_sub(self.local_min[1])?;
        let dz = local[2].checked_sub(self.local_min[2])?;
        if dx < 0 || dy < 0 || dz < 0 {
            return None;
        }
        let (ux, uy, uz) = (dx as u32, dy as u32, dz as u32);
        if ux >= self.dims[0] || uy >= self.dims[1] || uz >= self.dims[2] {
            return None;
        }
        Some(((uz as usize) * (self.dims[1] as usize) + (uy as usize)) * (self.dims[0] as usize) + (ux as usize))
    }

    /// Whether cell `local` is marked dry (`true` = suppress external world water).
    #[inline]
    pub fn get(&self, local: [i32; 3]) -> bool {
        let Some(idx) = self.index(local) else {
            return false;
        };
        let word = self.words.get(idx >> 5).copied().unwrap_or(0);
        ((word >> (idx & 31)) & 1) != 0
    }

    /// Set cell `local` dry bit; returns `false` if outside bounds.
    #[inline]
    pub fn set(&mut self, local: [i32; 3], dry: bool) -> bool {
        let Some(idx) = self.index(local) else {
            return false;
        };
        let bit = 1u32 << (idx & 31);
        if dry {
            self.words[idx >> 5] |= bit;
        } else {
            self.words[idx >> 5] &= !bit;
        }
        true
    }

    /// Number of cells marked dry.
    pub fn dry_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Exact CPU mirror of `terrain.wgsl::world_water_suppressed` with outward dilation `eps`.
    pub fn contains_point_dilated(&self, p_local: [f64; 3], eps: f64) -> bool {
        if self.is_empty() {
            return false;
        }
        let c = [
            p_local[0].floor() as i32,
            p_local[1].floor() as i32,
            p_local[2].floor() as i32,
        ];
        if self.get(c) {
            return true;
        }
        let f = [
            p_local[0] - c[0] as f64,
            p_local[1] - c[1] as f64,
            p_local[2] - c[2] as f64,
        ];
        let lo = [
            if f[0] < eps { -1 } else { 0 },
            if f[1] < eps { -1 } else { 0 },
            if f[2] < eps { -1 } else { 0 },
        ];
        let hi = [
            if f[0] > 1.0 - eps { 1 } else { 0 },
            if f[1] > 1.0 - eps { 1 } else { 0 },
            if f[2] > 1.0 - eps { 1 } else { 0 },
        ];
        if lo == [0; 3] && hi == [0; 3] {
            return false;
        }
        for k in 1u32..8 {
            let o = [
                if (k & 1) != 0 { hi[0] } else { lo[0] },
                if (k & 2) != 0 { hi[1] } else { lo[1] },
                if (k & 4) != 0 { hi[2] } else { lo[2] },
            ];
            if o != [0; 3] && self.get([c[0] + o[0], c[1] + o[1], c[2] + o[2]]) {
                return true;
            }
        }
        false
    }

    /// Serialize `words` as little-endian bytes for network sync.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Reconstruct from `local_min`, `dims`, and little-endian byte payload.
    pub fn from_le_bytes(local_min: [i32; 3], dims: [u32; 3], bytes: &[u8]) -> Option<Self> {
        let expected_words = (dims[0] as usize)
            .checked_mul(dims[1] as usize)?
            .checked_mul(dims[2] as usize)?
            .div_ceil(32);
        if bytes.len() != expected_words * 4 {
            return None;
        }
        let mut words = Vec::with_capacity(expected_words);
        for chunk in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(Self {
            local_min,
            dims,
            words,
        })
    }
}

// ---- Quaternion & 3x3 / 4x4 f64 linear algebra helpers ----

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn neg3(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-24 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
pub fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline]
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Rotate vector `v` by unit quaternion `q`: `q * (v, 0) * conj(q)`.
#[inline]
pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    let t = scale3(cross3(u, v), 2.0);
    add3(add3(v, scale3(t, w)), cross3(u, t))
}

/// Rotate vector `v` by inverse (conjugate) of unit quaternion `q`.
#[inline]
pub fn quat_inv_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    quat_rotate(quat_conj(q), v)
}

/// Build unit quaternion from axis (normalized internally) and angle in radians.
#[inline]
pub fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let n2 = dot3(axis, axis);
    if !n2.is_finite() || n2 <= 1e-24 || !angle_rad.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / n2.sqrt();
    let half = 0.5 * angle_rad;
    let s = half.sin();
    quat_normalize([axis[0] * inv * s, axis[1] * inv * s, axis[2] * inv * s, half.cos()])
}

/// Exponential map from rotation vector `w = axis * angle` (rad) to unit quaternion.
#[inline]
pub fn quat_from_rotvec(w: [f64; 3]) -> [f64; 4] {
    let angle = dot3(w, w).sqrt();
    if !angle.is_finite() || angle <= 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let half = 0.5 * angle;
    let s = half.sin() / angle;
    quat_normalize([w[0] * s, w[1] * s, w[2] * s, half.cos()])
}

/// Build unit quaternion from intrinsic Y (yaw) -> X (pitch) -> Z (roll) angles in degrees.
///
/// Matches Minecraft's right-handed coordinate convention (`+Y` up, yaw rotates around `+Y`).
pub fn quat_from_yaw_pitch_roll_deg(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> [f64; 4] {
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], yaw_deg.to_radians());
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], pitch_deg.to_radians());
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], roll_deg.to_radians());
    quat_normalize(quat_mul(quat_mul(qy, qx), qz))
}

/// Shortest-arc spherical linear interpolation between unit quaternions `a` and `b`.
pub fn slerp_shortest(a: [f64; 4], mut b: [f64; 4], alpha: f64) -> [f64; 4] {
    let mut d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if d < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
        d = -d;
    }
    if d > 0.9995 {
        return quat_normalize([
            a[0] + (b[0] - a[0]) * alpha,
            a[1] + (b[1] - a[1]) * alpha,
            a[2] + (b[2] - a[2]) * alpha,
            a[3] + (b[3] - a[3]) * alpha,
        ]);
    }
    let theta = d.clamp(-1.0, 1.0).acos();
    let sin_t = theta.sin();
    let w0 = ((1.0 - alpha) * theta).sin() / sin_t;
    let w1 = (alpha * theta).sin() / sin_t;
    quat_normalize([
        a[0] * w0 + b[0] * w1,
        a[1] * w0 + b[1] * w1,
        a[2] * w0 + b[2] * w1,
        a[3] * w0 + b[3] * w1,
    ])
}

/// Extract world-up yaw rotation (degrees, matching Minecraft's `-sin(yaw)` / `+cos(yaw)` facing)
/// from delta quaternion `dq = rot * conj(prev_rot)`.
pub fn world_up_yaw_deg(dq: [f64; 4]) -> f64 {
    // Rotate world +Z forward vector and project onto XZ plane.
    let fwd = quat_rotate(dq, [0.0, 0.0, 1.0]);
    let horiz_sq = fwd[0] * fwd[0] + fwd[2] * fwd[2];
    if horiz_sq < 1e-12 {
        return 0.0;
    }
    // Positive Minecraft yaw rotates +Z toward -X (`x = -sin(yaw), z = cos(yaw)`).
    (-fwd[0]).atan2(fwd[2]).to_degrees()
}

/// Column-major 3x3 rotation matrix (`cols[col][row]`) from unit quaternion `q`.
#[inline]
pub fn mat3_from_quat(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = quat_normalize(q);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)],
        [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)],
        [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline]
pub fn mat3_transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
pub fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn mat4_from_mat3_translation(m: [[f64; 3]; 3], t: [f64; 3]) -> [[f32; 4]; 4] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32, 0.0],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32, 0.0],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32, 0.0],
        [t[0] as f32, t[1] as f32, t[2] as f32, 1.0],
    ]
}

#[inline]
pub fn local_to_world_at(
    pos: [f64; 3],
    rot: [f64; 4],
    pivot: [f64; 3],
    local: [f64; 3],
) -> [f64; 3] {
    add3(pos, quat_rotate(rot, sub3(local, pivot)))
}

#[inline]
pub fn world_to_local_at(
    pos: [f64; 3],
    rot: [f64; 4],
    pivot: [f64; 3],
    world: [f64; 3],
) -> [f64; 3] {
    add3(quat_inv_rotate(rot, sub3(world, pos)), pivot)
}

/// Pack a unit quaternion using smallest-three encoding into `(largest_idx: u8, [i16; 3])` (7 bytes).
/// Max angular error is `< 0.004 deg` (well below the 0.01 deg budget).
pub fn pack_quat_smallest_three(q: [f64; 4]) -> (u8, [i16; 3]) {
    let q = quat_normalize(q);
    let mut best = 0usize;
    let mut best_abs = q[0].abs();
    for i in 1..4 {
        if q[i].abs() > best_abs {
            best_abs = q[i].abs();
            best = i;
        }
    }
    let sign = if q[best] < 0.0 { -1.0 } else { 1.0 };
    const SCALE: f64 = 32767.0 * std::f64::consts::SQRT_2;
    let mut out = [0i16; 3];
    let mut k = 0;
    for i in 0..4 {
        if i == best {
            continue;
        }
        let v = (q[i] * sign * SCALE).round().clamp(-32767.0, 32767.0);
        out[k] = v as i16;
        k += 1;
    }
    (best as u8, out)
}

/// Unpack a smallest-three encoded unit quaternion.
pub fn unpack_quat_smallest_three(largest_idx: u8, comps: [i16; 3]) -> Option<[f64; 4]> {
    if largest_idx >= 4 {
        return None;
    }
    const INV_SCALE: f64 = 1.0 / (32767.0 * std::f64::consts::SQRT_2);
    let mut q = [0.0f64; 4];
    let mut sum_sq = 0.0f64;
    let mut k = 0;
    for i in 0..4 {
        if i == largest_idx as usize {
            continue;
        }
        let v = f64::from(comps[k]) * INV_SCALE;
        q[i] = v;
        sum_sq += v * v;
        k += 1;
    }
    q[largest_idx as usize] = (1.0 - sum_sq).max(0.0).sqrt();
    Some(quat_normalize(q))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mul_mat4_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
        [
            m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
            m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
            m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
        ]
    }

    #[test]
    fn slerp_shortest_handles_antipodal_sign_flip() {
        let a = quat_from_yaw_pitch_roll_deg(10.0, 5.0, 0.0);
        let b = quat_from_yaw_pitch_roll_deg(20.0, 5.0, 0.0);
        let b_neg = [-b[0], -b[1], -b[2], -b[3]];
        let mid_pos = slerp_shortest(a, b, 0.5);
        let mid_neg = slerp_shortest(a, b_neg, 0.5);
        let dot = mid_pos[0] * mid_neg[0]
            + mid_pos[1] * mid_neg[1]
            + mid_pos[2] * mid_neg[2]
            + mid_pos[3] * mid_neg[3];
        assert!(dot.abs() > 0.999_999_9, "antipodal slerp diverged: dot={dot}");
        let expected = quat_from_yaw_pitch_roll_deg(15.0, 5.0, 0.0);
        let v1 = quat_rotate(mid_neg, [1.0, 2.0, 3.0]);
        let v2 = quat_rotate(expected, [1.0, 2.0, 3.0]);
        for i in 0..3 {
            assert!((v1[i] - v2[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn camera_relative_matrices_preserve_sub_millimetre_precision_at_100k_and_minus_4096() {
        let pos = [100_000.0, -4096.0, -100_000.0];
        let pivot = [0.5, 4.0, 0.5];
        let rot = quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0);
        let pose = SubGridPose::at(pos, rot, pivot);
        let camera = [100_004.25, -4093.5, -99_996.75];
        let section_origin = [-16.0, 0.0, -16.0];

        let m_sec = pose.section_model_cam_rel(0.5, camera, section_origin);
        let minv_vol = pose.volume_inv_model_cam_rel(0.5, camera);

        for sample in [
            [4.25f64, 2.5, 11.75],
            [15.99, 8.0, 15.99],
            [0.01, 0.01, 0.01],
        ] {
            let local = add3(section_origin, sample);
            let world_exact = pose.local_to_world(local);
            let cam_rel_exact = sub3(world_exact, camera);
            let cam_rel_gpu = mul_mat4_point(m_sec, [sample[0] as f32, sample[1] as f32, sample[2] as f32]);
            for i in 0..3 {
                assert!(
                    (f64::from(cam_rel_gpu[i]) - cam_rel_exact[i]).abs() < 1e-4,
                    "M_sec precision drift on axis {i}: gpu={} exact={}",
                    cam_rel_gpu[i],
                    cam_rel_exact[i]
                );
            }
            let local_back = mul_mat4_point(minv_vol, cam_rel_gpu);
            for i in 0..3 {
                assert!(
                    (f64::from(local_back[i]) - local[i]).abs() < 1e-4,
                    "Minv_vol round-trip drift on axis {i}: back={} want={}",
                    local_back[i],
                    local[i]
                );
            }
        }
    }

    #[test]
    fn dry_mask_256_bytes_and_outward_dilation() {
        let mut mask = DryMask::new([-12, 0, -4], [25, 9, 9]);
        assert_eq!(mask.words.len() * 4, 256);
        assert!(mask.set([0, 4, 0], true));
        assert!(mask.get([0, 4, 0]));
        assert!(!mask.get([1, 4, 0]));
        // Just outside the +X face within eps = 1/1024 -> suppressed.
        assert!(mask.contains_point_dilated([1.0 + 0.0004, 4.5, 0.5], DRY_MASK_EPSILON));
        // Clearly outside (+0.01) -> not suppressed.
        assert!(!mask.contains_point_dilated([1.01, 4.5, 0.5], DRY_MASK_EPSILON));
        // Round-trip bytes.
        let bytes = mask.to_le_bytes();
        let decoded = DryMask::from_le_bytes(mask.local_min, mask.dims, &bytes).unwrap();
        assert_eq!(decoded, mask);
    }

    #[test]
    fn smallest_three_quaternion_error_below_one_hundredth_degree() {
        for &(yaw, pitch, roll) in &[
            (0.0, 0.0, 0.0),
            (37.4, 12.0, 0.0),
            (95.0, -12.0, 4.5),
            (180.0, 0.0, 0.0),
            (-142.7, 25.0, -18.0),
        ] {
            let q = quat_from_yaw_pitch_roll_deg(yaw, pitch, roll);
            let (idx, comps) = pack_quat_smallest_three(q);
            let q2 = unpack_quat_smallest_three(idx, comps).unwrap();
            let dot = (q[0] * q2[0] + q[1] * q2[1] + q[2] * q2[2] + q[3] * q2[3])
                .abs()
                .clamp(0.0, 1.0);
            let angle_err_deg = 2.0 * dot.acos().to_degrees();
            assert!(
                angle_err_deg < 0.01,
                "pack error {angle_err_deg} deg for ({yaw},{pitch},{roll})"
            );
        }
    }
}
