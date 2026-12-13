//! Movable 360-degree / 6-DOF voxel Sub-Grids (`LevelRef::create_subgrid` / [`SubGridRef`]).
//!
//! A Sub-Grid is a watertight, arbitrarily oriented voxel volume (up to `64 x 32 x 64` blocks)
//! that glides and rotates smoothly in world space without mutating Overworld terrain chunks.
use crate::Vec3;

/// Opaque identifier of a movable voxel Sub-Grid within a level.
///
/// Returned inside [`crate::SubGridRef`] from `LevelRef::create_subgrid`. Numbers start at 1 and
/// are never reused while the game runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
// exhaustive: its field is private, so mods cannot build or destructure it
#[derive(horizon_mod_api_macros::Wire)]
pub struct SubGridId {
    pub(crate) id: u64,
}

impl SubGridId {
    /// Construct from a raw engine id. For the game.
    // hidden: a game-side helper, not part of the mod surface
    #[doc(hidden)]
    pub fn from_raw(id: u64) -> Self {
        Self { id }
    }
    /// The raw engine id. For the game.
    // hidden: a game-side helper, not part of the mod surface
    #[doc(hidden)]
    pub fn raw(self) -> u64 {
        self.id
    }
}

/// Creation specification for `LevelRef::create_subgrid`.
///
/// Built with a struct literal ending in `..SubGridSpec::default()`.
#[derive(Clone, Copy, Debug, PartialEq)]
// exhaustive: creation parameters of a movable voxel sub-grid; mods build it with a literal
#[derive(horizon_mod_api_macros::Wire)]
pub struct SubGridSpec {
    /// Initial world-space position of the Sub-Grid pivot.
    pub origin: Vec3,
    /// Initial unit quaternion `[x, y, z, w]` (default identity `[0, 0, 0, 1]`).
    pub rot: [f64; 4],
    /// Local-space pivot / center of rotation in Sub-Grid coordinates.
    pub pivot: Vec3,
    /// Maximum local bounding extents `[x, y, z]` (hard engine cap `[64, 32, 64]`).
    pub max_extents: [u32; 3],
    /// When `true`, computes the 3D exterior flood-fill `DryMask` to suppress Overworld water inside sealed hulls.
    pub watertight: bool,
    /// When `true`, sweeps the Sub-Grid's exterior hull against solid Overworld terrain.
    pub collide_world: bool,
}

impl Default for SubGridSpec {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            rot: [0.0, 0.0, 0.0, 1.0],
            pivot: Vec3::ZERO,
            max_extents: [32, 16, 32],
            watertight: true,
            collide_world: true,
        }
    }
}

/// Snapshot of a movable Sub-Grid's 6-DOF rigid-body pose and velocities.
#[derive(Clone, Copy, Debug, PartialEq)]
// exhaustive: authoritative rigid-body pose returned by `SubGridRef::pose`
#[derive(horizon_mod_api_macros::Wire)]
pub struct SubGridPose {
    /// Current world-space position of the pivot.
    pub pos: Vec3,
    /// Current unit quaternion `[x, y, z, w]`.
    pub rot: [f64; 4],
    /// Current linear velocity in blocks per 20 Hz tick.
    pub vel: Vec3,
    /// Current world-space angular velocity vector in radians per 20 Hz tick.
    pub ang_vel: Vec3,
    /// Local-space center of rotation.
    pub pivot: Vec3,
}

impl Default for SubGridPose {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            rot: [0.0, 0.0, 0.0, 1.0],
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            pivot: Vec3::ZERO,
        }
    }
}

/// Why a movable Sub-Grid creation or mutation was refused without changing world state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum SubGridError {
    /// The level or Sub-Grid handle belongs to a closed or earlier world epoch.
    Stale,
    /// The operation is only available on a server level.
    Unavailable,
    /// The referenced Sub-Grid no longer exists in this level.
    NotFound,
    /// One or more position, velocity, pivot, or quaternion components were NaN or infinite.
    NotFinite,
    /// The quaternion had near-zero norm and could not be normalized.
    BadRotation,
    /// Requested `max_extents` contained a zero axis or exceeded the engine cap `[64, 32, 64]`.
    BadExtents {
        /// Hard per-axis maximum extents allowed by the engine.
        max: [u32; 3],
    },
    /// The local block coordinate would grow the Sub-Grid past its configured `max_extents`.
    OutOfBounds,
    /// The supplied [`crate::BlockState`] could not be resolved in the active block registry.
    InvalidBlockState,
    /// The target [`crate::EntityRef`] is stale, missing, or belongs to a different level.
    InvalidEntity,
    /// The level already holds the maximum number of active Sub-Grids (`64`).
    LevelFull {
        /// Maximum simultaneous Sub-Grids per level.
        limit: u32,
    },
    /// The monotonic id space is exhausted.
    NoIdsLeft,
}

impl crate::NoBackend for SubGridError {
    fn no_backend() -> Self {
        Self::Unavailable
    }
}

impl From<crate::LevelReadError> for SubGridError {
    fn from(error: crate::LevelReadError) -> Self {
        match error {
            crate::LevelReadError::Stale => Self::Stale,
            crate::LevelReadError::Unavailable => Self::Unavailable,
        }
    }
}

impl From<crate::BlockStateError> for SubGridError {
    fn from(error: crate::BlockStateError) -> Self {
        match error {
            crate::BlockStateError::Unavailable => Self::Unavailable,
            _ => Self::InvalidBlockState,
        }
    }
}
