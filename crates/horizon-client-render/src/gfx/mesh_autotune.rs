//! Triton-style device/cache-aware mesh shader autotuner.
//!
//! Prunes `(slice_quads, workgroup_size, primitive_cull)` candidates against hardware
//! limits and LDS budget, runs a one-time on-device `TIMESTAMP_QUERY` micro-benchmark
//! (~1-2 s) on a synthetic multi-distance packed meshlet fixture using `PipelineCache`
//! when offered, and atomically persists the winning profile under
//! `<game_home>/cache/mesh-shader-tune.json` keyed by SHA-256 of adapter/driver/shader
//! revision.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Shared wall-clock deadline for optional startup calibration (submissions + readbacks).
const CALIBRATION_TIMEOUT: Duration = Duration::from_secs(10);

/// Environment variable overriding autotuner behavior:
/// - unset / `"auto"`: load cached profile or calibrate on cache miss
/// - `"default"`: skip calibration and use analytical default
/// - `"rebench"`: ignore cached profile, recalibrate, and overwrite cache
/// - `"<slice_quads>,<wg_size>,<cull|nocull>"`: force a specific config (e.g. `"8,16,cull"` or
///   `"16,32,nocull"`; requires `slice_quads <= wg_size <= 2 * slice_quads`)
pub const TUNE_ENV_VAR: &str = "HORIZON_MESH_TUNE";

/// Bump whenever mesh shader WGSL or autotuner parameter semantics change so stale
/// cached profiles automatically recalibrate.
pub const SHADER_REVISION: &str = "slice-c-v1";

/// Profile JSON schema version.
pub const PROFILE_VERSION: u32 = 1;

/// Estimated per-vertex LDS footprint of `TerrainWire` in `terrain_mesh.wgsl` (bytes).
const TERRAIN_WIRE_BYTES: u32 = 96;

/// Estimated per-primitive LDS footprint of `MeshPrimitive` (indices + cull flag, bytes).
const MESH_PRIMITIVE_BYTES: u32 = 16;

/// Fixed overhead of `TerrainMeshOutput` counts/padding in LDS (bytes).
const MESH_OUTPUT_HEADER_BYTES: u32 = 16;

/// Tunable direct mesh shader shape and primitive-culling toggle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshTuneConfig {
    /// Quads emitted per mesh workgroup (`8`, `16`, or `32`).
    pub slice_quads: u32,
    /// Mesh workgroup size (`16`, `32`, or `64`, with `slice_quads <= workgroup_size <= 2 * slice_quads`).
    pub workgroup_size: u32,
    /// Enable `@builtin(cull_primitive)` conservative frustum/backface/sub-pixel culling.
    pub primitive_cull: bool,
}

impl Default for MeshTuneConfig {
    fn default() -> Self {
        Self {
            slice_quads: 16,
            workgroup_size: 32,
            primitive_cull: false,
        }
    }
}

impl MeshTuneConfig {
    /// Creates a wave-aligned config for `slice_quads` (`8`, `16`, or `32`) with primitive
    /// culling disabled until measured beneficial or explicitly requested.
    pub const fn new(slice_quads: u32) -> Self {
        let (sq, wg) = if slice_quads <= 8 {
            (8, 16)
        } else if slice_quads <= 16 {
            (16, 32)
        } else {
            (32, 64)
        };
        Self {
            slice_quads: sq,
            workgroup_size: wg,
            primitive_cull: false,
        }
    }

    /// Creates a config with explicit `(slice_quads, workgroup_size, primitive_cull)`.
    pub const fn with_params(slice_quads: u32, workgroup_size: u32, primitive_cull: bool) -> Self {
        Self {
            slice_quads,
            workgroup_size,
            primitive_cull,
        }
    }

    /// Returns `true` when the parameter tuple is structurally valid for `terrain_mesh.wgsl`.
    /// Enforces `slice_quads <= workgroup_size <= max_primitives()` so every hardware driver
    /// (including AMD RDNA2 NGG `VK_EXT_mesh_shader`) has at least one primitive slot per lane.
    pub const fn is_valid(self) -> bool {
        let valid_sq = matches!(self.slice_quads, 8 | 16 | 32);
        let valid_wg = matches!(self.workgroup_size, 16 | 32 | 64);
        if !valid_sq || !valid_wg {
            return false;
        }
        self.workgroup_size >= self.slice_quads && self.workgroup_size <= self.max_primitives()
    }

    /// Number of shader lanes cooperating on each quad (`1`, `2`, or `4`).
    #[allow(dead_code)]
    pub const fn lanes_per_quad(self) -> u32 {
        let lpq = self.workgroup_size / self.slice_quads;
        if lpq == 0 {
            1
        } else if lpq > 4 {
            4
        } else {
            lpq
        }
    }

    pub const fn max_vertices(self) -> u32 {
        self.slice_quads * 4
    }

    pub const fn max_primitives(self) -> u32 {
        self.slice_quads * 2
    }

    pub const fn max_slices_per_meshlet(self) -> u32 {
        64u32.div_ceil(self.slice_quads)
    }

    /// Conservative LDS byte estimate for `ms_terrain`'s `var<workgroup> terrain_mesh_out`.
    pub const fn estimated_lds_bytes(self) -> u32 {
        self.max_vertices() * TERRAIN_WIRE_BYTES
            + self.max_primitives() * MESH_PRIMITIVE_BYTES
            + MESH_OUTPUT_HEADER_BYTES
    }

    /// Short display tag (e.g. `8x16+cull`).
    pub fn tag(self) -> String {
        format!(
            "{}x{}+{}",
            self.slice_quads,
            self.workgroup_size,
            if self.primitive_cull {
                "cull"
            } else {
                "nocull"
            }
        )
    }

    /// Parses `"<slice_quads>,<wg_size>,<cull|nocull>"` (case-insensitive).
    pub fn parse_override(raw: &str) -> Option<Self> {
        let mut parts = raw.split(',').map(str::trim);
        let sq: u32 = parts.next()?.parse().ok()?;
        let wg: u32 = parts.next()?.parse().ok()?;
        let cull = match parts.next()?.to_ascii_lowercase().as_str() {
            "cull" | "true" | "1" | "on" => true,
            "nocull" | "false" | "0" | "off" => false,
            _ => return None,
        };
        if parts.next().is_some() {
            return None;
        }
        let cfg = Self::with_params(sq, wg, cull);
        cfg.is_valid().then_some(cfg)
    }

    /// Reads `HORIZON_MESH_TUNE` (or legacy `HORIZON_MESH_SLICE_QUADS`) for non-benchmarked use.
    pub fn from_env() -> Self {
        if let Ok(raw) = std::env::var(TUNE_ENV_VAR)
            && let Some(cfg) = Self::parse_override(&raw)
        {
            return cfg;
        }
        match std::env::var(super::mesh_shader::SLICE_QUADS_ENV_VAR)
            .ok()
            .as_deref()
        {
            Some("8") => Self::new(8),
            Some("16") => Self::new(16),
            Some("32") => Self::new(32),
            _ => Self::default(),
        }
    }
}

/// Resolution mode parsed from `HORIZON_MESH_TUNE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuneDirective {
    Auto,
    DefaultOnly,
    Rebench,
    Forced(MeshTuneConfig),
}

impl TuneDirective {
    pub fn parse(raw: Option<&str>, legacy_slice_quads: Option<&str>) -> Self {
        if let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) {
            match val.to_ascii_lowercase().as_str() {
                "auto" => return Self::Auto,
                "default" | "off" | "skip" => return Self::DefaultOnly,
                "rebench" | "force" | "bench" => return Self::Rebench,
                _ => {
                    if let Some(cfg) = MeshTuneConfig::parse_override(val) {
                        return Self::Forced(cfg);
                    }
                    log::warn!(
                        "Horizon mesh autotune: ignoring invalid {TUNE_ENV_VAR}={val:?} \
                         (expected auto|default|rebench|<8|16|32>,<16|32|64>,<cull|nocull> \
                         with slice_quads <= wg_size <= 2 * slice_quads)"
                    );
                }
            }
        }
        if let Some(sq) = legacy_slice_quads.map(str::trim) {
            match sq {
                "8" => return Self::Forced(MeshTuneConfig::new(8)),
                "16" => return Self::Forced(MeshTuneConfig::new(16)),
                "32" => return Self::Forced(MeshTuneConfig::new(32)),
                _ => {}
            }
        }
        Self::Auto
    }

    pub fn from_env() -> Self {
        let tune = std::env::var(TUNE_ENV_VAR).ok();
        let legacy = std::env::var(super::mesh_shader::SLICE_QUADS_ENV_VAR).ok();
        Self::parse(tune.as_deref(), legacy.as_deref())
    }
}

/// Timing record for a single micro-benchmarked candidate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateTiming {
    pub config: MeshTuneConfig,
    pub median_gpu_ns: u64,
}

/// Persisted autotune profile stored at `<game_home>/cache/mesh-shader-tune.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneProfile {
    pub version: u32,
    pub device_key: String,
    pub adapter_name: String,
    pub winner: MeshTuneConfig,
    pub calibration_ms: u64,
    pub candidates: Vec<CandidateTiming>,
}

/// Computes the deterministic SHA-256 device/driver/shader cache key.
pub fn device_cache_key(info: &wgpu::AdapterInfo, shader_revision: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(info.vendor.to_le_bytes());
    hasher.update(info.device.to_le_bytes());
    hasher.update(info.driver.as_bytes());
    hasher.update([0u8]);
    hasher.update(info.driver_info.as_bytes());
    hasher.update([0u8]);
    hasher.update(format!("{:?}", info.backend).as_bytes());
    hasher.update([0u8]);
    hasher.update(shader_revision.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Default profile cache path inside `game_home` (isolated under `--game-dir` / `HORIZON_HOME`).
pub fn default_cache_path() -> PathBuf {
    crate::logging::game_home()
        .join("cache")
        .join("mesh-shader-tune.json")
}

/// Loads a cached [`TuneProfile`] if it exists, parses cleanly, matches `PROFILE_VERSION`,
/// matches `expected_key`, and has a valid winner config.
pub fn load_cached_profile(path: &Path, expected_key: &str) -> Option<TuneProfile> {
    let bytes = fs::read(path).ok()?;
    let profile: TuneProfile = serde_json::from_slice(&bytes).ok()?;
    if profile.version != PROFILE_VERSION
        || profile.device_key != expected_key
        || !profile.winner.is_valid()
    {
        return None;
    }
    Some(profile)
}

/// Atomically writes `profile` to `path` via an exclusively created sibling temp file ->
/// `sync_all` -> `rename`, removing the staging file if any step fails so concurrent readers
/// never observe a partial profile.
pub fn save_cached_profile(path: &Path, profile: &TuneProfile) -> std::io::Result<()> {
    static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mesh-shader-tune.json");
    let pid = std::process::id();
    let data = serde_json::to_vec_pretty(profile)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let (tmp_path, mut file) = {
        let mut attempts = 0u32;
        loop {
            let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => break (candidate, f),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempts < 64 => {
                    attempts += 1;
                }
                Err(err) => return Err(err),
            }
        }
    };

    let result = (|| -> std::io::Result<()> {
        file.write_all(&data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

/// Returns `true` if `cfg` satisfies all hardware mesh-shader limits in `limits`.
pub fn config_fits_limits(cfg: MeshTuneConfig, limits: &wgpu::Limits) -> bool {
    if !cfg.is_valid() {
        return false;
    }
    if cfg.max_vertices() > limits.max_mesh_output_vertices {
        return false;
    }
    if cfg.max_primitives() > limits.max_mesh_output_primitives {
        return false;
    }
    if cfg.estimated_lds_bytes() > limits.max_compute_workgroup_storage_size {
        return false;
    }
    if cfg.workgroup_size > limits.max_mesh_invocations_per_workgroup {
        return false;
    }
    let max_dim_inv = limits.max_mesh_invocations_per_dimension;
    max_dim_inv == 0 || cfg.workgroup_size <= max_dim_inv
}

/// Analytically prunes the parameter space against `limits` and `info`, returning 0..=6
/// high-occupancy candidates ordered by expected hardware efficiency (with `nocull` first so
/// unmeasured analytical fallbacks keep primitive culling disabled).
pub fn prune_candidates(limits: &wgpu::Limits, info: &wgpu::AdapterInfo) -> Vec<MeshTuneConfig> {
    let prefer_wave64 = info.subgroup_min_size >= 64;
    let is_amd = info.vendor == 0x1002;

    // Priority-ordered candidate grid covering slice_quads in {8, 16, 32},
    // workgroup_size in {16, 32, 64} (with slice_quads <= workgroup_size <= max_primitives),
    // and primitive_cull in {false, true}.
    let raw_grid: &[MeshTuneConfig] = if prefer_wave64 {
        &[
            MeshTuneConfig::with_params(32, 64, false),
            MeshTuneConfig::with_params(32, 64, true),
            MeshTuneConfig::with_params(16, 32, false),
            MeshTuneConfig::with_params(16, 32, true),
            MeshTuneConfig::with_params(8, 16, false),
            MeshTuneConfig::with_params(8, 16, true),
        ]
    } else if is_amd {
        // AMD RDNA2 (Vulkan 26.11.2) NGG mesh shaders require max_primitives >= 32 (slice_quads >= 16)
        // under large indirect dispatches; keep slice_quads=8 for non-AMD GPUs.
        &[
            MeshTuneConfig::with_params(16, 16, false),
            MeshTuneConfig::with_params(16, 16, true),
            MeshTuneConfig::with_params(16, 32, false),
            MeshTuneConfig::with_params(16, 32, true),
            MeshTuneConfig::with_params(32, 32, true),
            MeshTuneConfig::with_params(32, 64, false),
        ]
    } else {
        &[
            MeshTuneConfig::with_params(16, 32, false),
            MeshTuneConfig::with_params(16, 32, true),
            MeshTuneConfig::with_params(8, 16, false),
            MeshTuneConfig::with_params(8, 16, true),
            MeshTuneConfig::with_params(32, 32, true),
            MeshTuneConfig::with_params(32, 64, false),
        ]
    };

    let mut out = Vec::with_capacity(6);
    for &cfg in raw_grid {
        if config_fits_limits(cfg, limits) && !out.contains(&cfg) {
            out.push(cfg);
            if out.len() == 6 {
                break;
            }
        }
    }
    out
}

/// Analytical default when benchmarking is skipped or `TIMESTAMP_QUERY` is unavailable.
/// Always prefers a compatible `nocull` tuple so primitive culling is enabled only when
/// measured faster or explicitly requested. Returns `None` if no tuple fits `limits`.
pub fn analytical_default(
    limits: &wgpu::Limits,
    info: &wgpu::AdapterInfo,
) -> Option<MeshTuneConfig> {
    let candidates = prune_candidates(limits, info);
    candidates
        .iter()
        .copied()
        .find(|cfg| !cfg.primitive_cull)
        .or_else(|| candidates.into_iter().next())
}

/// Validates a forced override against `limits`, falling back to [`analytical_default`] when
/// the override exceeds the opened device's limits (or `None` if no tuple fits).
fn resolve_forced_config(
    cfg: MeshTuneConfig,
    limits: &wgpu::Limits,
    info: &wgpu::AdapterInfo,
) -> Option<(MeshTuneConfig, &'static str)> {
    if config_fits_limits(cfg, limits) {
        return Some((cfg, "env-override"));
    }
    log::warn!(
        "Horizon mesh autotune: forced config {} via {TUNE_ENV_VAR} exceeds device limits \
         (max_verts={}, max_prims={}, max_lds={}, max_wg={}); falling back to checked default",
        cfg.tag(),
        limits.max_mesh_output_vertices,
        limits.max_mesh_output_primitives,
        limits.max_compute_workgroup_storage_size,
        limits.max_mesh_invocations_per_workgroup,
    );
    analytical_default(limits, info).map(|fallback| (fallback, "env-override-fallback"))
}

/// Result of resolving the active [`MeshTuneConfig`] at renderer startup.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct TuneOutcome {
    pub config: MeshTuneConfig,
    pub source: &'static str,
    pub calibration_ms: u64,
    pub candidates: Vec<CandidateTiming>,
}

/// Resolves the best [`MeshTuneConfig`] for `device`:
/// 1. Honors `HORIZON_MESH_TUNE` (`default`, `rebench`, or explicit override checked against
///    device limits).
/// 2. Checks the atomic profile cache under `cache_path`.
/// 3. On cache miss (and when `TIMESTAMP_QUERY` is enabled on `device`), runs the
///    synthetic multi-distance packed meshlet micro-benchmark and persists the winner.
///
/// Returns `None` if no valid mesh-shader tuple fits the opened device's limits.
#[allow(clippy::too_many_arguments)]
pub(in crate::gfx) fn resolve_mesh_tune(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    info: &wgpu::AdapterInfo,
    group0: &wgpu::BindGroupLayout,
    group1: &wgpu::BindGroupLayout,
    color_cfg: (wgpu::TextureFormat, bool),
    sprite_constants: &[(&str, f64)],
    cache_path: &Path,
    directive: TuneDirective,
) -> Option<TuneOutcome> {
    let limits = device.limits();
    match directive {
        TuneDirective::Forced(cfg) => {
            let Some((resolved, source)) = resolve_forced_config(cfg, &limits, info) else {
                log::warn!(
                    "Horizon mesh autotune: no mesh shader config fits opened device limits; \
                     disabling mesh terrain backend"
                );
                return None;
            };
            log::info!(
                "Horizon mesh autotune: using config {} ({source})",
                resolved.tag()
            );
            return Some(TuneOutcome {
                config: resolved,
                source,
                calibration_ms: 0,
                candidates: Vec::new(),
            });
        }
        TuneDirective::DefaultOnly => {
            let Some(cfg) = analytical_default(&limits, info) else {
                log::warn!(
                    "Horizon mesh autotune: no mesh shader config fits opened device limits; \
                     disabling mesh terrain backend"
                );
                return None;
            };
            log::info!(
                "Horizon mesh autotune: using analytical default {} ({TUNE_ENV_VAR}=default)",
                cfg.tag()
            );
            return Some(TuneOutcome {
                config: cfg,
                source: "analytical-default",
                calibration_ms: 0,
                candidates: Vec::new(),
            });
        }
        TuneDirective::Auto | TuneDirective::Rebench => {}
    }

    let key = device_cache_key(info, SHADER_REVISION);
    if directive == TuneDirective::Auto
        && let Some(profile) = load_cached_profile(cache_path, &key)
        && config_fits_limits(profile.winner, &limits)
    {
        log::info!(
            "Horizon mesh autotune: cache hit {} for {} ({:?}, rev {SHADER_REVISION}, \
             calibrated in {} ms)",
            profile.winner.tag(),
            info.name,
            info.backend,
            profile.calibration_ms
        );
        return Some(TuneOutcome {
            config: profile.winner,
            source: "cache-hit",
            calibration_ms: profile.calibration_ms,
            candidates: profile.candidates,
        });
    }

    let candidates = prune_candidates(&limits, info);
    if candidates.is_empty() {
        log::warn!(
            "Horizon mesh autotune: no mesh shader config fits opened device limits; \
             disabling mesh terrain backend"
        );
        return None;
    }
    if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) || candidates.len() <= 1 {
        let cfg = analytical_default(&limits, info)?;
        log::info!(
            "Horizon mesh autotune: TIMESTAMP_QUERY unavailable; using analytical default {}",
            cfg.tag()
        );
        return Some(TuneOutcome {
            config: cfg,
            source: "no-timestamp-fallback",
            calibration_ms: 0,
            candidates: Vec::new(),
        });
    }

    let t0 = Instant::now();
    let results = benchmark_candidates(
        device,
        queue,
        group0,
        group1,
        color_cfg,
        sprite_constants,
        &candidates,
    );
    let calibration_ms = t0.elapsed().as_millis() as u64;

    if let Some(best) = results.iter().min_by_key(|r| r.median_gpu_ns) {
        let summary: Vec<String> = results
            .iter()
            .map(|r| format!("{}={:.3}ms", r.config.tag(), r.median_gpu_ns as f64 / 1e6))
            .collect();
        log::info!(
            "Horizon mesh autotune: calibrated {} candidates in {} ms on {} ({:?}) -> winner {} [{}]",
            results.len(),
            calibration_ms,
            info.name,
            info.backend,
            best.config.tag(),
            summary.join(", ")
        );
        let profile = TuneProfile {
            version: PROFILE_VERSION,
            device_key: key,
            adapter_name: info.name.clone(),
            winner: best.config,
            calibration_ms,
            candidates: results.clone(),
        };
        if let Err(err) = save_cached_profile(cache_path, &profile) {
            log::warn!(
                "Horizon mesh autotune: failed to save profile cache to {}: {err}",
                cache_path.display()
            );
        }
        Some(TuneOutcome {
            config: best.config,
            source: "calibrated",
            calibration_ms,
            candidates: results,
        })
    } else {
        let cfg = analytical_default(&limits, info)?;
        log::warn!(
            "Horizon mesh autotune: calibration produced no valid timings; caching analytical \
             fallback {}",
            cfg.tag()
        );
        let profile = TuneProfile {
            version: PROFILE_VERSION,
            device_key: key,
            adapter_name: info.name.clone(),
            winner: cfg,
            calibration_ms,
            candidates: Vec::new(),
        };
        if let Err(err) = save_cached_profile(cache_path, &profile) {
            log::warn!(
                "Horizon mesh autotune: failed to save fallback profile cache to {}: {err}",
                cache_path.display()
            );
        }
        Some(TuneOutcome {
            config: cfg,
            source: "calibration-fallback",
            calibration_ms,
            candidates: Vec::new(),
        })
    }
}

/// Polls `device` until `submission` completes or `deadline` expires.
fn poll_before_deadline(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    deadline: Instant,
) -> bool {
    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
        return false;
    };
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(remaining),
        })
        .is_ok()
}

/// Runs the on-device synthetic multi-distance packed meshlet micro-benchmark for each
/// candidate using `TIMESTAMP_QUERY` (2 warmup + 6 timed iterations, median GPU ns).
pub(in crate::gfx) fn benchmark_candidates(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    group0: &wgpu::BindGroupLayout,
    group1: &wgpu::BindGroupLayout,
    (color_format, linear_light): (wgpu::TextureFormat, bool),
    sprite_constants: &[(&str, f64)],
    candidates: &[MeshTuneConfig],
) -> Vec<CandidateTiming> {
    const BENCH_W: u32 = 1280;
    const BENCH_H: u32 = 720;
    const WARMUP_ITERS: usize = 2;
    const TIMED_ITERS: usize = 6;
    const SECTIONS: usize = 24;
    const QUADS_PER_SECTION: usize = 64 * 64; // 64 meshlets/section * 64 quads = 4,096 quads/section -> 1,536 meshlets total
    const TOTAL_QUADS: usize = SECTIONS * QUADS_PER_SECTION;

    let pipeline_cache =
        horizon_hdr::empty_pipeline_cache(device, Some("Horizon mesh autotune pipeline cache"));

    // Build synthetic multi-distance packed quads (near ~32..96m, mid ~128..256m, far ~320..640m)
    // so both LDS occupancy and sub-pixel primitive culling are exercised realistically.
    let mut arena_words: Vec<[u32; 2]> = Vec::with_capacity(TOTAL_QUADS * 3);
    let mut block_slots: Vec<u32> = Vec::with_capacity((TOTAL_QUADS >> 6) + 1);
    let mut slot_origins: Vec<[f32; 4]> = Vec::with_capacity(SECTIONS);

    for sec in 0..SECTIONS {
        let tier = sec % 3;
        let lateral = ((sec / 3) as f32 - 3.5) * 28.0;
        let dist = match tier {
            0 => 40.0 + (sec as f32) * 2.0,
            1 => 180.0 + (sec as f32) * 4.0,
            _ => 420.0 + (sec as f32) * 10.0,
        };
        let y = -16.0 - (tier as f32) * 24.0;
        slot_origins.push([lateral, y, -dist, 1.0]);

        for q in 0..QUADS_PER_SECTION {
            let slot = sec * QUADS_PER_SECTION + q;
            if slot & 63 == 0 {
                block_slots.push(sec as u32);
            }
            let bx = (q & 15) as u32;
            let bz = ((q >> 4) & 15) as u32;
            let by = ((q >> 8) & 15) as u32;
            // Packed +Z facing quad (axis=2, side=1, start=0, dir=0) facing camera at origin.
            let orient = bx | (by << 4) | (bz << 8) | (2u32 << 12) | (1u32 << 14);
            let lo_x = 0xff_ff_ff_ffu32; // white tint, alpha 255
            let lo_y = 0xff_ff_ff_ffu32; // full brightness all 4 corners
            let lo_z = (16u32 << 6) | (16u32 << 18) | (0b11_10_00_01u32 << 24);
            let hi_x = 0x0fff_0000u32; // layer 0, corner 0 light
            let hi_y = 0x00ff_ffffu32; // corner 1 & 2 light
            let hi_z = 0x0000_0fffu32 | (orient << 12); // bit 31 = 0 (packed, not FULL)
            arena_words.push([lo_x, lo_y]);
            arena_words.push([lo_z, hi_x]);
            arena_words.push([hi_y, hi_z]);
        }
    }

    let arena_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune arena"),
        size: (arena_words.len() * std::mem::size_of::<[u32; 2]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&arena_buf, 0, bytemuck::cast_slice(&arena_words));

    let block_slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune block_slots"),
        size: (block_slots.len() * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&block_slots_buf, 0, bytemuck::cast_slice(&block_slots));

    let origins_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune slot_origins"),
        size: (slot_origins.len() * std::mem::size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&origins_buf, 0, bytemuck::cast_slice(&slot_origins));

    // Minimal Globals with reversed-Z perspective projection looking down -Z.
    let proj = glam::Mat4::perspective_infinite_reverse_rh(
        70.0_f32.to_radians(),
        BENCH_W as f32 / BENCH_H as f32,
        0.05,
    );
    let view = glam::Mat4::look_at_rh(
        glam::Vec3::ZERO,
        glam::Vec3::new(0.0, -0.35, -1.0).normalize(),
        glam::Vec3::Y,
    );
    let vp = proj * view;
    let globals = crate::gfx::Globals {
        view_proj: vp.to_cols_array_2d(),
        fog_color: [0.5, 0.7, 1.0, 1.0],
        fog: [0.0, 1e6, 0.0, 1e6],
        sky_color: [0.5, 0.7, 1.0, 1.0],
        misc: [0.0, 0.0, BENCH_W as f32 / BENCH_H as f32, 0.7],
        inverse_view: view.inverse().to_cols_array_2d(),
        sunrise: [0.0; 4],
        sun: [0.0, 1.0, 0.0, 0.0],
        fog_ends: [1e6, 1e6, 0.0, 0.0],
        end_portal_sprites: [[0.0; 4]; 2],
        time: [0.0; 4],
        crumbling_sprite: [0.0; 4],
        outline_params: [0.0; 4],
        dynamic_lights: [[0.0; 4]; 16],
        colored_lights: [[[0.0; 4]; 2]; 16],
        colored_count: [0; 4],
        emissive_layers: [[0; 4]; 128],
        emissive_count: [0; 4],
        sunrise_fan: [[0.0; 4]; 32],
        filtering: [0.0, 16.0, 0.0, 4.0],
        hdr_light: [0.0; 4],
        hdr_settings: [0.0; 4],
        view_origin: [0.0; 4],
        world_view: [0.0; 4],
        world_warp: crate::gfx::WorldWarp::uniform(None),
    };
    let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune globals"),
        size: std::mem::size_of::<crate::gfx::Globals>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&globals_buf, 0, bytemuck::bytes_of(&globals));

    let sprite_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mesh autotune sprite"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let sprite_views: Vec<wgpu::TextureView> = (0..crate::gfx::bound_sprite_arrays())
        .map(|_| {
            sprite_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        })
        .collect();
    let light_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mesh autotune lightmap"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let light_view = light_tex.create_view(&Default::default());
    let thresh_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mesh autotune thresholds"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let thresh_view = thresh_tex.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());

    let group0_bg = crate::gfx::terrain_group(
        device,
        "Mesh autotune group 0",
        group0,
        &globals_buf,
        &sprite_views,
        &sampler,
        &light_view,
        &sampler,
        &thresh_view,
    );

    let group1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Mesh autotune group 1"),
        layout: group1,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: block_slots_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: origins_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: crate::gfx::flat::ARENA_BINDING,
                resource: arena_buf.as_entire_binding(),
            },
        ],
    });

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mesh autotune color"),
        size: wgpu::Extent3d {
            width: BENCH_W,
            height: BENCH_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Mesh autotune depth"),
        size: wgpu::Extent3d {
            width: BENCH_W,
            height: BENCH_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());

    let group2_layout = super::mesh_shader::bind_group_layout(device);
    let pipe_layout = super::mesh_shader::pipeline_layout(device, group0, group1, &group2_layout);

    let frame_consts = crate::gfx::linear_blend::frame_constants(color_format, linear_light);
    let mut plain_constants = Vec::with_capacity(sprite_constants.len() + frame_consts.len() + 1);
    plain_constants.extend_from_slice(sprite_constants);
    plain_constants.push(("HDR_LIGHTING", 0.0));
    plain_constants.extend_from_slice(&frame_consts);

    let draw_params = super::mesh_shader::MeshDrawParams::new(
        super::mesh_shader::PASS_OPAQUE,
        0,
        BENCH_W as f32,
        BENCH_H as f32,
    );
    let draw_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune draw uniform"),
        size: std::mem::size_of::<super::mesh_shader::MeshDrawParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&draw_uniform, 0, bytemuck::bytes_of(&draw_params));

    let query_count = (TIMED_ITERS * 2) as u32;
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("Mesh autotune timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: query_count,
    });
    let query_bytes = u64::from(query_count) * 8;
    let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune query resolve"),
        size: query_bytes,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh autotune query readback"),
        size: query_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let limits = device.limits();
    let max_dim = limits.max_mesh_workgroups_per_dimension.clamp(1, 65_535);
    let max_total = limits.max_mesh_workgroup_total_count.max(1);
    let ts_period = f64::from(queue.get_timestamp_period());
    if !ts_period.is_finite() || ts_period <= 0.0 {
        log::warn!(
            "Horizon mesh autotune: invalid timestamp period ({ts_period}); skipping calibration"
        );
        return Vec::new();
    }

    let mut timings = Vec::with_capacity(candidates.len());
    let mut clock_warmed = false;
    let deadline = Instant::now() + CALIBRATION_TIMEOUT;

    for &cfg in candidates {
        if Instant::now() >= deadline {
            log::warn!(
                "Horizon mesh autotune: calibration deadline ({}s) exceeded; using {} collected \
                 timings",
                CALIBRATION_TIMEOUT.as_secs(),
                timings.len()
            );
            return timings;
        }
        let sq = cfg.slice_quads as usize;
        let total_slices = TOTAL_QUADS.div_ceil(sq);
        let mut slices: Vec<[u32; 4]> = Vec::with_capacity(total_slices);
        for s in 0..total_slices {
            let first_q = s * sq;
            let count = (TOTAL_QUADS - first_q).min(sq) as u32;
            let sec = (first_q / QUADS_PER_SECTION) as u32;
            let vbase = 0x1000_0000u32 + (first_q as u32) * 4;
            slices.push([vbase, count, sec, 0]);
        }
        let (wg_x, wg_y, wg_z) =
            super::mesh_shader::dispatch_2d(total_slices as u32, max_dim, max_total);
        let clamped_slices = (total_slices as u32).min(wg_x.saturating_mul(wg_y));
        let mut meta = [0u32; 32];
        meta[3] = clamped_slices;
        meta[8] = wg_x.max(1);

        let slices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh autotune slices"),
            size: (slices.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&slices_buf, 0, bytemuck::cast_slice(&slices));

        let meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh autotune meta"),
            size: (meta.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta));

        let group2_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mesh autotune group 2"),
            layout: &group2_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &draw_uniform,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<
                            super::mesh_shader::MeshDrawParams,
                        >() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meta_buf.as_entire_binding(),
                },
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mesh autotune candidate shader"),
            source: wgpu::ShaderSource::Wgsl(super::mesh_shader::shader_with(cfg).into()),
        });
        let pipeline = super::mesh_shader::create_mesh_terrain_pipeline_cached(
            device,
            Some(&pipe_layout),
            &module,
            "fs_opaque",
            color_format,
            Some(wgpu::TextureFormat::Depth32Float),
            &plain_constants,
            pipeline_cache.as_ref(),
        );

        // Submit warmup passes first so pipeline/clock ramp-up and query pool state are settled
        // before the timed submission. On the very first candidate, run extra clock-ramp passes
        // (and one dummy timestamp resolve) so GPU boost clocks and query pools are fully awake.
        let warmup_count = if clock_warmed { WARMUP_ITERS } else { 6 };
        let mut warmup_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Mesh autotune warmup"),
        });
        for i in 0..warmup_count {
            let dummy_ts = (!clock_warmed && i == 0).then_some(wgpu::RenderPassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut pass = warmup_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mesh autotune warmup pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: dummy_ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group0_bg, &[]);
            pass.set_bind_group(1, &group1_bg, &[]);
            pass.set_bind_group(2, &group2_bg, &[0]);
            pass.draw_mesh_tasks(wg_x, wg_y, wg_z);
        }
        if !clock_warmed {
            warmup_enc.resolve_query_set(&query_set, 0..2, &resolve_buf, 0);
            clock_warmed = true;
        }
        let warmup_sub = queue.submit(Some(warmup_enc.finish()));
        if !poll_before_deadline(device, warmup_sub, deadline) {
            log::warn!(
                "Horizon mesh autotune: warmup timed out for {} after {}s; using {} collected \
                 timings",
                cfg.tag(),
                CALIBRATION_TIMEOUT.as_secs(),
                timings.len()
            );
            return timings;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Mesh autotune bench"),
        });
        for i in 0..TIMED_ITERS {
            let ts_writes = Some(wgpu::RenderPassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some((i * 2) as u32),
                end_of_pass_write_index: Some((i * 2 + 1) as u32),
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mesh autotune pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group0_bg, &[]);
            pass.set_bind_group(1, &group1_bg, &[]);
            pass.set_bind_group(2, &group2_bg, &[0]);
            pass.draw_mesh_tasks(wg_x, wg_y, wg_z);
        }
        encoder.resolve_query_set(&query_set, 0..query_count, &resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&resolve_buf, 0, &readback_buf, 0, query_bytes);
        let timed_sub = queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if !poll_before_deadline(device, timed_sub, deadline) {
            log::warn!(
                "Horizon mesh autotune: timed pass poll timed out for {} after {}s; using {} \
                 collected timings",
                cfg.tag(),
                CALIBRATION_TIMEOUT.as_secs(),
                timings.len()
            );
            return timings;
        }
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .unwrap_or_default();
        match rx.recv_timeout(remaining) {
            Ok(Ok(())) => {
                if let Ok(data) = slice.get_mapped_range() {
                    let raw: Vec<u64> = data
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .copied()
                        .map(u64::from_le_bytes)
                        .collect();
                    drop(data);
                    let mut samples: Vec<u64> = (0..TIMED_ITERS)
                        .filter_map(|i| {
                            let s = raw.get(i * 2).copied()?;
                            let e = raw.get(i * 2 + 1).copied()?;
                            (e > s).then(|| ((e - s) as f64 * ts_period).round() as u64)
                        })
                        .collect();
                    if !samples.is_empty() {
                        samples.sort_unstable();
                        let median = samples[samples.len() / 2];
                        timings.push(CandidateTiming {
                            config: cfg,
                            median_gpu_ns: median,
                        });
                    }
                }
                readback_buf.unmap();
            }
            Ok(Err(err)) => {
                log::warn!(
                    "Horizon mesh autotune: timestamp readback map failed for {}: {err}",
                    cfg.tag()
                );
            }
            Err(_) => {
                log::warn!(
                    "Horizon mesh autotune: timestamp readback timed out for {} after {}s; \
                     using {} collected timings",
                    cfg.tag(),
                    CALIBRATION_TIMEOUT.as_secs(),
                    timings.len()
                );
                return timings;
            }
        }
    }

    timings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_adapter(
        vendor: u32,
        device: u32,
        driver_info: &str,
        subgroup_min: u32,
    ) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "Test GPU".to_owned(),
            vendor,
            device,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: "TestDriver".to_owned(),
            driver_info: driver_info.to_owned(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: subgroup_min,
            subgroup_max_size: 64,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        }
    }

    #[test]
    fn analytical_pruning_respects_strict_and_high_end_limits() {
        // Strict limits: 16 KiB LDS, 128 output vertices, 64 primitives, 32 invocations.
        let strict = wgpu::Limits {
            max_compute_workgroup_storage_size: 16 * 1024,
            max_mesh_output_vertices: 128,
            max_mesh_output_primitives: 64,
            max_mesh_invocations_per_workgroup: 32,
            max_mesh_invocations_per_dimension: 32,
            ..Default::default()
        };

        let amd_info = fake_adapter(0x1002, 0x73df, "26.11.2", 32);
        let strict_cands = prune_candidates(&strict, &amd_info);
        assert!(!strict_cands.is_empty());
        assert!(strict_cands.len() <= 6);
        for c in &strict_cands {
            assert!(
                c.workgroup_size <= 32,
                "strict limits must prune workgroup_size=64, got {c:?}"
            );
            assert!(config_fits_limits(*c, &strict));
        }

        // Ultra-tight 8 KiB LDS + 64 output vertices on a non-AMD GPU: prunes slice_quads=32, keeps 8 & 16.
        let nv_info = fake_adapter(0x10de, 0x2684, "566.14", 32);
        let mut tight = strict.clone();
        tight.max_compute_workgroup_storage_size = 8 * 1024;
        tight.max_mesh_output_vertices = 64;
        tight.max_mesh_output_primitives = 32;
        let tight_cands = prune_candidates(&tight, &nv_info);
        assert!(tight_cands.iter().all(|c| c.slice_quads <= 16));
        assert!(tight_cands.iter().any(|c| c.slice_quads == 8));

        // High-end RDNA2/Ada limits: 32 KiB LDS, 256 verts, 256 prims, 128 invocations.
        let hi = wgpu::Limits {
            max_compute_workgroup_storage_size: 32 * 1024,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_mesh_invocations_per_workgroup: 128,
            max_mesh_invocations_per_dimension: 128,
            ..Default::default()
        };
        let hi_cands = prune_candidates(&hi, &nv_info);
        assert_eq!(hi_cands.len(), 6);
        assert!(hi_cands.iter().any(|c| c.slice_quads == 8));
        assert!(hi_cands.iter().any(|c| c.slice_quads == 16));
        assert!(hi_cands.iter().any(|c| c.slice_quads == 32));
        assert!(hi_cands.iter().any(|c| c.primitive_cull));
        assert!(hi_cands.iter().any(|c| !c.primitive_cull));
        // AMD high-end prunes slice_quads=8 (<32 prims) for NGG stability.
        let amd_hi = prune_candidates(&hi, &amd_info);
        assert_eq!(amd_hi.len(), 6);
        assert!(amd_hi.iter().all(|c| c.slice_quads >= 16));

        // Wave64-only GPU prefers workgroup_size = 64 first, with primitive culling off.
        let gcn_info = fake_adapter(0x1002, 0x67df, "26.11.2", 64);
        let gcn_default = analytical_default(&hi, &gcn_info).expect("wave64 default");
        assert_eq!(gcn_default.workgroup_size, 64);
        assert!(
            !gcn_default.primitive_cull,
            "analytical default must leave primitive culling disabled"
        );
        assert!(!analytical_default(&hi, &amd_info).unwrap().primitive_cull);
        assert!(!analytical_default(&hi, &nv_info).unwrap().primitive_cull);
        assert!(!MeshTuneConfig::default().primitive_cull);

        // Forced override exceeding strict device limits falls back to checked nocull default.
        let (forced_fallback, src) = resolve_forced_config(
            MeshTuneConfig::with_params(32, 64, false),
            &strict,
            &amd_info,
        )
        .expect("fallback on strict limits");
        assert_eq!(src, "env-override-fallback");
        assert!(config_fits_limits(forced_fallback, &strict));
        assert!(!forced_fallback.primitive_cull);

        // Supported forced override is preserved verbatim (including explicit cull).
        let (forced_ok, src_ok) = resolve_forced_config(
            MeshTuneConfig::with_params(16, 32, true),
            &strict,
            &amd_info,
        )
        .expect("supported override");
        assert_eq!(src_ok, "env-override");
        assert_eq!(forced_ok, MeshTuneConfig::with_params(16, 32, true));

        // Zeroed/impossible limits produce no candidates and disable mesh backend cleanly.
        let impossible = wgpu::Limits {
            max_mesh_output_vertices: 16,
            max_mesh_output_primitives: 8,
            max_mesh_invocations_per_workgroup: 8,
            ..Default::default()
        };
        assert!(prune_candidates(&impossible, &nv_info).is_empty());
        assert!(analytical_default(&impossible, &nv_info).is_none());
        assert!(
            resolve_forced_config(
                MeshTuneConfig::with_params(8, 16, false),
                &impossible,
                &nv_info,
            )
            .is_none()
        );
    }

    #[test]
    fn directive_parsing_handles_all_modes_and_overrides() {
        assert_eq!(TuneDirective::parse(None, None), TuneDirective::Auto);
        assert_eq!(
            TuneDirective::parse(Some("auto"), None),
            TuneDirective::Auto
        );
        assert_eq!(
            TuneDirective::parse(Some("default"), None),
            TuneDirective::DefaultOnly
        );
        assert_eq!(
            TuneDirective::parse(Some("rebench"), None),
            TuneDirective::Rebench
        );
        assert_eq!(
            TuneDirective::parse(Some("8,16,cull"), None),
            TuneDirective::Forced(MeshTuneConfig::with_params(8, 16, true))
        );
        assert_eq!(
            TuneDirective::parse(Some("32,64,nocull"), None),
            TuneDirective::Forced(MeshTuneConfig::with_params(32, 64, false))
        );
        // Invalid (8, 32) has wg_size (32) > max_primitives (16), so ignored -> Auto.
        assert_eq!(
            TuneDirective::parse(Some("8,32,cull"), None),
            TuneDirective::Auto
        );
        // Legacy HORIZON_MESH_SLICE_QUADS fallback.
        assert_eq!(
            TuneDirective::parse(None, Some("32")),
            TuneDirective::Forced(MeshTuneConfig::new(32))
        );
    }

    #[test]
    fn atomic_profile_cache_round_trip_invalidation_and_corrupt_fallback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cache").join("mesh-shader-tune.json");
        let info_a = fake_adapter(0x1002, 0x73df, "26.11.2", 32);
        let info_b = fake_adapter(0x1002, 0x73df, "26.12.0", 32);

        let key_a = device_cache_key(&info_a, SHADER_REVISION);
        let key_b = device_cache_key(&info_b, SHADER_REVISION);
        let key_rev2 = device_cache_key(&info_a, "slice-c-v2");
        assert_ne!(key_a, key_b, "driver_info change must invalidate cache key");
        assert_ne!(
            key_a, key_rev2,
            "shader_revision change must invalidate cache key"
        );

        let winner = MeshTuneConfig::with_params(8, 16, true);
        let profile = TuneProfile {
            version: PROFILE_VERSION,
            device_key: key_a.clone(),
            adapter_name: info_a.name.clone(),
            winner,
            calibration_ms: 420,
            candidates: vec![
                CandidateTiming {
                    config: winner,
                    median_gpu_ns: 250_000,
                },
                CandidateTiming {
                    config: MeshTuneConfig::with_params(32, 64, false),
                    median_gpu_ns: 410_000,
                },
            ],
        };
        save_cached_profile(&path, &profile).expect("atomic save");
        let dir_entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name())
            .collect();
        assert_eq!(
            dir_entries,
            vec![std::ffi::OsString::from("mesh-shader-tune.json")],
            "atomic save must not leave staging temp files behind"
        );

        let loaded = load_cached_profile(&path, &key_a).expect("cache hit");
        assert_eq!(loaded, profile);
        assert!(
            load_cached_profile(&path, &key_b).is_none(),
            "mismatched driver_info key must miss"
        );
        assert!(
            load_cached_profile(&path, &key_rev2).is_none(),
            "mismatched shader_revision key must miss"
        );

        // Version mismatch must miss cleanly.
        let mut stale = profile.clone();
        stale.version = PROFILE_VERSION + 99;
        save_cached_profile(&path, &stale).expect("save stale version");
        assert!(load_cached_profile(&path, &key_a).is_none());

        // Corrupt JSON must fall back cleanly without panicking.
        fs::write(&path, b"{not valid json!!!").expect("write corrupt");
        assert!(load_cached_profile(&path, &key_a).is_none());
    }

    #[test]
    fn mesh_autotune_gpu_calibration_and_cache_reload() {
        let _guard = crate::gfx::test_gpu::lock();
        let Some(adapter) = crate::gfx::test_gpu::adapter() else {
            return;
        };
        let offered = adapter.features();
        if !offered.contains(super::super::mesh_shader::MESH_SHADER)
            || !offered.contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return;
        }
        let features = super::super::mesh_shader::MESH_SHADER
            | wgpu::Features::TIMESTAMP_QUERY
            | (offered & wgpu::Features::PIPELINE_CACHE);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Mesh autotune GPU test"),
            required_features: features,
            required_limits: adapter.limits(),
            experimental_features: super::super::mesh_shader::experimental(features),
            ..Default::default()
        }))
        .expect("open mesh+timestamp device");

        let info = adapter.get_info();
        let g0 = super::super::mesh_shader::group0_layout(&device);
        let g1 = super::super::mesh_shader::group1_layout(&device);
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_path = dir.path().join("mesh-shader-tune.json");
        let sprite_consts = &[("SPRITE_ARRAYS", 1.0), ("SPRITE_SPLIT", 2048.0)];

        let first = resolve_mesh_tune(
            &device,
            &queue,
            &info,
            &g0,
            &g1,
            (wgpu::TextureFormat::Rgba8UnormSrgb, false),
            sprite_consts,
            &cache_path,
            TuneDirective::Auto,
        )
        .expect("calibrated tune outcome");
        assert_eq!(first.source, "calibrated");
        assert!(first.config.is_valid());
        assert!(!first.candidates.is_empty());
        assert!(
            first.candidates.iter().all(|c| c.median_gpu_ns > 0),
            "all calibrated candidates must report non-zero GPU time: {:?}",
            first.candidates
        );
        assert!(cache_path.exists());
        eprintln!(
            "[mesh_autotune_gpu] adapter={} calibration_ms={} winner={} candidates={:?}",
            info.name,
            first.calibration_ms,
            first.config.tag(),
            first
                .candidates
                .iter()
                .map(|c| (c.config.tag(), c.median_gpu_ns))
                .collect::<Vec<_>>()
        );

        let second = resolve_mesh_tune(
            &device,
            &queue,
            &info,
            &g0,
            &g1,
            (wgpu::TextureFormat::Rgba8UnormSrgb, false),
            sprite_consts,
            &cache_path,
            TuneDirective::Auto,
        )
        .expect("cached tune outcome");
        assert_eq!(second.source, "cache-hit");
        assert_eq!(second.config, first.config);
    }
}
