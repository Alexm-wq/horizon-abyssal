//! 3D exterior flood-fill [`DryMask`] construction, exterior hull surface sampling,
//! and SubGrid-local block/sky lighting propagation.

use crate::registry::{BlockRegistry, BlockStateId};
use horizon_core::fast_hash::FxHashMap;
use horizon_core::subgrid::DryMask;
use std::collections::VecDeque;

/// Maximum exterior hull samples retained for hull-vs-world contact sweeps.
///
/// A `25 x 9 x 9` Leviathan has ~450 exterior surface blocks, keeping every
/// block center directly; much larger SubGrids preserve extreme bounding
/// corners and subsample the remaining surface deterministically.
pub const MAX_HULL_SAMPLES: usize = 1536;

/// Maximum exterior edge/corner zero-radius point samples retained to cover 45-degree
/// yaw/pitch cube corners that protrude slightly past the inscribed `r = 0.5` sphere.
pub const MAX_HULL_CORNER_SAMPLES: usize = 768;

/// Default hull-sealing predicate over a [`BlockRegistry`].
///
/// Returns `false` for air and fluids, and `true` for opaque/solid blocks,
/// glass/stained/tinted glass, ice, barriers, and closed doors/trapdoors.
pub fn registry_hull_seal(registry: &BlockRegistry, state: BlockStateId) -> bool {
    if state.0 == 0 {
        return false;
    }
    let Some(desc) = registry.state(state) else {
        return false;
    };
    let name = desc.name.as_str();
    if matches!(
        name,
        "minecraft:air"
            | "minecraft:cave_air"
            | "minecraft:void_air"
            | "minecraft:water"
            | "minecraft:lava"
            | "minecraft:bubble_column"
    ) {
        return false;
    }
    // Open doors / trapdoors / fence gates let water through unless overridden.
    if let Some(open) = desc.properties.get("open")
        && open == "true"
    {
        return false;
    }
    true
}

/// Compute the compact 3D [`DryMask`] over `[local_min ..= local_max]` via a 1-cell-padded
/// exterior 3D BFS flood-fill.
///
/// - Every cell reachable from the outside padded boundary without crossing a hull seal
///   (`is_seal(state) == true`) receives `dry = false`.
/// - Every hull seal cell and every enclosed interior cell receives `dry = true`.
/// - Explicit per-cell `overrides` (such as an open outer airlock hatch in `FloodedOuterOpen`
///   marked `Some(false)`) are applied after the flood-fill.
pub fn compute_dry_mask(
    get_block: impl Fn([i32; 3]) -> BlockStateId,
    local_min: [i32; 3],
    local_max: [i32; 3],
    overrides: &FxHashMap<[i32; 3], bool>,
    is_seal: impl Fn(BlockStateId) -> bool,
) -> DryMask {
    if local_min[0] > local_max[0] || local_min[1] > local_max[1] || local_min[2] > local_max[2] {
        return DryMask::empty();
    }
    let dx = (local_max[0] - local_min[0] + 1) as usize;
    let dy = (local_max[1] - local_min[1] + 1) as usize;
    let dz = (local_max[2] - local_min[2] + 1) as usize;

    let px = dx + 2;
    let py = dy + 2;
    let pz = dz + 2;
    let total = px * py * pz;

    let idx = |ix: usize, iy: usize, iz: usize| (iz * py + iy) * px + ix;

    // Pre-cache seal bits for the interior `[1..=dx, 1..=dy, 1..=dz]` so the BFS
    // never invokes the palette lookup more than once per cell.
    let mut sealed = vec![false; total];
    for z in 0..dz {
        let lz = local_min[2] + z as i32;
        for y in 0..dy {
            let ly = local_min[1] + y as i32;
            for x in 0..dx {
                let lx = local_min[0] + x as i32;
                if is_seal(get_block([lx, ly, lz])) {
                    sealed[idx(x + 1, y + 1, z + 1)] = true;
                }
            }
        }
    }

    let mut visited = vec![false; total];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity((px * py + px * pz + py * pz) * 2);

    // Seed all 6 faces of the 1-cell exterior halo (guaranteed unsealed exterior cells).
    for iz in 0..pz {
        for iy in 0..py {
            for ix in 0..px {
                if ix == 0 || ix + 1 == px || iy == 0 || iy + 1 == py || iz == 0 || iz + 1 == pz {
                    let i = idx(ix, iy, iz);
                    visited[i] = true;
                    queue.push_back(i);
                }
            }
        }
    }

    let stride_y = px;
    let stride_z = px * py;
    while let Some(cur) = queue.pop_front() {
        let iz = cur / stride_z;
        let rem = cur - iz * stride_z;
        let iy = rem / stride_y;
        let ix = rem - iy * stride_y;

        if ix > 0 {
            let n = cur - 1;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
        if ix + 1 < px {
            let n = cur + 1;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
        if iy > 0 {
            let n = cur - stride_y;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
        if iy + 1 < py {
            let n = cur + stride_y;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
        if iz > 0 {
            let n = cur - stride_z;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
        if iz + 1 < pz {
            let n = cur + stride_z;
            if !visited[n] && !sealed[n] {
                visited[n] = true;
                queue.push_back(n);
            }
        }
    }

    let mut mask = DryMask::new(local_min, [dx as u32, dy as u32, dz as u32]);
    for z in 0..dz {
        let lz = local_min[2] + z as i32;
        for y in 0..dy {
            let ly = local_min[1] + y as i32;
            for x in 0..dx {
                let lx = local_min[0] + x as i32;
                if !visited[idx(x + 1, y + 1, z + 1)] {
                    mask.set([lx, ly, lz], true);
                }
            }
        }
    }

    for (&cell, &forced) in overrides {
        mask.set(cell, forced);
    }

    mask
}

/// Collect exterior-facing solid hull block centers in local coordinates for fast
/// hull-vs-Overworld collision sweeps.
pub fn compute_hull_samples(
    get_block: impl Fn([i32; 3]) -> BlockStateId,
    local_min: [i32; 3],
    local_max: [i32; 3],
    is_solid: impl Fn(BlockStateId) -> bool,
) -> Vec<[f64; 3]> {
    compute_exterior_hull_samples(get_block, local_min, local_max, None, is_solid).0
}

/// Collect exterior-exposed solid hull block centers (treated as `r = 0.5` spheres) and
/// inset outer edge/corner point samples (covering 45-degree cube corners).
///
/// When `dry_mask` is provided (watertight hulls), interior-only faces bordering `dry = true`
/// hollow cabins are excluded so the full sample budget covers the exterior hull armor.
pub fn compute_exterior_hull_samples(
    get_block: impl Fn([i32; 3]) -> BlockStateId,
    local_min: [i32; 3],
    local_max: [i32; 3],
    dry_mask: Option<&DryMask>,
    is_solid: impl Fn(BlockStateId) -> bool,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    if local_min[0] > local_max[0] || local_min[1] > local_max[1] || local_min[2] > local_max[2] {
        return (Vec::new(), Vec::new());
    }
    let dx = (local_max[0] - local_min[0] + 1) as usize;
    let dy = (local_max[1] - local_min[1] + 1) as usize;
    let dz = (local_max[2] - local_min[2] + 1) as usize;
    let idx = |x: usize, y: usize, z: usize| (z * dy + y) * dx + x;

    let mut solid = vec![false; dx * dy * dz];
    for z in 0..dz {
        let lz = local_min[2] + z as i32;
        for y in 0..dy {
            let ly = local_min[1] + y as i32;
            for x in 0..dx {
                let lx = local_min[0] + x as i32;
                solid[idx(x, y, z)] = is_solid(get_block([lx, ly, lz]));
            }
        }
    }

    let is_exterior_open = |nx: i32, ny: i32, nz: i32| -> bool {
        if nx < local_min[0]
            || nx > local_max[0]
            || ny < local_min[1]
            || ny > local_max[1]
            || nz < local_min[2]
            || nz > local_max[2]
        {
            return true;
        }
        let ux = (nx - local_min[0]) as usize;
        let uy = (ny - local_min[1]) as usize;
        let uz = (nz - local_min[2]) as usize;
        if solid[idx(ux, uy, uz)] {
            return false;
        }
        dry_mask.is_none_or(|mask| !mask.get([nx, ny, nz]))
    };

    let mut centers: Vec<([f64; 3], u8)> = Vec::new();
    let mut corners: Vec<([f64; 3], u8)> = Vec::new();
    for z in 0..dz {
        let lz = local_min[2] + z as i32;
        for y in 0..dy {
            let ly = local_min[1] + y as i32;
            for x in 0..dx {
                if !solid[idx(x, y, z)] {
                    continue;
                }
                let lx = local_min[0] + x as i32;
                let exp_nx = is_exterior_open(lx - 1, ly, lz);
                let exp_px = is_exterior_open(lx + 1, ly, lz);
                let exp_ny = is_exterior_open(lx, ly - 1, lz);
                let exp_py = is_exterior_open(lx, ly + 1, lz);
                let exp_nz = is_exterior_open(lx, ly, lz - 1);
                let exp_pz = is_exterior_open(lx, ly, lz + 1);
                let exp_count = u8::from(exp_nx)
                    + u8::from(exp_px)
                    + u8::from(exp_ny)
                    + u8::from(exp_py)
                    + u8::from(exp_nz)
                    + u8::from(exp_pz);
                if exp_count == 0 {
                    continue;
                }

                let cx = f64::from(lx) + 0.5;
                let cy = f64::from(ly) + 0.5;
                let cz = f64::from(lz) + 0.5;
                centers.push(([cx, cy, cz], exp_count));

                // Emit inset outer edge/corner points for blocks with >= 2 exposed exterior faces
                // so 45-degree yaw/pitch hull edges cannot clip into rock past the r=0.5 sphere.
                if exp_count >= 2 {
                    const INSET: f64 = 0.48;
                    let xs: &[f64] = match (exp_nx, exp_px) {
                        (true, true) => &[-INSET, INSET],
                        (true, false) => &[-INSET],
                        (false, true) => &[INSET],
                        (false, false) => &[0.0],
                    };
                    let ys: &[f64] = match (exp_ny, exp_py) {
                        (true, true) => &[-INSET, INSET],
                        (true, false) => &[-INSET],
                        (false, true) => &[INSET],
                        (false, false) => &[0.0],
                    };
                    let zs: &[f64] = match (exp_nz, exp_pz) {
                        (true, true) => &[-INSET, INSET],
                        (true, false) => &[-INSET],
                        (false, true) => &[INSET],
                        (false, false) => &[0.0],
                    };
                    for &ox in xs {
                        for &oy in ys {
                            for &oz in zs {
                                let axes = u8::from(ox != 0.0)
                                    + u8::from(oy != 0.0)
                                    + u8::from(oz != 0.0);
                                if axes >= 2 {
                                    corners.push(([cx + ox, cy + oy, cz + oz], axes));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let select_top = |items: Vec<([f64; 3], u8)>, cap: usize| -> Vec<[f64; 3]> {
        if items.len() <= cap {
            return items.into_iter().map(|(p, _)| p).collect();
        }
        // Keep highest-exposure corner/edge tiers whole, and uniformly stride-subsample the
        // first tier that exceeds the remaining budget so flat hull faces stay evenly covered.
        let mut out = Vec::with_capacity(cap);
        for tier in (1u8..=6).rev() {
            let remaining = cap.saturating_sub(out.len());
            if remaining == 0 {
                break;
            }
            let tier_pts: Vec<[f64; 3]> = items
                .iter()
                .filter_map(|&(p, exp)| (exp == tier).then_some(p))
                .collect();
            if tier_pts.len() <= remaining {
                out.extend_from_slice(&tier_pts);
            } else {
                let step = (tier_pts.len() as f64) / (remaining as f64);
                for k in 0..remaining {
                    let pick = ((k as f64) * step) as usize;
                    if let Some(&p) = tier_pts.get(pick) {
                        out.push(p);
                    }
                }
                break;
            }
        }
        out
    };

    (
        select_top(centers, MAX_HULL_SAMPLES),
        select_top(corners, MAX_HULL_CORNER_SAMPLES),
    )
}

/// Propagate local block-light and local sky-light across `[local_min ..= local_max]`
/// using 6-connected BFS (vanilla 0..=15 attenuation).
///
/// Returns `(block_levels, sky_levels)` laid out over `(z * dy + y) * dx + x`.
pub fn compute_local_light_grid(
    get_block: impl Fn([i32; 3]) -> BlockStateId,
    local_min: [i32; 3],
    local_max: [i32; 3],
    emission: impl Fn(BlockStateId) -> u8,
    opacity: impl Fn(BlockStateId) -> u8,
) -> (Vec<u8>, Vec<u8>) {
    if local_min[0] > local_max[0] || local_min[1] > local_max[1] || local_min[2] > local_max[2] {
        return (Vec::new(), Vec::new());
    }
    let dx = (local_max[0] - local_min[0] + 1) as usize;
    let dy = (local_max[1] - local_min[1] + 1) as usize;
    let dz = (local_max[2] - local_min[2] + 1) as usize;
    let total = dx * dy * dz;
    let idx = |x: usize, y: usize, z: usize| (z * dy + y) * dx + x;

    let mut opacities = vec![0u8; total];
    let mut block_light = vec![0u8; total];
    let mut sky_light = vec![0u8; total];
    let mut b_queue: VecDeque<usize> = VecDeque::new();
    let mut s_queue: VecDeque<usize> = VecDeque::new();

    for z in 0..dz {
        let lz = local_min[2] + z as i32;
        for x in 0..dx {
            let lx = local_min[0] + x as i32;
            let mut sky = 15u8;
            for y in (0..dy).rev() {
                let ly = local_min[1] + y as i32;
                let st = get_block([lx, ly, lz]);
                let i = idx(x, y, z);
                let op = opacity(st).min(15);
                opacities[i] = op;
                let em = emission(st).min(15);
                if em > 0 {
                    block_light[i] = em;
                    b_queue.push_back(i);
                }
                if sky > 0 {
                    sky = sky.saturating_sub(op);
                    if sky > 0 {
                        sky_light[i] = sky;
                        s_queue.push_back(i);
                    }
                }
            }
        }
    }

    // Also seed full skylight 15 along open boundary cells of the bounding box
    // (SubGrids float freely in world space, so exterior air around their hull sees ambient sky).
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                if x == 0 || x + 1 == dx || y + 1 == dy || z == 0 || z + 1 == dz {
                    let i = idx(x, y, z);
                    if opacities[i] == 0 && sky_light[i] < 15 {
                        sky_light[i] = 15;
                        s_queue.push_back(i);
                    }
                }
            }
        }
    }

    let propagate = |levels: &mut [u8], queue: &mut VecDeque<usize>| {
        let sy = dx;
        let sz = dx * dy;
        while let Some(cur) = queue.pop_front() {
            let level = levels[cur];
            if level <= 1 {
                continue;
            }
            let z = cur / sz;
            let rem = cur - z * sz;
            let y = rem / sy;
            let x = rem - y * sy;

            let mut relax = |n: usize| {
                let atten = opacities[n].max(1);
                let next = level.saturating_sub(atten);
                if next > levels[n] {
                    levels[n] = next;
                    queue.push_back(n);
                }
            };
            if x > 0 {
                relax(cur - 1);
            }
            if x + 1 < dx {
                relax(cur + 1);
            }
            if y > 0 {
                relax(cur - sy);
            }
            if y + 1 < dy {
                relax(cur + sy);
            }
            if z > 0 {
                relax(cur - sz);
            }
            if z + 1 < dz {
                relax(cur + sz);
            }
        }
    };

    propagate(&mut block_light, &mut b_queue);
    propagate(&mut sky_light, &mut s_queue);
    (block_light, sky_light)
}
