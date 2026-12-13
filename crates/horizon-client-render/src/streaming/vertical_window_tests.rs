//! Horizon-Abyssal Pillar 2 regressions: in a 6016-block column (376 sections) the
//! sections known to mesh empty take no mesh job and no video memory, only the sections
//! within the vertical window around the camera (and the surface band) are meshed, the
//! rest wait, and a dive from the peaks to the trench floor keeps what is resident flat.
use super::*;
use crate::chunk::{ColumnLayout, block_strategy};
use crate::mesher::ALL_VISIBLE;
use horizon_core::paletted::PalettedContainer;

const STONE: u32 = 1;
const WATER: u32 = 2;

fn layout() -> ColumnLayout {
    ColumnLayout::new(-4096, 6016).expect("6016-block layout")
}

fn fill(chunk: &mut Chunk, lo: i32, hi: i32, state: u32) {
    let layout = chunk.layout();
    for y in (lo..hi).step_by(16) {
        let s = layout.section_index(y).unwrap();
        Arc::make_mut(&mut chunk.sections[s]).blocks = PalettedContainer::new(block_strategy(), state);
    }
}

/// The abyssal ocean: stone to y 895 (section 311), sea to 911 (section 312), air above.
fn ocean_chunk(x: i32, z: i32) -> Chunk {
    let mut c = Chunk::with_layout(x, z, layout());
    fill(&mut c, -4096, 896, STONE);
    fill(&mut c, 896, 912, WATER);
    c
}

/// The mesher's early returns, for the plumbing: uniform air is open; a uniform
/// section whose six neighbours hold only its own state draws nothing.
fn skip(region: &[[Option<&Chunk>; 3]; 3], sy: i32) -> Option<u64> {
    let centre = region[1][1]?;
    let section = centre.sections.get(sy as usize)?;
    if section.is_uniform(0) {
        return Some(ALL_VISIBLE);
    }
    if section.blocks.bits() != 0 {
        return None;
    }
    let id = section.blocks.get(0);
    let base = centre.min_y() + sy * 16;
    let same = |c: Option<&Chunk>, y: i32| {
        c.is_none_or(|c| c.section_at(y).is_ok_and(|s| s.is_uniform(id)))
    };
    let surrounded = same(Some(centre), base - 1)
        && same(Some(centre), base + 16)
        && same(region[0][1], base)
        && same(region[2][1], base)
        && same(region[1][0], base)
        && same(region[1][2], base);
    surrounded.then_some(if id == STONE { 0 } else { ALL_VISIBLE })
}

fn settings() -> MeshSettings {
    MeshSettings {
        nether: false,
        shader_pack_lighting: false,
        separate_ao: false,
        shader_pack: false,
        looks: false,
        zoom: BiomeZoom::new(0),
        blend_radius: 0,
        smooth_lighting: true,
        cutout_leaves: true,
        better_grass_mode: Default::default(),
        opaque_ice: false,
        translucent_layers: Arc::from([]),
        block_layers: Arc::default(),
        leaf_culling: LeafCullingMode::Off,
    }
}

#[test]
fn the_window_covers_vanilla_columns_whole() {
    assert_eq!(VerticalWindow::new(4, 20, 24), None);
    assert_eq!(VerticalWindow::new(4, 20, 41), None);
    let window = VerticalWindow::new(200, 20, 376).unwrap();
    assert!(window.contains(180, None) && window.contains(220, None));
    assert!(!window.contains(179, None) && !window.contains(221, None));
    // From a peak (section 370) the sea surface (312) is far below: its band is kept.
    let high = VerticalWindow::new(370, 20, 376).unwrap();
    let band = high.surface_band(312, 300);
    assert_eq!(band, Some((298, 314)));
    assert!(high.contains(312, band) && high.contains(298, band) && !high.contains(297, band));
    // Deep underwater (section 68) drops the surface band so peaks/sea surface evict cleanly.
    assert_eq!(VerticalWindow::new(68, 20, 376).unwrap().surface_band(312, 312), None);
    // Near the surface the camera band holds it already.
    assert_eq!(VerticalWindow::new(320, 20, 376).unwrap().surface_band(312, 312), None);
    assert_eq!(high.evicting().reach(), 24);
    // Strict subset invariant: active ⊆ evicting for every camera & surface/canyon pair
    // (zero hysteresis thrashing across every threshold).
    for (surface, lowest) in [(312, 312), (312, 290), (374, 312), (50, 50)] {
        for cam in 0..376 {
            let active = VerticalWindow::new(cam, 20, 376).unwrap();
            let evict = active.evicting();
            let a_band = active.surface_band(surface, lowest);
            let e_band = evict.surface_band(surface, lowest);
            for sy in 0..376 {
                if active.contains(sy, a_band) {
                    assert!(
                        evict.contains(sy, e_band),
                        "active section {sy} evicted at cam {cam} (surface {surface}, lowest {lowest})"
                    );
                }
            }
        }
    }
}

/// A 376-section ocean column meshed from deep underwater (-3000) and from a mountain
/// peak (+1900): uniform air/water/buried-stone sections take no mesh job and 0 VRAM;
/// diving deep meshes only the nearby cave (surface band evicted); viewing from the peak
/// keeps the sea surface band resident while deferring deep caves.
#[test]
fn uniform_sections_take_no_job_and_far_ones_wait_outside_the_window() {
    let mut world = World::new(horizon_world::registry::BlockStateId(0), 0);
    for z in -1..=1 {
        for x in -1..=1 {
            let mut c = ocean_chunk(x, z);
            if (x, z) == (0, 0) {
                c.set(0, 911, 0, STONE); // the sea surface's section holds a reef block
                c.set(5, -2995, 5, 0); // a cave near the deep camera (section 68)
                c.set(5, 0, 5, 0); // a mid-depth cave (section 256)
            }
            world.chunks.insert((x, z), Arc::new(c));
        }
    }
    world
        .dirty_sections
        .insert_column_mask((0, 0), SectionMask::below(376));
    let camera = layout().section_index(-3000).unwrap() as i32;
    assert_eq!(camera, 68);
    let window = VerticalWindow::new(camera, 20, 376);
    let (mut skipped, mut deferred, mut newly) = (Vec::new(), FxHashMap::default(), Vec::new());
    let mut pre = PreMesh {
        window,
        skip: Some(&skip),
        skipped: &mut skipped,
        deferred: &mut deferred,
        newly_deferred: &mut newly,
    };
    let mut candidates = vec![(0i64, 0, 0, SectionMask::below(376))];
    let (mut meshed, mut meshing) = (FxHashSet::default(), FxHashMap::default());
    let (mut sequence, mut order, mut jobs) = (0u64, 0u64, Vec::new());
    let submitted = submit_mesh_candidates(
        &mut world,
        &mut candidates,
        1000,
        &settings(),
        &mut meshed,
        &mut meshing,
        &mut sequence,
        &mut order,
        &mut jobs,
        &mut pre,
    );
    let mut meshed_sections: Vec<i32> = jobs
        .iter()
        .filter_map(|q| match &q.job {
            Job::Mesh(_, sy, _, _, _, _) => Some(*sy),
            _ => None,
        })
        .collect();
    meshed_sections.sort_unstable();
    // Deep underwater: only the cave near the camera (67, 68, 69) gets mesh jobs; the sea
    // surface (311, 312), mid cave (255..=257) and bottom world face (0) wait outside.
    assert_eq!(meshed_sections, vec![67, 68, 69]);
    assert_eq!(submitted, 3);
    let far: Vec<usize> = deferred[&(0, 0)].iter().collect();
    assert_eq!(far, vec![0, 255, 256, 257, 311, 312]);
    assert_eq!(newly.len(), 6);
    // Everything else took no job: 367 uniform sections, whose empty meshes take 0 VRAM.
    assert_eq!(skipped.len(), 376 - 3 - 6);
    for &((_, sy, _), visibility) in &skipped {
        let mesh = SectionMesh {
            visibility,
            ..SectionMesh::default()
        };
        assert_eq!(upload_mesh_bytes(&mesh), 0, "section {sy}");
    }
    let buried = skipped.iter().find(|((_, sy, _), _)| *sy == 100).unwrap();
    assert_eq!(buried.1, 0, "buried stone shuts every face");
    let sky = skipped.iter().find(|((_, sy, _), _)| *sy == 370).unwrap();
    assert_eq!(sky.1, ALL_VISIBLE, "air connects every face");
    assert!(world.dirty_sections.is_empty());

    // Now stand on a high peak (+1900, section 374): the high-altitude surface band keeps
    // the sea surface (311, 312) meshed while deep caves stay deferred.
    world
        .dirty_sections
        .insert_column_mask((0, 0), SectionMask::below(376));
    let peak = layout().section_index(1900).unwrap() as i32;
    assert_eq!(peak, 374);
    let (mut skipped2, mut deferred2, mut newly2) = (Vec::new(), FxHashMap::default(), Vec::new());
    let mut pre2 = PreMesh {
        window: VerticalWindow::new(peak, 20, 376),
        skip: Some(&skip),
        skipped: &mut skipped2,
        deferred: &mut deferred2,
        newly_deferred: &mut newly2,
    };
    let mut candidates2 = vec![(0i64, 0, 0, SectionMask::below(376))];
    let (mut meshed2, mut meshing2) = (FxHashSet::default(), FxHashMap::default());
    let mut jobs2 = Vec::new();
    let submitted2 = submit_mesh_candidates(
        &mut world,
        &mut candidates2,
        1000,
        &settings(),
        &mut meshed2,
        &mut meshing2,
        &mut sequence,
        &mut order,
        &mut jobs2,
        &mut pre2,
    );
    let mut peak_sections: Vec<i32> = jobs2
        .iter()
        .filter_map(|q| match &q.job {
            Job::Mesh(_, sy, _, _, _, _) => Some(*sy),
            _ => None,
        })
        .collect();
    peak_sections.sort_unstable();
    assert_eq!(peak_sections, vec![311, 312]);
    assert_eq!(submitted2, 2);
    let peak_far: Vec<usize> = deferred2[&(0, 0)].iter().collect();
    assert_eq!(peak_far, vec![0, 67, 68, 69, 255, 256, 257]);
}

/// A dive from the peaks (section 375) to the trench floor (section 0), and a teleport
/// back up: after every eviction what is resident lies within the window (plus its
/// hysteresis and the high-altitude surface band), so its count, and the video memory it
/// takes, stays flat instead of growing with the depth dived.
#[test]
fn diving_through_376_sections_keeps_resident_meshes_flat() {
    let columns: Vec<(i32, i32)> = (-4..=4)
        .flat_map(|z| (-4..=4).map(move |x| (x, z)))
        .collect();
    // Non-empty sections per column: a cave every 8 sections, the sea floor relief,
    // the stone top and the reef at the surface.
    let solid = |x: i32, z: i32, sy: i32| {
        (sy + x * 3 + z * 5).rem_euclid(8) == 0 || (310..=312).contains(&sy)
    };
    let surface = 312;
    let mut resident: FxHashSet<(i32, i32, i32)> = FxHashSet::default();
    let mut peak = 0usize;
    let step = |camera: i32, resident: &mut FxHashSet<(i32, i32, i32)>| -> usize {
        let window = VerticalWindow::new(camera, 20, 376).unwrap();
        // Evict first (`Renderer::evict_vertical_window`), then mesh what the window holds.
        let evicting = window.evicting();
        let evict_band = evicting.surface_band(surface, surface);
        resident.retain(|&(_, sy, _)| evicting.contains(sy, evict_band));
        let band = window.surface_band(surface, surface);
        for &(x, z) in &columns {
            for sy in 0..376 {
                if solid(x, z, sy) && window.contains(sy, band) {
                    resident.insert((x, sy, z));
                }
            }
        }
        for &(_, sy, _) in resident.iter() {
            assert!(evicting.contains(sy, evict_band));
        }
        resident.len()
    };
    let bound = columns.len() * ((2 * 24 + 1) / 8 + 2 + 3);
    for camera in (0..376).rev() {
        let count = step(camera, &mut resident);
        peak = peak.max(count);
        assert!(count <= bound, "camera {camera}: {count} resident > {bound}");
    }
    // From the peaks, the sea surface was resident.
    let at_peak = step(375, &mut resident);
    assert!(resident.iter().any(|&(_, sy, _)| sy == 312));
    // A teleport back down to the floor evicts EVERYTHING above (including sea surface!).
    step(2, &mut resident);
    assert!(resident.iter().all(|&(_, sy, _)| sy <= 2 + 24));
    assert!(!resident.iter().any(|&(_, sy, _)| sy == 312));
    // Flat: the deepest dive costs no more than standing on the peak (within one band).
    let flat_bound = at_peak + columns.len() * 6;
    assert!(peak <= flat_bound, "peak {peak} vs {flat_bound}");
}

/// Evicting vertically distant sections removes only their resident entries while leaving
/// cave-culling visibility (`Occlusion`) untouched and bit-identical at 6,016 blocks.
#[test]
fn vertical_eviction_keeps_resident_bounded_and_occlusion_identical() {
    use crate::gfx::occlusion::Occlusion;
    use crate::gfx::resident::Resident;
    use glam::DVec3;

    let sections = 376;
    let mut occlusion = Occlusion::new(-4096, sections as i32);
    let mut resident: Resident<u32> = Resident::default();
    resident.set_min_y(-4096);
    for x in -1..=1 {
        for z in -1..=1 {
            for sy in 0..sections {
                // Open air above 312, water/cave corridor at 68, sealed stone elsewhere.
                let vis = if sy >= 312 || sy == 68 { ALL_VISIBLE } else { 0 };
                occlusion.set((x, sy as i32, z), vis);
                if sy == 68 || sy == 312 {
                    resident.insert((x, sy as i32, z), sy as u32);
                }
            }
        }
    }
    let cam = DVec3::new(8.0, -4096.0 + 68.0 * 16.0 + 8.0, 8.0);
    occlusion.settle(cam, 6);
    let cam_sec = (0, 68, 0);
    assert_eq!(occlusion.visible_for_camera((0, 68, 0), cam_sec), Some(true));
    assert_eq!(occlusion.visible_for_camera((1, 68, 0), cam_sec), Some(true));
    assert_eq!(occlusion.visible_for_camera((0, 70, 0), cam_sec), Some(false));
    let before: Vec<_> = (-1..=1)
        .flat_map(|x| (-1..=1).map(move |z| (x, 68, z)))
        .chain([(0, 70, 0), (0, 66, 0)])
        .map(|k| occlusion.visible_for_camera(k, cam_sec))
        .collect();
    // Evict everything outside the deep camera's window (section 312 leaves Resident).
    let evict = VerticalWindow::new(68, 20, sections).unwrap().evicting();
    let (lo, hi) = evict.band();
    let evicted = resident.keys_outside(lo, hi, |(_, sy, _)| !evict.contains(sy, None));
    assert_eq!(evicted.len(), 9);
    for &key in &evicted {
        assert_eq!(key.1, 312);
        resident.remove(key);
    }
    assert_eq!(resident.len(), 9);
    // Occlusion was never cleared by vertical eviction: visibility queries stay bit-identical.
    let after: Vec<_> = (-1..=1)
        .flat_map(|x| (-1..=1).map(move |z| (x, 68, z)))
        .chain([(0, 70, 0), (0, 66, 0)])
        .map(|k| occlusion.visible_for_camera(k, cam_sec))
        .collect();
    assert_eq!(before, after);
}
