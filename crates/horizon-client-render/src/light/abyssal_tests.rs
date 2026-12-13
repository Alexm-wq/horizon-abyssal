//! Horizon-Abyssal Pillar 3 regressions: a 6016-block column (`-4096..+1919`, 376 sections)
//! lit in strips matches one flood over the whole column bit for bit, caves under a
//! ceiling hundreds of blocks higher stay dark, the sea fades out 15 blocks down, and a
//! worker's light scratch stays bounded however tall the column.
use super::*;
use crate::chunk::{ColumnLayout, block_strategy};
use horizon_core::paletted::PalettedContainer;

const AIR: u32 = 0;
const STONE: u32 = 1;
const TORCH: u32 = 2;
const WATER: u32 = 4;
const MIN_Y: i32 = -4096;
const HEIGHT: i32 = 6016;

/// `tests::tables()` (air, stone, torch emitting 14, bottom slab) and water, which
/// dampens light by 1 as vanilla's does.
fn abyssal_tables() -> LightTables {
    let mut cells = super::tests::tables().cells;
    cells.push(Cell {
        dampening: 1,
        emission: 0,
        dynamic: false,
        shaped: false,
        faces: [EMPTY; 6],
    });
    LightTables::from_parts(
        cells,
        vec![false, true, false, true, true, true, false, true, false],
        3,
    )
}

fn layout() -> ColumnLayout {
    ColumnLayout::new(MIN_Y, HEIGHT).expect("6016-block layout")
}

/// Sections `lo..hi` (world Y, section aligned) of `chunk` made uniform `state`.
fn fill(chunk: &mut Chunk, lo: i32, hi: i32, state: u32) {
    let layout = chunk.layout();
    for y in (lo..hi).step_by(16) {
        let s = layout.section_index(y).expect("inside the column");
        Arc::make_mut(&mut chunk.sections[s]).blocks = PalettedContainer::new(block_strategy(), state);
    }
}

/// The abyssal world's 3x3 around chunk (0, 0): stone up to y 895, sea from 896 to 911.
/// The centre holds a sealed cave at y -405..-395 (1,290 blocks of stone above it) and a
/// torch-lit cave at -3600. With `shaft`, chunk (1, 0) holds a one-wide shaft open to the
/// sky from the sea surface down to -3000, joined to the centre by a tunnel at -2990.
fn abyssal_region(shaft: bool) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    for cz in -1..=1 {
        for cx in -1..=1 {
            let mut c = Chunk::with_layout(cx, cz, layout());
            fill(&mut c, MIN_Y, 896, STONE);
            fill(&mut c, 896, 912, WATER);
            if (cx, cz) == (0, 0) {
                for y in -405..=-395 {
                    for z in 2..14 {
                        for x in 2..14 {
                            c.set(x, y, z, AIR);
                        }
                    }
                }
                for y in -3600..=-3590 {
                    for z in 4..12 {
                        for x in 4..12 {
                            c.set(x, y, z, AIR);
                        }
                    }
                }
                c.set(8, -3595, 8, TORCH);
                if shaft {
                    for x in 8..16 {
                        c.set(x, -2990, 8, AIR);
                    }
                }
            }
            if shaft && (cx, cz) == (1, 0) {
                for y in -3000..912 {
                    c.set(0, y, 8, AIR);
                }
            }
            chunks.push(c);
        }
    }
    chunks
}

fn region_of(chunks: &[Chunk], keep: impl Fn(usize, usize) -> bool) -> [[Option<&Chunk>; 3]; 3] {
    std::array::from_fn(|dz| {
        std::array::from_fn(|dx| (dz == 1 && dx == 1 || keep(dz, dx)).then(|| &chunks[dz * 3 + dx]))
    })
}

fn at(lights: &[Light], x: i32, y: i32, z: i32) -> u8 {
    let s = layout().section_index(y).expect("inside the column");
    lights[s].get(crate::chunk::index(x, y, z))
}

fn assert_same(got: &[Light], want: &[Light], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: section count");
    for (s, (g, w)) in got.iter().zip(want).enumerate() {
        for i in 0..4096 {
            assert_eq!(
                g.get(i),
                w.get(i),
                "{what}: section {s} (y {}) index {i}",
                MIN_Y + s as i32 * 16 + (i >> 8) as i32
            );
        }
    }
}

/// Strips of at most 64 sections with one section of halo give, for every section of
/// the 376, exactly what one flood over the whole column gives: open shaft, sea,
/// sealed caves, an emitter, with every neighbour present and with some missing.
#[test]
fn banded_light_matches_the_whole_column_flood_at_6016_blocks() {
    let tables = abyssal_tables();
    for shaft in [true, false] {
        let chunks = abyssal_region(shaft);
        let patterns: [(&str, fn(usize, usize) -> bool); 3] = [
            ("full 3x3", |_, _| true),
            ("corners missing", |dz, dx| (dz + dx) % 2 == 1),
            ("only the shaft neighbour", |dz, dx| dz == 1 && dx == 2),
        ];
        for (name, keep) in patterns {
            let region = region_of(&chunks, keep);
            for sky in [true, false] {
                let want = light_chunk_full_with_scratch(&region, &tables, sky, &mut LightScratch::new());
                let got = light_chunk(&region, &tables, sky);
                assert_same(&got, &want, &format!("shaft {shaft}, {name}, sky {sky}"));
            }
        }
    }
}

/// The classic Cubic Chunks leak: a cave whose ceiling lies 1,290 blocks higher, in
/// sections no strip floods and no mesh exists for, still gets skylight 0. The summary
/// knows the ceiling from the column's blocks, not from what is resident.
#[test]
fn a_cave_under_a_ceiling_far_above_gets_no_skylight() {
    let tables = abyssal_tables();
    let chunks = abyssal_region(false);
    let centre = &chunks[4];
    let occluder = SkyOccluder::build(centre, &tables);
    assert_eq!(occluder.top_opaque_y[8 * 16 + 8], 895);
    assert_eq!(occluder.lowest_sky_source[8 * 16 + 8], 912);
    for y in [-405, -400, -395, -3600, -3595] {
        assert_eq!(occluder.sky_at(8, 8, y), 0, "vertical skylight at y {y}");
    }
    let lights = light_chunk(&region_of(&chunks, |_, _| true), &tables, true);
    for y in -405..=-395 {
        for (x, z) in [(2, 2), (8, 8), (13, 13)] {
            assert_eq!(at(&lights, x, y, z) >> 4, 0, "cave sky at ({x}, {y}, {z})");
        }
    }
    // Nothing between the cave and the sea floor holds an emitter or a sky source within
    // reach: those sections are never flooded at all, they come out uniform and dark.
    let cave = layout().section_index(-400).unwrap();
    assert!(matches!(lights[cave], Light::Uniform(0)));
    // The torch-lit cave 3,500 blocks down: block light only, never sky.
    assert_eq!(at(&lights, 8, -3595, 8), 14);
    assert_eq!(at(&lights, 8, -3595, 5) >> 4, 0);
    assert_eq!(at(&lights, 8, -3595, 5) & 15, 11);
}

/// Sunlight fades through the sea one level per block (15 at the surface's air, 1 at
/// y 898, 0 at 897 and below) both in the summary and in the light job; an open shaft
/// next to the centre lights a tunnel 3,900 blocks down sideways, 15 minus the distance.
#[test]
fn the_sea_fades_out_and_an_open_shaft_lights_its_tunnel() {
    let tables = abyssal_tables();
    let chunks = abyssal_region(true);
    let occluder = SkyOccluder::build(&chunks[4], &tables);
    assert_eq!(occluder.sky_at(2, 2, 912), 15);
    assert_eq!(occluder.sky_at(2, 2, 911), 14);
    assert_eq!(occluder.sky_at(2, 2, 898), 1);
    assert_eq!(occluder.sky_at(2, 2, 897), 0);
    assert_eq!(occluder.sky_zero_y[2 * 16 + 2], 897);
    let lights = light_chunk(&region_of(&chunks, |_, _| true), &tables, true);
    assert_eq!(at(&lights, 2, 912, 2) >> 4, 15);
    assert_eq!(at(&lights, 2, 898, 2) >> 4, 1);
    assert_eq!(at(&lights, 2, 897, 2) >> 4, 0);
    // The tunnel at y -2990 runs from the shaft (world x 16) into the centre.
    for x in 8..16 {
        assert_eq!(at(&lights, x, -2990, 8) >> 4, (15 - (16 - x)) as u8, "tunnel at x {x}");
    }
    // The sealed cave beside the shaft's stone wall stays dark.
    assert_eq!(at(&lights, 13, -400, 8) >> 4, 0);
}

/// However tall the column, a worker's scratch holds at most one strip: 64 sections and
/// one section of halo above and below, 48 x 48 columns (about 7.3 MB), where one flood
/// over 6016 blocks took 41.6 MB.
#[test]
fn light_scratch_stays_bounded_on_a_6016_block_column() {
    let tables = abyssal_tables();
    let chunks = abyssal_region(true);
    let region = region_of(&chunks, |_, _| true);
    let mut scratch = LightScratch::new();
    let _ = light_chunk_with_scratch(&region, &tables, true, &mut scratch);
    let cap = W * W * (MAX_STRIP_SECTIONS + 2) * 16;
    assert!(scratch.states.capacity() <= cap, "{}", scratch.states.capacity());
    assert!(scratch.light.capacity() <= cap, "{}", scratch.light.capacity());
    let bytes = scratch.states.capacity() * 2 + scratch.light.capacity();
    assert!(bytes <= 7_400_000, "{bytes} bytes of light scratch");
    // Without the shaft only the sea surface and the torch-lit cave are flooded.
    let chunks = abyssal_region(false);
    let region = region_of(&chunks, |_, _| true);
    let mut scratch = LightScratch::new();
    let _ = light_chunk_with_scratch(&region, &tables, true, &mut scratch);
    assert!(scratch.states.capacity() <= W * W * 6 * 16, "{}", scratch.states.capacity());
}

/// Blueprint §6 Test 4: breaking a single ceiling block 300+ blocks above a deep cave
/// brings full skylight down to the cave floor via incremental `relight`, and sealing
/// that ceiling block returns the cave floor to skylight 0.
#[test]
fn breaking_and_sealing_a_ceiling_far_above_relights_the_cave() {
    let tables = abyssal_tables();
    let mut c = Chunk::with_layout(0, 0, layout());
    // Solid stone floor up to y = -417 (section-aligned -4096..-416), enclosed 14x14
    // vertical chamber from -416..-100 with solid perimeter walls (so missing neighbours
    // cannot bleed sky in sideways) and a solid stone ceiling at y = -100 (316 blocks
    // above the floor, far outside a local vertical mesh window).
    fill(&mut c, MIN_Y, -416, STONE);
    fill(&mut c, -416, -96, STONE);
    for y in -416..-100 {
        for z in 1..15 {
            for x in 1..15 {
                c.set(x, y, z, AIR);
            }
        }
    }
    for y in -99..-96 {
        for z in 0..16 {
            for x in 0..16 {
                c.set(x, y, z, AIR);
            }
        }
    }
    let mut region: [[Option<&Chunk>; 3]; 3] = Default::default();
    region[1][1] = Some(&c);
    let lights = light_chunk(&region, &tables, true);
    for (s, l) in lights.into_iter().enumerate() {
        Arc::make_mut(&mut c.sections[s]).light = l;
    }
    c.lit = true;
    let mut world: FxHashMap<(i32, i32), Arc<Chunk>> = FxHashMap::default();
    world.insert((0, 0), Arc::new(c));
    let sky_at = |w: &FxHashMap<(i32, i32), Arc<Chunk>>, x: i32, y: i32, z: i32| -> u8 {
        let s = layout().section_index(y).unwrap();
        w[&(0, 0)].sections[s].light(crate::chunk::index(x, y, z)) >> 4
    };
    assert_eq!(sky_at(&world, 8, -416, 8), 0, "sealed cave floor starts dark");
    // Punch a 1-block skylight hole at y = -100 (316 blocks above the floor).
    Arc::make_mut(world.get_mut(&(0, 0)).unwrap()).set(8, -100, 8, AIR);
    let mut changes = LightChanges::default();
    relight(&mut world, &tables, true, &[(8, -100, 8)], false, &mut changes);
    assert_eq!(sky_at(&world, 8, -416, 8), 15, "sunlight reaches floor 316 blocks below");
    assert_eq!(sky_at(&world, 9, -416, 8), 14, "sunlight spreads across cave floor");
    // Seal the ceiling hole again: cave returns cleanly to skylight 0.
    Arc::make_mut(world.get_mut(&(0, 0)).unwrap()).set(8, -100, 8, STONE);
    let mut changes2 = LightChanges::default();
    relight(&mut world, &tables, true, &[(8, -100, 8)], false, &mut changes2);
    assert_eq!(sky_at(&world, 8, -416, 8), 0, "sealing ceiling restores pitch-black cave");
    assert_eq!(sky_at(&world, 9, -416, 8), 0, "sealing ceiling clears lateral spread");
}
