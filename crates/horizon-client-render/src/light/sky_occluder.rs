//! Horizon-Abyssal Pillar 3: a compact per-column skylight summary of one chunk.
//!
//! A tall column (6016 blocks, 376 sections) is lit as a whole by `light_chunk`, but
//! only the vertical bands that can hold anything other than uniform skylight are
//! flooded (`active_sections`). Which bands those are comes from this summary: the
//! exact `ChunkSkyLightSources` boundary of every column (the lowest Y that still
//! sees the sky directly), the vertical fade below it, and which sections hold
//! partial geometry or light emitters.
//!
//! The summary is derived from the column's blocks alone, never from what is meshed
//! or resident on the GPU (Pillar 2 windows meshes vertically). That is what keeps a
//! cave whose ceiling sits hundreds of blocks higher, in a section no mesh exists
//! for, dark: the classic Cubic Chunks skylight leak cannot happen, because the
//! ceiling is always part of the column the summary is built from.
//!
//! It is never persisted (rebuilding it costs one walk down each column with
//! uniform sections skipped in O(1)), so it can never go stale against the blocks.
use super::LightTables;
use crate::chunk::Chunk;
use crate::section_mask::SectionMask;
use horizon_core::geometry::Direction;

/// No such Y in the column.
pub const NO_Y: i16 = i16::MIN;

/// What a column's skylight looks like, per `z << 4 | x` column of one chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkyOccluder {
    /// The column's lowest block Y.
    pub min_y: i32,
    /// One above the column's highest block.
    pub max_y: i32,
    /// `ChunkSkyLightSources`: the lowest world Y whose block still gets direct
    /// skylight 15 (every block at or above it does). `min_y` when the sky reaches
    /// the column's bottom.
    pub lowest_sky_source: [i16; 256],
    /// The highest world Y whose block is fully opaque to light (dampening 15),
    /// [`NO_Y`] when the column has none.
    pub top_opaque_y: [i16; 256],
    /// The highest world Y at or below which direct vertical skylight is 0: every
    /// cave below it is dark unless light reaches it sideways or from an emitter.
    /// [`NO_Y`] when vertical skylight never fades to 0 inside the column.
    pub sky_zero_y: [i16; 256],
    /// CSR: the vertical skylight levels of the blocks between `lowest_sky_source`
    /// and `sky_zero_y`, top down (`fade[run_start[c]..run_start[c + 1]]`).
    fade: Vec<u8>,
    run_start: [u16; 257],
    /// Sections holding a block that is neither air nor part of a uniform fully
    /// opaque section.
    pub section_partial: SectionMask,
    /// Sections whose palette may hold a light emitter (or a `dynamic_light` state).
    pub section_emissive: SectionMask,
}

impl SkyOccluder {
    /// The summary of `chunk`'s blocks, with `tables`' light rules.
    pub fn build(chunk: &Chunk, tables: &LightTables) -> Self {
        let min_y = chunk.min_y();
        let max_y = chunk.max_y();
        let mut sources = [0u16; 256];
        column_sources(chunk, tables, &mut sources);
        let mut lowest_sky_source = [0i16; 256];
        let mut top_opaque_y = [NO_Y; 256];
        let mut sky_zero_y = [NO_Y; 256];
        let mut fade = Vec::new();
        let mut run_start = [0u16; 257];
        let sections = chunk.sections.len();
        for col in 0..256 {
            let lss = i32::from(sources[col]);
            lowest_sky_source[col] = (min_y + lss) as i16;
            // Direct vertical skylight below the boundary: what a downward-only
            // flood from the source would give, one block at a time.
            let mut level = 15u8;
            let mut y = lss;
            let mut from = cell(chunk, tables, col, lss.min(sections as i32 * 16 - 1));
            while y > 0 {
                let ny = y - 1;
                let to = cell(chunk, tables, col, ny);
                let blocked = (from | to) >= 16
                    && tables.packed_blocked(from, to, Direction::Down as usize);
                let damp = (to & 0xF).max(1) as u8;
                level = if blocked { 0 } else { level.saturating_sub(damp) };
                if level == 0 {
                    sky_zero_y[col] = (min_y + ny) as i16;
                    break;
                }
                fade.push(level);
                from = to;
                y = ny;
            }
            run_start[col + 1] = fade.len() as u16;
            for s in (0..sections).rev() {
                let section = &chunk.sections[s];
                if section.is_uniform(0) {
                    continue;
                }
                if section.blocks.bits() == 0 {
                    if tables.dampening(section.get(0)) >= 15 {
                        top_opaque_y[col] = (min_y + s as i32 * 16 + 15) as i16;
                        break;
                    }
                    continue;
                }
                let found = (0..16).rev().find(|&ly| {
                    tables.dampening(section.get((ly << 8) | col)) >= 15
                });
                if let Some(ly) = found {
                    top_opaque_y[col] = (min_y + s as i32 * 16 + ly as i32) as i16;
                    break;
                }
            }
        }
        let mut section_partial = SectionMask::EMPTY;
        for (s, section) in chunk.sections.iter().enumerate() {
            let uniform_opaque =
                section.blocks.bits() == 0 && tables.dampening(section.get(0)) >= 15;
            if !section.is_uniform(0) && !uniform_opaque {
                section_partial.insert(s);
            }
        }
        Self {
            min_y,
            max_y,
            lowest_sky_source,
            top_opaque_y,
            sky_zero_y,
            fade,
            run_start,
            section_partial,
            section_emissive: emissive_sections(chunk, tables),
        }
    }

    /// The direct vertical skylight (0..=15) at world `y` of column `x`, `z`
    /// (chunk-local): 15 at or above the lowest sky source, then the fade below it,
    /// 0 at and below `sky_zero_y`. A lower bound of the final skylight there
    /// (light that comes in sideways can add to it), and exactly 0 in any cave whose
    /// ceiling the column holds, however far above.
    pub fn sky_at(&self, x: i32, z: i32, y: i32) -> u8 {
        let col = (((z & 15) << 4) | (x & 15)) as usize;
        let lss = i32::from(self.lowest_sky_source[col]);
        if y >= lss {
            return 15;
        }
        let zero = self.sky_zero_y[col];
        if zero != NO_Y && y <= i32::from(zero) {
            return 0;
        }
        let i = (lss - 1 - y) as usize;
        let (start, end) = (
            usize::from(self.run_start[col]),
            usize::from(self.run_start[col + 1]),
        );
        if start + i < end {
            self.fade[start + i]
        } else {
            0
        }
    }

    /// Heap bytes it holds beyond its fixed arrays.
    pub fn heap_bytes(&self) -> usize {
        self.fade.capacity()
    }
}

/// The packed light info (`type << 4 | dampening`) of column `col`'s block at
/// local `y` (from the column's bottom).
#[inline]
fn cell(chunk: &Chunk, tables: &LightTables, col: usize, y: i32) -> u16 {
    let section = &chunk.sections[(y >> 4) as usize];
    tables.packed[section.get((((y & 15) as usize) << 8) | col) as usize]
}

/// Each column's lowest sky source as a local Y (from the column's bottom): the
/// same boundary `light_chunk`'s raycast and `lowest_sky_source` find (the top
/// block always sees the sky; the sky runs down while no edge is occluded), with a
/// uniform section that lets light through itself skipped in one step.
pub(super) fn column_sources(chunk: &Chunk, tables: &LightTables, out: &mut [u16; 256]) {
    let sections = chunk.sections.len();
    if sections == 0 {
        out.fill(0);
        return;
    }
    let packed = &tables.packed;
    for (col, slot) in out.iter_mut().enumerate() {
        let mut s = sections - 1;
        let mut section = &chunk.sections[s];
        let mut y = (sections * 16 - 1) as i32;
        let mut top = packed[section.get((15 << 8) | col) as usize];
        let mut found = 0;
        while y > 0 {
            let next_y = y - 1;
            let next_s = (next_y >> 4) as usize;
            if next_s != s {
                s = next_s;
                section = &chunk.sections[s];
            }
            if section.blocks.bits() == 0 {
                let state = packed[section.get(0) as usize];
                if state == top && !tables.packed_edge_occluded(top, top) {
                    y = s as i32 * 16;
                    continue;
                }
            }
            let bottom = packed[section.get((((next_y & 15) as usize) << 8) | col) as usize];
            if tables.packed_edge_occluded(top, bottom) {
                found = y;
                break;
            }
            top = bottom;
            y = next_y;
        }
        *slot = found as u16;
    }
}

/// The sections of `chunk` that may emit light: a uniform emitting state, a list
/// palette holding one, or a global palette (which may hold any).
pub(super) fn emissive_sections(chunk: &Chunk, tables: &LightTables) -> SectionMask {
    let mut mask = SectionMask::EMPTY;
    for (s, section) in chunk.sections.iter().enumerate() {
        if section.is_uniform(0) {
            continue;
        }
        let emits = if section.blocks.bits() == 0 {
            tables.info[section.get(0) as usize] > 0xFFFF
        } else {
            match section.blocks.palette() {
                Some(list) => list.iter().any(|&id| tables.info[id as usize] > 0xFFFF),
                None => true,
            }
        };
        if emits {
            mask.insert(s);
        }
    }
    mask
}
