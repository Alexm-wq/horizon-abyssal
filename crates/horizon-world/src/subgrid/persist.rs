//! Atomic gzipped NBT persistence (`<world>/subgrids/<id>.nbt`) for movable [`SubGrid`]s.
//!
//! Stores authoritative pose, tight bounds, paletted `16^3` sections + light, explicit
//! `DryMask` overrides, and rigidly docked Moonpool entities. `DryMask` and `hull_samples`
//! are never persisted on disk — they regenerate deterministically (`< 0.1 ms`) on load.

use super::{DEFAULT_SUBGRID_BLOCK_STRATEGY, DockedLocalPose, SubGrid, SubGridSection};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use horizon_core::nbt::{Compound, JavaString, Limits, NamedTag, Tag, read_named, write_named};
use horizon_core::paletted::PalettedContainer;
use horizon_core::subgrid::{SubGridId, SubGridPose, quat_normalize};
use horizon_core::version::DATA_VERSION;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// On-disk SubGrid schema version.
pub const SUBGRID_SCHEMA_VERSION: i8 = 1;

/// Error returned while encoding, decoding, saving, or loading a [`SubGrid`] NBT file.
#[derive(Debug)]
pub enum PersistError {
    Io(std::io::Error),
    Nbt(String),
    Format(&'static str),
}

impl fmt::Display for PersistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "subgrid io error: {e}"),
            Self::Nbt(e) => write!(f, "subgrid nbt error: {e}"),
            Self::Format(msg) => write!(f, "subgrid format error: {msg}"),
        }
    }
}

impl std::error::Error for PersistError {}

impl From<std::io::Error> for PersistError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn f64_list(vals: &[f64]) -> Tag {
    Tag::List(vals.iter().map(|v| Tag::Double(v.to_bits())).collect())
}

fn read_f64_array<const N: usize>(tag: &Tag, key: &'static str) -> Result<[f64; N], PersistError> {
    let Some(Tag::List(items)) = tag.get(key) else {
        return Err(PersistError::Format("missing double list"));
    };
    if items.len() != N {
        return Err(PersistError::Format("double list length mismatch"));
    }
    let mut out = [0.0f64; N];
    for (slot, item) in out.iter_mut().zip(items) {
        match *item {
            Tag::Double(bits) => {
                let v = f64::from_bits(bits);
                if !v.is_finite() {
                    return Err(PersistError::Format("non-finite double in subgrid pose"));
                }
                *slot = v;
            }
            _ => return Err(PersistError::Format("expected double in list")),
        }
    }
    Ok(out)
}

fn read_i32_array3(tag: &Tag, key: &'static str) -> Result<[i32; 3], PersistError> {
    let Some(Tag::IntArray(vals)) = tag.get(key) else {
        return Err(PersistError::Format("missing int array"));
    };
    if vals.len() != 3 {
        return Err(PersistError::Format("int array length mismatch"));
    }
    Ok([vals[0], vals[1], vals[2]])
}

fn read_nibble_array(tag: &Tag, key: &str, default_byte: u8) -> [u8; 2048] {
    let mut buf = [default_byte; 2048];
    if let Some(Tag::ByteArray(bytes)) = tag.get(key)
        && bytes.len() == 2048
    {
        buf.copy_from_slice(bytes);
    }
    buf
}

/// Encode a [`SubGrid`] into a deterministic NBT `Tag::Compound`.
pub fn encode_subgrid_nbt(grid: &SubGrid) -> Tag {
    let mut root = Compound::new();
    root.insert(JavaString::from("DataVersion"), Tag::Int(DATA_VERSION));
    root.insert(
        JavaString::from("SubGridVersion"),
        Tag::Byte(SUBGRID_SCHEMA_VERSION),
    );
    root.insert(JavaString::from("Id"), Tag::Long(grid.id.raw() as i64));
    root.insert(
        JavaString::from("Dimension"),
        Tag::String(JavaString::from(grid.dimension.as_str())),
    );
    root.insert(
        JavaString::from("Watertight"),
        Tag::Byte(i8::from(grid.watertight)),
    );
    root.insert(
        JavaString::from("CollideWorld"),
        Tag::Byte(i8::from(grid.collide_world)),
    );
    root.insert(
        JavaString::from("MaxExtents"),
        Tag::IntArray(grid.max_extents.map(|v| v as i32).to_vec()),
    );
    root.insert(JavaString::from("Pos"), f64_list(&grid.pose.pos));
    root.insert(JavaString::from("Rot"), f64_list(&grid.pose.rot));
    root.insert(JavaString::from("Vel"), f64_list(&grid.pose.vel));
    root.insert(JavaString::from("AngVel"), f64_list(&grid.pose.ang_vel));
    root.insert(JavaString::from("Pivot"), f64_list(&grid.pose.pivot));
    root.insert(
        JavaString::from("LocalMin"),
        Tag::IntArray(grid.local_min.to_vec()),
    );
    root.insert(
        JavaString::from("LocalMax"),
        Tag::IntArray(grid.local_max.to_vec()),
    );
    root.insert(
        JavaString::from("AmbientSkyScale"),
        Tag::Float(grid.ambient_sky_scale.to_bits()),
    );

    // Deterministic sorted section list.
    let mut sec_keys: Vec<[i32; 3]> = grid.sections.keys().copied().collect();
    sec_keys.sort_unstable();
    let mut sections_nbt = Vec::with_capacity(sec_keys.len());
    for key in sec_keys {
        let sec = &grid.sections[&key];
        let packed = sec.blocks.pack();
        let mut sc = Compound::new();
        sc.insert(JavaString::from("X"), Tag::Int(key[0]));
        sc.insert(JavaString::from("Y"), Tag::Int(key[1]));
        sc.insert(JavaString::from("Z"), Tag::Int(key[2]));
        sc.insert(
            JavaString::from("Palette"),
            Tag::IntArray(packed.palette.iter().map(|&v| v as i32).collect()),
        );
        if let Some(words) = packed.data {
            sc.insert(
                JavaString::from("Data"),
                Tag::LongArray(words.iter().map(|&w| w as i64).collect()),
            );
        }
        sc.insert(
            JavaString::from("BlockLight"),
            Tag::ByteArray(sec.block_light.to_vec()),
        );
        sc.insert(
            JavaString::from("SkyLight"),
            Tag::ByteArray(sec.sky_light.to_vec()),
        );
        sections_nbt.push(Tag::Compound(sc));
    }
    root.insert(JavaString::from("Sections"), Tag::List(sections_nbt));

    // Explicit airlock/cell dry overrides.
    let mut ov_keys: Vec<[i32; 3]> = grid.dry_overrides.keys().copied().collect();
    ov_keys.sort_unstable();
    let overrides_nbt: Vec<Tag> = ov_keys
        .into_iter()
        .map(|cell| {
            let mut c = Compound::new();
            c.insert(JavaString::from("x"), Tag::Int(cell[0]));
            c.insert(JavaString::from("y"), Tag::Int(cell[1]));
            c.insert(JavaString::from("z"), Tag::Int(cell[2]));
            c.insert(
                JavaString::from("dry"),
                Tag::Byte(i8::from(grid.dry_overrides[&cell])),
            );
            Tag::Compound(c)
        })
        .collect();
    root.insert(JavaString::from("DryOverrides"), Tag::List(overrides_nbt));

    // Rigidly docked entities.
    let mut dock_ids: Vec<u64> = grid.docked.keys().copied().collect();
    dock_ids.sort_unstable();
    let docked_nbt: Vec<Tag> = dock_ids
        .into_iter()
        .map(|eid| {
            let d = grid.docked[&eid];
            let mut c = Compound::new();
            c.insert(JavaString::from("EntityId"), Tag::Long(eid as i64));
            c.insert(JavaString::from("LocalPos"), f64_list(&d.local_pos));
            c.insert(JavaString::from("LocalRot"), f64_list(&d.local_rot));
            c.insert(
                JavaString::from("LockRotation"),
                Tag::Byte(i8::from(d.lock_rotation)),
            );
            Tag::Compound(c)
        })
        .collect();
    root.insert(JavaString::from("Docked"), Tag::List(docked_nbt));

    Tag::Compound(root)
}

/// Decode a [`SubGrid`] from an NBT `Tag::Compound`, marking `dry_dirty = true` and every
/// section dirty so `DryMask`, `hull_samples`, and GPU meshes rebuild cleanly on load.
pub fn decode_subgrid_nbt(root: &Tag) -> Result<SubGrid, PersistError> {
    let Some(Tag::Byte(ver)) = root.get("SubGridVersion") else {
        return Err(PersistError::Format("missing SubGridVersion"));
    };
    if *ver != SUBGRID_SCHEMA_VERSION {
        return Err(PersistError::Format("unsupported SubGridVersion"));
    }
    let Some(Tag::Long(id)) = root.get("Id") else {
        return Err(PersistError::Format("missing Id"));
    };
    let Some(Tag::String(dim)) = root.get("Dimension") else {
        return Err(PersistError::Format("missing Dimension"));
    };
    let watertight = matches!(root.get("Watertight"), Some(Tag::Byte(v)) if *v != 0);
    let collide_world = matches!(root.get("CollideWorld"), Some(Tag::Byte(v)) if *v != 0);
    let max_extents_i = read_i32_array3(root, "MaxExtents")?;
    let max_extents = [
        max_extents_i[0].max(1) as u32,
        max_extents_i[1].max(1) as u32,
        max_extents_i[2].max(1) as u32,
    ];
    let pos = read_f64_array::<3>(root, "Pos")?;
    let rot = quat_normalize(read_f64_array::<4>(root, "Rot")?);
    let vel = read_f64_array::<3>(root, "Vel")?;
    let ang_vel = read_f64_array::<3>(root, "AngVel")?;
    let pivot = read_f64_array::<3>(root, "Pivot")?;

    let mut pose = SubGridPose::at(pos, rot, pivot);
    pose.vel = vel;
    pose.ang_vel = ang_vel;

    let mut grid = SubGrid::new(
        SubGridId(*id as u64),
        dim.to_string_lossy(),
        pose,
        max_extents,
        watertight,
        collide_world,
    );
    if let Some(Tag::Float(bits)) = root.get("AmbientSkyScale") {
        let s = f32::from_bits(*bits);
        if s.is_finite() {
            grid.ambient_sky_scale = s.clamp(0.0, 1.0);
        }
    }

    if let Some(Tag::List(sections)) = root.get("Sections") {
        for sec_tag in sections {
            let (Some(Tag::Int(sx)), Some(Tag::Int(sy)), Some(Tag::Int(sz))) =
                (sec_tag.get("X"), sec_tag.get("Y"), sec_tag.get("Z"))
            else {
                return Err(PersistError::Format("section missing coordinates"));
            };
            let Some(Tag::IntArray(palette_i)) = sec_tag.get("Palette") else {
                return Err(PersistError::Format("section missing Palette"));
            };
            let palette: Vec<u32> = palette_i.iter().map(|&v| v as u32).collect();
            let words_vec: Option<Vec<u64>> = match sec_tag.get("Data") {
                Some(Tag::LongArray(longs)) => {
                    Some(longs.iter().map(|&w| w as u64).collect())
                }
                None => None,
                _ => return Err(PersistError::Format("section Data not LongArray")),
            };
            let container = PalettedContainer::from_packed(
                DEFAULT_SUBGRID_BLOCK_STRATEGY,
                palette,
                words_vec.as_deref(),
            )
            .map_err(|_| PersistError::Format("invalid section PalettedContainer"))?;
            let mut section = SubGridSection::from_blocks(container);
            section.block_light = read_nibble_array(sec_tag, "BlockLight", 0);
            section.sky_light = read_nibble_array(sec_tag, "SkyLight", 0xFF);
            let key = [*sx, *sy, *sz];
            grid.sections.insert(key, section);
            grid.dirty_sections.insert(key);
        }
    }

    if let Some(Tag::List(overrides)) = root.get("DryOverrides") {
        for ov in overrides {
            if let (
                Some(Tag::Int(x)),
                Some(Tag::Int(y)),
                Some(Tag::Int(z)),
                Some(Tag::Byte(dry)),
            ) = (ov.get("x"), ov.get("y"), ov.get("z"), ov.get("dry"))
            {
                grid.dry_overrides.insert([*x, *y, *z], *dry != 0);
            }
        }
    }

    if let Some(Tag::List(docked)) = root.get("Docked") {
        for d in docked {
            if let Some(Tag::Long(eid)) = d.get("EntityId") {
                let local_pos = read_f64_array::<3>(d, "LocalPos")?;
                let local_rot = read_f64_array::<4>(d, "LocalRot")?;
                let lock_rot = matches!(d.get("LockRotation"), Some(Tag::Byte(v)) if *v != 0);
                grid.docked.insert(
                    *eid as u64,
                    DockedLocalPose::new(local_pos, local_rot, lock_rot),
                );
            }
        }
    }

    grid.recompute_bounds();
    grid.dry_dirty = grid.has_blocks;
    grid.light_dirty = false;
    Ok(grid)
}

/// Atomically write `<dir>/<id>.nbt` as GZip-compressed NBT (`.tmp` -> `sync_all` -> `rename`).
pub fn save_subgrid_file(dir: &Path, grid: &SubGrid) -> Result<PathBuf, PersistError> {
    fs::create_dir_all(dir)?;
    let named = NamedTag {
        name: JavaString::default(),
        tag: encode_subgrid_nbt(grid),
    };
    let raw = write_named(&named, Limits::default())
        .map_err(|e| PersistError::Nbt(e.to_string()))?;

    let final_path = dir.join(format!("{}.nbt", grid.id.raw()));
    let tmp_path = dir.join(format!("{}.nbt.tmp", grid.id.raw()));
    {
        let file = File::create(&tmp_path)?;
        let mut gz = GzEncoder::new(file, Compression::fast());
        gz.write_all(&raw)?;
        let file = gz.finish()?;
        file.sync_all()?;
    }
    // On Windows `fs::rename` fails if destination exists; remove prior file before atomic rename.
    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(final_path)
}

/// Load a single `<id>.nbt` file (GZip-compressed NBT).
pub fn load_subgrid_file(path: &Path) -> Result<SubGrid, PersistError> {
    let file = File::open(path)?;
    let mut gz = GzDecoder::new(file);
    let mut raw = Vec::new();
    gz.read_to_end(&mut raw)?;
    let (named, _) = read_named(&raw, Limits::default())
        .map_err(|e| PersistError::Nbt(e.to_string()))?;
    decode_subgrid_nbt(&named.tag)
}

/// Save all active [`SubGrid`]s in `dir`, pruning stale `<id>.nbt` files for destroyed grids.
pub fn save_all_subgrids_in_dir<'a>(
    dir: &Path,
    grids: impl IntoIterator<Item = &'a SubGrid>,
) -> Result<usize, PersistError> {
    let list: Vec<&SubGrid> = grids.into_iter().collect();
    if list.is_empty() && !dir.exists() {
        return Ok(0);
    }
    fs::create_dir_all(dir)?;
    let mut active_names = std::collections::HashSet::with_capacity(list.len());
    for grid in &list {
        save_subgrid_file(dir, grid)?;
        active_names.insert(format!("{}.nbt", grid.id.raw()));
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("nbt")
                && let Some(name) = path.file_name().and_then(|s| s.to_str())
                && !active_names.contains(name)
            {
                let _ = fs::remove_file(path);
            }
        }
    }
    Ok(list.len())
}

/// Load all persisted `<id>.nbt` files from `dir` sorted by `SubGridId`.
pub fn load_all_subgrids_from_dir(dir: &Path) -> Result<Vec<SubGrid>, PersistError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("nbt") {
            continue;
        }
        out.push(load_subgrid_file(&path)?);
    }
    out.sort_by_key(|g| g.id);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::BlockStateId;
    use horizon_core::subgrid::quat_from_yaw_pitch_roll_deg;

    #[test]
    fn atomic_subgrid_nbt_roundtrip_preserves_pose_sections_overrides_and_docked_entities() {
        let mut pose = SubGridPose::at(
            [12_345.25, -3_210.5, -9_876.75],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, -3.5),
            [0.5, 4.0, 0.5],
        );
        pose.vel = [0.25, -0.04, 0.15];
        pose.ang_vel = [0.001, 0.02, -0.003];

        let mut sg = SubGrid::new(
            SubGridId(42),
            "minecraft:overworld",
            pose,
            [32, 16, 16],
            true,
            true,
        );
        sg.ambient_sky_scale = 0.2;
        for x in -12..=12 {
            for y in 0..=8 {
                for z in -4..=4 {
                    if x == -12 || x == 12 || y == 0 || y == 8 || z == -4 || z == 4 {
                        let st = if x == -12 {
                            BlockStateId(2)
                        } else {
                            BlockStateId(1)
                        };
                        sg.set_block([x, y, z], st).unwrap();
                    }
                }
            }
        }
        sg.set_block([0, 4, 0], BlockStateId(15)).unwrap(); // interior lamp
        sg.set_dry_cell_override([12, 2, 0], Some(false));
        sg.dock_entity(
            777,
            [-1.5, 1.5, 0.0],
            quat_from_yaw_pitch_roll_deg(90.0, 0.0, 0.0),
            true,
        );
        sg.rebuild_local_light(|s| if s.0 == 15 { 15 } else { 0 }, |s| if s.0 == 1 { 15 } else { 0 });

        let tmp_dir = std::env::temp_dir().join(format!(
            "horizon_subgrid_persist_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let saved_count = save_all_subgrids_in_dir(&tmp_dir, [&sg]).unwrap();
        assert_eq!(saved_count, 1);
        assert!(tmp_dir.join("42.nbt").exists());
        assert!(!tmp_dir.join("42.nbt.tmp").exists());

        let loaded_list = load_all_subgrids_from_dir(&tmp_dir).unwrap();
        assert_eq!(loaded_list.len(), 1);
        let mut loaded = loaded_list.into_iter().next().unwrap();

        assert_eq!(loaded.id, SubGridId(42));
        assert_eq!(loaded.dimension, "minecraft:overworld");
        assert_eq!(loaded.pose.pos, sg.pose.pos);
        assert_eq!(loaded.pose.vel, sg.pose.vel);
        assert_eq!(loaded.pose.ang_vel, sg.pose.ang_vel);
        assert_eq!(loaded.pose.pivot, sg.pose.pivot);
        for i in 0..4 {
            assert!((loaded.pose.rot[i] - sg.pose.rot[i]).abs() < 1e-12);
        }
        assert_eq!(loaded.local_min, [-12, 0, -4]);
        assert_eq!(loaded.local_max, [12, 8, 4]);
        assert_eq!(loaded.get_block([-12, 4, 0]), BlockStateId(2));
        assert_eq!(loaded.get_block([0, 4, 0]), BlockStateId(15));
        assert_eq!(loaded.dry_overrides.get(&[12, 2, 0]), Some(&false));
        assert_eq!(loaded.docked.len(), 1);
        assert_eq!(loaded.docked[&777].local_pos, [-1.5, 1.5, 0.0]);
        assert!(loaded.dry_dirty, "DryMask must regenerate deterministically on load");

        loaded.rebuild_dry_and_hull(|s| s.0 == 1 || s.0 == 2, |s| s.0 == 1 || s.0 == 2);
        assert!(loaded.dry_mask.get([0, 4, 0]));
        assert!(!loaded.dry_mask.get([12, 2, 0]));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
