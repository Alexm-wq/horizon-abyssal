//! Chunk generators a mod registers (vanilla's `ChunkGenerator`), handed over
//! once at startup and looked up when a level's stem names one. Runs on the
//! worldgen worker threads, so a generator keeps no mutable state and its
//! chunk carries no `Host`.
use crate::registry::BlockStateId;
use horizon_core::position::ChunkPos;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// The chunk a generator fills: vanilla's `ChunkAccess`, as far as terrain
/// needs it. Positions are world blocks.
pub trait ChunkAccess {
    /// The immutable registry whose numeric states this chunk stores.
    fn registry(&self) -> &'static crate::registry::BlockRegistry;
    /// `ChunkAccess.getPos`.
    fn pos(&self) -> ChunkPos;
    /// The id of the level this chunk belongs to.
    fn level(&self) -> &str;
    /// The level's seed: the world's seed.
    fn seed(&self) -> i64;
    /// The lowest block Y the terrain fills: the level's, or with
    /// [`VanillaStages`] its noise settings'.
    fn min_y(&self) -> i32;
    /// The blocks up from `min_y` the terrain fills: the level's build height,
    /// or with [`VanillaStages`] its noise settings' height.
    fn height(&self) -> i32;
    /// A block state by block name (`stone`, `minecraft:oak_log`), with its
    /// default properties; air for a block the game doesn't have.
    fn state(&self, name: &str) -> BlockStateId;
    /// A block state by block name with properties (`oak_log` with `axis=y`);
    /// missing properties keep defaults.
    fn state_with(&self, name: &str, properties: &[(&str, &str)]) -> BlockStateId;
    /// `setBlockState`: write `state` at `pos`, answering whether it was
    /// written. A position outside the chunk or that range is skipped.
    fn set_block(&mut self, pos: [i32; 3], state: BlockStateId) -> bool;
    /// Fill an entire 16x16x16 section (`section_y` in world section coordinates) with a
    /// uniform `state`, returning whether the section lay inside the chunk's fill range.
    /// Generators producing tall uniform water/air/stone columns avoid transient 4,096-entry
    /// allocations by calling this instead of looping over every block.
    fn fill_section(&mut self, section_y: i32, state: BlockStateId) -> bool {
        let Some(base_y) = section_y.checked_mul(16) else {
            return false;
        };
        if base_y < self.min_y() || base_y + 16 > self.min_y() + self.height() {
            return false;
        }
        let bx = self.pos().x * 16;
        let bz = self.pos().z * 16;
        let mut ok = true;
        for dy in 0..16 {
            for dz in 0..16 {
                for dx in 0..16 {
                    ok &= self.set_block([bx + dx, base_y + dy, bz + dz], state);
                }
            }
        }
        ok
    }
    /// Fill a vertical run `(x, y_start..y_start+len, z)` with `state`, skipping blocks
    /// outside the chunk or its fill range. Returns whether at least one block was written.
    fn fill_run(&mut self, x: i32, y_start: i32, len: i32, z: i32, state: BlockStateId) -> bool {
        if len <= 0 {
            return false;
        }
        let mut any = false;
        for dy in 0..len {
            any |= self.set_block([x, y_start + dy, z], state);
        }
        any
    }
    /// The name of the biome stored at block `pos` of this chunk (`minecraft:plains`), read from
    /// the chunk's biome cells, which are filled before the terrain. None for a position outside
    /// the chunk or its range, and for a chunk whose level has no named biome table.
    fn biome_at(&self, pos: [i32; 3]) -> Option<String> {
        let _ = pos;
        None
    }
}

/// The vanilla stages a level runs around a mod's terrain
/// ([`OverworldGenerator::for_mod`](super::generator::OverworldGenerator::for_mod)).
/// None of them is the generator's terrain alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VanillaStages {
    /// The noise settings' material rule over the terrain.
    pub surface: bool,
    /// The biomes' carvers, with the noise settings' aquifer.
    pub carvers: bool,
    /// The structure starts and references, and the pieces in FEATURES.
    pub structures: bool,
    /// The biomes' placed features in FEATURES.
    pub features: bool,
}

impl VanillaStages {
    /// Whether the level runs any of them.
    pub fn any(self) -> bool {
        self.surface || self.carvers || self.structures || self.features
    }
}

/// A chunk generator's engine side, as the executable's adapter sees it.
/// `Send + Sync` because neighbouring chunks fill at once on worker threads;
/// the same seed gives the same terrain.
pub trait ModChunkGenerator: Send + Sync {
    /// `ChunkGenerator.buildTerrain`: the chunk's terrain.
    fn build_terrain(&self, chunk: &mut dyn ChunkAccess);
    /// The vanilla stages its levels run, as the mod answered at registration.
    fn vanilla_stages(&self) -> VanillaStages {
        VanillaStages::default()
    }
    /// Whether the generator may leave chunks to vanilla ([`owns_chunk`](Self::owns_chunk)),
    /// asked once at registration. When true the level's pipeline is vanilla's whole pipeline
    /// and the mod's terrain and [`vanilla_stages`](Self::vanilla_stages) apply to the chunks it
    /// owns only.
    fn declines_chunks(&self) -> bool {
        false
    }
    /// The vanilla stages the chunk it owns at `pos` runs (per zone "keep structures, caves,
    /// decoration"); defaults to [`vanilla_stages`](Self::vanilla_stages). Only asked when
    /// [`declines_chunks`](Self::declines_chunks) is true.
    fn stages_at(&self, _level: &str, _seed: i64, _pos: ChunkPos) -> VanillaStages {
        self.vanilla_stages()
    }
    /// Whether the generator builds the terrain of the chunk at `pos`; false leaves that chunk
    /// to vanilla's noise terrain, surface, carvers, structures and features. Pure and cheap:
    /// asked more than once per chunk, on worker threads. Only asked when
    /// [`declines_chunks`](Self::declines_chunks) is true.
    fn owns_chunk(&self, _level: &str, _seed: i64, _pos: ChunkPos) -> bool {
        true
    }
    /// Whether the chunk it owns at `pos` gets the creature packs vanilla adds to a freshly
    /// generated chunk (`spawnOriginalMobs`) and the mobs of its structures. False by default.
    /// A chunk it declines always gets them (the noise settings may still turn them off).
    fn mobs_at(&self, _level: &str, _seed: i64, _pos: ChunkPos) -> bool {
        false
    }
}

/// The installed generators, `modid:void` → generator. Set once, before any
/// world opens (the executable hands the mods' registrations over).
pub type ModChunkGenerators = BTreeMap<String, Arc<dyn ModChunkGenerator>>;

static MOD_GENERATORS: OnceLock<ModChunkGenerators> = OnceLock::new();
static EMPTY: ModChunkGenerators = BTreeMap::new();

/// Install the process-wide table once; a second installation keeps the first.
pub fn install_mod_chunk_generators(
    generators: ModChunkGenerators,
) -> Result<(), ModChunkGenerators> {
    MOD_GENERATORS.set(generators)
}

/// The installed generators: empty until the executable installs the mods'.
pub fn mod_chunk_generators() -> &'static ModChunkGenerators {
    MOD_GENERATORS.get().unwrap_or(&EMPTY)
}

/// The vanilla levels a mod's generator owns, `level` → generator id (`replace_level_generator`).
/// Set once, with the generators.
pub type LevelGeneratorReplacements = BTreeMap<String, String>;

static LEVEL_REPLACEMENTS: OnceLock<LevelGeneratorReplacements> = OnceLock::new();
static NO_REPLACEMENTS: LevelGeneratorReplacements = BTreeMap::new();

/// Install the process-wide table once; a second installation keeps the first.
pub fn install_level_generator_replacements(
    replacements: LevelGeneratorReplacements,
) -> Result<(), LevelGeneratorReplacements> {
    LEVEL_REPLACEMENTS.set(replacements)
}

/// The installed replacements: empty until the executable installs the mods'.
pub fn level_generator_replacements() -> &'static LevelGeneratorReplacements {
    LEVEL_REPLACEMENTS.get().unwrap_or(&NO_REPLACEMENTS)
}

/// `stem` (a level stem as JSON) with its generator's type swapped for `generator`, keeping the
/// stem's own settings and biome source: the stem `{"type": generator, "settings": ...,
/// "biome_source": ...}` the level would have been given. None when the stem has no generator object.
pub fn with_generator_type(stem: &serde_json::Value, generator: &str) -> Option<serde_json::Value> {
    let mut stem = stem.clone();
    stem.get_mut("generator")?
        .as_object_mut()?
        .insert("type".to_owned(), generator.into());
    Some(stem)
}
