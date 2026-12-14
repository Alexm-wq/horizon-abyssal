//! GPU rendering and watertight `DryMask` buffer management for 360-degree / 6-DOF
//! movable voxel [`SubGrid`] volumes.
//!
//! Reuses Horizon's exact 24-byte `TerrainVertex`, `@group(0)` sprite arrays + lightmap,
//! `Mesher::mesh`, and `gfx::translucency::Sorter` so rotated SubGrids get full vanilla
//! block models, CTM connected glass, AO, dynamic lighting, and HDR tiers with zero
//! shader duplication.

use crate::chunk::{BIOME_STRATEGY, Chunk, ColumnLayout, Light, Section};
use crate::fast_hash::FxHashMap;
use crate::gfx::translucency::{Sorter, quad_center};
use crate::mesher::{Mesher, SectionMesh, TerrainVertex};
use horizon_core::paletted::PalettedContainer;
use horizon_core::subgrid::{
    DRY_MASK_EPSILON, DryMask, MAX_GPU_DRY_VOLUMES, SubGridId, SubGridPose, sub3,
};
use horizon_world::subgrid::SubGrid;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// `@group(0) @binding(30)` read-only storage buffer of active [`SubGridDryVolumeGpu`] descriptors.
/// Placed at 30/31 to stay completely clear of `MORE_SPRITE_ARRAYS` (bindings 13..=20).
pub const DRY_VOLS_BINDING: u32 = 30;
/// `@group(0) @binding(31)` tightly packed bitset words for all active dry volumes.
pub const DRY_BITS_BINDING: u32 = 31;
/// `@group(1) @binding(20)` per-section dynamic uniform buffer (`SubGridDraw` in `terrain.wgsl`).
/// Placed at 20 to stay clear of `block_slots`/`slot_origins` (0..1), visbuffer (2..18), and `arena_page` (19).
pub const SUBGRID_DRAW_BINDING: u32 = 20;

/// Minimum dynamic uniform buffer stride (WebGPU guaranteed upper bound on alignment is 256 B).
const DRAW_UNIFORM_STRIDE: usize = 256;
/// Initial per-frame section uniform slots before growing.
const INITIAL_DRAW_SLOTS: usize = 256;
/// Initial `dry_bits` buffer capacity in `u32` words (4096 words = 16 KiB = 64 Leviathan masks).
const INITIAL_DRY_BITS_WORDS: usize = 4096;

/// GPU-side descriptor matching `struct SubGridDryVolume` in `terrain.wgsl` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SubGridDryVolumeGpu {
    /// Column-major inverse camera-relative volume matrix (`p_local = inv * vec4(p_cam, 1.0)`).
    pub inv_model_cam_rel: [[f32; 4]; 4],
    /// `xyz` = inclusive local min block coordinates; `w` = padding.
    pub local_min: [i32; 4],
    /// `xyz` = mask dimensions (`dims[0] == 0` => inactive sentinel); `w` = bit offset into `dry_bits`.
    pub dims: [u32; 4],
}

/// GPU-side per-section draw uniform matching `struct SubGridDraw` in `terrain.wgsl` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SubGridDrawGpu {
    /// Column-major camera-relative section transform (`p_cam = model_cam_rel * vec4(sec_local, 1.0)`).
    pub model_cam_rel: [[f32; 4]; 4],
    /// `x` = ambient Overworld sky light scale `[0.0, 1.0]`; `yzw` = reserved.
    pub sky_scale: [f32; 4],
}

/// Pure CPU packer building GPU `dry_vols` (up to [`MAX_GPU_DRY_VOLUMES`]) and tightly packed
/// `dry_bits` words sorted nearest-first to `camera`.
///
/// Always emits at least 1 sentinel volume (`dims = [0; 4]`) and 4 zero words when no
/// watertight SubGrids are active so storage buffer bindings remain valid.
pub fn pack_dry_volumes(
    grids: &[(&SubGridPose, &DryMask)],
    alpha: f64,
    camera: [f64; 3],
) -> (Vec<SubGridDryVolumeGpu>, Vec<u32>) {
    let mut active: Vec<(f64, &SubGridPose, &DryMask)> = grids
        .iter()
        .filter(|(_, mask)| !mask.is_empty())
        .map(|&(pose, mask)| {
            let (p, _) = pose.interpolated(alpha);
            let d = sub3(p, camera);
            let dist2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            (dist2, pose, mask)
        })
        .collect();

    if active.len() > MAX_GPU_DRY_VOLUMES {
        active.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        active.truncate(MAX_GPU_DRY_VOLUMES);
    }

    let mut vols = Vec::with_capacity(active.len().max(1));
    let mut bits = Vec::new();
    for (_, pose, mask) in active {
        let bit_offset = (bits.len() * 32) as u32;
        bits.extend_from_slice(&mask.words);
        vols.push(SubGridDryVolumeGpu {
            inv_model_cam_rel: pose.volume_inv_model_cam_rel(alpha, camera),
            local_min: [mask.local_min[0], mask.local_min[1], mask.local_min[2], 0],
            dims: [mask.dims[0], mask.dims[1], mask.dims[2], bit_offset],
        });
    }

    if vols.is_empty() {
        vols.push(SubGridDryVolumeGpu::default());
    }
    if bits.len() < 4 {
        bits.resize(4, 0);
    }
    (vols, bits)
}

/// Create tiny zeroed sentinel storage buffers for `dry_vols` / `dry_bits` (used by standalone
/// terrain bind groups that have no live SubGrid renderer).
pub(crate) fn dummy_dry_buffers(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
    let sentinel = [SubGridDryVolumeGpu::default()];
    let dry_vols = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SubGrid dry_vols (dummy)"),
        contents: bytemuck::cast_slice(&sentinel),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let zero_bits = [0u32; 4];
    let dry_bits = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SubGrid dry_bits (dummy)"),
        contents: bytemuck::cast_slice(&zero_bits),
        usage: wgpu::BufferUsages::STORAGE,
    });
    (dry_vols, dry_bits)
}

/// Mesh a single `16^3` SubGrid section `sec = [sx, sy, sz]` by wrapping its `3x3x3`
/// neighbor sections into temporary 3-section-tall Horizon [`Chunk`]s and delegating
/// straight to [`Mesher::mesh`].
pub fn mesh_subgrid_section(
    mesher: &mut Mesher<'_>,
    grid: &SubGrid,
    sec: [i32; 3],
) -> SectionMesh {
    let min_y = (sec[1] - 1) * 16;
    let layout = ColumnLayout::new(min_y, 48).expect("3-section subgrid column layout is valid");
    let empty_section = Arc::new(Section::default());

    let build_column = |dx: i32, dz: i32| -> Chunk {
        let cx = sec[0] + dx;
        let cz = sec[2] + dz;
        let mut sections = Vec::with_capacity(3);
        for dy in -1..=1 {
            let key = [cx, sec[1] + dy, cz];
            if let Some(sg_sec) = grid.sections.get(&key) {
                let packed_light = sg_sec.pack_combined_light();
                sections.push(Arc::new(Section {
                    blocks: sg_sec.blocks.clone(),
                    biomes: PalettedContainer::new(BIOME_STRATEGY, 0),
                    light: Light::from_slice(&packed_light),
                }));
            } else {
                sections.push(Arc::clone(&empty_section));
            }
        }
        Chunk::new_with_sections(cx, cz, layout, sections)
    };

    let cols: [[Chunk; 3]; 3] = [
        [
            build_column(-1, -1),
            build_column(0, -1),
            build_column(1, -1),
        ],
        [build_column(-1, 0), build_column(0, 0), build_column(1, 0)],
        [build_column(-1, 1), build_column(0, 1), build_column(1, 1)],
    ];
    let region: [[Option<&Chunk>; 3]; 3] = [
        [Some(&cols[0][0]), Some(&cols[0][1]), Some(&cols[0][2])],
        [Some(&cols[1][0]), Some(&cols[1][1]), Some(&cols[1][2])],
        [Some(&cols[2][0]), Some(&cols[2][1]), Some(&cols[2][2])],
    ];
    let mut mesh = mesher.mesh(&region, 1);
    if grid.watertight && grid.submerged {
        strip_open_hatch_seam_quads(grid, sec, &mut mesh);
    }
    mesh
}

/// Submerged exterior fluid seam culling for watertight [`SubGrid`]s (airlocks, Moonpools,
/// and any local water cell touching exterior ocean air):
///
/// When a watertight SubGrid is submerged in Overworld water, `Mesher::mesh` sees local air
/// outside the SubGrid and emits floating vertical/bottom/top fluid faces (`layer & 0x8000 != 0`)
/// wherever a local SubGrid water block borders exterior non-dry Air (`!dry_mask.get(nb) &&
/// get_block(nb) == 0`). This strips ONLY exterior-facing fluid quads bordering exterior ocean
/// air while preserving:
/// - Interior water surfaces/meniscus facing dry cabin/airlock/Moonpool air (`dry_mask == true`),
/// - All non-fluid translucent blocks (stained glass, acrylic windows: bit 15 = 0),
/// - All fluid faces when the submarine has surfaced above water (`submerged == false`).
pub fn strip_open_hatch_seam_quads(grid: &SubGrid, sec: [i32; 3], mesh: &mut SectionMesh) {
    if mesh.translucent.len() < 4 || !(grid.watertight && grid.submerged) {
        return;
    }
    let bx = sec[0] << 4;
    let by = sec[1] << 4;
    let bz = sec[2] << 4;
    let origin = [bx, by, bz];
    let has_looks = mesh.translucent_looks.len() == mesh.translucent.len() / 4;
    let mut kept_verts = Vec::with_capacity(mesh.translucent.len());
    let mut kept_looks = if has_looks {
        Vec::with_capacity(mesh.translucent_looks.len())
    } else {
        Vec::new()
    };

    let is_exterior_air =
        |cell: [i32; 3]| !grid.dry_mask.get(cell) && grid.get_block(cell).0 == 0;

    for (qi, quad) in mesh.translucent.chunks_exact(4).enumerate() {
        let mut drop_quad = false;
        // `mesher/fluid.rs` sets bit 15 (`0x8000`) exclusively on water translucent quads;
        // stained glass / acrylic / ice never set bit 15.
        if (quad[0].layer & 0x8000) != 0 {
            let c = [
                0.25 * (quad[0].pos[0] + quad[1].pos[0] + quad[2].pos[0] + quad[3].pos[0]),
                0.25 * (quad[0].pos[1] + quad[1].pos[1] + quad[2].pos[1] + quad[3].pos[1]),
                0.25 * (quad[0].pos[2] + quad[1].pos[2] + quad[2].pos[2] + quad[3].pos[2]),
            ];
            let e1 = [
                quad[1].pos[0] - quad[0].pos[0],
                quad[1].pos[1] - quad[0].pos[1],
                quad[1].pos[2] - quad[0].pos[2],
            ];
            let e2 = [
                quad[2].pos[0] - quad[0].pos[0],
                quad[2].pos[1] - quad[0].pos[1],
                quad[2].pos[2] - quad[0].pos[2],
            ];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let ax = n[0].abs();
            let ay = n[1].abs();
            let az = n[2].abs();
            if ax.max(ay).max(az) > 1e-6 {
                // Winding-agnostic geometric cell pair across the quad's dominant normal axis.
                let axis = if ax >= ay && ax >= az {
                    0
                } else if ay >= az {
                    1
                } else {
                    2
                };
                let base = [
                    bx + c[0].floor() as i32,
                    by + c[1].floor() as i32,
                    bz + c[2].floor() as i32,
                ];
                let frac = c[axis] - c[axis].floor();
                let (p, q) = if !(0.01..=0.99).contains(&frac) {
                    // Quad sits on a voxel cell boundary (vertical wall or belly bottom face).
                    let mut lo = base;
                    let mut hi = base;
                    lo[axis] = origin[axis] + (c[axis] - 0.05).floor() as i32;
                    hi[axis] = origin[axis] + (c[axis] + 0.05).floor() as i32;
                    (lo, hi)
                } else {
                    // Fluid top meniscus sits inside the owning voxel cell (e.g. y = by + 0.888).
                    let mut above = base;
                    above[axis] = base[axis] + 1;
                    (base, above)
                };
                if p != q {
                    let p_block = grid.get_block(p).0 != 0;
                    let q_block = grid.get_block(q).0 != 0;
                    if (p_block && is_exterior_air(q)) || (q_block && is_exterior_air(p)) {
                        drop_quad = true;
                    }
                }
            }
        }
        if !drop_quad {
            kept_verts.extend_from_slice(quad);
            if has_looks {
                kept_looks.push(mesh.translucent_looks[qi]);
            }
        }
    }
    mesh.translucent = kept_verts;
    if has_looks {
        mesh.translucent_looks = kept_looks;
    }
}

struct SubGridSectionGpu {
    solid_vb: Option<wgpu::Buffer>,
    solid_quads: u32,
    translucent_vb: Option<wgpu::Buffer>,
    translucent_ib: Option<wgpu::Buffer>,
    translucent_quads: u32,
    translucent_centers: Vec<[f32; 3]>,
    last_sort_cam: Option<[f32; 3]>,
    mesh_gen: u32,
}

struct SubGridRenderEntry {
    pose: SubGridPose,
    watertight: bool,
    ambient_sky_scale: f32,
    dry_mask: DryMask,
    sections: FxHashMap<[i32; 3], SubGridSectionGpu>,
}

struct PreparedDraw {
    id: SubGridId,
    sec: [i32; 3],
    uniform_offset: u32,
    dist2: f32,
}

/// Renderer-owned GPU state for all active movable SubGrids.
pub(crate) struct SubGridGpu {
    dry_vols_buf: wgpu::Buffer,
    dry_bits_buf: wgpu::Buffer,
    dry_bits_capacity_words: usize,
    draw_layout: wgpu::BindGroupLayout,
    draw_buf: wgpu::Buffer,
    draw_capacity_slots: usize,
    draw_group: wgpu::BindGroup,
    solid_plain: wgpu::RenderPipeline,
    solid_hdr: Option<wgpu::RenderPipeline>,
    translucent: wgpu::RenderPipeline,
    grids: FxHashMap<SubGridId, SubGridRenderEntry>,
    sorter: Sorter,
    alpha: f64,
    dry_dirty_gpu: bool,
    scratch_draw_bytes: Vec<u8>,
    prepared_solid: Vec<PreparedDraw>,
    prepared_translucent: Vec<PreparedDraw>,
}

impl SubGridGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        terrain_layout: &wgpu::BindGroupLayout,
        shader: &wgpu::ShaderModule,
        frame_format: wgpu::TextureFormat,
        linear_light: bool,
        sprite_constants: &[(&str, f64); 2],
        build_hdr: bool,
    ) -> Self {
        let dry_vols_init = vec![SubGridDryVolumeGpu::default(); MAX_GPU_DRY_VOLUMES];
        let dry_vols_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SubGrid dry_vols"),
            contents: bytemuck::cast_slice(&dry_vols_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dry_bits_init = vec![0u32; INITIAL_DRY_BITS_WORDS];
        let dry_bits_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SubGrid dry_bits"),
            contents: bytemuck::cast_slice(&dry_bits_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SubGrid draw layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: SUBGRID_DRAW_BINDING,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<SubGridDrawGpu>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let draw_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SubGrid draw uniforms"),
            size: (INITIAL_DRAW_SLOTS * DRAW_UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_group = Self::make_draw_group(device, &draw_layout, &draw_buf);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SubGrid terrain pipeline layout"),
            bind_group_layouts: &[Some(terrain_layout), Some(&draw_layout)],
            ..Default::default()
        });

        let vertex_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &super::TERRAIN_ATTRIBUTES,
        })];

        let make_pipeline = |label: &str,
                             vertex: &str,
                             fragment: &str,
                             blend: Option<wgpu::BlendState>,
                             hdr_lighting: bool| {
            let mut constants: Vec<(&str, f64)> = vec![
                sprite_constants[0],
                sprite_constants[1],
                ("HDR_LIGHTING", if hdr_lighting { 1.0 } else { 0.0 }),
            ];
            constants.extend(super::linear_blend::frame_constants(
                frame_format,
                linear_light,
            ));
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: frame_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let solid_plain = make_pipeline("SubGrid solid", "vs_subgrid", "fs_solid", None, false);
        let solid_hdr = build_hdr.then(|| {
            make_pipeline("SubGrid solid (HDR)", "vs_subgrid", "fs_solid", None, true)
        });
        let translucent = make_pipeline(
            "SubGrid translucent",
            "vs_subgrid_translucent",
            "fs_translucent",
            Some(wgpu::BlendState::ALPHA_BLENDING),
            true,
        );

        Self {
            dry_vols_buf,
            dry_bits_buf,
            dry_bits_capacity_words: INITIAL_DRY_BITS_WORDS,
            draw_layout,
            draw_buf,
            draw_capacity_slots: INITIAL_DRAW_SLOTS,
            draw_group,
            solid_plain,
            solid_hdr,
            translucent,
            grids: FxHashMap::default(),
            sorter: Sorter::default(),
            alpha: 1.0,
            dry_dirty_gpu: true,
            scratch_draw_bytes: Vec::new(),
            prepared_solid: Vec::new(),
            prepared_translucent: Vec::new(),
        }
    }

    fn make_draw_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SubGrid draw group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: SUBGRID_DRAW_BINDING,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<SubGridDrawGpu>() as u64),
                }),
            }],
        })
    }

    pub(crate) fn dry_vols_buffer(&self) -> &wgpu::Buffer {
        &self.dry_vols_buf
    }

    pub(crate) fn dry_bits_buffer(&self) -> &wgpu::Buffer {
        &self.dry_bits_buf
    }

    pub(crate) fn count(&self) -> usize {
        self.grids.len()
    }

    pub(crate) fn set_alpha(&mut self, alpha: f64) {
        self.alpha = alpha.clamp(0.0, 1.0);
    }

    pub(crate) fn upsert_pose(
        &mut self,
        id: SubGridId,
        pose: SubGridPose,
        watertight: bool,
        ambient_sky_scale: f32,
        dry_mask: Option<DryMask>,
    ) {
        let entry = self.grids.entry(id).or_insert_with(|| SubGridRenderEntry {
            pose,
            watertight,
            ambient_sky_scale,
            dry_mask: DryMask::empty(),
            sections: FxHashMap::default(),
        });
        entry.pose = pose;
        entry.watertight = watertight;
        entry.ambient_sky_scale = ambient_sky_scale;
        if let Some(mask) = dry_mask {
            entry.dry_mask = mask;
        }
        self.dry_dirty_gpu = true;
    }

    pub(crate) fn upload_section(
        &mut self,
        device: &wgpu::Device,
        id: SubGridId,
        sec: [i32; 3],
        mesh_gen: u32,
        mesh: &SectionMesh,
    ) {
        let Some(entry) = self.grids.get_mut(&id) else {
            return;
        };
        if mesh_gen != 0
            && entry
                .sections
                .get(&sec)
                .is_some_and(|existing| existing.mesh_gen == mesh_gen)
        {
            return;
        }
        if mesh.solid.is_empty() && mesh.translucent.is_empty() {
            entry.sections.remove(&sec);
            return;
        }
        let solid_quads = (mesh.solid.len() / 4) as u32;
        let solid_vb = (solid_quads > 0).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SubGrid section solid"),
                contents: bytemuck::cast_slice(&mesh.solid),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let translucent_quads = (mesh.translucent.len() / 4) as u32;
        let mut translucent_centers = Vec::with_capacity(translucent_quads as usize);
        let (translucent_vb, translucent_ib) = if translucent_quads > 0 {
            for q in mesh.translucent.chunks_exact(4) {
                translucent_centers.push(quad_center(q[0].pos, q[2].pos));
            }
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SubGrid section translucent"),
                contents: bytemuck::cast_slice(&mesh.translucent),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let mut init_indices = Vec::with_capacity(translucent_quads as usize * 6);
            for q in 0..translucent_quads {
                let b = q * 4;
                init_indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            }
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SubGrid section translucent indices"),
                contents: bytemuck::cast_slice(&init_indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });
            (Some(vb), Some(ib))
        } else {
            (None, None)
        };
        entry.sections.insert(
            sec,
            SubGridSectionGpu {
                solid_vb,
                solid_quads,
                translucent_vb,
                translucent_ib,
                translucent_quads,
                translucent_centers,
                last_sort_cam: None,
                mesh_gen,
            },
        );
    }

    pub(crate) fn remove_section(&mut self, id: SubGridId, sec: [i32; 3]) {
        if let Some(entry) = self.grids.get_mut(&id) {
            entry.sections.remove(&sec);
        }
    }

    pub(crate) fn remove(&mut self, id: SubGridId) {
        if self.grids.remove(&id).is_some() {
            self.dry_dirty_gpu = true;
        }
    }

    pub(crate) fn clear(&mut self) {
        if !self.grids.is_empty() {
            self.grids.clear();
            self.dry_dirty_gpu = true;
        }
    }

    /// Upload `dry_vols`/`dry_bits` and per-section dynamic `SubGridDrawGpu` uniforms for this frame.
    ///
    /// Returns `true` if `dry_bits_buf` had to grow and `@group(0)` terrain bind groups must be rebuilt.
    pub(crate) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: [f64; 3],
    ) -> bool {
        self.prepared_solid.clear();
        self.prepared_translucent.clear();

        if self.grids.is_empty() {
            if self.dry_dirty_gpu {
                let zero_vols = [SubGridDryVolumeGpu::default(); MAX_GPU_DRY_VOLUMES];
                queue.write_buffer(&self.dry_vols_buf, 0, bytemuck::cast_slice(&zero_vols));
                self.dry_dirty_gpu = false;
            }
            return false;
        }

        // 1. Pack & upload GPU watertight DryMask volumes for world water fragment discard.
        let mut dry_inputs: Vec<(&SubGridPose, &DryMask)> = Vec::new();
        for entry in self.grids.values() {
            if entry.watertight && !entry.dry_mask.is_empty() {
                dry_inputs.push((&entry.pose, &entry.dry_mask));
            }
        }
        let (mut vols, bits) = pack_dry_volumes(&dry_inputs, self.alpha, camera);
        vols.resize(MAX_GPU_DRY_VOLUMES, SubGridDryVolumeGpu::default());
        queue.write_buffer(&self.dry_vols_buf, 0, bytemuck::cast_slice(&vols));

        let mut reallocated = false;
        if bits.len() > self.dry_bits_capacity_words {
            let new_cap = bits.len().next_power_of_two();
            self.dry_bits_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SubGrid dry_bits"),
                size: (new_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.dry_bits_capacity_words = new_cap;
            reallocated = true;
        }
        queue.write_buffer(&self.dry_bits_buf, 0, bytemuck::cast_slice(&bits));
        self.dry_dirty_gpu = false;

        // 2. Gather per-section camera-relative transforms + back-to-front translucent sorting.
        let total_sections: usize = self.grids.values().map(|g| g.sections.len()).sum();
        if total_sections == 0 {
            return reallocated;
        }
        if total_sections > self.draw_capacity_slots {
            let new_slots = total_sections.next_power_of_two();
            self.draw_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SubGrid draw uniforms"),
                size: (new_slots * DRAW_UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.draw_capacity_slots = new_slots;
            self.draw_group = Self::make_draw_group(device, &self.draw_layout, &self.draw_buf);
        }

        self.scratch_draw_bytes
            .resize(total_sections * DRAW_UNIFORM_STRIDE, 0);
        let mut slot = 0usize;
        for (&id, entry) in &mut self.grids {
            let cam_in_grid = entry.pose.world_to_local_interpolated(self.alpha, camera);
            for (&sec, sec_gpu) in &mut entry.sections {
                let sec_origin = [
                    f64::from(sec[0] * 16),
                    f64::from(sec[1] * 16),
                    f64::from(sec[2] * 16),
                ];
                let draw_u = SubGridDrawGpu {
                    model_cam_rel: entry
                        .pose
                        .section_model_cam_rel(self.alpha, camera, sec_origin),
                    sky_scale: [entry.ambient_sky_scale, 0.0, 0.0, 0.0],
                };
                let byte_offset = slot * DRAW_UNIFORM_STRIDE;
                let u_bytes = bytemuck::bytes_of(&draw_u);
                self.scratch_draw_bytes[byte_offset..byte_offset + u_bytes.len()]
                    .copy_from_slice(u_bytes);
                let dyn_offset = byte_offset as u32;

                // Distance from camera to section center in grid-local frame (rigid transform preserves distance).
                let center_local = [sec_origin[0] + 8.0, sec_origin[1] + 8.0, sec_origin[2] + 8.0];
                let d = sub3(center_local, cam_in_grid);
                let dist2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) as f32;

                if sec_gpu.solid_quads > 0 {
                    self.prepared_solid.push(PreparedDraw {
                        id,
                        sec,
                        uniform_offset: dyn_offset,
                        dist2,
                    });
                }
                if sec_gpu.translucent_quads > 0 {
                    let cam_sec = [
                        (cam_in_grid[0] - sec_origin[0]) as f32,
                        (cam_in_grid[1] - sec_origin[1]) as f32,
                        (cam_in_grid[2] - sec_origin[2]) as f32,
                    ];
                    let needs_sort = match sec_gpu.last_sort_cam {
                        None => true,
                        Some(prev) => {
                            let dx = cam_sec[0] - prev[0];
                            let dy = cam_sec[1] - prev[1];
                            let dz = cam_sec[2] - prev[2];
                            dx * dx + dy * dy + dz * dz > 0.0025
                        }
                    };
                    if needs_sort && let Some(ib) = &sec_gpu.translucent_ib {
                        let sorted = self.sorter.sort(&sec_gpu.translucent_centers, cam_sec);
                        queue.write_buffer(ib, 0, bytemuck::cast_slice(sorted));
                        sec_gpu.last_sort_cam = Some(cam_sec);
                    }
                    self.prepared_translucent.push(PreparedDraw {
                        id,
                        sec,
                        uniform_offset: dyn_offset,
                        dist2,
                    });
                }
                slot += 1;
            }
        }
        if slot > 0 {
            queue.write_buffer(
                &self.draw_buf,
                0,
                &self.scratch_draw_bytes[..slot * DRAW_UNIFORM_STRIDE],
            );
        }
        // Front-to-back for opaque/cutout (early-Z friendly), back-to-front for translucent!
        self.prepared_solid
            .sort_unstable_by(|a, b| a.dist2.total_cmp(&b.dist2));
        self.prepared_translucent
            .sort_unstable_by(|a, b| b.dist2.total_cmp(&a.dist2));

        reallocated
    }

    pub(crate) fn draw_solid(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        terrain_group: &wgpu::BindGroup,
        shared_indices: &wgpu::Buffer,
        hdr: bool,
    ) {
        if self.prepared_solid.is_empty() {
            return;
        }
        let pipeline = match &self.solid_hdr {
            Some(lit) if hdr => lit,
            _ => &self.solid_plain,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, terrain_group, &[]);
        pass.set_index_buffer(shared_indices.slice(..), wgpu::IndexFormat::Uint32);
        for d in &self.prepared_solid {
            let Some(sec_gpu) = self
                .grids
                .get(&d.id)
                .and_then(|g| g.sections.get(&d.sec))
            else {
                continue;
            };
            let Some(vb) = &sec_gpu.solid_vb else {
                continue;
            };
            pass.set_bind_group(1, &self.draw_group, &[d.uniform_offset]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw_indexed(0..sec_gpu.solid_quads * 6, 0, 0..1);
        }
    }

    pub(crate) fn draw_translucent(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        terrain_group: &wgpu::BindGroup,
    ) {
        if self.prepared_translucent.is_empty() {
            return;
        }
        pass.set_pipeline(&self.translucent);
        pass.set_bind_group(0, terrain_group, &[]);
        for d in &self.prepared_translucent {
            let Some(sec_gpu) = self
                .grids
                .get(&d.id)
                .and_then(|g| g.sections.get(&d.sec))
            else {
                continue;
            };
            let (Some(vb), Some(ib)) = (&sec_gpu.translucent_vb, &sec_gpu.translucent_ib) else {
                continue;
            };
            pass.set_bind_group(1, &self.draw_group, &[d.uniform_offset]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..sec_gpu.translucent_quads * 6, 0, 0..1);
        }
    }
}

/// CPU mirror of `terrain.wgsl::world_water_suppressed` operating directly on the packed
/// GPU `SubGridDryVolumeGpu` + `dry_bits` buffers (for shader parity unit tests).
pub fn cpu_eval_gpu_water_suppressed(
    vols: &[SubGridDryVolumeGpu],
    bits: &[u32],
    cam_rel_pos: [f32; 3],
) -> bool {
    let eps = DRY_MASK_EPSILON as f32;
    let sample = |v: &SubGridDryVolumeGpu, c: [i32; 3]| -> bool {
        let dx = c[0] - v.local_min[0];
        let dy = c[1] - v.local_min[1];
        let dz = c[2] - v.local_min[2];
        if dx < 0 || dy < 0 || dz < 0 {
            return false;
        }
        let (ux, uy, uz) = (dx as u32, dy as u32, dz as u32);
        if ux >= v.dims[0] || uy >= v.dims[1] || uz >= v.dims[2] {
            return false;
        }
        let idx = (uz * v.dims[1] + uy) * v.dims[0] + ux;
        let bit = v.dims[3] + idx;
        ((bits[(bit >> 5) as usize] >> (bit & 31)) & 1) != 0
    };

    for v in vols {
        if v.dims[0] == 0 {
            continue;
        }
        let m = v.inv_model_cam_rel;
        let p = [
            m[0][0] * cam_rel_pos[0] + m[1][0] * cam_rel_pos[1] + m[2][0] * cam_rel_pos[2] + m[3][0],
            m[0][1] * cam_rel_pos[0] + m[1][1] * cam_rel_pos[1] + m[2][1] * cam_rel_pos[2] + m[3][1],
            m[0][2] * cam_rel_pos[0] + m[1][2] * cam_rel_pos[1] + m[2][2] * cam_rel_pos[2] + m[3][2],
        ];
        let c = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32];
        if sample(v, c) {
            return true;
        }
        let f = [p[0] - c[0] as f32, p[1] - c[1] as f32, p[2] - c[2] as f32];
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
        if lo != [0; 3] || hi != [0; 3] {
            for k in 1u32..8 {
                let o = [
                    if (k & 1) != 0 { hi[0] } else { lo[0] },
                    if (k & 2) != 0 { hi[1] } else { lo[1] },
                    if (k & 4) != 0 { hi[2] } else { lo[2] },
                ];
                if o != [0; 3] && sample(v, [c[0] + o[0], c[1] + o[1], c[2] + o[2]]) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::quat_from_yaw_pitch_roll_deg;

    #[test]
    fn gpu_struct_sizes_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<SubGridDryVolumeGpu>(), 96);
        assert_eq!(std::mem::size_of::<SubGridDrawGpu>(), 80);
        assert!(std::mem::size_of::<SubGridDrawGpu>() <= DRAW_UNIFORM_STRIDE);
    }

    #[test]
    fn pack_dry_volumes_suppresses_rotated_leviathan_interior_at_deep_world_coords() {
        let pos = [100_000.0, -4096.0, -100_000.0];
        let rot = quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0);
        let pose = SubGridPose::at(pos, rot, [0.5, 4.0, 0.5]);
        let mut mask = DryMask::new([-12, 0, -4], [25, 9, 9]);
        for x in -12..=12 {
            for y in 0..=8 {
                for z in -4..=4 {
                    mask.set([x, y, z], true);
                }
            }
        }
        // Open outer hatch override at [12, 2, 0] -> dry = false.
        mask.set([12, 2, 0], false);

        let camera = [100_002.0, -4094.0, -99_998.0];
        let (vols, bits) = pack_dry_volumes(&[(&pose, &mask)], 1.0, camera);
        assert_eq!(vols.len(), 1);
        assert_eq!(bits.len(), 64); // 256 bytes!

        // Cabin center is suppressed.
        let cabin_w = pose.local_to_world([0.5, 4.5, 0.5]);
        let cabin_cam = [
            (cabin_w[0] - camera[0]) as f32,
            (cabin_w[1] - camera[1]) as f32,
            (cabin_w[2] - camera[2]) as f32,
        ];
        assert!(cpu_eval_gpu_water_suppressed(&vols, &bits, cabin_cam));

        // Open outer hatch center is NOT suppressed (seamless airlock join).
        let hatch_w = pose.local_to_world([12.5, 2.5, 0.5]);
        let hatch_cam = [
            (hatch_w[0] - camera[0]) as f32,
            (hatch_w[1] - camera[1]) as f32,
            (hatch_w[2] - camera[2]) as f32,
        ];
        assert!(!cpu_eval_gpu_water_suppressed(&vols, &bits, hatch_cam));

        // Point well outside hull is NOT suppressed.
        let outside_w = pose.local_to_world([0.5, 14.0, 0.5]);
        let outside_cam = [
            (outside_w[0] - camera[0]) as f32,
            (outside_w[1] - camera[1]) as f32,
            (outside_w[2] - camera[2]) as f32,
        ];
        assert!(!cpu_eval_gpu_water_suppressed(&vols, &bits, outside_cam));
    }

    #[test]
    fn terrain_and_oit_wgsl_validate_with_subgrid_and_dry_mask_bindings() {
        let terrain_src = crate::gfx::terrain_shader();
        let module = naga::front::wgsl::parse_str(&terrain_src)
            .expect("terrain.wgsl with SubGrid + DryMask failed WGSL parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("terrain.wgsl with SubGrid + DryMask failed naga validation");

        let oit_src = terrain_src.clone()
            + include_str!("../oit.wgsl")
            + include_str!("../oit_world.wgsl");
        let oit_module = naga::front::wgsl::parse_str(&oit_src)
            .expect("terrain + oit_world.wgsl failed WGSL parse");
        validator
            .validate(&oit_module)
            .expect("terrain + oit_world.wgsl failed naga validation");

        let vis_src = terrain_src + include_str!("../visbuffer.wgsl");
        let vis_module = naga::front::wgsl::parse_str(&vis_src)
            .expect("terrain + visbuffer.wgsl failed WGSL parse");
        validator
            .validate(&vis_module)
            .expect("terrain + visbuffer.wgsl failed naga validation");
    }

    #[test]
    fn open_outer_airlock_hatch_strips_only_exterior_ocean_seam_water_quads() {
        use horizon_world::registry::BlockStateId;
        let pose = SubGridPose::identity([0.0; 3], [0.5, 2.0, 0.5]);
        let mut sg = SubGrid::new(SubGridId(1), "minecraft:overworld", pose, [16, 8, 16], true, true);
        let hull = BlockStateId(1);
        let water = BlockStateId(3);
        // Closed mini hull x in 0..=3, y in 0..=3, z in 0..=2 with an inner bulkhead at x = 2:
        // - Left sealed chamber [1, 1..=2, 1] stays 100% watertight (`dry = true`), holding local water at y=1 + dry air at y=2.
        // - Right outer airlock doorway [3, 1, 1] is open (`water` + `dry_override = false`) facing ocean [4, 1, 1].
        // - Exterior Moonpool belly-shaft water cell [3, 0, 1] (NO dry_override) faces ocean [3, -1, 1].
        for x in 0..=3 {
            for y in 0..=3 {
                for z in 0..=2 {
                    if x == 0 || x == 2 || x == 3 || y == 0 || y == 3 || z == 0 || z == 2 {
                        sg.set_block([x, y, z], hull).unwrap();
                    }
                }
            }
        }
        sg.set_block([1, 1, 1], water).unwrap();
        sg.set_block([3, 1, 1], water).unwrap();
        sg.set_block([3, 0, 1], water).unwrap();
        sg.set_dry_cell_override([3, 1, 1], Some(false));
        sg.rebuild_dry_and_hull(|s| s == hull, |s| s == hull);
        assert!(sg.dry_mask.get([1, 2, 1]), "sealed interior air above flooding chamber must stay dry");
        assert!(!sg.dry_mask.get([3, -1, 1]), "ocean cell below belly shaft must be non-dry");

        let mut mesh = SectionMesh::default();
        let make_quad = |verts: [[f32; 3]; 4], layer: u16| {
            verts.map(|pos| TerrainVertex::new(pos, [0.0, 0.0], layer, 0xFFFF_FFFF, 0x00FF))
        };
        // 1. Exterior +X fluid quad on open doorway [3, 1, 1] facing x=4 (open ocean) -> MUST STRIP!
        mesh.translucent.extend_from_slice(&make_quad(
            [
                [4.0, 1.0, 1.0],
                [4.0, 2.0, 1.0],
                [4.0, 2.0, 2.0],
                [4.0, 1.0, 2.0],
            ],
            0x8001, // fluid bit 0x8000 set
        ));
        // 2. Non-fluid glass quad at [0, 1, 1] (-X face, no 0x8000 bit) -> MUST KEEP!
        mesh.translucent.extend_from_slice(&make_quad(
            [
                [0.0, 1.0, 1.0],
                [0.0, 1.0, 2.0],
                [0.0, 2.0, 2.0],
                [0.0, 2.0, 1.0],
            ],
            0x0005, // glass (bit 15 = 0)
        ));
        // 3. Interior fluid top meniscus inside sealed chamber [1, 1, 1] (+Y facing [1, 2, 1] dry=true) -> MUST KEEP!
        mesh.translucent.extend_from_slice(&make_quad(
            [
                [1.0, 1.88, 1.0],
                [1.0, 1.88, 2.0],
                [2.0, 1.88, 2.0],
                [2.0, 1.88, 1.0],
            ],
            0x8001,
        ));
        // 4. Exterior Moonpool belly-shaft bottom fluid quad at [3, 0, 1] (y = 0.0 facing [3, -1, 1] open ocean)
        //    even WITHOUT a dry_override on [3, 0, 1] -> MUST STRIP when submerged!
        mesh.translucent.extend_from_slice(&make_quad(
            [
                [3.0, 0.0, 1.0],
                [4.0, 0.0, 1.0],
                [4.0, 0.0, 2.0],
                [3.0, 0.0, 2.0],
            ],
            0x8001,
        ));

        let mut surfaced_mesh = SectionMesh {
            translucent: mesh.translucent.clone(),
            ..SectionMesh::default()
        };
        strip_open_hatch_seam_quads(&sg, [0, 0, 0], &mut mesh);
        assert_eq!(mesh.translucent.len(), 8, "expected exactly 2 kept quads (glass + interior water)");
        assert_eq!(mesh.translucent[0].layer, 0x0005);
        assert_eq!(mesh.translucent[4].layer, 0x8001);

        // When surfaced above sea level (`submerged == false`), exterior fluid faces are preserved!
        sg.submerged = false;
        strip_open_hatch_seam_quads(&sg, [0, 0, 0], &mut surfaced_mesh);
        assert_eq!(
            surfaced_mesh.translucent.len(),
            16,
            "surfaced SubGrid must preserve all 4 translucent quads"
        );
    }
}
