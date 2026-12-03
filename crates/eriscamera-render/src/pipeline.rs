//! Core cross-platform `wgpu` optical bokeh, veiling glare, aberration, and sensor character renderer.

use std::sync::mpsc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use eriscamera_depth::{DepthMap, DistanceMapping};
use eriscamera_film::{FilmGpuPackage, FilmGrainGpuParams, FilmShaderHeaderUniforms};
use eriscamera_image::{ColorSpace, LinearRgbImage, ToneMapCurve};
use eriscamera_optics::LensPsfAtlas;
use half::f16;

use crate::atlas_gpu::GpuPsfAtlas;
use crate::error::RenderError;
use crate::params::{BokehQuality, RenderParams, RenderTiming, RenderedOutput, ViewMode, ViewportTransform};
use crate::surface::RenderSurface;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CocPrepUniformsGpu {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    focus_distance_m: f32,
    depth_scale: f32,
    px_per_mm: f32,
    f_stop_ratio: f32,
    max_bokeh_radius_px: f32,
    dilate_radius_tiles: u32,
    bypass_lens: u32,
    _pad0: u32,
    focus_count: u32,
    field_curvature: f32,
    material_blur_mm: f32,
    native_coc_mm_per_diopter: f32,
    focus_planes: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BokehUniformsGpu {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    max_radius_px: f32,
    target_ring_step_px: f32,
    max_rings: u32,
    bypass_lens: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GlareUniformsGpu {
    src_width: u32,
    src_height: u32,
    glare_width: u32,
    glare_height: u32,
    threshold: f32,
    knee: f32,
    sigma: f32,
    radius: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OpticalPostUniformsGpu {
    width: u32,
    height: u32,
    view_mode: u32,
    tonemap_curve: u32,

    bypass_lens: u32,
    src_color_space: u32,
    dst_color_space: u32,
    seed: u32,

    vignetting_strength: f32,
    distortion_strength: f32,
    veiling_glare_gain: f32,
    highlight_rolloff: f32,

    grain_strength: f32,
    grain_size: f32,
    micro_contrast_power: f32,
    exposure_gain: f32,

    color_cast_r: f32,
    color_cast_g: f32,
    color_cast_b: f32,
    split_x: f32,

    focus_distance_m: f32,
    disp_p02: f32,
    disp_p98: f32,
    distortion_overscan: f32,

    perspective_warp: f32,
    lateral_ca: f32,
    field_warp_kind: u32,
    field_warp_strength: f32,

    field_warp_cx: f32,
    field_warp_cy: f32,
    field_warp_soft: f32,
    field_warp_param: f32,

    focus_count: u32,
    field_warp_spin: f32,
    field_warp_charge: f32,
    material_haze: f32,

    material_tint_r: f32,
    material_tint_g: f32,
    material_tint_b: f32,
    linear_passthrough: u32,

    material_scatter_r: f32,
    material_scatter_g: f32,
    material_scatter_b: f32,
    compensate_taking_lens: u32,

    focus_planes: [[f32; 4]; 4],
    native_vignette_k: [f32; 4],
    native_distortion_k: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FilmPassUniformsGpu {
    width: u32,
    height: u32,
    half_w: u32,
    half_h: u32,

    view_mode: u32,
    dst_color_space: u32,
    seed: u32,
    lut_size: u32,

    split_x: f32,
    halation_bins: u32,
    _pad0: u32,
    _pad1: u32,

    lut_shaper: [f32; 4],
    halation_energy_and_radius_mm: [f32; 4],
    irradiation_sigma_and_sensor_mm: [f32; 4],

    grain_crystal_and_sensor: [f32; 4],
    grain_amp_and_chroma: [f32; 4],
    grain_env_and_clump: [f32; 4],
    grain_morph_mono_rms_scale: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PresentUniformsGpu {
    surface_width: f32,
    surface_height: f32,
    image_width: f32,
    image_height: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    surface_is_srgb: u32,
    convert_p3_to_srgb: u32,
    banner_height: f32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<CocPrepUniformsGpu>() == 128);
const _: () = assert!(std::mem::size_of::<BokehUniformsGpu>() == 32);
const _: () = assert!(std::mem::size_of::<GlareUniformsGpu>() == 32);
const _: () = assert!(std::mem::size_of::<OpticalPostUniformsGpu>() == 272);
const _: () = assert!(std::mem::size_of::<FilmPassUniformsGpu>() == 160);
const _: () = assert!(std::mem::size_of::<PresentUniformsGpu>() == 48);

struct GpuFilmState {
    cache_key: u64,
    lut_size: u32,
    halation_bins: u32,
    header: FilmShaderHeaderUniforms,
    grain: FilmGrainGpuParams,
    buf_lut: wgpu::Buffer,
    buf_halation: wgpu::Buffer,
}

struct PhotoGpuTargets {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    glare_w: u32,
    glare_h: u32,
    film_half_w: u32,
    film_half_h: u32,

    src_hdr_tex: wgpu::Texture,
    src_hdr_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    #[allow(dead_code)]
    coc_tex: wgpu::Texture,
    coc_view: wgpu::TextureView,

    #[allow(dead_code)]
    fg_tile_a_tex: wgpu::Texture,
    fg_tile_a_view: wgpu::TextureView,
    #[allow(dead_code)]
    fg_tile_b_tex: wgpu::Texture,

    #[allow(dead_code)]
    bokeh_hdr_tex: wgpu::Texture,
    bokeh_hdr_view: wgpu::TextureView,

    #[allow(dead_code)]
    glare_a_tex: wgpu::Texture,
    glare_a_view: wgpu::TextureView,
    #[allow(dead_code)]
    glare_b_tex: wgpu::Texture,

    linear_out_tex: wgpu::Texture,
    linear_out_view: wgpu::TextureView,
    #[allow(dead_code)]
    film_half_tex: wgpu::Texture,
    film_half_view: wgpu::TextureView,
    film_out_tex: wgpu::Texture,
    film_out_view: wgpu::TextureView,
    display_rgba8_tex: wgpu::Texture,
    display_rgba8_view: wgpu::TextureView,

    // Cached bind groups that only depend on photo targets (not PSF atlas).
    bg_fg_reduce: wgpu::BindGroup,
    bg_fg_dilate_h: wgpu::BindGroup,
    bg_fg_dilate_v: wgpu::BindGroup,
    bg_glare_extract: wgpu::BindGroup,
    bg_glare_blur_h: wgpu::BindGroup,
    bg_glare_blur_v: wgpu::BindGroup,
    bg_film_downsample: wgpu::BindGroup,
    bg_present: wgpu::BindGroup,
}

struct AtlasDependentBindGroups {
    atlas_key: String,
    bg_coc_prep: wgpu::BindGroup,
    bg_psf_bokeh: wgpu::BindGroup,
    bg_optical_post: wgpu::BindGroup,
}

struct GpuTimestampResources {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    period_ns: f32,
}

/// Cross-platform `wgpu` optical bokeh, aberration, and sensor character renderer.
///
/// Supports both zero-readback interactive presentation onto a [`RenderSurface`] (macOS Metal,
/// Android Vulkan, desktop windows) and headless offscreen rendering with full-precision linear
/// HDR + display RGBA8 readback.
pub struct OpticalRenderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,

    linear_sampler: wgpu::Sampler,

    // Bind group layouts
    bgl_coc_prep: wgpu::BindGroupLayout,
    bgl_fg_tile: wgpu::BindGroupLayout,
    bgl_psf_bokeh: wgpu::BindGroupLayout,
    bgl_glare: wgpu::BindGroupLayout,
    bgl_optical_post: wgpu::BindGroupLayout,
    bgl_film_downsample: wgpu::BindGroupLayout,
    bgl_film_emulsion: wgpu::BindGroupLayout,
    bgl_present: wgpu::BindGroupLayout,

    // Compute pipelines
    pipe_coc_prep: wgpu::ComputePipeline,
    pipe_fg_reduce: wgpu::ComputePipeline,
    pipe_fg_dilate_h: wgpu::ComputePipeline,
    pipe_fg_dilate_v: wgpu::ComputePipeline,
    pipe_psf_bokeh: wgpu::ComputePipeline,
    pipe_glare_extract: wgpu::ComputePipeline,
    pipe_glare_blur_h: wgpu::ComputePipeline,
    pipe_glare_blur_v: wgpu::ComputePipeline,
    pipe_optical_post: wgpu::ComputePipeline,
    pipe_film_downsample: wgpu::ComputePipeline,
    pipe_film_emulsion: wgpu::ComputePipeline,

    // Presentation shader & layout (surface pipelines are compiled per-surface format)
    present_shader: wgpu::ShaderModule,
    present_pipeline_layout: wgpu::PipelineLayout,

    // Persistent uniform buffers
    buf_coc_uniforms: wgpu::Buffer,
    buf_bokeh_uniforms: wgpu::Buffer,
    buf_glare_uniforms: wgpu::Buffer,
    buf_post_uniforms: wgpu::Buffer,
    buf_film_uniforms: wgpu::Buffer,
    buf_present_uniforms: wgpu::Buffer,

    // Optional hardware timestamp query resources
    timestamps: Option<GpuTimestampResources>,

    // Cached photo state & GPU textures
    photo_id: Option<u64>,
    photo_color_space: ColorSpace,
    last_output_color_space: ColorSpace,
    disp_p02: f32,
    disp_p98: f32,
    targets: Option<PhotoGpuTargets>,

    // Cached PSF atlas & bind groups
    psf_atlas: GpuPsfAtlas,
    distortion_curve_cpu: Vec<f32>,
    atlas_bgs: Option<AtlasDependentBindGroups>,

    // Cached ray-traced film emulsion package & bind group
    film_state: Option<GpuFilmState>,
    film_bg: Option<(u64, wgpu::BindGroup)>,
    last_frame_used_film: bool,

    // Optional top lens banner composited directly above the photo during presentation
    banner_tex: wgpu::Texture,
    banner_view: wgpu::TextureView,
    banner_dims: (u32, u32),
    banner_active_height: u32,
}

impl OpticalRenderer {
    /// Initializes a headless `wgpu` optical renderer on the preferred native GPU (Metal on macOS,
    /// Vulkan on Android/Linux, DX12 on Windows).
    pub fn new_headless() -> Result<Self, RenderError> {
        let instance = create_wgpu_instance();
        let adapter = request_adapter(&instance, None)?;
        Self::from_instance_and_adapter(instance, adapter)
    }

    /// Initializes the renderer together with a window-backed [`RenderSurface`], guaranteeing
    /// adapter-surface compatibility.
    pub fn new_with_surface<'w>(
        target: impl Into<wgpu::SurfaceTarget<'w>>,
        width: u32,
        height: u32,
    ) -> Result<(Self, RenderSurface<'w>), RenderError> {
        let instance = create_wgpu_instance();
        let surface = instance.create_surface(target).map_err(|e| RenderError::Surface(e.to_string()))?;
        let adapter = request_adapter(&instance, Some(&surface))?;
        let renderer = Self::from_instance_and_adapter(instance, adapter)?;
        let render_surface = RenderSurface::new(
            surface,
            &renderer.adapter,
            &renderer.device,
            &renderer.present_shader,
            &renderer.present_pipeline_layout,
            width,
            height,
        )?;
        Ok((renderer, render_surface))
    }

    /// Attaches a new safe [`RenderSurface`] to an existing renderer.
    pub fn create_surface<'w>(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'w>>,
        width: u32,
        height: u32,
    ) -> Result<RenderSurface<'w>, RenderError> {
        let surface = self.instance.create_surface(target).map_err(|e| RenderError::Surface(e.to_string()))?;
        RenderSurface::new(
            surface,
            &self.adapter,
            &self.device,
            &self.present_shader,
            &self.present_pipeline_layout,
            width,
            height,
        )
    }

    /// Attaches a [`RenderSurface<'static>`] from raw platform display and window handles
    /// (e.g. `AppKitWindowHandle` for macOS `NSView`/`CAMetalLayer` or `AndroidNdkWindowHandle`
    /// for Android `ANativeWindow`).
    ///
    /// # Safety
    ///
    /// Both `raw_display_handle` and `raw_window_handle` must refer to valid live platform objects
    /// that outlive the returned [`RenderSurface<'static>`].
    pub unsafe fn create_surface_from_raw_handles(
        &self,
        raw_display_handle: raw_window_handle::RawDisplayHandle,
        raw_window_handle: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<RenderSurface<'static>, RenderError> {
        let target =
            wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(raw_display_handle), raw_window_handle };
        // SAFETY: Caller guarantees raw display/window handles are valid and outlive the surface.
        let surface =
            unsafe { self.instance.create_surface_unsafe(target) }.map_err(|e| RenderError::Surface(e.to_string()))?;
        RenderSurface::new(
            surface,
            &self.adapter,
            &self.device,
            &self.present_shader,
            &self.present_pipeline_layout,
            width,
            height,
        )
    }

    /// Reconfigures `surface` after a viewport resize.
    pub fn resize_surface(&self, surface: &mut RenderSurface<'_>, width: u32, height: u32) {
        surface.resize(&self.device, width, height);
    }

    /// Returns hardware metadata for the active GPU adapter.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// Returns the dimensions `(width, height)` of the currently uploaded photo, if any.
    pub fn photo_dimensions(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| (t.width, t.height))
    }

    /// Returns the display output `TextureView` (`Rgba8Unorm`) if a photo has been uploaded.
    pub fn display_texture_view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.display_rgba8_view)
    }

    /// Sets or clears the optional top lens banner (`Rgba8Unorm`, straight RGBA8 `width * height * 4`)
    /// composited directly above the photo during [`Self::present_to_surface`].
    pub fn set_top_banner(&mut self, banner: Option<(u32, u32, &[u8])>) -> Result<(), RenderError> {
        let Some((w, h, rgba8)) = banner else {
            self.banner_active_height = 0;
            return Ok(());
        };

        if w == 0 || h == 0 {
            return Err(RenderError::InvalidInput("top banner has zero width or height".into()));
        }
        let max_dim = self.device.limits().max_texture_dimension_2d;
        if w > max_dim || h > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "top banner dimensions ({w}x{h}) exceed GPU max_texture_dimension_2d ({max_dim})"
            )));
        }
        let expected_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RenderError::InvalidInput("top banner dimensions overflow buffer size".into()))?;
        if rgba8.len() != expected_len {
            return Err(RenderError::InvalidInput(format!(
                "top banner RGBA8 buffer length mismatch: expected {expected_len}, got {}",
                rgba8.len()
            )));
        }
        let bytes_per_row = w
            .checked_mul(4)
            .ok_or_else(|| RenderError::InvalidInput("top banner width overflows bytes_per_row".into()))?;

        if self.banner_dims != (w, h) {
            let banner_tex = create_tex2d(
                &self.device,
                "top_banner_tex",
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );
            let banner_view = banner_tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.banner_tex = banner_tex;
            self.banner_view = banner_view;
            self.banner_dims = (w, h);

            if let Some(targets) = self.targets.as_mut() {
                targets.bg_present = create_present_bind_group(
                    &self.device,
                    &self.bgl_present,
                    &self.buf_present_uniforms,
                    &targets.display_rgba8_view,
                    &self.linear_sampler,
                    &self.banner_view,
                );
            }
        }

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.banner_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba8,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.banner_active_height = h;
        Ok(())
    }

    /// Returns the active top banner height in image pixels (`0` when disabled).
    #[inline]
    pub const fn top_banner_height(&self) -> u32 {
        self.banner_active_height
    }

    /// Uploads a scene-referred linear photo and its metric depth map to GPU memory.
    ///
    /// Cached by `id`: calling again with the same `id` and matching dimensions is a no-op.
    /// Intermediate GPU textures are only reallocated when dimensions change.
    pub fn upload_photo(&mut self, id: u64, image: &LinearRgbImage, depth: &DepthMap) -> Result<(), RenderError> {
        if image.width == 0 || image.height == 0 {
            return Err(RenderError::InvalidInput("input image has zero width or height".into()));
        }
        if image.pixels.len() != (image.width as usize) * (image.height as usize) {
            return Err(RenderError::InvalidInput("input image pixel buffer length mismatch".into()));
        }
        if depth.width == 0
            || depth.height == 0
            || depth.meters.len() != (depth.width as usize) * (depth.height as usize)
        {
            return Err(RenderError::InvalidInput("depth map is empty or has mismatched dimensions".into()));
        }

        if self.photo_id == Some(id)
            && self.targets.as_ref().is_some_and(|t| t.width == image.width && t.height == image.height)
        {
            return Ok(());
        }

        let w = image.width;
        let h = image.height;
        let resized_depth;
        let aligned_depth: &DepthMap = if depth.width == w && depth.height == h {
            depth
        } else {
            resized_depth = depth.resize_bilinear(w, h);
            &resized_depth
        };

        let needs_realloc = self.targets.as_ref().is_none_or(|t| t.width != w || t.height != h);
        if needs_realloc {
            let targets = self.allocate_photo_targets(w, h);
            self.targets = Some(targets);
            self.atlas_bgs = None;
            self.film_bg = None;
        }

        // Pack linear HDR RGB into Rgba16Float (`f16` holds up to 65504.0 with 10-bit precision).
        let mut rgba16f = Vec::with_capacity((w as usize) * (h as usize) * 4);
        let one_f16 = f16::ONE.to_bits();
        for &px in &image.pixels {
            rgba16f.push(f16::from_f32(sanitize_hdr(px[0])).to_bits());
            rgba16f.push(f16::from_f32(sanitize_hdr(px[1])).to_bits());
            rgba16f.push(f16::from_f32(sanitize_hdr(px[2])).to_bits());
            rgba16f.push(one_f16);
        }

        let targets = self.targets.as_ref().expect("targets allocated");
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.src_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&rgba16f),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&aligned_depth.meters),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );

        let (p02, p98) = compute_disparity_percentiles(&aligned_depth.meters);
        self.disp_p02 = p02;
        self.disp_p98 = p98;
        self.photo_color_space = image.color_space;
        self.photo_id = Some(id);

        Ok(())
    }

    /// Uploads (or clears) a ray-traced [`FilmGpuPackage`] containing the baked 3D photochemical
    /// LUT, 64-bin Monte-Carlo Fresnel/TIR halation PSF, Mie irradiation sigmas, and physical
    /// silver-halide / dye-cloud grain uniforms. Cached by `package_hash()`.
    pub fn upload_film_package(&mut self, package: Option<&FilmGpuPackage>) {
        let Some(pkg) = package else {
            self.film_state = None;
            self.film_bg = None;
            return;
        };
        let key = pkg.package_hash();
        if self.film_state.as_ref().is_some_and(|s| s.cache_key == key) {
            return;
        }
        let lut_bytes = pkg.lut_bytes();
        let hal_bytes = pkg.halation_profile_bytes();

        let buf_lut = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("film_3d_lut_buf"),
            size: lut_bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf_lut, 0, lut_bytes);

        let buf_halation = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("film_halation_profile_buf"),
            size: hal_bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf_halation, 0, hal_bytes);

        self.film_state = Some(GpuFilmState {
            cache_key: key,
            lut_size: pkg.lut_size,
            halation_bins: pkg.halation_samples,
            header: pkg.shader_header_uniforms(),
            grain: pkg.grain_params,
            buf_lut,
            buf_halation,
        });
        self.film_bg = None;
    }

    /// Uploads a ray-traced [`LensPsfAtlas`] to GPU memory, skipping re-upload if the atlas's
    /// deterministic [`LensPsfAtlas::cache_key`] already matches the resident GPU atlas.
    pub fn upload_psf_atlas(&mut self, atlas: &LensPsfAtlas) -> Result<(), RenderError> {
        let key = atlas.cache_key();
        if self.psf_atlas.cache_key() == key {
            return Ok(());
        }
        let gpu_atlas = GpuPsfAtlas::from_atlas(&self.device, &self.queue, atlas)?;
        self.psf_atlas = gpu_atlas;
        self.distortion_curve_cpu = atlas.distortion_curve.clone();
        self.atlas_bgs = None;
        Ok(())
    }

    /// Runs the full optical GPU pipeline (CoC prep + tile dilation -> PSF bokeh -> veiling glare
    /// -> optical post-processing) into internal GPU textures with zero CPU readback.
    pub fn render_to_texture(&mut self, params: &RenderParams) -> Result<RenderTiming, RenderError> {
        let started = Instant::now();
        let (w, h) = self.encode_and_submit_pipeline(params, false)?;
        let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
        Ok(RenderTiming { total_ms: elapsed_ms, bokeh_ms: 0.0, width: w, height: h })
    }

    /// Presents the most recently rendered display texture onto `surface` with aspect-preserving
    /// fit, zoom/pan [`ViewportTransform`], and matte obsidian (`#0B0C0E`) backdrop.
    pub fn present_to_surface(
        &mut self,
        surface: &mut RenderSurface<'_>,
        transform: ViewportTransform,
    ) -> Result<(), RenderError> {
        let Some(targets) = self.targets.as_ref() else {
            return Err(RenderError::InvalidInput("cannot present before a photo has been uploaded".into()));
        };

        // Ensure the swapchain's color space (`DisplayP3` vs `Srgb`) matches the rendered frame!
        surface.sync_color_space(&self.device, self.last_output_color_space);

        let present_u = PresentUniformsGpu {
            surface_width: surface.width() as f32,
            surface_height: surface.height() as f32,
            image_width: targets.width as f32,
            image_height: targets.height as f32,
            zoom: if transform.zoom.is_finite() { transform.zoom.max(0.05) } else { 1.0 },
            pan_x: if transform.pan_x.is_finite() { transform.pan_x } else { 0.0 },
            pan_y: if transform.pan_y.is_finite() { transform.pan_y } else { 0.0 },
            surface_is_srgb: u32::from(surface.format().is_srgb()),
            convert_p3_to_srgb: u32::from(
                self.last_output_color_space == ColorSpace::LinearDisplayP3 && !surface.supports_display_p3,
            ),
            banner_height: self.banner_active_height as f32,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue.write_buffer(&self.buf_present_uniforms, 0, bytemuck::bytes_of(&present_u));

        let surface_texture = match surface.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => tex,
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated => {
                surface.reconfigure(&self.device);
                match surface.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex) | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    other => {
                        return Err(RenderError::Surface(format!(
                            "failed to acquire surface texture after reconfigure: {other:?}"
                        )));
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            other => {
                return Err(RenderError::Surface(format!("surface texture acquisition failed: {other:?}")));
            }
        };

        let swapchain_view = surface_texture.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("present_encoder") });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swapchain_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&surface.pipeline);
            rpass.set_bind_group(0, &targets.bg_present, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit([encoder.finish()]);
        self.queue.present(surface_texture);
        Ok(())
    }

    /// Runs the full optical GPU pipeline and reads back BOTH the unclipped scene-referred linear
    /// HDR [`LinearRgbImage`] and the tone-mapped OETF-encoded RGBA8 display buffer.
    pub fn render_readback(&mut self, params: &RenderParams) -> Result<RenderedOutput, RenderError> {
        let wall_start = Instant::now();
        let (w, h) = self.encode_and_submit_pipeline(params, true)?;

        let targets = self.targets.as_ref().expect("targets present after render");
        let lin_row_bytes = align_to_256(w * 16);
        let lin_buf_size = u64::from(lin_row_bytes) * u64::from(h);
        let disp_row_bytes = align_to_256(w * 4);
        let disp_buf_size = u64::from(disp_row_bytes) * u64::from(h);

        let lin_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear_readback_staging"),
            size: lin_buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let disp_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display_readback_staging"),
            size: disp_buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let linear_readback_tex =
            if self.last_frame_used_film { &targets.film_out_tex } else { &targets.linear_out_tex };
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback_encoder") });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: linear_readback_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &lin_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(lin_row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.display_rgba8_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &disp_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(disp_row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);

        // Map all staging buffers concurrently and poll once until GPU completion.
        let (tx_lin, rx_lin) = mpsc::channel();
        lin_staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_lin.send(res);
        });
        let (tx_disp, rx_disp) = mpsc::channel();
        disp_staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_disp.send(res);
        });

        let rx_ts = if let Some(ts) = &self.timestamps {
            let (tx_ts, rx_ts) = mpsc::channel();
            ts.readback_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_ts.send(res);
            });
            Some(rx_ts)
        } else {
            None
        };

        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(format!("device poll failed: {e}")))?;

        rx_lin
            .recv()
            .map_err(|e| RenderError::Readback(format!("linear readback channel closed: {e}")))?
            .map_err(|e| RenderError::Readback(format!("linear buffer map failed: {e}")))?;
        rx_disp
            .recv()
            .map_err(|e| RenderError::Readback(format!("display readback channel closed: {e}")))?
            .map_err(|e| RenderError::Readback(format!("display buffer map failed: {e}")))?;

        let wall_ms = wall_start.elapsed().as_secs_f32() * 1000.0;

        // Unpack hardware GPU timestamps if supported.
        let mut total_ms = wall_ms;
        let mut bokeh_ms = 0.0_f32;
        if let (Some(ts), Some(rx_ts)) = (&self.timestamps, rx_ts) {
            let ok = rx_ts.recv().ok().and_then(Result::ok).is_some();
            if ok {
                if let Ok(view) = ts.readback_buf.slice(..).get_mapped_range() {
                    let ticks: &[u64] = bytemuck::cast_slice(&view);
                    if ticks.len() >= 4 {
                        let ns_per_tick = f64::from(ts.period_ns);
                        let total_ticks = ticks[3].saturating_sub(ticks[0]);
                        let bokeh_ticks = ticks[2].saturating_sub(ticks[1]);
                        let gpu_total = ((total_ticks as f64) * ns_per_tick * 1e-6) as f32;
                        let gpu_bokeh = ((bokeh_ticks as f64) * ns_per_tick * 1e-6) as f32;
                        if gpu_total.is_finite() && gpu_total > 0.0 {
                            total_ms = gpu_total;
                        }
                        if gpu_bokeh.is_finite() && gpu_bokeh >= 0.0 {
                            bokeh_ms = gpu_bokeh;
                        }
                    }
                    drop(view);
                }
                ts.readback_buf.unmap();
            }
        }

        // Unpack linear Rgba32Float rows into tightly packed `[f32; 3]` pixels.
        let mut linear_pixels = Vec::with_capacity((w as usize) * (h as usize));
        {
            let view = lin_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderError::Readback(format!("linear get_mapped_range failed: {e}")))?;
            let row_stride = lin_row_bytes as usize;
            for y in 0..(h as usize) {
                let row_bytes = &view[(y * row_stride)..(y * row_stride + (w as usize) * 16)];
                let floats: &[f32] = bytemuck::cast_slice(row_bytes);
                for px in floats.as_chunks::<4>().0 {
                    linear_pixels.push([px[0], px[1], px[2]]);
                }
            }
        }
        lin_staging.unmap();

        // Unpack display Rgba8Unorm rows into tightly packed RGBA8 bytes.
        let mut srgb_rgba8 = Vec::with_capacity((w as usize) * (h as usize) * 4);
        {
            let view = disp_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderError::Readback(format!("display get_mapped_range failed: {e}")))?;
            let row_stride = disp_row_bytes as usize;
            let tight_row = (w as usize) * 4;
            for y in 0..(h as usize) {
                let row = &view[(y * row_stride)..(y * row_stride + tight_row)];
                srgb_rgba8.extend_from_slice(row);
            }
        }
        disp_staging.unmap();

        let linear = LinearRgbImage::from_pixels(w, h, linear_pixels, params.output_color_space);
        Ok(RenderedOutput { linear, srgb_rgba8, timing: RenderTiming { total_ms, bokeh_ms, width: w, height: h } })
    }

    fn from_instance_and_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter) -> Result<Self, RenderError> {
        let supports_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features =
            if supports_timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("eriscamera_device"),
            required_features,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| RenderError::DeviceRequest(e.to_string()))?;

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eriscamera_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Compile all WGSL shader modules.
        let coc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("coc_prep_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/coc_prep.wgsl").into()),
        });
        let bokeh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("psf_bokeh_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/psf_bokeh.wgsl").into()),
        });
        let glare_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glare_blur_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/glare_blur.wgsl").into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("optical_post_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/optical_post.wgsl").into()),
        });
        let film_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("film_emulsion_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/film_emulsion.wgsl").into()),
        });
        let present_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/present.wgsl").into()),
        });

        // Explicit bind group layouts.
        let bgl_coc_prep = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_coc_prep"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_bgl_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_bgl_entry(2, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(3, wgpu::ShaderStages::COMPUTE, false),
                storage_tex2d_bgl_entry(4, wgpu::TextureFormat::Rgba32Float),
            ],
        });

        let bgl_fg_tile = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fg_tile"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(5, wgpu::ShaderStages::COMPUTE, false),
                storage_tex2d_bgl_entry(6, wgpu::TextureFormat::Rgba32Float),
            ],
        });

        let bgl_psf_bokeh = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_psf_bokeh"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_bgl_entry(1, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(2, wgpu::ShaderStages::COMPUTE, true),
                tex2d_bgl_entry(3, wgpu::ShaderStages::COMPUTE, false),
                tex2d_bgl_entry(4, wgpu::ShaderStages::COMPUTE, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                sampler_bgl_entry(6, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_bgl_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        });

        let bgl_glare = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_glare"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(1, wgpu::ShaderStages::COMPUTE, true),
                sampler_bgl_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_bgl_entry(3, wgpu::TextureFormat::Rgba16Float),
            ],
        });

        let bgl_optical_post = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_optical_post"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_bgl_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_bgl_entry(2, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(3, wgpu::ShaderStages::COMPUTE, true),
                tex2d_bgl_entry(4, wgpu::ShaderStages::COMPUTE, true),
                tex2d_bgl_entry(5, wgpu::ShaderStages::COMPUTE, true),
                tex2d_bgl_entry(6, wgpu::ShaderStages::COMPUTE, false),
                sampler_bgl_entry(7, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_bgl_entry(8, wgpu::TextureFormat::Rgba32Float),
                storage_tex2d_bgl_entry(9, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });

        let bgl_film_downsample = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_film_downsample"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_tex2d_bgl_entry(8, wgpu::TextureFormat::Rgba16Float),
            ],
        });

        let bgl_film_emulsion = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_film_emulsion"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                tex2d_bgl_entry(1, wgpu::ShaderStages::COMPUTE, false),
                tex2d_bgl_entry(2, wgpu::ShaderStages::COMPUTE, true),
                sampler_bgl_entry(3, wgpu::ShaderStages::COMPUTE),
                storage_ro_bgl_entry(4, wgpu::ShaderStages::COMPUTE),
                storage_ro_bgl_entry(5, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_bgl_entry(6, wgpu::TextureFormat::Rgba32Float),
                storage_tex2d_bgl_entry(7, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });

        let bgl_present = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_present"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex2d_bgl_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                sampler_bgl_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex2d_bgl_entry(3, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });

        // Compute pipelines.
        let pipe_coc_prep =
            create_compute_pipeline(&device, "pipe_coc_prep", &bgl_coc_prep, &coc_shader, "coc_prep_main");
        let pipe_fg_reduce =
            create_compute_pipeline(&device, "pipe_fg_reduce", &bgl_fg_tile, &coc_shader, "fg_tile_reduce_main");
        let pipe_fg_dilate_h =
            create_compute_pipeline(&device, "pipe_fg_dilate_h", &bgl_fg_tile, &coc_shader, "fg_tile_dilate_h_main");
        let pipe_fg_dilate_v =
            create_compute_pipeline(&device, "pipe_fg_dilate_v", &bgl_fg_tile, &coc_shader, "fg_tile_dilate_v_main");
        let pipe_psf_bokeh =
            create_compute_pipeline(&device, "pipe_psf_bokeh", &bgl_psf_bokeh, &bokeh_shader, "psf_bokeh_main");
        let pipe_glare_extract =
            create_compute_pipeline(&device, "pipe_glare_extract", &bgl_glare, &glare_shader, "glare_extract_main");
        let pipe_glare_blur_h =
            create_compute_pipeline(&device, "pipe_glare_blur_h", &bgl_glare, &glare_shader, "glare_blur_h_main");
        let pipe_glare_blur_v =
            create_compute_pipeline(&device, "pipe_glare_blur_v", &bgl_glare, &glare_shader, "glare_blur_v_main");
        let pipe_optical_post =
            create_compute_pipeline(&device, "pipe_optical_post", &bgl_optical_post, &post_shader, "optical_post_main");
        let pipe_film_downsample = create_compute_pipeline(
            &device,
            "pipe_film_downsample",
            &bgl_film_downsample,
            &film_shader,
            "film_downsample_main",
        );
        let pipe_film_emulsion = create_compute_pipeline(
            &device,
            "pipe_film_emulsion",
            &bgl_film_emulsion,
            &film_shader,
            "film_emulsion_main",
        );

        let present_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl_present)],
            immediate_size: 0,
        });

        // Persistent uniform buffers.
        let buf_coc_uniforms = create_uniform_buffer::<CocPrepUniformsGpu>(&device, "buf_coc_uniforms");
        let buf_bokeh_uniforms = create_uniform_buffer::<BokehUniformsGpu>(&device, "buf_bokeh_uniforms");
        let buf_glare_uniforms = create_uniform_buffer::<GlareUniformsGpu>(&device, "buf_glare_uniforms");
        let buf_post_uniforms = create_uniform_buffer::<OpticalPostUniformsGpu>(&device, "buf_post_uniforms");
        let buf_film_uniforms = create_uniform_buffer::<FilmPassUniformsGpu>(&device, "buf_film_uniforms");
        let buf_present_uniforms = create_uniform_buffer::<PresentUniformsGpu>(&device, "buf_present_uniforms");

        // Optional GPU timestamp query resources.
        let timestamps = if supports_timestamps {
            let period_ns = queue.get_timestamp_period();
            if period_ns.is_finite() && period_ns > 0.0 {
                let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("render_timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 4,
                });
                let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp_resolve_buf"),
                    size: 32,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp_readback_buf"),
                    size: 32,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                Some(GpuTimestampResources { query_set, resolve_buf, readback_buf, period_ns })
            } else {
                None
            }
        } else {
            None
        };

        let psf_atlas = GpuPsfAtlas::fallback_identity(&device, &queue);

        let banner_tex = create_tex2d(
            &device,
            "top_banner_tex",
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &banner_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8, 0, 0, 255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let banner_view = banner_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            linear_sampler,
            bgl_coc_prep,
            bgl_fg_tile,
            bgl_psf_bokeh,
            bgl_glare,
            bgl_optical_post,
            bgl_film_downsample,
            bgl_film_emulsion,
            bgl_present,
            pipe_coc_prep,
            pipe_fg_reduce,
            pipe_fg_dilate_h,
            pipe_fg_dilate_v,
            pipe_psf_bokeh,
            pipe_glare_extract,
            pipe_glare_blur_h,
            pipe_glare_blur_v,
            pipe_optical_post,
            pipe_film_downsample,
            pipe_film_emulsion,
            present_shader,
            present_pipeline_layout,
            buf_coc_uniforms,
            buf_bokeh_uniforms,
            buf_glare_uniforms,
            buf_post_uniforms,
            buf_film_uniforms,
            buf_present_uniforms,
            timestamps,
            photo_id: None,
            photo_color_space: ColorSpace::LinearSrgb,
            last_output_color_space: ColorSpace::LinearDisplayP3,
            disp_p02: 0.0,
            disp_p98: 1.0,
            targets: None,
            psf_atlas,
            distortion_curve_cpu: vec![0.0, 0.0],
            atlas_bgs: None,
            film_state: None,
            film_bg: None,
            last_frame_used_film: false,
            banner_tex,
            banner_view,
            banner_dims: (1, 1),
            banner_active_height: 0,
        })
    }

    fn allocate_photo_targets(&self, w: u32, h: u32) -> PhotoGpuTargets {
        let tile_w = w.div_ceil(8).max(1);
        let tile_h = h.div_ceil(8).max(1);
        let glare_w = (w / 4).max(1);
        let glare_h = (h / 4).max(1);
        let film_half_w = (w / 2).max(1);
        let film_half_h = (h / 2).max(1);

        let src_hdr_tex = create_tex2d(
            &self.device,
            "src_hdr_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let src_hdr_view = src_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = create_tex2d(
            &self.device,
            "depth_tex",
            w,
            h,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let coc_tex = create_tex2d(
            &self.device,
            "coc_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let coc_view = coc_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fg_tile_a_tex = create_tex2d(
            &self.device,
            "fg_tile_a_tex",
            tile_w,
            tile_h,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let fg_tile_a_view = fg_tile_a_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fg_tile_b_tex = create_tex2d(
            &self.device,
            "fg_tile_b_tex",
            tile_w,
            tile_h,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let fg_tile_b_view = fg_tile_b_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bokeh_hdr_tex = create_tex2d(
            &self.device,
            "bokeh_hdr_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let bokeh_hdr_view = bokeh_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let glare_a_tex = create_tex2d(
            &self.device,
            "glare_a_tex",
            glare_w,
            glare_h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let glare_a_view = glare_a_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let glare_b_tex = create_tex2d(
            &self.device,
            "glare_b_tex",
            glare_w,
            glare_h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let glare_b_view = glare_b_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let linear_out_tex = create_tex2d(
            &self.device,
            "linear_out_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let linear_out_view = linear_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let film_half_tex = create_tex2d(
            &self.device,
            "film_half_tex",
            film_half_w,
            film_half_h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let film_half_view = film_half_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let film_out_tex = create_tex2d(
            &self.device,
            "film_out_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let film_out_view = film_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let display_rgba8_tex = create_tex2d(
            &self.device,
            "display_rgba8_tex",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let display_rgba8_view = display_rgba8_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg_fg_reduce = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fg_reduce"),
            layout: &self.bgl_fg_tile,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_coc_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&coc_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&fg_tile_a_view) },
            ],
        });
        let bg_fg_dilate_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fg_dilate_h"),
            layout: &self.bgl_fg_tile,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_coc_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&fg_tile_a_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&fg_tile_b_view) },
            ],
        });
        let bg_fg_dilate_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fg_dilate_v"),
            layout: &self.bgl_fg_tile,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_coc_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&fg_tile_b_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&fg_tile_a_view) },
            ],
        });

        let bg_glare_extract = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_glare_extract"),
            layout: &self.bgl_glare,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_glare_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bokeh_hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&glare_a_view) },
            ],
        });
        let bg_glare_blur_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_glare_blur_h"),
            layout: &self.bgl_glare,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_glare_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&glare_a_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&glare_b_view) },
            ],
        });
        let bg_glare_blur_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_glare_blur_v"),
            layout: &self.bgl_glare,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_glare_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&glare_b_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&glare_a_view) },
            ],
        });

        let bg_film_downsample = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_film_downsample"),
            layout: &self.bgl_film_downsample,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_film_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&linear_out_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&film_half_view) },
            ],
        });

        let bg_present = create_present_bind_group(
            &self.device,
            &self.bgl_present,
            &self.buf_present_uniforms,
            &display_rgba8_view,
            &self.linear_sampler,
            &self.banner_view,
        );

        PhotoGpuTargets {
            width: w,
            height: h,
            tile_w,
            tile_h,
            glare_w,
            glare_h,
            film_half_w,
            film_half_h,
            src_hdr_tex,
            src_hdr_view,
            depth_tex,
            depth_view,
            coc_tex,
            coc_view,
            fg_tile_a_tex,
            fg_tile_a_view,
            fg_tile_b_tex,
            bokeh_hdr_tex,
            bokeh_hdr_view,
            glare_a_tex,
            glare_a_view,
            glare_b_tex,
            linear_out_tex,
            linear_out_view,
            film_half_tex,
            film_half_view,
            film_out_tex,
            film_out_view,
            display_rgba8_tex,
            display_rgba8_view,
            bg_fg_reduce,
            bg_fg_dilate_h,
            bg_fg_dilate_v,
            bg_glare_extract,
            bg_glare_blur_h,
            bg_glare_blur_v,
            bg_film_downsample,
            bg_present,
        }
    }

    fn ensure_atlas_bind_groups(&mut self) -> Result<(), RenderError> {
        let Some(targets) = self.targets.as_ref() else {
            return Err(RenderError::InvalidInput("cannot render before a photo has been uploaded".into()));
        };

        let key = self.psf_atlas.cache_key();
        if self.atlas_bgs.as_ref().is_some_and(|b| b.atlas_key == key) {
            return Ok(());
        }

        let bg_coc_prep = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_coc_prep"),
            layout: &self.bgl_coc_prep,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_coc_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.psf_atlas.header_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.psf_atlas.slices_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&targets.coc_view) },
            ],
        });

        let bg_psf_bokeh = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_psf_bokeh"),
            layout: &self.bgl_psf_bokeh,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_bokeh_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.psf_atlas.header_buffer().as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.src_hdr_view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.coc_view) },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&targets.fg_tile_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(self.psf_atlas.view()),
                },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&targets.bokeh_hdr_view),
                },
            ],
        });

        let bg_optical_post = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_optical_post"),
            layout: &self.bgl_optical_post,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_post_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.psf_atlas.header_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.psf_atlas.curves_buffer().as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.src_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&targets.bokeh_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&targets.glare_a_view),
                },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&targets.linear_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&targets.display_rgba8_view),
                },
            ],
        });

        self.atlas_bgs =
            Some(AtlasDependentBindGroups { atlas_key: key.to_string(), bg_coc_prep, bg_psf_bokeh, bg_optical_post });
        Ok(())
    }

    fn ensure_film_bind_group(&mut self) {
        let (Some(targets), Some(film)) = (self.targets.as_ref(), self.film_state.as_ref()) else {
            return;
        };
        if self.film_bg.as_ref().is_some_and(|(k, _)| *k == film.cache_key) {
            return;
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_film_emulsion"),
            layout: &self.bgl_film_emulsion,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_film_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.linear_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.film_half_view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: film.buf_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: film.buf_halation.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&targets.film_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&targets.display_rgba8_view),
                },
            ],
        });
        self.film_bg = Some((film.cache_key, bg));
    }

    fn encode_and_submit_pipeline(
        &mut self,
        params: &RenderParams,
        record_timestamps: bool,
    ) -> Result<(u32, u32), RenderError> {
        self.ensure_atlas_bind_groups()?;
        let run_film = params.film_enabled
            && !params.linear_passthrough
            && self.film_state.is_some()
            && matches!(params.view_mode, ViewMode::Rendered | ViewMode::SplitCompare { .. });
        if run_film {
            self.ensure_film_bind_group();
        }
        self.last_frame_used_film = run_film;

        let targets = self.targets.as_ref().expect("targets guaranteed by ensure_atlas_bind_groups");
        let atlas_bgs = self.atlas_bgs.as_ref().expect("atlas_bgs guaranteed");
        let w = targets.width;
        let h = targets.height;
        let tile_w = targets.tile_w;
        let tile_h = targets.tile_h;
        let glare_w = targets.glare_w;
        let glare_h = targets.glare_h;

        let atlas_hdr = self.psf_atlas.header();
        let diag_px = (w as f32).hypot(h as f32);
        let px_per_mm = diag_px / (2.0 * atlas_hdr.sensor_half_diag_mm.max(1.0));

        let emulated_f = if params.emulated_focal_mm.is_finite() && params.emulated_focal_mm > 1.0 {
            params.emulated_focal_mm
        } else {
            atlas_hdr.efl_mm
        };
        let source_f = if params.source_focal_35mm.is_finite() && params.source_focal_35mm > 0.0 {
            params.source_focal_35mm.max(8.0)
        } else {
            28.0
        };
        let depth_scale = match params.distance_mapping {
            DistanceMapping::EquivMag => emulated_f / source_f,
            DistanceMapping::RealDist => 1.0,
        };

        let focus_m =
            if params.focus_distance_m.is_finite() { params.focus_distance_m.clamp(0.05, 500.0) } else { 100.0 };
        let (focus_count, focus_planes) = pack_focus_planes(focus_m, &params.extra_focus_distances_m);
        let field_curvature =
            if params.field_curvature.is_finite() { params.field_curvature.clamp(-2.0, 2.0) } else { 0.0 };

        let f_stop = if params.f_stop.is_finite() && params.f_stop >= 0.05 { params.f_stop } else { atlas_hdr.f_stop };
        let f_stop_ratio = (atlas_hdr.f_stop / f_stop).clamp(0.05, 25.0);

        let quality = params.character.bokeh_quality;
        // Scale bokeh max pixel radius proportionally with image resolution above 1700 px diagonal
        // so full-resolution 12–48 MP exports match the interactive preview's bokeh proportions.
        // Allow larger bokeh radii up to 300 px for physically impossible f-stops (< f/0.7).
        let res_scale = (diag_px / 1700.0).clamp(1.0, 4.0);
        let impossible_boost = if f_stop < 0.7 { (0.7 / f_stop).clamp(1.0, 2.5) } else { 1.0 };
        // Keep max bokeh radius proportional to image diagonal so undersampled ring aliasing
        // never turns impossible-aperture bokeh into sparse dots on smaller previews.
        let diag_cap_px = (diag_px * if f_stop < 0.7 { 0.14 } else { 0.12 }).clamp(48.0, 300.0);
        let max_radius_px = (quality.max_radius_px() * res_scale * impossible_boost).min(diag_cap_px);
        let target_ring_step_px = quality.target_ring_step_px() * res_scale;
        let max_rings = if f_stop < 0.7 {
            let base = quality.max_rings() as f32;
            let cap = match quality {
                BokehQuality::Interactive => 16.0_f32,
                BokehQuality::Export => 20.0_f32,
            };
            let t = ((impossible_boost - 1.0) / 1.5).clamp(0.0, 1.0);
            (base + (cap - base) * t.sqrt()).round().clamp(base, cap) as u32
        } else {
            quality.max_rings()
        };
        let dilate_radius_tiles = ((max_radius_px / 8.0).ceil() as u32 + 1).clamp(1, 40);

        let skip_optics = params.bypass_lens || matches!(params.view_mode, ViewMode::Bypass | ViewMode::DepthHeatmap);

        let use_realistic_materials = params.realistic_materials && !skip_optics && !params.bypass_lens;
        let effective_material_blur_mm =
            if use_realistic_materials { self.psf_atlas.material_blur_mm().max(0.0) } else { 0.0 };
        let effective_material_haze =
            if use_realistic_materials { self.psf_atlas.material_haze().clamp(0.0, 0.95) } else { 0.0 };
        let effective_material_tint =
            if use_realistic_materials { self.psf_atlas.material_tint_rgb() } else { [1.0, 1.0, 1.0] };
        let effective_material_scatter =
            if use_realistic_materials { self.psf_atlas.material_scatter_tint_rgb() } else { [1.0, 1.0, 1.0] };

        let native_coc_mm_per_diopter = if params.subtract_native_blur
            && !skip_optics
            && params.source_f_number.is_finite()
            && params.source_f_number > 0.0
            && params.source_crop_factor.is_finite()
            && params.source_crop_factor > 0.0
        {
            let n_equiv = (params.source_f_number * params.source_crop_factor).max(0.5);
            ((source_f * source_f) / (2000.0 * n_equiv)).clamp(0.0, 20.0)
        } else {
            0.0
        };

        let coc_u = CocPrepUniformsGpu {
            width: w,
            height: h,
            tile_w,
            tile_h,
            focus_distance_m: focus_m,
            depth_scale,
            px_per_mm,
            f_stop_ratio,
            max_bokeh_radius_px: max_radius_px,
            dilate_radius_tiles,
            bypass_lens: u32::from(skip_optics),
            _pad0: 0,
            focus_count,
            field_curvature,
            material_blur_mm: effective_material_blur_mm,
            native_coc_mm_per_diopter,
            focus_planes,
        };
        let bokeh_u = BokehUniformsGpu {
            width: w,
            height: h,
            tile_w,
            tile_h,
            max_radius_px,
            target_ring_step_px,
            max_rings,
            bypass_lens: u32::from(skip_optics),
        };
        let (glare_threshold, glare_knee, glare_sigma, glare_radius) = if effective_material_haze > 0.01 {
            let haze_t = (effective_material_haze * 1.4).min(1.0);
            let thresh = 0.85 * (1.0 - haze_t);
            let knee = 0.22_f32.min(thresh * 0.8);
            let sigma = 5.0 + 3.0 * haze_t;
            let radius = if haze_t > 0.2 { 16u32 } else { 12u32 };
            (thresh, knee, sigma, radius)
        } else {
            (1.08, 0.22, 5.0, 12u32)
        };
        let glare_u = GlareUniformsGpu {
            src_width: w,
            src_height: h,
            glare_width: glare_w,
            glare_height: glare_h,
            threshold: glare_threshold,
            knee: glare_knee,
            sigma: glare_sigma,
            radius: glare_radius,
        };

        let (view_mode_id, split_x) = match params.view_mode {
            ViewMode::Rendered => (0u32, 0.5),
            ViewMode::Bypass => (1u32, 0.5),
            ViewMode::DepthHeatmap => (2u32, 0.5),
            ViewMode::SplitCompare { split_x } => {
                (3u32, if split_x.is_finite() { split_x.clamp(0.0, 1.0) } else { 0.5 })
            }
        };
        let tonemap_id = match params.character.tonemap_curve {
            ToneMapCurve::None => 0u32,
            ToneMapCurve::AgX => 1u32,
            ToneMapCurve::FilmicAces => 2u32,
            ToneMapCurve::Reinhard => 3u32,
            ToneMapCurve::Natural => 4u32,
        };
        let src_cs_id = color_space_to_u32(self.photo_color_space);
        let dst_cs_id = color_space_to_u32(params.output_color_space);
        self.last_output_color_space = params.output_color_space;

        let vig_str = params.character.vignetting_strength.clamp(0.0, 1.5);
        let dist_str = params.character.distortion_strength.clamp(0.0, 1.5);
        let glare_gain = if skip_optics {
            0.0
        } else {
            (params.lens_character.veiling_glare.max(0.0)
                * params.character.veiling_glare_strength.clamp(0.0, 2.0)
                * 1.1)
                .clamp(0.0, 2.0)
        };
        let rolloff = params.character.highlight_rolloff.clamp(0.0, 1.0);
        // When physical film emulsion is active, Pass 5 applies format-scaled silver-halide /
        // dye-cloud grain so Pass 4 suppresses generic digital sensor grain.
        let grain_str = if run_film { 0.0 } else { params.character.grain_strength.clamp(0.0, 1.0) };
        let grain_sz = params.character.grain_size.clamp(0.5, 3.0);
        let mc_str = params.character.micro_contrast_strength.clamp(0.0, 1.5);
        let mc_power = (1.0 + (params.lens_character.micro_contrast - 1.0) * mc_str).clamp(0.65, 1.45);
        let exp_ev =
            if params.character.exposure_ev.is_finite() { params.character.exposure_ev.clamp(-6.0, 6.0) } else { 0.0 };
        let exp_gain = 2.0_f32.powf(exp_ev);

        // Compute conservative overscan factor across the ray-traced distortion curve so
        // barrel/pincushion warps never expose black corner gaps.
        let mut distortion_overscan = 1.0_f32;
        if !params.bypass_lens && dist_str > 1e-4 {
            for &d_raw in &self.distortion_curve_cpu {
                let d = (d_raw * dist_str).clamp(-0.25, 0.25);
                if d < 0.0 {
                    distortion_overscan = distortion_overscan.max(1.0 / (1.0 + d));
                }
            }
        }

        let perspective_warp =
            if params.perspective_warp.is_finite() { params.perspective_warp.clamp(-1.0, 1.0) } else { 0.0 };
        let lateral_ca = if params.lateral_ca.is_finite() { params.lateral_ca.clamp(-2.0, 2.0) } else { 0.0 };
        let field_warp_kind = if params.field_warp_kind <= 8 { params.field_warp_kind } else { 0 };
        let field_warp_strength =
            if params.field_warp_strength.is_finite() { params.field_warp_strength.clamp(-10.0, 10.0) } else { 0.0 };
        let field_warp_cx =
            if params.field_warp_center[0].is_finite() { params.field_warp_center[0].clamp(0.0, 1.0) } else { 0.5 };
        let field_warp_cy =
            if params.field_warp_center[1].is_finite() { params.field_warp_center[1].clamp(0.0, 1.0) } else { 0.5 };
        let field_warp_soft =
            if params.field_warp_softening.is_finite() { params.field_warp_softening.clamp(0.025, 0.8) } else { 0.12 };
        let field_warp_param = if params.field_warp_param.is_finite() { params.field_warp_param } else { 0.0 };
        let raw_spin = if params.field_warp_spin.is_finite() { params.field_warp_spin.clamp(-1.0, 1.0) } else { 0.0 };
        let raw_charge =
            if params.field_warp_charge.is_finite() { params.field_warp_charge.abs().clamp(0.0, 1.0) } else { 0.0 };
        let sc_norm = raw_spin.hypot(raw_charge);
        let (field_warp_spin, field_warp_charge) =
            if sc_norm > 1.0 { (raw_spin / sc_norm, raw_charge / sc_norm) } else { (raw_spin, raw_charge) };

        let sanitize_k4 = |arr: [f32; 4]| -> [f32; 4] {
            [
                if arr[0].is_finite() { arr[0] } else { 0.0 },
                if arr[1].is_finite() { arr[1] } else { 0.0 },
                if arr[2].is_finite() { arr[2] } else { 0.0 },
                if arr[3].is_finite() { arr[3] } else { 0.0 },
            ]
        };

        let post_u = OpticalPostUniformsGpu {
            width: w,
            height: h,
            view_mode: view_mode_id,
            tonemap_curve: tonemap_id,
            bypass_lens: u32::from(params.bypass_lens),
            src_color_space: src_cs_id,
            dst_color_space: dst_cs_id,
            seed: params.seed,
            vignetting_strength: vig_str,
            distortion_strength: dist_str,
            veiling_glare_gain: glare_gain,
            highlight_rolloff: rolloff,
            grain_strength: grain_str,
            grain_size: grain_sz,
            micro_contrast_power: mc_power,
            exposure_gain: exp_gain,
            color_cast_r: sanitize_cast(params.lens_character.color_cast_rgb[0]),
            color_cast_g: sanitize_cast(params.lens_character.color_cast_rgb[1]),
            color_cast_b: sanitize_cast(params.lens_character.color_cast_rgb[2]),
            split_x,
            focus_distance_m: focus_m,
            disp_p02: self.disp_p02,
            disp_p98: self.disp_p98,
            distortion_overscan,
            perspective_warp,
            lateral_ca,
            field_warp_kind,
            field_warp_strength,
            field_warp_cx,
            field_warp_cy,
            field_warp_soft,
            field_warp_param,
            focus_count,
            field_warp_spin,
            field_warp_charge,
            material_haze: effective_material_haze,
            material_tint_r: effective_material_tint[0],
            material_tint_g: effective_material_tint[1],
            material_tint_b: effective_material_tint[2],
            linear_passthrough: u32::from(params.linear_passthrough),
            material_scatter_r: effective_material_scatter[0],
            material_scatter_g: effective_material_scatter[1],
            material_scatter_b: effective_material_scatter[2],
            compensate_taking_lens: u32::from(params.compensate_taking_lens),
            focus_planes,
            native_vignette_k: sanitize_k4(params.native_vignette_k),
            native_distortion_k: sanitize_k4(params.native_distortion_k),
        };

        self.queue.write_buffer(&self.buf_coc_uniforms, 0, bytemuck::bytes_of(&coc_u));
        self.queue.write_buffer(&self.buf_bokeh_uniforms, 0, bytemuck::bytes_of(&bokeh_u));
        self.queue.write_buffer(&self.buf_glare_uniforms, 0, bytemuck::bytes_of(&glare_u));
        self.queue.write_buffer(&self.buf_post_uniforms, 0, bytemuck::bytes_of(&post_u));

        if run_film && let Some(film) = self.film_state.as_ref() {
            let film_u = FilmPassUniformsGpu {
                width: w,
                height: h,
                half_w: targets.film_half_w,
                half_h: targets.film_half_h,
                view_mode: view_mode_id,
                dst_color_space: dst_cs_id,
                seed: params.seed,
                lut_size: film.lut_size,
                split_x,
                halation_bins: film.halation_bins,
                _pad0: 0,
                _pad1: 0,
                lut_shaper: film.header.lut_shaper,
                halation_energy_and_radius_mm: film.header.halation_energy_and_radius_mm,
                irradiation_sigma_and_sensor_mm: film.header.irradiation_sigma_and_sensor_mm,
                grain_crystal_and_sensor: film.grain.crystal_size_norm_and_sensor_mm,
                grain_amp_and_chroma: film.grain.amplitude_rgb_and_chroma,
                grain_env_and_clump: film.grain.envelope_and_clumping,
                grain_morph_mono_rms_scale: film.grain.morphology_mono_rms_scale,
            };
            self.queue.write_buffer(&self.buf_film_uniforms, 0, bytemuck::bytes_of(&film_u));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("optical_render_encoder") });

        let ts_ref = if record_timestamps { self.timestamps.as_ref() } else { None };
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);
        let tile_wg_x = tile_w.div_ceil(8);
        let tile_wg_y = tile_h.div_ceil(8);
        let glare_wg_x = glare_w.div_ceil(8);
        let glare_wg_y = glare_h.div_ceil(8);

        // Pass 1: CoC preparation & foreground tile reduction / separable dilation.
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_coc_prep"),
                timestamp_writes: ts_ref.map(|ts| wgpu::ComputePassTimestampWrites {
                    query_set: &ts.query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                }),
            });
            cpass.set_pipeline(&self.pipe_coc_prep);
            cpass.set_bind_group(0, &atlas_bgs.bg_coc_prep, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);

            if !skip_optics {
                cpass.set_pipeline(&self.pipe_fg_reduce);
                cpass.set_bind_group(0, &targets.bg_fg_reduce, &[]);
                cpass.dispatch_workgroups(tile_wg_x, tile_wg_y, 1);

                cpass.set_pipeline(&self.pipe_fg_dilate_h);
                cpass.set_bind_group(0, &targets.bg_fg_dilate_h, &[]);
                cpass.dispatch_workgroups(tile_wg_x, tile_wg_y, 1);

                cpass.set_pipeline(&self.pipe_fg_dilate_v);
                cpass.set_bind_group(0, &targets.bg_fg_dilate_v, &[]);
                cpass.dispatch_workgroups(tile_wg_x, tile_wg_y, 1);
            }
        }

        // Pass 2: Polychromatic spatially-varying ray-traced PSF bokeh gather.
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_psf_bokeh"),
                timestamp_writes: ts_ref.map(|ts| wgpu::ComputePassTimestampWrites {
                    query_set: &ts.query_set,
                    beginning_of_pass_write_index: Some(1),
                    end_of_pass_write_index: Some(2),
                }),
            });
            cpass.set_pipeline(&self.pipe_psf_bokeh);
            cpass.set_bind_group(0, &atlas_bgs.bg_psf_bokeh, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 3: Quarter-resolution vintage veiling glare / halation bloom & volumetric Mie haze field.
        if !skip_optics && (glare_gain > 1e-5 || effective_material_haze > 0.01) {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_glare_blur"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipe_glare_extract);
            cpass.set_bind_group(0, &targets.bg_glare_extract, &[]);
            cpass.dispatch_workgroups(glare_wg_x, glare_wg_y, 1);

            cpass.set_pipeline(&self.pipe_glare_blur_h);
            cpass.set_bind_group(0, &targets.bg_glare_blur_h, &[]);
            cpass.dispatch_workgroups(glare_wg_x, glare_wg_y, 1);

            cpass.set_pipeline(&self.pipe_glare_blur_v);
            cpass.set_bind_group(0, &targets.bg_glare_blur_v, &[]);
            cpass.dispatch_workgroups(glare_wg_x, glare_wg_y, 1);
        }

        // Pass 4: Radial distortion, glare composite, vignetting, micro-contrast, color cast,
        // exposure, filmic tonemap, organic grain, OETF, and view modes.
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_optical_post"),
                timestamp_writes: if run_film {
                    None
                } else {
                    ts_ref.map(|ts| wgpu::ComputePassTimestampWrites {
                        query_set: &ts.query_set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(3),
                    })
                },
            });
            cpass.set_pipeline(&self.pipe_optical_post);
            cpass.set_bind_group(0, &atlas_bgs.bg_optical_post, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 5: Physically-simulated, ray-traced film emulsion (Mie irradiation, Fresnel+TIR
        // halation, 33^3 log-shaper photochemical 3D LUT, and format-scaled dye-cloud grain).
        if run_film && let Some((_, film_bg)) = self.film_bg.as_ref() {
            let half_wg_x = targets.film_half_w.div_ceil(8);
            let half_wg_y = targets.film_half_h.div_ceil(8);
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pass_film_downsample"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipe_film_downsample);
                cpass.set_bind_group(0, &targets.bg_film_downsample, &[]);
                cpass.dispatch_workgroups(half_wg_x, half_wg_y, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pass_film_emulsion"),
                    timestamp_writes: ts_ref.map(|ts| wgpu::ComputePassTimestampWrites {
                        query_set: &ts.query_set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(3),
                    }),
                });
                cpass.set_pipeline(&self.pipe_film_emulsion);
                cpass.set_bind_group(0, film_bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        if let Some(ts) = ts_ref {
            encoder.resolve_query_set(&ts.query_set, 0..4, &ts.resolve_buf, 0);
            encoder.copy_buffer_to_buffer(&ts.resolve_buf, 0, &ts.readback_buf, 0, 32);
        }

        self.queue.submit([encoder.finish()]);
        Ok((w, h))
    }
}

fn create_wgpu_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn request_adapter(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, RenderError> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface,
        ..Default::default()
    }))
    .map_err(|_| RenderError::NoAdapter)
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_uniform_buffer<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_present_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms_buf: &wgpu::Buffer,
    display_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    banner_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_present"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniforms_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(display_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(banner_view) },
        ],
    })
}

fn create_tex2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn uniform_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex2d_bgl_entry(binding: u32, visibility: wgpu::ShaderStages, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex2d_bgl_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampler_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[inline]
fn align_to_256(bytes: u32) -> u32 {
    bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

#[inline]
fn sanitize_hdr(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 65000.0) } else { 0.0 }
}

#[inline]
fn sanitize_cast(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.5, 1.5) } else { 1.0 }
}

#[inline]
fn color_space_to_u32(cs: ColorSpace) -> u32 {
    match cs {
        ColorSpace::LinearSrgb => 0,
        ColorSpace::LinearDisplayP3 => 1,
    }
}

/// Packs the primary focus distance (`index 0`) and up to 15 additional focus distances into
/// 4 `vec4<f32>` uniform slots, returning `(focus_count, focus_planes)`.
fn pack_focus_planes(focus_m: f32, extra: &[f32]) -> (u32, [[f32; 4]; 4]) {
    let mut planes = [[focus_m; 4]; 4];
    let mut count = 1usize;
    for &d in extra {
        if count >= 16 {
            break;
        }
        if d.is_finite() && d > 0.0 {
            planes[count / 4][count % 4] = d.clamp(0.05, 500.0);
            count += 1;
        }
    }
    (count as u32, planes)
}

fn compute_disparity_percentiles(meters: &[f32]) -> (f32, f32) {
    if meters.is_empty() {
        return (0.0, 1.0);
    }
    let step = (meters.len() / 131_072).max(1);
    let mut disp: Vec<f32> = meters
        .iter()
        .step_by(step)
        .map(|&m| 1.0 / (if m.is_finite() { m.clamp(0.05, 500.0) } else { 500.0 }))
        .collect();
    let n = disp.len();
    let lo_idx = (((n - 1) as f32) * 0.02).round() as usize;
    let hi_idx = (((n - 1) as f32) * 0.98).round() as usize;
    let p98 = *disp.select_nth_unstable_by(hi_idx, f32::total_cmp).1;
    let p02 = *disp[..=hi_idx].select_nth_unstable_by(lo_idx, f32::total_cmp).1;
    if (p98 - p02).abs() <= 1e-5 { (p02, p02 + 1.0) } else { (p02, p98) }
}

#[cfg(test)]
mod present_tests {
    use super::*;
    use eriscamera_depth::FocalSource;

    fn render_present_offscreen(
        renderer: &OpticalRenderer,
        surface_w: u32,
        surface_h: u32,
        transform: ViewportTransform,
        convert_p3_to_srgb: bool,
    ) -> Vec<u8> {
        let targets = renderer.targets.as_ref().expect("photo uploaded");
        let format = wgpu::TextureFormat::Rgba8Unorm;

        let pipeline = renderer.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("test_present_pipeline"),
            layout: Some(&renderer.present_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &renderer.present_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &renderer.present_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let out_tex = create_tex2d(
            &renderer.device,
            "test_present_out",
            surface_w,
            surface_h,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let present_u = PresentUniformsGpu {
            surface_width: surface_w as f32,
            surface_height: surface_h as f32,
            image_width: targets.width as f32,
            image_height: targets.height as f32,
            zoom: transform.zoom,
            pan_x: transform.pan_x,
            pan_y: transform.pan_y,
            surface_is_srgb: 0,
            convert_p3_to_srgb: u32::from(convert_p3_to_srgb),
            banner_height: renderer.banner_active_height as f32,
            _pad1: 0,
            _pad2: 0,
        };
        renderer.queue.write_buffer(&renderer.buf_present_uniforms, 0, bytemuck::bytes_of(&present_u));

        let row_bytes = align_to_256(surface_w * 4);
        let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_present_staging"),
            size: u64::from(row_bytes) * u64::from(surface_h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test_present_encoder") });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test_present_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pipeline);
            rpass.set_bind_group(0, &targets.bg_present, &[]);
            rpass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(surface_h),
                },
            },
            wgpu::Extent3d { width: surface_w, height: surface_h, depth_or_array_layers: 1 },
        );
        renderer.queue.submit([encoder.finish()]);

        let (tx, rx) = mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        renderer.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        rx.recv().expect("recv").expect("map");

        let mut rgba = Vec::with_capacity((surface_w as usize) * (surface_h as usize) * 4);
        {
            let view = staging.slice(..).get_mapped_range().expect("mapped range");
            let stride = row_bytes as usize;
            let tight = (surface_w as usize) * 4;
            for y in 0..(surface_h as usize) {
                rgba.extend_from_slice(&view[(y * stride)..(y * stride + tight)]);
            }
        }
        staging.unmap();
        rgba
    }

    fn px_at(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let off = ((y * w + x) as usize) * 4;
        [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
    }

    fn assert_rgb_near(actual: [u8; 4], expected: [u8; 3], tol: u8, label: &str) {
        assert_eq!(actual[3], 255, "{label}: alpha must be 255");
        for c in 0..3 {
            assert!(
                actual[c].abs_diff(expected[c]) <= tol,
                "{label}: channel {c} mismatch: actual={actual:?}, expected={expected:?} (tol={tol})"
            );
        }
    }

    #[test]
    fn top_banner_validation_compositing_p3_isolation_and_supersampling() {
        let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
        assert_eq!(renderer.top_banner_height(), 0);

        // 1. Input validation errors must leave banner height untouched.
        assert!(matches!(renderer.set_top_banner(Some((0, 16, &[]))), Err(RenderError::InvalidInput(_))));
        assert!(matches!(renderer.set_top_banner(Some((16, 0, &[]))), Err(RenderError::InvalidInput(_))));
        assert!(matches!(renderer.set_top_banner(Some((4, 4, &[0u8; 12]))), Err(RenderError::InvalidInput(_))));
        assert_eq!(renderer.top_banner_height(), 0);

        // 2. Setting a banner BEFORE uploading a photo must persist when photo targets are allocated.
        let banner_256x64 = [200u8, 40, 20, 255].repeat(256 * 64);
        renderer.set_top_banner(Some((256, 64, &banner_256x64))).expect("set initial banner");
        assert_eq!(renderer.top_banner_height(), 64);

        let (pw, ph) = (256u32, 192u32);
        let photo = LinearRgbImage::from_pixels(
            pw,
            ph,
            vec![[0.60, 0.10, 0.05]; (pw * ph) as usize],
            ColorSpace::LinearDisplayP3,
        );
        let depth = DepthMap::from_meters(pw, ph, vec![2.0; (pw * ph) as usize], 500.0, FocalSource::Exif, "Flat", 0.0);
        renderer.upload_photo(1, &photo, &depth).expect("upload photo");

        let params = RenderParams {
            view_mode: ViewMode::Bypass,
            output_color_space: ColorSpace::LinearDisplayP3,
            character: crate::params::OpticalCharacterParams {
                tonemap_curve: ToneMapCurve::None,
                ..Default::default()
            },
            ..Default::default()
        };
        renderer.render_to_texture(&params).expect("render photo");

        // 3. Total canvas = 256 x (192 + 64) = 256 x 256 (1:1). On a 512x256 surface, x in [128..384)
        // is the gallery print, y in [0..64) is the banner, y in [64..256) is the photo.
        let frame_p3_conv = render_present_offscreen(&renderer, 512, 256, ViewportTransform::default(), true);
        let frame_no_conv = render_present_offscreen(&renderer, 512, 256, ViewportTransform::default(), false);

        assert_rgb_near(px_at(&frame_p3_conv, 512, 32, 128), [11, 12, 14], 1, "left obsidian letterbox");
        assert_rgb_near(px_at(&frame_p3_conv, 512, 480, 128), [11, 12, 14], 1, "right obsidian letterbox");
        // Banner must NOT undergo Display P3 -> sRGB conversion (stays exact [200, 40, 20]).
        assert_rgb_near(px_at(&frame_p3_conv, 512, 256, 32), [200, 40, 20], 1, "banner center (convert_p3=true)");
        assert_rgb_near(px_at(&frame_p3_conv, 512, 256, 60), [200, 40, 20], 1, "banner above seam");
        assert_eq!(px_at(&frame_p3_conv, 512, 256, 32), px_at(&frame_no_conv, 512, 256, 32));

        // Photo region MUST undergo Display P3 -> sRGB conversion when `convert_p3_to_srgb == true`.
        let photo_conv = px_at(&frame_p3_conv, 512, 256, 160);
        let photo_raw = px_at(&frame_no_conv, 512, 256, 160);
        assert!(
            photo_conv[0] > photo_raw[0] + 10,
            "photo red channel should expand under P3->sRGB conversion: conv={photo_conv:?}, raw={photo_raw:?}"
        );
        assert_rgb_near(
            px_at(&frame_p3_conv, 512, 256, 68),
            [photo_conv[0], photo_conv[1], photo_conv[2]],
            1,
            "photo below seam",
        );

        // 4. Reallocating to new banner dimensions (256x128) must rebuild `bg_present`.
        let banner_256x128 = [16u8, 18, 22, 255].repeat(256 * 128);
        renderer.set_top_banner(Some((256, 128, &banner_256x128))).expect("resize banner");
        assert_eq!(renderer.top_banner_height(), 128);
        let frame_tall = render_present_offscreen(&renderer, 256, 320, ViewportTransform::default(), false);
        assert_rgb_near(px_at(&frame_tall, 256, 128, 64), [16, 18, 22], 1, "resized banner");
        assert_rgb_near(
            px_at(&frame_tall, 256, 128, 224),
            [photo_raw[0], photo_raw[1], photo_raw[2]],
            1,
            "photo below resized banner",
        );

        // 5. Verify 2x2 (`texels_per_px = 2.0`) and 3x3 (`texels_per_px = 4.0`) banner supersampling.
        let mut checker = Vec::with_capacity(256 * 128 * 4);
        for y in 0..128u32 {
            for x in 0..256u32 {
                let v = if (x + y).is_multiple_of(2) { 240u8 } else { 20u8 };
                checker.extend_from_slice(&[v, v, v, 255]);
            }
        }
        renderer.set_top_banner(Some((256, 128, &checker))).expect("upload checkerboard banner");
        let frame_2x = render_present_offscreen(&renderer, 128, 160, ViewportTransform::default(), false);
        assert_rgb_near(px_at(&frame_2x, 128, 64, 32), [130, 130, 130], 10, "2x2 supersampled banner");
        let frame_4x = render_present_offscreen(&renderer, 64, 80, ViewportTransform::default(), false);
        assert_rgb_near(px_at(&frame_4x, 64, 32, 16), [130, 130, 130], 10, "3x3 supersampled banner");

        // 6. Clearing the banner (`None`) disables it cleanly without reallocating; top row is photo again.
        renderer.set_top_banner(None).expect("clear banner");
        assert_eq!(renderer.top_banner_height(), 0);
        let frame_cleared = render_present_offscreen(&renderer, 256, 192, ViewportTransform::default(), false);
        assert_rgb_near(
            px_at(&frame_cleared, 256, 128, 16),
            [photo_raw[0], photo_raw[1], photo_raw[2]],
            1,
            "photo after clearing banner",
        );

        // 7. Re-enabling with identical dims (256x128) updates via `write_texture` fast path.
        let banner_re = [30u8, 60, 90, 255].repeat(256 * 128);
        renderer.set_top_banner(Some((256, 128, &banner_re))).expect("re-enable banner");
        assert_eq!(renderer.top_banner_height(), 128);
        let frame_re = render_present_offscreen(&renderer, 256, 320, ViewportTransform::default(), false);
        assert_rgb_near(px_at(&frame_re, 256, 128, 32), [30, 60, 90], 1, "re-enabled banner");
    }
}
