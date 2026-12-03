//! GPU upload and caching of ray-traced polychromatic [`LensPsfAtlas`] data.

use bytemuck::{Pod, Zeroable};
use eriscamera_optics::{LensPsfAtlas, SpectralTarget, luminance};
use half::f16;

use crate::error::RenderError;

/// Per-slice optical metadata uploaded to a read-only GPU storage buffer.
///
/// Indexed in row-major order as `field_idx * num_defocus + defocus_idx`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PsfSliceGpu {
    /// Physical half-width (mm on full-frame sensor) of the PSF kernel box.
    pub half_extent_mm: f32,
    /// Relative illumination / mechanical transmittance in `0.0..=1.0`.
    pub transmittance: f32,
    /// Signed optical defocus in diopters (`< 0` front, `0` focus, `> 0` back).
    pub defocus_diopters: f32,
    /// Radial centroid shift (mm) relative to paraxial chief ray.
    pub centroid_offset_mm: f32,
}

/// Per-field radial curve sample uploaded to a read-only GPU storage buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PsfFieldCurveGpu {
    /// Normalized radial field height `h` in `0.0..=1.0`.
    pub field_h: f32,
    /// In-focus relative illumination / vignetting transmittance (`0.0..=1.0`).
    pub vignetting: f32,
    /// Radial distortion ratio `(r_actual - r_paraxial) / r_paraxial`.
    pub distortion: f32,
    /// Padding for 16-byte alignment.
    pub _pad: f32,
}

/// Uniform metadata describing the currently uploaded [`LensPsfAtlas`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PsfAtlasHeaderGpu {
    pub num_fields: u32,
    pub num_defocus: u32,
    pub kernel_size: u32,
    /// `0` = LinearDisplayP3, `1` = LinearSrgb.
    pub spectral_target: u32,
    pub efl_mm: f32,
    pub sensor_half_diag_mm: f32,
    pub max_defocus_diopters: f32,
    pub f_stop: f32,
    pub focus_distance_m: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

const _: () = assert!(std::mem::size_of::<PsfSliceGpu>() == 16);
const _: () = assert!(std::mem::size_of::<PsfFieldCurveGpu>() == 16);
const _: () = assert!(std::mem::size_of::<PsfAtlasHeaderGpu>() == 48);

/// Resident GPU representation of a [`LensPsfAtlas`], keyed by [`LensPsfAtlas::cache_key`].
pub struct GpuPsfAtlas {
    cache_key: String,
    header: PsfAtlasHeaderGpu,
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    header_buffer: wgpu::Buffer,
    slices_buffer: wgpu::Buffer,
    curves_buffer: wgpu::Buffer,
    spectral_target: SpectralTarget,
    material_tint_rgb: [f32; 3],
    material_haze: f32,
    material_scatter_tint_rgb: [f32; 3],
    material_blur_mm: f32,
}

impl GpuPsfAtlas {
    /// Uploads a [`LensPsfAtlas`] into a `Rgba16Float` 2D texture array and metadata storage buffers.
    ///
    /// Each PSF kernel texel is scaled by `kernel_size^2` so the continuous integral over
    /// normalized UV space `[0, 1]^2` equals `1.0` regardless of kernel resolution, placing
    /// defocused bokeh densities right in the high-precision sweet spot of IEEE-754 `f16`.
    /// Alpha stores the exact CIE luminance weight matching `atlas.spectral_target`.
    pub fn from_atlas(device: &wgpu::Device, queue: &wgpu::Queue, atlas: &LensPsfAtlas) -> Result<Self, RenderError> {
        let k = atlas.kernel_size;
        let num_fields = atlas.num_fields;
        let num_defocus = atlas.num_defocus;
        let expected_layers = num_fields.saturating_mul(num_defocus);

        if k == 0 || num_fields < 2 || num_defocus < 3 || expected_layers == 0 {
            return Err(RenderError::InvalidInput(format!(
                "invalid PSF atlas geometry: kernel={k}, fields={num_fields}, defocus={num_defocus}"
            )));
        }
        if atlas.slices.len() != expected_layers {
            return Err(RenderError::InvalidInput(format!(
                "PSF atlas slice count {} does not match num_fields({num_fields}) * num_defocus({num_defocus})",
                atlas.slices.len()
            )));
        }
        if atlas.field_heights.len() != num_fields
            || atlas.vignetting_curve.len() != num_fields
            || atlas.distortion_curve.len() != num_fields
        {
            return Err(RenderError::InvalidInput("PSF atlas radial curve length mismatch".into()));
        }

        let texels_per_slice = (k as usize) * (k as usize);
        let density_scale = texels_per_slice as f32;
        let mut tex_f16: Vec<u16> = Vec::with_capacity(expected_layers * texels_per_slice * 4);
        let mut slices_gpu: Vec<PsfSliceGpu> = Vec::with_capacity(expected_layers);

        for (layer_idx, slice) in atlas.slices.iter().enumerate() {
            if slice.rgb.len() != texels_per_slice {
                return Err(RenderError::InvalidInput(format!(
                    "PSF slice {layer_idx} length {} != {}x{}",
                    slice.rgb.len(),
                    k,
                    k
                )));
            }

            slices_gpu.push(PsfSliceGpu {
                half_extent_mm: slice.half_extent_mm.max(1e-4),
                transmittance: slice.transmittance.clamp(0.0, 1.0),
                defocus_diopters: slice.defocus_diopters,
                centroid_offset_mm: slice.centroid_offset_mm,
            });

            // Upload row-major directly: row 0 = -y (radially inward, v = 0.0),
            // row k-1 = +y (radially outward, v = 1.0), col = sagittal/tangential x.
            for &rgb in &slice.rgb {
                let r = sanitize_psf(rgb[0] * density_scale);
                let g = sanitize_psf(rgb[1] * density_scale);
                let b = sanitize_psf(rgb[2] * density_scale);
                let lum = sanitize_psf(luminance(rgb, atlas.spectral_target) * density_scale);
                tex_f16.push(f16::from_f32(r).to_bits());
                tex_f16.push(f16::from_f32(g).to_bits());
                tex_f16.push(f16::from_f32(b).to_bits());
                tex_f16.push(f16::from_f32(lum).to_bits());
            }
        }

        let curves_gpu: Vec<PsfFieldCurveGpu> = (0..num_fields)
            .map(|fi| PsfFieldCurveGpu {
                field_h: atlas.field_heights[fi],
                vignetting: atlas.vignetting_curve[fi].clamp(0.0, 1.0),
                distortion: atlas.distortion_curve[fi],
                _pad: 0.0,
            })
            .collect();

        let header = PsfAtlasHeaderGpu {
            num_fields: num_fields as u32,
            num_defocus: num_defocus as u32,
            kernel_size: k,
            spectral_target: match atlas.spectral_target {
                SpectralTarget::LinearDisplayP3 => 0,
                SpectralTarget::LinearSrgb => 1,
            },
            efl_mm: atlas.efl_mm.max(1.0),
            sensor_half_diag_mm: atlas.sensor_half_diag_mm.max(1.0),
            max_defocus_diopters: atlas.max_defocus_diopters.max(1e-4),
            f_stop: atlas.f_stop.max(0.05),
            focus_distance_m: if atlas.focus_distance_m.is_finite() && atlas.focus_distance_m > 0.05 {
                atlas.focus_distance_m
            } else {
                1000.0
            },
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let material_tint_rgb = if atlas.realistic_materials {
            [
                sanitize_mat_rgb(atlas.material_tint_rgb[0]),
                sanitize_mat_rgb(atlas.material_tint_rgb[1]),
                sanitize_mat_rgb(atlas.material_tint_rgb[2]),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let material_haze = if atlas.realistic_materials && atlas.material_haze.is_finite() {
            atlas.material_haze.clamp(0.0, 0.95)
        } else {
            0.0
        };
        let material_scatter_tint_rgb = if atlas.realistic_materials {
            [
                sanitize_mat_rgb(atlas.material_scatter_tint_rgb[0]),
                sanitize_mat_rgb(atlas.material_scatter_tint_rgb[1]),
                sanitize_mat_rgb(atlas.material_scatter_tint_rgb[2]),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let material_blur_mm = if atlas.realistic_materials && atlas.material_blur_mm.is_finite() {
            atlas.material_blur_mm.clamp(0.0, 2.0)
        } else {
            0.0
        };

        Ok(Self::upload_raw(
            device,
            queue,
            atlas.cache_key(),
            header,
            &tex_f16,
            &slices_gpu,
            &curves_gpu,
            atlas.spectral_target,
            material_tint_rgb,
            material_haze,
            material_scatter_tint_rgb,
            material_blur_mm,
        ))
    }

    /// Creates a minimal 3x3 impulse fallback PSF atlas used before any lens atlas is uploaded
    /// (e.g., when rendering in `Bypass` or `DepthHeatmap` mode).
    pub fn fallback_identity(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let k = 3u32;
        let num_fields = 2usize;
        let num_defocus = 3usize;
        let layers = num_fields * num_defocus;
        let mut tex_f16 = vec![0u16; layers * 9 * 4];
        let one = f16::from_f32(9.0).to_bits();
        for layer in 0..layers {
            let center = (layer * 9 + 4) * 4;
            tex_f16[center] = one;
            tex_f16[center + 1] = one;
            tex_f16[center + 2] = one;
            tex_f16[center + 3] = one;
        }

        let defocus = [-0.5_f32, 0.0, 0.5];
        let mut slices_gpu = Vec::with_capacity(layers);
        for _ in 0..num_fields {
            for &d in &defocus {
                slices_gpu.push(PsfSliceGpu {
                    half_extent_mm: if d == 0.0 { 0.01 } else { 0.25 },
                    transmittance: 1.0,
                    defocus_diopters: d,
                    centroid_offset_mm: 0.0,
                });
            }
        }
        let curves_gpu = vec![
            PsfFieldCurveGpu { field_h: 0.0, vignetting: 1.0, distortion: 0.0, _pad: 0.0 },
            PsfFieldCurveGpu { field_h: 1.0, vignetting: 1.0, distortion: 0.0, _pad: 0.0 },
        ];
        let header = PsfAtlasHeaderGpu {
            num_fields: num_fields as u32,
            num_defocus: num_defocus as u32,
            kernel_size: k,
            spectral_target: 0,
            efl_mm: 50.0,
            sensor_half_diag_mm: 21.633_308,
            max_defocus_diopters: 0.5,
            f_stop: 2.0,
            focus_distance_m: 2.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        Self::upload_raw(
            device,
            queue,
            "__fallback_identity__".to_string(),
            header,
            &tex_f16,
            &slices_gpu,
            &curves_gpu,
            SpectralTarget::LinearDisplayP3,
            [1.0, 1.0, 1.0],
            0.0,
            [1.0, 1.0, 1.0],
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_raw(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache_key: String,
        header: PsfAtlasHeaderGpu,
        tex_f16: &[u16],
        slices_gpu: &[PsfSliceGpu],
        curves_gpu: &[PsfFieldCurveGpu],
        spectral_target: SpectralTarget,
        material_tint_rgb: [f32; 3],
        material_haze: f32,
        material_scatter_tint_rgb: [f32; 3],
        material_blur_mm: f32,
    ) -> Self {
        let k = header.kernel_size;
        let layers = header.num_fields * header.num_defocus;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("psf_atlas_tex"),
            size: wgpu::Extent3d { width: k, height: k, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(tex_f16),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(k * 8), rows_per_image: Some(k) },
            wgpu::Extent3d { width: k, height: k, depth_or_array_layers: layers },
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("psf_atlas_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers),
            ..Default::default()
        });

        let header_buffer = create_buffer_with_data(
            device,
            queue,
            "psf_atlas_header",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            bytemuck::bytes_of(&header),
        );
        let slices_buffer = create_buffer_with_data(
            device,
            queue,
            "psf_atlas_slices",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(slices_gpu),
        );
        let curves_buffer = create_buffer_with_data(
            device,
            queue,
            "psf_atlas_curves",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(curves_gpu),
        );

        Self {
            cache_key,
            header,
            texture,
            view,
            header_buffer,
            slices_buffer,
            curves_buffer,
            spectral_target,
            material_tint_rgb,
            material_haze,
            material_scatter_tint_rgb,
            material_blur_mm,
        }
    }

    /// Deterministic cache key matching [`LensPsfAtlas::cache_key`].
    #[inline]
    pub fn cache_key(&self) -> &str {
        &self.cache_key
    }

    /// Uploaded atlas header metadata.
    #[inline]
    pub const fn header(&self) -> PsfAtlasHeaderGpu {
        self.header
    }

    /// Linear RGB gamut used to generate the PSF weights.
    #[inline]
    pub const fn spectral_target(&self) -> SpectralTarget {
        self.spectral_target
    }

    /// Ray-traced Beer-Lambert linear RGB transmission tint (`[1, 1, 1]` when lossless).
    #[inline]
    pub const fn material_tint_rgb(&self) -> [f32; 3] {
        self.material_tint_rgb
    }

    /// Volumetric Mie scattering haze fraction (`0.0` for clear media).
    #[inline]
    pub const fn material_haze(&self) -> f32 {
        self.material_haze
    }

    /// Linear RGB tint of multiple-scattered subsurface glow.
    #[inline]
    pub const fn material_scatter_tint_rgb(&self) -> [f32; 3] {
        self.material_scatter_tint_rgb
    }

    /// Minimum volumetric subsurface diffusion blur radius on the sensor in mm (`0.0` when clear).
    #[inline]
    pub const fn material_blur_mm(&self) -> f32 {
        self.material_blur_mm
    }

    /// `TextureViewDimension::D2Array` view for shader binding.
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Uniform buffer storing [`PsfAtlasHeaderGpu`].
    #[inline]
    pub fn header_buffer(&self) -> &wgpu::Buffer {
        &self.header_buffer
    }

    /// Storage buffer storing `[PsfSliceGpu]`.
    #[inline]
    pub fn slices_buffer(&self) -> &wgpu::Buffer {
        &self.slices_buffer
    }

    /// Storage buffer storing `[PsfFieldCurveGpu]`.
    #[inline]
    pub fn curves_buffer(&self) -> &wgpu::Buffer {
        &self.curves_buffer
    }
}

#[inline]
fn sanitize_psf(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 60000.0) } else { 0.0 }
}

#[inline]
fn sanitize_mat_rgb(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.01, 1.0) } else { 1.0 }
}

fn create_buffer_with_data(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).div_ceil(4) * 4;
    let buffer =
        device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}
