//! GPU upload bundle (`FilmGpuPackage`) containing baked log-shaper 3D LUT, ray-traced 1D radial
//! halation kernel, intra-layer irradiation blur sigma, grain WGSL uniforms, and cache hash key.

use bytemuck::{Pod, Zeroable};

use crate::catalog::FilmStock;
use crate::chemistry::{FilmProcessSettings, LUT_LOG2_MAX, LUT_LOG2_MIN, LUT_MID_GRAY, bake_film_3d_lut};
use crate::emulsion::{
    AntiHalationBacking, EmulsionPsf, HALATION_PROFILE_BINS, trace_emulsion_psf, trace_emulsion_psf_rays,
};
use crate::grain::FilmGrainGpuParams;

/// Default cubic side length of the GPU film color 3D LUT (`33^3 = 35,937` RGBA32F texels).
pub const DEFAULT_LUT_SIZE: usize = 33;

/// Fast interactive cubic side length of the live-drag Film Lab 3D LUT (`17^3 = 4,913` texels, ~7× faster).
pub const LIVE_LUT_SIZE: usize = 17;

/// Number of radial bins in the 1D GPU halation profile texture (`64` RGBA32F texels).
pub const HALATION_SAMPLES: usize = HALATION_PROFILE_BINS;

/// WGSL-ready 48-byte (`3 × vec4<f32>`) uniform header describing LUT shaper, halation geometry,
/// and intra-layer Mie irradiation blur for the Metal / wgpu film shader pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FilmShaderHeaderUniforms {
    /// `[lut_log2_min (-10.0), lut_log2_max (+6.0), lut_mid_gray (0.18), lut_size (33.0)]`.
    pub lut_shaper: [f32; 4],
    /// `[halation_energy_r, halation_energy_g, halation_energy_b, halation_max_radius_mm]`.
    pub halation_energy_and_radius_mm: [f32; 4],
    /// `[irradiation_sigma_r_mm, irradiation_sigma_g_mm, irradiation_sigma_b_mm, sensor_width_mm]`.
    pub irradiation_sigma_and_sensor_mm: [f32; 4],
}

/// Complete CPU-baked GPU resource package for real-time Metal/WGSL photographic film rendering.
#[derive(Debug, Clone)]
pub struct FilmGpuPackage {
    /// Cubic 3D LUT dimension (`33`).
    pub lut_size: u32,
    /// Log2 minimum EV relative to `mid_gray` (`-10.0`).
    pub log2_min: f32,
    /// Log2 maximum EV relative to `mid_gray` (`+6.0`).
    pub log2_max: f32,
    /// Linear mid-gray pivot (`0.18`).
    pub mid_gray: f32,
    /// Baked 3D LUT texels (`lut_size^3` entries, RGBA32F, X=R fastest, Y=G, Z=B slowest).
    pub lut_rgba32f: Vec<[f32; 4]>,
    /// Number of samples in [`Self::halation_profile_rgba32f`] ([`HALATION_SAMPLES`] = `64`).
    pub halation_samples: u32,
    /// Maximum radial extent of the 1D halation profile in millimeters (`0.60 mm` = `600 µm`).
    pub max_radius_mm: f32,
    /// 1D radial halation PSF profile (`HALATION_SAMPLES` RGBA32F texels: `[R, G, B, radius_mm]`,
    /// where RGB carries the 2D radial PSF surface density in `mm^-2` scaled by `settings.halation_strength`).
    pub halation_profile_rgba32f: Vec<[f32; 4]>,
    /// Integrated halation energy per channel `[R, G, B]` scaled by `settings.halation_strength`.
    pub halation_energy_rgb: [f32; 3],
    /// Measured TIR ring peak radius in millimeters.
    pub tir_peak_radius_mm: f32,
    /// Physical intra-layer Mie irradiation Gaussian sigma `[R, G, B]` in millimeters.
    pub irradiation_sigma_mm: [f32; 3],
    /// Ready-to-upload WGSL grain uniform buffer (`64` bytes, 16-byte aligned).
    pub grain_params: FilmGrainGpuParams,
    /// True when the film stock is panchromatic monochrome black-and-white.
    pub is_monochrome: bool,
    /// Physical frame width in millimeters (`settings.format.sensor_width_mm()`).
    pub sensor_width_mm: f32,
    /// Full ray-traced emulsion PSF diagnostics.
    pub emulsion_psf: EmulsionPsf,
    /// Deterministic 64-bit FNV-1a cache key covering the stock & process settings.
    cache_key: u64,
}

impl FilmGpuPackage {
    /// Builds a complete GPU film package with default LUT size ([`DEFAULT_LUT_SIZE`] = `33`).
    pub fn build(stock: &FilmStock, settings: &FilmProcessSettings) -> Self {
        Self::build_internal(stock, settings, DEFAULT_LUT_SIZE, None)
    }

    /// Builds a fast interactive GPU film package (`17^3` LUT + `1,800` MC rays, ~2 ms) ideal for
    /// 60 FPS live slider dragging inside the Film Lab window.
    pub fn build_live(stock: &FilmStock, settings: &FilmProcessSettings) -> Self {
        Self::build_internal(stock, settings, LIVE_LUT_SIZE, Some(1_800))
    }

    /// Builds a complete GPU film package with a custom cubic 3D LUT size.
    pub fn build_with_lut_size(stock: &FilmStock, settings: &FilmProcessSettings, lut_size: usize) -> Self {
        Self::build_internal(stock, settings, lut_size, None)
    }

    fn build_internal(
        stock: &FilmStock,
        settings: &FilmProcessSettings,
        lut_size: usize,
        fast_rays: Option<usize>,
    ) -> Self {
        let lut = bake_film_3d_lut(stock, settings, lut_size);
        let eff_stack = stock.emulsion.with_strip_remjet(settings.strip_remjet);
        let psf = match fast_rays {
            Some(rays) => trace_emulsion_psf_rays(&eff_stack, rays),
            None => trace_emulsion_psf(&eff_stack),
        };

        let hal_strength = settings.halation_strength.max(0.0);
        let max_radius_mm = psf.max_radius_um * 1e-3;

        let mut halation_profile_rgba32f = Vec::with_capacity(HALATION_SAMPLES);
        for (i, &rgb) in psf.radial_rgb.iter().enumerate() {
            let r_mm = psf.radii_um[i] * 1e-3;
            halation_profile_rgba32f.push([rgb[0] * hal_strength, rgb[1] * hal_strength, rgb[2] * hal_strength, r_mm]);
        }

        let halation_energy_rgb = [
            psf.integrated_halation_rgb[0] * hal_strength,
            psf.integrated_halation_rgb[1] * hal_strength,
            psf.integrated_halation_rgb[2] * hal_strength,
        ];
        let irradiation_sigma_mm = [
            psf.irradiation_sigma_um[0] * 1e-3,
            psf.irradiation_sigma_um[1] * 1e-3,
            psf.irradiation_sigma_um[2] * 1e-3,
        ];
        // True metallic-silver monochrome enforces exact R==G==B in WGSL; toned alternative
        // processes (Cyanotype, Uranotype, Sepia, Chrysotype) keep `is_monochrome = false` so the
        // shader preserves their 7-λ Beer-Lambert pigment color while still zeroing chroma grain!
        let is_monochrome = stock.process.is_monochrome() && stock.dye_set.is_monochrome;
        let mut grain_params = stock.grain_spec.to_gpu_params(
            settings.format,
            settings.push_pull_stops,
            settings.grain_strength,
            is_monochrome,
        );
        if stock.process.is_monochrome() {
            grain_params.amplitude_rgb_and_chroma[3] = 0.0;
        }
        let cache_key = compute_package_hash_with_lut_size(stock, settings, lut.size);

        Self {
            lut_size: lut.size as u32,
            log2_min: LUT_LOG2_MIN,
            log2_max: LUT_LOG2_MAX,
            mid_gray: LUT_MID_GRAY,
            lut_rgba32f: lut.data,
            halation_samples: HALATION_SAMPLES as u32,
            max_radius_mm,
            halation_profile_rgba32f,
            halation_energy_rgb,
            tir_peak_radius_mm: psf.tir_peak_radius_um * 1e-3,
            irradiation_sigma_mm,
            grain_params,
            is_monochrome,
            sensor_width_mm: settings.format.sensor_width_mm(),
            emulsion_psf: psf,
            cache_key,
        }
    }

    /// Returns the deterministic 64-bit cache key identifying this exact stock + settings bundle.
    #[inline]
    pub const fn package_hash(&self) -> u64 {
        self.cache_key
    }

    /// Returns tightly packed RGBA32F bytes of the 3D LUT for zero-copy `wgpu::Queue::write_texture`.
    #[inline]
    pub fn lut_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.lut_rgba32f)
    }

    /// Returns tightly packed RGBA32F bytes of the 1D radial halation profile texture.
    #[inline]
    pub fn halation_profile_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.halation_profile_rgba32f)
    }

    /// Builds a 16-byte-aligned [`FilmShaderHeaderUniforms`] struct for WGSL upload.
    #[inline]
    pub const fn shader_header_uniforms(&self) -> FilmShaderHeaderUniforms {
        FilmShaderHeaderUniforms {
            lut_shaper: [self.log2_min, self.log2_max, self.mid_gray, self.lut_size as f32],
            halation_energy_and_radius_mm: [
                self.halation_energy_rgb[0],
                self.halation_energy_rgb[1],
                self.halation_energy_rgb[2],
                self.max_radius_mm,
            ],
            irradiation_sigma_and_sensor_mm: [
                self.irradiation_sigma_mm[0],
                self.irradiation_sigma_mm[1],
                self.irradiation_sigma_mm[2],
                self.sensor_width_mm,
            ],
        }
    }
}

/// Computes the deterministic 64-bit cache key for `(stock, settings)` at [`DEFAULT_LUT_SIZE`]
/// without baking the 3D LUT or ray-tracing the emulsion PSF.
pub fn compute_package_hash(stock: &FilmStock, settings: &FilmProcessSettings) -> u64 {
    compute_package_hash_with_lut_size(stock, settings, DEFAULT_LUT_SIZE)
}

/// Computes the deterministic 64-bit FNV-1a cache key for `(stock, settings, lut_size)`.
pub fn compute_package_hash_with_lut_size(stock: &FilmStock, settings: &FilmProcessSettings, lut_size: usize) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_u64(lut_size as u64);
    h.write_bytes(stock.id.as_bytes());
    h.write_u32(stock.iso);
    h.write_u32(stock.balance_kelvin);
    h.write_u8(stock.process as u8);
    h.write_u8(stock.spectral_profile as u8);
    h.write_u8(stock.crystal_material as u8);
    h.write_f32(stock.auto_white_balance);

    // Emulsion geometry
    let e = &stock.emulsion;
    for v in [
        e.overcoat_um,
        e.blue_layer_um,
        e.yellow_filter_um,
        e.green_layer_um,
        e.red_layer_um,
        e.base_thickness_um,
        e.n_emulsion,
        e.n_base,
        e.base_absorption_per_mm,
        e.scatter_um[0],
        e.scatter_um[1],
        e.scatter_um[2],
    ] {
        h.write_f32(v);
    }
    match e.anti_halation_backing {
        AntiHalationBacking::Remjet { absorbance } => {
            h.write_u8(1);
            h.write_f32(absorbance);
        }
        AntiHalationBacking::DyedBase { absorbance } => {
            h.write_u8(2);
            h.write_f32(absorbance);
        }
        AntiHalationBacking::StrippedAir => h.write_u8(3),
        AntiHalationBacking::Mirror { reflectance } => {
            h.write_u8(4);
            h.write_f32(reflectance);
        }
    }

    // H&D curves, DIR matrix, reciprocity
    for c in &stock.hd_curves {
        for v in [c.d_min, c.d_max, c.gamma, c.toe_softness, c.shoulder_softness, c.speed_offset_ev] {
            h.write_f32(v);
        }
    }
    for row in &stock.dir_matrix {
        for &v in row {
            h.write_f32(v);
        }
    }
    for &p in &stock.reciprocity_p {
        h.write_f32(p);
    }

    // Dye spectra
    let d = &stock.dye_set;
    for arr in [&d.cyan, &d.magenta, &d.yellow, &d.orange_mask, &d.base_density] {
        for &v in arr {
            h.write_f64(v);
        }
    }
    h.write_f64(d.mask_reference_density);
    h.write_u8(u8::from(d.is_monochrome));

    // Grain spec
    let g = &stock.grain_spec;
    h.write_u8(g.morphology as u8);
    for v in [
        g.rms_granularity,
        g.crystal_diameter_um[0],
        g.crystal_diameter_um[1],
        g.crystal_diameter_um[2],
        g.chroma_coupling,
        g.clumping,
        g.midtone_peak,
        g.shadow_rolloff,
        g.highlight_rolloff,
    ] {
        h.write_f32(v);
    }

    // User settings
    h.write_f32(settings.push_pull_stops);
    h.write_u8(u8::from(settings.strip_remjet));
    h.write_u8(settings.format as u8);
    h.write_u8(settings.output_mode as u8);
    h.write_f32(settings.halation_strength);
    h.write_f32(settings.grain_strength);
    h.write_f32(settings.exposure_comp_ev);
    match settings.shutter_time_s {
        Some(t) => {
            h.write_u8(1);
            h.write_f32(t);
        }
        None => h.write_u8(0),
    }

    h.finish()
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_u8(&mut self, b: u8) {
        self.0 ^= b as u64;
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let bits = if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() };
        self.write_u32(bits);
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
        self.write_u64(bits);
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.0
    }
}
