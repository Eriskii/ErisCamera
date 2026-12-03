//! Polychromatic 7-wavelength spatially-varying PSF atlas generator and binary cache format.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::OpticsError;
use crate::glass::LAMBDA_D_NM;
use crate::prescription::{ApertureTraceParams, LensPrescription, ParaxialAnalysis};
use crate::spectral::{SpectralTarget, WAVELENGTHS_NM, luminance, spectral_weights};
use crate::trace::{PreparedLens, Ray3, distortion_curve, find_chief_ray_ep_y};

/// Current binary serialization format version for `LensPsfAtlas`.
pub const PSF_ATLAS_VERSION: u32 = 5;

const fn default_realistic_materials() -> bool {
    true
}

const fn default_unit_rgb() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Plastic-constant R2 low-discrepancy quasi-random sequence constants (`1/g`, `1/g^2` where `g^3 = g + 1`).
const R2_ALPHA_X: f64 = 0.754_877_666_246_692_7;
const R2_ALPHA_Y: f64 = 0.569_840_290_998_053_2;

/// Maps uniform `(u, v)` in `[0, 1)^2` to a uniform unit disk `(x, y)` using the exact
/// Shirley-Chiu concentric square-to-disk map (zero spiral moiré, optimal 2D uniformity).
#[inline]
fn r2_concentric_disk(sample_idx: usize, wl_idx: usize) -> (f64, f64) {
    // Independent per-wavelength Cranley-Patterson shift via prime offsets.
    let n = (sample_idx as u64 + 1) as f64;
    let shift_x = (wl_idx as f64 * 0.142_857_142_857_142_85).fract();
    let shift_y = (wl_idx as f64 * 0.428_571_428_571_428_55).fract();
    let u = (0.5 + shift_x + n * R2_ALPHA_X).fract();
    let v = (0.5 + shift_y + n * R2_ALPHA_Y).fract();

    let a = 2.0 * u - 1.0;
    let b = 2.0 * v - 1.0;
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, phi) = if a.abs() > b.abs() { (a, (PI / 4.0) * (b / a)) } else { (b, (PI / 2.0) - (PI / 4.0) * (a / b)) };
    (r * phi.cos(), r * phi.sin())
}

/// Configuration parameters for polychromatic PSF atlas generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsfAtlasConfig {
    /// Width and height of each square PSF kernel in texels (must be odd; default `33`).
    pub kernel_size: u32,
    /// Number of normalized radial field samples `h` spanning `0.0..=1.0` (default `8`).
    pub num_fields: usize,
    /// Number of signed optical defocus slices (must be odd; default `11`).
    /// Index `num_defocus / 2` is in-focus (`0.0` D), `< mid` is front defocus (`< 0`),
    /// and `> mid` is back defocus (`> 0`).
    pub num_defocus: usize,
    /// Number of stratified pupil rays traced per wavelength per slice (default `4096`).
    pub rays_per_wavelength: usize,
    /// Target linear RGB gamut for CIE D65 spectral accumulation (default `LinearDisplayP3`).
    pub spectral_target: SpectralTarget,
    /// When `true` (default), ray tracing integrates real Beer-Lambert spectral absorption and
    /// volumetric Mie scattering through optical media (e.g. liquid cheddar tint & dairy haze,
    /// melted mozzarella milky diffusion, water aqua absorption). When `false`, every medium
    /// behaves as an idealized lossless dielectric (refractive index only).
    #[serde(default = "default_realistic_materials")]
    pub realistic_materials: bool,
}

impl Default for PsfAtlasConfig {
    fn default() -> Self {
        Self {
            kernel_size: 33,
            num_fields: 8,
            num_defocus: 11,
            rays_per_wavelength: 4096,
            spectral_target: SpectralTarget::LinearDisplayP3,
            realistic_materials: true,
        }
    }
}

/// Ray-traced bulk spectral transmission and volumetric scattering summary for a lens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaterialOpticalResponse {
    /// Exact ray-traced Beer-Lambert linear RGB throughput `[r, g, b]` in `(0, 1]`.
    pub tint_rgb: [f32; 3],
    /// Volumetric Mie scattering haze fraction `1 - exp(-mean_tau_s)` in `0.0..=1.0`.
    pub haze: f32,
    /// Weighted linear RGB tint of multiple-scattered subsurface glow.
    pub scatter_tint_rgb: [f32; 3],
    /// Minimum volumetric subsurface diffusion blur radius on the sensor in millimeters (`0.0` for clear media).
    pub blur_mm: f32,
}

impl Default for MaterialOpticalResponse {
    fn default() -> Self {
        Self { tint_rgb: [1.0, 1.0, 1.0], haze: 0.0, scatter_tint_rgb: [1.0, 1.0, 1.0], blur_mm: 0.0 }
    }
}

/// A single polychromatic 2D point-spread function slice at a specific field height and defocus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PsfSlice {
    /// Normalized radial image height `h` in `0.0..=1.0`.
    pub field_h: f32,
    /// Signed optical defocus in diopters (`1 / focus_distance_m - 1 / object_distance_m`):
    /// `< 0` = front defocus (closer than focus), `0` = in-focus, `> 0` = back defocus (farther than focus).
    pub defocus_diopters: f32,
    /// Object distance (m) corresponding to this slice (`f32::INFINITY` at or beyond infinity).
    pub object_distance_m: f32,
    /// Physical half-width (mm on the full-frame sensor) of the `kernel_size x kernel_size` box.
    pub half_extent_mm: f32,
    /// Relative illumination / mechanical vignetting transmittance in `0.0..=1.0`
    /// normalized against the on-axis in-focus pupil at the same f-stop.
    pub transmittance: f32,
    /// Radial centroid shift (mm) relative to the paraxial chief ray.
    pub centroid_offset_mm: f32,
    /// Square kernel dimension (texels per side).
    pub kernel_size: u32,
    /// Row-major `kernel_size * kernel_size` linear RGB kernel (`+y` row = radially outward on sensor),
    /// normalized per channel so `sum(R) == sum(G) == sum(B) == 1.0` (guaranteeing exact D65 white
    /// balance on uniform surfaces and total luminance `1.0`, while preserving local chromatic LoCA fringes).
    pub rgb: Vec<[f32; 3]>,
}

/// Complete spatially-varying, defocus-varying polychromatic PSF atlas for GPU bokeh rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensPsfAtlas {
    /// Binary format version for disk cache validation.
    pub version: u32,
    /// Lens prescription identifier.
    pub lens_id: String,
    /// Shooting aperture f-number.
    pub f_stop: f32,
    /// Focus distance in meters.
    pub focus_distance_m: f32,
    /// Effective focal length (mm) from paraxial analysis.
    pub efl_mm: f32,
    /// Target sensor half-diagonal (mm).
    pub sensor_half_diag_mm: f32,
    /// Square kernel size per slice.
    pub kernel_size: u32,
    /// Number of field height samples.
    pub num_fields: usize,
    /// Number of signed defocus samples.
    pub num_defocus: usize,
    /// Symmetric defocus span `[-max_defocus_diopters, +max_defocus_diopters]`.
    pub max_defocus_diopters: f32,
    /// Rays per wavelength used to generate this atlas (included in cache key).
    pub rays_per_wavelength: usize,
    /// Spectral RGB gamut used to generate this atlas (included in cache key).
    pub spectral_target: SpectralTarget,
    /// Normalized field heights `0.0..=1.0` (length `num_fields`).
    pub field_heights: Vec<f32>,
    /// Signed defocus diopter sample grid (length `num_defocus`).
    pub defocus_diopters: Vec<f32>,
    /// In-focus relative illumination curve per field height (length `num_fields`).
    pub vignetting_curve: Vec<f32>,
    /// Radial chief-ray distortion curve `(r_actual - r_paraxial) / r_paraxial` (length `num_fields`).
    pub distortion_curve: Vec<f32>,
    /// Row-major PSF slices indexed as `field_idx * num_defocus + defocus_idx`.
    pub slices: Vec<PsfSlice>,
    /// Deterministic optical geometry/parameter hash (`LensPrescription::geometry_hash`).
    #[serde(default)]
    pub geometry_hash: u64,
    /// Petzval field curvature override exported for GPU defocus modulation (`-2.0..=2.0`).
    #[serde(default)]
    pub field_curvature: f32,
    /// Lateral chromatic aberration override exported for GPU radial channel scaling (`-2.0..=2.0`).
    #[serde(default)]
    pub lateral_ca: f32,
    /// Whether this atlas was traced with physical material absorption & Mie scattering enabled.
    #[serde(default = "default_realistic_materials")]
    pub realistic_materials: bool,
    /// Ray-traced Beer-Lambert bulk linear RGB transmission tint (`[1, 1, 1]` when ideal/lossless).
    #[serde(default = "default_unit_rgb")]
    pub material_tint_rgb: [f32; 3],
    /// Volumetric Mie scattering haze fraction (`0.0` for clear glass/air, up to `~0.92` for thick cheese).
    #[serde(default)]
    pub material_haze: f32,
    /// Linear RGB tint of volumetric multiple-scattered subsurface glow.
    #[serde(default = "default_unit_rgb")]
    pub material_scatter_tint_rgb: [f32; 3],
    /// Minimum volumetric subsurface blur radius on sensor (mm) for turbid media (`0.0` when clear).
    #[serde(default)]
    pub material_blur_mm: f32,
}

impl LensPsfAtlas {
    /// Returns the PSF slice at `(field_idx, defocus_idx)`.
    pub fn slice(&self, field_idx: usize, defocus_idx: usize) -> &PsfSlice {
        &self.slices[field_idx * self.num_defocus + defocus_idx]
    }

    /// Computes the deterministic SHA-256 hex cache key for this atlas (including `geometry_hash`).
    pub fn cache_key(&self) -> String {
        let cfg = PsfAtlasConfig {
            kernel_size: self.kernel_size,
            num_fields: self.num_fields,
            num_defocus: self.num_defocus,
            rays_per_wavelength: self.rays_per_wavelength,
            spectral_target: self.spectral_target,
            realistic_materials: self.realistic_materials,
        };
        Self::compute_cache_key_with_hash(&self.lens_id, self.geometry_hash, self.f_stop, self.focus_distance_m, &cfg)
    }

    /// Computes a deterministic 64-character lowercase SHA-256 hex cache key for a full
    /// `LensPrescription`, hashing `lens.geometry_hash()` in addition to `(id, f_stop, focus, config)`.
    pub fn compute_cache_key_for_lens(
        lens: &LensPrescription,
        f_stop: f32,
        focus_distance_m: f32,
        config: &PsfAtlasConfig,
    ) -> String {
        Self::compute_cache_key_with_hash(&lens.id, lens.geometry_hash(), f_stop, focus_distance_m, config)
    }

    /// Computes a deterministic 64-character lowercase SHA-256 hex cache key from atlas parameters
    /// without a geometry hash (backwards-compatible lookup key).
    pub fn compute_cache_key(lens_id: &str, f_stop: f32, focus_distance_m: f32, config: &PsfAtlasConfig) -> String {
        Self::compute_cache_key_with_hash(lens_id, 0, f_stop, focus_distance_m, config)
    }

    /// Computes a deterministic 64-character lowercase SHA-256 hex cache key from atlas parameters
    /// and an explicit `geometry_hash`.
    pub fn compute_cache_key_with_hash(
        lens_id: &str,
        geometry_hash: u64,
        f_stop: f32,
        focus_distance_m: f32,
        config: &PsfAtlasConfig,
    ) -> String {
        let canonical_f32 = |v: f32| -> u32 {
            let clean = if v == 0.0 { 0.0 } else { v };
            clean.to_bits()
        };

        let mut hasher = Sha256::new();
        hasher.update(PSF_ATLAS_VERSION.to_le_bytes());
        hasher.update((lens_id.len() as u64).to_le_bytes());
        hasher.update(lens_id.as_bytes());
        hasher.update(geometry_hash.to_le_bytes());
        hasher.update(canonical_f32(f_stop).to_le_bytes());
        hasher.update(canonical_f32(focus_distance_m).to_le_bytes());
        hasher.update(config.kernel_size.to_le_bytes());
        hasher.update((config.num_fields as u64).to_le_bytes());
        hasher.update((config.num_defocus as u64).to_le_bytes());
        hasher.update((config.rays_per_wavelength as u64).to_le_bytes());
        let target_tag: u8 = match config.spectral_target {
            SpectralTarget::LinearDisplayP3 => 0,
            SpectralTarget::LinearSrgb => 1,
        };
        hasher.update([target_tag, u8::from(config.realistic_materials)]);

        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest.as_slice() {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    /// Serializes this PSF atlas to compact binary bytes via `postcard`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, OpticsError> {
        postcard::to_allocvec(self).map_err(|e| OpticsError::Serialization(e.to_string()))
    }

    /// Deserializes a `LensPsfAtlas` from `postcard` binary bytes, verifying format version.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OpticsError> {
        let atlas: Self = postcard::from_bytes(bytes).map_err(|e| OpticsError::Deserialization(e.to_string()))?;
        if atlas.version != PSF_ATLAS_VERSION {
            return Err(OpticsError::UnsupportedAtlasVersion { expected: PSF_ATLAS_VERSION, found: atlas.version });
        }
        Ok(atlas)
    }
}

/// Computes a physically well-scaled symmetric maximum defocus range (in diopters) for `lens`
/// focused at `focus_distance_m`, spanning all real background objects up to infinity while
/// guaranteeing rich geometric bokeh circles even for shorter focal lengths or infinity focus.
pub fn recommended_max_defocus_diopters(lens: &LensPrescription, focus_distance_m: f64) -> f64 {
    let p = lens.analyze_paraxial();
    let efl_mm = p.efl_mm.abs().max(10.0);
    // Diopters producing a ~1.0 mm CoC wide open: CoC_mm = (efl_mm^2 / (1000 * N)) * dD.
    let d_for_1mm_coc = (1000.0 * lens.max_aperture.max(0.05)) / (efl_mm * efl_mm);
    let bg_to_inf = if focus_distance_m.is_finite() && focus_distance_m > 0.05 { 1.0 / focus_distance_m } else { 0.0 };
    bg_to_inf.max(0.75 * d_for_1mm_coc).clamp(0.25, 1.5)
}

/// Generates a full polychromatic 7-wavelength spatially-varying PSF atlas in parallel using `rayon`.
///
/// Defocus sign convention:
/// `defocus_diopters = 1 / focus_distance_m - 1 / object_distance_m`
/// - `< 0.0`: front defocus (object closer than focus plane)
/// - `= 0.0`: exact in-focus plane
/// - `> 0.0`: back defocus (object farther than focus plane, up to infinity where `1/z_obj = 0`
///   and smoothly continued via equivalent sensor defocus shift for symmetry)
pub fn generate_psf_atlas(
    lens: &LensPrescription,
    f_stop: f64,
    focus_distance_m: f64,
    config: &PsfAtlasConfig,
) -> LensPsfAtlas {
    let kernel_size = config.kernel_size.max(5) | 1;
    let num_fields = config.num_fields.max(2);
    let num_defocus = config.num_defocus.max(3) | 1;
    let rays_per_wl = config.rays_per_wavelength.max(64);

    let paraxial = lens.analyze_paraxial();
    let ap = lens.aperture_trace_params(&paraxial, f_stop);
    let sensor_z_focus = lens.sensor_z_mm_at_fstop(focus_distance_m, ap.eff_f);
    let max_defocus_d = recommended_max_defocus_diopters(lens, focus_distance_m);

    let prep_7 = PreparedLens::new(lens, &WAVELENGTHS_NM);
    let prep_d = PreparedLens::new(lens, &[LAMBDA_D_NM]);
    let weights = spectral_weights(config.spectral_target);

    // Measure exact paraxial image height scale at focus_distance_m for centroid offset reporting.
    let paraxial_scale_mm = compute_paraxial_image_scale(lens, &prep_d, &paraxial, focus_distance_m, sensor_z_focus);

    // Measure on-axis in-focus surviving ray count and physical bulk material transmission/haze.
    let ref_passed = measure_on_axis_passed(&prep_7, &paraxial, &ap, focus_distance_m, sensor_z_focus, rays_per_wl);
    let mat_resp = if config.realistic_materials {
        measure_material_response_internal(
            &prep_7,
            &paraxial,
            &weights,
            &ap,
            focus_distance_m,
            sensor_z_focus,
            rays_per_wl.clamp(128, 512),
        )
    } else {
        MaterialOpticalResponse::default()
    };

    let field_heights: Vec<f32> = (0..num_fields).map(|i| (i as f64 / (num_fields - 1) as f64) as f32).collect();
    let mid_defocus = num_defocus / 2;
    let defocus_diopters: Vec<f32> = (0..num_defocus)
        .map(|j| {
            let t = (j as f64 - mid_defocus as f64) / mid_defocus as f64;
            (t * max_defocus_d) as f32
        })
        .collect();

    let jobs: Vec<(usize, usize)> = (0..num_fields).flat_map(|fi| (0..num_defocus).map(move |di| (fi, di))).collect();

    let mut slices: Vec<PsfSlice> = jobs
        .par_iter()
        .map(|&(fi, di)| {
            let field_h = field_heights[fi] as f64;
            let defocus_d = defocus_diopters[di] as f64;
            trace_slice_internal(
                lens,
                &prep_7,
                &prep_d,
                &paraxial,
                &weights,
                config.spectral_target,
                &ap,
                focus_distance_m,
                sensor_z_focus,
                field_h,
                defocus_d,
                kernel_size,
                rays_per_wl,
                ref_passed,
                paraxial_scale_mm,
                config.realistic_materials,
            )
        })
        .collect();

    // Prevent extreme corner vignetting (zero surviving hits) from reverting to a 1-px unblurred
    // impulse by inheriting the PSF shape and physical extent from the nearest valid inward slice
    // at the same defocus index while preserving `transmittance = 0.0`.
    let fallback_extent_thresh = (0.0081 * ap.extent_scale).max(0.0081) as f32;
    for di in 0..num_defocus {
        for fi in 1..num_fields {
            let idx = fi * num_defocus + di;
            if slices[idx].transmittance == 0.0
                && slices[idx].half_extent_mm <= fallback_extent_thresh
                && let Some(valid_fi) = (0..fi).rev().find(|&prev_fi| {
                    let s = &slices[prev_fi * num_defocus + di];
                    s.transmittance > 0.0 || s.half_extent_mm > fallback_extent_thresh
                })
            {
                let src_idx = valid_fi * num_defocus + di;
                let copied_rgb = slices[src_idx].rgb.clone();
                let copied_extent = slices[src_idx].half_extent_mm;
                slices[idx].rgb = copied_rgb;
                slices[idx].half_extent_mm = copied_extent;
            }
        }
    }

    let vignetting_curve: Vec<f32> =
        (0..num_fields).map(|fi| slices[fi * num_defocus + mid_defocus].transmittance).collect();
    let dist_curve = distortion_curve(lens, focus_distance_m, num_fields);

    LensPsfAtlas {
        version: PSF_ATLAS_VERSION,
        lens_id: lens.id.clone(),
        f_stop: ap.eff_f as f32,
        focus_distance_m: focus_distance_m as f32,
        efl_mm: paraxial.efl_mm as f32,
        sensor_half_diag_mm: lens.sensor_half_diag_mm as f32,
        kernel_size,
        num_fields,
        num_defocus,
        max_defocus_diopters: max_defocus_d as f32,
        rays_per_wavelength: rays_per_wl,
        spectral_target: config.spectral_target,
        field_heights,
        defocus_diopters,
        vignetting_curve,
        distortion_curve: dist_curve,
        slices,
        geometry_hash: lens.geometry_hash(),
        field_curvature: lens.aberrations.field_curvature,
        lateral_ca: lens.aberrations.lateral_ca,
        realistic_materials: config.realistic_materials,
        material_tint_rgb: mat_resp.tint_rgb,
        material_haze: mat_resp.haze,
        material_scatter_tint_rgb: mat_resp.scatter_tint_rgb,
        material_blur_mm: mat_resp.blur_mm,
    }
}

/// Computes the physical ray-traced Beer-Lambert spectral tint, volumetric Mie haze fraction,
/// and subsurface blur floor for `lens` at `(f_stop, focus_distance_m)`.
pub fn measure_lens_material_response(
    lens: &LensPrescription,
    f_stop: f64,
    focus_distance_m: f64,
    spectral_target: SpectralTarget,
) -> MaterialOpticalResponse {
    let paraxial = lens.analyze_paraxial();
    let ap = lens.aperture_trace_params(&paraxial, f_stop);
    let sensor_z_focus = lens.sensor_z_mm_at_fstop(focus_distance_m, ap.eff_f);
    let prep_7 = PreparedLens::new(lens, &WAVELENGTHS_NM);
    let weights = spectral_weights(spectral_target);
    measure_material_response_internal(&prep_7, &paraxial, &weights, &ap, focus_distance_m, sensor_z_focus, 256)
}

/// Traces a single arbitrary polychromatic 7-wavelength PSF slice at the requested
/// `(f_stop, focus_distance_m, object_distance_m, field_h)`.
#[allow(clippy::too_many_arguments)]
pub fn trace_single_psf(
    lens: &LensPrescription,
    f_stop: f64,
    focus_distance_m: f64,
    object_distance_m: f64,
    field_h: f64,
    kernel_size: u32,
    rays_per_wl: usize,
    spectral_target: SpectralTarget,
) -> PsfSlice {
    let inv_focus = if focus_distance_m.is_finite() && focus_distance_m > 1e-6 { 1.0 / focus_distance_m } else { 0.0 };
    let inv_obj = if object_distance_m.is_finite() && object_distance_m > 1e-6 { 1.0 / object_distance_m } else { 0.0 };
    let defocus_d = inv_focus - inv_obj;
    trace_single_psf_diopters(
        lens,
        f_stop,
        focus_distance_m,
        defocus_d,
        field_h,
        kernel_size,
        rays_per_wl,
        spectral_target,
    )
}

/// Traces a single polychromatic 7-wavelength PSF slice specified directly by signed `defocus_diopters`
/// (`1 / focus_distance_m - 1 / object_distance_m`).
#[allow(clippy::too_many_arguments)]
pub fn trace_single_psf_diopters(
    lens: &LensPrescription,
    f_stop: f64,
    focus_distance_m: f64,
    defocus_diopters: f64,
    field_h: f64,
    kernel_size: u32,
    rays_per_wl: usize,
    spectral_target: SpectralTarget,
) -> PsfSlice {
    let k = kernel_size.max(5) | 1;
    let n_rays = rays_per_wl.max(64);
    let paraxial = lens.analyze_paraxial();
    let ap = lens.aperture_trace_params(&paraxial, f_stop);
    let sensor_z_focus = lens.sensor_z_mm_at_fstop(focus_distance_m, ap.eff_f);

    let prep_7 = PreparedLens::new(lens, &WAVELENGTHS_NM);
    let prep_d = PreparedLens::new(lens, &[LAMBDA_D_NM]);
    let weights = spectral_weights(spectral_target);
    let paraxial_scale_mm = compute_paraxial_image_scale(lens, &prep_d, &paraxial, focus_distance_m, sensor_z_focus);
    let ref_passed = measure_on_axis_passed(&prep_7, &paraxial, &ap, focus_distance_m, sensor_z_focus, n_rays);

    trace_slice_internal(
        lens,
        &prep_7,
        &prep_d,
        &paraxial,
        &weights,
        spectral_target,
        &ap,
        focus_distance_m,
        sensor_z_focus,
        field_h.clamp(0.0, 1.0),
        defocus_diopters,
        k,
        n_rays,
        ref_passed,
        paraxial_scale_mm,
        false,
    )
}

fn compute_paraxial_image_scale(
    lens: &LensPrescription,
    prep_d: &PreparedLens,
    paraxial: &ParaxialAnalysis,
    focus_distance_m: f64,
    sensor_z_focus: f64,
) -> f64 {
    let h_eps = 0.002;
    let field_tan = (h_eps * lens.sensor_half_diag_mm) / paraxial.efl_mm;
    let y_aim = find_chief_ray_ep_y(prep_d, paraxial, focus_distance_m, field_tan, 0);
    let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
    let ray = if is_inf {
        let z_start = prep_d.infinity_ray_z_start_mm();
        let y_start = y_aim + field_tan * (z_start - paraxial.entrance_pupil_z_mm);
        Ray3::new([0.0, y_start, z_start], [0.0, field_tan, 1.0])
    } else {
        let d_mm = focus_distance_m * 1000.0;
        let obj_z = paraxial.entrance_pupil_z_mm - d_mm;
        let obj_y = -d_mm * field_tan;
        Ray3::new([0.0, obj_y, obj_z], [0.0, y_aim - obj_y, d_mm])
    };
    prep_d
        .trace_fast(ray, 0, paraxial.stop_radius_full_mm, 1.0, sensor_z_focus)
        .map_or(lens.sensor_half_diag_mm, |hit| hit.sensor_xy[1] / h_eps)
}

fn measure_on_axis_passed(
    prep_7: &PreparedLens,
    paraxial: &ParaxialAnalysis,
    ap: &ApertureTraceParams,
    focus_distance_m: f64,
    sensor_z_focus: f64,
    rays_per_wl: usize,
) -> f64 {
    let r_sample = ap.trace_r_ep * 1.38;
    let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
    let d_mm = if is_inf { 0.0 } else { focus_distance_m * 1000.0 };
    let obj_z = paraxial.entrance_pupil_z_mm - d_mm;

    // Sample wavelength index 3 (560 nm, middle of visible spectrum) across the same R2 concentric disk
    // and multiply by 7 for exact reference throughput.
    let mut passed = 0usize;
    let wl_idx = 3usize;
    let z_start = prep_7.infinity_ray_z_start_mm();
    for k in 0..rays_per_wl {
        let (dx, dy) = r2_concentric_disk(k, wl_idx);
        let px = r_sample * dx;
        let py = r_sample * dy;
        let ray = if is_inf {
            Ray3::new([px, py, z_start], [0.0, 0.0, 1.0])
        } else {
            Ray3::new([0.0, 0.0, obj_z], [px, py, d_mm])
        };
        if prep_7.trace_fast(ray, wl_idx, ap.stop_radius, ap.open_fraction, sensor_z_focus).is_some() {
            passed += 1;
        }
    }
    (passed * 7).max(1) as f64
}

fn measure_material_response_internal(
    prep_7: &PreparedLens,
    paraxial: &ParaxialAnalysis,
    weights: &[[f32; 3]; 7],
    ap: &ApertureTraceParams,
    focus_distance_m: f64,
    sensor_z_focus: f64,
    rays_per_wl: usize,
) -> MaterialOpticalResponse {
    if !prep_7.has_material_optics() {
        return MaterialOpticalResponse::default();
    }
    let r_sample = ap.trace_r_ep * 1.38;
    let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
    let d_mm = if is_inf { 0.0 } else { focus_distance_m * 1000.0 };
    let obj_z = paraxial.entrance_pupil_z_mm - d_mm;
    let z_start = prep_7.infinity_ray_z_start_mm();

    let mut trans_rgb = [0.0_f64; 3];
    let mut ideal_rgb = [0.0_f64; 3];
    let mut tau_sum = 0.0_f64;
    let mut scatter_tint_sum = [0.0_f64; 3];
    let mut hit_count = 0usize;

    for (wl_idx, w) in weights.iter().enumerate() {
        for k in 0..rays_per_wl {
            let (dx, dy) = r2_concentric_disk(k, wl_idx);
            let px = r_sample * dx;
            let py = r_sample * dy;
            let ray = if is_inf {
                Ray3::new([px, py, z_start], [0.0, 0.0, 1.0])
            } else {
                Ray3::new([0.0, 0.0, obj_z], [px, py, d_mm])
            };
            let seed = ((wl_idx as u64) << 32) ^ (k as u64) ^ 0x4d61_7452_6573_7021;
            if let Some(hit) = prep_7.trace_fast_with_materials(
                ray,
                wl_idx,
                ap.stop_radius,
                ap.open_fraction,
                sensor_z_focus,
                true,
                seed,
            ) {
                hit_count += 1;
                for c in 0..3 {
                    let wc = f64::from(w[c]);
                    ideal_rgb[c] += wc;
                    trans_rgb[c] += wc * hit.transmittance;
                    scatter_tint_sum[c] += hit.scatter_tint_sum[c];
                }
                tau_sum += hit.scatter_tau;
            }
        }
    }

    if hit_count == 0 {
        return MaterialOpticalResponse::default();
    }

    let mut tint_rgb = [1.0_f32; 3];
    for c in 0..3 {
        if ideal_rgb[c] > 1e-9 {
            tint_rgb[c] = (trans_rgb[c] / ideal_rgb[c]).clamp(0.02, 1.0) as f32;
        }
    }

    let mean_tau = tau_sum / hit_count as f64;
    let haze = if mean_tau > 1e-4 { (1.0 - (-mean_tau).exp()).clamp(0.0, 0.92) as f32 } else { 0.0 };
    let scatter_tint_rgb = if tau_sum > 1e-9 {
        [
            (scatter_tint_sum[0] / tau_sum).clamp(0.05, 1.0) as f32,
            (scatter_tint_sum[1] / tau_sum).clamp(0.05, 1.0) as f32,
            (scatter_tint_sum[2] / tau_sum).clamp(0.05, 1.0) as f32,
        ]
    } else {
        [1.0, 1.0, 1.0]
    };
    let blur_mm = if haze > 0.015 {
        (0.36 * haze * (paraxial.efl_mm.abs() as f32 / 50.0).clamp(0.6, 1.8)).clamp(0.0, 0.60)
    } else {
        0.0
    };

    MaterialOpticalResponse { tint_rgb, haze, scatter_tint_rgb, blur_mm }
}

/// Deterministic 2D Gaussian pair (Box-Muller from quasi-random R2 sequence) for physical Airy-core floor.
#[inline]
fn deterministic_gaussian_2d(wl_idx: usize, ray_idx: usize) -> (f64, f64) {
    // Plastic constant R2 quasi-random pair in (0, 1).
    let n = (wl_idx as u64 * 1_000_003 + ray_idx as u64 + 1) as f64;
    let u1 = (0.5 + n * 0.754_877_666_246_692_7).fract().clamp(1e-9, 1.0 - 1e-9);
    let u2 = (0.5 + n * 0.569_840_290_998_053_2).fract();
    let mag = (-2.0 * u1.ln()).sqrt();
    let ang = 2.0 * PI * u2;
    (mag * ang.cos(), mag * ang.sin())
}

#[allow(clippy::too_many_arguments)]
fn trace_slice_internal(
    lens: &LensPrescription,
    prep_7: &PreparedLens,
    prep_d: &PreparedLens,
    paraxial: &ParaxialAnalysis,
    weights: &[[f32; 3]; 7],
    spectral_target: SpectralTarget,
    ap: &ApertureTraceParams,
    focus_distance_m: f64,
    sensor_z_focus: f64,
    field_h: f64,
    defocus_diopters: f64,
    kernel_size: u32,
    rays_per_wl: usize,
    ref_passed: f64,
    paraxial_scale_mm: f64,
    realistic_materials: bool,
) -> PsfSlice {
    let inv_focus = if focus_distance_m.is_finite() && focus_distance_m > 1e-6 { 1.0 / focus_distance_m } else { 0.0 };
    let inv_obj = inv_focus - defocus_diopters;

    // Determine effective object distance & sensor plane:
    // - For real objects (inv_obj > 1e-5): trace from finite object at 1/inv_obj to sensor_z_focus.
    // - At or beyond infinity (inv_obj <= 1e-5): trace collimated rays from infinity and apply
    //   equivalent back-defocus sensor shift +efl^2 * excess_diopters for exact symmetry.
    let (object_distance_m, sensor_z) = if inv_obj > 1e-5 {
        (1.0 / inv_obj, sensor_z_focus)
    } else {
        let excess_d = -inv_obj; // >= 0.0 diopters beyond infinity
        let shift_mm = (paraxial.efl_mm * paraxial.efl_mm * 1e-3) * excess_d;
        (f64::INFINITY, sensor_z_focus + shift_mm)
    };

    let scale_corr = (lens.sensor_half_diag_mm / paraxial_scale_mm.abs().max(1.0)).clamp(0.5, 1.5);
    let field_tan = field_h * (lens.sensor_half_diag_mm / paraxial.efl_mm) * scale_corr;
    let y_aim = find_chief_ray_ep_y(prep_d, paraxial, object_distance_m, field_tan, 0);

    // Compute chief ray exit cosine for natural radiometric cos^2 illumination rolloff.
    let is_inf = !object_distance_m.is_finite() || object_distance_m > 1e5;
    let d_mm = if is_inf { 0.0 } else { object_distance_m * 1000.0 };
    let obj_z = paraxial.entrance_pupil_z_mm - d_mm;
    let obj_y = -d_mm * field_tan;
    let z_start = prep_7.infinity_ray_z_start_mm();

    let chief_ray = if is_inf {
        let y_start = y_aim + field_tan * (z_start - paraxial.entrance_pupil_z_mm);
        Ray3::new([0.0, y_start, z_start], [0.0, field_tan, 1.0])
    } else {
        Ray3::new([0.0, obj_y, obj_z], [0.0, y_aim - obj_y, d_mm])
    };
    let chief_exit_dz = prep_d
        .trace_fast(chief_ray, 0, ap.stop_radius, ap.open_fraction, sensor_z)
        .map_or((1.0 / (1.0 + field_tan * field_tan)).sqrt(), |h| h.exit_dir[2]);

    let r_sample = ap.trace_r_ep * 1.38;
    let eff_n_airy = (paraxial.efl_mm.abs() / (2.0 * ap.eff_r_ep.max(1e-3))).clamp(0.05, 64.0);
    let ab = lens.aberrations;
    let ab_active = !ab.is_neutral();

    // Store surviving hits: (x_mm, y_mm, wl_idx, px_n, py_n, transmittance, scattered)
    let mut hits: Vec<(f64, f64, u8, f32, f32, f32, bool)> = Vec::with_capacity(rays_per_wl * 4);
    let mut sum_lum = 0.0_f64;
    let mut sum_y_lum = 0.0_f64;
    let mut sum_x_lum = 0.0_f64;
    let mut ballistic_count = 0usize;
    let mut ballistic_sum_lum = 0.0_f64;
    let mut ballistic_sum_x = 0.0_f64;
    let mut ballistic_sum_y = 0.0_f64;

    let wl_lum: [f64; 7] = std::array::from_fn(|i| luminance(weights[i], spectral_target) as f64);

    // Pure-vacuum black-hole / achromatic lenses have strictly identical ray trajectories across
    // all 7 wavelengths (General Relativity equivalence principle). Trace a single 560 nm band
    // instead of 7 redundant passes for an exact 7× speedup with identical D65 white balance.
    let achromatic_fast =
        prep_7.is_achromatic(realistic_materials) && ab.loca.abs() < 1e-6 && ab.lateral_ca.abs() < 1e-6;
    let wl_range = if achromatic_fast { 3..4 } else { 0..7 };

    for wl_idx in wl_range {
        // Physical Airy-disk core Gaussian sigma: 0.42 * lambda_mm * N.
        let sigma_airy_mm = 0.42 * (WAVELENGTHS_NM[wl_idx] * 1e-6) * eff_n_airy;
        let lum_w = if achromatic_fast { 1.0 } else { wl_lum[wl_idx] };

        for k in 0..rays_per_wl {
            let (dx, dy) = r2_concentric_disk(k, wl_idx);
            let px_n = dx * 1.38;
            let py_n = dy * 1.38;
            let px_ep = r_sample * dx;
            let py_ep = y_aim + r_sample * dy;

            let ray = if is_inf {
                let x_start = px_ep;
                let y_start = py_ep + field_tan * (z_start - paraxial.entrance_pupil_z_mm);
                Ray3::new([x_start, y_start, z_start], [0.0, field_tan, 1.0])
            } else {
                Ray3::new([0.0, obj_y, obj_z], [px_ep, py_ep - obj_y, d_mm])
            };

            let ray_seed =
                ((wl_idx as u64) << 40) ^ ((k as u64) << 8) ^ ((field_h.to_bits() ^ defocus_diopters.to_bits()) & 0xff);
            if let Some(hit) = prep_7.trace_fast_with_materials(
                ray,
                wl_idx,
                ap.stop_radius,
                ap.open_fraction,
                sensor_z,
                realistic_materials,
                ray_seed,
            ) {
                let (gx, gy) = deterministic_gaussian_2d(wl_idx, k);
                let hx = hit.sensor_xy[0] + gx * sigma_airy_mm;
                let hy = hit.sensor_xy[1] + gy * sigma_airy_mm;
                let tr = if realistic_materials { hit.transmittance.max(1e-4) } else { 1.0 };
                hits.push((hx, hy, wl_idx as u8, px_n as f32, py_n as f32, tr as f32, hit.scattered));
                let w_eff = lum_w * tr;
                sum_lum += w_eff;
                sum_x_lum += hx * w_eff;
                sum_y_lum += hy * w_eff;
                if !hit.scattered {
                    ballistic_count += 1;
                    ballistic_sum_lum += w_eff;
                    ballistic_sum_x += hx * w_eff;
                    ballistic_sum_y += hy * w_eff;
                }
            }
        }
    }

    // Apply boosted off-axis cat's-eye pupil clipping relative to the surviving vertical pupil span
    // so increasing cats_eye_boost > 1.0 visibly narrows even mechanically vignetted bokeh discs.
    if ab_active && ab.cats_eye_boost > 1.0 && field_h > 0.05 && hits.len() > 8 {
        let mut py_min = f64::INFINITY;
        let mut py_max = f64::NEG_INFINITY;
        for &(_, _, _, _, py_n, _, _) in &hits {
            let py = py_n as f64;
            py_min = py_min.min(py);
            py_max = py_max.max(py);
        }
        let py_mid = 0.5 * (py_min + py_max);
        let py_half = (0.5 * (py_max - py_min)).max(1e-6);
        let keep_frac = (1.0 - 0.38 * (ab.cats_eye_boost as f64 - 1.0) * field_h * field_h).max(0.18);
        let py_limit = py_half * keep_frac;
        hits.retain(|&(_, _, _, _, py_n, _, _)| ((py_n as f64) - py_mid).abs() <= py_limit);

        sum_lum = 0.0;
        sum_x_lum = 0.0;
        sum_y_lum = 0.0;
        ballistic_count = 0;
        ballistic_sum_lum = 0.0;
        ballistic_sum_x = 0.0;
        ballistic_sum_y = 0.0;
        for &(hx, hy, wl_u8, _, _, tr, scattered) in &hits {
            let lw = (if achromatic_fast { 1.0 } else { wl_lum[wl_u8 as usize] }) * f64::from(tr);
            sum_lum += lw;
            sum_x_lum += hx * lw;
            sum_y_lum += hy * lw;
            if !scattered {
                ballistic_count += 1;
                ballistic_sum_lum += lw;
                ballistic_sum_x += hx * lw;
                ballistic_sum_y += hy * lw;
            }
        }
    }

    let k_usize = kernel_size as usize;
    let mut rgb = vec![[0.0_f32; 3]; k_usize * k_usize];

    if hits.is_empty() || sum_lum <= 1e-12 {
        // Fallback unit white impulse at kernel center so downstream shaders never see NaNs.
        let center = (k_usize / 2) * k_usize + (k_usize / 2);
        rgb[center] = [1.0, 1.0, 1.0];
        return PsfSlice {
            field_h: field_h as f32,
            defocus_diopters: defocus_diopters as f32,
            object_distance_m: object_distance_m as f32,
            half_extent_mm: (0.008 * ap.extent_scale).max(0.008) as f32,
            transmittance: 0.0,
            centroid_offset_mm: 0.0,
            kernel_size,
            rgb,
        };
    }

    // In weakly-scattering media (>= 20% ballistic rays, e.g. thin-shell engineered cheese optics),
    // size the local 31x31 bokeh kernel box and centroid to the ballistic geometric PSF so the
    // small wide-angle Mie scattering tail does not inflate `half_extent_mm` and crush the bokeh
    // disc scale; wide-angle Mie diffuse haze is integrated globally by the GPU glare/post passes.
    // In thick turbid media (< 20% ballistic), size directly to the full multiple-scattered cloud.
    let use_ballistic_core = ballistic_count * 5 >= hits.len() && ballistic_sum_lum > 1e-12;

    // Center the PSF box on the luminance centroid (preserve sagittal x = 0 symmetry on axis).
    let mut cx = if field_h < 1e-6 {
        0.0
    } else if use_ballistic_core {
        ballistic_sum_x / ballistic_sum_lum
    } else {
        sum_x_lum / sum_lum
    };
    let mut cy = if field_h < 1e-6 {
        0.0
    } else if use_ballistic_core {
        ballistic_sum_y / ballistic_sum_lum
    } else {
        sum_y_lum / sum_lum
    };

    // Determine physical half-extent covering 99.5% of core ray energy with a small border pad.
    let mut dists: Vec<f64> = hits
        .iter()
        .filter(|&&(_, _, _, _, _, _, scattered)| !use_ballistic_core || !scattered)
        .map(|&(hx, hy, ..)| (hx - cx).abs().max((hy - cy).abs()))
        .collect();
    let idx_995 = ((dists.len() - 1) as f64 * 0.995) as usize;
    let (_, &mut r_995_init, _) = dists.select_nth_unstable_by(idx_995, |a, b| a.total_cmp(b));

    let base_half_extent_mm = if ab_active
        && (ab.spherical.abs() > 1e-6 || ab.coma.abs() > 1e-6 || ab.astigmatism.abs() > 1e-6 || ab.loca.abs() > 1e-6)
    {
        let ab_scale = r_995_init.max(0.08);
        let mut p_sum_x = 0.0_f64;
        let mut p_sum_y = 0.0_f64;
        let mut p_bal_x = 0.0_f64;
        let mut p_bal_y = 0.0_f64;
        for (hx, hy, wl_u8, px_n, py_n, tr, scattered) in &mut hits {
            let px_f = *px_n as f64;
            let py_f = *py_n as f64;
            let r_p2 = (px_f * px_f + py_f * py_f).min(1.5);
            let mut dx_ab = 0.0_f64;
            let mut dy_ab = 0.0_f64;
            if ab.spherical.abs() > 1e-6 {
                let s = (ab.spherical as f64) * 0.28 * ab_scale * (r_p2 - 0.5);
                dx_ab += s * px_f;
                dy_ab += s * py_f;
            }
            if ab.coma.abs() > 1e-6 && field_h > 1e-6 {
                let c = (ab.coma as f64) * 0.25 * ab_scale * field_h;
                dx_ab += c * (2.0 * px_f * py_f);
                dy_ab += c * (3.0 * py_f * py_f + px_f * px_f - 1.0);
            }
            if ab.astigmatism.abs() > 1e-6 && field_h > 1e-6 {
                let a = (ab.astigmatism as f64) * 0.25 * ab_scale * field_h * field_h;
                dx_ab += a * (-px_f);
                dy_ab += a * py_f;
            }
            if ab.loca.abs() > 1e-6 {
                let wl_shift = (WAVELENGTHS_NM[*wl_u8 as usize] - 550.0) / 110.0;
                let l = (ab.loca as f64) * 0.22 * ab_scale * wl_shift;
                dx_ab += l * px_f;
                dy_ab += l * py_f;
            }
            *hx += dx_ab;
            *hy += dy_ab;
            let lum_w = (if achromatic_fast { 1.0 } else { wl_lum[*wl_u8 as usize] }) * f64::from(*tr);
            p_sum_x += *hx * lum_w;
            p_sum_y += *hy * lum_w;
            if !*scattered {
                p_bal_x += *hx * lum_w;
                p_bal_y += *hy * lum_w;
            }
        }
        if field_h >= 1e-6 {
            cx = if use_ballistic_core { p_bal_x / ballistic_sum_lum } else { p_sum_x / sum_lum };
            cy = if use_ballistic_core { p_bal_y / ballistic_sum_lum } else { p_sum_y / sum_lum };
        }
        dists.clear();
        dists.extend(
            hits.iter()
                .filter(|&&(_, _, _, _, _, _, scattered)| !use_ballistic_core || !scattered)
                .map(|&(hx, hy, ..)| (hx - cx).abs().max((hy - cy).abs())),
        );
        let (_, &mut r_995_pert, _) = dists.select_nth_unstable_by(idx_995, |a, b| a.total_cmp(b));
        (r_995_pert * 1.08).max(0.008)
    } else {
        (r_995_init * 1.08).max(0.008)
    };

    // Bilinearly splat every polychromatic hit onto the `kernel_size x kernel_size` grid.
    // Row 0 = -base_half_extent_mm (radially inward), Row k-1 = +base_half_extent_mm (radially outward).
    let inv_span = 1.0 / (2.0 * base_half_extent_mm);
    let k_f = kernel_size as f64;

    for &(hx, hy, wl_u8, _, _, tr, _) in &hits {
        let u = ((hx - cx) * inv_span + 0.5) * k_f - 0.5;
        let v = ((hy - cy) * inv_span + 0.5) * k_f - 0.5;

        let ix = u.floor() as isize;
        let iy = v.floor() as isize;
        let fx = (u - ix as f64) as f32;
        let fy = (v - iy as f64) as f32;
        let w = if achromatic_fast { [1.0_f32, 1.0, 1.0] } else { weights[wl_u8 as usize] };

        let taps = [
            (ix, iy, (1.0 - fx) * (1.0 - fy) * tr),
            (ix + 1, iy, fx * (1.0 - fy) * tr),
            (ix, iy + 1, (1.0 - fx) * fy * tr),
            (ix + 1, iy + 1, fx * fy * tr),
        ];

        for (tx, ty, tw) in taps {
            if tx >= 0 && tx < k_usize as isize && ty >= 0 && ty < k_usize as isize {
                let idx = ty as usize * k_usize + tx as usize;
                rgb[idx][0] += w[0] * tw;
                rgb[idx][1] += w[1] * tw;
                rgb[idx][2] += w[2] * tw;
            }
        }
    }

    // Normalize each RGB channel independently so sum(R) == sum(G) == sum(B) == 1.0.
    // Because CIE luminance weights sum to 1.0 for D65 white, total luminance also sums to 1.0;
    // this preserves 100% of spatially-varying polychromatic LoCA fringes on highlights while
    // guaranteeing exact D65 white balance (zero global color cast) on uniform surfaces.
    let mut sum_rgb = [0.0_f64; 3];
    for px in &rgb {
        sum_rgb[0] += px[0] as f64;
        sum_rgb[1] += px[1] as f64;
        sum_rgb[2] += px[2] as f64;
    }
    if sum_rgb[0] > 1e-12 && sum_rgb[1] > 1e-12 && sum_rgb[2] > 1e-12 {
        let inv = [(1.0 / sum_rgb[0]) as f32, (1.0 / sum_rgb[1]) as f32, (1.0 / sum_rgb[2]) as f32];
        for px in &mut rgb {
            px[0] *= inv[0];
            px[1] *= inv[1];
            px[2] *= inv[2];
        }
    } else {
        let center = (k_usize / 2) * k_usize + (k_usize / 2);
        for c in 0..3 {
            if sum_rgb[c] > 1e-12 {
                let inv_c = (1.0 / sum_rgb[c]) as f32;
                for px in &mut rgb {
                    px[c] *= inv_c;
                }
            } else {
                rgb[center][c] = 1.0;
            }
        }
    }

    let effective_hits = if achromatic_fast { (hits.len() * 7) as f64 } else { hits.len() as f64 };
    let raw_mech = (effective_hits / ref_passed.max(1.0)).clamp(0.0, 1.0);
    let transmittance = (raw_mech * chief_exit_dz * chief_exit_dz).clamp(0.0, 1.0) as f32;
    let y_paraxial = (paraxial_scale_mm * scale_corr) * field_h;
    let centroid_offset_mm = if field_h < 1e-6 { 0.0 } else { (cy - y_paraxial) as f32 };
    let half_extent_mm = (base_half_extent_mm * ap.extent_scale).max(0.008);

    PsfSlice {
        field_h: field_h as f32,
        defocus_diopters: defocus_diopters as f32,
        object_distance_m: object_distance_m as f32,
        half_extent_mm: half_extent_mm as f32,
        transmittance,
        centroid_offset_mm,
        kernel_size,
        rgb,
    }
}
