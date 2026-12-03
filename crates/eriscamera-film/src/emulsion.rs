//! Multi-layer photographic emulsion stack and 3D stratified Monte-Carlo optical ray-tracer.
//!
//! Models photon propagation through the gelatin overcoat, Blue-sensitive AgX layer, Carey-Lea
//! yellow filter, Green-sensitive AgX layer, Red-sensitive AgX layer, clear TAC/Estar film base,
//! and rear anti-halation backing (`Remjet`, `DyedBase`, or `StrippedAir`).
//!
//! Exact Snell's law refraction, Henyey-Greenstein Mie grain scattering, Beer-Lambert layer
//! attenuation, unpolarized Fresnel reflection, and Total Internal Reflection (`sin θ > 1 / n_base`,
//! `θ_c ≈ 42.1°` for `n_base = 1.49` TAC) emerge directly from the 3D ray trace.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// Number of radial bins in [`EmulsionPsf`] (`0..=600 µm`).
pub const HALATION_PROFILE_BINS: usize = 64;

/// Maximum radial distance sampled in [`EmulsionPsf`] in micrometers (`0.60 mm`).
pub const HALATION_MAX_RADIUS_UM: f32 = 600.0;

/// Rear anti-halation backing layer beneath the clear photographic film base.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AntiHalationBacking {
    /// Carbon-black remjet coating (ECN-2 cinema stocks such as Kodak Vision3).
    /// Index-matched to the rear base to eliminate air-interface TIR and absorb >99% of transmitted light.
    Remjet {
        /// Optical absorbance (base-10 optical density, typically `2.4..=3.0`).
        absorbance: f32,
    },
    /// Dyed anti-halation undercoat (AHU) or tinted gray base (C-41, E-6, B&W).
    /// Attenuates base round-trip light while leaving a subtle physical glow.
    DyedBase {
        /// Round-trip optical absorbance (typically `0.9..=1.6`).
        absorbance: f32,
    },
    /// Bare film base against air (CineStill 800T or user-stripped remjet):
    /// produces full Fresnel reflectance and 100% Total Internal Reflection beyond `θ_c = asin(1 / n_base)`.
    StrippedAir,
    /// Experimental specular silver/aluminum mirror coated directly behind the clear film base:
    /// reflects even normal-incidence rays straight back through the base into the emulsion for
    /// maximum double-pass halation glow!
    Mirror {
        /// Specular mirror reflectance (`0.0..=1.0`, typically `0.85..=0.98`).
        reflectance: f32,
    },
}

/// Physical or experimental clear film base substrate preset governing base thickness, refractive
/// index `n_base` (and therefore exact TIR critical angle `θ_c = asin(1 / n_base)`), and absorption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FilmBaseMaterial {
    /// Standard 125 µm Cellulose Triacetate (TAC, `n = 1.49`, `θ_c = 42.1°`).
    #[default]
    TriacetateTac125,
    /// Modern 100 µm Estar / PET polyester (`n = 1.54`, `θ_c = 40.5°`, tighter TIR ring).
    EstarPet100,
    /// 1880s 480 µm Dry-Plate Glass (`n = 1.52`, huge dramatic wide halation halo).
    ThickGlassPlate,
    /// Experimental 180 µm Synthetic Diamond Wafer (`n = 2.42`, razor-tight `θ_c = 24.4°` TIR ring!).
    DiamondWafer,
    /// Amber-dyed 135 µm Redscale base (`n = 1.50`, elevated bulk absorption).
    AmberRedscale,
    /// Hydrogel / Gelatin-Water 200 µm base (`n = 1.333`, wide dreamy `θ_c = 48.6°` aquatic TIR ring!).
    GelatinWater,
    /// 1840s 240 µm Waxed Paper Calotype substrate (`n = 1.44`, warm diffuse absorption).
    WaxedPaperCalotype,
}

impl FilmBaseMaterial {
    /// All selectable film base substrates for the Film Lab UI.
    pub const ALL: [Self; 7] = [
        Self::TriacetateTac125,
        Self::EstarPet100,
        Self::ThickGlassPlate,
        Self::DiamondWafer,
        Self::AmberRedscale,
        Self::GelatinWater,
        Self::WaxedPaperCalotype,
    ];

    /// Human-readable substrate name with physical thickness and refractive index.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TriacetateTac125 => "Triacetate TAC (125 µm · n=1.49)",
            Self::EstarPet100 => "Estar PET Polyester (100 µm · n=1.54)",
            Self::ThickGlassPlate => "1880s Dry-Plate Glass (480 µm · n=1.52)",
            Self::DiamondWafer => "Synthetic Diamond Wafer (180 µm · n=2.42)",
            Self::AmberRedscale => "Amber Redscale Base (135 µm · n=1.50)",
            Self::GelatinWater => "Hydrogel / Water Base (200 µm · n=1.33)",
            Self::WaxedPaperCalotype => "Waxed Paper Calotype (240 µm · n=1.44)",
        }
    }

    /// Applies this substrate's physical thickness, refractive index, and absorption to `stack`.
    pub fn apply_to_stack(self, stack: &mut EmulsionStack) {
        let (thick, n, abs) = match self {
            Self::TriacetateTac125 => (125.0, 1.49, 0.14),
            Self::EstarPet100 => (100.0, 1.54, 0.10),
            Self::ThickGlassPlate => (480.0, 1.52, 0.16),
            Self::DiamondWafer => (180.0, 2.42, 0.04),
            Self::AmberRedscale => (135.0, 1.50, 0.45),
            Self::GelatinWater => (200.0, 1.333, 0.12),
            Self::WaxedPaperCalotype => (240.0, 1.44, 0.65),
        };
        stack.base_thickness_um = thick;
        stack.n_base = n;
        stack.base_absorption_per_mm = abs;
    }
}

/// Physical multi-layer photographic film emulsion and base geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmulsionStack {
    /// Protective top gelatin overcoat thickness in micrometers (`~1.0..=2.0 µm`).
    pub overcoat_um: f32,
    /// Blue-sensitive top silver-halide emulsion layer thickness (`µm`).
    pub blue_layer_um: f32,
    /// Carey-Lea colloidal silver yellow filter thickness (`µm`, `0.0` for monochrome B&W).
    pub yellow_filter_um: f32,
    /// Green-sensitive middle silver-halide emulsion layer thickness (`µm`).
    pub green_layer_um: f32,
    /// Red-sensitive bottom silver-halide emulsion layer thickness (`µm`, directly above base).
    pub red_layer_um: f32,
    /// Clear film base thickness in micrometers (e.g. `125.0 µm` TAC, `100.0 µm` Estar/PET).
    pub base_thickness_um: f32,
    /// Refractive index of the gelatin + silver-halide emulsion (`~1.53`).
    pub n_emulsion: f32,
    /// Refractive index of the film base (`~1.49` TAC, `~1.54` Estar/PET).
    pub n_base: f32,
    /// Clear base bulk linear absorption coefficient in `mm^-1` (`~0.08..=0.60`).
    pub base_absorption_per_mm: f32,
    /// Anti-halation backing at the rear base boundary.
    pub anti_halation_backing: AntiHalationBacking,
    /// Per-layer Mie grain scattering mean-free-path `[R, G, B]` in micrometers.
    /// Shorter mean-free-path increases intra-layer irradiation and wide-angle scattering into the base.
    pub scatter_um: [f32; 3],
}

impl EmulsionStack {
    /// Standard C-41 color negative stack on `125 µm` triacetate (TAC) base with dyed AHU backing.
    pub const fn c41_tac_125(ahu_absorbance: f32, scatter_um: [f32; 3]) -> Self {
        Self {
            overcoat_um: 1.5,
            blue_layer_um: 5.5,
            yellow_filter_um: 1.6,
            green_layer_um: 5.2,
            red_layer_um: 5.0,
            base_thickness_um: 125.0,
            n_emulsion: 1.53,
            n_base: 1.49,
            base_absorption_per_mm: 0.18,
            anti_halation_backing: AntiHalationBacking::DyedBase { absorbance: ahu_absorbance },
            scatter_um,
        }
    }

    /// Standard ECN-2 motion-picture negative stack (`125 µm` TAC base with carbon-black remjet backing).
    pub const fn ecn2_remjet_125(scatter_um: [f32; 3]) -> Self {
        Self {
            overcoat_um: 1.4,
            blue_layer_um: 5.8,
            yellow_filter_um: 1.7,
            green_layer_um: 5.4,
            red_layer_um: 5.2,
            base_thickness_um: 125.0,
            n_emulsion: 1.53,
            n_base: 1.49,
            base_absorption_per_mm: 0.10,
            anti_halation_backing: AntiHalationBacking::Remjet { absorbance: 2.8 },
            scatter_um,
        }
    }

    /// CineStill 800T stack: Vision3-derived `125 µm` TAC base with remjet stripped bare to air.
    pub const fn cinestill_stripped_125() -> Self {
        Self {
            overcoat_um: 1.4,
            blue_layer_um: 5.8,
            yellow_filter_um: 1.7,
            green_layer_um: 5.4,
            red_layer_um: 5.2,
            base_thickness_um: 125.0,
            n_emulsion: 1.53,
            n_base: 1.49,
            base_absorption_per_mm: 0.08,
            anti_halation_backing: AntiHalationBacking::StrippedAir,
            scatter_um: [15.5, 13.0, 10.5],
        }
    }

    /// E-6 reversal slide stack on `120 µm` TAC / Estar base with effective dyed anti-halation undercoat.
    pub const fn e6_slide_120(ahu_absorbance: f32, scatter_um: [f32; 3]) -> Self {
        Self {
            overcoat_um: 1.2,
            blue_layer_um: 4.8,
            yellow_filter_um: 1.6,
            green_layer_um: 4.6,
            red_layer_um: 4.4,
            base_thickness_um: 120.0,
            n_emulsion: 1.53,
            n_base: 1.49,
            base_absorption_per_mm: 0.15,
            anti_halation_backing: AntiHalationBacking::DyedBase { absorbance: ahu_absorbance },
            scatter_um,
        }
    }

    /// Black & White panchromatic stack (`yellow_filter_um = 0.0`) on TAC or Estar base with gray-dyed anti-halation base.
    pub const fn bw_panchromatic(base_thickness_um: f32, n_base: f32, ahu_absorbance: f32, scatter_um: f32) -> Self {
        Self {
            overcoat_um: 1.3,
            blue_layer_um: 4.5,
            yellow_filter_um: 0.0,
            green_layer_um: 4.5,
            red_layer_um: 4.5,
            base_thickness_um,
            n_emulsion: 1.53,
            n_base,
            base_absorption_per_mm: 0.32,
            anti_halation_backing: AntiHalationBacking::DyedBase { absorbance: ahu_absorbance },
            scatter_um: [scatter_um, scatter_um * 0.92, scatter_um * 0.84],
        }
    }

    /// Total thickness of the emulsion layers above the clear film base (`µm`).
    #[inline]
    pub fn total_emulsion_thickness_um(&self) -> f32 {
        self.overcoat_um + self.blue_layer_um + self.yellow_filter_um + self.green_layer_um + self.red_layer_um
    }

    /// Critical angle `θ_c = asin(1 / n_base)` in radians for Total Internal Reflection at a bare base/air interface.
    #[inline]
    pub fn critical_angle_rad(&self) -> f32 {
        (1.0_f32 / self.n_base.max(1.01)).clamp(-1.0, 1.0).asin()
    }

    /// Theoretical single-bounce TIR onset ring radius `2 * base_thickness_um * tan(θ_c)` in micrometers.
    #[inline]
    pub fn theoretical_tir_radius_um(&self) -> f32 {
        2.0 * self.base_thickness_um * self.critical_angle_rad().tan()
    }

    /// Returns a copy of this stack with the anti-halation backing stripped to bare air when `strip == true`.
    #[inline]
    pub fn with_strip_remjet(&self, strip: bool) -> Self {
        let mut s = *self;
        if strip {
            s.anti_halation_backing = AntiHalationBacking::StrippedAir;
            s.base_absorption_per_mm = s.base_absorption_per_mm.min(0.10);
        }
        s
    }

    /// True when this stack represents a single panchromatic B&W emulsion (no yellow filter layer).
    #[inline]
    pub fn is_panchromatic_bw(&self) -> bool {
        self.yellow_filter_um <= 0.01
    }
}

/// Ray-traced physical point-spread and halation profile of a photographic emulsion stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmulsionPsf {
    /// Radial sample centers in micrometers (`0..=max_radius_um`, length [`HALATION_PROFILE_BINS`]).
    pub radii_um: Vec<f32>,
    /// 2D radial halation point-spread intensity `[R, G, B]` in `mm^-2` at each radial bin.
    /// Integrating `radial_rgb[i][c] * 2π * r_mm * dr_mm` yields the physical halation energy within `max_radius_um`.
    pub radial_rgb: Vec<[f32; 3]>,
    /// Annular halation energy density `[R, G, B]` per radial micrometer (`dE / dr`, `µm^-1`).
    pub annular_rgb: Vec<[f32; 3]>,
    /// Total fraction of incident light energy returned as rear-base halation per channel `[R, G, B]`.
    pub integrated_halation_rgb: [f32; 3],
    /// Measured peak radius of the red-channel TIR halation ring in micrometers.
    pub tir_peak_radius_um: f32,
    /// Analytical single-bounce base TIR onset radius `2 * d_base * tan(θ_c)` in micrometers.
    pub theoretical_tir_radius_um: f32,
    /// Physical intra-layer Mie irradiation Gaussian sigma `[R, G, B]` in micrometers.
    pub irradiation_sigma_um: [f32; 3],
    /// Maximum radial distance sampled in micrometers (`600.0 µm`).
    pub max_radius_um: f32,
}

/// Deterministic fast SplitMix64 PRNG for repeatable, noise-controlled stratified Monte-Carlo ray tracing.
#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact unpolarized dielectric Fresnel reflectance `R(cos_i, n1 -> n2)`.
///
/// Returns `1.0` automatically upon Total Internal Reflection (`n1 * sin_i >= n2`).
#[inline]
pub fn fresnel_unpolarized(cos_i: f64, n1: f64, n2: f64) -> f64 {
    let ci = cos_i.abs().clamp(0.0, 1.0);
    let sin_i_sq = (1.0 - ci * ci).max(0.0);
    let eta = n1 / n2;
    let sin_t_sq = eta * eta * sin_i_sq;
    if sin_t_sq >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - sin_t_sq).sqrt();
    let rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct);
    let rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci);
    0.5 * (rs * rs + rp * rp)
}

/// Refracts a unit direction `(dx, dy, dz)` across a horizontal z-normal interface from `n1` to `n2`.
///
/// Returns `None` on Total Internal Reflection.
#[inline]
fn refract_z(dx: f64, dy: f64, dz: f64, n1: f64, n2: f64) -> Option<(f64, f64, f64)> {
    let eta = n1 / n2;
    let sin_i_sq = (dx * dx + dy * dy).max(0.0);
    let sin_t_sq = eta * eta * sin_i_sq;
    if sin_t_sq >= 1.0 {
        return None;
    }
    let sign_z = if dz >= 0.0 { 1.0 } else { -1.0 };
    let new_dz = sign_z * (1.0 - sin_t_sq).sqrt();
    Some((dx * eta, dy * eta, new_dz))
}

/// Samples a new 3D unit direction scattered from `(dx, dy, dz)` via the Henyey-Greenstein phase function.
#[inline]
fn scatter_henyey_greenstein(dx: f64, dy: f64, dz: f64, g: f64, u1: f64, u2: f64) -> (f64, f64, f64) {
    let cos_theta = if g.abs() < 1e-4 {
        1.0 - 2.0 * u1
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;

    // Build right-handed orthonormal basis `(t1, t2, w)` around `w = (dx, dy, dz)`.
    let (ux, uy, uz) = if dz.abs() < 0.9 { (0.0, 0.0, 1.0) } else { (1.0, 0.0, 0.0) };
    let t1x = uy * dz - uz * dy;
    let t1y = uz * dx - ux * dz;
    let t1z = ux * dy - uy * dx;
    let t1_len = (t1x * t1x + t1y * t1y + t1z * t1z).sqrt().max(1e-12);
    let (t1x, t1y, t1z) = (t1x / t1_len, t1y / t1_len, t1z / t1_len);
    let t2x = dy * t1z - dz * t1y;
    let t2y = dz * t1x - dx * t1z;
    let t2z = dx * t1y - dy * t1x;

    let st_cp = sin_theta * phi.cos();
    let st_sp = sin_theta * phi.sin();
    let nx = st_cp * t1x + st_sp * t2x + cos_theta * dx;
    let ny = st_cp * t1y + st_sp * t2y + cos_theta * dy;
    let nz = st_cp * t1z + st_sp * t2z + cos_theta * dz;
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    (nx / len, ny / len, nz / len)
}

/// Layer geometry boundaries and optical coefficients for a single color channel (`0=R, 1=G, 2=B`).
struct ChannelLayerTable {
    /// Cumulative layer z-bottom boundaries `[overcoat, blue, yellow, green, red]` in `µm`.
    z_bounds: [f64; 5],
    /// Beer-Lambert absorption coefficient `µm^-1` per layer.
    alpha_abs: [f64; 5],
    /// Mie scattering coefficient `µm^-1` per layer (`1 / scatter_um` inside AgX layers).
    alpha_scat: [f64; 5],
    /// Whether this layer records latent-image exposure for the traced channel.
    is_sensitive: [bool; 5],
    /// Henyey-Greenstein scattering anisotropy `g` for this wavelength band.
    hg_g: f64,
}

impl ChannelLayerTable {
    fn for_channel(stack: &EmulsionStack, ch: usize) -> Self {
        let z0 = stack.overcoat_um.max(0.0) as f64;
        let z1 = z0 + stack.blue_layer_um.max(0.0) as f64;
        let z2 = z1 + stack.yellow_filter_um.max(0.0) as f64;
        let z3 = z2 + stack.green_layer_um.max(0.0) as f64;
        let z4 = z3 + stack.red_layer_um.max(0.0) as f64;

        let inv_s = |um: f32| -> f64 { 1.0 / (um.max(2.0) as f64) };
        let scat_ch = inv_s(stack.scatter_um[ch]);

        if stack.is_panchromatic_bw() {
            // Single panchromatic emulsion (no yellow filter); shorter wavelengths scatter slightly more.
            let abs_agx = match ch {
                0 => 0.085,
                1 => 0.105,
                _ => 0.130,
            };
            return Self {
                z_bounds: [z0, z1, z2, z3, z4],
                alpha_abs: [0.001, abs_agx, 0.0, abs_agx, abs_agx],
                alpha_scat: [0.002, scat_ch, 0.0, scat_ch, scat_ch],
                is_sensitive: [false, true, false, true, true],
                hg_g: match ch {
                    0 => 0.34,
                    1 => 0.38,
                    _ => 0.42,
                },
            };
        }

        // Standard tri-pack color film: Blue (top) -> Carey-Lea Yellow Filter -> Green -> Red (bottom, adjacent to base).
        match ch {
            0 => Self {
                // Red channel (~620-655 nm): passes cleanly through B, Y, G with mild Mie scatter;
                // partially absorbed in R going down, strongly re-absorbed in R first upon returning from base!
                z_bounds: [z0, z1, z2, z3, z4],
                alpha_abs: [0.0005, 0.004, 0.008, 0.010, 0.105],
                alpha_scat: [0.002, scat_ch * 0.75, 0.015, scat_ch * 0.85, scat_ch * 1.15],
                is_sensitive: [false, false, false, false, true],
                hg_g: 0.32,
            },
            1 => Self {
                // Green channel (~545 nm): passes B and Y, strongly absorbed in G, partially absorbed/scattered in R.
                z_bounds: [z0, z1, z2, z3, z4],
                alpha_abs: [0.0005, 0.010, 0.035, 0.190, 0.075],
                alpha_scat: [0.002, scat_ch * 0.90, 0.020, scat_ch * 1.10, scat_ch * 0.90],
                is_sensitive: [false, false, false, true, false],
                hg_g: 0.38,
            },
            _ => Self {
                // Blue channel (~455 nm): strongly absorbed in B and heavily blocked by Carey-Lea yellow filter!
                z_bounds: [z0, z1, z2, z3, z4],
                alpha_abs: [0.001, 0.250, 1.500, 0.140, 0.130],
                alpha_scat: [0.003, scat_ch * 1.15, 0.030, scat_ch * 0.95, scat_ch * 0.85],
                is_sensitive: [false, true, false, false, false],
                hg_g: 0.44,
            },
        }
    }

    #[inline]
    fn layer_index(&self, z: f64, dz: f64) -> Option<usize> {
        let eps = 1e-9;
        let z_probe = if dz >= 0.0 { z + eps } else { z - eps };
        if z_probe < 0.0 || z_probe >= self.z_bounds[4] {
            return None;
        }
        for i in 0..5 {
            let z_lo = if i == 0 { 0.0 } else { self.z_bounds[i - 1] };
            let z_hi = self.z_bounds[i];
            if z_hi > z_lo && z_probe >= z_lo && z_probe <= z_hi {
                return Some(i);
            }
        }
        None
    }
}

/// Traces stratified 3D Monte-Carlo photon bundles through [`EmulsionStack`] to compute the
/// physical radial halation profile, Total Internal Reflection ring peak, and intra-layer
/// Mie irradiation blur.
///
/// Deterministic (seeded per channel with stratified pupil sampling) and executes in ~1–2 ms.
pub fn trace_emulsion_psf(stack: &EmulsionStack) -> EmulsionPsf {
    trace_emulsion_psf_rays(stack, 14_000)
}

/// Stratified 3D Monte-Carlo emulsion ray tracer with configurable ray count per channel
/// (e.g. `1_800` for sub-millisecond live Film Lab slider dragging, `14_000` for final quality).
pub fn trace_emulsion_psf_rays(stack: &EmulsionStack, rays_per_channel: usize) -> EmulsionPsf {
    let rays_per_channel = rays_per_channel.clamp(256, 64_000);
    const MAX_STEPS: usize = 36;
    const MAX_BASE_BOUNCES: usize = 3;
    // Realistic taking-lens exit cone half-angle (~f/2.2 cone = 13 deg).
    const CONE_HALF_ANGLE_RAD: f64 = 13.0 * PI / 180.0;

    let max_r = HALATION_MAX_RADIUS_UM as f64;
    let dr = max_r / (HALATION_PROFILE_BINS as f64);
    let n_emul = stack.n_emulsion.max(1.01) as f64;
    let n_base = stack.n_base.max(1.01) as f64;
    let base_um = stack.base_thickness_um.max(1.0) as f64;
    let base_abs_per_um = (stack.base_absorption_per_mm.max(0.0) as f64) * 1e-3;
    let cos_cone_min = CONE_HALF_ANGLE_RAD.cos();

    let mut bin_energy = [[0.0_f64; 3]; HALATION_PROFILE_BINS];
    let mut integrated_halation = [0.0_f64; 3];
    let mut irradiation_sigma = [0.0_f32; 3];

    for ch in 0..3 {
        let table = ChannelLayerTable::for_channel(stack, ch);
        let z_emul_bottom = table.z_bounds[4];
        let mut rng = SplitMix64::new(0xE121_5F11_0000_0001_u64 ^ ((ch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));

        let mut direct_e_sum = 0.0_f64;
        let mut direct_r2_sum = 0.0_f64;
        let mut halation_e_sum = 0.0_f64;

        for ray_idx in 0..rays_per_channel {
            // Stratified polar angle within the lens exit cone + golden-ratio azimuth.
            let strata_u = ((ray_idx as f64) + rng.next_f64()) / (rays_per_channel as f64);
            let cos_in = 1.0 - strata_u * (1.0 - cos_cone_min);
            let sin_in = (1.0 - cos_in * cos_in).max(0.0).sqrt();
            let phi_in = 2.0 * PI * (((ray_idx as f64) * 0.618_033_988_75 + 0.1 * rng.next_f64()) % 1.0);

            let dx_air = sin_in * phi_in.cos();
            let dy_air = sin_in * phi_in.sin();
            let dz_air = cos_in;

            // Fresnel transmission entering top overcoat from air (`n = 1.0 -> n_emul`).
            let r_top = fresnel_unpolarized(dz_air, 1.0, n_emul);
            let Some((mut dx, mut dy, mut dz)) = refract_z(dx_air, dy_air, dz_air, 1.0, n_emul) else {
                continue;
            };
            let mut x = 0.0_f64;
            let mut y = 0.0_f64;
            let mut z = 0.0_f64;
            let mut weight = 1.0 - r_top;
            let mut is_halation = false;
            let mut base_bounces = 0usize;

            for _ in 0..MAX_STEPS {
                if weight < 1e-6 {
                    break;
                }

                // Check if exiting the top overcoat interface back to air.
                if z <= 1e-9 && dz < 0.0 {
                    let r_exit = fresnel_unpolarized(dz, n_emul, 1.0);
                    if r_exit < 0.02 || base_bounces >= MAX_BASE_BOUNCES {
                        break;
                    }
                    weight *= r_exit;
                    dz = -dz;
                    z = 1e-8;
                    continue;
                }

                // Check if reaching the emulsion/base boundary heading downward.
                if z >= z_emul_bottom - 1e-9 && dz > 0.0 {
                    if base_bounces >= MAX_BASE_BOUNCES {
                        break;
                    }
                    base_bounces += 1;

                    let r_eb = fresnel_unpolarized(dz, n_emul, n_base);
                    let Some((bx, by, bz)) = refract_z(dx, dy, dz, n_emul, n_base) else {
                        // Steep-angle TIR at emulsion/base boundary stays inside emulsion (not rear-base halation).
                        weight *= r_eb;
                        dz = -dz;
                        z = z_emul_bottom - 1e-8;
                        continue;
                    };

                    weight *= 1.0 - r_eb;
                    if weight < 1e-6 || bz.abs() < 1e-4 {
                        break;
                    }

                    // Propagate downward through clear film base to rear surface.
                    let dist_down = base_um / bz;
                    x += bx * dist_down;
                    y += by * dist_down;
                    weight *= (-base_abs_per_um * dist_down).exp();

                    // Rear base boundary interaction (Fresnel + TIR + anti-halation backing).
                    let r_rear = match stack.anti_halation_backing {
                        AntiHalationBacking::StrippedAir => fresnel_unpolarized(bz, n_base, 1.0),
                        AntiHalationBacking::DyedBase { absorbance } => {
                            let ahu_factor = 10.0_f64.powf(-(absorbance.max(0.0) as f64));
                            fresnel_unpolarized(bz, n_base, 1.0) * ahu_factor
                        }
                        AntiHalationBacking::Remjet { absorbance } => {
                            // Carbon-black remjet is index-matched to the TAC base (eliminating the air-TIR jump)
                            // and absorbs transmitted light according to its optical density.
                            let remjet_atten = 10.0_f64.powf(-(absorbance.max(0.0) as f64));
                            let r_match = fresnel_unpolarized(bz, n_base, 1.52).max(0.015);
                            r_match * remjet_atten
                        }
                        AntiHalationBacking::Mirror { reflectance } => {
                            // Specular metallic mirror coated directly behind the clear base: reflects
                            // even steep/normal-incidence rays straight back into the emulsion!
                            f64::from(reflectance.clamp(0.0, 1.0))
                        }
                    };
                    weight *= r_rear;
                    if weight < 1e-6 {
                        break;
                    }

                    // Reflect upward through clear film base back to bottom of Red layer.
                    let dist_up = dist_down;
                    x += bx * dist_up;
                    y += by * dist_up;
                    weight *= (-base_abs_per_um * dist_up).exp();

                    // Refract back from clear base (`n_base`) into emulsion (`n_emul`).
                    let r_be = fresnel_unpolarized(bz, n_base, n_emul);
                    let Some((ex, ey, ez)) = refract_z(bx, by, -bz, n_base, n_emul) else {
                        break;
                    };
                    weight *= 1.0 - r_be;
                    dx = ex;
                    dy = ey;
                    dz = ez;
                    z = z_emul_bottom - 1e-8;
                    is_halation = true;
                    continue;
                }

                // Inside emulsion layers: find current layer and march to either boundary or Mie scatter event.
                let Some(layer) = table.layer_index(z, dz) else {
                    break;
                };
                let z_lo = if layer == 0 { 0.0 } else { table.z_bounds[layer - 1] };
                let z_hi = table.z_bounds[layer];

                let dist_to_bound = if dz > 1e-6 {
                    (z_hi - z) / dz
                } else if dz < -1e-6 {
                    (z_lo - z) / dz
                } else {
                    // Grazing lateral step inside layer
                    10.0
                }
                .max(0.0);

                let a_scat = table.alpha_scat[layer];
                let dist_to_scat = if a_scat > 1e-6 { -rng.next_f64().ln() / a_scat } else { f64::INFINITY };

                let did_scatter = dist_to_scat < dist_to_bound;
                let step = if did_scatter { dist_to_scat } else { dist_to_bound };

                // Midpoint radial position for absorbed energy deposition.
                let mid_x = x + 0.5 * dx * step;
                let mid_y = y + 0.5 * dy * step;

                let a_abs = table.alpha_abs[layer];
                let trans = (-a_abs * step).exp();
                let absorbed = weight * (1.0 - trans);
                weight *= trans;

                if table.is_sensitive[layer] && absorbed > 0.0 {
                    if is_halation {
                        halation_e_sum += absorbed;
                        let r = mid_x.hypot(mid_y);
                        if r < max_r {
                            let bin = ((r / dr) as usize).min(HALATION_PROFILE_BINS - 1);
                            bin_energy[bin][ch] += absorbed;
                        }
                    } else {
                        direct_e_sum += absorbed;
                        direct_r2_sum += absorbed * (mid_x * mid_x + mid_y * mid_y);
                    }
                }

                x += dx * step;
                y += dy * step;
                z = (z + dz * step).clamp(0.0, z_emul_bottom);

                if did_scatter {
                    let (nx, ny, nz) =
                        scatter_henyey_greenstein(dx, dy, dz, table.hg_g, rng.next_f64(), rng.next_f64());
                    dx = nx;
                    dy = ny;
                    dz = nz;
                }
            }
        }

        let inv_rays = 1.0 / (rays_per_channel as f64);
        // Normalize halation energy relative to direct sensitive-layer absorption (physical relative flare ratio)
        // clamped gently to incident ray energy so values are well-calibrated physical fractions.
        let direct_frac = (direct_e_sum * inv_rays).max(1e-4);
        let halation_frac = halation_e_sum * inv_rays;
        integrated_halation[ch] = halation_frac / (direct_frac + halation_frac);

        // RMS radial spread for 2D symmetric Gaussian: `E[r^2] = 2 * sigma^2`.
        let sigma_um = (direct_r2_sum / (2.0 * direct_e_sum.max(1e-9))).sqrt();
        irradiation_sigma[ch] = sigma_um.clamp(0.5, 45.0) as f32;

        // Convert raw bin energy into normalized radial profile scaled consistently with `integrated_halation[ch]`.
        let scale_to_rel = inv_rays / (direct_frac + halation_frac);
        for bin in &mut bin_energy {
            bin[ch] *= scale_to_rel;
        }
    }

    // Build radial sample centers, 2D PSF surface density (`mm^-2`), and annular energy density (`µm^-1`).
    let mut radii_um = Vec::with_capacity(HALATION_PROFILE_BINS);
    let mut radial_rgb = Vec::with_capacity(HALATION_PROFILE_BINS);
    let mut annular_rgb = Vec::with_capacity(HALATION_PROFILE_BINS);

    for (i, e_bin) in bin_energy.iter().enumerate() {
        let r0 = (i as f64) * dr;
        let r1 = ((i + 1) as f64) * dr;
        let r_mid = 0.5 * (r0 + r1);
        radii_um.push(r_mid as f32);

        // Annular area in mm^2: `π * (r1^2 - r0^2) * 1e-6`.
        let area_mm2 = PI * (r1 * r1 - r0 * r0) * 1e-6;
        radial_rgb.push([(e_bin[0] / area_mm2) as f32, (e_bin[1] / area_mm2) as f32, (e_bin[2] / area_mm2) as f32]);
        annular_rgb.push([(e_bin[0] / dr) as f32, (e_bin[1] / dr) as f32, (e_bin[2] / dr) as f32]);
    }

    // Detect the physical red-channel TIR ring peak radius in micrometers.
    // For StrippedAir / DyedBase, search in the TIR outer zone (`r >= 0.45 * theoretical_tir_radius_um`)
    // so small sub-critical normal-incidence scatter near `r = 0` never masks the TIR Fresnel discontinuity.
    let theoretical_tir = stack.theoretical_tir_radius_um();
    let min_tir_search_r = (theoretical_tir * 0.45).min(max_r as f32 * 0.5);
    let mut best_r = theoretical_tir;
    let mut best_val = -1.0_f32;
    for (i, &r) in radii_um.iter().enumerate() {
        if r >= min_tir_search_r && radial_rgb[i][0] > best_val {
            best_val = radial_rgb[i][0];
            best_r = r;
        }
    }

    EmulsionPsf {
        radii_um,
        radial_rgb,
        annular_rgb,
        integrated_halation_rgb: [
            integrated_halation[0] as f32,
            integrated_halation[1] as f32,
            integrated_halation[2] as f32,
        ],
        tir_peak_radius_um: best_r,
        theoretical_tir_radius_um: theoretical_tir,
        irradiation_sigma_um: irradiation_sigma,
        max_radius_um: HALATION_MAX_RADIUS_UM,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresnel_exhibits_exact_total_internal_reflection_at_critical_angle() {
        let n_base = 1.49_f64;
        let theta_c = (1.0 / n_base).asin();
        // Normal incidence: ((1.49 - 1)/(1.49 + 1))^2 ≈ 0.0387
        let r0 = fresnel_unpolarized(1.0, n_base, 1.0);
        assert!((r0 - 0.0387).abs() < 1e-3, "normal reflectance = {r0}");
        // Just below critical angle -> < 1.0
        assert!(fresnel_unpolarized((theta_c - 0.02).cos(), n_base, 1.0) < 1.0);
        // At and beyond critical angle -> exact 1.0 (TIR)
        assert_eq!(fresnel_unpolarized((theta_c + 0.001).cos(), n_base, 1.0), 1.0);
        assert_eq!(fresnel_unpolarized(0.2, n_base, 1.0), 1.0);
    }

    #[test]
    fn stripped_remjet_produces_dramatic_red_tir_halation_ring() {
        let vision3 = EmulsionStack::ecn2_remjet_125([15.5, 13.0, 10.5]);
        let cinestill = EmulsionStack::cinestill_stripped_125();
        let stripped_v3 = vision3.with_strip_remjet(true);

        let psf_v3 = trace_emulsion_psf(&vision3);
        let psf_cs = trace_emulsion_psf(&cinestill);
        let psf_sv3 = trace_emulsion_psf(&stripped_v3);

        // Stripped remjet dramatically amplifies red halation (> 20x Vision3 with remjet).
        assert!(
            psf_cs.integrated_halation_rgb[0] > psf_v3.integrated_halation_rgb[0] * 20.0,
            "cinestill R={} vs vision3 R={}",
            psf_cs.integrated_halation_rgb[0],
            psf_v3.integrated_halation_rgb[0]
        );
        assert!(
            psf_sv3.integrated_halation_rgb[0] > psf_v3.integrated_halation_rgb[0] * 20.0,
            "stripped v3 R={} vs vision3 R={}",
            psf_sv3.integrated_halation_rgb[0],
            psf_v3.integrated_halation_rgb[0]
        );

        // Red >> Green >> Blue halation due to red-layer proximity to base + Carey-Lea yellow filter.
        assert!(
            psf_cs.integrated_halation_rgb[0] > psf_cs.integrated_halation_rgb[1] * 2.5,
            "R={} should >> G={}",
            psf_cs.integrated_halation_rgb[0],
            psf_cs.integrated_halation_rgb[1]
        );
        assert!(
            psf_cs.integrated_halation_rgb[1] > psf_cs.integrated_halation_rgb[2] * 5.0,
            "G={} should >> B={}",
            psf_cs.integrated_halation_rgb[1],
            psf_cs.integrated_halation_rgb[2]
        );

        // Physical TIR peak ring radius lies right around `2 * 125 µm * tan(42.15°) ≈ 226 µm` (+ emulsion lateral offset).
        let r_theor = cinestill.theoretical_tir_radius_um();
        assert!(
            psf_cs.tir_peak_radius_um >= r_theor * 0.90 && psf_cs.tir_peak_radius_um <= r_theor * 1.45,
            "TIR peak {} µm outside expected window around theoretical {} µm",
            psf_cs.tir_peak_radius_um,
            r_theor
        );

        // All bins finite and non-negative.
        for rgb in &psf_cs.radial_rgb {
            for &v in rgb {
                assert!(v.is_finite() && v >= 0.0);
            }
        }
    }
}
