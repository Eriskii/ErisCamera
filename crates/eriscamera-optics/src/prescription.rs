//! Lens prescription metadata, aberration/perspective overrides, paraxial optical analysis,
//! and exact real-ray focus solver.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::field::{FieldKind, OpticalField};
use crate::glass::{Glass, LAMBDA_D_NM};
use crate::surface::{IrisShape, OpticalSurface, SurfaceKind};
use crate::trace::{PreparedLens, Ray3};

/// Full-frame 36x24 mm sensor half-diagonal in millimeters (`sqrt(18^2 + 12^2)`).
pub const FULL_FRAME_HALF_DIAG_MM: f64 = 21.633_307_652_783_937;

/// Subjective / photometric rendering traits complementing the physical ray-traced PSF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensCharacter {
    /// Veiling glare / low-frequency flare lift (0.0 = modern multi-coated, ~0.08 = vintage uncoated).
    pub veiling_glare: f32,
    /// Local micro-contrast multiplier (1.0 = neutral, > 1.0 = snappy modern contrast).
    pub micro_contrast: f32,
    /// Subtle optical glass/coating white-balance transmission tint `[r, g, b]` around `[1.0, 1.0, 1.0]`.
    pub color_cast_rgb: [f32; 3],
    /// Highlight shoulder smoothness (0.0 = linear, 1.0 = creamy vintage rolloff).
    pub highlight_rolloff: f32,
    /// Short editorial note describing bokeh & swirl character.
    pub swirl_note: String,
}

/// Lab aberration overrides added on top of real ray-traced lens aberrations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AberrationOverrides {
    /// Spherical aberration perturbation (`-2.0..=2.0`, default `0.0`).
    pub spherical: f32,
    /// Off-axis coma flare perturbation (`-2.0..=2.0`, default `0.0`).
    pub coma: f32,
    /// Off-axis sagittal/tangential astigmatism perturbation (`-2.0..=2.0`, default `0.0`).
    pub astigmatism: f32,
    /// Longitudinal chromatic aberration (LoCA) perturbation (`-2.0..=2.0`, default `0.0`).
    pub loca: f32,
    /// Lateral chromatic aberration (radial R/B magnification shift, `-2.0..=2.0`, default `0.0`).
    pub lateral_ca: f32,
    /// Petzval field curvature (defocus shift vs field radius squared, `-2.0..=2.0`, default `0.0`).
    pub field_curvature: f32,
    /// Off-axis cat's-eye pupil vignetting multiplier (`0.0..=2.0`, default `1.0` = neutral).
    pub cats_eye_boost: f32,
}

impl Default for AberrationOverrides {
    fn default() -> Self {
        Self {
            spherical: 0.0,
            coma: 0.0,
            astigmatism: 0.0,
            loca: 0.0,
            lateral_ca: 0.0,
            field_curvature: 0.0,
            cats_eye_boost: 1.0,
        }
    }
}

impl AberrationOverrides {
    /// Returns `true` when every override is at its neutral physical value.
    pub fn is_neutral(&self) -> bool {
        self.spherical.abs() < 1e-6
            && self.coma.abs() < 1e-6
            && self.astigmatism.abs() < 1e-6
            && self.loca.abs() < 1e-6
            && self.lateral_ca.abs() < 1e-6
            && self.field_curvature.abs() < 1e-6
            && (self.cats_eye_boost - 1.0).abs() < 1e-6
    }
}

/// Perspective projection geometry mode for the optical system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PerspectiveMode {
    /// Standard camera perspective (distant objects appear smaller).
    #[default]
    Entocentric,
    /// Object-space telecentric projection (constant magnification with distance).
    Telecentric,
    /// Hypercentric / pericentric inverted perspective (distant objects appear larger).
    Hypercentric,
}

/// High-level catalog browsing category for visual lens pickers and CLI filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LensCategory {
    /// Classic precision photographic primes (Planar, Summilux, Distagon, Biogon, APO, L-series).
    Classic,
    /// Historic character, swirly, bubble-bokeh, and radioactive thoriated glass lenses.
    Vintage,
    /// Extreme fast-aperture legends (`f/0.7` to `f/1.2`).
    UltraFast,
    /// Experimental Optical Lab presets (black holes, pure cheese, metamaterial, hypercentric).
    ExoticLab,
    /// User-created `.erislens` or imported `.zmx` / `.dat` prescriptions.
    Custom,
}

impl LensCategory {
    /// Short UI tab label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Classic => "Classic",
            Self::Vintage => "Vintage",
            Self::UltraFast => "Ultra-Fast",
            Self::ExoticLab => "Exotic Lab",
            Self::Custom => "Custom",
        }
    }
}

/// Complete physical prescription and metadata for a photographic or experimental lab camera lens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensPrescription {
    /// Unique stable identifier (e.g. `"zeiss-planar-50"`).
    pub id: String,
    /// Brand display label (e.g. `"ZEISS"`).
    pub brand: String,
    /// Compact badge label (e.g. `"PLANAR 50"`).
    pub short_name: String,
    /// Full catalog name (e.g. `"Carl Zeiss Planar T* 50mm f/1.4"`).
    pub full_name: String,
    /// Short subtitle (e.g. `"50MM · T*"`).
    pub subtitle: String,
    /// Historical/optical formula description.
    pub formula_note: String,
    /// Total number of glass lens elements.
    pub elements: u32,
    /// Total number of optical groups (counting cemented elements as one group).
    pub groups: u32,
    /// Nominal advertised focal length in millimeters.
    pub nominal_focal_mm: f64,
    /// Widest f-number (e.g. `1.4` for f/1.4).
    pub max_aperture: f64,
    /// Closest mechanical focus distance in meters.
    pub min_focus_m: f64,
    /// Target sensor half-diagonal in millimeters (21.633 mm for Full Frame 36x24 mm).
    pub sensor_half_diag_mm: f64,
    /// Detented aperture f-stop scale (e.g. `[1.4, 2.0, 2.8, 4.0, 5.6, 8.0]`).
    pub aperture_stops: Vec<f32>,
    /// Iris diaphragm blade count and roundness.
    pub iris: IrisShape,
    /// Sequential optical surfaces from front vertex (`z = 0`) to rear element.
    /// The final surface's `thickness_mm` stores the nominal infinity back focal length (BFL).
    pub surfaces: Vec<OpticalSurface>,
    /// Photometric and coating character parameters.
    pub character: LensCharacter,
    /// Lab aberration overrides (neutral by default).
    #[serde(default)]
    pub aberrations: AberrationOverrides,
    /// Perspective projection mode (entocentric by default).
    #[serde(default)]
    pub perspective_mode: PerspectiveMode,
    /// Hypercentric inverted-perspective strength in `0.0..=1.0` (`0.0` by default).
    #[serde(default)]
    pub hypercentric_strength: f32,
    /// Optional manual entrance pupil diameter override in millimeters (e.g. `1.0..=500.0`).
    #[serde(default)]
    pub entrance_pupil_override_mm: Option<f64>,
    /// Allows shooting f-stops faster than physical `max_aperture` (down to `f/0.05`).
    #[serde(default)]
    pub allow_unconstrained_aperture: bool,
}

/// First-order paraxial optical properties computed at the Fraunhofer d-line (587.56 nm).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParaxialAnalysis {
    /// Effective focal length (mm).
    pub efl_mm: f64,
    /// Paraxial infinity back focal length from rear surface vertex to image plane (mm).
    pub bfl_mm: f64,
    /// Total optical track from front surface vertex to paraxial infinity image plane (mm).
    pub total_track_mm: f64,
    /// Axial position of the entrance pupil relative to front surface vertex `z = 0` (mm).
    pub entrance_pupil_z_mm: f64,
    /// Full-open entrance pupil semi-diameter `EFL / (2 * max_aperture)` (mm).
    pub entrance_pupil_radius_mm: f64,
    /// Axial position of the exit pupil relative to front surface vertex `z = 0` (mm).
    pub exit_pupil_z_mm: f64,
    /// Full-open exit pupil semi-diameter (mm).
    pub exit_pupil_radius_mm: f64,
    /// Mechanical aperture stop semi-diameter required to achieve `max_aperture` (mm).
    pub stop_radius_full_mm: f64,
}

/// Resolved physical tracing and extent-scaling aperture parameters for a requested shooting `f_stop`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ApertureTraceParams {
    pub eff_f: f64,
    pub eff_r_ep: f64,
    pub trace_r_ep: f64,
    pub stop_radius: f64,
    pub open_fraction: f64,
    pub extent_scale: f64,
}

impl LensPrescription {
    /// Returns the index of the aperture `Stop` surface, if present.
    pub fn stop_index(&self) -> Option<usize> {
        self.surfaces.iter().position(|s| matches!(s.kind, SurfaceKind::Stop))
    }

    /// Returns the axial vertex `z` coordinate (mm) for every surface (`z[0] = 0.0`).
    pub fn surface_z_positions(&self) -> Vec<f64> {
        let mut z = Vec::with_capacity(self.surfaces.len());
        let mut cur = 0.0;
        for s in &self.surfaces {
            z.push(cur);
            cur += s.thickness_mm;
        }
        z
    }

    /// Axial vertex coordinate (mm) of the rear-most optical surface.
    pub fn last_surface_z_mm(&self) -> f64 {
        if self.surfaces.len() <= 1 {
            return 0.0;
        }
        self.surfaces[..self.surfaces.len() - 1].iter().map(|s| s.thickness_mm).sum()
    }

    /// Safe axial start coordinate `z_start <= -50.0` (mm) for collimated rays from infinity,
    /// guaranteed to sit well ahead of any deeply concave front surface rim.
    pub(crate) fn infinity_ray_z_start_mm(&self) -> f64 {
        let front_min_z =
            self.surfaces.first().map_or(0.0, |s| s.kind.sag(s.semi_diameter_mm.abs()).unwrap_or(0.0).min(0.0));
        if front_min_z < -30.0 { (front_min_z - 25.0).min(-50.0) } else { -50.0 }
    }

    /// Resolves the effective f-number for `requested_f`, honoring `allow_unconstrained_aperture`.
    pub fn effective_f_stop(&self, requested_f: f64) -> f64 {
        let req = if requested_f.is_finite() { requested_f } else { self.max_aperture.max(0.05) };
        if self.allow_unconstrained_aperture { req.clamp(0.05, 64.0) } else { req.max(self.max_aperture.max(0.05)) }
    }

    /// Resolves the effective entrance pupil semi-diameter (mm) for `f_stop`, honoring
    /// `entrance_pupil_override_mm` (specified as entrance pupil diameter in mm).
    pub fn effective_ep_radius_mm(&self, paraxial: &ParaxialAnalysis, f_stop: f64) -> f64 {
        if let Some(diam) = self.entrance_pupil_override_mm.filter(|d| d.is_finite()) {
            diam.clamp(0.5, 1000.0) * 0.5
        } else {
            paraxial.efl_mm.abs() / (2.0 * self.effective_f_stop(f_stop))
        }
    }

    /// Computes consistent physical ray-tracing pupil radius, stop opening, iris blade engagement,
    /// and impossible-aperture / giant-pupil PSF extent scaling.
    pub(crate) fn aperture_trace_params(&self, paraxial: &ParaxialAnalysis, f_stop: f64) -> ApertureTraceParams {
        let eff_f = self.effective_f_stop(f_stop);
        let eff_r_ep = self.effective_ep_radius_mm(paraxial, eff_f).max(0.05);
        let max_physical_ep = (paraxial.efl_mm.abs() / (2.0 * self.max_aperture.max(0.55))).max(1.0) * 1.15;
        let trace_r_ep = eff_r_ep.min(max_physical_ep).max(0.05);
        let extent_scale = (eff_r_ep / trace_r_ep).clamp(0.05, 16.0);

        let stop_semi_cap =
            self.stop_index().map_or(f64::INFINITY, |idx| self.surfaces[idx].semi_diameter_mm.max(0.05));

        let raw_stop_r = if self.entrance_pupil_override_mm.is_some()
            || (self.allow_unconstrained_aperture && eff_f < self.max_aperture.max(0.05))
        {
            paraxial.stop_radius_full_mm * (trace_r_ep / paraxial.entrance_pupil_radius_mm.max(1e-6))
        } else {
            paraxial.stop_radius_full_mm * (self.max_aperture.max(0.05) / eff_f)
        };
        let stop_radius = raw_stop_r.min(stop_semi_cap).max(0.01);

        let is_wider_than_physical = (self.allow_unconstrained_aperture
            && (eff_f < self.max_aperture.max(0.05) || eff_f < 0.55))
            || (self.entrance_pupil_override_mm.is_some() && eff_r_ep >= paraxial.entrance_pupil_radius_mm);
        let open_fraction = if is_wider_than_physical {
            1.0
        } else {
            (stop_radius / paraxial.stop_radius_full_mm.max(1e-6)).clamp(0.0, 1.0)
        };

        ApertureTraceParams { eff_f, eff_r_ep, trace_r_ep, stop_radius, open_fraction, extent_scale }
    }

    /// Recomputes `self.elements` (glass elements) and `self.groups` (air-separated groups)
    /// directly from `self.surfaces`.
    pub fn recompute_element_counts(&mut self) {
        let mut elements = 0u32;
        let mut groups = 0u32;
        let mut in_glass = false;
        for surf in &self.surfaces {
            let is_glass = matches!(surf.kind, SurfaceKind::Refract { .. }) && !surf.glass.is_air();
            if is_glass {
                elements += 1;
                if !in_glass {
                    groups += 1;
                    in_glass = true;
                }
            } else {
                in_glass = false;
            }
        }
        self.elements = elements;
        self.groups = groups;
    }

    /// Returns the strongest open-air `OpticalField` in `self.surfaces` (by `|strength|`), if any.
    pub fn primary_field(&self) -> Option<OpticalField> {
        self.surfaces
            .iter()
            .filter_map(|s| match s.kind {
                SurfaceKind::Field(field) => Some(field),
                SurfaceKind::Refract { .. } | SurfaceKind::Stop => None,
            })
            .max_by(|a, b| a.strength.abs().total_cmp(&b.strength.abs()))
    }

    /// Returns the strongest unbalanced open-air `OpticalField`, or `None` when the lens's
    /// black-hole fields form a symmetrically balanced off-axis multipole
    /// (`>= 2` black holes, no singularity inside the clear aperture, and net vector-sum
    /// gravitational acceleration at `(0, 0)` smaller than `1e-4`).
    ///
    /// Balanced multi-black-hole lenses (such as Singulux 50mm f/2.8 APO-GR) therefore
    /// render 100% physically via their exact ray-traced PSF and distortion without applying a
    /// synthetic single-singularity screen-space Einstein warp.
    pub fn unbalanced_primary_field(&self) -> Option<OpticalField> {
        let mut grav_count = 0usize;
        let mut has_singularity_in_aperture = false;
        let mut sum_ax = 0.0_f64;
        let mut sum_ay = 0.0_f64;

        let mut idx = 0usize;
        while idx < self.surfaces.len() {
            if let SurfaceKind::Field(_) = self.surfaces[idx].kind {
                let mut end = idx;
                while end + 1 < self.surfaces.len()
                    && self.surfaces[end].thickness_mm <= 1e-6
                    && matches!(self.surfaces[end + 1].kind, SurfaceKind::Field(_))
                {
                    end += 1;
                }
                let raw_len = self.surfaces[end].thickness_mm;
                let eff_len = if raw_len > 1e-6 { raw_len } else { 1.0 };

                for surf in &self.surfaces[idx..=end] {
                    if let SurfaceKind::Field(field) = surf.kind
                        && field.kind.is_black_hole()
                    {
                        grav_count += 1;
                        let r_offset = field.offset_x_mm.hypot(field.offset_y_mm);
                        if r_offset <= surf.semi_diameter_mm.abs() {
                            has_singularity_in_aperture = true;
                        }
                        let [ax, ay] = field.accel_xy_with_len(0.0, 0.0, LAMBDA_D_NM, eff_len);
                        sum_ax += ax;
                        sum_ay += ay;
                    }
                }
                idx = end + 1;
            } else {
                idx += 1;
            }
        }

        if grav_count >= 2 && !has_singularity_in_aperture && sum_ax.hypot(sum_ay) < 1e-4 {
            return None;
        }
        self.primary_field()
    }

    /// Deterministic SHA-256 geometry/optical hash truncated to `u64` covering every physical,
    /// glass, optical-field, iris, aberration, perspective, and aperture parameter.
    pub fn geometry_hash(&self) -> u64 {
        let mut hasher = Sha256::new();
        let hash_f64 = |h: &mut Sha256, v: f64| {
            let clean = if v == 0.0 {
                0.0
            } else if v.is_nan() {
                f64::NAN
            } else {
                v
            };
            h.update(clean.to_bits().to_le_bytes());
        };
        let hash_f32 = |h: &mut Sha256, v: f32| {
            let clean = if v == 0.0 {
                0.0
            } else if v.is_nan() {
                f32::NAN
            } else {
                v
            };
            h.update(clean.to_bits().to_le_bytes());
        };

        hash_f64(&mut hasher, self.nominal_focal_mm);
        hash_f64(&mut hasher, self.max_aperture);
        hash_f64(&mut hasher, self.sensor_half_diag_mm);

        hasher.update(self.iris.blades.to_le_bytes());
        hash_f64(&mut hasher, self.iris.roundness);

        hash_f32(&mut hasher, self.aberrations.spherical);
        hash_f32(&mut hasher, self.aberrations.coma);
        hash_f32(&mut hasher, self.aberrations.astigmatism);
        hash_f32(&mut hasher, self.aberrations.loca);
        hash_f32(&mut hasher, self.aberrations.lateral_ca);
        hash_f32(&mut hasher, self.aberrations.field_curvature);
        hash_f32(&mut hasher, self.aberrations.cats_eye_boost);

        let persp_tag: u8 = match self.perspective_mode {
            PerspectiveMode::Entocentric => 0,
            PerspectiveMode::Telecentric => 1,
            PerspectiveMode::Hypercentric => 2,
        };
        hasher.update([persp_tag]);
        hash_f32(&mut hasher, self.hypercentric_strength);

        match self.entrance_pupil_override_mm {
            None => hasher.update([0u8]),
            Some(d) => {
                hasher.update([1u8]);
                hash_f64(&mut hasher, d);
            }
        }
        hasher.update([u8::from(self.allow_unconstrained_aperture)]);

        hasher.update((self.surfaces.len() as u64).to_le_bytes());
        for surf in &self.surfaces {
            match surf.kind {
                SurfaceKind::Refract { radius_mm, asphere } => {
                    hasher.update([0u8]);
                    hash_f64(&mut hasher, radius_mm);
                    match asphere {
                        None => hasher.update([0u8]),
                        Some(a) => {
                            hasher.update([1u8]);
                            hash_f64(&mut hasher, a.conic);
                            hash_f64(&mut hasher, a.a4);
                            hash_f64(&mut hasher, a.a6);
                            hash_f64(&mut hasher, a.a8);
                            hash_f64(&mut hasher, a.a10);
                        }
                    }
                }
                SurfaceKind::Stop => {
                    hasher.update([1u8]);
                }
                SurfaceKind::Field(field) => {
                    hasher.update([2u8]);
                    let kind_tag: u8 = match field.kind {
                        FieldKind::GravitationalWell => 0,
                        FieldKind::RadialGrin => 1,
                        FieldKind::VortexTwist => 2,
                        FieldKind::ChromaticPrism => 3,
                        FieldKind::AcousticWave => 4,
                        FieldKind::KerrBlackHole => 5,
                        FieldKind::ChargedBlackHole => 6,
                        FieldKind::KerrNewmanBlackHole => 7,
                    };
                    hasher.update([kind_tag]);
                    hash_f64(&mut hasher, field.strength);
                    hash_f64(&mut hasher, field.softening_mm);
                    hash_f64(&mut hasher, field.offset_x_mm);
                    hash_f64(&mut hasher, field.offset_y_mm);
                    hash_f64(&mut hasher, field.param);
                    hash_f64(&mut hasher, field.spin);
                    hash_f64(&mut hasher, field.charge);
                }
            }
            hash_f64(&mut hasher, surf.thickness_mm);
            hash_f64(&mut hasher, surf.semi_diameter_mm);
            hasher.update((surf.glass.name.len() as u64).to_le_bytes());
            hasher.update(surf.glass.name.as_bytes());
            hash_f64(&mut hasher, surf.glass.n_d);
            hash_f64(&mut hasher, surf.glass.v_d);
            match surf.glass.p_g_f {
                None => hasher.update([0u8]),
                Some(p) => {
                    hasher.update([1u8]);
                    hash_f64(&mut hasher, p);
                }
            }
        }

        let digest = hasher.finalize();
        u64::from_le_bytes(digest[..8].try_into().unwrap())
    }

    /// Exact paraxial marginal and pupil ray trace at the Fraunhofer d-line (587.56 nm).
    /// Guaranteed panic-free and finite even for empty, single-surface, field-only, or
    /// user-edited degenerate optical prescriptions.
    pub fn analyze_paraxial(&self) -> ParaxialAnalysis {
        self.analyze_paraxial_detailed().0
    }

    /// Returns per-axis `(efl_x, efl_y, bfl_x, bfl_y)` at the Fraunhofer d-line (587.56 nm).
    ///
    /// For axisymmetric pure-glass prescriptions without optical fields, `efl_x == efl_y` and
    /// `bfl_x == bfl_y`. For prescriptions containing `SurfaceKind::Field(_)` slabs, computes
    /// the exact linear 2×2 ABCD transfer matrices independently in both X and Y via centered
    /// finite-difference unclipped ray tracing.
    pub fn analyze_paraxial_xy(&self) -> (f64, f64, f64, f64) {
        self.analyze_paraxial_detailed().1
    }

    fn analyze_paraxial_detailed(&self) -> (ParaxialAnalysis, (f64, f64, f64, f64)) {
        let fallback_efl = if self.nominal_focal_mm.is_finite() && self.nominal_focal_mm > 0.0 {
            self.nominal_focal_mm.max(10.0)
        } else {
            50.0
        };
        let safe_max_ap =
            if self.max_aperture.is_finite() && self.max_aperture >= 0.05 { self.max_aperture } else { 2.0 };

        let n_surf = self.surfaces.len();
        if n_surf == 0 {
            let ep_r = (fallback_efl / (2.0 * safe_max_ap)).clamp(0.1, 1000.0);
            let p = ParaxialAnalysis {
                efl_mm: fallback_efl,
                bfl_mm: 35.0,
                total_track_mm: 35.0,
                entrance_pupil_z_mm: 0.0,
                entrance_pupil_radius_mm: ep_r,
                exit_pupil_z_mm: 0.0,
                exit_pupil_radius_mm: ep_r,
                stop_radius_full_mm: ep_r,
            };
            return (p, (fallback_efl, fallback_efl, 35.0, 35.0));
        }

        // Precompute running medium refractive indices at d-line after each surface.
        let mut n_after = Vec::with_capacity(n_surf);
        let mut cur_n = 1.0_f64;
        for s in &self.surfaces {
            match s.kind {
                SurfaceKind::Stop | SurfaceKind::Field(_) => n_after.push(cur_n),
                SurfaceKind::Refract { .. } => {
                    cur_n = s.glass.refractive_index(LAMBDA_D_NM);
                    n_after.push(cur_n);
                }
            }
        }
        let stop_idx = self.stop_index().unwrap_or(n_surf / 2).min(n_surf - 1);
        let has_fields = self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Field(_)));

        if has_fields {
            return self.analyze_paraxial_field_abcd(&n_after, stop_idx, fallback_efl, safe_max_ap);
        }

        // Exact closed-form paraxial trace when no `SurfaceKind::Field(_)` surfaces exist.
        // 1. Paraxial collimated marginal ray from infinity: y0 = 1.0, u0 = 0.0.
        let mut y = 1.0_f64;
        let mut u = 0.0_f64;
        let mut n_prev = 1.0_f64;
        let mut y_at_stop = 1.0_f64;

        for (i, surf) in self.surfaces.iter().enumerate() {
            if i == stop_idx {
                y_at_stop = y;
            }
            let n_next = match surf.kind {
                SurfaceKind::Stop | SurfaceKind::Field(_) => n_prev,
                SurfaceKind::Refract { .. } => {
                    let nn = n_after[i];
                    let c = surf.kind.curvature();
                    let phi = (nn - n_prev) * c;
                    u = (n_prev * u - y * phi) / nn;
                    nn
                }
            };
            if i + 1 < n_surf {
                y += surf.thickness_mm * u;
            }
            n_prev = n_next;
        }

        let (efl_mm, bfl_mm) = if u.is_finite() && u.abs() >= 1e-6 {
            let efl = -1.0 / u;
            let bfl = -y / u;
            if efl.is_finite() && bfl.is_finite() { (efl, bfl) } else { (fallback_efl, 35.0) }
        } else {
            (fallback_efl, 35.0)
        };
        let last_z = self.last_surface_z_mm();
        let total_track_mm = last_z + bfl_mm;

        let entrance_pupil_radius_mm = (efl_mm.abs() / (2.0 * safe_max_ap)).clamp(0.1, 1000.0);
        let stop_radius_full_mm = if y_at_stop.is_finite() && y_at_stop.abs() > 1e-6 {
            (y_at_stop.abs() * entrance_pupil_radius_mm).clamp(0.1, 1000.0)
        } else {
            entrance_pupil_radius_mm
        };

        // Refractive index at the stop surface (medium just before/at the stop).
        let n_stop = if stop_idx == 0 { 1.0 } else { n_after[stop_idx - 1] };

        // 2. Entrance pupil: trace backward from stop (y = 0, u = 1.0) through surfaces stop_idx-1..=0.
        let entrance_pupil_z_mm = {
            let mut yb = 0.0_f64;
            let mut ub = 1.0_f64; // dy/dz slope in forward +z coordinates
            let mut n_right = n_stop;
            for i in (0..stop_idx).rev() {
                // Transfer backward from surface i+1 to surface i across thickness_i.
                yb -= self.surfaces[i].thickness_mm * ub;
                let n_left = if i == 0 { 1.0 } else { n_after[i - 1] };
                if let SurfaceKind::Refract { .. } = self.surfaces[i].kind {
                    let c = self.surfaces[i].kind.curvature();
                    let phi = (n_right - n_left) * c;
                    // Forward equation: n_right * u_right = n_left * u_left - y * phi
                    // => n_left * u_left = n_right * u_right + y * phi
                    ub = (n_right * ub + yb * phi) / n_left;
                    n_right = n_left;
                }
            }
            if ub.is_finite() && ub.abs() > 1e-6 && (-yb / ub).is_finite() {
                (-yb / ub).clamp(-10_000.0, 10_000.0)
            } else {
                0.0
            }
        };

        // 3. Exit pupil: trace forward from stop (y = 0, u = 1.0) through surfaces stop_idx+1..n_surf.
        let (exit_pupil_z_mm, exit_pupil_radius_mm) = {
            let mut yf = 0.0_f64;
            let mut uf = 1.0_f64;
            let mut n_cur = n_stop;
            // First transfer from stop to stop_idx + 1.
            if stop_idx + 1 < n_surf {
                yf += self.surfaces[stop_idx].thickness_mm * uf;
            }
            for (i, (&n_i, surf)) in n_after.iter().zip(&self.surfaces).enumerate().skip(stop_idx + 1) {
                let n_next = match surf.kind {
                    SurfaceKind::Stop | SurfaceKind::Field(_) => n_cur,
                    SurfaceKind::Refract { .. } => {
                        let c = surf.kind.curvature();
                        let phi = (n_i - n_cur) * c;
                        uf = (n_cur * uf - yf * phi) / n_i;
                        n_i
                    }
                };
                if i + 1 < n_surf {
                    yf += surf.thickness_mm * uf;
                }
                n_cur = n_next;
            }
            if uf.is_finite() && uf.abs() > 1e-6 && (last_z - yf / uf).is_finite() {
                let z_xp = (last_z - yf / uf).clamp(-10_000.0, 10_000.0);
                let mag_xp = (n_stop / uf).abs();
                let r_xp = (stop_radius_full_mm * mag_xp).clamp(0.1, 1000.0);
                (z_xp, r_xp)
            } else {
                (last_z, stop_radius_full_mm)
            }
        };

        let p = ParaxialAnalysis {
            efl_mm,
            bfl_mm,
            total_track_mm,
            entrance_pupil_z_mm,
            entrance_pupil_radius_mm,
            exit_pupil_z_mm,
            exit_pupil_radius_mm,
            stop_radius_full_mm,
        };
        (p, (efl_mm, efl_mm, bfl_mm, bfl_mm))
    }

    /// Computes exact linear 2×2 ABCD transfer matrices in both X and Y via centered
    /// finite-difference unclipped ray tracing at `LAMBDA_D_NM` for prescriptions containing
    /// `SurfaceKind::Field(_)` slabs.
    fn analyze_paraxial_field_abcd(
        &self,
        n_after: &[f64],
        stop_idx: usize,
        fallback_efl: f64,
        safe_max_ap: f64,
    ) -> (ParaxialAnalysis, (f64, f64, f64, f64)) {
        let n_surf = self.surfaces.len();
        let z_positions = self.surface_z_positions();
        let last_z = self.last_surface_z_mm();
        let z_stop = z_positions[stop_idx];
        let n_stop = if stop_idx == 0 { 1.0 } else { n_after[stop_idx - 1] };
        let n_img = n_after[n_surf - 1];

        // When a refractive glass lens carries an on-axis gravitational singularity inside its clear
        // aperture (such as `einstein_grav_50`), the Plummer core softening at `r = 0` is a numerical
        // horizon regulator rather than a Gaussian lens element; preserve the glass carrier's Gaussian
        // cardinal points by treating on-axis gravitational singularities as drift during paraxial ABCD.
        let has_refract_power = self.surfaces.iter().any(|s| {
            matches!(s.kind, SurfaceKind::Refract { .. }) && !s.glass.is_air() && s.kind.curvature().abs() > 1e-12
        });
        let has_on_axis_grav = has_refract_power
            && self.surfaces.iter().any(|s| {
                matches!(
                    s.kind,
                    SurfaceKind::Field(f)
                        if f.kind.is_black_hole()
                            && f.offset_x_mm.hypot(f.offset_y_mm) < s.semi_diameter_mm.abs().max(1.0)
                )
            });

        let prep = if has_on_axis_grav {
            let mut carrier = self.clone();
            for s in &mut carrier.surfaces {
                if let SurfaceKind::Field(f) = s.kind
                    && f.kind.is_black_hole()
                    && f.offset_x_mm.hypot(f.offset_y_mm) < s.semi_diameter_mm.abs().max(1.0)
                {
                    s.kind = SurfaceKind::flat();
                    s.glass = Glass::air();
                }
            }
            PreparedLens::new(&carrier, &[LAMBDA_D_NM])
        } else {
            PreparedLens::new(self, &[LAMBDA_D_NM])
        };

        let z_start = prep.infinity_ray_z_start_mm();
        let eps = 1e-3_f64;
        let eps_u = 1e-4_f64;

        let make_height_ray = |axis: usize, val: f64| -> Ray3 {
            let mut orig = [0.0, 0.0, z_start];
            orig[axis] = val;
            Ray3::new(orig, [0.0, 0.0, 1.0])
        };
        let make_angle_ray_z0 = |axis: usize, slope: f64| -> Ray3 {
            let mut orig = [0.0, 0.0, z_start];
            let mut dir = [0.0, 0.0, 1.0];
            orig[axis] = slope * z_start;
            dir[axis] = slope;
            Ray3::new(orig, dir)
        };
        let make_angle_ray_stop = |axis: usize, slope: f64| -> Ray3 {
            let mut dir = [0.0, 0.0, 1.0];
            dir[axis] = slope;
            Ray3::new([0.0, 0.0, z_stop], dir)
        };

        // 1. Full-system (A, C) in X and Y from z = 0 to z = last_z.
        let eval_full_ac = |axis: usize| -> Option<(f64, f64)> {
            let hp = prep.trace_unclipped_range(0, n_surf, 1.0, make_height_ray(axis, eps), 0, last_z)?;
            let hm = prep.trace_unclipped_range(0, n_surf, 1.0, make_height_ray(axis, -eps), 0, last_z)?;
            let a = (hp.sensor_xy[axis] - hm.sensor_xy[axis]) / (2.0 * eps);
            let up = hp.exit_dir[axis] / hp.exit_dir[2];
            let um = hm.exit_dir[axis] / hm.exit_dir[2];
            let c = (up - um) / (2.0 * eps);
            if a.is_finite() && c.is_finite() && c.abs() >= 1e-6 {
                let efl = -1.0 / c;
                let bfl = -a / c;
                if efl.is_finite() && bfl.is_finite() {
                    return Some((efl, bfl));
                }
            }
            None
        };

        let res_x = eval_full_ac(0);
        let res_y = eval_full_ac(1);
        let (efl_mm, bfl_mm, efl_x, efl_y, bfl_x, bfl_y) = match (res_x, res_y) {
            (Some((ex, bx)), Some((ey, by))) => (0.5 * (ex + ey), 0.5 * (bx + by), ex, ey, bx, by),
            (Some((ex, bx)), None) => (ex, bx, ex, fallback_efl, bx, 35.0),
            (None, Some((ey, by))) => (ey, by, fallback_efl, ey, 35.0, by),
            (None, None) => (fallback_efl, 35.0, fallback_efl, fallback_efl, 35.0, 35.0),
        };
        let total_track_mm = last_z + bfl_mm;
        let entrance_pupil_radius_mm = (efl_mm.abs() / (2.0 * safe_max_ap)).clamp(0.1, 1000.0);

        // 2. Front group (A1, B1) from z = 0 to stop plane z = z_stop -> y_at_stop & entrance_pupil_z_mm.
        let eval_front_ab = |axis: usize| -> Option<(f64, f64)> {
            let hp = prep.trace_unclipped_range(0, stop_idx, 1.0, make_height_ray(axis, eps), 0, z_stop)?;
            let hm = prep.trace_unclipped_range(0, stop_idx, 1.0, make_height_ray(axis, -eps), 0, z_stop)?;
            let a1 = (hp.sensor_xy[axis] - hm.sensor_xy[axis]) / (2.0 * eps);

            let ap = prep.trace_unclipped_range(0, stop_idx, 1.0, make_angle_ray_z0(axis, eps_u), 0, z_stop)?;
            let am = prep.trace_unclipped_range(0, stop_idx, 1.0, make_angle_ray_z0(axis, -eps_u), 0, z_stop)?;
            let b1 = (ap.sensor_xy[axis] - am.sensor_xy[axis]) / (2.0 * eps_u);

            if a1.is_finite() && b1.is_finite() { Some((a1, b1)) } else { None }
        };

        let front_x = eval_front_ab(0);
        let front_y = eval_front_ab(1);
        let y_at_stop = match (front_x, front_y) {
            (Some((a1x, _)), Some((a1y, _))) => 0.5 * (a1x.abs() + a1y.abs()),
            (Some((a1x, _)), None) => a1x.abs(),
            (None, Some((a1y, _))) => a1y.abs(),
            (None, None) => 1.0,
        };
        let stop_radius_full_mm = if y_at_stop.is_finite() && y_at_stop > 1e-6 {
            (y_at_stop * entrance_pupil_radius_mm).clamp(0.1, 1000.0)
        } else {
            entrance_pupil_radius_mm
        };

        let z_ep_axis = |ab: Option<(f64, f64)>| -> Option<f64> {
            let (a1, b1) = ab?;
            if a1.abs() > 1e-6 && (b1 / a1).is_finite() { Some((b1 / a1).clamp(-10_000.0, 10_000.0)) } else { None }
        };
        let entrance_pupil_z_mm = match (z_ep_axis(front_x), z_ep_axis(front_y)) {
            (Some(zx), Some(zy)) => 0.5 * (zx + zy),
            (Some(zx), None) => zx,
            (None, Some(zy)) => zy,
            (None, None) => 0.0,
        };

        // 3. Rear group (B2, D2) from stop plane z = z_stop to z = last_z -> exit_pupil_z_mm & exit_pupil_radius_mm.
        let eval_rear_bd = |axis: usize| -> Option<(f64, f64)> {
            let rp =
                prep.trace_unclipped_range(stop_idx + 1, n_surf, n_stop, make_angle_ray_stop(axis, eps_u), 0, last_z)?;
            let rm =
                prep.trace_unclipped_range(stop_idx + 1, n_surf, n_stop, make_angle_ray_stop(axis, -eps_u), 0, last_z)?;
            let b2 = (rp.sensor_xy[axis] - rm.sensor_xy[axis]) / (2.0 * eps_u);
            let up = rp.exit_dir[axis] / rp.exit_dir[2];
            let um = rm.exit_dir[axis] / rm.exit_dir[2];
            let d2 = (up - um) / (2.0 * eps_u);
            if b2.is_finite() && d2.is_finite() && d2.abs() > 1e-6 {
                let z_xp = (last_z - b2 / d2).clamp(-10_000.0, 10_000.0);
                let mag_xp = (n_stop / (n_img.abs().max(1e-6) * d2)).abs();
                if z_xp.is_finite() && mag_xp.is_finite() {
                    return Some((z_xp, mag_xp));
                }
            }
            None
        };

        let (exit_pupil_z_mm, exit_pupil_radius_mm) = match (eval_rear_bd(0), eval_rear_bd(1)) {
            (Some((zx, mx)), Some((zy, my))) => {
                (0.5 * (zx + zy), (stop_radius_full_mm * 0.5 * (mx + my)).clamp(0.1, 1000.0))
            }
            (Some((zx, mx)), None) => (zx, (stop_radius_full_mm * mx).clamp(0.1, 1000.0)),
            (None, Some((zy, my))) => (zy, (stop_radius_full_mm * my).clamp(0.1, 1000.0)),
            (None, None) => (last_z, stop_radius_full_mm),
        };

        let p = ParaxialAnalysis {
            efl_mm,
            bfl_mm,
            total_track_mm,
            entrance_pupil_z_mm,
            entrance_pupil_radius_mm,
            exit_pupil_z_mm,
            exit_pupil_radius_mm,
            stop_radius_full_mm,
        };
        (p, (efl_x, efl_y, bfl_x, bfl_y))
    }

    /// Mechanical aperture stop semi-diameter (mm) for the requested f-number.
    pub fn stop_radius_for_fstop(&self, f_stop: f64) -> f64 {
        let p = self.analyze_paraxial();
        self.aperture_trace_params(&p, f_stop).stop_radius
    }

    /// Computes the exact unit-focus image plane shift (mm, relative to the paraxial infinity
    /// image plane `last_surface_z + paraxial.bfl_mm`) that minimizes on-axis weighted RMS spot
    /// radius at the Fraunhofer d-line (587.56 nm) for an object at `focus_distance_m` meters
    /// (measured from the entrance pupil; pass `f64::INFINITY` for infinity focus).
    pub fn focus_shift_mm(&self, focus_distance_m: f64) -> f64 {
        self.focus_shift_mm_at_fstop(focus_distance_m, self.max_aperture)
    }

    /// Exact closed-form 3D real-ray RMS best-focus shift (mm relative to paraxial infinity plane)
    /// optimized across 4 pupil azimuths (`0°`, `45°`, `90°`, `135°`) at `f_stop` and d-line (587.56 nm).
    pub fn focus_shift_mm_at_fstop(&self, focus_distance_m: f64, f_stop: f64) -> f64 {
        let p = self.analyze_paraxial();
        let z_inf = p.total_track_mm;
        let prep = PreparedLens::new(self, &[LAMBDA_D_NM]);
        let ap = self.aperture_trace_params(&p, f_stop);
        let z_start = prep.infinity_ray_z_start_mm();

        let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
        let obj_z = if is_inf { 0.0 } else { p.entrance_pupil_z_mm - focus_distance_m * 1000.0 };

        // Trace annularly weighted marginal/zonal rays across 4 azimuths (0°, 45°, 90°, 135°)
        // to minimize 3D circle-of-least-confusion RMS radius:
        //   min_{dz} sum_k ((x_inf_k + sx_k * dz)^2 + (y_inf_k + sy_k * dz)^2)
        // Exact minimizer: dz = -sum_k(x_inf*sx + y_inf*sy) / sum_k(sx^2 + sy^2).
        const AZIMUTHS: [(f64, f64); 4] = [
            (1.0, 0.0),
            (std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2),
            (0.0, 1.0),
            (-std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2),
        ];

        let num_zones = 24usize;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for k in 0..num_zones {
            // Equal-area radial zone midpoints r_k = trace_r_ep * sqrt((k + 0.5) / num_zones).
            let frac = ((k as f64 + 0.5) / num_zones as f64).sqrt();
            let r_ep = frac * ap.trace_r_ep * 0.99;

            for &(ca, sa) in &AZIMUTHS {
                let x_ep = r_ep * ca;
                let y_ep = r_ep * sa;
                let ray = if is_inf {
                    Ray3::new([x_ep, y_ep, z_start], [0.0, 0.0, 1.0])
                } else {
                    let dir = [x_ep, y_ep, p.entrance_pupil_z_mm - obj_z];
                    Ray3::new([0.0, 0.0, obj_z], dir)
                };

                if let Some(hit) = prep.trace_fast(ray, 0, ap.stop_radius, ap.open_fraction, z_inf) {
                    let sx = hit.exit_dir[0] / hit.exit_dir[2];
                    let sy = hit.exit_dir[1] / hit.exit_dir[2];
                    let x_inf = hit.sensor_xy[0];
                    let y_inf = hit.sensor_xy[1];
                    num += x_inf * sx + y_inf * sy;
                    den += sx * sx + sy * sy;
                }
            }
        }

        if den > 1e-12 {
            -num / den
        } else if is_inf {
            0.0
        } else {
            // Fallback thin-lens shift f^2 / (D - f).
            let d_mm = focus_distance_m * 1000.0;
            (p.efl_mm * p.efl_mm) / (d_mm - p.efl_mm).max(1.0)
        }
    }

    /// Axial `z` coordinate (mm from front vertex) of the optimal sensor plane focused at `focus_distance_m`.
    pub fn sensor_z_mm(&self, focus_distance_m: f64) -> f64 {
        let p = self.analyze_paraxial();
        p.total_track_mm + self.focus_shift_mm(focus_distance_m)
    }

    /// Axial `z` coordinate (mm from front vertex) of the optimal sensor plane focused at
    /// `focus_distance_m` for shooting aperture `f_stop`.
    pub fn sensor_z_mm_at_fstop(&self, focus_distance_m: f64, f_stop: f64) -> f64 {
        let p = self.analyze_paraxial();
        p.total_track_mm + self.focus_shift_mm_at_fstop(focus_distance_m, f_stop)
    }

    /// Returns `true` if any refractive element uses radioactive thoriated optical glass (`ThO₂`).
    pub fn has_thoriated_glass(&self) -> bool {
        self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Refract { .. }) && s.glass.is_thoriated())
    }

    /// Returns `true` if any refractive element uses crystalline fluorite or fluorophosphate ED glass.
    pub fn has_fluorite_ed(&self) -> bool {
        self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Refract { .. }) && s.glass.is_fluorite_ed())
    }

    /// Returns `true` if any refractive element uses liquid dairy/cheese media.
    pub fn has_cheese_glass(&self) -> bool {
        self.surfaces.iter().any(|s| {
            matches!(s.kind, SurfaceKind::Refract { .. })
                && (s.glass.name == "Liquid Cheddar" || s.glass.name == "Melted Mozzarella")
        })
    }

    /// Returns `true` if any refractive surface has non-spherical conic or even-asphere terms.
    pub fn has_asphere(&self) -> bool {
        self.surfaces
            .iter()
            .any(|s| matches!(s.kind, SurfaceKind::Refract { asphere: Some(a), .. } if !a.is_spherical()))
    }

    /// Returns `true` if any surface is a general-relativistic black hole optical field.
    pub fn has_black_holes(&self) -> bool {
        self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole()))
    }

    /// Concise visual highlight badge for UI cards and banners (e.g. `"☢ ThO₂"`, `"APO"`, `"f/0.7"`).
    pub fn optical_badge(&self) -> Option<&'static str> {
        if self.has_thoriated_glass() {
            Some("☢ ThO₂")
        } else if self.has_cheese_glass() {
            Some("CHEESE")
        } else if self.has_black_holes() {
            if self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.supports_spin())) {
                Some("KERR BH")
            } else if self.surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.supports_charge()))
            {
                Some("RN BH")
            } else {
                Some("GR BH")
            }
        } else if self.has_fluorite_ed() {
            Some("APO / ED")
        } else if self.max_aperture <= 1.25 {
            Some("FAST")
        } else if self.has_asphere() {
            Some("ASPH")
        } else {
            None
        }
    }

    /// Infers the catalog browsing category for this prescription.
    pub fn infer_category(&self, is_custom: bool) -> LensCategory {
        if is_custom || self.brand.eq_ignore_ascii_case("CUSTOM") || self.brand.eq_ignore_ascii_case("IMPORT") {
            return LensCategory::Custom;
        }
        if self.brand.eq_ignore_ascii_case("LAB") || self.has_black_holes() || self.has_cheese_glass() {
            return LensCategory::ExoticLab;
        }
        if self.has_thoriated_glass()
            || matches!(
                self.id.as_str(),
                "helios-44-2-58"
                    | "trioplan-100"
                    | "petzval-85"
                    | "zeiss-sonnar-50"
                    | "kodak-aero-ektar-178"
                    | "super-takumar-50"
            )
        {
            return LensCategory::Vintage;
        }
        if self.max_aperture <= 1.25 {
            return LensCategory::UltraFast;
        }
        LensCategory::Classic
    }

    /// Scales all radii, thicknesses, semi-diameters, field spatial dimensions, and asphere terms
    /// uniformly by `scale`. Useful for exact focal length normalization during prescription construction.
    pub fn scaled(&self, scale: f64) -> Self {
        let mut out = self.clone();
        for s in &mut out.surfaces {
            s.thickness_mm *= scale;
            s.semi_diameter_mm *= scale;
            match &mut s.kind {
                SurfaceKind::Refract { radius_mm, asphere } => {
                    if *radius_mm != 0.0 && radius_mm.is_finite() {
                        *radius_mm *= scale;
                    }
                    if let Some(a) = asphere {
                        let inv = 1.0 / scale;
                        a.a4 *= inv.powi(3);
                        a.a6 *= inv.powi(5);
                        a.a8 *= inv.powi(7);
                        a.a10 *= inv.powi(9);
                    }
                }
                SurfaceKind::Field(field) => {
                    field.softening_mm *= scale;
                    field.offset_x_mm *= scale;
                    field.offset_y_mm *= scale;
                }
                SurfaceKind::Stop => {}
            }
        }
        out
    }
}
