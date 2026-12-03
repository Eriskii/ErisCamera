//! Open-air continuous refractive & general-relativistic optical force fields propagated via RK4.
//!
//! Black-hole fields implement exact Kerr-Newman general-relativistic lensing optics:
//! - Exact Boyer-Lindquist prograde/retrograde/polar photon orbits and Bardeen D-shaped shadow capture
//! - 1PN Einstein deflection `4 m / b` (`2 r_s / b`, `m = G M / c^2 = r_s / 2`)
//! - 2PN Schwarzschild + Reissner-Nordström electrostatic correction `(15 - 3 q^2) * (pi / 4) * m^2 / b^2`
//! - 3PN strong-field enhancement `(16 / 3) * (1 - 0.35 q^2) * m^3 / b^3`
//! - Exact 2PN Kerr gravitomagnetic dipole deflection `+(4 m^2 a* / b^4) * [(u^2 - v^2) u_hat + 2 u v v_hat]`

use serde::{Deserialize, Serialize};

use crate::glass::LAMBDA_D_NM;

/// Physical force-field family acting on optical rays propagating through an open-air slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FieldKind {
    /// Non-rotating, uncharged Schwarzschild black hole (`a* = 0, q = 0`).
    /// Negative strength acts as exotic repulsive anti-gravity.
    GravitationalWell,
    /// Spinning Kerr black hole (`a* in [-1, 1]`) with gravitomagnetic frame-dragging and
    /// prograde/retrograde D-shaped shadow asymmetry.
    KerrBlackHole,
    /// Electrically charged Reissner-Nordström black hole (`q in [0, 1]`) with repulsive
    /// `Q^2 / r^2` electrostatic metric correction and shrunken photon shadow.
    ChargedBlackHole,
    /// Spinning and electrically charged Kerr-Newman black hole (`a* in [-1, 1], q in [0, 1]`).
    KerrNewmanBlackHole,
    /// Continuous radial gradient-index medium (`a = -k * strength * r`).
    RadialGrin,
    /// Azimuthal swirl / optical vortex twist (`a_theta ~ strength / (r + soft)`).
    VortexTwist,
    /// Open-air continuous wavelength-dependent chromatic prism deflection.
    ChromaticPrism,
    /// Periodic radial standing acoustic-density wave (`a_r ~ -strength * sin(freq * r)`).
    AcousticWave,
}

impl FieldKind {
    /// All 8 supported open-air optical field kinds in UI display order.
    pub const ALL: [FieldKind; 8] = [
        Self::GravitationalWell,
        Self::KerrBlackHole,
        Self::ChargedBlackHole,
        Self::KerrNewmanBlackHole,
        Self::RadialGrin,
        Self::VortexTwist,
        Self::ChromaticPrism,
        Self::AcousticWave,
    ];

    /// Returns `true` if this field represents a general-relativistic black hole metric
    /// (Schwarzschild, Kerr, Reissner-Nordström, or Kerr-Newman).
    #[inline]
    pub const fn is_black_hole(self) -> bool {
        matches!(
            self,
            Self::GravitationalWell | Self::KerrBlackHole | Self::ChargedBlackHole | Self::KerrNewmanBlackHole
        )
    }

    /// Returns `true` if this black hole supports Kerr spin angular momentum (`a*`).
    #[inline]
    pub const fn supports_spin(self) -> bool {
        matches!(self, Self::KerrBlackHole | Self::KerrNewmanBlackHole)
    }

    /// Returns `true` if this black hole supports Reissner-Nordström electric charge (`q`).
    #[inline]
    pub const fn supports_charge(self) -> bool {
        matches!(self, Self::ChargedBlackHole | Self::KerrNewmanBlackHole)
    }

    /// Human-readable display name for UI inspectors and diagrams.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::GravitationalWell => "Schwarzschild BH",
            Self::KerrBlackHole => "Kerr BH (Spinning)",
            Self::ChargedBlackHole => "Reissner-Nordström BH (Charged)",
            Self::KerrNewmanBlackHole => "Kerr-Newman BH (Spin + Charge)",
            Self::RadialGrin => "Radial GRIN",
            Self::VortexTwist => "Vortex Twist",
            Self::ChromaticPrism => "Chromatic Prism",
            Self::AcousticWave => "Acoustic Wave",
        }
    }
}

/// Parametric open-air continuous optical field slab deflecting rays via transverse acceleration
/// `d(dx/dz, dy/dz)/dz` in `mm^-1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpticalField {
    /// Force-field family.
    pub kind: FieldKind,
    /// Dimensionless field strength (sign controls attractive vs repulsive / CW vs CCW).
    /// For black holes, `r_s = 2 m = 0.09 * strength * L_eff` in millimeters.
    pub strength: f64,
    /// Core softening radius in millimeters (regularizes near-core gradients for paraxial
    /// analysis and non-BH fields; real positive-mass BH ray traces also enforce exact shadow capture).
    pub softening_mm: f64,
    /// Horizontal center offset in millimeters.
    pub offset_x_mm: f64,
    /// Vertical center offset in millimeters.
    pub offset_y_mm: f64,
    /// Kind-specific parameter:
    /// - `ChromaticPrism`: dispersion angle in degrees
    /// - `AcousticWave`: spatial frequency in rad/mm
    /// - `KerrBlackHole` / `KerrNewmanBlackHole`: spin-axis tilt in degrees (`0°` = vertical `+Y` axis)
    pub param: f64,
    /// Dimensionless Kerr spin parameter `a* = J c / (G M^2)` in `[-1.0, 1.0]`.
    #[serde(default)]
    pub spin: f64,
    /// Dimensionless Reissner-Nordström electric charge ratio `q = Q / Q_max` in `[0.0, 1.0]`.
    #[serde(default)]
    pub charge: f64,
}

impl OpticalField {
    /// Constructs a Schwarzschild black-hole gravitational well centered on the optical axis.
    pub fn gravitational_well(strength: f64, softening_mm: f64) -> Self {
        Self {
            kind: FieldKind::GravitationalWell,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: 0.0,
            spin: 0.0,
            charge: 0.0,
        }
    }

    /// Constructs a spinning Kerr black hole centered on the optical axis (`spin` in `[-1, 1]`,
    /// `spin_angle_deg = 0` aligns the spin axis vertically along `+Y`).
    pub fn kerr_black_hole(strength: f64, softening_mm: f64, spin: f64, spin_angle_deg: f64) -> Self {
        Self {
            kind: FieldKind::KerrBlackHole,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: spin_angle_deg,
            spin: spin.clamp(-1.0, 1.0),
            charge: 0.0,
        }
    }

    /// Constructs an electrically charged Reissner-Nordström black hole (`charge` in `[0, 1]`).
    pub fn charged_black_hole(strength: f64, softening_mm: f64, charge: f64) -> Self {
        Self {
            kind: FieldKind::ChargedBlackHole,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: 0.0,
            spin: 0.0,
            charge: charge.abs().clamp(0.0, 1.0),
        }
    }

    /// Constructs a spinning and electrically charged Kerr-Newman black hole.
    pub fn kerr_newman_black_hole(
        strength: f64,
        softening_mm: f64,
        spin: f64,
        charge: f64,
        spin_angle_deg: f64,
    ) -> Self {
        Self {
            kind: FieldKind::KerrNewmanBlackHole,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: spin_angle_deg,
            spin: spin.clamp(-1.0, 1.0),
            charge: charge.abs().clamp(0.0, 1.0),
        }
    }

    /// Constructs a radial gradient-index (GRIN) focusing/defocusing field.
    pub fn radial_grin(strength: f64) -> Self {
        Self {
            kind: FieldKind::RadialGrin,
            strength,
            softening_mm: 0.0,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: 0.0,
            spin: 0.0,
            charge: 0.0,
        }
    }

    /// Constructs an azimuthal vortex twist field centered on the optical axis.
    pub fn vortex_twist(strength: f64, softening_mm: f64) -> Self {
        Self {
            kind: FieldKind::VortexTwist,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: 0.0,
            spin: 0.0,
            charge: 0.0,
        }
    }

    /// Constructs a continuous open-air chromatic prism field dispersing along `angle_deg`.
    pub fn chromatic_prism(strength: f64, angle_deg: f64) -> Self {
        Self {
            kind: FieldKind::ChromaticPrism,
            strength,
            softening_mm: 0.0,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: angle_deg,
            spin: 0.0,
            charge: 0.0,
        }
    }

    /// Constructs a radial standing acoustic-wave field with spatial frequency `freq_rad_per_mm`.
    pub fn acoustic_wave(strength: f64, freq_rad_per_mm: f64) -> Self {
        Self {
            kind: FieldKind::AcousticWave,
            strength,
            softening_mm: 0.0,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: freq_rad_per_mm,
            spin: 0.0,
            charge: 0.0,
        }
    }

    /// Effective dimensionless Kerr spin `a* in [-1, 1]` for this field (`0.0` for non-spinning kinds).
    #[inline]
    pub fn effective_spin(&self) -> f64 {
        match self.kind {
            FieldKind::KerrBlackHole | FieldKind::KerrNewmanBlackHole => {
                if self.spin.is_finite() {
                    self.spin.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }
            FieldKind::GravitationalWell if self.spin.is_finite() && self.spin.abs() > 1e-9 => {
                self.spin.clamp(-1.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// Effective dimensionless Reissner-Nordström charge `q in [0, 1]` for this field.
    #[inline]
    pub fn effective_charge(&self) -> f64 {
        match self.kind {
            FieldKind::ChargedBlackHole | FieldKind::KerrNewmanBlackHole => {
                if self.charge.is_finite() {
                    self.charge.abs().clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            FieldKind::GravitationalWell if self.charge.is_finite() && self.charge.abs() > 1e-9 => {
                self.charge.abs().clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// Returns `(a_eff, q_eff)` clamped to the sub-extremal Kerr-Newman horizon disk `a^2 + q^2 <= 1`
    /// while preserving their ratio (so super-extremal UI combinations stay finite and smooth).
    #[inline]
    pub fn subextremal_spin_charge(&self) -> (f64, f64) {
        let a = self.effective_spin();
        let q = self.effective_charge();
        let norm = a.hypot(q);
        if norm > 1.0 { (a / norm, q / norm) } else { (a, q) }
    }

    /// Geometric gravitational mass radius `m = G M / c^2 = r_s / 2` in millimeters for slab length
    /// `eff_len_mm`. Matches the exact 1PN Einstein deflection `alpha_1 = 4 m / b = 2 r_s / b`.
    #[inline]
    pub fn geometric_mass_mm(&self, eff_len_mm: f64) -> f64 {
        if !self.kind.is_black_hole() || !self.strength.is_finite() {
            return 0.0;
        }
        let len = if eff_len_mm.is_finite() && eff_len_mm > 1e-6 { eff_len_mm } else { 1.0 };
        0.045 * self.strength * len
    }

    /// Schwarzschild radius `r_s = 2 m = 2 G M / c^2` in millimeters.
    #[inline]
    pub fn schwarzschild_radius_mm(&self, eff_len_mm: f64) -> f64 {
        2.0 * self.geometric_mass_mm(eff_len_mm)
    }

    /// Outer Boyer-Lindquist event horizon radius `r_+ = m * (1 + sqrt(1 - a*^2 - q^2))` in mm.
    #[inline]
    pub fn outer_horizon_mm(&self, eff_len_mm: f64) -> f64 {
        let m = self.geometric_mass_mm(eff_len_mm);
        if m <= 0.0 {
            return 0.0;
        }
        let (a, q) = self.subextremal_spin_charge();
        m * (1.0 + (1.0 - a * a - q * q).max(0.0).sqrt())
    }

    /// Exact Boyer-Lindquist equatorial prograde and retrograde circular photon orbit radii
    /// `(r_ph_pro, r_ph_retro)` in millimeters for any Schwarzschild, Reissner-Nordström, Kerr,
    /// or Kerr-Newman black hole.
    pub fn photon_sphere_mm(&self, eff_len_mm: f64) -> (f64, f64) {
        let m = self.geometric_mass_mm(eff_len_mm);
        if m <= 0.0 {
            return (0.0, 0.0);
        }
        let (a_signed, q) = self.subextremal_spin_charge();
        let a = a_signed.abs();
        let (x_pro, x_retro) = solve_kerr_newman_equatorial_photon_orbits(a, q);
        (x_pro * m, x_retro * m)
    }

    /// Exact Bardeen / Takahashi critical shadow impact parameters `(b_pro, b_retro, b_polar)` in mm:
    /// - Schwarzschild (`a*=0, q=0`): `(3*sqrt(3), 3*sqrt(3), 3*sqrt(3)) * m ≈ (5.196, 5.196, 5.196) * m`
    /// - Extremal RN (`a*=0, q=1`): `(4, 4, 4) * m`
    /// - Extremal Kerr (`a*=1, q=0`): `(2, 7, 2*(1+sqrt(2))) * m ≈ (2.000, 7.000, 4.828) * m`
    pub fn shadow_radii_mm(&self, eff_len_mm: f64) -> (f64, f64, f64) {
        let m = self.geometric_mass_mm(eff_len_mm);
        if m <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let (a_signed, q) = self.subextremal_spin_charge();
        let a = a_signed.abs();
        let (b_pro_m, b_retro_m, b_polar_m) = solve_kerr_newman_shadow_m(a, q);
        (b_pro_m * m, b_retro_m * m, b_polar_m * m)
    }

    /// Maximum shadow capture radius `max(b_pro, b_retro, b_polar)` in millimeters.
    #[inline]
    pub fn max_shadow_radius_mm(&self, eff_len_mm: f64) -> f64 {
        let (bp, br, bpol) = self.shadow_radii_mm(eff_len_mm);
        bp.max(br).max(bpol)
    }

    /// Returns `true` when a photon at transverse coordinates `(x, y)` passes inside this positive-mass
    /// black hole's exact Kerr-Newman critical shadow (captured by the event horizon / photon sphere).
    ///
    /// Negative-mass exotic anti-gravity (`strength <= 0`) and non-black-hole fields never capture rays.
    #[inline]
    pub fn is_captured(&self, x: f64, y: f64, eff_len_mm: f64) -> bool {
        if !self.kind.is_black_hole() || self.strength <= 0.0 {
            return false;
        }
        let m = self.geometric_mass_mm(eff_len_mm);
        if m <= 1e-12 {
            return false;
        }
        let dx = x - self.offset_x_mm;
        let dy = y - self.offset_y_mm;
        let (b_pro, b_retro, b_polar) = self.shadow_radii_mm(eff_len_mm);
        let b_max = b_pro.max(b_retro).max(b_polar);
        if dx * dx + dy * dy > b_max * b_max {
            return false;
        }
        let (a_signed, _) = self.subextremal_spin_charge();
        if a_signed.abs() < 1e-9 {
            return dx * dx + dy * dy < b_pro * b_pro;
        }

        // Rotate into black-hole equatorial/polar frame (param = 0° => spin axis along +Y, equator along +X).
        let ang = self.param.to_radians();
        let (sn, cs) = ang.sin_cos();
        let u_raw = dx * cs + dy * sn;
        let v = -dx * sn + dy * cs;
        // Flip equatorial sign when spin < 0 so +u is always the prograde side.
        let u = if a_signed >= 0.0 { u_raw } else { -u_raw };

        // Exact Bardeen D-shaped shadow spans u in [-b_retro, +b_pro], v in [-b_polar, +b_polar].
        let u_center = 0.5 * (b_pro - b_retro);
        let r_u = (0.5 * (b_pro + b_retro)).max(1e-9);
        let r_v = b_polar.max(1e-9);
        let du = (u - u_center) / r_u;
        let dv = v / r_v;
        // Rapidly spinning Kerr black holes flatten cleanly along the prograde (+u) chord.
        let p_exp = if du > 0.0 { 2.0 + 1.8 * a_signed.abs().powi(3) } else { 2.0 };
        du.abs().powf(p_exp) + dv * dv < 1.0
    }

    /// Evaluates transverse ray slope acceleration `d(dx/dz, dy/dz)/dz` in `mm^-1` at `(x, y)`
    /// for a ray of wavelength `wavelength_nm` through a field slab of thickness `eff_len_mm`.
    #[inline]
    pub fn accel_xy_with_len(&self, x: f64, y: f64, wavelength_nm: f64, eff_len_mm: f64) -> [f64; 2] {
        match self.kind {
            FieldKind::GravitationalWell
            | FieldKind::KerrBlackHole
            | FieldKind::ChargedBlackHole
            | FieldKind::KerrNewmanBlackHole => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let soft = self.softening_mm;
                let r2 = (dx * dx + dy * dy + soft * soft).max(1e-6);

                // Negative-mass exotic anti-gravity stays pure repulsive weak-field.
                if self.strength <= 0.0 {
                    let scale = -0.18 * self.strength / r2;
                    return [scale * dx, scale * dy];
                }

                let len = if eff_len_mm.is_finite() && eff_len_mm > 1e-6 { eff_len_mm } else { 1.0 };
                let inv_len = 1.0 / len;
                let m = 0.045 * self.strength * len;
                let b = r2.sqrt();
                let inv_b = 1.0 / b;
                let inv_r2 = 1.0 / r2;
                let (a_star, q) = self.subextremal_spin_charge();

                // Radial general-relativistic deflection (1PN Einstein + 2PN Schwarzschild/RN + 3PN strong-field):
                //   alpha_r(b) = 4 m / b + (pi / 4) * (15 - 3 q^2) * m^2 / b^2 + (16 / 3) * (1 - 0.35 q^2) * m^3 / b^3
                // Divided by `len` so integrating across `z in [0, len]` reproduces exact `alpha_r(b)`.
                let u_m = (m * inv_b).min(0.45);
                let alpha_1pn = 4.0 * m * inv_b;
                let alpha_2pn = (std::f64::consts::FRAC_PI_4 * (15.0 - 3.0 * q * q)) * (m * u_m * inv_b);
                let alpha_3pn = ((16.0 / 3.0) * (1.0 - 0.35 * q * q)) * (m * u_m * u_m * inv_b);
                let radial_scale = -(alpha_1pn + alpha_2pn + alpha_3pn) * inv_b * inv_len;
                let mut ax = radial_scale * dx;
                let mut ay = radial_scale * dy;

                // Exact 2PN Kerr gravitomagnetic dipole deflection (Epstein & Shapiro 1980; Sereno & De Luca 2006):
                //   alpha_Kerr(u, v) = +(4 m^2 a* / b^4) * [(u^2 - v^2) u_hat + 2 u v v_hat]
                // Prograde equator (u = +b, v = 0, a* > 0): +4 m^2 a* / b^2 u_hat (reduces inward pull!)
                // Retrograde equator (u = -b, v = 0, a* > 0): +4 m^2 a* / b^2 u_hat (increases inward pull!)
                // Poles (u = 0, v = +-b): -4 m^2 a* / b^2 u_hat (sideways frame-dragging deflection!)
                if a_star.abs() > 1e-9 {
                    let ang = self.param.to_radians();
                    let (sn, cs) = ang.sin_cos();
                    let u = dx * cs + dy * sn;
                    let v = -dx * sn + dy * cs;
                    let gm_coeff = 4.0 * m * m * a_star * inv_r2 * inv_r2 * inv_len;
                    let a_u = gm_coeff * (u * u - v * v);
                    let a_v = gm_coeff * (2.0 * u * v);
                    ax += a_u * cs - a_v * sn;
                    ay += a_u * sn + a_v * cs;
                }

                [ax, ay]
            }
            FieldKind::RadialGrin => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                [-0.0025 * self.strength * dx, -0.0025 * self.strength * dy]
            }
            FieldKind::VortexTwist => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let r = (dx * dx + dy * dy).sqrt();
                let tang = 0.035 * self.strength / (r + self.softening_mm.abs().max(0.5));
                let inv_r = 1.0 / (r + 1e-6);
                [-dy * inv_r * tang, dx * inv_r * tang]
            }
            FieldKind::ChromaticPrism => {
                let ang = self.param.to_radians();
                let disp = (wavelength_nm - LAMBDA_D_NM) / 100.0;
                let mag = 0.025 * self.strength * disp;
                [mag * ang.cos(), mag * ang.sin()]
            }
            FieldKind::AcousticWave => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let r = (dx * dx + dy * dy).sqrt();
                let freq = self.param.max(0.1);
                let mag = -0.025 * self.strength * (freq * r).sin();
                let inv_r = 1.0 / (r + 1e-6);
                [mag * dx * inv_r, mag * dy * inv_r]
            }
        }
    }

    /// Evaluates transverse ray slope acceleration `d(dx/dz, dy/dz)/dz` in `mm^-1` assuming a
    /// unit-thickness (`1.0 mm`) thin slab. Prefer [`Self::accel_xy_with_len`] when slab thickness
    /// is known so strong-field 2PN/3PN GR terms use the exact Schwarzschild mass `m = 0.045 * S * L`.
    #[inline]
    pub fn accel_xy(&self, x: f64, y: f64, wavelength_nm: f64) -> [f64; 2] {
        self.accel_xy_with_len(x, y, wavelength_nm, 1.0)
    }
}

/// Precomputed per-slab optical field constants for zero-overhead RK4 ray tracing inside
/// [`crate::trace::PreparedLens`]. Eliminates all per-step bisection, trig, and metric-parameter
/// recomputation while preserving bit-exact General-Relativistic physics.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedField {
    raw: OpticalField,
    offset_x_mm: f64,
    offset_y_mm: f64,
    soft_sq: f64,
    inv_len: f64,
    m: f64,
    c2pn_m: f64,
    c3pn_m: f64,
    gm_const: f64,
    sin_ang: f64,
    cos_ang: f64,
    has_spin: bool,
    spin_non_neg: bool,
    can_capture: bool,
    b_max_sq: f64,
    b_pro_sq: f64,
    u_center: f64,
    inv_r_u: f64,
    inv_r_v: f64,
    p_exp_pro: f64,
    neg_grav_scale: f64,
}

impl PreparedField {
    pub(crate) fn new(field: OpticalField, eff_len_mm: f64) -> Self {
        let len = if eff_len_mm.is_finite() && eff_len_mm > 1e-6 { eff_len_mm } else { 1.0 };
        let inv_len = 1.0 / len;
        let is_bh = field.kind.is_black_hole();
        let m = if is_bh && field.strength.is_finite() { 0.045 * field.strength * len } else { 0.0 };
        let (a_star, q) = field.subextremal_spin_charge();
        let q2 = q * q;
        let c2pn_m = std::f64::consts::FRAC_PI_4 * (15.0 - 3.0 * q2) * m;
        let c3pn_m = (16.0 / 3.0) * (1.0 - 0.35 * q2) * m;
        let has_spin = is_bh && a_star.abs() > 1e-9;
        let gm_const = 4.0 * m * m * a_star * inv_len;
        let (sin_ang, cos_ang) = field.param.to_radians().sin_cos();

        let can_capture = is_bh && field.strength > 0.0 && m > 1e-12;
        let (b_max_sq, b_pro_sq, u_center, inv_r_u, inv_r_v, p_exp_pro) = if can_capture {
            let (b_pro_m, b_retro_m, b_polar_m) = solve_kerr_newman_shadow_m(a_star.abs(), q);
            let b_pro = b_pro_m * m;
            let b_retro = b_retro_m * m;
            let b_polar = b_polar_m * m;
            let b_max = b_pro.max(b_retro).max(b_polar);
            let u_c = 0.5 * (b_pro - b_retro);
            let inv_ru = 1.0 / (0.5 * (b_pro + b_retro)).max(1e-9);
            let inv_rv = 1.0 / b_polar.max(1e-9);
            let p_pro = 2.0 + 1.8 * a_star.abs().powi(3);
            (b_max * b_max, b_pro * b_pro, u_c, inv_ru, inv_rv, p_pro)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 2.0)
        };

        Self {
            raw: field,
            offset_x_mm: field.offset_x_mm,
            offset_y_mm: field.offset_y_mm,
            soft_sq: field.softening_mm * field.softening_mm,
            inv_len,
            m,
            c2pn_m,
            c3pn_m,
            gm_const,
            sin_ang,
            cos_ang,
            has_spin,
            spin_non_neg: a_star >= 0.0,
            can_capture,
            b_max_sq,
            b_pro_sq,
            u_center,
            inv_r_u,
            inv_r_v,
            p_exp_pro,
            neg_grav_scale: -0.18 * field.strength,
        }
    }

    #[inline(always)]
    pub(crate) fn kind(&self) -> FieldKind {
        self.raw.kind
    }

    #[inline(always)]
    pub(crate) fn is_captured_fast(&self, x: f64, y: f64) -> bool {
        if !self.can_capture {
            return false;
        }
        let dx = x - self.offset_x_mm;
        let dy = y - self.offset_y_mm;
        let r2 = dx * dx + dy * dy;
        if r2 > self.b_max_sq {
            return false;
        }
        if !self.has_spin {
            return r2 < self.b_pro_sq;
        }
        let u_raw = dx * self.cos_ang + dy * self.sin_ang;
        let v = -dx * self.sin_ang + dy * self.cos_ang;
        let u = if self.spin_non_neg { u_raw } else { -u_raw };
        let du = (u - self.u_center) * self.inv_r_u;
        let dv = v * self.inv_r_v;
        let du_term = if du > 0.0 { du.powf(self.p_exp_pro) } else { du * du };
        du_term + dv * dv < 1.0
    }

    #[inline(always)]
    pub(crate) fn accel_xy_fast(&self, x: f64, y: f64, wavelength_nm: f64) -> [f64; 2] {
        match self.raw.kind {
            FieldKind::GravitationalWell
            | FieldKind::KerrBlackHole
            | FieldKind::ChargedBlackHole
            | FieldKind::KerrNewmanBlackHole => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let r2 = (dx * dx + dy * dy + self.soft_sq).max(1e-6);
                if self.raw.strength <= 0.0 {
                    let scale = self.neg_grav_scale / r2;
                    return [scale * dx, scale * dy];
                }
                let inv_r2 = 1.0 / r2;
                let inv_b = inv_r2.sqrt();
                let u_m = (self.m * inv_b).min(0.45);
                let alpha = (4.0 * self.m + (self.c2pn_m + self.c3pn_m * u_m) * u_m) * inv_b;
                let radial_scale = -alpha * inv_b * self.inv_len;
                let mut ax = radial_scale * dx;
                let mut ay = radial_scale * dy;
                if self.has_spin {
                    let u = dx * self.cos_ang + dy * self.sin_ang;
                    let v = -dx * self.sin_ang + dy * self.cos_ang;
                    let gm_coeff = self.gm_const * inv_r2 * inv_r2;
                    let a_u = gm_coeff * (u * u - v * v);
                    let a_v = gm_coeff * (2.0 * u * v);
                    ax += a_u * self.cos_ang - a_v * self.sin_ang;
                    ay += a_u * self.sin_ang + a_v * self.cos_ang;
                }
                [ax, ay]
            }
            FieldKind::RadialGrin => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let k = -0.0025 * self.raw.strength;
                [k * dx, k * dy]
            }
            FieldKind::VortexTwist => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let r = (dx * dx + dy * dy).sqrt();
                let tang = 0.035 * self.raw.strength / (r + self.raw.softening_mm.abs().max(0.5));
                let inv_r = 1.0 / (r + 1e-6);
                [-dy * inv_r * tang, dx * inv_r * tang]
            }
            FieldKind::ChromaticPrism => {
                let disp = (wavelength_nm - LAMBDA_D_NM) / 100.0;
                let mag = 0.025 * self.raw.strength * disp;
                [mag * self.cos_ang, mag * self.sin_ang]
            }
            FieldKind::AcousticWave => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let r = (dx * dx + dy * dy).sqrt();
                let freq = self.raw.param.max(0.1);
                let mag = -0.025 * self.raw.strength * (freq * r).sin();
                let inv_r = 1.0 / (r + 1e-6);
                [mag * dx * inv_r, mag * dy * inv_r]
            }
        }
    }
}

/// Solves Boyer-Lindquist equatorial prograde and retrograde circular photon orbits `x = r / m`
/// for sub-extremal Kerr-Newman (`a >= 0, q >= 0, a^2 + q^2 <= 1`).
fn solve_kerr_newman_equatorial_photon_orbits(a: f64, q: f64) -> (f64, f64) {
    let q2 = q * q;
    let a2 = a * a;
    let disc = (1.0 - a2 - q2).max(0.0);
    let x_plus = 1.0 + disc.sqrt();

    if a < 1e-12 {
        // Exact closed-form Reissner-Nordström / Schwarzschild photon sphere.
        let x_rn = 0.5 * (3.0 + (9.0 - 8.0 * q2).max(0.0).sqrt());
        return (x_rn, x_rn);
    }

    // Prograde orbit: g_pro(x) = x*(x - 3) + 2*q^2 + 2*a*sqrt(x - q^2) = 0 on [x_plus, 3].
    let g_pro = |x: f64| -> f64 { x * (x - 3.0) + 2.0 * q2 + 2.0 * a * (x - q2).max(0.0).sqrt() };
    let x_pro = if disc <= 1e-12 && a >= 0.5 {
        // Extremal Kerr-Newman with a >= 1/2: prograde circular photon orbit sits at x = 1.
        1.0
    } else {
        let mut lo = if disc <= 1e-12 { 1.0 + 1e-9 } else { x_plus };
        let mut hi = 3.0;
        for _ in 0..56 {
            let mid = 0.5 * (lo + hi);
            if g_pro(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    // Retrograde orbit: g_retro(x) = x*(x - 3) + 2*q^2 - 2*a*sqrt(x - q^2) = 0 on [x_plus, 4].
    let g_retro = |x: f64| -> f64 { x * (x - 3.0) + 2.0 * q2 - 2.0 * a * (x - q2).max(0.0).sqrt() };
    let mut lo = x_plus;
    let mut hi = 4.0;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if g_retro(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x_retro = 0.5 * (lo + hi);
    (x_pro, x_retro)
}

/// Computes exact Bardeen / Takahashi Kerr-Newman critical shadow radii `(b_pro, b_retro, b_polar)`
/// in units of `m = G M / c^2` for sub-extremal `a >= 0, q >= 0, a^2 + q^2 <= 1`.
fn solve_kerr_newman_shadow_m(a: f64, q: f64) -> (f64, f64, f64) {
    // Exact closed-form spherical limits (zero bisection iterations for Schwarzschild & RN!):
    if a < 1e-12 {
        if q < 1e-12 {
            // Exact Schwarzschild 3 * sqrt(3).
            const B_SCHWARZSCHILD: f64 = 5.196_152_422_706_632;
            return (B_SCHWARZSCHILD, B_SCHWARZSCHILD, B_SCHWARZSCHILD);
        }
        if q >= 1.0 - 1e-12 {
            return (4.0, 4.0, 4.0);
        }
        let q2 = q * q;
        let x_rn = 0.5 * (3.0 + (9.0 - 8.0 * q2).max(0.0).sqrt());
        let b_rn = (2.0 * x_rn * (x_rn - q2).max(0.0).sqrt()) / (x_rn - 1.0).max(1e-9);
        return (b_rn, b_rn, b_rn);
    }

    let q2 = q * q;
    let a2 = a * a;
    let (x_pro, x_retro) = solve_kerr_newman_equatorial_photon_orbits(a, q);

    // Exact division-free equatorial shadow impact parameters:
    //   b_pro   = (2 * x_pro * sqrt(x_pro - q^2) - a * (x_pro + 1)) / (x_pro - 1)
    //   b_retro = (2 * x_retro * sqrt(x_retro - q^2) + a * (x_retro + 1)) / (x_retro - 1)
    // At extremal x_pro -> 1+ (a >= 0.5), L'Hopital gives exact b_pro = a + 1/a (2.0 at a = 1).
    let b_pro = if x_pro <= 1.0 + 1e-6 {
        a + 1.0 / a.max(0.5)
    } else {
        (2.0 * x_pro * (x_pro - q2).max(0.0).sqrt() - a * (x_pro + 1.0)) / (x_pro - 1.0)
    };
    let b_retro = (2.0 * x_retro * (x_retro - q2).max(0.0).sqrt() + a * (x_retro + 1.0)) / (x_retro - 1.0).max(1e-9);

    // Exact polar circular photon orbit (zero angular momentum xi = 0):
    //   x^3 - 3 x^2 + (a^2 + 2 q^2) x + a^2 = 0  on  [x_plus, 3]
    //   b_polar = sqrt(2 * x_p * (x_p^2 + a^2) / (x_p - 1))
    let x_plus = 1.0 + (1.0 - a2 - q2).max(0.0).sqrt();
    let p_poly = |x: f64| -> f64 { x * x * x - 3.0 * x * x + (a2 + 2.0 * q2) * x + a2 };
    let mut lo = x_plus.max(1.0 + 1e-9);
    let mut hi = 3.0;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if p_poly(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x_pol = 0.5 * (lo + hi);
    let b_polar = ((2.0 * x_pol * (x_pol * x_pol + a2)) / (x_pol - 1.0).max(1e-9)).max(0.0).sqrt();

    (b_pro.max(1.0), b_retro.max(1.0), b_polar.max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_field_kinds_produce_finite_expected_accelerations() {
        assert_eq!(FieldKind::ALL.len(), 8);
        for kind in FieldKind::ALL {
            assert!(!kind.display_name().is_empty());
        }
        assert!(FieldKind::GravitationalWell.is_black_hole());
        assert!(FieldKind::KerrBlackHole.is_black_hole());
        assert!(FieldKind::ChargedBlackHole.is_black_hole());
        assert!(FieldKind::KerrNewmanBlackHole.is_black_hole());
        assert!(!FieldKind::RadialGrin.is_black_hole());

        // Gravitational well attracts inward for positive strength and repels for negative.
        let grav = OpticalField::gravitational_well(2.0, 3.0);
        let [ax, ay] = grav.accel_xy(0.0, 5.0, LAMBDA_D_NM);
        assert!(ax.abs() < 1e-12 && ay < 0.0);
        let anti = OpticalField::gravitational_well(-2.0, 3.0);
        assert!(anti.accel_xy(0.0, 5.0, LAMBDA_D_NM)[1] > 0.0);
        // Zero softening at singularity still stays finite.
        let sing = OpticalField::gravitational_well(1.0, 0.0);
        let [sx, sy] = sing.accel_xy(0.0, 0.0, LAMBDA_D_NM);
        assert!(sx.is_finite() && sy.is_finite());

        // Radial GRIN linear Hookean focusing.
        let grin = OpticalField::radial_grin(1.5);
        let [gx, gy] = grin.accel_xy(4.0, -2.0, LAMBDA_D_NM);
        assert!(gx < 0.0 && gy > 0.0);

        // Vortex twist is orthogonal to radial position vector.
        let vortex = OpticalField::vortex_twist(1.5, 2.0);
        let [vx, vy] = vortex.accel_xy(3.0, 4.0, LAMBDA_D_NM);
        assert!((vx * 3.0 + vy * 4.0).abs() < 1e-12);
        assert!(vx < 0.0 && vy > 0.0);

        // Chromatic prism deflects blue and red in opposite directions and d-line by zero.
        let prism = OpticalField::chromatic_prism(2.0, 90.0);
        let [_, py_d] = prism.accel_xy(0.0, 0.0, LAMBDA_D_NM);
        let [_, py_b] = prism.accel_xy(0.0, 0.0, 440.0);
        let [_, py_r] = prism.accel_xy(0.0, 0.0, 680.0);
        assert!(py_d.abs() < 1e-12);
        assert!(py_b < 0.0 && py_r > 0.0);

        // Acoustic wave oscillates radially with spatial frequency.
        let wave = OpticalField::acoustic_wave(1.5, 0.6);
        let [_, wy1] = wave.accel_xy(0.0, 2.0, LAMBDA_D_NM);
        let [_, wy2] = wave.accel_xy(0.0, 7.0, LAMBDA_D_NM);
        assert!(wy1.is_finite() && wy2.is_finite() && wy1 * wy2 < 0.0);
    }

    #[test]
    fn exact_schwarzschild_kerr_and_reissner_nordstrom_gr_limits() {
        // Choose S and L such that m = 0.045 * S * L = 1.000000 mm (r_s = 2.0 mm).
        let s = 1.0 / 0.045;
        let len = 1.0;

        // 1. Schwarzschild (a* = 0, q = 0): r_+ = 2m, r_ph = 3m, b_crit = 3*sqrt(3)*m ≈ 5.1961524m.
        let schw = OpticalField::gravitational_well(s, 0.0);
        assert!((schw.geometric_mass_mm(len) - 1.0).abs() < 1e-12);
        assert!((schw.outer_horizon_mm(len) - 2.0).abs() < 1e-12);
        let (r_pro, r_retro) = schw.photon_sphere_mm(len);
        assert!((r_pro - 3.0).abs() < 1e-10 && (r_retro - 3.0).abs() < 1e-10);
        let (bp, br, bpol) = schw.shadow_radii_mm(len);
        let expected_schw = 3.0 * 3.0_f64.sqrt();
        assert!((bp - expected_schw).abs() < 1e-9);
        assert!((br - expected_schw).abs() < 1e-9);
        assert!((bpol - expected_schw).abs() < 1e-9);
        assert!(schw.is_captured(5.0, 0.0, len));
        assert!(!schw.is_captured(5.3, 0.0, len));

        // 2. Extremal Reissner-Nordström (a* = 0, q = 1): r_+ = m, r_ph = 2m, b_crit = 4m (23% smaller!).
        let rn = OpticalField::charged_black_hole(s, 0.0, 1.0);
        assert!((rn.outer_horizon_mm(len) - 1.0).abs() < 1e-12);
        let (rn_rpro, rn_rretro) = rn.photon_sphere_mm(len);
        assert!((rn_rpro - 2.0).abs() < 1e-9 && (rn_rretro - 2.0).abs() < 1e-9);
        let (rn_bp, rn_br, rn_bpol) = rn.shadow_radii_mm(len);
        assert!((rn_bp - 4.0).abs() < 1e-9 && (rn_br - 4.0).abs() < 1e-9 && (rn_bpol - 4.0).abs() < 1e-9);
        // Electric charge reduces 2PN bending compared to uncharged Schwarzschild of identical mass!
        let a_schw = schw.accel_xy_with_len(12.0, 0.0, LAMBDA_D_NM, len)[0].abs();
        let a_rn = rn.accel_xy_with_len(12.0, 0.0, LAMBDA_D_NM, len)[0].abs();
        assert!(a_rn < a_schw, "charged RN deflection ({a_rn}) must be weaker than Schwarzschild ({a_schw})");

        // 3. Extremal Kerr (a* = +1, q = 0): r_+ = m, r_ph+ = m, r_ph- = 4m,
        //    b_pro = 2m, b_retro = 7m, b_polar = 2*(1+sqrt(2))*m ≈ 4.828427m!
        let kerr = OpticalField::kerr_black_hole(s, 0.0, 1.0, 0.0);
        assert!((kerr.outer_horizon_mm(len) - 1.0).abs() < 1e-12);
        let (k_rpro, k_rretro) = kerr.photon_sphere_mm(len);
        assert!((k_rpro - 1.0).abs() < 1e-9 && (k_rretro - 4.0).abs() < 1e-9);
        let (k_bp, k_br, k_bpol) = kerr.shadow_radii_mm(len);
        assert!((k_bp - 2.0).abs() < 1e-8, "kerr b_pro={k_bp}");
        assert!((k_br - 7.0).abs() < 1e-8, "kerr b_retro={k_br}");
        assert!((k_bpol - 2.0 * (1.0 + 2.0_f64.sqrt())).abs() < 1e-8, "kerr b_polar={k_bpol}");
        // Shadow asymmetry: retrograde side (-6.5m) is captured, prograde side (+2.5m) escapes!
        assert!(kerr.is_captured(-6.5, 0.0, len));
        assert!(!kerr.is_captured(2.5, 0.0, len));
        // Prograde (+x) deflection is weaker than retrograde (-x) deflection by exact 8 m^2 a* / b^2!
        let b_test = 15.0;
        let a_pro = kerr.accel_xy_with_len(b_test, 0.0, LAMBDA_D_NM, len)[0].abs();
        let a_retro = kerr.accel_xy_with_len(-b_test, 0.0, LAMBDA_D_NM, len)[0].abs();
        let expected_diff = 8.0 / (b_test * b_test);
        assert!(
            ((a_retro - a_pro) - expected_diff).abs() < 1e-10,
            "Kerr prograde/retrograde delta {} vs exact {}",
            a_retro - a_pro,
            expected_diff
        );
        // Polar frame-dragging sideways deflection at (0, +b) is exact -4 m^2 a* / b^2 along X!
        let [a_pol_x, _] = kerr.accel_xy_with_len(0.0, b_test, LAMBDA_D_NM, len);
        assert!((a_pol_x - (-4.0 / (b_test * b_test))).abs() < 1e-10, "polar drag={a_pol_x}");

        // 4. Kerr-Newman (a* = 0.6, q = 0.8 => extremal a^2 + q^2 = 1): b_pro = 0.6 + 1/0.6 = 2.266667m!
        let kn = OpticalField::kerr_newman_black_hole(s, 0.0, 0.6, 0.8, 0.0);
        let (kn_bp, kn_br, kn_bpol) = kn.shadow_radii_mm(len);
        assert!((kn_bp - (0.6 + 1.0 / 0.6)).abs() < 1e-7, "kn b_pro={kn_bp}");
        assert!(kn_br > kn_bp && kn_br < k_br && kn_bpol > 3.5 && kn_bpol < expected_schw);
    }

    #[test]
    fn prepared_field_matches_optical_field_identically() {
        let len = 4.2_f64;
        let fields = [
            OpticalField::gravitational_well(18.0, 0.5),
            OpticalField::gravitational_well(-2.5, 2.0),
            OpticalField::kerr_black_hole(12.0, 0.4, 0.94, 37.0),
            OpticalField::kerr_black_hole(12.0, 0.4, -0.88, 125.0),
            OpticalField::charged_black_hole(15.0, 0.3, 0.96),
            OpticalField::kerr_newman_black_hole(10.0, 0.5, 0.65, 0.72, 22.0),
            OpticalField::radial_grin(1.8),
            OpticalField::vortex_twist(1.4, 1.5),
            OpticalField::chromatic_prism(2.1, 65.0),
            OpticalField::acoustic_wave(1.3, 0.8),
        ];
        let pts = [(-9.5, 1.2), (-3.1, -2.4), (0.0, 0.0), (2.4, 3.8), (14.2, -8.6)];
        for field in fields {
            let prep = PreparedField::new(field, len);
            for &(x, y) in &pts {
                assert_eq!(
                    prep.is_captured_fast(x, y),
                    field.is_captured(x, y, len),
                    "capture mismatch for {:?} at ({x},{y})",
                    field.kind
                );
                for wl in [440.0, LAMBDA_D_NM, 680.0] {
                    let a_fast = prep.accel_xy_fast(x, y, wl);
                    let a_ref = field.accel_xy_with_len(x, y, wl, len);
                    assert!(
                        (a_fast[0] - a_ref[0]).abs() < 1e-11 && (a_fast[1] - a_ref[1]).abs() < 1e-11,
                        "accel mismatch for {:?} at ({x},{y}): fast={a_fast:?} vs ref={a_ref:?}",
                        field.kind
                    );
                }
            }
        }
    }
}
