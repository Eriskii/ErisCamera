//! Open-air continuous refractive / relativistic optical force fields propagated via RK4 integration.

use serde::{Deserialize, Serialize};

use crate::glass::LAMBDA_D_NM;

/// Physical force-field family acting on optical rays propagating through an open-air slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FieldKind {
    /// Relativistic softened gravitational lens well (`a ~ -strength * r / (r^2 + soft^2)`).
    /// Negative strength acts as repulsive anti-gravity.
    GravitationalWell,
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
    /// All 5 supported open-air optical field kinds in UI display order.
    pub const ALL: [FieldKind; 5] =
        [Self::GravitationalWell, Self::RadialGrin, Self::VortexTwist, Self::ChromaticPrism, Self::AcousticWave];

    /// Human-readable display name for UI inspectors and diagrams.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::GravitationalWell => "Gravitational Well",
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
    pub strength: f64,
    /// Core softening radius in millimeters (prevents infinite acceleration at the singularity).
    pub softening_mm: f64,
    /// Horizontal center offset in millimeters.
    pub offset_x_mm: f64,
    /// Vertical center offset in millimeters.
    pub offset_y_mm: f64,
    /// Kind-specific parameter (dispersion angle in degrees for `ChromaticPrism`,
    /// spatial frequency in rad/mm for `AcousticWave`).
    pub param: f64,
}

impl OpticalField {
    /// Constructs a softened gravitational well centered on the optical axis.
    pub fn gravitational_well(strength: f64, softening_mm: f64) -> Self {
        Self {
            kind: FieldKind::GravitationalWell,
            strength,
            softening_mm,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
            param: 0.0,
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
        }
    }

    /// Constructs an azimuthal vortex twist field centered on the optical axis.
    pub fn vortex_twist(strength: f64, softening_mm: f64) -> Self {
        Self { kind: FieldKind::VortexTwist, strength, softening_mm, offset_x_mm: 0.0, offset_y_mm: 0.0, param: 0.0 }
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
        }
    }

    /// Evaluates transverse ray slope acceleration `d(dx/dz, dy/dz)/dz` in `mm^-1` at `(x, y)`
    /// for a ray of wavelength `wavelength_nm`.
    #[inline]
    pub fn accel_xy(&self, x: f64, y: f64, wavelength_nm: f64) -> [f64; 2] {
        match self.kind {
            FieldKind::GravitationalWell => {
                let dx = x - self.offset_x_mm;
                let dy = y - self.offset_y_mm;
                let soft = self.softening_mm;
                let r2 = (dx * dx + dy * dy + soft * soft).max(1e-6);
                let scale = -0.18 * self.strength / r2;
                [scale * dx, scale * dy]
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_field_kinds_produce_finite_expected_accelerations() {
        assert_eq!(FieldKind::ALL.len(), 5);
        for kind in FieldKind::ALL {
            assert!(!kind.display_name().is_empty());
        }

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
}
