//! Optical surfaces, even-asphere sag profiles, and polygonal iris diaphragm geometry.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::field::OpticalField;
use crate::glass::Glass;

/// Even-asphere polynomial surface departure from a base conic/sphere:
/// `z(r) = (c * r^2) / (1 + sqrt(1 - (1 + k) * c^2 * r^2)) + a4*r^4 + a6*r^6 + a8*r^8 + a10*r^10`
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AsphereTerms {
    /// Conic constant `k` (`0.0` for sphere, `-1.0` for paraboloid).
    pub conic: f64,
    /// 4th-order radial coefficient `A_4` (mm^-3).
    pub a4: f64,
    /// 6th-order radial coefficient `A_6` (mm^-5).
    pub a6: f64,
    /// 8th-order radial coefficient `A_8` (mm^-7).
    pub a8: f64,
    /// 10th-order radial coefficient `A_10` (mm^-9).
    pub a10: f64,
}

impl AsphereTerms {
    /// Returns `true` if all aspheric coefficients are zero (pure sphere).
    pub fn is_spherical(&self) -> bool {
        self.conic == 0.0 && self.a4 == 0.0 && self.a6 == 0.0 && self.a8 == 0.0 && self.a10 == 0.0
    }
}

/// Type of sequential optical surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SurfaceKind {
    /// Refractive boundary between previous medium and `OpticalSurface::glass`.
    /// `radius_mm == 0.0` or `!radius_mm.is_finite()` represents a flat optical surface.
    Refract { radius_mm: f64, asphere: Option<AsphereTerms> },
    /// Mechanical aperture stop containing the iris diaphragm.
    Stop,
    /// Open-air continuous refractive / relativistic optical force field slab integrated via RK4.
    Field(OpticalField),
}

impl SurfaceKind {
    /// Convenience constructor for a spherical refractive surface.
    pub fn sphere(radius_mm: f64) -> Self {
        Self::Refract { radius_mm, asphere: None }
    }

    /// Convenience constructor for a flat refractive surface.
    pub fn flat() -> Self {
        Self::Refract { radius_mm: 0.0, asphere: None }
    }

    /// Convenience constructor for an even-asphere refractive surface.
    pub fn asphere(radius_mm: f64, terms: AsphereTerms) -> Self {
        Self::Refract { radius_mm, asphere: Some(terms) }
    }

    /// Vertex curvature `c = 1 / R` (zero for flat surfaces, stop, or optical fields).
    pub fn curvature(&self) -> f64 {
        match *self {
            Self::Refract { radius_mm, .. } => {
                if radius_mm == 0.0 || !radius_mm.is_finite() {
                    0.0
                } else {
                    1.0 / radius_mm
                }
            }
            Self::Stop | Self::Field(_) => 0.0,
        }
    }

    /// Evaluates the surface axial sag `z(r)` (mm relative to surface vertex) at radial distance `r`.
    /// Returns `None` if `r` lies beyond the valid spherical/conic domain.
    pub fn sag(&self, r: f64) -> Option<f64> {
        let Self::Refract { asphere, .. } = *self else {
            return Some(0.0);
        };
        let c = self.curvature();
        let r2 = r * r;
        let k = asphere.map_or(0.0, |a| a.conic);
        let rad = 1.0 - (1.0 + k) * c * c * r2;
        if rad <= 0.0 {
            return None;
        }
        let base = (c * r2) / (1.0 + rad.sqrt());
        if let Some(a) = asphere {
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let r8 = r4 * r4;
            let r10 = r8 * r2;
            Some(base + a.a4 * r4 + a.a6 * r6 + a.a8 * r8 + a.a10 * r10)
        } else {
            Some(base)
        }
    }

    /// Evaluates `(1 / r) * dz/dr` without any division-by-zero singularity at `r = 0`.
    pub fn sag_slope_over_r(&self, r2: f64) -> Option<f64> {
        let Self::Refract { asphere, .. } = *self else {
            return Some(0.0);
        };
        let c = self.curvature();
        let k = asphere.map_or(0.0, |a| a.conic);
        let rad = 1.0 - (1.0 + k) * c * c * r2;
        if rad <= 1e-12 {
            return None;
        }
        let base = c / rad.sqrt();
        if let Some(a) = asphere {
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let r8 = r4 * r4;
            Some(base + 4.0 * a.a4 * r2 + 6.0 * a.a6 * r4 + 8.0 * a.a8 * r6 + 10.0 * a.a10 * r8)
        } else {
            Some(base)
        }
    }
}

/// A single sequential surface in an optical lens prescription.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpticalSurface {
    /// Refractive surface geometry or aperture stop.
    pub kind: SurfaceKind,
    /// Axial center thickness (mm) to the next surface (or nominal infinity BFL for the final surface).
    pub thickness_mm: f64,
    /// Medium following this surface (glass or air).
    pub glass: Glass,
    /// Mechanical clear semi-diameter (mm) clipping off-axis rays.
    pub semi_diameter_mm: f64,
}

impl OpticalSurface {
    /// Convenience constructor for a spherical surface.
    pub fn sphere(radius_mm: f64, thickness_mm: f64, glass: Glass, semi_diameter_mm: f64) -> Self {
        Self { kind: SurfaceKind::sphere(radius_mm), thickness_mm, glass, semi_diameter_mm }
    }

    /// Convenience constructor for a flat surface.
    pub fn flat(thickness_mm: f64, glass: Glass, semi_diameter_mm: f64) -> Self {
        Self { kind: SurfaceKind::flat(), thickness_mm, glass, semi_diameter_mm }
    }

    /// Convenience constructor for an even-asphere surface.
    pub fn asphere(
        radius_mm: f64,
        terms: AsphereTerms,
        thickness_mm: f64,
        glass: Glass,
        semi_diameter_mm: f64,
    ) -> Self {
        Self { kind: SurfaceKind::asphere(radius_mm, terms), thickness_mm, glass, semi_diameter_mm }
    }

    /// Convenience constructor for an aperture stop in air.
    pub fn stop(thickness_mm: f64, semi_diameter_mm: f64) -> Self {
        Self { kind: SurfaceKind::Stop, thickness_mm, glass: Glass::air(), semi_diameter_mm }
    }

    /// Convenience constructor for an open-air continuous optical field slab of length `length_mm`.
    pub fn field(field: OpticalField, length_mm: f64, semi_diameter_mm: f64) -> Self {
        Self { kind: SurfaceKind::Field(field), thickness_mm: length_mm, glass: Glass::air(), semi_diameter_mm }
    }
}

/// Aperture iris diaphragm blade geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IrisShape {
    /// Number of diaphragm blades (e.g. 6, 8, or 9).
    pub blades: u32,
    /// Blade curvature in `[0.0, 1.0]` (`0.0` = straight polygonal blades, `1.0` = circular).
    pub roundness: f64,
}

impl IrisShape {
    /// Creates a new `IrisShape`, clamping `roundness` to `[0.0, 1.0]`.
    pub fn new(blades: u32, roundness: f64) -> Self {
        Self { blades, roundness: roundness.clamp(0.0, 1.0) }
    }

    /// Returns `true` if point `(x, y)` on the stop plane passes through the iris aperture.
    ///
    /// - `stop_radius`: effective circular stop radius (mm) for the current f-number.
    /// - `open_fraction`: `stop_radius / full_open_stop_radius` in `(0.0, 1.0]`.
    ///   Wide open (`open_fraction -> 1.0`) uses the circular mechanical stop; stopping down
    ///   smoothly engages the area-matched polygonal blade geometry so stopped-down bokeh
    ///   exhibits crisp polygonal shapes while preserving true f-stop transmission area.
    pub fn contains_point(&self, x: f64, y: f64, stop_radius: f64, open_fraction: f64) -> bool {
        if stop_radius <= 0.0 {
            return false;
        }
        let r = (x * x + y * y).sqrt();
        if self.blades < 3 || open_fraction >= 0.995 || self.roundness >= 0.999 {
            return r <= stop_radius;
        }

        // Engage polygonal iris blades smoothly over the first ~0.8 stop down from wide open.
        let blade_engagement = ((1.0 - open_fraction.clamp(0.0, 1.0)) / 0.25).clamp(0.0, 1.0);
        let eff_roundness = 1.0 - blade_engagement * (1.0 - self.roundness.clamp(0.0, 1.0));
        if eff_roundness >= 0.999 {
            return r <= stop_radius;
        }

        let n = self.blades as f64;
        let half_sector = PI / n;
        let sector = 2.0 * half_sector;

        // Area-matched regular N-gon apothem so Area(N-gon) == pi * stop_radius^2.
        let apothem = stop_radius * (PI / (n * half_sector.tan())).sqrt();

        // Fold polar angle into [-half_sector, +half_sector] with a symmetric horizontal top edge.
        let mut theta = y.atan2(x) + half_sector;
        theta = theta.rem_euclid(sector) - half_sector;

        let poly_r = apothem / theta.cos();
        let eff_r = (1.0 - eff_roundness) * poly_r + eff_roundness * stop_radius;
        r <= eff_r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_open_iris_is_circular_and_stopped_down_is_polygonal() {
        let iris = IrisShape::new(6, 0.0);
        let r = 10.0;
        // Wide open: pure circle of radius 10.
        assert!(iris.contains_point(9.99, 0.0, r, 1.0));
        assert!(!iris.contains_point(10.01, 0.0, r, 1.0));

        // Stopped down (open_fraction = 0.5): hexagon with apothem < 10 and corner > 10.
        let apothem = r * (PI / (6.0 * (PI / 6.0).tan())).sqrt();
        assert!(apothem < r);
        // Check area matches pi * r^2 via grid integration.
        let steps = 200;
        let lim = 12.0;
        let step = (2.0 * lim) / steps as f64;
        let mut inside = 0usize;
        for iy in 0..steps {
            let y = -lim + (iy as f64 + 0.5) * step;
            for ix in 0..steps {
                let x = -lim + (ix as f64 + 0.5) * step;
                if iris.contains_point(x, y, r, 0.5) {
                    inside += 1;
                }
            }
        }
        let area = inside as f64 * step * step;
        let expected = PI * r * r;
        assert!((area - expected).abs() / expected < 0.01, "area={area}, expected={expected}");
    }

    #[test]
    fn asphere_sag_matches_sphere_when_zero_terms() {
        let sphere = SurfaceKind::sphere(40.0);
        let asph = SurfaceKind::asphere(40.0, AsphereTerms::default());
        for r in [0.0, 5.0, 12.0, 20.0] {
            assert!((sphere.sag(r).unwrap() - asph.sag(r).unwrap()).abs() < 1e-12);
            assert!((sphere.sag_slope_over_r(r * r).unwrap() - asph.sag_slope_over_r(r * r).unwrap()).abs() < 1e-12);
        }
    }
}
