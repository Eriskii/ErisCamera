//! Optical glass catalog and physically anchored 3-term dispersion curves.

use serde::{Deserialize, Serialize};

/// Fraunhofer d-line wavelength (Helium yellow) in nanometers.
pub const LAMBDA_D_NM: f64 = 587.5618;
/// Fraunhofer F-line wavelength (Hydrogen blue) in nanometers.
pub const LAMBDA_F_NM: f64 = 486.1327;
/// Fraunhofer C-line wavelength (Hydrogen red) in nanometers.
pub const LAMBDA_C_NM: f64 = 656.2725;
/// Fraunhofer g-line wavelength (Mercury violet) in nanometers.
pub const LAMBDA_G_NM: f64 = 435.8343;

/// Physical bulk spectral absorption and volumetric Mie/Rayleigh scattering parameters for an
/// optical material (used when realistic material optics are enabled).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaterialOptics {
    /// Beer-Lambert absorption coefficients `mu_a(lambda)` in `mm^-1` at the 7 standard tracing
    /// wavelengths `[440, 480, 520, 560, 600, 640, 680]` nm (`T = exp(-mu_a * path_mm)`).
    pub absorption_per_mm: [f64; 7],
    /// Volumetric Mie / Rayleigh scattering coefficient `mu_s` in `mm^-1` (`0.0` for clear media).
    pub scatter_per_mm: f64,
    /// Characteristic single-scatter angular width in radians for forward-peaked scattering.
    pub scatter_angle_rad: f64,
    /// Linear RGB tint of multiple-scattered volumetric subsurface glow (e.g. cheddar amber or
    /// milky mozzarella ivory).
    pub scatter_tint_rgb: [f32; 3],
}

impl MaterialOptics {
    /// Completely lossless, non-scattering idealized dielectric medium.
    pub const CLEAR: Self = Self {
        absorption_per_mm: [0.0; 7],
        scatter_per_mm: 0.0,
        scatter_angle_rad: 0.0,
        scatter_tint_rgb: [1.0, 1.0, 1.0],
    };

    /// Evaluates the Beer-Lambert absorption coefficient `mu_a` (`mm^-1`) at arbitrary
    /// `wavelength_nm` by piecewise-linear interpolation across the 7 anchor wavelengths.
    #[inline]
    pub fn absorption_at(&self, wavelength_nm: f64) -> f64 {
        const WL: [f64; 7] = [440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0];
        if wavelength_nm <= WL[0] {
            return self.absorption_per_mm[0];
        }
        if wavelength_nm >= WL[6] {
            return self.absorption_per_mm[6];
        }
        let pos = (wavelength_nm - WL[0]) / 40.0;
        let i0 = (pos.floor() as usize).min(5);
        let t = (pos - i0 as f64).clamp(0.0, 1.0);
        self.absorption_per_mm[i0] * (1.0 - t) + self.absorption_per_mm[i0 + 1] * t
    }
}

/// Optical glass medium defined by refractive index `n_d`, Abbe number `v_d`,
/// and optional relative partial dispersion `P_{g,F}` for accurate violet/blue curvature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Glass {
    /// Human-readable Schott or generic glass designation (e.g. `"N-BK7"`, `"Air"`).
    pub name: String,
    /// Refractive index at the Fraunhofer d-line (587.5618 nm).
    pub n_d: f64,
    /// Abbe number `V_d = (n_d - 1) / (n_F - n_C)`. Zero for air/vacuum.
    pub v_d: f64,
    /// Relative partial dispersion `P_{g,F} = (n_g - n_F) / (n_F - n_C)`.
    /// When `None`, derived from the Schott normal glass line `0.6438 - 0.001682 * v_d`.
    pub p_g_f: Option<f64>,
}

impl Glass {
    /// Air / vacuum medium (`n = 1.0` at all wavelengths).
    pub fn air() -> Self {
        Self { name: "Air".to_string(), n_d: 1.0, v_d: 0.0, p_g_f: None }
    }

    /// Pure liquid water at 20 °C (`n_d = 1.33304`, `V_d = 55.79`, `P_{g,F} = 0.5243`,
    /// Daimon & Masumura / IAPWS optical constants).
    pub fn water() -> Self {
        Self::with_partial_dispersion("Water (H2O)", 1.33304, 55.79, 0.5243)
    }

    /// Construct a custom optical glass from `n_d` and Abbe number `v_d`
    /// using the Schott normal glass line for violet partial dispersion.
    pub fn from_nd_vd(name: impl Into<String>, n_d: f64, v_d: f64) -> Self {
        Self { name: name.into(), n_d, v_d, p_g_f: None }
    }

    /// Construct an optical glass with an explicit relative partial dispersion `P_{g,F}`.
    pub fn with_partial_dispersion(name: impl Into<String>, n_d: f64, v_d: f64, p_g_f: f64) -> Self {
        Self { name: name.into(), n_d, v_d, p_g_f: Some(p_g_f) }
    }

    /// Schott N-BK7 borosilicate crown.
    pub fn n_bk7() -> Self {
        Self::with_partial_dispersion("N-BK7", 1.51680, 64.17, 0.5349)
    }

    /// Schott N-SK16 dense crown.
    pub fn n_sk16() -> Self {
        Self::with_partial_dispersion("N-SK16", 1.62041, 60.32, 0.5427)
    }

    /// Schott N-LAK9 lanthanum crown.
    pub fn n_lak9() -> Self {
        Self::with_partial_dispersion("N-LAK9", 1.69100, 54.71, 0.5484)
    }

    /// Schott N-LAF2 lanthanum flint.
    pub fn n_laf2() -> Self {
        Self::with_partial_dispersion("N-LAF2", 1.74400, 44.85, 0.5641)
    }

    /// Schott N-LASF44 high-index lanthanum dense flint.
    pub fn n_lasf44() -> Self {
        Self::with_partial_dispersion("N-LASF44", 1.80420, 46.50, 0.5582)
    }

    /// Schott N-LASF41 high-index lanthanum dense flint.
    pub fn n_lasf41() -> Self {
        Self::with_partial_dispersion("N-LASF41", 1.83500, 43.13, 0.5638)
    }

    /// Schott N-SF6 dense flint.
    pub fn n_sf6() -> Self {
        Self::with_partial_dispersion("N-SF6", 1.80518, 25.36, 0.6149)
    }

    /// Schott N-SF11 dense flint.
    pub fn n_sf11() -> Self {
        Self::with_partial_dispersion("N-SF11", 1.78472, 25.68, 0.6137)
    }

    /// Schott N-F2 flint.
    pub fn n_f2() -> Self {
        Self::with_partial_dispersion("N-F2", 1.62004, 36.37, 0.5829)
    }

    /// Schott N-BAF10 barium flint.
    pub fn n_baf10() -> Self {
        Self::with_partial_dispersion("N-BAF10", 1.67003, 47.11, 0.5629)
    }

    /// Schott N-SF1 dense flint.
    pub fn n_sf1() -> Self {
        Self::with_partial_dispersion("N-SF1", 1.71736, 29.62, 0.6020)
    }

    /// Schott N-SF57 extra-dense flint.
    pub fn n_sf57() -> Self {
        Self::with_partial_dispersion("N-SF57", 1.84666, 23.78, 0.6204)
    }

    /// Radioactive thorium-doped lanthanum crown (`ThO₂`-LaK, Kodak EK-33 / Ohara LaK8 family;
    /// `n_d = 1.7130`, `V_d = 53.9`). Exhibits authentic aged radiation-induced amber F-center
    /// blue/violet Beer-Lambert absorption with crystal-clear zero-haze imaging.
    pub fn thoriated_lak() -> Self {
        Self::with_partial_dispersion("Thoriated LaK (ThO₂)", 1.71300, 53.90, 0.5480)
    }

    /// Radioactive thorium-oxide heavy lanthanum flint (`ThO₂`-LaSF, classic Aero-Ektar /
    /// Super-Takumar rear element glass; `n_d = 1.7725`, `V_d = 49.6`). Exhibits strong
    /// radiation-induced golden-tea color-center blue/violet absorption with zero turbidity.
    pub fn thoriated_lasf() -> Self {
        Self::with_partial_dispersion("Thoriated LaSF (ThO₂)", 1.77250, 49.60, 0.5530)
    }

    /// Crystalline calcium fluorite (`CaF₂`, `n_d = 1.43387`, `V_d = 95.23`, `P_{g,F} = 0.5380`)
    /// with anomalous partial dispersion for true apochromatic secondary-spectrum correction.
    pub fn caf2() -> Self {
        Self::with_partial_dispersion("CaF₂ (Fluorite)", 1.43387, 95.23, 0.5380)
    }

    /// Schott N-FK51A fluorophosphate extra-low-dispersion (ED/UD) crown (`n_d = 1.48656`,
    /// `V_d = 84.47`, `P_{g,F} = 0.5352`) for apochromatic lenses and fast telephotos.
    pub fn n_fk51a() -> Self {
        Self::with_partial_dispersion("N-FK51A (ED)", 1.48656, 84.47, 0.5352)
    }

    /// Returns `true` if this glass contains radioactive thorium oxide (`ThO₂`).
    #[inline]
    pub fn is_thoriated(&self) -> bool {
        self.name.contains("Thoriated") || self.name.contains("ThO₂") || self.name.contains("ThO2")
    }

    /// Returns `true` if this glass is a crystalline fluorite or fluorophosphate ED/UD glass.
    #[inline]
    pub fn is_fluorite_ed(&self) -> bool {
        self.name.contains("CaF₂") || self.name.contains("CaF2") || self.name.contains("FK51") || self.v_d >= 80.0
    }

    /// Clarified liquid cheddar cheese emulsion at ~65°C (`n_d = 1.4620`, `V_d = 46.5`, butterfat-casein matrix).
    pub fn liquid_cheddar() -> Self {
        Self::from_nd_vd("Liquid Cheddar", 1.4620, 46.5)
    }

    /// Melted mozzarella stretch-curd emulsion (`n_d = 1.4180`, `V_d = 51.2`, higher-moisture dairy matrix).
    pub fn melted_mozzarella() -> Self {
        Self::from_nd_vd("Melted Mozzarella", 1.4180, 51.2)
    }

    /// Negative-index Veselago metamaterial (`n_d = -1.50`, `V_d = 35.0`) exhibiting reversed Snell refraction.
    pub fn metamaterial_neg() -> Self {
        Self::from_nd_vd("Metamaterial (n=-1.5)", -1.50, 35.0)
    }

    /// Extreme-dispersion hyper-prism glass (`n_d = 1.95`, `V_d = 4.0`) for dramatic spectral splitting.
    pub fn hyper_prism() -> Self {
        Self::from_nd_vd("Hyper-Prism (Vd=4)", 1.95, 4.0)
    }

    /// Ultra-high-index exotic optical medium (`n_d = 3.20`, `V_d = 48.0`).
    pub fn unobtainium() -> Self {
        Self::from_nd_vd("Unobtainium (n=3.2)", 3.20, 48.0)
    }

    /// Anomalous negative-dispersion flint (`n_d = 1.75`, `V_d = -12.0`) where red refracts more strongly than blue.
    pub fn anomalous_flint() -> Self {
        Self::from_nd_vd("Anomalous (Vd=-12)", 1.75, -12.0)
    }

    /// Sub-unity optical plasma medium (`n_d = 0.65`, `V_d = 25.0`) with refractive index below vacuum.
    pub fn plasma_sub_unity() -> Self {
        Self::from_nd_vd("Sub-Unity Plasma (n=0.65)", 0.65, 25.0)
    }

    /// Returns the complete glass catalog: Air, Water, Liquid Cheeses, 14 Schott/ED/Fluorite glasses,
    /// 2 radioactive thoriated glasses, and 5 exotic lab media (25 entries total).
    pub fn catalog() -> Vec<Self> {
        vec![
            Self::air(),
            Self::water(),
            Self::liquid_cheddar(),
            Self::melted_mozzarella(),
            Self::thoriated_lak(),
            Self::thoriated_lasf(),
            Self::caf2(),
            Self::n_fk51a(),
            Self::n_bk7(),
            Self::n_sk16(),
            Self::n_lak9(),
            Self::n_laf2(),
            Self::n_lasf44(),
            Self::n_lasf41(),
            Self::n_sf6(),
            Self::n_sf11(),
            Self::n_f2(),
            Self::n_baf10(),
            Self::n_sf1(),
            Self::n_sf57(),
            Self::metamaterial_neg(),
            Self::hyper_prism(),
            Self::unobtainium(),
            Self::anomalous_flint(),
            Self::plasma_sub_unity(),
        ]
    }

    /// Returns `true` if this medium is air/vacuum (`n_d ≈ 1.0` and `v_d ≈ 0.0`).
    pub fn is_air(&self) -> bool {
        (self.n_d - 1.0).abs() < 1e-6 && self.v_d.abs() < 1e-6
    }

    /// Effective relative partial dispersion `P_{g,F}`.
    pub fn partial_dispersion_gf(&self) -> f64 {
        self.p_g_f.unwrap_or_else(|| (0.6438 - 0.001682 * self.v_d.abs()).clamp(0.45, 0.72))
    }

    /// Returns the 3-term Cauchy dispersion coefficients `(A, B, C)` in micrometers such that
    /// `n(lambda_um) = A + B / lambda_um^2 + C / lambda_um^4` satisfies:
    /// - `n(lambda_d) == n_d`
    /// - `(n_d - 1) / (n(lambda_F) - n(lambda_C)) == v_d` (for positive `n_d`)
    /// - `(n(lambda_g) - n(lambda_F)) / (n(lambda_F) - n(lambda_C)) == P_{g,F}`
    pub fn cauchy_coeffs(&self) -> (f64, f64, f64) {
        if self.is_air() {
            return (1.0, 0.0, 0.0);
        }
        if self.v_d.abs() < 1e-3 {
            return (self.n_d, 0.0, 0.0);
        }

        let inv_sq = |nm: f64| -> f64 {
            let um = nm * 1e-3;
            1.0 / (um * um)
        };

        let x_c = inv_sq(LAMBDA_C_NM);
        let x_d = inv_sq(LAMBDA_D_NM);
        let x_f = inv_sq(LAMBDA_F_NM);
        let x_g = inv_sq(LAMBDA_G_NM);

        let dn_fc =
            if self.n_d > 0.0 { (self.n_d - 1.0) / self.v_d } else { (self.n_d.abs() - 1.0).max(0.25) / self.v_d };
        let p_gf = self.partial_dispersion_gf();

        let slope_fc = dn_fc / (x_f - x_c);
        let slope_gf = (p_gf * dn_fc) / (x_g - x_f);

        let c = (slope_gf - slope_fc) / (x_g - x_c);
        let b = slope_fc - c * (x_f + x_c);
        let a = self.n_d - b * x_d - c * x_d * x_d;
        (a, b, c)
    }

    /// Computes the refractive index at `wavelength_nm` (typically 400–720 nm).
    /// Clamps `|n|` away from zero (`>= 0.05`) so Snell's law never divides by zero.
    pub fn refractive_index(&self, wavelength_nm: f64) -> f64 {
        if self.is_air() {
            return 1.0;
        }
        let (a, b, c) = self.cauchy_coeffs();
        let um = wavelength_nm * 1e-3;
        let x = 1.0 / (um * um);
        let n = a + b * x + c * x * x;
        if !n.is_finite() {
            return 1.0;
        }
        if n.abs() < 0.05 { 0.05_f64.copysign(n) } else { n }
    }

    /// Returns the physical Beer-Lambert spectral absorption and volumetric Mie scattering
    /// properties for this optical medium (used when realistic material optics are enabled).
    ///
    /// Anchored to published optical transmission and food-emulsion optics:
    /// - `Air`: zero absorption and zero scattering.
    /// - `Water (H2O)`: Pope & Fry red-edge absorption giving a genuine crisp aqua tint through thick cells.
    /// - `Liquid Cheddar`: annatto/carotenoid blue-violet absorption (`440–520 nm`) + butterfat/casein
    ///   Mie turbidity giving a rich golden-amber cheddar tint and translucent dairy scatter glow.
    /// - `Melted Mozzarella`: high-moisture stretch-curd casein micelle broadband Mie scattering with
    ///   warm creamy-ivory translucent diffusion.
    /// - Schott glasses: ultra-clear crowns and subtle realistic violet-edge warmth in dense flints.
    pub fn material_optics(&self) -> MaterialOptics {
        if self.is_air() {
            return MaterialOptics::CLEAR;
        }
        match self.name.as_str() {
            "Air" => MaterialOptics::CLEAR,
            "Water (H2O)" => MaterialOptics {
                // Pure H2O absorbs red/NIR preferentially while transmitting blue-cyan cleanly.
                absorption_per_mm: [0.0002, 0.0003, 0.0009, 0.0022, 0.0065, 0.0125, 0.0180],
                scatter_per_mm: 0.0006,
                scatter_angle_rad: 0.015,
                scatter_tint_rgb: [0.58, 0.90, 1.0],
            },
            "Liquid Cheddar" => MaterialOptics {
                // Annatto / beta-carotene strongly absorbs 440-520 nm violet/blue/cyan and passes
                // golden-amber/orange 580-680 nm, paired with emulsified butterfat Mie scattering.
                absorption_per_mm: [0.36, 0.28, 0.135, 0.044, 0.013, 0.0085, 0.0075],
                scatter_per_mm: 0.068,
                scatter_angle_rad: 0.048,
                scatter_tint_rgb: [1.0, 0.60, 0.12],
            },
            "Melted Mozzarella" => MaterialOptics {
                // Stretched casein micelle emulsion: warm creamy ivory with strong broadband Mie haze.
                absorption_per_mm: [0.048, 0.032, 0.020, 0.013, 0.010, 0.009, 0.009],
                scatter_per_mm: 0.095,
                scatter_angle_rad: 0.064,
                scatter_tint_rgb: [1.0, 0.95, 0.84],
            },
            // Aged radioactive thorium-oxide optical glass: Th-232 alpha/beta decay creates
            // silicate F-center absorption in violet/blue (440-520 nm) while staying optically
            // crystal-clear (zero Mie haze) with classic warm amber/tea vintage transmission.
            "Thoriated LaK (ThO₂)" => MaterialOptics {
                absorption_per_mm: [0.068, 0.036, 0.015, 0.0055, 0.0020, 0.0012, 0.0010],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 0.78, 0.25],
            },
            "Thoriated LaSF (ThO₂)" => MaterialOptics {
                absorption_per_mm: [0.095, 0.052, 0.022, 0.0075, 0.0025, 0.0015, 0.0012],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 0.72, 0.18],
            },
            // Ultra-pure crystalline fluorite & fluorophosphate ED glass.
            "CaF₂ (Fluorite)" => MaterialOptics {
                absorption_per_mm: [0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 1.0, 1.0],
            },
            "N-FK51A (ED)" => MaterialOptics {
                absorption_per_mm: [0.0003, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 1.0, 1.0],
            },
            // Schott borosilicate & dense crowns (ultra-clear optical glass).
            "N-BK7" | "N-SK16" | "N-LAK9" | "N-BAF10" => MaterialOptics {
                absorption_per_mm: [0.0005, 0.0003, 0.0002, 0.0002, 0.0002, 0.0002, 0.0003],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 1.0, 1.0],
            },
            // High-index lanthanum & dense flints (subtle UV/violet-edge vintage glass warmth).
            "N-LAF2" | "N-LASF44" | "N-LASF41" | "N-F2" | "N-SF1" | "N-SF6" | "N-SF11" | "N-SF57" => MaterialOptics {
                absorption_per_mm: [0.0016, 0.0009, 0.0005, 0.0003, 0.0003, 0.0003, 0.0004],
                scatter_per_mm: 0.0,
                scatter_angle_rad: 0.0,
                scatter_tint_rgb: [1.0, 0.98, 0.94],
            },
            // Exotic lab optical media.
            "Metamaterial (n=-1.5)" => MaterialOptics {
                absorption_per_mm: [0.008, 0.010, 0.016, 0.018, 0.015, 0.011, 0.009],
                scatter_per_mm: 0.0035,
                scatter_angle_rad: 0.022,
                scatter_tint_rgb: [0.76, 0.62, 1.0],
            },
            "Sub-Unity Plasma (n=0.65)" => MaterialOptics {
                absorption_per_mm: [0.004, 0.005, 0.007, 0.010, 0.014, 0.018, 0.020],
                scatter_per_mm: 0.010,
                scatter_angle_rad: 0.028,
                scatter_tint_rgb: [0.55, 0.88, 1.0],
            },
            "Unobtainium (n=3.2)" => MaterialOptics {
                absorption_per_mm: [0.006, 0.004, 0.003, 0.004, 0.007, 0.009, 0.011],
                scatter_per_mm: 0.001,
                scatter_angle_rad: 0.012,
                scatter_tint_rgb: [0.68, 1.0, 0.86],
            },
            "Hyper-Prism (Vd=4)" | "Anomalous (Vd=-12)" => MaterialOptics {
                absorption_per_mm: [0.012, 0.007, 0.004, 0.003, 0.003, 0.004, 0.005],
                scatter_per_mm: 0.0015,
                scatter_angle_rad: 0.015,
                scatter_tint_rgb: [1.0, 0.82, 0.72],
            },
            _ => {
                // Custom glasses: subtle physical absorption derived from refractive index regime.
                if self.n_d < 0.0 {
                    MaterialOptics {
                        absorption_per_mm: [0.007, 0.009, 0.014, 0.015, 0.013, 0.010, 0.008],
                        scatter_per_mm: 0.003,
                        scatter_angle_rad: 0.02,
                        scatter_tint_rgb: [0.78, 0.66, 1.0],
                    }
                } else if self.n_d < 1.0 {
                    MaterialOptics {
                        absorption_per_mm: [0.004, 0.005, 0.007, 0.010, 0.013, 0.016, 0.018],
                        scatter_per_mm: 0.008,
                        scatter_angle_rad: 0.025,
                        scatter_tint_rgb: [0.60, 0.90, 1.0],
                    }
                } else {
                    let flint_bias = if self.v_d.abs() > 1.0 && self.v_d.abs() < 40.0 { 0.0015 } else { 0.0005 };
                    MaterialOptics {
                        absorption_per_mm: [flint_bias, flint_bias * 0.6, 0.0003, 0.0002, 0.0002, 0.0002, 0.0003],
                        scatter_per_mm: 0.0,
                        scatter_angle_rad: 0.0,
                        scatter_tint_rgb: [1.0, 0.99, 0.96],
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_is_dispersionless() {
        let air = Glass::air();
        assert!(air.is_air());
        for wl in [440.0, 486.1327, 587.5618, 656.2725, 680.0] {
            assert!((air.refractive_index(wl) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn schott_glasses_match_nd_vd_pgf_and_monotonic_dispersion() {
        let glasses = [
            Glass::water(),
            Glass::n_bk7(),
            Glass::n_sk16(),
            Glass::n_lak9(),
            Glass::n_laf2(),
            Glass::n_lasf44(),
            Glass::n_lasf41(),
            Glass::n_sf6(),
            Glass::n_sf11(),
            Glass::n_f2(),
            Glass::n_baf10(),
            Glass::n_sf1(),
            Glass::n_sf57(),
            Glass::from_nd_vd("Custom-LaK", 1.720, 50.2),
        ];

        for g in &glasses {
            assert!(!g.is_air());
            let n_d = g.refractive_index(LAMBDA_D_NM);
            let n_f = g.refractive_index(LAMBDA_F_NM);
            let n_c = g.refractive_index(LAMBDA_C_NM);
            let n_g = g.refractive_index(LAMBDA_G_NM);

            assert!((n_d - g.n_d).abs() < 1e-12, "{}: n_d mismatch", g.name);
            let v_d = (n_d - 1.0) / (n_f - n_c);
            assert!((v_d - g.v_d).abs() < 1e-9, "{}: v_d mismatch ({v_d} vs {})", g.name, g.v_d);
            let p_gf = (n_g - n_f) / (n_f - n_c);
            assert!(
                (p_gf - g.partial_dispersion_gf()).abs() < 1e-9,
                "{}: P_gF mismatch ({p_gf} vs {})",
                g.name,
                g.partial_dispersion_gf()
            );

            // Strictly decreasing refractive index across visible wavelengths.
            let wls = [440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0];
            for pair in wls.windows(2) {
                let n0 = g.refractive_index(pair[0]);
                let n1 = g.refractive_index(pair[1]);
                assert!(n0 > n1, "{}: non-monotonic dispersion between {}nm and {}nm", g.name, pair[0], pair[1]);
            }
        }
    }

    #[test]
    fn custom_and_exotic_glasses_behave_physically_without_singularities() {
        let catalog = Glass::catalog();
        assert_eq!(catalog.len(), 25);
        assert!(catalog[0].is_air());
        assert_eq!(catalog[1], Glass::water());
        assert_eq!(catalog[2], Glass::liquid_cheddar());
        assert_eq!(catalog[3], Glass::melted_mozzarella());
        for g in &catalog[1..] {
            assert!(!g.is_air(), "{} should not be classified as air", g.name);
            for wl in [440.0, 486.1327, 587.5618, 656.2725, 680.0] {
                let n = g.refractive_index(wl);
                assert!(n.is_finite() && n.abs() >= 0.05, "{}: invalid n({wl}) = {n}", g.name);
            }
        }

        // Dispersionless custom glass (v_d == 0.0, n_d != 1.0) must NOT be treated as air.
        let flat_glass = Glass::from_nd_vd("Ideal-Crown", 2.1, 0.0);
        assert!(!flat_glass.is_air());
        assert_eq!(flat_glass.cauchy_coeffs(), (2.1, 0.0, 0.0));
        for wl in [440.0, 587.5618, 680.0] {
            assert!((flat_glass.refractive_index(wl) - 2.1).abs() < 1e-12);
        }

        // Negative-index metamaterial keeps negative index across visible band.
        let meta = Glass::metamaterial_neg();
        assert!(!meta.is_air());
        assert!((meta.refractive_index(LAMBDA_D_NM) - (-1.50)).abs() < 1e-12);
        assert!(meta.refractive_index(440.0) < -1.0 && meta.refractive_index(680.0) < -1.0);

        // Anomalous negative dispersion: red index > blue index.
        let anom = Glass::anomalous_flint();
        assert!(anom.refractive_index(680.0) > anom.refractive_index(440.0));

        // Sub-unity plasma stays positive below 1.0.
        let plasma = Glass::plasma_sub_unity();
        assert!((plasma.refractive_index(LAMBDA_D_NM) - 0.65).abs() < 1e-12);

        // Zero-crossing pathological custom glass is clamped away from zero.
        let near_zero = Glass::from_nd_vd("NearZero", 0.001, 0.0);
        assert!(!near_zero.is_air());
        assert!(near_zero.refractive_index(LAMBDA_D_NM).abs() >= 0.05);
    }
}
