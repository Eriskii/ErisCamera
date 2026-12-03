//! Physical mass estimation for optical glass/water elements (exact solid-of-revolution volume ×
//! Schott material density) and general-relativistic Schwarzschild black holes (derived directly
//! from optical gravitational deflection `alpha(b) = 4 G M / (c^2 b) = 2 r_s / b`).

use serde::{Deserialize, Serialize};

use crate::glass::Glass;
use crate::prescription::LensPrescription;
use crate::surface::SurfaceKind;

/// Speed of light in vacuum (m/s, exact SI).
const C_M_PER_S: f64 = 299_792_458.0;
/// Newtonian gravitational constant (m^3 kg^-1 s^-2, CODATA 2018).
const G_SI: f64 = 6.674_30e-11;
/// Vacuum electric permittivity `epsilon_0` (F/m, CODATA 2018).
const EPSILON_0_SI: f64 = 8.854_187_812_8e-12;
/// Mass (kg) per 1 millimeter of Schwarzschild radius `r_s = 2 G M / c^2`:
/// `M / r_s(mm) = 1e-3 * c^2 / (2 G) ≈ 6.73317655e23 kg/mm`.
pub const KG_PER_SCHWARZSCHILD_MM: f64 = 1e-3 * (C_M_PER_S * C_M_PER_S) / (2.0 * G_SI);
/// Extremal Reissner-Nordström charge-to-mass ratio `Q_max / M = sqrt(4 * pi * epsilon_0 * G)` in C/kg
/// (`≈ 8.617226e-11 C/kg`).
pub const COULOMBS_PER_EXTREMAL_KG: f64 = 8.617_226_127e-11;

/// Reference astronomical masses in kilograms for intuitive black-hole weight readouts.
const MOON_MASS_KG: f64 = 7.342e22;
const EARTH_MASS_KG: f64 = 5.972_2e24;
const JUPITER_MASS_KG: f64 = 1.898_2e27;
const SOLAR_MASS_KG: f64 = 1.988_47e30;

/// Physical mass, spin, and electric charge breakdown for a [`LensPrescription`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LensMassEstimate {
    /// Total optical element volume in cubic centimeters (`cm^3`).
    pub glass_volume_cm3: f64,
    /// Total optical glass / water / liquid cheese / metamaterial element mass in grams (`g`).
    pub glass_mass_grams: f64,
    /// Estimated mechanical barrel, helicoid, mount, and iris diaphragm mass in grams (`g`).
    /// Zero for pure open-air vacuum field lenses with no glass elements.
    pub barrel_mass_grams: f64,
    /// Combined conventional mass (`glass_mass_grams + barrel_mass_grams`) in grams (`g`).
    pub total_conventional_grams: f64,
    /// Number of gravitational black-hole singularities (Schwarzschild, Kerr, RN, or Kerr-Newman).
    pub black_hole_count: u32,
    /// Sum of signed effective Schwarzschild radii (`mm`) derived from the ray-tracer's Einstein
    /// deflection law `2 r_s / b = 0.18 * strength * L_eff / b => r_s = 0.09 * strength * L_eff`.
    pub total_schwarzschild_radius_mm: f64,
    /// Total relativistic black-hole mass in kilograms (`kg`), signed for repulsive anti-gravity.
    pub black_hole_mass_kg: f64,
    /// Largest signed Kerr dimensionless spin `a* = J c / (G M^2)` among black holes (`-1..=1`).
    #[serde(default)]
    pub max_spin_dimensionless: f64,
    /// Sum of Kerr spin angular momenta `J = a* G M^2 / c` in joule-seconds (`J·s`).
    #[serde(default)]
    pub total_spin_angular_momentum_js: f64,
    /// Largest Reissner-Nordström dimensionless charge ratio `q = Q / Q_max` among black holes (`0..=1`).
    #[serde(default)]
    pub max_charge_dimensionless: f64,
    /// Sum of Reissner-Nordström black-hole electric charges `Q = q * sqrt(4 pi eps_0 G) * M` in Coulombs (`C`).
    #[serde(default)]
    pub total_charge_coulombs: f64,
}

impl LensMassEstimate {
    /// Returns `true` if this lens contains one or more gravitational black holes with nonzero mass.
    pub fn has_black_holes(&self) -> bool {
        self.black_hole_count > 0 && self.black_hole_mass_kg.abs() > 1.0
    }

    /// Concise human-readable weight readout suitable for banners, HUDs, and CLI tables
    /// (e.g. `"342 g"`, `"1.14 kg"`, `"3.81e23 kg (5.2 Moons)"`, `"3.81e23 kg (5.2 Moons) · a*=+0.95"`).
    pub fn format_compact(&self) -> String {
        if self.has_black_holes() {
            let mut s = format_relativistic_mass(self.black_hole_mass_kg);
            if self.max_spin_dimensionless.abs() > 1e-3 {
                s.push_str(&format!(" · a*={:+.2}", self.max_spin_dimensionless));
            }
            if self.max_charge_dimensionless > 1e-3 {
                s.push_str(&format!(" · q={:.2}", self.max_charge_dimensionless));
            }
            s
        } else {
            format_conventional_grams(self.total_conventional_grams)
        }
    }

    /// Detailed breakdown suitable for Inspector tooltips and the Lens Lab telemetry bar.
    pub fn format_detailed(&self) -> String {
        if self.has_black_holes() {
            let bh = format_relativistic_mass(self.black_hole_mass_kg);
            let plural = if self.black_hole_count == 1 { "BH" } else { "BHs" };
            let mut extras = String::new();
            if self.max_spin_dimensionless.abs() > 1e-3 {
                extras.push_str(&format!(
                    " · a*={:+.2} (J={})",
                    self.max_spin_dimensionless,
                    format_sci(self.total_spin_angular_momentum_js, "J·s")
                ));
            }
            if self.max_charge_dimensionless > 1e-3 {
                extras.push_str(&format!(
                    " · q={:.2} (Q={})",
                    self.max_charge_dimensionless,
                    format_sci(self.total_charge_coulombs, "C")
                ));
            }
            if self.total_conventional_grams >= 1.0 {
                format!(
                    "{bh} ({} {plural}{extras}) + {} glass/barrel",
                    self.black_hole_count,
                    format_conventional_grams(self.total_conventional_grams)
                )
            } else {
                format!("{bh} ({} {plural}{extras} · 0 g glass)", self.black_hole_count)
            }
        } else if self.glass_mass_grams > 0.05 {
            format!(
                "{} ({} glass · {} barrel)",
                format_conventional_grams(self.total_conventional_grams),
                format_conventional_grams(self.glass_mass_grams),
                format_conventional_grams(self.barrel_mass_grams),
            )
        } else {
            "0 g (open air)".to_string()
        }
    }
}

/// Estimates material density in `g/cm^3` for an optical [`Glass`] medium using published Schott
/// optical glass densities and an empirical Gladstone-Dale fit for custom/exotic media.
pub fn glass_density_g_per_cm3(glass: &Glass) -> f64 {
    if glass.is_air() {
        return 0.0;
    }

    // Match well-known catalog materials by exact canonical name first.
    match glass.name.as_str() {
        "Air" => return 0.0,
        "Water (H2O)" => return 0.9982,
        "Liquid Cheddar" => return 1.12,
        "Melted Mozzarella" => return 1.08,
        "Thoriated LaK (ThO₂)" => return 4.45,
        "Thoriated LaSF (ThO₂)" => return 4.95,
        "CaF₂ (Fluorite)" => return 3.18,
        "N-FK51A (ED)" => return 3.68,
        "N-BK7" => return 2.51,
        "N-SK16" => return 3.58,
        "N-LAK9" => return 3.51,
        "N-LAF2" => return 4.30,
        "N-LASF44" => return 4.45,
        "N-LASF41" => return 4.84,
        "N-SF6" => return 3.37,
        "N-SF11" => return 3.22,
        "N-F2" => return 2.65,
        "N-BAF10" => return 3.76,
        "N-SF1" => return 2.99,
        "N-SF57" => return 3.53,
        _ => {}
    }

    // Exotic / custom media regimes:
    if glass.n_d < 0.0 {
        // Negative-index split-ring resonator / metamaterial composite (~copper + dielectric lattice).
        return (2.8 + 1.1 * glass.n_d.abs()).clamp(2.5, 9.0);
    }
    if glass.n_d < 1.0 {
        // Sub-unity ionized optical plasma: negligible rest mass density.
        return 0.002;
    }
    if (glass.n_d - 1.333).abs() < 0.025 && (glass.v_d - 55.8).abs() < 8.0 {
        // Water-like aqueous optical liquid.
        return 1.0;
    }

    // Empirical Schott crown/flint Gladstone-Dale density correlation in g/cm^3:
    // Matches BK7 (~2.5), SK16 (~3.5), LaSF (~4.5), diamond/TiO2/unobtainium (~3.5..8.5).
    let dn = (glass.n_d - 1.0).max(0.0);
    let disp_term = if glass.v_d.abs() > 1.0 { 22.0 / (glass.v_d.abs() + 18.0) } else { 0.35 };
    (0.85 + 2.95 * dn + disp_term).clamp(0.5, 12.0)
}

/// Computes the exact solid-of-revolution volume (in `mm^3`) of an optical element bounded by
/// front surface `s0` at `z0` (semi-diameter `r0`) and rear surface `s1` at `z1` (semi-diameter `r1`),
/// using 64-panel Simpson's rule integration over `r in [0, max(r0, r1)]`.
fn element_volume_mm3(s0: SurfaceKind, z0: f64, r0: f64, s1: SurfaceKind, z1: f64, r1: f64) -> f64 {
    let r_max = r0.abs().max(r1.abs());
    if !r_max.is_finite() || r_max <= 1e-6 {
        return 0.0;
    }

    let r_lo = r0.abs().min(r1.abs()).max(1e-6);
    let sag_clamped = |kind: SurfaceKind, r: f64, limit: f64| -> f64 {
        let rc = r.min(limit.abs().max(0.0));
        kind.sag(rc).unwrap_or_else(|| kind.sag(rc * 0.92).unwrap_or(0.0))
    };

    let integrand = |r: f64| -> f64 {
        // Inside min(r0, r1) use exact surface-to-surface thickness; in the outer bevel zone
        // between min(r0, r1) and max(r0, r1) taper thickness linearly to the mechanical rim.
        let z_front = z0 + sag_clamped(s0, r, r0);
        let z_rear = z1 + sag_clamped(s1, r, r1);
        let raw_t = (z_rear - z_front).max(0.0);
        let bevel =
            if r <= r_lo || (r_max - r_lo) < 1e-6 { 1.0 } else { (1.0 - (r - r_lo) / (r_max - r_lo)).clamp(0.0, 1.0) };
        2.0 * std::f64::consts::PI * r * raw_t * bevel
    };

    // Composite Simpson's rule (n = 64 even intervals).
    let n = 64usize;
    let h = r_max / n as f64;
    let mut sum = integrand(0.0) + integrand(r_max);
    for k in 1..n {
        let r = k as f64 * h;
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * integrand(r);
    }
    (sum * (h / 3.0)).max(0.0)
}

/// Estimates the physical mass of `lens`: exact optical glass/water element mass, realistic barrel
/// housing estimate, and general-relativistic Schwarzschild mass for any gravitational black holes.
pub fn estimate_lens_mass(lens: &LensPrescription) -> LensMassEstimate {
    let z_pos = lens.surface_z_positions();
    let mut glass_vol_mm3 = 0.0_f64;
    let mut glass_mass_g = 0.0_f64;
    let mut max_glass_semi_mm = 0.0_f64;
    let mut z_glass_min = f64::INFINITY;
    let mut z_glass_max = f64::NEG_INFINITY;

    // 1. Integrate every glass/water/metamaterial element volume & mass.
    for i in 0..lens.surfaces.len().saturating_sub(1) {
        let s0 = &lens.surfaces[i];
        if !matches!(s0.kind, SurfaceKind::Refract { .. }) || s0.glass.is_air() {
            continue;
        }
        let s1 = &lens.surfaces[i + 1];
        let vol_mm3 =
            element_volume_mm3(s0.kind, z_pos[i], s0.semi_diameter_mm, s1.kind, z_pos[i + 1], s1.semi_diameter_mm);
        let density = glass_density_g_per_cm3(&s0.glass);
        glass_vol_mm3 += vol_mm3;
        glass_mass_g += (vol_mm3 * 1e-3) * density; // 1 cm^3 = 1000 mm^3

        max_glass_semi_mm = max_glass_semi_mm.max(s0.semi_diameter_mm.abs()).max(s1.semi_diameter_mm.abs());
        z_glass_min = z_glass_min.min(z_pos[i]);
        z_glass_max = z_glass_max.max(z_pos[i + 1]);
    }

    // 2. Realistic aluminum/brass barrel + helicoid + bayonet mount estimate for glass lenses:
    //    ~4.5 mm effective wall shell around optical track + 65 g mount/iris baseline.
    let barrel_mass_g = if glass_vol_mm3 > 1.0 {
        let track_len_mm = (z_glass_max - z_glass_min).max(12.0);
        let r_in = max_glass_semi_mm.max(10.0) + 2.0;
        let r_out = r_in + 4.8;
        let shell_vol_cm3 = std::f64::consts::PI * (r_out * r_out - r_in * r_in) * (track_len_mm + 16.0) * 1e-3;
        let al_density = 2.70; // Anodized 6061-T6 aluminum alloy (g/cm^3)
        65.0 + shell_vol_cm3 * al_density * 0.58
    } else {
        0.0
    };

    // 3. Exact General-Relativistic Schwarzschild/Kerr/Reissner-Nordström mass, spin, and charge.
    //    Resolve co-located field groups identically to `trace.rs`:
    //    - Consecutive `thickness_mm <= 1e-6` fields preceding a thick field share the thick field's `L`.
    //    - A run of only `thickness_mm <= 1e-6` fields has effective length `L_eff = 1.0 mm`.
    let mut bh_count = 0u32;
    let mut total_rs_mm = 0.0_f64;
    let mut max_spin = 0.0_f64;
    let mut total_j_js = 0.0_f64;
    let mut max_charge = 0.0_f64;
    let mut total_q_c = 0.0_f64;
    let q_ratio_exact = (4.0 * std::f64::consts::PI * EPSILON_0_SI * G_SI).sqrt();
    let mut idx = 0usize;
    while idx < lens.surfaces.len() {
        if let SurfaceKind::Field(first_field) = lens.surfaces[idx].kind {
            let mut end = idx;
            while end + 1 < lens.surfaces.len()
                && lens.surfaces[end].thickness_mm <= 1e-6
                && matches!(lens.surfaces[end + 1].kind, SurfaceKind::Field(_))
            {
                end += 1;
            }
            let raw_len = lens.surfaces[end].thickness_mm;
            let eff_len_mm = if raw_len > 1e-6 { raw_len } else { 1.0 };

            for s in &lens.surfaces[idx..=end] {
                if let SurfaceKind::Field(field) = s.kind
                    && field.kind.is_black_hole()
                    && field.strength.is_finite()
                {
                    bh_count += 1;
                    // Ray-tracer law: Delta_u = -0.18 * strength * L_eff / b
                    // Einstein GR law: Delta_u = -2 * r_s / b  =>  r_s = 0.09 * strength * L_eff (mm)
                    let rs_mm = 0.09 * field.strength * eff_len_mm;
                    total_rs_mm += rs_mm;
                    let m_kg = rs_mm * KG_PER_SCHWARZSCHILD_MM;
                    let a_star = field.effective_spin();
                    let q_star = field.effective_charge();
                    if a_star.abs() > max_spin.abs() {
                        max_spin = a_star;
                    }
                    if q_star > max_charge {
                        max_charge = q_star;
                    }
                    total_j_js += a_star * G_SI * m_kg * m_kg / C_M_PER_S;
                    total_q_c += q_star * q_ratio_exact * m_kg.abs();
                }
            }
            let _ = first_field;
            idx = end + 1;
        } else {
            idx += 1;
        }
    }

    let bh_mass_kg = total_rs_mm * KG_PER_SCHWARZSCHILD_MM;

    LensMassEstimate {
        glass_volume_cm3: glass_vol_mm3 * 1e-3,
        glass_mass_grams: glass_mass_g,
        barrel_mass_grams: barrel_mass_g,
        total_conventional_grams: glass_mass_g + barrel_mass_g,
        black_hole_count: bh_count,
        total_schwarzschild_radius_mm: total_rs_mm,
        black_hole_mass_kg: bh_mass_kg,
        max_spin_dimensionless: max_spin,
        total_spin_angular_momentum_js: total_j_js,
        max_charge_dimensionless: max_charge,
        total_charge_coulombs: total_q_c,
    }
}

fn format_sci(val: f64, unit: &str) -> String {
    if !val.is_finite() {
        return format!("∞ {unit}");
    }
    if val.abs() < 1e-30 {
        return format!("0 {unit}");
    }
    let sign = if val < 0.0 { "-" } else { "" };
    let abs_v = val.abs();
    let exp = abs_v.log10().floor() as i32;
    let mantissa = abs_v / 10.0_f64.powi(exp);
    format!("{sign}{mantissa:.2}e{exp} {unit}")
}

fn format_conventional_grams(grams: f64) -> String {
    if !grams.is_finite() || grams <= 0.05 {
        return "0 g".to_string();
    }
    if grams >= 1000.0 {
        format!("{:.2} kg", grams / 1000.0)
    } else if grams >= 10.0 {
        format!("{:.0} g", grams.round())
    } else {
        format!("{grams:.1} g")
    }
}

fn format_relativistic_mass(mass_kg: f64) -> String {
    if !mass_kg.is_finite() {
        return "∞ kg".to_string();
    }
    let sign = if mass_kg < 0.0 { "-" } else { "" };
    let abs_m = mass_kg.abs();
    let exp = abs_m.log10().floor() as i32;
    let mantissa = abs_m / 10.0_f64.powi(exp);
    let sci = format!("{sign}{mantissa:.2}e{exp} kg");

    if abs_m >= 0.1 * SOLAR_MASS_KG {
        let suns = abs_m / SOLAR_MASS_KG;
        let unit = if (suns - 1.0).abs() < 0.05 { "Sun" } else { "Suns" };
        format!("{sci} ({sign}{suns:.2} {unit})")
    } else if abs_m >= 0.25 * JUPITER_MASS_KG {
        let jups = abs_m / JUPITER_MASS_KG;
        let unit = if (jups - 1.0).abs() < 0.05 { "Jupiter" } else { "Jupiters" };
        format!("{sci} ({sign}{jups:.2} {unit})")
    } else if abs_m >= 0.25 * EARTH_MASS_KG {
        let earths = abs_m / EARTH_MASS_KG;
        let unit = if (earths - 1.0).abs() < 0.05 { "Earth" } else { "Earths" };
        format!("{sci} ({sign}{earths:.1} {unit})")
    } else if abs_m >= 0.05 * MOON_MASS_KG {
        let moons = abs_m / MOON_MASS_KG;
        let unit = if (moons - 1.0).abs() < 0.05 { "Moon" } else { "Moons" };
        format!("{sci} ({sign}{moons:.1} {unit})")
    } else {
        sci
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{einstein_grav_50, schwarzschild_quad_50, zeiss_planar_50, zeiss_planar_85};
    use crate::field::OpticalField;
    use crate::surface::OpticalSurface;

    #[test]
    fn exact_cylinder_volume_and_water_vs_glass_mass() {
        // Flat parallel disk of radius R = 20 mm, thickness t = 10 mm -> exact volume pi * 400 * 10 = 12.56637 cm^3.
        let mut bk7_disk = zeiss_planar_50();
        bk7_disk.surfaces =
            vec![OpticalSurface::flat(10.0, Glass::n_bk7(), 20.0), OpticalSurface::flat(30.0, Glass::air(), 20.0)];
        let m_bk7 = estimate_lens_mass(&bk7_disk);
        let expected_vol = std::f64::consts::PI * 20.0 * 20.0 * 10.0 * 1e-3;
        assert!((m_bk7.glass_volume_cm3 - expected_vol).abs() < 1e-4, "vol={}", m_bk7.glass_volume_cm3);
        assert!((m_bk7.glass_mass_grams - expected_vol * 2.51).abs() < 1e-3);

        // Water disk of identical geometry weighs ~2.51x less than N-BK7!
        let mut water_disk = bk7_disk.clone();
        water_disk.surfaces[0].glass = Glass::with_partial_dispersion("Water (H2O)", 1.33304, 55.79, 0.5243);
        let m_water = estimate_lens_mass(&water_disk);
        assert!((m_water.glass_mass_grams - expected_vol * 0.9982).abs() < 1e-3);
        assert!(m_water.glass_mass_grams < m_bk7.glass_mass_grams * 0.42);
    }

    #[test]
    fn classic_lenses_have_realistic_weights_and_black_holes_compute_exact_schwarzschild_mass() {
        let p50 = estimate_lens_mass(&zeiss_planar_50());
        let p85 = estimate_lens_mass(&zeiss_planar_85());
        assert!(!p50.has_black_holes());
        assert!((180.0..=550.0).contains(&p50.total_conventional_grams), "planar 50: {}", p50.format_detailed());
        assert!(p85.total_conventional_grams > p50.total_conventional_grams * 1.5);

        // Earth's exact Schwarzschild radius is 8.870056 mm!
        // With L = 10 mm and strength S = 8.870056 / (0.09 * 10) = 9.855618 -> must yield 1.00 Earth mass!
        let mut earth_bh = zeiss_planar_50();
        earth_bh.surfaces = vec![OpticalSurface::field(OpticalField::gravitational_well(9.855_618, 1.0), 10.0, 20.0)];
        let m_earth = estimate_lens_mass(&earth_bh);
        assert!(m_earth.has_black_holes());
        assert_eq!(m_earth.black_hole_count, 1);
        assert!((m_earth.black_hole_mass_kg / EARTH_MASS_KG - 1.0).abs() < 1e-3);
        assert!(m_earth.format_compact().contains("Earth"));
        assert!((m_earth.total_conventional_grams).abs() < 1e-9);

        // Einstein Gravitational 50mm f/1.4 has 1 BH (~5.2 Moon masses) + ~300 g glass/barrel.
        let m_ein = estimate_lens_mass(&einstein_grav_50());
        assert!(m_ein.has_black_holes());
        assert_eq!(m_ein.black_hole_count, 1);
        assert!(m_ein.format_compact().contains("Moons"), "einstein weight: {}", m_ein.format_compact());
        assert!(m_ein.format_detailed().contains("glass/barrel"));

        // 40-Black-Hole horizon-safe Singulux 50 has 0 g glass and planetary-scale Schwarzschild mass!
        let m_bh40 = estimate_lens_mass(&schwarzschild_quad_50());
        assert!(m_bh40.has_black_holes());
        assert_eq!(m_bh40.black_hole_count, 40);
        assert!((m_bh40.total_conventional_grams).abs() < 1e-9);
        assert!(m_bh40.black_hole_mass_kg > 1e25, "40-BH mass={}", m_bh40.format_detailed());
    }
}
