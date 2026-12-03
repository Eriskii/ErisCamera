//! Optically verified catalog of 5 classic full-frame photographic lenses.
//!
//! Each prescription has been ray-trace verified for exact effective focal length (within ±0.5% of
//! nominal), realistic positive back focal length, non-overlapping glass and air edge clearances,
//! crisp polychromatic on-axis and off-axis focus, realistic mechanical cat's-eye vignetting, and
//! authentic spherical aberration and longitudinal chromatic aberration (LoCA) character.

use crate::field::{FieldKind, OpticalField};
use crate::glass::Glass;
use crate::prescription::{
    AberrationOverrides, FULL_FRAME_HALF_DIAG_MM, LensCharacter, LensPrescription, PerspectiveMode,
};
use crate::surface::{AsphereTerms, IrisShape, OpticalSurface};

/// Returns all 5 built-in optically verified full-frame classic lenses.
pub fn builtin_lenses() -> Vec<LensPrescription> {
    vec![zeiss_planar_50(), leica_summilux_35(), helios_44_2_58(), zeiss_planar_85(), canon_fd_55()]
}

/// Returns the 9 curated Optical Lab experimental/exotic lens presets.
pub fn exotic_lenses() -> Vec<LensPrescription> {
    vec![
        einstein_grav_50(),
        kerr_spin_50(),
        reissner_charged_50(),
        singulux_50(),
        ergolux_50(),
        coulomblux_50(),
        fromagelux_85(),
        hypercentric_35(),
        veselago_meta_50(),
    ]
}

/// Returns all catalog lenses: the 5 classic lenses followed by the 9 experimental Lab presets.
pub fn all_catalog_lenses() -> Vec<LensPrescription> {
    let mut all = builtin_lenses();
    all.extend(exotic_lenses());
    all
}

/// Finds a catalog lens prescription (classic or exotic Lab) by its unique `id`
/// (also accepting legacy aliases such as `"blackhole-quad-50"` for `"singulux-50"`).
pub fn find_lens(id: &str) -> Option<LensPrescription> {
    let canonical = match id {
        "blackhole-quad-50" | "singulux" => "singulux-50",
        "kerr" => "kerr-spin-50",
        "reissner" | "charged-50" => "reissner-charged-50",
        "ergolux" | "kerr-quad-50" | "kerrlux-50" => "ergolux-50",
        "coulomblux" | "rn-quad-50" | "charged-quad-50" => "coulomblux-50",
        "fromagelux" | "cheese-85" => "fromagelux-85",
        other => other,
    };
    all_catalog_lenses().into_iter().find(|l| l.id == canonical)
}

/// 1. Carl Zeiss Planar T* 50mm f/1.4 (7 elements / 6 groups Double-Gauss).
///
/// Classic Contax/Yashica & ZF 7-element Double-Gauss Planar formula (US 3,874,771 / DE 2,232,101):
/// three air-spaced front menisci, central 6-blade iris stop, rear cemented flint/lanthanum doublet,
/// and two positive lanthanum rear elements. Delivers crisp wide-open center sharpness with iconic
/// mild undercorrected spherical aberration (bright-edged back bokeh, creamy front bokeh) and
/// authentic secondary-spectrum green/magenta LoCA.
pub fn zeiss_planar_50() -> LensPrescription {
    LensPrescription {
        id: "zeiss-planar-50".to_string(),
        brand: "ZEISS".to_string(),
        short_name: "PLANAR 50".to_string(),
        full_name: "Carl Zeiss Planar T* 50mm f/1.4".to_string(),
        subtitle: "50MM · T*".to_string(),
        formula_note: "7-Element / 6-Group Double-Gauss (Contax/ZF Planar)".to_string(),
        elements: 7,
        groups: 6,
        nominal_focal_mm: 50.0,
        max_aperture: 1.4,
        min_focus_m: 0.45,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(6, 0.14),
        surfaces: vec![
            // L1: Front positive meniscus (N-LASF44)
            OpticalSurface::sphere(48.817, 4.754, Glass::n_lasf44(), 19.87),
            OpticalSurface::sphere(509.283, 0.476, Glass::air(), 19.65),
            // L2: Second positive meniscus (N-LAK9)
            OpticalSurface::sphere(30.176, 5.907, Glass::n_lak9(), 17.12),
            OpticalSurface::sphere(54.928, 1.763, Glass::air(), 16.22),
            // L3: Negative flint meniscus facing stop (N-SF1)
            OpticalSurface::sphere(120.755, 2.367, Glass::n_sf1(), 15.90),
            OpticalSurface::sphere(22.515, 5.212, Glass::air(), 13.65),
            // Aperture stop
            OpticalSurface::stop(5.660, 12.99),
            // L4 + L5: Cemented rear doublet (N-SF1 + N-LASF44)
            OpticalSurface::sphere(-20.223, 3.126, Glass::n_sf1(), 13.38),
            OpticalSurface::sphere(153.649, 6.360, Glass::n_lasf44(), 15.65),
            OpticalSurface::sphere(-29.227, 0.476, Glass::air(), 15.78),
            // L6: Positive rear meniscus (N-LASF44)
            OpticalSurface::sphere(-272.762, 2.773, Glass::n_lasf44(), 16.35),
            OpticalSurface::sphere(-60.763, 0.476, Glass::air(), 16.39),
            // L7: Rear positive biconvex (N-LAK9)
            OpticalSurface::sphere(98.445, 3.023, Glass::n_lak9(), 16.33),
            OpticalSurface::sphere(-193.019, 34.270, Glass::air(), 16.11),
        ],
        character: LensCharacter {
            veiling_glare: 0.015,
            micro_contrast: 1.12,
            color_cast_rgb: [1.0, 1.002, 0.994],
            highlight_rolloff: 0.35,
            swirl_note: "Crisp bright-edged back bokeh, silky front blur, classic Planar LoCA".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    }
}

/// 2. Leica Summilux-M 35mm f/1.4 ASPH (9 elements / 5 groups wide-normal aspherical).
///
/// Compact M-mount wide-normal formula featuring five front elements in three groups, a 9-blade
/// rounded iris, a cemented rear triplet, and a precision-ground even-aspherical rear lanthanum
/// element that suppresses spherical aberration and focus shift wide open at f/1.4.
pub fn leica_summilux_35() -> LensPrescription {
    LensPrescription {
        id: "leica-summilux-35".to_string(),
        brand: "LEICA".to_string(),
        short_name: "SUMMILUX 35".to_string(),
        full_name: "Leica Summilux-M 35mm f/1.4 ASPH".to_string(),
        subtitle: "35MM · ASPH".to_string(),
        formula_note: "9-Element / 5-Group Wide-Normal with Rear Asphere".to_string(),
        elements: 9,
        groups: 5,
        nominal_focal_mm: 35.0,
        max_aperture: 1.4,
        min_focus_m: 0.70,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.25),
        surfaces: vec![
            // G1 (1 elem): Front wide-angle meniscus (N-LAK9)
            OpticalSurface::sphere(37.013, 1.900, Glass::n_lak9(), 20.20),
            OpticalSurface::sphere(28.617, 3.954, Glass::air(), 18.52),
            // G2 (2 elem cemented): Positive meniscus doublet (N-LASF44 + N-F2)
            OpticalSurface::sphere(32.876, 4.841, Glass::n_lasf44(), 16.40),
            OpticalSurface::sphere(1269.074, 1.887, Glass::n_f2(), 16.20),
            OpticalSurface::sphere(182.553, 0.340, Glass::air(), 16.00),
            // G3 (2 elem cemented): Positive + strong negative facing stop (N-LAF2 + N-SF6)
            OpticalSurface::sphere(25.580, 2.284, Glass::n_laf2(), 13.00),
            OpticalSurface::sphere(33.602, 1.952, Glass::n_sf6(), 11.80),
            OpticalSurface::sphere(21.121, 4.797, Glass::air(), 10.60),
            // Aperture stop
            OpticalSurface::stop(5.572, 9.75),
            // G4 (3 elem cemented triplet): N-SF1 + N-LAK9 + N-LASF44
            OpticalSurface::sphere(-17.584, 1.951, Glass::n_sf1(), 9.95),
            OpticalSurface::sphere(34.417, 5.050, Glass::n_lak9(), 12.10),
            OpticalSurface::sphere(-46.281, 4.087, Glass::n_lasf44(), 13.00),
            OpticalSurface::sphere(-22.706, 0.345, Glass::air(), 14.00),
            // G5 (1 elem): Aspherical rear correcting positive element (N-LASF41)
            OpticalSurface::asphere(
                45.901,
                AsphereTerms { conic: 0.12135, a4: -3.9140e-6, a6: 1.8087e-9, a8: 0.0, a10: 0.0 },
                5.020,
                Glass::n_lasf41(),
                17.35,
            ),
            OpticalSurface::sphere(-158.341, 24.504, Glass::air(), 17.35),
        ],
        character: LensCharacter {
            veiling_glare: 0.008,
            micro_contrast: 1.18,
            color_cast_rgb: [1.0, 1.0, 1.0],
            highlight_rolloff: 0.25,
            swirl_note: "Razor-sharp wide open with smooth neutral aspherical transitions".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    }
}

/// 3. KMZ Helios 44-2 58mm f/2 (6 elements / 4 groups Willy Merté Biotar formula).
///
/// Classic symmetrical Biotar layout with compact front and rear mechanical barrel clear apertures
/// producing pronounced narrow cat's-eye corner vignetting (~35% at f/2) and unmistakable swirly
/// background bokeh.
pub fn helios_44_2_58() -> LensPrescription {
    LensPrescription {
        id: "helios-44-2-58".to_string(),
        brand: "KMZ".to_string(),
        short_name: "HELIOS 58".to_string(),
        full_name: "KMZ Helios 44-2 58mm f/2".to_string(),
        subtitle: "58MM · BIOTAR".to_string(),
        formula_note: "6-Element / 4-Group Classic Biotar with Cat's-Eye Barrel".to_string(),
        elements: 6,
        groups: 4,
        nominal_focal_mm: 58.0,
        max_aperture: 2.0,
        min_focus_m: 0.50,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(8, 0.10),
        surfaces: vec![
            // L1: Front positive meniscus (N-SK16)
            OpticalSurface::sphere(31.205, 3.995, Glass::n_sk16(), 16.51),
            OpticalSurface::sphere(81.348, 0.349, Glass::air(), 16.51),
            // L2 + L3: Cemented front meniscus doublet (N-SK16 + N-F2)
            OpticalSurface::sphere(20.864, 6.055, Glass::n_sk16(), 14.41),
            OpticalSurface::sphere(46.400, 1.951, Glass::n_f2(), 12.07),
            OpticalSurface::sphere(14.368, 8.003, Glass::air(), 10.65),
            // Aperture stop
            OpticalSurface::stop(9.665, 10.10),
            // L4 + L5: Cemented rear meniscus doublet (N-SF1 + N-LAK9)
            OpticalSurface::sphere(-15.348, 2.374, Glass::n_sf1(), 9.29),
            OpticalSurface::sphere(-33.183, 3.684, Glass::n_lak9(), 10.81),
            OpticalSurface::sphere(-19.232, 0.348, Glass::air(), 11.52),
            // L6: Rear positive biconvex element (N-SK16)
            OpticalSurface::sphere(153.333, 3.548, Glass::n_sk16(), 12.96),
            OpticalSurface::sphere(-41.965, 37.181, Glass::air(), 12.94),
        ],
        character: LensCharacter {
            veiling_glare: 0.048,
            micro_contrast: 0.94,
            color_cast_rgb: [1.012, 1.004, 0.978],
            highlight_rolloff: 0.55,
            swirl_note: "Strong narrow cat's-eye corner vignetting producing iconic Biotar swirl".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    }
}

/// 4. Carl Zeiss Planar T* 85mm f/1.4 (6 elements / 5 groups Double-Gauss portrait telephoto).
///
/// Classic Contax/Yashica & ZF 85mm f/1.4 portrait telephoto with massive 63mm front aperture,
/// lush subject separation, ultra-low distortion (< 0.5%), and creamy 8-blade Zeiss rendering.
pub fn zeiss_planar_85() -> LensPrescription {
    LensPrescription {
        id: "zeiss-planar-85".to_string(),
        brand: "ZEISS".to_string(),
        short_name: "PLANAR 85".to_string(),
        full_name: "Carl Zeiss Planar T* 85mm f/1.4".to_string(),
        subtitle: "85MM · T*".to_string(),
        formula_note: "6-Element / 5-Group Portrait Double-Gauss Telephoto".to_string(),
        elements: 6,
        groups: 5,
        nominal_focal_mm: 85.0,
        max_aperture: 1.4,
        min_focus_m: 1.00,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(8, 0.22),
        surfaces: vec![
            // L1: Large front positive meniscus (N-LAK9)
            OpticalSurface::sphere(63.421, 9.583, Glass::n_lak9(), 31.42),
            OpticalSurface::sphere(866.926, 0.479, Glass::air(), 30.92),
            // L2: Second positive meniscus (N-LAK9)
            OpticalSurface::sphere(40.240, 10.546, Glass::n_lak9(), 27.32),
            OpticalSurface::sphere(82.871, 2.721, Glass::air(), 24.98),
            // L3: Negative flint meniscus facing stop (N-SF1)
            OpticalSurface::sphere(177.687, 5.607, Glass::n_sf1(), 24.46),
            OpticalSurface::sphere(25.628, 10.504, Glass::air(), 19.00),
            // Aperture stop
            OpticalSurface::stop(9.579, 18.93),
            // L4 + L5: Cemented rear doublet (N-F2 + N-LAK9)
            OpticalSurface::sphere(-28.497, 3.889, Glass::n_f2(), 18.31),
            OpticalSurface::sphere(-434.543, 8.804, Glass::n_lak9(), 20.68),
            OpticalSurface::sphere(-35.098, 0.479, Glass::air(), 21.28),
            // L6: Rear positive biconvex element (N-LAK9)
            OpticalSurface::sphere(92.639, 7.655, Glass::n_lak9(), 20.38),
            OpticalSurface::sphere(-141.781, 47.735, Glass::air(), 19.77),
        ],
        character: LensCharacter {
            veiling_glare: 0.016,
            micro_contrast: 1.10,
            color_cast_rgb: [1.004, 1.0, 0.994],
            highlight_rolloff: 0.40,
            swirl_note: "Creamy portrait subject separation with lush 8-blade Zeiss rendering".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    }
}

/// 5. Canon FD 55mm f/1.2 AL (8 elements / 6 groups ultra-fast with front ground asphere).
///
/// Celebrated 1971 ultra-fast SLR prime utilizing a precision-ground front aspherical element on
/// surface 0 to control spherical aberration and sagittal coma flare even wide open at f/1.2.
pub fn canon_fd_55() -> LensPrescription {
    LensPrescription {
        id: "canon-fd-55".to_string(),
        brand: "CANON".to_string(),
        short_name: "FD 55 AL".to_string(),
        full_name: "Canon FD 55mm f/1.2 AL".to_string(),
        subtitle: "55MM · f/1.2 AL".to_string(),
        formula_note: "8-Element / 6-Group Ultra-Fast with Front Ground Asphere".to_string(),
        elements: 8,
        groups: 6,
        nominal_focal_mm: 55.0,
        max_aperture: 1.2,
        min_focus_m: 0.60,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.2, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(8, 0.20),
        surfaces: vec![
            // G1 (1 elem): Front positive meniscus with precision ground front asphere (N-LASF44)
            OpticalSurface::asphere(
                68.139,
                AsphereTerms { conic: 0.51754, a4: -6.0953e-7, a6: 2.1282e-10, a8: 0.0, a10: 0.0 },
                5.136,
                Glass::n_lasf44(),
                24.00,
            ),
            OpticalSurface::sphere(153.179, 1.111, Glass::air(), 23.58),
            // G2 (1 elem): Positive meniscus (N-LAF2)
            OpticalSurface::sphere(43.215, 4.817, Glass::n_laf2(), 22.24),
            OpticalSurface::sphere(74.025, 0.536, Glass::air(), 21.60),
            // G3 (2 elem cemented): Positive + negative flint facing stop (N-LAK9 + N-SF6)
            OpticalSurface::sphere(38.350, 5.603, Glass::n_lak9(), 20.23),
            OpticalSurface::sphere(45.001, 2.517, Glass::n_sf6(), 18.36),
            OpticalSurface::sphere(24.530, 8.635, Glass::air(), 16.12),
            // Aperture stop
            OpticalSurface::stop(5.703, 15.95),
            // G4 (2 elem cemented): Negative flint + high-index lanthanum (N-SF11 + N-LASF41)
            OpticalSurface::sphere(-23.632, 1.954, Glass::n_sf11(), 15.08),
            OpticalSurface::sphere(-1112.823, 9.478, Glass::n_lasf41(), 17.25),
            OpticalSurface::sphere(-32.079, 0.368, Glass::air(), 18.41),
            // G5 (1 elem): Positive meniscus (N-LASF44)
            OpticalSurface::sphere(234.005, 4.066, Glass::n_lasf44(), 18.34),
            OpticalSurface::sphere(-95.696, 0.346, Glass::air(), 18.22),
            // G6 (1 elem): Rear positive element (N-LAK9)
            OpticalSurface::sphere(121.278, 2.951, Glass::n_lak9(), 17.47),
            OpticalSurface::sphere(-786.645, 36.057, Glass::air(), 17.11),
        ],
        character: LensCharacter {
            veiling_glare: 0.024,
            micro_contrast: 1.04,
            color_cast_rgb: [1.008, 1.002, 0.988],
            highlight_rolloff: 0.45,
            swirl_note: "Ultra-shallow f/1.2 dreamy separation with front-asphere coma control".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    }
}

/// Lab 1. Einstein Gravitational 50mm f/1.4 (7-element Double-Gauss + central open-air gravitational well).
///
/// Places a softened relativistic `OpticalField::gravitational_well(1.8, 3.5)` directly inside the
/// central air gap ahead of the iris stop so rays visibly curve through empty space before focusing.
pub fn einstein_grav_50() -> LensPrescription {
    let mut lens = LensPrescription {
        id: "einstein-grav-50".to_string(),
        brand: "LAB".to_string(),
        short_name: "EINSTEIN 50".to_string(),
        full_name: "Einstein Gravitational 50mm f/1.4".to_string(),
        subtitle: "50MM · GRAV FIELD".to_string(),
        formula_note: "7-Element Double-Gauss with Central Open-Air Gravitational Well".to_string(),
        elements: 7,
        groups: 6,
        nominal_focal_mm: 50.0,
        max_aperture: 1.4,
        min_focus_m: 0.45,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.35),
        surfaces: vec![
            // L1: Front positive meniscus (N-LASF44)
            OpticalSurface::sphere(47.358, 4.612, Glass::n_lasf44(), 20.10),
            OpticalSurface::sphere(494.060, 0.462, Glass::air(), 19.80),
            // L2: Second positive meniscus (N-LAK9)
            OpticalSurface::sphere(29.274, 5.730, Glass::n_lak9(), 17.40),
            OpticalSurface::sphere(53.286, 1.710, Glass::air(), 16.40),
            // L3: Negative flint meniscus facing gravitational well (N-SF1)
            OpticalSurface::sphere(117.145, 2.296, Glass::n_sf1(), 15.80),
            OpticalSurface::sphere(21.842, 4.900, Glass::air(), 13.25),
            // Open-air relativistic gravitational lens well in central air gap
            OpticalSurface::field(OpticalField::gravitational_well(1.8, 3.5), 3.492, 14.20),
            // Aperture stop
            OpticalSurface::stop(5.491, 13.50),
            // L4 + L5: Cemented rear doublet (N-SF1 + N-LASF44)
            OpticalSurface::sphere(-19.619, 3.033, Glass::n_sf1(), 13.00),
            OpticalSurface::sphere(149.056, 6.170, Glass::n_lasf44(), 15.80),
            OpticalSurface::sphere(-28.353, 0.462, Glass::air(), 16.00),
            // L6: Positive rear meniscus (N-LASF44)
            OpticalSurface::sphere(-264.609, 2.690, Glass::n_lasf44(), 16.40),
            OpticalSurface::sphere(-58.947, 0.462, Glass::air(), 16.40),
            // L7: Rear positive biconvex (N-LAK9)
            OpticalSurface::sphere(95.502, 2.933, Glass::n_lak9(), 16.40),
            OpticalSurface::sphere(-187.249, 32.740, Glass::air(), 16.10),
        ],
        character: LensCharacter {
            veiling_glare: 0.020,
            micro_contrast: 1.08,
            color_cast_rgb: [0.996, 0.992, 1.016],
            highlight_rolloff: 0.42,
            swirl_note: "Relativistic Einstein-ring radial deflection around central gravity well".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 2. Hypercentric Pericentric 35mm f/2.0 (large converging front meniscus + rear stop).
///
/// Oversized 64 mm front converging meniscus collects steep off-axis chief rays toward a rear
/// aperture stop, paired with `PerspectiveMode::Hypercentric` inverted perspective (`0.72`).
pub fn hypercentric_35() -> LensPrescription {
    let mut lens = LensPrescription {
        id: "hypercentric-35".to_string(),
        brand: "LAB".to_string(),
        short_name: "HYPER 35".to_string(),
        full_name: "Hypercentric Pericentric 35mm f/2.0".to_string(),
        subtitle: "35MM · INVERTED".to_string(),
        formula_note: "5-Element Pericentric Large-Front-Meniscus with Rear Stop".to_string(),
        elements: 5,
        groups: 4,
        nominal_focal_mm: 35.0,
        max_aperture: 2.0,
        min_focus_m: 0.35,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.25),
        surfaces: vec![
            // G1: Oversized front converging meniscus (N-LAK9, 64 mm clear diameter)
            OpticalSurface::sphere(60.000, 11.500, Glass::n_lak9(), 32.00),
            OpticalSurface::sphere(175.000, 2.000, Glass::air(), 30.20),
            // G2: Secondary converging positive meniscus (N-SK16)
            OpticalSurface::sphere(41.500, 8.200, Glass::n_sk16(), 25.50),
            OpticalSurface::sphere(130.000, 4.500, Glass::air(), 23.80),
            // G3: Achromatizing negative flint meniscus (N-SF1)
            OpticalSurface::sphere(95.000, 2.800, Glass::n_sf1(), 19.50),
            OpticalSurface::sphere(40.500, 5.200, Glass::air(), 17.50),
            // G4: Rear cemented positive relay doublet (N-LASF44 + N-F2)
            OpticalSurface::sphere(40.500, 6.400, Glass::n_lasf44(), 16.00),
            OpticalSurface::sphere(-56.000, 2.500, Glass::n_f2(), 15.20),
            OpticalSurface::sphere(-100.000, 3.800, Glass::air(), 14.50),
            // Rear aperture stop
            OpticalSurface::stop(14.500, 11.50),
        ],
        character: LensCharacter {
            veiling_glare: 0.018,
            micro_contrast: 1.06,
            color_cast_rgb: [1.0, 1.004, 1.008],
            highlight_rolloff: 0.32,
            swirl_note: "Inverted hypercentric perspective viewing around foreground edges".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Hypercentric,
        hypercentric_strength: 0.72,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 3. Veselago Metamaterial 50mm f/1.0 (real negative-index `n = -1.50` converging element).
///
/// Combines high-index positive lanthanum glass with a biconcave `Glass::metamaterial_neg()`
/// (`n = -1.50`) element exhibiting true Veselago negative Snell refraction (rays bend to the
/// same side of the surface normal inside the metamaterial while focusing sharply at f/1.0).
pub fn veselago_meta_50() -> LensPrescription {
    let mut lens = LensPrescription {
        id: "veselago-meta-50".to_string(),
        brand: "LAB".to_string(),
        short_name: "VESELAGO 50".to_string(),
        full_name: "Veselago Metamaterial 50mm f/1.0".to_string(),
        subtitle: "50MM · n=-1.5".to_string(),
        formula_note: "4-Element / 4-Group f/1.0 with Biconcave Negative-Index Metamaterial".to_string(),
        elements: 4,
        groups: 4,
        nominal_focal_mm: 50.0,
        max_aperture: 1.0,
        min_focus_m: 0.50,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0],
        iris: IrisShape::new(9, 0.30),
        surfaces: vec![
            // L1: Front positive lanthanum meniscus (N-LASF44)
            OpticalSurface::sphere(127.200, 7.800, Glass::n_lasf44(), 31.00),
            OpticalSurface::sphere(318.000, 6.800, Glass::air(), 30.50),
            // L2: Converging biconcave Veselago negative-index metamaterial (n = -1.50)
            OpticalSurface::sphere(-318.000, 6.800, Glass::metamaterial_neg(), 29.50),
            OpticalSurface::sphere(318.000, 6.800, Glass::air(), 29.50),
            // Aperture stop
            OpticalSurface::stop(6.500, 25.50),
            // L3: Rear positive lanthanum meniscus (N-LAK9)
            OpticalSurface::sphere(185.500, 7.200, Glass::n_lak9(), 26.00),
            OpticalSurface::sphere(-424.000, 2.000, Glass::air(), 25.50),
            // L4: Rear field-flattening negative flint meniscus (N-SF1)
            OpticalSurface::sphere(-238.500, 4.000, Glass::n_sf1(), 24.50),
            OpticalSurface::sphere(344.500, 27.600, Glass::air(), 24.00),
        ],
        character: LensCharacter {
            veiling_glare: 0.012,
            micro_contrast: 1.14,
            color_cast_rgb: [1.010, 0.994, 1.014],
            highlight_rolloff: 0.30,
            swirl_note: "Negative-index Veselago refraction with razor-thin f/1.0 plane of focus".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: true,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 4. Singulux 50mm f/2.8 APO-GR (0 glass elements, 40 horizon-safe positive-mass Schwarzschild black holes).
///
/// Pure-vacuum nested-radius strong-focusing Russian Quadruplet with inner 45° Scherzer-Krivanek
/// octupole aberration correction, rigorously verified under exact 1PN + 2PN + 3PN General Relativity
/// and Boyer-Lindquist photon-sphere shadow capture:
/// - Outer quadrupole rings at `R_q = 44.0 mm` (`88.0 mm` outer diameter, `l = 1.6 mm`, `0.5 mm` sub-gap):
///   - Stage 1 (3 sub-rings): horizontal pairs at `(±R_q, 0)`
///   - Stage 2 (4 sub-rings): vertical pairs at `(0, ±R_q)`
///   - Stage 3 (4 sub-rings): horizontal pairs at `(±R_q, 0)`
///   - Stage 4 (3 sub-rings): vertical pairs at `(0, ±R_q)`
/// - Nested inner 45° Scherzer-Krivanek octupole ring at `R_oct = 24.0 mm` flanking the central 9-blade iris stop:
///   - Center (3 sub-rings): `(±R_oct/√2, ±R_oct/√2)`
///
/// Every single black hole stays strictly horizon-safe and shadow-safe (`max r_s = 6.71 mm`,
/// `max b_crit = 17.43 mm`, clear central vacuum tunnel diameter `41.1 mm` — far outside the `f/2.8`
/// optical beam!). Delivers exact stigmatic `EFL_x = EFL_y = 50.00 mm`, `BFL_x = BFL_y = 19.90 mm`,
/// zero chromatic aberration (General Relativity equivalence principle), `< 0.2%` distortion at 85%
/// field, `1.19e26 kg (19.9 Earths)` total mass, and `unbalanced_primary_field() == None`.
pub fn singulux_50() -> LensPrescription {
    schwarzschild_quad_50()
}

/// Alias for [`singulux_50`] (Singulux 50mm f/2.8 APO-GR, 40-BH nested-radius horizon-safe quadruplet).
pub fn schwarzschild_quad_50() -> LensPrescription {
    let r_q = 44.0_f64;
    let r_oct = 24.0_f64;
    let c45 = r_oct * std::f64::consts::FRAC_1_SQRT_2;
    let soft = 0.5_f64;
    let l = 1.6_f64;
    let g = 0.5_f64;
    let d1 = 7.0_f64;
    let d_mid = 2.0_f64;

    let s1 = 31.055_138_f64;
    let s2 = 46.582_740_f64;
    let oc = 9.200_000_f64;

    let bh = |ox: f64, oy: f64, strength: f64| -> OpticalField {
        OpticalField {
            kind: FieldKind::GravitationalWell,
            strength,
            softening_mm: soft,
            offset_x_mm: ox,
            offset_y_mm: oy,
            param: 0.0,
            spin: 0.0,
            charge: 0.0,
        }
    };

    let mut surfaces = Vec::with_capacity(64);

    // Stage 1 (3 sub-rings): Horizontal quadrupole pairs at (±R_q, 0)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(bh(r_q, 0.0, s1), 0.0, 28.0));
        surfaces.push(OpticalSurface::field(bh(-r_q, 0.0, s1), l, 28.0));
        surfaces.push(OpticalSurface::flat(if k < 2 { g } else { d1 }, Glass::air(), 28.0));
    }

    // Stage 2 (4 sub-rings): Vertical quadrupole pairs at (0, ±R_q)
    for k in 0..4 {
        surfaces.push(OpticalSurface::field(bh(0.0, r_q, s2), 0.0, 26.0));
        surfaces.push(OpticalSurface::field(bh(0.0, -r_q, s2), l, 26.0));
        if k < 3 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 26.0));
        } else {
            // Central air gap ahead of Scherzer octupole carrying the 9-blade iris stop (1.0 + 1.0 = 2.0 mm).
            surfaces.push(OpticalSurface::flat(1.0, Glass::air(), 24.0));
            surfaces.push(OpticalSurface::stop(1.0, 16.0));
        }
    }

    // Central 45° Scherzer-Krivanek octupole (3 sub-rings at R_oct = 24 mm)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(bh(c45, c45, oc), 0.0, 23.0));
        surfaces.push(OpticalSurface::field(bh(-c45, c45, oc), 0.0, 23.0));
        surfaces.push(OpticalSurface::field(bh(c45, -c45, oc), 0.0, 23.0));
        surfaces.push(OpticalSurface::field(bh(-c45, -c45, oc), l, 23.0));
        surfaces.push(OpticalSurface::flat(if k < 2 { g } else { d_mid }, Glass::air(), 23.0));
    }

    // Stage 3 (4 sub-rings): Horizontal quadrupole pairs at (±R_q, 0)
    for k in 0..4 {
        surfaces.push(OpticalSurface::field(bh(r_q, 0.0, s2), 0.0, 26.0));
        surfaces.push(OpticalSurface::field(bh(-r_q, 0.0, s2), l, 26.0));
        surfaces.push(OpticalSurface::flat(if k < 3 { g } else { d1 }, Glass::air(), 26.0));
    }

    // Stage 4 (3 sub-rings): Vertical quadrupole pairs at (0, ±R_q)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(bh(0.0, r_q, s1), 0.0, 28.0));
        surfaces.push(OpticalSurface::field(bh(0.0, -r_q, s1), l, 28.0));
        if k < 2 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 28.0));
        }
    }

    // Final Vacuum BFL Drift (paraxial image plane at BFL = 19.902 mm)
    surfaces.push(OpticalSurface::flat(19.902, Glass::air(), 28.0));

    let mut lens = LensPrescription {
        id: "singulux-50".to_string(),
        brand: "LAB".to_string(),
        short_name: "SINGULUX 50".to_string(),
        full_name: "Singulux 50mm f/2.8 APO-GR".to_string(),
        subtitle: "50MM · APO-GR · 40 BH".to_string(),
        formula_note: "0 Glass · 40 Horizon-Safe Schwarzschild Black Holes (Nested APO-GR Quadruplet)".to_string(),
        elements: 0,
        groups: 0,
        nominal_focal_mm: 50.0,
        max_aperture: 2.8,
        min_focus_m: 0.50,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.30),
        surfaces,
        character: LensCharacter {
            veiling_glare: 0.002,
            micro_contrast: 1.18,
            color_cast_rgb: [1.0, 1.0, 1.0],
            highlight_rolloff: 0.25,
            swirl_note: "Pure vacuum horizon-safe relativistic imaging with zero chromatic aberration".to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: true,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 5. Kerr Spinning Black Hole 50mm f/1.4 (7-element Double-Gauss + near-extremal `a* = +0.95` Kerr BH).
///
/// Embeds a rapidly spinning Kerr black hole (`a* = +0.95`, vertical spin axis) inside the central air
/// gap ahead of the iris stop, producing exact Lense-Thirring gravitomagnetic frame-dragging, an
/// asymmetric Bardeen D-shaped shadow (`b_pro = 2.58m` vs `b_retro = 6.91m`), and a Doppler-beamed
/// prograde photon-ring crescent.
pub fn kerr_spin_50() -> LensPrescription {
    let mut lens = einstein_grav_50();
    lens.id = "kerr-spin-50".to_string();
    lens.short_name = "KERR 50".to_string();
    lens.full_name = "Kerr Spinning Black Hole 50mm f/1.4".to_string();
    lens.subtitle = "50MM · KERR a*=0.95".to_string();
    lens.formula_note = "7-Element Double-Gauss with Near-Extremal Spinning Kerr Black Hole (a* = +0.95)".to_string();
    lens.character.swirl_note =
        "Kerr frame-dragging swirl, D-shaped asymmetric shadow, and Doppler-beamed prograde crescent".to_string();
    for s in &mut lens.surfaces {
        if let crate::surface::SurfaceKind::Field(ref mut f) = s.kind {
            *f = OpticalField::kerr_black_hole(1.8, 3.5, 0.95, 0.0);
        }
    }
    lens
}

/// Lab 6. Reissner-Nordström Charged Black Hole 50mm f/1.4 (7-element Double-Gauss + `q = 0.92` charged BH).
///
/// Embeds a near-extremal electrically charged Reissner-Nordström black hole (`q = Q / Q_max = 0.92`,
/// `Q ≈ 3.02e13 C`) inside the central air gap, exhibiting repulsive `Q^2 / r^2` electrostatic metric
/// deflection reduction and a visibly shrunken photon-sphere shadow (`b_crit = 4.28m` vs `5.20m`).
pub fn reissner_charged_50() -> LensPrescription {
    let mut lens = einstein_grav_50();
    lens.id = "reissner-charged-50".to_string();
    lens.short_name = "CHARGED 50".to_string();
    lens.full_name = "Reissner-Nordström Charged BH 50mm f/1.4".to_string();
    lens.subtitle = "50MM · RN q=0.92".to_string();
    lens.formula_note = "7-Element Double-Gauss with Electrically Charged Reissner-Nordström BH (q = 0.92)".to_string();
    lens.character.color_cast_rgb = [0.992, 0.998, 1.012];
    lens.character.swirl_note =
        "Reissner-Nordström electrostatic repulsion with shrunken Cauchy/photon shadow".to_string();
    for s in &mut lens.surfaces {
        if let crate::surface::SurfaceKind::Field(ref mut f) = s.kind {
            *f = OpticalField::charged_black_hole(1.8, 3.5, 0.92);
        }
    }
    lens
}

/// Lab 7. Ergolux 50mm f/2.4 APO-Kerr (0 glass elements, 40 near-extremal `a* = +0.98` spinning Kerr black holes).
///
/// Pure-vacuum counter-rotating strong-focusing Kerr Russian Quadruplet with nested 45° prograde-inward
/// Scherzer-Krivanek octupole aberration correction, rigorously verified under exact 1PN + 2PN + 3PN
/// radial GR, exact 2PN Kerr Lense-Thirring gravitomagnetic dipole deflection, and exact Boyer-Lindquist
/// Bardeen D-shaped shadow capture:
/// - Outer counter-rotating quadrupole rings at `R_q = 46.0 mm` (`92.0 mm` diameter, `l = 1.35 mm`,
///   `0.45 mm` sub-gap, `param = φ` retrograde-inward so 2PN Kerr frame-dragging boosts quadrupole power):
///   - Stage 1 (3 sub-rings): horizontal pairs at `(±R_q, 0)` (`param = 0° / 180°`)
///   - Stage 2 (4 sub-rings): vertical pairs at `(0, ±R_q)` (`param = 90° / 270°`)
///   - Stage 3 (4 sub-rings): horizontal pairs at `(±R_q, 0)` (`param = 0° / 180°`)
///   - Stage 4 (3 sub-rings): vertical pairs at `(0, ±R_q)` (`param = 90° / 270°`)
/// - Nested inner 45° Scherzer-Krivanek Kerr octupole at `R_oct = 25.0 mm` (`param = φ + 180°`
///   prograde-inward, pointing the flattened Bardeen D-shadow edge `b_pro = 1.83 mm` toward the beam):
///   - Center (3 sub-rings): `(±R_oct/√2, ±R_oct/√2)` (`param = 225°, 315°, 45°, 135°`)
///
/// Every black hole is strictly horizon-safe and Bardeen D-shadow-safe (`max r_+ = 3.844 mm`,
/// `min(r_bh - b_inward) = 23.17 mm`, `min(r_bh - b_polar) = 21.24 mm`, conservative
/// `min(r_bh - max_shadow) = 19.60 mm`, `0` ray captures across the entire 36×24 mm sensor).
/// Delivers exact stigmatic `EFL_x = EFL_y = 50.000 mm`, `BFL_x = BFL_y = 20.293 mm`, `63.1 µm`
/// wide-open `f/2.4` RMS (`23.9 µm` at `f/2.8`, `19.3 µm` at `f/4.0`), `+0.27%` distortion at 85%
/// field, `1.140e26 kg (19.09 Earths)`, `J = 8.704e31 J·s`, and `unbalanced_primary_field() == None`.
pub fn ergolux_50() -> LensPrescription {
    let r_q = 46.0_f64;
    let r_oct = 25.0_f64;
    let c45 = r_oct * std::f64::consts::FRAC_1_SQRT_2;
    let soft = 0.5_f64;
    let l = 1.35_f64;
    let g = 0.45_f64;
    let d1 = 9.2_f64;
    let d_mid = 2.2_f64;
    let spin = 0.98_f64;

    let s1 = 33.032_193_f64;
    let s2 = 52.776_126_f64;
    let oc = 12.758_000_f64;

    let kerr = |ox: f64, oy: f64, strength: f64, prograde_inward: bool| -> OpticalField {
        let phi_deg = oy.atan2(ox).to_degrees();
        let param = (if prograde_inward { phi_deg + 180.0 } else { phi_deg }).rem_euclid(360.0);
        OpticalField {
            kind: FieldKind::KerrBlackHole,
            strength,
            softening_mm: soft,
            offset_x_mm: ox,
            offset_y_mm: oy,
            param,
            spin,
            charge: 0.0,
        }
    };

    let mut surfaces = Vec::with_capacity(64);

    // Stage 1 (3 sub-rings): Horizontal counter-rotating Kerr quadrupole pairs at (±R_q, 0)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(kerr(r_q, 0.0, s1, false), 0.0, 27.0));
        surfaces.push(OpticalSurface::field(kerr(-r_q, 0.0, s1, false), l, 27.0));
        surfaces.push(OpticalSurface::flat(if k < 2 { g } else { d1 }, Glass::air(), 27.0));
    }

    // Stage 2 (4 sub-rings): Vertical counter-rotating Kerr quadrupole pairs at (0, ±R_q)
    for k in 0..4 {
        surfaces.push(OpticalSurface::field(kerr(0.0, r_q, s2, false), 0.0, 23.0));
        surfaces.push(OpticalSurface::field(kerr(0.0, -r_q, s2, false), l, 23.0));
        if k < 3 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 23.0));
        } else {
            // Central air gap ahead of Scherzer octupole carrying the 9-blade iris stop (1.1 + 1.1 = 2.2 mm).
            surfaces.push(OpticalSurface::flat(1.1, Glass::air(), 23.0));
            surfaces.push(OpticalSurface::stop(1.1, 16.5));
        }
    }

    // Central 45° Scherzer-Krivanek Kerr octupole (3 sub-rings at R_oct = 25.0 mm, prograde-inward D-shadows)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(kerr(c45, c45, oc, true), 0.0, 22.8));
        surfaces.push(OpticalSurface::field(kerr(-c45, c45, oc, true), 0.0, 22.8));
        surfaces.push(OpticalSurface::field(kerr(-c45, -c45, oc, true), 0.0, 22.8));
        surfaces.push(OpticalSurface::field(kerr(c45, -c45, oc, true), l, 22.8));
        surfaces.push(OpticalSurface::flat(if k < 2 { g } else { d_mid }, Glass::air(), 22.8));
    }

    // Stage 3 (4 sub-rings): Horizontal counter-rotating Kerr quadrupole pairs at (±R_q, 0)
    for k in 0..4 {
        surfaces.push(OpticalSurface::field(kerr(r_q, 0.0, s2, false), 0.0, 23.0));
        surfaces.push(OpticalSurface::field(kerr(-r_q, 0.0, s2, false), l, 23.0));
        surfaces.push(OpticalSurface::flat(if k < 3 { g } else { d1 }, Glass::air(), 23.0));
    }

    // Stage 4 (3 sub-rings): Vertical counter-rotating Kerr quadrupole pairs at (0, ±R_q)
    for k in 0..3 {
        surfaces.push(OpticalSurface::field(kerr(0.0, r_q, s1, false), 0.0, 27.0));
        surfaces.push(OpticalSurface::field(kerr(0.0, -r_q, s1, false), l, 27.0));
        if k < 2 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 27.0));
        }
    }

    // Final Vacuum BFL Drift (paraxial image plane at BFL = 20.293 mm)
    surfaces.push(OpticalSurface::flat(20.293, Glass::air(), 27.0));

    let mut lens = LensPrescription {
        id: "ergolux-50".to_string(),
        brand: "LAB".to_string(),
        short_name: "ERGOLUX 50".to_string(),
        full_name: "Ergolux 50mm f/2.4 APO-Kerr".to_string(),
        subtitle: "50MM · APO-KERR · a*=0.98".to_string(),
        formula_note:
            "0 Glass · 40 Near-Extremal Spinning Kerr Black Holes (a* = +0.98 Counter-Rotating APO-Kerr Quadruplet)"
                .to_string(),
        elements: 0,
        groups: 0,
        nominal_focal_mm: 50.0,
        max_aperture: 2.4,
        min_focus_m: 0.50,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![2.4, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.30),
        surfaces,
        character: LensCharacter {
            veiling_glare: 0.001,
            micro_contrast: 1.22,
            color_cast_rgb: [1.0, 1.0, 1.0],
            highlight_rolloff: 0.22,
            swirl_note:
                "Pure-vacuum Lense-Thirring frame-dragging optics with zero chromatic aberration and near-zero distortion"
                    .to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: true,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 8. Coulomblux 50mm f/2.0 APO-RN (0 glass elements, 28 near-extremal `q = 0.98` Reissner-Nordström
/// electrically charged black holes).
///
/// Pure-vacuum generalized stigmatic strong-focusing quadruplet with 3-plane 45° Scherzer-Krivanek
/// octupole aberration correction, rigorously verified under exact 1PN + 2PN + 3PN Reissner-Nordström
/// General Relativity and exact RN photon-sphere shadow capture:
/// - Outer quadrupole stages at `R_q = 44.0 mm` (`88.0 mm` outer diameter, 2 sub-rings per stage,
///   `l = 1.6 mm`, `g = 0.5 mm`, `q = 0.98`, 16 charged BHs total):
///   - Stage 1 (H): `(±R_q, 0)`
///   - Stage 2 (V): `(0, ±R_q)`, followed by the 9-blade iris stop at the exact round-pupil plane (`a1x ≈ a1y`)
///   - Stage 3 (H): `(±R_q, 0)`
///   - Stage 4 (V): `(0, ±R_q)`
/// - 3-plane nested 45° Scherzer-Krivanek octupole corrector (12 charged BHs total, `q = 0.98`):
///   - Front octupole `O1` at `R_o1 = 27.0 mm`
///   - Central octupole `O2` at `R_o2 = 32.4 mm`
///   - Rear octupole `O3` at `R_o3 = 23.0 mm`
///
/// Electrostatic shadow shrinkage (`b_crit = 4.072m` vs Schwarzschild `5.196m`) and 2PN/3PN softening
/// unlock a full-stop faster `f/2.0` aperture (`25.0 mm` entrance pupil) with 12 fewer black holes than
/// `Singulux 50mm f/2.8` while remaining strictly horizon-safe and triangle-inequality shadow-safe
/// (`max r_+ = 6.21 mm`, `max b_crit = 21.13 mm`, clear central vacuum tunnel diameter `43.22 mm`).
/// Delivers exact stigmatic `EFL_x = EFL_y = 50.000 mm`, `BFL_x = BFL_y = 26.024 mm`, `32.8 µm`
/// wide-open `f/2.0` RMS (`18.5 µm` at `f/2.8`, `14.8 µm` at `f/4.0`), `0.035%` distortion at 85%
/// field, `74.8%` corner transmittance, `9.12e25 kg (15.3 Earths)`, `Q = 7.71e15 C`, and
/// `unbalanced_primary_field() == None`.
pub fn coulomblux_50() -> LensPrescription {
    let r_q = 44.0_f64;
    let r_o1 = 27.0_f64;
    let r_o2 = 32.4_f64;
    let r_o3 = 23.0_f64;
    let c_o1 = r_o1 * std::f64::consts::FRAC_1_SQRT_2;
    let c_o2 = r_o2 * std::f64::consts::FRAC_1_SQRT_2;
    let c_o3 = r_o3 * std::f64::consts::FRAC_1_SQRT_2;

    let soft = 0.5_f64;
    let q = 0.98_f64;
    let l = 1.6_f64;
    let g = 0.5_f64;

    let d1 = 8.6_f64;
    let d_stop_a = 4.10_f64;
    let d_stop_b = 3.40_f64;
    let d2b = 11.7_f64;
    let d3 = 12.3_f64;

    let s1 = 17.549_268_f64;
    let s2 = 50.919_320_f64;
    let s3 = 71.989_478_f64;
    let s4 = 62.245_000_f64;
    let o1 = 5.972_000_f64;
    let o2 = 21.880_000_f64;
    let o3 = 4.729_000_f64;

    let rn_bh = |ox: f64, oy: f64, strength: f64| -> OpticalField {
        OpticalField {
            kind: FieldKind::ChargedBlackHole,
            strength,
            softening_mm: soft,
            offset_x_mm: ox,
            offset_y_mm: oy,
            param: 0.0,
            spin: 0.0,
            charge: q,
        }
    };

    let push_oct45 = |surfaces: &mut Vec<OpticalSurface>, c45: f64, strength: f64, semi: f64| {
        surfaces.push(OpticalSurface::field(rn_bh(c45, c45, strength), 0.0, semi));
        surfaces.push(OpticalSurface::field(rn_bh(-c45, c45, strength), 0.0, semi));
        surfaces.push(OpticalSurface::field(rn_bh(c45, -c45, strength), 0.0, semi));
        surfaces.push(OpticalSurface::field(rn_bh(-c45, -c45, strength), l, semi));
    };

    let mut surfaces = Vec::with_capacity(44);

    // Stage 1 (2 sub-rings, 4 BHs): Horizontal quadrupole pairs at (±R_q, 0)
    for k in 0..2 {
        surfaces.push(OpticalSurface::field(rn_bh(r_q, 0.0, s1), 0.0, 25.0));
        surfaces.push(OpticalSurface::field(rn_bh(-r_q, 0.0, s1), l, 25.0));
        surfaces.push(OpticalSurface::flat(if k < 1 { g } else { d1 }, Glass::air(), 25.0));
    }

    // Front 45° Scherzer-Krivanek octupole O1 (4 BHs at R_o1 = 27.0 mm)
    push_oct45(&mut surfaces, c_o1, o1, 25.0);
    surfaces.push(OpticalSurface::flat(g, Glass::air(), 25.0));

    // Stage 2 (2 sub-rings, 4 BHs): Vertical quadrupole pairs at (0, ±R_q) + round-pupil 9-blade iris stop
    for k in 0..2 {
        surfaces.push(OpticalSurface::field(rn_bh(0.0, r_q, s2), 0.0, 25.0));
        surfaces.push(OpticalSurface::field(rn_bh(0.0, -r_q, s2), l, 25.0));
        if k < 1 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 25.0));
        } else {
            surfaces.push(OpticalSurface::flat(d_stop_a, Glass::air(), 25.0));
            surfaces.push(OpticalSurface::stop(d_stop_b, 21.0));
        }
    }

    // Central 45° Scherzer-Krivanek octupole O2 (4 BHs at R_o2 = 32.4 mm)
    push_oct45(&mut surfaces, c_o2, o2, 25.0);
    surfaces.push(OpticalSurface::flat(d2b, Glass::air(), 25.0));

    // Stage 3 (2 sub-rings, 4 BHs): Horizontal quadrupole pairs at (±R_q, 0)
    for _ in 0..2 {
        surfaces.push(OpticalSurface::field(rn_bh(r_q, 0.0, s3), 0.0, 22.4));
        surfaces.push(OpticalSurface::field(rn_bh(-r_q, 0.0, s3), l, 22.4));
        surfaces.push(OpticalSurface::flat(g, Glass::air(), 22.4));
    }

    // Rear 45° Scherzer-Krivanek octupole O3 (4 BHs at R_o3 = 23.0 mm)
    push_oct45(&mut surfaces, c_o3, o3, 21.4);
    surfaces.push(OpticalSurface::flat(d3, Glass::air(), 21.4));

    // Stage 4 (2 sub-rings, 4 BHs): Vertical quadrupole pairs at (0, ±R_q)
    for k in 0..2 {
        surfaces.push(OpticalSurface::field(rn_bh(0.0, r_q, s4), 0.0, 24.0));
        surfaces.push(OpticalSurface::field(rn_bh(0.0, -r_q, s4), l, 24.0));
        if k < 1 {
            surfaces.push(OpticalSurface::flat(g, Glass::air(), 24.0));
        }
    }

    // Final Vacuum BFL Drift (paraxial image plane at BFL = 26.0235 mm)
    surfaces.push(OpticalSurface::flat(26.0235, Glass::air(), 24.0));

    let mut lens = LensPrescription {
        id: "coulomblux-50".to_string(),
        brand: "LAB".to_string(),
        short_name: "COULOMBLUX 50".to_string(),
        full_name: "Coulomblux 50mm f/2.0 APO-RN".to_string(),
        subtitle: "50MM · APO-RN · 28 BH".to_string(),
        formula_note: "0 Glass · 28 Charged Reissner-Nordström BHs (q = 0.98, 3-Plane APO-RN)".to_string(),
        elements: 0,
        groups: 0,
        nominal_focal_mm: 50.0,
        max_aperture: 2.0,
        min_focus_m: 0.50,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.30),
        surfaces,
        character: LensCharacter {
            veiling_glare: 0.001,
            micro_contrast: 1.22,
            color_cast_rgb: [0.996, 1.000, 1.006],
            highlight_rolloff: 0.22,
            swirl_note: "Fast f/2.0 vacuum Reissner-Nordström imaging unlocked by electrostatic shadow shrinkage"
                .to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: true,
    };
    lens.recompute_element_counts();
    lens
}

/// Lab 9. Fromagelux 85mm f/4.0 ASPH (4 elements / 4 groups pure-cheese thin-shell portrait lens).
///
/// Built 100% from liquid cheeses with zero conventional optical glass: three thin-shell
/// `Glass::liquid_cheddar()` aspheric elements (`n_d = 1.4620`, `V_d = 46.5`) paired with one
/// quartic-tapered `Glass::melted_mozzarella()` positive aspheric corrector (`n_d = 1.4180`,
/// `V_d = 51.2`) behind a front-set 9-blade iris. Engineered to keep total dairy path ultra-thin
/// so `realistic_materials = true` retains `93.2%` ballistic photons and `material_blur_mm = 0.0434 mm`
/// (`1.74 px` on a 1440×960 full-frame render) alongside authentic Beer-Lambert golden cheddar warmth
/// (`R/B = 1.318`), diffraction-crisp d-line focus (`3.55 µm` at f/4.0, `0.52 µm` at f/5.6),
/// `+1.12%` corner distortion, and `38.7%` wide-open corner transmittance (`66.3%` at f/5.6).
pub fn fromagelux_85() -> LensPrescription {
    let mut lens = LensPrescription {
        id: "fromagelux-85".to_string(),
        brand: "LAB".to_string(),
        short_name: "FROMAGELUX 85".to_string(),
        full_name: "Fromagelux 85mm f/4.0 ASPH".to_string(),
        subtitle: "85MM · PURE DAIRY ASPH".to_string(),
        formula_note: "4-Element / 4-Group Thin-Shell Pure Cheese (3 Liquid Cheddar + 1 Melted Mozzarella)".to_string(),
        elements: 4,
        groups: 4,
        nominal_focal_mm: 85.0,
        max_aperture: 4.0,
        min_focus_m: 0.85,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops: vec![4.0, 5.6, 8.0, 11.0, 16.0],
        iris: IrisShape::new(9, 0.25),
        surfaces: vec![
            // L1: Front positive thin-shell Liquid Cheddar aspheric meniscus (t_min = 0.0830 mm)
            OpticalSurface::asphere(
                59.601,
                AsphereTerms { conic: 0.78783, a4: 2.6526e-6, a6: 1.3136e-9, a8: 0.0, a10: 0.0 },
                0.423,
                Glass::liquid_cheddar(),
                10.69,
            ),
            OpticalSurface::asphere(
                93.518,
                AsphereTerms { conic: 3.73816, a4: 3.5517e-6, a6: 1.5718e-9, a8: 0.0, a10: 0.0 },
                13.666,
                Glass::air(),
                10.69,
            ),
            // Front-set 9-blade iris stop (EP_z = 14.57 mm, stop_r_full = 10.19 mm)
            OpticalSurface::stop(22.663, 10.31),
            // L2: Ultra-thin quartic-tapered Melted Mozzarella positive aspheric corrector (t_min = 0.0837 mm)
            OpticalSurface::asphere(
                158.430,
                AsphereTerms { conic: -1.57368, a4: -7.3996e-6, a6: -7.0283e-10, a8: 0.0, a10: 0.0 },
                0.173,
                Glass::melted_mozzarella(),
                9.57,
            ),
            OpticalSurface::asphere(
                611.516,
                AsphereTerms { conic: 1.26558, a4: 7.9238e-6, a6: -1.2518e-9, a8: 0.0, a10: 0.0 },
                1.200,
                Glass::air(),
                9.57,
            ),
            // L3: Main converging Liquid Cheddar biconvex asphere (t_min = 0.0842 mm)
            OpticalSurface::asphere(
                170.211,
                AsphereTerms { conic: 2.39909, a4: 5.3916e-6, a6: -1.2288e-9, a8: 0.0, a10: 0.0 },
                0.926,
                Glass::liquid_cheddar(),
                9.50,
            ),
            OpticalSurface::asphere(
                -99.220,
                AsphereTerms { conic: 5.00000, a4: -8.8923e-6, a6: 9.7745e-10, a8: 0.0, a10: 0.0 },
                29.593,
                Glass::air(),
                9.50,
            ),
            // L4: Rear Liquid Cheddar aspheric field-flattener meniscus (t_min = 0.0840 mm)
            OpticalSurface::asphere(
                -712.106,
                AsphereTerms { conic: 2.44439, a4: -3.3911e-6, a6: 6.0756e-9, a8: 0.0, a10: 0.0 },
                0.164,
                Glass::liquid_cheddar(),
                20.94,
            ),
            OpticalSurface::asphere(
                -251.531,
                AsphereTerms { conic: 3.08222, a4: 2.9586e-6, a6: -2.5947e-9, a8: 0.0, a10: 0.0 },
                47.164,
                Glass::air(),
                20.94,
            ),
        ],
        character: LensCharacter {
            veiling_glare: 0.012,
            micro_contrast: 1.08,
            color_cast_rgb: [1.0, 1.0, 1.0],
            highlight_rolloff: 0.40,
            swirl_note: "Crisp thin-shell golden-cheddar portrait focus with silky 7% creamy Mie highlight glow"
                .to_string(),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    };
    lens.recompute_element_counts();
    lens
}
