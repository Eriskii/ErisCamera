//! 7-wavelength visible spectrum reconstruction, photographic emulsion spectral sensitivities,
//! chromogenic CMY dye absorption spectra, Beer-Lambert transmission, and print/scanner optics.

use serde::{Deserialize, Serialize};

/// Number of discrete optical wavelength samples aligned across `eriscamera-optics` and `eriscamera-film`.
pub const NUM_WAVELENGTHS: usize = 7;

/// 7-wavelength optical grid (nm) spanning blue-violet to deep red.
pub const WAVELENGTHS_NM: [f64; NUM_WAVELENGTHS] = [440.0, 470.0, 505.0, 545.0, 585.0, 620.0, 655.0];

/// Trapezoidal wavelength integration widths `Δλ` (nm) for [`WAVELENGTHS_NM`].
pub const WAVELENGTH_WEIGHTS_NM: [f64; NUM_WAVELENGTHS] = [30.0, 32.5, 37.5, 40.0, 37.5, 35.0, 35.0];

/// CIE 1931 2-degree standard observer color matching functions `(x_bar, y_bar, z_bar)` at [`WAVELENGTHS_NM`].
pub const CIE_1931_2DEG_CMF: [[f64; 3]; NUM_WAVELENGTHS] = [
    [0.34828, 0.02300, 1.74706], // 440 nm
    [0.19536, 0.09098, 1.28764], // 470 nm
    [0.00240, 0.40730, 0.21230], // 505 nm
    [0.35970, 0.98030, 0.01340], // 545 nm
    [0.97860, 0.81630, 0.00140], // 585 nm
    [0.85445, 0.38100, 0.00019], // 620 nm
    [0.21870, 0.08160, 0.00000], // 655 nm
];

/// CIE D65 standard daylight relative spectral power distribution at [`WAVELENGTHS_NM`] (normalized to 560 nm = 1.0).
pub const CIE_D65_SPD: [f64; NUM_WAVELENGTHS] = [1.0486, 1.1486, 1.0857, 1.0440, 0.9282, 0.8770, 0.8196];

/// CIE D65 white point in CIE XYZ (`Y = 1.0`, from exact chromaticity `x = 0.3127, y = 0.3290`).
pub const CIE_D65_XYZ: [f64; 3] = [0.9504559270516716, 1.00000, 1.0890577507598784];

/// Exact CIE XYZ (D65 `0.3127, 0.3290`) -> Linear sRGB / Rec. 709 transformation matrix.
const XYZ_TO_SRGB: [[f64; 3]; 3] = [
    [3.2409699419045213, -1.5373831775700935, -0.4986107602930033],
    [-0.9692436362808798, 1.8759675015077206, 0.04155505740717561],
    [0.05563007969699361, -0.20397695888897657, 1.0569715142428786],
];

/// Exact CIE XYZ (D65) -> Linear Display P3 transformation matrix.
const XYZ_TO_DISPLAY_P3: [[f64; 3]; 3] = [
    [2.493496911941425, -0.9313836179191239, -0.40271078445071684],
    [-0.8294889695615747, 1.7626640603183463, 0.023624685841943577],
    [0.03584583024378447, -0.07617238926804182, 0.9568845240076872],
];

/// Linear RGB working color space for spectral power reconstruction and output conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WorkingColorSpace {
    /// Linear sRGB / Rec. 709 (D65 white point).
    #[default]
    LinearSrgb,
    /// Linear Display P3 (D65 white point).
    LinearDisplayP3,
}

/// Smooth, positive, partition-of-unity reflectance basis `[R, G, B]` over [`WAVELENGTHS_NM`] for Linear sRGB.
///
/// At every wavelength `i`, `SRGB_REFLECTANCE_BASIS[0][i] + [1][i] + [2][i] == 1.0` exactly,
/// guaranteeing positivity for all non-negative RGB values, energy conservation, and exact white
/// preservation (`[1.0, 1.0, 1.0] -> CIE_D65_SPD`).
const SRGB_REFLECTANCE_BASIS: [[f64; NUM_WAVELENGTHS]; 3] = [
    // Red primary basis (reproduces sRGB R chromaticity closely while staying smooth & non-negative)
    [0.02, 0.00, 0.00, 0.02, 0.32, 0.98, 1.00],
    // Green primary basis
    [0.00, 0.14, 0.80, 0.98, 0.68, 0.02, 0.00],
    // Blue primary basis
    [0.98, 0.86, 0.20, 0.00, 0.00, 0.00, 0.00],
];

/// Smooth, positive, partition-of-unity reflectance basis `[R, G, B]` over [`WAVELENGTHS_NM`] for Linear Display P3.
///
/// Narrower spectral overlap than sRGB to match Display P3's wider red and green primaries while
/// preserving exact partition of unity (`R + G + B == 1.0` at every wavelength -> `[1,1,1] == D65`).
const DISPLAY_P3_REFLECTANCE_BASIS: [[f64; NUM_WAVELENGTHS]; 3] = [
    [0.00, 0.00, 0.00, 0.00, 0.42, 1.00, 1.00],
    [0.00, 0.04, 0.78, 1.00, 0.58, 0.00, 0.00],
    [1.00, 0.96, 0.22, 0.00, 0.00, 0.00, 0.00],
];

/// Reconstructs a smooth, non-negative 7-wavelength scene spectral power distribution from linear RGB.
///
/// Properties:
/// - **Positive**: every wavelength bin is `>= 0.0` for any non-negative RGB input (negative inputs are clamped to `0.0`).
/// - **Energy-conserving & linear**: scaling RGB by `k` scales every wavelength bin by `k`.
/// - **Exact D65 white preservation**: `[1.0, 1.0, 1.0]` maps identically to [`CIE_D65_SPD`].
#[inline]
pub fn rgb_to_spectrum(rgb: [f32; 3], space: WorkingColorSpace) -> [f64; NUM_WAVELENGTHS] {
    let basis = match space {
        WorkingColorSpace::LinearSrgb => &SRGB_REFLECTANCE_BASIS,
        WorkingColorSpace::LinearDisplayP3 => &DISPLAY_P3_REFLECTANCE_BASIS,
    };
    let r = (rgb[0] as f64).max(0.0);
    let g = (rgb[1] as f64).max(0.0);
    let b = (rgb[2] as f64).max(0.0);

    let mut spd = [0.0_f64; NUM_WAVELENGTHS];
    for i in 0..NUM_WAVELENGTHS {
        let refl = r * basis[0][i] + g * basis[1][i] + b * basis[2][i];
        spd[i] = CIE_D65_SPD[i] * refl;
    }
    spd
}

/// Convenience wrapper for [`rgb_to_spectrum`] in [`WorkingColorSpace::LinearSrgb`].
#[inline]
pub fn srgb_to_spectrum(rgb: [f32; 3]) -> [f64; NUM_WAVELENGTHS] {
    rgb_to_spectrum(rgb, WorkingColorSpace::LinearSrgb)
}

/// Convenience wrapper for [`rgb_to_spectrum`] in [`WorkingColorSpace::LinearDisplayP3`].
#[inline]
pub fn display_p3_to_spectrum(rgb: [f32; 3]) -> [f64; NUM_WAVELENGTHS] {
    rgb_to_spectrum(rgb, WorkingColorSpace::LinearDisplayP3)
}

/// Precomputed D65 white-point quadrature normalization factors `[kx, ky, kz]` so that
/// `spectrum_to_xyz(&CIE_D65_SPD) == CIE_D65_XYZ` to machine precision.
const fn d65_xyz_norm_scales() -> [f64; 3] {
    let mut raw = [0.0_f64; 3];
    let mut i = 0;
    while i < NUM_WAVELENGTHS {
        let w = CIE_D65_SPD[i] * WAVELENGTH_WEIGHTS_NM[i];
        raw[0] += w * CIE_1931_2DEG_CMF[i][0];
        raw[1] += w * CIE_1931_2DEG_CMF[i][1];
        raw[2] += w * CIE_1931_2DEG_CMF[i][2];
        i += 1;
    }
    [CIE_D65_XYZ[0] / raw[0], CIE_D65_XYZ[1] / raw[1], CIE_D65_XYZ[2] / raw[2]]
}

const XYZ_QUAD_SCALES: [f64; 3] = d65_xyz_norm_scales();

/// Integrates a 7-wavelength spectral power distribution against the CIE 1931 2-degree CMFs
/// to produce D65-calibrated CIE XYZ tristimulus values.
#[inline]
pub fn spectrum_to_xyz(spd: &[f64; NUM_WAVELENGTHS]) -> [f64; 3] {
    let mut xyz = [0.0_f64; 3];
    for i in 0..NUM_WAVELENGTHS {
        let s = spd[i] * WAVELENGTH_WEIGHTS_NM[i];
        xyz[0] += s * CIE_1931_2DEG_CMF[i][0];
        xyz[1] += s * CIE_1931_2DEG_CMF[i][1];
        xyz[2] += s * CIE_1931_2DEG_CMF[i][2];
    }
    [xyz[0] * XYZ_QUAD_SCALES[0], xyz[1] * XYZ_QUAD_SCALES[1], xyz[2] * XYZ_QUAD_SCALES[2]]
}

/// Converts CIE XYZ (D65) tristimulus values into linear RGB in the specified working color space.
#[inline]
pub fn xyz_to_linear_rgb(xyz: [f64; 3], space: WorkingColorSpace) -> [f32; 3] {
    let mat = match space {
        WorkingColorSpace::LinearSrgb => &XYZ_TO_SRGB,
        WorkingColorSpace::LinearDisplayP3 => &XYZ_TO_DISPLAY_P3,
    };
    [
        (mat[0][0] * xyz[0] + mat[0][1] * xyz[1] + mat[0][2] * xyz[2]) as f32,
        (mat[1][0] * xyz[0] + mat[1][1] * xyz[1] + mat[1][2] * xyz[2]) as f32,
        (mat[2][0] * xyz[0] + mat[2][1] * xyz[1] + mat[2][2] * xyz[2]) as f32,
    ]
}

/// Evaluates a normalized Planckian blackbody spectral power distribution at `kelvin` K over [`WAVELENGTHS_NM`].
///
/// Normalized so that the 545 nm bin equals `1.0`. Useful for tungsten halogen enlarger lamps (~3100 K)
/// and tungsten-balanced motion-picture calibration (3200 K).
pub fn blackbody_spd(kelvin: f64) -> [f64; NUM_WAVELENGTHS] {
    let t = kelvin.clamp(1500.0, 25000.0);
    // Second radiation constant c2 = h*c/k_B = 1.438776877e-2 m*K = 1.438776877e7 nm*K.
    const C2_NM_K: f64 = 1.438_776_877e7;
    let mut spd = [0.0_f64; NUM_WAVELENGTHS];
    for (i, &lam) in WAVELENGTHS_NM.iter().enumerate() {
        let lam5 = lam.powi(5);
        let exp_term = (C2_NM_K / (lam * t)).exp() - 1.0;
        spd[i] = 1.0 / (lam5 * exp_term);
    }
    let ref_val = spd[3].max(1e-30);
    for v in &mut spd {
        *v /= ref_val;
    }
    spd
}

/// 7-wavelength log-linear spectral sensitivity curves for the Red, Green, and Blue emulsion layers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpectralSensitivity {
    /// Red-sensitive bottom emulsion layer `S_R(λ)` (cyan-dye-forming in color negative).
    pub r: [f64; NUM_WAVELENGTHS],
    /// Green-sensitive middle emulsion layer `S_G(λ)` (magenta-dye-forming in color negative).
    pub g: [f64; NUM_WAVELENGTHS],
    /// Blue-sensitive top emulsion layer `S_B(λ)` (yellow-dye-forming in color negative).
    pub b: [f64; NUM_WAVELENGTHS],
}

impl SpectralSensitivity {
    /// Integrates a scene spectral power distribution `spd` against the three emulsion sensitivity
    /// curves, normalized relative to `reference_illuminant` at `mid_gray` (`0.18`).
    ///
    /// Returns linear relative exposure `[H_R, H_G, H_B]` where `H_c = 1.0` for an 18% gray card
    /// illuminated by `reference_illuminant`.
    pub fn integrate_exposure(
        &self,
        spd: &[f64; NUM_WAVELENGTHS],
        reference_illuminant: &[f64; NUM_WAVELENGTHS],
        mid_gray: f64,
    ) -> [f64; 3] {
        let layers = [&self.r, &self.g, &self.b];
        let mut exposure = [0.0_f64; 3];
        for (c, sens) in layers.iter().enumerate() {
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..NUM_WAVELENGTHS {
                let w = WAVELENGTH_WEIGHTS_NM[i] * sens[i];
                num += spd[i] * w;
                den += (reference_illuminant[i] * mid_gray) * w;
            }
            exposure[c] = if den > 1e-12 { (num / den).max(0.0) } else { 0.0 };
        }
        exposure
    }
}

/// Published-style and experimental emulsion spectral sensitivity families across C-41, ECN-2, E-6, B&W,
/// false-color infrared, orthochromatic wet-plate, redscale, and channel-swapped lomographic emulsions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SpectralProfile {
    /// Kodak Portra family: smooth skin-tone red/green overlap with gentle amber separation.
    #[default]
    C41KodakPortra,
    /// Kodak Gold / Ektar family: crisp red-green notch around 580 nm for vivid warmth and clean reds.
    C41KodakVivid,
    /// Fujifilm 4th-layer cyan-sensitive emulsion (Pro 400H / Superia): extended 505 nm green-cyan response.
    C41FujiFourthLayer,
    /// Kodak Vision3 500T / CineStill 800T: tungsten 3200K balanced with elevated blue-layer sensitivity.
    Ecn2Tungsten3200K,
    /// Kodak Vision3 250D: daylight 5500K balanced motion-picture negative sensitivity.
    Ecn2Daylight5500K,
    /// Fujifilm Velvia 50: narrow high-purity spectral sensitivity lobes for saturated landscapes.
    E6SlideVelvia,
    /// Fujifilm Provia 100F / Kodak Ektachrome E100: balanced crisp transparency sensitivity.
    E6SlideNeutral,
    /// Classic cubic-grain panchromatic B&W (Tri-X 400 / HP5+): full visible sensitivity with mild blue lift.
    PanchromaticBwClassic,
    /// Modern tabular-grain panchromatic B&W (T-Max 100 / Delta 3200): flatter orthopanchromatic response.
    PanchromaticBwTabular,
    /// Kodak Aerochrome III 1443 False-Color Infrared: shifts vegetation & red-green light into crimson/magenta.
    AerochromeInfrared,
    /// LomoChrome Purple XR: inverted green/blue sensitizers transforming foliage into electric violet-purple.
    LomochromePurple,
    /// LomoChrome Turquoise: red↔blue swapped emulsion turning skies golden-amber and warm reds aqua-teal.
    LomochromeTurquoise,
    /// 1890s Orthochromatic (Red-Blind): strong UV/blue/green response, blind to deep red (620–655 nm = 0).
    OrthochromaticBlue,
    /// Back-exposed Redscale emulsion: light enters through the amber base exposing Red first, Green weak, Blue faint.
    RedscaleReversed,
    /// 1907 Lumière Autochrome dichromatic potato-starch screen aesthetic: coral-amber vs muted slate-teal.
    DichromaticAutochrome,
}

impl SpectralProfile {
    /// All selectable spectral sensitivity profiles for the Film Lab UI.
    pub const ALL: [Self; 15] = [
        Self::C41KodakPortra,
        Self::C41KodakVivid,
        Self::C41FujiFourthLayer,
        Self::Ecn2Tungsten3200K,
        Self::Ecn2Daylight5500K,
        Self::E6SlideVelvia,
        Self::E6SlideNeutral,
        Self::PanchromaticBwClassic,
        Self::PanchromaticBwTabular,
        Self::AerochromeInfrared,
        Self::LomochromePurple,
        Self::LomochromeTurquoise,
        Self::OrthochromaticBlue,
        Self::RedscaleReversed,
        Self::DichromaticAutochrome,
    ];

    /// Human-readable display label for the Film Lab inspector.
    pub const fn label(self) -> &'static str {
        match self {
            Self::C41KodakPortra => "C-41 Kodak Portra (Smooth Skin)",
            Self::C41KodakVivid => "C-41 Kodak Vivid (Gold / Ektar)",
            Self::C41FujiFourthLayer => "C-41 Fujifilm 4th Cyan Layer",
            Self::Ecn2Tungsten3200K => "ECN-2 Tungsten 3200K (Vision3 T)",
            Self::Ecn2Daylight5500K => "ECN-2 Daylight 5500K (Vision3 D)",
            Self::E6SlideVelvia => "E-6 Slide Velvia (High Purity)",
            Self::E6SlideNeutral => "E-6 Slide Neutral (Provia / E100)",
            Self::PanchromaticBwClassic => "B&W Panchromatic Classic",
            Self::PanchromaticBwTabular => "B&W Orthopanchromatic Tabular",
            Self::AerochromeInfrared => "Aerochrome III False-Color IR",
            Self::LomochromePurple => "LomoChrome Purple (Green→Violet)",
            Self::LomochromeTurquoise => "LomoChrome Turquoise (Red↔Blue)",
            Self::OrthochromaticBlue => "1890s Orthochromatic (Red-Blind)",
            Self::RedscaleReversed => "Redscale (Back-Exposed Base)",
            Self::DichromaticAutochrome => "1907 Autochrome (Two-Band)",
        }
    }

    /// Returns the realistic 7-wavelength spectral sensitivity curves `(S_R, S_G, S_B)` for this profile.
    pub fn curves(self) -> SpectralSensitivity {
        match self {
            // Wavelengths: [440, 470, 505, 545, 585, 620, 655] nm
            Self::C41KodakPortra => SpectralSensitivity {
                r: [0.01, 0.02, 0.04, 0.14, 0.56, 1.00, 0.86],
                g: [0.03, 0.14, 0.56, 1.00, 0.34, 0.03, 0.00],
                b: [1.00, 0.74, 0.09, 0.00, 0.00, 0.00, 0.00],
            },
            Self::C41KodakVivid => SpectralSensitivity {
                r: [0.01, 0.01, 0.03, 0.09, 0.44, 1.00, 0.94],
                g: [0.03, 0.12, 0.52, 1.00, 0.38, 0.02, 0.00],
                b: [1.00, 0.78, 0.07, 0.00, 0.00, 0.00, 0.00],
            },
            Self::C41FujiFourthLayer => SpectralSensitivity {
                // Fuji's cyan-sensitive 4th layer boosts emerald/aqua separation near 505 nm
                r: [0.01, 0.02, 0.06, 0.11, 0.48, 1.00, 0.82],
                g: [0.04, 0.19, 0.74, 1.00, 0.28, 0.02, 0.00],
                b: [1.00, 0.76, 0.12, 0.01, 0.00, 0.00, 0.00],
            },
            Self::Ecn2Tungsten3200K => SpectralSensitivity {
                // 3200K cinema stock: higher blue sensitivity & slightly narrower red for mixed tungsten/neon
                r: [0.01, 0.02, 0.04, 0.13, 0.50, 1.00, 0.90],
                g: [0.04, 0.16, 0.62, 1.00, 0.32, 0.02, 0.00],
                b: [1.00, 0.82, 0.14, 0.01, 0.00, 0.00, 0.00],
            },
            Self::Ecn2Daylight5500K => SpectralSensitivity {
                r: [0.01, 0.02, 0.04, 0.12, 0.52, 1.00, 0.88],
                g: [0.03, 0.14, 0.58, 1.00, 0.34, 0.02, 0.00],
                b: [1.00, 0.75, 0.10, 0.00, 0.00, 0.00, 0.00],
            },
            Self::E6SlideVelvia => SpectralSensitivity {
                // Narrow spectral lobes maximize chromatic purity and emerald/magenta separation
                r: [0.00, 0.01, 0.02, 0.06, 0.34, 1.00, 0.96],
                g: [0.02, 0.09, 0.56, 1.00, 0.24, 0.01, 0.00],
                b: [1.00, 0.68, 0.05, 0.00, 0.00, 0.00, 0.00],
            },
            Self::E6SlideNeutral => SpectralSensitivity {
                r: [0.01, 0.01, 0.03, 0.10, 0.46, 1.00, 0.90],
                g: [0.03, 0.12, 0.58, 1.00, 0.30, 0.02, 0.00],
                b: [1.00, 0.74, 0.08, 0.00, 0.00, 0.00, 0.00],
            },
            Self::PanchromaticBwClassic => {
                // Classic panchromatic: lively blue-cyan, strong green, natural red rolloff at 655 nm
                let pan = [0.68, 0.84, 0.94, 1.00, 0.92, 0.76, 0.42];
                SpectralSensitivity { r: pan, g: pan, b: pan }
            }
            Self::PanchromaticBwTabular => {
                // Modern flat panchromatic: slightly less blue exaggeration, cleaner red skin-tone separation
                let pan = [0.56, 0.78, 0.92, 1.00, 0.96, 0.84, 0.56];
                SpectralSensitivity { r: pan, g: pan, b: pan }
            }
            Self::AerochromeInfrared => SpectralSensitivity {
                // Kodak Aerochrome III 1443 false-color infrared:
                // Red/Cyan-forming layer responds strongly to green foliage + deep red/IR -> bright crimson-red!
                // Green/Magenta layer shifts toward deep red -> yellow-orange warm highlights!
                // Blue/Yellow layer stays in blue-cyan -> deep electric indigo sky!
                r: [0.00, 0.04, 0.48, 0.96, 0.78, 0.90, 1.00],
                g: [0.02, 0.08, 0.14, 0.24, 0.72, 1.00, 0.62],
                b: [1.00, 0.88, 0.26, 0.05, 0.02, 0.02, 0.00],
            },
            Self::LomochromePurple => SpectralSensitivity {
                // LomoChrome Purple: swaps green response into both Red and Blue couplers -> lush violet/magenta!
                r: [0.05, 0.12, 0.36, 0.78, 0.84, 1.00, 0.86],
                g: [0.46, 0.72, 0.24, 0.12, 0.38, 0.74, 0.52],
                b: [0.30, 0.48, 0.86, 1.00, 0.42, 0.12, 0.04],
            },
            Self::LomochromeTurquoise => SpectralSensitivity {
                // LomoChrome Turquoise: Red and Blue layer sensitizers swapped!
                r: [1.00, 0.82, 0.18, 0.04, 0.02, 0.02, 0.00],
                g: [0.04, 0.16, 0.58, 1.00, 0.36, 0.04, 0.00],
                b: [0.02, 0.04, 0.08, 0.16, 0.52, 1.00, 0.94],
            },
            Self::OrthochromaticBlue => {
                // 1890s Orthochromatic (red-blind wet-plate / silver iodide): zero sensitivity > 600 nm!
                let ortho = [1.00, 0.96, 0.78, 0.46, 0.10, 0.01, 0.00];
                SpectralSensitivity { r: ortho, g: ortho, b: ortho }
            }
            Self::RedscaleReversed => SpectralSensitivity {
                // Film loaded backwards in cassette: amber base blocks blue & attenuates green before exposure!
                r: [0.02, 0.04, 0.12, 0.34, 0.78, 1.00, 0.96],
                g: [0.01, 0.04, 0.22, 0.62, 0.92, 0.74, 0.38],
                b: [0.18, 0.24, 0.16, 0.28, 0.54, 0.66, 0.42],
            },
            Self::DichromaticAutochrome => SpectralSensitivity {
                // Two-band 1907 vintage screen: warm orange-red vs cool slate-teal, subdued green
                r: [0.04, 0.08, 0.20, 0.44, 0.84, 1.00, 0.88],
                g: [0.14, 0.32, 0.68, 0.86, 0.66, 0.34, 0.12],
                b: [0.96, 0.88, 0.52, 0.18, 0.04, 0.02, 0.00],
            },
        }
    }

    /// Returns the effective calibration reference illuminant for exposing this spectral profile.
    ///
    /// Daylight and B&W profiles reference D65; 3200K tungsten profiles shift slightly warmer
    /// (~5200K effective filtration balance, approximating a partial 85-series correction) so
    /// tungsten spectral sensitivity still drives authentic cyan-blue / amber separation without
    /// pushing the red layer prematurely onto its shadow toe under daylight scenes.
    pub fn reference_illuminant(self) -> [f64; NUM_WAVELENGTHS] {
        match self {
            Self::Ecn2Tungsten3200K => {
                let bb = blackbody_spd(5000.0);
                let mut out = [0.0_f64; NUM_WAVELENGTHS];
                for i in 0..NUM_WAVELENGTHS {
                    out[i] = 0.72 * CIE_D65_SPD[i] + 0.28 * bb[i];
                }
                out
            }
            _ => CIE_D65_SPD,
        }
    }
}

/// Subtractive chromogenic CMY (or neutral metallic silver) dye absorption spectra and orange coupler mask.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DyeSet {
    /// Cyan dye spectral absorption `A_C(λ)` (formed by Red layer; peaks 620–655 nm with real unwanted blue/green tail).
    pub cyan: [f64; NUM_WAVELENGTHS],
    /// Magenta dye spectral absorption `A_M(λ)` (formed by Green layer; peaks 545 nm with real unwanted blue absorption).
    pub magenta: [f64; NUM_WAVELENGTHS],
    /// Yellow dye spectral absorption `A_Y(λ)` (formed by Blue layer; peaks 440–470 nm).
    pub yellow: [f64; NUM_WAVELENGTHS],
    /// Integral colored-coupler orange mask density at zero dye formation (C-41 & ECN-2).
    /// Consumed gradually as cyan and magenta dyes develop to auto-correct secondary absorptions.
    pub orange_mask: [f64; NUM_WAVELENGTHS],
    /// Unexposed clear/tinted film base optical density across wavelength.
    pub base_density: [f64; NUM_WAVELENGTHS],
    /// Reference dye density at which colored couplers are substantially consumed (`~2.4`).
    pub mask_reference_density: f64,
    /// True for black-and-white metallic-silver emulsions (neutral absorption across all wavelengths).
    pub is_monochrome: bool,
}

impl DyeSet {
    /// Kodak Portra C-41 chromogenic dyes with integral orange coupler mask.
    pub const fn c41_kodak_portra() -> Self {
        // Wavelengths: [440, 470, 505, 545, 585, 620, 655] nm
        Self {
            cyan: [0.11, 0.10, 0.14, 0.20, 0.52, 0.94, 1.00],
            magenta: [0.24, 0.20, 0.56, 1.00, 0.44, 0.08, 0.05],
            yellow: [1.00, 0.86, 0.24, 0.05, 0.02, 0.01, 0.01],
            orange_mask: [0.64, 0.54, 0.34, 0.22, 0.10, 0.05, 0.04],
            base_density: [0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.06],
            mask_reference_density: 2.8,
            is_monochrome: false,
        }
    }

    /// Kodak Gold / Ektar C-41 dyes with cleaner red/yellow transmission and vivid dye separation.
    pub const fn c41_kodak_vivid() -> Self {
        Self {
            cyan: [0.10, 0.09, 0.12, 0.18, 0.48, 0.95, 1.00],
            magenta: [0.22, 0.18, 0.54, 1.00, 0.42, 0.07, 0.04],
            yellow: [1.00, 0.88, 0.22, 0.04, 0.01, 0.01, 0.01],
            orange_mask: [0.68, 0.56, 0.35, 0.23, 0.11, 0.05, 0.04],
            base_density: [0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.06],
            mask_reference_density: 2.8,
            is_monochrome: false,
        }
    }

    /// Fujifilm C-41 dyes (Pro 400H / Superia) with signature emerald-cyan dye curves.
    pub const fn c41_fuji() -> Self {
        Self {
            cyan: [0.10, 0.09, 0.15, 0.21, 0.50, 0.92, 1.00],
            magenta: [0.25, 0.21, 0.52, 1.00, 0.46, 0.09, 0.05],
            yellow: [1.00, 0.85, 0.26, 0.05, 0.02, 0.01, 0.01],
            orange_mask: [0.60, 0.50, 0.31, 0.21, 0.10, 0.05, 0.04],
            base_density: [0.09, 0.08, 0.08, 0.07, 0.06, 0.06, 0.06],
            mask_reference_density: 2.8,
            is_monochrome: false,
        }
    }

    /// Kodak Vision3 / CineStill ECN-2 cinema dyes (low-contrast, deep orange-amber coupler mask).
    pub const fn ecn2_vision3() -> Self {
        Self {
            cyan: [0.10, 0.09, 0.13, 0.19, 0.51, 0.94, 1.00],
            magenta: [0.23, 0.19, 0.55, 1.00, 0.43, 0.07, 0.04],
            yellow: [1.00, 0.86, 0.23, 0.05, 0.02, 0.01, 0.01],
            orange_mask: [0.72, 0.60, 0.38, 0.25, 0.12, 0.06, 0.05],
            base_density: [0.09, 0.08, 0.07, 0.07, 0.06, 0.06, 0.06],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// Fujifilm Velvia 50 E-6 transparency dyes (high purity, zero orange mask, clear base).
    pub const fn e6_velvia() -> Self {
        Self {
            cyan: [0.07, 0.06, 0.09, 0.14, 0.42, 0.94, 1.00],
            magenta: [0.16, 0.13, 0.48, 1.00, 0.36, 0.05, 0.03],
            yellow: [1.00, 0.84, 0.18, 0.03, 0.01, 0.01, 0.01],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// Fujifilm Provia 100F / Kodak Ektachrome E100 E-6 transparency dyes (clean neutral clear base).
    pub const fn e6_neutral() -> Self {
        Self {
            cyan: [0.08, 0.07, 0.11, 0.16, 0.46, 0.94, 1.00],
            magenta: [0.18, 0.15, 0.52, 1.00, 0.40, 0.06, 0.03],
            yellow: [1.00, 0.85, 0.20, 0.04, 0.01, 0.01, 0.01],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// Neutral metallic silver emulsion for panchromatic Black & White stocks.
    pub const fn silver_monochrome() -> Self {
        Self {
            cyan: [1.0 / 3.0; NUM_WAVELENGTHS],
            magenta: [1.0 / 3.0; NUM_WAVELENGTHS],
            yellow: [1.0 / 3.0; NUM_WAVELENGTHS],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.12; NUM_WAVELENGTHS],
            mask_reference_density: 3.0,
            is_monochrome: true,
        }
    }

    /// **Bleach Bypass (Skip-Bleach Cinema)**: metallic silver remains deposited alongside CMY dyes,
    /// lifting wideband neutral absorption across all wavelengths -> gritty crushed shadows & muted chroma!
    pub const fn bleach_bypass_silver() -> Self {
        Self {
            cyan: [0.34, 0.33, 0.36, 0.40, 0.62, 0.94, 1.00],
            magenta: [0.42, 0.39, 0.64, 1.00, 0.56, 0.33, 0.31],
            yellow: [1.00, 0.90, 0.44, 0.32, 0.30, 0.29, 0.29],
            orange_mask: [0.48, 0.40, 0.26, 0.17, 0.08, 0.04, 0.03],
            base_density: [0.16, 0.15, 0.14, 0.13, 0.13, 0.13, 0.13],
            mask_reference_density: 2.6,
            is_monochrome: false,
        }
    }

    /// **Cross-Processed E-6 Slide in C-41 Chemistry**: steep unmasked chromogenic dyes with heavy
    /// emerald-cyan shadow crossover and punchy golden-yellow highlights!
    pub const fn cross_process_e6_c41() -> Self {
        Self {
            cyan: [0.06, 0.05, 0.10, 0.24, 0.60, 1.00, 0.94],
            magenta: [0.30, 0.24, 0.42, 0.92, 0.54, 0.12, 0.06],
            yellow: [1.00, 0.92, 0.32, 0.06, 0.01, 0.01, 0.01],
            orange_mask: [0.18, 0.10, 0.02, 0.04, 0.08, 0.06, 0.04],
            base_density: [0.12, 0.07, 0.05, 0.06, 0.08, 0.08, 0.07],
            mask_reference_density: 2.8,
            is_monochrome: false,
        }
    }

    /// **1842 Herschel Cyanotype (Prussian Blue `Fe₄[Fe(CN)₆]₃`)**: intense red & yellow absorption
    /// with deep royal Prussian-blue midtones, crisp cotton-rag highlights, and midnight-indigo shadows!
    pub const fn cyanotype_prussian_blue() -> Self {
        Self {
            cyan: [0.14, 0.17, 0.28, 0.42, 0.62, 0.78, 0.82],
            magenta: [0.14, 0.16, 0.25, 0.38, 0.56, 0.70, 0.74],
            yellow: [0.13, 0.15, 0.23, 0.35, 0.50, 0.64, 0.68],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.03, 0.03, 0.03, 0.04, 0.04, 0.04, 0.04],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// **Archival Sulfide Sepia Toning**: warm chestnut-brown silver sulfide dye absorption
    /// absorbing blue-violet more steeply than deep red-amber!
    pub const fn sepia_sulfide() -> Self {
        Self {
            cyan: [0.54, 0.48, 0.40, 0.33, 0.27, 0.22, 0.19],
            magenta: [0.52, 0.46, 0.38, 0.31, 0.25, 0.20, 0.18],
            yellow: [0.49, 0.44, 0.36, 0.30, 0.24, 0.19, 0.17],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.09, 0.07, 0.05, 0.04, 0.03, 0.03, 0.03],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// **1858 Radioactive Uranotype (`UO₂(NO₃)₂` Uranyl Ferrocyanide)**: rich rusty terracotta /
    /// brick-red absorption spectrum with deep burnt-mahogany shadows and faint uranyl yellow-ivory base!
    pub const fn uranotype_rust_red() -> Self {
        Self {
            cyan: [0.80, 0.72, 0.56, 0.43, 0.28, 0.17, 0.14],
            magenta: [0.74, 0.66, 0.52, 0.39, 0.25, 0.15, 0.13],
            yellow: [0.66, 0.58, 0.46, 0.35, 0.22, 0.14, 0.12],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            // Faint uranyl yellow-green paper/base tint (absorbs violet 440nm, passes 545-585nm)
            base_density: [0.14, 0.09, 0.04, 0.03, 0.04, 0.06, 0.07],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// **1842 Chrysotype (Plasmonic Nanogold Colloid)**: localized gold surface-plasmon resonance
    /// peaking around 545 nm produces shimmering royal plum-violet shadows and antique-gold highlights!
    pub const fn chrysotype_gold_violet() -> Self {
        Self {
            cyan: [0.30, 0.37, 0.58, 0.74, 0.50, 0.24, 0.20],
            magenta: [0.28, 0.35, 0.55, 0.70, 0.46, 0.22, 0.18],
            yellow: [0.26, 0.32, 0.50, 0.64, 0.42, 0.20, 0.17],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            base_density: [0.07, 0.06, 0.04, 0.04, 0.03, 0.03, 0.03],
            mask_reference_density: 3.0,
            is_monochrome: false,
        }
    }

    /// **Expired Film Soup (Acid / Citrus / 1984 Chemistry)**: shifted magenta-amber chemical fog
    /// stain and faded cyan coupler response!
    pub const fn soup_expired_acid() -> Self {
        Self {
            cyan: [0.16, 0.14, 0.18, 0.24, 0.44, 0.78, 0.84],
            magenta: [0.28, 0.26, 0.62, 1.00, 0.50, 0.12, 0.08],
            yellow: [0.96, 0.88, 0.34, 0.10, 0.04, 0.02, 0.02],
            orange_mask: [0.52, 0.44, 0.38, 0.36, 0.14, 0.06, 0.05],
            base_density: [0.20, 0.16, 0.18, 0.22, 0.11, 0.08, 0.08],
            mask_reference_density: 2.5,
            is_monochrome: false,
        }
    }

    /// **Liquid Cheddar β-Carotene Dairy Chromophore**: intense blue-violet absorption (`440–505 nm`)
    /// with warm golden-amber cheese transmission (`585–655 nm`)!
    pub const fn cheese_curd_carotene() -> Self {
        Self {
            cyan: [0.24, 0.20, 0.16, 0.22, 0.50, 0.88, 0.96],
            magenta: [0.42, 0.36, 0.56, 0.94, 0.40, 0.08, 0.05],
            yellow: [1.04, 0.96, 0.44, 0.10, 0.02, 0.01, 0.01],
            orange_mask: [0.0; NUM_WAVELENGTHS],
            // Natural aged cheddar β-carotene golden base tint (absorbs blue/violet directly on slide!)
            base_density: [0.58, 0.44, 0.22, 0.08, 0.03, 0.02, 0.02],
            mask_reference_density: 2.8,
            is_monochrome: false,
        }
    }

    /// Scales the integral orange coupler mask density (`0.0` removes mask cleanly; `2.0` doubles it).
    pub fn scale_orange_mask(&mut self, scale: f64) {
        let s = scale.clamp(0.0, 3.0);
        for v in &mut self.orange_mask {
            *v = (*v * s).clamp(0.0, 2.5);
        }
    }

    /// Mixes neutral metallic-silver absorption into CMY dyes to simulate partial or full bleach bypass (`0.0..=1.0`).
    pub fn apply_bleach_bypass(&mut self, mix: f64) {
        let m = mix.clamp(0.0, 1.0);
        if m <= 1e-4 || self.is_monochrome {
            return;
        }
        let silver = 0.36;
        for i in 0..NUM_WAVELENGTHS {
            self.cyan[i] = self.cyan[i] * (1.0 - 0.55 * m) + silver * m;
            self.magenta[i] = self.magenta[i] * (1.0 - 0.55 * m) + silver * m;
            self.yellow[i] = self.yellow[i] * (1.0 - 0.55 * m) + silver * m;
        }
    }

    /// Sets uniform clear/fogged base optical density across all 7 wavelengths.
    pub fn set_uniform_base_density(&mut self, density: f64) {
        let d = density.clamp(0.0, 1.5);
        self.base_density.fill(d);
    }
}

/// Named chromogenic, metallic, historical, and experimental dye chemistries for the Film Lab UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DyePreset {
    #[default]
    C41Portra,
    C41Vivid,
    C41Fuji,
    Ecn2Vision3,
    E6Velvia,
    E6Neutral,
    SilverMonochrome,
    BleachBypassSilver,
    CrossProcessE6InC41,
    CyanotypePrussianBlue,
    SepiaSulfide,
    UranotypeRustRed,
    ChrysotypeGoldViolet,
    SoupExpiredAcid,
    CheeseCurdCarotene,
}

impl DyePreset {
    /// All 15 selectable dye chemistries in display order.
    pub const ALL: [Self; 15] = [
        Self::C41Portra,
        Self::C41Vivid,
        Self::C41Fuji,
        Self::Ecn2Vision3,
        Self::E6Velvia,
        Self::E6Neutral,
        Self::SilverMonochrome,
        Self::BleachBypassSilver,
        Self::CrossProcessE6InC41,
        Self::CyanotypePrussianBlue,
        Self::SepiaSulfide,
        Self::UranotypeRustRed,
        Self::ChrysotypeGoldViolet,
        Self::SoupExpiredAcid,
        Self::CheeseCurdCarotene,
    ];

    /// Human-readable label for the Film Lab inspector.
    pub const fn label(self) -> &'static str {
        match self {
            Self::C41Portra => "C-41 Kodak Portra Dyes + Orange Mask",
            Self::C41Vivid => "C-41 Kodak Vivid (Gold / Ektar)",
            Self::C41Fuji => "C-41 Fujifilm Emerald-Cyan Dyes",
            Self::Ecn2Vision3 => "ECN-2 Cinema Vision3 Dyes",
            Self::E6Velvia => "E-6 Velvia Slide (Clear Base)",
            Self::E6Neutral => "E-6 Neutral Slide (Provia / E100)",
            Self::SilverMonochrome => "Metallic Silver (Neutral B&W)",
            Self::BleachBypassSilver => "Bleach Bypass (Retained Silver + CMY)",
            Self::CrossProcessE6InC41 => "Cross-Process (E-6 in C-41 Bath)",
            Self::CyanotypePrussianBlue => "Cyanotype Prussian Blue (Fe³⁺)",
            Self::SepiaSulfide => "Darkroom Sulfide Sepia Toning",
            Self::UranotypeRustRed => "Uranotype Brick-Red (Radioactive U)",
            Self::ChrysotypeGoldViolet => "Chrysotype Nanogold (Violet-Gold)",
            Self::SoupExpiredAcid => "Film Soup / Expired 1984 Acid Fog",
            Self::CheeseCurdCarotene => "Liquid Cheddar β-Carotene Dyes",
        }
    }

    /// Returns the calibrated 7-wavelength [`DyeSet`] for this chemistry.
    pub const fn dye_set(self) -> DyeSet {
        match self {
            Self::C41Portra => DyeSet::c41_kodak_portra(),
            Self::C41Vivid => DyeSet::c41_kodak_vivid(),
            Self::C41Fuji => DyeSet::c41_fuji(),
            Self::Ecn2Vision3 => DyeSet::ecn2_vision3(),
            Self::E6Velvia => DyeSet::e6_velvia(),
            Self::E6Neutral => DyeSet::e6_neutral(),
            Self::SilverMonochrome => DyeSet::silver_monochrome(),
            Self::BleachBypassSilver => DyeSet::bleach_bypass_silver(),
            Self::CrossProcessE6InC41 => DyeSet::cross_process_e6_c41(),
            Self::CyanotypePrussianBlue => DyeSet::cyanotype_prussian_blue(),
            Self::SepiaSulfide => DyeSet::sepia_sulfide(),
            Self::UranotypeRustRed => DyeSet::uranotype_rust_red(),
            Self::ChrysotypeGoldViolet => DyeSet::chrysotype_gold_violet(),
            Self::SoupExpiredAcid => DyeSet::soup_expired_acid(),
            Self::CheeseCurdCarotene => DyeSet::cheese_curd_carotene(),
        }
    }
}

impl DyeSet {
    /// Computes total developed film optical density `D(λ)` from dye densities `[D_c, D_m, D_y]`.
    ///
    /// For color negatives with an integral orange coupler mask, coupler consumption is capped
    /// so `∂D(λ)/∂D_k >= 0` holds at every wavelength, guaranteeing monotonic Beer-Lambert attenuation.
    #[inline]
    pub fn spectral_density(&self, dye_cmy: [f64; 3]) -> [f64; NUM_WAVELENGTHS] {
        let dc = dye_cmy[0].max(0.0);
        let dm = dye_cmy[1].max(0.0);
        let dy = dye_cmy[2].max(0.0);

        if self.is_monochrome {
            let d_silver = (dc + dm + dy) / 3.0;
            let mut out = [0.0_f64; NUM_WAVELENGTHS];
            for (dst, &base) in out.iter_mut().zip(self.base_density.iter()) {
                *dst = base + d_silver;
            }
            return out;
        }

        // Colored coupler mask is consumed gently as cyan + magenta dyes develop (max ~35% reduction
        // to preserve strict monotonicity across all wavelengths including blue 440-470 nm).
        let ref_d = self.mask_reference_density.max(1.0);
        let cm_frac = (0.5 * (dc + dm) / ref_d).clamp(0.0, 1.0);
        let mask_remaining = 1.0 - 0.30 * cm_frac;

        let mut out = [0.0_f64; NUM_WAVELENGTHS];
        for (i, dst) in out.iter_mut().enumerate() {
            let dye_d = dc * self.cyan[i] + dm * self.magenta[i] + dy * self.yellow[i];
            *dst = self.base_density[i] + dye_d + self.orange_mask[i] * mask_remaining;
        }
        out
    }

    /// Evaluates Beer-Lambert spectral transmittance `T(λ) = 10^(-D(λ))` across all 7 wavelengths.
    #[inline]
    pub fn beer_lambert_transmission(&self, dye_cmy: [f64; 3]) -> [f64; NUM_WAVELENGTHS] {
        let d = self.spectral_density(dye_cmy);
        let mut t = [0.0_f64; NUM_WAVELENGTHS];
        for i in 0..NUM_WAVELENGTHS {
            t[i] = 10.0_f64.powf(-d[i]);
        }
        t
    }
}

/// Narrowband RGB LED spectral weighting for the **Noritsu HS-1800** film scanner on [`WAVELENGTHS_NM`].
///
/// Normalized so each LED channel sums to `1.0` across the 7-wavelength grid.
pub const NORITSU_HS1800_LED: [[f64; NUM_WAVELENGTHS]; 3] = [
    // Red LED (~635 nm)
    [0.00, 0.00, 0.00, 0.00, 0.05, 0.58, 0.37],
    // Green LED (~540 nm)
    [0.00, 0.01, 0.16, 0.74, 0.09, 0.00, 0.00],
    // Blue LED (~455 nm)
    [0.54, 0.44, 0.02, 0.00, 0.00, 0.00, 0.00],
];

/// Narrowband RGB optical/LED channel spectra for the **Fujifilm Frontier SP-3000** scanner on [`WAVELENGTHS_NM`].
///
/// Slightly shifted toward deeper red (~642 nm) and cleaner cyan-green (~535 nm) compared to Noritsu,
/// contributing to Frontier's crisp green/red separation.
pub const FRONTIER_SP3000_LED: [[f64; NUM_WAVELENGTHS]; 3] = [
    // Red channel (~642 nm)
    [0.00, 0.00, 0.00, 0.00, 0.02, 0.46, 0.52],
    // Green channel (~535 nm)
    [0.00, 0.02, 0.24, 0.69, 0.05, 0.00, 0.00],
    // Blue channel (~460 nm)
    [0.44, 0.52, 0.04, 0.00, 0.00, 0.00, 0.00],
];

/// Measures per-channel optical transmittance `T_c` of a film spectrum through a 3-channel scanner LED bank.
#[inline]
pub fn scan_channel_transmittance(
    transmittance: &[f64; NUM_WAVELENGTHS],
    led_spectra: &[[f64; NUM_WAVELENGTHS]; 3],
) -> [f64; 3] {
    let mut out = [0.0_f64; 3];
    for c in 0..3 {
        let mut acc = 0.0;
        for i in 0..NUM_WAVELENGTHS {
            acc += transmittance[i] * led_spectra[c][i];
        }
        out[c] = acc.max(1e-8);
    }
    out
}

/// Physical model of **Kodak Endura RA-4** chromogenic optical color print paper.
#[derive(Debug, Clone, Copy)]
pub struct Ra4PrintPaper {
    /// Enlarger tungsten-halogen lamp SPD (~3100 K).
    pub enlarger_spd: [f64; NUM_WAVELENGTHS],
    /// RA-4 paper RGB spectral sensitivities (steeply separated to minimize crosstalk through orange mask).
    pub paper_sensitivity: SpectralSensitivity,
    /// RA-4 paper reflective CMY dye absorption spectra.
    pub paper_dyes: DyeSet,
    /// Paper sensitometric minimum reflection density (glossy white paper base).
    pub d_min: f64,
    /// Paper maximum reflection density (`D_max ~ 2.25` for Kodak Endura glossy).
    pub d_max: f64,
    /// Paper midtone contrast gamma (`~2.25` to invert ~0.65 negative gamma into ~1.45 print gamma).
    pub gamma: f64,
}

impl Ra4PrintPaper {
    /// Returns the calibrated Kodak Endura Premier RA-4 paper model.
    pub fn kodak_endura() -> Self {
        Self {
            enlarger_spd: blackbody_spd(3100.0),
            paper_sensitivity: SpectralSensitivity {
                // RA-4 red sensitivity peaks deep red (~660–680 nm) cleanly past green/magenta absorption
                r: [0.00, 0.00, 0.00, 0.01, 0.08, 0.42, 1.00],
                // RA-4 green sensitivity tightly centered near 545 nm
                g: [0.01, 0.04, 0.22, 1.00, 0.14, 0.00, 0.00],
                // RA-4 blue sensitivity peaks near 455–470 nm
                b: [0.76, 1.00, 0.08, 0.00, 0.00, 0.00, 0.00],
            },
            paper_dyes: DyeSet {
                cyan: [0.08, 0.07, 0.10, 0.16, 0.46, 0.95, 1.00],
                magenta: [0.18, 0.15, 0.48, 1.00, 0.38, 0.06, 0.03],
                yellow: [1.00, 0.86, 0.20, 0.04, 0.01, 0.01, 0.01],
                orange_mask: [0.0; NUM_WAVELENGTHS],
                base_density: [0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03],
                mask_reference_density: 3.0,
                is_monochrome: false,
            },
            d_min: 0.05,
            d_max: 2.25,
            gamma: 2.25,
        }
    }

    /// Evaluates the Kodak Endura RA-4 paper characteristic curve `log10(H_paper) -> dye density`.
    ///
    /// Centered so `log10(H_paper) = 0.0` yields mid-gray print density `~0.75` (`10^-0.75 ≈ 0.18`).
    #[inline]
    pub fn evaluate_paper_density(&self, log10_h: f64) -> f64 {
        let span = self.d_max - self.d_min;
        let mid_frac = (0.745 - self.d_min) / span; // ~0.316 -> reflectance ~0.18
        let f = if log10_h >= 0.0 {
            let h = 1.0 - mid_frac;
            let v = (self.gamma / span / h) * log10_h;
            let p = 2.6; // smooth rich D_max shadow shoulder
            let s = if v > 1.0 { 1.0 / (1.0 + v.powf(-p)).powf(1.0 / p) } else { v / (1.0 + v.powf(p)).powf(1.0 / p) };
            mid_frac + h * s
        } else {
            let foot = mid_frac;
            let w = -log10_h;
            let v = (self.gamma / span / foot) * w;
            let p = 2.1; // creamy glossy highlight toe
            let s = if v > 1.0 { 1.0 / (1.0 + v.powf(-p)).powf(1.0 / p) } else { v / (1.0 + v.powf(p)).powf(1.0 / p) };
            mid_frac - foot * s
        };
        self.d_min + span * f.clamp(0.0, 1.0)
    }

    /// Exposes the RA-4 paper through negative spectral transmittance `neg_t` and dichroic head
    /// filter pack gains `filter_gains` (`[f_R, f_G, f_B]`), then views the developed print under D65.
    pub fn print_negative_to_linear_srgb(&self, neg_t: &[f64; NUM_WAVELENGTHS], filter_gains: [f64; 3]) -> [f32; 3] {
        let layers = [&self.paper_sensitivity.r, &self.paper_sensitivity.g, &self.paper_sensitivity.b];
        let mut paper_dye = [0.0_f64; 3];
        for (c, sens) in layers.iter().enumerate() {
            let mut h_p = 0.0;
            for i in 0..NUM_WAVELENGTHS {
                h_p += self.enlarger_spd[i] * neg_t[i] * sens[i] * WAVELENGTH_WEIGHTS_NM[i];
            }
            let log10_h = (h_p * filter_gains[c]).max(1e-12).log10();
            paper_dye[c] = self.evaluate_paper_density(log10_h);
        }

        // Viewed print reflectance spectrum under D65 viewing illuminant.
        let refl = self.paper_dyes.beer_lambert_transmission(paper_dye);
        let mut viewed_spd = [0.0_f64; NUM_WAVELENGTHS];
        for i in 0..NUM_WAVELENGTHS {
            viewed_spd[i] = CIE_D65_SPD[i] * refl[i];
        }
        let xyz = spectrum_to_xyz(&viewed_spd);
        let rgb = xyz_to_linear_rgb(xyz, WorkingColorSpace::LinearSrgb);
        [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_to_spectrum_is_positive_linear_and_preserves_d65_white() {
        for space in [WorkingColorSpace::LinearSrgb, WorkingColorSpace::LinearDisplayP3] {
            let white = rgb_to_spectrum([1.0, 1.0, 1.0], space);
            for i in 0..NUM_WAVELENGTHS {
                assert!((white[i] - CIE_D65_SPD[i]).abs() < 1e-12, "{space:?} band {i}: {}", white[i]);
            }

            let xyz = spectrum_to_xyz(&white);
            let rt = xyz_to_linear_rgb(xyz, space);
            for (c, &v) in rt.iter().enumerate() {
                assert!((v - 1.0).abs() < 1e-5, "{space:?} channel {c} white round-trip = {v}");
            }

            // Positivity & linearity on primaries
            for prim in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.25, 0.75]] {
                let s1 = rgb_to_spectrum(prim, space);
                let s2 = rgb_to_spectrum([prim[0] * 2.0, prim[1] * 2.0, prim[2] * 2.0], space);
                for i in 0..NUM_WAVELENGTHS {
                    assert!(s1[i] >= 0.0 && s1[i].is_finite());
                    assert!((s2[i] - 2.0 * s1[i]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn dye_beer_lambert_is_monotonic_and_positive() {
        for dyes in
            [DyeSet::c41_kodak_portra(), DyeSet::ecn2_vision3(), DyeSet::e6_velvia(), DyeSet::silver_monochrome()]
        {
            let t0 = dyes.beer_lambert_transmission([0.0, 0.0, 0.0]);
            let t1 = dyes.beer_lambert_transmission([0.8, 0.8, 0.8]);
            let t2 = dyes.beer_lambert_transmission([2.0, 2.0, 2.0]);
            for i in 0..NUM_WAVELENGTHS {
                assert!(t0[i] > 0.0 && t0[i] <= 1.0);
                assert!(t0[i] >= t1[i] && t1[i] >= t2[i], "non-monotonic dye at band {i}");
            }
        }
    }
}
