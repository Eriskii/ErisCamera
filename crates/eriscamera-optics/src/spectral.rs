//! 7-wavelength visible spectrum and CIE 1931 2-degree D65 RGB spectral weighting.

use serde::{Deserialize, Serialize};

/// Seven uniformly spaced visible wavelengths (nm) spanning blue-violet to deep red.
pub const WAVELENGTHS_NM: [f64; 7] = [440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0];

/// Target linear RGB working space for polychromatic PSF spectral weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SpectralTarget {
    /// Linear Display P3 (D65 white point).
    #[default]
    LinearDisplayP3,
    /// Linear sRGB / Rec. 709 (D65 white point).
    LinearSrgb,
}

/// CIE 1931 2-degree standard observer color matching functions `(x_bar, y_bar, z_bar)`
/// sampled at `WAVELENGTHS_NM`.
const CIE_1931_2DEG_CMF: [[f64; 3]; 7] = [
    [0.34828, 0.02300, 1.74706], // 440 nm
    [0.09564, 0.13902, 0.81295], // 480 nm
    [0.06327, 0.71000, 0.07825], // 520 nm
    [0.59452, 0.99500, 0.00390], // 560 nm
    [1.06220, 0.63100, 0.00080], // 600 nm
    [0.44790, 0.17500, 0.00002], // 640 nm
    [0.04677, 0.01700, 0.00000], // 680 nm
];

/// CIE D65 standard daylight relative spectral power distribution at `WAVELENGTHS_NM`.
const CIE_D65_SPD: [f64; 7] = [104.86, 115.92, 104.79, 100.00, 90.01, 83.70, 78.28];

/// Exact CIE XYZ (D65) -> Linear Display P3 transformation matrix.
const XYZ_TO_DISPLAY_P3: [[f64; 3]; 3] = [
    [2.493496911941425, -0.9313836179191239, -0.40271078445071684],
    [-0.8294889695615747, 1.7626640603183463, 0.023624685841943577],
    [0.03584583024378447, -0.07617238926804182, 0.9568845240076872],
];

/// Exact CIE XYZ (D65) -> Linear sRGB transformation matrix (IEC 61966-2-1).
const XYZ_TO_SRGB: [[f64; 3]; 3] =
    [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]];

/// Returns non-negative D65-white-balanced linear RGB weights for each of the 7 wavelengths
/// in `WAVELENGTHS_NM`, normalized so the sum across all 7 wavelengths equals `[1.0, 1.0, 1.0]`.
///
/// Negative out-of-gamut lobes from monochromatic spectral locus points are clamped to zero
/// prior to per-channel white-point normalization so every PSF kernel entry stays physically
/// non-negative (preventing negative-ringing convolution artifacts) while faithfully preserving
/// violet (440 nm), cyan (480 nm), green (520 nm), yellow-green (560 nm), orange (600 nm), and
/// red (640–680 nm) chromatic separation.
pub fn spectral_weights(target: SpectralTarget) -> [[f32; 3]; 7] {
    let mat = match target {
        SpectralTarget::LinearDisplayP3 => &XYZ_TO_DISPLAY_P3,
        SpectralTarget::LinearSrgb => &XYZ_TO_SRGB,
    };

    let mut raw = [[0.0_f64; 3]; 7];
    let mut sum = [0.0_f64; 3];

    for i in 0..7 {
        let s = CIE_D65_SPD[i];
        let xyz = [CIE_1931_2DEG_CMF[i][0] * s, CIE_1931_2DEG_CMF[i][1] * s, CIE_1931_2DEG_CMF[i][2] * s];

        for c in 0..3 {
            let v = (mat[c][0] * xyz[0] + mat[c][1] * xyz[1] + mat[c][2] * xyz[2]).max(0.0);
            raw[i][c] = v;
            sum[c] += v;
        }
    }

    let mut out = [[0.0_f32; 3]; 7];
    for i in 0..7 {
        for c in 0..3 {
            out[i][c] = (raw[i][c] / sum[c]) as f32;
        }
    }
    out
}

/// Returns the CIE luminance `Y` of a linear RGB color in the specified target color space.
pub fn luminance(rgb: [f32; 3], target: SpectralTarget) -> f32 {
    let coeffs = match target {
        SpectralTarget::LinearDisplayP3 => [0.228_974_56_f32, 0.691_738_5_f32, 0.079_286_91_f32],
        SpectralTarget::LinearSrgb => [0.212_672_9_f32, 0.715_152_2_f32, 0.072_175_0_f32],
    };
    rgb[0] * coeffs[0] + rgb[1] * coeffs[1] + rgb[2] * coeffs[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_weights_are_non_negative_and_sum_to_white() {
        for target in [SpectralTarget::LinearDisplayP3, SpectralTarget::LinearSrgb] {
            let w = spectral_weights(target);
            let mut sum = [0.0_f32; 3];
            for rgb in w {
                for c in 0..3 {
                    assert!(rgb[c].is_finite() && rgb[c] >= 0.0);
                    sum[c] += rgb[c];
                }
            }
            for (c, &s) in sum.iter().enumerate() {
                assert!((s - 1.0).abs() < 1e-5, "{target:?} channel {c} sum = {s}");
            }
            // Violet (440 nm) carries both blue and a touch of red; 520 nm is green-dominant;
            // 600-640 nm are red-dominant.
            assert!(w[0][2] > 0.5 && w[0][0] > 0.01);
            assert!(w[2][1] > 0.3 && w[2][0] == 0.0);
            assert!(w[4][0] > 0.4);
            assert!(w[5][0] > 0.15);
            // Luminance of white is 1.0.
            assert!((luminance([1.0, 1.0, 1.0], target) - 1.0).abs() < 1e-5);
        }
    }
}
