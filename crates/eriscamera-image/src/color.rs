//! Filmic HDR tone mapping (AgX, ACES, Reinhard) and SDR highlight expansion curves.

use serde::{Deserialize, Serialize};

/// Highlight roll-off and tone-mapping operator applied when converting scene-referred linear
/// HDR buffers into display-referred `[0, 1]` linear light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ToneMapCurve {
    /// Color-faithful highlight-only shoulder: leaves `[0.0..0.95]` 100% exact and smoothly rolls
    /// off only HDR specular excess (`> 0.95`) into `[0.95..1.0]` with zero hue or midtone shift.
    #[default]
    Natural,
    /// No highlight roll-off — straight clamp to `[0, 1]`.
    None,
    /// Troy Sobotka's AgX — stylized filmic highlight compression for HDR/RAW captures.
    AgX,
    /// Stephen Hill's ACES RRT+ODT filmic curve.
    FilmicAces,
    /// Luminance-preserving Reinhard roll-off (`L / (1 + L)`).
    Reinhard,
}

/// Applies the selected tone-mapping operator to a single linear RGB pixel.
///
/// Input is scene-referred linear RGB (`>= 0.0`, unbounded HDR headroom).
/// Output is display-referred linear RGB in `[0.0, 1.0]` ready for OETF encoding (e.g. sRGB).
///
/// `rolloff_strength` blends smoothly between straight `[0, 1]` clamping (`0.0`) and the full
/// filmic curve (`1.0`). Values slightly above `1.0` softly compress intense highlights further.
#[inline]
pub fn tonemap_pixel(rgb: [f32; 3], curve: ToneMapCurve, rolloff_strength: f32) -> [f32; 3] {
    let clamped_in = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    let straight = [clamped_in[0].min(1.0), clamped_in[1].min(1.0), clamped_in[2].min(1.0)];

    if matches!(curve, ToneMapCurve::None) || !rolloff_strength.is_finite() || rolloff_strength <= 0.0 {
        return straight;
    }

    // For rolloff_strength > 1.0, apply a gentle shoulder compression boost while keeping
    // midtones stable around 0.18.
    let extra = (rolloff_strength - 1.0).max(0.0);
    let shaped_in = if extra > 0.0 {
        let shoulder_compress = 1.0 / (1.0 + 0.35 * extra);
        let pivot = 0.18_f32;
        [
            if clamped_in[0] > pivot { pivot + (clamped_in[0] - pivot) * shoulder_compress } else { clamped_in[0] },
            if clamped_in[1] > pivot { pivot + (clamped_in[1] - pivot) * shoulder_compress } else { clamped_in[1] },
            if clamped_in[2] > pivot { pivot + (clamped_in[2] - pivot) * shoulder_compress } else { clamped_in[2] },
        ]
    } else {
        clamped_in
    };

    let mapped = match curve {
        ToneMapCurve::Natural => tonemap_natural(shaped_in),
        ToneMapCurve::None => straight,
        ToneMapCurve::AgX => tonemap_agx(shaped_in),
        ToneMapCurve::FilmicAces => tonemap_filmic_aces(shaped_in),
        ToneMapCurve::Reinhard => tonemap_reinhard(shaped_in),
    };

    let t = rolloff_strength.clamp(0.0, 1.0);
    if (t - 1.0).abs() < 1e-6 {
        mapped
    } else {
        [
            (straight[0] * (1.0 - t) + mapped[0] * t).clamp(0.0, 1.0),
            (straight[1] * (1.0 - t) + mapped[1] * t).clamp(0.0, 1.0),
            (straight[2] * (1.0 - t) + mapped[2] * t).clamp(0.0, 1.0),
        ]
    }
}

/// Color-faithful C¹ highlight-only shoulder (`knee = 0.95`).
///
/// Leaves all values `<= 0.95` linear (shadows, midtones, skin tones, saturated primaries up to
/// ~98% sRGB) bit-exact untouched, while smoothly compressing HDR speculars `> 0.95` into
/// `[0.95, 1.0)` with gentle creamy desaturation only on intense HDR peaks (`> 1.5`).
#[inline]
fn tonemap_natural(rgb: [f32; 3]) -> [f32; 3] {
    const KNEE: f32 = 0.95;
    const SPAN: f32 = 1.0 - KNEE;
    let peak = rgb[0].max(rgb[1]).max(rgb[2]);
    if peak <= KNEE {
        return rgb;
    }
    let excess = peak - KNEE;
    let compressed_peak = KNEE + SPAN * (excess / (excess + SPAN));
    let scale = compressed_peak / peak;
    let scaled = [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale];
    // Gently pull extreme HDR specular cores (> 1.5 linear) toward neutral white for creamy bokeh.
    let desat = ((peak - 1.5).max(0.0) / (peak + 1.5)).clamp(0.0, 0.35);
    if desat > 0.0 {
        [
            (scaled[0] * (1.0 - desat) + compressed_peak * desat).clamp(0.0, 1.0),
            (scaled[1] * (1.0 - desat) + compressed_peak * desat).clamp(0.0, 1.0),
            (scaled[2] * (1.0 - desat) + compressed_peak * desat).clamp(0.0, 1.0),
        ]
    } else {
        [scaled[0].clamp(0.0, 1.0), scaled[1].clamp(0.0, 1.0), scaled[2].clamp(0.0, 1.0)]
    }
}

/// AgX tone mapper (inset -> log2 -> 6th-order default contrast sigmoid -> outset -> linearize).
#[inline]
fn tonemap_agx(rgb: [f32; 3]) -> [f32; 3] {
    if rgb[0] <= 0.0 && rgb[1] <= 0.0 && rgb[2] <= 0.0 {
        return [0.0; 3];
    }

    // Inset matrix (rotates/attenuates saturated primaries so intense highlights roll toward white
    // without hue skew).
    const INSET: [[f32; 3]; 3] = [
        [0.842_479_06, 0.078_433_6, 0.079_223_75],
        [0.042_328_24, 0.878_468_64, 0.079_166_13],
        [0.042_375_65, 0.078_433_6, 0.879_143],
    ];
    // Outset matrix (inverse of inset).
    const OUTSET: [[f32; 3]; 3] = [
        [1.196_879, -0.098_020_88, -0.099_029_74],
        [-0.052_896_85, 1.151_903_2, -0.098_961_18],
        [-0.052_971_64, -0.098_043_45, 1.151_073_7],
    ];
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    const INV_RANGE: f32 = 1.0 / (MAX_EV - MIN_EV);

    let inset = mul_mat3(&INSET, rgb);

    let mut curved = [0.0_f32; 3];
    for c in 0..3 {
        let v = inset[c].max(1e-10);
        let x = ((v.log2() - MIN_EV) * INV_RANGE).clamp(0.0, 1.0);
        let x2 = x * x;
        let x4 = x2 * x2;
        curved[c] = (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232)
            .clamp(0.0, 1.0);
    }

    let outset = mul_mat3(&OUTSET, curved);

    // AgX's sigmoid operates in ~2.2 display-encoded space; convert back to display-referred
    // linear light so downstream sRGB/P3 OETF encoding is never double-applied.
    [outset[0].clamp(0.0, 1.0).powf(2.2), outset[1].clamp(0.0, 1.0).powf(2.2), outset[2].clamp(0.0, 1.0).powf(2.2)]
}

/// Stephen Hill's ACES RRT+ODT fitted filmic curve in linear RGB.
#[inline]
fn tonemap_filmic_aces(rgb: [f32; 3]) -> [f32; 3] {
    if rgb[0] <= 0.0 && rgb[1] <= 0.0 && rgb[2] <= 0.0 {
        return [0.0; 3];
    }

    const INPUT: [[f32; 3]; 3] =
        [[0.597_19, 0.354_58, 0.048_23], [0.076_00, 0.908_34, 0.015_66], [0.028_40, 0.133_83, 0.837_77]];
    const OUTPUT: [[f32; 3]; 3] =
        [[1.604_75, -0.531_08, -0.073_67], [-0.102_08, 1.108_13, -0.006_05], [-0.003_27, -0.072_76, 1.076_02]];

    let v = mul_mat3(&INPUT, rgb);
    let mut fitted = [0.0_f32; 3];
    for c in 0..3 {
        let x = v[c].max(0.0);
        let a = x * (x + 0.024_578_6) - 0.000_090_537;
        let b = x * (0.983_729 * x + 0.432_951) + 0.238_081;
        fitted[c] = (a / b).max(0.0);
    }

    let out = mul_mat3(&OUTPUT, fitted);
    [out[0].clamp(0.0, 1.0), out[1].clamp(0.0, 1.0), out[2].clamp(0.0, 1.0)]
}

/// Hue-preserving luminance Reinhard tone mapper (`L / (1 + L)`).
#[inline]
fn tonemap_reinhard(rgb: [f32; 3]) -> [f32; 3] {
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    if luma <= 1e-8 {
        return [0.0; 3];
    }
    let scale = 1.0 / (1.0 + luma);
    [(rgb[0] * scale).clamp(0.0, 1.0), (rgb[1] * scale).clamp(0.0, 1.0), (rgb[2] * scale).clamp(0.0, 1.0)]
}

#[inline]
fn mul_mat3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Linear threshold where smooth SDR highlight expansion begins.
pub const SDR_HIGHLIGHT_THRESHOLD: f32 = 0.88;
/// Peak linear energy reached for `v = 1.0` when `strength = 1.0`.
pub const SDR_HIGHLIGHT_PEAK: f32 = 3.5;

/// Smooth, C¹-continuous, strictly monotonic, reversible highlight expansion for scalar linear
/// light values from 8-bit/16-bit SDR captures.
///
/// - Leaves `v <= 0.88` completely untouched (`f(v) = v`).
/// - Smoothly lifts `v in [0.88, 1.0]` up to `1.0 + 2.5 * strength` (`3.5` at `strength = 1.0`)
///   with matching value and first derivative at `0.88`.
/// - Continues monotonically above `1.0` without clipping or blowing up if called on HDR values.
#[inline]
pub fn expand_sdr_highlights_channel(v: f32, strength: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let v = v.max(0.0);
    if !strength.is_finite() || strength <= 0.0 || v <= SDR_HIGHLIGHT_THRESHOLD {
        return v;
    }
    let bonus_max = (SDR_HIGHLIGHT_PEAK - 1.0) * strength;
    if v <= 1.0 {
        let u = (v - SDR_HIGHLIGHT_THRESHOLD) / (1.0 - SDR_HIGHLIGHT_THRESHOLD);
        v + bonus_max * u * u
    } else {
        v + bonus_max
    }
}

/// Hue-preserving SDR highlight expansion for a linear RGB pixel.
///
/// Scales the RGB triplet uniformly by `expand_sdr_highlights_channel(peak, strength) / peak`
/// so specular reflections and colored lights bloom cleanly into optical bokeh balls while
/// preserving exact chromaticity.
#[inline]
pub fn expand_sdr_highlights_pixel(rgb: [f32; 3], strength: f32) -> [f32; 3] {
    if !strength.is_finite() || strength <= 0.0 {
        return rgb;
    }
    let peak = rgb[0].max(rgb[1]).max(rgb[2]);
    if !peak.is_finite() || peak <= SDR_HIGHLIGHT_THRESHOLD {
        return rgb;
    }
    let expanded_peak = expand_sdr_highlights_channel(peak, strength);
    let scale = expanded_peak / peak;
    [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
}
