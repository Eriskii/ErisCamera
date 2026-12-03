//! Photographic film sensitometry (Hurter-Driffield curves), push/pull processing, DIR interlayer
//! chemical coupling, Schwarzschild reciprocity failure, calibrated print/scanner emulation, and
//! parallel log-shaper 3D LUT baking.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::catalog::FilmStock;
use crate::grain::FilmFormat;
use crate::spectral::{
    CIE_D65_SPD, FRONTIER_SP3000_LED, NORITSU_HS1800_LED, NUM_WAVELENGTHS, Ra4PrintPaper, WorkingColorSpace,
    scan_channel_transmittance, spectrum_to_xyz, srgb_to_spectrum, xyz_to_linear_rgb,
};

/// Standard 18% neutral mid-gray linear reflectance pivot.
pub const LUT_MID_GRAY: f32 = 0.18;

/// Minimum log2 exposure stop relative to [`LUT_MID_GRAY`] encoded in the film 3D LUT (`-10.0 EV`).
pub const LUT_LOG2_MIN: f32 = -10.0;

/// Maximum log2 exposure stop relative to [`LUT_MID_GRAY`] encoded in the film 3D LUT (`+6.0 EV`).
pub const LUT_LOG2_MAX: f32 = 6.0;

/// Chemical photographic development process family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilmProcess {
    /// Standard color negative process (Kodak Portra, Gold, Ektar; Fujifilm Pro 400H, Superia).
    ColorNegativeC41,
    /// Motion-picture color negative process with remjet backing (Kodak Vision3, CineStill).
    CinemaEcn2,
    /// Positive color reversal transparency slide process (Velvia, Provia, Ektachrome).
    SlideReversalE6,
    /// Traditional panchromatic silver-halide black-and-white negative process (Tri-X, HP5+, T-Max, Delta).
    BlackAndWhite,
}

impl FilmProcess {
    /// All four photographic chemical processes in display order.
    pub const ALL: [Self; 4] = [Self::ColorNegativeC41, Self::CinemaEcn2, Self::SlideReversalE6, Self::BlackAndWhite];

    /// True for negative film processes (`C-41`, `ECN-2`, `B&W`), false for direct-positive `E-6` slides.
    #[inline]
    pub const fn is_negative(self) -> bool {
        !matches!(self, Self::SlideReversalE6)
    }

    /// True for monochrome black-and-white emulsions.
    #[inline]
    pub const fn is_monochrome(self) -> bool {
        matches!(self, Self::BlackAndWhite)
    }

    /// Full descriptive process label for the Film Lab UI.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ColorNegativeC41 => "C-41 Color Negative",
            Self::CinemaEcn2 => "ECN-2 Motion Picture",
            Self::SlideReversalE6 => "E-6 Reversal Slide (Positive)",
            Self::BlackAndWhite => "B&W / Alternative Monochrome",
        }
    }

    /// Short chemical process badge label (`C-41`, `ECN-2`, `E-6`, `B&W`).
    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ColorNegativeC41 => "C-41",
            Self::CinemaEcn2 => "ECN-2",
            Self::SlideReversalE6 => "E-6",
            Self::BlackAndWhite => "B&W",
        }
    }
}

/// Optical printing or film scanning output stage applied after Beer-Lambert film transmission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FilmOutputMode {
    /// Optical wet-darkroom print onto **Kodak Endura RA-4** chromogenic paper (or silver-gelatin paper for B&W).
    Ra4Print,
    /// **Noritsu HS-1800** narrowband RGB LED lab scanner (open shadows, neutral-warm natural latitude).
    #[default]
    NoritsuScan,
    /// **Fujifilm Frontier SP-3000** lab scanner (punchier midtones, crisp cyan-green separation).
    FrontierScan,
    /// Uninverted raw backlit film negative (showing C-41/ECN-2 orange coupler mask) or raw E-6 transparency.
    RawNegative,
}

impl FilmOutputMode {
    /// Human-readable label for UI controls and metadata.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ra4Print => "RA-4 Optical Print (Endura)",
            Self::NoritsuScan => "Noritsu HS-1800 Scan",
            Self::FrontierScan => "Frontier SP-3000 Scan",
            Self::RawNegative => "Raw Negative / Light Table",
        }
    }

    /// Compact label for status strips.
    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Ra4Print => "RA-4",
            Self::NoritsuScan => "Noritsu",
            Self::FrontierScan => "Frontier",
            Self::RawNegative => "Raw Neg",
        }
    }
}

/// Per-layer Hurter-Driffield (H&D) sensitometric characteristic curve mapping `log10(H) -> Density D`.
///
/// Smooth (`C^2`), strictly monotonic across all finite exposures, with exact midtone slope `gamma`
/// at `log10(H) = -0.30103 * speed_offset_ev` and independent toe/shoulder roll-off softness.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HdCurve {
    /// Base + chemical fog minimum optical density (`D_min`).
    pub d_min: f32,
    /// Saturated maximum optical density (`D_max`).
    pub d_max: f32,
    /// Straight-line midtone sensitometric slope `γ = dD / d(log10 H)`.
    pub gamma: f32,
    /// Shadow toe roll-off softness (`> 0`; larger = gentler, longer shadow latitude).
    pub toe_softness: f32,
    /// Highlight shoulder roll-off softness (`> 0`; larger = creamier overexposure latitude).
    pub shoulder_softness: f32,
    /// Layer speed offset in photographic EV stops (`+1.0` = 1 stop faster / shifts curve left).
    pub speed_offset_ev: f32,
}

impl HdCurve {
    /// Returns a push/pull-processed copy of this H&D curve (`push_pull_stops` clamped to `-2.0..=+3.0`).
    ///
    /// Pushing increases midtone gamma contrast, base+fog (`d_min`), maximum density (`d_max`), and
    /// effective shadow speed (`+0.75 EV` per pushed stop) while slightly tightening toe/shoulder latitude.
    #[inline]
    pub fn with_push_pull(&self, push_pull_stops: f32) -> Self {
        let p = push_pull_stops.clamp(-2.0, 3.0);
        let fog_lift = if p > 0.0 { 0.026 * p.powf(1.30) } else { 0.008 * p };
        let new_d_min = (self.d_min + fog_lift).max(0.02);
        let new_d_max = (self.d_max + 0.09 * p).max(new_d_min + 0.45);
        Self {
            d_min: new_d_min,
            d_max: new_d_max,
            gamma: (self.gamma * (1.0 + 0.14 * p)).clamp(0.22, 4.5),
            toe_softness: (self.toe_softness * (1.0 - 0.08 * p)).clamp(0.22, 2.5),
            shoulder_softness: (self.shoulder_softness * (1.0 - 0.06 * p)).clamp(0.22, 2.5),
            speed_offset_ev: self.speed_offset_ev + 0.75 * p,
        }
    }

    /// Evaluates the smooth, strictly monotonically increasing sensitometric density `D(log10_h)`.
    ///
    /// `log10_h = 0.0` corresponds to a metered 18% neutral gray card exposure.
    #[inline]
    pub fn evaluate(&self, log10_h: f64) -> f64 {
        let x0 = -std::f64::consts::LOG10_2 * (self.speed_offset_ev as f64);
        let u = log10_h - x0;

        let d_min = self.d_min as f64;
        let span = ((self.d_max - self.d_min) as f64).max(1e-4);
        let gamma = (self.gamma as f64).max(1e-4);
        let mid_frac = 0.43_f64;

        let f = if u >= 0.0 {
            let h = 1.0 - mid_frac;
            let p_s = 1.15 + 1.85 / (self.shoulder_softness.clamp(0.20, 2.5) as f64);
            let v = (gamma / (span * h)) * u;
            let s = algebraic_sigmoid_pos(v, p_s);
            mid_frac + h * s
        } else {
            let foot = mid_frac;
            let p_t = 1.15 + 1.85 / (self.toe_softness.clamp(0.20, 2.5) as f64);
            let v = (gamma / (span * foot)) * (-u);
            let s = algebraic_sigmoid_pos(v, p_t);
            mid_frac - foot * s
        };

        d_min + span * f.clamp(0.0, 1.0)
    }

    /// Evaluates the physical developed dye/silver optical density taking reversal slide inversion into account.
    ///
    /// For negative films (`C-41`, `ECN-2`, `B&W`), density increases with exposure (`D = evaluate(log10_h)`).
    /// For `E-6` reversal slides, developed dye density decreases with exposure (`d_min + d_max - evaluate(log10_h)`).
    #[inline]
    pub fn evaluate_for_process(&self, log10_h: f64, process: FilmProcess) -> f64 {
        let d = self.evaluate(log10_h);
        if process.is_negative() { d } else { (self.d_min as f64 + self.d_max as f64 - d).max(0.0) }
    }
}

/// Overflow-safe smooth algebraic compression `v / (1 + v^p)^(1/p)` for `v >= 0, p > 1`.
#[inline]
fn algebraic_sigmoid_pos(v: f64, p: f64) -> f64 {
    if v <= 0.0 {
        0.0
    } else if v > 1.0 {
        (1.0 + v.powf(-p)).powf(-1.0 / p)
    } else {
        v * (1.0 + v.powf(p)).powf(-1.0 / p)
    }
}

/// Smooth `C^∞` non-negative floor for DIR-coupled dye density increments (`>= 0`).
#[inline]
fn soft_nonneg(x: f64) -> f64 {
    0.5 * (x + (x * x + 1e-4).sqrt())
}

/// User-controlled film development, format, halation, grain, exposure, and reciprocity settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FilmProcessSettings {
    /// Push/pull chemical development offset in stops (`-2.0..=+3.0`, default `0.0`).
    pub push_pull_stops: f32,
    /// When `true`, strips anti-halation / remjet backing to bare air, unlocking dramatic TIR halation.
    pub strip_remjet: bool,
    /// Physical film gate format controlling optical grain and halation scale.
    pub format: FilmFormat,
    /// Print or lab scanner output stage.
    pub output_mode: FilmOutputMode,
    /// User halation intensity multiplier (`0.0..=2.0`, default `1.0`).
    pub halation_strength: f32,
    /// User grain intensity multiplier (`0.0..=2.0`, default `1.0`).
    pub grain_strength: f32,
    /// Scene exposure compensation applied before film H&D sensitometry in EV (`-4.0..=+4.0`, default `0.0`).
    pub exposure_comp_ev: f32,
    /// Optional shutter duration in seconds for Schwarzschild long-exposure reciprocity failure (`> 1.0 s`).
    pub shutter_time_s: Option<f32>,
}

impl Default for FilmProcessSettings {
    fn default() -> Self {
        Self {
            push_pull_stops: 0.0,
            strip_remjet: false,
            format: FilmFormat::FullFrame35mm,
            output_mode: FilmOutputMode::NoritsuScan,
            halation_strength: 1.0,
            grain_strength: 1.0,
            exposure_comp_ev: 0.0,
            shutter_time_s: None,
        }
    }
}

/// Computes per-channel Schwarzschild reciprocity exposure multipliers `[R, G, B]` for `shutter_time_s`.
///
/// For exposures `<= 1.0 s` (or `None`), reciprocity holds identically (`[1.0, 1.0, 1.0]`).
/// For long exposures `t > 1.0 s`, efficiency drops as `t^(p_c - 1)` where `p_c < 1.0`.
#[inline]
pub fn reciprocity_multipliers(reciprocity_p: [f32; 3], shutter_time_s: Option<f32>) -> [f64; 3] {
    let Some(t_raw) = shutter_time_s else {
        return [1.0, 1.0, 1.0];
    };
    let t = t_raw as f64;
    if !t.is_finite() || t <= 1.0 {
        return [1.0, 1.0, 1.0];
    }
    [
        t.powf((reciprocity_p[0].clamp(0.40, 1.0) as f64) - 1.0),
        t.powf((reciprocity_p[1].clamp(0.40, 1.0) as f64) - 1.0),
        t.powf((reciprocity_p[2].clamp(0.40, 1.0) as f64) - 1.0),
    ]
}

/// Precomputed white-point-calibrated film chemistry evaluator for fast batch evaluation & 3D LUT baking.
#[derive(Debug, Clone)]
pub struct CalibratedFilmEvaluator<'a> {
    stock: &'a FilmStock,
    settings: FilmProcessSettings,
    effective_hd: [HdCurve; 3],
    ref_illuminant: [f64; NUM_WAVELENGTHS],
    exp_gain: f64,
    reciprocity_gain: [f64; 3],
    ra4_paper: Ra4PrintPaper,
    /// Calibrated dichroic enlarger filter gains `[f_R, f_G, f_B]` (RA-4 negative print) or
    /// positive display/print scale gains (E-6 slide RA-4 print).
    ra4_filter_gains: [f64; 3],
    /// Calibrated 18%-gray scanned optical density reference `[D_R, D_G, D_B]` for Noritsu / Frontier.
    scan_ref_density: [f64; 3],
}

impl<'a> CalibratedFilmEvaluator<'a> {
    /// Builds a calibrated evaluator for `stock` and `settings`.
    ///
    /// Printer dichroic filtration and scanner density balance are calibrated on a metered 18% neutral
    /// gray card (`exposure_comp_ev = 0`, normal shutter speed without reciprocity failure) so that:
    /// - A neutral 18% gray card maps cleanly to neutral balanced `[0.18, 0.18, 0.18]`,
    /// - Exposure compensation (`exposure_comp_ev`) genuinely over/under-exposes the emulsion,
    /// - Long shutter times (`shutter_time_s > 1 s`) genuinely exhibit Schwarzschild reciprocity attenuation
    ///   and per-layer color shifts!
    pub fn new(stock: &'a FilmStock, settings: FilmProcessSettings) -> Self {
        let effective_hd = [
            stock.hd_curves[0].with_push_pull(settings.push_pull_stops),
            stock.hd_curves[1].with_push_pull(settings.push_pull_stops),
            stock.hd_curves[2].with_push_pull(settings.push_pull_stops),
        ];
        let ref_illuminant = stock.spectral_profile.reference_illuminant();
        let exp_gain = 2.0_f64.powf(settings.exposure_comp_ev.clamp(-6.0, 6.0) as f64);
        let reciprocity_gain = reciprocity_multipliers(stock.reciprocity_p, settings.shutter_time_s);
        let ra4_paper = Ra4PrintPaper::kodak_endura();

        let mut eval = Self {
            stock,
            settings,
            effective_hd,
            ref_illuminant,
            exp_gain,
            reciprocity_gain,
            ra4_paper,
            ra4_filter_gains: [1.0, 1.0, 1.0],
            scan_ref_density: [0.5, 0.5, 0.5],
        };

        // Compute film transmission for a metered 18% neutral gray card (no user exp comp or reciprocity loss)
        // and unexposed film leader (`[0, 0, 0]`) so negative films always subtract the integral orange
        // coupler mask while letting `auto_white_balance < 1.0` preserve genuine exposure/layer color casts!
        let gray_t = eval.develop_to_transmission([0.18, 0.18, 0.18], 1.0, [1.0, 1.0, 1.0]);
        let leader_t = eval.develop_to_transmission([0.0, 0.0, 0.0], 1.0, [1.0, 1.0, 1.0]);
        let awb = stock.auto_white_balance.clamp(0.0, 1.0) as f64;

        match settings.output_mode {
            FilmOutputMode::Ra4Print => {
                let per_ch = eval.calibrate_ra4_gains(&gray_t);
                if stock.process.is_monochrome() {
                    eval.ra4_filter_gains = per_ch;
                } else {
                    let g_avg = (per_ch[0] * per_ch[1] * per_ch[2]).max(1e-12).cbrt();
                    eval.ra4_filter_gains = [
                        g_avg * (per_ch[0] / g_avg).powf(awb),
                        g_avg * (per_ch[1] / g_avg).powf(awb),
                        g_avg * (per_ch[2] / g_avg).powf(awb),
                    ];
                }
            }
            FilmOutputMode::NoritsuScan | FilmOutputMode::FrontierScan => {
                let leds = if settings.output_mode == FilmOutputMode::FrontierScan {
                    &FRONTIER_SP3000_LED
                } else {
                    &NORITSU_HS1800_LED
                };
                let t_led = scan_channel_transmittance(&gray_t, leds);
                let per_ch = [-t_led[0].log10(), -t_led[1].log10(), -t_led[2].log10()];
                let ref_fixed = if stock.process.is_negative() {
                    let t_lead = scan_channel_transmittance(&leader_t, leds);
                    let lead_d = [-t_lead[0].log10(), -t_lead[1].log10(), -t_lead[2].log10()];
                    let sig = [per_ch[0] - lead_d[0], per_ch[1] - lead_d[1], per_ch[2] - lead_d[2]];
                    let sig_avg = (sig[0] + sig[1] + sig[2]) / 3.0;
                    [lead_d[0] + sig_avg, lead_d[1] + sig_avg, lead_d[2] + sig_avg]
                } else {
                    let d_avg = (per_ch[0] + per_ch[1] + per_ch[2]) / 3.0;
                    [d_avg, d_avg, d_avg]
                };
                eval.scan_ref_density = [
                    ref_fixed[0] + awb * (per_ch[0] - ref_fixed[0]),
                    ref_fixed[1] + awb * (per_ch[1] - ref_fixed[1]),
                    ref_fixed[2] + awb * (per_ch[2] - ref_fixed[2]),
                ];
            }
            FilmOutputMode::RawNegative => {}
        }

        // For toned monochrome / alternative processes (Cyanotype, Uranotype, Sepia, Chrysotype),
        // calibrate a single scalar gain so 18% gray lands near 0.18 perceptual reflectance while
        // preserving 100% of the authentic 7-λ Beer-Lambert pigment chromaticity (without blowing up
        // deep-blue Prussian highlights due to Rec.709's tiny 7% blue weight).
        if stock.process.is_monochrome() && !stock.dye_set.is_monochrome {
            let rgb_mid = eval.view_backlit_d65(&gray_t);
            let luma_mid = 0.2126 * (rgb_mid[0] as f64) + 0.7152 * (rgb_mid[1] as f64) + 0.0722 * (rgb_mid[2] as f64);
            let mean_rgb = ((rgb_mid[0] as f64) + (rgb_mid[1] as f64) + (rgb_mid[2] as f64)) / 3.0;
            let ref_mid = (0.45 * luma_mid + 0.55 * mean_rgb).max(1e-4);
            let gain = (0.18 / ref_mid).clamp(0.05, 25.0);
            eval.ra4_filter_gains = [gain, gain, gain];
        }

        eval
    }

    /// True when this stock is a toned monochrome or alternative contact-print process
    /// (e.g. Cyanotype Prussian Blue, Uranotype Rust-Red, Sepia, Nanogold Chrysotype).
    #[inline]
    fn is_toned_monochrome(&self) -> bool {
        self.stock.process.is_monochrome() && !self.stock.dye_set.is_monochrome
    }

    /// Exposes the multi-layer emulsion to `linear_srgb`, runs H&D + DIR chemistry, and computes
    /// Beer-Lambert spectral transmittance `T(λ)`.
    fn develop_to_transmission(
        &self,
        linear_srgb: [f32; 3],
        exp_gain: f64,
        rec_gain: [f64; 3],
    ) -> [f64; NUM_WAVELENGTHS] {
        let scaled_rgb = [
            (linear_srgb[0].max(0.0) as f64 * exp_gain) as f32,
            (linear_srgb[1].max(0.0) as f64 * exp_gain) as f32,
            (linear_srgb[2].max(0.0) as f64 * exp_gain) as f32,
        ];
        let spd = srgb_to_spectrum(scaled_rgb);
        let sens = self.stock.spectral_profile.curves();
        let raw_h = sens.integrate_exposure(&spd, &self.ref_illuminant, LUT_MID_GRAY as f64);

        if self.stock.process.is_monochrome() {
            let h_pan = (raw_h[1] * rec_gain[1]).max(1e-7);
            let d = self.effective_hd[1].evaluate(h_pan.log10());
            if !self.stock.dye_set.is_monochrome {
                // Toned contact print / alternative process: bright exposure -> low pigment density
                // (paper highlights), dark shadows -> dense Prussian-blue / rust-red / sepia pigment!
                let d_min = self.effective_hd[1].d_min as f64;
                let d_max = self.effective_hd[1].d_max as f64;
                let d_pigment = (d_max - (d - d_min)).max(0.02);
                return self.stock.dye_set.beer_lambert_transmission([d_pigment, d_pigment, d_pigment]);
            }
            // Exact neutral silver B&W path so R == G == B identically to floating-point precision.
            return self.stock.dye_set.beer_lambert_transmission([d, d, d]);
        }

        let mut delta_d = [0.0_f64; 3];
        for c in 0..3 {
            let h_eff = (raw_h[c] * rec_gain[c]).max(1e-7);
            let d_raw = self.effective_hd[c].evaluate(h_eff.log10());
            delta_d[c] = (d_raw - self.effective_hd[c].d_min as f64).max(0.0);
        }

        // DIR chemical interlayer coupling (inhibitor diffusion between adjacent layers).
        let mut coupled_delta = [0.0_f64; 3];
        for (dst, m) in coupled_delta.iter_mut().zip(self.stock.dir_matrix.iter()) {
            let acc = (m[0] as f64) * delta_d[0] + (m[1] as f64) * delta_d[1] + (m[2] as f64) * delta_d[2];
            *dst = soft_nonneg(acc);
        }

        let mut dye_cmy = [0.0_f64; 3];
        if self.stock.process.is_negative() {
            for c in 0..3 {
                dye_cmy[c] = (self.effective_hd[c].d_min as f64) + coupled_delta[c];
            }
        } else {
            // E-6 reversal slide: higher exposure bleaches halide so lower dye remains.
            for c in 0..3 {
                let d_min = self.effective_hd[c].d_min as f64;
                let d_max = self.effective_hd[c].d_max as f64;
                dye_cmy[c] = (d_max - coupled_delta[c]).max(d_min * 0.5);
            }
        }

        self.stock.dye_set.beer_lambert_transmission(dye_cmy)
    }

    /// Calibrates RA-4 enlarger dichroic filter pack gains so 18% neutral gray prints to `[0.18, 0.18, 0.18]`.
    fn calibrate_ra4_gains(&self, gray_t: &[f64; NUM_WAVELENGTHS]) -> [f64; 3] {
        if self.stock.process.is_monochrome() {
            // Scalar silver-gelatin darkroom paper calibration.
            let t_mid = gray_t[3].max(1e-8);
            // Target paper density ~0.745 -> reflectance 0.18 at `log10_h = 0.0` -> `f = 1 / t_mid`.
            let mut gain = 1.0 / t_mid;
            for _ in 0..14 {
                let r = self.print_bw_paper(gray_t, gain);
                gain *= (r.max(1e-4) / 0.18_f64).powf(0.45);
            }
            return [gain, gain, gain];
        }

        if !self.stock.process.is_negative() {
            // E-6 direct-positive print (Ilfochrome/Cibachrome): scale viewed slide transmittance to 0.18 mid-gray.
            let raw = self.view_backlit_d65(gray_t);
            return [
                0.18 / (raw[0].max(1e-4) as f64),
                0.18 / (raw[1].max(1e-4) as f64),
                0.18 / (raw[2].max(1e-4) as f64),
            ];
        }

        // Initial analytical filter estimate for Kodak Endura RA-4 paper.
        let layers = [
            &self.ra4_paper.paper_sensitivity.r,
            &self.ra4_paper.paper_sensitivity.g,
            &self.ra4_paper.paper_sensitivity.b,
        ];
        let mut gains = [1.0_f64; 3];
        for (c, sens) in layers.iter().enumerate() {
            let mut h_p = 0.0;
            for i in 0..NUM_WAVELENGTHS {
                h_p += self.ra4_paper.enlarger_spd[i] * gray_t[i] * sens[i] * crate::spectral::WAVELENGTH_WEIGHTS_NM[i];
            }
            gains[c] = 1.0 / h_p.max(1e-12);
        }

        // Damped fixed-point convergence accounts for paper dye unwanted secondary absorptions!
        for _ in 0..18 {
            let printed = self.ra4_paper.print_negative_to_linear_srgb(gray_t, gains);
            for c in 0..3 {
                let ratio = (printed[c].max(1e-4) as f64) / 0.18_f64;
                gains[c] *= ratio.powf(0.45);
            }
        }
        gains
    }

    #[inline]
    fn print_bw_paper(&self, neg_t: &[f64; NUM_WAVELENGTHS], gain: f64) -> f64 {
        let log10_h = (neg_t[3] * gain).max(1e-12).log10();
        let d_paper = self.ra4_paper.evaluate_paper_density(log10_h);
        10.0_f64.powf(-d_paper)
    }

    #[inline]
    fn view_backlit_d65(&self, t_lambda: &[f64; NUM_WAVELENGTHS]) -> [f32; 3] {
        let mut spd = [0.0_f64; NUM_WAVELENGTHS];
        for i in 0..NUM_WAVELENGTHS {
            spd[i] = CIE_D65_SPD[i] * t_lambda[i];
        }
        let xyz = spectrum_to_xyz(&spd);
        let rgb = xyz_to_linear_rgb(xyz, WorkingColorSpace::LinearSrgb);
        [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)]
    }

    /// Evaluates the complete physical photographic film pipeline on a single linear-sRGB pixel.
    pub fn evaluate(&self, linear_srgb: [f32; 3]) -> [f32; 3] {
        let t_lambda = self.develop_to_transmission(linear_srgb, self.exp_gain, self.reciprocity_gain);

        // Toned monochrome & alternative historic processes (Cyanotype, Uranotype, Sepia, Chrysotype):
        // view the developed 7-λ Beer-Lambert pigment reflectance directly under D65 paper light.
        if self.is_toned_monochrome() {
            let raw = self.view_backlit_d65(&t_lambda);
            if self.settings.output_mode == FilmOutputMode::RawNegative {
                return raw;
            }
            let gain = self.ra4_filter_gains[1];
            let is_frontier = self.settings.output_mode == FilmOutputMode::FrontierScan;
            return [
                scanner_tonal_shape((raw[0] as f64) * gain, is_frontier).max(0.0) as f32,
                scanner_tonal_shape((raw[1] as f64) * gain, is_frontier).max(0.0) as f32,
                scanner_tonal_shape((raw[2] as f64) * gain, is_frontier).max(0.0) as f32,
            ];
        }

        match self.settings.output_mode {
            FilmOutputMode::RawNegative => {
                if self.stock.process.is_monochrome() {
                    let v = t_lambda[3].clamp(0.0, 1.0) as f32;
                    [v, v, v]
                } else {
                    self.view_backlit_d65(&t_lambda)
                }
            }

            FilmOutputMode::Ra4Print => {
                if self.stock.process.is_monochrome() {
                    let r = self.print_bw_paper(&t_lambda, self.ra4_filter_gains[1]).max(0.0) as f32;
                    [r, r, r]
                } else if self.stock.process.is_negative() {
                    self.ra4_paper.print_negative_to_linear_srgb(&t_lambda, self.ra4_filter_gains)
                } else {
                    // E-6 reversal slide direct optical print (Ilfochrome / Cibachrome glossy paper):
                    // glossy paper white ceiling at ~0.95 reflectance while preserving exact 0.18 pivot!
                    let raw = self.view_backlit_d65(&t_lambda);
                    let mut out = [0.0_f32; 3];
                    for c in 0..3 {
                        let lin = ((raw[c] as f64) * self.ra4_filter_gains[c]).max(0.0);
                        let pivot = 0.18_f64;
                        let printed = if lin >= pivot {
                            let excess = lin - pivot;
                            let headroom = 0.77_f64; // glossy paper white ceiling ~0.95
                            let r = excess / headroom;
                            pivot + excess / (1.0 + r * r).sqrt()
                        } else {
                            pivot * (lin / pivot).powf(1.04)
                        };
                        out[c] = printed.max(0.0) as f32;
                    }
                    out
                }
            }

            FilmOutputMode::NoritsuScan => self.evaluate_scanner(&t_lambda, &NORITSU_HS1800_LED, false),
            FilmOutputMode::FrontierScan => self.evaluate_scanner(&t_lambda, &FRONTIER_SP3000_LED, true),
        }
    }

    /// Evaluates either the Noritsu HS-1800 (`is_frontier = false`) or Fujifilm Frontier SP-3000
    /// (`is_frontier = true`) narrowband LED film scanner path.
    fn evaluate_scanner(
        &self,
        t_lambda: &[f64; NUM_WAVELENGTHS],
        led_spectra: &[[f64; NUM_WAVELENGTHS]; 3],
        is_frontier: bool,
    ) -> [f32; 3] {
        let t_led = scan_channel_transmittance(t_lambda, led_spectra);
        let sign = if self.stock.process.is_negative() { 1.0 } else { -1.0 };

        // Fixed scanner contrast gain so higher-gamma stocks & push development visibly increase contrast!
        let gain = match (self.stock.process.is_negative(), is_frontier) {
            (true, false) => 1.68,  // Noritsu negative: smooth, open natural contrast
            (true, true) => 1.92,   // Frontier negative: punchier midtone contrast & rich shadow snap
            (false, false) => 0.78, // Noritsu slide: faithful E-6 transparency latitude
            (false, true) => 0.88,  // Frontier slide: vibrant crisp slide contrast
        };

        if self.stock.process.is_monochrome() {
            let d_scan = -t_led[1].log10();
            let delta = sign * (d_scan - self.scan_ref_density[1]);
            let y = scanner_tonal_shape(0.18_f64 * 10.0_f64.powf(gain * delta), is_frontier);
            let v = y.max(0.0) as f32;
            return [v, v, v];
        }

        let mut delta = [0.0_f64; 3];
        for c in 0..3 {
            let d_scan = -t_led[c].log10();
            delta[c] = sign * (d_scan - self.scan_ref_density[c]);
        }

        // Row-sum-1 scanner optical color-separation matrix (exact identity on neutral gray!).
        // Corrects residual CMY dye unwanted absorptions while giving Noritsu vs Frontier distinct signatures.
        let mat: [[f64; 3]; 3] = if is_frontier {
            [
                [1.14, -0.10, -0.04], // Frontier crisp reds & clean cyan separation
                [-0.06, 1.15, -0.09], // Frontier vibrant emerald greens
                [-0.03, -0.08, 1.11], // Frontier deep rich blues
            ]
        } else {
            [
                [1.08, -0.05, -0.03], // Noritsu smooth natural skin tones
                [-0.04, 1.08, -0.04], // Noritsu neutral balanced foliage
                [-0.02, -0.05, 1.07], // Noritsu open neutral shadows
            ]
        };

        let mut out = [0.0_f32; 3];
        for i in 0..3 {
            let d_corr = mat[i][0] * delta[0] + mat[i][1] * delta[1] + mat[i][2] * delta[2];
            let lin = scanner_tonal_shape(0.18_f64 * 10.0_f64.powf(gain * d_corr), is_frontier);
            out[i] = lin.max(0.0) as f32;
        }
        out
    }
}

/// Smooth `C^2` lab-scanner highlight shoulder (exact identity & unit slope at `0.18` mid-gray).
///
/// Prevents raw log-density amplification from blowing specular HDR highlights to unphysical values
/// while faithfully preserving film H&D shadow toes, midtone gamma, and push/pull contrast differences.
#[inline]
fn scanner_tonal_shape(lin: f64, is_frontier: bool) -> f64 {
    const PIVOT: f64 = 0.18;
    let x = lin.max(0.0);
    if x >= PIVOT {
        let excess = x - PIVOT;
        let headroom = if is_frontier { 0.88 } else { 0.96 };
        let r = excess / headroom;
        PIVOT + excess / (1.0 + r * r).sqrt()
    } else if is_frontier {
        // Subtle Frontier shadow snap below mid-gray while preserving exact 0.18 pivot.
        PIVOT * (x / PIVOT).powf(1.06)
    } else {
        x
    }
}

/// Evaluates the complete physical film emulation pipeline on a single linear-sRGB color.
///
/// For batch or full-image evaluation, prefer [`CalibratedFilmEvaluator`] or [`bake_film_3d_lut`]
/// so white-point calibration runs only once.
pub fn evaluate_film_color(stock: &FilmStock, settings: &FilmProcessSettings, linear_srgb: [f32; 3]) -> [f32; 3] {
    let eval = CalibratedFilmEvaluator::new(stock, *settings);
    eval.evaluate(linear_srgb)
}

/// Encodes a linear-sRGB channel value into normalized `[0.0, 1.0]` log-shaper LUT coordinate
/// covering `[LUT_LOG2_MIN, LUT_LOG2_MAX]` (`-10.0..=+6.0 EV`) around `0.18` mid-gray.
#[inline]
pub fn linear_to_lut_coord(linear: f32) -> f32 {
    let min_lin = LUT_MID_GRAY * 2.0_f32.powf(LUT_LOG2_MIN);
    let ev = (linear.max(min_lin) / LUT_MID_GRAY).log2();
    ((ev - LUT_LOG2_MIN) / (LUT_LOG2_MAX - LUT_LOG2_MIN)).clamp(0.0, 1.0)
}

/// Decodes a normalized `[0.0, 1.0]` log-shaper LUT coordinate back into linear-sRGB intensity.
#[inline]
pub fn lut_coord_to_linear(u: f32) -> f32 {
    let ev = LUT_LOG2_MIN + u.clamp(0.0, 1.0) * (LUT_LOG2_MAX - LUT_LOG2_MIN);
    LUT_MID_GRAY * 2.0_f32.powf(ev)
}

/// Baked log-shaper 3D film color LUT covering `-10.0 EV` to `+6.0 EV` around `0.18` mid-gray.
///
/// Texels are stored in standard WGSL / wgpu 3D texture order (`index = r + g * size + b * size * size`)
/// as RGBA32F (`[r, g, b, 1.0]`). At `size = 33`, `0.18` mid-gray lands on exact lattice node `(20, 20, 20)`.
#[derive(Debug, Clone)]
pub struct Film3dLut {
    /// Cubic side length (typically `33`).
    pub size: usize,
    /// Log2 minimum EV relative to `mid_gray` (`-10.0`).
    pub log2_min: f32,
    /// Log2 maximum EV relative to `mid_gray` (`+6.0`).
    pub log2_max: f32,
    /// Linear mid-gray pivot (`0.18`).
    pub mid_gray: f32,
    /// Flattened `size^3` RGBA32F texels (`X = R` fastest, `Y = G`, `Z = B` slowest).
    pub data: Vec<[f32; 4]>,
}

impl Film3dLut {
    /// Samples the 3D LUT on CPU with exact trilinear interpolation matching WGSL `textureSampleLevel`.
    pub fn sample_trilinear(&self, linear_srgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let max_idx = (n - 1) as f32;
        let ur = linear_to_lut_coord(linear_srgb[0]) * max_idx;
        let ug = linear_to_lut_coord(linear_srgb[1]) * max_idx;
        let ub = linear_to_lut_coord(linear_srgb[2]) * max_idx;

        let r0 = (ur.floor() as usize).min(n - 1);
        let g0 = (ug.floor() as usize).min(n - 1);
        let b0 = (ub.floor() as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = ur - r0 as f32;
        let fg = ug - g0 as f32;
        let fb = ub - b0 as f32;

        let fetch = |r: usize, g: usize, b: usize| -> [f32; 4] { self.data[r + g * n + b * n * n] };

        let c000 = fetch(r0, g0, b0);
        let c100 = fetch(r1, g0, b0);
        let c010 = fetch(r0, g1, b0);
        let c110 = fetch(r1, g1, b0);
        let c001 = fetch(r0, g0, b1);
        let c101 = fetch(r1, g0, b1);
        let c011 = fetch(r0, g1, b1);
        let c111 = fetch(r1, g1, b1);

        let mut out = [0.0_f32; 3];
        for c in 0..3 {
            let c00 = c000[c] + (c100[c] - c000[c]) * fr;
            let c10 = c010[c] + (c110[c] - c010[c]) * fr;
            let c01 = c001[c] + (c101[c] - c001[c]) * fr;
            let c11 = c011[c] + (c111[c] - c011[c]) * fr;
            let c0 = c00 + (c10 - c00) * fg;
            let c1 = c01 + (c11 - c01) * fg;
            out[c] = c0 + (c1 - c0) * fb;
        }
        out
    }
}

/// Bakes a log-shaper-encoded 3D color LUT in parallel via `rayon` for GPU upload.
///
/// Covers `-10.0 EV` to `+6.0 EV` relative to `0.18` mid-gray so HDR speculars roll off smoothly
/// onto the film shoulder without digital clipping.
pub fn bake_film_3d_lut(stock: &FilmStock, settings: &FilmProcessSettings, size: usize) -> Film3dLut {
    let size = size.max(2);
    let eval = CalibratedFilmEvaluator::new(stock, *settings);
    let inv_max = 1.0_f32 / ((size - 1) as f32);

    // Precompute the 1D log-shaper lattice coordinate values once.
    let axis: Vec<f32> = (0..size).map(|i| lut_coord_to_linear((i as f32) * inv_max)).collect();

    let plane = size * size;
    let mut data = vec![[0.0_f32; 4]; size * plane];

    data.par_chunks_mut(plane).enumerate().for_each(|(b, slice)| {
        let lin_b = axis[b];
        for g in 0..size {
            let lin_g = axis[g];
            let row = g * size;
            for r in 0..size {
                let rgb = eval.evaluate([axis[r], lin_g, lin_b]);
                slice[row + r] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }
    });

    Film3dLut { size, log2_min: LUT_LOG2_MIN, log2_max: LUT_LOG2_MAX, mid_gray: LUT_MID_GRAY, data }
}
