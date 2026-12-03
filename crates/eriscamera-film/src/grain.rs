//! Physical silver-halide grain morphology, film format scaling, exposure-dependent RMS
//! granularity envelope, and WGSL-ready GPU uniform packing.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Physical photographic film gate / sheet format controlling optical magnification of grain and halation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FilmFormat {
    /// 35mm Half-Frame (`18 × 24 mm`, Olympus Pen F / Pentax 17) — coarse expressive grain.
    HalfFrame,
    /// 35mm Motion Picture Academy / Super-35 (`22 × 16 mm`).
    Cinema35mm,
    /// Standard 135 Full-Frame 35mm (`36 × 24 mm`, Leica / Nikon F).
    #[default]
    FullFrame35mm,
    /// 120 Medium Format 6×7 (`56 × 70 mm`, Mamiya RZ67 / Pentax 67).
    MediumFormat6x7,
    /// 4×5 inch Sheet Film Large Format (`102 × 127 mm`, Linhof / Chamonix).
    LargeFormat4x5,
}

impl FilmFormat {
    /// All supported film formats ordered from smallest frame width (coarsest grain) to largest (finest grain).
    pub const ALL: [Self; 5] =
        [Self::HalfFrame, Self::Cinema35mm, Self::FullFrame35mm, Self::MediumFormat6x7, Self::LargeFormat4x5];

    /// Physical frame width in millimeters (`18, 22, 36, 56, 102` mm).
    #[inline]
    pub const fn sensor_width_mm(self) -> f32 {
        match self {
            Self::HalfFrame => 18.0,
            Self::Cinema35mm => 22.0,
            Self::FullFrame35mm => 36.0,
            Self::MediumFormat6x7 => 56.0,
            Self::LargeFormat4x5 => 102.0,
        }
    }

    /// Physical frame height in millimeters (`24, 16, 24, 70, 127` mm).
    #[inline]
    pub const fn sensor_height_mm(self) -> f32 {
        match self {
            Self::HalfFrame => 24.0,
            Self::Cinema35mm => 16.0,
            Self::FullFrame35mm => 24.0,
            Self::MediumFormat6x7 => 70.0,
            Self::LargeFormat4x5 => 127.0,
        }
    }

    /// Physical frame dimensions `(width_mm, height_mm)`.
    #[inline]
    pub const fn sensor_dimensions_mm(self) -> (f32, f32) {
        (self.sensor_width_mm(), self.sensor_height_mm())
    }

    /// Relative linear grain & halation angular scale compared to standard 35mm (`36.0 / sensor_width_mm`).
    ///
    /// Smaller formats magnify the same physical micron-scale silver crystals more strongly:
    /// `LargeFormat4x5 (0.353×) < MediumFormat6x7 (0.643×) < FullFrame35mm (1.0×) < Cinema35mm (1.636×) < HalfFrame (2.0×)`.
    #[inline]
    pub const fn grain_scale_vs_35mm(self) -> f32 {
        36.0 / self.sensor_width_mm()
    }

    /// Full human-readable format label for UI inspectors and diagrams.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::HalfFrame => "Half Frame (18×24 mm)",
            Self::Cinema35mm => "Cinema 35mm (22×16 mm)",
            Self::FullFrame35mm => "35mm Full Frame (36×24 mm)",
            Self::MediumFormat6x7 => "Medium Format 6×7 (56×70 mm)",
            Self::LargeFormat4x5 => "Large Format 4×5 (102×127 mm)",
        }
    }

    /// Compact format label for badges and HUD controls.
    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::HalfFrame => "Half",
            Self::Cinema35mm => "Cine 35",
            Self::FullFrame35mm => "35mm",
            Self::MediumFormat6x7 => "6×7",
            Self::LargeFormat4x5 => "4×5",
        }
    }
}

/// Silver-halide or exotic crystal geometry governing micro-texture, acutance, and clumping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GrainMorphology {
    /// Flat hexagonal tabular silver-halide crystals (Kodak T-Grain, Portra, Ektar, Vision3, T-Max, Ilford Delta).
    /// Higher surface-to-volume photon capture yields finer, tighter, higher-acutance grain.
    #[default]
    TabularTGrain,
    /// Traditional cubic/octahedral silver-halide emulsions (Tri-X, HP5+, Gold 200, CineStill, Velvia).
    /// Organic crystal clumping produces classic tactile grit and micro-contrast.
    CubicClassic,
    /// Ultra-fine contact-print / noble-metal / quantum-dot micro-crystals (AgCl, Pt/Pd, Perovskite).
    MicroFine,
    /// Heavy organic aggregated crystal clumps (wet-plate collodion, anthotype pulp, dairy curd).
    CoarseClumped,
}

impl GrainMorphology {
    /// All selectable grain morphologies in display order.
    pub const ALL: [Self; 4] = [Self::TabularTGrain, Self::CubicClassic, Self::MicroFine, Self::CoarseClumped];

    /// Numeric GPU shader identifier (`0.0` for fine/tabular, `1.0` for cubic/clumped).
    #[inline]
    pub const fn gpu_id(self) -> f32 {
        match self {
            Self::TabularTGrain | Self::MicroFine => 0.0,
            Self::CubicClassic | Self::CoarseClumped => 1.0,
        }
    }

    /// Short display label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TabularTGrain => "Tabular (T-Grain)",
            Self::CubicClassic => "Cubic Classic",
            Self::MicroFine => "Micro-Fine Crystal",
            Self::CoarseClumped => "Coarse Clumped",
        }
    }
}

/// Physical silver-halide / chromogenic dye-cloud granularity specification for a film stock.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainSpec {
    /// Silver-halide crystal morphology.
    pub morphology: GrainMorphology,
    /// Base diffuse RMS granularity index (1000 × σ_D at 48 µm aperture, typically `4.0..=28.0`).
    pub rms_granularity: f32,
    /// Independent per-layer grain / dye-cloud diameters `[R, G, B]` in micrometers.
    pub crystal_diameter_um: [f32; 3],
    /// Chroma-coupling factor (`0.0` for B&W monochrome; `0.30..=0.72` for color dye clouds).
    pub chroma_coupling: f32,
    /// Grain clumping roughness (`0.0..=1.0`, elevated for cubic stocks and pushed development).
    pub clumping: f32,
    /// Tonal midtone luminance (`~0.25..=0.45`) where RMS granularity peaks.
    pub midtone_peak: f32,
    /// Toe shadow grain roll-off exponent (`> 0`).
    pub shadow_rolloff: f32,
    /// Dense highlight shoulder grain roll-off exponent (`> 0`).
    pub highlight_rolloff: f32,
}

impl GrainSpec {
    /// Evaluates the smooth exposure-dependent RMS granularity envelope (`0.08..=1.0`) for a
    /// linear tonal luminance value `luminance >= 0.0`.
    ///
    /// Peaks smoothly at `luminance == self.midtone_peak` (`1.0`) and tapers smoothly in both
    /// toe shadows (`luminance -> 0`) and dense highlights (`luminance -> 1.0+`), matching the
    /// physical Selwyn/Siedentopf granularity profile of real emulsions.
    #[inline]
    pub fn rms_envelope(&self, linear_luminance: f32) -> f32 {
        let l = linear_luminance.max(0.0);
        let peak = self.midtone_peak.clamp(0.08, 0.70);
        // Smooth rational warp: u = 0 at l = 0, u = 0.5 at l = peak, u -> 1 as l -> infinity.
        let u = l / (l + peak);
        let bell_base = (4.0 * u * (1.0 - u)).clamp(0.0, 1.0);
        let exp = if u < 0.5 { self.shadow_rolloff.clamp(0.4, 3.0) } else { self.highlight_rolloff.clamp(0.4, 3.0) };
        let floor = 0.08_f32;
        floor + (1.0 - floor) * bell_base.powf(exp)
    }

    /// Computes effective push/pull- and format-scaled RMS granularity amplitude.
    ///
    /// Pushing development (`+1..=+3` stops) increases silver crystal clumping and RMS granularity;
    /// pulling (`-1..-2` stops) mildly refines it. Larger film formats reduce apparent grain linearly
    /// with `36.0 / sensor_width_mm` (scaling roughly as `sqrt(36 / width)` in RMS amplitude while
    /// crystal spatial diameter scales linearly with `36 / width`).
    #[inline]
    pub fn effective_rms(&self, format: FilmFormat, push_pull_stops: f32, grain_strength: f32) -> f32 {
        let push = push_pull_stops.clamp(-2.0, 3.0);
        let push_mult = if push >= 0.0 { 1.0 + 0.22 * push } else { (1.0 + 0.08 * push).max(0.75) };
        let format_scale = format.grain_scale_vs_35mm();
        // Both perceived spatial size and per-pixel integrated RMS scale monotonically with `format_scale`.
        let rms_scale = format_scale.powf(0.75);
        self.rms_granularity * push_mult * rms_scale * grain_strength.max(0.0)
    }

    /// Builds a 16-byte-aligned [`FilmGrainGpuParams`] uniform struct ready for WGSL upload.
    pub fn to_gpu_params(
        &self,
        format: FilmFormat,
        push_pull_stops: f32,
        grain_strength: f32,
        is_monochrome: bool,
    ) -> FilmGrainGpuParams {
        let push = push_pull_stops.clamp(-2.0, 3.0);
        let sensor_w_mm = format.sensor_width_mm();
        let format_scale = format.grain_scale_vs_35mm();

        // Extended development slightly enlarges developed silver clumps / dye clouds.
        let clump_diameter_mult = if push >= 0.0 { 1.0 + 0.12 * push } else { (1.0 + 0.05 * push).max(0.85) };
        let eff_rms = self.effective_rms(format, push, grain_strength);

        // Normalized physical crystal diameters (`diameter_mm / sensor_width_mm`) for resolution-independent WGSL sampling.
        let d_norm = [
            (self.crystal_diameter_um[0] * 1e-3 * clump_diameter_mult) / sensor_w_mm,
            (self.crystal_diameter_um[1] * 1e-3 * clump_diameter_mult) / sensor_w_mm,
            (self.crystal_diameter_um[2] * 1e-3 * clump_diameter_mult) / sensor_w_mm,
        ];

        // Convert diffuse RMS granularity index (~4..28) into linear shader perturbation amplitude (~0.008..0.095).
        let base_amp = (eff_rms * 0.0032).clamp(0.0, 0.35);
        let amp_rgb = if is_monochrome {
            [base_amp, base_amp, base_amp]
        } else {
            // Fast blue top layer exhibits subtly higher granularity than slower fine red bottom layer.
            [base_amp * 0.92, base_amp * 1.00, base_amp * 1.12]
        };

        let eff_clumping = (self.clumping + 0.08 * push.max(0.0)).clamp(0.0, 1.0);
        let chroma = if is_monochrome { 0.0 } else { self.chroma_coupling.clamp(0.0, 1.0) };

        FilmGrainGpuParams {
            crystal_size_norm_and_sensor_mm: [d_norm[0], d_norm[1], d_norm[2], sensor_w_mm],
            amplitude_rgb_and_chroma: [amp_rgb[0], amp_rgb[1], amp_rgb[2], chroma],
            envelope_and_clumping: [self.midtone_peak, self.shadow_rolloff, self.highlight_rolloff, eff_clumping],
            morphology_mono_rms_scale: [
                self.morphology.gpu_id(),
                if is_monochrome { 1.0 } else { 0.0 },
                eff_rms,
                format_scale,
            ],
        }
    }
}

/// WGSL-ready 64-byte (`4 × vec4<f32>`) uniform buffer describing physical film grain parameters.
///
/// Implements [`bytemuck::Pod`] and [`bytemuck::Zeroable`] with strict 16-byte alignment and zero padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FilmGrainGpuParams {
    /// `[crystal_diameter_norm_r, crystal_diameter_norm_g, crystal_diameter_norm_b, sensor_width_mm]`.
    pub crystal_size_norm_and_sensor_mm: [f32; 4],
    /// `[amplitude_r, amplitude_g, amplitude_b, chroma_coupling]`.
    pub amplitude_rgb_and_chroma: [f32; 4],
    /// `[midtone_peak, shadow_rolloff, highlight_rolloff, clumping]`.
    pub envelope_and_clumping: [f32; 4],
    /// `[morphology_id (0=Tabular, 1=Cubic), is_monochrome (0/1), effective_rms, format_scale]`.
    pub morphology_mono_rms_scale: [f32; 4],
}

impl FilmGrainGpuParams {
    /// Effective normalized crystal diameters `[R, G, B]` relative to the frame width.
    #[inline]
    pub const fn crystal_diameter_norm_rgb(&self) -> [f32; 3] {
        [
            self.crystal_size_norm_and_sensor_mm[0],
            self.crystal_size_norm_and_sensor_mm[1],
            self.crystal_size_norm_and_sensor_mm[2],
        ]
    }

    /// Frame width in millimeters.
    #[inline]
    pub const fn sensor_width_mm(&self) -> f32 {
        self.crystal_size_norm_and_sensor_mm[3]
    }

    /// Per-channel shader grain perturbation amplitude `[R, G, B]`.
    #[inline]
    pub const fn amplitude_rgb(&self) -> [f32; 3] {
        [self.amplitude_rgb_and_chroma[0], self.amplitude_rgb_and_chroma[1], self.amplitude_rgb_and_chroma[2]]
    }

    /// Dye-cloud chroma coupling (`0.0` for monochrome B&W).
    #[inline]
    pub const fn chroma_coupling(&self) -> f32 {
        self.amplitude_rgb_and_chroma[3]
    }

    /// Effective format- and push-scaled RMS granularity index.
    #[inline]
    pub const fn effective_rms(&self) -> f32 {
        self.morphology_mono_rms_scale[2]
    }

    /// Format scale factor relative to 35mm (`36.0 / sensor_width_mm`).
    #[inline]
    pub const fn format_scale(&self) -> f32 {
        self.morphology_mono_rms_scale[3]
    }

    /// True if monochrome B&W film.
    #[inline]
    pub fn is_monochrome(&self) -> bool {
        self.morphology_mono_rms_scale[1] > 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_grain_scales_monotonically_from_large_format_to_half_frame() {
        let spec = GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 11.0,
            crystal_diameter_um: [12.0, 13.0, 14.5],
            chroma_coupling: 0.55,
            clumping: 0.35,
            midtone_peak: 0.34,
            shadow_rolloff: 1.15,
            highlight_rolloff: 1.35,
        };
        let lf = spec.to_gpu_params(FilmFormat::LargeFormat4x5, 0.0, 1.0, false);
        let mf = spec.to_gpu_params(FilmFormat::MediumFormat6x7, 0.0, 1.0, false);
        let ff = spec.to_gpu_params(FilmFormat::FullFrame35mm, 0.0, 1.0, false);
        let c35 = spec.to_gpu_params(FilmFormat::Cinema35mm, 0.0, 1.0, false);
        let hf = spec.to_gpu_params(FilmFormat::HalfFrame, 0.0, 1.0, false);

        assert!(lf.effective_rms() < mf.effective_rms());
        assert!(mf.effective_rms() < ff.effective_rms());
        assert!(ff.effective_rms() < c35.effective_rms());
        assert!(c35.effective_rms() < hf.effective_rms());

        assert!(lf.crystal_diameter_norm_rgb()[1] < mf.crystal_diameter_norm_rgb()[1]);
        assert!(mf.crystal_diameter_norm_rgb()[1] < ff.crystal_diameter_norm_rgb()[1]);
        assert!(ff.crystal_diameter_norm_rgb()[1] < hf.crystal_diameter_norm_rgb()[1]);

        assert_eq!(std::mem::size_of::<FilmGrainGpuParams>(), 64);
    }

    #[test]
    fn rms_envelope_peaks_in_midtones_and_rolls_off_in_shadows_and_highlights() {
        let spec = GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 16.0,
            crystal_diameter_um: [15.0, 15.0, 15.0],
            chroma_coupling: 0.0,
            clumping: 0.65,
            midtone_peak: 0.35,
            shadow_rolloff: 1.1,
            highlight_rolloff: 1.4,
        };
        let shadow = spec.rms_envelope(0.01);
        let mid = spec.rms_envelope(0.35);
        let bright = spec.rms_envelope(2.5);
        assert!((mid - 1.0).abs() < 1e-5);
        assert!(shadow < mid * 0.45, "shadow={shadow} mid={mid}");
        assert!(bright < mid * 0.65, "bright={bright} mid={mid}");
    }
}
