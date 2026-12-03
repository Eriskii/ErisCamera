//! Serializable render parameters, optical character controls, view modes, and output types.

use eriscamera_depth::DistanceMapping;
use eriscamera_image::{ColorSpace, LinearRgbImage, ToneMapCurve};
use eriscamera_optics::{FieldKind, LensCharacter, LensPrescription, PerspectiveMode};
use serde::{Deserialize, Serialize};

/// Quality preset controlling maximum bokeh search radius and concentric disk sampling density.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BokehQuality {
    /// Fast interactive viewport mode (up to 44 px radius, up to ~169 adaptive concentric taps).
    #[default]
    Interactive,
    /// Full-resolution export mode (up to 80 px radius, up to ~331 adaptive concentric taps).
    Export,
}

impl BokehQuality {
    /// Maximum bokeh gather radius in pixels.
    #[inline]
    pub const fn max_radius_px(self) -> f32 {
        match self {
            Self::Interactive => 44.0,
            Self::Export => 80.0,
        }
    }

    /// Maximum number of concentric hexagonal sample rings (`1 + 3 * R * (R + 1)` taps).
    #[inline]
    pub const fn max_rings(self) -> u32 {
        match self {
            Self::Interactive => 7,
            Self::Export => 10,
        }
    }

    /// Target radial spacing between concentric sample rings in pixels before capping at `max_rings`.
    #[inline]
    pub const fn target_ring_step_px(self) -> f32 {
        match self {
            Self::Interactive => 2.4,
            Self::Export => 1.8,
        }
    }
}

/// Output visualization mode for the live viewport and readback renderer.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ViewMode {
    /// Full physically-based optical simulation (PSF bokeh, distortion, glare, vignetting, character).
    #[default]
    Rendered,
    /// Original scene photo with only exposure and tone mapping applied.
    Bypass,
    /// Perceptual Turbo depth disparity heatmap with a signal-orange (`#E55A2B`) focus contour band.
    DepthHeatmap,
    /// Side-by-side split comparison (`0.0..=1.0`: left = Bypass, right = Rendered).
    SplitCompare { split_x: f32 },
}

/// User-tunable optical aberration, highlight roll-off, contrast, exposure, and film grain controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpticalCharacterParams {
    /// Strength of ray-traced optical & mechanical vignetting (`0.0..=1.5`, default `0.55`).
    pub vignetting_strength: f32,
    /// Strength of ray-traced radial barrel/pincushion distortion (`0.0..=1.5`, default `0.35`).
    pub distortion_strength: f32,
    /// Strength of vintage-lens veiling glare / highlight halation (`0.0..=2.0`, default `0.25`).
    pub veiling_glare_strength: f32,
    /// Highlight roll-off blend strength for the tone-mapping curve (`0.0..=1.0`, default `0.75`).
    pub highlight_rolloff: f32,
    /// Tone-mapping operator (default [`ToneMapCurve::Natural`]).
    pub tonemap_curve: ToneMapCurve,
    /// Organic luminance-shaped sensor/film grain intensity (`0.0..=1.0`, default `0.0`).
    pub grain_strength: f32,
    /// Relative film grain clump scale (`0.5..=3.0`, default `1.2`).
    pub grain_size: f32,
    /// Strength of lens midtone micro-contrast signature (`0.0..=1.5`, default `0.15`).
    pub micro_contrast_strength: f32,
    /// Exposure compensation in photographic EV stops (`-3.0..=3.0`, default `0.0`).
    pub exposure_ev: f32,
    /// Bokeh gather radius and ring density preset.
    pub bokeh_quality: BokehQuality,
}

impl Default for OpticalCharacterParams {
    fn default() -> Self {
        Self {
            vignetting_strength: 0.55,
            distortion_strength: 0.35,
            veiling_glare_strength: 0.25,
            highlight_rolloff: 0.75,
            tonemap_curve: ToneMapCurve::Natural,
            grain_strength: 0.0,
            grain_size: 1.2,
            micro_contrast_strength: 0.15,
            exposure_ev: 0.0,
            bokeh_quality: BokehQuality::Interactive,
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Complete optical rendering parameters for a single GPU frame or full-resolution export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderParams {
    /// When `true` ("BYPASS / OFF" lens card), skips optical bokeh, distortion, glare, and vignetting.
    pub bypass_lens: bool,
    /// When `true` (default), applies ray-traced Beer-Lambert spectral tinting, volumetric Mie
    /// scattering haze, and subsurface diffusion blur for physical optical media (e.g. Liquid
    /// Cheddar, Melted Mozzarella, Water, Schott glasses). When `false`, media act as ideal
    /// lossless dielectrics.
    #[serde(default = "default_true")]
    pub realistic_materials: bool,
    /// Metric focus distance in meters (in raw scene coordinates prior to `distance_mapping`).
    pub focus_distance_m: f32,
    /// Selected shooting aperture f-number (e.g. `1.4`, `2.0`, `2.8`, or unconstrained down to `0.05`).
    pub f_stop: f32,
    /// How source scene depths map to the emulated full-frame focal length.
    pub distance_mapping: DistanceMapping,
    /// Source photograph 35mm-equivalent focal length in millimeters (from EXIF or Depth Pro 2 FOV).
    pub source_focal_35mm: f32,
    /// Emulated classic lens focal length in millimeters (from [`LensPrescription::nominal_focal_mm`]).
    pub emulated_focal_mm: f32,
    /// Photometric coating, veiling glare, color cast, and contrast traits from [`LensPrescription`].
    pub lens_character: LensCharacter,
    /// Viewport display mode.
    pub view_mode: ViewMode,
    /// User optical character sliders and quality preset.
    pub character: OpticalCharacterParams,
    /// Target working linear gamut for readback and display OETF encoding (default `LinearDisplayP3`).
    pub output_color_space: ColorSpace,
    /// Deterministic PRNG seed for organic film/sensor grain (default `1337`).
    pub seed: u32,
    /// Up to 15 additional simultaneous focus distances in meters (16 total with `focus_distance_m`).
    pub extra_focus_distances_m: Vec<f32>,
    /// Depth-driven perspective projection warp (`0.0` = entocentric, `-1.0..0.0` = telecentric,
    /// `0.0..=+1.0` = hypercentric inverted perspective where distant objects appear larger).
    pub perspective_warp: f32,
    /// Petzval quadratic field curvature focus shift across `field_h^2` (`-2.0..=+2.0`).
    pub field_curvature: f32,
    /// Lateral chromatic aberration radial RGB dispersion (`-2.0..=+2.0`).
    pub lateral_ca: f32,
    /// Open-air optical field screen-space warp kind (`0` = None, `1` = GravitationalWell,
    /// `2` = RadialGrin, `3` = VortexTwist, `4` = ChromaticPrism, `5` = AcousticWave,
    /// `6` = KerrBlackHole, `7` = ChargedBlackHole, `8` = KerrNewmanBlackHole).
    pub field_warp_kind: u32,
    /// Open-air optical field warp strength (`0.0` = inactive).
    pub field_warp_strength: f32,
    /// Open-air optical field warp center in normalized image UV `[0.0, 1.0]^2` (default `[0.5, 0.5]`).
    pub field_warp_center: [f32; 2],
    /// Open-air optical field core softening radius in normalized image units (default `0.12`).
    pub field_warp_softening: f32,
    /// Kind-specific optical field parameter (prism angle in degrees, acoustic wave frequency,
    /// or black-hole spin-axis tilt in degrees).
    pub field_warp_param: f32,
    /// Dimensionless Kerr spin parameter `a*` in `[-1.0, 1.0]` for spinning black-hole lensing.
    #[serde(default)]
    pub field_warp_spin: f32,
    /// Dimensionless Reissner-Nordström charge ratio `q` in `[0.0, 1.0]` for charged black-hole lensing.
    #[serde(default)]
    pub field_warp_charge: f32,
    /// When `true`, runs an optical-only unclipped scene-referred linear pass (for Linear DNG /
    /// 32-bit float TIFF export), skipping stylized display micro-contrast curves.
    #[serde(default)]
    pub linear_passthrough: bool,
    /// Taking camera's physical aperture f-number from EXIF (`0.0` if unknown).
    #[serde(default)]
    pub source_f_number: f32,
    /// Taking camera's sensor crop factor relative to 35mm full-frame (`0.0` if unknown).
    #[serde(default)]
    pub source_crop_factor: f32,
    /// When `true` (default), subtracts the taking lens's native geometric blur radius in
    /// quadrature (`sqrt(max(0, r_target^2 - r_native^2))`) to prevent double-blurring.
    #[serde(default = "default_true")]
    pub subtract_native_blur: bool,
    /// DNG `FixVignetteRadial` polynomial gains `[k0, k1, k2, k3]` from the source camera.
    #[serde(default)]
    pub native_vignette_k: [f32; 4],
    /// DNG `WarpRectilinear` radial distortion coefficients `[kr0, kr1, kr2, kr3]` from the source camera.
    #[serde(default)]
    pub native_distortion_k: [f32; 4],
    /// When `true` (default), neutralizes native taking-lens vignetting & radial distortion
    /// (from DNG `OpcodeList`) before applying the emulated lens optics.
    #[serde(default = "default_true")]
    pub compensate_taking_lens: bool,
    /// Original capture exposure value `EV_100` from EXIF (`0.0` if unknown).
    #[serde(default)]
    pub capture_ev100: f32,
    /// Original capture ISO sensitivity from EXIF (`0` if unknown).
    #[serde(default)]
    pub capture_iso: u32,
    /// Original capture shutter duration in seconds from EXIF (`0.0` if unknown).
    #[serde(default)]
    pub capture_shutter_s: f32,
    /// When `true` and a [`eriscamera_film::FilmGpuPackage`] has been uploaded to the renderer,
    /// runs Pass 5 (ray-traced halation, Mie irradiation, photochemical 3D LUT, and silver-halide
    /// / dye-cloud grain). Automatically skipped when `linear_passthrough` is `true`.
    #[serde(default)]
    pub film_enabled: bool,
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            bypass_lens: false,
            realistic_materials: true,
            focus_distance_m: 1.25,
            f_stop: 1.4,
            distance_mapping: DistanceMapping::EquivMag,
            source_focal_35mm: 50.0,
            emulated_focal_mm: 50.0,
            lens_character: LensCharacter {
                veiling_glare: 0.015,
                micro_contrast: 1.0,
                color_cast_rgb: [1.0, 1.0, 1.0],
                highlight_rolloff: 0.35,
                swirl_note: String::new(),
            },
            view_mode: ViewMode::Rendered,
            character: OpticalCharacterParams::default(),
            output_color_space: ColorSpace::LinearDisplayP3,
            seed: 1337,
            extra_focus_distances_m: Vec::new(),
            perspective_warp: 0.0,
            field_curvature: 0.0,
            lateral_ca: 0.0,
            field_warp_kind: 0,
            field_warp_strength: 0.0,
            field_warp_center: [0.5, 0.5],
            field_warp_softening: 0.12,
            field_warp_param: 0.0,
            field_warp_spin: 0.0,
            field_warp_charge: 0.0,
            linear_passthrough: false,
            source_f_number: 0.0,
            source_crop_factor: 0.0,
            subtract_native_blur: true,
            native_vignette_k: [0.0; 4],
            native_distortion_k: [0.0; 4],
            compensate_taking_lens: true,
            capture_ev100: 0.0,
            capture_iso: 0,
            capture_shutter_s: 0.0,
            film_enabled: false,
        }
    }
}

impl RenderParams {
    /// Builds default [`RenderParams`] populated from a [`LensPrescription`].
    pub fn for_lens(lens: &LensPrescription, focus_distance_m: f32, f_stop: f32, source_focal_35mm: f32) -> Self {
        let perspective_warp = match lens.perspective_mode {
            PerspectiveMode::Entocentric => 0.0,
            PerspectiveMode::Telecentric => {
                if lens.hypercentric_strength.is_finite() && lens.hypercentric_strength.abs() > 1e-4 {
                    -lens.hypercentric_strength.abs().clamp(0.0, 1.0)
                } else {
                    -0.55
                }
            }
            PerspectiveMode::Hypercentric => {
                if lens.hypercentric_strength.is_finite() {
                    lens.hypercentric_strength.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }
        };

        let (
            field_warp_kind,
            field_warp_strength,
            field_warp_center,
            field_warp_softening,
            field_warp_param,
            field_warp_spin,
            field_warp_charge,
        ) = if let Some(field) = lens.unbalanced_primary_field() {
            let kind = match field.kind {
                FieldKind::GravitationalWell => 1u32,
                FieldKind::RadialGrin => 2u32,
                FieldKind::VortexTwist => 3u32,
                FieldKind::ChromaticPrism => 4u32,
                FieldKind::AcousticWave => 5u32,
                FieldKind::KerrBlackHole => 6u32,
                FieldKind::ChargedBlackHole => 7u32,
                FieldKind::KerrNewmanBlackHole => 8u32,
            };
            let cx = 0.5 + (field.offset_x_mm as f32 / 40.0).clamp(-0.45, 0.45);
            let cy = 0.5 - (field.offset_y_mm as f32 / 40.0).clamp(-0.45, 0.45);
            let soft = (field.softening_mm as f32 / 25.0).clamp(0.03, 0.5);
            (
                kind,
                field.strength as f32,
                [cx, cy],
                soft,
                field.param as f32,
                field.effective_spin() as f32,
                field.effective_charge() as f32,
            )
        } else {
            (0u32, 0.0, [0.5, 0.5], 0.12, 0.0, 0.0, 0.0)
        };

        Self {
            bypass_lens: false,
            realistic_materials: true,
            focus_distance_m,
            f_stop: lens.effective_f_stop(f64::from(f_stop)) as f32,
            distance_mapping: DistanceMapping::EquivMag,
            source_focal_35mm,
            emulated_focal_mm: lens.nominal_focal_mm as f32,
            lens_character: lens.character.clone(),
            view_mode: ViewMode::Rendered,
            character: OpticalCharacterParams::default(),
            output_color_space: ColorSpace::LinearDisplayP3,
            seed: 1337,
            extra_focus_distances_m: Vec::new(),
            perspective_warp,
            field_curvature: lens.aberrations.field_curvature,
            lateral_ca: lens.aberrations.lateral_ca,
            field_warp_kind,
            field_warp_strength,
            field_warp_center,
            field_warp_softening,
            field_warp_param,
            field_warp_spin,
            field_warp_charge,
            ..Self::default()
        }
    }
}

/// GPU timing and resolution telemetry reported after rendering a frame.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct RenderTiming {
    /// Total end-to-end render pass duration in milliseconds.
    pub total_ms: f32,
    /// Duration of the spatially-varying PSF bokeh pass in milliseconds.
    pub bokeh_ms: f32,
    /// Rendered frame width in pixels.
    pub width: u32,
    /// Rendered frame height in pixels.
    pub height: u32,
}

/// Complete CPU-accessible output of [`crate::OpticalRenderer::render_readback`].
#[derive(Debug, Clone)]
pub struct RenderedOutput {
    /// Unclipped scene-referred linear HDR RGB buffer (for 16-bit PNG / TIFF export).
    pub linear: LinearRgbImage,
    /// Tone-mapped, OETF-encoded 8-bit RGBA display buffer (`width * height * 4` bytes).
    pub srgb_rgba8: Vec<u8>,
    /// Measured render timings and frame dimensions.
    pub timing: RenderTiming,
}

/// Interactive camera viewport transform for aspect-preserving surface presentation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ViewportTransform {
    /// Magnifier zoom factor (`1.0` = aspect-fit to viewport, `> 1.0` = zoomed in).
    pub zoom: f32,
    /// Horizontal pan offset in normalized viewport units (`0.0` = centered).
    pub pan_x: f32,
    /// Vertical pan offset in normalized viewport units (`0.0` = centered).
    pub pan_y: f32,
}

impl Default for ViewportTransform {
    fn default() -> Self {
        Self { zoom: 1.0, pan_x: 0.0, pan_y: 0.0 }
    }
}
