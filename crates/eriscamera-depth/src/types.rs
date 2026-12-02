//! Platform-neutral core types and traits for metric depth estimation.

use std::fmt;

use eriscamera_image::LinearRgbImage;
use serde::{Deserialize, Serialize};

use crate::error::DepthError;
use crate::math::{FULL_FRAME_DIAGONAL_MM, MAX_DEPTH_M, MIN_DEPTH_M};

/// Default fallback 35mm-equivalent focal length (typical smartphone main camera) when
/// neither EXIF metadata nor the FOV estimation model is available.
pub const DEFAULT_FALLBACK_FOCAL_35MM: f32 = 28.0;

/// Available Apple Depth Pro 2 model size variants (4-bit quantized Core ML packages).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DepthModelVariant {
    /// Small variant (`depthpro2-s_w4.mlpackage`, ~51 MB).
    #[serde(alias = "s")]
    Small,
    /// Base variant (`depthpro2-b_w4.mlpackage`, ~188 MB) — recommended default.
    #[default]
    #[serde(alias = "b")]
    Base,
    /// Large variant (`depthpro2-l_w4.mlpackage`, ~891 MB).
    #[serde(alias = "l")]
    Large,
    /// Huge variant (`depthpro2-h_w4.mlpackage`, ~1.6 GB).
    #[serde(alias = "h")]
    Huge,
}

impl DepthModelVariant {
    /// All model variants ordered from smallest to largest.
    pub const ALL: [Self; 4] = [Self::Small, Self::Base, Self::Large, Self::Huge];

    /// Core ML `.mlpackage` directory name in `apple/DepthPro2-coreml`.
    pub const fn mlpackage_name(self) -> &'static str {
        match self {
            Self::Small => "depthpro2-s_w4.mlpackage",
            Self::Base => "depthpro2-b_w4.mlpackage",
            Self::Large => "depthpro2-l_w4.mlpackage",
            Self::Huge => "depthpro2-h_w4.mlpackage",
        }
    }

    /// Approximate download size in megabytes.
    pub const fn approx_size_mb(self) -> u32 {
        match self {
            Self::Small => 51,
            Self::Base => 188,
            Self::Large => 891,
            Self::Huge => 1600,
        }
    }

    /// Single-letter uppercase label for badges and compact UI controls.
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Small => "S",
            Self::Base => "B",
            Self::Large => "L",
            Self::Huge => "H",
        }
    }

    /// Lowercase CLI / config identifier (`"s"`, `"b"`, `"l"`, `"h"`).
    pub const fn id(self) -> &'static str {
        match self {
            Self::Small => "s",
            Self::Base => "b",
            Self::Large => "l",
            Self::Huge => "h",
        }
    }

    /// Human-readable variant display name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Small => "Depth Pro 2 Small",
            Self::Base => "Depth Pro 2 Base",
            Self::Large => "Depth Pro 2 Large",
            Self::Huge => "Depth Pro 2 Huge",
        }
    }

    /// Parses a variant from short (`"s"`, `"b"`, `"l"`, `"h"`) or full (`"small"`, `"base"`, etc.) IDs.
    pub fn from_str_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "s" | "small" => Some(Self::Small),
            "b" | "base" => Some(Self::Base),
            "l" | "large" => Some(Self::Large),
            "h" | "huge" => Some(Self::Huge),
            _ => None,
        }
    }
}

impl fmt::Display for DepthModelVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Supported Depth Pro 2 multi-function inference resolutions (landscape W×H).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DepthResolution {
    /// 640×360 — fastest interactive preview.
    R640x360,
    /// 854×480 — balanced interactive default.
    #[default]
    R854x480,
    /// 896×512 — crisp mid-high resolution.
    R896x512,
    /// 1138×640 — high detail.
    R1138x640,
    /// 1280×720 — maximum export detail.
    R1280x720,
}

impl DepthResolution {
    /// All supported resolutions ordered from fastest to highest detail.
    pub const ALL: [Self; 5] = [Self::R640x360, Self::R854x480, Self::R896x512, Self::R1138x640, Self::R1280x720];

    /// Core ML multi-function entry point name (`MLModelConfiguration.functionName`).
    pub const fn function_name(self) -> &'static str {
        match self {
            Self::R640x360 => "res_640x360",
            Self::R854x480 => "res_854x480",
            Self::R896x512 => "res_896x512",
            Self::R1138x640 => "res_1138x640",
            Self::R1280x720 => "res_1280x720",
        }
    }

    /// Inference tensor `(width, height)` in landscape orientation.
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::R640x360 => (640, 360),
            Self::R854x480 => (854, 480),
            Self::R896x512 => (896, 512),
            Self::R1138x640 => (1138, 640),
            Self::R1280x720 => (1280, 720),
        }
    }

    /// Compact human-readable label (e.g. `"854×480"`).
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::R640x360 => "640×360",
            Self::R854x480 => "854×480",
            Self::R896x512 => "896×512",
            Self::R1138x640 => "1138×640",
            Self::R1280x720 => "1280×720",
        }
    }
}

impl fmt::Display for DepthResolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_label())
    }
}

/// Provenance of the camera focal length used to recover metric depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FocalSource {
    /// Provided by photo EXIF metadata.
    Exif,
    /// Predicted by the Depth Pro 2 FOV estimation model.
    DepthPro2Fov,
    /// Default fallback assumption (28mm 35mm-equivalent) when no EXIF or FOV model is available.
    #[default]
    FallbackDefault,
}

/// How source scene distances map to the emulated full-frame lens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DistanceMapping {
    /// Scales scene depth by `emulated_focal_mm / source_focal_35mm` to preserve subject framing magnification.
    #[default]
    EquivMag,
    /// Uses raw metric scene distances directly without focal scaling.
    RealDist,
}

/// Converts focal length in pixels to 35mm full-frame equivalent millimeters using image diagonal.
#[inline]
pub fn focal_px_to_35mm_equiv(focal_px: f32, width: u32, height: u32) -> f32 {
    let diag_px = (width.max(1) as f32).hypot(height.max(1) as f32);
    let safe_f = if focal_px.is_finite() && focal_px > 0.0 { focal_px } else { diag_px };
    safe_f * (FULL_FRAME_DIAGONAL_MM / diag_px)
}

/// Converts 35mm full-frame equivalent focal length (mm) to focal length in image pixels.
#[inline]
pub fn focal_35mm_equiv_to_px(focal_35mm: f32, width: u32, height: u32) -> f32 {
    let diag_px = (width.max(1) as f32).hypot(height.max(1) as f32);
    let safe_mm = if focal_35mm.is_finite() && focal_35mm > 0.0 { focal_35mm } else { DEFAULT_FALLBACK_FOCAL_35MM };
    safe_mm * (diag_px / FULL_FRAME_DIAGONAL_MM)
}

/// Dense metric depth map in meters aligned to a source image.
#[derive(Debug, Clone)]
pub struct DepthMap {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major metric depth in meters, strictly positive finite values clamped to `[0.05, 500.0]`.
    pub meters: Vec<f32>,
    /// Minimum metric depth across the map (meters).
    pub min_m: f32,
    /// Maximum metric depth across the map (meters).
    pub max_m: f32,
    /// Median metric depth across the map (meters).
    pub median_m: f32,
    /// Focal length in pixels for `(width, height)`.
    pub focal_length_px: f32,
    /// Equivalent 35mm full-frame focal length in millimeters.
    pub focal_length_35mm_equiv: f32,
    /// Source of the focal length estimate.
    pub focal_source: FocalSource,
    /// Human-readable backend identifier (e.g. `"Depth Pro 2 (B · Core ML)"`, `"Synthetic"`).
    pub backend_name: String,
    /// End-to-end depth inference time in milliseconds.
    pub inference_ms: f32,
}

impl DepthMap {
    /// Constructs a `DepthMap` from raw meter values, clamping to `[0.05, 500.0]` and computing summary statistics.
    pub fn from_meters(
        width: u32,
        height: u32,
        mut meters: Vec<f32>,
        focal_length_px: f32,
        focal_source: FocalSource,
        backend_name: impl Into<String>,
        inference_ms: f32,
    ) -> Self {
        let expected = (width as usize).saturating_mul(height as usize);
        assert_eq!(meters.len(), expected, "depth buffer length must equal width * height");

        let mut min_m = MAX_DEPTH_M;
        let mut max_m = MIN_DEPTH_M;
        for d in &mut meters {
            let clamped = if d.is_finite() { d.clamp(MIN_DEPTH_M, MAX_DEPTH_M) } else { MAX_DEPTH_M };
            *d = clamped;
            if clamped < min_m {
                min_m = clamped;
            }
            if clamped > max_m {
                max_m = clamped;
            }
        }

        let median_m = if meters.is_empty() {
            min_m = MIN_DEPTH_M;
            max_m = MIN_DEPTH_M;
            MIN_DEPTH_M
        } else {
            percentile_sample(&meters, 0.50)
        };

        let focal_length_35mm_equiv = focal_px_to_35mm_equiv(focal_length_px, width, height);

        Self {
            width,
            height,
            meters,
            min_m,
            max_m,
            median_m,
            focal_length_px,
            focal_length_35mm_equiv,
            focal_source,
            backend_name: backend_name.into(),
            inference_ms,
        }
    }

    /// Reads depth at integer pixel coordinates, clamping out-of-bounds indices to the image border.
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return MIN_DEPTH_M;
        }
        let cx = x.min(self.width - 1);
        let cy = y.min(self.height - 1);
        self.meters[(cy as usize) * (self.width as usize) + (cx as usize)]
    }

    /// Bilinearly samples depth in meters at normalized coordinates `u, v in [0, 1]`.
    pub fn sample_meters(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return MIN_DEPTH_M;
        }
        let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.5 };
        let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 };

        let fx = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let d00 = self.get(x0, y0);
        let d10 = self.get(x1, y0);
        let d01 = self.get(x0, y1);
        let d11 = self.get(x1, y1);

        let top = d00 * (1.0 - tx) + d10 * tx;
        let bot = d01 * (1.0 - tx) + d11 * tx;
        (top * (1.0 - ty) + bot * ty).clamp(MIN_DEPTH_M, MAX_DEPTH_M)
    }

    /// Samples a noise-resistant focus distance in meters using the median of a 5×5 neighborhood
    /// around normalized reticle coordinates `(u, v)`.
    pub fn sample_robust_focus_meters(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return MIN_DEPTH_M;
        }
        let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.5 };
        let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 };

        let cx = ((u * self.width as f32 - 0.5).round() as i32).clamp(0, (self.width - 1) as i32);
        let cy = ((v * self.height as f32 - 0.5).round() as i32).clamp(0, (self.height - 1) as i32);

        let mut samples = [0.0f32; 25];
        let mut idx = 0usize;
        for dy in -2..=2 {
            let y = (cy + dy).clamp(0, (self.height - 1) as i32) as u32;
            for dx in -2..=2 {
                let x = (cx + dx).clamp(0, (self.width - 1) as i32) as u32;
                samples[idx] = self.get(x, y);
                idx += 1;
            }
        }
        samples.sort_by(f32::total_cmp);
        samples[12]
    }

    /// Computes normalized inverse depth (disparity) in `[0, 1]` stretched between the 2nd and 98th
    /// percentiles for high-contrast depth-map visualization (`1.0` = closest, `0.0` = farthest).
    pub fn normalized_disparity(&self) -> Vec<f32> {
        if self.meters.is_empty() {
            return Vec::new();
        }
        let disp: Vec<f32> = self.meters.iter().map(|&m| 1.0 / m.clamp(MIN_DEPTH_M, MAX_DEPTH_M)).collect();
        let (p02, p98) = percentiles_02_98(&disp);
        let span = p98 - p02;
        if span <= 1e-6 {
            return vec![0.5; disp.len()];
        }
        let inv_span = 1.0 / span;
        disp.into_iter().map(|d| ((d - p02) * inv_span).clamp(0.0, 1.0)).collect()
    }

    /// Resizes the depth map using bilinear interpolation, updating `focal_length_px` proportionally.
    pub fn resize_bilinear(&self, new_w: u32, new_h: u32) -> Self {
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        if new_w == 0 || new_h == 0 {
            return Self::from_meters(
                new_w,
                new_h,
                Vec::new(),
                self.focal_length_px,
                self.focal_source,
                self.backend_name.clone(),
                self.inference_ms,
            );
        }

        let mut out = Vec::with_capacity((new_w as usize) * (new_h as usize));
        for y in 0..new_h {
            let v = (y as f32 + 0.5) / new_h as f32;
            for x in 0..new_w {
                let u = (x as f32 + 0.5) / new_w as f32;
                out.push(self.sample_meters(u, v));
            }
        }

        let old_diag = (self.width.max(1) as f32).hypot(self.height.max(1) as f32);
        let new_diag = (new_w as f32).hypot(new_h as f32);
        let scaled_f_px = self.focal_length_px * (new_diag / old_diag);

        Self::from_meters(
            new_w,
            new_h,
            out,
            scaled_f_px,
            self.focal_source,
            self.backend_name.clone(),
            self.inference_ms,
        )
    }
}

/// Parameters controlling a depth estimation request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthRequest {
    /// Optional focal length in pixels for the input image (e.g. from EXIF metadata).
    pub f_px_hint: Option<f32>,
    /// Target inference resolution entry point.
    pub resolution: DepthResolution,
    /// Whether to apply edge-aware guided upsampling to full source image resolution (default `true`).
    pub guided_upsample: bool,
}

impl Default for DepthRequest {
    fn default() -> Self {
        Self { f_px_hint: None, resolution: DepthResolution::default(), guided_upsample: true }
    }
}

/// Pluggable metric depth estimation backend (Core ML on macOS, ONNX Runtime on Android/desktop, or synthetic).
pub trait DepthEstimator: Send {
    /// Human-readable backend name.
    fn name(&self) -> &str;

    /// Estimates a full-resolution metric depth map for `image`.
    fn estimate(&mut self, image: &LinearRgbImage, request: &DepthRequest) -> Result<DepthMap, DepthError>;
}

/// Computes an exact or uniformly-subsampled percentile in `[0.0, 1.0]` deterministically.
fn percentile_sample(values: &[f32], quantile: f32) -> f32 {
    let mut sample = collect_deterministic_sample(values, 262_144);
    if sample.is_empty() {
        return MIN_DEPTH_M;
    }
    let idx = (((sample.len() - 1) as f32) * quantile.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = sample.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}

/// Computes the 2nd and 98th percentiles in a single sample copy.
fn percentiles_02_98(values: &[f32]) -> (f32, f32) {
    let mut sample = collect_deterministic_sample(values, 262_144);
    if sample.is_empty() {
        return (0.0, 1.0);
    }
    let n = sample.len();
    let lo_idx = (((n - 1) as f32) * 0.02).round() as usize;
    let hi_idx = (((n - 1) as f32) * 0.98).round() as usize;
    let p98 = *sample.select_nth_unstable_by(hi_idx, f32::total_cmp).1;
    let p02 = *sample[..=hi_idx].select_nth_unstable_by(lo_idx, f32::total_cmp).1;
    (p02, p98)
}

fn collect_deterministic_sample(values: &[f32], max_samples: usize) -> Vec<f32> {
    if values.len() <= max_samples {
        values.to_vec()
    } else {
        let step = (values.len() / max_samples).max(1);
        values.iter().step_by(step).copied().collect()
    }
}
