//! Synthetic metric depth estimators for instant previews, headless tests, and fallback mode
//! when Core ML / neural depth weights are not yet installed.

use std::time::Instant;

use eriscamera_image::LinearRgbImage;

use crate::error::DepthError;
use crate::math::{MAX_DEPTH_M, MIN_DEPTH_M, guided_upsample_depth, resize_plane_bilinear};
use crate::types::{
    DEFAULT_FALLBACK_FOCAL_35MM, DepthEstimator, DepthMap, DepthRequest, FocalSource, focal_35mm_equiv_to_px,
};

/// General-purpose synthetic depth estimator producing a physically plausible metric depth field
/// (`~0.45m` foreground -> `~1.2m` central midground -> `~5.0m+` background).
#[derive(Debug, Clone, Default)]
pub struct SyntheticDepthEstimator;

impl SyntheticDepthEstimator {
    /// Creates a new synthetic fallback estimator.
    pub fn new() -> Self {
        Self
    }
}

impl DepthEstimator for SyntheticDepthEstimator {
    fn name(&self) -> &str {
        "Synthetic"
    }

    fn estimate(&mut self, image: &LinearRgbImage, request: &DepthRequest) -> Result<DepthMap, DepthError> {
        validate_image(image)?;
        let started = Instant::now();

        let (low_w, low_h) = base_grid_size(image.width, image.height);
        let mut depth_low = Vec::with_capacity((low_w as usize) * (low_h as usize));

        for y in 0..low_h {
            let v = (y as f32 + 0.5) / low_h as f32;
            for x in 0..low_w {
                let u = (x as f32 + 0.5) / low_w as f32;

                // Ground-to-sky depth gradient: ~0.48m at bottom edge -> ~6.5m at top edge.
                let vertical_bg = 0.48 + 6.0 * (1.0 - v).powf(1.85);

                // Smooth central subject island around ~1.20m.
                let dx = (u - 0.5) / 0.24;
                let dy = (v - 0.52) / 0.30;
                let r2 = dx * dx + dy * dy;
                let subject_weight = (-r2 * 1.45).exp();
                let subject_depth = 1.18 + 0.14 * (r2.min(1.5) / 1.5);

                // Near bottom-foreground accent (~0.45m–0.60m).
                let fg_weight = ((v - 0.78) / 0.22).clamp(0.0, 1.0).powf(1.5);
                let base_depth = vertical_bg * (1.0 - subject_weight) + subject_depth * subject_weight;
                let depth_m = (base_depth * (1.0 - fg_weight) + 0.45 * fg_weight).clamp(MIN_DEPTH_M, MAX_DEPTH_M);
                depth_low.push(depth_m);
            }
        }

        let meters = finalize_depth_plane(image, &depth_low, low_w, low_h, request.guided_upsample);
        let (focal_px, focal_source) = resolve_fallback_focal(image, request.f_px_hint);
        let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;

        Ok(DepthMap::from_meters(image.width, image.height, meters, focal_px, focal_source, self.name(), elapsed_ms))
    }
}

/// Synthetic depth estimator aligned with the studio sample photo layout:
/// - Foreground cup/object (bottom-left/center) at `~0.55m`
/// - Crisp midground subject plane / card (center) at `~1.25m`
/// - Tabletop depth ramp transitioning `0.45m -> 2.2m`
/// - Background bokeh light array at `4.5m..8.0m`
#[derive(Debug, Clone, Default)]
pub struct StudioSceneDepthEstimator;

impl StudioSceneDepthEstimator {
    /// Creates a new studio-scene depth estimator.
    pub fn new() -> Self {
        Self
    }
}

impl DepthEstimator for StudioSceneDepthEstimator {
    fn name(&self) -> &str {
        "Studio Synthetic"
    }

    fn estimate(&mut self, image: &LinearRgbImage, request: &DepthRequest) -> Result<DepthMap, DepthError> {
        validate_image(image)?;
        let started = Instant::now();

        let w = image.width;
        let h = image.height;
        let aspect = w as f32 / h as f32;
        let mut meters = Vec::with_capacity((w as usize) * (h as usize));

        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let depth_m = studio_scene_depth_at(u, v, aspect).clamp(MIN_DEPTH_M, MAX_DEPTH_M);
                meters.push(depth_m);
            }
        }

        let (focal_px, focal_source) = resolve_fallback_focal(image, request.f_px_hint);
        let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;

        Ok(DepthMap::from_meters(w, h, meters, focal_px, focal_source, self.name(), elapsed_ms))
    }
}

/// Evaluates analytic metric depth (meters) matching `eriscamera_image::generate_studio_sample_photo`
/// pixel-for-pixel at normalized UV `(u, v)` and image `aspect = width / height`.
fn studio_scene_depth_at(u: f32, v: f32, aspect: f32) -> f32 {
    // 1. Foreground ceramic espresso cup (~0.55m, lower-left at u = 0.22, v = 0.71..=0.95).
    if (0.70..=0.955).contains(&v) {
        let tv = ((v - 0.71) / 0.24).clamp(0.0, 1.0);
        let half_w = (0.115 - 0.024 * tv * tv) / aspect.max(0.75);
        let du = u - 0.22;
        let rim_dy = (v - 0.735) / 0.028;
        let rim_dx = du / half_w.max(1e-4);
        let rim_r = (rim_dx * rim_dx + rim_dy * rim_dy).sqrt();
        if rim_r <= 1.04 || ((0.735..=0.95).contains(&v) && du.abs() <= half_w) {
            let cyl = (du / half_w.max(1e-4)).clamp(-1.0, 1.0);
            return 0.53 + 0.05 * (cyl * cyl);
        }
    }

    // 2. Mid-ground sculptural ceramic vase (~1.18m, center u = 0.48, v = 0.28..=0.71).
    if (0.28..=0.71).contains(&v) {
        let tv = (v - 0.28) / 0.43;
        let half_w = (0.044
            + 0.048 * (tv * std::f32::consts::PI).sin().powf(1.25)
            + 0.014 * ((1.0 - tv) * 4.5).exp().min(1.5) * 0.25)
            / aspect.max(0.7);
        let du = u - 0.48;
        if du.abs() <= half_w {
            let cyl = (du / half_w.max(1e-4)).clamp(-1.0, 1.0);
            return 1.16 + 0.06 * (cyl * cyl);
        }
    }

    // 3. Mid-ground optical focus resolution card (~1.28m, right of center).
    if (0.64..=0.82).contains(&u) && (0.39..=0.69).contains(&v) {
        let tilt = (u - 0.73) * 0.12;
        return 1.28 + tilt;
    }

    // 4. Warm walnut tabletop (v >= 0.64): ~2.20m rear horizon -> ~0.50m front edge.
    let table_horizon = 0.64;
    if v >= table_horizon {
        let t = ((v - table_horizon) / (1.0 - table_horizon)).clamp(0.0, 1.0);
        return 2.20 / (1.0 + 3.40 * t);
    }

    // 5. Deep dark backdrop with HDR bokeh point lights: 4.5m near horizon -> 8.0m upper edges.
    let sky_t = (1.0 - v / table_horizon).clamp(0.0, 1.0);
    let edge_t = ((u - 0.5).abs() * 2.0).clamp(0.0, 1.0);
    4.50 + 2.60 * sky_t + 0.90 * edge_t * edge_t
}

fn validate_image(image: &LinearRgbImage) -> Result<(), DepthError> {
    if image.width == 0 || image.height == 0 {
        return Err(DepthError::InvalidInput("input image has zero width or height".into()));
    }
    if image.pixels.len() != (image.width as usize) * (image.height as usize) {
        return Err(DepthError::InvalidInput("input image pixel buffer length mismatch".into()));
    }
    Ok(())
}

fn base_grid_size(width: u32, height: u32) -> (u32, u32) {
    let max_dim = width.max(height);
    if max_dim <= 256 {
        (width, height)
    } else {
        let scale = 256.0 / max_dim as f32;
        (((width as f32 * scale).round() as u32).max(1), ((height as f32 * scale).round() as u32).max(1))
    }
}

fn finalize_depth_plane(
    image: &LinearRgbImage,
    depth_low: &[f32],
    low_w: u32,
    low_h: u32,
    guided_upsample: bool,
) -> Vec<f32> {
    if guided_upsample {
        let guide = image.luminance_plane();
        let radius =
            ((image.width.max(image.height) as f32 / low_w.max(low_h) as f32).ceil() as usize * 3).clamp(4, 16);
        guided_upsample_depth(depth_low, low_w, low_h, &guide, image.width, image.height, radius, 2e-3)
    } else {
        resize_plane_bilinear(depth_low, low_w, low_h, image.width, image.height)
    }
}

fn resolve_fallback_focal(image: &LinearRgbImage, f_px_hint: Option<f32>) -> (f32, FocalSource) {
    match f_px_hint {
        Some(f) if f.is_finite() && f > 0.0 => (f, FocalSource::Exif),
        _ => (
            focal_35mm_equiv_to_px(DEFAULT_FALLBACK_FOCAL_35MM, image.width, image.height),
            FocalSource::FallbackDefault,
        ),
    }
}
