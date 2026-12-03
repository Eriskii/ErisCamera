//! Synthetic metric depth estimators for instant previews, headless tests, and fallback mode
//! when Core ML / neural depth weights are not yet installed.

use std::time::Instant;

use eriscamera_image::{EmbeddedDepthData, LinearRgbImage};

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

/// Converts a container-embedded auxiliary depth/disparity plane (e.g. Apple iPhone Portrait
/// dual-camera disparity or LiDAR metric depth) into a full-resolution [`DepthMap`] using
/// edge-aware guided upsampling onto `image`.
pub fn depth_map_from_embedded(
    embedded: &EmbeddedDepthData,
    image: &LinearRgbImage,
    f_px_hint: Option<f32>,
    guided_upsample: bool,
) -> Result<DepthMap, DepthError> {
    validate_image(image)?;
    if embedded.width == 0
        || embedded.height == 0
        || embedded.meters.len() != (embedded.width as usize) * (embedded.height as usize)
    {
        return Err(DepthError::InvalidInput("embedded depth plane has invalid dimensions".into()));
    }
    let started = Instant::now();
    let meters = if embedded.width == image.width && embedded.height == image.height {
        embedded.meters.iter().map(|&d| d.clamp(MIN_DEPTH_M, MAX_DEPTH_M)).collect()
    } else {
        finalize_depth_plane(image, &embedded.meters, embedded.width, embedded.height, guided_upsample)
    };
    let (focal_px, focal_source) = resolve_fallback_focal(image, f_px_hint);
    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
    Ok(DepthMap::from_meters(image.width, image.height, meters, focal_px, focal_source, &embedded.label, elapsed_ms))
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
