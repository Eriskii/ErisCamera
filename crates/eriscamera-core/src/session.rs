//! Platform-neutral photo editing session state shared by macOS GUI, CLI, and future Android JNI.

use std::path::PathBuf;

use eriscamera_depth::{DepthMap, DepthModelVariant, DistanceMapping};
use eriscamera_image::{ColorSpace, DecodedPhoto, LinearRgbImage};
use eriscamera_optics::{LensPrescription, find_lens};
use eriscamera_render::{BokehQuality, OpticalCharacterParams, RenderParams, ViewMode};
use serde::{Deserialize, Serialize};

use crate::config::AppConfig;

/// Selects which depth estimation backend should run for a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DepthEngineChoice {
    /// Automatically uses Apple Depth Pro 2 Core ML (on macOS) if the requested variant is
    /// installed, falling back seamlessly to `Synthetic` / `StudioSynthetic` otherwise.
    #[default]
    Auto,
    /// Explicitly requires Apple Depth Pro 2 Core ML with the specified tier (errors if missing).
    DepthPro2(DepthModelVariant),
    /// Deterministic fast synthetic depth map (offline / testing).
    Synthetic,
    /// Analytic studio scene depth aligned pixel-for-pixel with `generate_studio_sample_photo`.
    StudioSynthetic,
}

/// Interactive focus point on the photo surface in normalized UV and metric depth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FocusPoint {
    /// Normalized image coordinate `[u, v]` in `[0.0, 1.0]^2`.
    pub uv: [f32; 2],
    /// Metric focus distance in meters sampled at `uv`.
    pub distance_m: f32,
}

/// Maximum number of simultaneous GPU focus planes (1 primary + up to 15 extra).
pub const MAX_FOCUS_POINTS: usize = 16;

/// Complete mutable state of an open photo editing session.
#[derive(Debug, Clone)]
pub struct PhotoSession {
    /// Monotonically increasing photo identifier for GPU texture upload caching.
    pub photo_id: u64,
    /// Original file path on disk, or `None` for the built-in Studio Sample Scene.
    pub source_path: Option<PathBuf>,
    /// Human-readable display name shown in the window header.
    pub display_name: String,
    /// Whether this session is the synthetic HDR studio showcase scene.
    pub is_studio_sample: bool,
    /// Full-resolution decoded linear HDR photo and EXIF metadata.
    pub full_photo: DecodedPhoto,
    /// Preview-resolution linear HDR image for buttery-smooth interactive GPU rendering.
    pub preview_image: LinearRgbImage,
    /// Full-resolution metric depth map (meters).
    pub full_depth: DepthMap,
    /// Preview-resolution metric depth map aligned with `preview_image`.
    pub preview_depth: DepthMap,
    /// True when Depth Pro 2 Core ML was not yet installed and synthetic fallback depth was used.
    pub using_fallback_depth: bool,
    /// Active lens id (`None` = Bypass / Native).
    pub selected_lens_id: Option<String>,
    /// Selected aperture stop f-number.
    pub f_stop: f32,
    /// Interactive focus reticle position in normalized image coordinates `[0, 1] x [0, 1]`.
    pub focus_uv: [f32; 2],
    /// Active focus plane distance in meters.
    pub focus_distance_m: f32,
    /// Up to 15 additional simultaneous focus points (for multi-plane focus synthesis).
    pub extra_focus_points: Vec<FocusPoint>,
    /// Optional live-edited or custom/imported lens prescription overriding catalog lookup.
    pub active_lens_override: Option<LensPrescription>,
    /// When `true`, allows shooting physically impossible apertures (`f/0.05..=f/64.0`).
    pub unconstrained_aperture: bool,
    /// Optional live perspective projection warp override (`-1.0..=+1.0`: telecentric to hypercentric).
    pub perspective_warp_override: Option<f32>,
    /// Distance mapping (`EquivMag` vs `RealDist`).
    pub distance_mapping: DistanceMapping,
    /// Viewport display mode (`Rendered`, `Bypass`, `DepthHeatmap`, `SplitCompare`).
    pub view_mode: ViewMode,
    /// Optical and sensor post-processing character controls.
    pub character: OpticalCharacterParams,
    /// Output color space (`LinearDisplayP3` or `LinearSrgb`).
    pub output_color_space: ColorSpace,
    /// Prepends the top matte-black lens banner (lens name + 2D slice + 3D iso) to previews & exports.
    pub show_lens_banner: bool,
    /// When `true` (default), enables realistic Beer-Lambert absorption, Mie scattering haze, and
    /// subsurface diffusion blur for optical media; when `false`, media act as ideal lossless glass.
    pub realistic_materials: bool,
}

impl PhotoSession {
    /// Constructs a session initialized from user config and computed depth.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        photo_id: u64,
        source_path: Option<PathBuf>,
        display_name: String,
        is_studio_sample: bool,
        full_photo: DecodedPhoto,
        full_depth: DepthMap,
        using_fallback_depth: bool,
        config: &AppConfig,
    ) -> Self {
        let preview_image = full_photo.image.resize_fit(config.preview_max_dim.max(256));
        let preview_depth = if preview_image.width == full_depth.width && preview_image.height == full_depth.height {
            full_depth.clone()
        } else {
            full_depth.resize_bilinear(preview_image.width, preview_image.height)
        };

        // Default reticle: foreground espresso cup on studio sample, center subject on real photos.
        let focus_uv = if is_studio_sample { [0.22, 0.80] } else { [0.50, 0.50] };
        let focus_distance_m = full_depth.sample_robust_focus_meters(focus_uv[0], focus_uv[1]);

        let selected_lens_id = config.default_lens_id.clone().filter(|id| find_lens(id).is_some());
        let f_stop = match selected_lens_id.as_deref().and_then(find_lens) {
            Some(lens) => clamp_aperture_for_mode(config.default_aperture, &lens, lens.allow_unconstrained_aperture),
            None => config.default_aperture.max(1.4),
        };

        Self {
            photo_id,
            source_path,
            display_name,
            is_studio_sample,
            full_photo,
            preview_image,
            full_depth,
            preview_depth,
            using_fallback_depth,
            selected_lens_id,
            f_stop,
            focus_uv,
            focus_distance_m,
            extra_focus_points: Vec::new(),
            active_lens_override: None,
            unconstrained_aperture: false,
            perspective_warp_override: None,
            distance_mapping: config.distance_mapping,
            view_mode: ViewMode::Rendered,
            character: config.character,
            output_color_space: config.output_color_space,
            show_lens_banner: config.show_lens_banner,
            realistic_materials: config.realistic_materials,
        }
    }

    /// Toggles realistic material optics (Beer-Lambert spectral absorption, volumetric Mie
    /// scattering haze, and subsurface diffusion blur vs. idealized lossless dielectrics).
    pub fn set_realistic_materials(&mut self, enabled: bool) {
        self.realistic_materials = enabled;
    }

    /// Returns the active `LensPrescription`, or `None` when in Bypass / Native mode.
    ///
    /// Prefers `active_lens_override` (used by live Lens Lab edits and custom `.erislens` files),
    /// otherwise resolves `selected_lens_id` from the built-in classic + exotic catalog.
    pub fn active_lens(&self) -> Option<LensPrescription> {
        let mut lens =
            self.active_lens_override.clone().or_else(|| self.selected_lens_id.as_deref().and_then(find_lens))?;
        if self.unconstrained_aperture {
            lens.allow_unconstrained_aperture = true;
        }
        Some(lens)
    }

    /// Selects a built-in catalog lens (classic or exotic) by id, clearing any live override,
    /// and adapts `f_stop` unless aperture constraints are disabled.
    pub fn select_lens(&mut self, lens_id: Option<&str>) -> bool {
        match lens_id {
            None => {
                self.selected_lens_id = None;
                self.active_lens_override = None;
                true
            }
            Some(id) => {
                if let Some(lens) = find_lens(id) {
                    self.selected_lens_id = Some(lens.id.clone());
                    self.active_lens_override = None;
                    let unconstrained = self.unconstrained_aperture || lens.allow_unconstrained_aperture;
                    self.f_stop = clamp_aperture_for_mode(self.f_stop, &lens, unconstrained);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Activates an explicit `LensPrescription` (custom, imported, or live-edited in the Lens Lab)
    /// and adapts `f_stop` unless aperture constraints are disabled.
    pub fn select_lens_prescription(&mut self, lens: LensPrescription) {
        self.selected_lens_id = Some(lens.id.clone());
        let unconstrained = self.unconstrained_aperture || lens.allow_unconstrained_aperture;
        self.f_stop = clamp_aperture_for_mode(self.f_stop, &lens, unconstrained);
        self.active_lens_override = Some(lens);
    }

    /// Sets the aperture stop, respecting `unconstrained_aperture` and
    /// `lens.allow_unconstrained_aperture` (`f/0.05..=f/64.0`) or clamping to physical limits.
    pub fn set_f_stop(&mut self, f_stop: f32) {
        if let Some(lens) = self.active_lens() {
            let unconstrained = self.unconstrained_aperture || lens.allow_unconstrained_aperture;
            self.f_stop = clamp_aperture_for_mode(f_stop, &lens, unconstrained);
        } else {
            let clean = if f_stop.is_finite() { f_stop } else { 2.0 };
            if self.unconstrained_aperture {
                self.f_stop = clean.clamp(0.05, 64.0);
            } else {
                self.f_stop = clean.clamp(0.95, 22.0);
            }
        }
    }

    /// Moves the primary interactive focus reticle to normalized UV `[0, 1] x [0, 1]` and samples
    /// robust metric depth under the reticle.
    pub fn set_focus_uv(&mut self, u: f32, v: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        self.focus_uv = [u, v];
        self.focus_distance_m = self.full_depth.sample_robust_focus_meters(u, v).clamp(0.15, 200.0);
        self.focus_distance_m
    }

    /// Explicitly overrides primary focus distance in meters (e.g. from CLI `--focus`).
    pub fn set_focus_distance_m(&mut self, meters: f32) {
        self.focus_distance_m = meters.clamp(0.15, 200.0);
    }

    /// Resets the primary focus reticle back to the default subject location.
    pub fn reset_focus(&mut self) -> f32 {
        let uv = if self.is_studio_sample { [0.22, 0.80] } else { [0.50, 0.50] };
        self.set_focus_uv(uv[0], uv[1])
    }

    /// Returns all active focus points: primary focus at index `0`, followed by any extra points.
    pub fn all_focus_points(&self) -> Vec<FocusPoint> {
        let mut pts = Vec::with_capacity(1 + self.extra_focus_points.len());
        pts.push(FocusPoint { uv: self.focus_uv, distance_m: self.focus_distance_m });
        pts.extend_from_slice(&self.extra_focus_points);
        pts
    }

    /// Adds a simultaneous focus point at normalized UV `(u, v)` (up to 16 total focus planes)
    /// and returns its index in [`Self::all_focus_points`].
    pub fn add_focus_point(&mut self, u: f32, v: f32) -> usize {
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let distance_m = self.full_depth.sample_robust_focus_meters(u, v).clamp(0.15, 200.0);
        let pt = FocusPoint { uv: [u, v], distance_m };
        if self.extra_focus_points.len() >= MAX_FOCUS_POINTS - 1 {
            if let Some(last) = self.extra_focus_points.last_mut() {
                *last = pt;
            }
        } else {
            self.extra_focus_points.push(pt);
        }
        self.extra_focus_points.len()
    }

    /// Moves focus point `idx` (matching [`Self::all_focus_points`] indexing, where `0` is primary)
    /// to `(u, v)` and returns the newly sampled metric focus distance.
    pub fn set_focus_point_uv(&mut self, idx: usize, u: f32, v: f32) -> f32 {
        if idx == 0 {
            return self.set_focus_uv(u, v);
        }
        let extra_idx = idx - 1;
        if let Some(pt) = self.extra_focus_points.get_mut(extra_idx) {
            let u = u.clamp(0.0, 1.0);
            let v = v.clamp(0.0, 1.0);
            let dist = self.full_depth.sample_robust_focus_meters(u, v).clamp(0.15, 200.0);
            pt.uv = [u, v];
            pt.distance_m = dist;
            dist
        } else {
            self.focus_distance_m
        }
    }

    /// Removes focus point `idx` (matching [`Self::all_focus_points`]). Always retains at least
    /// one active focus point (removing `0` promotes the first extra point if present).
    pub fn remove_focus_point(&mut self, idx: usize) -> bool {
        if idx == 0 {
            if self.extra_focus_points.is_empty() {
                return false;
            }
            let promoted = self.extra_focus_points.remove(0);
            self.focus_uv = promoted.uv;
            self.focus_distance_m = promoted.distance_m;
            true
        } else {
            let extra_idx = idx - 1;
            if extra_idx < self.extra_focus_points.len() {
                self.extra_focus_points.remove(extra_idx);
                true
            } else {
                false
            }
        }
    }

    /// Clears all additional simultaneous focus points, leaving only the primary focus reticle.
    pub fn clear_extra_focus_points(&mut self) {
        self.extra_focus_points.clear();
    }

    /// Replaces the session's metric depth map (e.g. after switching Depth Pro 2 model tier)
    /// and refreshes focus distances under the primary reticle and all extra focus points.
    pub fn update_depth(&mut self, full_depth: DepthMap, using_fallback_depth: bool) {
        self.preview_depth =
            if self.preview_image.width == full_depth.width && self.preview_image.height == full_depth.height {
                full_depth.clone()
            } else {
                full_depth.resize_bilinear(self.preview_image.width, self.preview_image.height)
            };
        self.full_depth = full_depth;
        self.using_fallback_depth = using_fallback_depth;
        self.focus_distance_m =
            self.full_depth.sample_robust_focus_meters(self.focus_uv[0], self.focus_uv[1]).clamp(0.15, 200.0);
        for pt in &mut self.extra_focus_points {
            pt.distance_m = self.full_depth.sample_robust_focus_meters(pt.uv[0], pt.uv[1]).clamp(0.15, 200.0);
        }
    }

    /// Builds `RenderParams` for the GPU renderer at the chosen quality tier, populating
    /// multi-focus planes, perspective projection, aberrations, and optical force fields.
    pub fn build_render_params(&self, quality: BokehQuality) -> RenderParams {
        let source_focal_35mm = self
            .full_photo
            .metadata
            .effective_35mm_focal()
            .unwrap_or(self.full_depth.focal_length_35mm_equiv)
            .clamp(10.0, 400.0);

        let mut params = match self.active_lens() {
            Some(lens) => RenderParams::for_lens(&lens, self.focus_distance_m, self.f_stop, source_focal_35mm),
            None => RenderParams {
                bypass_lens: true,
                focus_distance_m: self.focus_distance_m,
                f_stop: self.f_stop,
                distance_mapping: self.distance_mapping,
                source_focal_35mm,
                emulated_focal_mm: source_focal_35mm,
                ..RenderParams::default()
            },
        };
        params.extra_focus_distances_m =
            self.extra_focus_points.iter().take(MAX_FOCUS_POINTS - 1).map(|p| p.distance_m).collect();
        if let Some(pw) = self.perspective_warp_override.filter(|v| v.is_finite()) {
            params.perspective_warp = pw.clamp(-1.0, 1.0);
        }
        params.distance_mapping = self.distance_mapping;
        params.view_mode = self.view_mode;
        params.character = self.character;
        params.character.bokeh_quality = quality;
        params.output_color_space = self.output_color_space;
        params.realistic_materials = self.realistic_materials;
        params
    }

    /// Top-center instrument header title, e.g. `"PLANAR 50 · f/1.4"` or `"BYPASS · NATIVE"`.
    pub fn header_title(&self) -> String {
        match self.active_lens() {
            Some(lens) => {
                if self.f_stop < 1.0 {
                    format!("{} · f/{:.2}", lens.short_name, self.f_stop)
                } else {
                    format!("{} · f/{:.1}", lens.short_name, self.f_stop)
                }
            }
            None => "BYPASS · NATIVE".to_string(),
        }
    }

    /// Top-center subtitle describing pipeline type (`"RAW LENS EMULATION"` vs `"OPTICAL LENS EMULATION"`).
    pub fn header_subtitle(&self) -> &'static str {
        if self.full_photo.metadata.is_raw { "RAW LENS EMULATION" } else { "OPTICAL LENS EMULATION" }
    }

    /// Compact source EXIF / FOV readout matching the UI lens bar, e.g. `"48mm · f/1.80"`.
    pub fn source_lens_badge(&self) -> String {
        let base = self.full_photo.metadata.summary_badge();
        if base.is_empty() { format!("{:.0}mm · FOV Est.", self.full_depth.focal_length_35mm_equiv) } else { base }
    }
}

fn clamp_aperture_for_mode(f_stop: f32, lens: &LensPrescription, unconstrained: bool) -> f32 {
    let clean = if f_stop.is_finite() { f_stop } else { lens.max_aperture as f32 };
    if unconstrained {
        clean.clamp(0.05, 64.0)
    } else {
        let min_f = (lens.max_aperture as f32).max(0.05);
        let max_f = lens.aperture_stops.last().copied().unwrap_or(16.0).max(min_f);
        clean.clamp(min_f, max_f)
    }
}
