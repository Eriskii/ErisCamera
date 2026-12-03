//! Platform-neutral photo editing session state shared by macOS GUI, CLI, and future Android JNI.

use std::path::PathBuf;

use eriscamera_depth::{DepthMap, DepthModelVariant, DistanceMapping};
use eriscamera_film::{FilmProcessSettings, FilmStock, find_film};
use eriscamera_image::{ColorSpace, DecodedPhoto, ExportMetadata, LinearRgbImage, RawDecodeMode};
use eriscamera_optics::{LensPrescription, find_lens};
use eriscamera_render::{BokehQuality, OpticalCharacterParams, RenderParams, ViewMode};
use serde::{Deserialize, Serialize};

use crate::config::AppConfig;

/// Selects which depth estimation backend should run for a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DepthEngineChoice {
    /// Automatically uses Apple Depth Pro 2 Core ML (on macOS) if the requested variant is
    /// installed, falling back to container-embedded LiDAR/Portrait depth if present, then `Synthetic`.
    #[default]
    Auto,
    /// Explicitly requires Apple Depth Pro 2 Core ML with the specified tier (errors if missing).
    DepthPro2(DepthModelVariant),
    /// Uses container-embedded auxiliary depth/disparity (e.g. Apple iPhone Portrait / LiDAR)
    /// when present, falling back to `Auto` otherwise.
    Embedded,
    /// Deterministic fast synthetic depth map (offline / testing).
    Synthetic,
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
    /// Original file path on disk, if loaded from a file.
    pub source_path: Option<PathBuf>,
    /// Human-readable display name shown in the window header.
    pub display_name: String,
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
    /// RAW decode mode used for this photo (`LinearPassThrough` vs `AppleCalibrated`).
    pub raw_decode_mode: RawDecodeMode,
    /// Subtracts the taking camera's native optical blur from EXIF (`FNumber` + crop factor) in quadrature.
    pub subtract_native_blur: bool,
    /// Neutralizes native taking-lens vignetting & radial distortion from DNG `OpcodeList` before
    /// applying the emulated lens optics.
    pub compensate_taking_lens: bool,
    /// Preserves original EXIF + GPS metadata when exporting.
    pub preserve_exif_on_export: bool,
    /// Active physical film stock id (`None` = digital sensor / no film emulation).
    pub selected_film_id: Option<String>,
    /// Optional live-edited or custom/imported film stock overriding built-in catalog lookup.
    pub active_film_override: Option<FilmStock>,
    /// Physical photochemical film processing, format, push/pull, halation, and grain controls.
    pub film_settings: FilmProcessSettings,
}

impl PhotoSession {
    /// Constructs a session initialized from user config and computed depth.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        photo_id: u64,
        source_path: Option<PathBuf>,
        display_name: String,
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

        let focus_uv = [0.50, 0.50];
        let sampled_center_m = full_depth.sample_robust_focus_meters(focus_uv[0], focus_uv[1]);
        // Auto-initialize focus distance from EXIF `SubjectDistance` when it lies plausibly inside
        // the scene's depth bounds; otherwise use robust center depth.
        let focus_distance_m = full_photo
            .metadata
            .subject_distance_m
            .filter(|&d| {
                d.is_finite() && d >= (full_depth.min_m * 0.85).max(0.15) && d <= (full_depth.max_m * 1.15).min(200.0)
            })
            .unwrap_or(sampled_center_m);

        let selected_lens_id = config.default_lens_id.clone().filter(|id| find_lens(id).is_some());
        let f_stop = match selected_lens_id.as_deref().and_then(find_lens) {
            Some(lens) => clamp_aperture_for_mode(config.default_aperture, &lens, lens.allow_unconstrained_aperture),
            None => config.default_aperture.max(1.4),
        };

        let selected_film_id = config.default_film_id.clone().filter(|id| find_film(id).is_some());
        let mut film_settings = config.film_settings;
        if film_settings.shutter_time_s.is_none() {
            film_settings.shutter_time_s = full_photo.metadata.exposure_time_s;
        }

        Self {
            photo_id,
            source_path,
            display_name,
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
            raw_decode_mode: config.raw_decode_mode,
            subtract_native_blur: config.subtract_native_blur,
            compensate_taking_lens: config.compensate_taking_lens,
            preserve_exif_on_export: config.preserve_exif_on_export,
            selected_film_id,
            active_film_override: None,
            film_settings,
        }
    }

    /// Returns the active [`FilmStock`], or `None` when film emulation is disabled.
    ///
    /// Prefers `active_film_override` (used by live Film Lab edits and custom `.erisfilm` presets),
    /// otherwise resolves `selected_film_id` from the built-in classic + exotic film catalogs.
    pub fn active_film(&self) -> Option<FilmStock> {
        self.active_film_override.clone().or_else(|| self.selected_film_id.as_deref().and_then(find_film))
    }

    /// Selects a built-in film stock by id or alias (`None` disables film emulation), clearing any override.
    pub fn select_film(&mut self, film_id: Option<&str>) -> bool {
        match film_id {
            None => {
                self.selected_film_id = None;
                self.active_film_override = None;
                true
            }
            Some(id) => {
                if let Some(stock) = find_film(id) {
                    self.selected_film_id = Some(stock.id);
                    self.active_film_override = None;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Activates an explicit [`FilmStock`] (custom, imported, or live-edited in the Film Lab).
    pub fn select_film_stock(&mut self, stock: FilmStock) {
        self.selected_film_id = Some(stock.id.clone());
        self.active_film_override = Some(stock);
    }

    /// Compact summary of the active film stock, format, and push/pull (e.g. `"Portra 400 · 35mm · +1 EV"`).
    pub fn film_summary_label(&self) -> Option<String> {
        let stock = self.active_film()?;
        let fmt = self.film_settings.format.short_label();
        let push = self.film_settings.push_pull_stops;
        let remjet = if self.film_settings.strip_remjet { " · No Remjet" } else { "" };
        if push.abs() >= 0.05 {
            Some(format!("{} · {fmt} · {push:+.1} EV{remjet}", stock.short_name))
        } else {
            Some(format!("{} · {fmt}{remjet}", stock.short_name))
        }
    }

    /// Builds an [`ExportMetadata`] bundle carrying original EXIF/GPS tags plus an `ImageDescription`
    /// recording the emulated lens & film stock.
    pub fn export_metadata(&self) -> ExportMetadata {
        let mut note_parts = Vec::new();
        if let Some(lens) = self.active_lens() {
            let f_str =
                if self.f_stop < 1.0 { format!("f/{:.2}", self.f_stop) } else { format!("f/{:.1}", self.f_stop) };
            note_parts.push(format!("{} @ {f_str}", lens.full_name));
        }
        if let Some(film_label) = self.film_summary_label() {
            note_parts.push(film_label);
        }
        let note = if note_parts.is_empty() {
            None
        } else {
            Some(format!("Emulated via ErisCamera: {}", note_parts.join(" on ")))
        };
        let mut meta = ExportMetadata::from_source(self.full_photo.metadata.clone(), self.source_path.clone(), note);
        meta.preserve_exif = self.preserve_exif_on_export;
        meta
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

    /// Resets the primary focus reticle back to center frame.
    pub fn reset_focus(&mut self) -> f32 {
        self.set_focus_uv(0.50, 0.50)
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

        // Wire EXIF camera aperture, sensor crop factor, DNG taking-lens opcodes, exposure
        // telemetry, and film emulation enable flag directly into the GPU renderer.
        let md = &self.full_photo.metadata;
        params.source_f_number = md.f_number.unwrap_or(0.0);
        params.source_crop_factor = md.effective_crop_factor().unwrap_or(0.0);
        params.subtract_native_blur = self.subtract_native_blur;
        params.compensate_taking_lens = self.compensate_taking_lens;
        if let Some(corr) = md.native_lens_correction.as_ref() {
            params.native_vignette_k = [corr.vignette_k[0], corr.vignette_k[1], corr.vignette_k[2], corr.vignette_k[3]];
            params.native_distortion_k = corr.distortion_k;
        }
        params.capture_ev100 = md.ev100().unwrap_or(0.0);
        params.capture_iso = md.iso.unwrap_or(0);
        params.capture_shutter_s = md.exposure_time_s.unwrap_or(0.0);
        params.film_enabled = self.active_film().is_some();
        params
    }

    /// Top-center instrument header title, e.g. `"PLANAR 50 · f/1.4"` or `"PLANAR 50 · f/1.4 · PORTRA 400"`.
    pub fn header_title(&self) -> String {
        let lens_part = match self.active_lens() {
            Some(lens) => {
                if self.f_stop < 1.0 {
                    format!("{} · f/{:.2}", lens.short_name, self.f_stop)
                } else {
                    format!("{} · f/{:.1}", lens.short_name, self.f_stop)
                }
            }
            None => "BYPASS · NATIVE".to_string(),
        };
        if let Some(film) = self.active_film() {
            format!("{lens_part} · {}", film.short_name.to_ascii_uppercase())
        } else {
            lens_part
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
