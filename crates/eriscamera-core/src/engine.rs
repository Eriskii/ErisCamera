//! High-level ErisCamera orchestration engine shared across GUI, CLI, and future Android JNI.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use eriscamera_depth::{
    DepthEstimator, DepthMap, DepthModelVariant, DepthRequest, DepthResolution, ModelComponent, ModelRegistry,
    SyntheticDepthEstimator, depth_map_from_embedded,
};
use eriscamera_film::{
    DEFAULT_LUT_SIZE, FilmError, FilmGpuPackage, FilmStock, LIVE_LUT_SIZE, builtin_films,
    compute_package_hash_with_lut_size, exotic_films, load_erisfilm, save_erisfilm,
};
use eriscamera_image::{
    ColorSpace, DecodeOptions, EmbeddedDepthData, ExportFormat, LinearRgbImage, PhotoMetadata, ToneMapCurve,
    export_image_with_metadata, export_rgba8_display_with_metadata, load_photo,
};
use eriscamera_optics::{
    LensPrescription, LensPsfAtlas, OpticsError, PsfAtlasConfig, SpectralTarget, builtin_lenses, exotic_lenses,
};
use eriscamera_render::{BokehQuality, OpticalRenderer, RenderTiming, RenderedOutput, ViewMode};

use crate::banner::{prepend_banner_linear, prepend_banner_rgba8, render_lens_and_film_banner_rgba8};
use crate::config::{AppConfig, custom_films_dir, custom_lenses_dir};
use crate::error::CoreError;
use crate::psf_cache::PsfAtlasCache;
use crate::session::{DepthEngineChoice, PhotoSession};

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedBannerKey {
    lens_id: Option<String>,
    lens_title: String,
    lens_hash: u64,
    film_note: Option<String>,
    f_stop_centis: i32,
    focus_centis: i32,
    width: u32,
    height: u32,
}

static NEXT_PHOTO_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a globally unique photo identifier for GPU texture upload caching.
pub fn next_photo_id() -> u64 {
    NEXT_PHOTO_ID.fetch_add(1, Ordering::Relaxed)
}

/// Platform-neutral engine owning configuration, lens catalog, Depth Pro 2 registry, and PSF cache.
#[derive(Debug)]
pub struct ErisCameraEngine {
    pub config: AppConfig,
    pub registry: ModelRegistry,
    pub psf_cache: PsfAtlasCache,
    lenses: Vec<LensPrescription>,
    exotic_lenses: Vec<LensPrescription>,
    custom_lenses: Vec<LensPrescription>,
    custom_lenses_dir: PathBuf,
    films: Vec<FilmStock>,
    exotic_films: Vec<FilmStock>,
    custom_films: Vec<FilmStock>,
    custom_films_dir: PathBuf,
    cached_banner: Option<(CachedBannerKey, u32, Vec<u8>)>,
    cached_film_pkg: Option<(u64, Arc<FilmGpuPackage>)>,
}

impl Default for ErisCameraEngine {
    fn default() -> Self {
        Self::new(AppConfig::load_or_default())
    }
}

impl ErisCameraEngine {
    /// Creates an engine with the provided configuration and default platform paths, loading any
    /// user-saved `.erislens` & `.erisfilm` files from disk.
    pub fn new(config: AppConfig) -> Self {
        let lenses_dir = custom_lenses_dir();
        let custom_lenses = load_custom_lenses_from_dir(&lenses_dir);
        let films_dir = custom_films_dir();
        let custom_films = load_custom_films_from_dir(&films_dir);
        Self {
            config,
            registry: ModelRegistry::default(),
            psf_cache: PsfAtlasCache::default(),
            lenses: builtin_lenses(),
            exotic_lenses: exotic_lenses(),
            custom_lenses,
            custom_lenses_dir: lenses_dir,
            films: builtin_films(),
            exotic_films: exotic_films(),
            custom_films,
            custom_films_dir: films_dir,
            cached_banner: None,
            cached_film_pkg: None,
        }
    }

    /// Creates an engine with custom model and PSF cache directories (ideal for tests and Android).
    pub fn with_dirs(config: AppConfig, registry: ModelRegistry, psf_cache: PsfAtlasCache) -> Self {
        let lenses_dir =
            psf_cache.disk_dir().and_then(Path::parent).map(|p| p.join("lenses")).unwrap_or_else(custom_lenses_dir);
        let custom_lenses = load_custom_lenses_from_dir(&lenses_dir);
        let films_dir =
            psf_cache.disk_dir().and_then(Path::parent).map(|p| p.join("films")).unwrap_or_else(custom_films_dir);
        let custom_films = load_custom_films_from_dir(&films_dir);
        Self {
            config,
            registry,
            psf_cache,
            lenses: builtin_lenses(),
            exotic_lenses: exotic_lenses(),
            custom_lenses,
            custom_lenses_dir: lenses_dir,
            films: builtin_films(),
            exotic_films: exotic_films(),
            custom_films,
            custom_films_dir: films_dir,
            cached_banner: None,
            cached_film_pkg: None,
        }
    }

    /// Overrides the directory used for custom `.erislens` persistence and reloads custom lenses from it.
    pub fn with_custom_lenses_dir(mut self, dir: PathBuf) -> Self {
        self.custom_lenses = load_custom_lenses_from_dir(&dir);
        self.custom_lenses_dir = dir;
        self
    }

    /// Returns the on-disk directory where custom `.erislens` files are stored.
    pub fn custom_lenses_dir(&self) -> &Path {
        &self.custom_lenses_dir
    }

    /// Returns the built-in classic optical lens catalog.
    pub fn lenses(&self) -> &[LensPrescription] {
        &self.lenses
    }

    /// Returns the built-in Optical Lab exotic/experimental lens presets.
    pub fn exotic_lenses(&self) -> &[LensPrescription] {
        &self.exotic_lenses
    }

    /// Returns user-saved and imported custom `.erislens` prescriptions.
    pub fn custom_lenses(&self) -> &[LensPrescription] {
        &self.custom_lenses
    }

    /// Returns all available lenses in display order: classic + exotic + custom.
    pub fn all_lenses(&self) -> Vec<LensPrescription> {
        let mut all = Vec::with_capacity(self.lenses.len() + self.exotic_lenses.len() + self.custom_lenses.len());
        all.extend(self.lenses.iter().cloned());
        all.extend(self.exotic_lenses.iter().cloned());
        all.extend(self.custom_lenses.iter().cloned());
        all
    }

    /// Finds a built-in classic lens prescription by id.
    pub fn find_lens(&self, id: &str) -> Option<&LensPrescription> {
        self.lenses.iter().find(|l| l.id == id)
    }

    /// Finds any lens prescription by id, searching custom lenses first (so saved overrides win),
    /// then built-in classic lenses, then built-in exotic lenses.
    pub fn find_any_lens(&self, id: &str) -> Option<LensPrescription> {
        self.custom_lenses
            .iter()
            .find(|l| l.id == id)
            .or_else(|| self.lenses.iter().find(|l| l.id == id))
            .or_else(|| self.exotic_lenses.iter().find(|l| l.id == id))
            .cloned()
    }

    /// Selects any lens by id (custom, classic, exotic, or `None` for Bypass) on `session`.
    pub fn select_lens_for_session(&self, session: &mut PhotoSession, lens_id: Option<&str>) -> bool {
        match lens_id {
            None => session.select_lens(None),
            Some(id) => {
                if let Some(custom) = self.custom_lenses.iter().find(|l| l.id == id) {
                    session.select_lens_prescription(custom.clone());
                    true
                } else {
                    session.select_lens(Some(id))
                }
            }
        }
    }

    /// Saves a custom or edited lens prescription as `.erislens` JSON inside [`Self::custom_lenses_dir`]
    /// and updates the in-memory custom lens library.
    pub fn save_custom_lens(&mut self, mut lens: LensPrescription) -> Result<PathBuf, CoreError> {
        if lens.id.trim().is_empty() {
            return Err(CoreError::Optics(OpticsError::InvalidConfig(
                "lens prescription id must not be empty".to_string(),
            )));
        }
        lens.recompute_element_counts();
        let filename = format!("{}.erislens", sanitize_lens_filename(&lens.id));
        let path = self.custom_lenses_dir.join(filename);
        lens.save_erislens(&path)?;
        if let Some(existing) = self.custom_lenses.iter_mut().find(|l| l.id == lens.id) {
            *existing = lens;
        } else {
            self.custom_lenses.push(lens);
        }
        Ok(path)
    }

    /// Imports an external optical lens file (`.zmx`, `.dat`, `.txt`, `.erislens`, or `.json`),
    /// persists it as `.erislens` inside [`Self::custom_lenses_dir`], and adds it to the in-memory
    /// custom lens library.
    pub fn import_lens_file(&mut self, path: &Path) -> Result<LensPrescription, CoreError> {
        let lens = eriscamera_optics::import_lens_from_path(path)?;
        self.save_custom_lens(lens.clone())?;
        Ok(lens)
    }

    /// Exports `lens` as a versioned `.erislens` JSON file to `path`.
    pub fn export_lens_file(&self, lens: &LensPrescription, path: &Path) -> Result<(), CoreError> {
        lens.save_erislens(path)?;
        Ok(())
    }

    /// Deletes a custom lens by `id` from memory and removes its file(s) from [`Self::custom_lenses_dir`].
    /// Returns `true` if a matching custom lens was found and deleted.
    pub fn delete_custom_lens(&mut self, id: &str) -> Result<bool, CoreError> {
        let before = self.custom_lenses.len();
        self.custom_lenses.retain(|l| l.id != id);
        let mut removed = self.custom_lenses.len() < before;

        let canonical_path = self.custom_lenses_dir.join(format!("{}.erislens", sanitize_lens_filename(id)));
        if canonical_path.exists() {
            fs::remove_file(&canonical_path)?;
            removed = true;
        }

        // Also clean up any `.erislens` / `.json` file whose internal lens.id matches `id`.
        if let Ok(entries) = fs::read_dir(&self.custom_lenses_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if is_lens_file(&p)
                    && let Ok(loaded) = LensPrescription::load_erislens(&p)
                    && loaded.id == id
                {
                    let _ = fs::remove_file(&p);
                    removed = true;
                }
            }
        }

        Ok(removed)
    }

    /// Returns the built-in photographic film stock catalog (16 calibrated emulsions).
    pub fn films(&self) -> &[FilmStock] {
        &self.films
    }

    /// Returns the built-in experimental / historical Film Lab presets (8 wild emulsions).
    pub fn exotic_films(&self) -> &[FilmStock] {
        &self.exotic_films
    }

    /// Returns user-saved and imported custom `.erisfilm` stock presets.
    pub fn custom_films(&self) -> &[FilmStock] {
        &self.custom_films
    }

    /// Returns all available film stocks in display order: classic + exotic + custom.
    pub fn all_films(&self) -> Vec<FilmStock> {
        let mut all = Vec::with_capacity(self.films.len() + self.exotic_films.len() + self.custom_films.len());
        all.extend(self.films.iter().cloned());
        all.extend(self.exotic_films.iter().cloned());
        all.extend(self.custom_films.iter().cloned());
        all
    }

    /// Finds any film stock by id, searching custom films first, then classic, then exotic presets.
    pub fn find_any_film(&self, id: &str) -> Option<FilmStock> {
        self.custom_films
            .iter()
            .find(|f| f.id == id)
            .or_else(|| self.films.iter().find(|f| f.id == id))
            .or_else(|| self.exotic_films.iter().find(|f| f.id == id))
            .cloned()
            .or_else(|| eriscamera_film::find_film(id))
    }

    /// Selects any film stock by id (custom, classic, exotic, or `None` for Digital) on `session`.
    pub fn select_film_for_session(&self, session: &mut PhotoSession, film_id: Option<&str>) -> bool {
        match film_id {
            None => session.select_film(None),
            Some(id) => {
                if let Some(custom) = self.custom_films.iter().find(|f| f.id == id) {
                    session.select_film_stock(custom.clone());
                    true
                } else {
                    session.select_film(Some(id))
                }
            }
        }
    }

    /// Saves a custom or edited film stock as `.erisfilm` JSON inside `custom_films_dir` and updates
    /// the in-memory custom film library.
    pub fn save_custom_film(&mut self, stock: FilmStock) -> Result<PathBuf, CoreError> {
        if stock.id.trim().is_empty() {
            return Err(CoreError::Film(FilmError::InvalidConfig("film stock id must not be empty".to_string())));
        }
        fs::create_dir_all(&self.custom_films_dir)?;
        let filename = format!("{}.erisfilm", sanitize_lens_filename(&stock.id));
        let path = self.custom_films_dir.join(filename);
        save_erisfilm(&stock, &path)?;
        if let Some(existing) = self.custom_films.iter_mut().find(|f| f.id == stock.id) {
            *existing = stock;
        } else {
            self.custom_films.push(stock);
        }
        Ok(path)
    }

    /// Imports an `.erisfilm` JSON file, persists it in the user's film library, and returns it.
    pub fn import_film_file(&mut self, path: &Path) -> Result<FilmStock, CoreError> {
        let stock = load_erisfilm(path)?;
        self.save_custom_film(stock.clone())?;
        Ok(stock)
    }

    /// Exports `stock` as a versioned `.erisfilm` JSON file to `path`.
    pub fn export_film_file(&self, stock: &FilmStock, path: &Path) -> Result<(), CoreError> {
        save_erisfilm(stock, path)?;
        Ok(())
    }

    /// Returns (or builds & caches) the GPU film package for `session`'s active film stock and
    /// processing settings, or `None` when film emulation is disabled.
    pub fn film_package_for_session(&mut self, session: &PhotoSession) -> Option<Arc<FilmGpuPackage>> {
        self.film_package_for_session_live(session, false)
    }

    /// Returns a GPU film package for `session`, using the fast `17^3` live-drag LUT (~2 ms) when
    /// `fast_live == true` or full `33^3` quality otherwise.
    pub fn film_package_for_session_live(
        &mut self,
        session: &PhotoSession,
        fast_live: bool,
    ) -> Option<Arc<FilmGpuPackage>> {
        let stock = session.active_film()?;
        let lut_size = if fast_live { LIVE_LUT_SIZE } else { DEFAULT_LUT_SIZE };
        let hash = compute_package_hash_with_lut_size(&stock, &session.film_settings, lut_size);
        if let Some((cached_hash, pkg)) = &self.cached_film_pkg
            && *cached_hash == hash
        {
            return Some(Arc::clone(pkg));
        }
        let pkg = Arc::new(if fast_live {
            FilmGpuPackage::build_live(&stock, &session.film_settings)
        } else {
            FilmGpuPackage::build(&stock, &session.film_settings)
        });
        self.cached_film_pkg = Some((hash, Arc::clone(&pkg)));
        Some(pkg)
    }

    /// Loads a photo from disk, estimates metric depth, and returns a ready `PhotoSession`.
    pub fn load_photo_session(
        &mut self,
        path: &Path,
        depth_choice: DepthEngineChoice,
    ) -> Result<PhotoSession, CoreError> {
        let decode_opts = DecodeOptions {
            target_color_space: self.config.output_color_space,
            sdr_highlight_expansion: self.config.sdr_highlight_expansion,
            exposure_bias_ev: 0.0,
            raw_decode_mode: self.config.raw_decode_mode,
        };
        let photo = load_photo(path, &decode_opts)?;
        let (depth, using_fallback) = estimate_depth_for_image_with_embedded(
            &self.registry,
            &photo.image,
            &photo.metadata,
            photo.embedded_depth.as_ref(),
            depth_choice,
            self.config.depth_model,
            self.config.depth_resolution,
        )?;
        let display_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("Untitled Photo").to_string();

        let mut session = PhotoSession::new(
            next_photo_id(),
            Some(path.to_path_buf()),
            display_name,
            photo,
            depth,
            using_fallback,
            &self.config,
        );
        if let Some(default_id) = self.config.default_lens_id.as_deref()
            && let Some(custom) = self.custom_lenses.iter().find(|l| l.id == default_id)
        {
            session.select_lens_prescription(custom.clone());
        }
        if let Some(default_film) = self.config.default_film_id.as_deref()
            && let Some(custom) = self.custom_films.iter().find(|f| f.id == default_film)
        {
            session.select_film_stock(custom.clone());
        }
        Ok(session)
    }

    /// Recomputes the depth map for an existing session (e.g. after downloading Depth Pro 2
    /// or switching to embedded LiDAR/Portrait depth).
    pub fn recompute_depth(
        &mut self,
        session: &mut PhotoSession,
        depth_choice: DepthEngineChoice,
    ) -> Result<(), CoreError> {
        let (depth, using_fallback) = estimate_depth_for_image_with_embedded(
            &self.registry,
            &session.full_photo.image,
            &session.full_photo.metadata,
            session.full_photo.embedded_depth.as_ref(),
            depth_choice,
            self.config.depth_model,
            self.config.depth_resolution,
        )?;
        session.update_depth(depth, using_fallback);
        Ok(())
    }

    /// Returns (or generates & caches) the ray-traced polychromatic PSF atlas for the active lens.
    pub fn atlas_for_session(&mut self, session: &PhotoSession, high_quality: bool) -> Option<Arc<LensPsfAtlas>> {
        let lens = session.active_lens()?;
        let config =
            psf_config_for_with_materials(session.output_color_space, high_quality, session.realistic_materials);
        Some(self.psf_cache.get_or_build(&lens, session.f_stop, session.focus_distance_m, &config))
    }

    /// Returns a fast RAM-only PSF atlas when `fast_live` is `true` (optimized for ~15–25ms
    /// real-time Lens Lab slider dragging without writing temporary mid-drag states to disk),
    /// or falls back to the standard cached atlas when `fast_live` is `false`.
    pub fn atlas_for_session_live(&mut self, session: &PhotoSession, fast_live: bool) -> Option<Arc<LensPsfAtlas>> {
        if !fast_live {
            return self.atlas_for_session(session, false);
        }
        let lens = session.active_lens()?;
        let config = psf_config_live(session.output_color_space, session.realistic_materials);
        Some(self.psf_cache.get_or_build_live(&lens, session.f_stop, session.focus_distance_m, &config))
    }

    /// Uploads the session photo + PSF atlas to `renderer` and renders into GPU texture (zero CPU
    /// readback, ideal for interactive macOS/Android viewports).
    pub fn render_session_to_texture(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        full_res: bool,
    ) -> Result<RenderTiming, CoreError> {
        let quality = if full_res { BokehQuality::Export } else { BokehQuality::Interactive };
        self.prepare_renderer_for_session(renderer, session, full_res)?;
        let (img_w, img_h) = if full_res {
            (session.full_photo.image.width, session.full_photo.image.height)
        } else {
            (session.preview_image.width, session.preview_image.height)
        };
        self.sync_renderer_banner(renderer, session, img_w, img_h)?;
        let params = session.build_render_params(quality);
        Ok(renderer.render_to_texture(&params)?)
    }

    /// Interactive live-editing render path using [`Self::atlas_for_session_live`] when `fast_live`
    /// is enabled (avoids disk writes and uses a snappy RAM-only PSF atlas during slider drags).
    pub fn render_session_to_texture_live(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        fast_live: bool,
    ) -> Result<RenderTiming, CoreError> {
        let upload_id = session.photo_id.wrapping_mul(2);
        renderer.upload_photo(upload_id, &session.preview_image, &session.preview_depth)?;
        if let Some(atlas) = self.atlas_for_session_live(session, fast_live) {
            renderer.upload_psf_atlas(&atlas)?;
        }
        let film_pkg = self.film_package_for_session_live(session, fast_live);
        renderer.upload_film_package(film_pkg.as_deref());
        self.sync_renderer_banner(renderer, session, session.preview_image.width, session.preview_image.height)?;
        let params = session.build_render_params(BokehQuality::Interactive);
        Ok(renderer.render_to_texture(&params)?)
    }

    fn sync_renderer_banner(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        width: u32,
        height: u32,
    ) -> Result<(), CoreError> {
        if !session.show_lens_banner || width == 0 || height == 0 {
            if renderer.top_banner_height() != 0 {
                renderer.set_top_banner(None)?;
            }
            return Ok(());
        }

        let active_lens = session.active_lens();
        let film_note = session.film_summary_label();
        let key = CachedBannerKey {
            lens_id: active_lens.as_ref().map(|l| l.id.clone()),
            lens_title: active_lens.as_ref().map_or_else(|| "Bypass".to_string(), |l| l.full_name.clone()),
            lens_hash: active_lens.as_ref().map_or(0, |l| l.geometry_hash()),
            film_note: film_note.clone(),
            f_stop_centis: (session.f_stop * 100.0).round() as i32,
            focus_centis: (session.focus_distance_m * 100.0).round() as i32,
            width,
            height,
        };

        let cache_hit = self.cached_banner.as_ref().is_some_and(|(k, _, _)| *k == key);
        if !cache_hit {
            let (banner_h, rgba) = render_lens_and_film_banner_rgba8(
                active_lens.as_ref(),
                film_note.as_deref(),
                session.f_stop,
                session.focus_distance_m,
                width,
                height,
            );
            self.cached_banner = Some((key, banner_h, rgba));
        }

        if let Some((_, banner_h, ref rgba)) = self.cached_banner {
            renderer.set_top_banner(Some((width, banner_h, rgba)))?;
        }
        Ok(())
    }

    /// Renders the session on GPU and reads back linear HDR + display RGBA8 buffers.
    pub fn render_session_readback(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        full_res: bool,
    ) -> Result<RenderedOutput, CoreError> {
        let quality = if full_res { BokehQuality::Export } else { BokehQuality::Interactive };
        self.prepare_renderer_for_session(renderer, session, full_res)?;
        let params = session.build_render_params(quality);
        Ok(renderer.render_readback(&params)?)
    }

    /// Renders the session on GPU in optical-only unclipped linear pass-through mode
    /// (`linear_passthrough = true`), skipping display tone mapping, SDR grain, and film LUT,
    /// ready for Linear DNG or 32-bit float HDR TIFF export.
    pub fn render_session_linear_passthrough_readback(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        full_res: bool,
    ) -> Result<RenderedOutput, CoreError> {
        let quality = if full_res { BokehQuality::Export } else { BokehQuality::Interactive };
        self.prepare_renderer_for_session(renderer, session, full_res)?;
        let mut params = session.build_render_params(quality);
        params.linear_passthrough = true;
        Ok(renderer.render_readback(&params)?)
    }

    /// Renders the session at full native resolution and exports to disk (`Linear DNG 16/32f`,
    /// `TIFF 32f`, `TIFF 16`, `PNG 8/16`, `JPEG`, `HEIC`) with full EXIF/GPS passthrough.
    ///
    /// Linear RAW formats (`Dng16`, `DngFloat32`, `Tiff32Float`) automatically execute an
    /// optical-only unclipped scene-referred linear GPU pass (`linear_passthrough = true`),
    /// skipping display tone mapping, gamma, and SDR grain so downstream RAW editors receive
    /// full unclipped sensor headroom.
    pub fn export_session(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        output_path: &Path,
        format: ExportFormat,
    ) -> Result<RenderTiming, CoreError> {
        let export_meta = session.export_metadata();

        if format.is_linear_raw() {
            self.prepare_renderer_for_session(renderer, session, true)?;
            let mut params = session.build_render_params(BokehQuality::Export);
            params.linear_passthrough = true;
            let rendered = renderer.render_readback(&params)?;
            export_image_with_metadata(
                output_path,
                &rendered.linear,
                format,
                ToneMapCurve::None,
                0.0,
                session.output_color_space,
                Some(&export_meta),
            )?;
            return Ok(rendered.timing);
        }

        let rendered = self.render_session_readback(renderer, session, true)?;
        let banner = if session.show_lens_banner {
            let active_lens = session.active_lens();
            let film_note = session.film_summary_label();
            Some(render_lens_and_film_banner_rgba8(
                active_lens.as_ref(),
                film_note.as_deref(),
                session.f_stop,
                session.focus_distance_m,
                rendered.linear.width,
                rendered.linear.height,
            ))
        } else {
            None
        };

        match format {
            ExportFormat::Jpeg { .. } | ExportFormat::Heic { .. } | ExportFormat::Png8 => {
                if let Some((banner_h, banner_rgba)) = banner {
                    let combined = prepend_banner_rgba8(
                        &banner_rgba,
                        banner_h,
                        &rendered.srgb_rgba8,
                        rendered.linear.width,
                        rendered.linear.height,
                    );
                    export_rgba8_display_with_metadata(
                        output_path,
                        rendered.linear.width,
                        rendered.linear.height + banner_h,
                        &combined,
                        format,
                        session.output_color_space,
                        Some(&export_meta),
                    )?;
                } else {
                    export_rgba8_display_with_metadata(
                        output_path,
                        rendered.linear.width,
                        rendered.linear.height,
                        &rendered.srgb_rgba8,
                        format,
                        session.output_color_space,
                        Some(&export_meta),
                    )?;
                }
            }
            ExportFormat::Png16 | ExportFormat::Tiff16 => {
                let (curve, rolloff) = match session.view_mode {
                    ViewMode::DepthHeatmap => (ToneMapCurve::None, 0.0),
                    ViewMode::Bypass => (ToneMapCurve::Natural, 1.0),
                    _ if session.active_film().is_some() => (ToneMapCurve::Natural, 1.0),
                    _ if session.active_lens().is_none() => (ToneMapCurve::Natural, 1.0),
                    _ => (session.character.tonemap_curve, session.character.highlight_rolloff),
                };
                if let Some((banner_h, banner_rgba)) = banner {
                    let combined = prepend_banner_linear(&banner_rgba, banner_h, &rendered.linear);
                    export_image_with_metadata(
                        output_path,
                        &combined,
                        format,
                        curve,
                        rolloff,
                        session.output_color_space,
                        Some(&export_meta),
                    )?;
                } else {
                    export_image_with_metadata(
                        output_path,
                        &rendered.linear,
                        format,
                        curve,
                        rolloff,
                        session.output_color_space,
                        Some(&export_meta),
                    )?;
                }
            }
            ExportFormat::Tiff32Float | ExportFormat::Dng16 | ExportFormat::DngFloat32 => {
                unreachable!("handled by is_linear_raw branch")
            }
        }
        Ok(rendered.timing)
    }

    fn prepare_renderer_for_session(
        &mut self,
        renderer: &mut OpticalRenderer,
        session: &PhotoSession,
        full_res: bool,
    ) -> Result<(), CoreError> {
        let upload_id = if full_res { session.photo_id.wrapping_mul(2) | 1 } else { session.photo_id.wrapping_mul(2) };
        let (image, depth) = if full_res {
            (&session.full_photo.image, &session.full_depth)
        } else {
            (&session.preview_image, &session.preview_depth)
        };
        renderer.upload_photo(upload_id, image, depth)?;
        if let Some(atlas) = self.atlas_for_session(session, full_res) {
            renderer.upload_psf_atlas(&atlas)?;
        }
        let film_pkg = self.film_package_for_session(session);
        renderer.upload_film_package(film_pkg.as_deref());
        Ok(())
    }
}

/// Builds a `PsfAtlasConfig` matching the target color gamut and quality tier with realistic
/// material optics enabled (`realistic_materials = true`).
pub fn psf_config_for(color_space: ColorSpace, high_quality: bool) -> PsfAtlasConfig {
    psf_config_for_with_materials(color_space, high_quality, true)
}

/// Builds a `PsfAtlasConfig` matching the target color gamut, quality tier, and physical
/// material optics toggle (`realistic_materials`).
pub fn psf_config_for_with_materials(
    color_space: ColorSpace,
    high_quality: bool,
    realistic_materials: bool,
) -> PsfAtlasConfig {
    PsfAtlasConfig {
        kernel_size: 33,
        num_fields: 8,
        num_defocus: 11,
        rays_per_wavelength: if high_quality { 6144 } else { 3072 },
        spectral_target: match color_space {
            ColorSpace::LinearDisplayP3 => SpectralTarget::LinearDisplayP3,
            ColorSpace::LinearSrgb => SpectralTarget::LinearSrgb,
        },
        realistic_materials,
    }
}

/// Builds a snappy `PsfAtlasConfig` for interactive live Lens Editor drags (~15–25ms).
fn psf_config_live(color_space: ColorSpace, realistic_materials: bool) -> PsfAtlasConfig {
    PsfAtlasConfig {
        kernel_size: 27,
        num_fields: 6,
        num_defocus: 9,
        rays_per_wavelength: 1024,
        spectral_target: match color_space {
            ColorSpace::LinearDisplayP3 => SpectralTarget::LinearDisplayP3,
            ColorSpace::LinearSrgb => SpectralTarget::LinearSrgb,
        },
        realistic_materials,
    }
}

fn is_lens_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("erislens") || ext.eq_ignore_ascii_case("json"))
}

fn sanitize_lens_filename(id: &str) -> String {
    let cleaned: String =
        id.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if cleaned.is_empty() { "custom-lens".to_string() } else { cleaned }
}

fn load_custom_lenses_from_dir(dir: &Path) -> Vec<LensPrescription> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| is_lens_file(p)).collect();
    paths.sort();

    let mut lenses: Vec<LensPrescription> = Vec::new();
    for path in paths {
        match LensPrescription::load_erislens(&path) {
            Ok(lens) => {
                if let Some(existing) = lenses.iter_mut().find(|l| l.id == lens.id) {
                    *existing = lens;
                } else {
                    lenses.push(lens);
                }
            }
            Err(err) => {
                eprintln!("ErisCamera: skipping invalid custom lens at {}: {err}", path.display());
            }
        }
    }
    lenses
}

fn is_film_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("erisfilm") || ext.eq_ignore_ascii_case("json"))
}

fn load_custom_films_from_dir(dir: &Path) -> Vec<FilmStock> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| is_film_file(p)).collect();
    paths.sort();

    let mut films: Vec<FilmStock> = Vec::new();
    for path in paths {
        match load_erisfilm(&path) {
            Ok(stock) => {
                if let Some(existing) = films.iter_mut().find(|f| f.id == stock.id) {
                    *existing = stock;
                } else {
                    films.push(stock);
                }
            }
            Err(err) => {
                eprintln!("ErisCamera: skipping invalid custom film at {}: {err}", path.display());
            }
        }
    }
    films
}

/// Runs depth estimation cleanly on any thread (usable from async GUI workers without holding a
/// mutable borrow on `ErisCameraEngine`).
///
/// Returns `(DepthMap, using_fallback_depth)`.
pub fn estimate_depth_for_image(
    registry: &ModelRegistry,
    image: &LinearRgbImage,
    metadata: &PhotoMetadata,
    choice: DepthEngineChoice,
    preferred_variant: DepthModelVariant,
    resolution: DepthResolution,
) -> Result<(DepthMap, bool), CoreError> {
    estimate_depth_for_image_with_embedded(registry, image, metadata, None, choice, preferred_variant, resolution)
}

/// Runs depth estimation cleanly on any thread, additionally supporting container-embedded
/// auxiliary LiDAR / Portrait depth maps (`EmbeddedDepthData`).
///
/// Returns `(DepthMap, using_fallback_depth)`.
pub fn estimate_depth_for_image_with_embedded(
    registry: &ModelRegistry,
    image: &LinearRgbImage,
    metadata: &PhotoMetadata,
    embedded_depth: Option<&EmbeddedDepthData>,
    choice: DepthEngineChoice,
    preferred_variant: DepthModelVariant,
    resolution: DepthResolution,
) -> Result<(DepthMap, bool), CoreError> {
    let f_px_hint = metadata.focal_length_px(image.width, image.height);
    let request = DepthRequest { f_px_hint, resolution, guided_upsample: true };

    match choice {
        DepthEngineChoice::Synthetic => {
            let mut est = SyntheticDepthEstimator::new();
            Ok((est.estimate(image, &request)?, true))
        }
        DepthEngineChoice::Embedded => {
            if let Some(emb) = embedded_depth {
                return Ok((depth_map_from_embedded(emb, image, f_px_hint, true)?, false));
            }
            // Fall back cleanly to Auto if the photo has no embedded depth plane.
            estimate_depth_for_image_with_embedded(
                registry,
                image,
                metadata,
                None,
                DepthEngineChoice::Auto,
                preferred_variant,
                resolution,
            )
        }
        DepthEngineChoice::DepthPro2(variant) => {
            let depth = run_coreml_depth(registry, variant, image, &request)?;
            Ok((depth, false))
        }
        DepthEngineChoice::Auto => {
            if registry.is_installed(ModelComponent::Depth(preferred_variant)) {
                match run_coreml_depth(registry, preferred_variant, image, &request) {
                    Ok(depth) => return Ok((depth, false)),
                    Err(err) => {
                        eprintln!("ErisCamera: Core ML Depth Pro 2 failed ({err}); falling back");
                    }
                }
            }
            // Try any other installed Depth Pro 2 variant before falling back to embedded / synthetic.
            for variant in
                [DepthModelVariant::Base, DepthModelVariant::Small, DepthModelVariant::Large, DepthModelVariant::Huge]
            {
                if variant != preferred_variant
                    && registry.is_installed(ModelComponent::Depth(variant))
                    && let Ok(depth) = run_coreml_depth(registry, variant, image, &request)
                {
                    return Ok((depth, false));
                }
            }
            if let Some(emb) = embedded_depth {
                return Ok((depth_map_from_embedded(emb, image, f_px_hint, true)?, false));
            }
            let mut est = SyntheticDepthEstimator::new();
            Ok((est.estimate(image, &request)?, true))
        }
    }
}

#[cfg(target_os = "macos")]
fn run_coreml_depth(
    registry: &ModelRegistry,
    variant: DepthModelVariant,
    image: &LinearRgbImage,
    request: &DepthRequest,
) -> Result<DepthMap, CoreError> {
    let mut est = eriscamera_depth::CoreMlDepthPro2::new(registry.clone(), variant);
    Ok(est.estimate(image, request)?)
}

#[cfg(not(target_os = "macos"))]
fn run_coreml_depth(
    _registry: &ModelRegistry,
    _variant: DepthModelVariant,
    _image: &LinearRgbImage,
    _request: &DepthRequest,
) -> Result<DepthMap, CoreError> {
    Err(CoreError::Depth(eriscamera_depth::DepthError::CoreMl(
        "Core ML Depth Pro 2 is only available on macOS; Android ONNX backend not yet enabled".into(),
    )))
}
