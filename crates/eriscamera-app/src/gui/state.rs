//! Main-thread `AppState` and `AppController` orchestrating Metal rendering, async photo decoding,
//! Core ML Depth Pro 2 inference, model downloads, exports, and modal AppKit panels.

use std::cell::{OnceCell, RefCell};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use dispatch2::DispatchQueue;
use eriscamera_core::{
    DepthEngineChoice, ErisCameraEngine, PhotoSession, estimate_depth_for_image_with_embedded, next_photo_id,
    prepend_banner_linear, prepend_banner_rgba8, render_lens_and_film_banner_rgba8,
};
use eriscamera_depth::{DepthModelVariant, ModelComponent};
use eriscamera_film::{FilmProcessSettings, FilmStock, find_film, render_film_diagram_png};
use eriscamera_image::{
    ColorSpace, DecodeOptions, ExportFormat, ToneMapCurve, export_image_with_metadata,
    export_rgba8_display_with_metadata, load_photo, smart_export_format,
};
use eriscamera_optics::{
    AberrationOverrides, Lens3dCamera, LensPrescription, PerspectiveMode, PsfAtlasConfig, SpectralTarget,
    generate_psf_atlas, render_lens_3d_png, render_lens_3d_rgba, render_mini_optics_card_rgba_with_bg,
    render_psf_gallery_png, render_ray_diagram_png, zeiss_planar_50,
};
use eriscamera_render::{
    BokehQuality, OpticalCharacterParams, OpticalRenderer, RenderParams, RenderSurface, RenderTiming, ViewMode,
    ViewportTransform,
};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly, msg_send};
use objc2_app_kit::{
    NSAlert, NSAlertStyle, NSApplication, NSBox, NSModalResponseOK, NSOpenPanel, NSPopUpButton, NSSavePanel,
    NSTextAlignment, NSView, NSWindow,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSString, ns_string};
use objc2_uniform_type_identifiers::{
    UTType, UTTypeImage, UTTypeJPEG, UTTypeJSON, UTTypePNG, UTTypePlainText, UTTypeRAWImage, UTTypeTIFF,
};

use crate::coords::{ViewportGeometry, next_focus_offset_uv, pan_by_delta, zoom_around_cursor};
use crate::gui::controls::{Action, make_semantic_label};
use crate::gui::film_editor::{FilmEditorEvent, FilmEditorWindow};
use crate::gui::inspector::{InspectorPanel, InspectorSyncState, UiAction, tier_label};
use crate::gui::lens_editor::{LensEditorEvent, LensEditorWindow, make_lens_slug};
use crate::gui::lens_picker::{
    LensPickerEntry, LensPickerEvent, LensPickerFilter, LensPickerWindow, PICKER_CUTAWAY_PX_H, PICKER_CUTAWAY_PX_W,
    PickerLensKey,
};
use crate::gui::lens_viewer_3d::{LensViewer3dWindow, Render3dFn};
use crate::gui::toolbar::ToolbarController;
use crate::gui::viewport::{ViewportEvent, ViewportHudState, ViewportView};
use crate::theme::{SIDEBAR_WIDTH, color_label, font_ui, format_window_title, weight_medium};

thread_local! {
    static ACTIVE_CONTROLLER: RefCell<Weak<AppController>> = const { RefCell::new(Weak::new()) };
}

/// Runs `f` on the AppKit main thread against the active [`AppController`].
fn on_main_controller(f: impl FnOnce(&Rc<AppController>) + Send + 'static) {
    DispatchQueue::main().exec_async(move || {
        let ctrl = ACTIVE_CONTROLLER.with(|slot| slot.borrow().upgrade());
        if let Some(ctrl) = ctrl {
            f(&ctrl);
        }
    });
}

/// Live references to AppKit window, toolbar, and views synchronized with [`AppState`].
pub struct UiHandles {
    pub window: Retained<NSWindow>,
    pub toolbar: ToolbarController,
    pub viewport: Retained<ViewportView>,
    pub divider: Retained<NSBox>,
    pub inspector: InspectorPanel,
}

/// Owned snapshot extracted from [`AppState`] before touching any AppKit view so `self.state` is
/// NEVER borrowed while AppKit callbacks or layout notifications can execute.
struct UiSyncSnapshot {
    window_title: String,
    window_subtitle: String,
    effective_view_mode: ViewMode,
    advanced_mode: bool,
    inspector: InspectorSyncState,
    hud: Option<ViewportHudState>,
    empty_status: Option<String>,
    empty_busy: bool,
}

/// Mutable application state owned exclusively on the AppKit main thread.
pub struct AppState {
    pub engine: ErisCameraEngine,
    pub renderer: OpticalRenderer,
    pub surface: Option<RenderSurface<'static>>,
    pub session: Option<PhotoSession>,
    pub transform: ViewportTransform,
    pub last_timing: Option<RenderTiming>,
    pub status_message: Option<String>,
    pub busy_depth: bool,
    pub download_progress: Option<(ModelComponent, f32)>,
    pub space_bypass_held: bool,
    pub saved_split_x: f32,
    pub load_generation: u64,
}

/// Shared main-thread controller coordinating all UI, GPU, and background worker actions.
pub struct AppController {
    mtm: MainThreadMarker,
    state: RefCell<AppState>,
    ui: OnceCell<UiHandles>,
    lens_picker: OnceCell<LensPickerWindow>,
    lens_editor: OnceCell<LensEditorWindow>,
    film_editor: OnceCell<FilmEditorWindow>,
    lens_viewer_3d: OnceCell<LensViewer3dWindow>,
    picker_generation: Arc<AtomicU64>,
    picker_preview_sig: RefCell<Option<(u64, i32, bool)>>,
    picker_rendered_previews: RefCell<HashSet<PickerLensKey>>,
    picker_rendered_cutaways: RefCell<HashSet<PickerLensKey>>,
}

impl AppController {
    /// Initializes `ErisCameraEngine` and Metal `OpticalRenderer` on the main thread.
    pub fn new(mtm: MainThreadMarker) -> Result<Rc<Self>, String> {
        let engine = ErisCameraEngine::default();
        let renderer =
            OpticalRenderer::new_headless().map_err(|e| format!("failed to initialize Metal renderer: {e}"))?;

        let state = AppState {
            engine,
            renderer,
            surface: None,
            session: None,
            transform: ViewportTransform::default(),
            last_timing: None,
            status_message: None,
            busy_depth: false,
            download_progress: None,
            space_bypass_held: false,
            saved_split_x: 0.5,
            load_generation: 0,
        };

        let ctrl = Rc::new(Self {
            mtm,
            state: RefCell::new(state),
            ui: OnceCell::new(),
            lens_picker: OnceCell::new(),
            lens_editor: OnceCell::new(),
            film_editor: OnceCell::new(),
            lens_viewer_3d: OnceCell::new(),
            picker_generation: Arc::new(AtomicU64::new(0)),
            picker_preview_sig: RefCell::new(None),
            picker_rendered_previews: RefCell::new(HashSet::new()),
            picker_rendered_cutaways: RefCell::new(HashSet::new()),
        });
        ACTIVE_CONTROLLER.with(|slot| *slot.borrow_mut() = Rc::downgrade(&ctrl));
        Ok(ctrl)
    }

    /// Returns a cloned snapshot of the built-in optical lenses catalog.
    pub fn lenses(&self) -> Vec<eriscamera_optics::LensPrescription> {
        self.state.borrow().engine.lenses().to_vec()
    }

    /// Returns whether Advanced Optical Lab mode is currently enabled in user config.
    pub fn advanced_mode(&self) -> bool {
        self.state.borrow().engine.config.advanced_mode
    }

    /// Closes any auxiliary windows and detaches the Metal surface safely on main-window close.
    pub fn on_main_window_will_close(&self) {
        self.picker_generation.fetch_add(1, Ordering::Relaxed);
        if let Some(picker) = self.lens_picker.get() {
            picker.close();
        }
        if let Some(editor) = self.lens_editor.get() {
            editor.close();
        }
        if let Some(film_ed) = self.film_editor.get() {
            film_ed.close();
        }
        if let Some(viewer) = self.lens_viewer_3d.get() {
            viewer.close();
        }
        self.detach_surface();
    }

    /// Attaches constructed AppKit UI handles and initializes the Metal swapchain surface.
    pub fn attach_ui(&self, handles: UiHandles) -> Result<(), String> {
        let (raw_display, raw_window) = handles.viewport.raw_handles();
        let (w_px, h_px) = handles.viewport.backing_size_px();
        {
            let mut st = self.state.borrow_mut();
            // SAFETY: `handles.viewport` lives inside `self.ui` and outlives `st.surface` (we drop
            // `st.surface` before `self.ui` on shutdown, or keep both alive for the process lifetime).
            let surface = unsafe { st.renderer.create_surface_from_raw_handles(raw_display, raw_window, w_px, h_px) }
                .map_err(|e| format!("failed to attach Metal surface: {e}"))?;
            st.surface = Some(surface);
        }
        if self.ui.set(handles).is_err() {
            return Err("UI handles already attached".to_string());
        }
        Ok(())
    }

    /// Detaches the Metal surface safely before window teardown.
    pub fn detach_surface(&self) {
        self.state.borrow_mut().surface = None;
    }

    /// Syncs the initial empty-state window chrome, inspector optical bench, and viewport drop zone.
    pub fn sync_initial_empty_ui(&self) {
        self.sync_ui_only();
    }

    /// Decodes a photograph and computes Apple Depth Pro 2 Core ML (or fallback) depth off the main thread.
    pub fn open_photo_async(&self, path: PathBuf) {
        let (generation, registry, config, decode_opts, photo_id) = {
            let mut st = self.state.borrow_mut();
            st.load_generation = st.load_generation.wrapping_add(1);
            st.busy_depth = true;
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("photo");
            st.status_message = Some(format!("Loading {fname} & estimating depth…"));
            let opts = DecodeOptions {
                target_color_space: st.engine.config.output_color_space,
                sdr_highlight_expansion: st.engine.config.sdr_highlight_expansion,
                exposure_bias_ev: 0.0,
                raw_decode_mode: st.engine.config.raw_decode_mode,
            };
            (st.load_generation, st.engine.registry.clone(), st.engine.config.clone(), opts, next_photo_id())
        };
        self.sync_ui_only();

        thread::spawn(move || {
            let result = (|| -> Result<PhotoSession, String> {
                let photo = load_photo(&path, &decode_opts).map_err(|e| e.to_string())?;
                let (depth, using_fallback) = estimate_depth_for_image_with_embedded(
                    &registry,
                    &photo.image,
                    &photo.metadata,
                    photo.embedded_depth.as_ref(),
                    DepthEngineChoice::Auto,
                    config.depth_model,
                    config.depth_resolution,
                )
                .map_err(|e| e.to_string())?;
                let display_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("Untitled Photo").to_string();
                Ok(PhotoSession::new(photo_id, Some(path), display_name, photo, depth, using_fallback, &config))
            })();

            on_main_controller(move |ctrl| {
                let mut open_error = None;
                {
                    let mut st = ctrl.state.borrow_mut();
                    if st.load_generation != generation {
                        return;
                    }
                    st.busy_depth = false;
                    match result {
                        Ok(mut session) => {
                            // Preserve currently selected lens / override / aperture / character / film if user already tuned them.
                            if let Some(prev) = st.session.as_ref() {
                                session.unconstrained_aperture = prev.unconstrained_aperture;
                                if let Some(override_lens) = prev.active_lens_override.clone() {
                                    session.select_lens_prescription(override_lens);
                                } else {
                                    st.engine.select_lens_for_session(&mut session, prev.selected_lens_id.as_deref());
                                }
                                session.set_f_stop(prev.f_stop);
                                session.perspective_warp_override = prev.perspective_warp_override;
                                session.distance_mapping = prev.distance_mapping;
                                session.character = prev.character;
                                session.set_realistic_materials(prev.realistic_materials);
                                session.show_lens_banner = prev.show_lens_banner;
                                session.subtract_native_blur = prev.subtract_native_blur;
                                session.compensate_taking_lens = prev.compensate_taking_lens;
                                session.preserve_exif_on_export = prev.preserve_exif_on_export;
                                session.selected_film_id = prev.selected_film_id.clone();
                                session.active_film_override = prev.active_film_override.clone();
                                let new_shutter = session.full_photo.metadata.exposure_time_s;
                                session.film_settings = prev.film_settings;
                                session.film_settings.shutter_time_s = new_shutter;
                            } else if let Some(default_id) = st.engine.config.default_lens_id.clone() {
                                st.engine.select_lens_for_session(&mut session, Some(&default_id));
                                session.set_f_stop(st.engine.config.default_aperture);
                            }
                            st.session = Some(session);
                            st.transform = ViewportTransform::default();
                            st.status_message = None;
                        }
                        Err(err) => {
                            st.status_message = Some(format!("Open failed: {err}"));
                            open_error = Some(err);
                        }
                    }
                }
                ctrl.render_and_sync();
                ctrl.sync_lens_3d_viewer_if_open();
                ctrl.sync_lens_picker_if_open(false, true);
                if let Some(err) = open_error {
                    ctrl.show_error_alert("Could Not Open Photo", &err);
                }
            });
        });
    }

    /// Recomputes the depth map for the currently loaded session on a background thread.
    pub fn rerun_depth_async(&self) {
        self.recompute_depth_async(None);
    }

    /// Switches the active session to container-embedded Apple Portrait / LiDAR depth if present.
    pub fn use_embedded_depth_async(&self) {
        self.recompute_depth_async(Some(DepthEngineChoice::Embedded));
    }

    fn recompute_depth_async(&self, explicit_choice: Option<DepthEngineChoice>) {
        let job = {
            let mut st = self.state.borrow_mut();
            let AppState { session, busy_depth, status_message, engine, .. } = &mut *st;
            let Some(sess) = session.as_ref() else {
                return;
            };
            if explicit_choice == Some(DepthEngineChoice::Embedded) && sess.full_photo.embedded_depth.is_none() {
                return;
            }
            *busy_depth = true;
            let variant = engine.config.depth_model;
            let res = engine.config.depth_resolution;
            *status_message = Some(if explicit_choice == Some(DepthEngineChoice::Embedded) {
                "Applying embedded LiDAR / Portrait depth…".to_string()
            } else {
                format!("Running Depth Pro 2 ({})…", tier_label(variant))
            });
            (
                sess.photo_id,
                sess.full_photo.image.clone(),
                sess.full_photo.metadata.clone(),
                sess.full_photo.embedded_depth.clone(),
                engine.registry.clone(),
                variant,
                res,
            )
        };
        self.sync_ui_only();

        let (orig_photo_id, image, metadata, embedded_depth, registry, variant, res) = job;
        thread::spawn(move || {
            let choice = explicit_choice.unwrap_or_else(|| {
                if registry.is_installed(ModelComponent::Depth(variant)) {
                    DepthEngineChoice::DepthPro2(variant)
                } else {
                    DepthEngineChoice::Auto
                }
            });
            let result = estimate_depth_for_image_with_embedded(
                &registry,
                &image,
                &metadata,
                embedded_depth.as_ref(),
                choice,
                variant,
                res,
            )
            .map_err(|e| e.to_string());

            on_main_controller(move |ctrl| {
                {
                    let mut st = ctrl.state.borrow_mut();
                    st.busy_depth = false;
                    match result {
                        Ok((depth, using_fallback)) => {
                            if let Some(session) = st.session.as_mut()
                                && session.photo_id == orig_photo_id
                            {
                                session.update_depth(depth, using_fallback);
                                // Bump photo_id so OpticalRenderer re-uploads the updated depth texture.
                                session.photo_id = next_photo_id();
                            }
                            st.status_message = None;
                        }
                        Err(err) => {
                            st.status_message = Some(format!("Depth error: {err}"));
                        }
                    }
                }
                ctrl.render_and_sync();
            });
        });
    }

    /// Downloads a Depth Pro 2 Core ML model component asynchronously with live UI progress.
    pub fn download_model_async(&self, component: ModelComponent) {
        let registry = {
            let mut st = self.state.borrow_mut();
            if st.download_progress.is_some() {
                return;
            }
            st.download_progress = Some((component, 0.0));
            st.status_message = Some(format!("Downloading {}…", component.display_name()));
            st.engine.registry.clone()
        };
        self.sync_ui_only();

        thread::spawn(move || {
            let res = registry.download_component(component, |prog| {
                let frac = prog.fraction();
                on_main_controller(move |ctrl| {
                    {
                        let mut st = ctrl.state.borrow_mut();
                        st.download_progress = Some((component, frac));
                        st.status_message = Some(format!(
                            "Downloading {}… {}%",
                            component.display_name(),
                            (frac * 100.0).round() as u32
                        ));
                    }
                    ctrl.sync_ui_only();
                });
            });

            on_main_controller(move |ctrl| {
                let mut dl_err = None;
                let mut should_rerun_depth = false;
                {
                    let mut st = ctrl.state.borrow_mut();
                    st.download_progress = None;
                    match res {
                        Ok(_) => {
                            st.status_message = Some(format!("Installed {}", component.display_name()));
                            if let Some(session) = st.session.as_ref()
                                && session.using_fallback_depth
                            {
                                should_rerun_depth = true;
                            }
                        }
                        Err(err) => {
                            st.status_message = Some(format!("Download failed: {err}"));
                            dl_err = Some(err.to_string());
                        }
                    }
                }
                ctrl.sync_ui_only();
                if let Some(err) = dl_err {
                    ctrl.show_error_alert("Depth Pro 2 Download Failed", &err);
                } else if should_rerun_depth {
                    ctrl.rerun_depth_async();
                }
            });
        });
    }

    /// Handles UI actions emitted by the unified toolbar, inspector sidebar, or macOS menu bar.
    pub fn handle_ui_action(&self, action: UiAction) {
        match action {
            // Modal dialogs & auxiliary windows MUST run with zero active RefCell borrows!
            UiAction::OpenPhoto => {
                if let Some(path) = self.prompt_open_photo() {
                    self.open_photo_async(path);
                }
            }
            UiAction::ExportPhoto => self.prompt_and_export_photo(),
            UiAction::SaveRayDiagram => self.prompt_and_save_diagram(false),
            UiAction::SavePsfGallery => self.prompt_and_save_diagram(true),
            UiAction::SetViewMode(mode) => self.set_view_mode(mode),
            UiAction::ToggleAdvancedMode => {
                let next = !self.advanced_mode();
                self.set_advanced_mode(next);
            }
            UiAction::SetAdvancedMode(enabled) => self.set_advanced_mode(enabled),
            UiAction::OpenLensPicker => self.open_lens_picker(),
            UiAction::OpenLensEditor => self.open_lens_editor(),
            UiAction::OpenLens3dViewer => self.open_lens_3d_viewer(),
            UiAction::ImportLens => self.prompt_import_lens(),
            UiAction::ExportLens => self.prompt_export_lens(),

            UiAction::SelectLens(lens_id) => {
                {
                    let mut st = self.state.borrow_mut();
                    let AppState { engine, session, .. } = &mut *st;
                    if let Some(s) = session.as_mut() {
                        if engine.select_lens_for_session(s, lens_id.as_deref()) {
                            s.perspective_warp_override = None;
                            engine.config.default_lens_id = lens_id;
                            engine.config.default_aperture = s.f_stop;
                            let _ = engine.config.save();
                        }
                    } else {
                        engine.config.default_lens_id = lens_id.clone();
                        if let Some(lens) =
                            lens_id.as_deref().and_then(|id| engine.all_lenses().into_iter().find(|l| l.id == id))
                        {
                            engine.config.default_aperture =
                                engine.config.default_aperture.clamp(lens.max_aperture as f32, 22.0);
                        }
                        let _ = engine.config.save();
                    }
                }
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
                self.sync_lens_picker_if_open(false, false);
            }
            UiAction::SelectAperture(f_stop) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.set_f_stop(f_stop);
                        st.engine.config.default_aperture = s.f_stop;
                    } else {
                        st.engine.config.default_aperture = f_stop.clamp(0.05, 64.0);
                    }
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
            }
            UiAction::SetDistanceMapping(mapping) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.distance_mapping = mapping;
                    }
                    st.engine.config.distance_mapping = mapping;
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::ResetFocus => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.reset_focus();
                    }
                }
                self.render_and_sync();
            }
            UiAction::SetVignetting(v) => {
                self.edit_character(|c| c.vignetting_strength = v.clamp(0.0, 1.5));
            }
            UiAction::SetDistortion(v) => {
                self.edit_character(|c| c.distortion_strength = v.clamp(0.0, 1.5));
            }
            UiAction::SetVeilingGlare(v) => {
                self.edit_character(|c| c.veiling_glare_strength = v.clamp(0.0, 2.0));
            }
            UiAction::SetHighlightRolloff(v) => {
                self.edit_character(|c| c.highlight_rolloff = v.clamp(0.0, 1.0));
            }
            UiAction::SetGrain(v) => {
                self.edit_character(|c| c.grain_strength = v.clamp(0.0, 1.0));
            }
            UiAction::SetMicroContrast(v) => {
                self.edit_character(|c| c.micro_contrast_strength = v.clamp(0.0, 1.5));
            }
            UiAction::SetExposureEv(v) => {
                self.edit_character(|c| c.exposure_ev = v.clamp(-3.0, 3.0));
            }
            UiAction::SetToneMap(curve) => {
                self.edit_character(|c| c.tonemap_curve = curve);
                self.sync_ui_only();
            }
            UiAction::SetRealisticMaterials(enabled) => self.set_realistic_materials(enabled),
            UiAction::ToggleRealisticMaterials => {
                let next = {
                    let st = self.state.borrow();
                    !st.session.as_ref().map_or(st.engine.config.realistic_materials, |s| s.realistic_materials)
                };
                self.set_realistic_materials(next);
            }
            UiAction::SetShowLensBanner(enabled) => self.set_show_lens_banner(enabled),
            UiAction::ToggleShowLensBanner => {
                let next = {
                    let st = self.state.borrow();
                    !st.session.as_ref().map_or(st.engine.config.show_lens_banner, |s| s.show_lens_banner)
                };
                self.set_show_lens_banner(next);
            }
            UiAction::ResetCharacter => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.character = OpticalCharacterParams::default();
                    }
                }
                self.render_and_sync();
            }

            // --- Physically-Simulated Film Emulation controls ---
            UiAction::OpenFilmEditor => self.open_film_editor(),
            UiAction::ImportFilm => self.prompt_import_film(),
            UiAction::ExportFilm => self.prompt_export_film(),
            UiAction::SelectFilm(film_id) => {
                {
                    let mut st = self.state.borrow_mut();
                    let AppState { engine, session, .. } = &mut *st;
                    let resolved = film_id.as_deref().and_then(|id| engine.find_any_film(id)).map(|s| s.id);
                    if let Some(s) = session.as_mut() {
                        engine.select_film_for_session(s, resolved.as_deref());
                    }
                    engine.config.default_film_id = resolved;
                    let _ = engine.config.save();
                }
                self.render_and_sync();
                self.sync_film_editor_if_open();
            }
            UiAction::SetFilmFormat(fmt) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.format = fmt;
                    }
                    st.engine.config.film_settings.format = fmt;
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::SetFilmOutputMode(mode) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.output_mode = mode;
                    }
                    st.engine.config.film_settings.output_mode = mode;
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::SetFilmPushPull(stops) => {
                let clamped = stops.clamp(-2.0, 3.0);
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.push_pull_stops = clamped;
                    }
                    st.engine.config.film_settings.push_pull_stops = clamped;
                }
                self.render_frame_only();
                self.sync_ui_only();
            }
            UiAction::SetFilmHalationStrength(v) => {
                let clamped = v.clamp(0.0, 2.5);
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.halation_strength = clamped;
                    }
                    st.engine.config.film_settings.halation_strength = clamped;
                }
                self.render_frame_only();
                self.sync_hud_only();
            }
            UiAction::SetFilmGrainStrength(v) => {
                let clamped = v.clamp(0.0, 2.0);
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.grain_strength = clamped;
                    }
                    st.engine.config.film_settings.grain_strength = clamped;
                }
                self.render_frame_only();
                self.sync_hud_only();
            }
            UiAction::SetFilmStripRemjet(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.film_settings.strip_remjet = enabled;
                    }
                    st.engine.config.film_settings.strip_remjet = enabled;
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::SaveFilmDiagram => self.prompt_and_save_film_diagram(),
            UiAction::ResetFilm => {
                {
                    let mut st = self.state.borrow_mut();
                    let mut defs = FilmProcessSettings::default();
                    if let Some(s) = st.session.as_mut() {
                        defs.shutter_time_s = s.full_photo.metadata.exposure_time_s;
                        s.film_settings = defs;
                    }
                    st.engine.config.film_settings = FilmProcessSettings::default();
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }

            // --- RAW & EXIF Intelligence controls ---
            UiAction::SetRawDecodeMode(mode) => {
                let reload_path = {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.raw_decode_mode = mode;
                    let _ = st.engine.config.save();
                    if let Some(s) = st.session.as_mut() {
                        s.raw_decode_mode = mode;
                        if s.full_photo.metadata.is_raw { s.source_path.clone() } else { None }
                    } else {
                        None
                    }
                };
                if let Some(path) = reload_path {
                    self.open_photo_async(path);
                } else {
                    self.sync_ui_only();
                }
            }
            UiAction::SetSubtractNativeBlur(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.subtract_native_blur = enabled;
                    if let Some(s) = st.session.as_mut() {
                        s.subtract_native_blur = enabled;
                    }
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::SetCompensateTakingLens(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.compensate_taking_lens = enabled;
                    if let Some(s) = st.session.as_mut() {
                        s.compensate_taking_lens = enabled;
                    }
                    let _ = st.engine.config.save();
                }
                self.render_and_sync();
            }
            UiAction::SetPreserveExif(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.preserve_exif_on_export = enabled;
                    if let Some(s) = st.session.as_mut() {
                        s.preserve_exif_on_export = enabled;
                    }
                    let _ = st.engine.config.save();
                }
                self.sync_ui_only();
            }
            UiAction::UseEmbeddedDepth => self.use_embedded_depth_async(),
            UiAction::SelectDepthModel(variant) => {
                let should_rerun = {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.depth_model = variant;
                    let _ = st.engine.config.save();
                    let installed = st.engine.registry.is_installed(ModelComponent::Depth(variant));
                    installed && st.session.is_some()
                };
                self.sync_ui_only();
                if should_rerun {
                    self.rerun_depth_async();
                }
            }
            UiAction::SelectDepthResolution(res) => {
                let should_rerun = {
                    let mut st = self.state.borrow_mut();
                    st.engine.config.depth_resolution = res;
                    let _ = st.engine.config.save();
                    let variant = st.engine.config.depth_model;
                    let installed = st.engine.registry.is_installed(ModelComponent::Depth(variant));
                    installed && st.session.is_some()
                };
                self.sync_ui_only();
                if should_rerun {
                    self.rerun_depth_async();
                }
            }
            UiAction::DownloadModel(comp) => self.download_model_async(comp),
            UiAction::RerunDepth => self.rerun_depth_async(),

            // --- Advanced Optical Lab controls ---
            UiAction::SetUnconstrainedAperture(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.unconstrained_aperture = enabled;
                        let cur_f = s.f_stop;
                        s.set_f_stop(cur_f);
                    }
                }
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
            }
            UiAction::SetContinuousAperture { f_stop, is_live_drag } => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        if !s.unconstrained_aperture
                            && s.active_lens().is_some_and(|l| f_stop < l.max_aperture as f32 - 0.01)
                        {
                            s.unconstrained_aperture = true;
                        }
                        s.set_f_stop(f_stop);
                    }
                }
                self.render_frame_live(is_live_drag);
                self.sync_ui_only();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
            }
            UiAction::SetEntrancePupilOverrideEnabled(enabled) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut()
                        && let Some(mut lens) = s.active_lens()
                    {
                        if enabled {
                            let p = lens.analyze_paraxial();
                            let default_diam =
                                (lens.effective_ep_radius_mm(&p, f64::from(s.f_stop)) * 2.0).clamp(1.0, 500.0);
                            lens.entrance_pupil_override_mm = Some(default_diam);
                        } else {
                            lens.entrance_pupil_override_mm = None;
                        }
                        s.active_lens_override = Some(lens);
                    }
                }
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
            }
            UiAction::SetEntrancePupilDiameter { diameter_mm, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |lens| {
                    lens.entrance_pupil_override_mm = Some(diameter_mm.clamp(1.0, 500.0));
                });
            }
            UiAction::SetIrisBlades { blades, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |lens| {
                    lens.iris.blades = blades.clamp(3, 16);
                });
            }
            UiAction::SetIrisRoundness { roundness, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |lens| {
                    lens.iris.roundness = roundness.clamp(0.0, 1.0);
                });
            }
            UiAction::AddFocusPointAuto => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        let existing: Vec<[f32; 2]> = s.all_focus_points().into_iter().map(|p| p.uv).collect();
                        let next_uv = next_focus_offset_uv(&existing);
                        s.add_focus_point(next_uv[0], next_uv[1]);
                    }
                }
                self.render_and_sync();
            }
            UiAction::RemoveLastFocusPoint => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut()
                        && !s.extra_focus_points.is_empty()
                    {
                        s.extra_focus_points.pop();
                    }
                }
                self.render_and_sync();
            }
            UiAction::ClearExtraFocusPoints => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.clear_extra_focus_points();
                    }
                }
                self.render_and_sync();
            }
            UiAction::SetPerspectiveMode(mode) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        let warp = match mode {
                            PerspectiveMode::Entocentric => 0.0,
                            PerspectiveMode::Telecentric => -0.55,
                            PerspectiveMode::Hypercentric => 0.72,
                        };
                        s.perspective_warp_override = Some(warp);
                    }
                }
                self.render_and_sync();
            }
            UiAction::SetPerspectiveWarp(warp) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.perspective_warp_override = Some(warp.clamp(-1.0, 1.0));
                    }
                }
                self.render_frame_only();
                self.sync_ui_only();
            }
            UiAction::SetAberrationSpherical { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.spherical = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationComa { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.coma = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationAstigmatism { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.astigmatism = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationLoca { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.loca = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationLateralCa { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.lateral_ca = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationFieldCurvature { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.field_curvature = value.clamp(-2.0, 2.0));
            }
            UiAction::SetAberrationCatsEye { value, is_live_drag } => {
                self.edit_active_lens_live(is_live_drag, |l| l.aberrations.cats_eye_boost = value.clamp(0.0, 2.0));
            }
            UiAction::ResetAberrations => {
                self.edit_active_lens_live(false, |l| l.aberrations = AberrationOverrides::default());
            }
        }
    }

    /// Handles interactive viewport mouse, zoom, pan, keyboard, resize, and drag-and-drop events.
    pub fn handle_viewport_event(&self, event: ViewportEvent) {
        match event {
            ViewportEvent::Resize { width_px, height_px } => {
                {
                    let mut st = self.state.borrow_mut();
                    let AppState { renderer, surface, .. } = &mut *st;
                    if let Some(surf) = surface.as_mut() {
                        renderer.resize_surface(surf, width_px, height_px);
                    }
                }
                self.present_current_frame();
            }
            ViewportEvent::FocusUv { u, v } => {
                {
                    let mut st = self.state.borrow_mut();
                    if !st.busy_depth && st.download_progress.is_none() {
                        st.status_message = None;
                    }
                    if let Some(s) = st.session.as_mut() {
                        s.set_focus_uv(u, v);
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::AddFocusPoint { u, v } => {
                {
                    let mut st = self.state.borrow_mut();
                    if !st.busy_depth && st.download_progress.is_none() {
                        st.status_message = None;
                    }
                    if let Some(s) = st.session.as_mut() {
                        s.add_focus_point(u, v);
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::MoveFocusPoint { index, u, v } => {
                {
                    let mut st = self.state.borrow_mut();
                    if !st.busy_depth && st.download_progress.is_none() {
                        st.status_message = None;
                    }
                    if let Some(s) = st.session.as_mut() {
                        s.set_focus_point_uv(index, u, v);
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::RemoveFocusPoint(index) => {
                {
                    let mut st = self.state.borrow_mut();
                    if let Some(s) = st.session.as_mut() {
                        s.remove_focus_point(index);
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::SplitX(x) => {
                {
                    let mut st = self.state.borrow_mut();
                    let clamped = x.clamp(0.02, 0.98);
                    st.saved_split_x = clamped;
                    if let Some(s) = st.session.as_mut() {
                        s.view_mode = ViewMode::SplitCompare { split_x: clamped };
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::ZoomAround { cursor_top, factor } => {
                let view_size = self.viewport_size_pt();
                {
                    let mut st = self.state.borrow_mut();
                    let banner_h = st.renderer.top_banner_height() as f32;
                    if let Some(s) = st.session.as_ref() {
                        let geom = ViewportGeometry {
                            view_w: view_size.0,
                            view_h: view_size.1,
                            img_w: s.preview_image.width as f32,
                            img_h: s.preview_image.height as f32,
                            banner_h,
                            transform: st.transform,
                        };
                        st.transform = zoom_around_cursor(cursor_top, factor, geom);
                    }
                }
                self.present_current_frame();
                self.sync_hud_only();
            }
            ViewportEvent::PanDelta { dx_pt, dy_top_pt } => {
                let view_size = self.viewport_size_pt();
                {
                    let mut st = self.state.borrow_mut();
                    let banner_h = st.renderer.top_banner_height() as f32;
                    if let Some(s) = st.session.as_ref() {
                        let geom = ViewportGeometry {
                            view_w: view_size.0,
                            view_h: view_size.1,
                            img_w: s.preview_image.width as f32,
                            img_h: s.preview_image.height as f32,
                            banner_h,
                            transform: st.transform,
                        };
                        st.transform = pan_by_delta(dx_pt, dy_top_pt, geom);
                    }
                }
                self.present_current_frame();
                self.sync_hud_only();
            }
            ViewportEvent::ResetZoom => {
                self.state.borrow_mut().transform = ViewportTransform::default();
                self.present_current_frame();
                self.sync_hud_only();
            }
            ViewportEvent::ResetFocus => self.handle_ui_action(UiAction::ResetFocus),
            ViewportEvent::SelectViewMode(mode) => {
                {
                    let mut st = self.state.borrow_mut();
                    let resolved = match mode {
                        ViewMode::SplitCompare { .. } => ViewMode::SplitCompare { split_x: st.saved_split_x },
                        other => other,
                    };
                    if let Some(s) = st.session.as_mut() {
                        s.view_mode = resolved;
                    }
                }
                self.render_and_sync();
            }
            ViewportEvent::SpaceBypassHeld(held) => {
                self.state.borrow_mut().space_bypass_held = held;
                self.render_and_sync();
            }
            ViewportEvent::DropFile(path) => self.open_photo_async(path),
            ViewportEvent::OpenPhoto => self.handle_ui_action(UiAction::OpenPhoto),
        }
    }

    /// Selects a view mode directly (used by toolbar segmented control and menu bar items).
    pub fn set_view_mode(&self, mode: ViewMode) {
        self.handle_viewport_event(ViewportEvent::SelectViewMode(mode));
    }

    /// Clears held Space-bypass if the window loses key focus (zero RefCell borrows held).
    pub fn on_window_resign_key(&self) {
        if let Some(ui) = self.ui.get() {
            ui.viewport.release_space_bypass();
        }
    }

    /// Relayouts viewport, vertical separator, and vibrancy sidebar using full & safe content heights.
    pub fn layout_for_window(&self, full_w: f64, full_h: f64, safe_h: f64) {
        if let Some(ui) = self.ui.get() {
            let vp_w = (full_w - SIDEBAR_WIDTH - 1.0).max(1.0);
            ui.viewport.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(vp_w, safe_h)));
            ui.divider.setFrame(CGRect::new(CGPoint::new(vp_w, 0.0), CGSize::new(1.0, full_h)));
            ui.inspector.layout_for_bounds(vp_w + 1.0, full_h, safe_h);
        }
        self.sync_hud_only();
    }

    fn edit_character(&self, f: impl FnOnce(&mut OpticalCharacterParams)) {
        {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_mut() {
                f(&mut s.character);
            }
        }
        self.render_frame_only();
        self.sync_hud_only();
    }

    fn set_advanced_mode(&self, enabled: bool) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.config.advanced_mode = enabled;
            let _ = st.engine.config.save();
        }
        self.sync_ui_only();
    }

    fn set_realistic_materials(&self, enabled: bool) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.config.realistic_materials = enabled;
            if let Some(s) = st.session.as_mut() {
                s.set_realistic_materials(enabled);
            }
            let _ = st.engine.config.save();
        }
        self.render_and_sync();
        self.sync_lens_editor_if_open();
        self.sync_lens_picker_if_open(false, true);
    }

    fn collect_picker_entries(&self) -> (Vec<LensPickerEntry>, Option<String>) {
        let st = self.state.borrow();
        let active_id = st
            .session
            .as_ref()
            .map_or_else(|| st.engine.config.default_lens_id.clone(), |s| s.selected_lens_id.clone());
        let mut entries = Vec::new();
        entries.push(LensPickerEntry::native_bypass());
        for l in st.engine.lenses() {
            entries.push(LensPickerEntry::from_lens(l, false));
        }
        for l in st.engine.exotic_lenses() {
            entries.push(LensPickerEntry::from_lens(l, false));
        }
        for l in st.engine.custom_lenses() {
            entries.push(LensPickerEntry::from_lens(l, true));
        }
        (entries, active_id)
    }

    /// Opens or focuses the Visual Lens Library & Picker window (`⌘K`) showing live rendered
    /// previews of the current photo and 2D optical cutaways for every lens.
    pub fn open_lens_picker(&self) {
        let (entries, active_id) = self.collect_picker_entries();

        if let Some(picker) = self.lens_picker.get() {
            picker.set_entries(entries, active_id);
            picker.show();
            self.refresh_lens_picker_previews(false);
            return;
        }

        let picker = LensPickerWindow::new(self.mtm, move |event| {
            let ctrl = ACTIVE_CONTROLLER.with(|slot| slot.borrow().upgrade());
            let Some(ctrl) = ctrl else {
                return;
            };
            match event {
                LensPickerEvent::SelectLens(lens_id) => ctrl.handle_ui_action(UiAction::SelectLens(lens_id)),
                LensPickerEvent::SelectAndClose(lens_id) => {
                    ctrl.handle_ui_action(UiAction::SelectLens(lens_id));
                    if let Some(p) = ctrl.lens_picker.get() {
                        p.close();
                    }
                    ctrl.picker_generation.fetch_add(1, Ordering::Relaxed);
                }
                LensPickerEvent::ImportLens => ctrl.prompt_import_lens(),
                LensPickerEvent::OpenLensLab => ctrl.open_lens_editor(),
                LensPickerEvent::Closed => {
                    ctrl.picker_generation.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        picker.set_entries(entries, active_id);
        picker.show();
        let _ = self.lens_picker.set(picker);
        self.refresh_lens_picker_previews(false);
    }

    fn sync_lens_picker_if_open(&self, rebuild_entries: bool, refresh_previews: bool) {
        let Some(picker) = self.lens_picker.get() else {
            return;
        };
        if rebuild_entries {
            let (entries, active_id) = self.collect_picker_entries();
            picker.set_entries(entries, active_id);
        } else {
            let active_id = {
                let st = self.state.borrow();
                st.session
                    .as_ref()
                    .map_or_else(|| st.engine.config.default_lens_id.clone(), |s| s.selected_lens_id.clone())
            };
            picker.set_active_lens(active_id);
        }
        if picker.is_visible() && (rebuild_entries || refresh_previews) {
            self.refresh_lens_picker_previews(refresh_previews);
        }
    }

    /// Streams 2D cutaways and (when a photo is open) live Metal GPU current-photo previews into
    /// the Visual Lens Picker off the main thread with instant cancellation on photo/focus/close changes.
    fn refresh_lens_picker_previews(&self, force_clear_previews: bool) {
        let Some(picker) = self.lens_picker.get() else {
            return;
        };
        if !picker.is_visible() {
            return;
        }

        let (all_lenses, photo_job) = {
            let st = self.state.borrow();
            let mut all_lenses = Vec::new();
            all_lenses.extend(st.engine.lenses().iter().cloned());
            all_lenses.extend(st.engine.exotic_lenses().iter().cloned());
            all_lenses.extend(st.engine.custom_lenses().iter().cloned());
            let photo_job = st.session.as_ref().map(|sess| {
                let focus_centis = (sess.focus_distance_m * 100.0).round() as i32;
                let sig = (sess.photo_id, focus_centis, sess.realistic_materials);
                (
                    sig,
                    sess.preview_image.clone(),
                    sess.preview_depth.clone(),
                    sess.focus_distance_m,
                    sess.extra_focus_points.iter().map(|p| p.distance_m).collect::<Vec<f32>>(),
                    sess.distance_mapping,
                    sess.realistic_materials,
                    sess.character.tonemap_curve,
                    sess.character.exposure_ev,
                    sess.full_photo.metadata.effective_35mm_focal().unwrap_or(sess.full_depth.focal_length_35mm_equiv),
                )
            });
            (all_lenses, photo_job)
        };

        let sig_opt = photo_job.as_ref().map(|p| p.0);
        let sig_changed = *self.picker_preview_sig.borrow() != sig_opt || force_clear_previews;
        if sig_changed {
            *self.picker_preview_sig.borrow_mut() = sig_opt;
            self.picker_rendered_previews.borrow_mut().clear();
            picker.clear_previews();
        }

        let already_previews = self.picker_rendered_previews.borrow().clone();
        let already_cutaways = self.picker_rendered_cutaways.borrow().clone();

        let cutaway_jobs: Vec<(PickerLensKey, LensPrescription)> = all_lenses
            .iter()
            .filter_map(|l| {
                let k = l.geometry_hash();
                if already_cutaways.contains(&k) { None } else { Some((k, l.clone())) }
            })
            .collect();

        let preview_jobs: Vec<(PickerLensKey, LensPrescription)> = if photo_job.is_some() {
            all_lenses
                .iter()
                .filter_map(|l| {
                    let k = l.geometry_hash();
                    if already_previews.contains(&k) { None } else { Some((k, l.clone())) }
                })
                .collect()
        } else {
            Vec::new()
        };

        let need_bypass_preview = photo_job.is_some() && !already_previews.contains(&0);
        if cutaway_jobs.is_empty() && preview_jobs.is_empty() && !need_bypass_preview {
            picker.set_render_progress(None);
            return;
        }

        let my_gen = self.picker_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let gen_flag = Arc::clone(&self.picker_generation);
        let total_previews = preview_jobs.len() + usize::from(need_bypass_preview);
        if total_previews > 0 {
            picker.set_render_progress(Some((0, total_previews)));
        }

        thread::spawn(move || {
            // 1. Stream crisp 2× Retina 2D optical bench cutaways first (CPU, ~2-4ms/lens).
            for (key, lens) in cutaway_jobs {
                if gen_flag.load(Ordering::Relaxed) != my_gen {
                    return;
                }
                let rgba = render_mini_optics_card_rgba_with_bg(
                    &lens,
                    lens.max_aperture,
                    PICKER_CUTAWAY_PX_W,
                    PICKER_CUTAWAY_PX_H,
                    [14, 17, 23, 255],
                );
                let gen_check = Arc::clone(&gen_flag);
                on_main_controller(move |ctrl| {
                    if gen_check.load(Ordering::Relaxed) != my_gen {
                        return;
                    }
                    ctrl.picker_rendered_cutaways.borrow_mut().insert(key);
                    if let Some(p) = ctrl.lens_picker.get() {
                        p.set_cutaway_image(key, PICKER_CUTAWAY_PX_W, PICKER_CUTAWAY_PX_H, rgba);
                    }
                });
            }

            let Some((
                sig,
                src_img,
                src_depth,
                focus_m,
                extra_focus,
                dist_mapping,
                realistic_materials,
                tonemap_curve,
                exposure_ev,
                src_focal_mm,
            )) = photo_job
            else {
                return;
            };

            if preview_jobs.is_empty() && !need_bypass_preview {
                return;
            }

            // 2. Downscale current photo + depth ONCE to fast thumbnail resolution (max 288 px).
            let thumb_img = src_img.resize_fit(288);
            let tw = thumb_img.width;
            let th = thumb_img.height;
            let thumb_depth = src_depth.resize_bilinear(tw, th);

            // Render a quick placeholder + bypass preview on a dedicated lightweight Metal renderer.
            let Ok(mut renderer) = OpticalRenderer::new_headless() else {
                on_main_controller(move |ctrl| {
                    if let Some(p) = ctrl.lens_picker.get() {
                        p.set_render_progress(None);
                    }
                });
                return;
            };
            if renderer.upload_photo(sig.0.wrapping_mul(31).wrapping_add(1), &thumb_img, &thumb_depth).is_err() {
                return;
            }

            let mut done = 0usize;
            if need_bypass_preview {
                let mut bypass_params = RenderParams::for_lens(&zeiss_planar_50(), focus_m, 1.4, src_focal_mm);
                bypass_params.view_mode = ViewMode::Bypass;
                bypass_params.output_color_space = ColorSpace::LinearSrgb;
                bypass_params.character.tonemap_curve = tonemap_curve;
                bypass_params.character.exposure_ev = exposure_ev;
                if let Ok(out) = renderer.render_readback(&bypass_params) {
                    done += 1;
                    let rgba_placeholder = out.srgb_rgba8.clone();
                    let rgba_bypass = out.srgb_rgba8;
                    let gen_check = Arc::clone(&gen_flag);
                    on_main_controller(move |ctrl| {
                        if gen_check.load(Ordering::Relaxed) != my_gen {
                            return;
                        }
                        ctrl.picker_rendered_previews.borrow_mut().insert(0);
                        if let Some(p) = ctrl.lens_picker.get() {
                            p.set_placeholder_preview(tw, th, rgba_placeholder);
                            p.set_preview_image(0, tw, th, rgba_bypass);
                            p.set_render_progress(if done >= total_previews {
                                None
                            } else {
                                Some((done, total_previews))
                            });
                        }
                    });
                }
            }

            let atlas_cfg = PsfAtlasConfig {
                kernel_size: 17,
                num_fields: 4,
                num_defocus: 5,
                rays_per_wavelength: 192,
                spectral_target: SpectralTarget::LinearSrgb,
                realistic_materials,
            };

            for (key, lens) in preview_jobs {
                if gen_flag.load(Ordering::Relaxed) != my_gen {
                    return;
                }
                let f_stop = lens.max_aperture as f32;
                let atlas = generate_psf_atlas(&lens, f64::from(f_stop), f64::from(focus_m), &atlas_cfg);
                if renderer.upload_psf_atlas(&atlas).is_err() {
                    continue;
                }
                let mut params = RenderParams::for_lens(&lens, focus_m, f_stop, src_focal_mm);
                params.extra_focus_distances_m = extra_focus.clone();
                params.distance_mapping = dist_mapping;
                params.realistic_materials = realistic_materials;
                params.output_color_space = ColorSpace::LinearSrgb;
                params.character.bokeh_quality = BokehQuality::Interactive;
                params.character.tonemap_curve = tonemap_curve;
                params.character.exposure_ev = exposure_ev;
                if let Ok(out) = renderer.render_readback(&params) {
                    done += 1;
                    let rgba = out.srgb_rgba8;
                    let gen_check = Arc::clone(&gen_flag);
                    on_main_controller(move |ctrl| {
                        if gen_check.load(Ordering::Relaxed) != my_gen {
                            return;
                        }
                        ctrl.picker_rendered_previews.borrow_mut().insert(key);
                        if let Some(p) = ctrl.lens_picker.get() {
                            p.set_preview_image(key, tw, th, rgba);
                            p.set_render_progress(if done >= total_previews {
                                None
                            } else {
                                Some((done, total_previews))
                            });
                        }
                    });
                }
            }

            let gen_check = Arc::clone(&gen_flag);
            on_main_controller(move |ctrl| {
                if gen_check.load(Ordering::Relaxed) == my_gen
                    && let Some(p) = ctrl.lens_picker.get()
                {
                    p.set_render_progress(None);
                }
            });
        });
    }

    fn set_show_lens_banner(&self, enabled: bool) {
        {
            let mut st = self.state.borrow_mut();
            st.engine.config.show_lens_banner = enabled;
            if let Some(s) = st.session.as_mut() {
                s.show_lens_banner = enabled;
            }
            let _ = st.engine.config.save();
        }
        self.render_and_sync();
    }

    /// Opens or focuses the floating native macOS Lens Lab Optical Designer window.
    pub fn open_lens_editor(&self) {
        let (initial_lens, f_stop, realistic_materials, presets) = {
            let st = self.state.borrow();
            let (lens_opt, f_stop) = active_lens_and_fstop(&st);
            let lens = lens_opt.unwrap_or_else(zeiss_planar_50);
            let realistic = st.session.as_ref().map_or(st.engine.config.realistic_materials, |s| s.realistic_materials);
            (lens, f_stop, realistic, st.engine.all_lenses())
        };

        if let Some(editor) = self.lens_editor.get() {
            editor.sync_from_session(Some(&initial_lens), f_stop, realistic_materials, presets);
            editor.show();
            return;
        }

        let mtm = self.mtm;
        let editor = LensEditorWindow::new(mtm, initial_lens, f_stop, realistic_materials, presets, move |event| {
            let ctrl = ACTIVE_CONTROLLER.with(|slot| slot.borrow().upgrade());
            let Some(ctrl) = ctrl else {
                return;
            };
            match event {
                LensEditorEvent::LiveEdit { lens, is_live_drag } => ctrl.apply_live_lens_edit(lens, is_live_drag),
                LensEditorEvent::ToggleRealisticMaterials(enabled) => ctrl.set_realistic_materials(enabled),
                LensEditorEvent::Open3dViewer => ctrl.open_lens_3d_viewer(),
                LensEditorEvent::ImportLens => ctrl.prompt_import_lens(),
                LensEditorEvent::ExportLens(lens) => ctrl.prompt_export_lens_prescription(&lens),
                LensEditorEvent::SaveToLibrary(lens) => ctrl.save_lens_to_library(lens),
            }
        });
        editor.show();
        let _ = self.lens_editor.set(editor);
    }

    /// Opens or focuses the floating native macOS **Film Lab** Emulsion & Chemistry Designer window.
    pub fn open_film_editor(&self) {
        let (initial_stock, settings, presets) = {
            let st = self.state.borrow();
            let stock = st
                .session
                .as_ref()
                .and_then(PhotoSession::active_film)
                .or_else(|| st.engine.config.default_film_id.as_deref().and_then(|id| st.engine.find_any_film(id)))
                .unwrap_or_else(|| find_film("kodak-portra-400").expect("portra exists"));
            let settings = st.session.as_ref().map_or(st.engine.config.film_settings, |s| s.film_settings);
            (stock, settings, st.engine.all_films())
        };

        // Automatically activate the film on the session if the user opened Film Lab from Digital Off!
        let activated_from_off = {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_mut()
                && s.selected_film_id.is_none()
            {
                s.select_film_stock(initial_stock.clone());
                true
            } else {
                false
            }
        };
        if activated_from_off {
            self.render_and_sync();
        }

        if let Some(editor) = self.film_editor.get() {
            editor.sync_from_session(Some(&initial_stock), settings, presets);
            editor.show();
            return;
        }

        let mtm = self.mtm;
        let editor = FilmEditorWindow::new(mtm, initial_stock, settings, presets, move |event| {
            let ctrl = ACTIVE_CONTROLLER.with(|slot| slot.borrow().upgrade());
            let Some(ctrl) = ctrl else {
                return;
            };
            match event {
                FilmEditorEvent::LiveEdit { stock, settings, is_live_drag } => {
                    ctrl.apply_live_film_edit(stock, settings, is_live_drag)
                }
                FilmEditorEvent::ImportFilm => ctrl.prompt_import_film(),
                FilmEditorEvent::ExportFilm(stock) => ctrl.prompt_export_film_stock(&stock),
                FilmEditorEvent::SaveToLibrary(stock) => ctrl.save_film_to_library(stock),
            }
        });
        editor.show();
        let _ = self.film_editor.set(editor);
    }

    /// Applies a live custom emulsion edit from Film Lab onto the active session, using fast `17^3`
    /// live LUT baking during slider drags (~2 ms) and full `33^3` quality on release!
    pub fn apply_live_film_edit(&self, stock: FilmStock, settings: FilmProcessSettings, is_live_drag: bool) {
        {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_mut() {
                s.select_film_stock(stock);
                s.film_settings = settings;
            }
            st.engine.config.film_settings = settings;
        }
        self.render_frame_live(is_live_drag);
        self.sync_ui_only();
    }

    fn sync_film_editor_if_open(&self) {
        let Some(editor) = self.film_editor.get() else {
            return;
        };
        let (active_stock, settings, presets) = {
            let st = self.state.borrow();
            let stock = st
                .session
                .as_ref()
                .and_then(PhotoSession::active_film)
                .or_else(|| st.engine.config.default_film_id.as_deref().and_then(|id| st.engine.find_any_film(id)));
            let settings = st.session.as_ref().map_or(st.engine.config.film_settings, |s| s.film_settings);
            (stock, settings, st.engine.all_films())
        };
        editor.sync_from_session(active_stock.as_ref(), settings, presets);
    }

    fn save_film_to_library(&self, mut stock: FilmStock) {
        let result = {
            let mut st = self.state.borrow_mut();
            if stock.id.trim().is_empty() {
                stock.id = make_lens_slug(&stock.full_name);
            }
            let res = st.engine.save_custom_film(stock.clone()).map_err(|e| e.to_string());
            if res.is_ok() {
                if let Some(s) = st.session.as_mut() {
                    s.select_film_stock(stock.clone());
                }
                st.engine.config.default_film_id = Some(stock.id.clone());
                let _ = st.engine.config.save();
                st.status_message = Some(format!("Saved '{}' to Film Library", stock.full_name));
            }
            res
        };
        match result {
            Ok(_) => {
                self.render_and_sync();
                self.sync_film_editor_if_open();
            }
            Err(err) => self.show_error_alert("Could Not Save Film", &err),
        }
    }

    /// Presents a native `NSOpenPanel` for `.erisfilm` / `.json` film stock files.
    pub fn prompt_import_film(&self) {
        let panel = NSOpenPanel::openPanel(self.mtm);
        panel.setCanChooseFiles(true);
        panel.setCanChooseDirectories(false);
        panel.setAllowsMultipleSelection(false);
        panel.setTitle(Some(ns_string!("Import Custom Film Stock (.erisfilm)")));
        panel.setMessage(Some(ns_string!("Select an ErisCamera .erisfilm or .json film preset.")));

        let mut allowed_types = Vec::new();
        if let Some(ut) = UTType::typeWithFilenameExtension(ns_string!("erisfilm")) {
            allowed_types.push(ut);
        }
        let json_ut: &UTType = unsafe { UTTypeJSON };
        let mut refs: Vec<&UTType> = allowed_types.iter().map(|t| &**t).collect();
        refs.push(json_ut);
        let arr = NSArray::from_slice(&refs);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*arr];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        let result = {
            let mut st = self.state.borrow_mut();
            match st.engine.import_film_file(&path) {
                Ok(stock) => {
                    if let Some(s) = st.session.as_mut() {
                        s.select_film_stock(stock.clone());
                    }
                    st.engine.config.default_film_id = Some(stock.id.clone());
                    let _ = st.engine.config.save();
                    st.status_message = Some(format!("Imported film '{}'", stock.full_name));
                    Ok(())
                }
                Err(err) => Err(err.to_string()),
            }
        };
        match result {
            Ok(()) => {
                self.render_and_sync();
                self.sync_film_editor_if_open();
            }
            Err(err) => self.show_error_alert("Could Not Import Film", &err),
        }
    }

    /// Presents a native `NSSavePanel` to export the active session's film stock as `.erisfilm`.
    pub fn prompt_export_film(&self) {
        let maybe_stock = {
            let st = self.state.borrow();
            st.session
                .as_ref()
                .and_then(PhotoSession::active_film)
                .or_else(|| st.engine.config.default_film_id.as_deref().and_then(|id| st.engine.find_any_film(id)))
        };
        let Some(stock) = maybe_stock else {
            self.show_error_alert(
                "No Active Film Stock",
                "Select or create a film stock before exporting an .erisfilm file.",
            );
            return;
        };
        self.prompt_export_film_stock(&stock);
    }

    /// Presents a native `NSSavePanel` to export an explicit [`FilmStock`] as `.erisfilm` JSON.
    pub fn prompt_export_film_stock(&self, stock: &FilmStock) {
        let panel = NSSavePanel::savePanel(self.mtm);
        let default_name = format!("{}.erisfilm", make_lens_slug(&stock.id));
        panel.setTitle(Some(ns_string!("Export Film Stock (.erisfilm)")));
        panel.setNameFieldStringValue(&NSString::from_str(&default_name));
        panel.setAllowsOtherFileTypes(true);

        if let Some(eris_ut) = UTType::typeWithFilenameExtension(ns_string!("erisfilm")) {
            let json_ut: &UTType = unsafe { UTTypeJSON };
            let arr = NSArray::from_slice(&[&*eris_ut, json_ut]);
            unsafe {
                let _: () = msg_send![&*panel, setAllowedContentTypes: &*arr];
            }
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(mut out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };
        if out_path.extension().is_none() {
            out_path.set_extension("erisfilm");
        }

        let res = {
            let mut st = self.state.borrow_mut();
            let r = st.engine.export_film_file(stock, &out_path).map_err(|e| e.to_string());
            if r.is_ok() {
                let fname = out_path.file_name().and_then(|s| s.to_str()).unwrap_or("film.erisfilm");
                st.status_message = Some(format!("Exported {fname}"));
            }
            r
        };

        self.sync_ui_only();
        if let Err(err) = res {
            self.show_error_alert("Could Not Export Film", &err);
        }
    }

    /// Opens or focuses the floating interactive 3D Lens Viewer window.
    pub fn open_lens_3d_viewer(&self) {
        let (lens, f_stop) = {
            let st = self.state.borrow();
            let (lens_opt, f_stop) = active_lens_and_fstop(&st);
            (lens_opt.unwrap_or_else(zeiss_planar_50), f_stop)
        };

        if let Some(viewer) = self.lens_viewer_3d.get() {
            viewer.sync_lens(&lens, f_stop);
            viewer.show();
            return;
        }

        let render_fn: Render3dFn = Rc::new(|lens, f_stop, w, h, yaw_deg, pitch_deg, cutaway, show_rays| {
            render_lens_3d_rgba(
                lens,
                f_stop,
                w,
                h,
                Lens3dCamera { yaw_deg, pitch_deg, cutaway, show_rays, background_rgba: [10, 15, 26, 255] },
            )
        });

        let viewer = LensViewer3dWindow::new(
            self.mtm,
            lens,
            f_stop,
            render_fn,
            move |yaw_deg, pitch_deg, cutaway, show_rays| {
                let ctrl = ACTIVE_CONTROLLER.with(|slot| slot.borrow().upgrade());
                if let Some(ctrl) = ctrl {
                    ctrl.prompt_and_save_3d_png(Lens3dCamera {
                        yaw_deg,
                        pitch_deg,
                        cutaway,
                        show_rays,
                        background_rgba: [10, 15, 26, 255],
                    });
                }
            },
        );
        viewer.show();
        let _ = self.lens_viewer_3d.set(viewer);
    }

    /// Applies a live lens edit from the Lens Lab window directly onto the active session and
    /// renders the live Metal viewport via fast RAM-only PSF tracing during drags.
    pub fn apply_live_lens_edit(&self, edited_lens: LensPrescription, is_live_drag: bool) {
        {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_mut() {
                let cur_f = s.f_stop;
                s.selected_lens_id = Some(edited_lens.id.clone());
                s.active_lens_override = Some(edited_lens);
                s.set_f_stop(cur_f);
            }
        }
        self.render_frame_live(is_live_drag);
        self.sync_ui_only();
        self.sync_lens_3d_viewer_if_open();
    }

    fn edit_active_lens_live(&self, is_live_drag: bool, f: impl FnOnce(&mut LensPrescription)) {
        {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_mut()
                && let Some(mut lens) = s.active_lens()
            {
                f(&mut lens);
                s.active_lens_override = Some(lens);
            }
        }
        self.render_frame_live(is_live_drag);
        self.sync_ui_only();
        self.sync_lens_editor_if_open();
        self.sync_lens_3d_viewer_if_open();
    }

    fn sync_lens_editor_if_open(&self) {
        let Some(editor) = self.lens_editor.get() else {
            return;
        };
        let (active_lens, f_stop, realistic_materials, presets) = {
            let st = self.state.borrow();
            let (lens, f_stop) = active_lens_and_fstop(&st);
            let realistic = st.session.as_ref().map_or(st.engine.config.realistic_materials, |s| s.realistic_materials);
            (lens, f_stop, realistic, st.engine.all_lenses())
        };
        editor.sync_from_session(active_lens.as_ref(), f_stop, realistic_materials, presets);
    }

    fn sync_lens_3d_viewer_if_open(&self) {
        let Some(viewer) = self.lens_viewer_3d.get() else {
            return;
        };
        let (active_lens, f_stop) = {
            let st = self.state.borrow();
            active_lens_and_fstop(&st)
        };
        if let Some(lens) = active_lens {
            viewer.sync_lens(&lens, f_stop);
        }
    }

    fn save_lens_to_library(&self, mut lens: LensPrescription) {
        let result = {
            let mut st = self.state.borrow_mut();
            if let Some(s) = st.session.as_ref() {
                bake_session_perspective_into_lens(s, &mut lens);
            }
            if lens.id.trim().is_empty() {
                lens.id = make_lens_slug(&lens.full_name);
            }
            let res = st.engine.save_custom_lens(lens.clone()).map_err(|e| e.to_string());
            if res.is_ok() {
                if let Some(s) = st.session.as_mut() {
                    s.select_lens_prescription(lens.clone());
                }
                st.engine.config.default_lens_id = Some(lens.id.clone());
                let _ = st.engine.config.save();
                st.status_message = Some(format!("Saved '{}' to Library", lens.full_name));
            }
            res
        };
        match result {
            Ok(_) => {
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
                self.sync_lens_picker_if_open(true, false);
            }
            Err(err) => {
                self.show_error_alert("Could Not Save Lens", &err);
            }
        }
    }

    fn viewport_size_pt(&self) -> (f32, f32) {
        self.ui
            .get()
            .map(|u| {
                let sz = u.viewport.bounds().size;
                (sz.width.max(1.0) as f32, sz.height.max(1.0) as f32)
            })
            .unwrap_or((1000.0, 780.0))
    }

    /// Runs GPU optical rendering for the active session, presents onto the Metal surface, and
    /// syncs all native AppKit chrome, toolbar, inspector, and HUD overlays.
    pub fn render_and_sync(&self) {
        self.render_frame_only();
        self.sync_ui_only();
    }

    fn render_frame_only(&self) {
        self.render_frame_live(false);
    }

    fn render_frame_live(&self, fast_live: bool) {
        let banner_h = {
            let mut st = self.state.borrow_mut();
            let AppState { engine, renderer, surface, session, transform, last_timing, space_bypass_held, .. } =
                &mut *st;
            let Some(sess) = session.as_ref() else {
                return;
            };

            if *space_bypass_held {
                let upload_id = sess.photo_id.wrapping_mul(2);
                if renderer.upload_photo(upload_id, &sess.preview_image, &sess.preview_depth).is_ok() {
                    let mut params = sess.build_render_params(BokehQuality::Interactive);
                    params.view_mode = ViewMode::Bypass;
                    if let Ok(timing) = renderer.render_to_texture(&params) {
                        *last_timing = Some(timing);
                    }
                    if let Some(surf) = surface.as_mut() {
                        let _ = renderer.present_to_surface(surf, *transform);
                    }
                }
            } else if let Ok(timing) = engine.render_session_to_texture_live(renderer, sess, fast_live) {
                *last_timing = Some(timing);
                if let Some(surf) = surface.as_mut() {
                    let _ = renderer.present_to_surface(surf, *transform);
                }
            }
            renderer.top_banner_height()
        };
        if let Some(ui) = self.ui.get() {
            ui.viewport.set_banner_height(banner_h);
        }
    }

    fn present_current_frame(&self) {
        let mut st = self.state.borrow_mut();
        let AppState { renderer, surface, transform, .. } = &mut *st;
        if let Some(surf) = surface.as_mut()
            && renderer.photo_dimensions().is_some()
        {
            let _ = renderer.present_to_surface(surf, *transform);
        }
    }

    fn sync_ui_only(&self) {
        // Build owned snapshot inside tight borrow scope, then drop `st` BEFORE calling AppKit!
        let snap = {
            let st = self.state.borrow();
            match st.session.as_ref() {
                Some(sess) => build_ui_sync_snapshot(&st, sess),
                None => build_empty_ui_sync_snapshot(&st),
            }
        };
        let Some(ui) = self.ui.get() else {
            return;
        };

        ui.window.setTitle(&NSString::from_str(&snap.window_title));
        ui.window.setSubtitle(&NSString::from_str(&snap.window_subtitle));
        ui.toolbar.sync_view_mode(snap.effective_view_mode);
        ui.toolbar.sync_advanced_mode(snap.advanced_mode);
        ui.inspector.sync(&snap.inspector);
        if let Some(hud) = snap.hud {
            ui.viewport.update_hud(hud);
        } else {
            ui.viewport.show_empty_state(snap.empty_status.as_deref(), snap.empty_busy);
        }
    }

    fn sync_hud_only(&self) {
        let hud = {
            let st = self.state.borrow();
            st.session.as_ref().map(|sess| build_hud_state(&st, sess))
        };
        if let (Some(hud), Some(ui)) = (hud, self.ui.get()) {
            ui.viewport.update_hud(hud);
        }
    }

    /// Presents a filtered macOS `NSOpenPanel` (called strictly with zero RefCell borrows held).
    fn prompt_open_photo(&self) -> Option<PathBuf> {
        let panel = NSOpenPanel::openPanel(self.mtm);
        panel.setCanChooseFiles(true);
        panel.setCanChooseDirectories(false);
        panel.setAllowsMultipleSelection(false);
        panel.setTitle(Some(ns_string!("Open Photograph")));
        panel.setMessage(Some(ns_string!("Select a RAW, DNG, HEIC, JPEG, PNG, or TIFF photograph.")));

        let img_type: &UTType = unsafe { UTTypeImage };
        let raw_type: &UTType = unsafe { UTTypeRAWImage };
        let allowed = NSArray::from_slice(&[img_type, raw_type]);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*allowed];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return None;
        }
        panel.URL()?.path().map(|p| PathBuf::from(p.to_string()))
    }

    /// Presents an `NSSavePanel` with a smart format selector, renders full-resolution on Metal,
    /// and writes the file off-thread.
    fn prompt_and_export_photo(&self) {
        let (suggested_stem, default_format) = {
            let st = self.state.borrow();
            let Some(sess) = st.session.as_ref() else {
                return;
            };
            let stem = sess
                .source_path
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .map(|s| format!("{s}-eriscamera"))
                .unwrap_or_else(|| "eriscamera-render".to_string());
            let fmt = smart_export_format(sess.source_path.as_deref(), sess.full_photo.metadata.is_raw);
            (stem, fmt)
        };

        let default_idx: isize = match default_format {
            ExportFormat::Jpeg { .. } => 0,
            ExportFormat::Heic { .. } => 1,
            ExportFormat::Png8 => 2,
            ExportFormat::Png16 => 3,
            ExportFormat::Tiff16 => 4,
            ExportFormat::Tiff32Float => 5,
            ExportFormat::Dng16 => 6,
            ExportFormat::DngFloat32 => 7,
        };
        let default_ext = default_format.file_extension();

        let format_for_idx = |idx: isize| -> (ExportFormat, &'static str) {
            match idx {
                1 => (ExportFormat::Heic { quality: 90 }, "heic"),
                2 => (ExportFormat::Png8, "png"),
                3 => (ExportFormat::Png16, "png"),
                4 => (ExportFormat::Tiff16, "tiff"),
                5 => (ExportFormat::Tiff32Float, "tiff"),
                6 => (ExportFormat::Dng16, "dng"),
                7 => (ExportFormat::DngFloat32, "dng"),
                _ => (ExportFormat::Jpeg { quality: 92 }, "jpg"),
            }
        };

        let apply_panel_format = |panel: &NSSavePanel, idx: isize| {
            let (_, ext) = format_for_idx(idx);
            let heic_ut = UTType::typeWithIdentifier(ns_string!("public.heic"));
            let dng_ut = UTType::typeWithFilenameExtension(ns_string!("dng"));
            let ut_ref: Option<&UTType> = match idx {
                1 => heic_ut.as_deref(),
                2 | 3 => Some(unsafe { UTTypePNG }),
                4 | 5 => Some(unsafe { UTTypeTIFF }),
                6 | 7 => dng_ut.as_deref().or(Some(unsafe { UTTypeRAWImage })),
                _ => Some(unsafe { UTTypeJPEG }),
            };
            if let Some(ut) = ut_ref {
                let arr = NSArray::from_slice(&[ut]);
                unsafe {
                    let _: () = msg_send![panel, setAllowedContentTypes: &*arr];
                }
            }
            let current_name = panel.nameFieldStringValue().to_string();
            let current_stem = PathBuf::from(&current_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(&suggested_stem)
                .to_string();
            panel.setNameFieldStringValue(&NSString::from_str(&format!("{current_stem}.{ext}")));
        };

        // Run NSSavePanel strictly outside any RefCell borrow!
        let panel = NSSavePanel::savePanel(self.mtm);
        panel.setTitle(Some(ns_string!("Export Rendered Photograph")));
        panel.setNameFieldStringValue(&NSString::from_str(&format!("{suggested_stem}.{default_ext}")));

        // Format selector accessory view using native semantic `labelColor` for Light & Dark Mode.
        let acc = NSView::initWithFrame(NSView::alloc(self.mtm), CGRect::new(CGPoint::ZERO, CGSize::new(364.0, 38.0)));
        let lbl = make_semantic_label(
            self.mtm,
            "Format:",
            &font_ui(12.0, weight_medium()),
            &color_label(),
            NSTextAlignment::Right,
        );
        lbl.setFrame(CGRect::new(CGPoint::new(6.0, 10.0), CGSize::new(60.0, 18.0)));
        acc.addSubview(&lbl);

        let popup = NSPopUpButton::initWithFrame_pullsDown(
            NSPopUpButton::alloc(self.mtm),
            CGRect::new(CGPoint::new(72.0, 6.0), CGSize::new(284.0, 26.0)),
            false,
        );
        let titles = [
            NSString::from_str("JPEG (92% · Compact)"),
            NSString::from_str("HEIC (90% · Apple Compact)"),
            NSString::from_str("PNG 8-bit (Lossless)"),
            NSString::from_str("PNG 16-bit (Archival)"),
            NSString::from_str("TIFF 16-bit (Archival)"),
            NSString::from_str("TIFF 32-bit Float (Linear HDR)"),
            NSString::from_str("Linear DNG 16-bit (RAW Pass-Through)"),
            NSString::from_str("Linear DNG 32-bit Float (HDR RAW)"),
        ];
        popup.addItemsWithTitles(&NSArray::from_retained_slice(&titles));
        popup.selectItemAtIndex(default_idx);
        apply_panel_format(&panel, default_idx);

        let panel_ref = panel.clone();
        let popup_ref = popup.clone();
        let stem_clone = suggested_stem.clone();
        let popup_action = Action::new(self.mtm, move || {
            let idx = popup_ref.indexOfSelectedItem();
            let (_, ext) = match idx {
                1 => (ExportFormat::Heic { quality: 90 }, "heic"),
                2 => (ExportFormat::Png8, "png"),
                3 => (ExportFormat::Png16, "png"),
                4 => (ExportFormat::Tiff16, "tiff"),
                5 => (ExportFormat::Tiff32Float, "tiff"),
                6 => (ExportFormat::Dng16, "dng"),
                7 => (ExportFormat::DngFloat32, "dng"),
                _ => (ExportFormat::Jpeg { quality: 92 }, "jpg"),
            };
            let heic_ut = UTType::typeWithIdentifier(ns_string!("public.heic"));
            let dng_ut = UTType::typeWithFilenameExtension(ns_string!("dng"));
            let ut_ref: Option<&UTType> = match idx {
                1 => heic_ut.as_deref(),
                2 | 3 => Some(unsafe { UTTypePNG }),
                4 | 5 => Some(unsafe { UTTypeTIFF }),
                6 | 7 => dng_ut.as_deref().or(Some(unsafe { UTTypeRAWImage })),
                _ => Some(unsafe { UTTypeJPEG }),
            };
            if let Some(ut) = ut_ref {
                let arr = NSArray::from_slice(&[ut]);
                unsafe {
                    let _: () = msg_send![&*panel_ref, setAllowedContentTypes: &*arr];
                }
            }
            let current_name = panel_ref.nameFieldStringValue().to_string();
            let cur_stem = PathBuf::from(&current_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(&stem_clone)
                .to_string();
            panel_ref.setNameFieldStringValue(&NSString::from_str(&format!("{cur_stem}.{ext}")));
        });
        unsafe {
            popup.setTarget(Some(&popup_action));
            popup.setAction(Some(objc2::sel!(run:)));
        }

        acc.addSubview(&popup);
        panel.setAccessoryView(Some(&acc));

        NSApplication::sharedApplication(self.mtm).activate();
        let response = panel.runModal();
        drop(popup_action);
        if response != NSModalResponseOK {
            return;
        }
        let Some(mut out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        let (format, ext) = format_for_idx(popup.indexOfSelectedItem());
        out_path.set_extension(ext);

        // Render full-resolution buffer on Metal, then encode + write off-thread.
        let render_res = {
            let mut st = self.state.borrow_mut();
            let AppState { engine, renderer, session, status_message, .. } = &mut *st;
            let Some(sess) = session.as_ref() else {
                return;
            };
            *status_message = Some(if format.is_linear_raw() {
                "Exporting Linear RAW pass-through…".to_string()
            } else {
                "Exporting full-resolution…".to_string()
            });
            let res = if format.is_linear_raw() {
                engine.render_session_linear_passthrough_readback(renderer, sess, true)
            } else {
                engine.render_session_readback(renderer, sess, true)
            };
            (
                res,
                sess.view_mode,
                sess.selected_lens_id.is_none(),
                sess.active_film().is_some(),
                sess.film_summary_label(),
                sess.character.tonemap_curve,
                sess.character.highlight_rolloff,
                sess.output_color_space,
                sess.show_lens_banner,
                sess.active_lens(),
                sess.f_stop,
                sess.focus_distance_m,
                sess.export_metadata(),
            )
        };
        self.sync_ui_only();

        let (
            readback,
            view_mode,
            is_bypass_lens,
            has_film,
            film_note,
            curve,
            rolloff,
            color_space,
            show_lens_banner,
            active_lens,
            f_stop,
            focus_distance_m,
            export_meta,
        ) = render_res;
        match readback {
            Ok(rendered) => {
                let (tonemap, eff_rolloff) = match view_mode {
                    ViewMode::DepthHeatmap => (ToneMapCurve::None, 0.0),
                    ViewMode::Bypass => (ToneMapCurve::Natural, 1.0),
                    _ if has_film || is_bypass_lens => (ToneMapCurve::Natural, 1.0),
                    _ => (curve, rolloff),
                };
                thread::spawn(move || {
                    let enc = if format.is_linear_raw() {
                        export_image_with_metadata(
                            &out_path,
                            &rendered.linear,
                            format,
                            ToneMapCurve::None,
                            0.0,
                            color_space,
                            Some(&export_meta),
                        )
                        .map_err(|e| e.to_string())
                    } else {
                        let banner = if show_lens_banner {
                            Some(render_lens_and_film_banner_rgba8(
                                active_lens.as_ref(),
                                film_note.as_deref(),
                                f_stop,
                                focus_distance_m,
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
                                        &out_path,
                                        rendered.linear.width,
                                        rendered.linear.height + banner_h,
                                        &combined,
                                        format,
                                        color_space,
                                        Some(&export_meta),
                                    )
                                    .map_err(|e| e.to_string())
                                } else {
                                    export_rgba8_display_with_metadata(
                                        &out_path,
                                        rendered.linear.width,
                                        rendered.linear.height,
                                        &rendered.srgb_rgba8,
                                        format,
                                        color_space,
                                        Some(&export_meta),
                                    )
                                    .map_err(|e| e.to_string())
                                }
                            }
                            ExportFormat::Png16 | ExportFormat::Tiff16 => {
                                if let Some((banner_h, banner_rgba)) = banner {
                                    let combined = prepend_banner_linear(&banner_rgba, banner_h, &rendered.linear);
                                    export_image_with_metadata(
                                        &out_path,
                                        &combined,
                                        format,
                                        tonemap,
                                        eff_rolloff,
                                        color_space,
                                        Some(&export_meta),
                                    )
                                    .map_err(|e| e.to_string())
                                } else {
                                    export_image_with_metadata(
                                        &out_path,
                                        &rendered.linear,
                                        format,
                                        tonemap,
                                        eff_rolloff,
                                        color_space,
                                        Some(&export_meta),
                                    )
                                    .map_err(|e| e.to_string())
                                }
                            }
                            ExportFormat::Tiff32Float | ExportFormat::Dng16 | ExportFormat::DngFloat32 => {
                                unreachable!("handled by is_linear_raw branch")
                            }
                        }
                    };
                    let size_label = fs::metadata(&out_path).map(|m| format_file_size(m.len())).unwrap_or_default();
                    let fname = out_path.file_name().and_then(|s| s.to_str()).unwrap_or("export").to_string();
                    on_main_controller(move |ctrl| {
                        let mut err_msg = None;
                        {
                            let mut st = ctrl.state.borrow_mut();
                            match enc {
                                Ok(()) => {
                                    st.status_message = Some(if size_label.is_empty() {
                                        format!("Exported {fname}")
                                    } else {
                                        format!("Exported {fname} ({size_label})")
                                    });
                                }
                                Err(err) => {
                                    st.status_message = Some(format!("Export failed: {err}"));
                                    err_msg = Some(err);
                                }
                            }
                        }
                        ctrl.render_and_sync();
                        if let Some(err) = err_msg {
                            ctrl.show_error_alert("Export Failed", &err);
                        }
                    });
                });
            }
            Err(err) => {
                let msg = err.to_string();
                self.state.borrow_mut().status_message = Some(format!("Export failed: {msg}"));
                self.sync_ui_only();
                self.show_error_alert("Export Failed", &msg);
            }
        }
    }

    /// Prompts for a PNG path and writes a high-resolution H&D sensitometric curve & emulsion
    /// cross-section diagram for the currently selected photographic film stock.
    fn prompt_and_save_film_diagram(&self) {
        let info = {
            let st = self.state.borrow();
            let stock = st
                .session
                .as_ref()
                .and_then(PhotoSession::active_film)
                .or_else(|| st.engine.config.default_film_id.as_deref().and_then(find_film));
            let settings = st.session.as_ref().map_or(st.engine.config.film_settings, |s| s.film_settings);
            stock.map(|s| (s, settings))
        };
        let Some((stock, settings)) = info else {
            return;
        };

        let panel = NSSavePanel::savePanel(self.mtm);
        let default_name = format!("{}-hd-diagram.png", stock.id);
        panel.setTitle(Some(ns_string!("Save Film H&D & Emulsion Diagram")));
        panel.setNameFieldStringValue(&NSString::from_str(&default_name));
        let png_type: &UTType = unsafe { UTTypePNG };
        let png_arr = NSArray::from_slice(&[png_type]);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*png_arr];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        {
            let mut st = self.state.borrow_mut();
            st.status_message = Some(format!("Rendering {} H&D diagram…", stock.short_name));
        }
        self.sync_ui_only();

        thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                let bytes = render_film_diagram_png(&stock, &settings, 1440, 720).map_err(|e| e.to_string())?;
                fs::write(&out_path, &bytes).map_err(|e| e.to_string())?;
                Ok(out_path.file_name().and_then(|s| s.to_str()).unwrap_or("film-diagram.png").to_string())
            })();

            on_main_controller(move |ctrl| {
                let mut err_msg = None;
                {
                    let mut st = ctrl.state.borrow_mut();
                    match result {
                        Ok(fname) => st.status_message = Some(format!("Saved {fname}")),
                        Err(err) => {
                            st.status_message = Some(format!("Save failed: {err}"));
                            err_msg = Some(err);
                        }
                    }
                }
                ctrl.sync_ui_only();
                if let Some(err) = err_msg {
                    ctrl.show_error_alert("Could Not Save Film Diagram", &err);
                }
            });
        });
    }

    /// Prompts for a PNG path and writes either the optical cross-section ray diagram or PSF contact sheet.
    fn prompt_and_save_diagram(&self, is_psf: bool) {
        let info = {
            let st = self.state.borrow();
            let (lens_opt, f_stop) = active_lens_and_fstop(&st);
            let focus_m = st.session.as_ref().map_or(2.0, |s| s.focus_distance_m);
            lens_opt.map(|lens| (lens, f_stop, focus_m))
        };
        let Some((lens, f_stop, focus_m)) = info else {
            return;
        };

        let panel = NSSavePanel::savePanel(self.mtm);
        let default_name =
            if is_psf { format!("{}-psf-gallery.png", lens.id) } else { format!("{}-ray-diagram.png", lens.id) };
        panel.setTitle(Some(&NSString::from_str(if is_psf {
            "Save 7-λ PSF Gallery"
        } else {
            "Save Optical Ray Diagram"
        })));
        panel.setNameFieldStringValue(&NSString::from_str(&default_name));
        let png_type: &UTType = unsafe { UTTypePNG };
        let png_arr = NSArray::from_slice(&[png_type]);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*png_arr];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        {
            let mut st = self.state.borrow_mut();
            st.status_message = Some(if is_psf {
                "Tracing 7-λ PSF gallery…".into()
            } else {
                "Rendering optical ray diagram…".into()
            });
        }
        self.sync_ui_only();

        thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                let bytes = if is_psf {
                    let stops: Vec<f64> = lens.aperture_stops.iter().take(4).map(|&s| f64::from(s)).collect();
                    render_psf_gallery_png(&lens, f64::from(focus_m).max(0.5), &stops).map_err(|e| e.to_string())?
                } else {
                    render_ray_diagram_png(&lens, f64::from(f_stop), 1440, 720).map_err(|e| e.to_string())?
                };
                fs::write(&out_path, &bytes).map_err(|e| e.to_string())?;
                Ok(out_path.file_name().and_then(|s| s.to_str()).unwrap_or("diagram.png").to_string())
            })();

            on_main_controller(move |ctrl| {
                let mut err_msg = None;
                {
                    let mut st = ctrl.state.borrow_mut();
                    match result {
                        Ok(fname) => st.status_message = Some(format!("Saved {fname}")),
                        Err(err) => {
                            st.status_message = Some(format!("Save failed: {err}"));
                            err_msg = Some(err);
                        }
                    }
                }
                ctrl.sync_ui_only();
                if let Some(err) = err_msg {
                    ctrl.show_error_alert("Could Not Save Diagram", &err);
                }
            });
        });
    }

    /// Prompts for a PNG path and writes a high-resolution 1600×1120 3D lens cutaway render.
    fn prompt_and_save_3d_png(&self, camera: Lens3dCamera) {
        let (lens, f_stop) = if let Some(viewer) = self.lens_viewer_3d.get() {
            viewer.current_lens_and_f_stop()
        } else {
            let st = self.state.borrow();
            let lens = st.session.as_ref().and_then(PhotoSession::active_lens).unwrap_or_else(zeiss_planar_50);
            let f_stop = st.session.as_ref().map_or(1.4, |s| s.f_stop);
            (lens, f_stop)
        };

        let panel = NSSavePanel::savePanel(self.mtm);
        let default_name = format!("{}-3d.png", lens.id);
        panel.setTitle(Some(ns_string!("Export 3D Lens Render")));
        panel.setNameFieldStringValue(&NSString::from_str(&default_name));
        let png_type: &UTType = unsafe { UTTypePNG };
        let png_arr = NSArray::from_slice(&[png_type]);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*png_arr];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        {
            let mut st = self.state.borrow_mut();
            st.status_message = Some("Rendering 3D lens PNG…".into());
        }
        self.sync_ui_only();

        thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                let bytes =
                    render_lens_3d_png(&lens, f64::from(f_stop), 1600, 1120, camera).map_err(|e| e.to_string())?;
                fs::write(&out_path, &bytes).map_err(|e| e.to_string())?;
                Ok(out_path.file_name().and_then(|s| s.to_str()).unwrap_or("lens-3d.png").to_string())
            })();

            on_main_controller(move |ctrl| {
                let mut err_msg = None;
                {
                    let mut st = ctrl.state.borrow_mut();
                    match result {
                        Ok(fname) => st.status_message = Some(format!("Saved {fname}")),
                        Err(err) => {
                            st.status_message = Some(format!("Save failed: {err}"));
                            err_msg = Some(err);
                        }
                    }
                }
                ctrl.sync_ui_only();
                if let Some(err) = err_msg {
                    ctrl.show_error_alert("Could Not Export 3D Render", &err);
                }
            });
        });
    }

    /// Presents a native `NSOpenPanel` for `.erislens` / `.json` files (strictly zero RefCell borrows held!),
    /// imports the prescription into the library, and activates it immediately on the current session.
    pub fn prompt_import_lens(&self) {
        let panel = NSOpenPanel::openPanel(self.mtm);
        panel.setCanChooseFiles(true);
        panel.setCanChooseDirectories(false);
        panel.setAllowsMultipleSelection(false);
        panel.setTitle(Some(ns_string!("Import Optical Lens Prescription")));
        panel.setMessage(Some(ns_string!(
            "Select a Zemax (.zmx), PBRT (.dat), PhotonsToPhotos (.txt), or ErisCamera (.erislens / .json) file."
        )));

        let mut allowed_types = Vec::new();
        for ext in ["erislens", "zmx", "dat", "txt"] {
            if let Some(ut) = UTType::typeWithFilenameExtension(&NSString::from_str(ext)) {
                allowed_types.push(ut);
            }
        }
        let json_ut: &UTType = unsafe { UTTypeJSON };
        let plain_ut: &UTType = unsafe { UTTypePlainText };
        let mut refs: Vec<&UTType> = allowed_types.iter().map(|t| &**t).collect();
        refs.push(json_ut);
        refs.push(plain_ut);
        let arr = NSArray::from_slice(&refs);
        unsafe {
            let _: () = msg_send![&*panel, setAllowedContentTypes: &*arr];
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };

        let result = {
            let mut st = self.state.borrow_mut();
            match st.engine.import_lens_file(&path) {
                Ok(lens) => {
                    if let Some(s) = st.session.as_mut() {
                        s.select_lens_prescription(lens.clone());
                        s.perspective_warp_override = None;
                    }
                    st.engine.config.default_lens_id = Some(lens.id.clone());
                    let _ = st.engine.config.save();
                    st.status_message = Some(format!("Imported '{}'", lens.full_name));
                    Ok(())
                }
                Err(err) => Err(err.to_string()),
            }
        };

        match result {
            Ok(()) => {
                self.render_and_sync();
                self.sync_lens_editor_if_open();
                self.sync_lens_3d_viewer_if_open();
                self.sync_lens_picker_if_open(true, false);
                if let Some(p) = self.lens_picker.get()
                    && p.is_visible()
                {
                    p.set_filter(LensPickerFilter::Custom);
                }
            }
            Err(err) => {
                self.show_error_alert("Could Not Import Lens", &err);
            }
        }
    }

    /// Presents a native `NSSavePanel` to export the active session's lens as `.erislens` JSON
    /// (strictly zero RefCell borrows held!).
    pub fn prompt_export_lens(&self) {
        let maybe_lens = {
            let st = self.state.borrow();
            st.session.as_ref().and_then(|s| {
                let mut lens = s.active_lens()?;
                bake_session_perspective_into_lens(s, &mut lens);
                Some(lens)
            })
        };
        let Some(lens) = maybe_lens else {
            self.show_error_alert(
                "No Active Lens",
                "Select a physical or lab lens before exporting an .erislens file.",
            );
            return;
        };
        self.prompt_export_lens_prescription(&lens);
    }

    /// Presents a native `NSSavePanel` to export an explicit [`LensPrescription`] as `.erislens` JSON.
    pub fn prompt_export_lens_prescription(&self, lens: &LensPrescription) {
        let mut to_export = lens.clone();
        to_export.recompute_element_counts();

        let panel = NSSavePanel::savePanel(self.mtm);
        let default_name = format!("{}.erislens", make_lens_slug(&to_export.id));
        panel.setTitle(Some(ns_string!("Export Lens Prescription (.erislens)")));
        panel.setNameFieldStringValue(&NSString::from_str(&default_name));
        panel.setAllowsOtherFileTypes(true);

        if let Some(eris_ut) = UTType::typeWithFilenameExtension(ns_string!("erislens")) {
            let json_ut: &UTType = unsafe { UTTypeJSON };
            let arr = NSArray::from_slice(&[&*eris_ut, json_ut]);
            unsafe {
                let _: () = msg_send![&*panel, setAllowedContentTypes: &*arr];
            }
        }

        NSApplication::sharedApplication(self.mtm).activate();
        if panel.runModal() != NSModalResponseOK {
            return;
        }
        let Some(mut out_path) = panel.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())) else {
            return;
        };
        if out_path.extension().is_none() {
            out_path.set_extension("erislens");
        }

        let res = {
            let mut st = self.state.borrow_mut();
            let r = st.engine.export_lens_file(&to_export, &out_path).map_err(|e| e.to_string());
            if r.is_ok() {
                let fname = out_path.file_name().and_then(|s| s.to_str()).unwrap_or("lens.erislens");
                st.status_message = Some(format!("Exported {fname}"));
            }
            r
        };

        self.sync_ui_only();
        if let Err(err) = res {
            self.show_error_alert("Could Not Export Lens", &err);
        }
    }

    fn show_error_alert(&self, title: &str, detail: &str) {
        let alert = NSAlert::new(self.mtm);
        alert.setAlertStyle(NSAlertStyle::Warning);
        alert.setMessageText(&NSString::from_str(title));
        alert.setInformativeText(&NSString::from_str(detail));
        alert.addButtonWithTitle(ns_string!("OK"));
        NSApplication::sharedApplication(self.mtm).activate();
        alert.runModal();
    }
}

fn bake_session_perspective_into_lens(sess: &PhotoSession, lens: &mut LensPrescription) {
    if let Some(pw) = sess.perspective_warp_override.filter(|v| v.is_finite()) {
        let clamped = pw.clamp(-1.0, 1.0);
        if clamped < -0.02 {
            lens.perspective_mode = PerspectiveMode::Telecentric;
            lens.hypercentric_strength = clamped.abs();
        } else if clamped > 0.02 {
            lens.perspective_mode = PerspectiveMode::Hypercentric;
            lens.hypercentric_strength = clamped;
        } else {
            lens.perspective_mode = PerspectiveMode::Entocentric;
            lens.hypercentric_strength = 0.0;
        }
    }
}

fn active_lens_and_fstop(st: &AppState) -> (Option<LensPrescription>, f32) {
    if let Some(sess) = st.session.as_ref() {
        return (sess.active_lens(), sess.f_stop);
    }
    let lens = st
        .engine
        .config
        .default_lens_id
        .as_deref()
        .and_then(|id| st.engine.all_lenses().into_iter().find(|l| l.id == id));
    let f_stop = match lens.as_ref() {
        Some(l) => st.engine.config.default_aperture.clamp(l.max_aperture as f32, 22.0),
        None => st.engine.config.default_aperture.max(1.4),
    };
    (lens, f_stop)
}

fn build_empty_ui_sync_snapshot(st: &AppState) -> UiSyncSnapshot {
    let (active_lens, f_stop) = active_lens_and_fstop(st);
    let tier = st.engine.config.depth_model;
    let res = st.engine.config.depth_resolution;
    let reg = &st.engine.registry;
    let advanced_mode = st.engine.config.advanced_mode;

    let mut window_title = format_window_title(active_lens.as_ref(), f_stop);
    let active_film = st.engine.config.default_film_id.as_deref().and_then(|id| st.engine.find_any_film(id));
    if let Some(stock) = active_film.as_ref() {
        window_title = format!("{window_title} · {}", stock.short_name);
    }
    let window_subtitle = if let Some((comp, frac)) = st.download_progress {
        format!("Downloading {}… {}%", comp.display_name(), (frac * 100.0).round() as u32)
    } else if let Some(msg) = st.status_message.as_ref() {
        msg.clone()
    } else {
        "Open a photograph (⌘O) or drag and drop onto the canvas".to_string()
    };

    let custom_lenses: Vec<(String, String)> =
        st.engine.custom_lenses().iter().map(|l| (l.id.clone(), l.full_name.clone())).collect();
    let custom_films: Vec<(String, String)> =
        st.engine.custom_films().iter().map(|f| (f.id.clone(), f.short_name.clone())).collect();

    let inspector = InspectorSyncState {
        exif_badge: "No Photo".to_string(),
        exif_telemetry: "No camera EXIF loaded".to_string(),
        is_raw: false,
        raw_decode_mode: st.engine.config.raw_decode_mode,
        has_embedded_depth: false,
        has_native_lens_opcodes: false,
        subtract_native_blur: st.engine.config.subtract_native_blur,
        compensate_taking_lens: st.engine.config.compensate_taking_lens,
        preserve_exif_on_export: st.engine.config.preserve_exif_on_export,
        selected_lens_id: st.engine.config.default_lens_id.clone(),
        active_lens,
        f_stop,
        distance_mapping: st.engine.config.distance_mapping,
        focus_distance_m: 2.0,
        focus_point_count: 0,
        character: st.engine.config.character,
        realistic_materials: st.engine.config.realistic_materials,
        show_lens_banner: st.engine.config.show_lens_banner,
        selected_film_id: st.engine.config.default_film_id.clone(),
        active_film,
        custom_films,
        film_settings: st.engine.config.film_settings,
        depth_backend_name: "No Photo".to_string(),
        selected_tier: tier,
        selected_res: res,
        tier_installed: [
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Small)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Base)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Large)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Huge)),
        ],
        fov_installed: reg.is_installed(ModelComponent::Fov),
        busy_depth: st.busy_depth,
        downloading: st.download_progress,
        advanced_mode,
        custom_lenses,
        unconstrained_aperture: false,
        perspective_mode: PerspectiveMode::Entocentric,
        perspective_warp: 0.0,
    };

    let empty_busy = st.busy_depth || st.download_progress.is_some();
    let empty_status = if let Some((comp, frac)) = st.download_progress {
        Some(format!("Downloading {}… {}%", comp.display_name(), (frac * 100.0).round() as u32))
    } else {
        st.status_message.clone()
    };

    UiSyncSnapshot {
        window_title,
        window_subtitle,
        effective_view_mode: ViewMode::Rendered,
        advanced_mode,
        inspector,
        hud: None,
        empty_status,
        empty_busy,
    }
}

fn build_ui_sync_snapshot(st: &AppState, sess: &PhotoSession) -> UiSyncSnapshot {
    let active_lens = sess.active_lens();
    let tier = st.engine.config.depth_model;
    let res = st.engine.config.depth_resolution;
    let reg = &st.engine.registry;
    let advanced_mode = st.engine.config.advanced_mode;

    let mut window_title = format_window_title(active_lens.as_ref(), sess.f_stop);
    if let Some(stock) = sess.active_film() {
        window_title = format!("{window_title} · {}", stock.short_name);
    }
    let window_subtitle = if let Some((comp, frac)) = st.download_progress {
        format!("Downloading {}… {}%", comp.display_name(), (frac * 100.0).round() as u32)
    } else if st.busy_depth {
        st.status_message.clone().unwrap_or_else(|| format!("Estimating Depth Pro 2 {}…", tier_label(tier)))
    } else {
        let meta = &sess.full_photo.metadata;
        let depth_tag = sess.full_depth.backend_name.as_str();
        format!("{} · {}×{} · {} · {depth_tag}", sess.display_name, meta.width, meta.height, sess.source_lens_badge())
    };

    let effective_view_mode = if st.space_bypass_held { ViewMode::Bypass } else { sess.view_mode };

    let lens_default_warp = active_lens
        .as_ref()
        .map(|l| RenderParams::for_lens(l, sess.focus_distance_m, sess.f_stop, 50.0).perspective_warp)
        .unwrap_or(0.0);
    let perspective_warp = sess.perspective_warp_override.unwrap_or(lens_default_warp).clamp(-1.0, 1.0);
    let perspective_mode = if perspective_warp < -0.02 {
        PerspectiveMode::Telecentric
    } else if perspective_warp > 0.02 {
        PerspectiveMode::Hypercentric
    } else {
        PerspectiveMode::Entocentric
    };

    let custom_lenses: Vec<(String, String)> =
        st.engine.custom_lenses().iter().map(|l| (l.id.clone(), l.full_name.clone())).collect();
    let custom_films: Vec<(String, String)> =
        st.engine.custom_films().iter().map(|f| (f.id.clone(), f.short_name.clone())).collect();

    let meta = &sess.full_photo.metadata;
    let inspector = InspectorSyncState {
        exif_badge: sess.source_lens_badge(),
        exif_telemetry: meta.detailed_telemetry(),
        is_raw: meta.is_raw,
        raw_decode_mode: sess.raw_decode_mode,
        has_embedded_depth: sess.full_photo.embedded_depth.is_some(),
        has_native_lens_opcodes: meta
            .native_lens_correction
            .as_ref()
            .is_some_and(|c| c.has_vignette() || c.has_distortion()),
        subtract_native_blur: sess.subtract_native_blur,
        compensate_taking_lens: sess.compensate_taking_lens,
        preserve_exif_on_export: sess.preserve_exif_on_export,
        selected_lens_id: sess.selected_lens_id.clone(),
        active_lens,
        f_stop: sess.f_stop,
        distance_mapping: sess.distance_mapping,
        focus_distance_m: sess.focus_distance_m,
        focus_point_count: 1 + sess.extra_focus_points.len(),
        character: sess.character,
        realistic_materials: sess.realistic_materials,
        show_lens_banner: sess.show_lens_banner,
        selected_film_id: sess.selected_film_id.clone(),
        active_film: sess.active_film(),
        custom_films,
        film_settings: sess.film_settings,
        depth_backend_name: sess.full_depth.backend_name.clone(),
        selected_tier: tier,
        selected_res: res,
        tier_installed: [
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Small)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Base)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Large)),
            reg.is_installed(ModelComponent::Depth(DepthModelVariant::Huge)),
        ],
        fov_installed: reg.is_installed(ModelComponent::Fov),
        busy_depth: st.busy_depth,
        downloading: st.download_progress,
        advanced_mode,
        custom_lenses,
        unconstrained_aperture: sess.unconstrained_aperture,
        perspective_mode,
        perspective_warp,
    };

    UiSyncSnapshot {
        window_title,
        window_subtitle,
        effective_view_mode,
        advanced_mode,
        inspector,
        hud: Some(build_hud_state(st, sess)),
        empty_status: None,
        empty_busy: false,
    }
}

fn build_hud_state(st: &AppState, sess: &PhotoSession) -> ViewportHudState {
    let busy = st.busy_depth || st.download_progress.is_some();
    let meta = &sess.full_photo.metadata;
    let focus_points: Vec<[f32; 2]> = sess.all_focus_points().into_iter().map(|p| p.uv).collect();
    let telemetry_text = if let Some((comp, frac)) = st.download_progress {
        format!("Downloading {} {}%", comp.display_name(), (frac * 100.0).round() as u32)
    } else if st.busy_depth {
        st.status_message.clone().unwrap_or_else(|| "Depth Pro 2…".to_string())
    } else if st.space_bypass_held {
        "Original (Space)".to_string()
    } else if let Some(msg) = st.status_message.as_ref() {
        msg.clone()
    } else {
        let ms = st.last_timing.map(|t| t.total_ms).unwrap_or(0.0);
        let mode_suffix = match sess.view_mode {
            ViewMode::Rendered => "",
            ViewMode::Bypass => " · Original",
            ViewMode::DepthHeatmap => " · Depth",
            ViewMode::SplitCompare { .. } => " · Split",
        };
        let film_suffix = sess.active_film().map(|f| format!(" · {}", f.short_name)).unwrap_or_default();
        let focus_part = if focus_points.len() > 1 {
            format!("{:.2} m ({} pts)", sess.focus_distance_m, focus_points.len())
        } else {
            format!("{:.2} m", sess.focus_distance_m)
        };
        format!("{ms:.1} ms · {focus_part} · {}×{}{film_suffix}{mode_suffix}", meta.width, meta.height)
    };

    ViewportHudState {
        img_w: sess.preview_image.width,
        img_h: sess.preview_image.height,
        banner_h: st.renderer.top_banner_height() as f32,
        transform: st.transform,
        focus_uv: sess.focus_uv,
        focus_points,
        advanced_mode: st.engine.config.advanced_mode,
        view_mode: if st.space_bypass_held { ViewMode::Bypass } else { sess.view_mode },
        effective_bypass: st.space_bypass_held || (sess.selected_lens_id.is_none() && sess.selected_film_id.is_none()),
        telemetry_text,
        telemetry_busy: busy,
    }
}

fn format_file_size(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}
