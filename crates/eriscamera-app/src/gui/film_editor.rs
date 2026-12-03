//! Native macOS floating **Film Lab — Emulsion & Chemistry Designer** window (`NSWindow`,
//! 980×720 pt, resizable, `NSVisualEffectView` background, `setReleasedWhenClosed(false)`).
//!
//! Exposes every physical and experimental parameter of [`FilmStock`] with real-time 60 FPS Metal
//! GPU preview updates (fast `17^3` LUT during drags, full `33^3` on release) and a live 2× Retina
//! Hurter-Driffield (H&D) & multi-layer emulsion cross-section bench.

use std::cell::{OnceCell, RefCell};
use std::rc::{Rc, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use eriscamera_film::{
    AntiHalationBacking, CrystalMaterial, DyePreset, DyeSet, FilmBaseMaterial, FilmProcess, FilmProcessSettings,
    FilmStock, GrainMorphology, SpectralProfile, compute_package_hash, find_film, format_film_lab_telemetry,
    render_film_hd_card_rgba,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSBackingStoreType, NSBox, NSButton, NSControlSize, NSControlStateValueOff, NSControlStateValueOn, NSPopUpButton,
    NSScrollView, NSSegmentedControl, NSTextAlignment, NSTextField, NSVisualEffectBlendingMode, NSVisualEffectMaterial,
    NSVisualEffectState, NSVisualEffectView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSNotification, NSObject, NSObjectProtocol, NSString, ns_string};
use objc2_quartz_core::CALayer;

use crate::gui::controls::{
    Action, FlippedView, LabeledSlider, OpticalBenchContainerView, PopUpAction, SegmentedAction, TextFieldAction,
    ToggleAction, make_checkbox, make_editable_text_field, make_popup_button, make_push_button, make_segmented_labels,
    make_semantic_label, make_separator,
};
use crate::gui::lens_editor::make_lens_slug;
use crate::theme::{
    cf_as_any_object, color_accent, color_label, color_secondary_label, disable_ca_actions, font_digits, font_ui,
    rgba_to_cgimage, weight_medium, weight_regular, weight_semibold,
};

const EDITOR_DEFAULT_W: f64 = 980.0;
const EDITOR_DEFAULT_H: f64 = 720.0;
const EDITOR_MIN_W: f64 = 880.0;
const EDITOR_MIN_H: f64 = 620.0;
const TOP_BAR_H: f64 = 48.0;
const BENCH_H: f64 = 196.0;
const PAD: f64 = 14.0;

const ISO_LOG_MIN: f64 = 4.643_856_189_774_724; // log2(25.0)
const ISO_LOG_MAX: f64 = 12.643_856_189_774_724; // log2(6400.0)

/// Events emitted by [`FilmEditorWindow`] to [`crate::gui::state::AppController`].
#[derive(Debug, Clone)]
pub enum FilmEditorEvent {
    /// Emitted on every live emulsion, crystal, dye, base, H&D, DIR, reciprocity, or grain edit.
    LiveEdit { stock: FilmStock, settings: FilmProcessSettings, is_live_drag: bool },
    /// Requests the native `.erisfilm` Import dialog.
    ImportFilm,
    /// Requests the native `.erisfilm` Export dialog for the currently edited film stock.
    ExportFilm(FilmStock),
    /// Persists the currently edited film stock into ErisCamera's custom `.erisfilm` library.
    SaveToLibrary(FilmStock),
}

/// Ensures a film stock saved to the user's custom library has a distinct non-empty ID that does
/// not collide with any built-in classic or experimental film preset.
pub fn ensure_distinct_custom_film_id(stock: &mut FilmStock) {
    if stock.id.trim().is_empty() {
        stock.id = make_lens_slug(&stock.full_name);
    }
    if find_film(&stock.id).is_some() {
        stock.id = format!("{}-lab", stock.id);
        if !stock.full_name.ends_with("(Lab)") {
            stock.full_name = format!("{} (Lab)", stock.full_name);
        }
        stock.manufacturer = "ErisLab".to_string();
    }
}

/// Derives a crisp compact short name from an edited film display title.
pub fn derive_short_film_name(full_name: &str) -> String {
    let trimmed = full_name.trim();
    if trimmed.is_empty() {
        return "Custom Film".to_string();
    }
    let clean: String = trimmed.chars().take(18).collect();
    clean.trim().to_string()
}

struct FilmEditorState {
    stock: FilmStock,
    settings: FilmProcessSettings,
    presets: Vec<FilmStock>,
    apply_full_crystal_chem: bool,
    hd_channel: usize, // 0 = All RGB, 1 = R, 2 = G, 3 = B
    orange_mask_scale: f32,
    bleach_bypass_mix: f32,
    base_dye_preset: DyePreset,
    random_counter: u64,
    last_bench_hash: Option<u64>,
}

#[derive(Default)]
pub struct FilmEditorDelegateIvars {
    inner: OnceCell<Weak<FilmEditorInner>>,
}

define_class!(
    /// Window delegate handling live resize reflow for the floating Film Lab Designer window.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraFilmEditorDelegate"]
    #[ivars = FilmEditorDelegateIvars]
    pub struct FilmEditorDelegate;

    unsafe impl NSObjectProtocol for FilmEditorDelegate {}

    unsafe impl NSWindowDelegate for FilmEditorDelegate {
        #[unsafe(method(windowDidResize:))]
        fn window_did_resize(&self, notification: &NSNotification) {
            let Some(obj) = notification.object() else {
                return;
            };
            let Ok(window) = obj.downcast::<NSWindow>() else {
                return;
            };
            let sz = window
                .contentView()
                .map(|v| v.bounds().size)
                .unwrap_or(CGSize::new(EDITOR_DEFAULT_W, EDITOR_DEFAULT_H));
            if let Some(inner) = self.ivars().inner.get().and_then(Weak::upgrade) {
                inner.layout_for_size(sz.width.max(EDITOR_MIN_W), sz.height.max(EDITOR_MIN_H));
            }
        }
    }
);

impl FilmEditorDelegate {
    fn new(mtm: MainThreadMarker, inner: Weak<FilmEditorInner>) -> Retained<Self> {
        let ivars = FilmEditorDelegateIvars::default();
        let _ = ivars.inner.set(inner);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

struct FilmEditorInner {
    self_weak: Weak<Self>,
    window: Retained<NSWindow>,
    bg_view: Retained<NSVisualEffectView>,
    root: Retained<FlippedView>,

    // Top control strip
    top_strip: Retained<NSVisualEffectView>,
    top_sep: Retained<NSBox>,
    preset_popup: Retained<NSPopUpButton>,
    name_label: Retained<NSTextField>,
    name_field: Retained<NSTextField>,
    random_btn: Retained<NSButton>,
    import_btn: Retained<NSButton>,
    export_btn: Retained<NSButton>,
    save_btn: Retained<NSButton>,

    // Top live 2× Retina H&D & Emulsion Cross-Section Bench
    bench_box: Retained<OpticalBenchContainerView>,
    bench_image_layer: Retained<CALayer>,
    telemetry_label: Retained<NSTextField>,
    mid_sep: Retained<NSBox>,

    // Split vertical divider
    split_sep: Retained<NSBox>,

    // Left scrollable column: Materials, Crystal, Spectral, Dye & Emulsion Stack
    left_scroll: Retained<NSScrollView>,
    left_doc: Retained<FlippedView>,
    process_seg: Retained<NSSegmentedControl>,
    sl_iso: LabeledSlider,
    sl_kelvin: LabeledSlider,
    sl_awb: LabeledSlider,
    crystal_popup: Retained<NSPopUpButton>,
    full_crystal_check: Retained<NSButton>,
    spectral_popup: Retained<NSPopUpButton>,
    dye_popup: Retained<NSPopUpButton>,
    sl_orange_mask: LabeledSlider,
    sl_base_fog: LabeledSlider,
    sl_bleach_bypass: LabeledSlider,
    base_popup: Retained<NSPopUpButton>,
    backing_seg: Retained<NSSegmentedControl>,
    sl_backing_param: LabeledSlider,
    sl_base_thick: LabeledSlider,
    sl_n_base: LabeledSlider,
    sl_n_emulsion: LabeledSlider,
    sl_base_abs: LabeledSlider,
    sl_scatter_mfp: LabeledSlider,
    sl_yellow_filter: LabeledSlider,
    sl_layer_thick: LabeledSlider,

    // Right scrollable column: H&D Sensitometry, DIR Coupling, Reciprocity & Grain
    right_scroll: Retained<NSScrollView>,
    right_doc: Retained<FlippedView>,
    hd_chan_seg: Retained<NSSegmentedControl>,
    sl_hd_dmin: LabeledSlider,
    sl_hd_dmax: LabeledSlider,
    sl_hd_gamma: LabeledSlider,
    sl_hd_toe: LabeledSlider,
    sl_hd_shoulder: LabeledSlider,
    sl_hd_speed: LabeledSlider,
    sl_dir_sat: LabeledSlider,
    sl_dir_twist: LabeledSlider,
    sl_recip_r: LabeledSlider,
    sl_recip_g: LabeledSlider,
    sl_recip_b: LabeledSlider,
    shutter_test_seg: Retained<NSSegmentedControl>,
    morph_seg: Retained<NSSegmentedControl>,
    sl_grain_rms: LabeledSlider,
    sl_grain_diam: LabeledSlider,
    sl_grain_clump: LabeledSlider,
    sl_grain_chroma: LabeledSlider,
    sl_grain_peak: LabeledSlider,

    state: RefCell<FilmEditorState>,
    on_event: Rc<dyn Fn(FilmEditorEvent)>,

    _actions: RefCell<Vec<Retained<Action>>>,
    _segs: RefCell<Vec<Retained<SegmentedAction>>>,
    _toggles: RefCell<Vec<Retained<ToggleAction>>>,
    _popups: RefCell<Vec<Retained<PopUpAction>>>,
    _texts: RefCell<Vec<Retained<TextFieldAction>>>,
}

/// Owns the floating native macOS Film Lab Emulsion & Chemistry Designer window.
pub struct FilmEditorWindow {
    inner: Rc<FilmEditorInner>,
    _delegate: Retained<FilmEditorDelegate>,
}

impl FilmEditorWindow {
    /// Creates a new floating Film Lab Designer window (hidden until [`Self::show`] is called).
    pub fn new(
        mtm: MainThreadMarker,
        initial_stock: FilmStock,
        initial_settings: FilmProcessSettings,
        presets: Vec<FilmStock>,
        on_event: impl Fn(FilmEditorEvent) + 'static,
    ) -> Self {
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        let rect = CGRect::new(CGPoint::ZERO, CGSize::new(EDITOR_DEFAULT_W, EDITOR_DEFAULT_H));
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                rect,
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        unsafe { window.setReleasedWhenClosed(false) };
        window.setTitle(ns_string!("Film Lab — Emulsion & Chemistry Designer"));
        window.setContentMinSize(CGSize::new(EDITOR_MIN_W, EDITOR_MIN_H));

        let bg_view = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), rect);
        bg_view.setMaterial(NSVisualEffectMaterial::WindowBackground);
        bg_view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        bg_view.setState(NSVisualEffectState::FollowsWindowActiveState);
        window.setContentView(Some(&bg_view));

        let root = FlippedView::new(mtm, rect, None);
        bg_view.addSubview(&root);

        let on_event: Rc<dyn Fn(FilmEditorEvent)> = Rc::new(on_event);

        let inner = Rc::new_cyclic(|weak: &Weak<FilmEditorInner>| {
            let mut actions = Vec::new();
            let mut segs = Vec::new();
            let mut toggles = Vec::new();
            let mut popups = Vec::new();
            let mut texts = Vec::new();

            // ---------------------------------------------------------------
            // 1. Top Control Bar
            // ---------------------------------------------------------------
            let top_strip = NSVisualEffectView::initWithFrame(
                NSVisualEffectView::alloc(mtm),
                CGRect::new(CGPoint::ZERO, CGSize::new(EDITOR_DEFAULT_W, TOP_BAR_H)),
            );
            top_strip.setMaterial(NSVisualEffectMaterial::HeaderView);
            top_strip.setBlendingMode(NSVisualEffectBlendingMode::WithinWindow);
            top_strip.setState(NSVisualEffectState::FollowsWindowActiveState);
            root.addSubview(&top_strip);

            let preset_titles: Vec<String> =
                presets.iter().map(|s| format!("{} · {}", s.process.short_label(), s.short_name)).collect();
            let preset_refs: Vec<&str> = preset_titles.iter().map(String::as_str).collect();
            let w_pre = weak.clone();
            let (preset_popup, pre_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD, 12.0), CGSize::new(206.0, 24.0)),
                &preset_refs,
                NSControlSize::Small,
                move |idx| {
                    if let Some(ed) = w_pre.upgrade() {
                        ed.on_select_preset(idx);
                    }
                },
            );
            root.addSubview(&preset_popup);
            popups.push(pre_act);

            let name_label = make_semantic_label(
                mtm,
                "Name:",
                &font_ui(11.5, weight_medium()),
                &color_secondary_label(),
                NSTextAlignment::Right,
            );
            name_label.setFrame(CGRect::new(CGPoint::new(226.0, 16.0), CGSize::new(42.0, 16.0)));
            root.addSubview(&name_label);

            let w_name = weak.clone();
            let (name_field, name_act) = make_editable_text_field(
                mtm,
                CGRect::new(CGPoint::new(274.0, 12.0), CGSize::new(250.0, 24.0)),
                &initial_stock.full_name,
                "Custom Film Name",
                move |new_name| {
                    if let Some(ed) = w_name.upgrade() {
                        ed.on_rename(&new_name);
                    }
                },
            );
            root.addSubview(&name_field);
            texts.push(name_act);

            let w_rand = weak.clone();
            let (random_btn, rand_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(536.0, 12.0), CGSize::new(98.0, 24.0)),
                "Randomize!",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_rand.upgrade() {
                        ed.on_randomize_wacky();
                    }
                },
            );
            random_btn.setToolTip(Some(&NSString::from_str(
                "Synthesize a wacky experimental custom film (random crystal, spectral profile, substrate & backing)",
            )));
            root.addSubview(&random_btn);
            actions.push(rand_act);

            let w_imp = weak.clone();
            let (import_btn, imp_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(642.0, 12.0), CGSize::new(72.0, 24.0)),
                "Import…",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_imp.upgrade() {
                        (ed.on_event)(FilmEditorEvent::ImportFilm);
                    }
                },
            );
            root.addSubview(&import_btn);
            actions.push(imp_act);

            let w_exp = weak.clone();
            let (export_btn, exp_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(720.0, 12.0), CGSize::new(72.0, 24.0)),
                "Export…",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_exp.upgrade() {
                        let stock = ed.state.borrow().stock.clone();
                        (ed.on_event)(FilmEditorEvent::ExportFilm(stock));
                    }
                },
            );
            root.addSubview(&export_btn);
            actions.push(exp_act);

            let w_save = weak.clone();
            let (save_btn, save_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(798.0, 12.0), CGSize::new(112.0, 24.0)),
                "Save to Library",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_save.upgrade() {
                        let mut stock = ed.state.borrow().stock.clone();
                        ensure_distinct_custom_film_id(&mut stock);
                        (ed.on_event)(FilmEditorEvent::SaveToLibrary(stock));
                    }
                },
            );
            root.addSubview(&save_btn);
            actions.push(save_act);

            let top_sep =
                make_separator(mtm, CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(EDITOR_DEFAULT_W, 1.0)));
            root.addSubview(&top_sep);

            // ---------------------------------------------------------------
            // 2. Top Live 2× Retina Sensitometric H&D & Emulsion Cross-Section Bench
            // ---------------------------------------------------------------
            let bench_w = EDITOR_DEFAULT_W - 2.0 * PAD;
            let bench_box = OpticalBenchContainerView::new(
                mtm,
                CGRect::new(CGPoint::new(PAD, TOP_BAR_H + 10.0), CGSize::new(bench_w, BENCH_H)),
            );
            let bench_image_layer = CALayer::layer();
            bench_image_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(bench_w, BENCH_H)));
            bench_image_layer.setContentsScale(2.0);
            if let Some(layer) = bench_box.layer() {
                layer.addSublayer(&bench_image_layer);
            }
            root.addSubview(&bench_box);

            let telemetry_label = make_semantic_label(
                mtm,
                "Sensitometric & Ray-Traced Emulsion Telemetry",
                &font_digits(11.0, weight_medium()),
                &color_secondary_label(),
                NSTextAlignment::Left,
            );
            telemetry_label
                .setFrame(CGRect::new(CGPoint::new(PAD, TOP_BAR_H + 10.0 + BENCH_H + 6.0), CGSize::new(bench_w, 16.0)));
            root.addSubview(&telemetry_label);

            let mid_y = TOP_BAR_H + 10.0 + BENCH_H + 28.0;
            let mid_sep =
                make_separator(mtm, CGRect::new(CGPoint::new(0.0, mid_y), CGSize::new(EDITOR_DEFAULT_W, 1.0)));
            root.addSubview(&mid_sep);

            // ---------------------------------------------------------------
            // 3. Bottom Two-Column Scrollable Lab Controls
            // ---------------------------------------------------------------
            let col_w = (EDITOR_DEFAULT_W - 1.0) * 0.5;
            let inner_w = col_w - 2.0 * PAD;
            let body_h = (EDITOR_DEFAULT_H - mid_y - 1.0).max(200.0);

            let split_sep =
                make_separator(mtm, CGRect::new(CGPoint::new(col_w, mid_y + 1.0), CGSize::new(1.0, body_h)));
            root.addSubview(&split_sep);

            // --- LEFT SCROLLABLE COLUMN: MATERIALS, CRYSTAL, SPECTRAL, DYES & STACK ---
            let left_scroll = NSScrollView::initWithFrame(
                NSScrollView::alloc(mtm),
                CGRect::new(CGPoint::new(0.0, mid_y + 1.0), CGSize::new(col_w, body_h)),
            );
            left_scroll.setHasVerticalScroller(true);
            left_scroll.setHasHorizontalScroller(false);
            left_scroll.setAutohidesScrollers(true);
            left_scroll.setDrawsBackground(false);
            let left_doc = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(col_w, 1180.0)), None);

            let mut ly = 12.0;
            add_section_header(&left_doc, mtm, ly, inner_w, "Emulsion Process & Exposure Calibration");
            ly += 22.0;

            let w_proc = weak.clone();
            let (process_seg, proc_act) = make_segmented_labels(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &["C-41 Neg", "ECN-2 Cine", "E-6 Slide", "B&W / Alt"],
                NSControlSize::Small,
                &font_ui(11.0, weight_medium()),
                move |idx| {
                    if let Some(&proc) = FilmProcess::ALL.get(idx as usize)
                        && let Some(ed) = w_proc.upgrade()
                    {
                        ed.edit_stock(false, |s, _| {
                            s.process = proc;
                            if proc.is_monochrome() {
                                s.emulsion.yellow_filter_um = 0.0;
                            } else if s.emulsion.yellow_filter_um <= 0.05 {
                                s.emulsion.yellow_filter_um = 1.6;
                                if s.dye_set.is_monochrome {
                                    s.dye_set = DyeSet::c41_kodak_portra();
                                }
                            }
                        });
                    }
                },
            );
            left_doc.addSubview(&process_seg);
            segs.push(proc_act);
            ly += 32.0;

            let fmt_iso = |log2_v: f64| format!("ISO {:.0}", 2.0_f64.powf(log2_v).round());
            let sl_iso = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Box Speed ISO",
                ISO_LOG_MIN,
                ISO_LOG_MAX,
                f64::from(initial_stock.iso.max(25)).log2(),
                fmt_iso,
                weak.clone(),
                |s, _, v| s.iso = (2.0_f64.powf(v).round() as u32).clamp(25, 6400),
            );
            ly += 36.0;

            let fmt_kelvin = |v: f64| format!("{:.0} K", v.round());
            let sl_kelvin = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Color Balance (K)",
                2200.0,
                9000.0,
                f64::from(initial_stock.balance_kelvin),
                fmt_kelvin,
                weak.clone(),
                |s, _, v| s.balance_kelvin = v.round().clamp(2200.0, 9000.0) as u32,
            );
            ly += 36.0;

            let fmt_pct = |v: f64| format!("{}%", (v * 100.0).round() as i32);
            let sl_awb = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Lab Auto-Balance (0%=Raw Cast)",
                0.0,
                1.0,
                f64::from(initial_stock.auto_white_balance),
                fmt_pct,
                weak.clone(),
                |s, _, v| s.auto_white_balance = (v as f32).clamp(0.0, 1.0),
            );
            ly += 42.0;

            left_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 1.0))));
            ly += 12.0;

            // --- PHOTOSENSITIVE CRYSTAL MATERIAL ---
            add_section_header(&left_doc, mtm, ly, inner_w, "Photosensitive Crystal Material");
            ly += 20.0;

            let crys_titles: Vec<&str> = CrystalMaterial::ALL.iter().map(|c| c.label()).collect();
            let w_crys = weak.clone();
            let (crystal_popup, crys_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &crys_titles,
                NSControlSize::Small,
                move |idx| {
                    if let Some(&mat) = CrystalMaterial::ALL.get(idx as usize)
                        && let Some(ed) = w_crys.upgrade()
                    {
                        ed.on_select_crystal(mat);
                    }
                },
            );
            left_doc.addSubview(&crystal_popup);
            popups.push(crys_act);
            ly += 28.0;

            let w_full_crys = weak.clone();
            let (full_crystal_check, full_crys_act) = make_checkbox(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 18.0)),
                "Apply Full Crystal Chemistry & Dyes on Pick",
                true,
                move |checked| {
                    if let Some(ed) = w_full_crys.upgrade() {
                        ed.state.borrow_mut().apply_full_crystal_chem = checked;
                    }
                },
            );
            left_doc.addSubview(&full_crystal_check);
            toggles.push(full_crys_act);
            ly += 26.0;

            left_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 1.0))));
            ly += 12.0;

            // --- SPECTRAL SENSITIZATION & DYE CHEMISTRY ---
            add_section_header(&left_doc, mtm, ly, inner_w, "7-λ Spectral Sensitizer & Dye Couplers");
            ly += 20.0;

            let spec_titles: Vec<&str> = SpectralProfile::ALL.iter().map(|p| p.label()).collect();
            let w_spec = weak.clone();
            let (spectral_popup, spec_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &spec_titles,
                NSControlSize::Small,
                move |idx| {
                    if let Some(&prof) = SpectralProfile::ALL.get(idx as usize)
                        && let Some(ed) = w_spec.upgrade()
                    {
                        ed.edit_stock(false, |s, _| s.spectral_profile = prof);
                    }
                },
            );
            left_doc.addSubview(&spectral_popup);
            popups.push(spec_act);
            ly += 29.0;

            let dye_titles: Vec<&str> = DyePreset::ALL.iter().map(|d| d.label()).collect();
            let w_dye = weak.clone();
            let (dye_popup, dye_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &dye_titles,
                NSControlSize::Small,
                move |idx| {
                    if let Some(&preset) = DyePreset::ALL.get(idx as usize)
                        && let Some(ed) = w_dye.upgrade()
                    {
                        ed.on_select_dye_preset(preset);
                    }
                },
            );
            left_doc.addSubview(&dye_popup);
            popups.push(dye_act);
            ly += 30.0;

            let w_om = weak.clone();
            let sl_orange_mask =
                LabeledSlider::new_live(mtm, inner_w, "Orange Coupler Mask", 0.0, 2.0, 1.0, fmt_pct, move |v, drag| {
                    if let Some(ed) = w_om.upgrade() {
                        ed.on_change_dye_mods(Some(v as f32), None, drag);
                    }
                });
            sl_orange_mask.container.setFrame(CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 34.0)));
            left_doc.addSubview(&sl_orange_mask.container);
            ly += 36.0;

            let fmt_d = |v: f64| format!("{v:.2} D");
            let sl_base_fog = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Base Fog / Chemical Stain",
                0.0,
                0.80,
                initial_stock.dye_set.base_density[3],
                fmt_d,
                weak.clone(),
                |s, _, v| s.dye_set.set_uniform_base_density(v),
            );
            ly += 36.0;

            let w_bb = weak.clone();
            let sl_bleach_bypass = LabeledSlider::new_live(
                mtm,
                inner_w,
                "Bleach Bypass (Retain Silver)",
                0.0,
                1.0,
                0.0,
                fmt_pct,
                move |v, drag| {
                    if let Some(ed) = w_bb.upgrade() {
                        ed.on_change_dye_mods(None, Some(v as f32), drag);
                    }
                },
            );
            sl_bleach_bypass.container.setFrame(CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 34.0)));
            left_doc.addSubview(&sl_bleach_bypass.container);
            ly += 42.0;

            left_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 1.0))));
            ly += 12.0;

            // --- FILM BASE SUBSTRATE & 3D MONTE-CARLO HALATION STACK ---
            add_section_header(&left_doc, mtm, ly, inner_w, "Film Base & 3D Ray-Traced Halation Stack");
            ly += 20.0;

            let base_titles: Vec<&str> = FilmBaseMaterial::ALL.iter().map(|b| b.label()).collect();
            let w_base = weak.clone();
            let (base_popup, base_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &base_titles,
                NSControlSize::Small,
                move |idx| {
                    if let Some(&base) = FilmBaseMaterial::ALL.get(idx as usize)
                        && let Some(ed) = w_base.upgrade()
                    {
                        ed.edit_stock(false, |s, _| s.apply_base_material(base));
                    }
                },
            );
            left_doc.addSubview(&base_popup);
            popups.push(base_act);
            ly += 30.0;

            let w_back = weak.clone();
            let (backing_seg, back_act) = make_segmented_labels(
                mtm,
                CGRect::new(CGPoint::new(PAD, ly), CGSize::new(inner_w, 24.0)),
                &["Remjet", "AHU Base", "Stripped Air", "Mirror!"],
                NSControlSize::Small,
                &font_ui(10.5, weight_medium()),
                move |idx| {
                    if let Some(ed) = w_back.upgrade() {
                        ed.edit_stock(false, |s, settings| {
                            settings.strip_remjet = false;
                            s.emulsion.anti_halation_backing = match idx {
                                0 => AntiHalationBacking::Remjet { absorbance: 2.8 },
                                1 => AntiHalationBacking::DyedBase { absorbance: 1.2 },
                                2 => AntiHalationBacking::StrippedAir,
                                _ => AntiHalationBacking::Mirror { reflectance: 0.92 },
                            };
                        });
                    }
                },
            );
            left_doc.addSubview(&backing_seg);
            segs.push(back_act);
            ly += 30.0;

            let fmt_2 = |v: f64| format!("{v:.2}");
            let sl_backing_param = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Backing Density / Mirror R",
                0.0,
                3.5,
                1.2,
                fmt_2,
                weak.clone(),
                |s, _, v| {
                    let vf = v as f32;
                    match &mut s.emulsion.anti_halation_backing {
                        AntiHalationBacking::Remjet { absorbance } => *absorbance = vf.clamp(0.0, 3.5),
                        AntiHalationBacking::DyedBase { absorbance } => *absorbance = vf.clamp(0.0, 3.5),
                        AntiHalationBacking::Mirror { reflectance } => *reflectance = (vf / 3.5).clamp(0.0, 1.0),
                        AntiHalationBacking::StrippedAir => {}
                    }
                },
            );
            ly += 36.0;

            let fmt_um = |v: f64| format!("{v:.0} µm");
            let sl_base_thick = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Base Thickness (TIR Radius)",
                40.0,
                600.0,
                f64::from(initial_stock.emulsion.base_thickness_um),
                fmt_um,
                weak.clone(),
                |s, _, v| s.emulsion.base_thickness_um = (v as f32).clamp(40.0, 600.0),
            );
            ly += 36.0;

            let sl_n_base = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Base Refractive Index (n_base)",
                1.20,
                2.60,
                f64::from(initial_stock.emulsion.n_base),
                fmt_2,
                weak.clone(),
                |s, _, v| s.emulsion.n_base = (v as f32).clamp(1.20, 2.60),
            );
            ly += 36.0;

            let sl_n_emulsion = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Emulsion Refractive Index",
                1.30,
                2.20,
                f64::from(initial_stock.emulsion.n_emulsion),
                fmt_2,
                weak.clone(),
                |s, _, v| s.emulsion.n_emulsion = (v as f32).clamp(1.30, 2.20),
            );
            ly += 36.0;

            let fmt_abs = |v: f64| format!("{v:.2} /mm");
            let sl_base_abs = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Base Bulk Absorption",
                0.0,
                2.0,
                f64::from(initial_stock.emulsion.base_absorption_per_mm),
                fmt_abs,
                weak.clone(),
                |s, _, v| s.emulsion.base_absorption_per_mm = (v as f32).clamp(0.0, 2.0),
            );
            ly += 36.0;

            let fmt_um_1 = |v: f64| format!("{v:.1} µm");
            let sl_scatter_mfp = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Mie Scatter MFP (Lower=Bloom)",
                3.0,
                35.0,
                f64::from(initial_stock.emulsion.scatter_um[0]),
                fmt_um_1,
                weak.clone(),
                |s, _, v| {
                    let r = (v as f32).clamp(3.0, 35.0);
                    s.emulsion.scatter_um = [r, (r * 0.86).max(2.5), (r * 0.72).max(2.0)];
                },
            );
            ly += 36.0;

            let sl_yellow_filter = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Carey-Lea Yellow Filter",
                0.0,
                5.0,
                f64::from(initial_stock.emulsion.yellow_filter_um),
                fmt_um_1,
                weak.clone(),
                |s, _, v| s.emulsion.yellow_filter_um = (v as f32).clamp(0.0, 5.0),
            );
            ly += 36.0;

            let sl_layer_thick = make_lab_slider(
                &left_doc,
                mtm,
                ly,
                inner_w,
                "Emulsion Layer Thickness",
                1.5,
                16.0,
                f64::from(initial_stock.emulsion.red_layer_um),
                fmt_um_1,
                weak.clone(),
                |s, _, v| {
                    let t = (v as f32).clamp(1.5, 16.0);
                    s.emulsion.blue_layer_um = t * 1.06;
                    s.emulsion.green_layer_um = t * 1.02;
                    s.emulsion.red_layer_um = t;
                },
            );
            ly += 50.0;

            left_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(col_w, ly)));
            left_scroll.setDocumentView(Some(&left_doc));
            left_scroll.contentView().scrollToPoint(CGPoint::ZERO);
            root.addSubview(&left_scroll);

            // --- RIGHT SCROLLABLE COLUMN: H&D SENSITOMETRY, DIR, RECIPROCITY & GRAIN ---
            let right_scroll = NSScrollView::initWithFrame(
                NSScrollView::alloc(mtm),
                CGRect::new(CGPoint::new(col_w + 1.0, mid_y + 1.0), CGSize::new(col_w, body_h)),
            );
            right_scroll.setHasVerticalScroller(true);
            right_scroll.setHasHorizontalScroller(false);
            right_scroll.setAutohidesScrollers(true);
            right_scroll.setDrawsBackground(false);
            let right_doc = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(col_w, 1080.0)), None);

            let mut ry = 12.0;
            add_section_header(&right_doc, mtm, ry, inner_w, "Hurter–Driffield (H&D) Sensitometric Curves");
            ry += 22.0;

            let w_ch = weak.clone();
            let (hd_chan_seg, ch_act) = make_segmented_labels(
                mtm,
                CGRect::new(CGPoint::new(PAD, ry), CGSize::new(inner_w, 24.0)),
                &["All RGB", "Red / Cyan", "Green / Mag", "Blue / Yel"],
                NSControlSize::Small,
                &font_ui(10.5, weight_medium()),
                move |idx| {
                    if let Some(ed) = w_ch.upgrade() {
                        ed.state.borrow_mut().hd_channel = (idx as usize).min(3);
                        ed.refresh_controls_from_state();
                    }
                },
            );
            right_doc.addSubview(&hd_chan_seg);
            segs.push(ch_act);
            ry += 32.0;

            let sl_hd_dmin = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Base + Fog (D_min)",
                0.02,
                0.80,
                f64::from(initial_stock.hd_curves[1].d_min),
                fmt_d,
                weak.clone(),
                |c, v| {
                    c.d_min = (v as f32).clamp(0.02, 0.80);
                    if c.d_max < c.d_min + 0.45 {
                        c.d_max = c.d_min + 0.45;
                    }
                },
            );
            ry += 36.0;

            let sl_hd_dmax = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Max Density (D_max)",
                0.90,
                4.00,
                f64::from(initial_stock.hd_curves[1].d_max),
                fmt_d,
                weak.clone(),
                |c, v| c.d_max = (v as f32).clamp(c.d_min + 0.45, 4.00),
            );
            ry += 36.0;

            let sl_hd_gamma = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Contrast Gamma (γ)",
                0.25,
                3.50,
                f64::from(initial_stock.hd_curves[1].gamma),
                fmt_2,
                weak.clone(),
                |c, v| c.gamma = (v as f32).clamp(0.25, 3.50),
            );
            ry += 36.0;

            let sl_hd_toe = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Shadow Toe Softness",
                0.20,
                2.50,
                f64::from(initial_stock.hd_curves[1].toe_softness),
                fmt_2,
                weak.clone(),
                |c, v| c.toe_softness = (v as f32).clamp(0.20, 2.50),
            );
            ry += 36.0;

            let sl_hd_shoulder = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Highlight Shoulder Softness",
                0.20,
                2.50,
                f64::from(initial_stock.hd_curves[1].shoulder_softness),
                fmt_2,
                weak.clone(),
                |c, v| c.shoulder_softness = (v as f32).clamp(0.20, 2.50),
            );
            ry += 36.0;

            let fmt_ev = |v: f64| format!("{v:+.2} EV");
            let sl_hd_speed = make_hd_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Layer Speed Offset (EV)",
                -2.0,
                2.0,
                f64::from(initial_stock.hd_curves[1].speed_offset_ev),
                fmt_ev,
                weak.clone(),
                |c, v| c.speed_offset_ev = (v as f32).clamp(-2.0, 2.0),
            );
            ry += 42.0;

            right_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ry), CGSize::new(inner_w, 1.0))));
            ry += 12.0;

            // --- DIR INTERLAYER COUPLING ---
            add_section_header(&right_doc, mtm, ry, inner_w, "DIR Chemical Interlayer Coupling");
            ry += 20.0;

            let (init_sat, init_twist) = initial_stock.dir_saturation_and_twist();
            let fmt_signed_2 = |v: f64| format!("{v:+.2}");
            let sl_dir_sat = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Interlayer Saturation (DIR)",
                -0.25,
                0.45,
                f64::from(init_sat),
                fmt_signed_2,
                weak.clone(),
                |s, _, v| {
                    let (_, twist) = s.dir_saturation_and_twist();
                    s.set_dir_saturation_and_twist(v as f32, twist);
                },
            );
            ry += 36.0;

            let sl_dir_twist = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Interlayer Color Twist",
                -0.30,
                0.30,
                f64::from(init_twist),
                fmt_signed_2,
                weak.clone(),
                |s, _, v| {
                    let (sat, _) = s.dir_saturation_and_twist();
                    s.set_dir_saturation_and_twist(sat, v as f32);
                },
            );
            ry += 42.0;

            right_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ry), CGSize::new(inner_w, 1.0))));
            ry += 12.0;

            // --- SCHWARZSCHILD LONG-EXPOSURE RECIPROCITY ---
            add_section_header(&right_doc, mtm, ry, inner_w, "Schwarzschild Long-Exposure Reciprocity");
            ry += 20.0;

            let sl_recip_r = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Reciprocity Exponent p (Red)",
                0.40,
                1.00,
                f64::from(initial_stock.reciprocity_p[0]),
                fmt_2,
                weak.clone(),
                |s, _, v| s.reciprocity_p[0] = (v as f32).clamp(0.40, 1.00),
            );
            ry += 36.0;

            let sl_recip_g = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Reciprocity Exponent p (Green)",
                0.40,
                1.00,
                f64::from(initial_stock.reciprocity_p[1]),
                fmt_2,
                weak.clone(),
                |s, _, v| s.reciprocity_p[1] = (v as f32).clamp(0.40, 1.00),
            );
            ry += 36.0;

            let sl_recip_b = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Reciprocity Exponent p (Blue)",
                0.40,
                1.00,
                f64::from(initial_stock.reciprocity_p[2]),
                fmt_2,
                weak.clone(),
                |s, _, v| s.reciprocity_p[2] = (v as f32).clamp(0.40, 1.00),
            );
            ry += 38.0;

            let sh_lbl = make_semantic_label(
                mtm,
                "Test Shutter",
                &font_ui(11.0, weight_regular()),
                &color_label(),
                NSTextAlignment::Left,
            );
            sh_lbl.setFrame(CGRect::new(CGPoint::new(PAD, ry + 3.0), CGSize::new(76.0, 16.0)));
            right_doc.addSubview(&sh_lbl);

            let w_sh = weak.clone();
            let (shutter_test_seg, sh_act) = make_segmented_labels(
                mtm,
                CGRect::new(CGPoint::new(PAD + 78.0, ry), CGSize::new(inner_w - 78.0, 24.0)),
                &["Auto", "1/125s", "4s", "15s", "60s"],
                NSControlSize::Small,
                &font_digits(10.5, weight_regular()),
                move |idx| {
                    let shutter = match idx {
                        1 => Some(1.0 / 125.0),
                        2 => Some(4.0),
                        3 => Some(15.0),
                        4 => Some(60.0),
                        _ => None,
                    };
                    if let Some(ed) = w_sh.upgrade() {
                        ed.edit_stock(false, |_, settings| settings.shutter_time_s = shutter);
                    }
                },
            );
            right_doc.addSubview(&shutter_test_seg);
            segs.push(sh_act);
            ry += 34.0;

            right_doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(PAD, ry), CGSize::new(inner_w, 1.0))));
            ry += 12.0;

            // --- SILVER-HALIDE & DYE-CLOUD GRANULARITY ---
            add_section_header(&right_doc, mtm, ry, inner_w, "Silver-Halide & Crystal Granularity");
            ry += 22.0;

            let w_morph = weak.clone();
            let (morph_seg, morph_act) = make_segmented_labels(
                mtm,
                CGRect::new(CGPoint::new(PAD, ry), CGSize::new(inner_w, 24.0)),
                &["T-Grain", "Cubic", "Micro-Fine", "Coarse"],
                NSControlSize::Small,
                &font_ui(10.5, weight_medium()),
                move |idx| {
                    if let Some(&m) = GrainMorphology::ALL.get(idx as usize)
                        && let Some(ed) = w_morph.upgrade()
                    {
                        ed.edit_stock(false, |s, _| s.grain_spec.morphology = m);
                    }
                },
            );
            right_doc.addSubview(&morph_seg);
            segs.push(morph_act);
            ry += 32.0;

            let fmt_1 = |v: f64| format!("{v:.1}");
            let sl_grain_rms = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "RMS Granularity Index",
                2.0,
                40.0,
                f64::from(initial_stock.grain_spec.rms_granularity),
                fmt_1,
                weak.clone(),
                |s, _, v| s.grain_spec.rms_granularity = (v as f32).clamp(2.0, 40.0),
            );
            ry += 36.0;

            let sl_grain_diam = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Crystal Diameter (µm)",
                2.0,
                28.0,
                f64::from(initial_stock.grain_spec.crystal_diameter_um[1]),
                fmt_um_1,
                weak.clone(),
                |s, _, v| {
                    let d = (v as f32).clamp(2.0, 28.0);
                    s.grain_spec.crystal_diameter_um = [d * 0.92, d, d * 1.10];
                },
            );
            ry += 36.0;

            let sl_grain_clump = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Crystal Clumping",
                0.0,
                1.0,
                f64::from(initial_stock.grain_spec.clumping),
                fmt_pct,
                weak.clone(),
                |s, _, v| s.grain_spec.clumping = (v as f32).clamp(0.0, 1.0),
            );
            ry += 36.0;

            let sl_grain_chroma = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Chroma Dye-Cloud Coupling",
                0.0,
                1.0,
                f64::from(initial_stock.grain_spec.chroma_coupling),
                fmt_pct,
                weak.clone(),
                |s, _, v| s.grain_spec.chroma_coupling = (v as f32).clamp(0.0, 1.0),
            );
            ry += 36.0;

            let sl_grain_peak = make_lab_slider(
                &right_doc,
                mtm,
                ry,
                inner_w,
                "Midtone Grain Peak (Luma)",
                0.10,
                0.65,
                f64::from(initial_stock.grain_spec.midtone_peak),
                fmt_2,
                weak.clone(),
                |s, _, v| s.grain_spec.midtone_peak = (v as f32).clamp(0.10, 0.65),
            );
            ry += 50.0;

            right_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(col_w, ry)));
            right_scroll.setDocumentView(Some(&right_doc));
            right_scroll.contentView().scrollToPoint(CGPoint::ZERO);
            root.addSubview(&right_scroll);

            let base_dye_preset = guess_dye_preset(&initial_stock);
            let st = FilmEditorState {
                stock: initial_stock,
                settings: initial_settings,
                presets,
                apply_full_crystal_chem: true,
                hd_channel: 0,
                orange_mask_scale: 1.0,
                bleach_bypass_mix: 0.0,
                base_dye_preset,
                random_counter: 1,
                last_bench_hash: None,
            };

            FilmEditorInner {
                self_weak: weak.clone(),
                window,
                bg_view,
                root,
                top_strip,
                top_sep,
                preset_popup,
                name_label,
                name_field,
                random_btn,
                import_btn,
                export_btn,
                save_btn,
                bench_box,
                bench_image_layer,
                telemetry_label,
                mid_sep,
                split_sep,
                left_scroll,
                left_doc,
                process_seg,
                sl_iso,
                sl_kelvin,
                sl_awb,
                crystal_popup,
                full_crystal_check,
                spectral_popup,
                dye_popup,
                sl_orange_mask,
                sl_base_fog,
                sl_bleach_bypass,
                base_popup,
                backing_seg,
                sl_backing_param,
                sl_base_thick,
                sl_n_base,
                sl_n_emulsion,
                sl_base_abs,
                sl_scatter_mfp,
                sl_yellow_filter,
                sl_layer_thick,
                right_scroll,
                right_doc,
                hd_chan_seg,
                sl_hd_dmin,
                sl_hd_dmax,
                sl_hd_gamma,
                sl_hd_toe,
                sl_hd_shoulder,
                sl_hd_speed,
                sl_dir_sat,
                sl_dir_twist,
                sl_recip_r,
                sl_recip_g,
                sl_recip_b,
                shutter_test_seg,
                morph_seg,
                sl_grain_rms,
                sl_grain_diam,
                sl_grain_clump,
                sl_grain_chroma,
                sl_grain_peak,
                state: RefCell::new(st),
                on_event,
                _actions: RefCell::new(actions),
                _segs: RefCell::new(segs),
                _toggles: RefCell::new(toggles),
                _popups: RefCell::new(popups),
                _texts: RefCell::new(texts),
            }
        });

        let delegate = FilmEditorDelegate::new(mtm, Rc::downgrade(&inner));
        inner.window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        inner.layout_for_size(EDITOR_DEFAULT_W, EDITOR_DEFAULT_H);
        inner.refresh_all();
        inner.window.center();

        Self { inner, _delegate: delegate }
    }

    /// Shows and focuses the Film Lab window.
    pub fn show(&self) {
        self.inner.window.makeKeyAndOrderFront(None);
    }

    /// Closes the Film Lab window safely (kept alive for instant reopening).
    pub fn close(&self) {
        self.inner.window.close();
    }

    /// Syncs the Film Lab window from the active main session's film stock, settings, and library.
    pub fn sync_from_session(
        &self,
        active_stock: Option<&FilmStock>,
        settings: FilmProcessSettings,
        presets: Vec<FilmStock>,
    ) {
        {
            let mut st = self.inner.state.borrow_mut();
            let presets_changed = st.presets.len() != presets.len()
                || st.presets.iter().zip(presets.iter()).any(|(a, b)| a.id != b.id || a.full_name != b.full_name);
            if presets_changed {
                st.presets = presets;
            }
            if let Some(stock) = active_stock {
                st.stock = stock.clone();
                st.base_dye_preset = guess_dye_preset(stock);
            }
            st.settings = settings;
        }
        self.inner.rebuild_preset_popup();
        self.inner.refresh_all();
    }
}

impl FilmEditorInner {
    fn layout_for_size(&self, w: f64, h: f64) {
        self.bg_view.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));
        self.root.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));
        self.top_strip.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, TOP_BAR_H)));
        self.top_sep.setFrame(CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(w, 1.0)));

        // Pin right-side action buttons cleanly against the right edge.
        let save_w = 112.0;
        let exp_w = 72.0;
        let imp_w = 72.0;
        let rand_w = 96.0;
        let save_x = w - PAD - save_w;
        let exp_x = save_x - 8.0 - exp_w;
        let imp_x = exp_x - 6.0 - imp_w;
        let rand_x = imp_x - 8.0 - rand_w;
        self.save_btn.setFrame(CGRect::new(CGPoint::new(save_x, 12.0), CGSize::new(save_w, 24.0)));
        self.export_btn.setFrame(CGRect::new(CGPoint::new(exp_x, 12.0), CGSize::new(exp_w, 24.0)));
        self.import_btn.setFrame(CGRect::new(CGPoint::new(imp_x, 12.0), CGSize::new(imp_w, 24.0)));
        self.random_btn.setFrame(CGRect::new(CGPoint::new(rand_x, 12.0), CGSize::new(rand_w, 24.0)));

        let name_x = 274.0;
        let name_w = (rand_x - 10.0 - name_x).max(120.0);
        self.name_label.setFrame(CGRect::new(CGPoint::new(226.0, 16.0), CGSize::new(42.0, 16.0)));
        self.name_field.setFrame(CGRect::new(CGPoint::new(name_x, 12.0), CGSize::new(name_w, 24.0)));

        let bench_w = (w - 2.0 * PAD).max(240.0);
        self.bench_box.setFrame(CGRect::new(CGPoint::new(PAD, TOP_BAR_H + 10.0), CGSize::new(bench_w, BENCH_H)));
        disable_ca_actions(|| {
            self.bench_image_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(bench_w, BENCH_H)));
        });
        self.telemetry_label
            .setFrame(CGRect::new(CGPoint::new(PAD, TOP_BAR_H + 10.0 + BENCH_H + 6.0), CGSize::new(bench_w, 16.0)));

        let mid_y = TOP_BAR_H + 10.0 + BENCH_H + 28.0;
        self.mid_sep.setFrame(CGRect::new(CGPoint::new(0.0, mid_y), CGSize::new(w, 1.0)));

        let col_w = ((w - 1.0) * 0.5).floor();
        let right_w = w - col_w - 1.0;
        let body_h = (h - mid_y - 1.0).max(180.0);
        self.split_sep.setFrame(CGRect::new(CGPoint::new(col_w, mid_y + 1.0), CGSize::new(1.0, body_h)));
        self.left_scroll.setFrame(CGRect::new(CGPoint::new(0.0, mid_y + 1.0), CGSize::new(col_w, body_h)));
        self.right_scroll.setFrame(CGRect::new(CGPoint::new(col_w + 1.0, mid_y + 1.0), CGSize::new(right_w, body_h)));
        let left_doc_h = self.left_doc.frame().size.height;
        self.left_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(col_w.max(420.0), left_doc_h)));
        let right_doc_h = self.right_doc.frame().size.height;
        self.right_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(right_w.max(420.0), right_doc_h)));

        // Force crisp re-render of the bench diagram at new aspect width.
        self.state.borrow_mut().last_bench_hash = None;
        self.refresh_bench();
    }

    fn rebuild_preset_popup(&self) {
        let titles: Vec<Retained<NSString>> = {
            let st = self.state.borrow();
            st.presets
                .iter()
                .map(|s| NSString::from_str(&format!("{} · {}", s.process.short_label(), s.short_name)))
                .collect()
        };
        self.preset_popup.removeAllItems();
        self.preset_popup.addItemsWithTitles(&NSArray::from_retained_slice(&titles));
    }

    fn on_select_preset(&self, idx: isize) {
        let chosen = {
            let mut st = self.state.borrow_mut();
            let Some(preset) = st.presets.get(idx as usize).cloned() else {
                return;
            };
            st.stock = preset.clone();
            st.orange_mask_scale = 1.0;
            st.bleach_bypass_mix = 0.0;
            st.base_dye_preset = guess_dye_preset(&preset);
            (st.stock.clone(), st.settings)
        };
        self.refresh_all();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: chosen.0, settings: chosen.1, is_live_drag: false });
    }

    fn on_rename(&self, new_name: &str) {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return;
        }
        let emitted = {
            let mut st = self.state.borrow_mut();
            st.stock.full_name = trimmed.to_string();
            st.stock.short_name = derive_short_film_name(trimmed);
            st.stock.id = make_lens_slug(trimmed);
            (st.stock.clone(), st.settings)
        };
        self.refresh_bench();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag: false });
    }

    fn on_randomize_wacky(&self) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64);
            st.random_counter = st.random_counter.wrapping_add(1);
            let stock = FilmStock::randomize_wacky(now ^ st.random_counter.wrapping_mul(0x517C_C1B7_2722_0A95));
            st.base_dye_preset = guess_dye_preset(&stock);
            st.orange_mask_scale = 1.0;
            st.bleach_bypass_mix = 0.0;
            st.stock = stock;
            (st.stock.clone(), st.settings)
        };
        self.refresh_all();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag: false });
    }

    fn on_select_crystal(&self, mat: CrystalMaterial) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            let full = st.apply_full_crystal_chem;
            st.stock.apply_crystal_material(mat, full);
            if full {
                st.base_dye_preset = guess_dye_preset(&st.stock);
                st.orange_mask_scale = 1.0;
                st.bleach_bypass_mix = 0.0;
            }
            (st.stock.clone(), st.settings)
        };
        self.refresh_all();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag: false });
    }

    fn on_select_dye_preset(&self, preset: DyePreset) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            st.base_dye_preset = preset;
            st.orange_mask_scale = 1.0;
            st.bleach_bypass_mix = 0.0;
            st.stock.apply_dye_preset(preset);
            (st.stock.clone(), st.settings)
        };
        self.refresh_all();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag: false });
    }

    fn on_change_dye_mods(&self, mask_scale: Option<f32>, bleach_mix: Option<f32>, is_live_drag: bool) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            if let Some(m) = mask_scale {
                st.orange_mask_scale = m.clamp(0.0, 2.0);
            }
            if let Some(b) = bleach_mix {
                st.bleach_bypass_mix = b.clamp(0.0, 1.0);
            }
            let base_fog = st.stock.dye_set.base_density;
            let mut dyes = st.base_dye_preset.dye_set();
            dyes.base_density = base_fog;
            dyes.scale_orange_mask(f64::from(st.orange_mask_scale));
            dyes.apply_bleach_bypass(f64::from(st.bleach_bypass_mix));
            st.stock.dye_set = dyes;
            (st.stock.clone(), st.settings)
        };
        self.refresh_bench();
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag });
    }

    fn edit_stock(&self, is_live_drag: bool, f: impl FnOnce(&mut FilmStock, &mut FilmProcessSettings)) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            let FilmEditorState { stock, settings, .. } = &mut *st;
            f(stock, settings);
            (stock.clone(), *settings)
        };
        if is_live_drag {
            self.refresh_bench();
        } else {
            self.refresh_all();
        }
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag });
    }

    fn edit_hd_curves(&self, is_live_drag: bool, f: impl Fn(&mut eriscamera_film::HdCurve)) {
        let emitted = {
            let mut st = self.state.borrow_mut();
            let ch = st.hd_channel;
            if ch == 0 {
                for curve in &mut st.stock.hd_curves {
                    f(curve);
                }
            } else if let Some(curve) = st.stock.hd_curves.get_mut(ch - 1) {
                f(curve);
            }
            (st.stock.clone(), st.settings)
        };
        self.refresh_bench();
        if !is_live_drag {
            self.refresh_controls_from_state();
        }
        (self.on_event)(FilmEditorEvent::LiveEdit { stock: emitted.0, settings: emitted.1, is_live_drag });
    }

    fn refresh_all(&self) {
        self.refresh_controls_from_state();
        self.refresh_bench();
    }

    fn refresh_controls_from_state(&self) {
        let (stock, settings, preset_idx, hd_channel, full_crys, om_scale, bb_mix, dye_preset) = {
            let st = self.state.borrow();
            let p_idx = st.presets.iter().position(|p| p.id == st.stock.id).map(|i| i as isize).unwrap_or(-1);
            (
                st.stock.clone(),
                st.settings,
                p_idx,
                st.hd_channel,
                st.apply_full_crystal_chem,
                st.orange_mask_scale,
                st.bleach_bypass_mix,
                st.base_dye_preset,
            )
        };

        if preset_idx >= 0 && self.preset_popup.indexOfSelectedItem() != preset_idx {
            self.preset_popup.selectItemAtIndex(preset_idx);
        }
        if self.name_field.stringValue().to_string() != stock.full_name {
            self.name_field.setStringValue(&NSString::from_str(&stock.full_name));
        }

        // Left column sync
        let p_idx = FilmProcess::ALL.iter().position(|&p| p == stock.process).unwrap_or(0) as isize;
        if self.process_seg.selectedSegment() != p_idx {
            self.process_seg.setSelectedSegment(p_idx);
        }
        self.sl_iso.set_value(f64::from(stock.iso.clamp(25, 6400)).log2().clamp(ISO_LOG_MIN, ISO_LOG_MAX));
        self.sl_kelvin.set_value(f64::from(stock.balance_kelvin.clamp(2200, 9000)));
        self.sl_awb.set_value(f64::from(stock.auto_white_balance.clamp(0.0, 1.0)));

        let crys_idx = CrystalMaterial::ALL.iter().position(|&c| c == stock.crystal_material).unwrap_or(0) as isize;
        if self.crystal_popup.indexOfSelectedItem() != crys_idx {
            self.crystal_popup.selectItemAtIndex(crys_idx);
        }
        let fc_state = if full_crys { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.full_crystal_check.state() != fc_state {
            self.full_crystal_check.setState(fc_state);
        }

        let sp_idx = SpectralProfile::ALL.iter().position(|&s| s == stock.spectral_profile).unwrap_or(0) as isize;
        if self.spectral_popup.indexOfSelectedItem() != sp_idx {
            self.spectral_popup.selectItemAtIndex(sp_idx);
        }
        let dy_idx = DyePreset::ALL.iter().position(|&d| d == dye_preset).unwrap_or(0) as isize;
        if self.dye_popup.indexOfSelectedItem() != dy_idx {
            self.dye_popup.selectItemAtIndex(dy_idx);
        }
        self.sl_orange_mask.set_value(f64::from(om_scale));
        self.sl_base_fog.set_value(stock.dye_set.base_density[3].clamp(0.0, 0.80));
        self.sl_bleach_bypass.set_value(f64::from(bb_mix));

        let base_idx = guess_base_material_index(&stock);
        if self.base_popup.indexOfSelectedItem() != base_idx {
            self.base_popup.selectItemAtIndex(base_idx);
        }

        let b_idx = match stock.emulsion.anti_halation_backing {
            AntiHalationBacking::Remjet { .. } => 0,
            AntiHalationBacking::DyedBase { .. } => 1,
            AntiHalationBacking::StrippedAir => 2,
            AntiHalationBacking::Mirror { .. } => 3,
        };
        if self.backing_seg.selectedSegment() != b_idx {
            self.backing_seg.setSelectedSegment(b_idx);
        }
        match stock.emulsion.anti_halation_backing {
            AntiHalationBacking::Remjet { absorbance } | AntiHalationBacking::DyedBase { absorbance } => {
                self.sl_backing_param.set_enabled(true);
                self.sl_backing_param.set_value_with_text(f64::from(absorbance), &format!("{absorbance:.2} OD"));
            }
            AntiHalationBacking::Mirror { reflectance } => {
                self.sl_backing_param.set_enabled(true);
                self.sl_backing_param.set_value_with_text(
                    f64::from(reflectance * 3.5),
                    &format!("{}% R", (reflectance * 100.0).round() as i32),
                );
            }
            AntiHalationBacking::StrippedAir => {
                self.sl_backing_param.set_enabled(false);
                self.sl_backing_param.set_value_with_text(0.0, "Air (TIR)");
            }
        }
        self.sl_base_thick.set_value(f64::from(stock.emulsion.base_thickness_um.clamp(40.0, 600.0)));
        self.sl_n_base.set_value(f64::from(stock.emulsion.n_base.clamp(1.20, 2.60)));
        self.sl_n_emulsion.set_value(f64::from(stock.emulsion.n_emulsion.clamp(1.30, 2.20)));
        self.sl_base_abs.set_value(f64::from(stock.emulsion.base_absorption_per_mm.clamp(0.0, 2.0)));
        self.sl_scatter_mfp.set_value(f64::from(stock.emulsion.scatter_um[0].clamp(3.0, 35.0)));
        self.sl_yellow_filter.set_value(f64::from(stock.emulsion.yellow_filter_um.clamp(0.0, 5.0)));
        self.sl_layer_thick.set_value(f64::from(stock.emulsion.red_layer_um.clamp(1.5, 16.0)));

        // Right column sync
        if self.hd_chan_seg.selectedSegment() != hd_channel as isize {
            self.hd_chan_seg.setSelectedSegment(hd_channel as isize);
        }
        let curve = if hd_channel == 0 { stock.hd_curves[1] } else { stock.hd_curves[(hd_channel - 1).min(2)] };
        self.sl_hd_dmin.set_value(f64::from(curve.d_min.clamp(0.02, 0.80)));
        self.sl_hd_dmax.set_value(f64::from(curve.d_max.clamp(0.90, 4.00)));
        self.sl_hd_gamma.set_value(f64::from(curve.gamma.clamp(0.25, 3.50)));
        self.sl_hd_toe.set_value(f64::from(curve.toe_softness.clamp(0.20, 2.50)));
        self.sl_hd_shoulder.set_value(f64::from(curve.shoulder_softness.clamp(0.20, 2.50)));
        self.sl_hd_speed.set_value(f64::from(curve.speed_offset_ev.clamp(-2.0, 2.0)));

        let (dir_sat, dir_twist) = stock.dir_saturation_and_twist();
        self.sl_dir_sat.set_value(f64::from(dir_sat.clamp(-0.25, 0.45)));
        self.sl_dir_twist.set_value(f64::from(dir_twist.clamp(-0.30, 0.30)));

        self.sl_recip_r.set_value(f64::from(stock.reciprocity_p[0].clamp(0.40, 1.00)));
        self.sl_recip_g.set_value(f64::from(stock.reciprocity_p[1].clamp(0.40, 1.00)));
        self.sl_recip_b.set_value(f64::from(stock.reciprocity_p[2].clamp(0.40, 1.00)));

        let sh_idx = match settings.shutter_time_s {
            None => 0,
            Some(t) if t < 1.0 => 1,
            Some(t) if t < 8.0 => 2,
            Some(t) if t < 30.0 => 3,
            Some(_) => 4,
        };
        if self.shutter_test_seg.selectedSegment() != sh_idx {
            self.shutter_test_seg.setSelectedSegment(sh_idx);
        }

        let m_idx = GrainMorphology::ALL.iter().position(|&m| m == stock.grain_spec.morphology).unwrap_or(0) as isize;
        if self.morph_seg.selectedSegment() != m_idx {
            self.morph_seg.setSelectedSegment(m_idx);
        }
        self.sl_grain_rms.set_value(f64::from(stock.grain_spec.rms_granularity.clamp(2.0, 40.0)));
        self.sl_grain_diam.set_value(f64::from(stock.grain_spec.crystal_diameter_um[1].clamp(2.0, 28.0)));
        self.sl_grain_clump.set_value(f64::from(stock.grain_spec.clumping.clamp(0.0, 1.0)));
        self.sl_grain_chroma.set_value(f64::from(stock.grain_spec.chroma_coupling.clamp(0.0, 1.0)));
        self.sl_grain_peak.set_value(f64::from(stock.grain_spec.midtone_peak.clamp(0.10, 0.65)));

        // Keep `self_weak` alive for symmetry with LensEditorInner
        let _ = self.self_weak.strong_count();
    }

    fn refresh_bench(&self) {
        let (stock, settings, hash) = {
            let mut st = self.state.borrow_mut();
            let h = compute_package_hash(&st.stock, &st.settings);
            if st.last_bench_hash == Some(h) {
                return;
            }
            st.last_bench_hash = Some(h);
            (st.stock.clone(), st.settings, h)
        };
        let _ = hash;

        let bench_sz = self.bench_box.bounds().size;
        let px_w = ((bench_sz.width.max(300.0) * 2.0).round() as u32).clamp(600, 2400);
        let px_h = ((bench_sz.height.max(120.0) * 2.0).round() as u32).clamp(240, 600);
        let rgba = render_film_hd_card_rgba(&stock, &settings, px_w, px_h);
        if let Some(cg) = rgba_to_cgimage(&rgba, px_w, px_h) {
            disable_ca_actions(|| unsafe {
                self.bench_image_layer.setContents(Some(cf_as_any_object(cg.as_ref())));
            });
        }

        let telemetry = format_film_lab_telemetry(&stock, &settings);
        self.telemetry_label.setStringValue(&NSString::from_str(&telemetry));
    }
}

fn add_section_header(parent: &FlippedView, mtm: MainThreadMarker, y: f64, width: f64, title: &str) {
    let hdr =
        make_semantic_label(mtm, title, &font_ui(11.5, weight_semibold()), &color_accent(), NSTextAlignment::Left);
    hdr.setFrame(CGRect::new(CGPoint::new(PAD, y), CGSize::new(width, 16.0)));
    parent.addSubview(&hdr);
}

#[allow(clippy::too_many_arguments)]
fn make_lab_slider(
    parent: &FlippedView,
    mtm: MainThreadMarker,
    y: f64,
    width: f64,
    label: &str,
    min: f64,
    max: f64,
    initial: f64,
    format: fn(f64) -> String,
    weak: Weak<FilmEditorInner>,
    mutate: fn(&mut FilmStock, &mut FilmProcessSettings, f64),
) -> LabeledSlider {
    let sl = LabeledSlider::new_live(mtm, width, label, min, max, initial, format, move |v, drag| {
        if let Some(ed) = weak.upgrade() {
            ed.edit_stock(drag, |s, settings| mutate(s, settings, v));
        }
    });
    sl.container.setFrame(CGRect::new(CGPoint::new(PAD, y), CGSize::new(width, 34.0)));
    parent.addSubview(&sl.container);
    sl
}

#[allow(clippy::too_many_arguments)]
fn make_hd_slider(
    parent: &FlippedView,
    mtm: MainThreadMarker,
    y: f64,
    width: f64,
    label: &str,
    min: f64,
    max: f64,
    initial: f64,
    format: fn(f64) -> String,
    weak: Weak<FilmEditorInner>,
    mutate: fn(&mut eriscamera_film::HdCurve, f64),
) -> LabeledSlider {
    let sl = LabeledSlider::new_live(mtm, width, label, min, max, initial, format, move |v, drag| {
        if let Some(ed) = weak.upgrade() {
            ed.edit_hd_curves(drag, |c| mutate(c, v));
        }
    });
    sl.container.setFrame(CGRect::new(CGPoint::new(PAD, y), CGSize::new(width, 34.0)));
    parent.addSubview(&sl.container);
    sl
}

fn guess_base_material_index(stock: &FilmStock) -> isize {
    let mut best_idx = 0isize;
    let mut best_err = f32::INFINITY;
    for (idx, &mat) in FilmBaseMaterial::ALL.iter().enumerate() {
        let mut probe = stock.emulsion;
        mat.apply_to_stack(&mut probe);
        let d_n = (probe.n_base - stock.emulsion.n_base) * 8.0;
        let d_t = (probe.base_thickness_um - stock.emulsion.base_thickness_um) / 60.0;
        let d_a = (probe.base_absorption_per_mm - stock.emulsion.base_absorption_per_mm) * 3.0;
        let err = d_n * d_n + d_t * d_t + d_a * d_a;
        if err < best_err {
            best_err = err;
            best_idx = idx as isize;
        }
    }
    best_idx
}

fn guess_dye_preset(stock: &FilmStock) -> DyePreset {
    for &preset in &DyePreset::ALL {
        if preset.dye_set() == stock.dye_set {
            return preset;
        }
    }
    if stock.dye_set.is_monochrome {
        DyePreset::SilverMonochrome
    } else if !stock.process.is_negative() {
        DyePreset::E6Neutral
    } else {
        DyePreset::C41Portra
    }
}

#[cfg(test)]
mod tests {
    use eriscamera_film::find_film;

    use super::*;

    #[test]
    fn custom_film_id_disambiguation_and_short_name_derivation() {
        let mut stock = find_film("portra").unwrap();
        ensure_distinct_custom_film_id(&mut stock);
        assert_eq!(stock.id, "kodak-portra-400-lab");
        assert!(stock.full_name.ends_with("(Lab)"));
        assert_eq!(stock.manufacturer, "ErisLab");

        assert_eq!(derive_short_film_name("  My Crazy Cheddar Film 9000  "), "My Crazy Cheddar F");
        assert_eq!(derive_short_film_name(""), "Custom Film");
    }
}
