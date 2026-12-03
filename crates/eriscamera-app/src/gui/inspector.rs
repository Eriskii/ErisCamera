//! Native macOS frosted vibrancy sidebar inspector (`NSVisualEffectView` + transparent
//! `NSScrollView`) hosting adaptive lens cards, native `NSSegmentedControl` aperture/mapping/
//! tone-curve/Depth Pro 2 pickers, live ray-traced optical bench card, and system sliders.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use eriscamera_depth::{DepthModelVariant, DepthResolution, DistanceMapping, ModelComponent};
use eriscamera_film::{
    AntiHalationBacking, FilmFormat, FilmOutputMode, FilmProcessSettings, FilmStock, GrainMorphology, builtin_films,
    compute_package_hash, exotic_films, render_film_hd_card_rgba,
};
use eriscamera_image::{RawDecodeMode, ToneMapCurve};
use eriscamera_optics::{
    LensPrescription, PerspectiveMode, SurfaceKind, estimate_lens_mass, render_mini_optics_card_rgba,
};
use eriscamera_render::{OpticalCharacterParams, ViewMode};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSButton, NSControlSize, NSControlStateValueOff, NSControlStateValueOn, NSPopUpButton, NSScrollView,
    NSSegmentedControl, NSTextAlignment, NSTextField, NSView, NSVisualEffectBlendingMode, NSVisualEffectMaterial,
    NSVisualEffectState, NSVisualEffectView,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSString};
use objc2_quartz_core::CALayer;

use crate::gui::controls::{
    Action, FlippedView, LabeledSlider, LensCardView, OpticalBenchContainerView, PopUpAction, SegmentedAction,
    StatusDotView, StatusTone, ToggleAction, make_checkbox, make_popup_button, make_push_button, make_segmented_labels,
    make_semantic_label, make_separator,
};
use crate::theme::{
    SIDEBAR_PAD_X, SIDEBAR_WIDTH, cf_as_any_object, color_accent, color_label, color_secondary_label,
    color_tertiary_label, disable_ca_actions, font_digits, font_ui, format_f_stop, format_lens_card_labels,
    rgba_to_cgimage, weight_medium, weight_regular, weight_semibold,
};

/// Ordered lens cards displayed in the 2×3 inspector grid (`None` = Original / Native Bypass).
pub const LENS_GRID_ORDER: [Option<&str>; 6] = [
    None,
    Some("leica-summilux-35"),
    Some("zeiss-planar-50"),
    Some("helios-44-2-58"),
    Some("zeiss-planar-85"),
    Some("canon-fd-55"),
];

/// Ordered exotic Optical Lab lens preset IDs for the Advanced 3×3 segmented picker.
pub const EXOTIC_LAB_IDS: [&str; 9] = [
    "einstein-grav-50",
    "kerr-spin-50",
    "reissner-charged-50",
    "singulux-50",
    "ergolux-50",
    "coulomblux-50",
    "fromagelux-85",
    "hypercentric-35",
    "veselago-meta-50",
];

const PERSPECTIVE_MODES: [PerspectiveMode; 3] =
    [PerspectiveMode::Entocentric, PerspectiveMode::Telecentric, PerspectiveMode::Hypercentric];

const DEPTH_TIERS: [DepthModelVariant; 4] =
    [DepthModelVariant::Small, DepthModelVariant::Base, DepthModelVariant::Large, DepthModelVariant::Huge];

const TONEMAP_CURVES: [ToneMapCurve; 4] =
    [ToneMapCurve::Natural, ToneMapCurve::AgX, ToneMapCurve::FilmicAces, ToneMapCurve::None];

const FILM_FORMATS: [FilmFormat; 5] = FilmFormat::ALL;

const FILM_OUTPUT_MODES: [FilmOutputMode; 4] =
    [FilmOutputMode::NoritsuScan, FilmOutputMode::FrontierScan, FilmOutputMode::Ra4Print, FilmOutputMode::RawNegative];

/// Log2 slider bounds for the continuous unconstrained aperture slider (`f/0.10..=f/32.0`).
const APERTURE_LOG_MIN: f64 = -std::f64::consts::LOG2_10; // log2(0.10)
const APERTURE_LOG_MAX: f64 = 5.0; // log2(32.0)

/// Log10 slider bounds for entrance pupil diameter override (`1 mm..=500 mm`).
const PUPIL_LOG_MIN: f64 = 0.0; // log10(1.0)
const PUPIL_LOG_MAX: f64 = 2.698_970_004_336_018_7; // log10(500.0)

/// Typed user actions emitted by the unified toolbar, inspector sidebar, and menu bar.
#[derive(Debug, Clone)]
pub enum UiAction {
    OpenPhoto,
    ExportPhoto,
    SetViewMode(ViewMode),
    ToggleAdvancedMode,
    SetAdvancedMode(bool),
    OpenLensPicker,
    OpenLensEditor,
    OpenLens3dViewer,
    ImportLens,
    ExportLens,
    SelectLens(Option<String>),
    SelectAperture(f32),
    SetDistanceMapping(DistanceMapping),
    ResetFocus,
    SaveRayDiagram,
    SavePsfGallery,
    SetVignetting(f32),
    SetDistortion(f32),
    SetVeilingGlare(f32),
    SetHighlightRolloff(f32),
    SetGrain(f32),
    SetMicroContrast(f32),
    SetExposureEv(f32),
    SetToneMap(ToneMapCurve),
    SetRealisticMaterials(bool),
    ToggleRealisticMaterials,
    SetShowLensBanner(bool),
    ToggleShowLensBanner,
    ResetCharacter,

    // Physically-Simulated Film Emulation controls
    OpenFilmEditor,
    ImportFilm,
    ExportFilm,
    SelectFilm(Option<String>),
    SetFilmFormat(FilmFormat),
    SetFilmOutputMode(FilmOutputMode),
    SetFilmPushPull(f32),
    SetFilmHalationStrength(f32),
    SetFilmGrainStrength(f32),
    SetFilmStripRemjet(bool),
    SaveFilmDiagram,
    ResetFilm,

    // RAW & EXIF Intelligence controls
    SetRawDecodeMode(RawDecodeMode),
    SetSubtractNativeBlur(bool),
    SetCompensateTakingLens(bool),
    SetPreserveExif(bool),
    UseEmbeddedDepth,

    SelectDepthModel(DepthModelVariant),
    SelectDepthResolution(DepthResolution),
    DownloadModel(ModelComponent),
    RerunDepth,

    // Advanced Optical Lab controls
    SetUnconstrainedAperture(bool),
    SetContinuousAperture { f_stop: f32, is_live_drag: bool },
    SetEntrancePupilOverrideEnabled(bool),
    SetEntrancePupilDiameter { diameter_mm: f64, is_live_drag: bool },
    SetIrisBlades { blades: u32, is_live_drag: bool },
    SetIrisRoundness { roundness: f64, is_live_drag: bool },
    AddFocusPointAuto,
    RemoveLastFocusPoint,
    ClearExtraFocusPoints,
    SetPerspectiveMode(PerspectiveMode),
    SetPerspectiveWarp(f32),
    SetAberrationSpherical { value: f32, is_live_drag: bool },
    SetAberrationComa { value: f32, is_live_drag: bool },
    SetAberrationAstigmatism { value: f32, is_live_drag: bool },
    SetAberrationLoca { value: f32, is_live_drag: bool },
    SetAberrationLateralCa { value: f32, is_live_drag: bool },
    SetAberrationFieldCurvature { value: f32, is_live_drag: bool },
    SetAberrationCatsEye { value: f32, is_live_drag: bool },
    ResetAberrations,
}

/// Owned snapshot passed into [`InspectorPanel::sync`] so no `AppState` borrow is held during UI updates.
#[derive(Debug, Clone)]
pub struct InspectorSyncState {
    pub exif_badge: String,
    pub exif_telemetry: String,
    pub is_raw: bool,
    pub raw_decode_mode: RawDecodeMode,
    pub has_embedded_depth: bool,
    pub has_native_lens_opcodes: bool,
    pub subtract_native_blur: bool,
    pub compensate_taking_lens: bool,
    pub preserve_exif_on_export: bool,
    pub selected_lens_id: Option<String>,
    pub active_lens: Option<LensPrescription>,
    pub f_stop: f32,
    pub distance_mapping: DistanceMapping,
    pub focus_distance_m: f32,
    pub focus_point_count: usize,
    pub character: OpticalCharacterParams,
    pub realistic_materials: bool,
    pub show_lens_banner: bool,
    pub selected_film_id: Option<String>,
    pub active_film: Option<FilmStock>,
    pub custom_films: Vec<(String, String)>,
    pub film_settings: FilmProcessSettings,
    pub depth_backend_name: String,
    pub selected_tier: DepthModelVariant,
    pub selected_res: DepthResolution,
    pub tier_installed: [bool; 4],
    pub fov_installed: bool,
    pub busy_depth: bool,
    pub downloading: Option<(ModelComponent, f32)>,
    pub advanced_mode: bool,
    pub custom_lenses: Vec<(String, String)>,
    pub unconstrained_aperture: bool,
    pub perspective_mode: PerspectiveMode,
    pub perspective_warp: f32,
}

/// Right fixed-width (`320pt`) frosted vibrancy macOS inspector sidebar.
pub struct InspectorPanel {
    pub container: Retained<NSVisualEffectView>,
    pub scroll_view: Retained<NSScrollView>,
    doc: Retained<FlippedView>,
    standard_doc_h: f64,
    advanced_height: f64,
    last_advanced_mode: Cell<bool>,

    // Section 1: Lens grid + Visual Lens Library trigger
    exif_label: Retained<NSTextField>,
    lens_cards: Vec<(Option<String>, Retained<LensCardView>)>,
    browse_lenses_btn: Retained<NSButton>,

    // Section 2: Aperture & focus
    aperture_value_label: Retained<NSTextField>,
    aperture_seg: Retained<NSSegmentedControl>,
    aperture_stops: Rc<RefCell<Vec<f32>>>,
    last_aperture_lens_key: RefCell<Option<Option<String>>>,
    distance_seg: Retained<NSSegmentedControl>,
    focus_label: Retained<NSTextField>,

    // Section 3: Optical bench
    view_3d_btn: Retained<NSButton>,
    bench_box: Retained<OpticalBenchContainerView>,
    bench_spec_label: Retained<NSTextField>,
    bench_image_layer: Retained<CALayer>,
    bench_bypass_label: Retained<NSTextField>,
    bench_cache_key: RefCell<Option<(Option<u64>, i32)>>,
    save_diagram_btn: Retained<NSButton>,
    save_psf_btn: Retained<NSButton>,

    // Section 4: Character sliders, tone curve & framing banner
    sl_vignette: LabeledSlider,
    sl_distortion: LabeledSlider,
    sl_glare: LabeledSlider,
    sl_rolloff: LabeledSlider,
    sl_grain: LabeledSlider,
    sl_micro_contrast: LabeledSlider,
    sl_exposure: LabeledSlider,
    tonemap_seg: Retained<NSSegmentedControl>,
    realistic_materials_check: Retained<NSButton>,
    show_lens_banner_check: Retained<NSButton>,

    // Section 5: Film Emulation (Ray-Traced Photochemical Darkroom)
    film_popup: Retained<NSPopUpButton>,
    film_popup_ids: Rc<RefCell<Vec<String>>>,
    last_custom_films: RefCell<Vec<(String, String)>>,
    film_card_box: Retained<OpticalBenchContainerView>,
    film_card_image_layer: Retained<CALayer>,
    film_card_off_label: Retained<NSTextField>,
    film_spec_label: Retained<NSTextField>,
    film_card_cache_key: RefCell<Option<Option<u64>>>,
    save_film_diagram_btn: Retained<NSButton>,
    film_format_seg: Retained<NSSegmentedControl>,
    film_output_seg: Retained<NSSegmentedControl>,
    sl_film_push: LabeledSlider,
    sl_film_halation: LabeledSlider,
    sl_film_grain: LabeledSlider,
    film_strip_remjet_check: Retained<NSButton>,

    // Section 6: RAW & EXIF Intelligence
    raw_mode_badge_label: Retained<NSTextField>,
    exif_telemetry_label: Retained<NSTextField>,
    raw_linear_check: Retained<NSButton>,
    subtract_native_blur_check: Retained<NSButton>,
    compensate_lens_check: Retained<NSButton>,
    preserve_exif_check: Retained<NSButton>,

    // Section 7: Depth Pro 2 & Embedded LiDAR/Portrait Depth
    depth_backend_label: Retained<NSTextField>,
    depth_tier_seg: Retained<NSSegmentedControl>,
    depth_res_seg: Retained<NSSegmentedControl>,
    depth_status_dot: Retained<StatusDotView>,
    depth_status_label: Retained<NSTextField>,
    download_model_btn: Retained<NSButton>,
    download_fov_btn: Retained<NSButton>,
    rerun_depth_btn: Retained<NSButton>,
    embedded_depth_btn: Retained<NSButton>,
    selected_tier_for_dl: Rc<Cell<DepthModelVariant>>,

    // Section 6: Optical Lab (Advanced) — strictly hidden when `advanced_mode == false`
    advanced_container: Retained<FlippedView>,
    exotic_seg_row1: Retained<NSSegmentedControl>,
    exotic_seg_row2: Retained<NSSegmentedControl>,
    exotic_seg_row3: Retained<NSSegmentedControl>,
    custom_lens_popup: Retained<NSPopUpButton>,
    custom_lens_ids: Rc<RefCell<Vec<String>>>,
    last_custom_lenses: RefCell<Vec<(String, String)>>,
    export_lens_btn: Retained<NSButton>,
    unconstrained_check: Retained<NSButton>,
    sl_cont_aperture: LabeledSlider,
    pupil_override_check: Retained<NSButton>,
    sl_pupil_diam: LabeledSlider,
    sl_iris_blades: LabeledSlider,
    sl_iris_roundness: LabeledSlider,
    multi_focus_label: Retained<NSTextField>,
    remove_focus_btn: Retained<NSButton>,
    clear_focus_btn: Retained<NSButton>,
    perspective_seg: Retained<NSSegmentedControl>,
    sl_perspective_warp: LabeledSlider,
    sl_ab_spherical: LabeledSlider,
    sl_ab_coma: LabeledSlider,
    sl_ab_astigmatism: LabeledSlider,
    sl_ab_loca: LabeledSlider,
    sl_ab_lateral_ca: LabeledSlider,
    sl_ab_field_curvature: LabeledSlider,
    sl_ab_cats_eye: LabeledSlider,

    // Retained weak-target action objects for all native AppKit controls.
    _actions: Vec<Retained<Action>>,
    _seg_actions: Vec<Retained<SegmentedAction>>,
    _toggle_actions: Vec<Retained<ToggleAction>>,
    _popup_actions: Vec<Retained<PopUpAction>>,
}

impl InspectorPanel {
    pub fn new(
        mtm: MainThreadMarker,
        full_height: f64,
        safe_height: f64,
        lenses: &[LensPrescription],
        initial_advanced: bool,
        on_action: Rc<dyn Fn(UiAction)>,
    ) -> Self {
        let inner_w = SIDEBAR_WIDTH - 2.0 * SIDEBAR_PAD_X; // 288.0 pt
        let mut actions = Vec::new();
        let mut seg_actions = Vec::new();
        let mut toggle_actions = Vec::new();
        let mut popup_actions = Vec::new();

        // Outer translucent macOS Sidebar vibrancy material spanning full window height.
        let container = NSVisualEffectView::initWithFrame(
            NSVisualEffectView::alloc(mtm),
            CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, full_height)),
        );
        container.setMaterial(NSVisualEffectMaterial::Sidebar);
        container.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        container.setState(NSVisualEffectState::FollowsWindowActiveState);

        // Transparent scroll view inset cleanly below the unified toolbar.
        let scroll_view = NSScrollView::initWithFrame(
            NSScrollView::alloc(mtm),
            CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, safe_height)),
        );
        scroll_view.setHasVerticalScroller(true);
        scroll_view.setHasHorizontalScroller(false);
        scroll_view.setAutohidesScrollers(true);
        scroll_view.setDrawsBackground(false);
        scroll_view.setAutomaticallyAdjustsContentInsets(false);

        let doc = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, 1100.0)), None);

        // --- SECTION 1: LENS ---
        let mut y = 14.0;
        let lens_hdr = make_semantic_label(
            mtm,
            "Lens",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        lens_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(80.0, 16.0)));
        doc.addSubview(&lens_hdr);

        let exif_label = make_semantic_label(
            mtm,
            "50mm · f/1.40",
            &font_digits(11.0, weight_regular()),
            &color_tertiary_label(),
            NSTextAlignment::Right,
        );
        exif_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 80.0, y), CGSize::new(inner_w - 80.0, 16.0)));
        doc.addSubview(&exif_label);

        y += 22.0;
        let card_gap = 8.0;
        let card_w = (inner_w - card_gap) * 0.5;
        let card_h = 46.0;
        let mut lens_cards = Vec::with_capacity(LENS_GRID_ORDER.len());

        for (idx, maybe_id) in LENS_GRID_ORDER.iter().enumerate() {
            let col = (idx % 2) as f64;
            let row = (idx / 2) as f64;
            let cx = SIDEBAR_PAD_X + col * (card_w + card_gap);
            let cy = y + row * (card_h + card_gap);
            let rect = CGRect::new(CGPoint::new(cx, cy), CGSize::new(card_w, card_h));

            let (title, subtitle, owned_id) = match maybe_id {
                None => ("Original".to_string(), "Native · Bypass".to_string(), None),
                Some(id) => {
                    if let Some(l) = lenses.iter().find(|x| x.id == *id) {
                        let (t, s) = format_lens_card_labels(l);
                        (t, s, Some(l.id.clone()))
                    } else {
                        ((*id).to_string(), "Lens".to_string(), Some((*id).to_string()))
                    }
                }
            };

            let cb = Rc::clone(&on_action);
            let target_id = owned_id.clone();
            let card = LensCardView::new(mtm, rect, &title, &subtitle, move || {
                cb(UiAction::SelectLens(target_id.clone()));
            });
            doc.addSubview(&card);
            lens_cards.push((owned_id, card));
        }

        y += 3.0 * card_h + 2.0 * card_gap + 10.0;
        let (browse_lenses_btn, browse_act) = {
            let cb = Rc::clone(&on_action);
            make_push_button(
                mtm,
                CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 26.0)),
                "Browse Visual Lens Library… (⌘K)",
                NSControlSize::Regular,
                move || cb(UiAction::OpenLensPicker),
            )
        };
        actions.push(browse_act);
        doc.addSubview(&browse_lenses_btn);

        y += 36.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 2: APERTURE & FOCUS ---
        let ap_hdr = make_semantic_label(
            mtm,
            "Aperture & Focus",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        ap_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(160.0, 16.0)));
        doc.addSubview(&ap_hdr);

        let aperture_value_label = make_semantic_label(
            mtm,
            "f/1.4",
            &font_digits(12.0, weight_semibold()),
            &color_accent(),
            NSTextAlignment::Right,
        );
        aperture_value_label
            .setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 160.0, y), CGSize::new(inner_w - 160.0, 16.0)));
        doc.addSubview(&aperture_value_label);

        y += 22.0;
        let initial_stops = vec![1.4_f32, 2.0, 2.8, 4.0, 5.6, 8.0];
        let aperture_stops = Rc::new(RefCell::new(initial_stops));
        let stops_ref = Rc::clone(&aperture_stops);
        let cb_ap = Rc::clone(&on_action);
        let (aperture_seg, ap_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 24.0)),
            &["1.4", "2.0", "2.8", "4.0", "5.6", "8.0"],
            NSControlSize::Small,
            &font_digits(11.0, weight_medium()),
            move |idx| {
                // Drop RefCell borrow BEFORE emitting action!
                let maybe_stop = if idx >= 0 { stops_ref.borrow().get(idx as usize).copied() } else { None };
                if let Some(stop) = maybe_stop {
                    cb_ap(UiAction::SelectAperture(stop));
                }
            },
        );
        doc.addSubview(&aperture_seg);
        seg_actions.push(ap_action);

        y += 32.0;
        let dist_lbl = make_semantic_label(
            mtm,
            "Distance",
            &font_ui(11.5, weight_regular()),
            &color_label(),
            NSTextAlignment::Left,
        );
        dist_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(66.0, 16.0)));
        doc.addSubview(&dist_lbl);

        let cb_dist = Rc::clone(&on_action);
        let (distance_seg, dist_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 70.0, y), CGSize::new(inner_w - 70.0, 24.0)),
            &["Equiv. Mag", "Real Dist"],
            NSControlSize::Small,
            &font_ui(11.0, weight_regular()),
            move |idx| {
                let mapping = if idx == 1 { DistanceMapping::RealDist } else { DistanceMapping::EquivMag };
                cb_dist(UiAction::SetDistanceMapping(mapping));
            },
        );
        doc.addSubview(&distance_seg);
        seg_actions.push(dist_action);

        y += 31.0;
        let focus_label = make_semantic_label(
            mtm,
            "Focus: 0.54 m",
            &font_digits(11.5, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        focus_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 4.0), CGSize::new(inner_w - 64.0, 16.0)));
        doc.addSubview(&focus_label);

        let cb_rf = Rc::clone(&on_action);
        let (focus_reset_btn, rf_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + inner_w - 58.0, y), CGSize::new(58.0, 22.0)),
            "Reset",
            NSControlSize::Small,
            move || cb_rf(UiAction::ResetFocus),
        );
        doc.addSubview(&focus_reset_btn);
        actions.push(rf_action);

        y += 32.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 3: OPTICAL BENCH ---
        let bench_hdr = make_semantic_label(
            mtm,
            "Optical Bench",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        bench_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(inner_w - 84.0, 16.0)));
        doc.addSubview(&bench_hdr);

        let cb_3d = Rc::clone(&on_action);
        let (view_3d_btn, view_3d_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + inner_w - 78.0, y), CGSize::new(78.0, 22.0)),
            "3D View…",
            NSControlSize::Small,
            move || cb_3d(UiAction::OpenLens3dViewer),
        );
        view_3d_btn.setToolTip(Some(&NSString::from_str("Open interactive 3D Lens Viewer (⇧⌘3)")));
        doc.addSubview(&view_3d_btn);
        actions.push(view_3d_action);

        y += 26.0;
        let bench_h = 112.0;
        let bench_box = OpticalBenchContainerView::new(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, bench_h)),
        );
        let bench_image_layer = CALayer::layer();
        bench_image_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_w, bench_h)));
        bench_image_layer.setContentsScale(2.0);
        if let Some(layer) = bench_box.layer() {
            layer.addSublayer(&bench_image_layer);
        }
        let bench_bypass_label = make_semantic_label(
            mtm,
            "Native Capture (Bypass)",
            &font_ui(11.5, weight_medium()),
            &crate::theme::ns_color([0.65, 0.68, 0.74, 1.0]),
            NSTextAlignment::Center,
        );
        bench_bypass_label
            .setFrame(CGRect::new(CGPoint::new(8.0, (bench_h - 16.0) * 0.5), CGSize::new(inner_w - 16.0, 16.0)));
        bench_bypass_label.setHidden(true);
        bench_box.addSubview(&bench_bypass_label);
        doc.addSubview(&bench_box);

        y += bench_h + 6.0;
        let bench_spec_label = make_semantic_label(
            mtm,
            "7E/6G · 6 blades",
            &font_digits(10.5, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        bench_spec_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 15.0)));
        doc.addSubview(&bench_spec_label);

        y += 20.0;
        let cb_diag = Rc::clone(&on_action);
        let (save_diagram_btn, diag_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(card_w, 24.0)),
            "Save Diagram…",
            NSControlSize::Small,
            move || cb_diag(UiAction::SaveRayDiagram),
        );
        doc.addSubview(&save_diagram_btn);
        actions.push(diag_action);

        let cb_psf = Rc::clone(&on_action);
        let (save_psf_btn, psf_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + card_w + card_gap, y), CGSize::new(card_w, 24.0)),
            "Save PSF…",
            NSControlSize::Small,
            move || cb_psf(UiAction::SavePsfGallery),
        );
        doc.addSubview(&save_psf_btn);
        actions.push(psf_action);

        y += 34.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 4: CHARACTER ---
        let char_hdr = make_semantic_label(
            mtm,
            "Character",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        char_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(inner_w - 64.0, 16.0)));
        doc.addSubview(&char_hdr);

        let cb_rc = Rc::clone(&on_action);
        let (char_reset_btn, rc_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + inner_w - 58.0, y), CGSize::new(58.0, 22.0)),
            "Reset",
            NSControlSize::Small,
            move || cb_rc(UiAction::ResetCharacter),
        );
        doc.addSubview(&char_reset_btn);
        actions.push(rc_action);

        y += 28.0;
        let defs = OpticalCharacterParams::default();
        let fmt_pct = |v: f64| format!("{}%", (v * 100.0).round() as i32);
        let fmt_ev = |v: f64| format!("{v:+.1} EV");

        let sl_vignette = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Vignetting",
            0.0,
            1.5,
            f64::from(defs.vignetting_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetVignetting(v as f32),
        );
        y += 38.0;
        let sl_distortion = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Distortion",
            0.0,
            1.5,
            f64::from(defs.distortion_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetDistortion(v as f32),
        );
        y += 38.0;
        let sl_glare = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Veiling Glare",
            0.0,
            2.0,
            f64::from(defs.veiling_glare_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetVeilingGlare(v as f32),
        );
        y += 38.0;
        let sl_rolloff = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Highlight Roll-off",
            0.0,
            1.0,
            f64::from(defs.highlight_rolloff),
            fmt_pct,
            &on_action,
            |v| UiAction::SetHighlightRolloff(v as f32),
        );
        y += 38.0;
        let sl_grain = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Sensor Grain",
            0.0,
            1.0,
            f64::from(defs.grain_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetGrain(v as f32),
        );
        y += 38.0;
        let sl_micro_contrast = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Micro-Contrast",
            0.0,
            1.5,
            f64::from(defs.micro_contrast_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetMicroContrast(v as f32),
        );
        y += 38.0;
        let sl_exposure = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Exposure",
            -3.0,
            3.0,
            f64::from(defs.exposure_ev),
            fmt_ev,
            &on_action,
            |v| UiAction::SetExposureEv(v as f32),
        );
        y += 42.0;

        let tm_lbl = make_semantic_label(
            mtm,
            "Tone Curve",
            &font_ui(11.5, weight_regular()),
            &color_label(),
            NSTextAlignment::Left,
        );
        tm_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(72.0, 16.0)));
        doc.addSubview(&tm_lbl);

        let cb_tm = Rc::clone(&on_action);
        let (tonemap_seg, tm_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 74.0, y), CGSize::new(inner_w - 74.0, 24.0)),
            &["Natural", "AgX", "ACES", "Linear"],
            NSControlSize::Small,
            &font_ui(11.0, weight_regular()),
            move |idx| {
                if let Some(&curve) = TONEMAP_CURVES.get(idx as usize) {
                    cb_tm(UiAction::SetToneMap(curve));
                }
            },
        );
        doc.addSubview(&tonemap_seg);
        seg_actions.push(tm_action);

        y += 32.0;
        let cb_mat = Rc::clone(&on_action);
        let (realistic_materials_check, mat_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Realistic Materials (Tint & Haze)",
            true,
            move |checked| cb_mat(UiAction::SetRealisticMaterials(checked)),
        );
        realistic_materials_check.setToolTip(Some(&NSString::from_str(
            "Simulate Beer-Lambert spectral absorption and Mie haze for Liquid Cheddar, Melted Mozzarella, Water, and optical glass (⇧⌘M)",
        )));
        doc.addSubview(&realistic_materials_check);
        toggle_actions.push(mat_action);

        y += 24.0;
        let cb_banner = Rc::clone(&on_action);
        let (show_lens_banner_check, banner_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Top Lens Banner (2D + 3D Iso)",
            false,
            move |checked| cb_banner(UiAction::SetShowLensBanner(checked)),
        );
        show_lens_banner_check.setToolTip(Some(&NSString::from_str(
            "Prepend a matte-black gallery header banner with lens specs, live weight, 2D optical slice, and 3D cutaway (⇧⌘B)",
        )));
        doc.addSubview(&show_lens_banner_check);
        toggle_actions.push(banner_action);

        y += 28.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 5: FILM EMULATION (RAY-TRACED PHOTOCHEMICAL DARKROOM) ---
        let film_hdr = make_semantic_label(
            mtm,
            "Film Emulation",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        film_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(inner_w - 64.0, 16.0)));
        doc.addSubview(&film_hdr);

        let cb_freset = Rc::clone(&on_action);
        let (film_reset_btn, freset_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + inner_w - 58.0, y), CGSize::new(58.0, 22.0)),
            "Reset",
            NSControlSize::Small,
            move || cb_freset(UiAction::ResetFilm),
        );
        doc.addSubview(&film_reset_btn);
        actions.push(freset_action);

        y += 26.0;
        let (initial_film_ids, film_popup_titles) = build_film_popup_items(&[]);
        let film_popup_ids = Rc::new(RefCell::new(initial_film_ids));
        let film_ids_ref = Rc::clone(&film_popup_ids);
        let film_popup_refs: Vec<&str> = film_popup_titles.iter().map(String::as_str).collect();
        let cb_film = Rc::clone(&on_action);
        let (film_popup, film_popup_action) = make_popup_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 24.0)),
            &film_popup_refs,
            NSControlSize::Small,
            move |idx| {
                // Drop RefCell borrow BEFORE emitting action!
                let target = if idx <= 0 { None } else { film_ids_ref.borrow().get((idx - 1) as usize).cloned() };
                cb_film(UiAction::SelectFilm(target));
            },
        );
        doc.addSubview(&film_popup);
        popup_actions.push(film_popup_action);

        y += 30.0;
        let film_card_h = 98.0;
        let film_card_box = OpticalBenchContainerView::new(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, film_card_h)),
        );
        let film_card_image_layer = CALayer::layer();
        film_card_image_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_w, film_card_h)));
        film_card_image_layer.setContentsScale(2.0);
        if let Some(layer) = film_card_box.layer() {
            layer.addSublayer(&film_card_image_layer);
        }
        let film_card_off_label = make_semantic_label(
            mtm,
            "Digital Sensor · Select a Film Stock",
            &font_ui(11.0, weight_medium()),
            &crate::theme::ns_color([0.65, 0.68, 0.74, 1.0]),
            NSTextAlignment::Center,
        );
        film_card_off_label
            .setFrame(CGRect::new(CGPoint::new(8.0, (film_card_h - 16.0) * 0.5), CGSize::new(inner_w - 16.0, 16.0)));
        film_card_box.addSubview(&film_card_off_label);
        doc.addSubview(&film_card_box);

        y += film_card_h + 6.0;
        let film_spec_label = make_semantic_label(
            mtm,
            "Photochemical emulsion off",
            &font_digits(10.5, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        film_spec_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 15.0)));
        doc.addSubview(&film_spec_label);

        y += 20.0;
        let cb_flab = Rc::clone(&on_action);
        let (open_film_lab_btn, flab_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(card_w, 24.0)),
            "Open Film Lab…",
            NSControlSize::Small,
            move || cb_flab(UiAction::OpenFilmEditor),
        );
        open_film_lab_btn.setToolTip(Some(&NSString::from_str(
            "Open the Film Lab Designer (⇧⌘F) to craft custom emulsions with exotic crystals, dyes, bases & H&D curves",
        )));
        doc.addSubview(&open_film_lab_btn);
        actions.push(flab_action);

        let cb_fdiag = Rc::clone(&on_action);
        let (save_film_diagram_btn, fdiag_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + card_w + card_gap, y), CGSize::new(card_w, 24.0)),
            "Save H&D…",
            NSControlSize::Small,
            move || cb_fdiag(UiAction::SaveFilmDiagram),
        );
        save_film_diagram_btn
            .setToolTip(Some(&NSString::from_str("Save high-res H&D sensitometric curve & emulsion cutaway PNG")));
        doc.addSubview(&save_film_diagram_btn);
        actions.push(fdiag_action);

        y += 30.0;
        let ffmt_lbl =
            make_semantic_label(mtm, "Format", &font_ui(11.5, weight_regular()), &color_label(), NSTextAlignment::Left);
        ffmt_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(50.0, 16.0)));
        doc.addSubview(&ffmt_lbl);

        let cb_ffmt = Rc::clone(&on_action);
        let (film_format_seg, ffmt_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 52.0, y), CGSize::new(inner_w - 52.0, 24.0)),
            &["Half", "Cine", "35mm", "6×7", "4×5"],
            NSControlSize::Small,
            &font_ui(10.5, weight_regular()),
            move |idx| {
                if let Some(&fmt) = FILM_FORMATS.get(idx as usize) {
                    cb_ffmt(UiAction::SetFilmFormat(fmt));
                }
            },
        );
        for (i, fmt) in FILM_FORMATS.iter().enumerate() {
            film_format_seg.setToolTip_forSegment(Some(&NSString::from_str(fmt.label())), i as isize);
        }
        doc.addSubview(&film_format_seg);
        seg_actions.push(ffmt_action);

        y += 30.0;
        let fout_lbl =
            make_semantic_label(mtm, "Scan", &font_ui(11.5, weight_regular()), &color_label(), NSTextAlignment::Left);
        fout_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(50.0, 16.0)));
        doc.addSubview(&fout_lbl);

        let cb_fout = Rc::clone(&on_action);
        let (film_output_seg, fout_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 52.0, y), CGSize::new(inner_w - 52.0, 24.0)),
            &["Noritsu", "Frontier", "RA-4", "Neg"],
            NSControlSize::Small,
            &font_ui(10.5, weight_regular()),
            move |idx| {
                if let Some(&mode) = FILM_OUTPUT_MODES.get(idx as usize) {
                    cb_fout(UiAction::SetFilmOutputMode(mode));
                }
            },
        );
        for (i, mode) in FILM_OUTPUT_MODES.iter().enumerate() {
            film_output_seg.setToolTip_forSegment(Some(&NSString::from_str(mode.label())), i as isize);
        }
        doc.addSubview(&film_output_seg);
        seg_actions.push(fout_action);

        y += 32.0;
        let film_defs = FilmProcessSettings::default();
        let sl_film_push = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Push / Pull",
            -2.0,
            3.0,
            f64::from(film_defs.push_pull_stops),
            fmt_ev,
            &on_action,
            |v| UiAction::SetFilmPushPull(v as f32),
        );
        y += 38.0;
        let sl_film_halation = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Halation (TIR)",
            0.0,
            2.5,
            f64::from(film_defs.halation_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetFilmHalationStrength(v as f32),
        );
        y += 38.0;
        let sl_film_grain = make_slider_at(
            &doc,
            mtm,
            y,
            inner_w,
            "Silver Grain",
            0.0,
            2.0,
            f64::from(film_defs.grain_strength),
            fmt_pct,
            &on_action,
            |v| UiAction::SetFilmGrainStrength(v as f32),
        );
        y += 38.0;

        let cb_remjet = Rc::clone(&on_action);
        let (film_strip_remjet_check, remjet_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Strip Remjet (Strong Red Halation)",
            false,
            move |checked| cb_remjet(UiAction::SetFilmStripRemjet(checked)),
        );
        film_strip_remjet_check.setToolTip(Some(&NSString::from_str(
            "Chemically strip the anti-halation backing layer so bright highlights undergo Total Internal Reflection inside the acetate base",
        )));
        doc.addSubview(&film_strip_remjet_check);
        toggle_actions.push(remjet_action);

        y += 28.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 6: RAW & EXIF INTELLIGENCE ---
        let raw_hdr = make_semantic_label(
            mtm,
            "RAW & EXIF",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        raw_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(100.0, 16.0)));
        doc.addSubview(&raw_hdr);

        let raw_mode_badge_label = make_semantic_label(
            mtm,
            "SDR",
            &font_digits(10.5, weight_medium()),
            &color_tertiary_label(),
            NSTextAlignment::Right,
        );
        raw_mode_badge_label
            .setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 100.0, y), CGSize::new(inner_w - 100.0, 16.0)));
        doc.addSubview(&raw_mode_badge_label);

        y += 20.0;
        let exif_telemetry_label = make_semantic_label(
            mtm,
            "No camera EXIF loaded",
            &font_digits(10.5, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        exif_telemetry_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 16.0)));
        doc.addSubview(&exif_telemetry_label);

        y += 22.0;
        let cb_raw_lin = Rc::clone(&on_action);
        let (raw_linear_check, raw_lin_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "RAW Linear Pass-Through (Unclipped)",
            true,
            move |checked| {
                let mode = if checked { RawDecodeMode::LinearPassThrough } else { RawDecodeMode::AppleCalibrated };
                cb_raw_lin(UiAction::SetRawDecodeMode(mode));
            },
        );
        raw_linear_check.setToolTip(Some(&NSString::from_str(
            "Decode RAW sensor data linearly via rawler with HDR headroom > 1.0 instead of Apple calibrated tone curve (reloads active RAW)",
        )));
        doc.addSubview(&raw_linear_check);
        toggle_actions.push(raw_lin_action);

        y += 22.0;
        let cb_sub_blur = Rc::clone(&on_action);
        let (subtract_native_blur_check, sub_blur_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Subtract Native Aperture Blur (EXIF)",
            true,
            move |checked| cb_sub_blur(UiAction::SetSubtractNativeBlur(checked)),
        );
        subtract_native_blur_check.setToolTip(Some(&NSString::from_str(
            "Quadrature subtraction of the taking camera's native optical blur using EXIF FNumber and sensor crop factor",
        )));
        doc.addSubview(&subtract_native_blur_check);
        toggle_actions.push(sub_blur_action);

        y += 22.0;
        let cb_comp = Rc::clone(&on_action);
        let (compensate_lens_check, comp_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Compensate Taking Lens (DNG Opcodes)",
            true,
            move |checked| cb_comp(UiAction::SetCompensateTakingLens(checked)),
        );
        compensate_lens_check.setToolTip(Some(&NSString::from_str(
            "Pre-invert DNG OpcodeList WarpRectilinear distortion & FixVignetteRadial shading before applying the emulated lens",
        )));
        doc.addSubview(&compensate_lens_check);
        toggle_actions.push(comp_action);

        y += 22.0;
        let cb_exif = Rc::clone(&on_action);
        let (preserve_exif_check, exif_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 18.0)),
            "Preserve EXIF & GPS on Export",
            true,
            move |checked| cb_exif(UiAction::SetPreserveExif(checked)),
        );
        preserve_exif_check.setToolTip(Some(&NSString::from_str(
            "Preserve camera EXIF, GPS, DateTimeOriginal, and emulated lens/film description across JPEG, HEIC, PNG, TIFF, and Linear DNG exports",
        )));
        doc.addSubview(&preserve_exif_check);
        toggle_actions.push(exif_action);

        y += 28.0;
        doc.addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(inner_w, 1.0))));
        y += 13.0;

        // --- SECTION 7: DEPTH PRO 2 & EMBEDDED LIDAR/PORTRAIT DEPTH ---
        let depth_hdr = make_semantic_label(
            mtm,
            "Depth Pro 2",
            &font_ui(11.5, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        depth_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(110.0, 16.0)));
        doc.addSubview(&depth_hdr);

        let depth_backend_label = make_semantic_label(
            mtm,
            "No Photo",
            &font_ui(11.0, weight_regular()),
            &color_tertiary_label(),
            NSTextAlignment::Right,
        );
        depth_backend_label
            .setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 110.0, y), CGSize::new(inner_w - 110.0, 16.0)));
        doc.addSubview(&depth_backend_label);

        y += 22.0;
        let model_lbl =
            make_semantic_label(mtm, "Model", &font_ui(11.5, weight_regular()), &color_label(), NSTextAlignment::Left);
        model_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(56.0, 16.0)));
        doc.addSubview(&model_lbl);

        let cb_tier = Rc::clone(&on_action);
        let (depth_tier_seg, tier_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 60.0, y), CGSize::new(inner_w - 60.0, 24.0)),
            &["S", "B", "L", "H+"],
            NSControlSize::Small,
            &font_ui(11.0, weight_medium()),
            move |idx| {
                if let Some(&variant) = DEPTH_TIERS.get(idx as usize) {
                    cb_tier(UiAction::SelectDepthModel(variant));
                }
            },
        );
        for (i, tip) in ["Small · ~51 MB", "Base · ~188 MB", "Large · ~891 MB", "Huge+ · ~1.6 GB"].iter().enumerate()
        {
            depth_tier_seg.setToolTip_forSegment(Some(&NSString::from_str(tip)), i as isize);
        }
        doc.addSubview(&depth_tier_seg);
        seg_actions.push(tier_action);

        y += 30.0;
        let res_lbl =
            make_semantic_label(mtm, "Detail", &font_ui(11.5, weight_regular()), &color_label(), NSTextAlignment::Left);
        res_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 3.0), CGSize::new(56.0, 16.0)));
        doc.addSubview(&res_lbl);

        let cb_res = Rc::clone(&on_action);
        let (depth_res_seg, res_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 60.0, y), CGSize::new(inner_w - 60.0, 24.0)),
            &["854×480 Fast", "1280×720 Sharp"],
            NSControlSize::Small,
            &font_ui(11.0, weight_regular()),
            move |idx| {
                let res = if idx == 1 { DepthResolution::R1280x720 } else { DepthResolution::R854x480 };
                cb_res(UiAction::SelectDepthResolution(res));
            },
        );
        doc.addSubview(&depth_res_seg);
        seg_actions.push(res_action);

        y += 31.0;
        let depth_status_dot = StatusDotView::new(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y + 4.5), CGSize::new(7.0, 7.0)),
            StatusTone::Inactive,
        );
        doc.addSubview(&depth_status_dot);

        let depth_status_label = make_semantic_label(
            mtm,
            "Not installed · Core ML ready on download",
            &font_ui(11.0, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        depth_status_label
            .setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 13.0, y), CGSize::new(inner_w - 13.0, 16.0)));
        doc.addSubview(&depth_status_label);

        y += 23.0;
        let selected_tier_for_dl = Rc::new(Cell::new(DepthModelVariant::Base));
        let dl_tier_ref = Rc::clone(&selected_tier_for_dl);
        let cb_dl = Rc::clone(&on_action);
        let (download_model_btn, dl_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(card_w, 24.0)),
            "Download B",
            NSControlSize::Small,
            move || {
                let tier = dl_tier_ref.get();
                cb_dl(UiAction::DownloadModel(ModelComponent::Depth(tier)));
            },
        );
        doc.addSubview(&download_model_btn);
        actions.push(dl_action);

        let cb_fov = Rc::clone(&on_action);
        let (download_fov_btn, fov_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + card_w + card_gap, y), CGSize::new(card_w, 24.0)),
            "Download FOV",
            NSControlSize::Small,
            move || cb_fov(UiAction::DownloadModel(ModelComponent::Fov)),
        );
        doc.addSubview(&download_fov_btn);
        actions.push(fov_action);

        y += 28.0;
        let cb_rerun = Rc::clone(&on_action);
        let (rerun_depth_btn, rerun_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(card_w, 24.0)),
            "Re-run Depth",
            NSControlSize::Small,
            move || cb_rerun(UiAction::RerunDepth),
        );
        doc.addSubview(&rerun_depth_btn);
        actions.push(rerun_action);

        let cb_emb = Rc::clone(&on_action);
        let (embedded_depth_btn, emb_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + card_w + card_gap, y), CGSize::new(card_w, 24.0)),
            "Embedded Depth",
            NSControlSize::Small,
            move || cb_emb(UiAction::UseEmbeddedDepth),
        );
        embedded_depth_btn.setToolTip(Some(&NSString::from_str(
            "Use container-embedded Apple iPhone Portrait / LiDAR auxiliary depth map when present",
        )));
        embedded_depth_btn.setEnabled(false);
        doc.addSubview(&embedded_depth_btn);
        actions.push(emb_action);

        let standard_doc_h = y + 42.0;

        // --- SECTION 6: OPTICAL LAB (ADVANCED) ---
        // Strictly hidden & collapsed when `advanced_mode == false`.
        let advanced_container = FlippedView::new(
            mtm,
            CGRect::new(CGPoint::new(0.0, standard_doc_h - 14.0), CGSize::new(SIDEBAR_WIDTH, 900.0)),
            None,
        );
        let mut ay = 0.0;
        advanced_container
            .addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 1.0))));
        ay += 13.0;

        let lab_hdr = make_semantic_label(
            mtm,
            "Optical Lab (Advanced)",
            &font_ui(11.5, weight_semibold()),
            &color_accent(),
            NSTextAlignment::Left,
        );
        lab_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 16.0)));
        advanced_container.addSubview(&lab_hdr);
        ay += 22.0;

        // 6.1 Exotic & Custom Lenses
        let exotic_lbl = make_semantic_label(
            mtm,
            "Exotic Lab Presets",
            &font_ui(11.0, weight_medium()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        exotic_lbl.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 15.0)));
        advanced_container.addSubview(&exotic_lbl);
        ay += 19.0;

        let cb_exotic1 = Rc::clone(&on_action);
        let (exotic_seg_row1, exotic_action1) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 24.0)),
            &["Einstein", "Kerr BH", "RN BH"],
            NSControlSize::Small,
            &font_ui(10.5, weight_medium()),
            move |idx| {
                if let Some(&id) = EXOTIC_LAB_IDS.get(idx as usize) {
                    cb_exotic1(UiAction::SelectLens(Some(id.to_string())));
                }
            },
        );
        for (i, tip) in [
            "Einstein Gravitational 50mm f/1.4 · Schwarzschild Black Hole",
            "Kerr Spinning Black Hole 50mm f/1.4 · Frame-Dragging & D-Shadow (a* = +0.95)",
            "Reissner-Nordström Charged BH 50mm f/1.4 · Electrostatic Metric (q = 0.92)",
        ]
        .iter()
        .enumerate()
        {
            exotic_seg_row1.setToolTip_forSegment(Some(&NSString::from_str(tip)), i as isize);
        }
        exotic_seg_row1.setSelectedSegment(-1);
        advanced_container.addSubview(&exotic_seg_row1);
        seg_actions.push(exotic_action1);
        ay += 28.0;

        let cb_exotic2 = Rc::clone(&on_action);
        let (exotic_seg_row2, exotic_action2) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 24.0)),
            &["Singulux", "Ergolux", "Coulomblux"],
            NSControlSize::Small,
            &font_ui(10.5, weight_medium()),
            move |idx| {
                if let Some(&id) = EXOTIC_LAB_IDS.get((idx + 3) as usize) {
                    cb_exotic2(UiAction::SelectLens(Some(id.to_string())));
                }
            },
        );
        for (i, tip) in [
            "Singulux 50mm f/2.8 APO-GR · 0 Glass · 40 Schwarzschild Black Holes",
            "Ergolux 50mm f/2.4 APO-Kerr · 0 Glass · 40 Spinning Kerr Black Holes (a* = +0.98)",
            "Coulomblux 50mm f/2.0 APO-RN · 0 Glass · 28 Charged Reissner-Nordström BHs (q = 0.98)",
        ]
        .iter()
        .enumerate()
        {
            exotic_seg_row2.setToolTip_forSegment(Some(&NSString::from_str(tip)), i as isize);
        }
        exotic_seg_row2.setSelectedSegment(-1);
        advanced_container.addSubview(&exotic_seg_row2);
        seg_actions.push(exotic_action2);
        ay += 28.0;

        let cb_exotic3 = Rc::clone(&on_action);
        let (exotic_seg_row3, exotic_action3) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 24.0)),
            &["Fromagelux", "Hyper 35", "Veselago"],
            NSControlSize::Small,
            &font_ui(10.5, weight_medium()),
            move |idx| {
                if let Some(&id) = EXOTIC_LAB_IDS.get((idx + 6) as usize) {
                    cb_exotic3(UiAction::SelectLens(Some(id.to_string())));
                }
            },
        );
        for (i, tip) in [
            "Fromagelux 85mm f/4.0 ASPH · 4-Element Pure Cheese (3 Cheddar + 1 Mozzarella)",
            "Hypercentric Pericentric 35mm f/2.0 · Inverted Perspective",
            "Veselago Metamaterial 50mm f/1.0 · Negative Index (n = -1.5)",
        ]
        .iter()
        .enumerate()
        {
            exotic_seg_row3.setToolTip_forSegment(Some(&NSString::from_str(tip)), i as isize);
        }
        exotic_seg_row3.setSelectedSegment(-1);
        advanced_container.addSubview(&exotic_seg_row3);
        seg_actions.push(exotic_action3);
        ay += 30.0;

        let custom_lens_ids = Rc::new(RefCell::new(Vec::<String>::new()));
        let custom_ids_ref = Rc::clone(&custom_lens_ids);
        let cb_custom = Rc::clone(&on_action);
        let (custom_lens_popup, custom_popup_action) = make_popup_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 24.0)),
            &["Custom Lenses (0)"],
            NSControlSize::Small,
            move |idx| {
                // Drop borrow BEFORE emitting action!
                let maybe_id = if idx >= 1 { custom_ids_ref.borrow().get((idx - 1) as usize).cloned() } else { None };
                if let Some(id) = maybe_id {
                    cb_custom(UiAction::SelectLens(Some(id)));
                }
            },
        );
        advanced_container.addSubview(&custom_lens_popup);
        popup_actions.push(custom_popup_action);
        ay += 30.0;

        let cb_lab_open = Rc::clone(&on_action);
        let (open_lab_btn, open_lab_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(124.0, 24.0)),
            "Open Lens Lab…",
            NSControlSize::Small,
            move || cb_lab_open(UiAction::OpenLensEditor),
        );
        advanced_container.addSubview(&open_lab_btn);
        actions.push(open_lab_action);

        let cb_imp = Rc::clone(&on_action);
        let (import_lens_btn, imp_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 130.0, ay), CGSize::new(76.0, 24.0)),
            "Import…",
            NSControlSize::Small,
            move || cb_imp(UiAction::ImportLens),
        );
        advanced_container.addSubview(&import_lens_btn);
        actions.push(imp_action);

        let cb_exp = Rc::clone(&on_action);
        let (export_lens_btn, exp_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 212.0, ay), CGSize::new(76.0, 24.0)),
            "Export…",
            NSControlSize::Small,
            move || cb_exp(UiAction::ExportLens),
        );
        advanced_container.addSubview(&export_lens_btn);
        actions.push(exp_action);
        ay += 34.0;

        advanced_container
            .addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 1.0))));
        ay += 11.0;

        // 6.2 Unconstrained Aperture & Entrance Pupil
        let cb_unc = Rc::clone(&on_action);
        let (unconstrained_check, unc_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 18.0)),
            "Unconstrained f-Stop (f/0.10 – f/64)",
            false,
            move |checked| cb_unc(UiAction::SetUnconstrainedAperture(checked)),
        );
        advanced_container.addSubview(&unconstrained_check);
        toggle_actions.push(unc_action);
        ay += 24.0;

        let fmt_log_fstop = |log2_f: f64| -> String { format_f_stop(2.0_f64.powf(log2_f) as f32) };
        let sl_cont_aperture = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Aperture f/",
            APERTURE_LOG_MIN,
            APERTURE_LOG_MAX,
            1.4_f64.log2(),
            fmt_log_fstop,
            &on_action,
            |log2_f, is_live_drag| UiAction::SetContinuousAperture {
                f_stop: 2.0_f64.powf(log2_f) as f32,
                is_live_drag,
            },
        );
        ay += 38.0;

        let cb_ep_en = Rc::clone(&on_action);
        let (pupil_override_check, ep_en_action) = make_checkbox(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 18.0)),
            "Custom Pupil Ø Override",
            false,
            move |checked| cb_ep_en(UiAction::SetEntrancePupilOverrideEnabled(checked)),
        );
        advanced_container.addSubview(&pupil_override_check);
        toggle_actions.push(ep_en_action);
        ay += 24.0;

        let fmt_log_pupil = |log10_mm: f64| -> String {
            let mm = 10.0_f64.powf(log10_mm);
            if mm >= 100.0 { format!("{mm:.0} mm") } else { format!("{mm:.1} mm") }
        };
        let sl_pupil_diam = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Entrance Pupil Ø",
            PUPIL_LOG_MIN,
            PUPIL_LOG_MAX,
            35.0_f64.log10(),
            fmt_log_pupil,
            &on_action,
            |log10_mm, is_live_drag| UiAction::SetEntrancePupilDiameter {
                diameter_mm: 10.0_f64.powf(log10_mm).clamp(1.0, 500.0),
                is_live_drag,
            },
        );
        ay += 38.0;

        let fmt_blades = |v: f64| format!("{} blades", v.round().clamp(3.0, 16.0) as u32);
        let sl_iris_blades = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Iris Blades",
            3.0,
            16.0,
            6.0,
            fmt_blades,
            &on_action,
            |v, is_live_drag| UiAction::SetIrisBlades { blades: v.round().clamp(3.0, 16.0) as u32, is_live_drag },
        );
        ay += 38.0;

        let sl_iris_roundness = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Iris Roundness",
            0.0,
            1.0,
            0.25,
            fmt_pct,
            &on_action,
            |v, is_live_drag| UiAction::SetIrisRoundness { roundness: v.clamp(0.0, 1.0), is_live_drag },
        );
        ay += 40.0;

        advanced_container
            .addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 1.0))));
        ay += 11.0;

        // 6.3 Multi-Focus Planes
        let mf_hdr = make_semantic_label(
            mtm,
            "Multi-Focus Planes",
            &font_ui(11.0, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        mf_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 15.0)));
        advanced_container.addSubview(&mf_hdr);
        ay += 18.0;

        let multi_focus_label = make_semantic_label(
            mtm,
            "1 Focus Point · Shift+Click photo to add",
            &font_digits(10.5, weight_regular()),
            &color_tertiary_label(),
            NSTextAlignment::Left,
        );
        multi_focus_label.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 15.0)));
        advanced_container.addSubview(&multi_focus_label);
        ay += 21.0;

        let cb_add_f = Rc::clone(&on_action);
        let (add_focus_btn, add_f_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(98.0, 24.0)),
            "+ Add Focus",
            NSControlSize::Small,
            move || cb_add_f(UiAction::AddFocusPointAuto),
        );
        advanced_container.addSubview(&add_focus_btn);
        actions.push(add_f_action);

        let cb_rem_f = Rc::clone(&on_action);
        let (remove_focus_btn, rem_f_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 104.0, ay), CGSize::new(92.0, 24.0)),
            "Remove Last",
            NSControlSize::Small,
            move || cb_rem_f(UiAction::RemoveLastFocusPoint),
        );
        advanced_container.addSubview(&remove_focus_btn);
        actions.push(rem_f_action);

        let cb_clr_f = Rc::clone(&on_action);
        let (clear_focus_btn, clr_f_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + 202.0, ay), CGSize::new(86.0, 24.0)),
            "Clear Extras",
            NSControlSize::Small,
            move || cb_clr_f(UiAction::ClearExtraFocusPoints),
        );
        advanced_container.addSubview(&clear_focus_btn);
        actions.push(clr_f_action);
        ay += 34.0;

        advanced_container
            .addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 1.0))));
        ay += 11.0;

        // 6.4 Perspective & Hypercentric Optics
        let persp_hdr = make_semantic_label(
            mtm,
            "Perspective & Hypercentric Optics",
            &font_ui(11.0, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        persp_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 15.0)));
        advanced_container.addSubview(&persp_hdr);
        ay += 20.0;

        let cb_persp = Rc::clone(&on_action);
        let (perspective_seg, persp_action) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 24.0)),
            &["Entocentric", "Telecentric", "Hypercentric"],
            NSControlSize::Small,
            &font_ui(10.5, weight_regular()),
            move |idx| {
                if let Some(&mode) = PERSPECTIVE_MODES.get(idx as usize) {
                    cb_persp(UiAction::SetPerspectiveMode(mode));
                }
            },
        );
        advanced_container.addSubview(&perspective_seg);
        seg_actions.push(persp_action);
        ay += 30.0;

        let fmt_signed_pct = |v: f64| format!("{:+}%", (v * 100.0).round() as i32);
        let sl_perspective_warp = make_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Perspective Warp",
            -1.0,
            1.0,
            0.0,
            fmt_signed_pct,
            &on_action,
            |v| UiAction::SetPerspectiveWarp(v as f32),
        );
        ay += 40.0;

        advanced_container
            .addSubview(&make_separator(mtm, CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay), CGSize::new(inner_w, 1.0))));
        ay += 11.0;

        // 6.5 Aberration Lab Sliders
        let ab_hdr = make_semantic_label(
            mtm,
            "Aberration Lab",
            &font_ui(11.0, weight_semibold()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        ab_hdr.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, ay + 3.0), CGSize::new(inner_w - 64.0, 15.0)));
        advanced_container.addSubview(&ab_hdr);

        let cb_ab_reset = Rc::clone(&on_action);
        let (ab_reset_btn, ab_reset_action) = make_push_button(
            mtm,
            CGRect::new(CGPoint::new(SIDEBAR_PAD_X + inner_w - 58.0, ay), CGSize::new(58.0, 22.0)),
            "Reset",
            NSControlSize::Small,
            move || cb_ab_reset(UiAction::ResetAberrations),
        );
        advanced_container.addSubview(&ab_reset_btn);
        actions.push(ab_reset_action);
        ay += 27.0;

        let fmt_signed_2 = |v: f64| format!("{v:+.2}");
        let fmt_mult = |v: f64| format!("{v:.2}×");

        let sl_ab_spherical = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Spherical",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationSpherical { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_coma = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Coma",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationComa { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_astigmatism = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Astigmatism",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationAstigmatism { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_loca = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "LoCA (Axial Color)",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationLoca { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_lateral_ca = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Lateral CA",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationLateralCa { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_field_curvature = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Field Curvature",
            -2.0,
            2.0,
            0.0,
            fmt_signed_2,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationFieldCurvature { value: v as f32, is_live_drag },
        );
        ay += 36.0;
        let sl_ab_cats_eye = make_live_slider_at(
            &advanced_container,
            mtm,
            ay,
            inner_w,
            "Cat's-Eye Swirl",
            0.0,
            2.0,
            1.0,
            fmt_mult,
            &on_action,
            |v, is_live_drag| UiAction::SetAberrationCatsEye { value: v as f32, is_live_drag },
        );
        ay += 46.0;

        let advanced_height = ay;
        advanced_container.setFrame(CGRect::new(
            CGPoint::new(0.0, standard_doc_h - 14.0),
            CGSize::new(SIDEBAR_WIDTH, advanced_height),
        ));
        advanced_container.setHidden(!initial_advanced);
        doc.addSubview(&advanced_container);

        let initial_doc_h = if initial_advanced { standard_doc_h - 14.0 + advanced_height } else { standard_doc_h };
        doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, initial_doc_h)));
        scroll_view.setDocumentView(Some(&doc));
        scroll_view.contentView().scrollToPoint(CGPoint::ZERO);
        container.addSubview(&scroll_view);

        Self {
            container,
            scroll_view,
            doc,
            standard_doc_h,
            advanced_height,
            last_advanced_mode: Cell::new(initial_advanced),
            exif_label,
            lens_cards,
            browse_lenses_btn,
            aperture_value_label,
            aperture_seg,
            aperture_stops,
            last_aperture_lens_key: RefCell::new(None),
            distance_seg,
            focus_label,
            view_3d_btn,
            bench_box,
            bench_spec_label,
            bench_image_layer,
            bench_bypass_label,
            bench_cache_key: RefCell::new(None),
            save_diagram_btn,
            save_psf_btn,
            sl_vignette,
            sl_distortion,
            sl_glare,
            sl_rolloff,
            sl_grain,
            sl_micro_contrast,
            sl_exposure,
            tonemap_seg,
            realistic_materials_check,
            show_lens_banner_check,
            film_popup,
            film_popup_ids,
            last_custom_films: RefCell::new(Vec::new()),
            film_card_box,
            film_card_image_layer,
            film_card_off_label,
            film_spec_label,
            film_card_cache_key: RefCell::new(None),
            save_film_diagram_btn,
            film_format_seg,
            film_output_seg,
            sl_film_push,
            sl_film_halation,
            sl_film_grain,
            film_strip_remjet_check,
            raw_mode_badge_label,
            exif_telemetry_label,
            raw_linear_check,
            subtract_native_blur_check,
            compensate_lens_check,
            preserve_exif_check,
            depth_backend_label,
            depth_tier_seg,
            depth_res_seg,
            depth_status_dot,
            depth_status_label,
            download_model_btn,
            download_fov_btn,
            rerun_depth_btn,
            embedded_depth_btn,
            selected_tier_for_dl,
            advanced_container,
            exotic_seg_row1,
            exotic_seg_row2,
            exotic_seg_row3,
            custom_lens_popup,
            custom_lens_ids,
            last_custom_lenses: RefCell::new(Vec::new()),
            export_lens_btn,
            unconstrained_check,
            sl_cont_aperture,
            pupil_override_check,
            sl_pupil_diam,
            sl_iris_blades,
            sl_iris_roundness,
            multi_focus_label,
            remove_focus_btn,
            clear_focus_btn,
            perspective_seg,
            sl_perspective_warp,
            sl_ab_spherical,
            sl_ab_coma,
            sl_ab_astigmatism,
            sl_ab_loca,
            sl_ab_lateral_ca,
            sl_ab_field_curvature,
            sl_ab_cats_eye,
            _actions: actions,
            _seg_actions: seg_actions,
            _toggle_actions: toggle_actions,
            _popup_actions: popup_actions,
        }
    }

    /// Updates outer sidebar vibrancy container (full height) and inner scroll view (safe height).
    pub fn layout_for_bounds(&self, x: f64, full_h: f64, safe_h: f64) {
        self.container.setFrame(CGRect::new(CGPoint::new(x, 0.0), CGSize::new(SIDEBAR_WIDTH, full_h)));
        self.scroll_view.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, safe_h)));
    }

    /// Synchronizes all native inspector controls with an owned [`InspectorSyncState`] snapshot.
    pub fn sync(&self, snap: &InspectorSyncState) {
        self.exif_label.setStringValue(&NSString::from_str(&snap.exif_badge));

        // 1. Lens cards + Visual Lens Library button.
        let mut matched_quick_card = false;
        for (id, card) in &self.lens_cards {
            let is_sel = *id == snap.selected_lens_id;
            if is_sel {
                matched_quick_card = true;
            }
            card.set_selected(is_sel);
        }
        let browse_title = if !matched_quick_card && let Some(lens) = snap.active_lens.as_ref() {
            format!("Lens Library · {} (⌘K)", lens.short_name)
        } else {
            "Browse Visual Lens Library… (⌘K)".to_string()
        };
        self.browse_lenses_btn.setTitle(&NSString::from_str(&browse_title));

        // 2. Aperture & Focus.
        let active_lens = snap.active_lens.as_ref();
        if active_lens.is_some() {
            self.aperture_value_label.setStringValue(&NSString::from_str(&format_f_stop(snap.f_stop)));
            self.aperture_value_label.setTextColor(Some(&color_accent()));
        } else {
            self.aperture_value_label.setStringValue(&NSString::from_str("Native"));
            self.aperture_value_label.setTextColor(Some(&color_tertiary_label()));
        }
        self.sync_aperture_control(active_lens, snap.f_stop);

        let dist_idx = if snap.distance_mapping == DistanceMapping::RealDist { 1 } else { 0 };
        if self.distance_seg.selectedSegment() != dist_idx {
            self.distance_seg.setSelectedSegment(dist_idx);
        }
        let focus_str = if snap.focus_point_count > 1 {
            format!("Focus #1: {:.2} m (+{})", snap.focus_distance_m, snap.focus_point_count - 1)
        } else {
            format!("Focus: {:.2} m", snap.focus_distance_m)
        };
        self.focus_label.setStringValue(&NSString::from_str(&focus_str));

        // 3. Optical bench card (cached by lens geometry_hash + quantized f_stop).
        self.sync_optical_bench(active_lens, snap.f_stop);

        // 4. Character sliders & tone curve.
        let ch = &snap.character;
        self.sl_vignette.set_value(f64::from(ch.vignetting_strength));
        self.sl_distortion.set_value(f64::from(ch.distortion_strength));
        self.sl_glare.set_value(f64::from(ch.veiling_glare_strength));
        self.sl_rolloff.set_value(f64::from(ch.highlight_rolloff));
        self.sl_grain.set_value(f64::from(ch.grain_strength));
        self.sl_micro_contrast.set_value(f64::from(ch.micro_contrast_strength));
        self.sl_exposure.set_value(f64::from(ch.exposure_ev));
        if let Some(tm_idx) = TONEMAP_CURVES.iter().position(|&c| c == ch.tonemap_curve) {
            let idx = tm_idx as isize;
            if self.tonemap_seg.selectedSegment() != idx {
                self.tonemap_seg.setSelectedSegment(idx);
            }
        }
        let mat_state = if snap.realistic_materials { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.realistic_materials_check.state() != mat_state {
            self.realistic_materials_check.setState(mat_state);
        }
        let banner_state = if snap.show_lens_banner { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.show_lens_banner_check.state() != banner_state {
            self.show_lens_banner_check.setState(banner_state);
        }

        // 5. Film Emulation section.
        self.sync_film_section(snap);

        // 6. RAW & EXIF Intelligence section.
        self.sync_raw_exif_section(snap);

        // 7. Depth Pro 2 & Embedded LiDAR/Portrait Depth section.
        self.selected_tier_for_dl.set(snap.selected_tier);
        self.depth_backend_label.setStringValue(&NSString::from_str(&snap.depth_backend_name));
        let tier_idx = DEPTH_TIERS.iter().position(|&t| t == snap.selected_tier).unwrap_or(1);
        if self.depth_tier_seg.selectedSegment() != tier_idx as isize {
            self.depth_tier_seg.setSelectedSegment(tier_idx as isize);
        }
        let res_idx = if snap.selected_res == DepthResolution::R1280x720 { 1 } else { 0 };
        if self.depth_res_seg.selectedSegment() != res_idx {
            self.depth_res_seg.setSelectedSegment(res_idx);
        }

        let tier_installed = snap.tier_installed[tier_idx];
        let (status_line, tone) = if let Some((comp, frac)) = snap.downloading {
            (format!("Downloading {}… {}%", comp.display_name(), (frac * 100.0).round() as u32), StatusTone::Busy)
        } else if snap.busy_depth {
            (format!("Estimating depth ({})…", snap.selected_res.display_label()), StatusTone::Busy)
        } else if tier_installed {
            let fov_note = if snap.fov_installed { " + FOV" } else { "" };
            (
                format!(
                    "{} ({}) · Installed{fov_note}",
                    tier_name(snap.selected_tier),
                    tier_size_str(snap.selected_tier)
                ),
                StatusTone::Ready,
            )
        } else {
            (
                format!("{} ({}) · Not installed", tier_name(snap.selected_tier), tier_size_str(snap.selected_tier)),
                StatusTone::Inactive,
            )
        };
        self.depth_status_dot.set_tone(tone);
        self.depth_status_label.setStringValue(&NSString::from_str(&status_line));

        let dl_label = if tier_installed {
            format!("Verify {}", tier_label(snap.selected_tier))
        } else {
            format!("Download {}", tier_label(snap.selected_tier))
        };
        self.download_model_btn.setTitle(&NSString::from_str(&dl_label));
        self.download_fov_btn.setTitle(&NSString::from_str(if snap.fov_installed {
            "FOV Ready"
        } else {
            "Download FOV"
        }));
        self.download_model_btn.setEnabled(snap.downloading.is_none());
        self.download_fov_btn.setEnabled(snap.downloading.is_none());
        self.rerun_depth_btn.setEnabled(!snap.busy_depth && snap.downloading.is_none());
        self.embedded_depth_btn.setEnabled(snap.has_embedded_depth && !snap.busy_depth && snap.downloading.is_none());
        self.embedded_depth_btn.setTitle(&NSString::from_str(if snap.has_embedded_depth {
            "Embedded Depth"
        } else {
            "No LiDAR Depth"
        }));

        // 8. Strict Gating & Sync of Optical Lab (Advanced) section.
        if self.last_advanced_mode.replace(snap.advanced_mode) != snap.advanced_mode {
            self.advanced_container.setHidden(!snap.advanced_mode);
            let doc_h = if snap.advanced_mode {
                self.standard_doc_h - 14.0 + self.advanced_height
            } else {
                self.standard_doc_h
            };
            self.doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(SIDEBAR_WIDTH, doc_h)));
        }

        if snap.advanced_mode {
            self.sync_advanced_section(snap);
        }
    }

    fn sync_film_section(&self, snap: &InspectorSyncState) {
        // Dynamically rebuild popup when user saves/imports new custom `.erisfilm` stocks.
        if *self.last_custom_films.borrow() != snap.custom_films {
            let (ids, titles) = build_film_popup_items(&snap.custom_films);
            let ns_titles: Vec<Retained<NSString>> = titles.iter().map(|t| NSString::from_str(t)).collect();
            self.film_popup.removeAllItems();
            self.film_popup.addItemsWithTitles(&NSArray::from_retained_slice(&ns_titles));
            *self.film_popup_ids.borrow_mut() = ids;
            *self.last_custom_films.borrow_mut() = snap.custom_films.clone();
        }

        let active_idx = snap
            .selected_film_id
            .as_deref()
            .and_then(|id| self.film_popup_ids.borrow().iter().position(|fid| fid == id))
            .map(|i| (i + 1) as isize)
            .unwrap_or(0);
        if self.film_popup.indexOfSelectedItem() != active_idx {
            self.film_popup.selectItemAtIndex(active_idx);
        }

        let active_stock = snap.active_film.as_ref();
        let has_film = active_stock.is_some();
        let fs = &snap.film_settings;

        let fmt_idx = FILM_FORMATS.iter().position(|&f| f == fs.format).unwrap_or(2) as isize;
        if self.film_format_seg.selectedSegment() != fmt_idx {
            self.film_format_seg.setSelectedSegment(fmt_idx);
        }
        self.film_format_seg.setEnabled(has_film);

        let out_idx = FILM_OUTPUT_MODES.iter().position(|&m| m == fs.output_mode).unwrap_or(0) as isize;
        if self.film_output_seg.selectedSegment() != out_idx {
            self.film_output_seg.setSelectedSegment(out_idx);
        }
        self.film_output_seg.setEnabled(has_film);

        self.sl_film_push.set_enabled(has_film);
        self.sl_film_push.set_value(f64::from(fs.push_pull_stops));
        self.sl_film_halation.set_enabled(has_film);
        self.sl_film_halation.set_value(f64::from(fs.halation_strength));
        self.sl_film_grain.set_enabled(has_film);
        self.sl_film_grain.set_value(f64::from(fs.grain_strength));

        let remjet_state = if fs.strip_remjet { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.film_strip_remjet_check.state() != remjet_state {
            self.film_strip_remjet_check.setState(remjet_state);
        }
        self.film_strip_remjet_check.setEnabled(has_film);
        self.save_film_diagram_btn.setEnabled(has_film);

        // Cached 2× Retina live H&D characteristic curve & emulsion cross-section card.
        let card_key = active_stock.map(|s| compute_package_hash(s, fs));
        if self.film_card_cache_key.borrow().as_ref() != Some(&card_key) {
            *self.film_card_cache_key.borrow_mut() = Some(card_key);
            match active_stock {
                Some(stock) => {
                    let morph = match stock.grain_spec.morphology {
                        GrainMorphology::TabularTGrain => "T-Grain",
                        GrainMorphology::CubicClassic => "Cubic",
                        GrainMorphology::MicroFine => "Micro",
                        GrainMorphology::CoarseClumped => "Coarse",
                    };
                    let eff_stack = stock.emulsion.with_strip_remjet(fs.strip_remjet);
                    let backing = match eff_stack.anti_halation_backing {
                        AntiHalationBacking::StrippedAir => "TIR",
                        AntiHalationBacking::Mirror { .. } => "Mirror",
                        AntiHalationBacking::Remjet { .. } => "Remjet",
                        AntiHalationBacking::DyedBase { .. } => "AHU",
                    };
                    let spec = format!(
                        "{} · {} · ISO {} · {morph} · {backing}",
                        stock.process.short_label(),
                        stock.crystal_material.short_label(),
                        stock.iso
                    );
                    let tip = format!("{} — {}", stock.full_name, stock.description);
                    let tip_ns = NSString::from_str(&tip);
                    self.film_spec_label.setStringValue(&NSString::from_str(&spec));
                    self.film_spec_label.setToolTip(Some(&tip_ns));
                    self.film_card_box.setToolTip(Some(&tip_ns));
                    self.film_card_off_label.setHidden(true);

                    let rgba = render_film_hd_card_rgba(stock, fs, 576, 196);
                    if let Some(cg) = rgba_to_cgimage(&rgba, 576, 196) {
                        disable_ca_actions(|| {
                            self.film_card_image_layer.setHidden(false);
                            unsafe { self.film_card_image_layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
                        });
                    }
                }
                None => {
                    self.film_spec_label.setStringValue(&NSString::from_str("Photochemical emulsion off"));
                    self.film_spec_label.setToolTip(None);
                    self.film_card_box.setToolTip(None);
                    self.film_card_off_label.setHidden(false);
                    disable_ca_actions(|| {
                        self.film_card_image_layer.setHidden(true);
                    });
                }
            }
        }
    }

    fn sync_raw_exif_section(&self, snap: &InspectorSyncState) {
        let mode_badge = if snap.is_raw {
            match snap.raw_decode_mode {
                RawDecodeMode::LinearPassThrough => "RAW Linear",
                RawDecodeMode::AppleCalibrated => "RAW Apple",
            }
        } else {
            "SDR"
        };
        self.raw_mode_badge_label.setStringValue(&NSString::from_str(mode_badge));
        let badge_col = if snap.is_raw { color_accent() } else { color_tertiary_label() };
        self.raw_mode_badge_label.setTextColor(Some(&badge_col));

        let telemetry_ns = NSString::from_str(&snap.exif_telemetry);
        self.exif_telemetry_label.setStringValue(&telemetry_ns);
        self.exif_telemetry_label.setToolTip(Some(&telemetry_ns));

        let raw_lin_state = if snap.raw_decode_mode == RawDecodeMode::LinearPassThrough {
            NSControlStateValueOn
        } else {
            NSControlStateValueOff
        };
        if self.raw_linear_check.state() != raw_lin_state {
            self.raw_linear_check.setState(raw_lin_state);
        }
        self.raw_linear_check.setEnabled(snap.is_raw);

        let sub_state = if snap.subtract_native_blur { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.subtract_native_blur_check.state() != sub_state {
            self.subtract_native_blur_check.setState(sub_state);
        }

        let comp_state = if snap.compensate_taking_lens { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.compensate_lens_check.state() != comp_state {
            self.compensate_lens_check.setState(comp_state);
        }
        self.compensate_lens_check.setEnabled(snap.has_native_lens_opcodes);

        let exif_state = if snap.preserve_exif_on_export { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.preserve_exif_check.state() != exif_state {
            self.preserve_exif_check.setState(exif_state);
        }
    }

    fn sync_advanced_section(&self, snap: &InspectorSyncState) {
        let active_lens = snap.active_lens.as_ref();
        let has_lens = active_lens.is_some();

        // Exotic Lab presets 3×3 segmented selection
        let exotic_pos =
            snap.selected_lens_id.as_deref().and_then(|id| EXOTIC_LAB_IDS.iter().position(|&eid| eid == id));
        let row1_idx = exotic_pos.filter(|&i| i < 3).map(|i| i as isize).unwrap_or(-1);
        let row2_idx = exotic_pos.filter(|&i| (3..6).contains(&i)).map(|i| (i - 3) as isize).unwrap_or(-1);
        let row3_idx = exotic_pos.filter(|&i| i >= 6).map(|i| (i - 6) as isize).unwrap_or(-1);
        if self.exotic_seg_row1.selectedSegment() != row1_idx {
            self.exotic_seg_row1.setSelectedSegment(row1_idx);
        }
        if self.exotic_seg_row2.selectedSegment() != row2_idx {
            self.exotic_seg_row2.setSelectedSegment(row2_idx);
        }
        if self.exotic_seg_row3.selectedSegment() != row3_idx {
            self.exotic_seg_row3.setSelectedSegment(row3_idx);
        }

        // Dynamic Custom Lenses popup
        let needs_custom_rebuild = *self.last_custom_lenses.borrow() != snap.custom_lenses;
        if needs_custom_rebuild {
            self.custom_lens_popup.removeAllItems();
            let header = if snap.custom_lenses.is_empty() {
                "Custom Lenses (None Saved)".to_string()
            } else {
                format!("Custom Lenses ({})", snap.custom_lenses.len())
            };
            let mut titles = Vec::with_capacity(1 + snap.custom_lenses.len());
            titles.push(NSString::from_str(&header));
            for (_, name) in &snap.custom_lenses {
                titles.push(NSString::from_str(name));
            }
            self.custom_lens_popup.addItemsWithTitles(&NSArray::from_retained_slice(&titles));
            *self.custom_lens_ids.borrow_mut() = snap.custom_lenses.iter().map(|(id, _)| id.clone()).collect();
            *self.last_custom_lenses.borrow_mut() = snap.custom_lenses.clone();
        }
        let sel_custom_idx = snap
            .selected_lens_id
            .as_deref()
            .and_then(|id| self.custom_lens_ids.borrow().iter().position(|cid| cid == id))
            .map(|i| (i + 1) as isize)
            .unwrap_or(0);
        if self.custom_lens_popup.indexOfSelectedItem() != sel_custom_idx {
            self.custom_lens_popup.selectItemAtIndex(sel_custom_idx);
        }
        self.export_lens_btn.setEnabled(has_lens);

        // Unconstrained f-stop & continuous aperture slider
        let unc_state = if snap.unconstrained_aperture { NSControlStateValueOn } else { NSControlStateValueOff };
        if self.unconstrained_check.state() != unc_state {
            self.unconstrained_check.setState(unc_state);
        }
        let log2_f = f64::from(snap.f_stop.clamp(0.10, 32.0)).log2().clamp(APERTURE_LOG_MIN, APERTURE_LOG_MAX);
        self.sl_cont_aperture.set_enabled(has_lens);
        self.sl_cont_aperture.set_value_with_text(log2_f, &format_f_stop(snap.f_stop));

        // Entrance pupil override & iris blades/roundness
        let ep_override = active_lens.and_then(|l| l.entrance_pupil_override_mm);
        let ep_state = if ep_override.is_some() { NSControlStateValueOn } else { NSControlStateValueOff };
        self.pupil_override_check.setEnabled(has_lens);
        if self.pupil_override_check.state() != ep_state {
            self.pupil_override_check.setState(ep_state);
        }
        let ep_diam_mm = ep_override.unwrap_or_else(|| {
            active_lens
                .map(|l| {
                    let p = l.analyze_paraxial();
                    (l.effective_ep_radius_mm(&p, f64::from(snap.f_stop)) * 2.0).clamp(1.0, 500.0)
                })
                .unwrap_or(35.0)
        });
        let ep_log = ep_diam_mm.clamp(1.0, 500.0).log10().clamp(PUPIL_LOG_MIN, PUPIL_LOG_MAX);
        self.sl_pupil_diam.set_enabled(has_lens && ep_override.is_some());
        self.sl_pupil_diam.set_value(ep_log);

        self.sl_iris_blades.set_enabled(has_lens);
        self.sl_iris_roundness.set_enabled(has_lens);
        if let Some(lens) = active_lens {
            self.sl_iris_blades.set_value(f64::from(lens.iris.blades.clamp(3, 16)));
            self.sl_iris_roundness.set_value(lens.iris.roundness.clamp(0.0, 1.0));
        }

        // Multi-Focus Planes readout & button enable states
        let mf_text = if snap.focus_point_count <= 1 {
            "1 Focus Point · Shift+Click photo to add".to_string()
        } else {
            format!("{} Focus Points · Shift+Click to add · Right-click to remove", snap.focus_point_count)
        };
        self.multi_focus_label.setStringValue(&NSString::from_str(&mf_text));
        self.remove_focus_btn.setEnabled(snap.focus_point_count > 1);
        self.clear_focus_btn.setEnabled(snap.focus_point_count > 1);

        // Perspective & Hypercentric controls
        let p_idx = PERSPECTIVE_MODES.iter().position(|&m| m == snap.perspective_mode).unwrap_or(0) as isize;
        if self.perspective_seg.selectedSegment() != p_idx {
            self.perspective_seg.setSelectedSegment(p_idx);
        }
        self.sl_perspective_warp.set_value(f64::from(snap.perspective_warp.clamp(-1.0, 1.0)));

        // Aberration Lab sliders
        let ab = active_lens.map(|l| l.aberrations).unwrap_or_default();
        for (sl, val) in [
            (&self.sl_ab_spherical, f64::from(ab.spherical)),
            (&self.sl_ab_coma, f64::from(ab.coma)),
            (&self.sl_ab_astigmatism, f64::from(ab.astigmatism)),
            (&self.sl_ab_loca, f64::from(ab.loca)),
            (&self.sl_ab_lateral_ca, f64::from(ab.lateral_ca)),
            (&self.sl_ab_field_curvature, f64::from(ab.field_curvature)),
            (&self.sl_ab_cats_eye, f64::from(ab.cats_eye_boost)),
        ] {
            sl.set_enabled(has_lens);
            sl.set_value(val);
        }
    }

    fn sync_aperture_control(&self, lens: Option<&LensPrescription>, active_f_stop: f32) {
        let key = lens.map(|l| l.id.clone());
        let needs_rebuild = self.last_aperture_lens_key.borrow().as_ref() != Some(&key);

        if needs_rebuild {
            let stops: Vec<f32> = match lens {
                Some(l) => l.aperture_stops.iter().copied().take(6).collect(),
                None => vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0],
            };
            self.aperture_seg.setSegmentCount(stops.len() as isize);
            for (i, stop) in stops.iter().enumerate() {
                let lbl = if *stop < 1.0 { format!("{stop:.2}") } else { format!("{stop:.1}") };
                self.aperture_seg.setWidth_forSegment(0.0, i as isize);
                self.aperture_seg.setLabel_forSegment(&NSString::from_str(&lbl), i as isize);
                self.aperture_seg.setToolTip_forSegment(Some(&NSString::from_str(&format_f_stop(*stop))), i as isize);
            }
            *self.aperture_stops.borrow_mut() = stops;
            *self.last_aperture_lens_key.borrow_mut() = Some(key);
        }

        self.aperture_seg.setEnabled(lens.is_some());
        if lens.is_some() {
            let stops = self.aperture_stops.borrow();
            let best_idx = stops
                .iter()
                .enumerate()
                .filter(|(_, s)| (**s - active_f_stop).abs() < 0.08)
                .min_by(|(_, a), (_, b)| (**a - active_f_stop).abs().total_cmp(&(**b - active_f_stop).abs()))
                .map(|(i, _)| i as isize)
                .unwrap_or(-1);
            drop(stops);
            if self.aperture_seg.selectedSegment() != best_idx {
                self.aperture_seg.setSelectedSegment(best_idx);
            }
        } else {
            self.aperture_seg.setSelectedSegment(-1);
        }
    }

    fn sync_optical_bench(&self, lens: Option<&LensPrescription>, f_stop: f32) {
        let key = (lens.map(LensPrescription::geometry_hash), (f_stop * 100.0).round() as i32);
        if self.bench_cache_key.borrow().as_ref() == Some(&key) {
            return;
        }
        *self.bench_cache_key.borrow_mut() = Some(key);

        match lens {
            Some(l) => {
                let (spec, detail_tip) = format_bench_spec_caption(l);
                let tip_ns = NSString::from_str(&detail_tip);
                self.bench_spec_label.setStringValue(&NSString::from_str(&spec));
                self.bench_spec_label.setToolTip(Some(&tip_ns));
                self.bench_box.setToolTip(Some(&tip_ns));
                self.bench_bypass_label.setHidden(true);
                self.view_3d_btn.setEnabled(true);
                self.save_diagram_btn.setEnabled(true);
                self.save_psf_btn.setEnabled(true);

                let rgba = render_mini_optics_card_rgba(l, f64::from(f_stop), 576, 224);
                if let Some(cg) = rgba_to_cgimage(&rgba, 576, 224) {
                    disable_ca_actions(|| {
                        self.bench_image_layer.setHidden(false);
                        unsafe { self.bench_image_layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
                    });
                }
            }
            None => {
                self.bench_spec_label.setStringValue(&NSString::from_str("Native Capture (Bypass)"));
                self.bench_spec_label.setToolTip(None);
                self.bench_box.setToolTip(None);
                self.bench_bypass_label.setHidden(false);
                self.view_3d_btn.setEnabled(false);
                self.save_diagram_btn.setEnabled(false);
                self.save_psf_btn.setEnabled(false);
                disable_ca_actions(|| {
                    self.bench_image_layer.setHidden(true);
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_slider_at(
    parent: &NSView,
    mtm: MainThreadMarker,
    y: f64,
    width: f64,
    label: &str,
    min: f64,
    max: f64,
    initial: f64,
    format: fn(f64) -> String,
    on_action: &Rc<dyn Fn(UiAction)>,
    map_action: fn(f64) -> UiAction,
) -> LabeledSlider {
    let cb = Rc::clone(on_action);
    let sl = LabeledSlider::new(mtm, width, label, min, max, initial, format, move |v| cb(map_action(v)));
    sl.container.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(width, 34.0)));
    parent.addSubview(&sl.container);
    sl
}

#[allow(clippy::too_many_arguments)]
fn make_live_slider_at(
    parent: &NSView,
    mtm: MainThreadMarker,
    y: f64,
    width: f64,
    label: &str,
    min: f64,
    max: f64,
    initial: f64,
    format: fn(f64) -> String,
    on_action: &Rc<dyn Fn(UiAction)>,
    map_action: fn(f64, bool) -> UiAction,
) -> LabeledSlider {
    let cb = Rc::clone(on_action);
    let sl =
        LabeledSlider::new_live(mtm, width, label, min, max, initial, format, move |v, drag| cb(map_action(v, drag)));
    sl.container.setFrame(CGRect::new(CGPoint::new(SIDEBAR_PAD_X, y), CGSize::new(width, 34.0)));
    parent.addSubview(&sl.container);
    sl
}

/// Formats `(compact_caption, detailed_tooltip)` for the mini optics bench card caption,
/// pairing optical formula counts with live physical or relativistic mass estimation.
pub fn format_bench_spec_caption(lens: &LensPrescription) -> (String, String) {
    let grav_count =
        lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole())).count();
    let field_count = lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(_))).count();

    let base_formula_short = if lens.elements == 0 && grav_count > 0 {
        let word = if grav_count == 1 { "BH" } else { "BHs" };
        format!("0E · {grav_count} {word}")
    } else if lens.elements == 0 && field_count > 0 {
        let word = if field_count == 1 { "Field" } else { "Fields" };
        format!("0E · {field_count} {word}")
    } else if field_count > 0 {
        let word = if field_count == 1 { "Field" } else { "Fields" };
        format!("{}E/{}G · {} {word}", lens.elements, lens.groups, field_count)
    } else {
        format!("{}E/{}G · {} blades", lens.elements, lens.groups, lens.iris.blades)
    };

    let mass = estimate_lens_mass(lens);
    let compact = format!("{base_formula_short} · {}", mass.format_compact());
    let detailed = format!("Estimated Weight: {}", mass.format_detailed());
    (compact, detailed)
}

fn build_film_popup_items(custom_films: &[(String, String)]) -> (Vec<String>, Vec<String>) {
    let classics = builtin_films();
    let exotics = exotic_films();
    let mut ids = Vec::with_capacity(classics.len() + exotics.len() + custom_films.len());
    let mut titles = Vec::with_capacity(1 + classics.len() + exotics.len() + custom_films.len());
    titles.push("Digital Sensor · Off".to_string());
    for s in classics {
        titles.push(format!("{} · {} (ISO {})", s.process.short_label(), s.short_name, s.iso));
        ids.push(s.id);
    }
    for s in exotics {
        titles.push(format!("Lab · {} (ISO {})", s.short_name, s.iso));
        ids.push(s.id);
    }
    for (id, name) in custom_films {
        titles.push(format!("Custom · {name}"));
        ids.push(id.clone());
    }
    (ids, titles)
}

/// Compact display label (`S`, `B`, `L`, `H+`) for Depth Pro 2 model tiers.
pub const fn tier_label(variant: DepthModelVariant) -> &'static str {
    match variant {
        DepthModelVariant::Small => "S",
        DepthModelVariant::Base => "B",
        DepthModelVariant::Large => "L",
        DepthModelVariant::Huge => "H+",
    }
}

const fn tier_name(variant: DepthModelVariant) -> &'static str {
    match variant {
        DepthModelVariant::Small => "Small",
        DepthModelVariant::Base => "Base",
        DepthModelVariant::Large => "Large",
        DepthModelVariant::Huge => "Huge+",
    }
}

const fn tier_size_str(variant: DepthModelVariant) -> &'static str {
    match variant {
        DepthModelVariant::Small => "51 MB",
        DepthModelVariant::Base => "188 MB",
        DepthModelVariant::Large => "891 MB",
        DepthModelVariant::Huge => "1.6 GB",
    }
}

#[cfg(test)]
mod tests {
    use eriscamera_optics::{
        einstein_grav_50, find_lens, kerr_spin_50, reissner_charged_50, schwarzschild_quad_50, zeiss_planar_50,
    };

    use super::*;

    #[test]
    fn exotic_lab_ids_cover_all_nine_catalog_presets() {
        assert_eq!(EXOTIC_LAB_IDS.len(), 9);
        assert_eq!(EXOTIC_LAB_IDS[1], "kerr-spin-50");
        assert_eq!(EXOTIC_LAB_IDS[2], "reissner-charged-50");
        assert_eq!(EXOTIC_LAB_IDS[3], "singulux-50");
        assert_eq!(EXOTIC_LAB_IDS[4], "ergolux-50");
        assert_eq!(EXOTIC_LAB_IDS[5], "coulomblux-50");
        assert_eq!(EXOTIC_LAB_IDS[6], "fromagelux-85");
        for id in EXOTIC_LAB_IDS {
            assert!(find_lens(id).is_some(), "exotic preset {id} missing from optics catalog");
        }
    }

    #[test]
    fn bench_spec_caption_formats_live_weight_for_glass_hybrid_and_black_hole_lenses() {
        let (planar_cap, planar_tip) = format_bench_spec_caption(&zeiss_planar_50());
        assert!(planar_cap.contains("7E/6G · 6 blades"), "planar_cap={planar_cap}");
        assert!(planar_cap.ends_with(" g") || planar_cap.ends_with(" kg"), "planar_cap={planar_cap}");
        assert!(planar_tip.contains("glass") && planar_tip.contains("barrel"), "planar_tip={planar_tip}");

        let (ein_cap, ein_tip) = format_bench_spec_caption(&einstein_grav_50());
        assert!(ein_cap.contains("7E/6G · 1 Field"), "ein_cap={ein_cap}");
        assert!(ein_cap.contains("kg"), "ein_cap={ein_cap}");
        assert!(ein_tip.contains("BH"), "ein_tip={ein_tip}");

        let (kerr_cap, kerr_tip) = format_bench_spec_caption(&kerr_spin_50());
        assert!(kerr_cap.contains("a*=+0.95"), "kerr_cap={kerr_cap}");
        assert!(kerr_tip.contains("J="), "kerr_tip={kerr_tip}");

        let (rn_cap, rn_tip) = format_bench_spec_caption(&reissner_charged_50());
        assert!(rn_cap.contains("q=0.92"), "rn_cap={rn_cap}");
        assert!(rn_tip.contains("Q="), "rn_tip={rn_tip}");

        let (bh_cap, bh_tip) = format_bench_spec_caption(&schwarzschild_quad_50());
        assert!(bh_cap.contains("0E · 40 BHs"), "bh_cap={bh_cap}");
        assert!(bh_cap.contains("kg"), "bh_cap={bh_cap}");
        assert!(bh_tip.contains("40 BHs") && bh_tip.contains("0 g glass"), "bh_tip={bh_tip}");
    }
}
