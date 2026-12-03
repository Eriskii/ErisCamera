//! Native macOS auxiliary floating Lens Lab Optical Designer window (`NSWindow`, 940×680 pt,
//! resizable, `NSVisualEffectView` background, `setReleasedWhenClosed(false)`).
//!
//! Provides a real-time 2× Retina ray-traced optical cross-section bench, an unlimited element &
//! open-air optical force-field stack editor, and a dynamic live inspector for refractive surfaces,
//! custom/exotic glass physics (`n_d`, `V_d`), RK4 optical force fields, and iris aperture stops.

use std::cell::{OnceCell, RefCell};
use std::rc::{Rc, Weak};

use eriscamera_optics::{
    AsphereTerms, FieldKind, Glass, LensPrescription, OpticalField, OpticalSurface, SurfaceKind, estimate_lens_mass,
    find_lens, render_mini_optics_card_rgba,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSBackingStoreType, NSBox, NSButton, NSColor, NSControlSize, NSControlStateValueOff, NSControlStateValueOn,
    NSPopUpButton, NSScrollView, NSTextAlignment, NSTextField, NSVisualEffectBlendingMode, NSVisualEffectMaterial,
    NSVisualEffectState, NSVisualEffectView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSNotification, NSObject, NSObjectProtocol, NSString, ns_string};
use objc2_quartz_core::CALayer;

use crate::gui::controls::{
    Action, FlippedView, LabeledSlider, OpticalBenchContainerView, PopUpAction, StackRowView, TextFieldAction,
    ToggleAction, make_checkbox, make_editable_text_field, make_popup_button, make_push_button, make_semantic_label,
    make_separator,
};
use crate::theme::{
    cf_as_any_object, color_accent, color_label, color_secondary_label, color_tertiary_label, disable_ca_actions,
    font_digits, font_ui, format_f_stop, ns_color, rgba_to_cgimage, weight_medium, weight_regular, weight_semibold,
};

const EDITOR_DEFAULT_W: f64 = 940.0;
const EDITOR_DEFAULT_H: f64 = 680.0;
const EDITOR_MIN_W: f64 = 840.0;
const EDITOR_MIN_H: f64 = 600.0;
const TOP_BAR_H: f64 = 48.0;
const BENCH_H: f64 = 224.0;
const LEFT_COL_W: f64 = 368.0;
const PAD: f64 = 16.0;
const STACK_ROW_H: f64 = 27.0;
const STACK_ROW_GAP: f64 = 3.0;

/// Events emitted by [`LensEditorWindow`] to [`crate::gui::state::AppController`].
#[derive(Debug, Clone)]
pub enum LensEditorEvent {
    /// Emitted on every live surface, glass, field, stop, or name edit.
    LiveEdit { lens: LensPrescription, is_live_drag: bool },
    /// Toggles realistic material absorption & Mie scattering haze (cheese, water, optical glass).
    ToggleRealisticMaterials(bool),
    /// Requests opening or focusing the interactive 3D Lens Viewer window.
    Open3dViewer,
    /// Requests the native `.erislens` Import dialog.
    ImportLens,
    /// Requests the native `.erislens` Export dialog for the currently edited lens.
    ExportLens(LensPrescription),
    /// Persists the currently edited lens into ErisCamera's custom `.erislens` library.
    SaveToLibrary(LensPrescription),
}

// ---------------------------------------------------------------------------
// Pure-Rust testable optical surface stack & formatting helpers
// ---------------------------------------------------------------------------

/// Inserts a complete 2-surface positive biconvex `N-LAK9` glass element after `after_index`
/// (or at the start if `lens.surfaces` is empty) and returns the index of the new front surface.
pub fn insert_glass_element(lens: &mut LensPrescription, after_index: Option<usize>) -> usize {
    let insert_at = insertion_index(lens.surfaces.len(), after_index);
    let front = OpticalSurface::sphere(65.0, 5.0, Glass::n_lak9(), 18.0);
    let rear = OpticalSurface::sphere(-90.0, 4.0, Glass::air(), 18.0);
    lens.surfaces.insert(insert_at, rear);
    lens.surfaces.insert(insert_at, front);
    lens.recompute_element_counts();
    insert_at
}

/// Inserts a single refractive spherical surface (`N-BK7`) after `after_index` and returns its index.
pub fn insert_single_surface(lens: &mut LensPrescription, after_index: Option<usize>) -> usize {
    let insert_at = insertion_index(lens.surfaces.len(), after_index);
    let surf = OpticalSurface::sphere(80.0, 4.0, Glass::n_bk7(), 18.0);
    lens.surfaces.insert(insert_at, surf);
    lens.recompute_element_counts();
    insert_at
}

/// Inserts an open-air relativistic `OpticalField::gravitational_well(1.5, 3.0)` slab after
/// `after_index` and returns its index.
pub fn insert_optical_field(lens: &mut LensPrescription, after_index: Option<usize>) -> usize {
    let insert_at = insertion_index(lens.surfaces.len(), after_index);
    let surf = OpticalSurface::field(OpticalField::gravitational_well(1.5, 3.0), 8.0, 18.0);
    lens.surfaces.insert(insert_at, surf);
    lens.recompute_element_counts();
    insert_at
}

/// Inserts a mechanical aperture stop in air after `after_index` and returns its index.
pub fn insert_aperture_stop(lens: &mut LensPrescription, after_index: Option<usize>) -> usize {
    let insert_at = insertion_index(lens.surfaces.len(), after_index);
    let surf = OpticalSurface::stop(5.0, 14.0);
    lens.surfaces.insert(insert_at, surf);
    lens.recompute_element_counts();
    insert_at
}

/// Moves the surface at `index` one slot earlier (toward front vertex `z = 0`) and returns its new index.
pub fn move_surface_up(lens: &mut LensPrescription, index: usize) -> usize {
    if index > 0 && index < lens.surfaces.len() {
        lens.surfaces.swap(index - 1, index);
        lens.recompute_element_counts();
        index - 1
    } else {
        index.min(lens.surfaces.len().saturating_sub(1))
    }
}

/// Moves the surface at `index` one slot later (toward the sensor plane) and returns its new index.
pub fn move_surface_down(lens: &mut LensPrescription, index: usize) -> usize {
    if index + 1 < lens.surfaces.len() {
        lens.surfaces.swap(index, index + 1);
        lens.recompute_element_counts();
        index + 1
    } else {
        index.min(lens.surfaces.len().saturating_sub(1))
    }
}

/// Duplicates the surface at `index` immediately after itself and returns the duplicate's index.
pub fn duplicate_surface(lens: &mut LensPrescription, index: usize) -> Option<usize> {
    let clone = lens.surfaces.get(index)?.clone();
    let new_idx = index + 1;
    lens.surfaces.insert(new_idx, clone);
    lens.recompute_element_counts();
    Some(new_idx)
}

/// Deletes the surface at `index`, recomputes element/group counts, and returns the next valid selection.
pub fn delete_surface(lens: &mut LensPrescription, index: usize) -> Option<usize> {
    if index >= lens.surfaces.len() {
        return lens.surfaces.len().checked_sub(1);
    }
    lens.surfaces.remove(index);
    lens.recompute_element_counts();
    if lens.surfaces.is_empty() { None } else { Some(index.min(lens.surfaces.len() - 1)) }
}

/// Mutates `surf.glass` into a custom optical medium with explicit refractive index `n_d` and Abbe `v_d`.
pub fn set_custom_glass_params(surf: &mut OpticalSurface, n_d: f64, v_d: f64) {
    let n_clean = if n_d.is_finite() { n_d.clamp(-3.0, 5.0) } else { 1.5 };
    let v_clean = if v_d.is_finite() { v_d.clamp(-100.0, 150.0) } else { 50.0 };
    surf.glass = Glass::from_nd_vd(format!("Custom (n={n_clean:.2}, V={v_clean:.1})"), n_clean, v_clean);
}

/// Applies `glass` to every non-air refractive element in `lens` (preserving inter-element air gaps)
/// and returns the number of updated surfaces. No-op if `glass` is Air.
pub fn apply_glass_to_all_elements(lens: &mut LensPrescription, glass: &Glass) -> usize {
    if glass.is_air() {
        return 0;
    }
    let mut updated = 0usize;
    for surf in &mut lens.surfaces {
        if matches!(surf.kind, SurfaceKind::Refract { .. }) && !surf.glass.is_air() {
            surf.glass = glass.clone();
            updated += 1;
        }
    }
    lens.recompute_element_counts();
    updated
}

/// Derives a clean filesystem/catalog slug ID from a human-readable lens name.
pub fn make_lens_slug(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "custom-lens".to_string() } else { out }
}

/// Ensures a lens being saved to the user's custom library has a non-empty ID that doesn't collide
/// with any built-in classic or exotic catalog lens ID.
pub fn ensure_distinct_custom_id(lens: &mut LensPrescription) {
    if lens.id.trim().is_empty() {
        lens.id = make_lens_slug(&lens.full_name);
    }
    if find_lens(&lens.id).is_some() {
        lens.id = format!("{}-lab", lens.id);
        if !lens.full_name.ends_with("(Lab)") {
            lens.full_name = format!("{} (Lab)", lens.full_name);
        }
        lens.brand = "CUSTOM".to_string();
    }
}

/// Formats live paraxial optical telemetry and physical/relativistic weight for the Lens Lab bench readout.
pub fn format_optical_telemetry(lens: &LensPrescription, f_stop: f32) -> String {
    let p = lens.analyze_paraxial();
    let ep_diam = lens.effective_ep_radius_mm(&p, f64::from(f_stop)) * 2.0;
    let field_count = lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(_))).count();
    let field_word = if field_count == 1 { "Field" } else { "Fields" };
    let mass = estimate_lens_mass(lens);
    format!(
        "EFL {:.1} mm · BFL {:.1} mm · EP Ø {:.1} mm · {}E/{}G · {} {field_word} · {} · Weight: {}",
        p.efl_mm,
        p.bfl_mm,
        ep_diam,
        lens.elements,
        lens.groups,
        field_count,
        format_f_stop(f_stop),
        mass.format_detailed(),
    )
}

/// Formats `(tag, spec_summary)` strings for a surface row in the Element & Field Stack list.
pub fn format_surface_row(index: usize, surf: &OpticalSurface) -> (String, String) {
    let num = index + 1;
    match surf.kind {
        SurfaceKind::Refract { radius_mm, asphere } => {
            let kind_tag = if surf.glass.is_air() {
                "Air"
            } else if surf.glass.n_d < 0.0 {
                "Meta"
            } else if asphere.is_some_and(|a| !a.is_spherical()) {
                "Asph"
            } else {
                "Glass"
            };
            let r_str = if radius_mm == 0.0 || !radius_mm.is_finite() {
                "R=∞".to_string()
            } else {
                format!("R={radius_mm:+.1}")
            };
            (format!("#{num:<2} [{kind_tag}]"), format!("{r_str}  d={:.1}  {}", surf.thickness_mm, surf.glass.name))
        }
        SurfaceKind::Stop => {
            (format!("#{num:<2} [Stop]"), format!("r={:.1}mm  d={:.1}mm", surf.semi_diameter_mm, surf.thickness_mm))
        }
        SurfaceKind::Field(field) => {
            let short = match field.kind {
                FieldKind::GravitationalWell => "Schw BH",
                FieldKind::KerrBlackHole => "Kerr BH",
                FieldKind::ChargedBlackHole => "RN BH",
                FieldKind::KerrNewmanBlackHole => "KN BH",
                FieldKind::RadialGrin => "GRIN",
                FieldKind::VortexTwist => "Vortex",
                FieldKind::ChromaticPrism => "Prism",
                FieldKind::AcousticWave => "Acoustic",
            };
            let mut spec = format!("str={:+.2}", field.strength);
            if field.kind.supports_spin() {
                spec.push_str(&format!(" a*={:+.2}", field.effective_spin()));
            }
            if field.kind.supports_charge() {
                spec.push_str(&format!(" q={:.2}", field.effective_charge()));
            }
            spec.push_str(&format!("  L={:.1}mm", surf.thickness_mm));
            (format!("#{num:<2} [{short}]"), spec)
        }
    }
}

fn insertion_index(len: usize, after_index: Option<usize>) -> usize {
    match after_index {
        Some(idx) if idx < len => idx + 1,
        _ => len,
    }
}

fn surface_tag_color(surf: &OpticalSurface) -> Retained<NSColor> {
    match surf.kind {
        SurfaceKind::Stop => ns_color([0.95, 0.36, 0.44, 1.0]),
        SurfaceKind::Field(f) => match f.kind {
            FieldKind::GravitationalWell => ns_color([0.74, 0.56, 0.99, 1.0]),
            FieldKind::KerrBlackHole => ns_color([0.98, 0.72, 0.24, 1.0]),
            FieldKind::ChargedBlackHole => ns_color([0.24, 0.86, 0.98, 1.0]),
            FieldKind::KerrNewmanBlackHole => ns_color([0.95, 0.48, 0.86, 1.0]),
            _ => ns_color([0.24, 0.86, 0.78, 1.0]),
        },
        SurfaceKind::Refract { .. } => {
            if surf.glass.is_air() {
                color_secondary_label()
            } else if surf.glass.n_d < 0.0 {
                ns_color([0.88, 0.42, 0.98, 1.0])
            } else if surf.glass.n_d > 2.2 {
                ns_color([0.96, 0.78, 0.32, 1.0])
            } else {
                ns_color([0.42, 0.74, 0.99, 1.0])
            }
        }
    }
}

fn matching_catalog_glass_index(glass: &Glass, catalog: &[Glass]) -> Option<usize> {
    catalog
        .iter()
        .position(|c| (c.n_d - glass.n_d).abs() < 1e-4 && (c.v_d - glass.v_d).abs() < 1e-3 && c.name == glass.name)
}

// ---------------------------------------------------------------------------
// AppKit Window Delegate & Live Lens Editor State
// ---------------------------------------------------------------------------

struct EditorState {
    lens: LensPrescription,
    f_stop: f32,
    realistic_materials: bool,
    selected_idx: Option<usize>,
    presets: Vec<LensPrescription>,
    glass_catalog: Vec<Glass>,
    last_bench_key: Option<(u64, i32)>,
}

#[derive(Default)]
pub struct LensEditorDelegateIvars {
    inner: OnceCell<Weak<LensEditorInner>>,
}

define_class!(
    /// Window delegate handling live resize reflow for the floating Lens Lab Designer window.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraLensEditorDelegate"]
    #[ivars = LensEditorDelegateIvars]
    pub struct LensEditorDelegate;

    unsafe impl NSObjectProtocol for LensEditorDelegate {}

    unsafe impl NSWindowDelegate for LensEditorDelegate {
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

impl LensEditorDelegate {
    fn new(mtm: MainThreadMarker, inner: Weak<LensEditorInner>) -> Retained<Self> {
        let ivars = LensEditorDelegateIvars::default();
        let _ = ivars.inner.set(inner);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

struct LensEditorInner {
    mtm: MainThreadMarker,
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
    view_3d_btn: Retained<NSButton>,
    import_btn: Retained<NSButton>,
    export_btn: Retained<NSButton>,
    save_btn: Retained<NSButton>,

    // Top optical bench cross-section + live paraxial telemetry
    bench_box: Retained<OpticalBenchContainerView>,
    bench_image_layer: Retained<CALayer>,
    telemetry_label: Retained<NSTextField>,
    mid_sep: Retained<NSBox>,

    // Bottom Left: Element & Field stack list
    left_pane: Retained<FlippedView>,
    stack_count_label: Retained<NSTextField>,
    btn_up: Retained<NSButton>,
    btn_down: Retained<NSButton>,
    btn_dup: Retained<NSButton>,
    btn_del: Retained<NSButton>,
    stack_scroll: Retained<NSScrollView>,
    stack_doc: Retained<FlippedView>,
    stack_rows: RefCell<Vec<Retained<StackRowView>>>,

    // Vertical divider
    split_sep: Retained<NSBox>,

    // Bottom Right: Dynamic selected surface/field/stop inspector
    right_scroll: Retained<NSScrollView>,
    right_doc: Retained<FlippedView>,
    empty_label: Retained<NSTextField>,

    // Refract inspector pane
    refract_pane: Retained<FlippedView>,
    refract_hdr: Retained<NSTextField>,
    flat_check: Retained<NSButton>,
    sl_radius: LabeledSlider,
    sl_thickness: LabeledSlider,
    sl_semi_diam: LabeledSlider,
    sl_conic: LabeledSlider,
    sl_a4: LabeledSlider,
    glass_popup: Retained<NSPopUpButton>,
    apply_all_glass_btn: Retained<NSButton>,
    sl_glass_nd: LabeledSlider,
    sl_glass_vd: LabeledSlider,
    realistic_materials_check: Retained<NSButton>,

    // Optical field inspector pane
    field_pane: Retained<FlippedView>,
    field_hdr: Retained<NSTextField>,
    field_type_popup: Retained<NSPopUpButton>,
    sl_field_strength: LabeledSlider,
    sl_field_length: LabeledSlider,
    sl_field_radius: LabeledSlider,
    sl_field_softening: LabeledSlider,
    sl_field_off_x: LabeledSlider,
    sl_field_off_y: LabeledSlider,
    sl_field_spin: LabeledSlider,
    sl_field_charge: LabeledSlider,
    sl_field_param: LabeledSlider,
    field_extra_start_y: f64,

    // Aperture stop inspector pane
    stop_pane: Retained<FlippedView>,
    stop_hdr: Retained<NSTextField>,
    sl_stop_semi_diam: LabeledSlider,
    sl_stop_spacing: LabeledSlider,
    sl_stop_blades: LabeledSlider,
    sl_stop_roundness: LabeledSlider,

    state: RefCell<EditorState>,
    on_event: Rc<dyn Fn(LensEditorEvent)>,

    // Retained ObjC targets for all controls
    _actions: RefCell<Vec<Retained<Action>>>,
    _toggles: RefCell<Vec<Retained<ToggleAction>>>,
    _popups: RefCell<Vec<Retained<PopUpAction>>>,
    _text_actions: RefCell<Vec<Retained<TextFieldAction>>>,
}

/// Owns the floating native macOS Lens Lab Optical Designer window and its delegate.
pub struct LensEditorWindow {
    inner: Rc<LensEditorInner>,
    _delegate: Retained<LensEditorDelegate>,
}

impl LensEditorWindow {
    /// Creates a new floating Lens Lab Designer window (hidden until [`Self::show`] is called).
    pub fn new(
        mtm: MainThreadMarker,
        initial_lens: LensPrescription,
        initial_f_stop: f32,
        initial_realistic_materials: bool,
        presets: Vec<LensPrescription>,
        on_event: impl Fn(LensEditorEvent) + 'static,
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
        // CRITICAL: keep window alive across close/reopen cycles!
        unsafe { window.setReleasedWhenClosed(false) };
        window.setTitle(ns_string!("Lens Lab — Optical Designer"));
        window.setContentMinSize(CGSize::new(EDITOR_MIN_W, EDITOR_MIN_H));

        let bg_view = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), rect);
        bg_view.setMaterial(NSVisualEffectMaterial::WindowBackground);
        bg_view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        bg_view.setState(NSVisualEffectState::FollowsWindowActiveState);
        window.setContentView(Some(&bg_view));

        let root = FlippedView::new(mtm, rect, None);
        bg_view.addSubview(&root);

        // Cyclic weak slot resolved immediately after Rc::new_cyclic
        let inner = Rc::new_cyclic(|weak: &Weak<LensEditorInner>| {
            let mut actions = Vec::new();
            let mut toggles = Vec::new();
            let mut popups = Vec::new();
            let mut text_actions = Vec::new();

            let glass_catalog = Glass::catalog();

            // ---------------------------------------------------------------
            // 1. Top Control Strip
            // ---------------------------------------------------------------
            let top_strip = NSVisualEffectView::initWithFrame(
                NSVisualEffectView::alloc(mtm),
                CGRect::new(CGPoint::ZERO, CGSize::new(EDITOR_DEFAULT_W, TOP_BAR_H)),
            );
            top_strip.setMaterial(NSVisualEffectMaterial::HeaderView);
            top_strip.setBlendingMode(NSVisualEffectBlendingMode::WithinWindow);
            top_strip.setState(NSVisualEffectState::FollowsWindowActiveState);
            root.addSubview(&top_strip);

            let preset_lbl = make_semantic_label(
                mtm,
                "Preset",
                &font_ui(11.0, weight_medium()),
                &color_secondary_label(),
                NSTextAlignment::Left,
            );
            preset_lbl.setFrame(CGRect::new(CGPoint::new(PAD, 16.0), CGSize::new(38.0, 16.0)));
            root.addSubview(&preset_lbl);

            let w_preset = weak.clone();
            let (preset_popup, preset_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(PAD + 40.0, 12.0), CGSize::new(172.0, 24.0)),
                &[],
                NSControlSize::Small,
                move |idx| {
                    if let Some(ed) = w_preset.upgrade() {
                        ed.on_select_preset(idx);
                    }
                },
            );
            root.addSubview(&preset_popup);
            popups.push(preset_act);

            let name_label = make_semantic_label(
                mtm,
                "Name",
                &font_ui(11.0, weight_medium()),
                &color_secondary_label(),
                NSTextAlignment::Left,
            );
            root.addSubview(&name_label);

            let w_name = weak.clone();
            let (name_field, name_act) = make_editable_text_field(
                mtm,
                CGRect::new(CGPoint::new(274.0, 13.0), CGSize::new(220.0, 22.0)),
                &initial_lens.full_name,
                "Custom Lens Name",
                move |text| {
                    if let Some(ed) = w_name.upgrade() {
                        ed.on_rename_lens(&text);
                    }
                },
            );
            root.addSubview(&name_field);
            text_actions.push(name_act);

            let w_3d = weak.clone();
            let (view_3d_btn, view_3d_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::ZERO, CGSize::new(76.0, 24.0)),
                "3D View…",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_3d.upgrade() {
                        ed.emit(LensEditorEvent::Open3dViewer);
                    }
                },
            );
            view_3d_btn.setToolTip(Some(&NSString::from_str("Open interactive 3D Lens Viewer (⇧⌘3)")));
            root.addSubview(&view_3d_btn);
            actions.push(view_3d_act);

            let w_imp = weak.clone();
            let (import_btn, imp_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::ZERO, CGSize::new(112.0, 24.0)),
                "Import .erislens…",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_imp.upgrade() {
                        ed.emit(LensEditorEvent::ImportLens);
                    }
                },
            );
            root.addSubview(&import_btn);
            actions.push(imp_act);

            let w_exp = weak.clone();
            let (export_btn, exp_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::ZERO, CGSize::new(112.0, 24.0)),
                "Export .erislens…",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_exp.upgrade() {
                        ed.on_export_clicked();
                    }
                },
            );
            root.addSubview(&export_btn);
            actions.push(exp_act);

            let w_save = weak.clone();
            let (save_btn, save_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::ZERO, CGSize::new(108.0, 24.0)),
                "Save to Library",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_save.upgrade() {
                        ed.on_save_clicked();
                    }
                },
            );
            save_btn.setBezelColor(Some(&color_accent()));
            save_btn.setContentTintColor(Some(&NSColor::whiteColor()));
            root.addSubview(&save_btn);
            actions.push(save_act);

            let top_sep =
                make_separator(mtm, CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(EDITOR_DEFAULT_W, 1.0)));
            root.addSubview(&top_sep);

            // ---------------------------------------------------------------
            // 2. Top High-DPI Optical Bench Viewport + Live Telemetry
            // ---------------------------------------------------------------
            let bench_w = EDITOR_DEFAULT_W - 2.0 * PAD;
            let bench_box = OpticalBenchContainerView::new(
                mtm,
                CGRect::new(CGPoint::new(PAD, TOP_BAR_H + 12.0), CGSize::new(bench_w, BENCH_H)),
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
                "EFL 50.0 mm · BFL 32.7 mm · EP Ø 35.7 mm · 7E/6G · 0 Fields",
                &font_digits(11.0, weight_medium()),
                &color_secondary_label(),
                NSTextAlignment::Left,
            );
            root.addSubview(&telemetry_label);

            let mid_sep = make_separator(mtm, CGRect::ZERO);
            root.addSubview(&mid_sep);

            // ---------------------------------------------------------------
            // 3. Bottom Left: Unlimited Element & Field Stack List
            // ---------------------------------------------------------------
            let left_pane = FlippedView::new(mtm, CGRect::ZERO, None);
            root.addSubview(&left_pane);

            let stack_hdr = make_semantic_label(
                mtm,
                "Optical Stack",
                &font_ui(11.5, weight_semibold()),
                &color_secondary_label(),
                NSTextAlignment::Left,
            );
            stack_hdr.setFrame(CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(140.0, 16.0)));
            left_pane.addSubview(&stack_hdr);

            let stack_count_label = make_semantic_label(
                mtm,
                "0 surfaces",
                &font_digits(11.0, weight_regular()),
                &color_tertiary_label(),
                NSTextAlignment::Right,
            );
            stack_count_label.setFrame(CGRect::new(CGPoint::new(140.0, 0.0), CGSize::new(LEFT_COL_W - 140.0, 16.0)));
            left_pane.addSubview(&stack_count_label);

            // Row 1: + Glass | + Surface | + Field | + Stop
            let btn_gap = 6.0;
            let btn_w4 = (LEFT_COL_W - 3.0 * btn_gap) / 4.0;
            let row1_y = 22.0;

            let w_ag = weak.clone();
            let (btn_add_glass, act_ag) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(0.0, row1_y), CGSize::new(btn_w4, 23.0)),
                "+ Glass",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_ag.upgrade() {
                        ed.mutate_structure(|lens, sel| Some(insert_glass_element(lens, sel)));
                    }
                },
            );
            left_pane.addSubview(&btn_add_glass);
            actions.push(act_ag);

            let w_as = weak.clone();
            let (btn_add_surf, act_as) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(btn_w4 + btn_gap, row1_y), CGSize::new(btn_w4, 23.0)),
                "+ Surface",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_as.upgrade() {
                        ed.mutate_structure(|lens, sel| Some(insert_single_surface(lens, sel)));
                    }
                },
            );
            left_pane.addSubview(&btn_add_surf);
            actions.push(act_as);

            let w_af = weak.clone();
            let (btn_add_field, act_af) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(2.0 * (btn_w4 + btn_gap), row1_y), CGSize::new(btn_w4, 23.0)),
                "+ Field",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_af.upgrade() {
                        ed.mutate_structure(|lens, sel| Some(insert_optical_field(lens, sel)));
                    }
                },
            );
            left_pane.addSubview(&btn_add_field);
            actions.push(act_af);

            let w_ast = weak.clone();
            let (btn_add_stop, act_ast) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(3.0 * (btn_w4 + btn_gap), row1_y), CGSize::new(btn_w4, 23.0)),
                "+ Stop",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_ast.upgrade() {
                        ed.mutate_structure(|lens, sel| Some(insert_aperture_stop(lens, sel)));
                    }
                },
            );
            left_pane.addSubview(&btn_add_stop);
            actions.push(act_ast);

            // Row 2: ↑ Up | ↓ Down | Duplicate | Delete
            let row2_y = 50.0;
            let w_up = weak.clone();
            let (btn_up, act_up) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(0.0, row2_y), CGSize::new(btn_w4, 22.0)),
                "↑ Up",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_up.upgrade() {
                        ed.mutate_structure(|lens, sel| sel.map(|i| move_surface_up(lens, i)));
                    }
                },
            );
            left_pane.addSubview(&btn_up);
            actions.push(act_up);

            let w_dn = weak.clone();
            let (btn_down, act_dn) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(btn_w4 + btn_gap, row2_y), CGSize::new(btn_w4, 22.0)),
                "↓ Down",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_dn.upgrade() {
                        ed.mutate_structure(|lens, sel| sel.map(|i| move_surface_down(lens, i)));
                    }
                },
            );
            left_pane.addSubview(&btn_down);
            actions.push(act_dn);

            let w_dup = weak.clone();
            let (btn_dup, act_dup) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(2.0 * (btn_w4 + btn_gap), row2_y), CGSize::new(btn_w4, 22.0)),
                "Duplicate",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_dup.upgrade() {
                        ed.mutate_structure(|lens, sel| sel.and_then(|i| duplicate_surface(lens, i)));
                    }
                },
            );
            left_pane.addSubview(&btn_dup);
            actions.push(act_dup);

            let w_del = weak.clone();
            let (btn_del, act_del) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(3.0 * (btn_w4 + btn_gap), row2_y), CGSize::new(btn_w4, 22.0)),
                "Delete",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_del.upgrade() {
                        ed.mutate_structure(|lens, sel| sel.and_then(|i| delete_surface(lens, i)));
                    }
                },
            );
            left_pane.addSubview(&btn_del);
            actions.push(act_del);

            // Scrollable surface stack
            let stack_scroll = NSScrollView::initWithFrame(NSScrollView::alloc(mtm), CGRect::ZERO);
            stack_scroll.setHasVerticalScroller(true);
            stack_scroll.setHasHorizontalScroller(false);
            stack_scroll.setAutohidesScrollers(true);
            stack_scroll.setDrawsBackground(false);
            stack_scroll.setWantsLayer(true);
            if let Some(layer) = stack_scroll.layer() {
                layer.setCornerRadius(8.0);
                layer.setBorderWidth(0.75);
                layer.setBorderColor(Some(&crate::theme::color_separator().CGColor()));
            }
            let stack_doc = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(LEFT_COL_W, 240.0)), None);
            stack_scroll.setDocumentView(Some(&stack_doc));
            left_pane.addSubview(&stack_scroll);

            let split_sep = make_separator(mtm, CGRect::ZERO);
            root.addSubview(&split_sep);

            // ---------------------------------------------------------------
            // 4. Bottom Right: Dynamic Inspector for Selected Surface / Field / Stop
            // ---------------------------------------------------------------
            let right_w = EDITOR_DEFAULT_W - LEFT_COL_W - 3.0 * PAD - 12.0;
            let right_scroll = NSScrollView::initWithFrame(NSScrollView::alloc(mtm), CGRect::ZERO);
            right_scroll.setHasVerticalScroller(true);
            right_scroll.setHasHorizontalScroller(false);
            right_scroll.setAutohidesScrollers(true);
            right_scroll.setDrawsBackground(false);
            let right_doc = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(right_w, 420.0)), None);
            right_scroll.setDocumentView(Some(&right_doc));
            root.addSubview(&right_scroll);

            let empty_label = make_semantic_label(
                mtm,
                "No surface selected. Click + Glass, + Surface, + Field, or + Stop to build a lens.",
                &font_ui(12.0, weight_regular()),
                &color_secondary_label(),
                NSTextAlignment::Center,
            );
            empty_label.setFrame(CGRect::new(CGPoint::new(12.0, 90.0), CGSize::new(right_w - 24.0, 32.0)));
            right_doc.addSubview(&empty_label);

            // --- 4A. Refract Inspector Pane ---
            let refract_pane = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(right_w, 380.0)), None);
            let mut ry = 0.0;
            let refract_hdr = make_semantic_label(
                mtm,
                "Refractive Surface #1",
                &font_ui(12.0, weight_semibold()),
                &color_label(),
                NSTextAlignment::Left,
            );
            refract_hdr.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w - 100.0, 18.0)));
            refract_pane.addSubview(&refract_hdr);

            let w_flat = weak.clone();
            let (flat_check, flat_act) = make_checkbox(
                mtm,
                CGRect::new(CGPoint::new(right_w - 92.0, ry), CGSize::new(92.0, 18.0)),
                "Flat (∞)",
                false,
                move |is_flat| {
                    if let Some(ed) = w_flat.upgrade() {
                        ed.mutate_selected(false, |surf, _| {
                            if let SurfaceKind::Refract { radius_mm, .. } = &mut surf.kind {
                                *radius_mm = if is_flat { 0.0 } else { 60.0 };
                            }
                        });
                    }
                },
            );
            refract_pane.addSubview(&flat_check);
            toggles.push(flat_act);
            ry += 24.0;

            let fmt_radius =
                |v: f64| -> String { if v.abs() < 0.05 { "∞ (Flat)".to_string() } else { format!("{v:+.1} mm") } };
            let fmt_mm = |v: f64| format!("{v:.2} mm");
            let fmt_mm_signed = |v: f64| format!("{v:+.1} mm");
            let fmt_conic = |v: f64| format!("{v:+.3}");
            let fmt_a4 = |v: f64| format!("{v:+.2e}");

            let w_rad = weak.clone();
            let sl_radius = LabeledSlider::new_live(
                mtm,
                right_w,
                "Radius R (mm)",
                -250.0,
                250.0,
                50.0,
                fmt_radius,
                move |v, drag| {
                    if let Some(ed) = w_rad.upgrade() {
                        // Avoid singular |R| < 3mm while sliding smoothly between convex and concave.
                        let clean_r = if v.abs() < 3.0 { 3.0_f64.copysign(v) } else { v };
                        ed.flat_check.setState(NSControlStateValueOff);
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Refract { radius_mm, .. } = &mut surf.kind {
                                *radius_mm = clean_r;
                            }
                        });
                    }
                },
            );
            sl_radius.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_radius.container);
            ry += 38.0;

            let w_th = weak.clone();
            let sl_thickness = LabeledSlider::new_live(
                mtm,
                right_w,
                "Thickness / Spacing d (mm)",
                0.1,
                80.0,
                5.0,
                fmt_mm,
                move |v, drag| {
                    if let Some(ed) = w_th.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.thickness_mm = v.clamp(0.1, 80.0);
                        });
                    }
                },
            );
            sl_thickness.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_thickness.container);
            ry += 38.0;

            let w_sd = weak.clone();
            let sl_semi_diam = LabeledSlider::new_live(
                mtm,
                right_w,
                "Clear Semi-Diameter (mm)",
                2.0,
                60.0,
                18.0,
                fmt_mm,
                move |v, drag| {
                    if let Some(ed) = w_sd.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.semi_diameter_mm = v.clamp(2.0, 60.0);
                        });
                    }
                },
            );
            sl_semi_diam.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_semi_diam.container);
            ry += 38.0;

            let w_conic = weak.clone();
            let sl_conic =
                LabeledSlider::new_live(mtm, right_w, "Aspheric Conic k", -4.0, 4.0, 0.0, fmt_conic, move |v, drag| {
                    if let Some(ed) = w_conic.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Refract { asphere, .. } = &mut surf.kind {
                                let mut terms = asphere.unwrap_or_default();
                                terms.conic = if v.abs() < 1e-4 { 0.0 } else { v };
                                *asphere = if terms.is_spherical() { None } else { Some(terms) };
                            }
                        });
                    }
                });
            sl_conic.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_conic.container);
            ry += 38.0;

            let w_a4 = weak.clone();
            let sl_a4 = LabeledSlider::new_live(
                mtm,
                right_w,
                "Aspheric 4th-Order A4",
                -1e-4,
                1e-4,
                0.0,
                fmt_a4,
                move |v, drag| {
                    if let Some(ed) = w_a4.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Refract { asphere, .. } = &mut surf.kind {
                                let mut terms = asphere.unwrap_or_default();
                                terms.a4 = if v.abs() < 1e-9 { 0.0 } else { v };
                                *asphere = if terms.is_spherical() { None } else { Some(terms) };
                            }
                        });
                    }
                },
            );
            sl_a4.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_a4.container);
            ry += 42.0;

            let glass_lbl = make_semantic_label(
                mtm,
                "Glass Material",
                &font_ui(11.5, weight_medium()),
                &color_label(),
                NSTextAlignment::Left,
            );
            glass_lbl.setFrame(CGRect::new(CGPoint::new(0.0, ry + 3.0), CGSize::new(98.0, 16.0)));
            refract_pane.addSubview(&glass_lbl);

            let mut glass_titles: Vec<String> = glass_catalog
                .iter()
                .map(|g| {
                    if g.is_air() {
                        "Air (n=1.00)".to_string()
                    } else {
                        format!("{}  (n={:.2}, V={:.1})", g.name, g.n_d, g.v_d)
                    }
                })
                .collect();
            glass_titles.push("Custom Glass".to_string());
            let glass_refs: Vec<&str> = glass_titles.iter().map(String::as_str).collect();

            let w_glass = weak.clone();
            let apply_all_w = 86.0;
            let (glass_popup, glass_act) = make_popup_button(
                mtm,
                CGRect::new(
                    CGPoint::new(102.0, ry),
                    CGSize::new((right_w - 102.0 - apply_all_w - 6.0).max(120.0), 24.0),
                ),
                &glass_refs,
                NSControlSize::Small,
                move |idx| {
                    if let Some(ed) = w_glass.upgrade() {
                        ed.on_select_glass_catalog(idx);
                    }
                },
            );
            refract_pane.addSubview(&glass_popup);
            popups.push(glass_act);

            let w_apply_all = weak.clone();
            let (apply_all_glass_btn, apply_all_act) = make_push_button(
                mtm,
                CGRect::new(CGPoint::new(right_w - apply_all_w, ry), CGSize::new(apply_all_w, 24.0)),
                "Apply to All",
                NSControlSize::Small,
                move || {
                    if let Some(ed) = w_apply_all.upgrade() {
                        ed.on_apply_glass_to_all();
                    }
                },
            );
            apply_all_glass_btn.setToolTip(Some(&NSString::from_str(
                "Fill every glass element in this lens with the selected material (keeps inter-element air gaps)",
            )));
            refract_pane.addSubview(&apply_all_glass_btn);
            actions.push(apply_all_act);
            ry += 32.0;

            let fmt_nd = |v: f64| format!("n = {v:+.2}");
            let fmt_vd = |v: f64| {
                if v.abs() < 0.2 { "0.0 (Flat)".to_string() } else { format!("Vd = {v:+.1}") }
            };

            let w_nd = weak.clone();
            let sl_glass_nd = LabeledSlider::new_live(
                mtm,
                right_w,
                "Custom Refractive Index n_d (negative = metamaterial)",
                -3.0,
                5.0,
                1.69,
                fmt_nd,
                move |v, drag| {
                    if let Some(ed) = w_nd.upgrade() {
                        ed.select_custom_glass_popup_item();
                        ed.mutate_selected(drag, |surf, _| {
                            let vd = surf.glass.v_d;
                            set_custom_glass_params(surf, v, vd);
                        });
                    }
                },
            );
            sl_glass_nd.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_glass_nd.container);
            ry += 38.0;

            let w_vd = weak.clone();
            let sl_glass_vd = LabeledSlider::new_live(
                mtm,
                right_w,
                "Custom Abbe Dispersion V_d (negative = anomalous)",
                -100.0,
                150.0,
                54.7,
                fmt_vd,
                move |v, drag| {
                    if let Some(ed) = w_vd.upgrade() {
                        ed.select_custom_glass_popup_item();
                        ed.mutate_selected(drag, |surf, _| {
                            let nd = surf.glass.n_d;
                            set_custom_glass_params(surf, nd, v);
                        });
                    }
                },
            );
            sl_glass_vd.container.setFrame(CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 34.0)));
            refract_pane.addSubview(&sl_glass_vd.container);
            ry += 40.0;

            let w_rmat = weak.clone();
            let (realistic_materials_check, rmat_act) = make_checkbox(
                mtm,
                CGRect::new(CGPoint::new(0.0, ry), CGSize::new(right_w, 18.0)),
                "Realistic Material Optics (Beer-Lambert Tint & Mie Haze)",
                initial_realistic_materials,
                move |enabled| {
                    if let Some(ed) = w_rmat.upgrade() {
                        ed.on_toggle_realistic_materials(enabled);
                    }
                },
            );
            realistic_materials_check.setToolTip(Some(&NSString::from_str(
                "When enabled, Liquid Cheddar, Melted Mozzarella, Water, and Schott glasses apply physical spectral absorption and subsurface scattering haze",
            )));
            refract_pane.addSubview(&realistic_materials_check);
            toggles.push(rmat_act);
            ry += 28.0;
            refract_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(right_w, ry)));
            right_doc.addSubview(&refract_pane);

            // --- 4B. Open-Air Optical Field Inspector Pane ---
            let field_pane = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(right_w, 380.0)), None);
            let mut fy = 0.0;
            let field_hdr = make_semantic_label(
                mtm,
                "Open-Air Optical Field #1",
                &font_ui(12.0, weight_semibold()),
                &color_label(),
                NSTextAlignment::Left,
            );
            field_hdr.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 18.0)));
            field_pane.addSubview(&field_hdr);
            fy += 24.0;

            let ft_lbl = make_semantic_label(
                mtm,
                "Field Type",
                &font_ui(11.5, weight_medium()),
                &color_label(),
                NSTextAlignment::Left,
            );
            ft_lbl.setFrame(CGRect::new(CGPoint::new(0.0, fy + 3.0), CGSize::new(92.0, 16.0)));
            field_pane.addSubview(&ft_lbl);

            let field_names: Vec<&str> = FieldKind::ALL.iter().map(FieldKind::display_name).collect();
            let w_ft = weak.clone();
            let (field_type_popup, ft_act) = make_popup_button(
                mtm,
                CGRect::new(CGPoint::new(96.0, fy), CGSize::new((right_w - 96.0).max(160.0), 24.0)),
                &field_names,
                NSControlSize::Small,
                move |idx| {
                    if let Some(ed) = w_ft.upgrade() {
                        ed.on_select_field_type(idx);
                    }
                },
            );
            field_pane.addSubview(&field_type_popup);
            popups.push(ft_act);
            fy += 32.0;

            let fmt_strength = |v: f64| format!("{v:+.2}");
            let w_fstr = weak.clone();
            let sl_field_strength = LabeledSlider::new_live(
                mtm,
                right_w,
                "Field Strength (negative inverts force)",
                -5.0,
                5.0,
                1.5,
                fmt_strength,
                move |v, drag| {
                    if let Some(ed) = w_fstr.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.strength = v;
                            }
                        });
                    }
                },
            );
            sl_field_strength.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_strength.container);
            fy += 38.0;

            let w_flen = weak.clone();
            let sl_field_length = LabeledSlider::new_live(
                mtm,
                right_w,
                "Field Axial Length (mm)",
                0.5,
                60.0,
                8.0,
                fmt_mm,
                move |v, drag| {
                    if let Some(ed) = w_flen.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.thickness_mm = v.clamp(0.5, 60.0);
                        });
                    }
                },
            );
            sl_field_length.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_length.container);
            fy += 38.0;

            let w_frad = weak.clone();
            let sl_field_radius =
                LabeledSlider::new_live(mtm, right_w, "Clear Radius (mm)", 4.0, 60.0, 18.0, fmt_mm, move |v, drag| {
                    if let Some(ed) = w_frad.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.semi_diameter_mm = v.clamp(4.0, 60.0);
                        });
                    }
                });
            sl_field_radius.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_radius.container);
            fy += 38.0;

            let w_fsoft = weak.clone();
            let sl_field_softening =
                LabeledSlider::new_live(mtm, right_w, "Core Softening (mm)", 0.2, 20.0, 3.0, fmt_mm, move |v, drag| {
                    if let Some(ed) = w_fsoft.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.softening_mm = v.clamp(0.2, 20.0);
                            }
                        });
                    }
                });
            sl_field_softening.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_softening.container);
            fy += 38.0;

            let w_fox = weak.clone();
            let sl_field_off_x = LabeledSlider::new_live(
                mtm,
                right_w,
                "Center Offset X (mm)",
                -20.0,
                20.0,
                0.0,
                fmt_mm_signed,
                move |v, drag| {
                    if let Some(ed) = w_fox.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.offset_x_mm = v.clamp(-20.0, 20.0);
                            }
                        });
                    }
                },
            );
            sl_field_off_x.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_off_x.container);
            fy += 38.0;

            let w_foy = weak.clone();
            let sl_field_off_y = LabeledSlider::new_live(
                mtm,
                right_w,
                "Center Offset Y (mm)",
                -20.0,
                20.0,
                0.0,
                fmt_mm_signed,
                move |v, drag| {
                    if let Some(ed) = w_foy.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.offset_y_mm = v.clamp(-20.0, 20.0);
                            }
                        });
                    }
                },
            );
            sl_field_off_y.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_off_y.container);
            fy += 38.0;

            let field_extra_start_y = fy;
            let w_fspin = weak.clone();
            let sl_field_spin = LabeledSlider::new_live(
                mtm,
                right_w,
                "Kerr Spin a* (Frame-Dragging)",
                -1.0,
                1.0,
                0.0,
                fmt_kerr_spin,
                move |v, drag| {
                    if let Some(ed) = w_fspin.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.spin = v.clamp(-1.0, 1.0);
                            }
                        });
                    }
                },
            );
            sl_field_spin.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_spin.container);
            fy += 38.0;

            let w_fcharge = weak.clone();
            let sl_field_charge = LabeledSlider::new_live(
                mtm,
                right_w,
                "RN Electric Charge q (Q / Q_max)",
                0.0,
                1.0,
                0.0,
                fmt_rn_charge,
                move |v, drag| {
                    if let Some(ed) = w_fcharge.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.charge = v.clamp(0.0, 1.0);
                            }
                        });
                    }
                },
            );
            sl_field_charge.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_charge.container);
            fy += 38.0;

            let w_fparam = weak.clone();
            let sl_field_param = LabeledSlider::new_live(
                mtm,
                right_w,
                "Wave Freq / Prism Angle / Spin Tilt",
                0.0,
                360.0,
                0.0,
                fmt_prism_deg,
                move |v, drag| {
                    if let Some(ed) = w_fparam.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            if let SurfaceKind::Field(f) = &mut surf.kind {
                                f.param = v;
                            }
                        });
                    }
                },
            );
            sl_field_param.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(right_w, 34.0)));
            field_pane.addSubview(&sl_field_param.container);
            fy += 44.0;
            field_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(right_w, fy)));
            field_pane.setHidden(true);
            right_doc.addSubview(&field_pane);

            // --- 4C. Aperture Stop Inspector Pane ---
            let stop_pane = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(right_w, 240.0)), None);
            let mut sy = 0.0;
            let stop_hdr = make_semantic_label(
                mtm,
                "Aperture Stop #1",
                &font_ui(12.0, weight_semibold()),
                &color_label(),
                NSTextAlignment::Left,
            );
            stop_hdr.setFrame(CGRect::new(CGPoint::new(0.0, sy), CGSize::new(right_w, 18.0)));
            stop_pane.addSubview(&stop_hdr);
            sy += 26.0;

            let w_ssd = weak.clone();
            let sl_stop_semi_diam = LabeledSlider::new_live(
                mtm,
                right_w,
                "Stop Clear Semi-Diameter (mm)",
                2.0,
                60.0,
                14.0,
                fmt_mm,
                move |v, drag| {
                    if let Some(ed) = w_ssd.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.semi_diameter_mm = v.clamp(2.0, 60.0);
                        });
                    }
                },
            );
            sl_stop_semi_diam.container.setFrame(CGRect::new(CGPoint::new(0.0, sy), CGSize::new(right_w, 34.0)));
            stop_pane.addSubview(&sl_stop_semi_diam.container);
            sy += 38.0;

            let w_ssp = weak.clone();
            let sl_stop_spacing = LabeledSlider::new_live(
                mtm,
                right_w,
                "Spacing to Next Surface (mm)",
                0.1,
                60.0,
                5.0,
                fmt_mm,
                move |v, drag| {
                    if let Some(ed) = w_ssp.upgrade() {
                        ed.mutate_selected(drag, |surf, _| {
                            surf.thickness_mm = v.clamp(0.1, 60.0);
                        });
                    }
                },
            );
            sl_stop_spacing.container.setFrame(CGRect::new(CGPoint::new(0.0, sy), CGSize::new(right_w, 34.0)));
            stop_pane.addSubview(&sl_stop_spacing.container);
            sy += 38.0;

            let fmt_blades = |v: f64| format!("{} blades", v.round().clamp(3.0, 16.0) as u32);
            let w_sbl = weak.clone();
            let sl_stop_blades =
                LabeledSlider::new_live(mtm, right_w, "Iris Blades", 3.0, 16.0, 9.0, fmt_blades, move |v, drag| {
                    if let Some(ed) = w_sbl.upgrade() {
                        ed.mutate_selected(drag, |_, lens| {
                            lens.iris.blades = v.round().clamp(3.0, 16.0) as u32;
                        });
                    }
                });
            sl_stop_blades.container.setFrame(CGRect::new(CGPoint::new(0.0, sy), CGSize::new(right_w, 34.0)));
            stop_pane.addSubview(&sl_stop_blades.container);
            sy += 38.0;

            let fmt_pct = |v: f64| format!("{}%", (v * 100.0).round() as i32);
            let w_srnd = weak.clone();
            let sl_stop_roundness =
                LabeledSlider::new_live(mtm, right_w, "Blade Roundness", 0.0, 1.0, 0.25, fmt_pct, move |v, drag| {
                    if let Some(ed) = w_srnd.upgrade() {
                        ed.mutate_selected(drag, |_, lens| {
                            lens.iris.roundness = v.clamp(0.0, 1.0);
                        });
                    }
                });
            sl_stop_roundness.container.setFrame(CGRect::new(CGPoint::new(0.0, sy), CGSize::new(right_w, 34.0)));
            stop_pane.addSubview(&sl_stop_roundness.container);
            sy += 44.0;
            stop_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(right_w, sy)));
            stop_pane.setHidden(true);
            right_doc.addSubview(&stop_pane);

            let selected_idx = if initial_lens.surfaces.is_empty() { None } else { Some(0) };

            LensEditorInner {
                mtm,
                self_weak: weak.clone(),
                window: window.clone(),
                bg_view,
                root,
                top_strip,
                top_sep,
                preset_popup,
                name_label,
                name_field,
                view_3d_btn,
                import_btn,
                export_btn,
                save_btn,
                bench_box,
                bench_image_layer,
                telemetry_label,
                mid_sep,
                left_pane,
                stack_count_label,
                btn_up,
                btn_down,
                btn_dup,
                btn_del,
                stack_scroll,
                stack_doc,
                stack_rows: RefCell::new(Vec::new()),
                split_sep,
                right_scroll,
                right_doc,
                empty_label,
                refract_pane,
                refract_hdr,
                flat_check,
                sl_radius,
                sl_thickness,
                sl_semi_diam,
                sl_conic,
                sl_a4,
                glass_popup,
                apply_all_glass_btn,
                sl_glass_nd,
                sl_glass_vd,
                realistic_materials_check,
                field_pane,
                field_hdr,
                field_type_popup,
                sl_field_strength,
                sl_field_length,
                sl_field_radius,
                sl_field_softening,
                sl_field_off_x,
                sl_field_off_y,
                sl_field_spin,
                sl_field_charge,
                sl_field_param,
                field_extra_start_y,
                stop_pane,
                stop_hdr,
                sl_stop_semi_diam,
                sl_stop_spacing,
                sl_stop_blades,
                sl_stop_roundness,
                state: RefCell::new(EditorState {
                    lens: initial_lens,
                    f_stop: initial_f_stop,
                    realistic_materials: initial_realistic_materials,
                    selected_idx,
                    presets,
                    glass_catalog,
                    last_bench_key: None,
                }),
                on_event: Rc::new(on_event),
                _actions: RefCell::new(actions),
                _toggles: RefCell::new(toggles),
                _popups: RefCell::new(popups),
                _text_actions: RefCell::new(text_actions),
            }
        });

        let delegate = LensEditorDelegate::new(mtm, Rc::downgrade(&inner));
        window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        window.center();

        inner.layout_for_size(EDITOR_DEFAULT_W, EDITOR_DEFAULT_H);
        inner.rebuild_presets_popup();
        inner.refresh_all_views(true);

        Self { inner, _delegate: delegate }
    }

    /// Shows and focuses the Lens Lab Designer window alongside the main photo window.
    pub fn show(&self) {
        self.inner.window.makeKeyAndOrderFront(None);
    }

    /// Closes the floating Lens Lab Designer window (safe to call repeatedly; `setReleasedWhenClosed(false)`).
    pub fn close(&self) {
        self.inner.window.close();
    }

    /// Synchronizes the editor with an externally changed active lens, f-stop, material toggle, or preset library.
    pub fn sync_from_session(
        &self,
        lens: Option<&LensPrescription>,
        f_stop: f32,
        realistic_materials: bool,
        presets: Vec<LensPrescription>,
    ) {
        let mut needs_stack_rebuild = false;
        {
            let mut st = self.inner.state.borrow_mut();
            st.f_stop = f_stop;
            st.realistic_materials = realistic_materials;
            st.presets = presets;
            if let Some(incoming) = lens
                && (st.lens.geometry_hash() != incoming.geometry_hash() || st.lens.id != incoming.id)
            {
                needs_stack_rebuild = st.lens.surfaces.len() != incoming.surfaces.len();
                st.lens = incoming.clone();
                st.selected_idx = if st.lens.surfaces.is_empty() {
                    None
                } else {
                    Some(st.selected_idx.unwrap_or(0).min(st.lens.surfaces.len() - 1))
                };
            }
        }
        self.inner.rebuild_presets_popup();
        self.inner.refresh_all_views(needs_stack_rebuild);
    }
}

impl LensEditorInner {
    fn emit(&self, event: LensEditorEvent) {
        let cb = Rc::clone(&self.on_event);
        cb(event);
    }

    fn layout_for_size(&self, w: f64, h: f64) {
        self.bg_view.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));
        self.root.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));

        // Top control strip
        self.top_strip.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, TOP_BAR_H)));
        self.top_sep.setFrame(CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(w, 1.0)));

        let save_w = 106.0;
        let exp_w = 110.0;
        let imp_w = 110.0;
        let view3d_w = 76.0;
        let gap = 6.0;
        let save_x = w - PAD - save_w;
        let exp_x = save_x - gap - exp_w;
        let imp_x = exp_x - gap - imp_w;
        let view3d_x = imp_x - gap - view3d_w;
        self.save_btn.setFrame(CGRect::new(CGPoint::new(save_x, 12.0), CGSize::new(save_w, 24.0)));
        self.export_btn.setFrame(CGRect::new(CGPoint::new(exp_x, 12.0), CGSize::new(exp_w, 24.0)));
        self.import_btn.setFrame(CGRect::new(CGPoint::new(imp_x, 12.0), CGSize::new(imp_w, 24.0)));
        self.view_3d_btn.setFrame(CGRect::new(CGPoint::new(view3d_x, 12.0), CGSize::new(view3d_w, 24.0)));

        let name_lbl_x = PAD + 40.0 + 172.0 + 8.0;
        let name_x = name_lbl_x + 38.0;
        let name_w = (view3d_x - 10.0 - name_x).max(110.0);
        self.name_label.setFrame(CGRect::new(CGPoint::new(name_lbl_x, 16.0), CGSize::new(36.0, 16.0)));
        self.name_field.setFrame(CGRect::new(CGPoint::new(name_x, 13.0), CGSize::new(name_w, 22.0)));

        // Top optical bench cross-section + telemetry bar
        let bench_y = TOP_BAR_H + 12.0;
        let bench_w = (w - 2.0 * PAD).max(200.0);
        self.bench_box.setFrame(CGRect::new(CGPoint::new(PAD, bench_y), CGSize::new(bench_w, BENCH_H)));
        disable_ca_actions(|| {
            self.bench_image_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(bench_w, BENCH_H)));
        });

        let tele_y = bench_y + BENCH_H + 6.0;
        self.telemetry_label.setFrame(CGRect::new(CGPoint::new(PAD, tele_y), CGSize::new(bench_w, 16.0)));

        let mid_sep_y = tele_y + 22.0;
        self.mid_sep.setFrame(CGRect::new(CGPoint::new(PAD, mid_sep_y), CGSize::new(bench_w, 1.0)));

        // Bottom split area
        let split_y = mid_sep_y + 11.0;
        let split_h = (h - split_y - PAD).max(180.0);

        self.left_pane.setFrame(CGRect::new(CGPoint::new(PAD, split_y), CGSize::new(LEFT_COL_W, split_h)));
        let list_y = 78.0;
        let list_h = (split_h - list_y).max(100.0);
        self.stack_scroll.setFrame(CGRect::new(CGPoint::new(0.0, list_y), CGSize::new(LEFT_COL_W, list_h)));

        let sep_x = PAD + LEFT_COL_W + 12.0;
        self.split_sep.setFrame(CGRect::new(CGPoint::new(sep_x, split_y), CGSize::new(1.0, split_h)));

        let right_x = sep_x + 13.0;
        let right_w = (w - right_x - PAD).max(260.0);
        self.right_scroll.setFrame(CGRect::new(CGPoint::new(right_x, split_y), CGSize::new(right_w, split_h)));

        let inner_rw = (right_w - 14.0).max(240.0);
        self.empty_label.setFrame(CGRect::new(CGPoint::new(8.0, 80.0), CGSize::new(inner_rw - 16.0, 32.0)));

        // Reflow inspector widths
        self.refract_hdr.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new((inner_rw - 100.0).max(120.0), 18.0)));
        self.flat_check.setFrame(CGRect::new(CGPoint::new(inner_rw - 92.0, 0.0), CGSize::new(92.0, 18.0)));
        let apply_all_w = 86.0;
        let glass_y = self.glass_popup.frame().origin.y;
        self.glass_popup.setFrame(CGRect::new(
            CGPoint::new(102.0, glass_y),
            CGSize::new((inner_rw - 102.0 - apply_all_w - 6.0).max(110.0), 24.0),
        ));
        self.apply_all_glass_btn
            .setFrame(CGRect::new(CGPoint::new(inner_rw - apply_all_w, glass_y), CGSize::new(apply_all_w, 24.0)));
        for sl in [
            &self.sl_radius,
            &self.sl_thickness,
            &self.sl_semi_diam,
            &self.sl_conic,
            &self.sl_a4,
            &self.sl_glass_nd,
            &self.sl_glass_vd,
        ] {
            sl.set_width(inner_rw);
        }
        self.realistic_materials_check.setFrame(CGRect::new(
            CGPoint::new(0.0, self.realistic_materials_check.frame().origin.y),
            CGSize::new(inner_rw, 18.0),
        ));
        let rh = self.refract_pane.frame().size.height;
        self.refract_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, rh)));

        self.field_hdr.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, 18.0)));
        self.field_type_popup.setFrame(CGRect::new(
            CGPoint::new(96.0, self.field_type_popup.frame().origin.y),
            CGSize::new((inner_rw - 96.0).max(140.0), 24.0),
        ));
        for sl in [
            &self.sl_field_strength,
            &self.sl_field_length,
            &self.sl_field_radius,
            &self.sl_field_softening,
            &self.sl_field_off_x,
            &self.sl_field_off_y,
            &self.sl_field_spin,
            &self.sl_field_charge,
            &self.sl_field_param,
        ] {
            sl.set_width(inner_rw);
        }
        let fh = self.field_pane.frame().size.height;
        self.field_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, fh)));

        self.stop_hdr.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, 18.0)));
        for sl in [&self.sl_stop_semi_diam, &self.sl_stop_spacing, &self.sl_stop_blades, &self.sl_stop_roundness] {
            sl.set_width(inner_rw);
        }
        let sh = self.stop_pane.frame().size.height;
        self.stop_pane.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, sh)));

        let doc_h = rh.max(fh).max(sh).max(split_h);
        self.right_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_rw, doc_h)));
    }

    fn rebuild_presets_popup(&self) {
        let (titles, active_idx) = {
            let st = self.state.borrow();
            let mut titles = Vec::with_capacity(st.presets.len());
            for p in &st.presets {
                titles.push(format!("{} ({})", p.full_name, p.brand));
            }
            let sel = st.presets.iter().position(|p| p.id == st.lens.id);
            (titles, sel)
        };
        self.preset_popup.removeAllItems();
        let ns: Vec<Retained<NSString>> = titles.iter().map(|t| NSString::from_str(t)).collect();
        if !ns.is_empty() {
            self.preset_popup.addItemsWithTitles(&NSArray::from_retained_slice(&ns));
            if let Some(i) = active_idx {
                self.preset_popup.selectItemAtIndex(i as isize);
            }
        }
    }

    fn on_select_preset(&self, idx: isize) {
        let maybe_lens = {
            let mut st = self.state.borrow_mut();
            let Some(preset) = st.presets.get(idx as usize).cloned() else {
                return;
            };
            st.lens = preset.clone();
            st.selected_idx = if st.lens.surfaces.is_empty() { None } else { Some(0) };
            st.last_bench_key = None;
            preset
        };
        self.refresh_all_views(true);
        self.emit(LensEditorEvent::LiveEdit { lens: maybe_lens, is_live_drag: false });
    }

    fn on_rename_lens(&self, raw_name: &str) {
        let cleaned = raw_name.trim();
        if cleaned.is_empty() {
            return;
        }
        let lens = {
            let mut st = self.state.borrow_mut();
            st.lens.full_name = cleaned.to_string();
            st.lens.short_name = cleaned.chars().take(18).collect::<String>().to_uppercase();
            st.lens.id = make_lens_slug(cleaned);
            st.lens.brand = "CUSTOM".to_string();
            st.lens.clone()
        };
        self.emit(LensEditorEvent::LiveEdit { lens, is_live_drag: false });
    }

    fn sync_name_field_into_state(&self) {
        let raw = self.name_field.stringValue().to_string();
        let cleaned = raw.trim();
        if cleaned.is_empty() {
            return;
        }
        let mut st = self.state.borrow_mut();
        if st.lens.full_name != cleaned {
            st.lens.full_name = cleaned.to_string();
            st.lens.short_name = cleaned.chars().take(18).collect::<String>().to_uppercase();
            st.lens.id = make_lens_slug(cleaned);
            st.lens.brand = "CUSTOM".to_string();
        }
    }

    fn on_export_clicked(&self) {
        self.sync_name_field_into_state();
        let lens = self.state.borrow().lens.clone();
        self.emit(LensEditorEvent::ExportLens(lens));
    }

    fn on_save_clicked(&self) {
        self.sync_name_field_into_state();
        let lens = {
            let mut st = self.state.borrow_mut();
            st.lens.recompute_element_counts();
            ensure_distinct_custom_id(&mut st.lens);
            st.lens.clone()
        };
        self.name_field.setStringValue(&NSString::from_str(&lens.full_name));
        self.emit(LensEditorEvent::SaveToLibrary(lens));
    }

    fn select_custom_glass_popup_item(&self) {
        let custom_idx = self.state.borrow().glass_catalog.len() as isize;
        if self.glass_popup.indexOfSelectedItem() != custom_idx {
            self.glass_popup.selectItemAtIndex(custom_idx);
        }
    }

    fn on_select_row(&self, idx: usize) {
        {
            let mut st = self.state.borrow_mut();
            if idx < st.lens.surfaces.len() {
                st.selected_idx = Some(idx);
            }
        }
        self.refresh_selection_and_inspector();
    }

    fn on_select_glass_catalog(&self, idx: isize) {
        if idx < 0 {
            return;
        }
        let maybe_lens = {
            let mut st = self.state.borrow_mut();
            let Some(sel) = st.selected_idx else {
                return;
            };
            let Some(cat_glass) = st.glass_catalog.get(idx as usize).cloned() else {
                // Final "Custom Glass" entry selected; leave current custom glass intact.
                return;
            };
            if let Some(surf) = st.lens.surfaces.get_mut(sel) {
                surf.glass = cat_glass;
            }
            st.lens.recompute_element_counts();
            st.lens.clone()
        };
        self.refresh_bench_and_stack_labels();
        self.refresh_selection_and_inspector();
        self.emit(LensEditorEvent::LiveEdit { lens: maybe_lens, is_live_drag: false });
    }

    fn on_apply_glass_to_all(&self) {
        let maybe_lens = {
            let mut st = self.state.borrow_mut();
            let Some(sel) = st.selected_idx else {
                return;
            };
            let Some(glass) = st.lens.surfaces.get(sel).map(|s| s.glass.clone()) else {
                return;
            };
            if apply_glass_to_all_elements(&mut st.lens, &glass) == 0 {
                return;
            }
            st.lens.clone()
        };
        self.refresh_bench_and_stack_labels();
        self.refresh_selection_and_inspector();
        self.emit(LensEditorEvent::LiveEdit { lens: maybe_lens, is_live_drag: false });
    }

    fn on_toggle_realistic_materials(&self, enabled: bool) {
        self.state.borrow_mut().realistic_materials = enabled;
        self.emit(LensEditorEvent::ToggleRealisticMaterials(enabled));
    }

    fn on_select_field_type(&self, idx: isize) {
        let Some(&kind) = FieldKind::ALL.get(idx as usize) else {
            return;
        };
        let maybe_lens = {
            let mut st = self.state.borrow_mut();
            let Some(sel) = st.selected_idx else {
                return;
            };
            if let Some(surf) = st.lens.surfaces.get_mut(sel)
                && let SurfaceKind::Field(field) = &mut surf.kind
            {
                field.kind = kind;
                // Provide sensible physical defaults when switching optical field families.
                match kind {
                    FieldKind::GravitationalWell => {
                        field.spin = 0.0;
                        field.charge = 0.0;
                    }
                    FieldKind::KerrBlackHole => {
                        if field.spin.abs() < 1e-4 {
                            field.spin = 0.85;
                        }
                        field.charge = 0.0;
                    }
                    FieldKind::ChargedBlackHole => {
                        field.spin = 0.0;
                        if field.charge < 1e-4 {
                            field.charge = 0.85;
                        }
                    }
                    FieldKind::KerrNewmanBlackHole => {
                        if field.spin.abs() < 1e-4 {
                            field.spin = 0.70;
                        }
                        if field.charge < 1e-4 {
                            field.charge = 0.65;
                        }
                    }
                    FieldKind::ChromaticPrism if field.param == 0.0 => field.param = 90.0,
                    FieldKind::AcousticWave if field.param <= 0.05 || field.param > 5.0 => field.param = 0.7,
                    _ => {}
                }
            }
            st.lens.clone()
        };
        self.refresh_bench_and_stack_labels();
        self.refresh_selection_and_inspector();
        self.emit(LensEditorEvent::LiveEdit { lens: maybe_lens, is_live_drag: false });
    }

    fn mutate_structure(&self, f: impl FnOnce(&mut LensPrescription, Option<usize>) -> Option<usize>) {
        let lens = {
            let mut st = self.state.borrow_mut();
            let cur = st.selected_idx;
            let next_sel = f(&mut st.lens, cur);
            st.selected_idx = next_sel;
            st.lens.clone()
        };
        self.refresh_all_views(true);
        self.emit(LensEditorEvent::LiveEdit { lens, is_live_drag: false });
    }

    fn mutate_selected(&self, is_live_drag: bool, f: impl FnOnce(&mut OpticalSurface, &mut LensPrescription)) {
        let lens = {
            let mut st = self.state.borrow_mut();
            let Some(sel) = st.selected_idx else {
                return;
            };
            if sel >= st.lens.surfaces.len() {
                return;
            }
            let mut surf = st.lens.surfaces[sel].clone();
            f(&mut surf, &mut st.lens);
            st.lens.surfaces[sel] = surf;
            st.lens.recompute_element_counts();
            st.lens.clone()
        };
        self.refresh_bench_and_stack_labels();
        if !is_live_drag {
            self.refresh_selection_and_inspector();
        }
        self.emit(LensEditorEvent::LiveEdit { lens, is_live_drag });
    }

    fn refresh_all_views(&self, rebuild_stack: bool) {
        let full_name = self.state.borrow().lens.full_name.clone();
        if self.name_field.stringValue().to_string() != full_name {
            self.name_field.setStringValue(&NSString::from_str(&full_name));
        }
        if rebuild_stack {
            self.rebuild_stack_list();
        } else {
            self.update_stack_row_labels();
        }
        self.refresh_bench_diagram();
        self.refresh_selection_and_inspector();
    }

    fn refresh_bench_and_stack_labels(&self) {
        self.refresh_bench_diagram();
        self.update_stack_row_labels();
    }

    fn refresh_bench_diagram(&self) {
        let (lens, f_stop, skip) = {
            let mut st = self.state.borrow_mut();
            let key = (st.lens.geometry_hash(), (st.f_stop * 100.0).round() as i32);
            let skip = st.last_bench_key == Some(key);
            st.last_bench_key = Some(key);
            (st.lens.clone(), st.f_stop, skip)
        };

        let telemetry = format_optical_telemetry(&lens, f_stop);
        let tele_ns = NSString::from_str(&telemetry);
        self.telemetry_label.setStringValue(&tele_ns);
        self.telemetry_label.setToolTip(Some(&tele_ns));
        if skip {
            return;
        }

        // High-DPI 2× Retina cross-section showing glass, metamaterial, RK4 open-air fields, stop, and sensor.
        let rgba = render_mini_optics_card_rgba(&lens, f64::from(f_stop), 1800, 448);
        if let Some(cg) = rgba_to_cgimage(&rgba, 1800, 448) {
            disable_ca_actions(|| {
                unsafe { self.bench_image_layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
            });
        }
    }

    fn rebuild_stack_list(&self) {
        let (surfaces, selected_idx) = {
            let st = self.state.borrow();
            (st.lens.surfaces.clone(), st.selected_idx)
        };

        // Remove old row subviews cleanly before creating new ones.
        let old_rows: Vec<Retained<StackRowView>> = self.stack_rows.borrow_mut().drain(..).collect();
        for row in old_rows {
            row.removeFromSuperview();
        }

        let count_str =
            if surfaces.len() == 1 { "1 surface".to_string() } else { format!("{} surfaces", surfaces.len()) };
        self.stack_count_label.setStringValue(&NSString::from_str(&count_str));

        let row_w = LEFT_COL_W - 12.0;
        let mut new_rows = Vec::with_capacity(surfaces.len());
        let mut y = 4.0;
        // Obtain Weak<LensEditorInner> safely from window delegate so row clicks never create cycles.
        let weak_self = self.weak_self();

        for (i, surf) in surfaces.iter().enumerate() {
            let (tag, spec) = format_surface_row(i, surf);
            let tag_col = surface_tag_color(surf);
            let is_sel = selected_idx == Some(i);
            let w_cb = weak_self.clone();
            let row = StackRowView::new(
                self.mtm,
                CGRect::new(CGPoint::new(4.0, y), CGSize::new(row_w, STACK_ROW_H)),
                &tag,
                &tag_col,
                &spec,
                is_sel,
                move || {
                    if let Some(ed) = w_cb.upgrade() {
                        ed.on_select_row(i);
                    }
                },
            );
            self.stack_doc.addSubview(&row);
            new_rows.push(row);
            y += STACK_ROW_H + STACK_ROW_GAP;
        }

        let doc_h = (y + 6.0).max(self.stack_scroll.bounds().size.height);
        self.stack_doc.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(LEFT_COL_W, doc_h)));
        *self.stack_rows.borrow_mut() = new_rows;
    }

    fn update_stack_row_labels(&self) {
        let (surfaces, selected_idx) = {
            let st = self.state.borrow();
            (st.lens.surfaces.clone(), st.selected_idx)
        };
        let rows = self.stack_rows.borrow();
        if rows.len() != surfaces.len() {
            drop(rows);
            self.rebuild_stack_list();
            return;
        }
        for (i, (row, surf)) in rows.iter().zip(&surfaces).enumerate() {
            let (tag, spec) = format_surface_row(i, surf);
            let tag_col = surface_tag_color(surf);
            row.update_content(&tag, &tag_col, &spec);
            row.set_selected(selected_idx == Some(i));
        }
    }

    fn refresh_selection_and_inspector(&self) {
        let (selected_idx, surf_count, selected_surf, iris, glass_catalog, realistic_materials) = {
            let st = self.state.borrow();
            let surf = st.selected_idx.and_then(|i| st.lens.surfaces.get(i).cloned());
            (
                st.selected_idx,
                st.lens.surfaces.len(),
                surf,
                st.lens.iris,
                st.glass_catalog.clone(),
                st.realistic_materials,
            )
        };

        // Highlight selected row in stack list
        {
            let rows = self.stack_rows.borrow();
            for (i, row) in rows.iter().enumerate() {
                row.set_selected(selected_idx == Some(i));
            }
        }

        // Action button enable states
        let has_sel = selected_idx.is_some();
        self.btn_up.setEnabled(selected_idx.is_some_and(|i| i > 0));
        self.btn_down.setEnabled(selected_idx.is_some_and(|i| i + 1 < surf_count));
        self.btn_dup.setEnabled(has_sel);
        self.btn_del.setEnabled(has_sel);

        let (Some(idx), Some(surf)) = (selected_idx, selected_surf) else {
            self.empty_label.setHidden(false);
            self.refract_pane.setHidden(true);
            self.field_pane.setHidden(true);
            self.stop_pane.setHidden(true);
            return;
        };

        self.empty_label.setHidden(true);
        let num = idx + 1;

        match surf.kind {
            SurfaceKind::Refract { radius_mm, asphere } => {
                self.refract_pane.setHidden(false);
                self.field_pane.setHidden(true);
                self.stop_pane.setHidden(true);

                self.refract_hdr.setStringValue(&NSString::from_str(&format!("Refractive Surface #{num}")));
                let is_flat = radius_mm == 0.0 || !radius_mm.is_finite();
                let flat_state = if is_flat { NSControlStateValueOn } else { NSControlStateValueOff };
                self.flat_check.setState(flat_state);
                if is_flat {
                    self.sl_radius.set_value_with_text(0.0, "∞ (Flat)");
                } else {
                    self.sl_radius.set_value_with_text(radius_mm.clamp(-250.0, 250.0), &format!("{radius_mm:+.1} mm"));
                }

                self.sl_thickness.set_value(surf.thickness_mm.clamp(0.1, 80.0));
                self.sl_semi_diam.set_value(surf.semi_diameter_mm.clamp(2.0, 60.0));

                let terms = asphere.unwrap_or(AsphereTerms::default());
                self.sl_conic.set_value(terms.conic.clamp(-4.0, 4.0));
                self.sl_a4.set_value(terms.a4.clamp(-1e-4, 1e-4));

                let popup_idx =
                    matching_catalog_glass_index(&surf.glass, &glass_catalog).unwrap_or(glass_catalog.len()) as isize;
                if self.glass_popup.indexOfSelectedItem() != popup_idx {
                    self.glass_popup.selectItemAtIndex(popup_idx);
                }
                self.apply_all_glass_btn.setEnabled(!surf.glass.is_air());
                self.sl_glass_nd.set_value(surf.glass.n_d.clamp(-3.0, 5.0));
                self.sl_glass_vd.set_value(surf.glass.v_d.clamp(-100.0, 150.0));
                let rmat_state = if realistic_materials { NSControlStateValueOn } else { NSControlStateValueOff };
                if self.realistic_materials_check.state() != rmat_state {
                    self.realistic_materials_check.setState(rmat_state);
                }
            }
            SurfaceKind::Field(field) => {
                self.refract_pane.setHidden(true);
                self.field_pane.setHidden(false);
                self.stop_pane.setHidden(true);

                self.field_hdr.setStringValue(&NSString::from_str(&format!(
                    "Open-Air Optical Field #{num} · {}",
                    field.kind.display_name()
                )));
                let ft_idx = FieldKind::ALL.iter().position(|&k| k == field.kind).unwrap_or(0) as isize;
                if self.field_type_popup.indexOfSelectedItem() != ft_idx {
                    self.field_type_popup.selectItemAtIndex(ft_idx);
                }
                self.sl_field_strength.set_value(field.strength.clamp(-5.0, 5.0));
                self.sl_field_length.set_value(surf.thickness_mm.clamp(0.5, 60.0));
                self.sl_field_radius.set_value(surf.semi_diameter_mm.clamp(4.0, 60.0));
                self.sl_field_softening.set_value(field.softening_mm.clamp(0.2, 20.0));
                self.sl_field_off_x.set_value(field.offset_x_mm.clamp(-20.0, 20.0));
                self.sl_field_off_y.set_value(field.offset_y_mm.clamp(-20.0, 20.0));

                let mut fy = self.field_extra_start_y;
                let w_f = self.field_pane.frame().size.width;

                if field.kind.supports_spin() {
                    self.sl_field_spin.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(w_f, 34.0)));
                    self.sl_field_spin.set_enabled(true);
                    self.sl_field_spin.set_hidden(false);
                    self.sl_field_spin.set_value(field.spin.clamp(-1.0, 1.0));
                    fy += 38.0;
                } else {
                    self.sl_field_spin.set_hidden(true);
                }

                if field.kind.supports_charge() {
                    self.sl_field_charge.container.setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(w_f, 34.0)));
                    self.sl_field_charge.set_enabled(true);
                    self.sl_field_charge.set_hidden(false);
                    self.sl_field_charge.set_value(field.charge.clamp(0.0, 1.0));
                    fy += 38.0;
                } else {
                    self.sl_field_charge.set_hidden(true);
                }

                match field.kind {
                    FieldKind::KerrBlackHole | FieldKind::KerrNewmanBlackHole => {
                        self.sl_field_param
                            .container
                            .setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(w_f, 34.0)));
                        self.sl_field_param.reconfigure("Spin Axis Tilt (°)", 0.0, 360.0, fmt_prism_deg);
                        self.sl_field_param.set_enabled(true);
                        self.sl_field_param.set_hidden(false);
                        self.sl_field_param.set_value(field.param.rem_euclid(360.0));
                    }
                    FieldKind::ChromaticPrism => {
                        self.sl_field_param
                            .container
                            .setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(w_f, 34.0)));
                        self.sl_field_param.reconfigure("Prism Dispersion Angle (°)", 0.0, 360.0, fmt_prism_deg);
                        self.sl_field_param.set_enabled(true);
                        self.sl_field_param.set_hidden(false);
                        self.sl_field_param.set_value(field.param.clamp(0.0, 360.0));
                    }
                    FieldKind::AcousticWave => {
                        self.sl_field_param
                            .container
                            .setFrame(CGRect::new(CGPoint::new(0.0, fy), CGSize::new(w_f, 34.0)));
                        self.sl_field_param.reconfigure("Acoustic Wave Frequency", 0.1, 5.0, fmt_wave_freq);
                        self.sl_field_param.set_enabled(true);
                        self.sl_field_param.set_hidden(false);
                        self.sl_field_param.set_value(field.param.clamp(0.1, 5.0));
                    }
                    FieldKind::GravitationalWell
                    | FieldKind::ChargedBlackHole
                    | FieldKind::RadialGrin
                    | FieldKind::VortexTwist => {
                        self.sl_field_param.set_hidden(true);
                    }
                }
            }
            SurfaceKind::Stop => {
                self.refract_pane.setHidden(true);
                self.field_pane.setHidden(true);
                self.stop_pane.setHidden(false);

                self.stop_hdr.setStringValue(&NSString::from_str(&format!("Aperture Stop #{num}")));
                self.sl_stop_semi_diam.set_value(surf.semi_diameter_mm.clamp(2.0, 60.0));
                self.sl_stop_spacing.set_value(surf.thickness_mm.clamp(0.1, 60.0));
                self.sl_stop_blades.set_value(f64::from(iris.blades.clamp(3, 16)));
                self.sl_stop_roundness.set_value(iris.roundness.clamp(0.0, 1.0));
            }
        }
    }

    fn weak_self(&self) -> Weak<Self> {
        self.self_weak.clone()
    }
}

fn fmt_kerr_spin(v: f64) -> String {
    format!("a* = {v:+.2}")
}

fn fmt_rn_charge(v: f64) -> String {
    format!("q = {v:.2}")
}

fn fmt_prism_deg(v: f64) -> String {
    format!("{v:.0}°")
}

fn fmt_wave_freq(v: f64) -> String {
    format!("{v:.2} rad/mm")
}

#[cfg(test)]
mod tests {
    use eriscamera_optics::{
        einstein_grav_50, kerr_spin_50, reissner_charged_50, schwarzschild_quad_50, zeiss_planar_50,
    };

    use super::*;

    #[test]
    fn stack_manipulation_add_glass_surface_field_stop_and_recompute_counts() {
        let mut lens = zeiss_planar_50();
        let orig_len = lens.surfaces.len();
        let orig_elems = lens.elements;

        // 1. Insert complete 2-surface glass element after surface 0.
        let new_glass_idx = insert_glass_element(&mut lens, Some(0));
        assert_eq!(new_glass_idx, 1);
        assert_eq!(lens.surfaces.len(), orig_len + 2);
        assert!(!lens.surfaces[1].glass.is_air());
        assert!(lens.surfaces[2].glass.is_air());
        assert_eq!(lens.elements, orig_elems + 1);

        // 2. Insert open-air optical force field after surface 1.
        let field_idx = insert_optical_field(&mut lens, Some(1));
        assert_eq!(field_idx, 2);
        assert!(
            matches!(lens.surfaces[field_idx].kind, SurfaceKind::Field(f) if f.kind == FieldKind::GravitationalWell)
        );
        assert!(lens.primary_field().is_some());

        // 3. Insert single surface and aperture stop.
        let single_idx = insert_single_surface(&mut lens, Some(field_idx));
        assert_eq!(single_idx, 3);
        let stop_idx = insert_aperture_stop(&mut lens, Some(single_idx));
        assert_eq!(stop_idx, 4);
        assert!(matches!(lens.surfaces[stop_idx].kind, SurfaceKind::Stop));

        // 4. Move up / down & duplicate / delete preserve valid indices & element counts.
        let moved_up = move_surface_up(&mut lens, stop_idx);
        assert_eq!(moved_up, 3);
        assert!(matches!(lens.surfaces[3].kind, SurfaceKind::Stop));
        assert_eq!(move_surface_up(&mut lens, 0), 0);

        let moved_down = move_surface_down(&mut lens, moved_up);
        assert_eq!(moved_down, 4);
        assert!(matches!(lens.surfaces[4].kind, SurfaceKind::Stop));

        let dup_idx = duplicate_surface(&mut lens, moved_down).expect("duplicate stop");
        assert_eq!(dup_idx, 5);
        assert!(matches!(lens.surfaces[5].kind, SurfaceKind::Stop));

        let len_before_del = lens.surfaces.len();
        let next_sel = delete_surface(&mut lens, dup_idx);
        assert_eq!(lens.surfaces.len(), len_before_del - 1);
        assert_eq!(next_sel, Some(dup_idx));
    }

    #[test]
    fn custom_glass_mutation_and_empty_stack_delete_work_safely() {
        let mut lens = zeiss_planar_50();
        set_custom_glass_params(&mut lens.surfaces[0], -1.5, -12.0);
        assert!((lens.surfaces[0].glass.n_d - (-1.5)).abs() < 1e-9);
        assert!((lens.surfaces[0].glass.v_d - (-12.0)).abs() < 1e-9);
        assert!(lens.surfaces[0].glass.name.contains("Custom"));

        let (tag, spec) = format_surface_row(0, &lens.surfaces[0]);
        assert!(tag.contains("[Meta]"), "negative-index glass tag should be [Meta], got {tag}");
        assert!(spec.contains("Custom"), "spec should include custom glass name: {spec}");

        // Delete every surface cleanly down to empty without panicking.
        while !lens.surfaces.is_empty() {
            let _ = delete_surface(&mut lens, 0);
        }
        assert_eq!(lens.elements, 0);
        assert_eq!(lens.groups, 0);
        assert_eq!(delete_surface(&mut lens, 0), None);
        // Re-inserting into an empty stack succeeds cleanly.
        assert_eq!(insert_optical_field(&mut lens, None), 0);
        assert_eq!(lens.surfaces.len(), 1);
    }

    #[test]
    fn telemetry_and_slug_formatting_match_paraxial_and_fields() {
        let einstein = einstein_grav_50();
        let tele = format_optical_telemetry(&einstein, 1.4);
        assert!(tele.contains("EFL 50."), "expected ~50mm EFL in telemetry: {tele}");
        assert!(tele.contains("7E/6G"), "expected 7E/6G in telemetry: {tele}");
        assert!(tele.contains("1 Field"), "expected 1 Field in telemetry: {tele}");
        assert!(tele.contains("f/1.4"), "expected f/1.4 in telemetry: {tele}");
        assert!(tele.contains("Weight:"), "expected live Weight in telemetry: {tele}");
        assert!(tele.contains("kg"), "expected relativistic mass in Einstein telemetry: {tele}");

        // Changing glass to lighter aqueous/dairy media updates live telemetry weight immediately.
        let mut planar = zeiss_planar_50();
        let glass_mass_g = estimate_lens_mass(&planar).glass_mass_grams;
        let planar_tele = format_optical_telemetry(&planar, 1.4);
        assert!(planar_tele.contains("Weight:"), "planar_tele={planar_tele}");
        assert!(planar_tele.contains("glass") && planar_tele.contains("barrel"), "planar_tele={planar_tele}");

        let updated = apply_glass_to_all_elements(&mut planar, &Glass::liquid_cheddar());
        assert_eq!(updated, 7, "all 7 non-air glass surfaces should become Liquid Cheddar");
        assert!(planar.surfaces.iter().any(|s| s.glass.is_air()), "air gaps must stay air");
        assert!(
            planar.surfaces.iter().filter(|s| !s.glass.is_air()).all(|s| s.glass.name == "Liquid Cheddar"),
            "every glass element should now be Liquid Cheddar"
        );
        let cheddar_mass_g = estimate_lens_mass(&planar).glass_mass_grams;
        assert!(cheddar_mass_g < glass_mass_g * 0.5, "cheddar={cheddar_mass_g}g vs glass={glass_mass_g}g");
        let cheddar_tele = format_optical_telemetry(&planar, 1.4);
        assert_ne!(planar_tele, cheddar_tele);

        // Pure 40-BH Singulux reports relativistic mass + 0 g glass.
        let bh_tele = format_optical_telemetry(&schwarzschild_quad_50(), 2.8);
        assert!(
            bh_tele.contains("40 Fields") && bh_tele.contains("Weight:") && bh_tele.contains("0 g glass"),
            "bh_tele={bh_tele}"
        );

        // Kerr & Reissner-Nordström stack rows display spin a* and charge q clearly.
        let kerr = kerr_spin_50();
        let kerr_field_surf = kerr.surfaces.iter().find(|s| matches!(s.kind, SurfaceKind::Field(_))).unwrap();
        let (k_tag, k_spec) = format_surface_row(0, kerr_field_surf);
        assert!(k_tag.contains("Kerr BH") && k_spec.contains("a*=+0.95"), "k_tag={k_tag} k_spec={k_spec}");

        let rn = reissner_charged_50();
        let rn_field_surf = rn.surfaces.iter().find(|s| matches!(s.kind, SurfaceKind::Field(_))).unwrap();
        let (r_tag, r_spec) = format_surface_row(0, rn_field_surf);
        assert!(r_tag.contains("RN BH") && r_spec.contains("q=0.92"), "r_tag={r_tag} r_spec={r_spec}");

        assert_eq!(make_lens_slug("My Gravitational 50mm!"), "my-gravitational-50mm");
        assert_eq!(make_lens_slug("   "), "custom-lens");

        let mut dup_builtin = einstein.clone();
        ensure_distinct_custom_id(&mut dup_builtin);
        assert_eq!(dup_builtin.id, "einstein-grav-50-lab");
        assert!(dup_builtin.full_name.ends_with("(Lab)"));
    }
}
