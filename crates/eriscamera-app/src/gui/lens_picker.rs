//! Native macOS Visual Lens Library & Picker window (`NSWindow`, 980×700 pt default,
//! resizable, adaptive Light/Dark vibrancy, live category tabs & incremental search).
//!
//! Each gallery card displays three live visual tiers:
//! 1. **Live rendered preview of the current photograph** through that exact lens on Metal GPU,
//!    with a subtle top-right optical badge (`☢ ThO₂`, `APO / ED`, `KERR BH`, `RN BH`, `CHEESE`, etc.).
//! 2. **2× Retina ray-traced 2D optical cross-section cutaway** highlighting thoriated amber glass,
//!    fluorite/ED elements, aspheric profiles, black-hole rings, and aperture blades.
//! 3. **Lens name, tabular specs, weight, and optical signature note**.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use block2::StackBlock;
use eriscamera_optics::{LensCategory, LensPrescription, SurfaceKind, estimate_lens_mass};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAppearanceCustomization, NSBackingStoreType, NSBox, NSButton, NSControlSize, NSEvent, NSLineBreakMode,
    NSResponder, NSScrollView, NSSearchField, NSSegmentedControl, NSTextAlignment, NSTextField, NSTrackingArea,
    NSTrackingAreaOptions, NSView, NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
    NSVisualEffectView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSNotification, NSObject, NSObjectProtocol, NSString, ns_string};
use objc2_quartz_core::{CALayer, kCAGravityResizeAspect, kCAGravityResizeAspectFill};

use crate::gui::controls::{
    Action, FlippedView, SegmentedAction, TextFieldAction, make_push_button, make_segmented_labels,
    make_semantic_label, make_separator,
};
use crate::theme::{
    BENCH_BG, CANVAS_BG, Rgba, cf_as_any_object, cg_color, color_accent, color_label, color_secondary_label,
    color_tertiary_label, disable_ca_actions, font_digits, font_ui, format_f_stop, ns_color, rgba_to_cgimage,
    weight_medium, weight_regular, weight_semibold,
};

const PICKER_DEFAULT_W: f64 = 980.0;
const PICKER_DEFAULT_H: f64 = 700.0;
const PICKER_MIN_W: f64 = 680.0;
const PICKER_MIN_H: f64 = 480.0;
const TOP_BAR_H: f64 = 52.0;
const BOTTOM_BAR_H: f64 = 32.0;
const GRID_PAD: f64 = 16.0;
const GRID_GAP: f64 = 14.0;
const CARD_MIN_W: f64 = 276.0;
const CARD_MAX_W: f64 = 340.0;
const CARD_H: f64 = 266.0;

/// Target Retina pixel size for each card's 2D optical bench cutaway.
pub const PICKER_CUTAWAY_PX_W: u32 = 552;
pub const PICKER_CUTAWAY_PX_H: u32 = 120;

/// Category filter tab in the Visual Lens Picker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LensPickerFilter {
    #[default]
    All,
    Classic,
    Vintage,
    UltraFast,
    ExoticLab,
    Custom,
}

impl LensPickerFilter {
    pub const ALL: [Self; 6] =
        [Self::All, Self::Classic, Self::Vintage, Self::UltraFast, Self::ExoticLab, Self::Custom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Classic => "Classic",
            Self::Vintage => "Vintage",
            Self::UltraFast => "Ultra-Fast",
            Self::ExoticLab => "Exotic Lab",
            Self::Custom => "Custom",
        }
    }

    pub const fn from_index(idx: isize) -> Self {
        match idx {
            1 => Self::Classic,
            2 => Self::Vintage,
            3 => Self::UltraFast,
            4 => Self::ExoticLab,
            5 => Self::Custom,
            _ => Self::All,
        }
    }

    pub const fn index(self) -> isize {
        match self {
            Self::All => 0,
            Self::Classic => 1,
            Self::Vintage => 2,
            Self::UltraFast => 3,
            Self::ExoticLab => 4,
            Self::Custom => 5,
        }
    }

    pub fn matches(self, category: Option<LensCategory>) -> bool {
        match self {
            Self::All => true,
            Self::Classic => matches!(category, None | Some(LensCategory::Classic)),
            Self::Vintage => matches!(category, Some(LensCategory::Vintage)),
            Self::UltraFast => matches!(category, Some(LensCategory::UltraFast)),
            Self::ExoticLab => matches!(category, Some(LensCategory::ExoticLab)),
            Self::Custom => matches!(category, Some(LensCategory::Custom)),
        }
    }
}

/// Stable cache key identifying a lens entry in the visual picker (`0` = Original / Native Bypass).
pub type PickerLensKey = u64;

/// Events emitted by [`LensPickerWindow`] to [`crate::gui::state::AppController`].
#[derive(Debug, Clone)]
pub enum LensPickerEvent {
    /// Single-click selects a lens live in the main viewport without closing the gallery.
    SelectLens(Option<String>),
    /// Double-click selects a lens and dismisses the gallery window.
    SelectAndClose(Option<String>),
    /// Opens the unified `.zmx` / `.dat` / `.txt` / `.erislens` lens importer dialog.
    ImportLens,
    /// Opens the Lens Lab optical designer for the currently active lens.
    OpenLensLab,
    /// Notifies controller that the gallery window closed so background thumbnail jobs can abort.
    Closed,
}

/// Rich catalog entry displayed as a visual gallery card inside [`LensPickerWindow`].
#[derive(Debug, Clone)]
pub struct LensPickerEntry {
    /// `None` for the Original / Native Bypass card, `Some(lens_id)` for an optical prescription.
    pub lens_id: Option<String>,
    /// Deterministic geometry hash (`0` for Native Bypass).
    pub cache_key: PickerLensKey,
    /// Full prescription when not bypass.
    pub lens: Option<LensPrescription>,
    /// Inferred browsing category (`None` for Native Bypass).
    pub category: Option<LensCategory>,
    /// Display title (e.g. `"Kodak Aero-Ektar 178mm f/2.5 (ThO₂)"`).
    pub title: String,
    /// Short top-right pill badge (e.g. `"☢ ThO₂"`, `"KERR BH"`, `"CHEESE"`, `"APO / ED"`).
    pub badge: Option<String>,
    /// Accent color for the badge pill background `[r, g, b, a]`.
    pub badge_rgba: Rgba,
    /// Tabular numeric specs line (e.g. `"7E/5G · 178mm · f/2.5 · 1.54 kg"`).
    pub specs_line: String,
    /// Concise single-line optical character description.
    pub note_line: String,
    /// Lowercased searchable text covering name, brand, formula, glasses, and optical character.
    pub search_haystack: String,
}

impl LensPickerEntry {
    /// Builds the Native / Bypass card entry.
    pub fn native_bypass() -> Self {
        Self {
            lens_id: None,
            cache_key: 0,
            lens: None,
            category: None,
            title: "Original · Native Bypass".to_string(),
            badge: Some("NATIVE".to_string()),
            badge_rgba: [0.24, 0.27, 0.34, 0.88],
            specs_line: "Unmodified Capture · Zero Optical Emulation".to_string(),
            note_line: "Compare your original photo directly against any simulated lens".to_string(),
            search_haystack: "original native bypass off none unmodified".to_string(),
        }
    }

    /// Builds a rich picker entry from any [`LensPrescription`].
    pub fn from_lens(lens: &LensPrescription, is_custom: bool) -> Self {
        let category = lens.infer_category(is_custom);
        let badge = if is_custom { Some("CUSTOM".to_string()) } else { lens.optical_badge().map(str::to_string) };
        let badge_rgba = badge_color_for(lens, is_custom);
        let specs_line = format_picker_specs_line(lens);
        let note_line = if lens.character.swirl_note.trim().is_empty() {
            lens.formula_note.clone()
        } else {
            lens.character.swirl_note.clone()
        };

        let mut haystack = format!(
            "{} {} {} {} {} {} {} {:.0}mm f/{:.2}",
            lens.full_name,
            lens.short_name,
            lens.brand,
            lens.id,
            lens.formula_note,
            lens.character.swirl_note,
            badge.as_deref().unwrap_or(""),
            lens.nominal_focal_mm,
            lens.max_aperture,
        );
        if lens.has_thoriated_glass() {
            haystack.push_str(" thorium radioactive thoriated tho2 amber");
        }
        if lens.has_cheese_glass() {
            haystack.push_str(" cheese cheddar mozzarella dairy");
        }
        if lens.has_fluorite_ed() {
            haystack.push_str(" fluorite caf2 ed ud apo apochromatic");
        }
        if lens.has_black_holes() {
            haystack.push_str(" black hole gravity einstein kerr reissner nordstrom schwarzschild");
        }
        for s in &lens.surfaces {
            if matches!(s.kind, SurfaceKind::Refract { .. }) && !s.glass.is_air() {
                haystack.push(' ');
                haystack.push_str(&s.glass.name);
            }
        }

        Self {
            lens_id: Some(lens.id.clone()),
            cache_key: lens.geometry_hash(),
            lens: Some(lens.clone()),
            category: Some(category),
            title: lens.full_name.clone(),
            badge,
            badge_rgba,
            specs_line,
            note_line,
            search_haystack: haystack.to_lowercase(),
        }
    }
}

fn badge_color_for(lens: &LensPrescription, is_custom: bool) -> Rgba {
    if is_custom {
        [0.36, 0.34, 0.88, 0.90]
    } else if lens.has_thoriated_glass() {
        [0.74, 0.52, 0.04, 0.94] // Luminous radioactive amber-gold pill
    } else if lens.has_cheese_glass() {
        [0.80, 0.48, 0.08, 0.92]
    } else if lens.has_black_holes() {
        [0.44, 0.24, 0.78, 0.92]
    } else if lens.has_fluorite_ed() {
        [0.08, 0.56, 0.44, 0.90]
    } else if lens.max_aperture <= 1.25 {
        [0.76, 0.24, 0.20, 0.90]
    } else {
        [0.14, 0.44, 0.72, 0.88]
    }
}

/// Formats the compact tabular optical spec line beneath a gallery card's title.
pub fn format_picker_specs_line(lens: &LensPrescription) -> String {
    let mass = estimate_lens_mass(lens);
    let fl = format!("{:.0}mm", lens.nominal_focal_mm);
    let f_str = format_f_stop(lens.max_aperture as f32);
    let bh_count =
        lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole())).count();
    let layout = if lens.elements == 0 && bh_count > 0 {
        format!("{bh_count} BH")
    } else {
        format!("{}E/{}G", lens.elements, lens.groups)
    };
    let weight = mass.format_compact();
    let weight_short = weight.split(" · ").next().unwrap_or(&weight);
    format!("{layout} · {fl} · {f_str} · {weight_short}")
}

/// Filters `entries` by active category tab and whitespace-tokenized search query.
pub fn filter_picker_entries<'a>(
    entries: &'a [LensPickerEntry],
    filter: LensPickerFilter,
    query: &str,
) -> Vec<&'a LensPickerEntry> {
    let tokens: Vec<String> = query.split_whitespace().map(|t| t.to_lowercase()).collect();
    entries
        .iter()
        .filter(|e| {
            if !filter.matches(e.category) {
                return false;
            }
            tokens.iter().all(|tok| e.search_haystack.contains(tok.as_str()))
        })
        .collect()
}

/// Computes responsive `(columns, card_width, total_doc_height)` for `viewport_width` and `count` cards.
pub fn compute_picker_grid_layout(viewport_width: f64, count: usize) -> (usize, f64, f64) {
    let usable = (viewport_width - 2.0 * GRID_PAD).max(CARD_MIN_W);
    let max_cols = (((usable + GRID_GAP) / (CARD_MIN_W + GRID_GAP)).floor() as usize).clamp(1, 5);
    let card_w =
        ((usable - GRID_GAP * (max_cols.saturating_sub(1) as f64)) / max_cols as f64).clamp(CARD_MIN_W, CARD_MAX_W);
    let rows = if count == 0 { 1 } else { count.div_ceil(max_cols) };
    let doc_h = GRID_PAD * 2.0 + rows as f64 * CARD_H + rows.saturating_sub(1) as f64 * GRID_GAP;
    (max_cols, card_w, doc_h)
}

// ---------------------------------------------------------------------------
// Native AppKit LensGalleryCardView
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct GalleryCardIvars {
    selected: Cell<bool>,
    hovered: Cell<bool>,
    pressed: Cell<bool>,
    cache_key: Cell<PickerLensKey>,
    preview_layer: OnceCell<Retained<CALayer>>,
    cutaway_layer: OnceCell<Retained<CALayer>>,
    on_click: OnceCell<Rc<dyn Fn(bool)>>,
}

define_class!(
    /// Rich native macOS lens gallery card displaying a live current-photo preview,
    /// 2D ray-traced cutaway, badge pill, name, specs, and optical signature note.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraLensGalleryCardView"]
    #[ivars = GalleryCardIvars]
    pub struct LensGalleryCardView;

    impl LensGalleryCardView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(wantsUpdateLayer))]
        fn wants_update_layer(&self) -> bool {
            true
        }

        #[unsafe(method(updateLayer))]
        fn update_layer(&self) {
            self.apply_card_appearance();
        }

        #[unsafe(method(viewDidChangeEffectiveAppearance))]
        fn view_did_change_effective_appearance(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeEffectiveAppearance] };
            self.setNeedsDisplay(true);
        }

        #[unsafe(method(mouseEntered:))]
        fn mouse_entered(&self, _event: &NSEvent) {
            self.ivars().hovered.set(true);
            self.setNeedsDisplay(true);
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _event: &NSEvent) {
            self.ivars().hovered.set(false);
            self.ivars().pressed.set(false);
            self.setNeedsDisplay(true);
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, _event: &NSEvent) {
            self.ivars().pressed.set(true);
            self.setNeedsDisplay(true);
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, event: &NSEvent) {
            let was_pressed = self.ivars().pressed.replace(false);
            self.setNeedsDisplay(true);
            if !was_pressed {
                return;
            }
            let pt = self.convertPoint_fromView(event.locationInWindow(), None);
            let b = self.bounds();
            let inside = pt.x >= b.origin.x
                && pt.x <= b.origin.x + b.size.width
                && pt.y >= b.origin.y
                && pt.y <= b.origin.y + b.size.height;
            if inside && let Some(cb) = self.ivars().on_click.get().cloned() {
                let is_double = event.clickCount() >= 2;
                cb(is_double);
            }
        }
    }

    unsafe impl NSObjectProtocol for LensGalleryCardView {}
);

impl LensGalleryCardView {
    pub fn new(
        mtm: MainThreadMarker,
        frame: CGRect,
        entry: &LensPickerEntry,
        selected: bool,
        on_click: impl Fn(bool) + 'static,
    ) -> Retained<Self> {
        let ivars = GalleryCardIvars::default();
        ivars.selected.set(selected);
        ivars.cache_key.set(entry.cache_key);
        let _ = ivars.on_click.set(Rc::new(on_click) as Rc<dyn Fn(bool)>);

        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);

        let pad = 10.0;
        let inner_w = (frame.size.width - 2.0 * pad).max(120.0);

        // 1. Top hero live photo preview box (136 pt tall, darkroom matte backdrop).
        let preview_h = 136.0;
        let preview_host = FlippedView::new(
            mtm,
            CGRect::new(CGPoint::new(pad, pad), CGSize::new(inner_w, preview_h)),
            Some(CANVAS_BG),
        );
        preview_host.setWantsLayer(true);
        let preview_layer = CALayer::layer();
        preview_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_w, preview_h)));
        preview_layer.setContentsScale(2.0);
        preview_layer.setContentsGravity(unsafe { kCAGravityResizeAspectFill });
        preview_layer.setMasksToBounds(true);
        if let Some(host_layer) = preview_host.layer() {
            disable_ca_actions(|| {
                host_layer.setCornerRadius(7.0);
                host_layer.setMasksToBounds(true);
                host_layer.setBorderWidth(0.75);
                host_layer.setBorderColor(Some(&cg_color([1.0, 1.0, 1.0, 0.10])));
                host_layer.addSublayer(&preview_layer);
            });
        }
        this.addSubview(&preview_host);

        // Optional top-right optical highlight badge overlaid cleanly on the preview corner.
        if let Some(badge_text) = &entry.badge {
            let badge_w = ((badge_text.chars().count() as f64) * 6.8 + 14.0).clamp(48.0, 96.0);
            let badge_h = 18.0;
            let badge_bg = FlippedView::new(
                mtm,
                CGRect::new(CGPoint::new(inner_w - badge_w - 6.0, 6.0), CGSize::new(badge_w, badge_h)),
                Some(entry.badge_rgba),
            );
            badge_bg.setWantsLayer(true);
            if let Some(bl) = badge_bg.layer() {
                disable_ca_actions(|| {
                    bl.setCornerRadius(5.0);
                    bl.setMasksToBounds(true);
                    bl.setBorderWidth(0.5);
                    bl.setBorderColor(Some(&cg_color([1.0, 1.0, 1.0, 0.24])));
                });
            }
            let badge_lbl = make_semantic_label(
                mtm,
                badge_text,
                &font_ui(9.5, weight_semibold()),
                &ns_color([1.0, 1.0, 1.0, 0.96]),
                NSTextAlignment::Center,
            );
            badge_lbl.setFrame(CGRect::new(CGPoint::new(0.0, 2.5), CGSize::new(badge_w, 13.0)));
            badge_bg.addSubview(&badge_lbl);
            preview_host.addSubview(&badge_bg);
        }

        // 2. Middle 2D ray-traced optical cutaway strip (60 pt tall, dark bench backdrop).
        let cut_y = pad + preview_h + 6.0;
        let cut_h = 60.0;
        let cut_host =
            FlippedView::new(mtm, CGRect::new(CGPoint::new(pad, cut_y), CGSize::new(inner_w, cut_h)), Some(BENCH_BG));
        cut_host.setWantsLayer(true);
        let cutaway_layer = CALayer::layer();
        cutaway_layer.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(inner_w, cut_h)));
        cutaway_layer.setContentsScale(2.0);
        cutaway_layer.setContentsGravity(unsafe { kCAGravityResizeAspect });
        cutaway_layer.setMasksToBounds(true);
        if let Some(hl) = cut_host.layer() {
            disable_ca_actions(|| {
                hl.setCornerRadius(6.0);
                hl.setMasksToBounds(true);
                hl.setBorderWidth(0.75);
                hl.setBorderColor(Some(&cg_color([1.0, 1.0, 1.0, 0.08])));
                hl.addSublayer(&cutaway_layer);
            });
        }
        if entry.lens.is_none() {
            let bypass_lbl = make_semantic_label(
                mtm,
                "Original Capture · No Optical Stack",
                &font_ui(10.5, weight_medium()),
                &ns_color([1.0, 1.0, 1.0, 0.45]),
                NSTextAlignment::Center,
            );
            bypass_lbl.setFrame(CGRect::new(CGPoint::new(6.0, 22.0), CGSize::new(inner_w - 12.0, 16.0)));
            cut_host.addSubview(&bypass_lbl);
        }
        this.addSubview(&cut_host);

        // 3. Bottom metadata footer: Name + Tabular Specs + Character Note.
        let text_y = cut_y + cut_h + 7.0;
        let title_lbl = make_semantic_label(
            mtm,
            &entry.title,
            &font_ui(12.5, weight_semibold()),
            &color_label(),
            NSTextAlignment::Left,
        );
        title_lbl.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        title_lbl.setFrame(CGRect::new(CGPoint::new(pad, text_y), CGSize::new(inner_w, 16.0)));
        this.addSubview(&title_lbl);

        let specs_lbl = make_semantic_label(
            mtm,
            &entry.specs_line,
            &font_digits(10.6, weight_medium()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        specs_lbl.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        specs_lbl.setFrame(CGRect::new(CGPoint::new(pad, text_y + 17.0), CGSize::new(inner_w, 14.0)));
        this.addSubview(&specs_lbl);

        let note_lbl = make_semantic_label(
            mtm,
            &entry.note_line,
            &font_ui(10.0, weight_regular()),
            &color_tertiary_label(),
            NSTextAlignment::Left,
        );
        note_lbl.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        note_lbl.setFrame(CGRect::new(CGPoint::new(pad, text_y + 32.0), CGSize::new(inner_w, 13.0)));
        this.addSubview(&note_lbl);

        let _ = this.ivars().preview_layer.set(preview_layer);
        let _ = this.ivars().cutaway_layer.set(cutaway_layer);

        // Tracking area for crisp hover elevation.
        let opts = NSTrackingAreaOptions::MouseEnteredAndExited
            | NSTrackingAreaOptions::ActiveInKeyWindow
            | NSTrackingAreaOptions::InVisibleRect;
        let area = unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                NSTrackingArea::alloc(),
                CGRect::ZERO,
                opts,
                Some(&this),
                None,
            )
        };
        this.addTrackingArea(&area);
        this.apply_card_appearance();
        this
    }

    pub fn cache_key(&self) -> PickerLensKey {
        self.ivars().cache_key.get()
    }

    pub fn set_selected(&self, selected: bool) {
        if self.ivars().selected.replace(selected) != selected {
            self.setNeedsDisplay(true);
            self.apply_card_appearance();
        }
    }

    pub fn set_preview_rgba(&self, w: u32, h: u32, rgba: &[u8]) {
        if let (Some(layer), Some(cg)) = (self.ivars().preview_layer.get(), rgba_to_cgimage(rgba, w, h)) {
            disable_ca_actions(|| {
                unsafe { layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
            });
        }
    }

    pub fn set_cutaway_rgba(&self, w: u32, h: u32, rgba: &[u8]) {
        if let (Some(layer), Some(cg)) = (self.ivars().cutaway_layer.get(), rgba_to_cgimage(rgba, w, h)) {
            disable_ca_actions(|| {
                unsafe { layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
            });
        }
    }

    fn apply_card_appearance(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let selected = self.ivars().selected.get();
        let hovered = self.ivars().hovered.get();
        let pressed = self.ivars().pressed.get();
        let appearance = self.effectiveAppearance();
        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                let accent = color_accent();
                let label = color_label();
                let bg = if selected {
                    accent.colorWithAlphaComponent(if pressed { 0.24 } else { 0.16 })
                } else if pressed {
                    label.colorWithAlphaComponent(0.11)
                } else if hovered {
                    label.colorWithAlphaComponent(0.085)
                } else {
                    label.colorWithAlphaComponent(0.042)
                };
                let border = if selected {
                    accent.colorWithAlphaComponent(0.92)
                } else if hovered {
                    label.colorWithAlphaComponent(0.24)
                } else {
                    label.colorWithAlphaComponent(0.11)
                };
                layer.setCornerRadius(11.0);
                layer.setMasksToBounds(true);
                layer.setBackgroundColor(Some(&bg.CGColor()));
                layer.setBorderWidth(if selected { 2.0 } else { 1.0 });
                layer.setBorderColor(Some(&border.CGColor()));
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

// ---------------------------------------------------------------------------
// Window Delegate & LensPickerWindow
// ---------------------------------------------------------------------------

#[derive(Default)]
struct PickerWindowDelegateIvars {
    inner: OnceCell<Weak<PickerInner>>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraLensPickerWindowDelegate"]
    #[ivars = PickerWindowDelegateIvars]
    struct PickerWindowDelegate;

    unsafe impl NSObjectProtocol for PickerWindowDelegate {}

    unsafe impl NSWindowDelegate for PickerWindowDelegate {
        #[unsafe(method(windowDidResize:))]
        fn window_did_resize(&self, _notification: &NSNotification) {
            if let Some(inner) = self.ivars().inner.get().and_then(Weak::upgrade) {
                inner.relayout();
            }
        }

        #[unsafe(method(windowWillClose:))]
        fn window_will_close(&self, _notification: &NSNotification) {
            if let Some(inner) = self.ivars().inner.get().and_then(Weak::upgrade) {
                (inner.on_event)(LensPickerEvent::Closed);
            }
        }
    }
);

impl PickerWindowDelegate {
    fn new(mtm: MainThreadMarker, inner: Weak<PickerInner>) -> Retained<Self> {
        let ivars = PickerWindowDelegateIvars::default();
        let _ = ivars.inner.set(inner);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

struct PickerMutableState {
    entries: Vec<LensPickerEntry>,
    active_lens_id: Option<String>,
    filter: LensPickerFilter,
    query: String,
    cards: Vec<(Option<String>, Retained<LensGalleryCardView>)>,
    /// Cached RGBA8 previews (`cache_key -> (w, h, rgba)`) applied immediately when cards rebuild.
    previews: HashMap<PickerLensKey, (u32, u32, Vec<u8>)>,
    /// Cached RGBA8 2D cutaways (`cache_key -> (w, h, rgba)`).
    cutaways: HashMap<PickerLensKey, (u32, u32, Vec<u8>)>,
    /// Fallback source thumbnail displayed on cards while their Metal preview renders.
    placeholder_preview: Option<(u32, u32, Vec<u8>)>,
}

struct PickerInner {
    mtm: MainThreadMarker,
    window: Retained<NSWindow>,
    top_bar: Retained<FlippedView>,
    top_sep: Retained<NSBox>,
    filter_seg: Retained<NSSegmentedControl>,
    search_field: Retained<NSSearchField>,
    import_btn: Retained<NSButton>,
    lab_btn: Retained<NSButton>,
    scroll_view: Retained<NSScrollView>,
    doc_view: Retained<FlippedView>,
    bottom_sep: Retained<NSBox>,
    bottom_bar: Retained<FlippedView>,
    status_label: Retained<NSTextField>,
    on_event: Rc<dyn Fn(LensPickerEvent)>,
    state: RefCell<PickerMutableState>,
    _actions: RefCell<Vec<Retained<Action>>>,
    _seg_action: OnceCell<Retained<SegmentedAction>>,
    _search_action: OnceCell<Retained<TextFieldAction>>,
}

impl PickerInner {
    fn relayout(&self) {
        let bounds = self
            .window
            .contentView()
            .map(|v| v.bounds().size)
            .unwrap_or(CGSize::new(PICKER_DEFAULT_W, PICKER_DEFAULT_H));
        let w = bounds.width.max(PICKER_MIN_W);
        let h = bounds.height.max(PICKER_MIN_H);

        self.top_bar.setFrame(CGRect::new(CGPoint::new(0.0, h - TOP_BAR_H), CGSize::new(w, TOP_BAR_H)));
        self.top_sep.setFrame(CGRect::new(CGPoint::new(0.0, h - TOP_BAR_H - 1.0), CGSize::new(w, 1.0)));

        // Top bar layout (flipped inside top_bar):
        let right_lab_w = 88.0;
        let right_imp_w = 138.0;
        let right_x_lab = w - GRID_PAD - right_lab_w;
        let right_x_imp = right_x_lab - 8.0 - right_imp_w;
        let seg_w = 398.0_f64.min((w - 2.0 * GRID_PAD - right_lab_w - right_imp_w - 140.0).max(280.0));
        let search_x = GRID_PAD + seg_w + 12.0;
        let search_w = (right_x_imp - 12.0 - search_x).max(110.0);

        self.filter_seg.setFrame(CGRect::new(CGPoint::new(GRID_PAD, 13.0), CGSize::new(seg_w, 26.0)));
        self.search_field.setFrame(CGRect::new(CGPoint::new(search_x, 14.0), CGSize::new(search_w, 24.0)));
        self.import_btn.setFrame(CGRect::new(CGPoint::new(right_x_imp, 14.0), CGSize::new(right_imp_w, 24.0)));
        self.lab_btn.setFrame(CGRect::new(CGPoint::new(right_x_lab, 14.0), CGSize::new(right_lab_w, 24.0)));

        let scroll_h = (h - TOP_BAR_H - BOTTOM_BAR_H - 2.0).max(120.0);
        self.scroll_view.setFrame(CGRect::new(CGPoint::new(0.0, BOTTOM_BAR_H + 1.0), CGSize::new(w, scroll_h)));
        self.bottom_sep.setFrame(CGRect::new(CGPoint::new(0.0, BOTTOM_BAR_H), CGSize::new(w, 1.0)));
        self.bottom_bar.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, BOTTOM_BAR_H)));
        self.status_label.setFrame(CGRect::new(CGPoint::new(GRID_PAD, 8.0), CGSize::new(w - 2.0 * GRID_PAD, 16.0)));

        self.rebuild_grid_cards();
    }

    fn rebuild_grid_cards(&self) {
        let clip_w = self.scroll_view.contentView().bounds().size.width.max(PICKER_MIN_W);
        let (filtered_entries, active_id, previews_snapshot, cutaways_snapshot, placeholder) = {
            let st = self.state.borrow();
            let filtered: Vec<LensPickerEntry> =
                filter_picker_entries(&st.entries, st.filter, &st.query).into_iter().cloned().collect();
            (
                filtered,
                st.active_lens_id.clone(),
                st.previews.clone(),
                st.cutaways.clone(),
                st.placeholder_preview.clone(),
            )
        };

        let (cols, card_w, doc_h) = compute_picker_grid_layout(clip_w, filtered_entries.len());
        let scroll_h = self.scroll_view.contentView().bounds().size.height;
        self.doc_view.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(clip_w, doc_h.max(scroll_h))));

        // Remove previous cards cleanly.
        {
            let mut st = self.state.borrow_mut();
            for (_, old_card) in st.cards.drain(..) {
                old_card.removeFromSuperview();
            }
        }

        // Center grid horizontally if extra space exists.
        let total_grid_w = cols as f64 * card_w + cols.saturating_sub(1) as f64 * GRID_GAP;
        let x_origin = ((clip_w - total_grid_w) * 0.5).max(GRID_PAD);

        let mut new_cards = Vec::with_capacity(filtered_entries.len());
        for (i, entry) in filtered_entries.iter().enumerate() {
            let col = i % cols;
            let row = i / cols;
            let x = x_origin + col as f64 * (card_w + GRID_GAP);
            let y = GRID_PAD + row as f64 * (CARD_H + GRID_GAP);
            let is_sel = entry.lens_id == active_id;
            let on_ev = Rc::clone(&self.on_event);
            let id_for_cb = entry.lens_id.clone();

            let card = LensGalleryCardView::new(
                self.mtm,
                CGRect::new(CGPoint::new(x, y), CGSize::new(card_w, CARD_H)),
                entry,
                is_sel,
                move |is_double| {
                    if is_double {
                        on_ev(LensPickerEvent::SelectAndClose(id_for_cb.clone()));
                    } else {
                        on_ev(LensPickerEvent::SelectLens(id_for_cb.clone()));
                    }
                },
            );

            if let Some((pw, ph, prgba)) = previews_snapshot.get(&entry.cache_key) {
                card.set_preview_rgba(*pw, *ph, prgba);
            } else if let Some((pw, ph, prgba)) = &placeholder {
                card.set_preview_rgba(*pw, *ph, prgba);
            }
            if let Some((cw, ch, crgba)) = cutaways_snapshot.get(&entry.cache_key) {
                card.set_cutaway_rgba(*cw, *ch, crgba);
            }

            self.doc_view.addSubview(&card);
            new_cards.push((entry.lens_id.clone(), card));
        }

        let total_count = self.state.borrow().entries.len();
        let shown_count = new_cards.len();
        self.state.borrow_mut().cards = new_cards;
        self.update_status_text(shown_count, total_count, None);
    }

    fn update_status_text(&self, shown: usize, total: usize, rendering_progress: Option<(usize, usize)>) {
        let msg = if let Some((done, batch_total)) = rendering_progress {
            format!("Showing {shown} of {total} lenses · Rendering live previews ({done}/{batch_total})…")
        } else {
            format!(
                "Showing {shown} of {total} lenses · Click any card to preview live · Double-click to select & close"
            )
        };
        self.status_label.setStringValue(&NSString::from_str(&msg));
    }
}

/// Reusable floating native macOS Visual Lens Picker window (`⌘L`).
pub struct LensPickerWindow {
    inner: Rc<PickerInner>,
    _delegate: Retained<PickerWindowDelegate>,
}

impl LensPickerWindow {
    pub fn new(mtm: MainThreadMarker, on_event: impl Fn(LensPickerEvent) + 'static) -> Self {
        let on_event: Rc<dyn Fn(LensPickerEvent)> = Rc::new(on_event);
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        let rect = CGRect::new(CGPoint::ZERO, CGSize::new(PICKER_DEFAULT_W, PICKER_DEFAULT_H));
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
        window.setTitle(ns_string!("Lens Library — ErisCamera"));
        window.setContentMinSize(CGSize::new(PICKER_MIN_W, PICKER_MIN_H));
        window.center();

        let root = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), rect);
        root.setMaterial(NSVisualEffectMaterial::UnderWindowBackground);
        root.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        root.setState(NSVisualEffectState::FollowsWindowActiveState);
        window.setContentView(Some(&root));

        let top_bar = FlippedView::new(
            mtm,
            CGRect::new(CGPoint::new(0.0, PICKER_DEFAULT_H - TOP_BAR_H), CGSize::new(PICKER_DEFAULT_W, TOP_BAR_H)),
            None,
        );
        root.addSubview(&top_bar);

        let top_sep = make_separator(
            mtm,
            CGRect::new(CGPoint::new(0.0, PICKER_DEFAULT_H - TOP_BAR_H - 1.0), CGSize::new(PICKER_DEFAULT_W, 1.0)),
        );
        root.addSubview(&top_sep);

        let labels: Vec<&str> = LensPickerFilter::ALL.iter().map(|f| f.label()).collect();
        let seg_inner_slot: Rc<OnceCell<Weak<PickerInner>>> = Rc::new(OnceCell::new());
        let seg_slot_cb = Rc::clone(&seg_inner_slot);
        let (filter_seg, seg_act) = make_segmented_labels(
            mtm,
            CGRect::new(CGPoint::new(GRID_PAD, 13.0), CGSize::new(398.0, 26.0)),
            &labels,
            NSControlSize::Regular,
            &font_ui(11.5, weight_medium()),
            move |idx| {
                if let Some(inn) = seg_slot_cb.get().and_then(Weak::upgrade) {
                    inn.state.borrow_mut().filter = LensPickerFilter::from_index(idx);
                    inn.rebuild_grid_cards();
                }
            },
        );
        filter_seg.setSelectedSegment(0);
        top_bar.addSubview(&filter_seg);

        let search_field = NSSearchField::initWithFrame(
            NSSearchField::alloc(mtm),
            CGRect::new(CGPoint::ZERO, CGSize::new(200.0, 24.0)),
        );
        search_field.setPlaceholderString(Some(ns_string!("Search lenses, thorium, cheese, f/0.7…")));
        search_field.setControlSize(NSControlSize::Regular);
        search_field.setSendsWholeSearchString(false);
        search_field.setSendsSearchStringImmediately(true);
        top_bar.addSubview(&search_field);

        let ev_imp = Rc::clone(&on_event);
        let (import_btn, imp_act) = make_push_button(
            mtm,
            CGRect::new(CGPoint::ZERO, CGSize::new(138.0, 24.0)),
            "Import .zmx / .dat…",
            NSControlSize::Small,
            move || ev_imp(LensPickerEvent::ImportLens),
        );
        top_bar.addSubview(&import_btn);

        let ev_lab = Rc::clone(&on_event);
        let (lab_btn, lab_act) = make_push_button(
            mtm,
            CGRect::new(CGPoint::ZERO, CGSize::new(88.0, 24.0)),
            "Lens Lab…",
            NSControlSize::Small,
            move || ev_lab(LensPickerEvent::OpenLensLab),
        );
        top_bar.addSubview(&lab_btn);

        let scroll_view = NSScrollView::initWithFrame(
            NSScrollView::alloc(mtm),
            CGRect::new(
                CGPoint::new(0.0, BOTTOM_BAR_H + 1.0),
                CGSize::new(PICKER_DEFAULT_W, PICKER_DEFAULT_H - TOP_BAR_H - BOTTOM_BAR_H - 2.0),
            ),
        );
        scroll_view.setDrawsBackground(false);
        scroll_view.setHasVerticalScroller(true);
        scroll_view.setHasHorizontalScroller(false);
        scroll_view.setAutohidesScrollers(true);
        let doc_view = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(PICKER_DEFAULT_W, 600.0)), None);
        scroll_view.setDocumentView(Some(&doc_view));
        root.addSubview(&scroll_view);

        let bottom_sep =
            make_separator(mtm, CGRect::new(CGPoint::new(0.0, BOTTOM_BAR_H), CGSize::new(PICKER_DEFAULT_W, 1.0)));
        root.addSubview(&bottom_sep);

        let bottom_bar =
            FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(PICKER_DEFAULT_W, BOTTOM_BAR_H)), None);
        root.addSubview(&bottom_bar);

        let status_label = make_semantic_label(
            mtm,
            "Lens Library",
            &font_digits(11.0, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        bottom_bar.addSubview(&status_label);

        let inner = Rc::new(PickerInner {
            mtm,
            window,
            top_bar,
            top_sep,
            filter_seg,
            search_field,
            import_btn,
            lab_btn,
            scroll_view,
            doc_view,
            bottom_sep,
            bottom_bar,
            status_label,
            on_event: Rc::clone(&on_event),
            state: RefCell::new(PickerMutableState {
                entries: Vec::new(),
                active_lens_id: None,
                filter: LensPickerFilter::All,
                query: String::new(),
                cards: Vec::new(),
                previews: HashMap::new(),
                cutaways: HashMap::new(),
                placeholder_preview: None,
            }),
            _actions: RefCell::new(Vec::new()),
            _seg_action: OnceCell::new(),
            _search_action: OnceCell::new(),
        });

        // Wire category segmented control slot & incremental NSSearchField.
        let _ = seg_inner_slot.set(Rc::downgrade(&inner));
        let _ = inner._seg_action.set(seg_act);

        let weak_search = Rc::downgrade(&inner);
        let search_act = TextFieldAction::new(mtm, move |text| {
            if let Some(inn) = weak_search.upgrade() {
                let changed = {
                    let mut st = inn.state.borrow_mut();
                    if st.query != text {
                        st.query = text;
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    inn.rebuild_grid_cards();
                }
            }
        });
        unsafe {
            let obj: &AnyObject = &search_act;
            inner.search_field.setTarget(Some(obj));
            inner.search_field.setAction(Some(sel!(committed:)));
        }
        let _ = inner._search_action.set(search_act);
        inner._actions.borrow_mut().extend([imp_act, lab_act]);

        let delegate = PickerWindowDelegate::new(mtm, Rc::downgrade(&inner));
        inner.window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        inner.relayout();

        Self { inner, _delegate: delegate }
    }

    /// Shows and focuses the Visual Lens Picker window.
    pub fn show(&self) {
        self.inner.window.makeKeyAndOrderFront(None);
    }

    /// Hides / closes the picker window safely without releasing it.
    pub fn close(&self) {
        self.inner.window.orderOut(None);
    }

    /// Returns `true` when the picker window is currently visible on screen.
    pub fn is_visible(&self) -> bool {
        self.inner.window.isVisible()
    }

    /// Replaces the full list of catalog + custom lenses and rebuilds the visual grid.
    pub fn set_entries(&self, entries: Vec<LensPickerEntry>, active_lens_id: Option<String>) {
        {
            let mut st = self.inner.state.borrow_mut();
            st.entries = entries;
            st.active_lens_id = active_lens_id;
        }
        self.inner.rebuild_grid_cards();
    }

    /// Updates only the active lens selection highlight without recreating any cards.
    pub fn set_active_lens(&self, active_lens_id: Option<String>) {
        let mut st = self.inner.state.borrow_mut();
        st.active_lens_id = active_lens_id.clone();
        for (card_id, card) in &st.cards {
            card.set_selected(*card_id == active_lens_id);
        }
    }

    /// Sets the downscaled source photo used as an instant placeholder before per-lens Metal previews finish.
    pub fn set_placeholder_preview(&self, w: u32, h: u32, rgba: Vec<u8>) {
        let mut st = self.inner.state.borrow_mut();
        for (_, card) in &st.cards {
            if !st.previews.contains_key(&card.cache_key()) {
                card.set_preview_rgba(w, h, &rgba);
            }
        }
        st.placeholder_preview = Some((w, h, rgba));
    }

    /// Clears cached per-lens photo previews (called when switching photos, focus, or realistic-materials).
    pub fn clear_previews(&self) {
        self.inner.state.borrow_mut().previews.clear();
    }

    /// Streams a rendered live photo preview thumbnail into the matching card and caches it.
    pub fn set_preview_image(&self, key: PickerLensKey, w: u32, h: u32, rgba: Vec<u8>) {
        let mut st = self.inner.state.borrow_mut();
        for (_, card) in &st.cards {
            if card.cache_key() == key {
                card.set_preview_rgba(w, h, &rgba);
            }
        }
        st.previews.insert(key, (w, h, rgba));
    }

    /// Streams a rendered 2D optical cutaway into the matching card and caches it.
    pub fn set_cutaway_image(&self, key: PickerLensKey, w: u32, h: u32, rgba: Vec<u8>) {
        let mut st = self.inner.state.borrow_mut();
        for (_, card) in &st.cards {
            if card.cache_key() == key {
                card.set_cutaway_rgba(w, h, &rgba);
            }
        }
        st.cutaways.insert(key, (w, h, rgba));
    }

    /// Updates the footer status bar with live progressive thumbnail rendering progress.
    pub fn set_render_progress(&self, progress: Option<(usize, usize)>) {
        let st = self.inner.state.borrow();
        let shown = st.cards.len();
        let total = st.entries.len();
        self.inner.update_status_text(shown, total, progress);
    }

    /// Switches category filter programmatically (e.g. to `Custom` right after importing a `.zmx`/`.dat` lens).
    pub fn set_filter(&self, filter: LensPickerFilter) {
        self.inner.filter_seg.setSelectedSegment(filter.index());
        self.inner.state.borrow_mut().filter = filter;
        self.inner.rebuild_grid_cards();
    }
}

#[cfg(test)]
mod tests {
    use eriscamera_optics::{all_catalog_lenses, fromagelux_85, singulux_50, zeiss_planar_50};

    use super::*;

    #[test]
    fn filter_and_search_match_categories_and_optical_keywords() {
        let mut entries = vec![LensPickerEntry::native_bypass()];
        for l in all_catalog_lenses() {
            entries.push(LensPickerEntry::from_lens(&l, false));
        }

        let all = filter_picker_entries(&entries, LensPickerFilter::All, "");
        assert_eq!(all.len(), entries.len());

        let cheese = filter_picker_entries(&entries, LensPickerFilter::All, "cheese");
        assert!(cheese.iter().any(|e| e.lens_id.as_deref() == Some(fromagelux_85().id.as_str())));

        let exotic = filter_picker_entries(&entries, LensPickerFilter::ExoticLab, "");
        assert!(exotic.iter().any(|e| e.lens_id.as_deref() == Some(singulux_50().id.as_str())));
        assert!(!exotic.iter().any(|e| e.lens_id.as_deref() == Some(zeiss_planar_50().id.as_str())));
    }

    #[test]
    fn grid_layout_reflows_responsively_across_window_widths() {
        let (c_narrow, w_narrow, h_narrow) = compute_picker_grid_layout(680.0, 20);
        let (c_default, w_default, h_default) = compute_picker_grid_layout(980.0, 20);
        let (c_wide, w_wide, _) = compute_picker_grid_layout(1440.0, 20);

        assert_eq!(c_narrow, 2);
        assert_eq!(c_default, 3);
        assert!(c_wide >= 4);
        assert!(w_narrow >= CARD_MIN_W && w_default >= CARD_MIN_W && w_wide >= CARD_MIN_W);
        assert!(h_narrow > h_default);
    }
}
