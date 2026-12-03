//! Native macOS floating orbitable 3D Lens Viewer window (`NSWindow`, 720×520 pt default,
//! min 480×360 pt, resizable, dark optical bench styling matching Lens Lab).
//!
//! Hosts an interactive [`Orbit3dCanvasView`] that renders the active lens in 2× Retina 3D via a
//! pluggable renderer closure, with left-click drag orbiting (`yaw` & `pitch`), double-click Iso
//! reset, live angle readout pill, Cutaway / 3D Rays toggles, view presets (`Iso View`, `Side (2D)`,
//! `Front`), and one-click `Export 3D PNG…`.

use std::cell::{Cell, OnceCell, RefCell};
use std::rc::{Rc, Weak};

use block2::StackBlock;
use eriscamera_optics::{LensPrescription, SurfaceKind, estimate_lens_mass};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSAppearanceCustomization, NSBackingStoreType, NSBox, NSButton, NSColor, NSControlSize, NSControlStateValueOff,
    NSControlStateValueOn, NSCursor, NSEvent, NSResponder, NSTextAlignment, NSTextField, NSTrackingArea,
    NSTrackingAreaOptions, NSView, NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
    NSVisualEffectView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSNotification, NSObject, NSObjectProtocol, NSPoint, NSString};
use objc2_quartz_core::CALayer;

use crate::gui::controls::{
    Action, FlippedView, ToggleAction, make_checkbox, make_push_button, make_semantic_label, make_separator,
};
use crate::theme::{
    BENCH_BG, cf_as_any_object, cg_color, color_accent, color_label, color_separator, disable_ca_actions, font_digits,
    font_ui, format_f_stop, ns_color, rgba_to_cgimage, weight_medium, weight_semibold,
};

/// Callback rendering the active lens into a tightly packed straight RGBA8 buffer (`width * height * 4`)
/// for `(lens, f_stop, width, height, yaw_deg, pitch_deg, cutaway, show_rays)`.
pub type Render3dFn = Rc<dyn Fn(&LensPrescription, f64, u32, u32, f32, f32, bool, bool) -> Vec<u8>>;

const VIEWER_DEFAULT_W: f64 = 720.0;
const VIEWER_DEFAULT_H: f64 = 520.0;
const VIEWER_MIN_W: f64 = 480.0;
const VIEWER_MIN_H: f64 = 360.0;
const TOP_BAR_H: f64 = 42.0;
const BOTTOM_BAR_H: f64 = 44.0;
const PILL_MARGIN: f64 = 12.0;
const PILL_H: f64 = 26.0;

/// Classic isometric camera yaw angle (degrees).
pub const ISO_YAW_DEG: f32 = -34.0;
/// Classic isometric camera pitch angle (degrees).
pub const ISO_PITCH_DEG: f32 = 22.0;
/// Pure 2D side-profile camera yaw angle (degrees).
pub const SIDE_YAW_DEG: f32 = 0.0;
/// Pure 2D side-profile camera pitch angle (degrees).
pub const SIDE_PITCH_DEG: f32 = 0.0;
/// Front-on optical axis camera yaw angle (degrees).
pub const FRONT_YAW_DEG: f32 = -90.0;
/// Front-on optical axis camera pitch angle (degrees).
pub const FRONT_PITCH_DEG: f32 = 0.0;

const ORBIT_YAW_PER_PT: f32 = 0.55;
const ORBIT_PITCH_PER_PT: f32 = 0.45;
const PITCH_MIN_DEG: f32 = -85.0;
const PITCH_MAX_DEG: f32 = 85.0;

// ---------------------------------------------------------------------------
// Pure-Rust testable orbit camera state & optical summary formatting
// ---------------------------------------------------------------------------

/// Interactive 3D turntable camera orientation and visualization toggles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCameraState {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub cutaway: bool,
    pub show_rays: bool,
}

impl Default for OrbitCameraState {
    fn default() -> Self {
        Self { yaw_deg: ISO_YAW_DEG, pitch_deg: ISO_PITCH_DEG, cutaway: true, show_rays: true }
    }
}

impl OrbitCameraState {
    /// Applies a mouse drag delta `(dx_pt, dy_pt)` in flipped view points, wrapping yaw into
    /// `(-180°, +180°]` and clamping pitch strictly to `[-85°, +85°]`.
    pub fn apply_drag(&mut self, dx_pt: f32, dy_pt: f32) {
        if dx_pt.is_finite() {
            self.yaw_deg = wrap_angle_deg(self.yaw_deg + dx_pt * ORBIT_YAW_PER_PT);
        }
        if dy_pt.is_finite() {
            self.pitch_deg = (self.pitch_deg + dy_pt * ORBIT_PITCH_PER_PT).clamp(PITCH_MIN_DEG, PITCH_MAX_DEG);
        }
    }

    /// Resets camera orientation to the classic isometric view (`yaw = -34°, pitch = +22°`).
    pub fn reset_iso(&mut self) {
        self.yaw_deg = ISO_YAW_DEG;
        self.pitch_deg = ISO_PITCH_DEG;
    }

    /// Snaps camera orientation to pure 2D side cross-section (`yaw = 0°, pitch = 0°`).
    pub fn set_side_view(&mut self) {
        self.yaw_deg = SIDE_YAW_DEG;
        self.pitch_deg = SIDE_PITCH_DEG;
    }

    /// Snaps camera orientation to front-on optical entrance pupil view (`yaw = -90°, pitch = 0°`).
    pub fn set_front_view(&mut self) {
        self.yaw_deg = FRONT_YAW_DEG;
        self.pitch_deg = FRONT_PITCH_DEG;
    }

    /// Formats the live bottom-left angle readout (e.g. `"Yaw -34° · Pitch 22°"`).
    pub fn format_angle_readout(&self) -> String {
        let yaw_i = self.yaw_deg.round() as i32;
        let pitch_i = self.pitch_deg.round() as i32;
        let yaw_clean = if yaw_i == -180 { 180 } else { yaw_i };
        format!("Yaw {yaw_clean}° · Pitch {pitch_i}°")
    }
}

#[inline]
fn wrap_angle_deg(deg: f32) -> f32 {
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a <= -180.0 {
        a += 360.0;
    }
    a
}

/// Formats the header lens title + optical summary readout
/// (e.g. `"Schwarzschild Quadruplet 50mm f/2.0 · 0E · 8 Black Holes · EFL 50.0mm"`).
pub fn format_viewer_summary(lens: &LensPrescription, f_stop: f32) -> String {
    let p = lens.analyze_paraxial();
    let grav_count =
        lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole())).count();
    let field_count = lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(_))).count();

    let elem_summary = if lens.elements == 0 && grav_count > 0 {
        let word = if grav_count == 1 { "Black Hole" } else { "Black Holes" };
        format!("0E · {grav_count} {word}")
    } else if lens.elements == 0 && field_count > 0 {
        let word = if field_count == 1 { "Optical Field" } else { "Optical Fields" };
        format!("0E · {field_count} {word}")
    } else if field_count > 0 {
        let word = if field_count == 1 { "Field" } else { "Fields" };
        format!("{}E/{}G · {} {word}", lens.elements, lens.groups, field_count)
    } else {
        format!("{}E/{}G", lens.elements, lens.groups)
    };

    let mass = estimate_lens_mass(lens);
    format!(
        "{} · {} · {} · EFL {:.1}mm · {}",
        lens.full_name,
        elem_summary,
        format_f_stop(f_stop),
        p.efl_mm,
        mass.format_compact(),
    )
}

// ---------------------------------------------------------------------------
// Frosted pass-through HUD pill & interactive Orbit3dCanvasView
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Orbit3dPillIvars {
    corner_radius: Cell<f64>,
}

define_class!(
    /// Pass-through frosted `NSVisualEffectView` capsule overlaid on the 3D optical bench so drags
    /// starting over the hint/angle pill still smoothly orbit the 3D lens.
    #[unsafe(super(NSVisualEffectView, NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraOrbit3dPillView"]
    #[ivars = Orbit3dPillIvars]
    struct Orbit3dPillView;

    impl Orbit3dPillView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(hitTest:))]
        fn hit_test(&self, _point: NSPoint) -> *mut NSView {
            std::ptr::null_mut()
        }

        #[unsafe(method(viewDidChangeEffectiveAppearance))]
        fn view_did_change_effective_appearance(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeEffectiveAppearance] };
            self.apply_border();
        }
    }

    unsafe impl NSObjectProtocol for Orbit3dPillView {}
);

impl Orbit3dPillView {
    fn new(mtm: MainThreadMarker, frame: CGRect, corner_radius: f64) -> Retained<Self> {
        let ivars = Orbit3dPillIvars { corner_radius: Cell::new(corner_radius) };
        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setMaterial(NSVisualEffectMaterial::HUDWindow);
        this.setBlendingMode(NSVisualEffectBlendingMode::WithinWindow);
        this.setState(NSVisualEffectState::Active);
        this.setWantsLayer(true);
        this.apply_border();
        this
    }

    fn apply_border(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let radius = self.ivars().corner_radius.get();
        let appearance = self.effectiveAppearance();
        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                layer.setCornerRadius(radius);
                layer.setMasksToBounds(true);
                layer.setBorderWidth(0.75);
                layer.setBorderColor(Some(&color_separator().CGColor()));
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

#[derive(Default)]
pub struct Orbit3dCanvasIvars {
    image_layer: OnceCell<Retained<CALayer>>,
    hovered: Cell<bool>,
    dragging: Cell<bool>,
    last_pt: Cell<(f32, f32)>,
    on_drag: OnceCell<Rc<dyn Fn(f32, f32)>>,
    on_double_click: OnceCell<Rc<dyn Fn()>>,
    on_backing_changed: OnceCell<Rc<dyn Fn()>>,
}

define_class!(
    /// Interactive dark optical bench `NSView` displaying a 2× Retina 3D lens render with smooth
    /// left-drag orbiting, double-click Iso reset, and open/closed-hand drag cursors.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraOrbit3dCanvasView"]
    #[ivars = Orbit3dCanvasIvars]
    pub struct Orbit3dCanvasView;

    impl Orbit3dCanvasView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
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
            self.apply_bg();
        }

        #[unsafe(method(viewDidChangeEffectiveAppearance))]
        fn view_did_change_effective_appearance(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeEffectiveAppearance] };
            self.setNeedsDisplay(true);
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn view_did_change_backing_properties(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeBackingProperties] };
            if let Some(cb) = self.ivars().on_backing_changed.get().cloned() {
                cb();
            }
        }

        #[unsafe(method(mouseEntered:))]
        fn mouse_entered(&self, _event: &NSEvent) {
            self.ivars().hovered.set(true);
            if !self.ivars().dragging.get() {
                NSCursor::openHandCursor().set();
            }
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _event: &NSEvent) {
            self.ivars().hovered.set(false);
            if !self.ivars().dragging.get() {
                NSCursor::arrowCursor().set();
            }
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            if let Some(win) = self.window() {
                win.makeFirstResponder(Some(self));
            }
            if event.clickCount() >= 2 {
                self.ivars().dragging.set(false);
                if self.ivars().hovered.get() {
                    NSCursor::openHandCursor().set();
                }
                if let Some(cb) = self.ivars().on_double_click.get().cloned() {
                    cb();
                }
                return;
            }
            let pt = self.convertPoint_fromView(event.locationInWindow(), None);
            self.ivars().dragging.set(true);
            self.ivars().last_pt.set((pt.x as f32, pt.y as f32));
            NSCursor::closedHandCursor().set();
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            if !self.ivars().dragging.get() {
                return;
            }
            let pt = self.convertPoint_fromView(event.locationInWindow(), None);
            let cur = (pt.x as f32, pt.y as f32);
            let prev = self.ivars().last_pt.replace(cur);
            let dx = cur.0 - prev.0;
            let dy = cur.1 - prev.1;
            if (dx.abs() > 1e-4 || dy.abs() > 1e-4)
                && let Some(cb) = self.ivars().on_drag.get().cloned()
            {
                cb(dx, dy);
            }
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, _event: &NSEvent) {
            self.ivars().dragging.set(false);
            if self.ivars().hovered.get() {
                NSCursor::openHandCursor().set();
            } else {
                NSCursor::arrowCursor().set();
            }
        }
    }

    unsafe impl NSObjectProtocol for Orbit3dCanvasView {}
);

impl Orbit3dCanvasView {
    fn new(
        mtm: MainThreadMarker,
        frame: CGRect,
        on_drag: impl Fn(f32, f32) + 'static,
        on_double_click: impl Fn() + 'static,
        on_backing_changed: impl Fn() + 'static,
    ) -> Retained<Self> {
        let ivars = Orbit3dCanvasIvars::default();
        let _ = ivars.on_drag.set(Rc::new(on_drag) as Rc<dyn Fn(f32, f32)>);
        let _ = ivars.on_double_click.set(Rc::new(on_double_click) as Rc<dyn Fn()>);
        let _ = ivars.on_backing_changed.set(Rc::new(on_backing_changed) as Rc<dyn Fn()>);

        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);

        let image_layer = CALayer::layer();
        image_layer.setFrame(CGRect::new(CGPoint::ZERO, frame.size));
        image_layer.setContentsScale(2.0);
        if let Some(root_layer) = this.layer() {
            root_layer.addSublayer(&image_layer);
        }
        let _ = this.ivars().image_layer.set(image_layer);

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
        this.apply_bg();
        this
    }

    fn apply_bg(&self) {
        if let Some(layer) = self.layer() {
            disable_ca_actions(|| {
                layer.setBackgroundColor(Some(&cg_color(BENCH_BG)));
                layer.setMasksToBounds(true);
            });
        }
    }

    fn set_image_rgba(&self, rgba: &[u8], width_px: u32, height_px: u32, scale: f64) {
        let Some(layer) = self.ivars().image_layer.get() else {
            return;
        };
        let bounds = self.bounds();
        if let Some(cg) = rgba_to_cgimage(rgba, width_px, height_px) {
            disable_ca_actions(|| {
                layer.setFrame(CGRect::new(CGPoint::ZERO, bounds.size));
                layer.setContentsScale(scale);
                unsafe { layer.setContents(Some(cf_as_any_object(cg.as_ref()))) };
            });
        }
    }

    fn sync_layer_frame(&self, size: CGSize) {
        if let Some(layer) = self.ivars().image_layer.get() {
            disable_ca_actions(|| {
                layer.setFrame(CGRect::new(CGPoint::ZERO, size));
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Window Delegate & LensViewer3dWindow Controller
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RenderKey {
    geom_hash: u64,
    f_stop_centi: i32,
    w_px: u32,
    h_px: u32,
    yaw_deci: i32,
    pitch_deci: i32,
    cutaway: bool,
    show_rays: bool,
}

struct ViewerState {
    lens: LensPrescription,
    f_stop: f32,
    camera: OrbitCameraState,
    last_render_key: Option<RenderKey>,
}

#[derive(Default)]
pub struct LensViewer3dDelegateIvars {
    inner: OnceCell<Weak<LensViewer3dInner>>,
}

define_class!(
    /// Window delegate reflowing and re-rendering the 3D optical bench smoothly on window resize.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraLensViewer3dDelegate"]
    #[ivars = LensViewer3dDelegateIvars]
    pub struct LensViewer3dDelegate;

    unsafe impl NSObjectProtocol for LensViewer3dDelegate {}

    unsafe impl NSWindowDelegate for LensViewer3dDelegate {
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
                .unwrap_or(CGSize::new(VIEWER_DEFAULT_W, VIEWER_DEFAULT_H));
            if let Some(inner) = self.ivars().inner.get().and_then(Weak::upgrade) {
                inner.layout_for_size(sz.width.max(VIEWER_MIN_W), sz.height.max(VIEWER_MIN_H));
                inner.render_now(false);
            }
        }
    }
);

impl LensViewer3dDelegate {
    fn new(mtm: MainThreadMarker, inner: Weak<LensViewer3dInner>) -> Retained<Self> {
        let ivars = LensViewer3dDelegateIvars::default();
        let _ = ivars.inner.set(inner);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

struct LensViewer3dInner {
    window: Retained<NSWindow>,
    bg_view: Retained<NSVisualEffectView>,
    root: Retained<FlippedView>,

    // Top optical summary bar
    top_strip: Retained<NSVisualEffectView>,
    summary_label: Retained<NSTextField>,
    top_sep: Retained<NSBox>,

    // Interactive 2× Retina orbit canvas + frosted hint/angle overlay pill
    canvas_view: Retained<Orbit3dCanvasView>,
    hint_pill: Retained<Orbit3dPillView>,
    hint_label: Retained<NSTextField>,
    angle_label: Retained<NSTextField>,

    // Bottom control bar
    bottom_sep: Retained<NSBox>,
    bottom_strip: Retained<NSVisualEffectView>,
    cutaway_check: Retained<NSButton>,
    rays_check: Retained<NSButton>,
    btn_iso: Retained<NSButton>,
    btn_side: Retained<NSButton>,
    btn_front: Retained<NSButton>,
    btn_export: Retained<NSButton>,

    state: RefCell<ViewerState>,
    render_fn: Render3dFn,
    on_export_png: Rc<dyn Fn(f32, f32, bool, bool)>,

    _actions: Vec<Retained<Action>>,
    _toggles: Vec<Retained<ToggleAction>>,
}

/// Native macOS floating orbitable 3D Lens Viewer window.
pub struct LensViewer3dWindow {
    inner: Rc<LensViewer3dInner>,
    _delegate: Retained<LensViewer3dDelegate>,
}

impl LensViewer3dWindow {
    /// Creates a new floating 3D Lens Viewer window (hidden until [`Self::show`] is called).
    pub fn new(
        mtm: MainThreadMarker,
        lens: LensPrescription,
        f_stop: f32,
        render_fn: Render3dFn,
        on_export_png: impl Fn(f32, f32, bool, bool) + 'static,
    ) -> Self {
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        let rect = CGRect::new(CGPoint::ZERO, CGSize::new(VIEWER_DEFAULT_W, VIEWER_DEFAULT_H));
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                rect,
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        // Keep window alive across close/reopen cycles.
        unsafe { window.setReleasedWhenClosed(false) };
        window.setTitle(&NSString::from_str(&format!("3D Lens Viewer — {}", lens.short_name)));
        window.setContentMinSize(CGSize::new(VIEWER_MIN_W, VIEWER_MIN_H));

        let bg_view = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), rect);
        bg_view.setMaterial(NSVisualEffectMaterial::WindowBackground);
        bg_view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        bg_view.setState(NSVisualEffectState::FollowsWindowActiveState);
        window.setContentView(Some(&bg_view));

        let root = FlippedView::new(mtm, rect, None);
        bg_view.addSubview(&root);

        let on_export_rc: Rc<dyn Fn(f32, f32, bool, bool)> = Rc::new(on_export_png);

        let inner = Rc::new_cyclic(|weak: &Weak<LensViewer3dInner>| {
            let mut actions = Vec::new();
            let mut toggles = Vec::new();
            let camera = OrbitCameraState::default();

            // 1. Top Header Strip (Lens title + live optical summary)
            let top_strip = NSVisualEffectView::initWithFrame(
                NSVisualEffectView::alloc(mtm),
                CGRect::new(CGPoint::ZERO, CGSize::new(VIEWER_DEFAULT_W, TOP_BAR_H)),
            );
            top_strip.setMaterial(NSVisualEffectMaterial::HeaderView);
            top_strip.setBlendingMode(NSVisualEffectBlendingMode::WithinWindow);
            top_strip.setState(NSVisualEffectState::FollowsWindowActiveState);
            root.addSubview(&top_strip);

            let summary_text = format_viewer_summary(&lens, f_stop);
            let summary_tip = format!("Estimated Weight: {}", estimate_lens_mass(&lens).format_detailed());
            let summary_label = make_semantic_label(
                mtm,
                &summary_text,
                &font_digits(12.0, weight_semibold()),
                &color_label(),
                NSTextAlignment::Left,
            );
            summary_label.setToolTip(Some(&NSString::from_str(&summary_tip)));
            root.addSubview(&summary_label);

            let top_sep =
                make_separator(mtm, CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(VIEWER_DEFAULT_W, 1.0)));
            root.addSubview(&top_sep);

            // 2. Center Interactive 3D Optical Bench Canvas + Frosted Bottom-Left Instruction Pill
            let canvas_h = VIEWER_DEFAULT_H - TOP_BAR_H - BOTTOM_BAR_H;
            let w_drag = weak.clone();
            let w_dbl = weak.clone();
            let w_back = weak.clone();
            let canvas_view = Orbit3dCanvasView::new(
                mtm,
                CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(VIEWER_DEFAULT_W, canvas_h)),
                move |dx, dy| {
                    if let Some(v) = w_drag.upgrade() {
                        v.on_orbit_drag(dx, dy);
                    }
                },
                move || {
                    if let Some(v) = w_dbl.upgrade() {
                        v.on_reset_iso();
                    }
                },
                move || {
                    if let Some(v) = w_back.upgrade() {
                        v.render_now(true);
                    }
                },
            );
            root.addSubview(&canvas_view);

            let hint_pill =
                Orbit3dPillView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(388.0, PILL_H)), PILL_H * 0.5);
            let hint_label = make_semantic_label(
                mtm,
                "Drag to orbit 3D · Double-click to reset Iso",
                &font_ui(10.5, weight_medium()),
                &ns_color([1.0, 1.0, 1.0, 0.72]),
                NSTextAlignment::Left,
            );
            let angle_label = make_semantic_label(
                mtm,
                &camera.format_angle_readout(),
                &font_digits(10.5, weight_semibold()),
                &ns_color([1.0, 1.0, 1.0, 0.94]),
                NSTextAlignment::Right,
            );
            hint_pill.addSubview(&hint_label);
            hint_pill.addSubview(&angle_label);
            canvas_view.addSubview(&hint_pill);

            // 3. Bottom Control Bar (Cutaway, 3D Rays, Iso View, Side (2D), Front, Export 3D PNG…)
            let bottom_sep = make_separator(mtm, CGRect::ZERO);
            root.addSubview(&bottom_sep);

            let bottom_strip = NSVisualEffectView::initWithFrame(
                NSVisualEffectView::alloc(mtm),
                CGRect::new(CGPoint::ZERO, CGSize::new(VIEWER_DEFAULT_W, BOTTOM_BAR_H)),
            );
            bottom_strip.setMaterial(NSVisualEffectMaterial::HeaderView);
            bottom_strip.setBlendingMode(NSVisualEffectBlendingMode::WithinWindow);
            bottom_strip.setState(NSVisualEffectState::FollowsWindowActiveState);
            root.addSubview(&bottom_strip);

            let w_cut = weak.clone();
            let (cutaway_check, act_cut) =
                make_checkbox(mtm, CGRect::ZERO, "Cutaway", camera.cutaway, move |enabled| {
                    if let Some(v) = w_cut.upgrade() {
                        v.on_toggle_cutaway(enabled);
                    }
                });
            root.addSubview(&cutaway_check);
            toggles.push(act_cut);

            let w_rays = weak.clone();
            let (rays_check, act_rays) =
                make_checkbox(mtm, CGRect::ZERO, "3D Rays", camera.show_rays, move |enabled| {
                    if let Some(v) = w_rays.upgrade() {
                        v.on_toggle_rays(enabled);
                    }
                });
            root.addSubview(&rays_check);
            toggles.push(act_rays);

            let w_iso = weak.clone();
            let (btn_iso, act_iso) = make_push_button(mtm, CGRect::ZERO, "Iso View", NSControlSize::Small, move || {
                if let Some(v) = w_iso.upgrade() {
                    v.on_reset_iso();
                }
            });
            root.addSubview(&btn_iso);
            actions.push(act_iso);

            let w_side = weak.clone();
            let (btn_side, act_side) =
                make_push_button(mtm, CGRect::ZERO, "Side (2D)", NSControlSize::Small, move || {
                    if let Some(v) = w_side.upgrade() {
                        v.on_side_view();
                    }
                });
            root.addSubview(&btn_side);
            actions.push(act_side);

            let w_front = weak.clone();
            let (btn_front, act_front) =
                make_push_button(mtm, CGRect::ZERO, "Front", NSControlSize::Small, move || {
                    if let Some(v) = w_front.upgrade() {
                        v.on_front_view();
                    }
                });
            root.addSubview(&btn_front);
            actions.push(act_front);

            let w_exp = weak.clone();
            let (btn_export, act_exp) =
                make_push_button(mtm, CGRect::ZERO, "Export 3D PNG…", NSControlSize::Small, move || {
                    if let Some(v) = w_exp.upgrade() {
                        v.on_export_clicked();
                    }
                });
            btn_export.setBezelColor(Some(&color_accent()));
            btn_export.setContentTintColor(Some(&NSColor::whiteColor()));
            root.addSubview(&btn_export);
            actions.push(act_exp);

            LensViewer3dInner {
                window: window.clone(),
                bg_view,
                root,
                top_strip,
                summary_label,
                top_sep,
                canvas_view,
                hint_pill,
                hint_label,
                angle_label,
                bottom_sep,
                bottom_strip,
                cutaway_check,
                rays_check,
                btn_iso,
                btn_side,
                btn_front,
                btn_export,
                state: RefCell::new(ViewerState { lens, f_stop, camera, last_render_key: None }),
                render_fn,
                on_export_png: on_export_rc,
                _actions: actions,
                _toggles: toggles,
            }
        });

        let delegate = LensViewer3dDelegate::new(mtm, Rc::downgrade(&inner));
        window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        window.center();

        inner.layout_for_size(VIEWER_DEFAULT_W, VIEWER_DEFAULT_H);
        inner.sync_angle_label();

        Self { inner, _delegate: delegate }
    }

    /// Presents and focuses the floating 3D Lens Viewer window, ensuring its 3D render is up to date.
    pub fn show(&self) {
        self.inner.render_now(false);
        self.inner.window.makeKeyAndOrderFront(None);
    }

    /// Closes the floating 3D Lens Viewer window (safe to reopen; `setReleasedWhenClosed(false)`).
    pub fn close(&self) {
        self.inner.window.close();
    }

    /// Returns `true` while the floating 3D Lens Viewer window is open on screen.
    pub fn is_visible(&self) -> bool {
        self.inner.window.isVisible()
    }

    /// Returns a cloned snapshot of the lens prescription and f-stop currently displayed by the viewer.
    pub fn current_lens_and_f_stop(&self) -> (LensPrescription, f32) {
        let st = self.inner.state.borrow();
        (st.lens.clone(), st.f_stop)
    }

    /// Synchronizes the 3D viewer live whenever the user switches lenses, adjusts aperture,
    /// or edits surfaces/fields in Lens Lab.
    pub fn sync_lens(&self, lens: &LensPrescription, f_stop: f32) {
        let changed = {
            let mut st = self.inner.state.borrow_mut();
            let lens_changed = st.lens.geometry_hash() != lens.geometry_hash()
                || st.lens.full_name != lens.full_name
                || st.lens.id != lens.id;
            let stop_changed = (st.f_stop - f_stop).abs() > 1e-4;
            if lens_changed {
                st.lens = lens.clone();
            }
            if stop_changed {
                st.f_stop = f_stop;
            }
            if lens_changed || stop_changed {
                st.last_render_key = None;
            }
            lens_changed || stop_changed
        };

        if !changed {
            return;
        }

        self.inner.sync_header_labels();
        // Skip heavy 3D rasterization while hidden; `show()` will immediately render the latest lens.
        if self.is_visible() {
            self.inner.render_now(false);
        }
    }
}

impl LensViewer3dInner {
    fn layout_for_size(&self, w: f64, h: f64) {
        self.bg_view.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));
        self.root.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, h)));

        // Top summary strip
        self.top_strip.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(w, TOP_BAR_H)));
        self.summary_label.setFrame(CGRect::new(CGPoint::new(14.0, 12.0), CGSize::new((w - 28.0).max(120.0), 18.0)));
        self.top_sep.setFrame(CGRect::new(CGPoint::new(0.0, TOP_BAR_H), CGSize::new(w, 1.0)));

        // Center 3D orbit canvas
        let canvas_y = TOP_BAR_H + 1.0;
        let bottom_y = (h - BOTTOM_BAR_H).max(canvas_y + 80.0);
        let canvas_h = (bottom_y - 1.0 - canvas_y).max(80.0);
        self.canvas_view.setFrame(CGRect::new(CGPoint::new(0.0, canvas_y), CGSize::new(w, canvas_h)));
        self.canvas_view.sync_layer_frame(CGSize::new(w, canvas_h));

        // Subtle bottom-left instruction + live angle pill inside the canvas
        let hint_w: f64 = 236.0;
        let angle_w: f64 = 132.0;
        let pill_w = (12.0 + hint_w + 8.0 + angle_w + 12.0).min((w - 2.0 * PILL_MARGIN).max(200.0));
        let pill_y = (canvas_h - PILL_MARGIN - PILL_H).max(8.0);
        self.hint_pill.setFrame(CGRect::new(CGPoint::new(PILL_MARGIN, pill_y), CGSize::new(pill_w, PILL_H)));
        let avail_hint = (pill_w - 24.0 - angle_w - 8.0).max(60.0);
        self.hint_label.setFrame(CGRect::new(CGPoint::new(12.0, 5.5), CGSize::new(avail_hint, 15.0)));
        self.angle_label.setFrame(CGRect::new(CGPoint::new(pill_w - 12.0 - angle_w, 5.5), CGSize::new(angle_w, 15.0)));

        // Bottom control bar (fits cleanly even at MIN_W = 480 pt!)
        self.bottom_sep.setFrame(CGRect::new(CGPoint::new(0.0, bottom_y - 1.0), CGSize::new(w, 1.0)));
        self.bottom_strip.setFrame(CGRect::new(CGPoint::new(0.0, bottom_y), CGSize::new(w, BOTTOM_BAR_H)));

        let ctrl_y = bottom_y + 10.0;
        let pad = 10.0;
        let cut_w = 70.0;
        let rays_w = 68.0;
        self.cutaway_check.setFrame(CGRect::new(CGPoint::new(pad, ctrl_y + 2.0), CGSize::new(cut_w, 20.0)));
        self.rays_check.setFrame(CGRect::new(CGPoint::new(pad + cut_w + 4.0, ctrl_y + 2.0), CGSize::new(rays_w, 20.0)));

        let gap = 5.0;
        let exp_w = 106.0;
        let front_w = 48.0;
        let side_w = 66.0;
        let iso_w = 60.0;

        let exp_x = w - pad - exp_w;
        let front_x = exp_x - gap - front_w;
        let side_x = front_x - gap - side_w;
        let iso_x = side_x - gap - iso_w;

        self.btn_iso.setFrame(CGRect::new(CGPoint::new(iso_x, ctrl_y), CGSize::new(iso_w, 24.0)));
        self.btn_side.setFrame(CGRect::new(CGPoint::new(side_x, ctrl_y), CGSize::new(side_w, 24.0)));
        self.btn_front.setFrame(CGRect::new(CGPoint::new(front_x, ctrl_y), CGSize::new(front_w, 24.0)));
        self.btn_export.setFrame(CGRect::new(CGPoint::new(exp_x, ctrl_y), CGSize::new(exp_w, 24.0)));
    }

    fn sync_header_labels(&self) {
        let (title, summary, weight_tip) = {
            let st = self.state.borrow();
            (
                format!("3D Lens Viewer — {}", st.lens.short_name),
                format_viewer_summary(&st.lens, st.f_stop),
                format!("Estimated Weight: {}", estimate_lens_mass(&st.lens).format_detailed()),
            )
        };
        self.window.setTitle(&NSString::from_str(&title));
        self.summary_label.setStringValue(&NSString::from_str(&summary));
        self.summary_label.setToolTip(Some(&NSString::from_str(&weight_tip)));
    }

    fn sync_angle_label(&self) {
        let readout = self.state.borrow().camera.format_angle_readout();
        self.angle_label.setStringValue(&NSString::from_str(&readout));
    }

    fn sync_checkboxes(&self) {
        let cam = self.state.borrow().camera;
        self.cutaway_check.setState(if cam.cutaway { NSControlStateValueOn } else { NSControlStateValueOff });
        self.rays_check.setState(if cam.show_rays { NSControlStateValueOn } else { NSControlStateValueOff });
    }

    fn on_orbit_drag(&self, dx_pt: f32, dy_pt: f32) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.apply_drag(dx_pt, dy_pt);
        }
        self.sync_angle_label();
        self.render_now(false);
    }

    fn on_reset_iso(&self) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.reset_iso();
        }
        self.sync_angle_label();
        self.render_now(false);
    }

    fn on_side_view(&self) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.set_side_view();
        }
        self.sync_angle_label();
        self.render_now(false);
    }

    fn on_front_view(&self) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.set_front_view();
        }
        self.sync_angle_label();
        self.render_now(false);
    }

    fn on_toggle_cutaway(&self, enabled: bool) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.cutaway = enabled;
        }
        self.sync_checkboxes();
        self.render_now(false);
    }

    fn on_toggle_rays(&self, enabled: bool) {
        {
            let mut st = self.state.borrow_mut();
            st.camera.show_rays = enabled;
        }
        self.sync_checkboxes();
        self.render_now(false);
    }

    fn on_export_clicked(&self) {
        let cam = self.state.borrow().camera;
        let cb = Rc::clone(&self.on_export_png);
        cb(cam.yaw_deg, cam.pitch_deg, cam.cutaway, cam.show_rays);
    }

    fn render_now(&self, force: bool) {
        let scale = self.window.backingScaleFactor().clamp(1.0, 3.0);
        let sz = self.canvas_view.bounds().size;
        let w_px = (sz.width.max(128.0) * scale).round().clamp(128.0, 2880.0) as u32;
        let h_px = (sz.height.max(96.0) * scale).round().clamp(96.0, 2048.0) as u32;

        // Snapshot all inputs and drop RefCell borrow BEFORE invoking render_fn.
        let snapshot = {
            let mut st = self.state.borrow_mut();
            let key = RenderKey {
                geom_hash: st.lens.geometry_hash(),
                f_stop_centi: (st.f_stop * 100.0).round() as i32,
                w_px,
                h_px,
                yaw_deci: (st.camera.yaw_deg * 10.0).round() as i32,
                pitch_deci: (st.camera.pitch_deg * 10.0).round() as i32,
                cutaway: st.camera.cutaway,
                show_rays: st.camera.show_rays,
            };
            if !force && st.last_render_key == Some(key) {
                None
            } else {
                st.last_render_key = Some(key);
                Some((st.lens.clone(), st.f_stop, st.camera))
            }
        };

        let Some((lens, f_stop, cam)) = snapshot else {
            return;
        };

        let render_fn = Rc::clone(&self.render_fn);
        let rgba =
            render_fn(&lens, f64::from(f_stop), w_px, h_px, cam.yaw_deg, cam.pitch_deg, cam.cutaway, cam.show_rays);
        if rgba.len() >= (w_px as usize) * (h_px as usize) * 4 {
            self.canvas_view.set_image_rgba(&rgba, w_px, h_px, scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use eriscamera_optics::{
        OpticalField, OpticalSurface, einstein_grav_50, kerr_spin_50, reissner_charged_50, singulux_50, zeiss_planar_50,
    };

    use super::*;

    #[test]
    fn orbit_camera_drag_clamps_pitch_wraps_yaw_and_presets_reset_cleanly() {
        let mut cam = OrbitCameraState::default();
        assert_eq!(cam.format_angle_readout(), "Yaw -34° · Pitch 22°");
        assert!(cam.cutaway);
        assert!(cam.show_rays);

        // Dragging right & down updates yaw (+0.55/pt) and pitch (+0.45/pt).
        cam.apply_drag(100.0, 40.0);
        assert!((cam.yaw_deg - 21.0).abs() < 1e-4);
        assert!((cam.pitch_deg - 40.0).abs() < 1e-4);
        assert_eq!(cam.format_angle_readout(), "Yaw 21° · Pitch 40°");

        // Extreme vertical drag clamps safely to [-85°, +85°].
        cam.apply_drag(0.0, 500.0);
        assert!((cam.pitch_deg - 85.0).abs() < 1e-4);
        cam.apply_drag(0.0, -1000.0);
        assert!((cam.pitch_deg - (-85.0)).abs() < 1e-4);

        // Multi-turn horizontal drag wraps cleanly into (-180°, +180°].
        cam.apply_drag(1000.0, 0.0);
        assert!(cam.yaw_deg > -180.0 && cam.yaw_deg <= 180.0);

        // Presets snap to exact expected angles.
        cam.set_side_view();
        assert_eq!(cam.format_angle_readout(), "Yaw 0° · Pitch 0°");

        cam.set_front_view();
        assert_eq!(cam.format_angle_readout(), "Yaw -90° · Pitch 0°");

        cam.reset_iso();
        assert_eq!(cam.format_angle_readout(), "Yaw -34° · Pitch 22°");
    }

    #[test]
    fn viewer_summary_formats_classic_hybrid_and_pure_black_hole_lenses() {
        let planar = format_viewer_summary(&zeiss_planar_50(), 1.4);
        assert!(planar.contains("7E/6G"), "planar={planar}");
        assert!(planar.contains("f/1.4"), "planar={planar}");
        assert!(planar.contains("EFL "), "planar={planar}");
        assert!(planar.ends_with(" g") || planar.ends_with(" kg"), "expected compact mass in planar={planar}");

        let einstein = format_viewer_summary(&einstein_grav_50(), 2.0);
        assert!(einstein.contains("7E/6G · 1 Field"), "einstein={einstein}");
        assert!(einstein.contains("kg"), "expected relativistic mass in einstein={einstein}");

        let mut bh = einstein_grav_50();
        bh.full_name = "Schwarzschild Quadruplet 50mm f/2.0".to_string();
        bh.surfaces =
            (0..8).map(|_| OpticalSurface::field(OpticalField::gravitational_well(1.5, 3.0), 4.0, 18.0)).collect();
        bh.recompute_element_counts();
        let bh_summary = format_viewer_summary(&bh, 2.0);
        assert!(bh_summary.contains("0E · 8 Black Holes"), "bh_summary={bh_summary}");
        assert!(bh_summary.contains("EFL "), "bh_summary={bh_summary}");
        assert!(bh_summary.contains("kg"), "expected relativistic mass in bh_summary={bh_summary}");

        let singulux_summary = format_viewer_summary(&singulux_50(), 2.8);
        assert!(singulux_summary.contains("0E · 40 Black Holes"), "singulux_summary={singulux_summary}");
        let kerr_summary = format_viewer_summary(&kerr_spin_50(), 1.4);
        assert!(kerr_summary.contains("a*=+0.95"), "kerr_summary={kerr_summary}");
        let rn_summary = format_viewer_summary(&reissner_charged_50(), 1.4);
        assert!(rn_summary.contains("q=0.92"), "rn_summary={rn_summary}");
    }
}
