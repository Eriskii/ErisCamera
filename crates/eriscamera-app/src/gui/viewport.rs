//! Interactive Metal-backed photo viewport hosting a `CAMetalLayer` beneath a non-hit-testing
//! Core Animation reticle/split overlay and frosted native `NSVisualEffectView` HUD capsules,
//! with full mouse, zoom/pan, Split Compare dragging, keyboard, and file drag-and-drop support.

use std::cell::{Cell, OnceCell, RefCell};
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::rc::Rc;

use block2::StackBlock;
use eriscamera_core::MAX_FOCUS_POINTS;
use eriscamera_image::is_supported_extension;
use eriscamera_render::{ViewMode, ViewportTransform};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSAppearanceCustomization, NSAutoresizingMaskOptions, NSButton, NSControlSize, NSCursor, NSDragOperation,
    NSDraggingDestination, NSDraggingInfo, NSEvent, NSEventModifierFlags, NSImageScaling, NSImageView,
    NSPasteboardTypeFileURL, NSResponder, NSTextAlignment, NSTextField, NSTrackingArea, NSTrackingAreaOptions, NSView,
    NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView,
};
use objc2_core_foundation::{CFRetained, CGPoint, CGRect, CGSize};
use objc2_core_graphics::CGMutablePath;
use objc2_foundation::{NSArray, NSObject, NSObjectProtocol, NSPoint, NSString, NSURL};
use objc2_quartz_core::{CALayer, CAMetalLayer, CAShapeLayer};
use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::coords::{
    ViewportGeometry, hit_test_focus_point, hit_test_split_divider, image_rect_in_viewport, image_uv_to_viewport_pt,
    split_x_for_viewport_pt, viewport_pt_to_image_uv,
};
use crate::gui::controls::{Action, StatusDotView, StatusTone, make_push_button, make_semantic_label};
use crate::theme::{
    CANVAS_BG, CLEAR, cf_as_any_object, cg_color, color_accent, color_label, color_secondary_label, color_separator,
    disable_ca_actions, font_digits, font_ui, rasterize_reticle_badge, reticle_color, sf_symbol_image, weight_medium,
    weight_regular, weight_semibold,
};

const RETICLE_SIZE: f64 = 38.0;
const SPLIT_HANDLE_DIAMETER: f64 = 28.0;
const HUD_MARGIN: f64 = 14.0;

/// Snapshot of state rendered by the viewport HUD overlay.
#[derive(Debug, Clone)]
pub struct ViewportHudState {
    pub img_w: u32,
    pub img_h: u32,
    pub banner_h: f32,
    pub transform: ViewportTransform,
    pub focus_uv: [f32; 2],
    pub focus_points: Vec<[f32; 2]>,
    pub advanced_mode: bool,
    pub view_mode: ViewMode,
    pub effective_bypass: bool,
    pub telemetry_text: String,
    pub telemetry_busy: bool,
}

/// Interaction events emitted by [`ViewportView`] to the application controller.
#[derive(Debug, Clone)]
pub enum ViewportEvent {
    Resize { width_px: u32, height_px: u32 },
    FocusUv { u: f32, v: f32 },
    AddFocusPoint { u: f32, v: f32 },
    MoveFocusPoint { index: usize, u: f32, v: f32 },
    RemoveFocusPoint(usize),
    SplitX(f32),
    ZoomAround { cursor_top: (f32, f32), factor: f32 },
    PanDelta { dx_pt: f32, dy_top_pt: f32 },
    ResetZoom,
    ResetFocus,
    SelectViewMode(ViewMode),
    SpaceBypassHeld(bool),
    DropFile(PathBuf),
    OpenPhoto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragMode {
    None,
    Focus(usize),
    Split,
    Pan,
}

define_class!(
    /// Transparent overlay view hosting Core Animation reticle & Split Compare layers that passes
    /// all pointer events cleanly through to its parent [`ViewportView`].
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraHudOverlayView"]
    pub struct HudOverlayView;

    impl HudOverlayView {
        #[unsafe(method(hitTest:))]
        fn hit_test(&self, _point: NSPoint) -> *mut NSView {
            std::ptr::null_mut()
        }
    }

    unsafe impl NSObjectProtocol for HudOverlayView {}
);

impl HudOverlayView {
    fn new(mtm: MainThreadMarker, frame: CGRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);
        this.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        this
    }
}

#[derive(Default)]
pub struct HudPillIvars {
    corner_radius: Cell<f64>,
}

define_class!(
    /// Native macOS frosted `NSVisualEffectView` capsule (`HUDWindow` material, `WithinWindow`
    /// blending) with adaptive hairline border and pass-through hit testing.
    #[unsafe(super(NSVisualEffectView, NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraHudPillView"]
    #[ivars = HudPillIvars]
    pub struct HudPillView;

    impl HudPillView {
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

    unsafe impl NSObjectProtocol for HudPillView {}
);

impl HudPillView {
    fn new(mtm: MainThreadMarker, frame: CGRect, corner_radius: f64) -> Retained<Self> {
        let ivars = HudPillIvars { corner_radius: Cell::new(corner_radius) };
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

struct ReticleNode {
    root: Retained<CALayer>,
    badge: Retained<CALayer>,
}

struct HudElements {
    // Core Animation vector overlays (up to 16 numbered rangefinder reticles + Split Compare divider/handle)
    reticles: Vec<ReticleNode>,
    split_line_shadow: Retained<CALayer>,
    split_line: Retained<CALayer>,
    split_handle: Retained<CALayer>,

    // Frosted native NSVisualEffectView capsules
    telemetry_pill: Retained<HudPillView>,
    telemetry_dot: Retained<StatusDotView>,
    telemetry_label: Retained<NSTextField>,

    zoom_pill: Retained<HudPillView>,
    zoom_label: Retained<NSTextField>,

    split_left_pill: Retained<HudPillView>,
    split_right_pill: Retained<HudPillView>,

    // Centered empty-state drop zone shown when no photo is loaded yet
    empty_card: Retained<NSView>,
    empty_status_label: Retained<NSTextField>,
    _empty_open_btn: Retained<NSButton>,
    _empty_open_action: Retained<Action>,
}

#[derive(Default)]
pub struct ViewportIvars {
    metal_view: OnceCell<Retained<NSView>>,
    metal_layer: OnceCell<Retained<CAMetalLayer>>,
    hud_view: OnceCell<Retained<HudOverlayView>>,
    hud: OnceCell<HudElements>,
    state: RefCell<Option<ViewportHudState>>,
    drag_mode: Cell<Option<DragMode>>,
    last_drag_pt: Cell<(f32, f32)>,
    split_cursor_active: Cell<bool>,
    space_held: Cell<bool>,
    on_event: OnceCell<Rc<dyn Fn(ViewportEvent)>>,
}

define_class!(
    /// Interactive Metal viewport hosting the rendered photo, frosted HUD capsules, and input handling.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraViewportView"]
    #[ivars = ViewportIvars]
    pub struct ViewportView;

    impl ViewportView {
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(setFrameSize:))]
        fn set_frame_size(&self, new_size: CGSize) {
            let _: () = unsafe { msg_send![super(self), setFrameSize: new_size] };
            self.sync_backing_and_notify();
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn view_did_change_backing_properties(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeBackingProperties] };
            self.sync_backing_and_notify();
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            if let Some(win) = self.window() {
                win.makeFirstResponder(Some(self));
            }
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);

            // 1. Clicking the bottom-right zoom badge resets zoom cleanly.
            if self.hit_test_zoom_pill(pt_ns) {
                self.ivars().drag_mode.set(Some(DragMode::None));
                self.emit(ViewportEvent::ResetZoom);
                return;
            }

            // 2. Double-click resets zoom & pan cleanly.
            if event.clickCount() >= 2 {
                self.ivars().drag_mode.set(Some(DragMode::None));
                self.emit(ViewportEvent::ResetZoom);
                return;
            }

            // 3. Option-drag pans the canvas.
            if event.modifierFlags().contains(NSEventModifierFlags::Option) {
                self.ivars().drag_mode.set(Some(DragMode::Pan));
                self.ivars().last_drag_pt.set(top);
                return;
            }

            // 4. Snapshot interaction state into locals FIRST so ZERO RefCell borrow is held across emit()!
            let maybe_ctx = self.snapshot_interaction_context();
            if let Some((geom, view_mode, advanced_mode, focus_points)) = maybe_ctx {
                // In SplitCompare mode, clicking near the divider drags split_x smoothly.
                if let ViewMode::SplitCompare { split_x } = view_mode
                    && hit_test_split_divider(top, split_x, geom)
                {
                    self.ivars().drag_mode.set(Some(DragMode::Split));
                    self.set_split_cursor(true);
                    self.emit(ViewportEvent::SplitX(split_x_for_viewport_pt(top, geom)));
                    return;
                }

                // 5. Shift+Left-Click in Advanced Mode adds a new numbered focus point & starts dragging it!
                if advanced_mode && event.modifierFlags().contains(NSEventModifierFlags::Shift) {
                    let (u, v) = viewport_pt_to_image_uv(top, geom);
                    if geom.banner_h > 0.0 && v < 0.0 {
                        self.ivars().drag_mode.set(Some(DragMode::None));
                        return;
                    }
                    let next_idx = focus_points.len().clamp(1, MAX_FOCUS_POINTS - 1);
                    self.ivars().drag_mode.set(Some(DragMode::Focus(next_idx)));
                    self.emit(ViewportEvent::AddFocusPoint { u: u.clamp(0.0, 1.0), v: v.clamp(0.0, 1.0) });
                    return;
                }

                // 6. Left-Click near any existing reticle (<= 22 pt) grabs & drags that specific focus point!
                if let Some(hit_idx) = hit_test_focus_point(top, &focus_points, geom) {
                    let (u, v) = viewport_pt_to_image_uv(top, geom);
                    self.ivars().drag_mode.set(Some(DragMode::Focus(hit_idx)));
                    self.emit(ViewportEvent::MoveFocusPoint {
                        index: hit_idx,
                        u: u.clamp(0.0, 1.0),
                        v: v.clamp(0.0, 1.0),
                    });
                    return;
                }

                // Ignore focus clicks landing strictly inside the top black lens banner.
                if geom.banner_h > 0.0 && viewport_pt_to_image_uv(top, geom).1 < 0.0 {
                    self.ivars().drag_mode.set(Some(DragMode::None));
                    return;
                }
            }

            // 7. Default left click/drag racks primary focus reticle 0 onto photo UV.
            self.ivars().drag_mode.set(Some(DragMode::Focus(0)));
            self.emit_focus_for_top(top);
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);
            match self.ivars().drag_mode.get().unwrap_or(DragMode::None) {
                DragMode::Focus(0) => self.emit_focus_for_top(top),
                DragMode::Focus(idx) => {
                    if let Some(geom) = self.current_geometry() {
                        let (u, v) = viewport_pt_to_image_uv(top, geom);
                        self.emit(ViewportEvent::MoveFocusPoint {
                            index: idx,
                            u: u.clamp(0.0, 1.0),
                            v: v.clamp(0.0, 1.0),
                        });
                    }
                }
                DragMode::Split => {
                    if let Some(geom) = self.current_geometry() {
                        self.emit(ViewportEvent::SplitX(split_x_for_viewport_pt(top, geom)));
                    }
                }
                DragMode::Pan => {
                    let prev = self.ivars().last_drag_pt.replace(top);
                    self.emit(ViewportEvent::PanDelta { dx_pt: top.0 - prev.0, dy_top_pt: top.1 - prev.1 });
                }
                DragMode::None => {}
            }
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, event: &NSEvent) {
            self.ivars().drag_mode.set(Some(DragMode::None));
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            self.update_cursor_for_point(pt_ns);
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, event: &NSEvent) {
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            self.update_cursor_for_point(pt_ns);
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _event: &NSEvent) {
            self.set_split_cursor(false);
        }

        #[unsafe(method(rightMouseDown:))]
        fn right_mouse_down(&self, event: &NSEvent) {
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);

            // Right-clicking an extra focus reticle (index >= 1, within 22 pt) deletes it immediately!
            if let Some((geom, _, _, focus_points)) = self.snapshot_interaction_context()
                && let Some(hit_idx) = hit_test_focus_point(top, &focus_points, geom)
                && hit_idx >= 1
            {
                self.ivars().drag_mode.set(Some(DragMode::None));
                self.emit(ViewportEvent::RemoveFocusPoint(hit_idx));
                return;
            }

            self.ivars().drag_mode.set(Some(DragMode::Pan));
            self.ivars().last_drag_pt.set(top);
        }

        #[unsafe(method(rightMouseDragged:))]
        fn right_mouse_dragged(&self, event: &NSEvent) {
            if self.ivars().drag_mode.get() != Some(DragMode::Pan) {
                return;
            }
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);
            let prev = self.ivars().last_drag_pt.replace(top);
            self.emit(ViewportEvent::PanDelta { dx_pt: top.0 - prev.0, dy_top_pt: top.1 - prev.1 });
        }

        #[unsafe(method(rightMouseUp:))]
        fn right_mouse_up(&self, _event: &NSEvent) {
            self.ivars().drag_mode.set(Some(DragMode::None));
        }

        #[unsafe(method(scrollWheel:))]
        fn scroll_wheel(&self, event: &NSEvent) {
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);
            let delta = event.scrollingDeltaY() as f32;
            if delta.abs() < 1e-4 {
                return;
            }
            let sensitivity = if event.hasPreciseScrollingDeltas() { 0.008 } else { 0.08 };
            let factor = (1.0 + delta * sensitivity).clamp(0.75, 1.35);
            self.emit(ViewportEvent::ZoomAround { cursor_top: top, factor });
        }

        #[unsafe(method(magnifyWithEvent:))]
        fn magnify_with_event(&self, event: &NSEvent) {
            let pt_ns = self.convertPoint_fromView(event.locationInWindow(), None);
            let top = self.ns_to_top(pt_ns);
            let factor = (1.0 + event.magnification() as f32).clamp(0.75, 1.35);
            self.emit(ViewportEvent::ZoomAround { cursor_top: top, factor });
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            // Space key (virtual key code 49) holds instant Bypass comparison.
            if event.keyCode() == 49 {
                if !event.isARepeat() && !self.ivars().space_held.replace(true) {
                    self.emit(ViewportEvent::SpaceBypassHeld(true));
                }
                return;
            }
            if let Some(chars) = event.charactersIgnoringModifiers() {
                match chars.to_string().as_str() {
                    "1" => self.emit(ViewportEvent::SelectViewMode(ViewMode::Rendered)),
                    "2" => self.emit(ViewportEvent::SelectViewMode(ViewMode::Bypass)),
                    "3" => self.emit(ViewportEvent::SelectViewMode(ViewMode::DepthHeatmap)),
                    "4" => self.emit(ViewportEvent::SelectViewMode(ViewMode::SplitCompare { split_x: 0.5 })),
                    "r" | "R" => self.emit(ViewportEvent::ResetFocus),
                    "0" => self.emit(ViewportEvent::ResetZoom),
                    _ => {}
                }
            }
        }

        #[unsafe(method(keyUp:))]
        fn key_up(&self, event: &NSEvent) {
            if event.keyCode() == 49 && self.ivars().space_held.replace(false) {
                self.emit(ViewportEvent::SpaceBypassHeld(false));
            }
        }
    }

    unsafe impl NSObjectProtocol for ViewportView {}

    unsafe impl NSDraggingDestination for ViewportView {
        #[unsafe(method(draggingEntered:))]
        fn dragging_entered(&self, sender: &ProtocolObject<dyn NSDraggingInfo>) -> NSDragOperation {
            if extract_supported_dropped_file(sender).is_some() {
                NSDragOperation::Copy
            } else {
                NSDragOperation::None
            }
        }

        #[unsafe(method(performDragOperation:))]
        fn perform_drag_operation(&self, sender: &ProtocolObject<dyn NSDraggingInfo>) -> bool {
            if let Some(path) = extract_supported_dropped_file(sender) {
                self.emit(ViewportEvent::DropFile(path));
                true
            } else {
                false
            }
        }
    }
);

impl ViewportView {
    /// Creates a new Metal-backed viewport view with frosted native HUD capsules and drag-and-drop.
    pub fn new(mtm: MainThreadMarker, frame: CGRect, on_event: impl Fn(ViewportEvent) + 'static) -> Retained<Self> {
        let ivars = ViewportIvars::default();
        let _ = ivars.on_event.set(Rc::new(on_event) as Rc<dyn Fn(ViewportEvent)>);

        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);
        if let Some(layer) = this.layer() {
            layer.setBackgroundColor(Some(&cg_color(CANVAS_BG)));
        }

        let local = CGRect::new(CGPoint::ZERO, frame.size);

        // 1. Dedicated child NSView hosting CAMetalLayer so wgpu owns it exclusively.
        let metal_view = NSView::initWithFrame(NSView::alloc(mtm), local);
        metal_view.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        let metal_layer = CAMetalLayer::layer();
        metal_layer.setContentsScale(2.0);
        metal_layer.setOpaque(true);
        metal_view.setLayer(Some(&metal_layer));
        metal_view.setWantsLayer(true);
        this.addSubview(&metal_view);

        // 2. Non-hit-testing overlay NSView hosting crisp reticle & Split Compare layers above Metal.
        let hud_view = HudOverlayView::new(mtm, local);
        this.addSubview(&hud_view);

        // 3. Build vector overlays, native frosted HUD capsules, and empty-state drop zone.
        let on_open_cb = Rc::clone(this.ivars().on_event.get().expect("on_event initialized"));
        let hud = build_hud_elements(mtm, &this, &hud_view, move || on_open_cb(ViewportEvent::OpenPhoto));

        let _ = this.ivars().metal_view.set(metal_view);
        let _ = this.ivars().metal_layer.set(metal_layer);
        let _ = this.ivars().hud_view.set(hud_view);
        let _ = this.ivars().hud.set(hud);

        // Register file URL drag-and-drop & mouse tracking for Split Compare resize cursor.
        let file_url_type = unsafe { NSPasteboardTypeFileURL };
        this.registerForDraggedTypes(&NSArray::from_slice(&[file_url_type]));

        let opts = NSTrackingAreaOptions::MouseMoved
            | NSTrackingAreaOptions::MouseEnteredAndExited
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

        this
    }

    /// Returns raw AppKit display & window handles pointing at the dedicated Metal child `NSView`.
    pub fn raw_handles(&self) -> (RawDisplayHandle, RawWindowHandle) {
        let metal_view = self.ivars().metal_view.get().expect("metal_view initialized");
        let ptr = NonNull::new(Retained::as_ptr(metal_view) as *mut c_void).expect("non-null NSView");
        let display = RawDisplayHandle::AppKit(AppKitDisplayHandle::new());
        let window = RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr));
        (display, window)
    }

    /// Returns current physical backing pixel dimensions `(width_px, height_px)`.
    pub fn backing_size_px(&self) -> (u32, u32) {
        let scale = self.backing_scale();
        let sz = self.bounds().size;
        let w = (sz.width * scale).round().max(1.0) as u32;
        let h = (sz.height * scale).round().max(1.0) as u32;
        (w, h)
    }

    /// Syncs `CAMetalLayer` backing scale, re-lays out HUD capsules, and notifies renderer of exact
    /// physical pixel dimensions. Call after `window.makeKeyAndOrderFront` for crisp frame-1 Retina.
    pub fn sync_backing_and_notify(&self) {
        let scale = self.backing_scale();
        if let Some(layer) = self.ivars().metal_layer.get() {
            layer.setContentsScale(scale);
        }
        self.layout_hud();
        let (width_px, height_px) = self.backing_size_px();
        self.emit(ViewportEvent::Resize { width_px, height_px });
    }

    /// Clears held Space-bypass state (called when the window resigns key status).
    pub fn release_space_bypass(&self) {
        if self.ivars().space_held.replace(false) {
            self.emit(ViewportEvent::SpaceBypassHeld(false));
        }
    }

    /// Updates HUD state and redraws reticle, frosted capsules, and Split Compare handle.
    pub fn update_hud(&self, hud_state: ViewportHudState) {
        *self.ivars().state.borrow_mut() = Some(hud_state);
        self.layout_hud();
    }

    /// Shows the clean empty-state drop zone when no photograph is open yet (with optional status text).
    pub fn show_empty_state(&self, status_text: Option<&str>, busy: bool) {
        *self.ivars().state.borrow_mut() = None;
        if let Some(hud) = self.ivars().hud.get() {
            let sub = status_text.unwrap_or("Drop a RAW, DNG, HEIC, JPEG, PNG, or TIFF here");
            hud.empty_status_label.setStringValue(&NSString::from_str(sub));
            if let Some(msg) = status_text.filter(|_| busy) {
                hud.telemetry_dot.set_tone(StatusTone::Busy);
                hud.telemetry_label.setStringValue(&NSString::from_str(msg));
                hud.telemetry_pill.setHidden(false);
            } else {
                hud.telemetry_pill.setHidden(true);
            }
        }
        self.layout_hud();
    }

    /// Updates the active top black lens banner height (in image pixels) and immediately
    /// repositions rangefinder reticles and the Split Compare divider below the banner.
    pub fn set_banner_height(&self, banner_h: u32) {
        let h = banner_h as f32;
        let changed = {
            let mut slot = self.ivars().state.borrow_mut();
            if let Some(st) = slot.as_mut() {
                if (st.banner_h - h).abs() > 1e-3 {
                    st.banner_h = h;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if changed {
            self.layout_hud();
        }
    }

    fn backing_scale(&self) -> f64 {
        self.window().map(|w| w.backingScaleFactor()).unwrap_or(2.0).max(1.0)
    }

    fn ns_to_top(&self, pt: NSPoint) -> (f32, f32) {
        let h = self.bounds().size.height;
        (pt.x as f32, (h - pt.y) as f32)
    }

    fn snapshot_view_mode(&self) -> Option<ViewMode> {
        self.ivars().state.borrow().as_ref().map(|s| s.view_mode)
    }

    fn snapshot_interaction_context(&self) -> Option<(ViewportGeometry, ViewMode, bool, Vec<[f32; 2]>)> {
        let st = self.ivars().state.borrow();
        let s = st.as_ref()?;
        let sz = self.bounds().size;
        let geom = ViewportGeometry {
            view_w: sz.width.max(1.0) as f32,
            view_h: sz.height.max(1.0) as f32,
            img_w: s.img_w.max(1) as f32,
            img_h: s.img_h.max(1) as f32,
            banner_h: s.banner_h,
            transform: s.transform,
        };
        let pts = if s.focus_points.is_empty() { vec![s.focus_uv] } else { s.focus_points.clone() };
        Some((geom, s.view_mode, s.advanced_mode, pts))
    }

    fn current_geometry(&self) -> Option<ViewportGeometry> {
        let st = self.ivars().state.borrow();
        let s = st.as_ref()?;
        let sz = self.bounds().size;
        Some(ViewportGeometry {
            view_w: sz.width.max(1.0) as f32,
            view_h: sz.height.max(1.0) as f32,
            img_w: s.img_w.max(1) as f32,
            img_h: s.img_h.max(1) as f32,
            banner_h: s.banner_h,
            transform: s.transform,
        })
    }

    fn emit(&self, event: ViewportEvent) {
        if let Some(cb) = self.ivars().on_event.get().cloned() {
            cb(event);
        }
    }

    fn emit_focus_for_top(&self, top: (f32, f32)) {
        if let Some(geom) = self.current_geometry() {
            let (u, v) = viewport_pt_to_image_uv(top, geom);
            self.emit(ViewportEvent::FocusUv { u: u.clamp(0.0, 1.0), v: v.clamp(0.0, 1.0) });
        }
    }

    fn hit_test_zoom_pill(&self, pt_ns: NSPoint) -> bool {
        let Some(hud) = self.ivars().hud.get() else {
            return false;
        };
        if hud.zoom_pill.isHidden() {
            return false;
        }
        let r = hud.zoom_pill.frame();
        pt_ns.x >= r.origin.x
            && pt_ns.x <= r.origin.x + r.size.width
            && pt_ns.y >= r.origin.y
            && pt_ns.y <= r.origin.y + r.size.height
    }

    fn update_cursor_for_point(&self, pt_ns: NSPoint) {
        let top = self.ns_to_top(pt_ns);
        let dragging_split = self.ivars().drag_mode.get() == Some(DragMode::Split);
        let over_split = dragging_split
            || match (self.current_geometry(), self.snapshot_view_mode()) {
                (Some(geom), Some(ViewMode::SplitCompare { split_x })) => hit_test_split_divider(top, split_x, geom),
                _ => false,
            };
        self.set_split_cursor(over_split);
    }

    fn set_split_cursor(&self, active: bool) {
        if self.ivars().split_cursor_active.replace(active) != active {
            if active {
                NSCursor::columnResizeCursor().set();
            } else {
                NSCursor::arrowCursor().set();
            }
        }
    }

    fn layout_hud(&self) {
        let Some(hud) = self.ivars().hud.get() else {
            return;
        };
        let bounds = self.bounds();
        let vw = bounds.size.width.max(1.0);
        let vh = bounds.size.height.max(1.0);

        // Clone state and drop RefCell borrow immediately before touching AppKit views!
        let state_opt = self.ivars().state.borrow().clone();
        let Some(st) = state_opt else {
            let card_w = 360.0_f64.min((vw - 32.0).max(240.0));
            let card_h = 196.0;
            hud.empty_card.setHidden(false);
            hud.empty_card.setFrame(CGRect::new(
                CGPoint::new(((vw - card_w) * 0.5).round(), ((vh - card_h) * 0.5).round()),
                CGSize::new(card_w, card_h),
            ));
            hud.zoom_pill.setHidden(true);
            hud.split_left_pill.setHidden(true);
            hud.split_right_pill.setHidden(true);
            if !hud.telemetry_pill.isHidden() {
                hud.telemetry_label.sizeToFit();
                let lbl_w = hud.telemetry_label.frame().size.width.ceil().clamp(60.0, (vw - 64.0).max(60.0));
                let pill_h = 26.0;
                let pill_w = 24.0 + lbl_w + 12.0;
                hud.telemetry_pill.setFrame(CGRect::new(
                    CGPoint::new(HUD_MARGIN, (vh - HUD_MARGIN - pill_h).max(HUD_MARGIN)),
                    CGSize::new(pill_w, pill_h),
                ));
                hud.telemetry_dot
                    .setFrame(CGRect::new(CGPoint::new(10.0, (pill_h - 7.0) * 0.5), CGSize::new(7.0, 7.0)));
                hud.telemetry_label
                    .setFrame(CGRect::new(CGPoint::new(22.0, (pill_h - 15.0) * 0.5), CGSize::new(lbl_w, 15.0)));
            }
            disable_ca_actions(|| {
                for node in &hud.reticles {
                    node.root.setHidden(true);
                }
                hud.split_line_shadow.setHidden(true);
                hud.split_line.setHidden(true);
                hud.split_handle.setHidden(true);
            });
            return;
        };

        hud.empty_card.setHidden(true);
        hud.telemetry_pill.setHidden(false);

        let geom = ViewportGeometry {
            view_w: vw as f32,
            view_h: vh as f32,
            img_w: st.img_w.max(1) as f32,
            img_h: st.img_h.max(1) as f32,
            banner_h: st.banner_h,
            transform: st.transform,
        };

        // 1. Top-left frosted telemetry capsule (floats cleanly below the top black lens banner when active).
        hud.telemetry_dot.set_tone(if st.telemetry_busy { StatusTone::Busy } else { StatusTone::Ready });
        hud.telemetry_label.setStringValue(&NSString::from_str(&st.telemetry_text));
        hud.telemetry_label.sizeToFit();
        let lbl_w = hud.telemetry_label.frame().size.width.ceil().clamp(60.0, (vw - 64.0).max(60.0));
        let pill_h = 26.0;
        let pill_w = 24.0 + lbl_w + 12.0;
        let pill_top = if st.banner_h > 0.0 {
            let (_, img_top, _, _) = image_rect_in_viewport(geom);
            (img_top as f64 + HUD_MARGIN).clamp(HUD_MARGIN, (vh - pill_h - HUD_MARGIN).max(HUD_MARGIN))
        } else {
            HUD_MARGIN
        };
        let pill_y = (vh - pill_top - pill_h).max(HUD_MARGIN);
        hud.telemetry_pill.setFrame(CGRect::new(CGPoint::new(HUD_MARGIN, pill_y), CGSize::new(pill_w, pill_h)));
        hud.telemetry_dot.setFrame(CGRect::new(CGPoint::new(10.0, (pill_h - 7.0) * 0.5), CGSize::new(7.0, 7.0)));
        hud.telemetry_label.setFrame(CGRect::new(CGPoint::new(22.0, (pill_h - 15.0) * 0.5), CGSize::new(lbl_w, 15.0)));

        // 2. Bottom-right frosted zoom badge (shown only when zoomed > 1.01×).
        let is_zoomed = st.transform.zoom > 1.01;
        let mut zoom_w = 0.0;
        if is_zoomed {
            let z_text = format!("{:.1}×", st.transform.zoom);
            hud.zoom_label.setStringValue(&NSString::from_str(&z_text));
            let zw = 48.0;
            let zh = 24.0;
            zoom_w = zw;
            hud.zoom_pill.setHidden(false);
            hud.zoom_pill.setFrame(CGRect::new(CGPoint::new(vw - HUD_MARGIN - zw, HUD_MARGIN), CGSize::new(zw, zh)));
            hud.zoom_label.setFrame(CGRect::new(CGPoint::new(0.0, (zh - 15.0) * 0.5), CGSize::new(zw, 15.0)));
        } else {
            hud.zoom_pill.setHidden(true);
        }

        // 3. Vector overlays: up to 16 numbered multi-focus reticles + Split Compare line/handle + labels.
        disable_ca_actions(|| {
            let show_reticle = !st.effective_bypass && !matches!(st.view_mode, ViewMode::Bypass);
            let active_points: Vec<[f32; 2]> =
                if st.focus_points.is_empty() { vec![st.focus_uv] } else { st.focus_points.clone() };
            let multi = active_points.len() > 1;

            for (i, node) in hud.reticles.iter().enumerate() {
                if show_reticle && let Some(&uv) = active_points.get(i) {
                    let (rx_top, ry_top) = image_uv_to_viewport_pt((uv[0], uv[1]), geom);
                    let rx = rx_top as f64;
                    let ry = vh - (ry_top as f64);
                    node.root.setHidden(false);
                    node.root.setFrame(CGRect::new(
                        CGPoint::new(rx - RETICLE_SIZE * 0.5, ry - RETICLE_SIZE * 0.5),
                        CGSize::new(RETICLE_SIZE, RETICLE_SIZE),
                    ));
                    // Index 0 hides its "1" badge in single-focus mode; indices 1.. always show their number.
                    node.badge.setHidden(i == 0 && !multi);
                } else {
                    node.root.setHidden(true);
                }
            }

            if let ViewMode::SplitCompare { split_x } = st.view_mode {
                let (sx_top, sy_top) = image_uv_to_viewport_pt((split_x, 0.5), geom);
                let (_, img_top, _, img_h) = image_rect_in_viewport(geom);
                let sx = sx_top as f64;
                let sy = vh - (sy_top as f64);
                let line_bottom = (vh - (img_top + img_h) as f64).clamp(0.0, vh);
                let line_top = (vh - img_top as f64).clamp(0.0, vh);
                let line_h = (line_top - line_bottom).max(1.0);

                hud.split_line_shadow.setHidden(false);
                hud.split_line_shadow
                    .setFrame(CGRect::new(CGPoint::new(sx - 1.5, line_bottom), CGSize::new(3.0, line_h)));
                hud.split_line.setHidden(false);
                hud.split_line.setFrame(CGRect::new(CGPoint::new(sx - 0.75, line_bottom), CGSize::new(1.5, line_h)));

                hud.split_handle.setHidden(false);
                hud.split_handle.setFrame(CGRect::new(
                    CGPoint::new(sx - SPLIT_HANDLE_DIAMETER * 0.5, sy - SPLIT_HANDLE_DIAMETER * 0.5),
                    CGSize::new(SPLIT_HANDLE_DIAMETER, SPLIT_HANDLE_DIAMETER),
                ));

                // Corner frosted labels for Original (left) & Rendered (right).
                let badge_h = 22.0;
                let left_w = 64.0;
                let right_w = 72.0;
                hud.split_left_pill.setHidden(false);
                hud.split_left_pill
                    .setFrame(CGRect::new(CGPoint::new(HUD_MARGIN, HUD_MARGIN), CGSize::new(left_w, badge_h)));

                let right_offset = if is_zoomed { zoom_w + 8.0 } else { 0.0 };
                hud.split_right_pill.setHidden(false);
                hud.split_right_pill.setFrame(CGRect::new(
                    CGPoint::new((vw - HUD_MARGIN - right_offset - right_w).max(HUD_MARGIN + left_w + 8.0), HUD_MARGIN),
                    CGSize::new(right_w, badge_h),
                ));
            } else {
                hud.split_line_shadow.setHidden(true);
                hud.split_line.setHidden(true);
                hud.split_handle.setHidden(true);
                hud.split_left_pill.setHidden(true);
                hud.split_right_pill.setHidden(true);
            }
        });
    }
}

fn build_hud_elements(
    mtm: MainThreadMarker,
    parent: &NSView,
    hud_view: &HudOverlayView,
    on_open_photo: impl Fn() + 'static,
) -> HudElements {
    let root = hud_view.layer().expect("hud_view wantsLayer");

    // 1. Pool of up to 16 crisp numbered rangefinder reticles (index 0 = classic #E55A2B orange,
    //    indices 1..16 = crisp cyan/amber/violet/emerald/rose/sky/gold with numbered badges).
    let reticle_path = build_reticle_path(RETICLE_SIZE);
    let mut reticles = Vec::with_capacity(MAX_FOCUS_POINTS);
    for idx in 0..MAX_FOCUS_POINTS {
        let accent = reticle_color(idx);
        let reticle_root = CALayer::layer();
        reticle_root.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(RETICLE_SIZE, RETICLE_SIZE)));
        reticle_root.setHidden(idx > 0);

        let shadow_layer = CAShapeLayer::layer();
        shadow_layer.setPath(Some(&reticle_path));
        shadow_layer.setFillColor(Some(&cg_color(CLEAR)));
        shadow_layer.setStrokeColor(Some(&cg_color([0.0, 0.0, 0.0, 0.55])));
        shadow_layer.setLineWidth(3.2);
        reticle_root.addSublayer(&shadow_layer);

        let stroke_layer = CAShapeLayer::layer();
        stroke_layer.setPath(Some(&reticle_path));
        stroke_layer.setFillColor(Some(&cg_color(CLEAR)));
        stroke_layer.setStrokeColor(Some(&cg_color(accent)));
        stroke_layer.setLineWidth(1.65);
        reticle_root.addSublayer(&stroke_layer);

        let dot = CALayer::layer();
        dot.setFrame(CGRect::new(
            CGPoint::new(RETICLE_SIZE * 0.5 - 2.0, RETICLE_SIZE * 0.5 - 2.0),
            CGSize::new(4.0, 4.0),
        ));
        dot.setCornerRadius(2.0);
        dot.setBackgroundColor(Some(&cg_color(accent)));
        reticle_root.addSublayer(&dot);

        // Top-right numbered pill badge ("1".."16") rendered at crisp 2× Retina.
        let badge_w = if idx + 1 >= 10 { 20.0 } else { 15.0 };
        let badge_h = 15.0;
        let badge = CALayer::layer();
        badge.setFrame(CGRect::new(
            CGPoint::new(RETICLE_SIZE - badge_w * 0.55, RETICLE_SIZE - badge_h * 0.55),
            CGSize::new(badge_w, badge_h),
        ));
        badge.setContentsScale(2.0);
        if let Some(cg) = rasterize_reticle_badge(idx + 1, accent, badge_w, badge_h, 2.0) {
            unsafe { badge.setContents(Some(cf_as_any_object(cg.as_ref()))) };
        }
        badge.setHidden(idx == 0);
        reticle_root.addSublayer(&badge);

        root.addSublayer(&reticle_root);
        reticles.push(ReticleNode { root: reticle_root, badge });
    }

    // 2. Crisp Apple Photos-style Split Compare vertical hairline + circular frosted-white ‹ › grabber.
    let split_line_shadow = CALayer::layer();
    split_line_shadow.setBackgroundColor(Some(&cg_color([0.0, 0.0, 0.0, 0.38])));
    split_line_shadow.setHidden(true);
    root.addSublayer(&split_line_shadow);

    let split_line = CALayer::layer();
    split_line.setBackgroundColor(Some(&cg_color([1.0, 1.0, 1.0, 0.90])));
    split_line.setHidden(true);
    root.addSublayer(&split_line);

    let split_handle = CALayer::layer();
    split_handle.setFrame(CGRect::new(CGPoint::ZERO, CGSize::new(SPLIT_HANDLE_DIAMETER, SPLIT_HANDLE_DIAMETER)));
    split_handle.setCornerRadius(SPLIT_HANDLE_DIAMETER * 0.5);
    split_handle.setBackgroundColor(Some(&cg_color([0.98, 0.98, 0.99, 0.94])));
    split_handle.setBorderWidth(1.0);
    split_handle.setBorderColor(Some(&cg_color([0.0, 0.0, 0.0, 0.22])));
    split_handle.setShadowColor(Some(&cg_color([0.0, 0.0, 0.0, 0.45])));
    split_handle.setShadowOpacity(1.0);
    split_handle.setShadowRadius(4.0);
    split_handle.setShadowOffset(CGSize::new(0.0, -1.0));
    split_handle.setHidden(true);

    let chevrons = CAShapeLayer::layer();
    let chevron_path = build_split_chevron_path(SPLIT_HANDLE_DIAMETER);
    chevrons.setPath(Some(&chevron_path));
    chevrons.setFillColor(Some(&cg_color(CLEAR)));
    chevrons.setStrokeColor(Some(&cg_color([0.12, 0.13, 0.16, 0.92])));
    chevrons.setLineWidth(1.65);
    split_handle.addSublayer(&chevrons);
    root.addSublayer(&split_handle);

    // 3. Top-left frosted native telemetry capsule.
    let telemetry_pill = HudPillView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(160.0, 26.0)), 13.0);
    let telemetry_dot =
        StatusDotView::new(mtm, CGRect::new(CGPoint::new(10.0, 9.5), CGSize::new(7.0, 7.0)), StatusTone::Ready);
    let telemetry_label = make_semantic_label(
        mtm,
        "0.0 ms · 0.54 m",
        &font_digits(11.0, weight_medium()),
        &color_label(),
        NSTextAlignment::Left,
    );
    telemetry_pill.addSubview(&telemetry_dot);
    telemetry_pill.addSubview(&telemetry_label);
    parent.addSubview(&telemetry_pill);

    // 4. Bottom-right frosted zoom badge (hidden until zoomed > 1.01×).
    let zoom_pill = HudPillView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(48.0, 24.0)), 12.0);
    let zoom_label = make_semantic_label(
        mtm,
        "1.0×",
        &font_digits(11.0, weight_semibold()),
        &color_label(),
        NSTextAlignment::Center,
    );
    zoom_pill.addSubview(&zoom_label);
    zoom_pill.setHidden(true);
    parent.addSubview(&zoom_pill);

    // 5. Bottom corner Split Compare frosted labels ("Original" & "Rendered").
    let split_left_pill = HudPillView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(64.0, 22.0)), 11.0);
    let left_lbl =
        make_semantic_label(mtm, "Original", &font_ui(11.0, weight_medium()), &color_label(), NSTextAlignment::Center);
    left_lbl.setFrame(CGRect::new(CGPoint::new(0.0, 3.5), CGSize::new(64.0, 15.0)));
    split_left_pill.addSubview(&left_lbl);
    split_left_pill.setHidden(true);
    parent.addSubview(&split_left_pill);

    let split_right_pill = HudPillView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(72.0, 22.0)), 11.0);
    let right_lbl =
        make_semantic_label(mtm, "Rendered", &font_ui(11.0, weight_medium()), &color_label(), NSTextAlignment::Center);
    right_lbl.setFrame(CGRect::new(CGPoint::new(0.0, 3.5), CGSize::new(72.0, 15.0)));
    split_right_pill.addSubview(&right_lbl);
    split_right_pill.setHidden(true);
    parent.addSubview(&split_right_pill);

    // 6. Centered native empty-state drop zone shown when no photograph is open yet.
    let card_w = 360.0;
    let card_h = 196.0;
    let empty_card = NSView::initWithFrame(NSView::alloc(mtm), CGRect::new(CGPoint::ZERO, CGSize::new(card_w, card_h)));
    empty_card.setWantsLayer(true);
    if let Some(layer) = empty_card.layer() {
        layer.setCornerRadius(14.0);
        layer.setBackgroundColor(Some(&cg_color([0.11, 0.12, 0.15, 0.92])));
        layer.setBorderWidth(1.0);
        layer.setBorderColor(Some(&cg_color([1.0, 1.0, 1.0, 0.12])));
    }
    if let Some(sym) = sf_symbol_image("photo.on.rectangle.angled", 32.0, weight_regular(), "Open Photo") {
        let icon_view = NSImageView::initWithFrame(
            NSImageView::alloc(mtm),
            CGRect::new(CGPoint::new((card_w - 44.0) * 0.5, 134.0), CGSize::new(44.0, 36.0)),
        );
        icon_view.setImage(Some(&sym));
        icon_view.setImageScaling(NSImageScaling::ScaleProportionallyUpOrDown);
        icon_view.setContentTintColor(Some(&color_secondary_label()));
        empty_card.addSubview(&icon_view);
    }
    let empty_title = make_semantic_label(
        mtm,
        "Open a Photograph",
        &font_ui(15.5, weight_semibold()),
        &color_label(),
        NSTextAlignment::Center,
    );
    empty_title.setFrame(CGRect::new(CGPoint::new(16.0, 102.0), CGSize::new(card_w - 32.0, 22.0)));
    empty_card.addSubview(&empty_title);

    let empty_status_label = make_semantic_label(
        mtm,
        "Drop a RAW, DNG, HEIC, JPEG, PNG, or TIFF here",
        &font_ui(11.5, weight_regular()),
        &color_secondary_label(),
        NSTextAlignment::Center,
    );
    empty_status_label.setFrame(CGRect::new(CGPoint::new(16.0, 74.0), CGSize::new(card_w - 32.0, 20.0)));
    empty_card.addSubview(&empty_status_label);

    let (empty_open_btn, empty_open_action) = make_push_button(
        mtm,
        CGRect::new(CGPoint::new((card_w - 156.0) * 0.5, 28.0), CGSize::new(156.0, 30.0)),
        "Open Photo… (⌘O)",
        NSControlSize::Regular,
        on_open_photo,
    );
    empty_open_btn.setBezelColor(Some(&color_accent()));
    empty_card.addSubview(&empty_open_btn);
    parent.addSubview(&empty_card);

    HudElements {
        reticles,
        split_line_shadow,
        split_line,
        split_handle,
        telemetry_pill,
        telemetry_dot,
        telemetry_label,
        zoom_pill,
        zoom_label,
        split_left_pill,
        split_right_pill,
        empty_card,
        empty_status_label,
        _empty_open_btn: empty_open_btn,
        _empty_open_action: empty_open_action,
    }
}

fn build_reticle_path(size: f64) -> CFRetained<objc2_core_graphics::CGPath> {
    let path = CGMutablePath::new();
    let pad = 1.0;
    let s = size - 2.0 * pad;
    let rect = CGRect::new(CGPoint::new(pad, pad), CGSize::new(s, s));
    let mid = size * 0.5;
    let tick = 5.0;
    unsafe {
        CGMutablePath::add_rounded_rect(Some(&path), std::ptr::null(), rect, 3.0, 3.0);
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), pad, mid);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), pad + tick, mid);
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), size - pad, mid);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), size - pad - tick, mid);
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), mid, pad);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid, pad + tick);
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), mid, size - pad);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid, size - pad - tick);
    }
    (&path).into()
}

/// Builds crisp left/right `‹ ›` chevron strokes inside the circular Split Compare grabber handle.
fn build_split_chevron_path(diameter: f64) -> CFRetained<objc2_core_graphics::CGPath> {
    let path = CGMutablePath::new();
    let mid = diameter * 0.5;
    let dx_inner = 3.0;
    let dx_outer = 6.5;
    let dy = 3.8;
    unsafe {
        // Left chevron `<`
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), mid - dx_inner, mid + dy);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid - dx_outer, mid);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid - dx_inner, mid - dy);
        // Right chevron `>`
        CGMutablePath::move_to_point(Some(&path), std::ptr::null(), mid + dx_inner, mid + dy);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid + dx_outer, mid);
        CGMutablePath::add_line_to_point(Some(&path), std::ptr::null(), mid + dx_inner, mid - dy);
    }
    (&path).into()
}

fn extract_supported_dropped_file(sender: &ProtocolObject<dyn NSDraggingInfo>) -> Option<PathBuf> {
    let pb = sender.draggingPasteboard();
    let items = pb.pasteboardItems()?;
    let file_type = unsafe { NSPasteboardTypeFileURL };
    for item in items.iter() {
        if let Some(url_str) = item.stringForType(file_type)
            && let Some(url) = NSURL::URLWithString(&url_str)
            && let Some(path_ns) = url.path()
        {
            let path = PathBuf::from(path_ns.to_string());
            if is_supported_extension(&path) {
                return Some(path);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test reproducing the exact re-entrant Split Compare click/drag sequence that
    /// previously panicked with `RefCell already borrowed: BorrowMutError`.
    #[test]
    fn split_compare_reentrant_click_and_drag_never_double_borrows_state() {
        let state: Rc<RefCell<Option<ViewportHudState>>> = Rc::new(RefCell::new(Some(ViewportHudState {
            img_w: 1440,
            img_h: 960,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
            focus_uv: [0.5, 0.5],
            focus_points: vec![[0.5, 0.5]],
            advanced_mode: false,
            view_mode: ViewMode::SplitCompare { split_x: 0.5 },
            effective_bypass: false,
            telemetry_text: "8.2 ms · 0.54 m · 1440×960".to_string(),
            telemetry_busy: false,
        })));

        let state_in_cb = Rc::clone(&state);
        let emit = move |next_x: f32| {
            // Simulates AppController::handle_viewport_event(SplitX) -> render_and_sync() ->
            // ViewportView::update_hud() mutably borrowing `self.ivars().state` synchronously!
            let mut slot = state_in_cb.borrow_mut();
            if let Some(hud) = slot.as_mut() {
                hud.view_mode = ViewMode::SplitCompare { split_x: next_x };
            }
        };

        // Helper mirrors ViewportView's snapshot_view_mode + current_geometry pattern:
        let snapshot_mode = || state.borrow().as_ref().map(|s| s.view_mode);
        let snapshot_geom = || {
            let st = state.borrow();
            let s = st.as_ref()?;
            Some(ViewportGeometry {
                view_w: 1000.0,
                view_h: 666.0,
                img_w: s.img_w as f32,
                img_h: s.img_h as f32,
                banner_h: s.banner_h,
                transform: s.transform,
            })
        };

        // Click right on the split divider (x = 500) and drag across the viewport.
        let click_pt = (500.0, 333.0);
        let maybe_geom = snapshot_geom();
        let maybe_mode = snapshot_mode();
        assert!(matches!(maybe_mode, Some(ViewMode::SplitCompare { .. })));
        if let (Some(geom), Some(ViewMode::SplitCompare { split_x })) = (maybe_geom, maybe_mode) {
            assert!(hit_test_split_divider(click_pt, split_x, geom));
            emit(split_x_for_viewport_pt((640.0, 333.0), geom));
        }

        // Verify updated split_x persisted cleanly without panicking.
        match snapshot_mode() {
            Some(ViewMode::SplitCompare { split_x }) => {
                assert!((split_x - 0.64).abs() < 0.01, "expected ~0.64, got {split_x}");
            }
            other => panic!("unexpected view_mode: {other:?}"),
        }
    }

    #[test]
    fn multi_focus_shift_click_drag_and_right_click_remove_never_double_borrows_state() {
        let state: Rc<RefCell<Option<ViewportHudState>>> = Rc::new(RefCell::new(Some(ViewportHudState {
            img_w: 1440,
            img_h: 960,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
            focus_uv: [0.3, 0.5],
            focus_points: vec![[0.3, 0.5]],
            advanced_mode: true,
            view_mode: ViewMode::Rendered,
            effective_bypass: false,
            telemetry_text: "8.2 ms".to_string(),
            telemetry_busy: false,
        })));

        let snapshot_ctx = || {
            let st = state.borrow();
            let s = st.as_ref()?;
            let geom = ViewportGeometry {
                view_w: 1000.0,
                view_h: 666.0,
                img_w: s.img_w as f32,
                img_h: s.img_h as f32,
                banner_h: s.banner_h,
                transform: s.transform,
            };
            Some((geom, s.advanced_mode, s.focus_points.clone()))
        };

        // 1. Shift+Click adds focus point #2 and synchronously re-borrows `state` mutably via update_hud.
        if let Some((geom, adv, _)) = snapshot_ctx() {
            assert!(adv);
            let (u, v) = viewport_pt_to_image_uv((720.0, 200.0), geom);
            state.borrow_mut().as_mut().unwrap().focus_points.push([u, v]);
        }
        assert_eq!(state.borrow().as_ref().unwrap().focus_points.len(), 2);

        // 2. Left-Click within 22pt grabs focus point #2 and drags it cleanly.
        if let Some((geom, _, pts)) = snapshot_ctx() {
            let hit = hit_test_focus_point((724.0, 204.0), &pts, geom);
            assert_eq!(hit, Some(1));
            let (u, v) = viewport_pt_to_image_uv((800.0, 300.0), geom);
            state.borrow_mut().as_mut().unwrap().focus_points[1] = [u, v];
        }

        // 3. Right-Click within 22pt on focus point #2 deletes it cleanly without double-borrowing.
        if let Some((geom, _, pts)) = snapshot_ctx() {
            let hit = hit_test_focus_point((800.0, 300.0), &pts, geom);
            assert_eq!(hit, Some(1));
            state.borrow_mut().as_mut().unwrap().focus_points.remove(1);
        }
        assert_eq!(state.borrow().as_ref().unwrap().focus_points.len(), 1);
    }
}
