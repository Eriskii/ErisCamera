//! Native macOS AppKit controls, closure action targets, semantic labels, adaptive appearance
//! cards, native `NSBox` separators, `NSButton` / `NSSegmentedControl` factories, and sliders.

use std::cell::{Cell, OnceCell};
use std::rc::Rc;

use block2::StackBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAppearanceCustomization, NSApplication, NSBezelStyle, NSBox, NSBoxType, NSButton, NSColor, NSControl,
    NSControlSize, NSControlStateValueOff, NSControlStateValueOn, NSEvent, NSEventType, NSFont, NSLineBreakMode,
    NSPopUpButton, NSResponder, NSSegmentDistribution, NSSegmentStyle, NSSegmentSwitchTracking, NSSegmentedControl,
    NSSlider, NSTextAlignment, NSTextField, NSTextFieldBezelStyle, NSTrackingArea, NSTrackingAreaOptions, NSView,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSObject, NSObjectProtocol, NSString};

use crate::theme::{
    BENCH_BG, Rgba, cg_color, color_accent, color_label, color_quaternary_label, color_secondary_label,
    color_separator, color_status_busy, color_status_inactive, color_status_ready, disable_ca_actions, font_digits,
    font_ui, weight_medium, weight_regular, weight_semibold,
};

define_class!(
    /// Objective-C target invoking a Rust closure on menu item, button, or toolbar activation.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraAction"]
    #[ivars = Rc<dyn Fn()>]
    pub struct Action;

    impl Action {
        #[unsafe(method(run:))]
        fn run(&self, _sender: Option<&AnyObject>) {
            let cb = Rc::clone(self.ivars());
            cb();
        }
    }
);

impl Action {
    pub fn new(mtm: MainThreadMarker, f: impl Fn() + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn()>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with an `NSSlider`'s current `f64` value.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraSliderAction"]
    #[ivars = Rc<dyn Fn(f64)>]
    pub struct SliderAction;

    impl SliderAction {
        #[unsafe(method(changed:))]
        fn changed(&self, sender: &NSSlider) {
            let val = sender.doubleValue();
            let cb = Rc::clone(self.ivars());
            cb(val);
        }
    }
);

impl SliderAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(f64) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(f64)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with an `NSSegmentedControl`'s selected segment index.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraSegmentedAction"]
    #[ivars = Rc<dyn Fn(isize)>]
    pub struct SegmentedAction;

    impl SegmentedAction {
        #[unsafe(method(changed:))]
        fn changed(&self, sender: &NSSegmentedControl) {
            let idx = sender.selectedSegment();
            let cb = Rc::clone(self.ivars());
            cb(idx);
        }
    }
);

impl SegmentedAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(isize) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(isize)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with an `NSSlider`'s current `f64` value and
    /// whether the mouse is currently mid-drag (`true`) or released (`false`).
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraSliderDragAction"]
    #[ivars = Rc<dyn Fn(f64, bool)>]
    pub struct SliderDragAction;

    impl SliderDragAction {
        #[unsafe(method(changed:))]
        fn changed(&self, sender: &NSSlider) {
            let val = sender.doubleValue();
            let mtm = MainThreadMarker::from(self);
            let is_live_drag = NSApplication::sharedApplication(mtm).currentEvent().is_some_and(|ev| {
                matches!(ev.r#type(), NSEventType::LeftMouseDown | NSEventType::LeftMouseDragged)
            });
            let cb = Rc::clone(self.ivars());
            cb(val, is_live_drag);
        }
    }
);

impl SliderDragAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(f64, bool) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(f64, bool)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with a toggle/checkbox `NSButton`'s boolean state.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraToggleAction"]
    #[ivars = Rc<dyn Fn(bool)>]
    pub struct ToggleAction;

    impl ToggleAction {
        #[unsafe(method(toggled:))]
        fn toggled(&self, sender: &NSButton) {
            let checked = sender.state() == NSControlStateValueOn;
            let cb = Rc::clone(self.ivars());
            cb(checked);
        }
    }
);

impl ToggleAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(bool) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(bool)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with an `NSPopUpButton`'s selected index.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraPopUpAction"]
    #[ivars = Rc<dyn Fn(isize)>]
    pub struct PopUpAction;

    impl PopUpAction {
        #[unsafe(method(selected:))]
        fn selected(&self, sender: &NSPopUpButton) {
            let idx = sender.indexOfSelectedItem();
            let cb = Rc::clone(self.ivars());
            cb(idx);
        }
    }
);

impl PopUpAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(isize) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(isize)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Objective-C target invoking a Rust closure with an editable `NSTextField`'s string value.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraTextFieldAction"]
    #[ivars = Rc<dyn Fn(String)>]
    pub struct TextFieldAction;

    impl TextFieldAction {
        #[unsafe(method(committed:))]
        fn committed(&self, sender: &NSTextField) {
            let text = sender.stringValue().to_string();
            let cb = Rc::clone(self.ivars());
            cb(text);
        }
    }
);

impl TextFieldAction {
    pub fn new(mtm: MainThreadMarker, f: impl Fn(String) + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Rc::new(f) as Rc<dyn Fn(String)>);
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    /// Transparent top-left flipped `NSView` container so vertical inspector layouts flow top-to-bottom.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraFlippedView"]
    pub struct FlippedView;

    impl FlippedView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }
    }

    unsafe impl NSObjectProtocol for FlippedView {}
);

impl FlippedView {
    pub fn new(mtm: MainThreadMarker, frame: CGRect, bg: Option<Rgba>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        if let Some(color) = bg {
            this.setWantsLayer(true);
            if let Some(layer) = this.layer() {
                layer.setBackgroundColor(Some(&cg_color(color)));
            }
        }
        this
    }
}

#[derive(Default)]
pub struct LensCardIvars {
    selected: Cell<bool>,
    hovered: Cell<bool>,
    pressed: Cell<bool>,
    on_click: OnceCell<Rc<dyn Fn()>>,
}

define_class!(
    /// Native macOS appearance-adaptive selectable lens card for the 2×3 inspector lens grid.
    ///
    /// Automatically adapts fills, borders, and accent selection tints across macOS Light Mode,
    /// Dark Mode, and System Accent Color changes via `updateLayer` + `effectiveAppearance`.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraLensCardView"]
    #[ivars = LensCardIvars]
    pub struct LensCardView;

    impl LensCardView {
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
            self.apply_layer_colors();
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
            let bounds = self.bounds();
            let inside = pt.x >= bounds.origin.x
                && pt.x <= bounds.origin.x + bounds.size.width
                && pt.y >= bounds.origin.y
                && pt.y <= bounds.origin.y + bounds.size.height;
            if inside && let Some(cb) = self.ivars().on_click.get().cloned() {
                cb();
            }
        }
    }

    unsafe impl NSObjectProtocol for LensCardView {}
);

impl LensCardView {
    pub fn new(
        mtm: MainThreadMarker,
        frame: CGRect,
        title: &str,
        subtitle: &str,
        on_click: impl Fn() + 'static,
    ) -> Retained<Self> {
        let ivars = LensCardIvars::default();
        let _ = ivars.on_click.set(Rc::new(on_click) as Rc<dyn Fn()>);

        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);

        let w = frame.size.width;
        let title_lbl =
            make_semantic_label(mtm, title, &font_ui(12.5, weight_semibold()), &color_label(), NSTextAlignment::Left);
        title_lbl.setFrame(CGRect::new(CGPoint::new(10.0, 8.0), CGSize::new(w - 20.0, 16.0)));
        this.addSubview(&title_lbl);

        let sub_lbl = make_semantic_label(
            mtm,
            subtitle,
            &font_digits(10.5, weight_regular()),
            &color_secondary_label(),
            NSTextAlignment::Left,
        );
        sub_lbl.setFrame(CGRect::new(CGPoint::new(10.0, 25.0), CGSize::new(w - 20.0, 14.0)));
        this.addSubview(&sub_lbl);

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
        this.apply_layer_colors();
        this
    }

    pub fn set_selected(&self, selected: bool) {
        if self.ivars().selected.replace(selected) != selected {
            self.setNeedsDisplay(true);
            self.apply_layer_colors();
        }
    }

    fn apply_layer_colors(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let selected = self.ivars().selected.get();
        let hovered = self.ivars().hovered.get();
        let pressed = self.ivars().pressed.get();
        let appearance = self.effectiveAppearance();

        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                layer.setCornerRadius(8.0);
                layer.setMasksToBounds(true);

                if selected {
                    let alpha = if pressed { 0.24 } else { 0.16 };
                    let bg = color_accent().colorWithAlphaComponent(alpha);
                    let border = color_accent();
                    layer.setBackgroundColor(Some(&bg.CGColor()));
                    layer.setBorderColor(Some(&border.CGColor()));
                    layer.setBorderWidth(1.5);
                } else {
                    let alpha = if pressed {
                        0.34
                    } else if hovered {
                        0.22
                    } else {
                        0.12
                    };
                    let bg = color_quaternary_label().colorWithAlphaComponent(alpha);
                    let border = color_separator();
                    layer.setBackgroundColor(Some(&bg.CGColor()));
                    layer.setBorderColor(Some(&border.CGColor()));
                    layer.setBorderWidth(1.0);
                }
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

define_class!(
    /// Dark optical bench container with an adaptive macOS hairline border that stays crisp
    /// in both Light Mode and Dark Mode while keeping polychromatic ray traces high-contrast.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraOpticalBenchView"]
    pub struct OpticalBenchContainerView;

    impl OpticalBenchContainerView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(wantsUpdateLayer))]
        fn wants_update_layer(&self) -> bool {
            true
        }

        #[unsafe(method(updateLayer))]
        fn update_layer(&self) {
            self.apply_layer_style();
        }

        #[unsafe(method(viewDidChangeEffectiveAppearance))]
        fn view_did_change_effective_appearance(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeEffectiveAppearance] };
            self.setNeedsDisplay(true);
        }
    }

    unsafe impl NSObjectProtocol for OpticalBenchContainerView {}
);

impl OpticalBenchContainerView {
    pub fn new(mtm: MainThreadMarker, frame: CGRect) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);
        this.apply_layer_style();
        this
    }

    fn apply_layer_style(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let appearance = self.effectiveAppearance();
        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                layer.setCornerRadius(8.0);
                layer.setMasksToBounds(true);
                layer.setBackgroundColor(Some(&cg_color(BENCH_BG)));
                layer.setBorderWidth(1.0);
                layer.setBorderColor(Some(&color_separator().CGColor()));
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

/// Semantic color state for [`StatusDotView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatusTone {
    #[default]
    Ready,
    Busy,
    Inactive,
}

#[derive(Default)]
pub struct StatusDotIvars {
    tone: Cell<StatusTone>,
}

define_class!(
    /// Crisp circular macOS semantic status indicator dot adapting automatically to appearance changes.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraStatusDotView"]
    #[ivars = StatusDotIvars]
    pub struct StatusDotView;

    impl StatusDotView {
        #[unsafe(method(wantsUpdateLayer))]
        fn wants_update_layer(&self) -> bool {
            true
        }

        #[unsafe(method(updateLayer))]
        fn update_layer(&self) {
            self.apply_dot_color();
        }

        #[unsafe(method(viewDidChangeEffectiveAppearance))]
        fn view_did_change_effective_appearance(&self) {
            let _: () = unsafe { msg_send![super(self), viewDidChangeEffectiveAppearance] };
            self.setNeedsDisplay(true);
        }
    }

    unsafe impl NSObjectProtocol for StatusDotView {}
);

impl StatusDotView {
    pub fn new(mtm: MainThreadMarker, frame: CGRect, tone: StatusTone) -> Retained<Self> {
        let ivars = StatusDotIvars { tone: Cell::new(tone) };
        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);
        this.apply_dot_color();
        this
    }

    pub fn set_tone(&self, tone: StatusTone) {
        if self.ivars().tone.replace(tone) != tone {
            self.setNeedsDisplay(true);
            self.apply_dot_color();
        }
    }

    fn apply_dot_color(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let tone = self.ivars().tone.get();
        let radius = self.bounds().size.width.min(self.bounds().size.height) * 0.5;
        let appearance = self.effectiveAppearance();
        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                let col = match tone {
                    StatusTone::Ready => color_status_ready(),
                    StatusTone::Busy => color_status_busy(),
                    StatusTone::Inactive => color_status_inactive(),
                };
                layer.setCornerRadius(radius);
                layer.setBackgroundColor(Some(&col.CGColor()));
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

#[derive(Default)]
pub struct StackRowIvars {
    selected: Cell<bool>,
    hovered: Cell<bool>,
    pressed: Cell<bool>,
    tag_label: OnceCell<Retained<NSTextField>>,
    spec_label: OnceCell<Retained<NSTextField>>,
    on_click: OnceCell<Rc<dyn Fn()>>,
}

define_class!(
    /// Native macOS appearance-adaptive selectable list row for the Lens Lab optical surface stack.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraStackRowView"]
    #[ivars = StackRowIvars]
    pub struct StackRowView;

    impl StackRowView {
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
            self.apply_layer_colors();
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
            let bounds = self.bounds();
            let inside = pt.x >= bounds.origin.x
                && pt.x <= bounds.origin.x + bounds.size.width
                && pt.y >= bounds.origin.y
                && pt.y <= bounds.origin.y + bounds.size.height;
            if inside && let Some(cb) = self.ivars().on_click.get().cloned() {
                cb();
            }
        }
    }

    unsafe impl NSObjectProtocol for StackRowView {}
);

impl StackRowView {
    pub fn new(
        mtm: MainThreadMarker,
        frame: CGRect,
        tag_text: &str,
        tag_color: &NSColor,
        spec_text: &str,
        selected: bool,
        on_click: impl Fn() + 'static,
    ) -> Retained<Self> {
        let ivars = StackRowIvars::default();
        ivars.selected.set(selected);
        let _ = ivars.on_click.set(Rc::new(on_click) as Rc<dyn Fn()>);

        let this = Self::alloc(mtm).set_ivars(ivars);
        let this: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        this.setWantsLayer(true);

        let w = frame.size.width;
        let tag_w = 104.0;
        let tag_lbl =
            make_semantic_label(mtm, tag_text, &font_digits(11.0, weight_semibold()), tag_color, NSTextAlignment::Left);
        tag_lbl.setFrame(CGRect::new(CGPoint::new(8.0, 5.5), CGSize::new(tag_w, 15.0)));
        this.addSubview(&tag_lbl);

        let spec_lbl = make_semantic_label(
            mtm,
            spec_text,
            &font_digits(10.8, weight_regular()),
            &color_label(),
            NSTextAlignment::Left,
        );
        spec_lbl.setFrame(CGRect::new(
            CGPoint::new(8.0 + tag_w + 4.0, 5.5),
            CGSize::new((w - tag_w - 20.0).max(40.0), 15.0),
        ));
        this.addSubview(&spec_lbl);

        let _ = this.ivars().tag_label.set(tag_lbl);
        let _ = this.ivars().spec_label.set(spec_lbl);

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
        this.apply_layer_colors();
        this
    }

    pub fn set_selected(&self, selected: bool) {
        if self.ivars().selected.replace(selected) != selected {
            self.setNeedsDisplay(true);
            self.apply_layer_colors();
        }
    }

    pub fn update_content(&self, tag_text: &str, tag_color: &NSColor, spec_text: &str) {
        if let Some(lbl) = self.ivars().tag_label.get() {
            lbl.setStringValue(&NSString::from_str(tag_text));
            lbl.setTextColor(Some(tag_color));
        }
        if let Some(lbl) = self.ivars().spec_label.get() {
            lbl.setStringValue(&NSString::from_str(spec_text));
        }
    }

    fn apply_layer_colors(&self) {
        let Some(layer) = self.layer() else {
            return;
        };
        let selected = self.ivars().selected.get();
        let hovered = self.ivars().hovered.get();
        let pressed = self.ivars().pressed.get();
        let appearance = self.effectiveAppearance();

        let block = StackBlock::new(|| {
            disable_ca_actions(|| {
                layer.setCornerRadius(6.0);
                layer.setMasksToBounds(true);

                if selected {
                    let alpha = if pressed { 0.28 } else { 0.20 };
                    let bg = color_accent().colorWithAlphaComponent(alpha);
                    let border = color_accent();
                    layer.setBackgroundColor(Some(&bg.CGColor()));
                    layer.setBorderColor(Some(&border.CGColor()));
                    layer.setBorderWidth(1.25);
                } else if hovered || pressed {
                    let alpha = if pressed { 0.26 } else { 0.14 };
                    let bg = color_quaternary_label().colorWithAlphaComponent(alpha);
                    layer.setBackgroundColor(Some(&bg.CGColor()));
                    layer.setBorderColor(None);
                    layer.setBorderWidth(0.0);
                } else {
                    let bg = color_quaternary_label().colorWithAlphaComponent(0.04);
                    layer.setBackgroundColor(Some(&bg.CGColor()));
                    layer.setBorderColor(None);
                    layer.setBorderWidth(0.0);
                }
            });
        });
        appearance.performAsCurrentDrawingAppearance(&block);
    }
}

type SliderFormatter = fn(f64) -> String;

struct SliderWidgets {
    container: Retained<FlippedView>,
    name_label: Retained<NSTextField>,
    value_label: Retained<NSTextField>,
    slider: Retained<NSSlider>,
    format: Rc<Cell<SliderFormatter>>,
}

#[allow(dead_code)]
enum SliderTarget {
    Simple(Retained<SliderAction>),
    Live(Retained<SliderDragAction>),
}

/// Native macOS labeled slider row (`label` + right-aligned tabular readout + system `NSSlider`).
pub struct LabeledSlider {
    pub container: Retained<FlippedView>,
    pub name_label: Retained<NSTextField>,
    pub slider: Retained<NSSlider>,
    pub value_label: Retained<NSTextField>,
    format: Rc<Cell<SliderFormatter>>,
    _action: SliderTarget,
}

impl LabeledSlider {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mtm: MainThreadMarker,
        width: f64,
        label: &str,
        min: f64,
        max: f64,
        initial: f64,
        format: SliderFormatter,
        on_change: impl Fn(f64) + 'static,
    ) -> Self {
        let w = Self::build_widgets(mtm, width, label, min, max, initial, format);

        let lbl_ref = w.value_label.clone();
        let fmt_ref = Rc::clone(&w.format);
        let action = SliderAction::new(mtm, move |v| {
            let f = fmt_ref.get();
            lbl_ref.setStringValue(&NSString::from_str(&f(v)));
            on_change(v);
        });
        let ctrl: &NSControl = &w.slider;
        let obj: &AnyObject = &action;
        unsafe {
            ctrl.setTarget(Some(obj));
            ctrl.setAction(Some(sel!(changed:)));
        }

        Self {
            container: w.container,
            name_label: w.name_label,
            slider: w.slider,
            value_label: w.value_label,
            format: w.format,
            _action: SliderTarget::Simple(action),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_live(
        mtm: MainThreadMarker,
        width: f64,
        label: &str,
        min: f64,
        max: f64,
        initial: f64,
        format: SliderFormatter,
        on_change: impl Fn(f64, bool) + 'static,
    ) -> Self {
        let w = Self::build_widgets(mtm, width, label, min, max, initial, format);

        let lbl_ref = w.value_label.clone();
        let fmt_ref = Rc::clone(&w.format);
        let action = SliderDragAction::new(mtm, move |v, is_live_drag| {
            let f = fmt_ref.get();
            lbl_ref.setStringValue(&NSString::from_str(&f(v)));
            on_change(v, is_live_drag);
        });
        let ctrl: &NSControl = &w.slider;
        let obj: &AnyObject = &action;
        unsafe {
            ctrl.setTarget(Some(obj));
            ctrl.setAction(Some(sel!(changed:)));
        }

        Self {
            container: w.container,
            name_label: w.name_label,
            slider: w.slider,
            value_label: w.value_label,
            format: w.format,
            _action: SliderTarget::Live(action),
        }
    }

    fn build_widgets(
        mtm: MainThreadMarker,
        width: f64,
        label: &str,
        min: f64,
        max: f64,
        initial: f64,
        format: SliderFormatter,
    ) -> SliderWidgets {
        let container = FlippedView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(width, 34.0)), None);
        let val_w = 88.0;
        let name_label =
            make_semantic_label(mtm, label, &font_ui(11.5, weight_regular()), &color_label(), NSTextAlignment::Left);
        name_label.setFrame(CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new((width - val_w).max(60.0), 15.0)));
        container.addSubview(&name_label);

        let value_label = make_semantic_label(
            mtm,
            &format(initial),
            &font_digits(11.0, weight_medium()),
            &color_secondary_label(),
            NSTextAlignment::Right,
        );
        value_label.setFrame(CGRect::new(CGPoint::new((width - val_w).max(60.0), 0.0), CGSize::new(val_w, 15.0)));
        container.addSubview(&value_label);

        let slider =
            unsafe { NSSlider::sliderWithValue_minValue_maxValue_target_action(initial, min, max, None, None, mtm) };
        slider.setControlSize(NSControlSize::Small);
        slider.setFrame(CGRect::new(CGPoint::new(0.0, 16.0), CGSize::new(width, 16.0)));
        slider.setContinuous(true);
        container.addSubview(&slider);

        SliderWidgets { container, name_label, value_label, slider, format: Rc::new(Cell::new(format)) }
    }

    pub fn set_value(&self, value: f64) {
        if (self.slider.doubleValue() - value).abs() > 1e-6 {
            self.slider.setDoubleValue(value);
        }
        let f = self.format.get();
        self.value_label.setStringValue(&NSString::from_str(&f(value)));
    }

    pub fn set_value_with_text(&self, slider_value: f64, display_text: &str) {
        if (self.slider.doubleValue() - slider_value).abs() > 1e-5 {
            self.slider.setDoubleValue(slider_value);
        }
        self.value_label.setStringValue(&NSString::from_str(display_text));
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.slider.setEnabled(enabled);
        let lbl_col = if enabled { color_label() } else { color_secondary_label() };
        self.name_label.setTextColor(Some(&lbl_col));
    }

    pub fn set_hidden(&self, hidden: bool) {
        self.container.setHidden(hidden);
    }

    pub fn reconfigure(&self, title: &str, min: f64, max: f64, format: fn(f64) -> String) {
        self.name_label.setStringValue(&NSString::from_str(title));
        self.slider.setMinValue(min);
        self.slider.setMaxValue(max);
        self.format.set(format);
    }

    pub fn set_width(&self, width: f64) {
        let val_w = 88.0;
        let orig = self.container.frame().origin;
        self.container.setFrame(CGRect::new(orig, CGSize::new(width, 34.0)));
        self.name_label.setFrame(CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new((width - val_w).max(60.0), 15.0)));
        self.value_label.setFrame(CGRect::new(CGPoint::new((width - val_w).max(60.0), 0.0), CGSize::new(val_w, 15.0)));
        self.slider.setFrame(CGRect::new(CGPoint::new(0.0, 16.0), CGSize::new(width, 16.0)));
    }
}

/// Creates a native macOS checkbox `NSButton` wired to a retained [`ToggleAction`] target.
pub fn make_checkbox(
    mtm: MainThreadMarker,
    frame: CGRect,
    title: &str,
    initial: bool,
    on_toggle: impl Fn(bool) + 'static,
) -> (Retained<NSButton>, Retained<ToggleAction>) {
    let action = ToggleAction::new(mtm, on_toggle);
    let obj: &AnyObject = &action;
    let button = unsafe {
        NSButton::checkboxWithTitle_target_action(&NSString::from_str(title), Some(obj), Some(sel!(toggled:)), mtm)
    };
    button.setControlSize(NSControlSize::Small);
    button.setFont(Some(&font_ui(11.5, weight_regular())));
    button.setState(if initial { NSControlStateValueOn } else { NSControlStateValueOff });
    button.setFrame(frame);
    (button, action)
}

/// Creates a native macOS `NSPopUpButton` wired to a retained [`PopUpAction`] target.
pub fn make_popup_button(
    mtm: MainThreadMarker,
    frame: CGRect,
    items: &[&str],
    size: NSControlSize,
    on_select: impl Fn(isize) + 'static,
) -> (Retained<NSPopUpButton>, Retained<PopUpAction>) {
    let action = PopUpAction::new(mtm, on_select);
    let popup = NSPopUpButton::initWithFrame_pullsDown(NSPopUpButton::alloc(mtm), frame, false);
    popup.setControlSize(size);
    if size == NSControlSize::Small {
        popup.setFont(Some(&font_ui(11.0, weight_regular())));
    }
    let ns_items: Vec<Retained<NSString>> = items.iter().map(|s| NSString::from_str(s)).collect();
    if !ns_items.is_empty() {
        popup.addItemsWithTitles(&NSArray::from_retained_slice(&ns_items));
    }
    let obj: &AnyObject = &action;
    unsafe {
        popup.setTarget(Some(obj));
        popup.setAction(Some(sel!(selected:)));
    }
    (popup, action)
}

/// Creates a native macOS editable `NSTextField` wired to a retained [`TextFieldAction`] target.
pub fn make_editable_text_field(
    mtm: MainThreadMarker,
    frame: CGRect,
    initial: &str,
    placeholder: &str,
    on_commit: impl Fn(String) + 'static,
) -> (Retained<NSTextField>, Retained<TextFieldAction>) {
    let action = TextFieldAction::new(mtm, on_commit);
    let field = NSTextField::initWithFrame(NSTextField::alloc(mtm), frame);
    field.setStringValue(&NSString::from_str(initial));
    field.setPlaceholderString(Some(&NSString::from_str(placeholder)));
    field.setEditable(true);
    field.setSelectable(true);
    field.setBezeled(true);
    field.setBezelStyle(NSTextFieldBezelStyle::RoundedBezel);
    field.setControlSize(NSControlSize::Small);
    field.setFont(Some(&font_ui(11.5, weight_regular())));
    field.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    let obj: &AnyObject = &action;
    unsafe {
        field.setTarget(Some(obj));
        field.setAction(Some(sel!(committed:)));
    }
    (field, action)
}

/// Creates a native macOS push `NSButton` wired to a retained [`Action`] target.
pub fn make_push_button(
    mtm: MainThreadMarker,
    frame: CGRect,
    title: &str,
    size: NSControlSize,
    on_click: impl Fn() + 'static,
) -> (Retained<NSButton>, Retained<Action>) {
    let action = Action::new(mtm, on_click);
    let obj: &AnyObject = &action;
    let button = unsafe {
        NSButton::buttonWithTitle_target_action(&NSString::from_str(title), Some(obj), Some(sel!(run:)), mtm)
    };
    button.setBezelStyle(NSBezelStyle::Push);
    button.setControlSize(size);
    if size == NSControlSize::Small {
        button.setFont(Some(&font_ui(11.0, weight_regular())));
    }
    button.setFrame(frame);
    (button, action)
}

/// Creates a native macOS `NSSegmentedControl` with evenly distributed text segments.
pub fn make_segmented_labels(
    mtm: MainThreadMarker,
    frame: CGRect,
    labels: &[&str],
    size: NSControlSize,
    font: &NSFont,
    on_select: impl Fn(isize) + 'static,
) -> (Retained<NSSegmentedControl>, Retained<SegmentedAction>) {
    let action = SegmentedAction::new(mtm, on_select);
    let obj: &AnyObject = &action;
    let ns_labels: Vec<Retained<NSString>> = labels.iter().map(|s| NSString::from_str(s)).collect();
    let arr = NSArray::from_retained_slice(&ns_labels);
    let seg = unsafe {
        NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
            &arr,
            NSSegmentSwitchTracking::SelectOne,
            Some(obj),
            Some(sel!(changed:)),
            mtm,
        )
    };
    seg.setSegmentStyle(NSSegmentStyle::Automatic);
    seg.setSegmentDistribution(NSSegmentDistribution::FillEqually);
    seg.setControlSize(size);
    seg.setFont(Some(font));
    seg.setFrame(frame);
    (seg, action)
}

/// Creates a native macOS 1pt separator (`NSBox` with `NSBoxType::Separator`).
pub fn make_separator(mtm: MainThreadMarker, frame: CGRect) -> Retained<NSBox> {
    let sep = NSBox::initWithFrame(NSBox::alloc(mtm), frame);
    sep.setBoxType(NSBoxType::Separator);
    sep
}

/// Creates a crisp single-line label `NSTextField` using a native semantic `NSColor`.
pub fn make_semantic_label(
    mtm: MainThreadMarker,
    text: &str,
    font: &NSFont,
    color: &NSColor,
    align: NSTextAlignment,
) -> Retained<NSTextField> {
    let field = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    field.setFont(Some(font));
    field.setTextColor(Some(color));
    field.setAlignment(align);
    field.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    field.setMaximumNumberOfLines(1);
    field
}
