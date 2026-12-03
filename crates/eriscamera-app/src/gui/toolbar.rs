//! Native macOS Unified `NSToolbar` (`ErisCameraToolbarDelegate` + `ToolbarController`)
//! with authentic macOS toolbar buttons, SF Symbols, View Mode `NSSegmentedControl`, and
//! Prominent Export action.

use std::cell::OnceCell;
use std::rc::Rc;

use eriscamera_render::ViewMode;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSBezelStyle, NSButton, NSButtonType, NSCellImagePosition, NSColor, NSControlStateValueOff, NSControlStateValueOn,
    NSSegmentStyle, NSSegmentSwitchTracking, NSSegmentedControl, NSToolbar, NSToolbarDelegate, NSToolbarDisplayMode,
    NSToolbarFlexibleSpaceItemIdentifier, NSToolbarItem, NSToolbarItemIdentifier, NSToolbarItemStyle,
};
use objc2_foundation::{NSArray, NSObject, NSObjectProtocol, NSString, ns_string};

use crate::gui::controls::{Action, SegmentedAction, ToggleAction};
use crate::gui::inspector::UiAction;
use crate::theme::{color_accent, sf_symbol_image, weight_medium};

const TOOLBAR_ID: &str = "ErisCameraMainToolbar";
const ITEM_OPEN: &str = "eriscamera.open";
const ITEM_SAMPLE: &str = "eriscamera.sample";
const ITEM_VIEW_MODE: &str = "eriscamera.view_mode";
const ITEM_LENS_PICKER: &str = "eriscamera.lens_picker";
const ITEM_LENS_LAB: &str = "eriscamera.lens_lab";
const ITEM_ADVANCED: &str = "eriscamera.advanced";
const ITEM_EXPORT: &str = "eriscamera.export";

/// Maps a [`ViewMode`] to the 4-segment toolbar `NSSegmentedControl` index.
#[inline]
pub const fn view_mode_segment_index(mode: ViewMode) -> usize {
    match mode {
        ViewMode::Rendered => 0,
        ViewMode::Bypass => 1,
        ViewMode::SplitCompare { .. } => 2,
        ViewMode::DepthHeatmap => 3,
    }
}

/// Maps a toolbar `NSSegmentedControl` index to its corresponding [`ViewMode`].
#[inline]
pub fn view_mode_from_segment(index: isize, saved_split_x: f32) -> Option<ViewMode> {
    match index {
        0 => Some(ViewMode::Rendered),
        1 => Some(ViewMode::Bypass),
        2 => Some(ViewMode::SplitCompare { split_x: saved_split_x.clamp(0.02, 0.98) }),
        3 => Some(ViewMode::DepthHeatmap),
        _ => None,
    }
}

#[derive(Default)]
pub struct ToolbarDelegateIvars {
    mtm: OnceCell<MainThreadMarker>,
    open_action: OnceCell<Retained<Action>>,
    sample_action: OnceCell<Retained<Action>>,
    lens_picker_action: OnceCell<Retained<Action>>,
    lens_lab_action: OnceCell<Retained<Action>>,
    export_action: OnceCell<Retained<Action>>,
    view_mode_control: OnceCell<Retained<NSSegmentedControl>>,
    advanced_button: OnceCell<Retained<NSButton>>,
}

define_class!(
    /// Native AppKit `NSToolbarDelegate` providing ErisCamera's unified toolbar items.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraToolbarDelegate"]
    #[ivars = ToolbarDelegateIvars]
    pub struct ToolbarDelegate;

    unsafe impl NSObjectProtocol for ToolbarDelegate {}

    unsafe impl NSToolbarDelegate for ToolbarDelegate {
        #[unsafe(method_id(toolbarDefaultItemIdentifiers:))]
        fn toolbar_default_item_identifiers(&self, _toolbar: &NSToolbar) -> Retained<NSArray<NSToolbarItemIdentifier>> {
            default_item_identifiers()
        }

        #[unsafe(method_id(toolbarAllowedItemIdentifiers:))]
        fn toolbar_allowed_item_identifiers(&self, _toolbar: &NSToolbar) -> Retained<NSArray<NSToolbarItemIdentifier>> {
            default_item_identifiers()
        }

        #[unsafe(method_id(toolbar:itemForItemIdentifier:willBeInsertedIntoToolbar:))]
        fn toolbar_item_for_identifier(
            &self,
            _toolbar: &NSToolbar,
            item_identifier: &NSToolbarItemIdentifier,
            _flag: bool,
        ) -> Option<Retained<NSToolbarItem>> {
            self.build_toolbar_item(item_identifier)
        }
    }
);

impl ToolbarDelegate {
    fn build_toolbar_item(&self, item_identifier: &NSToolbarItemIdentifier) -> Option<Retained<NSToolbarItem>> {
        let mtm = *self.ivars().mtm.get()?;
        let id_str = item_identifier.to_string();
        match id_str.as_str() {
            ITEM_OPEN => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Open"));
                item.setPaletteLabel(ns_string!("Open Photograph"));
                item.setToolTip(Some(ns_string!("Open Photograph (⌘O)")));
                item.setBordered(true);
                item.setAutovalidates(false);
                if let Some(img) = sf_symbol_image("photo.on.rectangle.angled", 15.0, weight_medium(), "Open") {
                    item.setImage(Some(&img));
                }
                if let Some(target) = self.ivars().open_action.get() {
                    let obj: &AnyObject = target;
                    unsafe {
                        item.setTarget(Some(obj));
                        item.setAction(Some(sel!(run:)));
                    }
                }
                Some(item)
            }
            ITEM_SAMPLE => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Sample"));
                item.setPaletteLabel(ns_string!("Studio HDR Sample"));
                item.setToolTip(Some(ns_string!("Load Studio HDR Sample (⇧⌘S)")));
                item.setBordered(true);
                item.setAutovalidates(false);
                if let Some(img) = sf_symbol_image("sparkles", 15.0, weight_medium(), "Studio Sample") {
                    item.setImage(Some(&img));
                }
                if let Some(target) = self.ivars().sample_action.get() {
                    let obj: &AnyObject = target;
                    unsafe {
                        item.setTarget(Some(obj));
                        item.setAction(Some(sel!(run:)));
                    }
                }
                Some(item)
            }
            ITEM_VIEW_MODE => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("View"));
                item.setPaletteLabel(ns_string!("View Mode"));
                item.setAutovalidates(false);
                if let Some(seg) = self.ivars().view_mode_control.get() {
                    item.setView(Some(seg));
                }
                Some(item)
            }
            ITEM_LENS_PICKER => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Lenses"));
                item.setPaletteLabel(ns_string!("Lens Library"));
                item.setToolTip(Some(ns_string!("Browse Visual Lens Library (⌘K)")));
                item.setBordered(true);
                item.setAutovalidates(false);
                if let Some(img) = sf_symbol_image("camera.aperture", 15.0, weight_medium(), "Lens Library")
                    .or_else(|| sf_symbol_image("square.grid.2x2", 15.0, weight_medium(), "Lens Library"))
                {
                    item.setImage(Some(&img));
                }
                if let Some(target) = self.ivars().lens_picker_action.get() {
                    let obj: &AnyObject = target;
                    unsafe {
                        item.setTarget(Some(obj));
                        item.setAction(Some(sel!(run:)));
                    }
                }
                Some(item)
            }
            ITEM_LENS_LAB => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Lens Lab"));
                item.setPaletteLabel(ns_string!("Open Lens Lab"));
                item.setToolTip(Some(ns_string!("Open Live Lens Designer (⌘L)")));
                item.setBordered(true);
                item.setAutovalidates(false);
                if let Some(img) = sf_symbol_image("eyeglasses", 15.0, weight_medium(), "Lens Lab")
                    .or_else(|| sf_symbol_image("opticaldisc", 15.0, weight_medium(), "Lens Lab"))
                {
                    item.setImage(Some(&img));
                }
                if let Some(target) = self.ivars().lens_lab_action.get() {
                    let obj: &AnyObject = target;
                    unsafe {
                        item.setTarget(Some(obj));
                        item.setAction(Some(sel!(run:)));
                    }
                }
                Some(item)
            }
            ITEM_ADVANCED => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Advanced"));
                item.setPaletteLabel(ns_string!("Advanced Optical Lab"));
                item.setToolTip(Some(ns_string!("Toggle Advanced Optical Lab Controls (⌘⇧A)")));
                item.setAutovalidates(false);
                if let Some(btn) = self.ivars().advanced_button.get() {
                    if item.respondsToSelector(sel!(setStyle:)) {
                        btn.setBezelStyle(NSBezelStyle::Toolbar);
                    } else {
                        btn.setBezelStyle(NSBezelStyle::Push);
                    }
                    btn.sizeToFit();
                    item.setView(Some(btn));
                }
                Some(item)
            }
            ITEM_EXPORT => {
                let item = NSToolbarItem::initWithItemIdentifier(NSToolbarItem::alloc(mtm), item_identifier);
                item.setLabel(ns_string!("Export"));
                item.setPaletteLabel(ns_string!("Export Photograph"));
                item.setToolTip(Some(ns_string!("Export Full-Resolution Photograph (⌘E)")));
                item.setAutovalidates(false);
                let img = sf_symbol_image("square.and.arrow.up", 14.0, weight_medium(), "Export");

                if let Some(target) = self.ivars().export_action.get() {
                    let obj: &AnyObject = target;
                    let btn = if let Some(img) = img.as_deref() {
                        unsafe {
                            NSButton::buttonWithTitle_image_target_action(
                                ns_string!("Export…"),
                                img,
                                Some(obj),
                                Some(sel!(run:)),
                                mtm,
                            )
                        }
                    } else {
                        unsafe {
                            NSButton::buttonWithTitle_target_action(
                                ns_string!("Export…"),
                                Some(obj),
                                Some(sel!(run:)),
                                mtm,
                            )
                        }
                    };
                    btn.setImagePosition(NSCellImagePosition::ImageLeading);
                    if item.respondsToSelector(sel!(setStyle:)) {
                        // macOS 26 Tahoe native prominent Liquid Glass toolbar button showing icon + title.
                        btn.setBezelStyle(NSBezelStyle::Toolbar);
                        btn.sizeToFit();
                        item.setView(Some(&btn));
                        item.setStyle(NSToolbarItemStyle::Prominent);
                    } else {
                        // macOS 14/15 fallback: prominent accented native NSButton inside toolbar item.
                        btn.setBezelStyle(NSBezelStyle::Push);
                        btn.setBezelColor(Some(&color_accent()));
                        btn.setContentTintColor(Some(&NSColor::whiteColor()));
                        btn.sizeToFit();
                        item.setView(Some(&btn));
                    }
                }
                Some(item)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        mtm: MainThreadMarker,
        open_action: Retained<Action>,
        sample_action: Retained<Action>,
        lens_picker_action: Retained<Action>,
        lens_lab_action: Retained<Action>,
        export_action: Retained<Action>,
        view_mode_control: Retained<NSSegmentedControl>,
        advanced_button: Retained<NSButton>,
    ) -> Retained<Self> {
        let ivars = ToolbarDelegateIvars::default();
        let _ = ivars.mtm.set(mtm);
        let _ = ivars.open_action.set(open_action);
        let _ = ivars.sample_action.set(sample_action);
        let _ = ivars.lens_picker_action.set(lens_picker_action);
        let _ = ivars.lens_lab_action.set(lens_lab_action);
        let _ = ivars.export_action.set(export_action);
        let _ = ivars.view_mode_control.set(view_mode_control);
        let _ = ivars.advanced_button.set(advanced_button);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

fn default_item_identifiers() -> Retained<NSArray<NSToolbarItemIdentifier>> {
    let flex: &NSToolbarItemIdentifier = unsafe { NSToolbarFlexibleSpaceItemIdentifier };
    let open = NSString::from_str(ITEM_OPEN);
    let sample = NSString::from_str(ITEM_SAMPLE);
    let view_mode = NSString::from_str(ITEM_VIEW_MODE);
    let lens_picker = NSString::from_str(ITEM_LENS_PICKER);
    let lens_lab = NSString::from_str(ITEM_LENS_LAB);
    let advanced = NSString::from_str(ITEM_ADVANCED);
    let export = NSString::from_str(ITEM_EXPORT);
    NSArray::from_slice(&[&*open, &*sample, flex, &*view_mode, flex, &*lens_picker, &*lens_lab, &*advanced, &*export])
}

/// Owns the live `NSToolbar`, its delegate, and all retained toolbar action targets.
pub struct ToolbarController {
    pub toolbar: Retained<NSToolbar>,
    _delegate: Retained<ToolbarDelegate>,
    view_mode_control: Retained<NSSegmentedControl>,
    _view_mode_action: Retained<SegmentedAction>,
    advanced_button: Retained<NSButton>,
    _advanced_action: Retained<ToggleAction>,
}

impl ToolbarController {
    /// Constructs ErisCamera's native Unified `NSToolbar` wired to `on_action`.
    pub fn new(mtm: MainThreadMarker, initial_advanced: bool, on_action: Rc<dyn Fn(UiAction)>) -> Self {
        let cb_open = Rc::clone(&on_action);
        let open_action = Action::new(mtm, move || cb_open(UiAction::OpenPhoto));

        let cb_sample = Rc::clone(&on_action);
        let sample_action = Action::new(mtm, move || cb_sample(UiAction::LoadStudioSample));

        let cb_picker = Rc::clone(&on_action);
        let lens_picker_action = Action::new(mtm, move || cb_picker(UiAction::OpenLensPicker));

        let cb_lab = Rc::clone(&on_action);
        let lens_lab_action = Action::new(mtm, move || cb_lab(UiAction::OpenLensEditor));

        let cb_export = Rc::clone(&on_action);
        let export_action = Action::new(mtm, move || cb_export(UiAction::ExportPhoto));

        let cb_adv = Rc::clone(&on_action);
        let advanced_action = ToggleAction::new(mtm, move |enabled| cb_adv(UiAction::SetAdvancedMode(enabled)));

        let adv_img = sf_symbol_image("atom", 14.0, weight_medium(), "Advanced")
            .or_else(|| sf_symbol_image("slider.horizontal.3", 14.0, weight_medium(), "Advanced"));
        let adv_target: &AnyObject = &advanced_action;
        let advanced_button = if let Some(img) = adv_img.as_deref() {
            unsafe {
                NSButton::buttonWithTitle_image_target_action(
                    ns_string!("Advanced"),
                    img,
                    Some(adv_target),
                    Some(sel!(toggled:)),
                    mtm,
                )
            }
        } else {
            unsafe {
                NSButton::buttonWithTitle_target_action(
                    ns_string!("Advanced"),
                    Some(adv_target),
                    Some(sel!(toggled:)),
                    mtm,
                )
            }
        };
        advanced_button.setButtonType(NSButtonType::PushOnPushOff);
        advanced_button.setImagePosition(NSCellImagePosition::ImageLeading);
        advanced_button.setToolTip(Some(ns_string!("Toggle Advanced Optical Lab Controls (⌘⇧A)")));
        apply_advanced_button_style(&advanced_button, initial_advanced);

        let cb_mode = Rc::clone(&on_action);
        let view_mode_action = SegmentedAction::new(mtm, move |idx| {
            if let Some(mode) = view_mode_from_segment(idx, 0.5) {
                cb_mode(UiAction::SetViewMode(mode));
            }
        });

        let segments: [(&str, &str, &str); 4] = [
            ("camera.filters", "Rendered", "Rendered (⌘1)"),
            ("eye", "Original", "Original / Bypass (⌘2)"),
            ("rectangle.split.2x1", "Split Compare", "Side-by-Side Split Compare (⌘4)"),
            ("square.3.layers.3d", "Depth Map", "Depth Pro 2 Map (⌘3)"),
        ];

        let mut images = Vec::with_capacity(segments.len());
        for (sym, desc, _) in segments {
            if let Some(img) = sf_symbol_image(sym, 14.0, weight_medium(), desc) {
                images.push(img);
            }
        }

        let target_obj: &AnyObject = &view_mode_action;
        let view_mode_control = if images.len() == segments.len() {
            let arr = NSArray::from_retained_slice(&images);
            unsafe {
                NSSegmentedControl::segmentedControlWithImages_trackingMode_target_action(
                    &arr,
                    NSSegmentSwitchTracking::SelectOne,
                    Some(target_obj),
                    Some(sel!(changed:)),
                    mtm,
                )
            }
        } else {
            let labels: Vec<Retained<NSString>> = segments.iter().map(|(_, d, _)| NSString::from_str(d)).collect();
            let arr = NSArray::from_retained_slice(&labels);
            unsafe {
                NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
                    &arr,
                    NSSegmentSwitchTracking::SelectOne,
                    Some(target_obj),
                    Some(sel!(changed:)),
                    mtm,
                )
            }
        };

        view_mode_control.setSegmentStyle(NSSegmentStyle::Automatic);
        for (i, (_, _, tooltip)) in segments.iter().enumerate() {
            view_mode_control.setToolTip_forSegment(Some(&NSString::from_str(tooltip)), i as isize);
            view_mode_control.setWidth_forSegment(32.0, i as isize);
        }
        view_mode_control.setSelectedSegment(0);
        view_mode_control.sizeToFit();

        let delegate = ToolbarDelegate::new(
            mtm,
            open_action,
            sample_action,
            lens_picker_action,
            lens_lab_action,
            export_action,
            view_mode_control.clone(),
            advanced_button.clone(),
        );

        let toolbar = NSToolbar::initWithIdentifier(NSToolbar::alloc(mtm), &NSString::from_str(TOOLBAR_ID));
        toolbar.setDisplayMode(NSToolbarDisplayMode::IconOnly);
        toolbar.setAllowsUserCustomization(false);
        toolbar.setAutosavesConfiguration(false);
        toolbar.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

        Self {
            toolbar,
            _delegate: delegate,
            view_mode_control,
            _view_mode_action: view_mode_action,
            advanced_button,
            _advanced_action: advanced_action,
        }
    }

    /// Keeps the toolbar's View Mode segmented control synchronized with the active [`ViewMode`].
    pub fn sync_view_mode(&self, mode: ViewMode) {
        let idx = view_mode_segment_index(mode) as isize;
        if self.view_mode_control.selectedSegment() != idx {
            self.view_mode_control.setSelectedSegment(idx);
        }
    }

    /// Keeps the toolbar's native `Advanced` toggle button synchronized with `advanced_mode`.
    pub fn sync_advanced_mode(&self, enabled: bool) {
        apply_advanced_button_style(&self.advanced_button, enabled);
    }
}

fn apply_advanced_button_style(btn: &NSButton, enabled: bool) {
    let target_state = if enabled { NSControlStateValueOn } else { NSControlStateValueOff };
    if btn.state() != target_state {
        btn.setState(target_state);
    }
    if enabled {
        btn.setContentTintColor(Some(&color_accent()));
    } else {
        btn.setContentTintColor(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_mode_segment_roundtrip_preserves_split_x() {
        assert_eq!(view_mode_segment_index(ViewMode::Rendered), 0);
        assert_eq!(view_mode_segment_index(ViewMode::Bypass), 1);
        assert_eq!(view_mode_segment_index(ViewMode::SplitCompare { split_x: 0.65 }), 2);
        assert_eq!(view_mode_segment_index(ViewMode::DepthHeatmap), 3);

        assert_eq!(view_mode_from_segment(0, 0.7), Some(ViewMode::Rendered));
        assert_eq!(view_mode_from_segment(1, 0.7), Some(ViewMode::Bypass));
        assert_eq!(view_mode_from_segment(2, 0.7), Some(ViewMode::SplitCompare { split_x: 0.7 }));
        assert_eq!(view_mode_from_segment(2, -1.0), Some(ViewMode::SplitCompare { split_x: 0.02 }));
        assert_eq!(view_mode_from_segment(3, 0.7), Some(ViewMode::DepthHeatmap));
        assert_eq!(view_mode_from_segment(99, 0.5), None);
    }
}
