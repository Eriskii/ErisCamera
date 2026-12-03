//! Native macOS `NSWindow` with Unified `NSToolbar`, automatic Light/Dark appearance,
//! `FullSizeContentView` vibrancy sidebar, native menu bar, and resize/close delegates.

use std::cell::OnceCell;
use std::rc::{Rc, Weak};

use eriscamera_render::ViewMode;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSBackingStoreType, NSEventModifierFlags,
    NSMenu, NSMenuItem, NSTitlebarSeparatorStyle, NSView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
    NSWindowToolbarStyle,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSNotification, NSObject, NSObjectProtocol, NSString, ns_string};

use crate::gui::controls::{Action, make_separator};
use crate::gui::inspector::{InspectorPanel, UiAction};
use crate::gui::state::{AppController, UiHandles};
use crate::gui::toolbar::ToolbarController;
use crate::gui::viewport::ViewportView;
use crate::theme::{DEFAULT_WIN_H, DEFAULT_WIN_W, MIN_WIN_H, MIN_WIN_W, SIDEBAR_WIDTH, TOOLBAR_HEIGHT_EST};

#[derive(Default)]
pub struct DelegateIvars {
    ctrl: OnceCell<Weak<AppController>>,
}

define_class!(
    /// Main window & application delegate handling resize, resign-key, and clean Metal teardown.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ErisCameraWindowDelegate"]
    #[ivars = DelegateIvars]
    pub struct AppWindowDelegate;

    unsafe impl NSObjectProtocol for AppWindowDelegate {}

    unsafe impl NSWindowDelegate for AppWindowDelegate {
        #[unsafe(method(windowDidResize:))]
        fn window_did_resize(&self, notification: &NSNotification) {
            let Some(obj) = notification.object() else {
                return;
            };
            let Ok(window) = obj.downcast::<NSWindow>() else {
                return;
            };
            let (full_w, full_h, safe_h) = window_layout_metrics(&window);
            if let Some(ctrl) = self.ivars().ctrl.get().and_then(Weak::upgrade) {
                ctrl.layout_for_window(full_w, full_h, safe_h);
            }
        }

        #[unsafe(method(windowDidResignKey:))]
        fn window_did_resign_key(&self, _notification: &NSNotification) {
            if let Some(ctrl) = self.ivars().ctrl.get().and_then(Weak::upgrade) {
                ctrl.on_window_resign_key();
            }
        }

        #[unsafe(method(windowWillClose:))]
        fn window_will_close(&self, _notification: &NSNotification) {
            if let Some(ctrl) = self.ivars().ctrl.get().and_then(Weak::upgrade) {
                ctrl.on_main_window_will_close();
            }
        }
    }

    unsafe impl NSApplicationDelegate for AppWindowDelegate {
        #[unsafe(method(applicationShouldTerminateAfterLastWindowClosed:))]
        fn should_terminate_after_last_window_closed(&self, _sender: &NSApplication) -> bool {
            true
        }
    }
);

impl AppWindowDelegate {
    fn new(mtm: MainThreadMarker, ctrl: Weak<AppController>) -> Retained<Self> {
        let ivars = DelegateIvars::default();
        let _ = ivars.ctrl.set(ctrl);
        let this = Self::alloc(mtm).set_ivars(ivars);
        unsafe { msg_send![super(this), init] }
    }
}

/// Computes `(full_width, full_height, safe_height_below_toolbar)` for a `FullSizeContentView` window.
fn window_layout_metrics(window: &NSWindow) -> (f64, f64, f64) {
    let safe = window.contentLayoutRect().size;
    let full = window.contentView().map(|v| v.bounds().size).unwrap_or(safe);
    let full_w = full.width.max(1.0);
    let full_h = full.height.max(1.0);
    let safe_h =
        if safe.height > 1.0 && safe.height <= full_h { safe.height } else { (full_h - TOOLBAR_HEIGHT_EST).max(1.0) };
    (full_w, full_h, safe_h)
}

/// Retains live AppKit window, delegate, and menu targets for the lifetime of the runloop.
pub struct MainWindowSession {
    _window: Retained<NSWindow>,
    _delegate: Retained<AppWindowDelegate>,
    _menu_actions: Vec<Retained<Action>>,
}

/// Builds and presents the native macOS `NSWindow`, Unified `NSToolbar`, vibrancy sidebar, and menu bar.
pub fn build_main_window(mtm: MainThreadMarker, ctrl: &Rc<AppController>) -> Result<MainWindowSession, String> {
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Regular);

    let style = NSWindowStyleMask::Titled
        | NSWindowStyleMask::Closable
        | NSWindowStyleMask::Miniaturizable
        | NSWindowStyleMask::Resizable
        | NSWindowStyleMask::FullSizeContentView;

    let content_rect = CGRect::new(CGPoint::ZERO, CGSize::new(DEFAULT_WIN_W, DEFAULT_WIN_H));
    let window = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm),
            content_rect,
            style,
            NSBackingStoreType::Buffered,
            false,
        )
    };
    unsafe { window.setReleasedWhenClosed(false) };
    window.setTitle(ns_string!("ErisCamera"));
    window.setSubtitle(ns_string!(""));
    window.setContentMinSize(CGSize::new(MIN_WIN_W, MIN_WIN_H));
    window.setToolbarStyle(NSWindowToolbarStyle::Unified);
    window.setTitlebarSeparatorStyle(NSTitlebarSeparatorStyle::Automatic);

    // Unified UI action callback routing Toolbar + Inspector -> AppController.
    let weak_ui = Rc::downgrade(ctrl);
    let on_ui_action: Rc<dyn Fn(UiAction)> = Rc::new(move |action| {
        if let Some(c) = weak_ui.upgrade() {
            c.handle_ui_action(action);
        }
    });

    // Attach real native Unified NSToolbar BEFORE computing contentLayoutRect().
    let initial_advanced = ctrl.advanced_mode();
    let toolbar = ToolbarController::new(mtm, initial_advanced, Rc::clone(&on_ui_action));
    window.setToolbar(Some(&toolbar.toolbar));

    let root = NSView::initWithFrame(NSView::alloc(mtm), content_rect);
    window.setContentView(Some(&root));

    let (full_w, full_h, safe_h) = window_layout_metrics(&window);
    let vp_w = (full_w - SIDEBAR_WIDTH - 1.0).max(1.0);

    // 1. Left live Metal viewport inset cleanly below the unified toolbar.
    let weak_vp = Rc::downgrade(ctrl);
    let viewport = ViewportView::new(mtm, CGRect::new(CGPoint::ZERO, CGSize::new(vp_w, safe_h)), move |event| {
        if let Some(c) = weak_vp.upgrade() {
            c.handle_viewport_event(event);
        }
    });
    root.addSubview(&viewport);

    // 2. Native 1pt vertical NSBox separator between viewport and frosted vibrancy sidebar.
    let divider = make_separator(mtm, CGRect::new(CGPoint::new(vp_w, 0.0), CGSize::new(1.0, full_h)));
    root.addSubview(&divider);

    // 3. Right frosted NSVisualEffectView sidebar spanning full window height behind trailing toolbar,
    //    with its inner transparent NSScrollView inset cleanly below the toolbar.
    let lenses = ctrl.lenses();
    let inspector = InspectorPanel::new(mtm, full_h, safe_h, &lenses, initial_advanced, Rc::clone(&on_ui_action));
    inspector.layout_for_bounds(vp_w + 1.0, full_h, safe_h);
    root.addSubview(&inspector.container);

    window.center();

    let delegate = AppWindowDelegate::new(mtm, Rc::downgrade(ctrl));
    window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

    let menu_actions = install_main_menu(mtm, &app, ctrl, &lenses);

    let vp_for_responder = viewport.clone();
    ctrl.attach_ui(UiHandles { window: window.clone(), toolbar, viewport, divider, inspector })?;

    window.makeKeyAndOrderFront(None);
    window.makeFirstResponder(Some(&vp_for_responder));

    // Re-sync layout & Retina backing pixel dimensions right after window presentation so Metal
    // renders at exact 2× backing resolution from frame 1.
    let (final_w, final_h, final_safe_h) = window_layout_metrics(&window);
    ctrl.layout_for_window(final_w, final_h, final_safe_h);
    vp_for_responder.sync_backing_and_notify();

    app.activate();

    Ok(MainWindowSession { _window: window, _delegate: delegate, _menu_actions: menu_actions })
}

fn install_main_menu(
    mtm: MainThreadMarker,
    app: &NSApplication,
    ctrl: &Rc<AppController>,
    lenses: &[eriscamera_optics::LensPrescription],
) -> Vec<Retained<Action>> {
    let mut actions = Vec::new();
    let main_menu = NSMenu::new(mtm);

    // Helper to add an item with closure + key equivalent + modifiers.
    let mut add_item = |menu: &NSMenu, title: &str, key: &str, mods: NSEventModifierFlags, f: Box<dyn Fn()>| {
        let target = Action::new(mtm, f);
        let item = unsafe {
            NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str(title),
                Some(sel!(run:)),
                &NSString::from_str(key),
            )
        };
        item.setKeyEquivalentModifierMask(mods);
        let obj: &AnyObject = &target;
        unsafe { item.setTarget(Some(obj)) };
        menu.addItem(&item);
        actions.push(target);
    };

    // 1. App menu ("ErisCamera")
    let app_menu_item = NSMenuItem::new(mtm);
    let app_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), ns_string!("ErisCamera"));
    let about_item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            ns_string!("About ErisCamera"),
            Some(sel!(orderFrontStandardAboutPanel:)),
            ns_string!(""),
        )
    };
    app_menu.addItem(&about_item);
    app_menu.addItem(&NSMenuItem::separatorItem(mtm));
    let quit_item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            ns_string!("Quit ErisCamera"),
            Some(sel!(terminate:)),
            ns_string!("q"),
        )
    };
    quit_item.setKeyEquivalentModifierMask(NSEventModifierFlags::Command);
    app_menu.addItem(&quit_item);
    app_menu_item.setSubmenu(Some(&app_menu));
    main_menu.addItem(&app_menu_item);

    // 2. File menu
    let file_item = NSMenuItem::new(mtm);
    let file_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), ns_string!("File"));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &file_menu,
            "Open Photo…",
            "o",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::OpenPhoto);
                }
            }),
        );
    }
    file_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &file_menu,
            "Export Rendered Photo…",
            "e",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ExportPhoto);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &file_menu,
            "Save Optical Ray Diagram…",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SaveRayDiagram);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &file_menu,
            "Save 7-λ PSF Gallery…",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SavePsfGallery);
                }
            }),
        );
    }
    file_item.setSubmenu(Some(&file_menu));
    main_menu.addItem(&file_item);

    // 3. View menu
    let view_item = NSMenuItem::new(mtm);
    let view_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), ns_string!("View"));
    for (title, key, mode) in [
        ("Rendered", "1", ViewMode::Rendered),
        ("Original (Bypass)", "2", ViewMode::Bypass),
        ("Depth Pro 2 Map", "3", ViewMode::DepthHeatmap),
        ("Split Compare", "4", ViewMode::SplitCompare { split_x: 0.5 }),
    ] {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            title,
            key,
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.set_view_mode(mode);
                }
            }),
        );
    }
    view_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            "Reset Focus Reticle",
            "r",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ResetFocus);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            "Reset Zoom to Fit",
            "0",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_viewport_event(crate::gui::viewport::ViewportEvent::ResetZoom);
                }
            }),
        );
    }
    view_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            "Realistic Materials (Tint & Haze)",
            "M",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ToggleRealisticMaterials);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            "Top Lens Banner",
            "B",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ToggleShowLensBanner);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &view_menu,
            "3D Lens Viewer…",
            "3",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::OpenLens3dViewer);
                }
            }),
        );
    }
    view_item.setSubmenu(Some(&view_menu));
    main_menu.addItem(&view_item);

    // 4. Lens menu
    let lens_item = NSMenuItem::new(mtm);
    let lens_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), ns_string!("Lens"));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Browse Visual Lens Library…",
            "k",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::OpenLensPicker);
                }
            }),
        );
    }
    lens_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Original / Native Capture",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SelectLens(None));
                }
            }),
        );
    }
    lens_menu.addItem(&NSMenuItem::separatorItem(mtm));
    for lens in lenses {
        let w = Rc::downgrade(ctrl);
        let id = lens.id.clone();
        add_item(
            &lens_menu,
            &lens.full_name,
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SelectLens(Some(id.clone())));
                }
            }),
        );
    }
    lens_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Toggle Advanced Optical Lab",
            "a",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ToggleAdvancedMode);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Open Lens Lab Editor…",
            "l",
            NSEventModifierFlags::Command,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::OpenLensEditor);
                }
            }),
        );
    }
    lens_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Import Lens (.zmx / .dat / .erislens)…",
            "i",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ImportLens);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &lens_menu,
            "Export Current Lens (.erislens)…",
            "e",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ExportLens);
                }
            }),
        );
    }
    lens_item.setSubmenu(Some(&lens_menu));
    main_menu.addItem(&lens_item);

    // 5. Film menu
    let film_item = NSMenuItem::new(mtm);
    let film_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), ns_string!("Film"));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Open Film Lab Designer…",
            "f",
            NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::OpenFilmEditor);
                }
            }),
        );
    }
    film_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Digital Sensor (No Film)",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SelectFilm(None));
                }
            }),
        );
    }
    let mut last_proc = None;
    for stock in eriscamera_film::builtin_films() {
        if last_proc != Some(stock.process) {
            film_menu.addItem(&NSMenuItem::separatorItem(mtm));
            last_proc = Some(stock.process);
        }
        let w = Rc::downgrade(ctrl);
        let id = stock.id.clone();
        let label = format!("{} · {} (ISO {})", stock.process.short_label(), stock.full_name, stock.iso);
        add_item(
            &film_menu,
            &label,
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SelectFilm(Some(id.clone())));
                }
            }),
        );
    }
    film_menu.addItem(&NSMenuItem::separatorItem(mtm));
    for stock in eriscamera_film::exotic_films() {
        let w = Rc::downgrade(ctrl);
        let id = stock.id.clone();
        let label = format!("Lab · {} (ISO {})", stock.full_name, stock.iso);
        add_item(
            &film_menu,
            &label,
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SelectFilm(Some(id.clone())));
                }
            }),
        );
    }
    film_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Import Film (.erisfilm)…",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ImportFilm);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Export Current Film (.erisfilm)…",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ExportFilm);
                }
            }),
        );
    }
    film_menu.addItem(&NSMenuItem::separatorItem(mtm));
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Save Film H&D & Emulsion Diagram…",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::SaveFilmDiagram);
                }
            }),
        );
    }
    {
        let w = Rc::downgrade(ctrl);
        add_item(
            &film_menu,
            "Reset Film Settings",
            "",
            NSEventModifierFlags::empty(),
            Box::new(move || {
                if let Some(c) = w.upgrade() {
                    c.handle_ui_action(UiAction::ResetFilm);
                }
            }),
        );
    }
    film_item.setSubmenu(Some(&film_menu));
    main_menu.addItem(&film_item);

    app.setMainMenu(Some(&main_menu));
    actions
}
