//! Pure-Rust native macOS AppKit + Metal camera-instrument GUI.

#![cfg(target_os = "macos")]

pub mod controls;
pub mod film_editor;
pub mod inspector;
pub mod lens_editor;
pub mod lens_picker;
pub mod lens_viewer_3d;
pub mod state;
pub mod toolbar;
pub mod viewport;
pub mod window;

use std::path::PathBuf;

use objc2::MainThreadMarker;
use objc2_app_kit::NSApplication;

use crate::gui::state::AppController;
use crate::gui::window::build_main_window;

/// Launches the native macOS AppKit dark camera-instrument GUI.
///
/// Opens `initial_photo` asynchronously if provided, or starts in a clean empty drop-zone state
/// ready to open any RAW, DNG, HEIC, JPEG, PNG, or TIFF photograph.
pub fn run(initial_photo: Option<PathBuf>) -> Result<(), String> {
    let mtm = MainThreadMarker::new().ok_or_else(|| "ErisCamera GUI must run on the main thread".to_string())?;
    let ctrl = AppController::new(mtm)?;
    let _session = build_main_window(mtm, &ctrl)?;

    ctrl.sync_initial_empty_ui();
    if let Some(photo_path) = initial_photo {
        ctrl.open_photo_async(photo_path);
    }

    NSApplication::sharedApplication(mtm).run();
    ctrl.detach_surface();
    Ok(())
}
