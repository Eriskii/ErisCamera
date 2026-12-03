//! Pure-Rust native macOS AppKit + Metal camera-instrument GUI.

#![cfg(target_os = "macos")]

pub mod controls;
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
/// Opens `initial_photo` asynchronously if provided, or starts straight into the interactive
/// Studio HDR Sample scene with live ray-traced optical bokeh and focus reticle.
pub fn run(initial_photo: Option<PathBuf>) -> Result<(), String> {
    let mtm = MainThreadMarker::new().ok_or_else(|| "ErisCamera GUI must run on the main thread".to_string())?;
    let ctrl = AppController::new(mtm)?;
    let _session = build_main_window(mtm, &ctrl)?;

    // Always render the interactive Studio HDR Sample first so the window opens instantaneously
    // with live Metal bokeh; if a photo path was provided, load & estimate depth asynchronously.
    ctrl.load_studio_sample();
    if let Some(photo_path) = initial_photo {
        ctrl.open_photo_async(photo_path);
    }

    NSApplication::sharedApplication(mtm).run();
    ctrl.detach_surface();
    Ok(())
}
