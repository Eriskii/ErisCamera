//! ErisCamera macOS native AppKit + Metal camera-instrument GUI and power-user CLI.

mod cli;
mod coords;
#[cfg(target_os = "macos")]
mod gui;
mod snapshot;
#[cfg(target_os = "macos")]
mod theme;

use std::process::ExitCode;

use clap::Parser;

fn main() -> ExitCode {
    let args = cli::Cli::parse();

    let result = match args.command {
        Some(command) => cli::run_command(command),
        None => launch_gui(args.photo),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "macos")]
fn launch_gui(initial_photo: Option<std::path::PathBuf>) -> Result<(), String> {
    gui::run(initial_photo)
}

#[cfg(not(target_os = "macos"))]
fn launch_gui(_initial_photo: Option<std::path::PathBuf>) -> Result<(), String> {
    Err("ErisCamera native GUI is currently available on macOS; use CLI subcommands (run `eriscamera --help`)".into())
}
