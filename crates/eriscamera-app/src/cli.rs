//! Power-user `clap` v4 CLI for headless optical rendering, batch processing, optical bench
//! diagrams, Depth Pro 2 model management, and Retina UI snapshot verification.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use eriscamera_core::{AppConfig, DepthEngineChoice, ErisCameraEngine, FocusPoint, MAX_FOCUS_POINTS, PhotoSession};
use eriscamera_depth::{DepthModelVariant, DepthResolution, DistanceMapping, ModelComponent, ModelRegistry};
use eriscamera_film::{
    AntiHalationBacking, FilmFormat, FilmOutputMode, FilmProcessSettings, FilmStock, builtin_films, exotic_films,
    find_film, load_erisfilm, render_film_diagram_png,
};
use eriscamera_image::{ColorSpace, ExportFormat, RawDecodeMode, ToneMapCurve, is_supported_extension};
use eriscamera_optics::{
    Lens3dCamera, LensPrescription, SpectralTarget, all_catalog_lenses, builtin_lenses, distortion_curve,
    estimate_lens_mass, exotic_lenses, find_lens, render_lens_3d_png, render_psf_gallery_png, render_ray_diagram_png,
    trace_single_psf_diopters,
};
use eriscamera_render::{OpticalRenderer, ViewMode};

/// Top-level ErisCamera CLI parser.
#[derive(Debug, Parser)]
#[command(
    name = "eriscamera",
    version,
    about = "Physically-based optical camera & classic lens emulation powered by Apple Depth Pro 2 and sequential ray-tracing"
)]
pub struct Cli {
    /// Optional photo file to open directly in the native macOS instrument GUI.
    pub photo: Option<PathBuf>,

    /// Optional CLI subcommand (omit to launch the native macOS GUI).
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Supported ErisCamera CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Render a single photograph headless on Metal/GPU.
    Render(RenderArgs),

    /// Batch-render every supported photo in a directory with shared optical settings.
    Batch(BatchArgs),

    /// Render a 7-wavelength polychromatic bokeh PSF contact sheet PNG for a lens.
    PsfGallery {
        /// Lens ID (run `eriscamera lenses` to list IDs).
        #[arg(long, default_value = "zeiss-planar-50")]
        lens: String,

        /// Destination PNG path.
        #[arg(short, long)]
        output: PathBuf,

        /// Subject focus distance in meters.
        #[arg(long, default_value_t = 2.0)]
        focus: f64,

        /// Comma-separated f-stops to include (defaults to the lens's 4 widest stops).
        #[arg(long, value_delimiter = ',')]
        stops: Option<Vec<f32>>,
    },

    /// Render a publication-grade optical cross-section ray diagram PNG for a lens.
    RayDiagram {
        /// Lens ID (run `eriscamera lenses` to list IDs).
        #[arg(long, default_value = "zeiss-planar-50")]
        lens: String,

        /// Destination PNG path.
        #[arg(short, long)]
        output: PathBuf,

        /// Shooting aperture f-number (defaults to the lens's widest aperture).
        #[arg(long)]
        aperture: Option<f64>,

        /// Output PNG width in pixels.
        #[arg(long, default_value_t = 1200)]
        width: u32,

        /// Output PNG height in pixels.
        #[arg(long, default_value_t = 640)]
        height: u32,
    },

    /// Render a 3D isometric / orbited optical bench PNG for any built-in, exotic, or custom lens.
    #[command(name = "lens-3d")]
    Lens3d {
        /// Lens ID (run `eriscamera lenses`) or path to a `.erislens` / `.json` file.
        #[arg(long, default_value = "zeiss-planar-50")]
        lens: String,

        /// Destination PNG path.
        #[arg(short, long)]
        output: PathBuf,

        /// Shooting aperture f-number (defaults to the lens's widest aperture).
        #[arg(long)]
        aperture: Option<f64>,

        /// Horizontal camera orbit yaw in degrees (`-34` = classic isometric).
        #[arg(long, default_value_t = -34.0, allow_hyphen_values = true)]
        yaw: f32,

        /// Vertical camera elevation pitch in degrees (`22` = classic isometric).
        #[arg(long, default_value_t = 22.0, allow_hyphen_values = true)]
        pitch: f32,

        /// Disable 270° glass cutaway (render full 360° translucent glass elements).
        #[arg(long)]
        no_cutaway: bool,

        /// Hide 3D optical ray bundles.
        #[arg(long)]
        no_rays: bool,

        /// Output PNG width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,

        /// Output PNG height in pixels.
        #[arg(long, default_value_t = 880)]
        height: u32,
    },

    /// Print the optical specification table for all built-in classic, exotic, and custom lenses.
    Lenses,

    /// Print the sensitometric specification table for all built-in, experimental Film Lab, and custom film stocks.
    Films,

    /// Render a sensitometric H&D characteristic curve and multi-layer emulsion cross-section PNG.
    #[command(name = "film-diagram")]
    FilmDiagram {
        /// Film stock ID, alias, or path to a `.erisfilm` / `.json` file (run `eriscamera films` to list stocks).
        #[arg(long, default_value = "cinestill-800t")]
        film: String,

        /// Destination PNG path.
        #[arg(short, long)]
        output: PathBuf,

        /// Push/pull development stops (`-2.0..=+3.0`).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        push: f32,

        /// Strip anti-halation remjet backing (simulates CineStill-style ECN-2 -> C-41 TIR halation).
        #[arg(long = "strip-remjet")]
        strip_remjet: bool,

        /// Output PNG width in pixels.
        #[arg(long, default_value_t = 960)]
        width: u32,

        /// Output PNG height in pixels.
        #[arg(long, default_value_t = 540)]
        height: u32,
    },

    /// Inspect and download Apple Depth Pro 2 Core ML model packages.
    Models(ModelsArgs),

    /// Render a headless 2× Retina verification snapshot of the macOS dark instrument UI.
    Snapshot {
        /// Optional input photograph path to render inside the snapshot.
        #[arg(long)]
        photo: Option<PathBuf>,

        /// Destination PNG path.
        #[arg(short, long, default_value = "eriscamera-snapshot.png")]
        output: PathBuf,

        /// Active lens ID (or `"bypass"`).
        #[arg(long, default_value = "zeiss-planar-50")]
        lens: String,

        /// Shooting aperture f-number (defaults to the lens's widest aperture).
        #[arg(long)]
        aperture: Option<f32>,

        /// Render the Visual Lens Picker gallery contact sheet instead of the main window.
        #[arg(long)]
        picker: bool,

        /// Category filter when `--picker` is set (`all`, `classic`, `vintage`, `ultrafast`, `exotic`, `custom`).
        #[arg(long)]
        filter: Option<String>,
    },

    /// Import and inspect a Zemax (`.zmx`), PBRT (`.dat`), PhotonsToPhotos (`.txt`), or `.erislens` lens file.
    #[command(name = "import-lens")]
    ImportLens {
        /// Path to the `.zmx`, `.dat`, `.txt`, `.erislens`, or `.json` prescription file.
        file: PathBuf,

        /// Save the imported prescription directly into ErisCamera's custom lens library.
        #[arg(long)]
        save: bool,

        /// Optional output path to export the converted `.erislens` JSON file.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

/// Normalized image UV coordinates parsed from `"U,V"` (e.g. `0.22,0.80`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusXy {
    pub u: f32,
    pub v: f32,
}

impl FromStr for FocusXy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (left, right) = s.split_once(',').ok_or_else(|| format!("expected U,V pair (e.g. 0.5,0.5), got '{s}'"))?;
        let u: f32 = left.trim().parse().map_err(|_| format!("invalid U coordinate in '{s}'"))?;
        let v: f32 = right.trim().parse().map_err(|_| format!("invalid V coordinate in '{s}'"))?;
        if !u.is_finite() || !v.is_finite() || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Err(format!("focus-xy coordinates must be within 0.0..=1.0, got '{s}'"));
        }
        Ok(Self { u, v })
    }
}

/// CLI flag values for distance mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MappingArg {
    #[value(name = "equiv-mag")]
    EquivMag,
    #[value(name = "real-dist")]
    RealDist,
}

impl From<MappingArg> for DistanceMapping {
    fn from(v: MappingArg) -> Self {
        match v {
            MappingArg::EquivMag => Self::EquivMag,
            MappingArg::RealDist => Self::RealDist,
        }
    }
}

/// CLI flag values for depth engine selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DepthArg {
    Auto,
    S,
    B,
    L,
    H,
    Embedded,
    Synthetic,
}

impl From<DepthArg> for DepthEngineChoice {
    fn from(v: DepthArg) -> Self {
        match v {
            DepthArg::Auto => Self::Auto,
            DepthArg::S => Self::DepthPro2(DepthModelVariant::Small),
            DepthArg::B => Self::DepthPro2(DepthModelVariant::Base),
            DepthArg::L => Self::DepthPro2(DepthModelVariant::Large),
            DepthArg::H => Self::DepthPro2(DepthModelVariant::Huge),
            DepthArg::Embedded => Self::Embedded,
            DepthArg::Synthetic => Self::Synthetic,
        }
    }
}

/// CLI flag values for Depth Pro 2 multi-function inference resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DepthResArg {
    #[value(name = "640x360")]
    R640x360,
    #[value(name = "854x480")]
    R854x480,
    #[value(name = "896x512")]
    R896x512,
    #[value(name = "1138x640")]
    R1138x640,
    #[value(name = "1280x720")]
    R1280x720,
}

impl From<DepthResArg> for DepthResolution {
    fn from(v: DepthResArg) -> Self {
        match v {
            DepthResArg::R640x360 => Self::R640x360,
            DepthResArg::R854x480 => Self::R854x480,
            DepthResArg::R896x512 => Self::R896x512,
            DepthResArg::R1138x640 => Self::R1138x640,
            DepthResArg::R1280x720 => Self::R1280x720,
        }
    }
}

/// CLI flag values for viewport/output mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ViewArg {
    Rendered,
    Bypass,
    Depth,
    Split,
}

/// CLI flag values for export format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FormatArg {
    Jpeg,
    Heic,
    Png8,
    Png16,
    Tiff16,
    Tiff32,
    Dng,
    Dng32,
}

impl FormatArg {
    pub fn file_extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Heic => "heic",
            Self::Png16 | Self::Png8 => "png",
            Self::Tiff16 | Self::Tiff32 => "tiff",
            Self::Dng | Self::Dng32 => "dng",
        }
    }

    pub fn to_export_format(self, quality: u8) -> ExportFormat {
        match self {
            Self::Jpeg => ExportFormat::Jpeg { quality: quality.clamp(1, 100) },
            Self::Heic => ExportFormat::Heic { quality: quality.clamp(1, 100) },
            Self::Png8 => ExportFormat::Png8,
            Self::Png16 => ExportFormat::Png16,
            Self::Tiff16 => ExportFormat::Tiff16,
            Self::Tiff32 => ExportFormat::Tiff32Float,
            Self::Dng => ExportFormat::Dng16,
            Self::Dng32 => ExportFormat::DngFloat32,
        }
    }
}

/// CLI flag values for RAW decode mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RawModeArg {
    Linear,
    Apple,
}

impl From<RawModeArg> for RawDecodeMode {
    fn from(v: RawModeArg) -> Self {
        match v {
            RawModeArg::Linear => Self::LinearPassThrough,
            RawModeArg::Apple => Self::AppleCalibrated,
        }
    }
}

/// CLI flag values for physical film gate format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FilmFormatArg {
    #[value(name = "half")]
    Half,
    #[value(name = "cine35")]
    Cine35,
    #[value(name = "35mm")]
    Mm35,
    #[value(name = "6x7")]
    Mf6x7,
    #[value(name = "4x5")]
    Lf4x5,
}

impl From<FilmFormatArg> for FilmFormat {
    fn from(v: FilmFormatArg) -> Self {
        match v {
            FilmFormatArg::Half => Self::HalfFrame,
            FilmFormatArg::Cine35 => Self::Cinema35mm,
            FilmFormatArg::Mm35 => Self::FullFrame35mm,
            FilmFormatArg::Mf6x7 => Self::MediumFormat6x7,
            FilmFormatArg::Lf4x5 => Self::LargeFormat4x5,
        }
    }
}

/// CLI flag values for film print / scanner output mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FilmOutputArg {
    Noritsu,
    Frontier,
    Ra4,
    Negative,
}

impl From<FilmOutputArg> for FilmOutputMode {
    fn from(v: FilmOutputArg) -> Self {
        match v {
            FilmOutputArg::Noritsu => Self::NoritsuScan,
            FilmOutputArg::Frontier => Self::FrontierScan,
            FilmOutputArg::Ra4 => Self::Ra4Print,
            FilmOutputArg::Negative => Self::RawNegative,
        }
    }
}

/// CLI flag values for highlight roll-off / tone mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ToneMapArg {
    Natural,
    Agx,
    Aces,
    Reinhard,
    None,
}

impl From<ToneMapArg> for ToneMapCurve {
    fn from(v: ToneMapArg) -> Self {
        match v {
            ToneMapArg::Natural => Self::Natural,
            ToneMapArg::Agx => Self::AgX,
            ToneMapArg::Aces => Self::FilmicAces,
            ToneMapArg::Reinhard => Self::Reinhard,
            ToneMapArg::None => Self::None,
        }
    }
}

/// CLI flag values for target color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorSpaceArg {
    P3,
    Srgb,
}

impl From<ColorSpaceArg> for ColorSpace {
    fn from(v: ColorSpaceArg) -> Self {
        match v {
            ColorSpaceArg::P3 => Self::LinearDisplayP3,
            ColorSpaceArg::Srgb => Self::LinearSrgb,
        }
    }
}

/// Shared optical & export flags accepted by both `render` and `batch`.
#[derive(Debug, Clone, Args)]
pub struct OpticalCliArgs {
    /// Lens ID (`zeiss-planar-50`, `einstein-grav-50`, `kerr-spin-50`, `reissner-charged-50`,
    /// `singulux-50`, `ergolux-50`, `coulomblux-50`, `fromagelux-85`, `hypercentric-35`,
    /// `veselago-meta-50`, …), path to a `.erislens` / `.json` file, or `"bypass"`.
    #[arg(long, default_value = "zeiss-planar-50")]
    pub lens: String,

    /// Shooting aperture f-number (e.g. `1.4`, `2.0`, `2.8`, or `0.15` with `--unconstrained`).
    #[arg(long)]
    pub aperture: Option<f32>,

    /// Explicit subject focus distance in meters (overrides `--focus-xy`).
    #[arg(long)]
    pub focus: Option<f32>,

    /// Normalized reticle coordinates `U,V` in `0..1` used to sample focus distance from depth.
    #[arg(long = "focus-xy", value_name = "U,V")]
    pub focus_xy: Option<FocusXy>,

    /// Comma-separated additional simultaneous focus distances in meters (e.g. `1.25,4.5`) for
    /// multi-plane focus synthesis.
    #[arg(long = "extra-focus", value_delimiter = ',', value_name = "DISTANCES")]
    pub extra_focus: Option<Vec<f32>>,

    /// Unlock physically impossible apertures (`f/0.05..=f/64.0`) ignoring the lens's physical stop limit.
    #[arg(long)]
    pub unconstrained: bool,

    /// Override depth-driven perspective projection warp (`-1.0` telecentric .. `0.0` normal .. `+1.0` hypercentric).
    #[arg(long, allow_hyphen_values = true)]
    pub hypercentric: Option<f32>,

    /// Optical distance mapping (`equiv-mag` scales by emulated/source focal length; `real-dist` uses raw meters).
    #[arg(long, value_enum, default_value_t = MappingArg::EquivMag)]
    pub mapping: MappingArg,

    /// Depth estimation backend (`auto`, `s`, `b`, `l`, `h`, `synthetic`).
    #[arg(long, value_enum, default_value_t = DepthArg::Auto)]
    pub depth: DepthArg,

    /// Depth Pro 2 inference resolution (`854x480` fast interactive or `1280x720` sharp export).
    #[arg(long = "depth-res", value_enum, default_value_t = DepthResArg::R854x480)]
    pub depth_res: DepthResArg,

    /// Output visualization mode (`rendered`, `bypass`, `depth`, `split`).
    #[arg(long, value_enum, default_value_t = ViewArg::Rendered)]
    pub view: ViewArg,

    /// Split divider position in `0.0..=1.0` when `--view split` is selected.
    #[arg(long, default_value_t = 0.5)]
    pub split: f32,

    /// Output image format (`jpeg`, `heic`, `png8`, `png16`, `tiff16`). Inferred from `--output` extension when omitted.
    #[arg(long, value_enum)]
    pub format: Option<FormatArg>,

    /// JPEG/HEIC quality (`1..=100`) when exporting lossy formats.
    #[arg(long, default_value_t = 92)]
    pub quality: u8,

    /// Optical & mechanical vignetting strength (`0.0..=1.5`).
    #[arg(long)]
    pub vignette: Option<f32>,

    /// Ray-traced radial distortion strength (`0.0..=1.5`).
    #[arg(long)]
    pub distortion: Option<f32>,

    /// Vintage veiling glare / highlight bloom strength (`0.0..=2.0`).
    #[arg(long)]
    pub glare: Option<f32>,

    /// Filmic highlight roll-off strength (`0.0..=1.0`).
    #[arg(long)]
    pub rolloff: Option<f32>,

    /// Highlight roll-off / tone-mapping operator (`natural`, `agx`, `aces`, `reinhard`, `none`).
    #[arg(long, value_enum, default_value_t = ToneMapArg::Natural)]
    pub tonemap: ToneMapArg,

    /// Organic sensor / film grain strength (`0.0..=1.0`).
    #[arg(long)]
    pub grain: Option<f32>,

    /// Lens midtone micro-contrast strength (`0.0..=1.5`).
    #[arg(long = "micro-contrast")]
    pub micro_contrast: Option<f32>,

    /// Exposure compensation in photographic EV stops (`-3.0..=3.0`).
    #[arg(long, allow_hyphen_values = true)]
    pub exposure: Option<f32>,

    /// Output color gamut (`p3` Display P3 or `srgb`).
    #[arg(long = "color-space", value_enum, default_value_t = ColorSpaceArg::P3)]
    pub color_space: ColorSpaceArg,

    /// Disable realistic material optics (Beer-Lambert spectral tinting & Mie haze), treating
    /// cheese, water, and glass elements as idealized lossless dielectrics.
    #[arg(long = "ideal-materials")]
    pub ideal_materials: bool,

    /// Prepend a matte-black gallery top banner showing lens specs, weight, 2D slice, and 3D iso.
    #[arg(long)]
    pub banner: bool,

    /// RAW/DNG decode strategy (`linear` pure unclipped pass-through vs `apple` calibrated ImageIO).
    #[arg(long = "raw-mode", value_enum, default_value_t = RawModeArg::Linear)]
    pub raw_mode: RawModeArg,

    /// Disable quadrature subtraction of the taking camera's native EXIF aperture blur.
    #[arg(long = "no-native-blur-subtraction")]
    pub no_native_blur_subtraction: bool,

    /// Disable DNG `OpcodeList` compensation for the taking lens's native vignetting & distortion.
    #[arg(long = "no-lens-compensation")]
    pub no_lens_compensation: bool,

    /// Strip original EXIF & GPS metadata from exported files.
    #[arg(long = "no-exif")]
    pub no_exif: bool,

    /// Physical photographic film stock ID, alias, or `.erisfilm` path (run `eriscamera films` to list all stocks).
    #[arg(long)]
    pub film: Option<String>,

    /// Film gate format controlling physical grain & halation scale (`half`, `cine35`, `35mm`, `6x7`, `4x5`).
    #[arg(long = "film-format", value_enum, default_value_t = FilmFormatArg::Mm35)]
    pub film_format: FilmFormatArg,

    /// Push/pull photochemical development in stops (`-2.0..=+3.0`).
    #[arg(long = "film-push", default_value_t = 0.0, allow_hyphen_values = true)]
    pub film_push: f32,

    /// Film lab scan / darkroom print mode (`noritsu`, `frontier`, `ra4`, `negative`).
    #[arg(long = "film-output", value_enum, default_value_t = FilmOutputArg::Noritsu)]
    pub film_output: FilmOutputArg,

    /// Strip anti-halation remjet backing on ECN-2 cinema stocks for CineStill-style red TIR halation.
    #[arg(long = "strip-remjet")]
    pub strip_remjet: bool,

    /// Physical ray-traced halation intensity multiplier (`0.0..=2.5`, default `1.0`).
    #[arg(long = "halation-strength", default_value_t = 1.0)]
    pub halation_strength: f32,

    /// Physical silver-halide / dye-cloud film grain intensity multiplier (`0.0..=2.0`, default `1.0`).
    #[arg(long = "film-grain", default_value_t = 1.0)]
    pub film_grain: f32,
}

/// Arguments for `eriscamera render`.
#[derive(Debug, Clone, Args)]
pub struct RenderArgs {
    /// Input photo path (RAW/DNG/HEIC/JPEG/PNG/TIFF/WebP).
    pub input: PathBuf,

    /// Output file path.
    #[arg(short, long)]
    pub output: PathBuf,

    #[command(flatten)]
    pub optical: OpticalCliArgs,
}

/// Arguments for `eriscamera batch`.
#[derive(Debug, Clone, Args)]
pub struct BatchArgs {
    /// Directory containing input photographs.
    pub input_dir: PathBuf,

    /// Output directory where rendered images will be written.
    #[arg(short, long)]
    pub output: PathBuf,

    #[command(flatten)]
    pub optical: OpticalCliArgs,
}

/// Arguments for `eriscamera models`.
#[derive(Debug, Clone, Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    pub command: ModelsCommand,
}

/// Subcommands under `eriscamera models`.
#[derive(Debug, Clone, Subcommand)]
pub enum ModelsCommand {
    /// Print installation status, disk size, and directory path for all Depth Pro 2 Core ML packages.
    Status,

    /// Download one or all Depth Pro 2 Core ML packages from `apple/DepthPro2-coreml`.
    Download {
        /// Model component (`s`, `b`, `l`, `h`, `fov`, or `all`).
        #[arg(value_enum)]
        component: ModelComponentArg,
    },
}

/// Downloadable Depth Pro 2 model component selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ModelComponentArg {
    S,
    B,
    L,
    #[value(alias = "h+")]
    H,
    Fov,
    All,
}

impl ModelComponentArg {
    pub fn components(self) -> Vec<ModelComponent> {
        match self {
            Self::S => vec![ModelComponent::Depth(DepthModelVariant::Small)],
            Self::B => vec![ModelComponent::Depth(DepthModelVariant::Base)],
            Self::L => vec![ModelComponent::Depth(DepthModelVariant::Large)],
            Self::H => vec![ModelComponent::Depth(DepthModelVariant::Huge)],
            Self::Fov => vec![ModelComponent::Fov],
            Self::All => vec![
                ModelComponent::Depth(DepthModelVariant::Small),
                ModelComponent::Depth(DepthModelVariant::Base),
                ModelComponent::Depth(DepthModelVariant::Large),
                ModelComponent::Depth(DepthModelVariant::Huge),
                ModelComponent::Fov,
            ],
        }
    }
}

/// Executes a parsed [`Command`].
pub fn run_command(command: Command) -> Result<(), String> {
    match command {
        Command::Render(args) => cmd_render(args),
        Command::Batch(args) => cmd_batch(args),
        Command::PsfGallery { lens, output, focus, stops } => cmd_psf_gallery(&lens, &output, focus, stops),
        Command::RayDiagram { lens, output, aperture, width, height } => {
            cmd_ray_diagram(&lens, &output, aperture, width, height)
        }
        Command::Lens3d { lens, output, aperture, yaw, pitch, no_cutaway, no_rays, width, height } => {
            let camera = Lens3dCamera {
                yaw_deg: yaw,
                pitch_deg: pitch,
                cutaway: !no_cutaway,
                show_rays: !no_rays,
                ..Lens3dCamera::isometric()
            };
            cmd_lens_3d(&lens, &output, aperture, width, height, camera)
        }
        Command::Lenses => {
            print!("{}", format_lenses_table());
            Ok(())
        }
        Command::Films => {
            print!("{}", format_films_table());
            Ok(())
        }
        Command::FilmDiagram { film, output, push, strip_remjet, width, height } => {
            cmd_film_diagram(&film, &output, push, strip_remjet, width, height)
        }
        Command::Models(args) => cmd_models(args),
        Command::Snapshot { photo, output, lens, aperture, picker, filter } => {
            if picker {
                let active = if lens.eq_ignore_ascii_case("bypass") || lens.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(lens.as_str())
                };
                crate::snapshot::render_lens_picker_snapshot(photo.as_deref(), &output, active, filter.as_deref())
            } else {
                let photo_path = photo.as_deref().ok_or_else(|| {
                    "provide --photo <PATH> for main-window snapshot (or pass --picker for the lens library contact sheet)"
                        .to_string()
                })?;
                crate::snapshot::render_app_snapshot(photo_path, &output, &lens, aperture)
            }
        }
        Command::ImportLens { file, save, output } => cmd_import_lens(&file, save, output.as_deref()),
    }
}

fn cmd_import_lens(file: &Path, save: bool, output: Option<&Path>) -> Result<(), String> {
    let lens = eriscamera_optics::import_lens_from_path(file)
        .map_err(|e| format!("failed to import lens '{}': {e}", file.display()))?;
    let p = lens.analyze_paraxial();
    let mass = estimate_lens_mass(&lens);
    println!(
        "Imported '{}' (id: {}) · {}E/{}G · EFL {:.2} mm · BFL {:.2} mm · max f/{:.2} · {}",
        lens.full_name,
        lens.id,
        lens.elements,
        lens.groups,
        p.efl_mm,
        p.bfl_mm,
        lens.max_aperture,
        mass.format_compact()
    );
    if let Some(out_path) = output {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        lens.save_erislens(out_path).map_err(|e| format!("failed to export '{}': {e}", out_path.display()))?;
        println!("Wrote converted .erislens -> {}", out_path.display());
    }
    if save {
        let mut engine = ErisCameraEngine::default();
        let saved = engine.save_custom_lens(lens).map_err(|e| format!("failed to save to library: {e}"))?;
        println!("Saved into custom lens library -> {}", saved.display());
    }
    Ok(())
}

/// Resolves a CLI `--lens` string into `Ok(None)` for bypass or `Ok(Some(LensPrescription))`.
///
/// Accepts:
/// - `"bypass"`, `"off"`, or `"none"`
/// - Any built-in classic or exotic Optical Lab lens ID
/// - A file path to an `.erislens` or `.json` prescription file
/// - A saved custom lens ID in ErisCamera's custom lenses directory
pub fn resolve_lens_arg(lens_arg: &str) -> Result<Option<LensPrescription>, String> {
    let trimmed = lens_arg.trim();
    if trimmed.eq_ignore_ascii_case("bypass")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok(None);
    }

    // 1. Check built-in classic + exotic catalog IDs first.
    if let Some(lens) = find_lens(trimmed) {
        return Ok(Some(lens));
    }

    // 2. Check explicit `.zmx` / `.dat` / `.txt` / `.erislens` / `.json` file paths.
    let path = Path::new(trimmed);
    let looks_like_file = path.exists()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || path.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
            ext.eq_ignore_ascii_case("erislens")
                || ext.eq_ignore_ascii_case("json")
                || ext.eq_ignore_ascii_case("zmx")
                || ext.eq_ignore_ascii_case("dat")
                || ext.eq_ignore_ascii_case("txt")
        });
    if looks_like_file {
        if !path.is_file() {
            return Err(format!("lens file not found: {}", path.display()));
        }
        return eriscamera_optics::import_lens_from_path(path)
            .map(Some)
            .map_err(|e| format!("failed to import lens file '{}': {e}", path.display()));
    }

    // 3. Check user-saved custom lenses in ErisCamera's library.
    let engine = ErisCameraEngine::default();
    if let Some(custom) = engine.find_any_lens(trimmed) {
        return Ok(Some(custom));
    }

    let valid: Vec<String> = all_catalog_lenses().into_iter().map(|l| l.id).collect();
    Err(format!(
        "unknown lens '{lens_arg}'. Valid lens IDs: {}, bypass, or a path to a .erislens file",
        valid.join(", ")
    ))
}

/// Resolves a CLI `--film` string into `Ok(None)` for digital sensor or `Ok(Some(FilmStock))`.
///
/// Accepts:
/// - `""`, `"none"`, `"off"`, or `"digital"`
/// - Any built-in classic or experimental Film Lab stock ID or alias
/// - A file path to a `.erisfilm` or `.json` custom film file
/// - A saved custom film ID in ErisCamera's custom films library
pub fn resolve_film_arg(film_arg: &str) -> Result<Option<FilmStock>, String> {
    let trimmed = film_arg.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("digital")
    {
        return Ok(None);
    }

    // 1. Check built-in calibrated + experimental Film Lab stocks and aliases first.
    if let Some(stock) = find_film(trimmed) {
        return Ok(Some(stock));
    }

    // 2. Check explicit `.erisfilm` / `.json` file paths.
    let path = Path::new(trimmed);
    let looks_like_file = path.exists()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("erisfilm") || ext.eq_ignore_ascii_case("json"));
    if looks_like_file {
        if !path.is_file() {
            return Err(format!("film file not found: {}", path.display()));
        }
        return load_erisfilm(path)
            .map(Some)
            .map_err(|e| format!("failed to load film file '{}': {e}", path.display()));
    }

    // 3. Check user-saved custom films in ErisCamera's library.
    let engine = ErisCameraEngine::default();
    if let Some(custom) = engine.find_any_film(trimmed) {
        return Ok(Some(custom));
    }

    let valid: Vec<String> = builtin_films().into_iter().chain(exotic_films()).map(|f| f.id).collect();
    Err(format!(
        "unknown film stock '{film_arg}'. Valid film IDs: {}, none, or a path to a .erisfilm file",
        valid.join(", ")
    ))
}

fn infer_export_format(path: &Path, explicit: Option<FormatArg>, quality: u8) -> ExportFormat {
    if let Some(fmt) = explicit {
        return fmt.to_export_format(quality);
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "dng" => ExportFormat::Dng16,
        "heic" | "heif" | "hif" => ExportFormat::Heic { quality: quality.clamp(1, 100) },
        "jpg" | "jpeg" => ExportFormat::Jpeg { quality: quality.clamp(1, 100) },
        "png" => ExportFormat::Png8,
        "tif" | "tiff" => ExportFormat::Tiff16,
        _ => ExportFormat::Jpeg { quality: quality.clamp(1, 100) },
    }
}

fn apply_optical_args(session: &mut PhotoSession, opts: &OpticalCliArgs) -> Result<(), String> {
    session.unconstrained_aperture = opts.unconstrained;

    match resolve_lens_arg(&opts.lens)? {
        Some(lens) => {
            session.select_lens_prescription(lens);
        }
        None => {
            session.select_lens(None);
        }
    }

    if let Some(f_stop) = opts.aperture {
        session.set_f_stop(f_stop);
    }

    session.distance_mapping = opts.mapping.into();

    if let Some(xy) = opts.focus_xy {
        session.set_focus_uv(xy.u, xy.v);
    }
    if let Some(meters) = opts.focus {
        session.set_focus_distance_m(meters);
    }
    if let Some(extra) = opts.extra_focus.as_ref() {
        session.clear_extra_focus_points();
        for &dist in extra.iter().take(MAX_FOCUS_POINTS - 1) {
            if !dist.is_finite() || dist <= 0.0 {
                return Err(format!("--extra-focus distances must be positive finite numbers in meters, got {dist}"));
            }
            session.extra_focus_points.push(FocusPoint { uv: [0.5, 0.5], distance_m: dist.clamp(0.15, 200.0) });
        }
    }

    if let Some(warp) = opts.hypercentric {
        if !warp.is_finite() {
            return Err(format!("--hypercentric value must be finite, got {warp}"));
        }
        session.perspective_warp_override = Some(warp.clamp(-1.0, 1.0));
    }

    session.view_mode = match opts.view {
        ViewArg::Rendered => ViewMode::Rendered,
        ViewArg::Bypass => ViewMode::Bypass,
        ViewArg::Depth => ViewMode::DepthHeatmap,
        ViewArg::Split => ViewMode::SplitCompare { split_x: opts.split.clamp(0.0, 1.0) },
    };

    session.output_color_space = opts.color_space.into();
    session.set_realistic_materials(!opts.ideal_materials);
    session.show_lens_banner = opts.banner;
    session.character.tonemap_curve = opts.tonemap.into();

    if let Some(v) = opts.vignette {
        session.character.vignetting_strength = v.clamp(0.0, 1.5);
    }
    if let Some(v) = opts.distortion {
        session.character.distortion_strength = v.clamp(0.0, 1.5);
    }
    if let Some(v) = opts.glare {
        session.character.veiling_glare_strength = v.clamp(0.0, 2.0);
    }
    if let Some(v) = opts.rolloff {
        session.character.highlight_rolloff = v.clamp(0.0, 1.0);
    }
    if let Some(v) = opts.grain {
        session.character.grain_strength = v.clamp(0.0, 1.0);
    }
    if let Some(v) = opts.micro_contrast {
        session.character.micro_contrast_strength = v.clamp(0.0, 1.5);
    }
    if let Some(v) = opts.exposure {
        session.character.exposure_ev = v.clamp(-3.0, 3.0);
    }

    session.raw_decode_mode = opts.raw_mode.into();
    session.subtract_native_blur = !opts.no_native_blur_subtraction;
    session.compensate_taking_lens = !opts.no_lens_compensation;
    session.preserve_exif_on_export = !opts.no_exif;

    if let Some(film_arg) = opts.film.as_deref() {
        match resolve_film_arg(film_arg)? {
            Some(stock) => session.select_film_stock(stock),
            None => {
                session.select_film(None);
            }
        }
    }
    session.film_settings.format = opts.film_format.into();
    session.film_settings.push_pull_stops = opts.film_push.clamp(-2.0, 3.0);
    session.film_settings.output_mode = opts.film_output.into();
    session.film_settings.strip_remjet = opts.strip_remjet;
    session.film_settings.halation_strength = opts.halation_strength.clamp(0.0, 2.5);
    session.film_settings.grain_strength = opts.film_grain.clamp(0.0, 2.0);

    Ok(())
}

fn export_rendered_session(
    engine: &mut ErisCameraEngine,
    renderer: &mut OpticalRenderer,
    session: &PhotoSession,
    output_path: &Path,
    format: ExportFormat,
) -> Result<eriscamera_render::RenderTiming, String> {
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create output directory {}: {e}", parent.display()))?;
    }

    engine.export_session(renderer, session, output_path, format).map_err(|e| e.to_string())
}

fn build_engine_for_cli(opts: &OpticalCliArgs) -> ErisCameraEngine {
    let mut cfg = AppConfig::load_or_default();
    cfg.depth_resolution = opts.depth_res.into();
    cfg.output_color_space = opts.color_space.into();
    cfg.distance_mapping = opts.mapping.into();
    cfg.realistic_materials = !opts.ideal_materials;
    cfg.raw_decode_mode = opts.raw_mode.into();
    cfg.subtract_native_blur = !opts.no_native_blur_subtraction;
    cfg.compensate_taking_lens = !opts.no_lens_compensation;
    cfg.preserve_exif_on_export = !opts.no_exif;
    if let DepthArg::S = opts.depth {
        cfg.depth_model = DepthModelVariant::Small;
    } else if let DepthArg::B = opts.depth {
        cfg.depth_model = DepthModelVariant::Base;
    } else if let DepthArg::L = opts.depth {
        cfg.depth_model = DepthModelVariant::Large;
    } else if let DepthArg::H = opts.depth {
        cfg.depth_model = DepthModelVariant::Huge;
    }
    ErisCameraEngine::new(cfg)
}

fn cmd_render(args: RenderArgs) -> Result<(), String> {
    // Validate lens & film IDs early before initializing Metal or loading files.
    let _ = resolve_lens_arg(&args.optical.lens)?;
    if let Some(film) = args.optical.film.as_deref() {
        let _ = resolve_film_arg(film)?;
    }

    let wall = Instant::now();
    let mut engine = build_engine_for_cli(&args.optical);
    let depth_choice: DepthEngineChoice = args.optical.depth.into();
    let mut session = engine.load_photo_session(&args.input, depth_choice).map_err(|e| e.to_string())?;

    apply_optical_args(&mut session, &args.optical)?;

    let mut renderer = OpticalRenderer::new_headless().map_err(|e| format!("GPU initialization failed: {e}"))?;
    let format = infer_export_format(&args.output, args.optical.format, args.optical.quality);
    let timing = export_rendered_session(&mut engine, &mut renderer, &session, &args.output, format)?;

    println!(
        "Rendered {} ({}×{}) · {} · focus {:.2} m · depth {} ({:.1} ms) · GPU {:.1} ms · total {:.1} ms -> {}",
        session.display_name,
        timing.width,
        timing.height,
        session.header_title(),
        session.focus_distance_m,
        session.full_depth.backend_name,
        session.full_depth.inference_ms,
        timing.total_ms,
        wall.elapsed().as_secs_f32() * 1000.0,
        args.output.display(),
    );
    Ok(())
}

fn cmd_batch(args: BatchArgs) -> Result<(), String> {
    if !args.input_dir.is_dir() {
        return Err(format!("input directory does not exist: {}", args.input_dir.display()));
    }
    let _ = resolve_lens_arg(&args.optical.lens)?;
    if let Some(film) = args.optical.film.as_deref() {
        let _ = resolve_film_arg(film)?;
    }

    let mut inputs: Vec<PathBuf> = fs::read_dir(&args.input_dir)
        .map_err(|e| format!("failed to scan {}: {e}", args.input_dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && is_supported_extension(path))
        .collect();
    inputs.sort();

    if inputs.is_empty() {
        return Err(format!("no supported photographs found in {}", args.input_dir.display()));
    }

    fs::create_dir_all(&args.output)
        .map_err(|e| format!("failed to create output directory {}: {e}", args.output.display()))?;

    let fmt_arg = args.optical.format.unwrap_or(FormatArg::Jpeg);
    let export_fmt = fmt_arg.to_export_format(args.optical.quality);
    let ext = fmt_arg.file_extension();
    let depth_choice: DepthEngineChoice = args.optical.depth.into();

    let mut engine = build_engine_for_cli(&args.optical);
    let mut renderer = OpticalRenderer::new_headless().map_err(|e| format!("GPU initialization failed: {e}"))?;

    let batch_start = Instant::now();
    let total = inputs.len();
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    for (idx, path) in inputs.iter().enumerate() {
        let item_start = Instant::now();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
        let out_path = args.output.join(format!("{stem}.{ext}"));

        match engine.load_photo_session(path, depth_choice) {
            Ok(mut session) => {
                if let Err(err) = apply_optical_args(&mut session, &args.optical) {
                    eprintln!("[{}/{}] FAILED {}: {err}", idx + 1, total, path.display());
                    failed += 1;
                    continue;
                }
                match export_rendered_session(&mut engine, &mut renderer, &session, &out_path, export_fmt) {
                    Ok(timing) => {
                        succeeded += 1;
                        println!(
                            "[{}/{}] {} -> {} ({}×{}, GPU {:.1} ms, total {:.1} ms)",
                            idx + 1,
                            total,
                            path.file_name().and_then(|s| s.to_str()).unwrap_or("photo"),
                            out_path.display(),
                            timing.width,
                            timing.height,
                            timing.total_ms,
                            item_start.elapsed().as_secs_f32() * 1000.0,
                        );
                    }
                    Err(err) => {
                        eprintln!("[{}/{}] FAILED {}: {err}", idx + 1, total, path.display());
                        failed += 1;
                    }
                }
            }
            Err(err) => {
                eprintln!("[{}/{}] FAILED {}: {err}", idx + 1, total, path.display());
                failed += 1;
            }
        }
    }

    let elapsed_s = batch_start.elapsed().as_secs_f32();
    let avg_ms = if succeeded > 0 { (elapsed_s * 1000.0) / succeeded as f32 } else { 0.0 };
    println!(
        "Batch complete: {succeeded}/{total} rendered, {failed} failed · {elapsed_s:.2} s total ({avg_ms:.1} ms/photo)"
    );

    if succeeded == 0 && failed > 0 {
        return Err(format!("all {failed} photos failed to render"));
    }
    Ok(())
}

fn cmd_psf_gallery(lens_id: &str, output: &Path, focus_m: f64, stops: Option<Vec<f32>>) -> Result<(), String> {
    let lens = resolve_lens_arg(lens_id)?
        .ok_or_else(|| "psf-gallery requires a physical lens ID, not 'bypass'".to_string())?;
    let stop_list: Vec<f64> = match stops {
        Some(list) if !list.is_empty() => list.into_iter().map(f64::from).collect(),
        _ => lens.aperture_stops.iter().take(4).map(|&s| f64::from(s)).collect(),
    };
    let png = render_psf_gallery_png(&lens, focus_m, &stop_list).map_err(|e| e.to_string())?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(output, &png).map_err(|e| format!("failed to write {}: {e}", output.display()))?;
    println!(
        "Wrote 7-λ PSF contact sheet for {} (focus {:.2} m, {} stops, {} KB) -> {}",
        lens.full_name,
        focus_m,
        stop_list.len(),
        png.len() / 1024,
        output.display()
    );
    Ok(())
}

fn cmd_ray_diagram(lens_id: &str, output: &Path, aperture: Option<f64>, width: u32, height: u32) -> Result<(), String> {
    let lens = resolve_lens_arg(lens_id)?
        .ok_or_else(|| "ray-diagram requires a physical lens ID or .erislens path, not 'bypass'".to_string())?;
    let f_stop = lens.effective_f_stop(aperture.unwrap_or(lens.max_aperture));
    let png = render_ray_diagram_png(&lens, f_stop, width, height).map_err(|e| e.to_string())?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(output, &png).map_err(|e| format!("failed to write {}: {e}", output.display()))?;
    println!(
        "Wrote optical cross-section diagram for {} @ f/{:.2} ({width}×{height}, {} KB) -> {}",
        lens.full_name,
        f_stop,
        png.len() / 1024,
        output.display()
    );
    Ok(())
}

fn cmd_lens_3d(
    lens_id: &str,
    output: &Path,
    aperture: Option<f64>,
    width: u32,
    height: u32,
    camera: Lens3dCamera,
) -> Result<(), String> {
    if !camera.yaw_deg.is_finite() || !camera.pitch_deg.is_finite() {
        return Err(format!(
            "--yaw and --pitch must be finite angles in degrees, got yaw={}, pitch={}",
            camera.yaw_deg, camera.pitch_deg
        ));
    }
    let lens = resolve_lens_arg(lens_id)?
        .ok_or_else(|| "lens-3d requires a physical lens ID or .erislens path, not 'bypass'".to_string())?;
    let f_stop = lens.effective_f_stop(aperture.unwrap_or(lens.max_aperture));
    let png = render_lens_3d_png(&lens, f_stop, width, height, camera).map_err(|e| e.to_string())?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(output, &png).map_err(|e| format!("failed to write {}: {e}", output.display()))?;
    let weight = estimate_lens_mass(&lens).format_compact();
    println!(
        "Wrote 3D optical bench for {} @ f/{:.2} · {} · yaw {:.0}° pitch {:.0}° ({width}×{height}, {} KB) -> {}",
        lens.full_name,
        f_stop,
        weight,
        camera.yaw_deg,
        camera.pitch_deg,
        png.len() / 1024,
        output.display()
    );
    Ok(())
}

/// Formats the aligned sensitometric specification table for all built-in, experimental Film Lab,
/// and user-saved custom `.erisfilm` stocks.
pub fn format_films_table() -> String {
    let engine = ErisCameraEngine::default();
    format_films_table_with_custom(engine.custom_films())
}

/// Formats the aligned sensitometric specification table with an explicit slice of custom films.
pub fn format_films_table_with_custom(custom_films: &[FilmStock]) -> String {
    let mut out = String::new();
    append_film_section(&mut out, "BUILT-IN PHOTOGRAPHIC FILM STOCKS (16 CALIBRATED EMULSIONS)", &builtin_films());
    out.push('\n');
    append_film_section(&mut out, "EXPERIMENTAL FILM LAB STOCKS (8 EXOTIC / HISTORICAL EMULSIONS)", &exotic_films());
    if !custom_films.is_empty() {
        out.push('\n');
        append_film_section(&mut out, "CUSTOM FILM STOCKS (.erisfilm)", custom_films);
    }
    out
}

fn append_film_section(out: &mut String, title: &str, stocks: &[FilmStock]) {
    out.push_str(&format!("{title}\n"));
    out.push_str(&format!(
        "{:<24} {:<28} {:<7} {:>5} {:>7} {:<16} {:<18} {:>5}  {}\n",
        "ID", "STOCK", "PROC", "ISO", "BALANCE", "BACKING", "CRYSTAL", "RMS", "GRAIN"
    ));
    out.push_str(&"-".repeat(138));
    out.push('\n');
    for f in stocks {
        let backing = match f.emulsion.anti_halation_backing {
            AntiHalationBacking::Remjet { .. } => "Remjet (Carbon)",
            AntiHalationBacking::DyedBase { .. } => "Dyed AHU Base",
            AntiHalationBacking::StrippedAir => "Stripped (TIR!)",
            AntiHalationBacking::Mirror { .. } => "Silver Mirror!",
        };
        let bal = if f.balance_kelvin <= 3500 {
            format!("{}K T", f.balance_kelvin)
        } else {
            format!("{}K D", f.balance_kelvin)
        };
        out.push_str(&format!(
            "{:<24} {:<28} {:<7} {:>5} {:>7} {:<16} {:<18} {:>5.1}  {}\n",
            f.id,
            f.full_name.chars().take(28).collect::<String>(),
            f.process.short_label(),
            f.iso,
            bal,
            backing,
            f.crystal_material.short_label().chars().take(18).collect::<String>(),
            f.grain_spec.rms_granularity,
            f.grain_spec.morphology.label(),
        ));
    }
}

fn cmd_film_diagram(
    film_arg: &str,
    output: &Path,
    push: f32,
    strip_remjet: bool,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let stock = resolve_film_arg(film_arg)?
        .ok_or_else(|| "film-diagram requires a physical film stock ID or .erisfilm path, not 'none'".to_string())?;
    let settings =
        FilmProcessSettings { push_pull_stops: push.clamp(-2.0, 3.0), strip_remjet, ..FilmProcessSettings::default() };
    let png = render_film_diagram_png(&stock, &settings, width, height).map_err(|e| e.to_string())?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(output, &png).map_err(|e| format!("failed to write {}: {e}", output.display()))?;
    println!(
        "Wrote sensitometric H&D & emulsion cross-section for {} (push {:+.1} EV, strip_remjet={strip_remjet}, {width}×{height}, {} KB) -> {}",
        stock.full_name,
        settings.push_pull_stops,
        png.len() / 1024,
        output.display()
    );
    Ok(())
}

/// Formats the aligned optical specifications table for Classic Lenses, Exotic Lab Presets,
/// and any user-saved custom `.erislens` lenses.
pub fn format_lenses_table() -> String {
    let engine = ErisCameraEngine::default();
    format_lenses_table_with_custom(engine.custom_lenses())
}

/// Formats the aligned optical specifications table with an explicit slice of custom lenses.
pub fn format_lenses_table_with_custom(custom_lenses: &[LensPrescription]) -> String {
    let mut out = String::new();
    append_lens_section(&mut out, "CLASSIC LENSES", &builtin_lenses());
    out.push('\n');
    append_lens_section(&mut out, "EXOTIC LAB PRESETS", &exotic_lenses());
    if !custom_lenses.is_empty() {
        out.push('\n');
        append_lens_section(&mut out, "CUSTOM LENSES (.erislens)", custom_lenses);
    }
    out
}

fn append_lens_section(out: &mut String, title: &str, lenses: &[LensPrescription]) {
    out.push_str(&format!("{title}\n"));
    out.push_str(&format!(
        "{:<20} {:<38} {:<8} {:>7} {:>7} {:>6} {:>6} {:>10} {:>10}  {}\n",
        "ID", "NAME", "LAYOUT", "EFL", "BFL", "MAX f/", "BLADES", "CORNER VIG", "DISTORTION", "WEIGHT"
    ));
    out.push_str(&"-".repeat(148));
    out.push('\n');

    for lens in lenses {
        let p = lens.analyze_paraxial();
        let dist_curve = distortion_curve(lens, f64::INFINITY, 6);
        let corner_dist_pct = dist_curve.last().copied().unwrap_or(0.0) * 100.0;
        let corner_psf =
            trace_single_psf_diopters(lens, lens.max_aperture, 2.0, 0.0, 1.0, 17, 512, SpectralTarget::LinearSrgb);
        let corner_vig_pct = (1.0 - corner_psf.transmittance) * 100.0;
        let name: String = lens.full_name.chars().take(38).collect();
        let weight = estimate_lens_mass(lens).format_compact();

        out.push_str(&format!(
            "{:<20} {:<38} {:<8} {:>5.1}mm {:>5.1}mm {:>6} {:>6} {:>9.0}% {:>+9.2}%  {}\n",
            lens.id,
            name,
            format!("{}E/{}G", lens.elements, lens.groups),
            p.efl_mm,
            p.bfl_mm,
            format!("f/{:.1}", lens.max_aperture),
            lens.iris.blades,
            corner_vig_pct,
            corner_dist_pct,
            weight,
        ));
    }
}

/// Formats the aligned installation status table for all Depth Pro 2 Core ML model components.
pub fn format_models_status(registry: &ModelRegistry) -> String {
    let mut out = String::new();
    out.push_str(&format!("Model directory: {}\n\n", registry.root_dir().display()));
    out.push_str(&format!("{:<5} {:<26} {:<32} {:<15} {:>10}\n", "TIER", "NAME", "PACKAGE", "STATUS", "SIZE"));
    out.push_str(&"-".repeat(92));
    out.push('\n');

    let rows = [
        ("S", ModelComponent::Depth(DepthModelVariant::Small)),
        ("B", ModelComponent::Depth(DepthModelVariant::Base)),
        ("L", ModelComponent::Depth(DepthModelVariant::Large)),
        ("H+", ModelComponent::Depth(DepthModelVariant::Huge)),
        ("FOV", ModelComponent::Fov),
    ];

    for (tier, comp) in rows {
        let installed = registry.is_installed(comp);
        let status = if installed { "Installed" } else { "Not installed" };
        let size = if installed {
            format_bytes(registry.installed_size_bytes(comp))
        } else {
            format!("~{} MB", comp.approx_size_mb())
        };
        out.push_str(&format!(
            "{:<5} {:<26} {:<32} {:<15} {:>10}\n",
            tier,
            comp.display_name(),
            comp.mlpackage_name(),
            status,
            size,
        ));
    }
    out
}

fn cmd_models(args: ModelsArgs) -> Result<(), String> {
    let registry = ModelRegistry::default();
    match args.command {
        ModelsCommand::Status => {
            print!("{}", format_models_status(&registry));
            Ok(())
        }
        ModelsCommand::Download { component } => {
            let list = component.components();
            for comp in list {
                println!(
                    "Downloading {} (~{} MB) from apple/DepthPro2-coreml -> {}",
                    comp.display_name(),
                    comp.approx_size_mb(),
                    registry.root_dir().display()
                );
                let result = registry.download_component(comp, |prog| {
                    let pct = (prog.fraction() * 100.0).round() as u32;
                    let bar_w = 24usize;
                    let filled = ((prog.fraction() * bar_w as f32).round() as usize).min(bar_w);
                    let bar: String = "=".repeat(filled) + &" ".repeat(bar_w - filled);
                    let fname = prog.current_file.rsplit('/').next().unwrap_or(&prog.current_file);
                    print!(
                        "\r  [{bar}] {:>3}%  {} / {}  ({}/{})  {:<24}",
                        pct,
                        format_bytes(prog.bytes_done),
                        format_bytes(prog.bytes_total),
                        prog.files_done,
                        prog.files_total,
                        fname
                    );
                    let _ = io::stdout().flush();
                });
                println!();
                match result {
                    Ok(path) => println!("Installed {} at {}", comp.display_name(), path.display()),
                    Err(err) => return Err(format!("failed downloading {}: {err}", comp.display_name())),
                }
            }
            Ok(())
        }
    }
}

/// Formats byte sizes cleanly as KB / MB / GB.
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_out(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        std::env::temp_dir().join(format!("eriscamera-cli-test-{}-{nanos}-{name}", std::process::id()))
    }

    #[test]
    fn parse_default_gui_launch_with_and_without_photo() {
        let bare = Cli::try_parse_from(["eriscamera"]).expect("parse bare launch");
        assert!(bare.photo.is_none());
        assert!(bare.command.is_none());

        let with_photo = Cli::try_parse_from(["eriscamera", "/tmp/test.dng"]).expect("parse launch with photo");
        assert_eq!(with_photo.photo, Some(PathBuf::from("/tmp/test.dng")));
        assert!(with_photo.command.is_none());
    }

    #[test]
    fn parse_render_subcommand_with_all_flags() {
        let cli = Cli::try_parse_from([
            "eriscamera",
            "render",
            "shot.arw",
            "-o",
            "out.jpg",
            "--lens",
            "helios-44-2-58",
            "--aperture",
            "2.0",
            "--focus",
            "1.45",
            "--focus-xy",
            "0.22,0.80",
            "--mapping",
            "real-dist",
            "--depth",
            "b",
            "--depth-res",
            "1280x720",
            "--view",
            "split",
            "--split",
            "0.65",
            "--format",
            "jpeg",
            "--quality",
            "95",
            "--vignette",
            "1.1",
            "--distortion",
            "0.8",
            "--glare",
            "1.2",
            "--rolloff",
            "0.9",
            "--tonemap",
            "aces",
            "--grain",
            "0.25",
            "--micro-contrast",
            "0.7",
            "--exposure",
            "-0.5",
            "--color-space",
            "srgb",
        ])
        .expect("parse full render args");

        let Some(Command::Render(r)) = cli.command else { panic!("expected Render command") };
        assert_eq!(r.input, PathBuf::from("shot.arw"));
        assert_eq!(r.output, PathBuf::from("out.jpg"));
        assert_eq!(r.optical.lens, "helios-44-2-58");
        assert_eq!(r.optical.aperture, Some(2.0));
        assert_eq!(r.optical.focus, Some(1.45));
        assert_eq!(r.optical.focus_xy, Some(FocusXy { u: 0.22, v: 0.80 }));
        assert_eq!(r.optical.mapping, MappingArg::RealDist);
        assert_eq!(r.optical.depth, DepthArg::B);
        assert_eq!(r.optical.depth_res, DepthResArg::R1280x720);
        assert_eq!(r.optical.view, ViewArg::Split);
        assert!((r.optical.split - 0.65).abs() < 1e-6);
        assert_eq!(r.optical.format, Some(FormatArg::Jpeg));
        assert_eq!(r.optical.quality, 95);
        assert_eq!(r.optical.tonemap, ToneMapArg::Aces);
        assert_eq!(r.optical.exposure, Some(-0.5));
        assert_eq!(r.optical.color_space, ColorSpaceArg::Srgb);
    }

    #[test]
    fn parse_batch_psf_ray_lenses_models_and_snapshot_subcommands() {
        let batch = Cli::try_parse_from([
            "eriscamera",
            "batch",
            "/photos/in",
            "--output",
            "/photos/out",
            "--lens",
            "canon-fd-55",
            "--aperture",
            "1.2",
            "--format",
            "tiff16",
        ])
        .expect("parse batch");
        assert!(matches!(batch.command, Some(Command::Batch(_))));

        let psf = Cli::try_parse_from([
            "eriscamera",
            "psf-gallery",
            "--lens",
            "leica-summilux-35",
            "-o",
            "psf.png",
            "--focus",
            "1.5",
            "--stops",
            "1.4,2.0,4.0",
        ])
        .expect("parse psf-gallery");
        match psf.command {
            Some(Command::PsfGallery { lens, focus, stops, .. }) => {
                assert_eq!(lens, "leica-summilux-35");
                assert!((focus - 1.5).abs() < 1e-6);
                assert_eq!(stops, Some(vec![1.4, 2.0, 4.0]));
            }
            _ => panic!("expected PsfGallery"),
        }

        let ray = Cli::try_parse_from([
            "eriscamera",
            "ray-diagram",
            "--lens",
            "zeiss-planar-85",
            "-o",
            "ray.png",
            "--aperture",
            "2.0",
            "--width",
            "960",
            "--height",
            "480",
        ])
        .expect("parse ray-diagram");
        assert!(matches!(ray.command, Some(Command::RayDiagram { width: 960, height: 480, .. })));

        let lenses = Cli::try_parse_from(["eriscamera", "lenses"]).expect("parse lenses");
        assert!(matches!(lenses.command, Some(Command::Lenses)));

        let status = Cli::try_parse_from(["eriscamera", "models", "status"]).expect("parse models status");
        assert!(matches!(status.command, Some(Command::Models(ModelsArgs { command: ModelsCommand::Status }))));

        let dl = Cli::try_parse_from(["eriscamera", "models", "download", "all"]).expect("parse models download");
        assert!(matches!(
            dl.command,
            Some(Command::Models(ModelsArgs {
                command: ModelsCommand::Download { component: ModelComponentArg::All }
            }))
        ));

        let snap = Cli::try_parse_from([
            "eriscamera",
            "snapshot",
            "-o",
            "ui.png",
            "--lens",
            "zeiss-planar-50",
            "--aperture",
            "1.4",
        ])
        .expect("parse snapshot");
        assert!(matches!(snap.command, Some(Command::Snapshot { aperture: Some(_), .. })));
    }

    #[test]
    fn end_to_end_offline_cli_commands() {
        // 1. `lenses` table contains all 5 built-in lenses.
        let table = format_lenses_table();
        for id in ["zeiss-planar-50", "leica-summilux-35", "helios-44-2-58", "zeiss-planar-85", "canon-fd-55"] {
            assert!(table.contains(id), "lenses table missing {id}:\n{table}");
        }

        // 2. `models status` prints directory and all 5 tiers (S, B, L, H+, FOV).
        let model_dir = temp_out("models");
        let reg = ModelRegistry::new(&model_dir);
        let status_text = format_models_status(&reg);
        for needle in ["S", "B", "L", "H+", "FOV", "Not installed"] {
            assert!(status_text.contains(needle), "models status missing {needle}:\n{status_text}");
        }

        // 3. `ray-diagram` writes a valid PNG file.
        let ray_path = temp_out("ray.png");
        run_command(Command::RayDiagram {
            lens: "zeiss-planar-50".to_string(),
            output: ray_path.clone(),
            aperture: Some(1.4),
            width: 480,
            height: 240,
        })
        .expect("ray-diagram command");
        let ray_bytes = fs::read(&ray_path).expect("read ray PNG");
        assert_eq!(&ray_bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = fs::remove_file(&ray_path);

        // 4. `psf-gallery` writes a valid PNG file.
        let psf_path = temp_out("psf.png");
        run_command(Command::PsfGallery {
            lens: "zeiss-planar-50".to_string(),
            output: psf_path.clone(),
            focus: 2.0,
            stops: Some(vec![1.4, 2.8]),
        })
        .expect("psf-gallery command");
        let psf_bytes = fs::read(&psf_path).expect("read PSF PNG");
        assert_eq!(&psf_bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = fs::remove_file(&psf_path);
    }

    #[test]
    fn lens_resolution_focus_xy_format_inference_and_component_helpers() {
        assert!(resolve_lens_arg("bypass").unwrap().is_none());
        assert!(resolve_lens_arg("OFF").unwrap().is_none());
        assert_eq!(resolve_lens_arg("zeiss-planar-50").unwrap().unwrap().id, "zeiss-planar-50");
        let err = resolve_lens_arg("not-a-lens").unwrap_err();
        assert!(err.contains("zeiss-planar-50") && err.contains("bypass"));

        assert_eq!("0.25, 0.75".parse::<FocusXy>().unwrap(), FocusXy { u: 0.25, v: 0.75 });
        assert!("1.5,0.5".parse::<FocusXy>().is_err());
        assert!("0.5".parse::<FocusXy>().is_err());

        assert_eq!(infer_export_format(Path::new("a.jpg"), None, 88), ExportFormat::Jpeg { quality: 88 });
        assert_eq!(infer_export_format(Path::new("a.heic"), None, 90), ExportFormat::Heic { quality: 90 });
        assert_eq!(infer_export_format(Path::new("a.tiff"), None, 92), ExportFormat::Tiff16);
        assert_eq!(infer_export_format(Path::new("a.png"), None, 92), ExportFormat::Png8);
        assert_eq!(infer_export_format(Path::new("a.png"), Some(FormatArg::Png16), 92), ExportFormat::Png16);

        assert_eq!(ModelComponentArg::All.components().len(), 5);
        assert_eq!(ModelComponentArg::Fov.components(), vec![ModelComponent::Fov]);
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2 KB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GB");
    }

    fn make_cli_test_session(engine: &ErisCameraEngine) -> PhotoSession {
        let img = eriscamera_image::LinearRgbImage::zeros(128, 96, ColorSpace::LinearSrgb);
        let metadata = eriscamera_image::PhotoMetadata {
            width: 128,
            height: 96,
            focal_length_mm: Some(50.0),
            focal_length_35mm_equiv: Some(50.0),
            f_number: Some(1.4),
            orientation: eriscamera_image::Orientation::Normal,
            is_raw: false,
            format_label: "JPEG".to_string(),
            ..Default::default()
        };
        let depth = eriscamera_depth::DepthMap::from_meters(
            128,
            96,
            vec![2.0_f32; 128 * 96],
            128.0,
            eriscamera_depth::FocalSource::Exif,
            "Test",
            0.0,
        );
        PhotoSession::new(
            eriscamera_core::next_photo_id(),
            None,
            "test.jpg".to_string(),
            eriscamera_image::DecodedPhoto { image: img, metadata, embedded_depth: None },
            depth,
            false,
            &engine.config,
        )
    }

    #[test]
    fn parse_advanced_lab_cli_flags_and_resolve_exotic_and_erislens_files() {
        // 1. Parse --extra-focus, --unconstrained, and negative --hypercentric flags.
        let cli = Cli::try_parse_from([
            "eriscamera",
            "render",
            "photo.dng",
            "-o",
            "lab.jpg",
            "--lens",
            "einstein-grav-50",
            "--aperture",
            "0.15",
            "--unconstrained",
            "--extra-focus",
            "1.25,4.5,9.0",
            "--hypercentric",
            "-0.65",
        ])
        .expect("parse advanced lab render args");

        let Some(Command::Render(r)) = cli.command else { panic!("expected Render command") };
        assert_eq!(r.input, PathBuf::from("photo.dng"));
        assert_eq!(r.optical.lens, "einstein-grav-50");
        assert_eq!(r.optical.aperture, Some(0.15));
        assert!(r.optical.unconstrained);
        assert_eq!(r.optical.extra_focus, Some(vec![1.25, 4.5, 9.0]));
        assert_eq!(r.optical.hypercentric, Some(-0.65));

        // 2. Apply optical args onto a session and verify unconstrained f/0.15, multi-focus, & perspective warp.
        let engine = ErisCameraEngine::default();
        let mut session = make_cli_test_session(&engine);
        apply_optical_args(&mut session, &r.optical).expect("apply advanced args");
        assert!(session.unconstrained_aperture);
        assert!((session.f_stop - 0.15).abs() < 1e-4, "expected unconstrained f/0.15, got {}", session.f_stop);
        assert_eq!(session.extra_focus_points.len(), 3);
        assert!((session.extra_focus_points[0].distance_m - 1.25).abs() < 1e-4);
        assert!((session.extra_focus_points[1].distance_m - 4.5).abs() < 1e-4);
        assert_eq!(session.perspective_warp_override, Some(-0.65));

        // 3. Full catalog resolution works across all 17 real + 9 exotic lab presets (26 total).
        assert_eq!(builtin_lenses().len(), 17);
        assert_eq!(exotic_lenses().len(), 9);
        assert_eq!(all_catalog_lenses().len(), 26);
        for id in [
            "kodak-aero-ektar-178",
            "super-takumar-50",
            "trioplan-100",
            "petzval-85",
            "zeiss-sonnar-50",
            "zeiss-biogon-21",
            "zeiss-planar-50-f07",
            "leica-noctilux-50",
            "noct-nikkor-58",
            "zeiss-distagon-28",
            "apo-lanthar-50",
            "canon-ef-135-f2l",
            "einstein-grav-50",
            "kerr-spin-50",
            "reissner-charged-50",
            "singulux-50",
            "ergolux-50",
            "coulomblux-50",
            "fromagelux-85",
            "hypercentric-35",
            "veselago-meta-50",
        ] {
            let resolved = resolve_lens_arg(id).expect("resolve catalog id").expect("not bypass");
            assert_eq!(resolved.id, id);
        }
        assert_eq!(resolve_lens_arg("aero-ektar").unwrap().unwrap().id, "kodak-aero-ektar-178");
        assert_eq!(resolve_lens_arg("takumar").unwrap().unwrap().id, "super-takumar-50");
        assert_eq!(resolve_lens_arg("trioplan").unwrap().unwrap().id, "trioplan-100");
        assert_eq!(resolve_lens_arg("petzval").unwrap().unwrap().id, "petzval-85");
        assert_eq!(resolve_lens_arg("nasa-07").unwrap().unwrap().id, "zeiss-planar-50-f07");
        assert_eq!(resolve_lens_arg("noctilux").unwrap().unwrap().id, "leica-noctilux-50");
        assert_eq!(resolve_lens_arg("blackhole-quad-50").unwrap().unwrap().id, "singulux-50");
        assert_eq!(resolve_lens_arg("kerr").unwrap().unwrap().id, "kerr-spin-50");
        assert_eq!(resolve_lens_arg("reissner").unwrap().unwrap().id, "reissner-charged-50");
        assert_eq!(resolve_lens_arg("ergolux").unwrap().unwrap().id, "ergolux-50");
        assert_eq!(resolve_lens_arg("coulomblux").unwrap().unwrap().id, "coulomblux-50");
        assert_eq!(resolve_lens_arg("fromagelux").unwrap().unwrap().id, "fromagelux-85");
        assert_eq!(resolve_lens_arg("cheese-85").unwrap().unwrap().id, "fromagelux-85");

        // Verify `--ideal-materials` toggles `session.realistic_materials` (default true -> false).
        assert!(session.realistic_materials, "realistic_materials should default to true");
        let ideal_cli =
            Cli::try_parse_from(["eriscamera", "render", "photo.dng", "--ideal-materials", "-o", "ideal.jpg"])
                .expect("parse --ideal-materials");
        let Some(Command::Render(ir)) = ideal_cli.command else { panic!("expected Render command") };
        assert!(ir.optical.ideal_materials);
        apply_optical_args(&mut session, &ir.optical).expect("apply --ideal-materials");
        assert!(!session.realistic_materials, "--ideal-materials must disable realistic_materials");

        // 4. `.erislens` file path resolution works for render & ray-diagram.
        let mut custom = eriscamera_optics::veselago_meta_50();
        custom.id = "cli-custom-lab-50".to_string();
        custom.full_name = "CLI Custom Lab 50mm f/0.8".to_string();
        let lens_file = temp_out("custom.erislens");
        custom.save_erislens(&lens_file).expect("save temp .erislens");

        let from_file = resolve_lens_arg(&lens_file.to_string_lossy()).expect("resolve file").expect("some lens");
        assert_eq!(from_file.id, "cli-custom-lab-50");

        let ray_path = temp_out("custom-ray.png");
        run_command(Command::RayDiagram {
            lens: lens_file.to_string_lossy().to_string(),
            output: ray_path.clone(),
            aperture: Some(0.5),
            width: 480,
            height: 240,
        })
        .expect("ray-diagram from .erislens");
        let ray_bytes = fs::read(&ray_path).expect("read custom ray PNG");
        assert_eq!(&ray_bytes[..8], b"\x89PNG\r\n\x1a\n");

        let _ = fs::remove_file(&lens_file);
        let _ = fs::remove_file(&ray_path);

        // Missing `.erislens` file reports clear file-not-found error.
        let missing_err = resolve_lens_arg("/tmp/definitely-does-not-exist.erislens").unwrap_err();
        assert!(missing_err.contains("not found"), "unexpected error: {missing_err}");

        // 5. `lenses` table lists Classic, Exotic Lab (including Kerr, RN & 40-BH Singulux), Custom, and WEIGHT column.
        let table = format_lenses_table_with_custom(&[custom]);
        let planar_weight = estimate_lens_mass(&eriscamera_optics::zeiss_planar_50()).format_compact();
        let einstein_weight = estimate_lens_mass(&eriscamera_optics::einstein_grav_50()).format_compact();
        let singulux_weight = estimate_lens_mass(&eriscamera_optics::singulux_50()).format_compact();
        for needle in [
            "CLASSIC LENSES",
            "WEIGHT",
            "zeiss-planar-50",
            planar_weight.as_str(),
            "EXOTIC LAB PRESETS",
            "einstein-grav-50",
            einstein_weight.as_str(),
            "kerr-spin-50",
            "a*=+0.95",
            "reissner-charged-50",
            "q=0.92",
            "hypercentric-35",
            "veselago-meta-50",
            "singulux-50",
            "Singulux 50mm f/2.8 APO-GR",
            "ergolux-50",
            "Ergolux 50mm f/2.4 APO-Kerr",
            "coulomblux-50",
            "Coulomblux 50mm f/2.0 APO-RN",
            "fromagelux-85",
            "Fromagelux 85mm f/4.0 ASPH",
            singulux_weight.as_str(),
            "Earths",
            "Moons",
            "CUSTOM LENSES",
            "cli-custom-lab-50",
        ] {
            assert!(table.contains(needle), "lenses table missing '{needle}':\n{table}");
        }
    }

    #[test]
    fn parse_banner_and_lens_3d_subcommand_and_run_lens_3d() {
        // 1. `eriscamera render photo.dng --banner --lens blackhole-quad-50 -o out.jpg`
        let render_cli = Cli::try_parse_from([
            "eriscamera",
            "render",
            "photo.dng",
            "--banner",
            "--lens",
            "blackhole-quad-50",
            "-o",
            "out.jpg",
        ])
        .expect("parse render --banner");
        let Some(Command::Render(r)) = render_cli.command else { panic!("expected Render command") };
        assert_eq!(r.input, PathBuf::from("photo.dng"));
        assert!(r.optical.banner);
        assert_eq!(r.optical.lens, "blackhole-quad-50");
        assert_eq!(r.output, PathBuf::from("out.jpg"));

        // Propagates `--banner` into PhotoSession::show_lens_banner (true when set, false when omitted).
        let engine = ErisCameraEngine::default();
        let mut session = make_cli_test_session(&engine);
        apply_optical_args(&mut session, &r.optical).expect("apply --banner");
        assert!(session.show_lens_banner);
        let mut no_banner_opts = r.optical.clone();
        no_banner_opts.banner = false;
        apply_optical_args(&mut session, &no_banner_opts).expect("apply without --banner");
        assert!(!session.show_lens_banner);

        // 2. `eriscamera batch ... --banner` parses cleanly.
        let batch_cli = Cli::try_parse_from([
            "eriscamera",
            "batch",
            "/photos/in",
            "-o",
            "/photos/out",
            "--banner",
            "--lens",
            "blackhole-quad-50",
        ])
        .expect("parse batch --banner");
        let Some(Command::Batch(b)) = batch_cli.command else { panic!("expected Batch command") };
        assert!(b.optical.banner);
        assert_eq!(b.optical.lens, "blackhole-quad-50");

        // 3. `eriscamera lens-3d --lens blackhole-quad-50 --yaw -42 --pitch 18 --no-cutaway -o bh3d.png`
        let cli_3d = Cli::try_parse_from([
            "eriscamera",
            "lens-3d",
            "--lens",
            "blackhole-quad-50",
            "--yaw",
            "-42",
            "--pitch",
            "18",
            "--no-cutaway",
            "-o",
            "bh3d.png",
        ])
        .expect("parse lens-3d");
        match cli_3d.command {
            Some(Command::Lens3d { lens, output, aperture, yaw, pitch, no_cutaway, no_rays, width, height }) => {
                assert_eq!(lens, "blackhole-quad-50");
                assert_eq!(output, PathBuf::from("bh3d.png"));
                assert_eq!(aperture, None);
                assert!((yaw - (-42.0)).abs() < 1e-6);
                assert!((pitch - 18.0).abs() < 1e-6);
                assert!(no_cutaway);
                assert!(!no_rays);
                assert_eq!(width, 1280);
                assert_eq!(height, 880);
            }
            _ => panic!("expected Lens3d command"),
        }

        // 4. End-to-end `lens-3d` execution writes a valid PNG and rejects `bypass`.
        let out_3d = temp_out("bh-3d.png");
        run_command(Command::Lens3d {
            lens: "blackhole-quad-50".to_string(),
            output: out_3d.clone(),
            aperture: None,
            yaw: -42.0,
            pitch: 18.0,
            no_cutaway: true,
            no_rays: false,
            width: 480,
            height: 320,
        })
        .expect("lens-3d execution");
        let png_bytes = fs::read(&out_3d).expect("read lens-3d PNG");
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = fs::remove_file(&out_3d);

        let err = run_command(Command::Lens3d {
            lens: "bypass".to_string(),
            output: out_3d,
            aperture: None,
            yaw: -34.0,
            pitch: 22.0,
            no_cutaway: false,
            no_rays: false,
            width: 320,
            height: 240,
        })
        .unwrap_err();
        assert!(err.contains("bypass"), "expected bypass rejection, got: {err}");
    }

    #[test]
    fn parse_raw_exif_and_film_cli_flags_and_film_diagram() {
        let cli = Cli::try_parse_from([
            "eriscamera",
            "render",
            "raw_input.arw",
            "-o",
            "out.dng",
            "--format",
            "dng32",
            "--raw-mode",
            "linear",
            "--depth",
            "embedded",
            "--no-native-blur-subtraction",
            "--no-lens-compensation",
            "--no-exif",
            "--film",
            "cinestill",
            "--film-format",
            "6x7",
            "--film-push",
            "+1.5",
            "--film-output",
            "frontier",
            "--strip-remjet",
            "--halation-strength",
            "1.4",
            "--film-grain",
            "0.8",
        ])
        .expect("parse raw/exif/film render args");

        let Some(Command::Render(r)) = cli.command else { panic!("expected Render command") };
        assert_eq!(r.optical.format, Some(FormatArg::Dng32));
        assert_eq!(r.optical.raw_mode, RawModeArg::Linear);
        assert_eq!(r.optical.depth, DepthArg::Embedded);
        assert!(r.optical.no_native_blur_subtraction);
        assert!(r.optical.no_lens_compensation);
        assert!(r.optical.no_exif);
        assert_eq!(r.optical.film.as_deref(), Some("cinestill"));
        assert_eq!(r.optical.film_format, FilmFormatArg::Mf6x7);
        assert!((r.optical.film_push - 1.5).abs() < 1e-4);
        assert_eq!(r.optical.film_output, FilmOutputArg::Frontier);
        assert!(r.optical.strip_remjet);

        let engine = ErisCameraEngine::default();
        let mut session = make_cli_test_session(&engine);
        apply_optical_args(&mut session, &r.optical).expect("apply raw/exif/film args");
        assert!(!session.subtract_native_blur);
        assert!(!session.compensate_taking_lens);
        assert!(!session.preserve_exif_on_export);
        assert_eq!(session.selected_film_id.as_deref(), Some("cinestill-800t"));
        assert_eq!(session.film_settings.format, FilmFormat::MediumFormat6x7);
        assert_eq!(session.film_settings.output_mode, FilmOutputMode::FrontierScan);
        assert!(session.film_settings.strip_remjet);

        // Verify `.dng` extension auto-infers Dng16.
        assert_eq!(infer_export_format(Path::new("out.dng"), None, 92), ExportFormat::Dng16);

        // Verify `films` table & `film-diagram` execution across built-in, exotic lab, & custom `.erisfilm`.
        let mut custom_film = eriscamera_film::FilmStock::randomize_wacky(42);
        custom_film.id = "cli-custom-lab-film".to_string();
        custom_film.full_name = "CLI Custom Lab Film 320".to_string();
        let film_file = temp_out("custom.erisfilm");
        eriscamera_film::save_erisfilm(&custom_film, &film_file).expect("save temp .erisfilm");

        assert!(resolve_film_arg("none").unwrap().is_none());
        assert_eq!(resolve_film_arg("aerochrome").unwrap().unwrap().id, "kodak-aerochrome-ir");
        assert_eq!(resolve_film_arg("cyanotype").unwrap().unwrap().id, "cyanotype-1842");
        assert_eq!(resolve_film_arg("uranotype").unwrap().unwrap().id, "uranotype-1858");
        assert_eq!(resolve_film_arg("perovskite").unwrap().unwrap().id, "perovskite-qdot-1600");
        assert_eq!(resolve_film_arg("cheddar").unwrap().unwrap().id, "cheddarchrome-200");
        assert_eq!(resolve_film_arg("purple").unwrap().unwrap().id, "lomo-purple-400");
        assert_eq!(resolve_film_arg(&film_file.to_string_lossy()).unwrap().unwrap().id, "cli-custom-lab-film");
        assert!(resolve_film_arg("/tmp/definitely-missing-stock.erisfilm").unwrap_err().contains("not found"));

        let films_tbl = format_films_table_with_custom(&[custom_film]);
        for needle in [
            "kodak-portra-400",
            "cinestill-800t",
            "fuji-velvia-50",
            "kodak-trix-400",
            "Stripped (TIR!)",
            "EXPERIMENTAL FILM LAB STOCKS",
            "kodak-aerochrome-ir",
            "cyanotype-1842",
            "uranotype-1858",
            "perovskite-qdot-1600",
            "cheddarchrome-200",
            "Silver Mirror!",
            "CUSTOM FILM STOCKS",
            "cli-custom-lab-film",
        ] {
            assert!(films_tbl.contains(needle), "films table missing '{needle}':\n{films_tbl}");
        }
        let diag_path = temp_out("film-diag.png");
        run_command(Command::FilmDiagram {
            film: film_file.to_string_lossy().to_string(),
            output: diag_path.clone(),
            push: 1.0,
            strip_remjet: false,
            width: 480,
            height: 270,
        })
        .expect("film-diagram execution from .erisfilm");
        let bytes = fs::read(&diag_path).expect("read film diagram");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = fs::remove_file(&diag_path);
        let _ = fs::remove_file(&film_file);
    }
}
