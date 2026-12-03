//! Persistent TOML configuration and standard ErisCamera filesystem paths.

use std::fs;
use std::path::{Path, PathBuf};

use eriscamera_depth::{DepthModelVariant, DepthResolution, DistanceMapping};
use eriscamera_film::FilmProcessSettings;
use eriscamera_image::{ColorSpace, RawDecodeMode};
use eriscamera_render::OpticalCharacterParams;
use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Environment variable overriding ErisCamera's application support / data directory.
pub const DATA_DIR_ENV: &str = "ERISCAMERA_DATA_DIR";

/// Current configuration schema version.
pub const CONFIG_VERSION: u32 = 3;

const fn default_missing_config_version() -> u32 {
    0
}

const fn default_realistic_materials() -> bool {
    true
}

/// Persistent user configuration stored at `~/.config/eriscamera/config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Schema version used to migrate stale early-build defaults cleanly.
    #[serde(default = "default_missing_config_version")]
    pub config_version: u32,
    /// Default lens id selected when opening a photo (`None` = Bypass).
    pub default_lens_id: Option<String>,
    /// Default aperture f-number.
    pub default_aperture: f32,
    /// Default optical distance mapping (`EquivMag` vs `RealDist`).
    pub distance_mapping: DistanceMapping,
    /// Preferred Apple Depth Pro 2 model tier.
    pub depth_model: DepthModelVariant,
    /// Preferred Depth Pro 2 inference resolution function.
    pub depth_resolution: DepthResolution,
    /// Maximum longest-edge dimension for interactive preview rendering (`6144` keeps all
    /// 12–24 MP photos at 100% full native resolution; full native resolution is always used on
    /// export and CLI renders).
    pub preview_max_dim: u32,
    /// Default optical & sensor post-processing character controls.
    pub character: OpticalCharacterParams,
    /// Target output color gamut (`LinearDisplayP3` or `LinearSrgb`).
    pub output_color_space: ColorSpace,
    /// Optional SDR highlight expansion strength (`0.0` by default to keep colors & highlights
    /// 100% faithful to the input photograph).
    pub sdr_highlight_expansion: f32,
    /// Enables Optical Lab advanced mode (live lens prescription editor, multi-focus points,
    /// exotic lenses, unconstrained apertures, and optical force fields).
    pub advanced_mode: bool,
    /// Prepends a matte-black gallery header banner above rendered previews and exports showing
    /// the lens name, specs, weight, 2D optical cross-section slice, and 3D isometric lens render.
    pub show_lens_banner: bool,
    /// Enables physical material optics (Beer-Lambert spectral absorption, volumetric Mie haze,
    /// and subsurface diffusion blur for media like Liquid Cheddar, Melted Mozzarella, Water,
    /// and Schott optical glasses). When `false`, every medium behaves as an ideal lossless dielectric.
    #[serde(default = "default_realistic_materials")]
    pub realistic_materials: bool,
    /// RAW/DNG decode strategy (`LinearPassThrough` unclipped linear sensor demosaic vs `AppleCalibrated`).
    #[serde(default)]
    pub raw_decode_mode: RawDecodeMode,
    /// Subtracts the taking camera's native optical blur (from EXIF `FNumber` + crop factor) in quadrature.
    #[serde(default = "default_realistic_materials")]
    pub subtract_native_blur: bool,
    /// Compensates native taking-lens vignetting & radial distortion from DNG `OpcodeList`.
    #[serde(default = "default_realistic_materials")]
    pub compensate_taking_lens: bool,
    /// Preserves original EXIF + GPS metadata on exported files (`JPEG`, `HEIC`, `PNG`, `TIFF`, `DNG`).
    #[serde(default = "default_realistic_materials")]
    pub preserve_exif_on_export: bool,
    /// Optional default film stock id (`None` = digital sensor, no film emulation).
    #[serde(default)]
    pub default_film_id: Option<String>,
    /// Default physical film processing & format parameters.
    #[serde(default)]
    pub film_settings: FilmProcessSettings,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            config_version: CONFIG_VERSION,
            default_lens_id: Some("zeiss-planar-50".to_string()),
            default_aperture: 1.4,
            distance_mapping: DistanceMapping::EquivMag,
            depth_model: DepthModelVariant::Base,
            depth_resolution: DepthResolution::R854x480,
            preview_max_dim: 6144,
            character: OpticalCharacterParams::default(),
            output_color_space: ColorSpace::LinearDisplayP3,
            sdr_highlight_expansion: 0.0,
            advanced_mode: false,
            show_lens_banner: false,
            realistic_materials: true,
            raw_decode_mode: RawDecodeMode::LinearPassThrough,
            subtract_native_blur: true,
            compensate_taking_lens: true,
            preserve_exif_on_export: true,
            default_film_id: None,
            film_settings: FilmProcessSettings::default(),
        }
    }
}

impl AppConfig {
    /// Returns the default TOML config path (`$XDG_CONFIG_HOME/eriscamera/config.toml` or
    /// `~/.config/eriscamera/config.toml`).
    pub fn config_path() -> PathBuf {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("eriscamera").join("config.toml");
        }
        home_dir().join(".config").join("eriscamera").join("config.toml")
    }

    /// Loads config from the standard location, gracefully falling back to defaults if missing or
    /// unreadable.
    pub fn load_or_default() -> Self {
        Self::load_from(&Self::config_path())
    }

    /// Loads config from an explicit path, falling back to defaults on missing or invalid file.
    pub fn load_from(path: &Path) -> Self {
        match fs::read_to_string(path) {
            Ok(text) => match toml::from_str::<Self>(&text) {
                Ok(mut cfg) => {
                    if cfg.config_version < CONFIG_VERSION {
                        if cfg.preview_max_dim < 6144 {
                            cfg.preview_max_dim = 6144;
                        }
                        cfg.sdr_highlight_expansion = 0.0;
                        cfg.character = OpticalCharacterParams::default();
                        cfg.config_version = CONFIG_VERSION;
                        let _ = cfg.save_to(path);
                    }
                    cfg
                }
                Err(err) => {
                    eprintln!("ErisCamera: ignoring malformed config at {}: {err}", path.display());
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    /// Persists config to the default path, creating parent directories if needed.
    pub fn save(&self) -> Result<(), CoreError> {
        self.save_to(&Self::config_path())
    }

    /// Persists config atomically to an explicit path.
    pub fn save_to(&self, path: &Path) -> Result<(), CoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = toml::to_string_pretty(self)?;
        let tmp = path.with_extension("toml.part");
        fs::write(&tmp, body)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Returns ErisCamera's persistent data directory (`~/Library/Application Support/ErisCamera` on
/// macOS, `$XDG_DATA_HOME/eriscamera` elsewhere, overridable via `ERISCAMERA_DATA_DIR`).
pub fn app_support_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os(DATA_DIR_ENV).filter(|v| !v.is_empty()) {
        return PathBuf::from(override_dir);
    }
    #[cfg(target_os = "macos")]
    {
        home_dir().join("Library").join("Application Support").join("ErisCamera")
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("eriscamera");
        }
        home_dir().join(".local").join("share").join("eriscamera")
    }
}

/// Returns the on-disk directory used to cache compiled/ray-traced `LensPsfAtlas` files.
pub fn psf_cache_dir() -> PathBuf {
    app_support_dir().join("psf_cache")
}

/// Returns the on-disk directory storing user-saved and imported `.erislens` prescriptions.
pub fn custom_lenses_dir() -> PathBuf {
    app_support_dir().join("lenses")
}

/// Returns the on-disk directory storing user-saved and imported `.erisfilm` stock presets.
pub fn custom_films_dir() -> PathBuf {
    app_support_dir().join("films")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}
