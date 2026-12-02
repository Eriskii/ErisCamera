//! Local model registry and Hugging Face (`apple/DepthPro2-coreml`) downloader.

use std::ffi::OsString;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use std::{env, fmt, fs, thread};

use serde::{Deserialize, Serialize};

use crate::error::DepthError;
use crate::types::DepthModelVariant;

/// Hugging Face repository hosting official Apple Depth Pro 2 Core ML packages.
pub const HF_REPO_ID: &str = "apple/DepthPro2-coreml";
/// Environment variable overriding the default local models directory.
pub const MODELS_DIR_ENV: &str = "ERISCAMERA_MODELS_DIR";
/// Core ML package name for the standalone FOV estimation model.
pub const FOV_MLPACKAGE_NAME: &str = "depthpro2-fov_512x896.mlpackage";

/// A downloadable model component managed by [`ModelRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelComponent {
    /// Metric depth estimation backbone of a specific model size.
    Depth(DepthModelVariant),
    /// Companion horizontal field-of-view estimator (`depthpro2-fov_512x896.mlpackage`).
    Fov,
}

impl ModelComponent {
    /// Core ML `.mlpackage` directory name in the Hugging Face repository.
    pub const fn mlpackage_name(self) -> &'static str {
        match self {
            Self::Depth(variant) => variant.mlpackage_name(),
            Self::Fov => FOV_MLPACKAGE_NAME,
        }
    }

    /// Compiled Core ML `.mlmodelc` cache directory name.
    pub const fn compiled_name(self) -> &'static str {
        match self {
            Self::Depth(DepthModelVariant::Small) => "depthpro2-s_w4.mlmodelc",
            Self::Depth(DepthModelVariant::Base) => "depthpro2-b_w4.mlmodelc",
            Self::Depth(DepthModelVariant::Large) => "depthpro2-l_w4.mlmodelc",
            Self::Depth(DepthModelVariant::Huge) => "depthpro2-h_w4.mlmodelc",
            Self::Fov => "depthpro2-fov_512x896.mlmodelc",
        }
    }

    /// Approximate download size in megabytes.
    pub const fn approx_size_mb(self) -> u32 {
        match self {
            Self::Depth(variant) => variant.approx_size_mb(),
            Self::Fov => 170,
        }
    }

    /// Human-readable display name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Depth(variant) => variant.display_name(),
            Self::Fov => "Depth Pro 2 FOV Estimator",
        }
    }
}

impl fmt::Display for ModelComponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Live progress snapshot emitted during [`ModelRegistry::download_component`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDownloadProgress {
    /// Model component currently being downloaded.
    pub component: ModelComponent,
    /// Number of files completed so far.
    pub files_done: usize,
    /// Total number of files in the package.
    pub files_total: usize,
    /// Total bytes downloaded or verified so far.
    pub bytes_done: u64,
    /// Total package size in bytes.
    pub bytes_total: u64,
    /// Relative repository path of the file currently being fetched.
    pub current_file: String,
}

impl ModelDownloadProgress {
    /// Returns download completion fraction in `[0.0, 1.0]`.
    pub fn fraction(&self) -> f32 {
        if self.bytes_total == 0 {
            if self.files_total == 0 { 0.0 } else { (self.files_done as f32 / self.files_total as f32).clamp(0.0, 1.0) }
        } else {
            (self.bytes_done as f64 / self.bytes_total as f64).clamp(0.0, 1.0) as f32
        }
    }
}

/// Manages local storage, installation status, compiled caches, and Hugging Face downloads
/// for Depth Pro 2 Core ML model packages.
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    root_dir: PathBuf,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new(Self::default_dir())
    }
}

impl ModelRegistry {
    /// Creates a registry rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self { root_dir: root_dir.into() }
    }

    /// Resolves the platform-appropriate default model storage root:
    /// - `$ERISCAMERA_MODELS_DIR` if set and non-empty
    /// - `~/Library/Application Support/ErisCamera/models` on macOS
    /// - `$XDG_DATA_HOME/eriscamera/models` (or `~/.local/share/eriscamera/models`) on other OSes
    pub fn default_dir() -> PathBuf {
        if let Some(custom) = env::var_os(MODELS_DIR_ENV)
            && !custom.is_empty()
        {
            return PathBuf::from(custom);
        }

        #[cfg(target_os = "macos")]
        {
            let home = PathBuf::from(env::var_os("HOME").unwrap_or_default());
            home.join("Library/Application Support/ErisCamera/models")
        }

        #[cfg(not(target_os = "macos"))]
        {
            if let Some(xdg) = env::var_os("XDG_DATA_HOME")
                && !xdg.is_empty()
            {
                return PathBuf::from(xdg).join("eriscamera/models");
            }
            let home = PathBuf::from(env::var_os("HOME").unwrap_or_default());
            home.join(".local/share/eriscamera/models")
        }
    }

    /// Returns the root directory where packages and compiled caches live.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Path to the `.mlpackage` directory for `component`.
    pub fn package_path(&self, component: ModelComponent) -> PathBuf {
        self.root_dir.join(component.mlpackage_name())
    }

    /// Path to the cached compiled `.mlmodelc` directory for `component`.
    pub fn compiled_path(&self, component: ModelComponent) -> PathBuf {
        self.root_dir.join(component.compiled_name())
    }

    /// Returns `true` if `component` is installed with a non-empty `Manifest.json` and
    /// valid Core ML model payload (`Data/com.apple.CoreML/weights/weight.bin` or `model.mlmodel`).
    pub fn is_installed(&self, component: ModelComponent) -> bool {
        let pkg = self.package_path(component);
        let manifest = pkg.join("Manifest.json");
        if !is_non_empty_file(&manifest) {
            return false;
        }

        let coreml_dir = pkg.join("Data/com.apple.CoreML");
        let weights_dir = coreml_dir.join("weights");
        let weight_bin = weights_dir.join("weight.bin");
        let model_file = coreml_dir.join("model.mlmodel");

        if weights_dir.is_dir() {
            is_non_empty_file(&weight_bin)
        } else {
            is_non_empty_file(&weight_bin) || is_non_empty_file(&model_file)
        }
    }

    /// Returns the total on-disk size in bytes of the installed `.mlpackage` directory (`0` if absent).
    pub fn installed_size_bytes(&self, component: ModelComponent) -> u64 {
        dir_size_bytes(&self.package_path(component))
    }

    /// Removes both the downloaded `.mlpackage` and any cached `.mlmodelc` for `component`.
    pub fn remove_component(&self, component: ModelComponent) -> Result<(), DepthError> {
        let pkg = self.package_path(component);
        if pkg.exists() {
            fs::remove_dir_all(&pkg)?;
        }
        let compiled = self.compiled_path(component);
        if compiled.exists() {
            fs::remove_dir_all(&compiled)?;
        }
        Ok(())
    }

    /// Downloads all files belonging to `component` from `apple/DepthPro2-coreml` on Hugging Face.
    ///
    /// Existing files whose byte sizes match the remote manifest are skipped. Downloads stream
    /// into `<dest>.part` files and atomically rename on completion, polling partial sizes every
    /// 150ms to report live [`ModelDownloadProgress`]. Any stale `.mlmodelc` cache is removed
    /// whenever new files are downloaded.
    pub fn download_component(
        &self,
        component: ModelComponent,
        mut on_progress: impl FnMut(ModelDownloadProgress),
    ) -> Result<PathBuf, DepthError> {
        let pkg_name = component.mlpackage_name();
        let tree_url = format!("https://huggingface.co/api/models/{HF_REPO_ID}/tree/main/{pkg_name}?recursive=true");

        let output = Command::new("curl")
            .args(["-fsSL", "--retry", "3", &tree_url])
            .output()
            .map_err(|err| DepthError::DownloadFailed(format!("failed to invoke curl: {err}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(DepthError::DownloadFailed(format!(
                "Hugging Face tree API request failed for {pkg_name}: {stderr}"
            )));
        }

        let body = String::from_utf8(output.stdout)
            .map_err(|err| DepthError::DownloadFailed(format!("invalid UTF-8 from Hugging Face API: {err}")))?;
        let files = parse_hf_tree_json(&body, pkg_name)?;

        let files_total = files.len();
        let bytes_total: u64 = files.iter().map(|f| f.size).sum();
        let mut files_done = 0usize;
        let mut bytes_done = 0u64;
        let mut cleared_compiled_cache = false;

        fs::create_dir_all(&self.root_dir)?;

        for file in &files {
            let dest = self.root_dir.join(&file.path);
            if fs::metadata(&dest).is_ok_and(|meta| meta.is_file() && meta.len() == file.size) {
                files_done += 1;
                bytes_done = bytes_done.saturating_add(file.size);
                on_progress(ModelDownloadProgress {
                    component,
                    files_done,
                    files_total,
                    bytes_done,
                    bytes_total,
                    current_file: file.path.clone(),
                });
                continue;
            }

            if !cleared_compiled_cache {
                let compiled = self.compiled_path(component);
                if compiled.exists() {
                    let _ = fs::remove_dir_all(&compiled);
                }
                cleared_compiled_cache = true;
            }

            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }

            let partial = part_file_path(&dest);
            let _ = fs::remove_file(&partial);

            let url = format!("https://huggingface.co/{HF_REPO_ID}/resolve/main/{}", file.path);
            let mut child = Command::new("curl")
                .args(["-fsSL", "--retry", "3", "-o"])
                .arg(&partial)
                .arg(&url)
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|err| DepthError::DownloadFailed(format!("failed to spawn curl: {err}")))?;

            let status = loop {
                if let Some(status) =
                    child.try_wait().map_err(|err| DepthError::DownloadFailed(format!("curl wait error: {err}")))?
                {
                    break status;
                }
                let fetched = fs::metadata(&partial).map_or(0, |m| m.len()).min(file.size);
                on_progress(ModelDownloadProgress {
                    component,
                    files_done,
                    files_total,
                    bytes_done: bytes_done.saturating_add(fetched),
                    bytes_total,
                    current_file: file.path.clone(),
                });
                thread::sleep(Duration::from_millis(150));
            };

            let actual_size = fs::metadata(&partial).map_or(0, |m| m.len());
            if !status.success() || (file.size > 0 && actual_size != file.size) {
                let mut stderr_buf = String::new();
                if let Some(mut stderr) = child.stderr.take() {
                    let _ = stderr.read_to_string(&mut stderr_buf);
                }
                let _ = fs::remove_file(&partial);
                let detail = if stderr_buf.trim().is_empty() {
                    format!("expected {} bytes, got {actual_size} bytes (exit {status})", file.size)
                } else {
                    stderr_buf.trim().to_string()
                };
                return Err(DepthError::DownloadFailed(format!("failed downloading {}: {detail}", file.path)));
            }

            fs::rename(&partial, &dest)?;
            files_done += 1;
            bytes_done = bytes_done.saturating_add(file.size);
            on_progress(ModelDownloadProgress {
                component,
                files_done,
                files_total,
                bytes_done,
                bytes_total,
                current_file: file.path.clone(),
            });
        }

        Ok(self.package_path(component))
    }
}

/// Parsed file entry from the Hugging Face tree listing API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HfFileEntry {
    pub path: String,
    pub size: u64,
}

#[derive(Debug, Deserialize)]
struct RawHfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<RawHfLfs>,
}

#[derive(Debug, Deserialize)]
struct RawHfLfs {
    size: u64,
}

/// Parses a Hugging Face `/tree/main/<pkg>?recursive=true` JSON array into validated file entries.
pub(crate) fn parse_hf_tree_json(json: &str, pkg_name: &str) -> Result<Vec<HfFileEntry>, DepthError> {
    let entries: Vec<RawHfTreeEntry> = serde_json::from_str(json)?;
    let prefix = format!("{pkg_name}/");
    let mut files = Vec::new();

    for entry in entries {
        if entry.entry_type != "file" {
            continue;
        }
        if !entry.path.starts_with(&prefix) || !is_safe_relative_path(&entry.path) {
            return Err(DepthError::DownloadFailed(format!(
                "rejected unexpected remote file path '{}' for package '{pkg_name}'",
                entry.path
            )));
        }
        let size = entry.lfs.map_or(entry.size, |lfs| lfs.size);
        files.push(HfFileEntry { path: entry.path, size });
    }

    if files.is_empty() {
        return Err(DepthError::DownloadFailed(format!(
            "Hugging Face tree API returned no files for package '{pkg_name}'"
        )));
    }

    Ok(files)
}

fn is_safe_relative_path(path: &str) -> bool {
    let p = Path::new(path);
    if p.is_absolute() {
        return false;
    }
    p.components().all(|c| matches!(c, Component::Normal(_)))
}

fn part_file_path(dest: &Path) -> PathBuf {
    let mut os: OsString = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let Ok(read_dir) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in read_dir.flatten() {
        total = total.saturating_add(dir_size_bytes(&entry.path()));
    }
    total
}
