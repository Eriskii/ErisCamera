//! Error types for depth estimation, model management, and backend inference.

use std::path::PathBuf;

use thiserror::Error;

/// Errors produced during depth estimation, model registry operations, or ML inference.
#[derive(Debug, Error)]
pub enum DepthError {
    /// Requested model package is not installed on disk.
    #[error("depth model not installed at {}", .0.display())]
    ModelNotInstalled(PathBuf),

    /// Downloading model files from the remote registry failed.
    #[error("model download failed: {0}")]
    DownloadFailed(String),

    /// Apple Core ML model compilation, loading, or inference failed.
    #[error("Core ML error: {0}")]
    CoreMl(String),

    /// Input image or request parameters are invalid.
    #[error("invalid depth input: {0}")]
    InvalidInput(String),

    /// Filesystem or subprocess I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON deserialization or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
