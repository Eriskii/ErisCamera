//! Error types for `eriscamera-optics`.

use thiserror::Error;

/// Errors returned by optical calculations, atlas serialization, and diagram rendering.
#[derive(Debug, Error)]
pub enum OpticsError {
    /// Failed to serialize a PSF atlas or optical structure.
    #[error("serialization error: {0}")]
    Serialization(String),
    /// Failed to deserialize a PSF atlas or optical structure.
    #[error("deserialization error: {0}")]
    Deserialization(String),
    /// Loaded PSF atlas binary has an incompatible format version.
    #[error("unsupported PSF atlas version: expected {expected}, found {found}")]
    UnsupportedAtlasVersion { expected: u32, found: u32 },
    /// Invalid lens or PSF atlas configuration.
    #[error("invalid optical configuration: {0}")]
    InvalidConfig(String),
    /// Failed to encode a rendered diagram or gallery to PNG.
    #[error("PNG encoding error: {0}")]
    PngEncode(String),
    /// Failed to allocate or render a diagram pixmap.
    #[error("rendering error: {0}")]
    Render(String),
    /// Failed to read or write a lens file on disk.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Failed to encode or decode a `.erislens` JSON document.
    #[error("JSON error: {0}")]
    Json(String),
}
