//! Error types for `eriscamera-film`.

use thiserror::Error;

/// Errors returned by film simulation, `.erisfilm` serialization, and diagram rendering.
#[derive(Debug, Error)]
pub enum FilmError {
    /// Requested film stock identifier or alias was not found in the catalog.
    #[error("unknown film stock: {0}")]
    UnknownFilmStock(String),
    /// Invalid film parameter, LUT dimension, or diagram configuration.
    #[error("invalid film configuration: {0}")]
    InvalidConfig(String),
    /// Failed to read or write a `.erisfilm` file on disk.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Failed to encode or decode a `.erisfilm` JSON document.
    #[error("JSON error: {0}")]
    Json(String),
    /// Unsupported `.erisfilm` schema version.
    #[error("unsupported .erisfilm schema version: expected {expected}, found {found}")]
    UnsupportedSchemaVersion { expected: u32, found: u32 },
    /// Failed to encode a rendered sensitometric diagram to PNG.
    #[error("PNG encoding error: {0}")]
    PngEncode(String),
}
