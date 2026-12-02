//! Error types for image decoding, EXIF extraction, and color export.

use thiserror::Error;

/// Errors returned by image decoding, RAW development, and export operations.
#[derive(Debug, Error)]
pub enum ImageError {
    /// Underlying filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Standard raster decoding error (JPEG, PNG, TIFF, WebP, HEIC/ImageIO).
    #[error("Image decode error: {0}")]
    Decode(String),

    /// Camera RAW / DNG decoding or development error.
    #[error("RAW decode error: {0}")]
    RawDecode(String),

    /// Image export / encoding error.
    #[error("Image encode error: {0}")]
    Encode(String),

    /// File format or extension is unsupported on this platform.
    #[error("Unsupported image format: {0}")]
    UnsupportedFormat(String),
}
