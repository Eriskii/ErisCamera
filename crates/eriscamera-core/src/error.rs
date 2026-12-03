//! Unified error type for `eriscamera-core`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("optics error: {0}")]
    Optics(#[from] eriscamera_optics::OpticsError),

    #[error("film error: {0}")]
    Film(#[from] eriscamera_film::FilmError),

    #[error("image error: {0}")]
    Image(#[from] eriscamera_image::ImageError),

    #[error("depth error: {0}")]
    Depth(#[from] eriscamera_depth::DepthError),

    #[error("render error: {0}")]
    Render(#[from] eriscamera_render::RenderError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("configuration parse error: {0}")]
    ConfigParse(#[from] toml::de::Error),

    #[error("configuration serialize error: {0}")]
    ConfigSerialize(#[from] toml::ser::Error),

    #[error("unknown lens id `{0}`")]
    UnknownLens(String),

    #[error("no photo is currently loaded")]
    NoPhotoLoaded,
}
