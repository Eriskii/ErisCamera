//! Linear-light HDR image decoding, EXIF extraction, RAW/DNG development, tone mapping, and export pipeline.

pub mod color;
pub mod decode;
pub mod error;
pub mod exif;
pub mod export;
pub mod linear;

pub use color::{
    SDR_HIGHLIGHT_PEAK, SDR_HIGHLIGHT_THRESHOLD, ToneMapCurve, expand_sdr_highlights_channel,
    expand_sdr_highlights_pixel, tonemap_pixel,
};
#[cfg(target_os = "macos")]
pub use decode::decode_with_imageio;
pub use decode::{DecodeOptions, DecodedPhoto, generate_studio_sample_photo, is_supported_extension, load_photo};
pub use error::ImageError;
pub use exif::{Orientation, PhotoMetadata, read_exif_metadata};
pub use export::{ExportFormat, export_image, export_rgba8_display, linear_to_rgba8_srgb, smart_export_format};
pub use linear::{
    ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_srgb_to_linear_p3, linear_to_srgb_channel,
    srgb_to_linear_channel,
};

#[cfg(test)]
mod tests;
