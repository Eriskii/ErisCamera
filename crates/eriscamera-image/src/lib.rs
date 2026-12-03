//! Linear-light HDR image decoding, EXIF extraction, RAW/DNG development, tone mapping, and export pipeline.

pub mod aux_depth;
pub mod color;
pub mod decode;
pub mod dng;
pub mod error;
pub mod exif;
pub mod export;
pub mod linear;

pub use aux_depth::{EmbeddedDepthData, apply_orientation_to_plane, extract_embedded_depth};
pub use color::{
    SDR_HIGHLIGHT_PEAK, SDR_HIGHLIGHT_THRESHOLD, ToneMapCurve, expand_sdr_highlights_channel,
    expand_sdr_highlights_pixel, tonemap_pixel,
};
#[cfg(target_os = "macos")]
pub use decode::decode_with_imageio;
pub use decode::{DecodeOptions, DecodedPhoto, RawDecodeMode, is_supported_extension, load_photo};
pub use dng::{
    build_exif_tiff_bytes, parse_dng_lens_opcodes, parse_opcode_list_bytes, read_dng_baseline_exposure,
    write_linear_dng, write_tiff_with_exif,
};
pub use error::ImageError;
pub use exif::{
    ExportMetadata, GpsMetadata, NativeLensCorrection, Orientation, PhotoMetadata, RawCameraColorProfile,
    known_camera_crop_factor, read_exif_metadata,
};
pub use export::{
    ExportFormat, export_image, export_image_with_metadata, export_rgba8_display, export_rgba8_display_with_metadata,
    linear_to_rgba8_srgb, smart_export_format,
};
pub use linear::{
    ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_srgb_to_linear_p3, linear_to_srgb_channel,
    srgb_to_linear_channel,
};

#[cfg(test)]
mod tests;
