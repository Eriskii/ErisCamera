//! Linear-light HDR photo decoding (RAW/DNG, JPEG, PNG, TIFF, WebP, and macOS ImageIO HEIC/ProRAW)
//! plus a synthetic linear HDR studio test scene generator.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader};
use rawler::decoders::RawDecodeParams;
use rawler::imgop::chromatic_adaption::adapt_bradford;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::imgop::matrix::{IDENTITY_MATRIX_3, multiply, normalize, pseudo_inverse, transform_1d};
use rawler::imgop::xyz::{Illuminant, SRGB_TO_XYZ_D65};
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::expand_sdr_highlights_pixel;
use crate::error::ImageError;
use crate::exif::{Orientation, PhotoMetadata, read_exif_metadata};
use crate::linear::{ColorSpace, LinearRgbImage, srgb_to_linear_channel};

/// A decoded scene-referred linear RGB photo paired with its extracted camera metadata.
#[derive(Debug, Clone)]
pub struct DecodedPhoto {
    pub image: LinearRgbImage,
    pub metadata: PhotoMetadata,
}

/// Options controlling how input photographs are linearized and prepared for optical simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecodeOptions {
    /// Target scene-referred linear working gamut.
    pub target_color_space: ColorSpace,
    /// Smoothly lifts near-clipped bright highlights `[0.88..1.0]` in SDR 8-bit/16-bit inputs
    /// up to `~3.5x` linear energy so specular reflections and lights produce luminous bokeh
    /// discs. Set to `0.0` to disable. Automatically skipped for RAW/DNG and native HDR files.
    pub sdr_highlight_expansion: f32,
    /// Linear exposure bias in EV stops (`pixel *= 2^ev`).
    pub exposure_bias_ev: f32,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { target_color_space: ColorSpace::LinearDisplayP3, sdr_highlight_expansion: 0.0, exposure_bias_ev: 0.0 }
    }
}

const RAW_EXTENSIONS: &[&str] = &[
    "dng", "arw", "cr2", "cr3", "nef", "nrw", "raf", "orf", "rw2", "pef", "srw", "erf", "kdc", "dcr", "dcs", "iiq",
    "mef", "mos", "mrw", "3fr", "fff", "x3f", "raw", "rwl",
];

const STANDARD_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "webp"];

const IMAGEIO_EXTENSIONS: &[&str] = &["heic", "heif", "hif", "avif"];

/// Returns `true` if `path` has a file extension supported by [`load_photo`] (useful for
/// drag-and-drop filters and batch directory scanning).
pub fn is_supported_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    STANDARD_EXTENSIONS.contains(&lower.as_str())
        || RAW_EXTENSIONS.contains(&lower.as_str())
        || IMAGEIO_EXTENSIONS.contains(&lower.as_str())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileKind {
    Raw,
    ImageIoOnly,
    StandardRaster,
    Unknown,
}

fn detect_file_kind(path: &Path, header: &[u8]) -> (FileKind, Option<&'static str>) {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();

    // Check unmistakable magic bytes first.
    if header.len() >= 15 && header.starts_with(b"FUJIFILMCCD-RAW") {
        return (FileKind::Raw, Some("RAF"));
    }
    if header.len() >= 4 && header.starts_with(b"FOVb") {
        return (FileKind::Raw, Some("X3F"));
    }
    if header.len() >= 4 && (header.starts_with(b"IIU\0") || header.starts_with(b"IIRO")) {
        let label = if header.starts_with(b"IIU\0") { "RW2" } else { "ORF" };
        return (FileKind::Raw, Some(label));
    }
    // ISO Base Media File Format (CR3, HEIC, HEIF, AVIF)
    if header.len() >= 12 && &header[4..8] == b"ftyp" {
        let brand = &header[8..12];
        if brand == b"crx " {
            return (FileKind::Raw, Some("CR3"));
        }
        if matches!(
            brand,
            b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1" | b"msf1" | b"avif" | b"avis"
        ) {
            let label = if matches!(brand, b"avif" | b"avis") { "AVIF" } else { "HEIC" };
            return (FileKind::ImageIoOnly, Some(label));
        }
    }

    // Extension-guided dispatch (important for TIFF-based RAW formats like DNG, ARW, CR2, NEF).
    if RAW_EXTENSIONS.contains(&ext.as_str()) {
        return (FileKind::Raw, None);
    }
    if IMAGEIO_EXTENSIONS.contains(&ext.as_str()) {
        return (FileKind::ImageIoOnly, None);
    }
    if STANDARD_EXTENSIONS.contains(&ext.as_str()) {
        return (FileKind::StandardRaster, None);
    }

    // Fallback magic detection for extensionless files.
    if header.len() >= 3 && header[0] == 0xFF && header[1] == 0xD8 && header[2] == 0xFF {
        return (FileKind::StandardRaster, Some("JPEG"));
    }
    if header.len() >= 8 && header.starts_with(b"\x89PNG\r\n\x1a\n") {
        return (FileKind::StandardRaster, Some("PNG"));
    }
    if header.len() >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"WEBP" {
        return (FileKind::StandardRaster, Some("WEBP"));
    }
    if header.len() >= 4 && (header.starts_with(b"II*\0") || header.starts_with(b"MM\0*")) {
        return (FileKind::StandardRaster, Some("TIFF"));
    }

    (FileKind::Unknown, None)
}

/// Decodes a photograph from disk into scene-referred linear light along with EXIF telemetry.
pub fn load_photo(path: &Path, options: &DecodeOptions) -> Result<DecodedPhoto, ImageError> {
    let mut header = [0u8; 32];
    let header_len = {
        let mut f = File::open(path)?;
        f.read(&mut header)?
    };

    let (kind, magic_label) = detect_file_kind(path, &header[..header_len]);
    let mut metadata = read_exif_metadata(path);
    if let Some(label) = magic_label
        && metadata.format_label.is_empty()
    {
        metadata.format_label = label.to_string();
    }

    let (raw_linear, native_hdr_source) = match kind {
        FileKind::Raw => {
            metadata.is_raw = true;
            if metadata.format_label.is_empty() {
                metadata.format_label = "RAW".to_string();
            }
            #[cfg(target_os = "macos")]
            {
                // Prefer Apple's calibrated native ImageIO RAW engine on macOS (handles Apple
                // ProRAW 48 MP DNG, Sony ARW, Canon CR2/CR3, Nikon NEF, Fuji RAF with exact
                // camera color profiles, white balance, and full sensor resolution), falling back
                // to pure-Rust `rawler` for unsupported exotic RAW formats.
                match decode_with_imageio_and_metadata(path, options.target_color_space, Some(&mut metadata)) {
                    Ok(img) => (img, true),
                    Err(imageio_err) => match decode_raw_with_rawler(path, options.target_color_space, &mut metadata) {
                        Ok(img) => (img, true),
                        Err(rawler_err) => {
                            return Err(ImageError::RawDecode(format!(
                                "macOS ImageIO failed ({imageio_err}); rawler fallback failed ({rawler_err})"
                            )));
                        }
                    },
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let img = decode_raw_with_rawler(path, options.target_color_space, &mut metadata)?;
                (img, true)
            }
        }
        FileKind::ImageIoOnly => {
            #[cfg(target_os = "macos")]
            {
                let img = decode_with_imageio_and_metadata(path, options.target_color_space, Some(&mut metadata))?;
                let has_hdr = img.max_channel_value() > 1.005;
                (img, has_hdr)
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err(ImageError::UnsupportedFormat(format!(
                    "{} decoding requires macOS ImageIO",
                    path.display()
                )));
            }
        }
        FileKind::StandardRaster => {
            // On macOS, decode JPEG/TIFF/WebP/PNG via ColorSync-backed ImageIO first so EVERY
            // embedded ICC v2/v4 profile (Display P3 UTF-16BE, Adobe RGB, ProPhoto RGB, Rec.2020,
            // sRGB) is converted accurately to linear working space without gamut drift.
            // Keep 16-bit/float TIFF/PNG lossless precision intact via `decode_with_imageio_and_metadata`
            // (which renders into 32-bit float Extended Linear sRGB / Display P3).
            #[cfg(target_os = "macos")]
            {
                match decode_with_imageio_and_metadata(path, options.target_color_space, Some(&mut metadata)) {
                    Ok(img) => {
                        let has_hdr = img.max_channel_value() > 1.005;
                        (img, has_hdr)
                    }
                    Err(_) => decode_with_image_crate(path, options.target_color_space)?,
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                decode_with_image_crate(path, options.target_color_space)?
            }
        }
        FileKind::Unknown => match decode_with_image_crate(path, options.target_color_space) {
            Ok((img, is_float_hdr)) => (img, is_float_hdr),
            Err(_) => {
                #[cfg(target_os = "macos")]
                {
                    match decode_with_imageio_and_metadata(path, options.target_color_space, Some(&mut metadata)) {
                        Ok(img) => {
                            let has_hdr = img.max_channel_value() > 1.005;
                            (img, has_hdr)
                        }
                        Err(_) => {
                            return Err(ImageError::UnsupportedFormat(format!(
                                "unrecognized image format: {}",
                                path.display()
                            )));
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    return Err(ImageError::UnsupportedFormat(format!(
                        "unrecognized image format: {}",
                        path.display()
                    )));
                }
            }
        },
    };

    // Normalize orientation so image pixels and metadata dimensions are always upright.
    let mut image = metadata.orientation.apply(raw_linear);
    metadata.width = image.width;
    metadata.height = image.height;

    // Expand near-clipped SDR highlights into smooth linear headroom unless the capture already
    // contains true linear HDR data (RAW/DNG, float TIFF, or HDR ImageIO).
    let has_hdr_headroom = metadata.is_raw || native_hdr_source || image.max_channel_value() > 1.005;
    if !has_hdr_headroom && options.sdr_highlight_expansion > 0.0 {
        let strength = options.sdr_highlight_expansion;
        image.pixels.par_iter_mut().for_each(|p| {
            *p = expand_sdr_highlights_pixel(*p, strength);
        });
    }

    // Apply optional linear exposure bias in EV stops.
    image.scale_exposure(options.exposure_bias_ev);

    // Guarantee output matches requested working linear color space.
    image.convert_color_space_in_place(options.target_color_space);

    Ok(DecodedPhoto { image, metadata })
}

/// Decodes standard raster formats (JPEG, PNG 8/16-bit, TIFF 8/16/32f, WebP) via the `image` crate.
fn decode_with_image_crate(path: &Path, target_color_space: ColorSpace) -> Result<(LinearRgbImage, bool), ImageError> {
    let reader = ImageReader::open(path)?.with_guessed_format().map_err(|e| ImageError::Decode(e.to_string()))?;

    let mut decoder = reader.into_decoder().map_err(|e| ImageError::Decode(e.to_string()))?;

    // Inspect embedded ICC profile to preserve wide-gamut Display P3 JPEGs/PNGs.
    let source_space = match decoder.icc_profile() {
        Ok(Some(icc)) if icc_profile_is_display_p3(&icc) => ColorSpace::LinearDisplayP3,
        _ => ColorSpace::LinearSrgb,
    };

    let dynamic = DynamicImage::from_decoder(decoder).map_err(|e| ImageError::Decode(e.to_string()))?;

    let (mut img, is_float_hdr) = dynamic_image_to_linear(dynamic, source_space);
    img.convert_color_space_in_place(target_color_space);
    Ok((img, is_float_hdr))
}

fn icc_profile_is_display_p3(icc: &[u8]) -> bool {
    // Match ASCII (ICC v2) and UTF-16BE (ICC v4 `mluc` tags used by Apple Display P3 profiles).
    const UTF16BE_DISPLAY_P3: &[u8] =
        &[0, b'D', 0, b'i', 0, b's', 0, b'p', 0, b'l', 0, b'a', 0, b'y', 0, b' ', 0, b'P', 0, b'3'];
    const UTF16BE_P3_D65: &[u8] = &[0, b'P', 0, b'3', 0, b' ', 0, b'D', 0, b'6', 0, b'5'];
    icc.windows(10).any(|w| w.eq_ignore_ascii_case(b"display p3"))
        || icc.windows(9).any(|w| w.eq_ignore_ascii_case(b"displayp3"))
        || icc.windows(UTF16BE_DISPLAY_P3.len()).any(|w| w == UTF16BE_DISPLAY_P3)
        || icc.windows(UTF16BE_P3_D65.len()).any(|w| w == UTF16BE_P3_D65)
}

fn dynamic_image_to_linear(dynamic: DynamicImage, color_space: ColorSpace) -> (LinearRgbImage, bool) {
    match dynamic {
        DynamicImage::ImageRgb8(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(3)
                .map(|c| {
                    [
                        srgb_to_linear_channel(f32::from(c[0]) / 255.0),
                        srgb_to_linear_channel(f32::from(c[1]) / 255.0),
                        srgb_to_linear_channel(f32::from(c[2]) / 255.0),
                    ]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageRgba8(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(4)
                .map(|c| {
                    let a = f32::from(c[3]) / 255.0;
                    [
                        srgb_to_linear_channel(f32::from(c[0]) / 255.0) * a,
                        srgb_to_linear_channel(f32::from(c[1]) / 255.0) * a,
                        srgb_to_linear_channel(f32::from(c[2]) / 255.0) * a,
                    ]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageLuma8(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_iter()
                .map(|&v| {
                    let lin = srgb_to_linear_channel(f32::from(v) / 255.0);
                    [lin; 3]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageLumaA8(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(2)
                .map(|c| {
                    let a = f32::from(c[1]) / 255.0;
                    let lin = srgb_to_linear_channel(f32::from(c[0]) / 255.0) * a;
                    [lin; 3]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageRgb16(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(3)
                .map(|c| {
                    [
                        srgb_to_linear_channel(f32::from(c[0]) / 65535.0),
                        srgb_to_linear_channel(f32::from(c[1]) / 65535.0),
                        srgb_to_linear_channel(f32::from(c[2]) / 65535.0),
                    ]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageRgba16(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(4)
                .map(|c| {
                    let a = f32::from(c[3]) / 65535.0;
                    [
                        srgb_to_linear_channel(f32::from(c[0]) / 65535.0) * a,
                        srgb_to_linear_channel(f32::from(c[1]) / 65535.0) * a,
                        srgb_to_linear_channel(f32::from(c[2]) / 65535.0) * a,
                    ]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageLuma16(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_iter()
                .map(|&v| {
                    let lin = srgb_to_linear_channel(f32::from(v) / 65535.0);
                    [lin; 3]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageLumaA16(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(2)
                .map(|c| {
                    let a = f32::from(c[1]) / 65535.0;
                    let lin = srgb_to_linear_channel(f32::from(c[0]) / 65535.0) * a;
                    [lin; 3]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
        DynamicImage::ImageRgb32F(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> =
                raw.par_chunks_exact(3).map(|c| [sanitize_hdr(c[0]), sanitize_hdr(c[1]), sanitize_hdr(c[2])]).collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), true)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let (w, h) = buf.dimensions();
            let raw = buf.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(4)
                .map(|c| {
                    let a = c[3].clamp(0.0, 1.0);
                    [sanitize_hdr(c[0]) * a, sanitize_hdr(c[1]) * a, sanitize_hdr(c[2]) * a]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), true)
        }
        other => {
            let rgb = other.to_rgb16();
            let (w, h) = rgb.dimensions();
            let raw = rgb.into_raw();
            let pixels: Vec<[f32; 3]> = raw
                .par_chunks_exact(3)
                .map(|c| {
                    [
                        srgb_to_linear_channel(f32::from(c[0]) / 65535.0),
                        srgb_to_linear_channel(f32::from(c[1]) / 65535.0),
                        srgb_to_linear_channel(f32::from(c[2]) / 65535.0),
                    ]
                })
                .collect();
            (LinearRgbImage::from_pixels(w, h, pixels, color_space), false)
        }
    }
}

#[inline]
fn sanitize_hdr(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// Decodes camera RAW / DNG files via `rawler` into unclipped scene-referred linear light,
/// preserving true HDR highlight headroom (`> 1.0`) without tone-curve clipping.
fn decode_raw_with_rawler(
    path: &Path,
    target_color_space: ColorSpace,
    metadata: &mut PhotoMetadata,
) -> Result<LinearRgbImage, ImageError> {
    let rawsource = RawSource::new(path)?;
    let decoder = rawler::get_decoder(&rawsource).map_err(|e| ImageError::RawDecode(e.to_string()))?;
    let decode_params = RawDecodeParams::default();

    let rawimage =
        decoder.raw_image(&rawsource, &decode_params, false).map_err(|e| ImageError::RawDecode(e.to_string()))?;

    // Enrich metadata from rawler's parsed EXIF/camera info whenever kamadak-exif left gaps.
    if let Ok(raw_md) = decoder.raw_metadata(&rawsource, &decode_params) {
        if metadata.camera_make.is_none() && !raw_md.make.trim().is_empty() {
            metadata.camera_make = Some(raw_md.make.trim().to_string());
        }
        if metadata.camera_model.is_none() && !raw_md.model.trim().is_empty() {
            metadata.camera_model = Some(raw_md.model.trim().to_string());
        }
        if metadata.lens_model.is_none() {
            if let Some(lens) = raw_md.lens {
                if !lens.lens_name.trim().is_empty() {
                    metadata.lens_model = Some(lens.lens_name.trim().to_string());
                }
            } else if let Some(lm) = raw_md.exif.lens_model
                && !lm.trim().is_empty()
            {
                metadata.lens_model = Some(lm.trim().to_string());
            }
        }
        if metadata.focal_length_mm.is_none()
            && let Some(fl) = raw_md.exif.focal_length
        {
            let v = fl.as_f32();
            if v.is_finite() && v > 0.0 {
                metadata.focal_length_mm = Some(v);
            }
        }
        if metadata.f_number.is_none()
            && let Some(fnm) = raw_md.exif.fnumber
        {
            let v = fnm.as_f32();
            if v.is_finite() && v > 0.0 {
                metadata.f_number = Some(v);
            }
        }
        if metadata.exposure_time_s.is_none()
            && let Some(et) = raw_md.exif.exposure_time
        {
            let v = et.as_f32();
            if v.is_finite() && v > 0.0 {
                metadata.exposure_time_s = Some(v);
            }
        }
        if metadata.iso.is_none() {
            metadata.iso = raw_md
                .exif
                .iso_speed
                .or_else(|| raw_md.exif.iso_speed_ratings.map(u32::from))
                .or(raw_md.exif.recommended_exposure_index)
                .filter(|&v| v > 0);
        }
        if metadata.orientation == Orientation::Normal
            && let Some(orient) = raw_md.exif.orientation
        {
            metadata.orientation = Orientation::from_exif_u16(orient);
        }
    }

    if metadata.camera_make.is_none() && !rawimage.clean_make.trim().is_empty() {
        metadata.camera_make = Some(rawimage.clean_make.trim().to_string());
    }
    if metadata.camera_model.is_none() && !rawimage.clean_model.trim().is_empty() {
        metadata.camera_model = Some(rawimage.clean_model.trim().to_string());
    }
    if metadata.orientation == Orientation::Normal {
        metadata.orientation = map_rawler_orientation(rawimage.orientation);
    }

    if !matches!(rawimage.cpp, 1 | 3 | 4) {
        return Err(ImageError::RawDecode(format!("unsupported RAW channel count: {}", rawimage.cpp)));
    }

    // Run demosaic and cropping in camera-linear float space, skipping rawler's clipped
    // Calibrate and sRGB gamma steps so HDR highlights > 1.0 stay intact.
    let mut steps = vec![ProcessingStep::Rescale, ProcessingStep::Demosaic, ProcessingStep::FujiRotate];
    if rawimage.fuji_rotation_width.is_none() {
        steps.push(ProcessingStep::CropActiveArea);
    }
    steps.push(ProcessingStep::CropDefault);

    let develop = RawDevelop::new_with(&steps);
    let intermediate = develop.develop_intermediate(&rawimage).map_err(|e| ImageError::RawDecode(e.to_string()))?;

    // Compute unclipped D65 camera-to-linear-sRGB color matrix + white balance.
    let cam2srgb = build_camera_to_linear_srgb_matrix(&rawimage);
    let wb = sanitize_wb_coeffs(rawimage.wb_coeffs);

    let (width, height, pixels) = match intermediate {
        Intermediate::Monochrome(pix) => {
            let w = pix.width as u32;
            let h = pix.height as u32;
            let out: Vec<[f32; 3]> = pix
                .data
                .par_iter()
                .map(|&v| {
                    let c = sanitize_hdr(v);
                    [c, c, c]
                })
                .collect();
            (w, h, out)
        }
        Intermediate::ThreeColor(pix) => {
            let w = pix.width as u32;
            let h = pix.height as u32;
            let out: Vec<[f32; 3]> = pix
                .pixels()
                .par_iter()
                .map(|p| {
                    let r = p[0] * wb[0];
                    let g = p[1] * wb[1];
                    let b = p[2] * wb[2];
                    [
                        sanitize_hdr(cam2srgb[0][0] * r + cam2srgb[0][1] * g + cam2srgb[0][2] * b),
                        sanitize_hdr(cam2srgb[1][0] * r + cam2srgb[1][1] * g + cam2srgb[1][2] * b),
                        sanitize_hdr(cam2srgb[2][0] * r + cam2srgb[2][1] * g + cam2srgb[2][2] * b),
                    ]
                })
                .collect();
            (w, h, out)
        }
        Intermediate::FourColor(pix) => {
            let w = pix.width as u32;
            let h = pix.height as u32;
            let out: Vec<[f32; 3]> = pix
                .pixels()
                .par_iter()
                .map(|p| {
                    let c0 = p[0] * wb[0];
                    let c1 = p[1] * wb[1];
                    let c2 = p[2] * wb[2];
                    let c3 = p[3] * wb[3];
                    [
                        sanitize_hdr(
                            cam2srgb[0][0] * c0 + cam2srgb[0][1] * c1 + cam2srgb[0][2] * c2 + cam2srgb[0][3] * c3,
                        ),
                        sanitize_hdr(
                            cam2srgb[1][0] * c0 + cam2srgb[1][1] * c1 + cam2srgb[1][2] * c2 + cam2srgb[1][3] * c3,
                        ),
                        sanitize_hdr(
                            cam2srgb[2][0] * c0 + cam2srgb[2][1] * c1 + cam2srgb[2][2] * c2 + cam2srgb[2][3] * c3,
                        ),
                    ]
                })
                .collect();
            (w, h, out)
        }
    };

    let mut img = LinearRgbImage::from_pixels(width, height, pixels, ColorSpace::LinearSrgb);
    img.convert_color_space_in_place(target_color_space);
    Ok(img)
}

fn build_camera_to_linear_srgb_matrix(rawimage: &rawler::RawImage) -> [[f32; 4]; 3] {
    let mut xyz2cam: [[f32; 3]; 4] = [[0.0; 3]; 4];
    let (illu, matrix) = rawimage
        .color_matrix_find_first([
            Illuminant::D65,
            Illuminant::A,
            Illuminant::B,
            Illuminant::C,
            Illuminant::D50,
            Illuminant::D55,
            Illuminant::D75,
            Illuminant::Daylight,
            Illuminant::Flash,
        ])
        .unwrap_or_else(|| (Illuminant::D65, IDENTITY_MATRIX_3.as_flattened().to_vec()));

    let d65_matrix = if illu == Illuminant::D65 {
        matrix
    } else if matrix.len() == 9 {
        if let Some(m3) = transform_1d::<3, 3>(&matrix) {
            adapt_bradford(&illu, &Illuminant::D65, &m3).as_flattened().to_vec()
        } else {
            matrix
        }
    } else {
        matrix
    };

    let components = (d65_matrix.len() / 3).min(4);
    for i in 0..components {
        for j in 0..3 {
            xyz2cam[i][j] = d65_matrix[i * 3 + j];
        }
    }

    let rgb2cam = normalize(multiply(&xyz2cam, &SRGB_TO_XYZ_D65));
    pseudo_inverse(rgb2cam)
}

fn sanitize_wb_coeffs(raw_wb: [f32; 4]) -> [f32; 4] {
    if !raw_wb[0].is_finite() || raw_wb[0] <= 0.0 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let clean = |v: f32| if v.is_finite() && v > 0.0 { v } else { 1.0 };
    let r = clean(raw_wb[0]);
    let g = clean(raw_wb[1]);
    let b = clean(raw_wb[2]);
    let g2 = clean(raw_wb[3]);
    // Normalize relative to green channel (`wb[1]`) so cameras storing un-normalized raw integer
    // gains (e.g. `[2048, 1024, 1800, 1024]`) never blow up exposure by 1000x.
    let norm = g.max(1e-6);
    [r / norm, g / norm, b / norm, g2 / norm]
}

fn map_rawler_orientation(orient: rawler::Orientation) -> Orientation {
    match orient {
        rawler::Orientation::Normal | rawler::Orientation::Unknown => Orientation::Normal,
        rawler::Orientation::HorizontalFlip => Orientation::FlipH,
        rawler::Orientation::Rotate180 => Orientation::Rotate180,
        rawler::Orientation::VerticalFlip => Orientation::FlipV,
        rawler::Orientation::Transpose => Orientation::Transpose,
        rawler::Orientation::Rotate90 => Orientation::Rotate90Cw,
        rawler::Orientation::Transverse => Orientation::Transverse,
        rawler::Orientation::Rotate270 => Orientation::Rotate90Ccw,
    }
}

/// Decodes any image supported by Apple's `ImageIO` framework (HEIC, HEIF, AVIF, Apple ProRAW DNG,
/// CR3, ARW, NEF, RAF, JPEG, PNG, TIFF, etc.) directly into scene-referred linear floating-point
/// RGB via a 32-bit float `CGBitmapContext` in Extended Linear sRGB or Extended Linear Display P3.
#[cfg(target_os = "macos")]
pub fn decode_with_imageio(path: &Path, target_color_space: ColorSpace) -> Result<LinearRgbImage, ImageError> {
    decode_with_imageio_and_metadata(path, target_color_space, None)
}

#[cfg(target_os = "macos")]
fn decode_with_imageio_and_metadata(
    path: &Path,
    target_color_space: ColorSpace,
    metadata: Option<&mut PhotoMetadata>,
) -> Result<LinearRgbImage, ImageError> {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::os::unix::ffi::OsStrExt;

    use objc2::runtime::AnyObject;
    use objc2_core_foundation::{CFDictionary, CFIndex, CFRetained, CFString, CFURL, CGPoint, CGRect, CGSize};
    use objc2_core_graphics::{
        CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, CGImageByteOrderInfo,
        CGImageComponentInfo, kCGColorSpaceExtendedLinearDisplayP3, kCGColorSpaceExtendedLinearSRGB,
    };
    use objc2_foundation::{NSDictionary, NSNumber, NSString};

    #[repr(C)]
    struct CGImageSource {
        _opaque: [u8; 0],
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithURL(url: &CFURL, options: Option<&CFDictionary>) -> *mut CGImageSource;
        fn CGImageSourceGetCount(isrc: &CGImageSource) -> usize;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: &CGImageSource,
            index: usize,
            options: Option<&CFDictionary>,
        ) -> *mut CFDictionary;
        fn CGImageSourceCreateImageAtIndex(
            isrc: &CGImageSource,
            index: usize,
            options: Option<&CFDictionary>,
        ) -> *mut CGImage;
        static kCGImageSourceShouldAllowFloat: &'static CFString;
        static kCGImageSourceShouldCacheImmediately: &'static CFString;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    struct OwnedImageSource(NonNull<CGImageSource>);
    impl Drop for OwnedImageSource {
        fn drop(&mut self) {
            // SAFETY: `self.0` was created by `CGImageSourceCreateWithURL` (+1 retain count).
            unsafe { CFRelease(self.0.as_ptr().cast()) };
        }
    }

    struct OwnedCfDict(NonNull<CFDictionary>);
    impl OwnedCfDict {
        fn as_ns_dict(&self) -> &NSDictionary<NSString, AnyObject> {
            // SAFETY: `CFDictionary` is toll-free bridged to `NSDictionary`.
            unsafe { &*(self.0.as_ptr() as *const NSDictionary<NSString, AnyObject>) }
        }
    }
    impl Drop for OwnedCfDict {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0.as_ptr().cast()) };
        }
    }

    fn dict_f32(dict: &NSDictionary<NSString, AnyObject>, key: &str) -> Option<f32> {
        let k = NSString::from_str(key);
        let obj = dict.objectForKey(&k)?;
        let num = obj.downcast_ref::<NSNumber>()?;
        let v = num.doubleValue() as f32;
        (v.is_finite() && v > 0.0).then_some(v)
    }

    fn dict_u32(dict: &NSDictionary<NSString, AnyObject>, key: &str) -> Option<u32> {
        let k = NSString::from_str(key);
        let obj = dict.objectForKey(&k)?;
        let num = obj.downcast_ref::<NSNumber>()?;
        let v = num.integerValue();
        u32::try_from(v).ok().filter(|&n| n > 0)
    }

    fn dict_string(dict: &NSDictionary<NSString, AnyObject>, key: &str) -> Option<String> {
        let k = NSString::from_str(key);
        let obj = dict.objectForKey(&k)?;
        let s = obj.downcast_ref::<NSString>()?.to_string();
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }

    fn dict_sub(
        dict: &NSDictionary<NSString, AnyObject>,
        key: &str,
    ) -> Option<objc2::rc::Retained<NSDictionary<NSString, AnyObject>>> {
        let k = NSString::from_str(key);
        let obj = dict.objectForKey(&k)?;
        let is_dict: bool = unsafe { objc2::msg_send![&*obj, isKindOfClass: objc2::class!(NSDictionary)] };
        if !is_dict {
            return None;
        }
        // SAFETY: Checked `isKindOfClass: NSDictionary`; nested EXIF/TIFF dicts use NSString keys.
        Some(unsafe { objc2::rc::Retained::cast_unchecked(obj) })
    }

    let abs_path = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
    let path_bytes = abs_path.as_os_str().as_bytes();

    // SAFETY: `path_bytes` points to valid UTF-8/POSIX bytes for `path_bytes.len()` bytes.
    let cf_url = unsafe {
        CFURL::from_file_system_representation(None, path_bytes.as_ptr(), path_bytes.len() as CFIndex, false)
    }
    .ok_or_else(|| ImageError::Decode(format!("failed to create CFURL for {}", path.display())))?;

    // SAFETY: `cf_url` is a valid `CFURL`; returned pointer follows the Core Foundation Create rule.
    let src_ptr = unsafe { CGImageSourceCreateWithURL(&cf_url, None) };
    let image_source = NonNull::new(src_ptr)
        .map(OwnedImageSource)
        .ok_or_else(|| ImageError::Decode(format!("ImageIO could not open {}", path.display())))?;

    // Select the highest-resolution image index (avoids accidentally decoding embedded preview
    // thumbnails in multi-image DNG / RAW / HEIF containers).
    let count = unsafe { CGImageSourceGetCount(image_source.0.as_ref()) }.max(1);
    let mut best_index: usize = 0;
    let mut best_pixels: u64 = 0;
    let mut best_props: Option<OwnedCfDict> = None;

    for idx in 0..count {
        let props_ptr = unsafe { CGImageSourceCopyPropertiesAtIndex(image_source.0.as_ref(), idx, None) };
        if let Some(owned) = NonNull::new(props_ptr).map(OwnedCfDict) {
            let ns = owned.as_ns_dict();
            let pw = dict_u32(ns, "PixelWidth").unwrap_or(0) as u64;
            let ph = dict_u32(ns, "PixelHeight").unwrap_or(0) as u64;
            let px = pw * ph;
            if best_props.is_none() || px > best_pixels {
                best_pixels = px;
                best_index = idx;
                best_props = Some(owned);
            }
        }
    }

    // Enrich PhotoMetadata (especially EXIF + Orientation for HEIC / Apple ProRAW DNG where
    // kamadak-exif may not traverse ISO BMFF containers).
    if let (Some(md), Some(props)) = (metadata, best_props.as_ref()) {
        let ns = props.as_ns_dict();
        if md.orientation == Orientation::Normal
            && let Some(orient) = dict_u32(ns, "Orientation")
        {
            md.orientation = Orientation::from_exif_u16(orient as u16);
        }
        if let Some(tiff) = dict_sub(ns, "{TIFF}") {
            if md.orientation == Orientation::Normal
                && let Some(orient) = dict_u32(&tiff, "Orientation")
            {
                md.orientation = Orientation::from_exif_u16(orient as u16);
            }
            if md.camera_make.is_none() {
                md.camera_make = dict_string(&tiff, "Make");
            }
            if md.camera_model.is_none() {
                md.camera_model = dict_string(&tiff, "Model");
            }
        }
        if let Some(exif) = dict_sub(ns, "{Exif}") {
            if md.focal_length_mm.is_none() {
                md.focal_length_mm = dict_f32(&exif, "FocalLength");
            }
            if md.focal_length_35mm_equiv.is_none() {
                md.focal_length_35mm_equiv = dict_f32(&exif, "FocalLenIn35mmFilm");
            }
            if md.f_number.is_none() {
                md.f_number = dict_f32(&exif, "FNumber");
            }
            if md.exposure_time_s.is_none() {
                md.exposure_time_s = dict_f32(&exif, "ExposureTime");
            }
            if md.lens_model.is_none() {
                md.lens_model = dict_string(&exif, "LensModel");
            }
        }
    }

    // Request floating-point full-resolution decode so ProRAW / RAW / HDR HEIC preserve headroom.
    let key_float: &NSString = unsafe { &*(kCGImageSourceShouldAllowFloat as *const CFString as *const NSString) };
    let key_cache: &NSString =
        unsafe { &*(kCGImageSourceShouldCacheImmediately as *const CFString as *const NSString) };
    let val_true = NSNumber::new_bool(true);
    let keys = [key_float, key_cache];
    let vals: [&AnyObject; 2] = [&val_true, &val_true];
    let opts_ns = NSDictionary::from_slices(&keys, &vals);
    // SAFETY: `NSDictionary` is toll-free bridged to `CFDictionary`.
    let opts_cf: &CFDictionary = unsafe { &*(&*opts_ns as *const NSDictionary<_, _> as *const CFDictionary) };

    // SAFETY: `image_source.0` is a live `CGImageSource`; returned `CGImage` follows the Create rule.
    let cg_img_ptr = unsafe { CGImageSourceCreateImageAtIndex(image_source.0.as_ref(), best_index, Some(opts_cf)) };
    let cg_image: CFRetained<CGImage> = NonNull::new(cg_img_ptr)
        .map(|ptr| unsafe { CFRetained::from_raw(ptr) })
        .ok_or_else(|| ImageError::Decode(format!("ImageIO failed to decode primary image in {}", path.display())))?;

    let width = CGImage::width(Some(&cg_image));
    let height = CGImage::height(Some(&cg_image));
    if width == 0 || height == 0 {
        return Err(ImageError::Decode(format!("ImageIO decoded empty dimensions for {}", path.display())));
    }

    let cs_name = match target_color_space {
        ColorSpace::LinearSrgb => unsafe { kCGColorSpaceExtendedLinearSRGB },
        ColorSpace::LinearDisplayP3 => unsafe { kCGColorSpaceExtendedLinearDisplayP3 },
    };
    let color_space = CGColorSpace::with_name(Some(cs_name))
        .ok_or_else(|| ImageError::Decode("failed to create linear CGColorSpace".into()))?;

    // 32-bit float `CGBitmapContext` uses `PremultipliedLast` over a zeroed buffer: for opaque
    // photos (`alpha == 1.0`) RGB values are bit-exact straight linear floats, and for transparent
    // PNGs/TIFFs pixels composite cleanly over black (matching `decode_with_image_crate`).
    let mut rgba_f32 = vec![0.0_f32; width * height * 4];
    let bytes_per_row = width * 4 * std::mem::size_of::<f32>();
    let bitmap_info =
        CGImageAlphaInfo::PremultipliedLast.0 | CGImageComponentInfo::Float.0 | CGImageByteOrderInfo::Order32Host.0;

    // SAFETY: `rgba_f32` lives past the lifetime of `ctx` and has exact byte size `height * bytes_per_row`.
    let ctx = unsafe {
        CGBitmapContextCreate(
            rgba_f32.as_mut_ptr().cast::<c_void>(),
            width,
            height,
            32,
            bytes_per_row,
            Some(&color_space),
            bitmap_info,
        )
    }
    .ok_or_else(|| ImageError::Decode("failed to create 32-bit float CGBitmapContext".into()))?;

    let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(width as f64, height as f64));
    CGContext::draw_image(Some(&ctx), rect, Some(&cg_image));
    drop(ctx);

    let pixels: Vec<[f32; 3]> = rgba_f32
        .par_chunks_exact(4)
        .map(|px| [sanitize_hdr(px[0]), sanitize_hdr(px[1]), sanitize_hdr(px[2])])
        .collect();

    Ok(LinearRgbImage::from_pixels(width as u32, height as u32, pixels, target_color_space))
}

/// Generates a rich synthetic **HDR linear studio test scene** designed to showcase realistic
/// optical bokeh (spherical aberration, LoCA, cat's-eye swirl, and foreground/background focus
/// racking):
///
/// - Dark atmospheric backdrop with crisp warm tungsten & cool cyan HDR point lights (`4.0..12.0`
///   linear intensity) spanning both center and outer corners (3.5m–8.0m)
/// - Warm walnut wood tabletop with subtle reflections
/// - Mid-ground sculpted sculptural ceramic vase & optical focus resolution target (~1.2m)
/// - Foreground ceramic espresso cup with a bright specular rim highlight (~0.55m, lower-left)
pub fn generate_studio_sample_photo(width: u32, height: u32) -> DecodedPhoto {
    let w = width.max(1);
    let h = height.max(1);
    let aspect = w as f32 / h as f32;

    // Background HDR bokeh point lights: (u, v, radius_v, linear_rgb)
    const HDR_LIGHTS: &[(f32, f32, f32, [f32; 3])] = &[
        // Warm tungsten fairy lights across top & upper corners (cat's-eye showcase)
        (0.08, 0.14, 0.013, [11.5, 6.0, 1.5]),
        (0.16, 0.28, 0.010, [9.2, 4.4, 1.0]),
        (0.24, 0.11, 0.009, [10.4, 5.8, 1.8]),
        (0.35, 0.22, 0.011, [8.6, 4.1, 1.1]),
        (0.62, 0.15, 0.012, [12.0, 6.8, 2.0]),
        (0.76, 0.26, 0.010, [9.8, 4.9, 1.3]),
        (0.88, 0.13, 0.014, [11.0, 5.5, 1.4]),
        (0.93, 0.34, 0.011, [8.2, 3.6, 0.9]),
        // Cool cyan-teal studio accent lights (LoCA & color contrast showcase)
        (0.11, 0.44, 0.011, [0.9, 7.2, 10.5]),
        (0.28, 0.37, 0.008, [1.2, 8.4, 11.2]),
        (0.71, 0.10, 0.009, [0.8, 6.8, 9.8]),
        (0.84, 0.42, 0.012, [1.1, 7.8, 10.8]),
        (0.91, 0.52, 0.009, [0.7, 5.4, 8.6]),
        // Subtle ruby-amber & emerald pinpoints in deeper backdrop
        (0.44, 0.12, 0.007, [9.5, 2.2, 3.2]),
        (0.56, 0.24, 0.007, [1.5, 7.2, 4.6]),
        (0.19, 0.53, 0.008, [7.8, 3.2, 1.2]),
    ];

    let mut pixels = vec![[0.0_f32; 3]; (w as usize) * (h as usize)];

    pixels.par_chunks_exact_mut(w as usize).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / h as f32;

        for (x, pixel) in row.iter_mut().enumerate() {
            let u = (x as f32 + 0.5) / w as f32;

            // 1. Atmospheric dark studio background with subtle warm-left / cool-right falloff.
            let dx_c = (u - 0.5) * aspect;
            let dy_c = v - 0.42;
            let vig = (1.0 - 0.35 * (dx_c * dx_c + dy_c * dy_c)).clamp(0.35, 1.0);
            let mut rgb = [
                (0.016 + 0.020 * (1.0 - u) * (1.0 - v)) * vig,
                (0.018 + 0.016 * (1.0 - v)) * vig,
                (0.030 + 0.026 * u * (1.0 - 0.5 * v)) * vig,
            ];

            // Add HDR point lights onto the backdrop (above the tabletop horizon).
            if v < 0.67 {
                let min_r = 1.2 / h as f32;
                for &(lu, lv, r_v, light_rgb) in HDR_LIGHTS {
                    let eff_r = r_v.max(min_r);
                    let ddx = (u - lu) * aspect;
                    let ddy = v - lv;
                    let d2 = ddx * ddx + ddy * ddy;
                    let core_r2 = eff_r * eff_r;
                    if d2 < core_r2 * 18.0 {
                        // Crisp hot disc + soft optical halo.
                        let core = (-d2 / (core_r2 * 0.55)).exp();
                        let halo = 0.14 * (-d2 / (core_r2 * 5.5)).exp();
                        let weight = core + halo;
                        rgb[0] += light_rgb[0] * weight;
                        rgb[1] += light_rgb[1] * weight;
                        rgb[2] += light_rgb[2] * weight;
                    }
                }
            }

            // 2. Warm walnut tabletop (v >= 0.64) with procedural wood grain and light reflections.
            if v >= 0.64 {
                let table_t = ((v - 0.64) / 0.36).clamp(0.0, 1.0);
                let persp_z = 0.25 + table_t * 1.4;
                let gx = (u - 0.5) * 18.0 * persp_z;
                let gy = table_t * 28.0;
                let grain = 0.5 + 0.35 * (gy + 1.4 * (gx * 0.45).sin()).sin() + 0.15 * (gy * 2.7 + gx * 0.9).cos();
                let wood_mod = 0.78 + 0.44 * grain;
                let depth_fade = 0.45 + 0.55 * table_t;

                let mut table_rgb =
                    [0.135 * wood_mod * depth_fade, 0.068 * wood_mod * depth_fade, 0.032 * wood_mod * depth_fade];

                // Soft tabletop sheen reflecting upper warm & cyan background lights.
                let warm_sheen = (-((u - 0.32) * 3.2).powi(2) - ((table_t - 0.30) * 3.0).powi(2)).exp();
                let cyan_sheen = (-((u - 0.78) * 3.5).powi(2) - ((table_t - 0.28) * 3.2).powi(2)).exp();
                table_rgb[0] += 0.12 * warm_sheen + 0.01 * cyan_sheen;
                table_rgb[1] += 0.06 * warm_sheen + 0.06 * cyan_sheen;
                table_rgb[2] += 0.02 * warm_sheen + 0.09 * cyan_sheen;

                // Soft contact shadow under mid-ground vase and foreground cup.
                let vase_sh = (((u - 0.48) / 0.13).powi(2) + ((v - 0.70) / 0.045).powi(2)).sqrt();
                let cup_sh = (((u - 0.22) / 0.15).powi(2) + ((v - 0.91) / 0.055).powi(2)).sqrt();
                let shadow =
                    (0.28 + 0.72 * smoothstep(0.55, 1.25, vase_sh)) * (0.22 + 0.78 * smoothstep(0.50, 1.20, cup_sh));
                table_rgb[0] *= shadow;
                table_rgb[1] *= shadow;
                table_rgb[2] *= shadow;

                let horizon_blend = smoothstep(0.64, 0.652, v);
                for c in 0..3 {
                    rgb[c] = rgb[c] * (1.0 - horizon_blend) + table_rgb[c] * horizon_blend;
                }
            }

            // 3. Mid-ground optical focus resolution card (~1.2m, right of center).
            if (0.64..=0.82).contains(&u) && (0.39..=0.69).contains(&v) {
                let cu = (u - 0.64) / 0.18;
                let cv = (v - 0.39) / 0.30;
                let border = cu < 0.05 || cu > 0.95 || cv < 0.04 || cv > 0.96;
                let shade = 0.78 + 0.22 * (1.0 - 0.6 * cu) * (1.0 - 0.3 * cv);
                let mut card = if border {
                    [0.06 * shade, 0.065 * shade, 0.075 * shade]
                } else {
                    [0.64 * shade, 0.62 * shade, 0.58 * shade]
                };

                if !border {
                    // Upper section: crisp high-contrast vertical & horizontal resolution line pairs.
                    if cv > 0.10 && cv < 0.44 && cu > 0.12 && cu < 0.88 {
                        let bars =
                            if cu < 0.50 { ((cu * 42.0).sin() > 0.0) as u8 } else { ((cv * 36.0).sin() > 0.0) as u8 };
                        if bars == 0 {
                            card = [0.035, 0.038, 0.042];
                        }
                    }
                    // Lower section: concentric focus bullseye & crosshair.
                    if (0.50..=0.90).contains(&cv) {
                        let bx = (cu - 0.50) * 1.25;
                        let by = (cv - 0.70) * 2.1;
                        let r = (bx * bx + by * by).sqrt();
                        if r < 0.38 {
                            let ring = ((r * 34.0).sin() > 0.0) ^ (bx.abs() < 0.025 || by.abs() < 0.025);
                            if ring {
                                card = [0.04, 0.045, 0.055];
                            }
                        }
                    }
                }

                // Subtle brass top clip highlight.
                if cv < 0.05 && (cu - 0.5).abs() < 0.18 {
                    card = [1.8, 1.35, 0.55];
                }
                rgb = card;
            }

            // 4. Mid-ground sculptural ceramic vase (~1.2m, center `u = 0.48, v = 0.28..0.71`).
            if (0.28..=0.71).contains(&v) {
                let tv = (v - 0.28) / 0.43; // 0 = lip, 1 = base
                // Lathe profile: flared neck, cinched waist, rounded belly, tapered foot.
                let half_w = (0.044
                    + 0.048 * (tv * std::f32::consts::PI).sin().powf(1.25)
                    + 0.014 * ((1.0 - tv) * 4.5).exp().min(1.5) * 0.25)
                    / aspect.max(0.7);
                let du = u - 0.48;
                if du.abs() <= half_w {
                    let nx = (du / half_w).clamp(-1.0, 1.0);
                    let nz = (1.0 - nx * nx).max(0.0).sqrt();
                    let ny = -0.35 * (tv * std::f32::consts::PI).cos();
                    let n_len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                    let (nx, ny, nz) = (nx / n_len, ny / n_len, nz / n_len);

                    // Warm key light from upper-left + cool cyan rim light from right.
                    let key_dot = (nx * -0.58 + ny * -0.45 + nz * 0.68).max(0.0);
                    let rim_dot = (nx * 0.85 + ny * -0.15 + nz * 0.50).max(0.0).powf(2.2);

                    // Fine woven diamond engraving texture for crisp micro-detail inspection.
                    let angle = nx.asin();
                    let hatch = 0.90 + 0.10 * ((angle * 18.0 + tv * 42.0).sin() * (angle * 18.0 - tv * 42.0).sin());

                    // Glazed ivory-terracotta body with metallic gold accent bands.
                    let is_gold_band = (tv - 0.22).abs() < 0.028 || (tv - 0.72).abs() < 0.022 || tv < 0.035;
                    let albedo = if is_gold_band {
                        [0.85, 0.58, 0.18]
                    } else if tv < 0.36 {
                        [0.54 * hatch, 0.50 * hatch, 0.44 * hatch]
                    } else {
                        [0.42 * hatch, 0.19 * hatch, 0.12 * hatch]
                    };

                    // Blinn-Phong specular glint (stronger HDR glint on gold bands).
                    let hx = -0.34_f32;
                    let hy = -0.26_f32;
                    let hz = 0.90_f32;
                    let spec_dot = (nx * hx + ny * hy + nz * hz).max(0.0);
                    let spec = if is_gold_band { 2.6 * spec_dot.powf(48.0) } else { 0.65 * spec_dot.powf(28.0) };

                    let mut vase_rgb = [
                        albedo[0] * (0.06 + 0.95 * key_dot) + 0.12 * rim_dot + spec * 1.15,
                        albedo[1] * (0.06 + 0.82 * key_dot) + 0.42 * rim_dot + spec * 0.95,
                        albedo[2] * (0.08 + 0.68 * key_dot) + 0.62 * rim_dot + spec * 0.65,
                    ];

                    // Subtle dark interior inside the very top lip.
                    if tv < 0.022 && du.abs() < half_w * 0.78 {
                        vase_rgb = [0.025, 0.020, 0.018];
                    }

                    let edge_aa = smoothstep(half_w, half_w - 0.0025, du.abs());
                    for c in 0..3 {
                        rgb[c] = rgb[c] * (1.0 - edge_aa) + vase_rgb[c] * edge_aa;
                    }
                }
            }

            // 5. Foreground ceramic espresso cup & glowing metallic rim (~0.55m, lower-left).
            if (0.71..=0.95).contains(&v) {
                let tv = (v - 0.71) / 0.24; // 0 = top rim, 1 = bottom
                let half_w = (0.115 - 0.024 * tv * tv) / aspect.max(0.75);
                let du = u - 0.22;

                // Top elliptical cup mouth & coffee surface.
                let rim_dy = (v - 0.735) / 0.028;
                let rim_dx = du / half_w.max(1e-4);
                let rim_r = (rim_dx * rim_dx + rim_dy * rim_dy).sqrt();

                if rim_r <= 1.04 {
                    let is_lip = rim_r >= 0.84;
                    let mut top_rgb = if is_lip {
                        // Bright specular highlight along the foreground ceramic rim.
                        let glint = (-((rim_dx + 0.35) * 3.0).powi(2)).exp();
                        let rim_glint = 0.75 + 4.2 * glint;
                        [rim_glint * 1.05, rim_glint * 0.92, rim_glint * 0.72]
                    } else {
                        // Rich dark espresso crema meniscus inside cup.
                        let crema = 0.45 + 0.55 * (1.0 - rim_r * 0.6);
                        [0.14 * crema, 0.065 * crema, 0.025 * crema]
                    };
                    let aa = smoothstep(1.04, 0.98, rim_r);
                    for c in 0..3 {
                        top_rgb[c] = rgb[c] * (1.0 - aa) + top_rgb[c] * aa;
                    }
                    rgb = top_rgb;
                } else if v >= 0.735 && du.abs() <= half_w {
                    let nx = (du / half_w).clamp(-1.0, 1.0);
                    let nz = (1.0 - nx * nx).max(0.0).sqrt();
                    let key = (nx * -0.62 + nz * 0.78).max(0.0);
                    let rim = (nx * 0.85 + nz * 0.45).max(0.0).powf(2.4);
                    let spec = (nx * -0.42 + nz * 0.90).max(0.0).powf(36.0);

                    // Deep matte cobalt-slate ceramic glaze with subtle vertical flutes.
                    let flute = 0.92 + 0.08 * (nx * 24.0).cos();
                    let cup_rgb = [
                        0.085 * flute * (0.10 + 0.95 * key) + 0.08 * rim + 1.8 * spec,
                        0.155 * flute * (0.10 + 0.90 * key) + 0.36 * rim + 1.5 * spec,
                        0.235 * flute * (0.14 + 0.88 * key) + 0.58 * rim + 1.2 * spec,
                    ];
                    let aa = smoothstep(half_w, half_w - 0.003, du.abs());
                    for c in 0..3 {
                        rgb[c] = rgb[c] * (1.0 - aa) + cup_rgb[c] * aa;
                    }
                }
            }

            *pixel = rgb;
        }
    });

    let image = LinearRgbImage::from_pixels(w, h, pixels, ColorSpace::LinearSrgb);
    let metadata = PhotoMetadata {
        width: w,
        height: h,
        focal_length_mm: Some(50.0),
        focal_length_35mm_equiv: Some(50.0),
        f_number: Some(1.4),
        exposure_time_s: Some(1.0 / 125.0),
        iso: Some(100),
        camera_make: Some("ErisCamera".to_string()),
        camera_model: Some("Synthetic Studio HDR".to_string()),
        lens_model: Some("50mm f/1.4 Reference".to_string()),
        orientation: Orientation::Normal,
        is_raw: true,
        format_label: "HDR Studio".to_string(),
    };

    DecodedPhoto { image, metadata }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
