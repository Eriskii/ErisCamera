//! Display-referred and linear RAW image export (Linear DNG 1.4 16-bit & 32-bit float,
//! 32-bit float Linear TIFF, 16-bit TIFF, JPEG, HEIC on macOS, PNG8, PNG16) with full ICC
//! Display P3 / sRGB color profiling and lossless EXIF/GPS metadata passthrough.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::{ToneMapCurve, tonemap_pixel};
use crate::dng::{build_exif_tiff_bytes, write_linear_dng, write_tiff_with_exif};
use crate::error::ImageError;
use crate::exif::ExportMetadata;
use crate::linear::{
    ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_srgb_to_linear_p3, linear_to_srgb_channel,
};

/// Supported output file formats for final rendered images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportFormat {
    /// 8-bit per channel JPEG with quality in `1..=100` (compact, ICC + EXIF tagged).
    Jpeg { quality: u8 },
    /// Apple HEIC/HEIF with quality in `1..=100` (uses native macOS ImageIO with Display P3 ICC
    /// and full EXIF/GPS passthrough; falls back to JPEG on non-macOS platforms).
    Heic { quality: u8 },
    /// 8-bit per channel sRGB/P3 PNG (lossless, balanced adaptive compression, `eXIf` chunk).
    Png8,
    /// 16-bit per channel sRGB/P3 PNG (archival lossless precision, `eXIf` chunk).
    Png16,
    /// 16-bit per channel display-referred RGB TIFF (archival precision with embedded EXIF/GPS).
    Tiff16,
    /// 32-bit IEEE floating-point scene-referred linear RGB TIFF (unclipped HDR + EXIF/GPS).
    Tiff32Float,
    /// Pass-through Adobe Linear DNG 1.4 (16-bit linear RGB with automatic `BaselineExposure`
    /// HDR headroom, exact `ColorMatrix1`/`ForwardMatrix1`, and full EXIF/GPS SubIFDs).
    Dng16,
    /// Pass-through Adobe Linear DNG 1.4 (32-bit IEEE float unclipped linear RGB + EXIF/GPS).
    DngFloat32,
}

impl Default for ExportFormat {
    fn default() -> Self {
        Self::Jpeg { quality: 92 }
    }
}

impl ExportFormat {
    /// Canonical lowercase file extension for this export format.
    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::Jpeg { .. } => "jpg",
            Self::Heic { .. } => "heic",
            Self::Png8 | Self::Png16 => "png",
            Self::Tiff16 | Self::Tiff32Float => "tiff",
            Self::Dng16 | Self::DngFloat32 => "dng",
        }
    }

    /// Returns `true` for scene-referred unclipped linear output formats (Linear DNG / 32f TIFF)
    /// that skip display tone mapping and gamma encoding for downstream RAW editors.
    pub const fn is_linear_raw(self) -> bool {
        matches!(self, Self::Dng16 | Self::DngFloat32 | Self::Tiff32Float)
    }
}

/// Chooses a size- and workflow-appropriate default export format matching the source photograph:
/// camera RAW sources default to pass-through **Linear DNG 16-bit** ready for Lightroom / Capture
/// One / Darktable / Apple Photos, while display formats default to compact matching formats.
pub fn smart_export_format(source_path: Option<&Path>, is_raw: bool) -> ExportFormat {
    if is_raw {
        return ExportFormat::Dng16;
    }
    let ext = source_path.and_then(|p| p.extension()).and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        #[cfg(target_os = "macos")]
        "heic" | "heif" | "hif" => ExportFormat::Heic { quality: 90 },
        "png" => ExportFormat::Png8,
        _ => ExportFormat::Jpeg { quality: 92 },
    }
}

/// Converts a linear RGB pixel between working color spaces.
#[inline]
fn convert_color_space(rgb: [f32; 3], from: ColorSpace, to: ColorSpace) -> [f32; 3] {
    match (from, to) {
        (ColorSpace::LinearSrgb, ColorSpace::LinearDisplayP3) => linear_srgb_to_linear_p3(rgb),
        (ColorSpace::LinearDisplayP3, ColorSpace::LinearSrgb) => linear_p3_to_linear_srgb(rgb),
        _ => rgb,
    }
}

/// Converts a scene-referred [`LinearRgbImage`] to an 8-bit sRGB RGBA buffer (`[R, G, B, 255]`)
/// in parallel using `rayon`, suitable for live GUI previews and thumbnails.
pub fn linear_to_rgba8_srgb(image: &LinearRgbImage, tonemap: ToneMapCurve, rolloff: f32) -> Vec<u8> {
    let pixel_count = (image.width as usize) * (image.height as usize);
    let mut out = vec![0u8; pixel_count * 4];
    let src_space = image.color_space;

    out.par_chunks_exact_mut(4).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
        let lin_srgb = convert_color_space(p, src_space, ColorSpace::LinearSrgb);
        let mapped = tonemap_pixel(lin_srgb, tonemap, rolloff);
        dst[0] = (linear_to_srgb_channel(mapped[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[1] = (linear_to_srgb_channel(mapped[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[2] = (linear_to_srgb_channel(mapped[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[3] = 255;
    });

    out
}

/// Exports an already tone-mapped, OETF-encoded 8-bit RGBA display buffer to an 8-bit output format
/// (`Jpeg`, `Heic`, or `Png8`) with Display P3 / sRGB color tags.
pub fn export_rgba8_display(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: ExportFormat,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    export_rgba8_display_with_metadata(path, width, height, rgba8, format, output_space, None)
}

/// Exports an already tone-mapped, OETF-encoded 8-bit RGBA display buffer to an 8-bit output format
/// (`Jpeg`, `Heic`, or `Png8`) with Display P3 / sRGB color tags and optional EXIF/GPS passthrough.
pub fn export_rgba8_display_with_metadata(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: ExportFormat,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::Encode("cannot export an image with zero width or height".into()));
    }
    if rgba8.len() != (width as usize) * (height as usize) * 4 {
        return Err(ImageError::Encode("RGBA8 display buffer length mismatch".into()));
    }

    match format {
        ExportFormat::Jpeg { quality } => {
            encode_rgba8_jpeg(path, width, height, rgba8, quality, output_space, metadata)
        }
        ExportFormat::Heic { quality } => {
            encode_rgba8_heic(path, width, height, rgba8, quality, output_space, metadata)
        }
        ExportFormat::Png8 => {
            let rgb8 = rgba8_to_rgb8(rgba8);
            write_png8_rgb(path, width, height, &rgb8, output_space, metadata)
        }
        ExportFormat::Png16
        | ExportFormat::Tiff16
        | ExportFormat::Tiff32Float
        | ExportFormat::Dng16
        | ExportFormat::DngFloat32 => Err(ImageError::Encode(
            "high-bit-depth and Linear DNG formats must be exported from the full-precision LinearRgbImage".into(),
        )),
    }
}

/// Exports a scene-referred [`LinearRgbImage`] to disk.
pub fn export_image(
    path: &Path,
    image: &LinearRgbImage,
    format: ExportFormat,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    export_image_with_metadata(path, image, format, tonemap, rolloff, output_space, None)
}

/// Exports a scene-referred [`LinearRgbImage`] to disk with optional full EXIF/GPS metadata
/// passthrough. Linear RAW formats (`Dng16`, `DngFloat32`, `Tiff32Float`) bypass display tone
/// mapping and gamma encoding to preserve full unclipped linear headroom.
pub fn export_image_with_metadata(
    path: &Path,
    image: &LinearRgbImage,
    format: ExportFormat,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    if image.width == 0 || image.height == 0 {
        return Err(ImageError::Encode("cannot export an image with zero width or height".into()));
    }

    match format {
        ExportFormat::Png8 => {
            let rgb8 = encode_rgb8_buffer(image, tonemap, rolloff, output_space);
            write_png8_rgb(path, image.width, image.height, &rgb8, output_space, metadata)
        }
        ExportFormat::Png16 => export_png16(path, image, tonemap, rolloff, output_space, metadata),
        ExportFormat::Jpeg { quality } => {
            let rgba8 = encode_rgba8_buffer(image, tonemap, rolloff, output_space);
            encode_rgba8_jpeg(path, image.width, image.height, &rgba8, quality, output_space, metadata)
        }
        ExportFormat::Heic { quality } => {
            let rgba8 = encode_rgba8_buffer(image, tonemap, rolloff, output_space);
            encode_rgba8_heic(path, image.width, image.height, &rgba8, quality, output_space, metadata)
        }
        ExportFormat::Tiff16 => write_tiff_with_exif(path, image, false, tonemap, rolloff, output_space, metadata),
        ExportFormat::Tiff32Float => {
            write_tiff_with_exif(path, image, true, ToneMapCurve::None, 0.0, output_space, metadata)
        }
        ExportFormat::Dng16 => {
            if image.color_space == output_space {
                write_linear_dng(path, image, false, metadata)
            } else {
                let converted = image.to_color_space(output_space);
                write_linear_dng(path, &converted, false, metadata)
            }
        }
        ExportFormat::DngFloat32 => {
            if image.color_space == output_space {
                write_linear_dng(path, image, true, metadata)
            } else {
                let converted = image.to_color_space(output_space);
                write_linear_dng(path, &converted, true, metadata)
            }
        }
    }
}

fn rgba8_to_rgb8(rgba8: &[u8]) -> Vec<u8> {
    let count = rgba8.len() / 4;
    let mut rgb = vec![0u8; count * 3];
    rgb.par_chunks_exact_mut(3).zip(rgba8.par_chunks_exact(4)).for_each(|(dst, src)| {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    });
    rgb
}

fn encode_rgb8_buffer(
    image: &LinearRgbImage,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
) -> Vec<u8> {
    let pixel_count = (image.width as usize) * (image.height as usize);
    let mut buf = vec![0u8; pixel_count * 3];
    let src_space = image.color_space;

    buf.par_chunks_exact_mut(3).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
        let lin = convert_color_space(p, src_space, output_space);
        let mapped = tonemap_pixel(lin, tonemap, rolloff);
        dst[0] = (linear_to_srgb_channel(mapped[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[1] = (linear_to_srgb_channel(mapped[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[2] = (linear_to_srgb_channel(mapped[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    });

    buf
}

fn encode_rgba8_buffer(
    image: &LinearRgbImage,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
) -> Vec<u8> {
    let pixel_count = (image.width as usize) * (image.height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let src_space = image.color_space;

    buf.par_chunks_exact_mut(4).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
        let lin = convert_color_space(p, src_space, output_space);
        let mapped = tonemap_pixel(lin, tonemap, rolloff);
        dst[0] = (linear_to_srgb_channel(mapped[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[1] = (linear_to_srgb_channel(mapped[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[2] = (linear_to_srgb_channel(mapped[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        dst[3] = 255;
    });

    buf
}

fn configure_png_color_space<W: std::io::Write>(encoder: &mut png::Encoder<'_, W>, output_space: ColorSpace) {
    match output_space {
        ColorSpace::LinearSrgb => {
            encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        }
        ColorSpace::LinearDisplayP3 => {
            // Display P3 CIE 1931 xy primaries (D65 white point) + sRGB-compatible gamma chunk.
            encoder.set_source_gamma(png::ScaledFloat::new(1.0 / 2.2));
            encoder.set_source_chromaticities(png::SourceChromaticities::new(
                (0.3127, 0.3290),
                (0.6800, 0.3200),
                (0.2650, 0.6900),
                (0.1500, 0.0600),
            ));
        }
    }
}

fn write_png_exif_chunk<W: std::io::Write>(
    png_writer: &mut png::Writer<W>,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    if let Some(meta) = metadata
        && (meta.preserve_exif || meta.emulated_lens_note.is_some())
    {
        let exif_bytes = build_exif_tiff_bytes(meta);
        png_writer
            .write_chunk(png::chunk::ChunkType(*b"eXIf"), &exif_bytes)
            .map_err(|e| ImageError::Encode(e.to_string()))?;
    }
    Ok(())
}

fn write_png8_rgb(
    path: &Path,
    width: u32,
    height: u32,
    rgb8: &[u8],
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);

    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Balanced);
    encoder.set_filter(png::Filter::Adaptive);
    configure_png_color_space(&mut encoder, output_space);

    let mut png_writer = encoder.write_header().map_err(|e| ImageError::Encode(e.to_string()))?;
    write_png_exif_chunk(&mut png_writer, metadata)?;
    png_writer.write_image_data(rgb8).map_err(|e| ImageError::Encode(e.to_string()))?;
    Ok(())
}

fn export_png16(
    path: &Path,
    image: &LinearRgbImage,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    let pixel_count = (image.width as usize) * (image.height as usize);
    let mut buf = vec![0u8; pixel_count * 6];
    let src_space = image.color_space;

    // PNG 16-bit samples are stored in network byte order (big-endian).
    buf.par_chunks_exact_mut(6).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
        let lin = convert_color_space(p, src_space, output_space);
        let mapped = tonemap_pixel(lin, tonemap, rolloff);
        let r = ((linear_to_srgb_channel(mapped[0]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_be_bytes();
        let g = ((linear_to_srgb_channel(mapped[1]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_be_bytes();
        let b = ((linear_to_srgb_channel(mapped[2]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_be_bytes();
        dst[0..2].copy_from_slice(&r);
        dst[2..4].copy_from_slice(&g);
        dst[4..6].copy_from_slice(&b);
    });

    let file = File::create(path)?;
    let writer = BufWriter::new(file);

    let mut encoder = png::Encoder::new(writer, image.width, image.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.set_compression(png::Compression::Balanced);
    encoder.set_filter(png::Filter::Adaptive);
    configure_png_color_space(&mut encoder, output_space);

    let mut png_writer = encoder.write_header().map_err(|e| ImageError::Encode(e.to_string()))?;
    write_png_exif_chunk(&mut png_writer, metadata)?;
    png_writer.write_image_data(&buf).map_err(|e| ImageError::Encode(e.to_string()))?;
    Ok(())
}

fn encode_rgba8_jpeg(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    quality: u8,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    // Prefer native macOS ImageIO so exact Display P3 / sRGB ICC color profiles AND full EXIF/GPS
    // dictionaries are embedded cleanly!
    #[cfg(target_os = "macos")]
    {
        if encode_rgba8_with_imageio(path, width, height, rgba8, "public.jpeg", quality, output_space, metadata).is_ok()
        {
            return Ok(());
        }
    }

    let rgb8 = rgba8_to_rgb8(rgba8);
    let mut jpeg_buf = Vec::with_capacity((width as usize) * (height as usize));
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_buf, quality.clamp(1, 100));
    encoder.encode(&rgb8, width, height, ExtendedColorType::Rgb8).map_err(|e| ImageError::Encode(e.to_string()))?;

    // Splice APP1 Exif\0\0 segment right after JPEG SOI (0xFF 0xD8) when metadata is supplied.
    let mut file = BufWriter::new(File::create(path)?);
    if let Some(meta) = metadata
        && (meta.preserve_exif || meta.emulated_lens_note.is_some())
        && jpeg_buf.len() >= 2
        && jpeg_buf[0] == 0xFF
        && jpeg_buf[1] == 0xD8
    {
        let exif_tiff = build_exif_tiff_bytes(meta);
        let payload_len = 6 + exif_tiff.len();
        if payload_len + 2 <= usize::from(u16::MAX) {
            let seg_len = (payload_len + 2) as u16;
            file.write_all(&jpeg_buf[..2])?;
            file.write_all(&[0xFF, 0xE1])?;
            file.write_all(&seg_len.to_be_bytes())?;
            file.write_all(b"Exif\0\0")?;
            file.write_all(&exif_tiff)?;
            file.write_all(&jpeg_buf[2..])?;
            file.flush()?;
            return Ok(());
        }
    }
    file.write_all(&jpeg_buf)?;
    file.flush()?;
    Ok(())
}

fn encode_rgba8_heic(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    quality: u8,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    #[cfg(target_os = "macos")]
    {
        encode_rgba8_with_imageio(path, width, height, rgba8, "public.heic", quality, output_space, metadata)
    }
    #[cfg(not(target_os = "macos"))]
    {
        encode_rgba8_jpeg(path, width, height, rgba8, quality, output_space, metadata)
    }
}

/// Native macOS `ImageIO` encoder supporting hardware-accelerated HEIC (`public.heic`) and JPEG
/// (`public.jpeg`) with exact embedded Display P3 / sRGB ICC profiles and full EXIF/GPS metadata.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn encode_rgba8_with_imageio(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    uti: &str,
    quality: u8,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::os::unix::ffi::OsStrExt;

    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_core_foundation::{CFDictionary, CFIndex, CFRetained, CFString, CFURL};
    use objc2_core_graphics::{
        CGBitmapContextCreate, CGBitmapContextCreateImage, CGColorSpace, CGImage, CGImageAlphaInfo,
        CGImageByteOrderInfo, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSMutableDictionary, NSNumber, NSString};

    #[repr(C)]
    struct CGImageSource {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct CGImageDestination {
        _opaque: [u8; 0],
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        fn CGImageSourceCreateWithURL(url: &CFURL, options: Option<&CFDictionary>) -> *mut CGImageSource;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: &CGImageSource,
            index: usize,
            options: Option<&CFDictionary>,
        ) -> *mut CFDictionary;
        fn CGImageDestinationCreateWithURL(
            url: &CFURL,
            uti: &CFString,
            count: usize,
            options: Option<&CFDictionary>,
        ) -> *mut CGImageDestination;
        fn CGImageDestinationAddImage(idst: &CGImageDestination, image: &CGImage, properties: Option<&CFDictionary>);
        fn CGImageDestinationFinalize(idst: &CGImageDestination) -> bool;
        static kCGImageDestinationLossyCompressionQuality: &'static CFString;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    struct OwnedCf(NonNull<c_void>);
    impl Drop for OwnedCf {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0.as_ptr()) };
        }
    }

    fn set_dict_obj(dict: &NSMutableDictionary<NSString, AnyObject>, key: &str, obj: &AnyObject) {
        let k = NSString::from_str(key);
        let _: () = unsafe { objc2::msg_send![dict, setObject: obj, forKey: &*k] };
    }

    fn set_dict_str(dict: &NSMutableDictionary<NSString, AnyObject>, key: &str, val: &str) {
        let s = NSString::from_str(val);
        set_dict_obj(dict, key, &s);
    }

    fn set_dict_f64(dict: &NSMutableDictionary<NSString, AnyObject>, key: &str, val: f64) {
        let n = NSNumber::new_f64(val);
        set_dict_obj(dict, key, &n);
    }

    fn set_dict_i64(dict: &NSMutableDictionary<NSString, AnyObject>, key: &str, val: i64) {
        let n = NSNumber::new_i64(val);
        set_dict_obj(dict, key, &n);
    }

    fn dict_has_key(dict: &NSMutableDictionary<NSString, AnyObject>, key: &str) -> bool {
        let k = NSString::from_str(key);
        dict.objectForKey(&k).is_some()
    }

    fn extract_mutable_subdict(
        src: &NSDictionary<NSString, AnyObject>,
        key: &str,
    ) -> Option<Retained<NSMutableDictionary<NSString, AnyObject>>> {
        let k = NSString::from_str(key);
        let obj = src.objectForKey(&k)?;
        let is_dict: bool = unsafe { objc2::msg_send![&*obj, isKindOfClass: objc2::class!(NSDictionary)] };
        if !is_dict {
            return None;
        }
        let sub: Retained<NSDictionary<NSString, AnyObject>> = unsafe { Retained::cast_unchecked(obj) };
        let mutable: Retained<NSMutableDictionary<NSString, AnyObject>> =
            unsafe { objc2::msg_send![objc2::class!(NSMutableDictionary), dictionaryWithDictionary: &*sub] };
        Some(mutable)
    }

    let cs_name = match output_space {
        ColorSpace::LinearSrgb => unsafe { kCGColorSpaceSRGB },
        ColorSpace::LinearDisplayP3 => unsafe { kCGColorSpaceDisplayP3 },
    };
    let color_space = CGColorSpace::with_name(Some(cs_name))
        .ok_or_else(|| ImageError::Encode("failed to create output CGColorSpace".into()))?;

    // Copy pixels into an owned mutable buffer for CGBitmapContext -> CGImage snapshot.
    let mut pixel_buf = rgba8.to_vec();
    let bytes_per_row = (width as usize) * 4;
    let bitmap_info = CGImageAlphaInfo::NoneSkipLast.0 | CGImageByteOrderInfo::OrderDefault.0;

    let ctx = unsafe {
        CGBitmapContextCreate(
            pixel_buf.as_mut_ptr().cast::<c_void>(),
            width as usize,
            height as usize,
            8,
            bytes_per_row,
            Some(&color_space),
            bitmap_info,
        )
    }
    .ok_or_else(|| ImageError::Encode("failed to create 8-bit export CGBitmapContext".into()))?;

    let cg_image: CFRetained<CGImage> = CGBitmapContextCreateImage(Some(&ctx))
        .ok_or_else(|| ImageError::Encode("failed to create CGImage from export context".into()))?;
    drop(ctx);

    let abs_path = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
    let path_bytes = abs_path.as_os_str().as_bytes();
    let cf_url = unsafe {
        CFURL::from_file_system_representation(None, path_bytes.as_ptr(), path_bytes.len() as CFIndex, false)
    }
    .ok_or_else(|| ImageError::Encode(format!("failed to create export CFURL for {}", path.display())))?;

    let uti_ns = NSString::from_str(uti);
    let uti_cf: &CFString = unsafe { &*(&*uti_ns as *const NSString as *const CFString) };

    let dst_ptr = unsafe { CGImageDestinationCreateWithURL(&cf_url, uti_cf, 1, None) };
    let dst_nn = NonNull::new(dst_ptr)
        .ok_or_else(|| ImageError::Encode(format!("ImageIO could not create {uti} destination")))?;
    let _dst_guard = OwnedCf(dst_nn.cast());

    let props: Retained<NSMutableDictionary<NSString, AnyObject>> =
        unsafe { objc2::msg_send![objc2::class!(NSMutableDictionary), dictionary] };
    let q = (f64::from(quality.clamp(1, 100)) / 100.0).clamp(0.05, 1.0);
    let key_q: &NSString =
        unsafe { &*(kCGImageDestinationLossyCompressionQuality as *const CFString as *const NSString) };
    let val_q = NSNumber::new_f64(q);
    let _: () = unsafe { objc2::msg_send![&*props, setObject: &*val_q, forKey: key_q] };
    set_dict_i64(&props, "Orientation", 1);

    if let Some(meta) = metadata {
        let mut tiff_dict: Option<Retained<NSMutableDictionary<NSString, AnyObject>>> = None;
        let mut exif_dict: Option<Retained<NSMutableDictionary<NSString, AnyObject>>> = None;
        let mut gps_dict: Option<Retained<NSMutableDictionary<NSString, AnyObject>>> = None;

        // First copy original EXIF/TIFF/GPS/IPTC dictionaries from the source file if available.
        if meta.preserve_exif
            && let Some(src_path) = meta.source_path.as_deref()
            && src_path.exists()
        {
            let src_abs =
                if src_path.is_absolute() { src_path.to_path_buf() } else { std::env::current_dir()?.join(src_path) };
            let src_bytes = src_abs.as_os_str().as_bytes();
            if let Some(src_url) = unsafe {
                CFURL::from_file_system_representation(None, src_bytes.as_ptr(), src_bytes.len() as CFIndex, false)
            } {
                let src_ptr = unsafe { CGImageSourceCreateWithURL(&src_url, None) };
                if let Some(src_nn) = NonNull::new(src_ptr) {
                    let _src_guard = OwnedCf(src_nn.cast());
                    let src_props_ptr = unsafe { CGImageSourceCopyPropertiesAtIndex(src_nn.as_ref(), 0, None) };
                    if let Some(sp_nn) = NonNull::new(src_props_ptr) {
                        let _sp_guard = OwnedCf(sp_nn.cast());
                        let src_ns: &NSDictionary<NSString, AnyObject> =
                            unsafe { &*(sp_nn.as_ptr() as *const NSDictionary<NSString, AnyObject>) };
                        tiff_dict = extract_mutable_subdict(src_ns, "{TIFF}");
                        exif_dict = extract_mutable_subdict(src_ns, "{Exif}");
                        gps_dict = extract_mutable_subdict(src_ns, "{GPS}");
                        if let Some(iptc) = extract_mutable_subdict(src_ns, "{IPTC}") {
                            set_dict_obj(&props, "{IPTC}", &iptc);
                        }
                    }
                }
            }
        }

        let tiff =
            tiff_dict.unwrap_or_else(|| unsafe { objc2::msg_send![objc2::class!(NSMutableDictionary), dictionary] });
        set_dict_i64(&tiff, "Orientation", 1);
        let software = if meta.software.trim().is_empty() { "ErisCamera" } else { meta.software.trim() };
        set_dict_str(&tiff, "Software", software);
        if let Some(desc) = meta.emulated_lens_note.as_deref().filter(|s| !s.trim().is_empty()) {
            set_dict_str(&tiff, "ImageDescription", desc);
        }

        if meta.preserve_exif {
            let s = &meta.source;
            if let Some(make) = s.camera_make.as_deref()
                && !dict_has_key(&tiff, "Make")
            {
                set_dict_str(&tiff, "Make", make);
            }
            if let Some(model) = s.camera_model.as_deref()
                && !dict_has_key(&tiff, "Model")
            {
                set_dict_str(&tiff, "Model", model);
            }
            if let Some(artist) = s.artist.as_deref()
                && !dict_has_key(&tiff, "Artist")
            {
                set_dict_str(&tiff, "Artist", artist);
            }
            if let Some(copy) = s.copyright.as_deref()
                && !dict_has_key(&tiff, "Copyright")
            {
                set_dict_str(&tiff, "Copyright", copy);
            }
            if let Some(dt) = s.date_time_original.as_deref()
                && !dict_has_key(&tiff, "DateTime")
            {
                set_dict_str(&tiff, "DateTime", dt);
            }

            let exif = exif_dict
                .unwrap_or_else(|| unsafe { objc2::msg_send![objc2::class!(NSMutableDictionary), dictionary] });
            if let Some(fl) = s.focal_length_mm.filter(|v| v.is_finite() && *v > 0.0)
                && !dict_has_key(&exif, "FocalLength")
            {
                set_dict_f64(&exif, "FocalLength", f64::from(fl));
            }
            if let Some(fl35) = s.effective_35mm_focal().filter(|v| v.is_finite() && *v > 0.0)
                && !dict_has_key(&exif, "FocalLenIn35mmFilm")
            {
                set_dict_i64(&exif, "FocalLenIn35mmFilm", fl35.round() as i64);
            }
            if let Some(n) = s.f_number.filter(|v| v.is_finite() && *v > 0.0)
                && !dict_has_key(&exif, "FNumber")
            {
                set_dict_f64(&exif, "FNumber", f64::from(n));
            }
            if let Some(t) = s.exposure_time_s.filter(|v| v.is_finite() && *v > 0.0)
                && !dict_has_key(&exif, "ExposureTime")
            {
                set_dict_f64(&exif, "ExposureTime", f64::from(t));
            }
            if let Some(iso) = s.iso.filter(|&v| v > 0)
                && !dict_has_key(&exif, "ISOSpeedRatings")
            {
                let iso_num = NSNumber::new_u32(iso);
                let iso_arr = NSArray::from_slice(&[&*iso_num]);
                set_dict_obj(&exif, "ISOSpeedRatings", &iso_arr);
            }
            if let Some(lm) = s.lens_make.as_deref()
                && !dict_has_key(&exif, "LensMake")
            {
                set_dict_str(&exif, "LensMake", lm);
            }
            if let Some(lm) = s.lens_model.as_deref()
                && !dict_has_key(&exif, "LensModel")
            {
                set_dict_str(&exif, "LensModel", lm);
            }
            if let Some(dist) = s.subject_distance_m.filter(|v| v.is_finite() && *v > 0.0)
                && !dict_has_key(&exif, "SubjectDistance")
            {
                set_dict_f64(&exif, "SubjectDistance", f64::from(dist));
            }
            if let Some(dt) = s.date_time_original.as_deref()
                && !dict_has_key(&exif, "DateTimeOriginal")
            {
                set_dict_str(&exif, "DateTimeOriginal", dt);
            }
            if let Some(dt) = s.date_time_digitized.as_deref()
                && !dict_has_key(&exif, "DateTimeDigitized")
            {
                set_dict_str(&exif, "DateTimeDigitized", dt);
            }
            // Keep pixel dimensions in sync with exported buffer.
            set_dict_i64(&exif, "PixelXDimension", i64::from(width));
            set_dict_i64(&exif, "PixelYDimension", i64::from(height));
            set_dict_obj(&props, "{Exif}", &exif);

            if let Some(gps_meta) = s.gps.as_ref() {
                let gps = gps_dict
                    .unwrap_or_else(|| unsafe { objc2::msg_send![objc2::class!(NSMutableDictionary), dictionary] });
                if !dict_has_key(&gps, "Latitude") {
                    set_dict_f64(&gps, "Latitude", gps_meta.latitude_deg.abs());
                    set_dict_str(&gps, "LatitudeRef", if gps_meta.latitude_deg >= 0.0 { "N" } else { "S" });
                }
                if !dict_has_key(&gps, "Longitude") {
                    set_dict_f64(&gps, "Longitude", gps_meta.longitude_deg.abs());
                    set_dict_str(&gps, "LongitudeRef", if gps_meta.longitude_deg >= 0.0 { "E" } else { "W" });
                }
                if let Some(alt) = gps_meta.altitude_m.filter(|v| v.is_finite())
                    && !dict_has_key(&gps, "Altitude")
                {
                    set_dict_f64(&gps, "Altitude", alt.abs());
                    set_dict_i64(&gps, "AltitudeRef", i64::from(alt < 0.0));
                }
                set_dict_obj(&props, "{GPS}", &gps);
            } else if let Some(gps) = gps_dict {
                set_dict_obj(&props, "{GPS}", &gps);
            }
        }
        set_dict_obj(&props, "{TIFF}", &tiff);
    }

    let props_cf: &CFDictionary = unsafe { &*(&*props as *const NSMutableDictionary<_, _> as *const CFDictionary) };

    unsafe {
        CGImageDestinationAddImage(dst_nn.as_ref(), &cg_image, Some(props_cf));
        if !CGImageDestinationFinalize(dst_nn.as_ref()) {
            return Err(ImageError::Encode(format!("ImageIO failed to finalize {uti} export")));
        }
    }
    Ok(())
}
