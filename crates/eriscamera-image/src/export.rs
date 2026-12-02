//! Display-referred image export (JPEG, HEIC on macOS, PNG8, PNG16, TIFF16) with proper ICC
//! Display P3 / sRGB color profile embedding and fast RGBA8 preview conversion.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::tiff::TiffEncoder;
use image::{ExtendedColorType, ImageEncoder};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::{ToneMapCurve, tonemap_pixel};
use crate::error::ImageError;
use crate::linear::{
    ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_srgb_to_linear_p3, linear_to_srgb_channel,
};

/// Supported output file formats for final rendered images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportFormat {
    /// 8-bit per channel JPEG with quality in `1..=100` (compact, ICC-tagged on macOS).
    Jpeg { quality: u8 },
    /// Apple HEIC/HEIF with quality in `1..=100` (uses native macOS ImageIO with Display P3 ICC;
    /// falls back to JPEG on non-macOS platforms).
    Heic { quality: u8 },
    /// 8-bit per channel sRGB/P3 PNG (lossless, balanced adaptive compression).
    Png8,
    /// 16-bit per channel sRGB/P3 PNG (archival lossless precision).
    Png16,
    /// 16-bit per channel RGB TIFF (archival precision).
    Tiff16,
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
            Self::Tiff16 => "tiff",
        }
    }
}

/// Chooses a compact, size-appropriate default export format matching the source photograph so
/// exports never balloon 30–100× larger than the input photo unless archival 16-bit is requested.
pub fn smart_export_format(source_path: Option<&Path>, _is_raw: bool) -> ExportFormat {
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

/// Exports an already tone-mapped, OETF-encoded 8-bit RGBA display buffer (e.g. directly from
/// `RenderedOutput::srgb_rgba8`, preserving exact viewport color, grain, and split-compare)
/// to an 8-bit output format (`Jpeg`, `Heic`, or `Png8`) with proper Display P3 / sRGB color tags.
pub fn export_rgba8_display(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: ExportFormat,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::Encode("cannot export an image with zero width or height".into()));
    }
    if rgba8.len() != (width as usize) * (height as usize) * 4 {
        return Err(ImageError::Encode("RGBA8 display buffer length mismatch".into()));
    }

    match format {
        ExportFormat::Jpeg { quality } => encode_rgba8_jpeg(path, width, height, rgba8, quality, output_space),
        ExportFormat::Heic { quality } => encode_rgba8_heic(path, width, height, rgba8, quality, output_space),
        ExportFormat::Png8 => {
            let rgb8 = rgba8_to_rgb8(rgba8);
            write_png8_rgb(path, width, height, &rgb8, output_space)
        }
        ExportFormat::Png16 | ExportFormat::Tiff16 => Err(ImageError::Encode(
            "16-bit formats must be exported from the full-precision LinearRgbImage via export_image".into(),
        )),
    }
}

/// Exports a scene-referred [`LinearRgbImage`] to disk after color-space conversion, highlight
/// roll-off tone mapping, and sRGB/Display P3 transfer encoding.
pub fn export_image(
    path: &Path,
    image: &LinearRgbImage,
    format: ExportFormat,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    if image.width == 0 || image.height == 0 {
        return Err(ImageError::Encode("cannot export an image with zero width or height".into()));
    }

    match format {
        ExportFormat::Png8 => {
            let rgb8 = encode_rgb8_buffer(image, tonemap, rolloff, output_space);
            write_png8_rgb(path, image.width, image.height, &rgb8, output_space)
        }
        ExportFormat::Png16 => export_png16(path, image, tonemap, rolloff, output_space),
        ExportFormat::Jpeg { quality } => {
            let rgba8 = encode_rgba8_buffer(image, tonemap, rolloff, output_space);
            encode_rgba8_jpeg(path, image.width, image.height, &rgba8, quality, output_space)
        }
        ExportFormat::Heic { quality } => {
            let rgba8 = encode_rgba8_buffer(image, tonemap, rolloff, output_space);
            encode_rgba8_heic(path, image.width, image.height, &rgba8, quality, output_space)
        }
        ExportFormat::Tiff16 => export_tiff16(path, image, tonemap, rolloff, output_space),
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

fn write_png8_rgb(
    path: &Path,
    width: u32,
    height: u32,
    rgb8: &[u8],
    output_space: ColorSpace,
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
    png_writer.write_image_data(rgb8).map_err(|e| ImageError::Encode(e.to_string()))?;
    Ok(())
}

fn export_png16(
    path: &Path,
    image: &LinearRgbImage,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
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
) -> Result<(), ImageError> {
    // Prefer native macOS ImageIO so exact Display P3 / sRGB ICC color profiles are embedded!
    #[cfg(target_os = "macos")]
    {
        if encode_rgba8_with_imageio(path, width, height, rgba8, "public.jpeg", quality, output_space).is_ok() {
            return Ok(());
        }
    }

    let rgb8 = rgba8_to_rgb8(rgba8);
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = JpegEncoder::new_with_quality(writer, quality.clamp(1, 100));
    encoder.encode(&rgb8, width, height, ExtendedColorType::Rgb8).map_err(|e| ImageError::Encode(e.to_string()))?;
    Ok(())
}

fn encode_rgba8_heic(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    quality: u8,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    #[cfg(target_os = "macos")]
    {
        encode_rgba8_with_imageio(path, width, height, rgba8, "public.heic", quality, output_space)
    }
    #[cfg(not(target_os = "macos"))]
    {
        encode_rgba8_jpeg(path, width, height, rgba8, quality, output_space)
    }
}

/// Native macOS `ImageIO` encoder supporting hardware-accelerated HEIC (`public.heic`) and JPEG
/// (`public.jpeg`) with exact embedded Display P3 or sRGB ICC profiles.
#[cfg(target_os = "macos")]
fn encode_rgba8_with_imageio(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    uti: &str,
    quality: u8,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::os::unix::ffi::OsStrExt;

    use objc2::runtime::AnyObject;
    use objc2_core_foundation::{CFDictionary, CFIndex, CFRetained, CFString, CFURL};
    use objc2_core_graphics::{
        CGBitmapContextCreate, CGBitmapContextCreateImage, CGColorSpace, CGImage, CGImageAlphaInfo,
        CGImageByteOrderInfo, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB,
    };
    use objc2_foundation::{NSDictionary, NSNumber, NSString};

    #[repr(C)]
    struct CGImageDestination {
        _opaque: [u8; 0],
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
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

    struct OwnedImageDestination(NonNull<CGImageDestination>);
    impl Drop for OwnedImageDestination {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0.as_ptr().cast()) };
        }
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
    let dest = NonNull::new(dst_ptr)
        .map(OwnedImageDestination)
        .ok_or_else(|| ImageError::Encode(format!("ImageIO could not create {uti} destination")))?;

    let q = (f64::from(quality.clamp(1, 100)) / 100.0).clamp(0.05, 1.0);
    let key_q: &NSString =
        unsafe { &*(kCGImageDestinationLossyCompressionQuality as *const CFString as *const NSString) };
    let val_q = NSNumber::new_f64(q);
    let keys = [key_q];
    let vals: [&AnyObject; 1] = [&val_q];
    let props_ns = NSDictionary::from_slices(&keys, &vals);
    let props_cf: &CFDictionary = unsafe { &*(&*props_ns as *const NSDictionary<_, _> as *const CFDictionary) };

    unsafe {
        CGImageDestinationAddImage(dest.0.as_ref(), &cg_image, Some(props_cf));
        if !CGImageDestinationFinalize(dest.0.as_ref()) {
            return Err(ImageError::Encode(format!("ImageIO failed to finalize {uti} export")));
        }
    }
    Ok(())
}

fn export_tiff16(
    path: &Path,
    image: &LinearRgbImage,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
) -> Result<(), ImageError> {
    let pixel_count = (image.width as usize) * (image.height as usize);
    let mut buf = vec![0u8; pixel_count * 6];
    let src_space = image.color_space;

    // `image::codecs::tiff::TiffEncoder::write_image` expects native-endian 16-bit samples.
    buf.par_chunks_exact_mut(6).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
        let lin = convert_color_space(p, src_space, output_space);
        let mapped = tonemap_pixel(lin, tonemap, rolloff);
        let r = ((linear_to_srgb_channel(mapped[0]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_ne_bytes();
        let g = ((linear_to_srgb_channel(mapped[1]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_ne_bytes();
        let b = ((linear_to_srgb_channel(mapped[2]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16).to_ne_bytes();
        dst[0..2].copy_from_slice(&r);
        dst[2..4].copy_from_slice(&g);
        dst[4..6].copy_from_slice(&b);
    });

    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let encoder = TiffEncoder::new(writer);
    encoder
        .write_image(&buf, image.width, image.height, ExtendedColorType::Rgb16)
        .map_err(|e| ImageError::Encode(e.to_string()))?;
    Ok(())
}
