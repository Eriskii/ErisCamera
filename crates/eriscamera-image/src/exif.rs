//! EXIF metadata extraction, orientation normalization, and focal-length telemetry helpers.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use exif::{In, Reader, Tag, Value};
use serde::{Deserialize, Serialize};

use crate::linear::LinearRgbImage;

/// EXIF Orientation tag values (1 through 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Orientation {
    /// EXIF 1: Normal (0° rotation, unflipped).
    #[default]
    Normal,
    /// EXIF 2: Flipped horizontally.
    FlipH,
    /// EXIF 3: Rotated 180°.
    Rotate180,
    /// EXIF 4: Flipped vertically.
    FlipV,
    /// EXIF 5: Transposed across the main diagonal.
    Transpose,
    /// EXIF 6: Rotated 90° clockwise to bring upright.
    Rotate90Cw,
    /// EXIF 7: Transposed across the anti-diagonal.
    Transverse,
    /// EXIF 8: Rotated 90° counter-clockwise to bring upright.
    Rotate90Ccw,
}

impl Orientation {
    /// Converts a raw EXIF Orientation tag value (`1..=8`) into an [`Orientation`].
    /// Unknown values default to [`Orientation::Normal`].
    pub fn from_exif_u16(val: u16) -> Self {
        match val {
            1 => Self::Normal,
            2 => Self::FlipH,
            3 => Self::Rotate180,
            4 => Self::FlipV,
            5 => Self::Transpose,
            6 => Self::Rotate90Cw,
            7 => Self::Transverse,
            8 => Self::Rotate90Ccw,
            _ => Self::Normal,
        }
    }

    /// Returns the numeric EXIF Orientation value (`1..=8`).
    pub fn to_exif_u16(self) -> u16 {
        match self {
            Self::Normal => 1,
            Self::FlipH => 2,
            Self::Rotate180 => 3,
            Self::FlipV => 4,
            Self::Transpose => 5,
            Self::Rotate90Cw => 6,
            Self::Transverse => 7,
            Self::Rotate90Ccw => 8,
        }
    }

    /// Returns `true` if applying this orientation swaps image width and height.
    pub fn swaps_dimensions(self) -> bool {
        matches!(self, Self::Transpose | Self::Rotate90Cw | Self::Transverse | Self::Rotate90Ccw)
    }

    /// Applies the orientation transform so the returned image is upright.
    pub fn apply(&self, img: LinearRgbImage) -> LinearRgbImage {
        match self {
            Self::Normal => img,
            Self::FlipH => img.flip_horizontal(),
            Self::Rotate180 => img.rotate_180(),
            Self::FlipV => img.flip_vertical(),
            Self::Transpose => img.transpose(),
            Self::Rotate90Cw => img.rotate_90_cw(),
            Self::Transverse => img.transverse(),
            Self::Rotate90Ccw => img.rotate_90_ccw(),
        }
    }
}

/// Extracted photographic & camera telemetry metadata for a decoded image.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PhotoMetadata {
    /// Final upright pixel width.
    pub width: u32,
    /// Final upright pixel height.
    pub height: u32,
    /// Actual physical lens focal length in millimeters.
    pub focal_length_mm: Option<f32>,
    /// 35mm full-frame equivalent focal length in millimeters (crucial for Equiv. Mag mapping).
    pub focal_length_35mm_equiv: Option<f32>,
    /// Native capture lens aperture f-number (e.g. `1.8` on an iPhone main camera).
    pub f_number: Option<f32>,
    /// Shutter exposure duration in seconds.
    pub exposure_time_s: Option<f32>,
    /// Photographic ISO sensitivity.
    pub iso: Option<u32>,
    /// Camera manufacturer string (e.g. `"Apple"`, `"SONY"`).
    pub camera_make: Option<String>,
    /// Camera body model string (e.g. `"iPhone 16 Pro"`, `"ILCE-7RM5"`).
    pub camera_model: Option<String>,
    /// Lens model description string.
    pub lens_model: Option<String>,
    /// EXIF orientation detected in the file.
    pub orientation: Orientation,
    /// Whether the source was a linear RAW/DNG/HDR capture.
    pub is_raw: bool,
    /// Short human-readable format label (e.g. `"DNG"`, `"ARW"`, `"HEIC"`, `"JPEG"`, `"PNG"`).
    pub format_label: String,
}

impl PhotoMetadata {
    /// Returns the effective 35mm-equivalent focal length in millimeters.
    ///
    /// Uses `focal_length_35mm_equiv` when present and positive. When absent, falls back to
    /// `focal_length_mm` only if the camera body is a known 35mm full-frame sensor; otherwise
    /// returns `None` so Depth Pro's FOV estimator can infer the focal length directly.
    pub fn effective_35mm_focal(&self) -> Option<f32> {
        if let Some(f35) = self.focal_length_35mm_equiv
            && f35.is_finite()
            && f35 > 0.0
        {
            return Some(f35);
        }
        if let Some(f_phys) = self.focal_length_mm
            && f_phys.is_finite()
            && f_phys > 0.0
            && is_known_full_frame_camera(self.camera_make.as_deref(), self.camera_model.as_deref())
        {
            return Some(f_phys);
        }
        None
    }

    /// Derives the pinhole pixel focal length `f_px` for an image of `(width, height)` pixels
    /// using the standard 35mm full-frame 36mm long-edge sensor convention:
    /// `f_px = f_35mm * max(width, height) / 36.0`.
    pub fn focal_length_px(&self, width: u32, height: u32) -> Option<f32> {
        if width == 0 || height == 0 {
            return None;
        }
        self.effective_35mm_focal().map(|f35| f35 * (width.max(height) as f32) / 36.0)
    }

    /// Returns a concise telemetry badge string such as `"48mm · f/1.80"`.
    pub fn summary_badge(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(2);

        if let Some(f) = self.effective_35mm_focal().or(self.focal_length_mm)
            && f.is_finite()
            && f > 0.0
        {
            if (f - f.round()).abs() < 0.05 {
                parts.push(format!("{:.0}mm", f.round()));
            } else {
                parts.push(format!("{f:.1}mm"));
            }
        }

        if let Some(n) = self.f_number
            && n.is_finite()
            && n > 0.0
        {
            parts.push(format!("f/{n:.2}"));
        }

        if !parts.is_empty() {
            parts.join(" · ")
        } else if !self.format_label.is_empty() {
            self.format_label.clone()
        } else if self.width > 0 && self.height > 0 {
            format!("{}×{}", self.width, self.height)
        } else {
            String::new()
        }
    }
}

/// Reads EXIF metadata cleanly from an image file using `kamadak-exif`.
///
/// Never fails if a file lacks EXIF metadata; returns a populated [`PhotoMetadata`] with whatever
/// fields and format label could be extracted.
pub fn read_exif_metadata(path: &Path) -> PhotoMetadata {
    let (format_label, is_raw) = infer_format_label_and_raw(path);
    let mut meta = PhotoMetadata { is_raw, format_label, ..PhotoMetadata::default() };

    let Ok(file) = File::open(path) else {
        return meta;
    };
    let mut bufreader = BufReader::new(file);

    let exif_data = match Reader::new().continue_on_error(true).read_from_container(&mut bufreader) {
        Ok(exif) => exif,
        Err(err) => match err.distill_partial_result(|_| {}) {
            Ok(partial) => partial,
            Err(_) => return meta,
        },
    };

    meta.focal_length_mm = extract_positive_f32(&exif_data, Tag::FocalLength);
    meta.focal_length_35mm_equiv = extract_positive_f32(&exif_data, Tag::FocalLengthIn35mmFilm);

    meta.f_number = extract_positive_f32(&exif_data, Tag::FNumber).or_else(|| {
        // Fallback: APEX ApertureValue (Av -> N = 2^(Av / 2))
        extract_f32(&exif_data, Tag::ApertureValue).and_then(|av| {
            let n = 2.0_f32.powf(av * 0.5);
            (n.is_finite() && n > 0.0).then_some(n)
        })
    });

    meta.exposure_time_s = extract_positive_f32(&exif_data, Tag::ExposureTime).or_else(|| {
        // Fallback: APEX ShutterSpeedValue (Tv -> t = 2^(-Tv))
        extract_f32(&exif_data, Tag::ShutterSpeedValue).and_then(|tv| {
            let t = 2.0_f32.powf(-tv);
            (t.is_finite() && t > 0.0).then_some(t)
        })
    });

    meta.iso = extract_positive_u32(&exif_data, Tag::PhotographicSensitivity)
        .or_else(|| extract_positive_u32(&exif_data, Tag::RecommendedExposureIndex))
        .or_else(|| extract_positive_u32(&exif_data, Tag::StandardOutputSensitivity))
        .or_else(|| extract_positive_u32(&exif_data, Tag::ISOSpeed));

    meta.camera_make = extract_string(&exif_data, Tag::Make);
    meta.camera_model = extract_string(&exif_data, Tag::Model);
    meta.lens_model = extract_string(&exif_data, Tag::LensModel);

    if let Some(orient) = extract_u32(&exif_data, Tag::Orientation) {
        meta.orientation = Orientation::from_exif_u16(orient as u16);
    }

    if let Some(w) = extract_positive_u32(&exif_data, Tag::PixelXDimension)
        .or_else(|| extract_positive_u32(&exif_data, Tag::ImageWidth))
    {
        meta.width = w;
    }
    if let Some(h) = extract_positive_u32(&exif_data, Tag::PixelYDimension)
        .or_else(|| extract_positive_u32(&exif_data, Tag::ImageLength))
    {
        meta.height = h;
    }

    meta
}

fn find_field(exif_data: &exif::Exif, tag: Tag) -> Option<&exif::Field> {
    exif_data
        .get_field(tag, In::PRIMARY)
        .or_else(|| exif_data.fields().find(|f| f.tag == tag && f.ifd_num != In::THUMBNAIL))
}

fn extract_f32(exif_data: &exif::Exif, tag: Tag) -> Option<f32> {
    let field = find_field(exif_data, tag)?;
    match &field.value {
        Value::Rational(vals) => vals.first().and_then(|r| (r.denom != 0).then(|| r.to_f64() as f32)),
        Value::SRational(vals) => vals.first().and_then(|r| (r.denom != 0).then(|| r.to_f64() as f32)),
        Value::Float(vals) => vals.first().copied(),
        Value::Double(vals) => vals.first().map(|&v| v as f32),
        Value::Short(vals) => vals.first().map(|&v| f32::from(v)),
        Value::Long(vals) => vals.first().map(|&v| v as f32),
        Value::Byte(vals) => vals.first().map(|&v| f32::from(v)),
        _ => None,
    }
    .filter(|v| v.is_finite())
}

fn extract_positive_f32(exif_data: &exif::Exif, tag: Tag) -> Option<f32> {
    extract_f32(exif_data, tag).filter(|&v| v > 0.0)
}

fn extract_u32(exif_data: &exif::Exif, tag: Tag) -> Option<u32> {
    let field = find_field(exif_data, tag)?;
    field.value.get_uint(0)
}

fn extract_positive_u32(exif_data: &exif::Exif, tag: Tag) -> Option<u32> {
    extract_u32(exif_data, tag).filter(|&v| v > 0)
}

fn extract_string(exif_data: &exif::Exif, tag: Tag) -> Option<String> {
    let field = find_field(exif_data, tag)?;
    match &field.value {
        Value::Ascii(chunks) => {
            let joined = chunks
                .iter()
                .filter_map(|bytes| {
                    let trimmed = bytes.split(|&b| b == 0).next().unwrap_or(bytes);
                    std::str::from_utf8(trimmed).ok().map(str::trim)
                })
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            (!joined.is_empty()).then_some(joined)
        }
        _ => {
            let s = field.display_value().to_string();
            let s = s.trim().trim_matches('"').trim();
            (!s.is_empty()).then(|| s.to_string())
        }
    }
}

pub(crate) fn infer_format_label_and_raw(path: &Path) -> (String, bool) {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "dng" => ("DNG".to_string(), true),
        "arw" => ("ARW".to_string(), true),
        "cr2" => ("CR2".to_string(), true),
        "cr3" => ("CR3".to_string(), true),
        "nef" => ("NEF".to_string(), true),
        "nrw" => ("NRW".to_string(), true),
        "raf" => ("RAF".to_string(), true),
        "orf" => ("ORF".to_string(), true),
        "rw2" => ("RW2".to_string(), true),
        "pef" => ("PEF".to_string(), true),
        "srw" => ("SRW".to_string(), true),
        "erf" => ("ERF".to_string(), true),
        "kdc" => ("KDC".to_string(), true),
        "dcr" => ("DCR".to_string(), true),
        "dcs" => ("DCS".to_string(), true),
        "iiq" => ("IIQ".to_string(), true),
        "mef" => ("MEF".to_string(), true),
        "mos" => ("MOS".to_string(), true),
        "mrw" => ("MRW".to_string(), true),
        "3fr" => ("3FR".to_string(), true),
        "fff" => ("FFF".to_string(), true),
        "x3f" => ("X3F".to_string(), true),
        "raw" => ("RAW".to_string(), true),
        "rwl" => ("RWL".to_string(), true),
        "heic" | "hif" => ("HEIC".to_string(), false),
        "heif" => ("HEIF".to_string(), false),
        "avif" => ("AVIF".to_string(), false),
        "jpg" | "jpeg" => ("JPEG".to_string(), false),
        "png" => ("PNG".to_string(), false),
        "tif" | "tiff" => ("TIFF".to_string(), false),
        "webp" => ("WEBP".to_string(), false),
        "" => (String::new(), false),
        other => (other.to_ascii_uppercase(), false),
    }
}

/// Matches `token` inside `haystack` with word boundaries so e.g. `"D5"` does not match `"D50"`
/// or `"D500"`, and `"EOS R5"` does not match `"EOS R50"`.
fn contains_model_token(haystack: &str, token: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(token) {
        let abs_start = start + pos;
        let abs_end = abs_start + token.len();
        let left_ok = abs_start == 0 || !bytes[abs_start - 1].is_ascii_alphanumeric();
        let right_ok = abs_end == bytes.len() || !bytes[abs_end].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
        start = abs_start + 1;
    }
    false
}

/// Strict token match where neither adjacent character may be alphanumeric (e.g. `"ZF"` vs `"ZFC"`).
fn contains_exact_word(haystack: &str, token: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(token) {
        let abs_start = start + pos;
        let abs_end = abs_start + token.len();
        let left_ok = abs_start == 0 || !bytes[abs_start - 1].is_ascii_alphanumeric();
        let right_ok = abs_end == bytes.len() || !bytes[abs_end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs_start + 1;
    }
    false
}

/// Identifies common 35mm full-frame digital camera bodies so `effective_35mm_focal()` can use
/// `focal_length_mm` when the camera omits `FocalLengthIn35mmFilm`.
fn is_known_full_frame_camera(make: Option<&str>, model: Option<&str>) -> bool {
    let Some(model_raw) = model else {
        return false;
    };
    let make_up = make.unwrap_or("").to_ascii_uppercase();
    let model_up = model_raw.to_ascii_uppercase();

    // Sony full-frame (Alpha 7/9/1, FX3/FX6, RX1)
    if (make_up.contains("SONY") || model_up.contains("ILCE-") || model_up.contains("ILME-"))
        && ["ILCE-7", "ILCE-9", "ILCE-1", "ILME-FX3", "ILME-FX6", "DSC-RX1"]
            .iter()
            .any(|t| contains_model_token(&model_up, t))
    {
        return true;
    }

    // Canon full-frame (EOS R / RP / R1 / R3 / R5 / R6 / R8, 5D / 6D / 1D X / 1Ds)
    if (make_up.contains("CANON") || model_up.contains("EOS"))
        && (contains_exact_word(&model_up, "EOS R")
            || contains_exact_word(&model_up, "EOS RP")
            || ["EOS R1", "EOS R3", "EOS R5", "EOS R6", "EOS R8", "EOS 5D", "EOS 6D", "EOS-1D X", "EOS-1DS"]
                .iter()
                .any(|t| contains_model_token(&model_up, t)))
    {
        return true;
    }

    // Nikon full-frame (Z 5 / 6 / 7 / 8 / 9 / f, D3 / D4 / D5 / D6 / D600..D850 / Df)
    if (make_up.contains("NIKON") || model_up.starts_with("NIKON "))
        && (contains_exact_word(&model_up, "DF")
            || contains_exact_word(&model_up, "ZF")
            || contains_exact_word(&model_up, "Z F")
            || [
                "Z 5", "Z 6", "Z 7", "Z 8", "Z 9", "Z5", "Z6", "Z7", "Z8", "Z9", "D3", "D4", "D5", "D6", "D600",
                "D610", "D700", "D750", "D780", "D800", "D810", "D850",
            ]
            .iter()
            .any(|t| contains_model_token(&model_up, t)))
    {
        return true;
    }

    // Leica full-frame (M9/M10/M11/M, Q/Q2/Q3, SL/SL2/SL3)
    if (make_up.contains("LEICA") || model_up.starts_with("LEICA "))
        && (contains_exact_word(&model_up, "M")
            || contains_exact_word(&model_up, "Q")
            || contains_exact_word(&model_up, "SL")
            || ["M9", "M10", "M11", "Q2", "Q3", "SL2", "SL3"].iter().any(|t| contains_model_token(&model_up, t)))
    {
        return true;
    }

    // Panasonic Lumix S full-frame (DC-S1 / DC-S5 / DC-S9)
    if (make_up.contains("PANASONIC") || model_up.contains("DC-S"))
        && ["DC-S1", "DC-S5", "DC-S9"].iter().any(|t| contains_model_token(&model_up, t))
    {
        return true;
    }

    // Sigma fp / fp L
    if make_up.contains("SIGMA") && contains_exact_word(&model_up, "FP") {
        return true;
    }

    false
}
