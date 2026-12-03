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

/// Geographic coordinates extracted from EXIF GPS IFD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GpsMetadata {
    /// Signed decimal latitude in degrees (`+` North, `-` South).
    pub latitude_deg: f64,
    /// Signed decimal longitude in degrees (`+` East, `-` West).
    pub longitude_deg: f64,
    /// Optional altitude in meters above sea level (`-` below sea level).
    pub altitude_m: Option<f64>,
}

/// Camera RAW color calibration metadata captured during linear RAW decoding and preserved
/// for pass-through Linear DNG export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawCameraColorProfile {
    /// 3×3 matrix converting CIE XYZ (under `calibration_illuminant_1`) to camera RGB.
    pub color_matrix_1: [[f32; 3]; 3],
    /// EXIF/DNG illuminant code (`21` = D65, `23` = D50, `17` = StdA).
    pub calibration_illuminant_1: u16,
    /// As-shot white-balance neutral coordinates in camera space (normalized to green = 1.0).
    pub as_shot_neutral: [f32; 3],
    /// Baseline exposure offset in EV stops.
    pub baseline_exposure: f32,
    /// Unique camera model identifier string for DNG `UniqueCameraModel`.
    pub unique_camera_model: Option<String>,
    /// True when decoded in unclipped pure linear RAW pass-through mode.
    pub linear_passthrough_decoded: bool,
}

impl Default for RawCameraColorProfile {
    fn default() -> Self {
        Self {
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            calibration_illuminant_1: 21,
            as_shot_neutral: [1.0, 1.0, 1.0],
            baseline_exposure: 0.0,
            unique_camera_model: None,
            linear_passthrough_decoded: false,
        }
    }
}

/// Native taking-lens optical distortion and vignetting correction metadata parsed from DNG
/// `OpcodeList1/2/3` (`WarpRectilinear`, `FixVignetteRadial`) or inferred from EXIF lens tags.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NativeLensCorrection {
    /// DNG `FixVignetteRadial` polynomial gains `k0..k4` (`g(r) = 1 + k0 r^2 + k1 r^4 + ...`).
    pub vignette_k: [f32; 5],
    /// Normalized optical center `[cx, cy]` in `[0, 1]^2` for radial vignetting.
    pub vignette_center: [f32; 2],
    /// DNG `WarpRectilinear` radial distortion coefficients `kr0..kr3` (`f(r) = kr0 + kr1 r^2 + kr2 r^4 + kr3 r^6`).
    pub distortion_k: [f32; 4],
    /// Estimated corner light falloff fraction (`0.0` = none, `0.35` = 35% darker in corners).
    pub estimated_corner_falloff: f32,
    /// Origin of this correction profile (e.g. `"DNG OpcodeList"`).
    pub source: String,
}

impl NativeLensCorrection {
    /// Returns `true` if a non-trivial vignetting correction polynomial is present.
    pub fn has_vignette(&self) -> bool {
        self.vignette_k.iter().any(|k| k.is_finite() && k.abs() > 1e-4)
    }

    /// Returns `true` if a non-trivial rectilinear radial distortion polynomial is present.
    pub fn has_distortion(&self) -> bool {
        let k0_off = (self.distortion_k[0] - 1.0).abs() > 1e-4 && self.distortion_k[0].abs() > 1e-4;
        k0_off || self.distortion_k[1..].iter().any(|k| k.is_finite() && k.abs() > 1e-4)
    }
}

/// Extracted photographic & camera telemetry metadata for a decoded image.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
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
    /// Lens manufacturer string (EXIF `LensMake`).
    pub lens_make: Option<String>,
    /// Lens model description string (EXIF `LensModel`).
    pub lens_model: Option<String>,
    /// EXIF `LensSpecification` (`[min_fl, max_fl, min_f_at_min_fl, min_f_at_max_fl]`).
    pub lens_spec: Option<[f32; 4]>,
    /// EXIF `SubjectDistance` in meters (focus distance recorded by the taking camera, if present).
    pub subject_distance_m: Option<f32>,
    /// Explicit or derived sensor crop factor relative to 35mm full frame (`1.0` = FF, `1.5` = APS-C).
    pub sensor_crop_factor: Option<f32>,
    /// Original capture timestamp (`YYYY:MM:DD HH:MM:SS`).
    pub date_time_original: Option<String>,
    /// Digitized timestamp (`YYYY:MM:DD HH:MM:SS`).
    pub date_time_digitized: Option<String>,
    /// Photographer / Artist tag.
    pub artist: Option<String>,
    /// Copyright notice tag.
    pub copyright: Option<String>,
    /// Geographic location extracted from EXIF GPS IFD.
    pub gps: Option<GpsMetadata>,
    /// Camera color profile captured from RAW decoding.
    pub raw_color_profile: Option<RawCameraColorProfile>,
    /// Native taking-lens vignetting/distortion opcodes from DNG/EXIF.
    pub native_lens_correction: Option<NativeLensCorrection>,
    /// True when the source container embeds an Apple Portrait / LiDAR auxiliary depth map.
    pub has_embedded_depth: bool,
    /// EXIF orientation detected in the file.
    pub orientation: Orientation,
    /// Whether the source was a linear RAW/DNG/HDR capture.
    pub is_raw: bool,
    /// Short human-readable format label (e.g. `"DNG"`, `"ARW"`, `"HEIC"`, `"JPEG"`, `"PNG"`).
    pub format_label: String,
}

/// Metadata written into exported photographs (`JPEG`, `HEIC`, `PNG`, `TIFF`, `Linear DNG`).
#[derive(Debug, Clone, Default)]
pub struct ExportMetadata {
    /// Original camera metadata copied through from the source photograph.
    pub source: PhotoMetadata,
    /// Optional path to the original source file (enables lossless ImageIO dictionary passthrough).
    pub source_path: Option<std::path::PathBuf>,
    /// Human-readable description of the emulated optical lens & aperture (written to `ImageDescription`).
    pub emulated_lens_note: Option<String>,
    /// Software tag written to exported files (defaults to `"ErisCamera"`).
    pub software: String,
    /// When `false`, suppresses EXIF writing (privacy strip mode).
    pub preserve_exif: bool,
}

impl ExportMetadata {
    /// Creates an export metadata bundle preserving original EXIF and tagging `ErisCamera`.
    pub fn from_source(
        source: PhotoMetadata,
        source_path: Option<std::path::PathBuf>,
        emulated_lens_note: Option<String>,
    ) -> Self {
        Self { source, source_path, emulated_lens_note, software: "ErisCamera".to_string(), preserve_exif: true }
    }
}

impl PhotoMetadata {
    /// Returns the sensor crop factor relative to 35mm full-frame (`36 mm` wide), derived from:
    /// 1. Explicit `sensor_crop_factor`
    /// 2. Exact `FocalLengthIn35mmFilm / FocalLength` ratio when both EXIF tags are present
    /// 3. Known camera body sensor database (medium format, full-frame, APS-C, MFT, 1-inch, phones).
    pub fn effective_crop_factor(&self) -> Option<f32> {
        if let Some(c) = self.sensor_crop_factor
            && c.is_finite()
            && (0.35..=14.0).contains(&c)
        {
            return Some(c);
        }
        if let (Some(f35), Some(f_phys)) = (self.focal_length_35mm_equiv, self.focal_length_mm)
            && f35.is_finite()
            && f_phys.is_finite()
            && f35 > 1.0
            && f_phys > 0.5
        {
            let ratio = f35 / f_phys;
            if (0.45..=14.0).contains(&ratio) {
                return Some(ratio);
            }
        }
        known_camera_crop_factor(self.camera_make.as_deref(), self.camera_model.as_deref())
    }

    /// Returns the estimated sensor width in millimeters (`36.0 / crop_factor`).
    pub fn effective_sensor_width_mm(&self) -> Option<f32> {
        self.effective_crop_factor().map(|c| 36.0 / c)
    }

    /// Returns the effective 35mm-equivalent focal length in millimeters.
    ///
    /// Uses `focal_length_35mm_equiv` when present and positive. When absent, scales
    /// `focal_length_mm` by the known camera body crop factor (returning `None` for unknown
    /// bodies so Depth Pro's FOV estimator can infer the focal length directly).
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
            && let Some(crop) = self.effective_crop_factor()
        {
            return Some(f_phys * crop);
        }
        None
    }

    /// Computes real photographic scene exposure value `EV_100 = log2(N^2 / t) - log2(ISO / 100)`.
    pub fn ev100(&self) -> Option<f32> {
        let n = self.f_number.filter(|v| v.is_finite() && *v > 0.0)?;
        let t = self.exposure_time_s.filter(|v| v.is_finite() && *v > 0.0)?;
        let iso = self.iso.filter(|&v| v > 0)? as f32;
        let ev = (n * n / t).log2() - (iso / 100.0).log2();
        ev.is_finite().then_some(ev)
    }

    /// Estimates average scene luminance in `cd/m^2` from `EV_100` using ISO 2720 (`K = 12.5`).
    pub fn estimated_scene_luminance_cd_m2(&self) -> Option<f32> {
        self.ev100().map(|ev| 2.0_f32.powf(ev - 3.0))
    }

    /// Computes the taking camera's native geometric blur radius on a 35mm full-frame sensor
    /// per diopter of raw scene defocus (`mm / D`), used for quadrature native blur subtraction:
    /// `r_native_ff_mm = (f_35mm^2 / (2000 * (crop * N_source))) * |ΔD_raw|`.
    pub fn native_blur_coc_mm_per_diopter(&self) -> Option<f32> {
        let f35 = self.effective_35mm_focal()?;
        let n_src = self.f_number.filter(|v| v.is_finite() && *v > 0.0)?;
        let crop = self.effective_crop_factor()?;
        let n_equiv = (n_src * crop).max(0.5);
        let factor = (f35 * f35) / (2000.0 * n_equiv);
        (factor.is_finite() && factor > 0.0).then_some(factor)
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

    /// Returns a detailed exposure & sensor readout string, e.g.
    /// `"50mm · f/1.8 · 1/250s · ISO 100 · EV 11.7 · FF"`.
    pub fn detailed_telemetry(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(f) = self.effective_35mm_focal().or(self.focal_length_mm)
            && f.is_finite()
            && f > 0.0
        {
            parts.push(format!("{:.0}mm", f.round()));
        }
        if let Some(n) = self.f_number
            && n.is_finite()
            && n > 0.0
        {
            parts.push(format!("f/{n:.1}"));
        }
        if let Some(t) = self.exposure_time_s
            && t.is_finite()
            && t > 0.0
        {
            if t < 0.5 {
                parts.push(format!("1/{:.0}s", (1.0 / t).round()));
            } else {
                parts.push(format!("{t:.1}s"));
            }
        }
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        if let Some(ev) = self.ev100() {
            parts.push(format!("EV {ev:.1}"));
        }
        if let Some(crop) = self.effective_crop_factor() {
            if (crop - 1.0).abs() < 0.06 {
                parts.push("FF".to_string());
            } else {
                parts.push(format!("{crop:.1}×"));
            }
        }
        if parts.is_empty() { self.summary_badge() } else { parts.join(" · ") }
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
    meta.lens_make = extract_string(&exif_data, Tag::LensMake);
    meta.lens_model = extract_string(&exif_data, Tag::LensModel);
    meta.lens_spec = extract_rational4(&exif_data, Tag::LensSpecification);
    meta.subject_distance_m = extract_subject_distance(&exif_data);
    meta.date_time_original = extract_string(&exif_data, Tag::DateTimeOriginal);
    meta.date_time_digitized = extract_string(&exif_data, Tag::DateTimeDigitized);
    meta.artist = extract_string(&exif_data, Tag::Artist);
    meta.copyright = extract_string(&exif_data, Tag::Copyright);
    meta.gps = extract_gps(&exif_data);
    meta.sensor_crop_factor = meta.effective_crop_factor();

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

fn extract_rational4(exif_data: &exif::Exif, tag: Tag) -> Option<[f32; 4]> {
    let field = find_field(exif_data, tag)?;
    if let Value::Rational(vals) = &field.value
        && vals.len() >= 4
    {
        let mut out = [0.0_f32; 4];
        for (i, r) in vals.iter().take(4).enumerate() {
            if r.denom == 0 {
                return None;
            }
            out[i] = r.to_f64() as f32;
        }
        return out.iter().all(|v| v.is_finite() && *v >= 0.0).then_some(out);
    }
    None
}

fn extract_subject_distance(exif_data: &exif::Exif) -> Option<f32> {
    let field = find_field(exif_data, Tag::SubjectDistance)?;
    if let Value::Rational(vals) = &field.value
        && let Some(r) = vals.first()
    {
        // EXIF 2.32: numerator 0xFFFFFFFF indicates infinity, 0 indicates unknown.
        if r.denom == 0 || r.num == 0 || r.num == u32::MAX {
            return None;
        }
        let d = r.to_f64() as f32;
        if d.is_finite() && (0.05..=500.0).contains(&d) {
            return Some(d);
        }
    }
    None
}

fn extract_gps(exif_data: &exif::Exif) -> Option<GpsMetadata> {
    let dms_to_deg = |tag: Tag| -> Option<f64> {
        let field = find_field(exif_data, tag)?;
        if let Value::Rational(vals) = &field.value
            && vals.len() >= 3
            && vals[0].denom != 0
            && vals[1].denom != 0
            && vals[2].denom != 0
        {
            let deg = vals[0].to_f64() + vals[1].to_f64() / 60.0 + vals[2].to_f64() / 3600.0;
            return deg.is_finite().then_some(deg);
        }
        None
    };

    let mut lat = dms_to_deg(Tag::GPSLatitude)?;
    let mut lon = dms_to_deg(Tag::GPSLongitude)?;
    if let Some(r) = extract_string(exif_data, Tag::GPSLatitudeRef)
        && r.to_ascii_uppercase().starts_with('S')
    {
        lat = -lat.abs();
    }
    if let Some(r) = extract_string(exif_data, Tag::GPSLongitudeRef)
        && r.to_ascii_uppercase().starts_with('W')
    {
        lon = -lon.abs();
    }
    let altitude_m = extract_f32(exif_data, Tag::GPSAltitude).map(|a| {
        let below = extract_u32(exif_data, Tag::GPSAltitudeRef).unwrap_or(0) == 1;
        let v = f64::from(a).abs();
        if below { -v } else { v }
    });
    Some(GpsMetadata { latitude_deg: lat, longitude_deg: lon, altitude_m })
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

/// Identifies sensor crop factor relative to 35mm full-frame (`1.0` = FF, `0.79` = 44×33 MF,
/// `1.5` / `1.6` = APS-C, `2.0` = MFT, `2.7` = 1-inch) for common camera bodies when
/// `FocalLengthIn35mmFilm` is omitted.
pub fn known_camera_crop_factor(make: Option<&str>, model: Option<&str>) -> Option<f32> {
    if is_known_full_frame_camera(make, model) {
        return Some(1.0);
    }
    let model_raw = model?;
    let make_up = make.unwrap_or("").to_ascii_uppercase();
    let model_up = model_raw.to_ascii_uppercase();

    // 44×33mm Medium Format (Fujifilm GFX, Hasselblad X1D / X2D / 907X)
    if (make_up.contains("FUJI") && model_up.contains("GFX"))
        || (make_up.contains("HASSELBLAD")
            && ["X1D", "X2D", "907X", "CFV"].iter().any(|t| contains_model_token(&model_up, t)))
    {
        return Some(0.79);
    }

    // Sony APS-C (a6000..a6700, NEX, ZV-E10, FX30) & 1-inch (RX100, ZV-1)
    if make_up.contains("SONY") || model_up.contains("ILCE-") || model_up.contains("ZV-") {
        if ["ILCE-6", "ILCE-5", "NEX-", "ZV-E10", "ILME-FX30"].iter().any(|t| model_up.contains(t)) {
            return Some(1.52);
        }
        if ["DSC-RX100", "DSC-RX10", "ZV-1"].iter().any(|t| model_up.contains(t)) {
            return Some(2.72);
        }
    }

    // Fujifilm X-series APS-C (X-T, X-H, X-Pro, X-E, X-S, X-M, X100)
    if (make_up.contains("FUJI") || model_up.starts_with("X-"))
        && ["X-T", "X-H", "X-PRO", "X-E", "X-S", "X-M", "X100"].iter().any(|t| model_up.contains(t))
    {
        return Some(1.52);
    }

    // Canon APS-C (1.6×: R7, R10, R50, R100, M-series, 7D, 70D–90D, Rebel/xx0D) & 1-inch G7X/G5X
    if make_up.contains("CANON") || model_up.contains("EOS") {
        if [
            "EOS R7", "EOS R10", "EOS R50", "EOS R100", "EOS M", "EOS 7D", "EOS 70D", "EOS 77D", "EOS 80D", "EOS 90D",
            "REBEL", "EOS 200D", "EOS 250D", "EOS 750D", "EOS 800D", "EOS 850D",
        ]
        .iter()
        .any(|t| contains_model_token(&model_up, t))
        {
            return Some(1.61);
        }
        if ["G7 X", "G5 X", "G9 X"].iter().any(|t| model_up.contains(t)) {
            return Some(2.72);
        }
    }

    // Nikon APS-C DX (Z 30 / Z 50 / Z fc / D3xxx / D5xxx / D7xxx / D500)
    if (make_up.contains("NIKON") || model_up.starts_with("NIKON "))
        && ["Z 30", "Z30", "Z 50", "Z50", "Z FC", "ZFC", "D500", "D7500", "D7200", "D7100", "D5600", "D3500"]
            .iter()
            .any(|t| contains_model_token(&model_up, t))
    {
        return Some(1.52);
    }

    // Ricoh GR III / GR IIIx APS-C
    if make_up.contains("RICOH") && model_up.contains("GR III") {
        return Some(1.52);
    }

    // Micro Four Thirds (2.0×: Olympus / OM System / Panasonic GH, G9, GX, GM, GF)
    if make_up.contains("OLYMPUS")
        || make_up.contains("OM DIGITAL")
        || make_up.contains("OM SYSTEM")
        || (make_up.contains("PANASONIC")
            && ["DC-GH", "DMC-GH", "DC-G9", "DMC-GX", "DC-GX"].iter().any(|t| model_up.contains(t)))
    {
        return Some(2.0);
    }

    None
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
