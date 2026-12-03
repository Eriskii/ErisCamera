//! Pure-Rust Adobe Linear DNG 1.4 writer, 16-bit & 32-bit float TIFF writer with full EXIF/GPS
//! embedding, standalone EXIF TIFF block serializer (for PNG `eXIf` & JPEG `APP1`), and DNG
//! `OpcodeList1/2/3` (`WarpRectilinear` & `FixVignetteRadial`) lens-correction reader.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::color::{ToneMapCurve, tonemap_pixel};
use crate::error::ImageError;
use crate::exif::{ExportMetadata, GpsMetadata, NativeLensCorrection};
use crate::linear::{
    ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_srgb_to_linear_p3, linear_to_srgb_channel,
};

// Standard TIFF / EXIF / DNG 1.4 tag IDs
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_IMAGE_DESCRIPTION: u16 = 270;
const TAG_MAKE: u16 = 271;
const TAG_MODEL: u16 = 272;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_ORIENTATION: u16 = 274;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_SOFTWARE: u16 = 305;
const TAG_DATE_TIME: u16 = 306;
const TAG_ARTIST: u16 = 315;
const TAG_SUB_IFDS: u16 = 330;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_COPYRIGHT: u16 = 33432;
const TAG_EXIF_IFD: u16 = 34665;
const TAG_GPS_IFD: u16 = 34853;

// EXIF SubIFD tags
const TAG_EXPOSURE_TIME: u16 = 33434;
const TAG_F_NUMBER: u16 = 33437;
const TAG_ISO_SPEED: u16 = 34855;
const TAG_EXIF_VERSION: u16 = 36864;
const TAG_DATE_TIME_ORIGINAL: u16 = 36867;
const TAG_DATE_TIME_DIGITIZED: u16 = 36868;
const TAG_SUBJECT_DISTANCE: u16 = 37382;
const TAG_FOCAL_LENGTH: u16 = 37386;
const TAG_FOCAL_LEN_35MM: u16 = 41989;
const TAG_LENS_SPECIFICATION: u16 = 42034;
const TAG_LENS_MAKE: u16 = 42035;
const TAG_LENS_MODEL: u16 = 42036;

// GPS SubIFD tags
const TAG_GPS_VERSION_ID: u16 = 0;
const TAG_GPS_LATITUDE_REF: u16 = 1;
const TAG_GPS_LATITUDE: u16 = 2;
const TAG_GPS_LONGITUDE_REF: u16 = 3;
const TAG_GPS_LONGITUDE: u16 = 4;
const TAG_GPS_ALTITUDE_REF: u16 = 5;
const TAG_GPS_ALTITUDE: u16 = 6;

// Adobe DNG 1.4 tags
const TAG_DNG_VERSION: u16 = 50706;
const TAG_DNG_BACKWARD_VERSION: u16 = 50707;
const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
const TAG_BLACK_LEVEL: u16 = 50714;
const TAG_WHITE_LEVEL: u16 = 50717;
const TAG_DEFAULT_SCALE: u16 = 50718;
const TAG_DEFAULT_CROP_ORIGIN: u16 = 50719;
const TAG_DEFAULT_CROP_SIZE: u16 = 50720;
const TAG_COLOR_MATRIX_1: u16 = 50721;
const TAG_AS_SHOT_NEUTRAL: u16 = 50728;
const TAG_BASELINE_EXPOSURE: u16 = 50730;
const TAG_LINEAR_RESPONSE_LIMIT: u16 = 50734;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
const TAG_ACTIVE_AREA: u16 = 50829;
const TAG_FORWARD_MATRIX_1: u16 = 50964;
const TAG_OPCODE_LIST_1: u16 = 51008;
const TAG_OPCODE_LIST_2: u16 = 51009;
const TAG_OPCODE_LIST_3: u16 = 51022;

// TIFF field data types
const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SRATIONAL: u16 = 10;

// Exact CIE XYZ (D65) -> Linear RGB color matrices (`ColorMatrix1`, CalibrationIlluminant1 = 21 D65).
// Multiplying by D65 XYZ [0.95047, 1.00000, 1.08883] yields exact [1.0, 1.0, 1.0] (`AsShotNeutral`).
const XYZ_D65_TO_LINEAR_SRGB: [f64; 9] =
    [3.2404542, -1.5371385, -0.4985314, -0.9692660, 1.8760108, 0.0415560, 0.0556434, -0.2040259, 1.0572252];

const XYZ_D65_TO_LINEAR_P3: [f64; 9] =
    [2.4934969, -0.9313836, -0.4027108, -0.8294890, 1.7626641, 0.0236247, 0.0358458, -0.0761724, 0.9568845];

// Exact ForwardMatrix1 (Linear RGB -> CIE XYZ D50 PCS, Bradford adapted from D65 -> D50).
// Row sums equal D50 white [0.96422, 1.00000, 0.82521].
const LINEAR_SRGB_TO_XYZ_D50: [f64; 9] =
    [0.4360747, 0.3850649, 0.1430804, 0.2225045, 0.7168786, 0.0606169, 0.0139322, 0.0971045, 0.7141733];

const LINEAR_P3_TO_XYZ_D50: [f64; 9] =
    [0.5151020, 0.2919650, 0.1571530, 0.2411820, 0.6922360, 0.0665820, -0.0010494, 0.0418819, 0.7843775];

#[derive(Clone)]
struct TiffEntry {
    tag: u16,
    ty: u16,
    count: u32,
    data: Vec<u8>,
}

impl TiffEntry {
    fn byte_vec(tag: u16, vals: &[u8]) -> Self {
        Self { tag, ty: TYPE_BYTE, count: vals.len() as u32, data: vals.to_vec() }
    }

    fn undefined(tag: u16, vals: &[u8]) -> Self {
        Self { tag, ty: TYPE_UNDEFINED, count: vals.len() as u32, data: vals.to_vec() }
    }

    fn ascii(tag: u16, text: &str) -> Self {
        let mut bytes: Vec<u8> = text.as_bytes().iter().copied().filter(|&b| b != 0).collect();
        bytes.push(0);
        Self { tag, ty: TYPE_ASCII, count: bytes.len() as u32, data: bytes }
    }

    fn short(tag: u16, val: u16) -> Self {
        Self::shorts(tag, &[val])
    }

    fn shorts(tag: u16, vals: &[u16]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self { tag, ty: TYPE_SHORT, count: vals.len() as u32, data }
    }

    fn long(tag: u16, val: u32) -> Self {
        Self::longs(tag, &[val])
    }

    fn longs(tag: u16, vals: &[u32]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self { tag, ty: TYPE_LONG, count: vals.len() as u32, data }
    }

    fn rationals(tag: u16, vals: &[(u32, u32)]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            data.extend_from_slice(&n.to_le_bytes());
            data.extend_from_slice(&d.max(1).to_le_bytes());
        }
        Self { tag, ty: TYPE_RATIONAL, count: vals.len() as u32, data }
    }

    fn srationals(tag: u16, vals: &[(i32, i32)]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            data.extend_from_slice(&n.to_le_bytes());
            let denom = if d == 0 { 1 } else { d };
            data.extend_from_slice(&denom.to_le_bytes());
        }
        Self { tag, ty: TYPE_SRATIONAL, count: vals.len() as u32, data }
    }
}

fn float_to_urational(v: f64, scale: u32) -> (u32, u32) {
    if !v.is_finite() || v <= 0.0 {
        return (0, 1);
    }
    if v < 0.25 {
        let inv = (1.0 / v).round().clamp(1.0, 1_000_000.0) as u32;
        return (1, inv);
    }
    let num = (v * f64::from(scale)).round().clamp(0.0, u32::MAX as f64) as u32;
    (num, scale)
}

fn float_to_srational(v: f64, scale: i32) -> (i32, i32) {
    let clamped = if v.is_finite() { v } else { 0.0 };
    let num = (clamped * f64::from(scale)).round().clamp(i32::MIN as f64 + 1.0, i32::MAX as f64 - 1.0) as i32;
    (num, scale)
}

fn deg_to_dms_rationals(deg_abs: f64) -> [(u32, u32); 3] {
    let d = deg_abs.floor().clamp(0.0, 180.0);
    let rem_min = (deg_abs - d) * 60.0;
    let m = rem_min.floor().clamp(0.0, 59.0);
    let s = ((rem_min - m) * 60.0).clamp(0.0, 59.9999);
    [(d as u32, 1), (m as u32, 1), ((s * 10_000.0).round() as u32, 10_000)]
}

fn build_exif_subifd_entries(meta: &ExportMetadata) -> Vec<TiffEntry> {
    let s = &meta.source;
    let mut entries = Vec::new();
    entries.push(TiffEntry::undefined(TAG_EXIF_VERSION, b"0232"));
    if let Some(t) = s.exposure_time_s.filter(|v| v.is_finite() && *v > 0.0) {
        entries.push(TiffEntry::rationals(TAG_EXPOSURE_TIME, &[float_to_urational(f64::from(t), 10_000)]));
    }
    if let Some(n) = s.f_number.filter(|v| v.is_finite() && *v > 0.0) {
        entries.push(TiffEntry::rationals(TAG_F_NUMBER, &[float_to_urational(f64::from(n), 1_000)]));
    }
    if let Some(iso) = s.iso.filter(|&v| v > 0) {
        entries.push(TiffEntry::short(TAG_ISO_SPEED, iso.min(u32::from(u16::MAX)) as u16));
    }
    if let Some(dt) = s.date_time_original.as_deref() {
        entries.push(TiffEntry::ascii(TAG_DATE_TIME_ORIGINAL, dt));
    }
    if let Some(dt) = s.date_time_digitized.as_deref() {
        entries.push(TiffEntry::ascii(TAG_DATE_TIME_DIGITIZED, dt));
    }
    if let Some(dist) = s.subject_distance_m.filter(|v| v.is_finite() && *v > 0.0) {
        entries.push(TiffEntry::rationals(TAG_SUBJECT_DISTANCE, &[float_to_urational(f64::from(dist), 1_000)]));
    }
    if let Some(fl) = s.focal_length_mm.filter(|v| v.is_finite() && *v > 0.0) {
        entries.push(TiffEntry::rationals(TAG_FOCAL_LENGTH, &[float_to_urational(f64::from(fl), 1_000)]));
    }
    if let Some(fl35) = s.effective_35mm_focal().filter(|v| v.is_finite() && *v > 0.0) {
        entries.push(TiffEntry::short(TAG_FOCAL_LEN_35MM, fl35.round().clamp(1.0, 65535.0) as u16));
    }
    if let Some(spec) = s.lens_spec {
        let rats = [
            float_to_urational(f64::from(spec[0]), 100),
            float_to_urational(f64::from(spec[1]), 100),
            float_to_urational(f64::from(spec[2]), 100),
            float_to_urational(f64::from(spec[3]), 100),
        ];
        entries.push(TiffEntry::rationals(TAG_LENS_SPECIFICATION, &rats));
    }
    if let Some(lm) = s.lens_make.as_deref() {
        entries.push(TiffEntry::ascii(TAG_LENS_MAKE, lm));
    }
    if let Some(lm) = s.lens_model.as_deref() {
        entries.push(TiffEntry::ascii(TAG_LENS_MODEL, lm));
    }
    entries
}

fn build_gps_subifd_entries(gps: &GpsMetadata) -> Vec<TiffEntry> {
    let mut entries = Vec::new();
    entries.push(TiffEntry::byte_vec(TAG_GPS_VERSION_ID, &[2, 3, 0, 0]));
    entries.push(TiffEntry::ascii(TAG_GPS_LATITUDE_REF, if gps.latitude_deg >= 0.0 { "N" } else { "S" }));
    entries.push(TiffEntry::rationals(TAG_GPS_LATITUDE, &deg_to_dms_rationals(gps.latitude_deg.abs())));
    entries.push(TiffEntry::ascii(TAG_GPS_LONGITUDE_REF, if gps.longitude_deg >= 0.0 { "E" } else { "W" }));
    entries.push(TiffEntry::rationals(TAG_GPS_LONGITUDE, &deg_to_dms_rationals(gps.longitude_deg.abs())));
    if let Some(alt) = gps.altitude_m.filter(|v| v.is_finite()) {
        entries.push(TiffEntry::byte_vec(TAG_GPS_ALTITUDE_REF, &[u8::from(alt < 0.0)]));
        entries.push(TiffEntry::rationals(TAG_GPS_ALTITUDE, &[float_to_urational(alt.abs(), 1_000)]));
    }
    entries
}

/// Serializes an IFD table and its external values into `buf`, returning the byte offset of the IFD.
fn write_ifd(buf: &mut Vec<u8>, mut entries: Vec<TiffEntry>) -> u32 {
    // Align IFD start on a 2-byte boundary (TIFF 6.0 §2).
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
    entries.sort_by_key(|e| e.tag);
    // Deduplicate tags keeping the last occurrence so callers can cleanly override defaults.
    let mut dedup: Vec<TiffEntry> = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(last) = dedup.last_mut()
            && last.tag == entry.tag
        {
            *last = entry;
        } else {
            dedup.push(entry);
        }
    }

    let ifd_offset = buf.len() as u32;
    let count = dedup.len() as u16;
    buf.extend_from_slice(&count.to_le_bytes());

    let table_start = buf.len();
    // Reserve space for `count` 12-byte directory entries + 4-byte next-IFD pointer (0).
    buf.resize(table_start + dedup.len() * 12 + 4, 0);

    for (idx, entry) in dedup.into_iter().enumerate() {
        let entry_pos = table_start + idx * 12;
        buf[entry_pos..entry_pos + 2].copy_from_slice(&entry.tag.to_le_bytes());
        buf[entry_pos + 2..entry_pos + 4].copy_from_slice(&entry.ty.to_le_bytes());
        buf[entry_pos + 4..entry_pos + 8].copy_from_slice(&entry.count.to_le_bytes());
        if entry.data.len() <= 4 {
            buf[entry_pos + 8..entry_pos + 8 + entry.data.len()].copy_from_slice(&entry.data);
        } else {
            if !buf.len().is_multiple_of(2) {
                buf.push(0);
            }
            let val_offset = buf.len() as u32;
            buf[entry_pos + 8..entry_pos + 12].copy_from_slice(&val_offset.to_le_bytes());
            buf.extend_from_slice(&entry.data);
        }
    }

    ifd_offset
}

fn push_common_ifd0_metadata(entries: &mut Vec<TiffEntry>, meta: &ExportMetadata) {
    let software = if meta.software.trim().is_empty() { "ErisCamera" } else { meta.software.trim() };
    entries.push(TiffEntry::ascii(TAG_SOFTWARE, software));
    entries.push(TiffEntry::short(TAG_ORIENTATION, 1));

    if let Some(desc) = meta.emulated_lens_note.as_deref().filter(|s| !s.trim().is_empty()) {
        entries.push(TiffEntry::ascii(TAG_IMAGE_DESCRIPTION, desc));
    }
    if !meta.preserve_exif {
        return;
    }
    let s = &meta.source;
    if let Some(make) = s.camera_make.as_deref() {
        entries.push(TiffEntry::ascii(TAG_MAKE, make));
    }
    if let Some(model) = s.camera_model.as_deref() {
        entries.push(TiffEntry::ascii(TAG_MODEL, model));
    }
    if let Some(dt) = s.date_time_original.as_deref() {
        entries.push(TiffEntry::ascii(TAG_DATE_TIME, dt));
    }
    if let Some(artist) = s.artist.as_deref() {
        entries.push(TiffEntry::ascii(TAG_ARTIST, artist));
    }
    if let Some(copy) = s.copyright.as_deref() {
        entries.push(TiffEntry::ascii(TAG_COPYRIGHT, copy));
    }
}

/// Serializes an [`ExportMetadata`] bundle into a standalone little-endian TIFF/EXIF header block
/// suitable for embedding directly inside a PNG `eXIf` chunk or JPEG `APP1 Exif\0\0` segment.
pub fn build_exif_tiff_bytes(meta: &ExportMetadata) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    // TIFF little-endian header: "II", magic 42, placeholder offset to IFD0.
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    let mut ifd0 = Vec::new();
    push_common_ifd0_metadata(&mut ifd0, meta);

    if meta.preserve_exif {
        let exif_entries = build_exif_subifd_entries(meta);
        if !exif_entries.is_empty() {
            let exif_off = write_ifd(&mut buf, exif_entries);
            ifd0.push(TiffEntry::long(TAG_EXIF_IFD, exif_off));
        }
        if let Some(gps) = meta.source.gps.as_ref() {
            let gps_off = write_ifd(&mut buf, build_gps_subifd_entries(gps));
            ifd0.push(TiffEntry::long(TAG_GPS_IFD, gps_off));
        }
    }

    let ifd0_off = write_ifd(&mut buf, ifd0);
    buf[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
    buf
}

/// Writes a spec-compliant **Adobe Linear DNG 1.4** (`.dng`) containing unclipped scene-referred
/// linear RGB pixels ready for Lightroom, Capture One, Darktable, Photomator, or Apple Photos.
///
/// - When `float32 == false` (**Linear DNG 16-bit**): automatically computes `BaselineExposure`
///   headroom if any linear channel exceeds `1.0` (up to `+6 EV`), scaling pixels cleanly into
///   `0..=65535` so HDR highlights survive with zero clipping and restore automatically in RAW editors.
/// - When `float32 == true` (**Linear DNG 32-bit Float**): stores bit-exact unclipped IEEE 754
///   `f32` linear RGB samples (`SampleFormat = [3, 3, 3]`, `WhiteLevel = 1.0`, `BaselineExposure = 0.0`).
pub fn write_linear_dng(
    path: &Path,
    image: &LinearRgbImage,
    float32: bool,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    if image.width == 0 || image.height == 0 {
        return Err(ImageError::Encode("cannot export a Linear DNG with zero dimensions".into()));
    }

    let width = image.width;
    let height = image.height;
    let pixel_count = (width as usize) * (height as usize);

    // Choose automatic headroom scaling for 16-bit integer Linear DNG so HDR speculars > 1.0
    // are never clipped (recovered automatically via DNG `BaselineExposure`).
    let (pixel_bytes, baseline_exposure_ev, bits_per_sample, sample_format, white_level_entry) = if float32 {
        let mut bytes = vec![0u8; pixel_count * 12];
        bytes.par_chunks_exact_mut(12).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
            let r = if p[0].is_finite() { p[0].max(0.0) } else { 0.0 };
            let g = if p[1].is_finite() { p[1].max(0.0) } else { 0.0 };
            let b = if p[2].is_finite() { p[2].max(0.0) } else { 0.0 };
            dst[0..4].copy_from_slice(&r.to_le_bytes());
            dst[4..8].copy_from_slice(&g.to_le_bytes());
            dst[8..12].copy_from_slice(&b.to_le_bytes());
        });
        (
            bytes,
            0.0_f64,
            [32u16, 32, 32],
            [3u16, 3, 3],
            TiffEntry::rationals(TAG_WHITE_LEVEL, &[(1, 1), (1, 1), (1, 1)]),
        )
    } else {
        let peak = image.max_channel_value();
        let headroom_ev = if peak > 1.001 { f64::from(peak).log2().ceil().clamp(0.0, 6.0) } else { 0.0 };
        let inv_scale = 2.0_f64.powf(-headroom_ev) as f32;
        let mut bytes = vec![0u8; pixel_count * 6];
        bytes.par_chunks_exact_mut(6).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
            let r = ((p[0].max(0.0) * inv_scale) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let g = ((p[1].max(0.0) * inv_scale) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let b = ((p[2].max(0.0) * inv_scale) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst[0..2].copy_from_slice(&r.to_le_bytes());
            dst[2..4].copy_from_slice(&g.to_le_bytes());
            dst[4..6].copy_from_slice(&b.to_le_bytes());
        });
        (bytes, headroom_ev, [16u16, 16, 16], [1u16, 1, 1], TiffEntry::longs(TAG_WHITE_LEVEL, &[65535, 65535, 65535]))
    };

    let (cm1, fm1) = match image.color_space {
        ColorSpace::LinearSrgb => (&XYZ_D65_TO_LINEAR_SRGB, &LINEAR_SRGB_TO_XYZ_D50),
        ColorSpace::LinearDisplayP3 => (&XYZ_D65_TO_LINEAR_P3, &LINEAR_P3_TO_XYZ_D50),
    };
    let cm1_rats: Vec<(i32, i32)> = cm1.iter().map(|&v| float_to_srational(v, 10_000)).collect();
    let fm1_rats: Vec<(i32, i32)> = fm1.iter().map(|&v| float_to_srational(v, 10_000)).collect();

    let unique_model = metadata
        .and_then(|m| {
            m.source.raw_color_profile.as_ref().and_then(|p| p.unique_camera_model.clone()).or_else(|| {
                match (m.source.camera_make.as_deref(), m.source.camera_model.as_deref()) {
                    (Some(mk), Some(md)) => Some(format!("{mk} {md}")),
                    (None, Some(md)) => Some(md.to_string()),
                    _ => None,
                }
            })
        })
        .unwrap_or_else(|| "ErisCamera Linear DNG".to_string());

    let backward_version = if float32 { [1u8, 4, 0, 0] } else { [1u8, 1, 0, 0] };
    let black_level_entry = if float32 {
        TiffEntry::rationals(TAG_BLACK_LEVEL, &[(0, 1), (0, 1), (0, 1)])
    } else {
        TiffEntry::shorts(TAG_BLACK_LEVEL, &[0, 0, 0])
    };

    let mut header = Vec::with_capacity(4096);
    header.extend_from_slice(b"II");
    header.extend_from_slice(&42u16.to_le_bytes());
    header.extend_from_slice(&8u32.to_le_bytes());

    let mut ifd0 = vec![
        TiffEntry::long(TAG_NEW_SUBFILE_TYPE, 0),
        TiffEntry::long(TAG_IMAGE_WIDTH, width),
        TiffEntry::long(TAG_IMAGE_LENGTH, height),
        TiffEntry::shorts(TAG_BITS_PER_SAMPLE, &bits_per_sample),
        TiffEntry::short(TAG_COMPRESSION, 1),     // Uncompressed
        TiffEntry::short(TAG_PHOTOMETRIC, 34892), // LinearRaw
        TiffEntry::short(TAG_ORIENTATION, 1),
        TiffEntry::short(TAG_SAMPLES_PER_PIXEL, 3),
        TiffEntry::long(TAG_ROWS_PER_STRIP, height),
        TiffEntry::long(TAG_STRIP_BYTE_COUNTS, pixel_bytes.len() as u32),
        TiffEntry::short(TAG_PLANAR_CONFIG, 1), // Chunky RGB
        TiffEntry::shorts(TAG_SAMPLE_FORMAT, &sample_format),
        TiffEntry::byte_vec(TAG_DNG_VERSION, &[1, 4, 0, 0]),
        TiffEntry::byte_vec(TAG_DNG_BACKWARD_VERSION, &backward_version),
        TiffEntry::ascii(TAG_UNIQUE_CAMERA_MODEL, &unique_model),
        black_level_entry,
        white_level_entry,
        TiffEntry::rationals(TAG_DEFAULT_SCALE, &[(1, 1), (1, 1)]),
        TiffEntry::rationals(TAG_DEFAULT_CROP_ORIGIN, &[(0, 1), (0, 1)]),
        TiffEntry::rationals(TAG_DEFAULT_CROP_SIZE, &[(width, 1), (height, 1)]),
        TiffEntry::longs(TAG_ACTIVE_AREA, &[0, 0, height, width]),
        TiffEntry::srationals(TAG_COLOR_MATRIX_1, &cm1_rats),
        TiffEntry::srationals(TAG_FORWARD_MATRIX_1, &fm1_rats),
        TiffEntry::short(TAG_CALIBRATION_ILLUMINANT_1, 21), // D65
        TiffEntry::rationals(TAG_AS_SHOT_NEUTRAL, &[(10_000, 10_000), (10_000, 10_000), (10_000, 10_000)]),
        TiffEntry::srationals(TAG_BASELINE_EXPOSURE, &[float_to_srational(baseline_exposure_ev, 10_000)]),
        TiffEntry::rationals(TAG_LINEAR_RESPONSE_LIMIT, &[(10_000, 10_000)]),
    ];

    let mut pending_exif: Option<Vec<TiffEntry>> = None;
    let mut pending_gps: Option<Vec<TiffEntry>> = None;
    if let Some(meta) = metadata {
        push_common_ifd0_metadata(&mut ifd0, meta);
        if meta.preserve_exif {
            let exif_entries = build_exif_subifd_entries(meta);
            if !exif_entries.is_empty() {
                pending_exif = Some(exif_entries);
                ifd0.push(TiffEntry::long(TAG_EXIF_IFD, 0));
            }
            if let Some(gps) = meta.source.gps.as_ref() {
                pending_gps = Some(build_gps_subifd_entries(gps));
                ifd0.push(TiffEntry::long(TAG_GPS_IFD, 0));
            }
        }
    } else {
        ifd0.push(TiffEntry::ascii(TAG_SOFTWARE, "ErisCamera"));
    }

    // Write IFD0 immediately at byte offset 8 (required by macOS ImageIO / RawCamera DNG sniffing),
    // then serialize EXIF/GPS SubIFDs and patch their offsets + StripOffsets cleanly.
    ifd0.push(TiffEntry::long(TAG_STRIP_OFFSETS, 0));
    let ifd0_off = write_ifd(&mut header, ifd0);
    header[4..8].copy_from_slice(&ifd0_off.to_le_bytes());

    if let Some(exif_entries) = pending_exif {
        let exif_off = write_ifd(&mut header, exif_entries);
        patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_EXIF_IFD, exif_off);
    }
    if let Some(gps_entries) = pending_gps {
        let gps_off = write_ifd(&mut header, gps_entries);
        patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_GPS_IFD, gps_off);
    }

    while header.len() % 4 != 0 {
        header.push(0);
    }
    let strip_offset = header.len() as u32;
    patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_STRIP_OFFSETS, strip_offset);

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&header)?;
    writer.write_all(&pixel_bytes)?;
    writer.flush()?;
    Ok(())
}

/// Writes either a 16-bit display-referred RGB TIFF (`float32 == false`) or an unclipped 32-bit
/// IEEE floating-point scene-referred linear RGB TIFF (`float32 == true`) with embedded EXIF/GPS.
pub fn write_tiff_with_exif(
    path: &Path,
    image: &LinearRgbImage,
    float32: bool,
    tonemap: ToneMapCurve,
    rolloff: f32,
    output_space: ColorSpace,
    metadata: Option<&ExportMetadata>,
) -> Result<(), ImageError> {
    if image.width == 0 || image.height == 0 {
        return Err(ImageError::Encode("cannot export a TIFF with zero dimensions".into()));
    }

    let width = image.width;
    let height = image.height;
    let pixel_count = (width as usize) * (height as usize);
    let src_space = image.color_space;

    let convert = |p: [f32; 3]| -> [f32; 3] {
        match (src_space, output_space) {
            (ColorSpace::LinearSrgb, ColorSpace::LinearDisplayP3) => linear_srgb_to_linear_p3(p),
            (ColorSpace::LinearDisplayP3, ColorSpace::LinearSrgb) => linear_p3_to_linear_srgb(p),
            _ => p,
        }
    };

    let (pixel_bytes, bits, sample_fmt) = if float32 {
        let mut bytes = vec![0u8; pixel_count * 12];
        bytes.par_chunks_exact_mut(12).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
            let lin = convert(p);
            let r = if lin[0].is_finite() { lin[0].max(0.0) } else { 0.0 };
            let g = if lin[1].is_finite() { lin[1].max(0.0) } else { 0.0 };
            let b = if lin[2].is_finite() { lin[2].max(0.0) } else { 0.0 };
            dst[0..4].copy_from_slice(&r.to_le_bytes());
            dst[4..8].copy_from_slice(&g.to_le_bytes());
            dst[8..12].copy_from_slice(&b.to_le_bytes());
        });
        (bytes, [32u16, 32, 32], [3u16, 3, 3])
    } else {
        let mut bytes = vec![0u8; pixel_count * 6];
        bytes.par_chunks_exact_mut(6).zip(image.pixels.par_iter()).for_each(|(dst, &p)| {
            let lin = convert(p);
            let mapped = tonemap_pixel(lin, tonemap, rolloff);
            let r = (linear_to_srgb_channel(mapped[0]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let g = (linear_to_srgb_channel(mapped[1]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let b = (linear_to_srgb_channel(mapped[2]) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst[0..2].copy_from_slice(&r.to_le_bytes());
            dst[2..4].copy_from_slice(&g.to_le_bytes());
            dst[4..6].copy_from_slice(&b.to_le_bytes());
        });
        (bytes, [16u16, 16, 16], [1u16, 1, 1])
    };

    let mut header = Vec::with_capacity(2048);
    header.extend_from_slice(b"II");
    header.extend_from_slice(&42u16.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());

    let mut ifd0 = vec![
        TiffEntry::long(TAG_IMAGE_WIDTH, width),
        TiffEntry::long(TAG_IMAGE_LENGTH, height),
        TiffEntry::shorts(TAG_BITS_PER_SAMPLE, &bits),
        TiffEntry::short(TAG_COMPRESSION, 1),
        TiffEntry::short(TAG_PHOTOMETRIC, 2), // RGB
        TiffEntry::short(TAG_ORIENTATION, 1),
        TiffEntry::short(TAG_SAMPLES_PER_PIXEL, 3),
        TiffEntry::long(TAG_ROWS_PER_STRIP, height),
        TiffEntry::long(TAG_STRIP_BYTE_COUNTS, pixel_bytes.len() as u32),
        TiffEntry::short(TAG_PLANAR_CONFIG, 1),
        TiffEntry::shorts(TAG_SAMPLE_FORMAT, &sample_fmt),
    ];

    let mut pending_exif: Option<Vec<TiffEntry>> = None;
    let mut pending_gps: Option<Vec<TiffEntry>> = None;
    if let Some(meta) = metadata {
        push_common_ifd0_metadata(&mut ifd0, meta);
        if meta.preserve_exif {
            let exif_entries = build_exif_subifd_entries(meta);
            if !exif_entries.is_empty() {
                pending_exif = Some(exif_entries);
                ifd0.push(TiffEntry::long(TAG_EXIF_IFD, 0));
            }
            if let Some(gps) = meta.source.gps.as_ref() {
                pending_gps = Some(build_gps_subifd_entries(gps));
                ifd0.push(TiffEntry::long(TAG_GPS_IFD, 0));
            }
        }
    } else {
        ifd0.push(TiffEntry::ascii(TAG_SOFTWARE, "ErisCamera"));
    }

    ifd0.push(TiffEntry::long(TAG_STRIP_OFFSETS, 0));
    let ifd0_off = write_ifd(&mut header, ifd0);
    header[4..8].copy_from_slice(&ifd0_off.to_le_bytes());

    if let Some(exif_entries) = pending_exif {
        let exif_off = write_ifd(&mut header, exif_entries);
        patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_EXIF_IFD, exif_off);
    }
    if let Some(gps_entries) = pending_gps {
        let gps_off = write_ifd(&mut header, gps_entries);
        patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_GPS_IFD, gps_off);
    }

    while header.len() % 4 != 0 {
        header.push(0);
    }
    let strip_offset = header.len() as u32;
    patch_ifd_long_tag(&mut header, ifd0_off as usize, TAG_STRIP_OFFSETS, strip_offset);

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&header)?;
    writer.write_all(&pixel_bytes)?;
    writer.flush()?;
    Ok(())
}

fn patch_ifd_long_tag(buf: &mut [u8], ifd_off: usize, tag: u16, value: u32) {
    if ifd_off + 2 > buf.len() {
        return;
    }
    let count = u16::from_le_bytes([buf[ifd_off], buf[ifd_off + 1]]) as usize;
    for i in 0..count {
        let pos = ifd_off + 2 + i * 12;
        if pos + 12 > buf.len() {
            break;
        }
        let t = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
        if t == tag {
            buf[pos + 8..pos + 12].copy_from_slice(&value.to_le_bytes());
            return;
        }
    }
}

/// Scans a TIFF/DNG file's IFD0 and SubIFDs for DNG `OpcodeList1` (51008), `OpcodeList2` (51009),
/// and `OpcodeList3` (51022), extracting `WarpRectilinear` (opcode 1) radial distortion and
/// `FixVignetteRadial` (opcode 3) radial vignetting parameters.
pub fn parse_dng_lens_opcodes(path: &Path) -> Option<NativeLensCorrection> {
    let mut file = File::open(path).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let little = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |b: [u8; 2]| if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) };
    let read_u32 = |b: [u8; 4]| if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) };
    if read_u16([hdr[2], hdr[3]]) != 42 {
        return None;
    }
    let first_ifd = read_u32([hdr[4], hdr[5], hdr[6], hdr[7]]);

    let mut correction = NativeLensCorrection { vignette_center: [0.5, 0.5], ..NativeLensCorrection::default() };
    let mut found_any = false;
    let mut queue = vec![first_ifd];
    let mut visited = 0usize;

    while let Some(ifd_off) = queue.pop() {
        if ifd_off == 0 || visited > 32 {
            continue;
        }
        visited += 1;
        if file.seek(SeekFrom::Start(u64::from(ifd_off))).is_err() {
            continue;
        }
        let mut cnt_buf = [0u8; 2];
        if file.read_exact(&mut cnt_buf).is_err() {
            continue;
        }
        let cnt = read_u16(cnt_buf) as usize;
        if cnt == 0 || cnt > 1024 {
            continue;
        }
        let mut raw_entries = vec![0u8; cnt * 12];
        if file.read_exact(&mut raw_entries).is_err() {
            continue;
        }

        for chunk in raw_entries.as_chunks::<12>().0 {
            let tag = read_u16([chunk[0], chunk[1]]);
            let ty = read_u16([chunk[2], chunk[3]]);
            let count = read_u32([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let val_or_off = read_u32([chunk[8], chunk[9], chunk[10], chunk[11]]);

            if tag == TAG_SUB_IFDS && (ty == TYPE_LONG || ty == 13) {
                if count == 1 {
                    queue.push(val_or_off);
                } else if count <= 16 && file.seek(SeekFrom::Start(u64::from(val_or_off))).is_ok() {
                    let mut sub = vec![0u8; (count as usize) * 4];
                    if file.read_exact(&mut sub).is_ok() {
                        for s in sub.as_chunks::<4>().0 {
                            queue.push(read_u32([s[0], s[1], s[2], s[3]]));
                        }
                    }
                }
            } else if matches!(tag, TAG_OPCODE_LIST_1 | TAG_OPCODE_LIST_2 | TAG_OPCODE_LIST_3)
                && (4..=4 * 1024 * 1024).contains(&count)
                && file.seek(SeekFrom::Start(u64::from(val_or_off))).is_ok()
            {
                let mut blob = vec![0u8; count as usize];
                if file.read_exact(&mut blob).is_ok() && parse_opcode_list_bytes(&blob, &mut correction) {
                    found_any = true;
                }
            }
        }
    }

    if found_any {
        correction.source = "DNG OpcodeList".to_string();
        // Estimate corner falloff fraction from FixVignetteRadial gain at r = 1.0:
        // g(1) = 1 + sum(k_i); native falloff = 1 - 1 / g(1).
        if correction.has_vignette() {
            let g_corner: f32 = 1.0 + correction.vignette_k.iter().sum::<f32>();
            if g_corner > 1.001 {
                correction.estimated_corner_falloff = (1.0 - 1.0 / g_corner).clamp(0.0, 0.9);
            }
        }
        Some(correction)
    } else {
        None
    }
}

/// Reads the DNG `BaselineExposure` (tag `50730`, SRATIONAL in EV stops) from IFD0 if present.
pub fn read_dng_baseline_exposure(path: &Path) -> Option<f32> {
    let mut file = File::open(path).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let little = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |b: [u8; 2]| if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) };
    let read_u32 = |b: [u8; 4]| if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) };
    let read_i32 = |b: [u8; 4]| if little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) };
    if read_u16([hdr[2], hdr[3]]) != 42 {
        return None;
    }
    let first_ifd = read_u32([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if first_ifd == 0 {
        return None;
    }
    file.seek(SeekFrom::Start(u64::from(first_ifd))).ok()?;
    let mut cnt_buf = [0u8; 2];
    file.read_exact(&mut cnt_buf).ok()?;
    let cnt = read_u16(cnt_buf) as usize;
    if cnt == 0 || cnt > 1024 {
        return None;
    }
    let mut raw_entries = vec![0u8; cnt * 12];
    file.read_exact(&mut raw_entries).ok()?;

    for chunk in raw_entries.as_chunks::<12>().0 {
        let tag = read_u16([chunk[0], chunk[1]]);
        let ty = read_u16([chunk[2], chunk[3]]);
        let count = read_u32([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let val_off = read_u32([chunk[8], chunk[9], chunk[10], chunk[11]]);
        if tag == TAG_BASELINE_EXPOSURE && ty == TYPE_SRATIONAL && count >= 1 {
            file.seek(SeekFrom::Start(u64::from(val_off))).ok()?;
            let mut rat = [0u8; 8];
            file.read_exact(&mut rat).ok()?;
            let num = read_i32([rat[0], rat[1], rat[2], rat[3]]);
            let den = read_i32([rat[4], rat[5], rat[6], rat[7]]);
            if den != 0 {
                let ev = (num as f64 / den as f64) as f32;
                if ev.is_finite() {
                    return Some(ev);
                }
            }
        }
    }
    None
}

/// Parses a big-endian DNG OpcodeList binary payload (Adobe DNG 1.4 Spec §7).
pub fn parse_opcode_list_bytes(blob: &[u8], out: &mut NativeLensCorrection) -> bool {
    if blob.len() < 4 {
        return false;
    }
    let op_count = u32::from_be_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let mut pos = 4usize;
    let mut matched = false;

    for _ in 0..op_count.min(256) {
        if pos + 16 > blob.len() {
            break;
        }
        let op_id = u32::from_be_bytes([blob[pos], blob[pos + 1], blob[pos + 2], blob[pos + 3]]);
        let byte_len = u32::from_be_bytes([blob[pos + 12], blob[pos + 13], blob[pos + 14], blob[pos + 15]]) as usize;
        pos += 16;
        if pos + byte_len > blob.len() {
            break;
        }
        let payload = &blob[pos..pos + byte_len];
        pos += byte_len;

        match op_id {
            // Opcode 1: WarpRectilinear
            // Payload: u32 num_planes, then per plane: 6×f64 (kr0, kr1, kr2, kr3, kt0, kt1), then 2×f64 (cx, cy).
            1 if payload.len() >= 4 + 6 * 8 => {
                let planes = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if planes >= 1 {
                    let read_f64 =
                        |off: usize| -> f64 { f64::from_be_bytes(payload[off..off + 8].try_into().unwrap_or([0; 8])) };
                    let kr0 = read_f64(4) as f32;
                    let kr1 = read_f64(12) as f32;
                    let kr2 = read_f64(20) as f32;
                    let kr3 = read_f64(28) as f32;
                    if [kr0, kr1, kr2, kr3].iter().all(|v| v.is_finite()) {
                        out.distortion_k = [kr0, kr1, kr2, kr3];
                        matched = true;
                    }
                }
            }
            // Opcode 3: FixVignetteRadial
            // Payload: 5×f64 (k0..k4) + 2×f64 (cx, cy) = 56 bytes.
            3 if payload.len() >= 56 => {
                let read_f64 =
                    |off: usize| -> f64 { f64::from_be_bytes(payload[off..off + 8].try_into().unwrap_or([0; 8])) };
                let ks = [
                    read_f64(0) as f32,
                    read_f64(8) as f32,
                    read_f64(16) as f32,
                    read_f64(24) as f32,
                    read_f64(32) as f32,
                ];
                let cx = read_f64(40) as f32;
                let cy = read_f64(48) as f32;
                if ks.iter().all(|v| v.is_finite()) && cx.is_finite() && cy.is_finite() {
                    out.vignette_k = ks;
                    out.vignette_center = [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)];
                    matched = true;
                }
            }
            _ => {}
        }
    }

    matched
}
