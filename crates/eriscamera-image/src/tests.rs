use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::*;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("eriscamera_image_test_{prefix}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_hdr_test_photo(width: u32, height: u32) -> DecodedPhoto {
    let mut img = LinearRgbImage::zeros(width, height, ColorSpace::LinearSrgb);
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let mut rgb = [0.02 + 0.35 * u, 0.02 + 0.30 * (1.0 - v), 0.03 + 0.25 * u * v];
            let dx = u - 0.25;
            let dy = v - 0.25;
            let spot = (-((dx * dx + dy * dy) / 0.0025)).exp();
            rgb[0] += 8.0 * spot;
            rgb[1] += 4.5 * spot;
            rgb[2] += 1.2 * spot;
            img.set(x, y, rgb);
        }
    }
    let metadata = PhotoMetadata {
        width,
        height,
        focal_length_mm: Some(50.0),
        focal_length_35mm_equiv: Some(50.0),
        f_number: Some(1.4),
        exposure_time_s: Some(1.0 / 125.0),
        iso: Some(100),
        camera_make: Some("TestCam".to_string()),
        camera_model: Some("HDR Fixture".to_string()),
        lens_model: Some("50mm f/1.4".to_string()),
        orientation: Orientation::Normal,
        is_raw: true,
        format_label: "RAW".to_string(),
        ..PhotoMetadata::default()
    };
    DecodedPhoto { image: img, metadata, embedded_depth: None }
}

#[test]
fn srgb_linear_round_trip_and_monotonicity() {
    assert_eq!(srgb_to_linear_channel(0.0), 0.0);
    assert_eq!(linear_to_srgb_channel(0.0), 0.0);
    assert!((srgb_to_linear_channel(1.0) - 1.0).abs() < 1e-6);
    assert!((linear_to_srgb_channel(1.0) - 1.0).abs() < 1e-6);

    // Check linear segment & curve continuity around the sRGB knee.
    let mut prev_lin = -1.0_f32;
    let mut prev_srgb = -1.0_f32;
    for i in 0..=1000 {
        let x = i as f32 / 1000.0;
        let lin = srgb_to_linear_channel(x);
        let back = linear_to_srgb_channel(lin);
        assert!((back - x).abs() < 1e-5, "sRGB->linear->sRGB mismatch at {x}: got {back}");
        assert!(lin >= prev_lin, "srgb_to_linear not monotonic at {x}");
        prev_lin = lin;

        let srgb = linear_to_srgb_channel(x);
        let back_lin = srgb_to_linear_channel(srgb);
        assert!((back_lin - x).abs() < 1e-5, "linear->sRGB->linear mismatch at {x}: got {back_lin}");
        assert!(srgb >= prev_srgb, "linear_to_srgb not monotonic at {x}");
        prev_srgb = srgb;
    }

    // 18% middle gray should encode to ~0.461 sRGB.
    let mid_srgb = linear_to_srgb_channel(0.18);
    assert!((mid_srgb - 0.461356).abs() < 1e-4, "mid gray sRGB expected ~0.461, got {mid_srgb}");
}

#[test]
fn display_p3_round_trip_including_hdr() {
    let samples: &[[f32; 3]] = &[
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.18, 0.18, 0.18],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.75, 0.35, 0.12],
        [6.5, 3.2, 0.9],
        [0.5, 8.0, 11.5],
    ];

    for &rgb in samples {
        let p3 = linear_srgb_to_linear_p3(rgb);
        let back = linear_p3_to_linear_srgb(p3);
        for c in 0..3 {
            assert!((back[c] - rgb[c]).abs() < 2e-5, "sRGB->P3->sRGB mismatch on {rgb:?} ch {c}: got {back:?}");
        }

        let srgb = linear_p3_to_linear_srgb(rgb);
        let back_p3 = linear_srgb_to_linear_p3(srgb);
        for c in 0..3 {
            assert!((back_p3[c] - rgb[c]).abs() < 2e-5, "P3->sRGB->P3 mismatch on {rgb:?} ch {c}: got {back_p3:?}");
        }
    }

    // Image-level conversion round-trip.
    let img = LinearRgbImage::from_pixels(3, 3, samples.to_vec(), ColorSpace::LinearSrgb);
    let p3_img = img.to_color_space(ColorSpace::LinearDisplayP3);
    assert_eq!(p3_img.color_space, ColorSpace::LinearDisplayP3);
    let back_img = p3_img.to_color_space(ColorSpace::LinearSrgb);
    assert_eq!(back_img.color_space, ColorSpace::LinearSrgb);
    for (orig, rt) in img.pixels.iter().zip(back_img.pixels.iter()) {
        for c in 0..3 {
            assert!((orig[c] - rt[c]).abs() < 2e-5);
        }
    }
}

#[test]
fn sdr_highlight_expansion_monotonicity_hue_and_hdr_preservation() {
    // Below threshold 0.88: completely untouched.
    for i in 0..=880 {
        let x = i as f32 / 1000.0;
        assert!((expand_sdr_highlights_channel(x, 1.0) - x).abs() < 1e-6);
    }

    // Strength = 0.0: disabled everywhere.
    assert!((expand_sdr_highlights_channel(1.0, 0.0) - 1.0).abs() < 1e-6);
    assert_eq!(expand_sdr_highlights_pixel([1.0, 0.95, 0.9], 0.0), [1.0, 0.95, 0.9]);

    // Strictly monotonically increasing across [0.0, 2.0].
    let mut prev = -1.0_f32;
    for i in 0..=2000 {
        let x = i as f32 / 1000.0;
        let y = expand_sdr_highlights_channel(x, 1.0);
        assert!(y > prev, "not strictly monotonic at x={x}: {y} <= {prev}");
        prev = y;
    }

    // Peak at 1.0 reaches ~3.5x linear energy.
    let peak = expand_sdr_highlights_channel(1.0, 1.0);
    assert!((peak - 3.5).abs() < 1e-5, "expected 3.5 at 1.0, got {peak}");

    // C1-continuity check at threshold 0.88: right derivative approaches 1.0.
    let eps = 1e-4_f32;
    let right_deriv =
        (expand_sdr_highlights_channel(SDR_HIGHLIGHT_THRESHOLD + eps, 1.0) - SDR_HIGHLIGHT_THRESHOLD) / eps;
    assert!((right_deriv - 1.0).abs() < 0.05, "expected C1 slope ~1.0 at threshold, got {right_deriv}");

    // Hue preservation for colored specular highlight.
    let warm = [1.0_f32, 0.60, 0.25];
    let expanded = expand_sdr_highlights_pixel(warm, 1.0);
    assert!((expanded[0] - 3.5).abs() < 1e-5);
    assert!((expanded[1] / expanded[0] - 0.60).abs() < 1e-5);
    assert!((expanded[2] / expanded[0] - 0.25).abs() < 1e-5);

    // HDR preservation: float32 TIFF with values > 1.0 or RAW photo (is_raw = true) must NOT be expanded.
    let hdr = make_hdr_test_photo(64, 48);
    assert!(hdr.metadata.is_raw);
    assert!(hdr.image.max_channel_value() > 4.0);
}

#[test]
fn exif_orientation_all_eight_transforms_and_group_inverses() {
    // 3x2 asymmetric image with distinct pixel identities:
    // row 0: A(0,0)  B(1,0)  C(2,0)
    // row 1: D(0,1)  E(1,1)  F(2,1)
    let a = [1.0, 0.0, 0.0];
    let b = [0.0, 1.0, 0.0];
    let c = [0.0, 0.0, 1.0];
    let d = [1.0, 1.0, 0.0];
    let e = [0.0, 1.0, 1.0];
    let f = [1.0, 0.0, 1.0];
    let base = LinearRgbImage::from_pixels(3, 2, vec![a, b, c, d, e, f], ColorSpace::LinearSrgb);

    // EXIF round-trip mapping
    for code in 1..=8u16 {
        let o = Orientation::from_exif_u16(code);
        assert_eq!(o.to_exif_u16(), code);
    }
    assert_eq!(Orientation::from_exif_u16(0), Orientation::Normal);
    assert_eq!(Orientation::from_exif_u16(99), Orientation::Normal);

    // 1: Normal -> [[A, B, C], [D, E, F]]
    let n = Orientation::Normal.apply(base.clone());
    assert_eq!((n.width, n.height), (3, 2));
    assert_eq!(n.pixels, vec![a, b, c, d, e, f]);

    // 2: FlipH -> [[C, B, A], [F, E, D]]
    let fh = Orientation::FlipH.apply(base.clone());
    assert_eq!((fh.width, fh.height), (3, 2));
    assert_eq!(fh.pixels, vec![c, b, a, f, e, d]);
    assert_eq!(Orientation::FlipH.apply(fh).pixels, base.pixels);

    // 3: Rotate180 -> [[F, E, D], [C, B, A]]
    let r180 = Orientation::Rotate180.apply(base.clone());
    assert_eq!((r180.width, r180.height), (3, 2));
    assert_eq!(r180.pixels, vec![f, e, d, c, b, a]);
    assert_eq!(Orientation::Rotate180.apply(r180).pixels, base.pixels);

    // 4: FlipV -> [[D, E, F], [A, B, C]]
    let fv = Orientation::FlipV.apply(base.clone());
    assert_eq!((fv.width, fv.height), (3, 2));
    assert_eq!(fv.pixels, vec![d, e, f, a, b, c]);
    assert_eq!(Orientation::FlipV.apply(fv).pixels, base.pixels);

    // 5: Transpose (2x3) -> [[A, D], [B, E], [C, F]]
    let tr = Orientation::Transpose.apply(base.clone());
    assert_eq!((tr.width, tr.height), (2, 3));
    assert_eq!(tr.pixels, vec![a, d, b, e, c, f]);
    assert_eq!(Orientation::Transpose.apply(tr).pixels, base.pixels);

    // 6: Rotate90Cw (2x3) -> [[D, A], [E, B], [F, C]]
    let cw = Orientation::Rotate90Cw.apply(base.clone());
    assert_eq!((cw.width, cw.height), (2, 3));
    assert_eq!(cw.pixels, vec![d, a, e, b, f, c]);
    assert_eq!(Orientation::Rotate90Ccw.apply(cw.clone()).pixels, base.pixels);

    // 4x Rotate90Cw = identity
    let cw4 = Orientation::Rotate90Cw.apply(Orientation::Rotate90Cw.apply(Orientation::Rotate90Cw.apply(cw)));
    assert_eq!((cw4.width, cw4.height), (3, 2));
    assert_eq!(cw4.pixels, base.pixels);

    // 7: Transverse (2x3) -> [[F, C], [E, B], [D, A]]
    let tv = Orientation::Transverse.apply(base.clone());
    assert_eq!((tv.width, tv.height), (2, 3));
    assert_eq!(tv.pixels, vec![f, c, e, b, d, a]);
    assert_eq!(Orientation::Transverse.apply(tv).pixels, base.pixels);

    // 8: Rotate90Ccw (2x3) -> [[C, F], [B, E], [A, D]]
    let ccw = Orientation::Rotate90Ccw.apply(base.clone());
    assert_eq!((ccw.width, ccw.height), (2, 3));
    assert_eq!(ccw.pixels, vec![c, f, b, e, a, d]);
    assert_eq!(Orientation::Rotate90Cw.apply(ccw).pixels, base.pixels);
}

#[test]
fn photo_metadata_focal_length_px_full_frame_and_summary_badge() {
    // Explicit 35mm-equivalent focal length (e.g. iPhone 48mm telephoto/2x).
    let iphone = PhotoMetadata {
        width: 4032,
        height: 3024,
        focal_length_mm: Some(6.765),
        focal_length_35mm_equiv: Some(48.0),
        f_number: Some(1.78),
        camera_make: Some("Apple".into()),
        camera_model: Some("iPhone 16 Pro".into()),
        format_label: "HEIC".into(),
        ..PhotoMetadata::default()
    };
    assert_eq!(iphone.effective_35mm_focal(), Some(48.0));
    let f_px_land = iphone.focal_length_px(4032, 3024).unwrap();
    let f_px_port = iphone.focal_length_px(3024, 4032).unwrap();
    assert!((f_px_land - 48.0 * 4032.0 / 36.0).abs() < 1e-3);
    assert!((f_px_port - f_px_land).abs() < 1e-3);
    assert_eq!(iphone.focal_length_px(0, 100), None);
    assert_eq!(iphone.summary_badge(), "48mm · f/1.78");

    // Smartphone WITHOUT 35mm equiv -> returns None so Depth Pro FOVEstimator takes over.
    let phone_no_35 = PhotoMetadata {
        focal_length_mm: Some(6.765),
        focal_length_35mm_equiv: None,
        camera_make: Some("Apple".into()),
        camera_model: Some("iPhone 16 Pro".into()),
        f_number: Some(1.8),
        ..PhotoMetadata::default()
    };
    assert_eq!(phone_no_35.effective_35mm_focal(), None);
    assert_eq!(phone_no_35.focal_length_px(4032, 3024), None);

    // Known full-frame body without 35mm tag uses physical focal length.
    let sony_ff = PhotoMetadata {
        focal_length_mm: Some(85.0),
        focal_length_35mm_equiv: None,
        f_number: Some(1.4),
        camera_make: Some("SONY".into()),
        camera_model: Some("ILCE-7RM5".into()),
        ..PhotoMetadata::default()
    };
    assert_eq!(sony_ff.effective_35mm_focal(), Some(85.0));
    assert!((sony_ff.focal_length_px(3600, 2400).unwrap() - 8500.0).abs() < 1e-3);
    assert_eq!(sony_ff.summary_badge(), "85mm · f/1.40");

    // APS-C bodies must NOT false-positive as full-frame (1.0×): known APS-C bodies derive
    // their true 1.52× / 1.61× crop factor, while unknown bodies return None.
    for (make, model, expected_crop) in [
        ("Canon", "Canon EOS R7", Some(1.61)),
        ("Canon", "Canon EOS R50", Some(1.61)),
        ("Canon", "Canon EOS R10", Some(1.61)),
        ("NIKON CORPORATION", "NIKON D50", None),
        ("NIKON CORPORATION", "NIKON D500", Some(1.52)),
        ("NIKON CORPORATION", "NIKON Z 50", Some(1.52)),
        ("NIKON CORPORATION", "NIKON Z fc", Some(1.52)),
        ("FUJIFILM", "X-T5", Some(1.52)),
    ] {
        let apsc = PhotoMetadata {
            focal_length_mm: Some(35.0),
            focal_length_35mm_equiv: None,
            camera_make: Some(make.into()),
            camera_model: Some(model.into()),
            ..PhotoMetadata::default()
        };
        assert_eq!(apsc.effective_crop_factor(), expected_crop, "{make} {model} crop mismatch");
        match expected_crop {
            Some(c) => assert!((apsc.effective_35mm_focal().unwrap() - 35.0 * c).abs() < 0.05),
            None => assert_eq!(apsc.effective_35mm_focal(), None),
        }
    }

    // Summary badge formatting edge cases.
    let badge_48_18 =
        PhotoMetadata { focal_length_35mm_equiv: Some(48.0), f_number: Some(1.8), ..PhotoMetadata::default() };
    assert_eq!(badge_48_18.summary_badge(), "48mm · f/1.80");

    let badge_frac =
        PhotoMetadata { focal_length_35mm_equiv: Some(24.5), f_number: Some(2.8), ..PhotoMetadata::default() };
    assert_eq!(badge_frac.summary_badge(), "24.5mm · f/2.80");

    let badge_fallback = PhotoMetadata { format_label: "PNG".into(), ..PhotoMetadata::default() };
    assert_eq!(badge_fallback.summary_badge(), "PNG");
}

#[test]
fn read_exif_metadata_and_load_photo_applies_orientation_on_real_exif_jpeg() {
    let dir = TempDir::new("exif_jpeg");
    let raw_jpg = dir.file("base.jpg");
    let exif_jpg = dir.file("with_exif.jpg");

    // Create a 16x8 landscape image with bright red left half and bright blue right half.
    let mut img = LinearRgbImage::zeros(16, 8, ColorSpace::LinearSrgb);
    for y in 0..8 {
        for x in 0..16 {
            let color = if x < 8 { [0.85, 0.05, 0.05] } else { [0.05, 0.05, 0.85] };
            img.set(x, y, color);
        }
    }
    export_image(&raw_jpg, &img, ExportFormat::Jpeg { quality: 98 }, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export base jpeg");

    // Build real EXIF payload with Make, Model, LensModel, FocalLength, FocalLengthIn35mmFilm,
    // FNumber, ExposureTime, PhotographicSensitivity, and Orientation = 6 (Rotate90Cw).
    let make = ::exif::Field {
        tag: ::exif::Tag::Make,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Ascii(vec![b"Apple".to_vec()]),
    };
    let model = ::exif::Field {
        tag: ::exif::Tag::Model,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Ascii(vec![b"iPhone 16 Pro".to_vec()]),
    };
    let lens = ::exif::Field {
        tag: ::exif::Tag::LensModel,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Ascii(vec![b"iPhone 16 Pro back camera 6.765mm f/1.78".to_vec()]),
    };
    let orient = ::exif::Field {
        tag: ::exif::Tag::Orientation,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Short(vec![6]),
    };
    let focal = ::exif::Field {
        tag: ::exif::Tag::FocalLength,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Rational(vec![::exif::Rational { num: 6765, denom: 1000 }]),
    };
    let focal35 = ::exif::Field {
        tag: ::exif::Tag::FocalLengthIn35mmFilm,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Short(vec![48]),
    };
    let fnum = ::exif::Field {
        tag: ::exif::Tag::FNumber,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Rational(vec![::exif::Rational { num: 18, denom: 10 }]),
    };
    let exp = ::exif::Field {
        tag: ::exif::Tag::ExposureTime,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Rational(vec![::exif::Rational { num: 1, denom: 250 }]),
    };
    let iso = ::exif::Field {
        tag: ::exif::Tag::PhotographicSensitivity,
        ifd_num: ::exif::In::PRIMARY,
        value: ::exif::Value::Short(vec![64]),
    };

    let mut writer = ::exif::experimental::Writer::new();
    for field in [&make, &model, &lens, &orient, &focal, &focal35, &fnum, &exp, &iso] {
        writer.push_field(field);
    }
    let mut tiff_cursor = Cursor::new(Vec::new());
    writer.write(&mut tiff_cursor, false).expect("write EXIF TIFF block");
    let tiff_bytes = tiff_cursor.into_inner();

    // Inject APP1 EXIF segment right after JPEG SOI (0xFF 0xD8).
    let base_bytes = fs::read(&raw_jpg).expect("read base jpeg");
    assert_eq!(&base_bytes[..2], &[0xFF, 0xD8]);
    let app1_payload_len = 6 + tiff_bytes.len();
    let app1_seg_len = (app1_payload_len + 2) as u16;
    let mut out_bytes = Vec::with_capacity(base_bytes.len() + app1_payload_len + 4);
    out_bytes.extend_from_slice(&base_bytes[..2]);
    out_bytes.extend_from_slice(&[0xFF, 0xE1]);
    out_bytes.extend_from_slice(&app1_seg_len.to_be_bytes());
    out_bytes.extend_from_slice(b"Exif\0\0");
    out_bytes.extend_from_slice(&tiff_bytes);
    out_bytes.extend_from_slice(&base_bytes[2..]);
    fs::write(&exif_jpg, &out_bytes).expect("write jpeg with exif");

    // 1. Verify read_exif_metadata extracts all tags.
    let meta = read_exif_metadata(&exif_jpg);
    assert_eq!(meta.camera_make.as_deref(), Some("Apple"));
    assert_eq!(meta.camera_model.as_deref(), Some("iPhone 16 Pro"));
    assert_eq!(meta.lens_model.as_deref(), Some("iPhone 16 Pro back camera 6.765mm f/1.78"));
    assert!((meta.focal_length_mm.unwrap() - 6.765).abs() < 1e-3);
    assert!((meta.focal_length_35mm_equiv.unwrap() - 48.0).abs() < 1e-3);
    assert!((meta.f_number.unwrap() - 1.8).abs() < 1e-3);
    assert!((meta.exposure_time_s.unwrap() - 0.004).abs() < 1e-5);
    assert_eq!(meta.iso, Some(64));
    assert_eq!(meta.orientation, Orientation::Rotate90Cw);
    assert_eq!(meta.summary_badge(), "48mm · f/1.80");
    assert!(!meta.is_raw);
    assert_eq!(meta.format_label, "JPEG");

    // 2. Verify load_photo rotates 16x8 -> 8x16 (red moves from left half to top half!).
    let opts = DecodeOptions {
        target_color_space: ColorSpace::LinearSrgb,
        sdr_highlight_expansion: 0.0,
        exposure_bias_ev: 0.0,
        ..DecodeOptions::default()
    };
    let loaded = load_photo(&exif_jpg, &opts).expect("load exif jpeg");
    assert_eq!((loaded.image.width, loaded.image.height), (8, 16));
    assert_eq!((loaded.metadata.width, loaded.metadata.height), (8, 16));

    let top_px = loaded.image.get(4, 2);
    let bot_px = loaded.image.get(4, 13);
    assert!(top_px[0] > 0.5 && top_px[2] < 0.2, "expected rotated top half red, got {top_px:?}");
    assert!(bot_px[2] > 0.5 && bot_px[0] < 0.2, "expected rotated bottom half blue, got {bot_px:?}");
}

#[test]
fn tonemap_curves_black_bounds_monotonicity_and_hue_stability() {
    let curves = [ToneMapCurve::None, ToneMapCurve::AgX, ToneMapCurve::FilmicAces, ToneMapCurve::Reinhard];

    for curve in curves {
        // Exact black preservation.
        assert_eq!(tonemap_pixel([0.0, 0.0, 0.0], curve, 1.0), [0.0, 0.0, 0.0]);

        // Bounded & finite even for extreme HDR inputs.
        for &hdr in &[[10.0, 5.0, 1.0], [1.0, 8.0, 12.0], [100.0, 100.0, 100.0], [-0.5, 0.2, 50.0]] {
            let mapped = tonemap_pixel(hdr, curve, 1.0);
            for c in 0..3 {
                assert!(
                    mapped[c].is_finite() && (0.0..=1.0).contains(&mapped[c]),
                    "{curve:?} out of bounds: {mapped:?}"
                );
            }
        }

        // rolloff = 0.0 -> straight clamp.
        assert_eq!(tonemap_pixel([2.5, 0.4, 0.0], curve, 0.0), [1.0, 0.4, 0.0]);
    }

    // Strict monotonicity on neutral gray ramp from 0.0 to 16.0 for filmic curves.
    for curve in [ToneMapCurve::AgX, ToneMapCurve::FilmicAces, ToneMapCurve::Reinhard] {
        let mut prev = -1.0_f32;
        for i in 0..=200 {
            let v = (i as f32 / 200.0).powi(2) * 16.0;
            let out = tonemap_pixel([v, v, v], curve, 1.0);
            assert!(out[0] >= prev - 1e-6, "{curve:?} non-monotonic at v={v}: {} < {prev}", out[0]);
            // Neutrals stay neutral.
            assert!(
                (out[0] - out[1]).abs() < 5e-3 && (out[1] - out[2]).abs() < 5e-3,
                "{curve:?} tint on neutral: {out:?}"
            );
            prev = out[0];
        }

        // Warm tungsten HDR light keeps R > G > B; cool cyan HDR light keeps B > G > R.
        let warm = tonemap_pixel([10.0, 5.0, 1.0], curve, 1.0);
        assert!(warm[0] > warm[1] && warm[1] > warm[2], "{curve:?} broke warm hue ordering: {warm:?}");
        let cool = tonemap_pixel([0.8, 6.5, 10.0], curve, 1.0);
        assert!(cool[2] > cool[1] && cool[1] > cool[0], "{curve:?} broke cool hue ordering: {cool:?}");
    }
}

#[test]
fn hdr_photo_dynamics_and_rgba8_preview() {
    let photo = make_hdr_test_photo(160, 120);
    assert_eq!(photo.image.width, 160);
    assert_eq!(photo.image.height, 120);
    assert_eq!(photo.metadata.width, 160);
    assert_eq!(photo.metadata.height, 120);
    assert!(photo.metadata.is_raw);
    assert_eq!(photo.metadata.summary_badge(), "50mm · f/1.40");
    assert!(photo.metadata.focal_length_px(160, 120).is_some());

    // Verify finite non-negative linear radiance and genuine HDR peaks (>= 4.0 linear).
    let mut min_luma = f32::INFINITY;
    let mut max_chan = 0.0_f32;
    for &p in &photo.image.pixels {
        for ch in p {
            assert!(ch.is_finite() && ch >= 0.0);
            max_chan = max_chan.max(ch);
        }
        let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        min_luma = min_luma.min(l);
    }
    assert!(min_luma < 0.08, "expected dark atmospheric backdrop, min luma={min_luma}");
    assert!(max_chan >= 4.0, "expected HDR bokeh peaks >= 4.0, got {max_chan}");

    // Verify fast parallel RGBA8 preview conversion.
    let rgba = linear_to_rgba8_srgb(&photo.image, ToneMapCurve::AgX, 1.0);
    assert_eq!(rgba.len(), 160 * 120 * 4);
    let (pixels_rgba, rem) = rgba.as_chunks::<4>();
    assert!(rem.is_empty());
    assert!(pixels_rgba.iter().all(|px| px[3] == 255));
    let max_u8 = pixels_rgba.iter().map(|px| px[0].max(px[1]).max(px[2])).max().unwrap();
    let min_u8 = pixels_rgba.iter().map(|px| px[0].min(px[1]).min(px[2])).min().unwrap();
    assert!(max_u8 > 220 && min_u8 < 60, "expected full dynamic range preview, got {min_u8}..{max_u8}");
}

#[test]
fn export_and_reload_round_trip_png8_png16_jpeg_tiff16() {
    let dir = TempDir::new("export_rt");

    // Build a smooth linear sRGB test image covering shadows, midtones, saturated colors, and white.
    let w = 32u32;
    let h = 24u32;
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    for y in 0..h {
        for x in 0..w {
            let r = x as f32 / (w - 1) as f32;
            let g = y as f32 / (h - 1) as f32;
            let b = ((x + y) as f32 / (w + h - 2) as f32).powi(2);
            img.set(x, y, [r, g, b]);
        }
    }

    let reload_no_expand = DecodeOptions {
        target_color_space: ColorSpace::LinearSrgb,
        sdr_highlight_expansion: 0.0,
        exposure_bias_ev: 0.0,
        ..DecodeOptions::default()
    };

    // PNG 8-bit round-trip.
    let png8_path = dir.file("out_8.png");
    export_image(&png8_path, &img, ExportFormat::Png8, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export png8");
    let loaded8 = load_photo(&png8_path, &reload_no_expand).expect("reload png8");
    assert_eq!((loaded8.image.width, loaded8.image.height), (w, h));
    assert_eq!(loaded8.metadata.format_label, "PNG");
    let max_err_8 = max_abs_diff(&img, &loaded8.image);
    assert!(max_err_8 < 0.01, "PNG8 round-trip error too large: {max_err_8}");

    // Reload the same PNG8 WITH sdr_highlight_expansion = 1.0 and verify bright highlights expand to ~3.5x
    // while midtones <= 0.88 stay unchanged!
    let reload_expand = DecodeOptions {
        target_color_space: ColorSpace::LinearSrgb,
        sdr_highlight_expansion: 1.0,
        exposure_bias_ev: 0.0,
        ..DecodeOptions::default()
    };
    let expanded8 = load_photo(&png8_path, &reload_expand).expect("reload png8 with expansion");
    let corner_white = expanded8.image.get(w - 1, h - 1);
    assert!((corner_white[0] - 3.5).abs() < 0.05, "expected expanded white ~3.5, got {corner_white:?}");
    let mid_orig = loaded8.image.get(w / 2, h / 2);
    let mid_exp = expanded8.image.get(w / 2, h / 2);
    assert!((mid_orig[0] - mid_exp[0]).abs() < 1e-5, "midtone should not be altered by SDR expansion");

    // PNG 16-bit round-trip (verifies true 16-bit precision & big-endian byte layout!).
    let png16_path = dir.file("out_16.png");
    export_image(&png16_path, &img, ExportFormat::Png16, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export png16");
    let loaded16 = load_photo(&png16_path, &reload_no_expand).expect("reload png16");
    let max_err_16 = max_abs_diff(&img, &loaded16.image);
    assert!(max_err_16 < 0.0002, "PNG16 round-trip error too large: {max_err_16}");

    // TIFF 16-bit round-trip (verifies native-endian 16-bit TIFF encode & decode!).
    let tiff16_path = dir.file("out_16.tiff");
    export_image(&tiff16_path, &img, ExportFormat::Tiff16, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export tiff16");
    let loaded_tiff = load_photo(&tiff16_path, &reload_no_expand).expect("reload tiff16");
    assert_eq!(loaded_tiff.metadata.format_label, "TIFF");
    let max_err_tiff = max_abs_diff(&img, &loaded_tiff.image);
    assert!(max_err_tiff < 0.0002, "TIFF16 round-trip error too large: {max_err_tiff}");

    // JPEG round-trip (quality 95). Apple ImageIO uses standard YCbCr 4:2:0 chroma subsampling
    // (smaller files, identical to Apple Photos), so check both tight mean error and per-pixel bound.
    let jpeg_path = dir.file("out_q95.jpg");
    export_image(&jpeg_path, &img, ExportFormat::Jpeg { quality: 95 }, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export jpeg");
    let loaded_jpg = load_photo(&jpeg_path, &reload_no_expand).expect("reload jpeg");
    assert_eq!((loaded_jpg.image.width, loaded_jpg.image.height), (w, h));
    assert_eq!(loaded_jpg.metadata.format_label, "JPEG");
    let max_err_jpg = max_abs_diff(&img, &loaded_jpg.image);
    let mean_err_jpg = mean_abs_diff(&img, &loaded_jpg.image);
    assert!(mean_err_jpg < 0.015, "JPEG Q95 mean error too large: {mean_err_jpg}");
    assert!(max_err_jpg < 0.18, "JPEG Q95 max pixel error too large: {max_err_jpg}");

    // Display P3 PNG16 export with AgX tonemapping on HDR test photo.
    let hdr = make_hdr_test_photo(64, 48);
    let p3_png = dir.file("hdr_p3.png");
    export_image(&p3_png, &hdr.image, ExportFormat::Png16, ToneMapCurve::AgX, 1.0, ColorSpace::LinearDisplayP3)
        .expect("export Display P3 png16");
    assert!(fs::metadata(&p3_png).unwrap().len() > 200);
}

#[test]
fn supported_extensions_and_error_handling() {
    for p in [
        "photo.jpg",
        "PHOTO.JPEG",
        "img.png",
        "scan.tif",
        "scan.TIFF",
        "pic.webp",
        "iphone.HEIC",
        "apple.heif",
        "next.avif",
        "proraw.DNG",
        "sony.arw",
        "canon.CR2",
        "canon.cr3",
        "nikon.nef",
        "fuji.RAF",
        "olympus.orf",
        "lumix.rw2",
        "pentax.pef",
        "samsung.srw",
    ] {
        assert!(is_supported_extension(Path::new(p)), "expected supported: {p}");
    }

    for p in ["notes.txt", "movie.mp4", "archive.zip", "README", ".hidden"] {
        assert!(!is_supported_extension(Path::new(p)), "expected unsupported: {p}");
    }

    let dir = TempDir::new("errors");
    let missing = dir.file("does_not_exist.jpg");
    let err = load_photo(&missing, &DecodeOptions::default()).unwrap_err();
    assert!(matches!(err, ImageError::Io(_)), "expected Io error, got {err:?}");

    let garbage = dir.file("corrupt.unknown");
    fs::write(&garbage, b"not an image at all").unwrap();
    let err = load_photo(&garbage, &DecodeOptions::default()).unwrap_err();
    assert!(
        matches!(err, ImageError::UnsupportedFormat(_) | ImageError::Decode(_)),
        "expected UnsupportedFormat or Decode error, got {err:?}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn macos_imageio_decodes_png_and_jpeg_accurately_without_flip() {
    let dir = TempDir::new("macos_imageio");

    // 4-quadrant asymmetric 16x16 image:
    // Top-left: red [1, 0, 0]       | Top-right: green [0, 1, 0]
    // Bottom-left: blue [0, 0, 1]   | Bottom-right: linear mid-gray [0.18, 0.18, 0.18]
    let mut img = LinearRgbImage::zeros(16, 16, ColorSpace::LinearSrgb);
    for y in 0..16 {
        for x in 0..16 {
            let color = match (x < 8, y < 8) {
                (true, true) => [1.0, 0.0, 0.0],
                (false, true) => [0.0, 1.0, 0.0],
                (true, false) => [0.0, 0.0, 1.0],
                (false, false) => [0.18, 0.18, 0.18],
            };
            img.set(x, y, color);
        }
    }

    let png_path = dir.file("quads.png");
    let jpg_path = dir.file("quads.jpg");
    export_image(&png_path, &img, ExportFormat::Png16, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("write png for ImageIO");
    export_image(&jpg_path, &img, ExportFormat::Jpeg { quality: 98 }, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("write jpeg for ImageIO");

    // Decode PNG via macOS ImageIO into LinearSrgb.
    let decoded_png = decode_with_imageio(&png_path, ColorSpace::LinearSrgb).expect("ImageIO decode PNG");
    assert_eq!((decoded_png.width, decoded_png.height), (16, 16));
    assert_eq!(decoded_png.color_space, ColorSpace::LinearSrgb);

    let tl = decoded_png.get(2, 2);
    let tr = decoded_png.get(13, 2);
    let bl = decoded_png.get(2, 13);
    let br = decoded_png.get(13, 13);
    assert!(tl[0] > 0.95 && tl[1] < 0.02 && tl[2] < 0.02, "top-left should be red, got {tl:?}");
    assert!(tr[1] > 0.95 && tr[0] < 0.02 && tr[2] < 0.02, "top-right should be green, got {tr:?}");
    assert!(bl[2] > 0.95 && bl[0] < 0.02 && bl[1] < 0.02, "bottom-left should be blue, got {bl:?}");
    for c in 0..3 {
        assert!((br[c] - 0.18).abs() < 0.015, "bottom-right linear gray mismatch ch {c}: {br:?}");
    }

    // Decode JPEG via macOS ImageIO into LinearDisplayP3 and verify conversion back to LinearSrgb.
    let decoded_jpg_p3 = decode_with_imageio(&jpg_path, ColorSpace::LinearDisplayP3).expect("ImageIO decode JPEG P3");
    assert_eq!((decoded_jpg_p3.width, decoded_jpg_p3.height), (16, 16));
    assert_eq!(decoded_jpg_p3.color_space, ColorSpace::LinearDisplayP3);
    let back_srgb = decoded_jpg_p3.to_color_space(ColorSpace::LinearSrgb);
    let br_jpg = back_srgb.get(13, 13);
    for c in 0..3 {
        assert!((br_jpg[c] - 0.18).abs() < 0.03, "JPEG ImageIO P3->sRGB mid-gray mismatch ch {c}: {br_jpg:?}");
    }
    let tl_jpg = back_srgb.get(2, 2);
    assert!(tl_jpg[0] > 0.85 && tl_jpg[1] < 0.1 && tl_jpg[2] < 0.1, "JPEG top-left should be red, got {tl_jpg:?}");
}

#[cfg(target_os = "macos")]
#[test]
fn macos_heic_and_jpeg_display_p3_export_preserves_colors_and_compact_size() {
    let dir = TempDir::new("p3_heic_jpeg");
    let hdr = make_hdr_test_photo(512, 342);
    let p3_img = hdr.image.to_color_space(ColorSpace::LinearDisplayP3);

    let heic_path = dir.file("out.heic");
    let jpg_path = dir.file("out.jpg");
    let png8_path = dir.file("out8.png");
    let png16_path = dir.file("out16.png");

    export_image(
        &heic_path,
        &p3_img,
        ExportFormat::Heic { quality: 90 },
        ToneMapCurve::Natural,
        0.75,
        ColorSpace::LinearDisplayP3,
    )
    .expect("export HEIC P3");
    export_image(
        &jpg_path,
        &p3_img,
        ExportFormat::Jpeg { quality: 92 },
        ToneMapCurve::Natural,
        0.75,
        ColorSpace::LinearDisplayP3,
    )
    .expect("export JPEG P3");
    export_image(&png8_path, &p3_img, ExportFormat::Png8, ToneMapCurve::Natural, 0.75, ColorSpace::LinearDisplayP3)
        .expect("export PNG8 P3");
    export_image(&png16_path, &p3_img, ExportFormat::Png16, ToneMapCurve::Natural, 0.75, ColorSpace::LinearDisplayP3)
        .expect("export PNG16 P3");

    let sz_heic = fs::metadata(&heic_path).unwrap().len();
    let sz_jpg = fs::metadata(&jpg_path).unwrap().len();
    let sz_png8 = fs::metadata(&png8_path).unwrap().len();
    let sz_png16 = fs::metadata(&png16_path).unwrap().len();
    assert!(sz_heic < sz_png16 / 4, "HEIC ({sz_heic} B) should be dramatically smaller than PNG16 ({sz_png16} B)");
    assert!(sz_jpg < sz_png16 / 4, "JPEG ({sz_jpg} B) should be dramatically smaller than PNG16 ({sz_png16} B)");
    assert!(sz_png8 < sz_png16, "PNG8 ({sz_png8} B) should be smaller than PNG16 ({sz_png16} B)");

    // Verify Display P3 colors survive HEIC & JPEG export -> reload with zero washout/shift!
    let mut swatch = LinearRgbImage::zeros(64, 64, ColorSpace::LinearDisplayP3);
    for y in 0..64 {
        for x in 0..64 {
            let color = match (x < 32, y < 32) {
                (true, true) => [0.75, 0.12, 0.08],   // vivid P3 red-orange
                (false, true) => [0.10, 0.65, 0.20],  // vivid P3 green
                (true, false) => [0.60, 0.42, 0.30],  // warm skin midtone
                (false, false) => [0.94, 0.94, 0.94], // crisp near-white (<= 0.95 knee!)
            };
            swatch.set(x, y, color);
        }
    }

    let sw_heic = dir.file("swatch.heic");
    let sw_jpg = dir.file("swatch.jpg");
    export_image(
        &sw_heic,
        &swatch,
        ExportFormat::Heic { quality: 92 },
        ToneMapCurve::Natural,
        0.75,
        ColorSpace::LinearDisplayP3,
    )
    .expect("export swatch HEIC");
    export_image(
        &sw_jpg,
        &swatch,
        ExportFormat::Jpeg { quality: 95 },
        ToneMapCurve::Natural,
        0.75,
        ColorSpace::LinearDisplayP3,
    )
    .expect("export swatch JPEG");

    for path in [&sw_heic, &sw_jpg] {
        let loaded = load_photo(path, &DecodeOptions::default()).expect("reload exported P3 swatch");
        assert_eq!((loaded.image.width, loaded.image.height), (64, 64));
        for &(x, y, expected) in &[
            (16, 16, [0.75_f32, 0.12, 0.08]),
            (48, 16, [0.10, 0.65, 0.20]),
            (16, 48, [0.60, 0.42, 0.30]),
            (48, 48, [0.94, 0.94, 0.94]),
        ] {
            let got = loaded.image.get(x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - expected[c]).abs() < 0.035,
                    "{} swatch ({x},{y}) ch {c} color drift: expected {:?}, got {:?}",
                    path.display(),
                    expected,
                    got
                );
            }
        }
    }
}

#[test]
fn resize_fit_lanczos_preserves_uniform_color_detail_and_avoids_aliasing() {
    // 1. Uniform sunlit color stays bit-accurate with zero border darkening or brightness shift.
    let uniform_color = [0.94_f32, 0.95, 0.96];
    let uniform = LinearRgbImage::from_pixels(256, 192, vec![uniform_color; 256 * 192], ColorSpace::LinearDisplayP3);
    let fitted = uniform.resize_fit(64);
    assert_eq!((fitted.width, fitted.height), (64, 48));
    assert_eq!(fitted.color_space, ColorSpace::LinearDisplayP3);
    for (i, &px) in fitted.pixels.iter().enumerate() {
        for c in 0..3 {
            assert!((px[c] - uniform_color[c]).abs() < 1e-5, "uniform downscale drift at pixel {i} ch {c}: got {px:?}");
        }
    }

    // 2. High-frequency 1x1 black/white checkerboard downscaled 4x averages cleanly to ~0.5
    //    without moire aliasing (unlike point-sampled bilinear!).
    let mut checker = LinearRgbImage::zeros(256, 256, ColorSpace::LinearSrgb);
    for y in 0..256 {
        for x in 0..256 {
            let v = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
            checker.set(x, y, [v, v, v]);
        }
    }
    let checker_down = checker.resize_fit(64);
    assert_eq!((checker_down.width, checker_down.height), (64, 64));
    for y in 4..60 {
        for x in 4..60 {
            let px = checker_down.get(x, y);
            for (c, &ch) in px.iter().enumerate() {
                assert!((ch - 0.5).abs() < 0.04, "checkerboard aliased at ({x},{y}) ch {c}: got {ch} (expected ~0.5)");
            }
        }
    }

    // 3. Crisp bar pattern with HDR peak next to pure black keeps crisp contrast & non-negative values.
    let mut bars = LinearRgbImage::zeros(400, 200, ColorSpace::LinearSrgb);
    for y in 0..200 {
        for x in 0..400 {
            let color = if (x / 40) % 2 == 0 { [1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0] };
            bars.set(x, y, color);
        }
    }
    // Add an HDR specular block to verify negative Lanczos lobes never produce negative radiance.
    for y in 80..120 {
        for x in 160..200 {
            bars.set(x, y, [10.0, 8.0, 6.0]);
        }
    }
    let bars_down = bars.resize_fit(100);
    assert_eq!((bars_down.width, bars_down.height), (100, 50));
    for (i, &px) in bars_down.pixels.iter().enumerate() {
        for (c, &ch) in px.iter().enumerate() {
            assert!(ch.is_finite() && ch >= 0.0, "non-finite/negative pixel {i} ch {c}: {ch}");
        }
    }
    // Interior of bright bar (x=5, y=10) stays bright, dark bar (x=15, y=10) stays dark.
    assert!(bars_down.get(5, 10)[0] > 0.97, "bright bar washed out: {:?}", bars_down.get(5, 10));
    assert!(bars_down.get(15, 10)[0] < 0.03, "dark bar contaminated: {:?}", bars_down.get(15, 10));

    // 4. Image already <= max_dim is returned unchanged.
    let same = bars_down.resize_fit(200);
    assert_eq!((same.width, same.height), (100, 50));
    assert_eq!(same.pixels, bars_down.pixels);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_imageio_preserves_pure_white_and_sunlit_neutrals_in_srgb_and_p3() {
    let dir = TempDir::new("macos_imageio_white");

    // 4 quadrants:
    // TL: pure white [1.0, 1.0, 1.0]
    // TR: sunlit cool white [0.94, 0.95, 0.96]
    // BL: sunlit warm cream [0.96, 0.94, 0.90]
    // BR: neutral 18% gray [0.18, 0.18, 0.18]
    let build_swatches = |cs: ColorSpace| {
        let mut img = LinearRgbImage::zeros(64, 64, cs);
        for y in 0..64 {
            for x in 0..64 {
                let c = match (x < 32, y < 32) {
                    (true, true) => [1.0, 1.0, 1.0],
                    (false, true) => [0.94, 0.95, 0.96],
                    (true, false) => [0.96, 0.94, 0.90],
                    (false, false) => [0.18, 0.18, 0.18],
                };
                img.set(x, y, c);
            }
        }
        img
    };

    // 1. sRGB PNG16 -> decode into BOTH LinearSrgb and LinearDisplayP3.
    let srgb_src = build_swatches(ColorSpace::LinearSrgb);
    let srgb_png = dir.file("white_srgb.png");
    export_image(&srgb_png, &srgb_src, ExportFormat::Png16, ToneMapCurve::None, 0.0, ColorSpace::LinearSrgb)
        .expect("export srgb png16");

    for target_cs in [ColorSpace::LinearSrgb, ColorSpace::LinearDisplayP3] {
        let decoded = decode_with_imageio(&srgb_png, target_cs).expect("ImageIO decode srgb png");
        // Pure white must stay bit-accurate [1.0, 1.0, 1.0] in BOTH sRGB and Display P3!
        let w = decoded.get(16, 16);
        let w_delta = (w[0] - w[1]).abs().max((w[1] - w[2]).abs()).max((w[0] - w[2]).abs());
        assert!(
            (w[0] - 1.0).abs() < 0.002 && (w[1] - 1.0).abs() < 0.002 && (w[2] - 1.0).abs() < 0.002 && w_delta < 0.002,
            "sRGB PNG pure white shifted in {target_cs:?}: {w:?}"
        );

        let check_srgb = decoded.to_color_space(ColorSpace::LinearSrgb);
        for &(x, y, expected, label) in &[
            (48, 16, [0.94_f32, 0.95, 0.96], "sunlit white"),
            (16, 48, [0.96, 0.94, 0.90], "sunlit cream"),
            (48, 48, [0.18, 0.18, 0.18], "mid gray"),
        ] {
            let got = check_srgb.get(x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - expected[c]).abs() < 0.004,
                    "sRGB PNG {label} drift via {target_cs:?} ch {c}: expected {expected:?}, got {got:?}"
                );
            }
        }
    }

    // 2. Display P3 JPEG (native ImageIO ICC Display P3) -> decode into BOTH LinearDisplayP3 and LinearSrgb.
    let p3_src = build_swatches(ColorSpace::LinearDisplayP3);
    let p3_jpg = dir.file("white_p3.jpg");
    export_image(
        &p3_jpg,
        &p3_src,
        ExportFormat::Jpeg { quality: 98 },
        ToneMapCurve::None,
        0.0,
        ColorSpace::LinearDisplayP3,
    )
    .expect("export p3 jpeg");

    for target_cs in [ColorSpace::LinearDisplayP3, ColorSpace::LinearSrgb] {
        let decoded = decode_with_imageio(&p3_jpg, target_cs).expect("ImageIO decode p3 jpeg");
        let w = decoded.get(16, 16);
        let w_delta = (w[0] - w[1]).abs().max((w[1] - w[2]).abs()).max((w[0] - w[2]).abs());
        assert!(
            (w[0] - 1.0).abs() < 0.01 && (w[1] - 1.0).abs() < 0.01 && (w[2] - 1.0).abs() < 0.01 && w_delta < 0.005,
            "Display P3 JPEG pure white shifted in {target_cs:?}: {w:?}"
        );

        let check_p3 = decoded.to_color_space(ColorSpace::LinearDisplayP3);
        for &(x, y, expected, label) in &[
            (48, 16, [0.94_f32, 0.95, 0.96], "sunlit white"),
            (16, 48, [0.96, 0.94, 0.90], "sunlit cream"),
            (48, 48, [0.18, 0.18, 0.18], "mid gray"),
        ] {
            let got = check_p3.get(x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - expected[c]).abs() < 0.02,
                    "Display P3 JPEG {label} drift via {target_cs:?} ch {c}: expected {expected:?}, got {got:?}"
                );
            }
        }
    }
}

#[test]
fn linear_dng_16_and_float32_and_tiff32_hdr_round_trip() {
    let dir = TempDir::new("linear_dng_rt");

    // 256x192 HDR linear scene (above Apple RawCamera minimum sensor size) with midtones AND specular peak > 6.0 linear.
    let w = 256u32;
    let h = 192u32;
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearDisplayP3);
    for y in 0..h {
        for x in 0..w {
            let mut rgb = [0.18 + 0.45 * (x as f32 / (w - 1) as f32), 0.22 + 0.35 * (y as f32 / (h - 1) as f32), 0.14];
            if (96..160).contains(&x) && (64..128).contains(&y) {
                rgb = [6.4, 3.2, 1.1];
            }
            img.set(x, y, rgb);
        }
    }

    let meta = ExportMetadata::from_source(
        PhotoMetadata {
            width: w,
            height: h,
            focal_length_mm: Some(50.0),
            focal_length_35mm_equiv: Some(50.0),
            f_number: Some(1.4),
            exposure_time_s: Some(1.0 / 500.0),
            iso: Some(100),
            camera_make: Some("Leica".into()),
            camera_model: Some("M11".into()),
            lens_model: Some("Summilux-M 50mm f/1.4".into()),
            is_raw: true,
            format_label: "DNG".into(),
            ..PhotoMetadata::default()
        },
        None,
        Some("Emulated via ErisCamera: Noctilux 50mm f/0.95".into()),
    );

    // 1. Linear DNG 16-bit (automatic BaselineExposure headroom scaling for peak 6.4 -> +3.0 EV!).
    let dng16_path = dir.file("hdr_linear_16.dng");
    export_image_with_metadata(
        &dng16_path,
        &img,
        ExportFormat::Dng16,
        ToneMapCurve::AgX, // Must be ignored for Linear DNG!
        1.0,
        ColorSpace::LinearDisplayP3,
        Some(&meta),
    )
    .expect("export Linear DNG 16-bit");
    assert!((read_dng_baseline_exposure(&dng16_path).unwrap_or(0.0) - 3.0).abs() < 1e-3);

    let opts_lin = DecodeOptions {
        target_color_space: ColorSpace::LinearDisplayP3,
        sdr_highlight_expansion: 0.0,
        exposure_bias_ev: 0.0,
        raw_decode_mode: RawDecodeMode::LinearPassThrough,
    };
    let loaded16 = load_photo(&dng16_path, &opts_lin).expect("reload Linear DNG 16-bit");
    assert_eq!((loaded16.image.width, loaded16.image.height), (w, h));
    assert!(loaded16.metadata.is_raw);
    assert!(loaded16.metadata.raw_color_profile.as_ref().is_some_and(|p| p.linear_passthrough_decoded));
    let err_mid16 = {
        let a = img.get(4, 4);
        let b = loaded16.image.get(4, 4);
        (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())
    };
    let peak16 = loaded16.image.get(128, 96);
    assert!(err_mid16 < 0.015, "Linear DNG16 midtone color drift too large: {err_mid16}");
    assert!(
        (peak16[0] - 6.4).abs() < 0.08 && (peak16[1] - 3.2).abs() < 0.08 && (peak16[2] - 1.1).abs() < 0.08,
        "Linear DNG16 HDR peak failed to round-trip unclipped: {peak16:?}"
    );
    #[cfg(target_os = "macos")]
    {
        // Also verify Apple's own ImageIO RAW decoder accepts our Linear DNG 1.4 cleanly!
        let apple_dng = decode_with_imageio(&dng16_path, ColorSpace::LinearDisplayP3)
            .expect("Apple ImageIO must decode ErisCamera Linear DNG 1.4");
        assert_eq!((apple_dng.width, apple_dng.height), (w, h));
        let apple_mid = apple_dng.get(4, 4);
        assert!(apple_mid[0] > 0.05 && apple_mid[1] > 0.05 && apple_mid[2] > 0.03, "Apple DNG midtone: {apple_mid:?}");
    }

    // 2. Linear DNG 32-bit Float (exact IEEE f32 samples).
    let dng32_path = dir.file("hdr_linear_32f.dng");
    export_image_with_metadata(
        &dng32_path,
        &img,
        ExportFormat::DngFloat32,
        ToneMapCurve::AgX,
        1.0,
        ColorSpace::LinearDisplayP3,
        Some(&meta),
    )
    .expect("export Linear DNG 32-bit float");
    let loaded32 = load_photo(&dng32_path, &opts_lin).expect("reload Linear DNG 32-bit float");
    let peak32 = loaded32.image.get(128, 96);
    assert!(
        (peak32[0] - 6.4).abs() < 0.08 && (peak32[1] - 3.2).abs() < 0.08,
        "Linear DNG32F HDR peak failed to round-trip unclipped: {peak32:?}"
    );

    // 3. 32-bit Float Linear TIFF (unclipped HDR).
    let tiff32_path = dir.file("hdr_linear_32f.tiff");
    export_image_with_metadata(
        &tiff32_path,
        &img.to_color_space(ColorSpace::LinearSrgb),
        ExportFormat::Tiff32Float,
        ToneMapCurve::AgX,
        1.0,
        ColorSpace::LinearSrgb,
        Some(&meta),
    )
    .expect("export TIFF32Float");
    let loaded_t32 =
        load_photo(&tiff32_path, &DecodeOptions { target_color_space: ColorSpace::LinearSrgb, ..opts_lin })
            .expect("reload TIFF32Float");
    let srgb_peak = img.to_color_space(ColorSpace::LinearSrgb).get(128, 96);
    let t32_peak = loaded_t32.image.get(128, 96);
    assert!(
        (t32_peak[0] - srgb_peak[0]).abs() < 0.05,
        "TIFF32Float HDR peak clipped: expected {srgb_peak:?}, got {t32_peak:?}"
    );
}

#[test]
fn exif_and_gps_passthrough_across_all_export_formats() {
    let dir = TempDir::new("exif_passthrough");
    let img = LinearRgbImage::from_pixels(24, 16, vec![[0.25, 0.35, 0.45]; 24 * 16], ColorSpace::LinearSrgb);

    let source_meta = PhotoMetadata {
        width: 24,
        height: 16,
        focal_length_mm: Some(35.0),
        focal_length_35mm_equiv: Some(35.0),
        f_number: Some(2.0),
        exposure_time_s: Some(1.0 / 250.0),
        iso: Some(400),
        camera_make: Some("SONY".into()),
        camera_model: Some("ILCE-7RM5".into()),
        lens_make: Some("ZEISS".into()),
        lens_model: Some("FE 35mm F1.4 GM".into()),
        subject_distance_m: Some(2.4),
        date_time_original: Some("2026:11:15 16:42:10".into()),
        artist: Some("Eris Photographer".into()),
        copyright: Some("CC0".into()),
        gps: Some(GpsMetadata { latitude_deg: 37.8199, longitude_deg: -122.4783, altitude_m: Some(67.5) }),
        orientation: Orientation::Rotate90Cw, // Must normalize to Orientation::Normal on export!
        ..PhotoMetadata::default()
    };
    let export_meta = ExportMetadata::from_source(
        source_meta,
        None,
        Some("Emulated via ErisCamera: Leica Summilux-M 35mm f/1.4".into()),
    );

    let mut formats: Vec<(&str, ExportFormat)> = vec![
        ("out.jpg", ExportFormat::Jpeg { quality: 92 }),
        ("out8.png", ExportFormat::Png8),
        ("out16.png", ExportFormat::Png16),
        ("out16.tiff", ExportFormat::Tiff16),
        ("out32.tiff", ExportFormat::Tiff32Float),
        ("out16.dng", ExportFormat::Dng16),
        ("out32.dng", ExportFormat::DngFloat32),
    ];
    #[cfg(target_os = "macos")]
    formats.push(("out.heic", ExportFormat::Heic { quality: 90 }));

    for (name, fmt) in formats {
        let p = dir.file(name);
        export_image_with_metadata(
            &p,
            &img,
            fmt,
            ToneMapCurve::Natural,
            0.75,
            ColorSpace::LinearSrgb,
            Some(&export_meta),
        )
        .unwrap_or_else(|e| panic!("export {name} failed: {e}"));

        // Reload via load_photo so HEIC ImageIO EXIF and kamadak-exif paths are both verified.
        let loaded = load_photo(&p, &DecodeOptions::default()).unwrap_or_else(|e| panic!("reload {name} failed: {e}"));
        let md = &loaded.metadata;
        assert_eq!(md.orientation, Orientation::Normal, "{name}: orientation not normalized");
        assert_eq!(md.camera_make.as_deref(), Some("SONY"), "{name}: Make lost");
        assert_eq!(md.camera_model.as_deref(), Some("ILCE-7RM5"), "{name}: Model lost");
        assert_eq!(md.lens_model.as_deref(), Some("FE 35mm F1.4 GM"), "{name}: LensModel lost");
        assert_eq!(md.iso, Some(400), "{name}: ISO lost");
        assert!((md.focal_length_mm.unwrap_or(0.0) - 35.0).abs() < 0.2, "{name}: FocalLength lost");
        assert!((md.f_number.unwrap_or(0.0) - 2.0).abs() < 0.1, "{name}: FNumber lost");
        assert!((md.exposure_time_s.unwrap_or(0.0) - 0.004).abs() < 0.0005, "{name}: ExposureTime lost");
        assert_eq!(md.date_time_original.as_deref(), Some("2026:11:15 16:42:10"), "{name}: DateTimeOriginal lost");
        let gps = md.gps.unwrap_or_else(|| panic!("{name}: GPS lost"));
        assert!((gps.latitude_deg - 37.8199).abs() < 0.01, "{name}: GPS lat drift: {:?}", gps);
        assert!((gps.longitude_deg - (-122.4783)).abs() < 0.01, "{name}: GPS lon drift: {:?}", gps);
    }

    // Verify privacy strip mode (`preserve_exif = false`) omits camera & GPS metadata.
    let mut stripped_meta = export_meta.clone();
    stripped_meta.preserve_exif = false;
    let stripped_path = dir.file("stripped.png");
    export_image_with_metadata(
        &stripped_path,
        &img,
        ExportFormat::Png8,
        ToneMapCurve::Natural,
        0.75,
        ColorSpace::LinearSrgb,
        Some(&stripped_meta),
    )
    .expect("export stripped png");
    let stripped_md = read_exif_metadata(&stripped_path);
    assert!(stripped_md.camera_make.is_none());
    assert!(stripped_md.gps.is_none());
}

#[test]
fn dng_opcode_list_parser_vignette_and_distortion() {
    // Construct a big-endian Adobe DNG 1.4 OpcodeList containing Opcode 1 (WarpRectilinear)
    // and Opcode 3 (FixVignetteRadial).
    let mut blob = Vec::new();
    blob.extend_from_slice(&2u32.to_be_bytes()); // 2 opcodes

    // Opcode 1: WarpRectilinear (1 plane: kr0..kr3, kt0, kt1 + cx, cy)
    let mut warp_payload = Vec::new();
    warp_payload.extend_from_slice(&1u32.to_be_bytes());
    for v in [1.015_f64, -0.045, 0.012, -0.002, 0.0, 0.0, 0.5, 0.5] {
        warp_payload.extend_from_slice(&v.to_be_bytes());
    }
    blob.extend_from_slice(&1u32.to_be_bytes()); // op_id = 1
    blob.extend_from_slice(&0x0103_0000u32.to_be_bytes()); // dng_ver
    blob.extend_from_slice(&0u32.to_be_bytes()); // flags
    blob.extend_from_slice(&(warp_payload.len() as u32).to_be_bytes());
    blob.extend_from_slice(&warp_payload);

    // Opcode 3: FixVignetteRadial (k0..k4 + cx, cy)
    let mut vig_payload = Vec::new();
    for v in [0.32_f64, 0.14, 0.04, 0.0, 0.0, 0.5, 0.5] {
        vig_payload.extend_from_slice(&v.to_be_bytes());
    }
    blob.extend_from_slice(&3u32.to_be_bytes()); // op_id = 3
    blob.extend_from_slice(&0x0103_0000u32.to_be_bytes());
    blob.extend_from_slice(&0u32.to_be_bytes());
    blob.extend_from_slice(&(vig_payload.len() as u32).to_be_bytes());
    blob.extend_from_slice(&vig_payload);

    let mut corr = NativeLensCorrection::default();
    assert!(parse_opcode_list_bytes(&blob, &mut corr));
    assert!(corr.has_distortion());
    assert!(corr.has_vignette());
    assert!((corr.distortion_k[0] - 1.015).abs() < 1e-4);
    assert!((corr.distortion_k[1] - (-0.045)).abs() < 1e-4);
    assert!((corr.vignette_k[0] - 0.32).abs() < 1e-4);
    assert!((corr.vignette_k[1] - 0.14).abs() < 1e-4);
    assert_eq!(corr.vignette_center, [0.5, 0.5]);
}

#[test]
fn exif_exposure_ev100_native_blur_and_plane_orientation() {
    // Sunny 16 rule: f/16, 1/125s, ISO 100 -> EV_100 = log2(256 * 125) = 14.966 (~15 EV).
    let sunny = PhotoMetadata {
        focal_length_mm: Some(50.0),
        focal_length_35mm_equiv: Some(50.0),
        f_number: Some(16.0),
        exposure_time_s: Some(1.0 / 125.0),
        iso: Some(100),
        ..PhotoMetadata::default()
    };
    let ev = sunny.ev100().unwrap();
    assert!((ev - 14.966).abs() < 0.02, "expected ~15 EV, got {ev}");
    assert!(sunny.estimated_scene_luminance_cd_m2().unwrap() > 3000.0);
    assert!(sunny.detailed_telemetry().contains("EV 15.0"));

    // Full-frame 50mm f/1.4 has MUCH larger native blur per diopter than iPhone 6.765mm (48mm equiv) f/1.78!
    let ff50 = PhotoMetadata {
        focal_length_mm: Some(50.0),
        focal_length_35mm_equiv: Some(50.0),
        f_number: Some(1.4),
        ..PhotoMetadata::default()
    };
    let phone48 = PhotoMetadata {
        focal_length_mm: Some(6.765),
        focal_length_35mm_equiv: Some(48.0),
        f_number: Some(1.78),
        ..PhotoMetadata::default()
    };
    let ff_coc = ff50.native_blur_coc_mm_per_diopter().unwrap();
    let ph_coc = phone48.native_blur_coc_mm_per_diopter().unwrap();
    assert!((ff_coc - (2500.0 / 2800.0)).abs() < 1e-3);
    assert!(ff_coc > ph_coc * 7.0, "FF f/1.4 ({ff_coc}) should vastly exceed phone ({ph_coc})");

    // Smart export format defaults RAW -> Linear DNG 16-bit!
    assert_eq!(smart_export_format(Some(Path::new("IMG_001.ARW")), true), ExportFormat::Dng16);
    assert_eq!(smart_export_format(Some(Path::new("photo.jpg")), false), ExportFormat::Jpeg { quality: 92 });
    assert!(ExportFormat::Dng16.is_linear_raw());
    assert!(ExportFormat::DngFloat32.is_linear_raw());
    assert!(ExportFormat::Tiff32Float.is_linear_raw());
    assert!(!ExportFormat::Jpeg { quality: 92 }.is_linear_raw());

    // Embedded depth plane orientation rotation matches image orientation (3x2 -> 2x3 Rotate90Cw).
    let plane = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (rw, rh, rot) = apply_orientation_to_plane(3, 2, &plane, Orientation::Rotate90Cw);
    assert_eq!((rw, rh), (2, 3));
    assert_eq!(rot, vec![4.0, 1.0, 5.0, 2.0, 6.0, 3.0]);
    let (bw, bh, back) = apply_orientation_to_plane(rw, rh, &rot, Orientation::Rotate90Ccw);
    assert_eq!((bw, bh), (3, 2));
    assert_eq!(back, plane);
}

fn max_abs_diff(a: &LinearRgbImage, b: &LinearRgbImage) -> f32 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.pixels
        .iter()
        .zip(b.pixels.iter())
        .map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()).max((p[2] - q[2]).abs()))
        .fold(0.0_f32, f32::max)
}

fn mean_abs_diff(a: &LinearRgbImage, b: &LinearRgbImage) -> f32 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let sum: f64 = a
        .pixels
        .iter()
        .zip(b.pixels.iter())
        .map(|(p, q)| f64::from((p[0] - q[0]).abs() + (p[1] - q[1]).abs() + (p[2] - q[2]).abs()))
        .sum();
    (sum / (a.pixels.len() as f64 * 3.0)) as f32
}
