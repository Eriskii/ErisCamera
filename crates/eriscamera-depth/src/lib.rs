//! Pluggable metric depth estimation (Apple Depth Pro 2 Core ML + model registry + edge-aware upsampling).

#[cfg(target_os = "macos")]
pub mod coreml;
pub mod error;
pub mod fallback;
pub mod math;
pub mod registry;
pub mod types;

#[cfg(target_os = "macos")]
pub use coreml::CoreMlDepthPro2;
pub use error::DepthError;
pub use fallback::{SyntheticDepthEstimator, depth_map_from_embedded};
pub use math::{
    FULL_FRAME_DIAGONAL_MM, MAX_DEPTH_M, MIN_DEPTH_M, PreparedFrame, guided_upsample_depth, inverse_depth_to_meters,
    map_depth_for_lens, prepare_letterboxed_tensor, prepare_letterboxed_tensor_f32, resize_plane_bilinear,
    thin_lens_signed_coc_mm, unproject_depth_to_source, unproject_depth_with_dims,
};
pub use registry::{
    FOV_MLPACKAGE_NAME, HF_REPO_ID, MODELS_DIR_ENV, ModelComponent, ModelDownloadProgress, ModelRegistry,
};
pub use types::{
    DEFAULT_FALLBACK_FOCAL_35MM, DepthEstimator, DepthMap, DepthModelVariant, DepthRequest, DepthResolution,
    DistanceMapping, FocalSource, focal_35mm_equiv_to_px, focal_px_to_35mm_equiv,
};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use eriscamera_image::{ColorSpace, LinearRgbImage, linear_to_srgb_channel};

    use super::*;
    use crate::registry::parse_hf_tree_json;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        std::env::temp_dir().join(format!("eriscamera-depth-test-{label}-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn model_variant_and_resolution_metadata() {
        assert_eq!(DepthModelVariant::default(), DepthModelVariant::Base);
        assert_eq!(DepthModelVariant::Small.mlpackage_name(), "depthpro2-s_w4.mlpackage");
        assert_eq!(DepthModelVariant::Base.mlpackage_name(), "depthpro2-b_w4.mlpackage");
        assert_eq!(DepthModelVariant::Large.mlpackage_name(), "depthpro2-l_w4.mlpackage");
        assert_eq!(DepthModelVariant::Huge.mlpackage_name(), "depthpro2-h_w4.mlpackage");

        assert_eq!(DepthModelVariant::Small.approx_size_mb(), 51);
        assert_eq!(DepthModelVariant::Base.approx_size_mb(), 188);
        assert_eq!(DepthModelVariant::Large.approx_size_mb(), 891);
        assert!(DepthModelVariant::Huge.approx_size_mb() >= 1500);

        assert_eq!(DepthModelVariant::from_str_id("s"), Some(DepthModelVariant::Small));
        assert_eq!(DepthModelVariant::from_str_id("BASE"), Some(DepthModelVariant::Base));
        assert_eq!(DepthModelVariant::from_str_id("l"), Some(DepthModelVariant::Large));
        assert_eq!(DepthModelVariant::from_str_id("huge"), Some(DepthModelVariant::Huge));
        assert_eq!(DepthModelVariant::from_str_id("unknown"), None);

        assert_eq!(DepthResolution::R640x360.function_name(), "res_640x360");
        assert_eq!(DepthResolution::R854x480.function_name(), "res_854x480");
        assert_eq!(DepthResolution::R896x512.function_name(), "res_896x512");
        assert_eq!(DepthResolution::R1138x640.function_name(), "res_1138x640");
        assert_eq!(DepthResolution::R1280x720.function_name(), "res_1280x720");

        assert_eq!(DepthResolution::R854x480.dimensions(), (854, 480));
        assert_eq!(DepthResolution::R1280x720.dimensions(), (1280, 720));
        assert_eq!(DistanceMapping::default(), DistanceMapping::EquivMag);
    }

    #[test]
    fn inverse_depth_to_meters_accuracy_and_clamping() {
        // Formula: depth_m = f_px / (width * inv_d.max(1e-5))
        let width = 1000;
        let f_px = 1200.0;
        let inv = [
            0.6,           // 1200 / (1000 * 0.6) = 2.0 m
            1.2,           // 1200 / (1000 * 1.2) = 1.0 m
            0.24,          // 1200 / (1000 * 0.24) = 5.0 m
            1000.0,        // 0.0012 m -> clamped to 0.05 m
            0.0,           // -> clamped to 500.0 m
            -2.5,          // -> clamped to 500.0 m
            f32::NAN,      // -> clamped to 500.0 m
            f32::INFINITY, // -> clamped to 500.0 m
        ];

        let meters = inverse_depth_to_meters(&inv, width, f_px);
        assert!((meters[0] - 2.0).abs() < 1e-4);
        assert!((meters[1] - 1.0).abs() < 1e-4);
        assert!((meters[2] - 5.0).abs() < 1e-4);
        assert_eq!(meters[3], MIN_DEPTH_M);
        assert_eq!(meters[4], MAX_DEPTH_M);
        assert_eq!(meters[5], MAX_DEPTH_M);
        assert_eq!(meters[6], MAX_DEPTH_M);
        assert_eq!(meters[7], MAX_DEPTH_M);
        assert!(meters.iter().all(|d| d.is_finite() && *d >= MIN_DEPTH_M && *d <= MAX_DEPTH_M));
    }

    #[test]
    fn prepare_and_unproject_landscape_round_trip() {
        // 4:3 landscape image (80x60) packed into 16:9 tensor (160x90).
        let mut img = LinearRgbImage::zeros(80, 60, ColorSpace::LinearSrgb);
        for y in 0..60 {
            for x in 0..80 {
                // Encode unique (x, y) gradients in R and G channels.
                img.set(x, y, [x as f32 / 79.0, y as f32 / 59.0, 0.25]);
            }
        }

        let frame = prepare_letterboxed_tensor(&img, 160, 90);
        assert!(!frame.rotated);
        assert_eq!(frame.crop_w, 120);
        assert_eq!(frame.crop_h, 90);
        assert_eq!(frame.crop_x, 20);
        assert_eq!(frame.crop_y, 0);
        assert_eq!(frame.nchw_f16.len(), 3 * 160 * 90);

        let f32_tensor = frame.to_nchw_f32();
        let plane = 160 * 90;
        // Top-left of active crop box should correspond to near (0, 0) in source image.
        let r_tl = f32_tensor[frame.crop_y as usize * 160 + frame.crop_x as usize];
        let r_tr = f32_tensor[frame.crop_y as usize * 160 + (frame.crop_x + frame.crop_w - 1) as usize];
        let g_bl = f32_tensor[plane + (frame.crop_y + frame.crop_h - 1) as usize * 160 + frame.crop_x as usize];
        assert!(r_tl < 0.1, "top-left R expected near 0, got {r_tl}");
        assert!((r_tr - linear_to_srgb_channel(1.0)).abs() < 0.05, "top-right R expected near 1, got {r_tr}");
        assert!((g_bl - linear_to_srgb_channel(1.0)).abs() < 0.05, "bottom-left G expected near 1, got {g_bl}");

        // Build synthetic depth in tensor space matching R channel inside the crop box.
        let mut depth_tensor = vec![50.0f32; 160 * 90];
        for y in 0..90 {
            for x in 0..160 {
                let u = ((x as f32 - frame.crop_x as f32) / frame.crop_w as f32).clamp(0.0, 1.0);
                let v = ((y as f32 - frame.crop_y as f32) / frame.crop_h as f32).clamp(0.0, 1.0);
                depth_tensor[y * 160 + x] = 1.0 + 3.0 * u + 10.0 * v;
            }
        }

        let (unproj, out_w, out_h) = unproject_depth_to_source(&depth_tensor, &frame);
        assert_eq!((out_w, out_h), (120, 90));
        // Top-left (~1.0), top-right (~4.0), bottom-left (~11.0), bottom-right (~14.0).
        let tl = unproj[0];
        let tr = unproj[(out_w - 1) as usize];
        let bl = unproj[((out_h - 1) * out_w) as usize];
        let br = unproj[((out_h - 1) * out_w + (out_w - 1)) as usize];
        assert!((tl - 1.0).abs() < 0.2, "tl={tl}");
        assert!((tr - 4.0).abs() < 0.2, "tr={tr}");
        assert!((bl - 11.0).abs() < 0.2, "bl={bl}");
        assert!((br - 14.0).abs() < 0.2, "br={br}");
    }

    #[test]
    fn prepare_and_unproject_portrait_orientation_round_trip() {
        // Portrait 3:4 image (60x80) packed into landscape 16:9 tensor (160x90).
        let mut img = LinearRgbImage::zeros(60, 80, ColorSpace::LinearSrgb);
        // Paint distinct linear intensities in the four quadrants of the portrait photo:
        // top-left: 0.1, top-right: 0.4, bottom-left: 0.7, bottom-right: 1.0
        for y in 0..80 {
            for x in 0..60 {
                let val = match (x < 30, y < 40) {
                    (true, true) => 0.10,
                    (false, true) => 0.40,
                    (true, false) => 0.70,
                    (false, false) => 1.00,
                };
                img.set(x, y, [val, val, val]);
            }
        }

        let frame = prepare_letterboxed_tensor(&img, 160, 90);
        assert!(frame.rotated, "portrait photo must be rotated 90° CW into landscape tensor");
        assert_eq!(frame.crop_w, 120);
        assert_eq!(frame.crop_h, 90);

        // Pretend the depth model outputs the tensor's R channel scaled to meters [1.0..10.0].
        let f32_tensor = frame.to_nchw_f32();
        let depth_tensor: Vec<f32> = f32_tensor[..(160 * 90)].iter().map(|&r| 1.0 + 9.0 * r).collect();

        let (unproj, out_w, out_h) = unproject_depth_to_source(&depth_tensor, &frame);
        // Unprojected dimensions must be portrait again (90x120 = 3:4)!
        assert_eq!((out_w, out_h), (90, 120));

        let sample = |qx: u32, qy: u32| unproj[(qy * out_w + qx) as usize];
        let tl = sample(out_w / 4, out_h / 4);
        let tr = sample(3 * out_w / 4, out_h / 4);
        let bl = sample(out_w / 4, 3 * out_h / 4);
        let br = sample(3 * out_w / 4, 3 * out_h / 4);

        let expect = |lin: f32| 1.0 + 9.0 * linear_to_srgb_channel(lin);
        assert!((tl - expect(0.10)).abs() < 0.15, "tl={tl} vs {}", expect(0.10));
        assert!((tr - expect(0.40)).abs() < 0.15, "tr={tr} vs {}", expect(0.40));
        assert!((bl - expect(0.70)).abs() < 0.15, "bl={bl} vs {}", expect(0.70));
        assert!((br - expect(1.00)).abs() < 0.15, "br={br} vs {}", expect(1.00));
    }

    #[test]
    fn guided_upsample_sharpens_edges_and_never_produces_invalid_depths() {
        // Low-res 16x16 depth step: left half = 1.0m, right half = 5.0m.
        let (low_w, low_h) = (16u32, 16u32);
        let mut depth_low = vec![0.0f32; (low_w * low_h) as usize];
        for y in 0..low_h {
            for x in 0..low_w {
                depth_low[(y * low_w + x) as usize] = if x < 8 { 1.0 } else { 5.0 };
            }
        }

        // Full-res 64x64 guide luminance with a crisp step edge at x = 32 (plus an HDR spike).
        let (full_w, full_h) = (64u32, 64u32);
        let mut guide = vec![0.0f32; (full_w * full_h) as usize];
        for y in 0..full_h {
            for x in 0..full_w {
                guide[(y * full_w + x) as usize] = if x < 32 { 0.90 } else { 0.10 };
            }
        }
        // Inject an extreme HDR specular pixel to verify stability & clamping.
        guide[10 * full_w as usize + 10] = 25.0;

        let guided = guided_upsample_depth(&depth_low, low_w, low_h, &guide, full_w, full_h, 6, 1e-4);
        let bilinear = resize_plane_bilinear(&depth_low, low_w, low_h, full_w, full_h);

        assert_eq!(guided.len(), (full_w * full_h) as usize);
        assert!(guided.iter().all(|&d| d.is_finite() && (1.0 - 1e-4..=5.0 + 1e-4).contains(&d)));

        // Right across the boundary (x = 31 vs x = 32 at mid-row y = 32),
        // guided upsampling must preserve a sharper depth transition than plain bilinear.
        let row = 32 * full_w as usize;
        let guided_jump = (guided[row + 32] - guided[row + 31]).abs();
        let bilinear_jump = (bilinear[row + 32] - bilinear[row + 31]).abs();
        assert!(
            guided_jump > bilinear_jump + 1.0,
            "expected guided edge jump ({guided_jump:.3}m) >> bilinear ({bilinear_jump:.3}m)"
        );
        assert!(guided[row + 31] < 1.35, "left of edge should stay near 1.0m, got {}", guided[row + 31]);
        assert!(guided[row + 32] > 3.8, "right of edge should stay near 5.0m, got {}", guided[row + 32]);

        // Constant flat depth plane under high-contrast checkerboard guide must remain flat (zero texture bleed).
        let flat_low = vec![2.5f32; (low_w * low_h) as usize];
        let checker: Vec<f32> =
            (0..(full_w * full_h)).map(|i| if ((i / full_w) + (i % full_w)) % 2 == 0 { 0.95 } else { 0.05 }).collect();
        let flat_out = guided_upsample_depth(&flat_low, low_w, low_h, &checker, full_w, full_h, 6, 1e-4);
        assert!(flat_out.iter().all(|&d| (d - 2.5).abs() < 1e-4));
    }

    #[test]
    fn lens_depth_mapping_and_thin_lens_coc_physics() {
        // RealDist leaves metric depth unchanged; EquivMag scales by emulated / source.
        assert_eq!(map_depth_for_lens(2.0, DistanceMapping::RealDist, 24.0, 85.0), 2.0);
        let equiv = map_depth_for_lens(2.0, DistanceMapping::EquivMag, 24.0, 84.0);
        assert!((equiv - 7.0).abs() < 1e-4, "expected 2.0 * (84/24) = 7.0, got {equiv}");
        // Source focal length floor at 8.0mm guards against degenerate input.
        let floored = map_depth_for_lens(1.0, DistanceMapping::EquivMag, 2.0, 80.0);
        assert!((floored - 10.0).abs() < 1e-4);

        // Thin-lens CoC sign & magnitude checks for 85mm f/1.4 focused at 2.0m.
        let coc_focus = thin_lens_signed_coc_mm(2.0, 2.0, 85.0, 1.4);
        assert!(coc_focus.abs() < 1e-6, "in-focus CoC must be 0, got {coc_focus}");

        let coc_fg = thin_lens_signed_coc_mm(1.0, 2.0, 85.0, 1.4);
        let coc_bg = thin_lens_signed_coc_mm(5.0, 2.0, 85.0, 1.4);
        assert!(coc_fg < 0.0, "foreground CoC must be negative, got {coc_fg}");
        assert!(coc_bg > 0.0, "background CoC must be positive, got {coc_bg}");

        // Stopping down from f/1.4 to f/2.8 halves the CoC diameter.
        let coc_bg_f28 = thin_lens_signed_coc_mm(5.0, 2.0, 85.0, 2.8);
        assert!((coc_bg / coc_bg_f28 - 2.0).abs() < 1e-4);

        // Infinity blur check: f^2 / (N * (zf - f)) = 85^2 / (1.4 * 1915) ≈ 2.695 mm.
        let coc_inf = thin_lens_signed_coc_mm(10_000.0, 2.0, 85.0, 1.4);
        let expected_inf = (85.0 * 85.0) / (1.4 * (2000.0 - 85.0));
        assert!((coc_inf - expected_inf).abs() < 0.01, "coc_inf={coc_inf} vs {expected_inf}");
    }

    #[test]
    fn model_registry_paths_and_mock_package_detection() {
        let root = unique_temp_dir("registry");
        let reg = ModelRegistry::new(&root);

        let base = ModelComponent::Depth(DepthModelVariant::Base);
        let fov = ModelComponent::Fov;
        assert_eq!(reg.package_path(base), root.join("depthpro2-b_w4.mlpackage"));
        assert_eq!(reg.compiled_path(base), root.join("depthpro2-b_w4.mlmodelc"));
        assert_eq!(reg.package_path(fov), root.join("depthpro2-fov_512x896.mlpackage"));
        assert!(!reg.is_installed(base));
        assert_eq!(reg.installed_size_bytes(base), 0);

        // Mock an incomplete package (Manifest only, no weights/model) -> still not installed.
        let pkg = reg.package_path(base);
        fs::create_dir_all(pkg.join("Data/com.apple.CoreML/weights")).unwrap();
        fs::write(pkg.join("Manifest.json"), b"{\"itemInfoEntries\":{}}").unwrap();
        assert!(!reg.is_installed(base));

        // Write 0-byte weight.bin -> still not installed.
        fs::write(pkg.join("Data/com.apple.CoreML/weights/weight.bin"), b"").unwrap();
        assert!(!reg.is_installed(base));

        // Populate non-empty weight.bin -> installed!
        fs::write(pkg.join("Data/com.apple.CoreML/weights/weight.bin"), vec![42u8; 1024]).unwrap();
        assert!(reg.is_installed(base));
        assert!(reg.installed_size_bytes(base) >= 1024);

        // Mock model.mlmodel-only package for FOV -> installed!
        let fov_pkg = reg.package_path(fov);
        fs::create_dir_all(fov_pkg.join("Data/com.apple.CoreML")).unwrap();
        fs::write(fov_pkg.join("Manifest.json"), b"{}").unwrap();
        fs::write(fov_pkg.join("Data/com.apple.CoreML/model.mlmodel"), b"mock-mlmodel").unwrap();
        assert!(reg.is_installed(fov));

        // Parse HF tree JSON (including LFS metadata & directory skipping & path traversal rejection).
        let json = r#"[
            {"type":"directory","path":"depthpro2-b_w4.mlpackage/Data"},
            {"type":"file","path":"depthpro2-b_w4.mlpackage/Manifest.json","size":512},
            {"type":"file","path":"depthpro2-b_w4.mlpackage/Data/com.apple.CoreML/weights/weight.bin","size":134,"lfs":{"size":197132288}}
        ]"#;
        let parsed = parse_hf_tree_json(json, "depthpro2-b_w4.mlpackage").unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].size, 512);
        assert_eq!(parsed[1].size, 197_132_288);

        let bad_json = r#"[{"type":"file","path":"depthpro2-b_w4.mlpackage/../escape.bin","size":10}]"#;
        assert!(parse_hf_tree_json(bad_json, "depthpro2-b_w4.mlpackage").is_err());

        reg.remove_component(base).unwrap();
        assert!(!reg.is_installed(base));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn synthetic_estimator_and_robust_focus_sampling() {
        let mut img = LinearRgbImage::zeros(120, 90, ColorSpace::LinearSrgb);
        for y in 0..90 {
            for x in 0..120 {
                img.set(x, y, [0.2 + 0.4 * (x as f32 / 120.0), 0.3, 0.25]);
            }
        }

        let req = DepthRequest { f_px_hint: Some(105.0), resolution: DepthResolution::R854x480, guided_upsample: true };
        let mut synth = SyntheticDepthEstimator::new();
        let depth = synth.estimate(&img, &req).unwrap();
        assert_eq!((depth.width, depth.height), (120, 90));
        assert_eq!(depth.focal_source, FocalSource::Exif);
        assert_eq!(depth.backend_name, "Synthetic");
        assert!(depth.min_m >= MIN_DEPTH_M && depth.min_m < 0.7);
        assert!(depth.max_m > 4.0 && depth.max_m <= MAX_DEPTH_M);
        assert!(depth.median_m > depth.min_m && depth.median_m < depth.max_m);

        // Verify normalized disparity spans [0, 1] and is brighter in foreground than background.
        let disp = depth.normalized_disparity();
        assert_eq!(disp.len(), 120 * 90);
        assert!(disp.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));

        // Verify bilinear resize keeps 35mm equivalent focal length invariant.
        let resized = depth.resize_bilinear(240, 180);
        assert_eq!((resized.width, resized.height), (240, 180));
        assert!((resized.focal_length_35mm_equiv - depth.focal_length_35mm_equiv).abs() < 1e-3);

        // Verify fallback focal source when f_px_hint is omitted.
        let default_depth = synth.estimate(&img, &DepthRequest::default()).unwrap();
        assert_eq!(default_depth.focal_source, FocalSource::FallbackDefault);

        // Verify `sample_robust_focus_meters` rejects a single outlier spike pixel.
        let mut noisy = DepthMap::from_meters(21, 21, vec![2.0f32; 21 * 21], 100.0, FocalSource::Exif, "Test", 0.1);
        noisy.meters[10 * 21 + 10] = 50.0; // Single hot outlier right under reticle center!
        let robust = noisy.sample_robust_focus_meters(0.5, 0.5);
        assert!((robust - 2.0).abs() < 1e-4, "median filter should reject spike, got {robust}");

        // Verify `depth_map_from_embedded` upsamples an auxiliary LiDAR/Portrait plane cleanly.
        let mut low_meters = vec![0.0f32; 30 * 22];
        for y in 0..22 {
            for x in 0..30 {
                low_meters[y * 30 + x] = if x < 15 { 1.2 } else { 4.8 };
            }
        }
        let embedded = eriscamera_image::EmbeddedDepthData {
            width: 30,
            height: 22,
            meters: low_meters,
            is_direct_depth: true,
            label: "Embedded Depth (LiDAR)".to_string(),
        };
        let emb_map = depth_map_from_embedded(&embedded, &img, Some(105.0), true).unwrap();
        assert_eq!((emb_map.width, emb_map.height), (120, 90));
        assert_eq!(emb_map.backend_name, "Embedded Depth (LiDAR)");
        assert!(emb_map.sample_meters(0.15, 0.5) < 1.8);
        assert!(emb_map.sample_meters(0.85, 0.5) > 4.0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn coreml_estimator_is_send_and_reports_missing_model() {
        fn assert_send<T: Send>() {}
        assert_send::<CoreMlDepthPro2>();

        let root = unique_temp_dir("coreml-missing");
        let reg = ModelRegistry::new(&root);
        let mut estimator = CoreMlDepthPro2::new(reg, DepthModelVariant::Small);
        assert_eq!(estimator.name(), "Depth Pro 2 (S · Core ML)");

        let img = LinearRgbImage::zeros(64, 48, ColorSpace::LinearSrgb);
        let err = estimator.estimate(&img, &DepthRequest::default()).unwrap_err();
        assert!(matches!(err, DepthError::ModelNotInstalled(_)), "unexpected error: {err:?}");
    }
}
