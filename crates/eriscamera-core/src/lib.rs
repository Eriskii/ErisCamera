//! Platform-neutral session state, configuration, PSF disk cache, and engine orchestration for
//! ErisCamera (shared by macOS native GUI, CLI, and future Android JNI).

pub mod banner;
pub mod config;
pub mod engine;
pub mod error;
pub mod psf_cache;
pub mod session;

pub use banner::{
    BANNER_BG_RGBA, BannerSpec, banner_diagram_sizes, compose_lens_banner_rgba8, prepend_banner_linear,
    prepend_banner_rgba8, recommended_banner_height, render_lens_and_film_banner_rgba8, render_lens_banner_rgba8,
};
pub use config::{
    AppConfig, CONFIG_VERSION, DATA_DIR_ENV, app_support_dir, custom_films_dir, custom_lenses_dir, psf_cache_dir,
};
pub use engine::{
    ErisCameraEngine, estimate_depth_for_image, estimate_depth_for_image_with_embedded, next_photo_id, psf_config_for,
    psf_config_for_with_materials,
};
pub use error::CoreError;
pub use psf_cache::{PsfAtlasCache, quantize_f_stop, quantize_focus_distance_m};
pub use session::{DepthEngineChoice, FocusPoint, MAX_FOCUS_POINTS, PhotoSession};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use eriscamera_depth::{DepthMap, DepthModelVariant, DistanceMapping, FocalSource, ModelRegistry};
    use eriscamera_optics::{PerspectiveMode, PsfAtlasConfig, einstein_grav_50, zeiss_planar_50};

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("eriscamera-core-test-{label}-{nanos}"))
    }

    #[test]
    fn config_round_trip_toml() {
        let dir = unique_temp_dir("config");
        let path = dir.join("config.toml");
        let cfg = AppConfig {
            default_lens_id: Some("helios-44-2-58".into()),
            default_aperture: 2.0,
            distance_mapping: DistanceMapping::RealDist,
            depth_model: DepthModelVariant::Large,
            ..AppConfig::default()
        };
        cfg.save_to(&path).unwrap();

        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded.config_version, CONFIG_VERSION);
        assert_eq!(loaded.preview_max_dim, 6144);
        assert_eq!(loaded.default_lens_id.as_deref(), Some("helios-44-2-58"));
        assert!((loaded.default_aperture - 2.0).abs() < 1e-4);
        assert_eq!(loaded.distance_mapping, DistanceMapping::RealDist);
        assert_eq!(loaded.depth_model, DepthModelVariant::Large);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_migrates_unversioned_legacy_v1_and_persists_to_disk() {
        let dir = unique_temp_dir("config-migrate-v1");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");

        let legacy_v1_toml = r#"
default_lens_id = "helios-44-2-58"
default_aperture = 2.0
distance_mapping = "RealDist"
depth_model = "base"
depth_resolution = "R854x480"
preview_max_dim = 1600
output_color_space = "LinearDisplayP3"
sdr_highlight_expansion = 1.0

[character]
vignetting_strength = 0.85
distortion_strength = 0.65
veiling_glare_strength = 0.75
highlight_rolloff = 0.85
tonemap_curve = "AgX"
grain_strength = 0.15
grain_size = 1.2
micro_contrast_strength = 0.5
exposure_ev = 0.0
bokeh_quality = "Interactive"
"#;
        std::fs::write(&path, legacy_v1_toml).unwrap();

        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded.config_version, CONFIG_VERSION);
        assert_eq!(loaded.preview_max_dim, 6144);
        assert!((loaded.sdr_highlight_expansion - 0.0).abs() < 1e-6);
        assert_eq!(loaded.character, eriscamera_render::OpticalCharacterParams::default());
        assert_eq!(loaded.character.tonemap_curve, eriscamera_image::ToneMapCurve::Natural);
        // Preserved user preferences must stay intact.
        assert_eq!(loaded.default_lens_id.as_deref(), Some("helios-44-2-58"));
        assert!((loaded.default_aperture - 2.0).abs() < 1e-4);
        assert_eq!(loaded.distance_mapping, DistanceMapping::RealDist);

        // Verify the migrated v3 config was immediately persisted to disk.
        let disk_text = std::fs::read_to_string(&path).unwrap();
        assert!(disk_text.contains(&format!("config_version = {CONFIG_VERSION}")), "disk_text:\n{disk_text}");
        assert!(disk_text.contains("preview_max_dim = 6144"), "disk_text:\n{disk_text}");
        assert!(disk_text.contains("tonemap_curve = \"Natural\""), "disk_text:\n{disk_text}");
        let reloaded: AppConfig = toml::from_str(&disk_text).unwrap();
        assert_eq!(reloaded.config_version, CONFIG_VERSION);
        assert_eq!(reloaded.preview_max_dim, 6144);
        assert!((reloaded.sdr_highlight_expansion - 0.0).abs() < 1e-6);
        assert_eq!(reloaded.character, eriscamera_render::OpticalCharacterParams::default());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_migrates_stale_v2_to_v3_and_persists_to_disk() {
        let dir = unique_temp_dir("config-migrate-v2");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");

        let stale_v2_toml = r#"
config_version = 2
default_lens_id = "zeiss-planar-50"
default_aperture = 1.4
distance_mapping = "EquivMag"
depth_model = "large"
depth_resolution = "R854x480"
preview_max_dim = 1600
output_color_space = "LinearDisplayP3"
sdr_highlight_expansion = 1.0

[character]
vignetting_strength = 0.85
distortion_strength = 0.65
veiling_glare_strength = 0.75
highlight_rolloff = 0.85
tonemap_curve = "AgX"
grain_strength = 0.15
grain_size = 1.2
micro_contrast_strength = 0.5
exposure_ev = 0.0
bokeh_quality = "Interactive"
"#;
        std::fs::write(&path, stale_v2_toml).unwrap();

        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded.config_version, CONFIG_VERSION);
        assert_eq!(loaded.preview_max_dim, 6144);
        assert!((loaded.sdr_highlight_expansion - 0.0).abs() < 1e-6);
        assert_eq!(loaded.character, eriscamera_render::OpticalCharacterParams::default());
        assert_eq!(loaded.depth_model, DepthModelVariant::Large);

        // Verify disk persistence updated stale v2 to v3 cleanly.
        let disk_text = std::fs::read_to_string(&path).unwrap();
        let reloaded: AppConfig = toml::from_str(&disk_text).unwrap();
        assert_eq!(reloaded.config_version, CONFIG_VERSION);
        assert_eq!(reloaded.preview_max_dim, 6144);
        assert!((reloaded.sdr_highlight_expansion - 0.0).abs() < 1e-6);
        assert_eq!(reloaded.character, eriscamera_render::OpticalCharacterParams::default());

        // Subsequent edits at current CONFIG_VERSION must NOT be clobbered on reload.
        let mut custom = reloaded;
        custom.preview_max_dim = 8192;
        custom.sdr_highlight_expansion = 0.4;
        custom.character.tonemap_curve = eriscamera_image::ToneMapCurve::AgX;
        custom.save_to(&path).unwrap();

        let kept = AppConfig::load_from(&path);
        assert_eq!(kept.config_version, CONFIG_VERSION);
        assert_eq!(kept.preview_max_dim, 8192);
        assert!((kept.sdr_highlight_expansion - 0.4).abs() < 1e-6);
        assert_eq!(kept.character.tonemap_curve, eriscamera_image::ToneMapCurve::AgX);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn psf_cache_hits_ram_and_persists_to_disk() {
        let dir = unique_temp_dir("psf-cache");
        let lens = zeiss_planar_50();
        let cfg = PsfAtlasConfig {
            kernel_size: 17,
            num_fields: 4,
            num_defocus: 5,
            rays_per_wavelength: 256,
            ..PsfAtlasConfig::default()
        };

        let mut cache1 = PsfAtlasCache::new(Some(dir.clone()));
        let a1 = cache1.get_or_build(&lens, 1.4, 1.33, &cfg);
        assert_eq!(cache1.memory_len(), 1);
        // Nearby focus distance within same 0.15 D diopter bucket hits RAM cache directly.
        let a2 = cache1.get_or_build(&lens, 1.4, 1.35, &cfg);
        assert!(std::sync::Arc::ptr_eq(&a1, &a2));

        // Fresh cache loads directly from disk.
        let mut cache2 = PsfAtlasCache::new(Some(dir.clone()));
        let a3 = cache2.get_or_build(&lens, 1.4, 1.33, &cfg);
        assert_eq!(a1.cache_key(), a3.cache_key());
        assert_eq!(a1.slices.len(), a3.slices.len());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_test_session(engine: &ErisCameraEngine, w: u32, h: u32) -> PhotoSession {
        let mut img = eriscamera_image::LinearRgbImage::zeros(w, h, eriscamera_image::ColorSpace::LinearSrgb);
        let mut meters = vec![5.0_f32; (w as usize) * (h as usize)];
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                img.set(x, y, [0.2 + 0.3 * u, 0.25, 0.2 + 0.3 * v]);
                let d = if v >= 0.70 {
                    0.55
                } else if (0.35..=0.65).contains(&u) && (0.35..=0.65).contains(&v) {
                    1.20
                } else {
                    5.0
                };
                meters[(y * w + x) as usize] = d;
            }
        }
        let metadata = eriscamera_image::PhotoMetadata {
            width: w,
            height: h,
            focal_length_mm: Some(50.0),
            focal_length_35mm_equiv: Some(50.0),
            f_number: Some(1.4),
            exposure_time_s: Some(1.0 / 125.0),
            iso: Some(100),
            camera_make: None,
            camera_model: None,
            lens_model: None,
            orientation: eriscamera_image::Orientation::Normal,
            is_raw: false,
            format_label: "JPEG".to_string(),
            ..eriscamera_image::PhotoMetadata::default()
        };
        let photo = eriscamera_image::DecodedPhoto { image: img, metadata, embedded_depth: None };
        let depth = DepthMap::from_meters(w, h, meters, w as f32, FocalSource::Exif, "TestDepth", 0.1);
        PhotoSession::new(next_photo_id(), None, "test.jpg".to_string(), photo, depth, false, &engine.config)
    }

    #[test]
    fn photo_session_lens_switching_and_focus_rack() {
        let dir = unique_temp_dir("session");
        let engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        );
        assert_eq!(engine.lenses().len(), 17);

        let mut session = make_test_session(&engine, 320, 214);
        assert!(!session.using_fallback_depth);
        assert!((session.focus_distance_m - 1.20).abs() < 0.05);
        assert_eq!(session.header_title(), "PLANAR 50 · f/1.4");

        // Switch to Helios 58 f/2 -> aperture automatically clamps from f/1.4 to f/2.0!
        assert!(session.select_lens(Some("helios-44-2-58")));
        assert!((session.f_stop - 2.0).abs() < 1e-4);
        assert_eq!(session.header_title(), "HELIOS 58 · f/2.0");

        // Rack focus onto foreground (~0.55m) & background (~5.0m).
        let fg_m = session.set_focus_uv(0.22, 0.80);
        assert!((0.45..=0.65).contains(&fg_m), "fg_m={fg_m}");
        let bg_m = session.set_focus_uv(0.85, 0.20);
        assert!(bg_m >= 4.5, "bg_m={bg_m}");

        // Bypass mode.
        assert!(session.select_lens(None));
        assert_eq!(session.header_title(), "BYPASS · NATIVE");
        let params = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!(params.bypass_lens);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multifocus_points_crud_depth_refresh_and_render_params() {
        let dir = unique_temp_dir("multifocus");
        let engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        );
        let mut session = make_test_session(&engine, 320, 214);
        assert_eq!(session.all_focus_points().len(), 1);
        assert!(
            session
                .build_render_params(eriscamera_render::BokehQuality::Interactive)
                .extra_focus_distances_m
                .is_empty()
        );

        // Add background focus point & midground focus point.
        let idx_bg = session.add_focus_point(0.85, 0.20);
        let idx_mid = session.add_focus_point(0.50, 0.50);
        assert_eq!(idx_bg, 1);
        assert_eq!(idx_mid, 2);
        assert_eq!(session.all_focus_points().len(), 3);
        assert!(session.all_focus_points()[1].distance_m >= 4.5);
        assert!((1.10..=1.28).contains(&session.all_focus_points()[2].distance_m));

        // RenderParams populates extra_focus_distances_m from extra_focus_points.
        let params = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert_eq!(params.extra_focus_distances_m.len(), 2);
        assert!((params.extra_focus_distances_m[0] - session.extra_focus_points[0].distance_m).abs() < 1e-6);
        assert!((params.extra_focus_distances_m[1] - session.extra_focus_points[1].distance_m).abs() < 1e-6);

        // Move focus point 1 onto foreground and point 0 onto background.
        let moved_fg = session.set_focus_point_uv(1, 0.22, 0.80);
        assert!((0.45..=0.70).contains(&moved_fg));
        let moved_primary = session.set_focus_point_uv(0, 0.85, 0.20);
        assert!(moved_primary >= 4.5);

        // Replacing depth map refreshes ALL focus points (primary + extras).
        let flat_depth =
            DepthMap::from_meters(320, 214, vec![3.25_f32; 320 * 214], 450.0, FocalSource::Exif, "Flat325", 0.0);
        session.update_depth(flat_depth, false);
        assert!((session.focus_distance_m - 3.25).abs() < 1e-4);
        for pt in &session.extra_focus_points {
            assert!((pt.distance_m - 3.25).abs() < 1e-4);
        }

        // Remove primary (idx 0) promotes extra[0] cleanly; remove extra; cannot remove sole remaining point.
        assert!(session.remove_focus_point(0));
        assert_eq!(session.all_focus_points().len(), 2);
        assert!(session.remove_focus_point(1));
        assert_eq!(session.all_focus_points().len(), 1);
        assert!(!session.remove_focus_point(0));

        // Cap at MAX_FOCUS_POINTS (16 total) and verify clear_extra_focus_points.
        for k in 0..20 {
            session.add_focus_point((k as f32) / 20.0, 0.5);
        }
        assert_eq!(session.all_focus_points().len(), MAX_FOCUS_POINTS);
        session.clear_extra_focus_points();
        assert_eq!(session.all_focus_points().len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unconstrained_fstop_live_lens_override_and_cache_invalidation() {
        let dir = unique_temp_dir("unconstrained-live");
        let psf_dir = dir.join("psf");
        let mut engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(psf_dir.clone())),
        );
        assert!(!engine.config.advanced_mode);
        let mut session = make_test_session(&engine, 320, 214);

        // Physically constrained by default: f/0.15 clamps to Zeiss Planar's f/1.4.
        session.set_f_stop(0.15);
        assert!((session.f_stop - 1.4).abs() < 1e-4);

        // Unlock unconstrained aperture: f/0.15 passes through end-to-end into RenderParams & PSF atlas!
        session.unconstrained_aperture = true;
        session.set_f_stop(0.15);
        assert!((session.f_stop - 0.15).abs() < 1e-4);
        assert_eq!(session.header_title(), "PLANAR 50 · f/0.15");

        let params_f015 = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!((params_f015.f_stop - 0.15).abs() < 1e-4);

        // Live lens override + aberrations + perspective override propagate to RenderParams and bust PSF cache!
        let mut edited = zeiss_planar_50();
        edited.aberrations.field_curvature = 0.75;
        edited.aberrations.lateral_ca = -0.55;
        edited.perspective_mode = PerspectiveMode::Hypercentric;
        edited.hypercentric_strength = 0.68;
        session.select_lens_prescription(edited.clone());

        let params_edited = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!((params_edited.field_curvature - 0.75).abs() < 1e-4);
        assert!((params_edited.lateral_ca - (-0.55)).abs() < 1e-4);
        assert!((params_edited.perspective_warp - 0.68).abs() < 1e-4);

        // Live perspective_warp_override supersedes lens default.
        session.perspective_warp_override = Some(-0.42);
        let params_pw = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!((params_pw.perspective_warp - (-0.42)).abs() < 1e-4);

        // Live RAM-only atlas builds fast without cluttering disk, and mutating spherical aberration busts cache!
        let live_a = engine.atlas_for_session_live(&session, true).expect("live atlas A");
        assert!((live_a.f_stop - 0.15).abs() < 1e-3);
        assert!(!psf_dir.exists() || std::fs::read_dir(&psf_dir).unwrap().count() == 0);

        edited.aberrations.spherical = 1.1;
        session.select_lens_prescription(edited);
        let live_b = engine.atlas_for_session_live(&session, true).expect("live atlas B");
        assert_ne!(live_a.cache_key(), live_b.cache_key());
        assert_ne!(live_a.geometry_hash, live_b.geometry_hash);

        // Switching back to a built-in catalog lens clears active_lens_override cleanly.
        assert!(session.select_lens(Some("einstein-grav-50")));
        assert!(session.active_lens_override.is_none());
        let p_ein = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert_eq!(p_ein.field_warp_kind, 1);
        assert!((p_ein.field_warp_strength - 1.8).abs() < 1e-4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_erislens_save_load_import_export_and_delete_roundtrip() {
        let dir = unique_temp_dir("custom-lenses");
        let custom_dir = dir.join("lenses");
        let export_path = dir.join("exported_custom.erislens");

        let mut engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        )
        .with_custom_lenses_dir(custom_dir.clone());

        assert_eq!(engine.lenses().len(), 17);
        assert_eq!(engine.exotic_lenses().len(), 9);
        assert_eq!(engine.custom_lenses().len(), 0);
        assert_eq!(engine.all_lenses().len(), 26);

        // Create and save a custom experimental lens.
        let mut custom = einstein_grav_50();
        custom.id = "lab-gravity-custom".to_string();
        custom.short_name = "GRAV CUSTOM".to_string();
        custom.full_name = "Custom Einstein Gravity Lab 50mm".to_string();
        custom.aberrations.field_curvature = 0.65;
        custom.allow_unconstrained_aperture = true;

        let saved_path = engine.save_custom_lens(custom.clone()).expect("save custom lens");
        assert!(saved_path.exists());
        assert_eq!(engine.custom_lenses().len(), 1);
        assert_eq!(engine.all_lenses().len(), 27);
        assert_eq!(engine.find_any_lens("lab-gravity-custom").unwrap().short_name, "GRAV CUSTOM");

        // Verify custom lenses auto-load cleanly on a fresh engine instance pointing to custom_dir!
        let reloaded_engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        )
        .with_custom_lenses_dir(custom_dir.clone());
        assert_eq!(reloaded_engine.custom_lenses().len(), 1);
        let loaded_lens = reloaded_engine.find_any_lens("lab-gravity-custom").expect("auto-loaded custom lens");
        assert!((loaded_lens.aberrations.field_curvature - 0.65).abs() < 1e-6);
        assert!(loaded_lens.allow_unconstrained_aperture);

        // Export to external file, delete from library, then re-import!
        engine.export_lens_file(&loaded_lens, &export_path).expect("export .erislens");
        assert!(export_path.exists());

        assert!(engine.delete_custom_lens("lab-gravity-custom").expect("delete custom lens"));
        assert_eq!(engine.custom_lenses().len(), 0);
        assert!(!saved_path.exists());
        assert!(engine.find_any_lens("lab-gravity-custom").is_none());
        assert!(!engine.delete_custom_lens("lab-gravity-custom").expect("delete absent lens"));

        let imported = engine.import_lens_file(&export_path).expect("import .erislens");
        assert_eq!(imported.id, "lab-gravity-custom");
        assert_eq!(engine.custom_lenses().len(), 1);
        assert!(saved_path.exists());

        // Verify saved custom override of a built-in lens id wins in find_any_lens().
        let mut planar_override = zeiss_planar_50();
        planar_override.short_name = "PLANAR MOD".to_string();
        engine.save_custom_lens(planar_override).expect("save built-in override");
        assert_eq!(engine.find_any_lens("zeiss-planar-50").unwrap().short_name, "PLANAR MOD");

        // Verify v3 config without `advanced_mode` or `realistic_materials` deserializes cleanly.
        let cfg_path = dir.join("config_v3.toml");
        std::fs::write(&cfg_path, "config_version = 3\ndefault_aperture = 2.0\n").unwrap();
        let loaded_cfg = AppConfig::load_from(&cfg_path);
        assert!(!loaded_cfg.advanced_mode);
        assert!(loaded_cfg.realistic_materials);
        assert!((loaded_cfg.default_aperture - 2.0).abs() < 1e-4);

        // Verify legacy RenderParams missing Optical Lab fields deserializes with neutral defaults.
        let legacy_rp: eriscamera_render::RenderParams = toml::from_str("").expect("deserialize legacy RenderParams");
        assert!(legacy_rp.realistic_materials);
        assert!(legacy_rp.extra_focus_distances_m.is_empty());
        assert_eq!(legacy_rp.field_warp_center, [0.5, 0.5]);
        assert!((legacy_rp.field_warp_softening - 0.12).abs() < 1e-6);
        assert!((legacy_rp.field_warp_spin - 0.0).abs() < 1e-6);
        assert!((legacy_rp.field_warp_charge - 0.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn realistic_materials_toggle_and_black_hole_presets_propagate_end_to_end() {
        let dir = unique_temp_dir("realistic-mat-and-bh");
        let mut engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        );
        assert!(engine.config.realistic_materials);

        let mut session = make_test_session(&engine, 160, 108);
        assert!(session.realistic_materials);
        assert!(session.build_render_params(eriscamera_render::BokehQuality::Interactive).realistic_materials);

        // Toggling realistic_materials off updates RenderParams, persists across lens switches, and builds a distinct PSF atlas!
        session.set_realistic_materials(false);
        assert!(!session.realistic_materials);
        assert!(!session.build_render_params(eriscamera_render::BokehQuality::Interactive).realistic_materials);

        assert!(session.select_lens(Some("kerr-spin-50")));
        assert!(!session.realistic_materials, "lens switch must preserve realistic_materials");
        let p_kerr = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!(!p_kerr.realistic_materials);
        assert_eq!(p_kerr.field_warp_kind, 6);
        assert!((p_kerr.field_warp_spin - 0.95).abs() < 1e-4);
        assert!((p_kerr.field_warp_charge - 0.0).abs() < 1e-4);

        assert!(session.select_lens(Some("reissner-charged-50")));
        let p_rn = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert_eq!(p_rn.field_warp_kind, 7);
        assert!((p_rn.field_warp_spin - 0.0).abs() < 1e-4);
        assert!((p_rn.field_warp_charge - 0.92).abs() < 1e-4);

        assert!(session.select_lens(Some("singulux-50")));
        let p_sing = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert_eq!(p_sing.field_warp_kind, 0, "balanced 40-BH Singulux must not enable single-BH screen warp");

        // Verify realistic vs ideal PSF atlases produce distinct cache keys and material fields.
        let mut cheddar = zeiss_planar_50();
        for s in &mut cheddar.surfaces {
            if matches!(s.kind, eriscamera_optics::SurfaceKind::Refract { .. }) && !s.glass.is_air() {
                s.glass = eriscamera_optics::Glass::liquid_cheddar();
            }
        }
        session.select_lens_prescription(cheddar);
        session.set_realistic_materials(true);
        let atlas_real = engine.atlas_for_session_live(&session, true).expect("realistic cheddar atlas");
        assert!(atlas_real.realistic_materials);
        assert!(atlas_real.material_haze > 0.4, "haze={}", atlas_real.material_haze);
        assert!(atlas_real.material_blur_mm > 0.1, "blur_mm={}", atlas_real.material_blur_mm);
        assert!(atlas_real.material_tint_rgb[0] > atlas_real.material_tint_rgb[2] * 3.0);

        session.set_realistic_materials(false);
        let atlas_ideal = engine.atlas_for_session_live(&session, true).expect("ideal cheddar atlas");
        assert!(!atlas_ideal.realistic_materials);
        assert_ne!(atlas_real.cache_key(), atlas_ideal.cache_key());
        assert_eq!(atlas_ideal.material_tint_rgb, [1.0, 1.0, 1.0]);
        assert!((atlas_ideal.material_haze - 0.0).abs() < 1e-6);
        assert!((atlas_ideal.material_blur_mm - 0.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_wires_exif_subject_distance_native_blur_dng_opcodes_and_film_cache() {
        let dir = unique_temp_dir("exif-and-film");
        let mut engine = ErisCameraEngine::with_dirs(
            AppConfig::default(),
            ModelRegistry::new(dir.join("models")),
            PsfAtlasCache::new(Some(dir.join("psf"))),
        );
        assert_eq!(engine.films().len(), 16);

        let mut session = make_test_session(&engine, 160, 108);
        session.full_photo.metadata.native_lens_correction = Some(eriscamera_image::NativeLensCorrection {
            vignette_k: [0.35, 0.12, 0.0, 0.0, 0.0],
            vignette_center: [0.5, 0.5],
            distortion_k: [1.01, -0.04, 0.01, 0.0],
            estimated_corner_falloff: 0.32,
            source: "DNG OpcodeList".to_string(),
        });

        let p0 = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!((p0.source_f_number - 1.4).abs() < 1e-4);
        assert!((p0.source_crop_factor - 1.0).abs() < 1e-4);
        assert!(p0.subtract_native_blur);
        assert!(p0.compensate_taking_lens);
        assert!((p0.native_vignette_k[0] - 0.35).abs() < 1e-4);
        assert!((p0.native_distortion_k[1] - (-0.04)).abs() < 1e-4);
        assert!(!p0.film_enabled);

        // Selecting a film stock enables Pass 5, updates header & export metadata, and caches GPU package.
        assert!(session.select_film(Some("cinestill-800t")));
        assert_eq!(session.header_title(), "PLANAR 50 · f/1.4 · CINESTILL 800T");
        let p_film = session.build_render_params(eriscamera_render::BokehQuality::Interactive);
        assert!(p_film.film_enabled);
        let export_md = session.export_metadata();
        assert!(export_md.preserve_exif);
        assert!(export_md.emulated_lens_note.as_deref().unwrap().contains("CineStill 800T"));

        let pkg1 = engine.film_package_for_session(&session).expect("film pkg 1");
        let pkg2 = engine.film_package_for_session(&session).expect("film pkg 2");
        assert!(std::sync::Arc::ptr_eq(&pkg1, &pkg2));

        session.film_settings.push_pull_stops = 1.5;
        let pkg3 = engine.film_package_for_session(&session).expect("film pkg 3");
        assert!(!std::sync::Arc::ptr_eq(&pkg1, &pkg3));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
