//! Sequential polychromatic optical ray-tracer, classic lens catalog, spatially-varying PSF atlas
//! generator, and optical diagram renderer.

pub mod catalog;
pub mod diagram;
pub mod diagram3d;
pub mod error;
pub mod field;
pub mod glass;
pub mod import;
pub mod io;
pub mod mass;
pub mod prescription;
pub mod psf;
pub mod spectral;
pub mod surface;
pub mod trace;

pub use catalog::{
    all_catalog_lenses, apo_lanthar_50, builtin_lenses, canon_ef_135_f2l, canon_fd_55, coulomblux_50, einstein_grav_50,
    ergolux_50, exotic_lenses, find_lens, fromagelux_85, helios_44_2_58, hypercentric_35, kerr_spin_50,
    kodak_aero_ektar_178, leica_noctilux_50, leica_summilux_35, noct_nikkor_58, petzval_85, reissner_charged_50,
    schwarzschild_quad_50, singulux_50, super_takumar_50, trioplan_100, veselago_meta_50, zeiss_biogon_21,
    zeiss_distagon_28, zeiss_planar_50, zeiss_planar_50_f07, zeiss_planar_85, zeiss_sonnar_50,
};
pub use diagram::{
    render_mini_optics_card_rgba, render_mini_optics_card_rgba_with_bg, render_psf_gallery_png, render_ray_diagram_png,
};
pub use diagram3d::{Lens3dCamera, render_lens_3d_iso_rgba, render_lens_3d_png, render_lens_3d_rgba};
pub use error::OpticsError;
pub use field::{FieldKind, OpticalField};
pub use glass::{Glass, LAMBDA_C_NM, LAMBDA_D_NM, LAMBDA_F_NM, LAMBDA_G_NM, MaterialOptics};
pub use import::{
    import_lens_from_bytes, import_lens_from_path, import_pbrt_dat, import_photonstophotos_txt, import_zemax_zmx,
    import_zemax_zmx_bytes, lookup_optical_glass,
};
pub use io::{ERISLENS_SCHEMA_VERSION, ErisLensFile};
pub use mass::{
    COULOMBS_PER_EXTREMAL_KG, KG_PER_SCHWARZSCHILD_MM, LensMassEstimate, estimate_lens_mass, glass_density_g_per_cm3,
};
pub use prescription::{
    AberrationOverrides, FULL_FRAME_HALF_DIAG_MM, LensCategory, LensCharacter, LensPrescription, ParaxialAnalysis,
    PerspectiveMode,
};
pub use psf::{
    LensPsfAtlas, MaterialOpticalResponse, PSF_ATLAS_VERSION, PsfAtlasConfig, PsfSlice, generate_psf_atlas,
    measure_lens_material_response, recommended_max_defocus_diopters, trace_single_psf, trace_single_psf_diopters,
};
pub use spectral::{SpectralTarget, WAVELENGTHS_NM, luminance, spectral_weights};
pub use surface::{AsphereTerms, IrisShape, OpticalSurface, SurfaceKind};
pub use trace::{
    FastRayHit, MaterialRayHit, PreparedLens, Ray3, RayHit, distortion_curve, on_axis_rms_spot_mm, trace_ray,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn min_surface_edge_clearance(lens: &LensPrescription) -> (f64, usize) {
        let z_pos = lens.surface_z_positions();
        let mut min_clear = f64::INFINITY;
        let mut worst_idx = 0;
        for i in 0..lens.surfaces.len().saturating_sub(1) {
            let s0 = &lens.surfaces[i];
            let s1 = &lens.surfaces[i + 1];
            // Co-located open-air optical fields deliberately share the same z_start (thickness == 0).
            if matches!(s0.kind, SurfaceKind::Field(_))
                && matches!(s1.kind, SurfaceKind::Field(_))
                && s0.thickness_mm <= 1e-6
            {
                continue;
            }
            let r_max = s0.semi_diameter_mm.min(s1.semi_diameter_mm);
            for k in 0..=32 {
                let r = r_max * (k as f64 / 32.0);
                let z0 = z_pos[i] + s0.kind.sag(r).expect("valid sag on front surface");
                let z1 = z_pos[i + 1] + s1.kind.sag(r).expect("valid sag on rear surface");
                let gap = z1 - z0;
                if gap < min_clear {
                    min_clear = gap;
                    worst_idx = i;
                }
            }
        }
        (min_clear, worst_idx)
    }

    #[test]
    fn catalog_lookup_and_all_five_lenses_optically_verified() {
        let lenses = builtin_lenses();
        assert_eq!(lenses.len(), 17);
        for id in [
            "zeiss-planar-50",
            "leica-summilux-35",
            "helios-44-2-58",
            "zeiss-planar-85",
            "canon-fd-55",
            "kodak-aero-ektar-178",
            "super-takumar-50",
            "trioplan-100",
            "petzval-85",
            "zeiss-sonnar-50",
            "zeiss-biogon-21",
            "zeiss-planar-50-f07",
            "leica-noctilux-50",
            "noct-nikkor-58",
            "zeiss-distagon-28",
            "apo-lanthar-50",
            "canon-ef-135-f2l",
        ] {
            assert!(find_lens(id).is_some(), "missing lens {id}");
        }
        assert!(find_lens("aero-ektar").is_some());
        assert!(find_lens("takumar").is_some());
        assert!(find_lens("nonexistent-lens").is_none());

        for lens in &lenses {
            let p = lens.analyze_paraxial();
            let efl_err = ((p.efl_mm - lens.nominal_focal_mm) / lens.nominal_focal_mm).abs();
            assert!(
                efl_err < 0.015,
                "{}: EFL {:.3}mm differs from nominal {:.1}mm by {:.2}%",
                lens.id,
                p.efl_mm,
                lens.nominal_focal_mm,
                efl_err * 100.0
            );
            assert!(p.bfl_mm > 8.0, "{}: BFL {:.2}mm must be > 8mm", lens.id, p.bfl_mm);
            assert!(p.entrance_pupil_z_mm > 0.0, "{}: EP_z must be inside lens", lens.id);
            assert!(p.exit_pupil_radius_mm > 2.0, "{}: XP_r must be positive", lens.id);

            // Verify stop clear aperture accommodates true full-open f-number.
            let stop_idx = lens.stop_index().expect("lens must have aperture stop");
            assert!(
                lens.surfaces[stop_idx].semi_diameter_mm >= p.stop_radius_full_mm,
                "{}: stop semi_diameter {:.2} < full-open stop radius {:.2}",
                lens.id,
                lens.surfaces[stop_idx].semi_diameter_mm,
                p.stop_radius_full_mm
            );

            // Verify true full-open marginal ray at 96% of entrance pupil passes cleanly on axis.
            let sensor_inf = lens.sensor_z_mm(f64::INFINITY);
            let marginal = Ray3::new([0.0, p.entrance_pupil_radius_mm * 0.96, -50.0], [0.0, 0.0, 1.0]);
            let hit = trace_ray(lens, marginal, LAMBDA_D_NM, p.stop_radius_full_mm, 1.0, sensor_inf);
            if hit.is_none() {
                let mut open_lens = lens.clone();
                for s in &mut open_lens.surfaces {
                    s.semi_diameter_mm = 60.0;
                }
                let open_hit = trace_ray(&open_lens, marginal, LAMBDA_D_NM, 60.0, 1.0, sensor_inf);
                panic!(
                    "{}: on-axis marginal ray at 96% EP ({:.2}mm) clipped! open_hit={:?}",
                    lens.id,
                    p.entrance_pupil_radius_mm * 0.96,
                    open_hit.map(|h| h
                        .path
                        .iter()
                        .skip(1)
                        .take(lens.surfaces.len())
                        .map(|pt| pt[1])
                        .collect::<Vec<_>>())
                );
            }

            // Verify zero overlapping glass elements or air spaces across the full clear aperture.
            let (min_edge, worst_s) = min_surface_edge_clearance(lens);
            assert!(min_edge > 0.25, "{}: surface clearance {:.3}mm too small at surface {worst_s}", lens.id, min_edge);

            // Verify finite focus at 2.0m moves sensor plane back (+z) relative to infinity.
            let shift_inf = lens.focus_shift_mm(f64::INFINITY);
            let shift_2m = lens.focus_shift_mm(2.0);
            let min_shift = (lens.nominal_focal_mm * lens.nominal_focal_mm / 2400.0).min(0.30);
            assert!(
                shift_2m > shift_inf + min_shift,
                "{}: finite 2m focus shift ({shift_2m:.3}) should exceed infinity ({shift_inf:.3}) by >= {min_shift:.3}",
                lens.id
            );

            // Verify crisp on-axis RMS spot at infinity and 2.0m, sharpening when stopped down.
            let stopped_f = (lens.max_aperture * 2.0).max(4.0);
            let rms_inf_um = on_axis_rms_spot_mm(lens, lens.max_aperture, f64::INFINITY, LAMBDA_D_NM) * 1000.0;
            let rms_2m_um = on_axis_rms_spot_mm(lens, lens.max_aperture, 2.0, LAMBDA_D_NM) * 1000.0;
            let rms_stopped_um = on_axis_rms_spot_mm(lens, stopped_f, f64::INFINITY, LAMBDA_D_NM) * 1000.0;
            let max_rms_um = match lens.id.as_str() {
                "trioplan-100" => 75.0,
                "zeiss-planar-50-f07" => 55.0,
                _ => 32.0,
            };
            let max_rms_2m_um = if lens.id == "zeiss-planar-50-f07" { 120.0 } else { max_rms_um + 10.0 };
            assert!(rms_inf_um < max_rms_um, "{}: wide-open inf RMS {rms_inf_um:.1}um too large", lens.id);
            assert!(rms_2m_um < max_rms_2m_um, "{}: wide-open 2m RMS {rms_2m_um:.1}um too large", lens.id);
            assert!(
                rms_stopped_um < rms_inf_um,
                "{}: stopping down to f/{stopped_f:.1} ({rms_stopped_um:.1}um) should sharpen RMS spot ({rms_inf_um:.1}um)",
                lens.id
            );

            // Verify realistic distortion (< 3.5% at full-frame corner).
            let dist = distortion_curve(lens, f64::INFINITY, 6);
            assert!((dist[0]).abs() < 1e-6);
            for &d in &dist {
                assert!(d.is_finite() && d.abs() < 0.035, "{}: excessive distortion {d}", lens.id);
            }
        }
    }

    #[test]
    fn psf_atlas_physics_vignetting_and_postcard_roundtrip() {
        let cfg = PsfAtlasConfig {
            kernel_size: 33,
            num_fields: 6,
            num_defocus: 7,
            rays_per_wavelength: 1024,
            spectral_target: SpectralTarget::LinearDisplayP3,
            realistic_materials: true,
        };

        for lens in builtin_lenses() {
            let atlas = generate_psf_atlas(&lens, lens.max_aperture, 2.0, &cfg);
            assert_eq!(atlas.version, PSF_ATLAS_VERSION);
            assert_eq!(atlas.slices.len(), cfg.num_fields * cfg.num_defocus);
            assert_eq!(atlas.vignetting_curve.len(), cfg.num_fields);
            assert_eq!(atlas.distortion_curve.len(), cfg.num_fields);

            // Symmetric defocus grid with exact 0.0 at center.
            let mid = cfg.num_defocus / 2;
            assert!((atlas.defocus_diopters[mid]).abs() < 1e-6);
            assert!(atlas.defocus_diopters[0] < 0.0);
            assert!(atlas.defocus_diopters[cfg.num_defocus - 1] > 0.0);

            // Vignetting starts at ~100% on axis and drops smoothly to realistic corner illumination wide open.
            assert!(atlas.vignetting_curve[0] > 0.98, "{}: on-axis transmittance", lens.id);
            let corner_t = *atlas.vignetting_curve.last().unwrap();
            assert!(
                (0.20..=0.80).contains(&corner_t),
                "{}: wide-open corner transmittance {:.1}% outside realistic 20-80% band",
                lens.id,
                corner_t * 100.0
            );
            for pair in atlas.vignetting_curve.windows(2) {
                assert!(
                    pair[1] <= pair[0] + 0.025,
                    "{}: vignetting curve not monotonically decreasing: {:?}",
                    lens.id,
                    atlas.vignetting_curve
                );
            }

            // Stopping down significantly improves corner transmittance.
            let stopped_f = (lens.max_aperture * 2.0).max(4.0);
            let corner_stopped =
                trace_single_psf_diopters(&lens, stopped_f, 2.0, 0.0, 1.0, 25, 1024, SpectralTarget::LinearDisplayP3)
                    .transmittance;
            assert!(
                corner_stopped > corner_t + 0.08,
                "{}: f/{stopped_f:.1} corner ({:.1}%) should exceed wide-open ({:.1}%)",
                lens.id,
                corner_stopped * 100.0,
                corner_t * 100.0
            );

            // Every slice has positive finite non-NaN entries with exact per-channel white balance
            // (sum_r == sum_g == sum_b == 1.0) and total luminance 1.0.
            for slice in &atlas.slices {
                assert_eq!(slice.rgb.len(), (cfg.kernel_size * cfg.kernel_size) as usize);
                assert!(slice.half_extent_mm.is_finite() && slice.half_extent_mm >= 0.008);
                assert!(slice.transmittance.is_finite() && (0.0..=1.0).contains(&slice.transmittance));
                let mut lum_sum = 0.0_f64;
                let mut ch_sum = [0.0_f64; 3];
                for px in &slice.rgb {
                    for (c, &v) in px.iter().enumerate() {
                        assert!(v.is_finite() && v >= 0.0, "{}: invalid pixel {v}", lens.id);
                        ch_sum[c] += v as f64;
                    }
                    lum_sum += luminance(*px, cfg.spectral_target) as f64;
                }
                assert!((lum_sum - 1.0).abs() < 1e-3, "{}: slice luminance sum = {lum_sum}", lens.id);
                for (c, &s) in ch_sum.iter().enumerate() {
                    assert!(
                        (s - 1.0).abs() < 1e-3,
                        "{}: slice channel {c} sum = {s} (field={}, defocus={})",
                        lens.id,
                        slice.field_h,
                        slice.defocus_diopters
                    );
                }
            }

            // Defocused bokeh disc must be substantially larger than in-focus center spot.
            let center_infocus = atlas.slice(0, mid);
            let center_front = atlas.slice(0, 0);
            let center_back = atlas.slice(0, cfg.num_defocus - 1);
            let min_ratio = if lens.nominal_focal_mm <= 25.0 && lens.max_aperture >= 4.0 { 1.25 } else { 2.0 };
            assert!(
                center_front.half_extent_mm > center_infocus.half_extent_mm * min_ratio,
                "{}: front {} <= infocus {} * {min_ratio}",
                lens.id,
                center_front.half_extent_mm,
                center_infocus.half_extent_mm
            );
            assert!(
                center_back.half_extent_mm > center_infocus.half_extent_mm * min_ratio,
                "{}: back {} <= infocus {} * {min_ratio}",
                lens.id,
                center_back.half_extent_mm,
                center_infocus.half_extent_mm
            );
        }

        // Cache key determinism & postcard binary round-trip on Zeiss Planar 50.
        let planar = zeiss_planar_50();
        let atlas = generate_psf_atlas(&planar, 1.4, 2.0, &cfg);
        let key_method = atlas.cache_key();
        let key_static = LensPsfAtlas::compute_cache_key_for_lens(&planar, 1.4, 2.0, &cfg);
        assert_eq!(key_method, key_static);
        assert_eq!(key_method.len(), 64);
        assert_ne!(key_method, LensPsfAtlas::compute_cache_key_for_lens(&planar, 2.8, 2.0, &cfg));
        let mut modified = planar.clone();
        modified.aberrations.spherical = 0.5;
        assert_ne!(key_method, LensPsfAtlas::compute_cache_key_for_lens(&modified, 1.4, 2.0, &cfg));

        let bytes = atlas.to_bytes().expect("postcard serialize");
        assert!(!bytes.is_empty());
        let decoded = LensPsfAtlas::from_bytes(&bytes).expect("postcard deserialize");
        assert_eq!(atlas, decoded);

        // Single arbitrary distance PSF helper works cleanly and conserves per-channel white balance.
        let single = trace_single_psf(&planar, 2.8, 2.0, 5.0, 0.5, 33, 1024, SpectralTarget::LinearSrgb);
        assert!(single.defocus_diopters > 0.0);
        assert_eq!(single.rgb.len(), 33 * 33);
        let mut single_ch = [0.0_f64; 3];
        for px in &single.rgb {
            for c in 0..3 {
                single_ch[c] += px[c] as f64;
            }
        }
        for (c, &s) in single_ch.iter().enumerate() {
            assert!((s - 1.0).abs() < 1e-3, "single slice channel {c} sum = {s}");
        }
        assert_eq!(PSF_ATLAS_VERSION, 5);
    }

    fn paraxial_bfl_at_wl(lens: &LensPrescription, wl_nm: f64) -> f64 {
        let n_surf = lens.surfaces.len();
        let mut y = 1.0_f64;
        let mut u = 0.0_f64;
        let mut n_prev = 1.0_f64;
        for (i, surf) in lens.surfaces.iter().enumerate() {
            let n_next = match surf.kind {
                SurfaceKind::Stop | SurfaceKind::Field(_) => n_prev,
                SurfaceKind::Refract { .. } => surf.glass.refractive_index(wl_nm),
            };
            let phi = (n_next - n_prev) * surf.kind.curvature();
            u = (n_prev * u - y * phi) / n_next;
            if i + 1 < n_surf {
                y += surf.thickness_mm * u;
            }
            n_prev = n_next;
        }
        -y / u
    }

    fn real_ray_best_focus_z(lens: &LensPrescription, f_stop: f64, focus_distance_m: f64, wl_nm: f64) -> f64 {
        let p = lens.analyze_paraxial();
        let z_inf = p.total_track_mm;
        let prep = PreparedLens::new(lens, &[wl_nm]);
        let clamped_f = f_stop.max(lens.max_aperture);
        let stop_r = p.stop_radius_full_mm * (lens.max_aperture / clamped_f);
        let open_frac = (stop_r / p.stop_radius_full_mm).clamp(0.0, 1.0);
        let r_ep = p.efl_mm.abs() / (2.0 * clamped_f);
        let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
        let obj_z = if is_inf { 0.0 } else { p.entrance_pupil_z_mm - focus_distance_m * 1000.0 };

        let zones = 24usize;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 0..zones {
            let frac = ((k as f64 + 0.5) / zones as f64).sqrt();
            let y_ep = frac * r_ep * 0.99;
            let ray = if is_inf {
                Ray3::new([0.0, y_ep, -50.0], [0.0, 0.0, 1.0])
            } else {
                Ray3::new([0.0, 0.0, obj_z], [0.0, y_ep, p.entrance_pupil_z_mm - obj_z])
            };
            if let Some(hit) = prep.trace_fast(ray, 0, stop_r, open_frac, z_inf) {
                let slope = hit.exit_dir[1] / hit.exit_dir[2];
                num += hit.sensor_xy[1] * slope;
                den += slope * slope;
            }
        }
        z_inf - num / den
    }

    fn chief_ray_sensor_y(lens: &LensPrescription, focus_distance_m: f64, field_h: f64, wl_nm: f64) -> f64 {
        let p = lens.analyze_paraxial();
        let sensor_z = lens.sensor_z_mm(focus_distance_m);
        let prep = PreparedLens::new(lens, &[wl_nm]);
        let field_tan = (field_h * lens.sensor_half_diag_mm) / p.efl_mm;
        let y_aim = trace::find_chief_ray_ep_y(&prep, &p, focus_distance_m, field_tan, 0);
        let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
        let ray = if is_inf {
            let z_start = -50.0;
            let y_start = y_aim + field_tan * (z_start - p.entrance_pupil_z_mm);
            Ray3::new([0.0, y_start, z_start], [0.0, field_tan, 1.0])
        } else {
            let d_mm = focus_distance_m * 1000.0;
            let obj_z = p.entrance_pupil_z_mm - d_mm;
            let obj_y = -d_mm * field_tan;
            Ray3::new([0.0, obj_y, obj_z], [0.0, y_aim - obj_y, d_mm])
        };
        prep.trace_fast(ray, 0, p.stop_radius_full_mm * 2.0, 1.0, sensor_z)
            .expect("chief ray must reach sensor")
            .sensor_xy[1]
    }

    #[test]
    fn all_five_lenses_achromatic_axial_and_lateral_color() {
        for lens in builtin_lenses() {
            let p = lens.analyze_paraxial();

            // 1. Paraxial primary C-to-F axial chromatic aberration: |z_F - z_C| / EFL < 0.0025.
            let parax_fc = paraxial_bfl_at_wl(&lens, LAMBDA_F_NM) - paraxial_bfl_at_wl(&lens, LAMBDA_C_NM);
            let parax_ratio = parax_fc.abs() / p.efl_mm;
            assert!(
                parax_ratio < 0.0025,
                "{}: paraxial |z_F - z_C|/EFL = {parax_ratio:.5} ({parax_fc:+.4}mm) exceeds 0.0025",
                lens.id
            );

            // 2. Real-ray wide-open primary C-to-F axial CA at infinity and 2.0m (allowing classic
            //    1932 Bertele Sonnar wide-open spherochromatism up to 0.006).
            let max_real_ratio = if lens.id == "zeiss-sonnar-50" { 0.006 } else { 0.0025 };
            for dist_m in [f64::INFINITY, 2.0] {
                let z_f = real_ray_best_focus_z(&lens, lens.max_aperture, dist_m, LAMBDA_F_NM);
                let z_c = real_ray_best_focus_z(&lens, lens.max_aperture, dist_m, LAMBDA_C_NM);
                let real_ratio = (z_f - z_c).abs() / p.efl_mm;
                assert!(
                    real_ratio < max_real_ratio,
                    "{}: real-ray ({dist_m}m) |z_F - z_C|/EFL = {real_ratio:.5} ({:+.4}mm) exceeds {max_real_ratio}",
                    lens.id,
                    z_f - z_c
                );
            }

            // 3. Tight lateral color: |y_480 - y_640| < 0.045 mm at h = 0.70 (inf and 2.0m)
            //    and |y_F - y_C| < 0.035 mm at h = 0.85 (inf).
            let max_lat_70 = if matches!(lens.id.as_str(), "petzval-85" | "trioplan-100") { 0.065 } else { 0.045 };
            for dist_m in [f64::INFINITY, 2.0] {
                let lat_480_640 =
                    chief_ray_sensor_y(&lens, dist_m, 0.70, 480.0) - chief_ray_sensor_y(&lens, dist_m, 0.70, 640.0);
                assert!(
                    lat_480_640.abs() < max_lat_70,
                    "{}: lateral |y_480 - y_640| at h=0.70 ({dist_m}m) = {:.4}mm exceeds {max_lat_70:.3}mm",
                    lens.id,
                    lat_480_640.abs()
                );
            }
            let max_lat_85 = if matches!(lens.id.as_str(), "petzval-85" | "trioplan-100") { 0.085 } else { 0.035 };
            let lat_fc_85 = chief_ray_sensor_y(&lens, f64::INFINITY, 0.85, LAMBDA_F_NM)
                - chief_ray_sensor_y(&lens, f64::INFINITY, 0.85, LAMBDA_C_NM);
            assert!(
                lat_fc_85.abs() < max_lat_85,
                "{}: lateral |y_F - y_C| at h=0.85 (inf) = {:.4}mm exceeds {max_lat_85:.3}mm",
                lens.id,
                lat_fc_85.abs()
            );
        }
    }

    #[test]
    fn diagram_and_gallery_renderers_produce_valid_pngs_and_rgba() {
        let planar = zeiss_planar_50();

        // 1. Optical cross-section PNG.
        let diagram_png = render_ray_diagram_png(&planar, 1.4, 960, 480).expect("render ray diagram");
        assert_eq!(&diagram_png[..8], b"\x89PNG\r\n\x1a\n");
        let decoder = png::Decoder::new(std::io::Cursor::new(&diagram_png));
        let reader = decoder.read_info().expect("decode ray diagram PNG header");
        assert_eq!(reader.info().width, 960);
        assert_eq!(reader.info().height, 480);

        // 2. Mini inspector RGBA card.
        let mini = render_mini_optics_card_rgba(&planar, 2.8, 240, 110);
        assert_eq!(mini.len(), 240 * 110 * 4);
        assert!(mini.iter().any(|&b| b > 40));

        // 3. Polychromatic PSF gallery contact sheet PNG.
        let gallery_png = render_psf_gallery_png(&planar, 2.0, &[1.4, 2.8]).expect("render PSF gallery");
        assert_eq!(&gallery_png[..8], b"\x89PNG\r\n\x1a\n");
        let g_dec = png::Decoder::new(std::io::Cursor::new(&gallery_png));
        let g_reader = g_dec.read_info().expect("decode PSF gallery PNG header");
        assert!(g_reader.info().width > 500);
        assert!(g_reader.info().height > 800);
    }

    #[test]
    fn all_optical_fields_curve_rays_in_open_air_and_render_diagrams() {
        let fields = [
            (OpticalField::gravitational_well(1.0, 2.0), LAMBDA_D_NM, 10.0),
            (OpticalField::kerr_black_hole(1.0, 2.0, 0.90, 0.0), LAMBDA_D_NM, 10.0),
            (OpticalField::charged_black_hole(1.0, 2.0, 0.90), LAMBDA_D_NM, 10.0),
            (OpticalField::kerr_newman_black_hole(1.0, 2.0, 0.60, 0.60, 0.0), LAMBDA_D_NM, 10.0),
            (OpticalField::radial_grin(4.0), LAMBDA_D_NM, 5.0),
            (OpticalField::vortex_twist(3.0, 2.5), LAMBDA_D_NM, 5.0),
            // Strength 1.5 bends 440 nm rays by ~57 deg over 18 mm (3.5 bends past 90 deg under exact eikonal (1 + u^2)).
            (OpticalField::chromatic_prism(1.5, 90.0), 440.0, 5.0),
            (OpticalField::acoustic_wave(3.0, 0.7), LAMBDA_D_NM, 5.0),
        ];

        for (field, wl_nm, launch_y) in fields {
            let mut lens = zeiss_planar_50();
            lens.id = format!("test-field-{:?}", field.kind);
            lens.surfaces = vec![OpticalSurface::field(field, 18.0, 20.0), OpticalSurface::stop(35.0, 18.0)];
            lens.recompute_element_counts();
            assert_eq!(lens.elements, 0);
            assert_eq!(lens.groups, 0);
            assert_eq!(lens.primary_field(), Some(field));

            // Positive-mass black holes MUST capture rays launched inside their photon-sphere shadow (y = 3.0 mm < b_crit)!
            if field.kind.is_black_hole() {
                let captured_ray = Ray3::new([0.0, 3.0, -10.0], [0.0, 0.0, 1.0]);
                assert!(
                    trace_ray(&lens, captured_ray, wl_nm, 18.0, 1.0, 53.0).is_none(),
                    "{:?}: photon inside critical shadow should be captured by event horizon",
                    field.kind
                );
            }

            // Launch an off-axis horizontal ray parallel to +z outside the shadow through open air.
            let ray = Ray3::new([0.0, launch_y, -10.0], [0.0, 0.0, 1.0]);
            let hit = trace_ray(&lens, ray, wl_nm, 18.0, 1.0, 53.0)
                .unwrap_or_else(|| panic!("{:?}: ray should propagate cleanly", field.kind));

            // Multi-point smooth RK4 curve inside open air: start + entry + 24 RK4 steps + stop + sensor = 28 pts.
            assert!(
                hit.path.len() >= 26,
                "{:?}: expected smooth RK4 curved path (>= 26 pts), got {}",
                field.kind,
                hit.path.len()
            );

            // Ray must measurably deflect from its straight horizontal trajectory.
            let dx = hit.sensor_xy[0];
            let dy = hit.sensor_xy[1] - launch_y;
            let total_defl = (dx * dx + dy * dy).sqrt();
            assert!(
                total_defl > 0.1,
                "{:?}: expected measurable open-air deflection (>0.1mm), got {total_defl:.4}mm",
                field.kind
            );

            // Verify vortex specifically twists out of the meridional plane (x != 0)!
            if field.kind == FieldKind::VortexTwist {
                assert!(dx.abs() > 0.1, "vortex must produce skew azimuthal deflection, got dx={dx}");
            }

            // Diagram renderer draws every field visual cue without panics.
            let png = render_ray_diagram_png(&lens, 2.0, 480, 240).expect("field ray diagram");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        }
    }

    #[test]
    fn impossible_fstop_giant_pupil_and_degenerate_lenses_never_panic() {
        // 1. 0-surface and 1-surface degenerate lenses never panic in paraxial, PSF, or diagram.
        for surfaces in [vec![], vec![OpticalSurface::flat(25.0, Glass::air(), 15.0)]] {
            let mut degen = zeiss_planar_50();
            degen.id = format!("degen-{}", surfaces.len());
            degen.surfaces = surfaces;
            degen.recompute_element_counts();

            let p = degen.analyze_paraxial();
            assert!(p.efl_mm.is_finite() && p.efl_mm > 0.0);
            assert!(p.bfl_mm.is_finite());
            assert!(p.stop_radius_full_mm.is_finite() && p.stop_radius_full_mm > 0.0);
            assert!(p.entrance_pupil_radius_mm.is_finite() && p.entrance_pupil_radius_mm > 0.0);
            assert!(p.exit_pupil_radius_mm.is_finite() && p.exit_pupil_radius_mm > 0.0);

            let cfg = PsfAtlasConfig {
                kernel_size: 15,
                num_fields: 3,
                num_defocus: 3,
                rays_per_wavelength: 128,
                spectral_target: SpectralTarget::LinearDisplayP3,
                realistic_materials: true,
            };
            let atlas = generate_psf_atlas(&degen, 2.0, 2.0, &cfg);
            assert_eq!(atlas.slices.len(), 9);
            for s in &atlas.slices {
                assert!(s.half_extent_mm.is_finite() && s.half_extent_mm >= 0.008);
                assert!(s.rgb.iter().all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)));
            }

            let png = render_ray_diagram_png(&degen, 2.0, 320, 180).expect("degenerate diagram");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        }

        // 2. Impossible f/0.15 and absurd 200mm entrance pupil override produce larger finite half_extent_mm.
        let base = zeiss_planar_50();
        let slice_f14 = trace_single_psf_diopters(&base, 1.4, 2.0, 0.5, 0.0, 25, 512, SpectralTarget::LinearDisplayP3);

        let mut unconstrained = base.clone();
        unconstrained.allow_unconstrained_aperture = true;
        let slice_f015 =
            trace_single_psf_diopters(&unconstrained, 0.15, 2.0, 0.5, 0.0, 25, 512, SpectralTarget::LinearDisplayP3);
        assert!(slice_f015.half_extent_mm.is_finite());
        assert!(
            slice_f015.half_extent_mm > slice_f14.half_extent_mm * 3.0,
            "f/0.15 extent ({}) must substantially exceed f/1.4 ({})",
            slice_f015.half_extent_mm,
            slice_f14.half_extent_mm
        );
        assert!(slice_f015.rgb.iter().all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)));

        let mut giant_ep = base.clone();
        giant_ep.entrance_pupil_override_mm = Some(200.0);
        let slice_ep200 =
            trace_single_psf_diopters(&giant_ep, 2.8, 2.0, 0.5, 0.0, 25, 512, SpectralTarget::LinearDisplayP3);
        assert!(slice_ep200.half_extent_mm.is_finite());
        assert!(
            slice_ep200.half_extent_mm > slice_f14.half_extent_mm * 2.5,
            "200mm EP override extent ({}) must substantially exceed f/1.4 ({})",
            slice_ep200.half_extent_mm,
            slice_f14.half_extent_mm
        );
        assert!(slice_ep200.rgb.iter().all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0)));
    }

    #[test]
    fn aberration_overrides_alter_psf_while_preserving_white_balance() {
        let neutral = zeiss_planar_50();
        let base_slice =
            trace_single_psf_diopters(&neutral, 1.4, 2.0, 0.4, 0.75, 33, 1024, SpectralTarget::LinearDisplayP3);

        let variants: [(&str, AberrationOverrides); 5] = [
            ("spherical", AberrationOverrides { spherical: 1.4, ..Default::default() }),
            ("coma", AberrationOverrides { coma: 1.5, ..Default::default() }),
            ("astigmatism", AberrationOverrides { astigmatism: 1.5, ..Default::default() }),
            ("loca", AberrationOverrides { loca: 1.5, ..Default::default() }),
            ("cats_eye", AberrationOverrides { cats_eye_boost: 2.0, ..Default::default() }),
        ];

        for (label, ab) in variants {
            let mut lens = neutral.clone();
            lens.aberrations = ab;
            assert!(!lens.aberrations.is_neutral());
            assert_ne!(lens.geometry_hash(), neutral.geometry_hash());

            let slice =
                trace_single_psf_diopters(&lens, 1.4, 2.0, 0.4, 0.75, 33, 1024, SpectralTarget::LinearDisplayP3);

            // White balance conservation: sum(R) == sum(G) == sum(B) == 1.0.
            let mut sums = [0.0_f64; 3];
            let mut l1_diff = 0.0_f64;
            for (p_mod, p_base) in slice.rgb.iter().zip(&base_slice.rgb) {
                for c in 0..3 {
                    assert!(p_mod[c].is_finite() && p_mod[c] >= 0.0);
                    sums[c] += p_mod[c] as f64;
                    l1_diff += (p_mod[c] - p_base[c]).abs() as f64;
                }
            }
            for (c, &s) in sums.iter().enumerate() {
                assert!((s - 1.0).abs() < 1e-3, "{label}: channel {c} sum = {s}");
            }
            assert!(
                l1_diff > 0.05 || (slice.half_extent_mm - base_slice.half_extent_mm).abs() > 0.01,
                "{label}: aberration override had no measurable effect (l1_diff={l1_diff:.4})"
            );
            if label == "cats_eye" {
                assert!(
                    slice.transmittance < base_slice.transmittance,
                    "cats_eye_boost=2.0 should clip more off-axis rays ({} vs {})",
                    slice.transmittance,
                    base_slice.transmittance
                );
            }
        }

        // Field curvature & lateral CA propagate onto LensPsfAtlas.
        let mut fc_lens = neutral.clone();
        fc_lens.aberrations.field_curvature = 0.85;
        fc_lens.aberrations.lateral_ca = -0.6;
        let cfg = PsfAtlasConfig {
            kernel_size: 17,
            num_fields: 3,
            num_defocus: 3,
            rays_per_wavelength: 128,
            spectral_target: SpectralTarget::LinearDisplayP3,
            realistic_materials: true,
        };
        let atlas = generate_psf_atlas(&fc_lens, 1.4, 2.0, &cfg);
        assert!((atlas.field_curvature - 0.85).abs() < 1e-6);
        assert!((atlas.lateral_ca - (-0.6)).abs() < 1e-6);
        assert_eq!(atlas.geometry_hash, fc_lens.geometry_hash());
    }

    #[test]
    fn erislens_json_roundtrip_with_metamaterial_field_aberrations_and_hypercentric() {
        let mut custom = einstein_grav_50();
        custom.id = "lab-hybrid-test".to_string();
        custom.full_name = "Lab Hybrid Metamaterial + Gravity 50mm".to_string();
        custom.surfaces[0].glass = Glass::metamaterial_neg();
        custom.aberrations = AberrationOverrides {
            spherical: 0.7,
            coma: -0.4,
            astigmatism: 0.5,
            loca: 0.9,
            lateral_ca: -0.35,
            field_curvature: 0.6,
            cats_eye_boost: 1.4,
        };
        custom.perspective_mode = PerspectiveMode::Hypercentric;
        custom.hypercentric_strength = 0.8;
        custom.entrance_pupil_override_mm = Some(85.0);
        custom.allow_unconstrained_aperture = true;
        custom.elements = 999; // Deliberately stale to confirm recompute_element_counts().

        let json = custom.to_erislens_json().expect("serialize .erislens");
        assert!(json.contains("schema_version"));
        assert!(json.contains("Metamaterial (n=-1.5)"));
        assert!(json.contains("GravitationalWell"));
        assert!(json.contains("Hypercentric"));

        let decoded = LensPrescription::from_erislens_json(&json).expect("deserialize .erislens");
        let mut expected = custom.clone();
        expected.recompute_element_counts();
        assert_eq!(decoded, expected);
        assert_eq!(decoded.elements, 7);
        assert_eq!(decoded.groups, 6);
        assert_eq!(decoded.geometry_hash(), expected.geometry_hash());

        // Bare LensPrescription JSON (without ErisLensFile envelope) is also accepted.
        let bare_json = serde_json::to_string_pretty(&expected).expect("serialize bare lens");
        let from_bare = LensPrescription::from_erislens_json(&bare_json).expect("deserialize bare lens");
        assert_eq!(from_bare, expected);

        // Disk save/load roundtrip.
        let tmp_path = std::env::temp_dir().join("eriscamera_optics_roundtrip_test.erislens");
        custom.save_erislens(&tmp_path).expect("save .erislens");
        let from_disk = LensPrescription::load_erislens(&tmp_path).expect("load .erislens");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(from_disk, expected);

        // Validation rejects empty id.
        let mut bad = expected.clone();
        bad.id = "   ".to_string();
        let bad_json = bad.to_erislens_json().expect("serialize bad");
        assert!(LensPrescription::from_erislens_json(&bad_json).is_err());
    }

    #[test]
    fn all_exotic_lenses_trace_generate_atlases_and_render_diagrams() {
        let exotic = exotic_lenses();
        assert_eq!(exotic.len(), 9);
        assert_eq!(all_catalog_lenses().len(), 26);
        for id in [
            "einstein-grav-50",
            "kerr-spin-50",
            "reissner-charged-50",
            "singulux-50",
            "blackhole-quad-50",
            "ergolux-50",
            "coulomblux-50",
            "fromagelux-85",
            "hypercentric-35",
            "veselago-meta-50",
        ] {
            assert!(find_lens(id).is_some(), "missing exotic lens {id}");
        }

        let cfg = PsfAtlasConfig {
            kernel_size: 25,
            num_fields: 5,
            num_defocus: 5,
            rays_per_wavelength: 512,
            spectral_target: SpectralTarget::LinearDisplayP3,
            realistic_materials: true,
        };

        for lens in &exotic {
            let p = lens.analyze_paraxial();
            let (min_edge, worst_s) = min_surface_edge_clearance(lens);
            let efl_err = ((p.efl_mm - lens.nominal_focal_mm) / lens.nominal_focal_mm).abs();
            assert!(
                efl_err < 0.02,
                "{}: EFL {:.2}mm differs from nominal {:.1}mm by {:.2}%",
                lens.id,
                p.efl_mm,
                lens.nominal_focal_mm,
                efl_err * 100.0
            );
            assert!(p.bfl_mm.is_finite() && p.bfl_mm > 10.0, "{}: invalid BFL {}", lens.id, p.bfl_mm);
            let min_edge_floor = if lens.id == "fromagelux-85" { 0.075 } else { 0.25 };
            assert!(min_edge > min_edge_floor, "{}: edge clearance {:.3}mm too small at s{worst_s}", lens.id, min_edge);

            let atlas = generate_psf_atlas(lens, lens.max_aperture, 2.0, &cfg);
            assert_eq!(atlas.version, PSF_ATLAS_VERSION);
            assert_eq!(atlas.slices.len(), 25);
            assert!(
                atlas.vignetting_curve[0] > 0.85,
                "{}: on-axis transmittance {}",
                lens.id,
                atlas.vignetting_curve[0]
            );
            for slice in &atlas.slices {
                assert!(slice.half_extent_mm.is_finite() && slice.half_extent_mm >= 0.008);
                let mut ch_sum = [0.0_f64; 3];
                for px in &slice.rgb {
                    for c in 0..3 {
                        assert!(px[c].is_finite() && px[c] >= 0.0);
                        ch_sum[c] += px[c] as f64;
                    }
                }
                for (c, &s) in ch_sum.iter().enumerate() {
                    assert!((s - 1.0).abs() < 1e-3, "{}: channel {c} sum = {s}", lens.id);
                }
            }

            let png = render_ray_diagram_png(lens, lens.max_aperture, 720, 360).expect("exotic ray diagram");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
            let mini = render_mini_optics_card_rgba(lens, lens.max_aperture, 240, 110);
            assert_eq!(mini.len(), 240 * 110 * 4);
        }

        // Verify preset-specific signatures:
        let einstein = einstein_grav_50();
        assert_eq!(einstein.primary_field(), Some(OpticalField::gravitational_well(1.8, 3.5)));
        assert_eq!(einstein.unbalanced_primary_field(), Some(OpticalField::gravitational_well(1.8, 3.5)));

        let hyper = hypercentric_35();
        assert_eq!(hyper.perspective_mode, PerspectiveMode::Hypercentric);
        assert!((hyper.hypercentric_strength - 0.72).abs() < 1e-6);
        assert!((hyper.surfaces[0].semi_diameter_mm - 32.0).abs() < 1e-6);

        let veselago = veselago_meta_50();
        assert!(veselago.allow_unconstrained_aperture);
        assert!(veselago.surfaces.iter().any(|s| s.glass.n_d < -1.0));

        let blackhole = schwarzschild_quad_50();
        assert_eq!(blackhole.elements, 0);
        assert_eq!(blackhole.groups, 0);
        assert!(blackhole.primary_field().is_some());
        assert!(blackhole.unbalanced_primary_field().is_none());

        // End-to-end negative refraction check through a flat Veselago metamaterial slab via trace_ray:
        // An oblique ray entering from air (+y slope) must refract to a negative -y slope inside n = -1.5,
        // and recover its original +y slope upon exiting back into air.
        let mut slab = veselago.clone();
        slab.surfaces = vec![
            OpticalSurface::flat(12.0, Glass::metamaterial_neg(), 30.0),
            OpticalSurface::flat(20.0, Glass::air(), 30.0),
        ];
        let oblique = Ray3::new([0.0, 0.0, -10.0], [0.0, 0.5, (0.75_f64).sqrt()]);
        let hit = trace_ray(&slab, oblique, LAMBDA_D_NM, 30.0, 1.0, 32.0).expect("ray passes flat Veselago slab");
        assert_eq!(hit.path.len(), 4);
        let entry_y = hit.path[1][1];
        let exit_y = hit.path[2][1];
        // Inside the negative-index slab, the ray bends back toward -y (same side of surface normal)!
        assert!(exit_y < entry_y - 3.0, "expected negative slope inside slab: entry_y={entry_y}, exit_y={exit_y}");
        assert!((hit.exit_dir[1] - oblique.dir[1]).abs() < 1e-9);
        assert!(hit.exit_dir[2] > 0.8);
    }

    fn make_test_lens(id: &str, surfaces: Vec<OpticalSurface>) -> LensPrescription {
        let mut lens = zeiss_planar_50();
        lens.id = id.to_string();
        lens.surfaces = surfaces;
        lens.recompute_element_counts();
        lens
    }

    #[test]
    fn snell_law_and_tir_across_crown_water_plasma_and_metamaterial() {
        // 1. Exact Snell's law: n1 * sin(theta_i) == n2 * sin(theta_t) across all 4 optical media.
        let cases: [(&str, Glass, &[f64]); 4] = [
            ("N-BK7", Glass::n_bk7(), &[15.0, 35.0, 60.0]),
            ("Water", Glass::water(), &[15.0, 35.0, 60.0]),
            ("SubUnityPlasma", Glass::plasma_sub_unity(), &[10.0, 25.0, 38.0]),
            ("VeselagoMeta", Glass::metamaterial_neg(), &[15.0, 35.0, 60.0]),
        ];

        for (name, glass, angles_deg) in cases {
            let n2 = glass.refractive_index(LAMBDA_D_NM);
            let slab = make_test_lens(
                name,
                vec![OpticalSurface::flat(20.0, glass, 80.0), OpticalSurface::flat(20.0, Glass::air(), 80.0)],
            );
            for &deg in angles_deg {
                let ti = deg.to_radians();
                let ray = Ray3::new([0.0, -10.0 * ti.sin(), -10.0 * ti.cos()], [0.0, ti.sin(), ti.cos()]);
                let hit = trace_ray(&slab, ray, LAMBDA_D_NM, 80.0, 1.0, 40.0)
                    .unwrap_or_else(|| panic!("{name} at {deg} deg should transmit"));
                let p1 = hit.path[1];
                let p2 = hit.path[2];
                let dy = p2[1] - p1[1];
                let dz = p2[2] - p1[2];
                let seg_len = dy.hypot(dz);
                let sin_t = dy / seg_len;
                assert!(
                    (ti.sin() - n2 * sin_t).abs() < 1e-12,
                    "{name} at {deg} deg violated Snell's law: n1*sin(ti)={}, n2*sin(tt)={}",
                    ti.sin(),
                    n2 * sin_t
                );
                if n2 < 0.0 {
                    assert!(sin_t < 0.0, "{name} must refract to same side of normal, got sin_t={sin_t}");
                }
                // Exiting parallel rear face restores exact original direction.
                assert!((hit.exit_dir[1] - ti.sin()).abs() < 1e-12);
                assert!((hit.exit_dir[2] - ti.cos()).abs() < 1e-12);
            }
        }

        // 2. Exact TIR critical angle: Air -> Sub-Unity Plasma (n = 0.65, theta_c = asin(0.65)).
        let plasma = Glass::plasma_sub_unity();
        let n_plasma = plasma.refractive_index(LAMBDA_D_NM);
        let tc_plasma = n_plasma.asin();
        // Thin 1 mm slab keeps the grazing transmitted ray (at theta_c - 0.05 deg, tan ~ 27.5) inside semi_diameter.
        let plasma_slab = make_test_lens(
            "plasma-tir",
            vec![OpticalSurface::flat(1.0, plasma, 80.0), OpticalSurface::flat(10.0, Glass::air(), 80.0)],
        );
        let below = tc_plasma - 0.05_f64.to_radians();
        let above = tc_plasma + 0.05_f64.to_radians();
        let ray_below = Ray3::new([0.0, -10.0 * below.sin(), -10.0 * below.cos()], [0.0, below.sin(), below.cos()]);
        let ray_above = Ray3::new([0.0, -10.0 * above.sin(), -10.0 * above.cos()], [0.0, above.sin(), above.cos()]);
        assert!(trace_ray(&plasma_slab, ray_below, LAMBDA_D_NM, 80.0, 1.0, 11.0).is_some());
        assert!(trace_ray(&plasma_slab, ray_above, LAMBDA_D_NM, 80.0, 1.0, 11.0).is_none());

        // 3. Exact TIR critical angle: Glass/Water -> Air via flat entry + spherical exit (R = -25 mm).
        let r_sphere = 25.0_f64;
        for (name, glass) in [("N-BK7->Air", Glass::n_bk7()), ("Water->Air", Glass::water())] {
            let n1 = glass.refractive_index(LAMBDA_D_NM);
            let tc = (1.0 / n1).asin();
            let lens = make_test_lens(
                name,
                vec![
                    OpticalSurface::flat(20.0, glass, 30.0),
                    OpticalSurface::sphere(-r_sphere, 20.0, Glass::air(), 30.0),
                ],
            );
            let y_pass = r_sphere * (tc - 0.05_f64.to_radians()).sin();
            let y_tir = r_sphere * (tc + 0.05_f64.to_radians()).sin();
            let hit_pass =
                trace_ray(&lens, Ray3::new([0.0, y_pass, -10.0], [0.0, 0.0, 1.0]), LAMBDA_D_NM, 30.0, 1.0, 40.0);
            let hit_tir =
                trace_ray(&lens, Ray3::new([0.0, y_tir, -10.0], [0.0, 0.0, 1.0]), LAMBDA_D_NM, 30.0, 1.0, 40.0);
            assert!(hit_pass.is_some(), "{name} just below critical angle must transmit");
            assert!(hit_tir.is_none(), "{name} just above critical angle must undergo TIR");
        }
    }

    #[test]
    fn thick_lens_makers_equation_matches_paraxial_and_real_ray_trace() {
        let r1 = 60.0_f64;
        let r2 = -80.0_f64;
        let d = 8.0_f64;
        let glass = Glass::n_bk7();
        let n = glass.refractive_index(LAMBDA_D_NM);

        let phi = (n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * d / (n * r1 * r2));
        let efl_exact = 1.0 / phi;
        let bfl_exact = efl_exact * (1.0 - (n - 1.0) * d / (n * r1));

        let lens = make_test_lens(
            "thick-nbk7",
            vec![OpticalSurface::sphere(r1, d, glass, 20.0), OpticalSurface::sphere(r2, bfl_exact, Glass::air(), 20.0)],
        );

        let p = lens.analyze_paraxial();
        assert!((p.efl_mm - efl_exact).abs() < 1e-9, "paraxial EFL {} vs exact {}", p.efl_mm, efl_exact);
        assert!((p.bfl_mm - bfl_exact).abs() < 1e-9, "paraxial BFL {} vs exact {}", p.bfl_mm, bfl_exact);

        let y0 = 1e-3_f64;
        let z_sensor = d + bfl_exact;
        let hit = trace_ray(&lens, Ray3::new([0.0, y0, -20.0], [0.0, 0.0, 1.0]), LAMBDA_D_NM, 20.0, 1.0, z_sensor)
            .expect("paraxial thick-lens ray must trace");
        let u_exit = hit.exit_dir[1] / hit.exit_dir[2];
        let efl_ray = -y0 / u_exit;
        let bfl_ray = (z_sensor - hit.sensor_xy[1] / u_exit) - d;
        assert!((efl_ray - efl_exact).abs() < 1e-5, "ray EFL {efl_ray} vs exact {efl_exact}");
        assert!((bfl_ray - bfl_exact).abs() < 1e-5, "ray BFL {bfl_ray} vs exact {bfl_exact}");
    }

    #[test]
    fn water_biconvex_lens_focal_length_chromatic_shift_and_aqua_diagram() {
        let water = Glass::water();
        assert!((water.n_d - 1.33304).abs() < 1e-9);
        assert!((water.v_d - 55.79).abs() < 1e-9);
        assert!((water.partial_dispersion_gf() - 0.5243).abs() < 1e-9);
        let catalog = Glass::catalog();
        assert_eq!(catalog.len(), 25);
        assert_eq!(catalog[1], water);
        assert_eq!(catalog[2], Glass::liquid_cheddar());
        assert_eq!(catalog[3], Glass::melted_mozzarella());

        let r1 = 50.0_f64;
        let r2 = -50.0_f64;
        let d = 6.0_f64;
        let thick_bfl_efl = |wl_nm: f64| -> (f64, f64) {
            let n = water.refractive_index(wl_nm);
            let phi = (n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * d / (n * r1 * r2));
            let efl = 1.0 / phi;
            let bfl = efl * (1.0 - (n - 1.0) * d / (n * r1));
            (efl, bfl)
        };
        let (efl_d, bfl_d) = thick_bfl_efl(LAMBDA_D_NM);
        let (efl_f, bfl_f) = thick_bfl_efl(LAMBDA_F_NM);
        let (efl_c, bfl_c) = thick_bfl_efl(LAMBDA_C_NM);

        let lens = make_test_lens(
            "water-biconvex",
            vec![
                OpticalSurface::sphere(r1, d, water.clone(), 18.0),
                OpticalSurface::sphere(r2, 4.0, Glass::air(), 18.0),
                OpticalSurface::stop(bfl_d - 4.0, 12.0),
            ],
        );

        let p = lens.analyze_paraxial();
        assert!((p.efl_mm - efl_d).abs() < 1e-9);
        assert!((p.bfl_mm - (bfl_d - 4.0)).abs() < 1e-9);

        let y0 = 1e-3_f64;
        let z_ref = d + bfl_d;
        let mut traced_bfl = [0.0_f64; 3];
        for (idx, (wl, expected_efl, expected_bfl)) in
            [(LAMBDA_D_NM, efl_d, bfl_d), (LAMBDA_F_NM, efl_f, bfl_f), (LAMBDA_C_NM, efl_c, bfl_c)]
                .into_iter()
                .enumerate()
        {
            let hit = trace_ray(&lens, Ray3::new([0.0, y0, -20.0], [0.0, 0.0, 1.0]), wl, 18.0, 1.0, z_ref)
                .expect("water lens ray must trace");
            let u = hit.exit_dir[1] / hit.exit_dir[2];
            let efl_ray = -y0 / u;
            let bfl_ray = (z_ref - hit.sensor_xy[1] / u) - d;
            assert!((efl_ray - expected_efl).abs() < 1e-5, "wl={wl}: EFL {efl_ray} vs {expected_efl}");
            assert!((bfl_ray - expected_bfl).abs() < 1e-5, "wl={wl}: BFL {bfl_ray} vs {expected_bfl}");
            traced_bfl[idx] = bfl_ray;
        }

        // Verify exact Fraunhofer C-to-F chromatic focal shift matches V_d = 55.79 (~1/V_d * efl).
        let shift_ray = traced_bfl[2] - traced_bfl[1];
        let shift_exact = bfl_c - bfl_f;
        assert!((shift_ray - shift_exact).abs() < 1e-5);
        assert!(shift_ray > 0.0, "normal water dispersion focuses blue (F) closer than red (C)");
        let rel_shift = shift_ray / efl_d;
        let expected_inv_vd = 1.0 / water.v_d;
        assert!(
            (rel_shift - expected_inv_vd).abs() < 0.001,
            "chromatic shift/efl {rel_shift:.5} should closely match 1/V_d = {expected_inv_vd:.5}"
        );

        // Verify 2D diagram renders water with crystal-aqua fill/stroke pixels.
        let png_bytes = render_ray_diagram_png(&lens, 4.0, 480, 240).expect("water diagram");
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let mut reader = decoder.read_info().expect("decode water PNG");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("PNG buffer size")];
        let info = reader.next_frame(&mut buf).expect("decode water PNG frame");
        let aqua_pixels = buf[..info.buffer_size()]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] > px[0].saturating_add(40) && px[1] > px[0].saturating_add(30))
            .count();
        assert!(aqua_pixels > 50, "expected distinct crystal-aqua water pixels in diagram, got {aqua_pixels}");
    }

    #[test]
    fn finite_conjugate_imaging_equation_and_unit_magnification_at_2f() {
        let r = 50.0_f64;
        let d = 4.0_f64;
        let glass = Glass::n_bk7();
        let n = glass.refractive_index(LAMBDA_D_NM);
        let phi = (n - 1.0) * (2.0 / r - (n - 1.0) * d / (n * r * r));
        let efl = 1.0 / phi;
        let z_h1 = efl * (n - 1.0) * d / (n * r);
        let z_h2 = d - z_h1;

        let lens = make_test_lens(
            "conjugate-nbk7",
            vec![OpticalSurface::sphere(r, d, glass, 20.0), OpticalSurface::sphere(-r, efl, Glass::air(), 20.0)],
        );

        let y_obj = 1e-3_f64;
        for factor in [1.5_f64, 2.0, 3.0, 5.0] {
            let s_o = factor * efl;
            let s_i = 1.0 / (1.0 / efl - 1.0 / s_o);
            let z_obj = z_h1 - s_o;
            let z_img = z_h2 + s_i;
            let expected_m = -s_i / s_o;

            let mut ys = Vec::new();
            for y_pupil in [-1e-3_f64, 0.0, 1e-3] {
                let ray = Ray3::new([0.0, y_obj, z_obj], [0.0, y_pupil - y_obj, z_h1 - z_obj]);
                let hit =
                    trace_ray(&lens, ray, LAMBDA_D_NM, 20.0, 1.0, z_img).expect("finite-conjugate ray must trace");
                ys.push(hit.sensor_xy[1]);
            }
            let spread =
                ys.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) - ys.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            assert!(spread < 1e-6, "s_o={factor}f: rays failed to converge at Gaussian image plane (spread={spread})");
            let mag = ys[1] / y_obj;
            assert!(
                (mag - expected_m).abs() < 1e-5,
                "s_o={factor}f: magnification {mag:.6} vs expected {expected_m:.6}"
            );
            if (factor - 2.0).abs() < 1e-9 {
                assert!((mag - (-1.0)).abs() < 1e-5, "at s_o=2f magnification must be -1.0, got {mag}");
            }
        }
    }

    #[test]
    fn cartesian_hyperboloid_asphere_zero_spherical_aberration() {
        let glass = Glass::n_bk7();
        let n = glass.refractive_index(LAMBDA_D_NM);
        let heights = [1.0_f64, 5.0, 10.0, 15.0, 20.0];

        // 1. Plano-Hyperboloid (flat front, hyperboloid rear R2 = -45 mm, conic = -n^2):
        //    focuses collimated rays from air to exact z_f = d + (-R2)/(n - 1) with ZERO spherical aberration.
        let r_hyp = 45.0_f64;
        let d = 15.0_f64;
        let z_focus_hyp = d + r_hyp / (n - 1.0);
        let plano_hyp = make_test_lens(
            "plano-hyperboloid",
            vec![
                OpticalSurface::flat(d, glass.clone(), 25.0),
                OpticalSurface::asphere(
                    -r_hyp,
                    AsphereTerms { conic: -n * n, ..Default::default() },
                    z_focus_hyp - d,
                    Glass::air(),
                    25.0,
                ),
            ],
        );
        for &y in &heights {
            let hit =
                trace_ray(&plano_hyp, Ray3::new([0.0, y, -20.0], [0.0, 0.0, 1.0]), LAMBDA_D_NM, 25.0, 1.0, z_focus_hyp)
                    .unwrap_or_else(|| panic!("plano-hyperboloid ray y={y} must trace"));
            assert!(
                hit.sensor_xy[1].abs() < 1e-7,
                "plano-hyperboloid y={y}mm residual spherical aberration = {:.3e}mm",
                hit.sensor_xy[1]
            );
        }

        // 2. Front Hyperboloid (R1 = +45 mm, conic = -n^2, flat rear):
        //    perfectly collimates a point source at the front focus z_obj = -R1/(n - 1) across all heights.
        let z_obj = -r_hyp / (n - 1.0);
        let front_hyp_surf = OpticalSurface::asphere(
            r_hyp,
            AsphereTerms { conic: -n * n, ..Default::default() },
            d,
            glass.clone(),
            25.0,
        );
        let hyp_plano = make_test_lens(
            "hyperboloid-plano",
            vec![front_hyp_surf.clone(), OpticalSurface::flat(30.0, Glass::air(), 25.0)],
        );
        for &y in &heights {
            let z_sag = front_hyp_surf.kind.sag(y).expect("valid hyperboloid sag");
            let ray = Ray3::new([0.0, 0.0, z_obj], [0.0, y, z_sag - z_obj]);
            let hit = trace_ray(&hyp_plano, ray, LAMBDA_D_NM, 25.0, 1.0, d + 30.0)
                .unwrap_or_else(|| panic!("front-hyperboloid ray y={y} must trace"));
            assert!(
                hit.exit_dir[1].abs() < 1e-9,
                "front-hyperboloid y={y}mm exit slope should be 0, got {:.3e}",
                hit.exit_dir[1]
            );
        }

        // 3. Front Cartesian Ellipsoid (R1 = +45 mm, conic = -1/n^2) + concentric spherical rear:
        //    focuses collimated rays from air to exact z_f = n*R1/(n - 1) with ZERO spherical aberration.
        let z_focus_ell = n * r_hyp / (n - 1.0);
        let d_ell = 18.0_f64;
        // Center of rear sphere must lie at z_focus_ell, so R2 = z_center - z_vertex = z_focus_ell - d_ell > 0.
        let r2_concentric = z_focus_ell - d_ell;
        let ell_lens = make_test_lens(
            "cartesian-ellipsoid",
            vec![
                OpticalSurface::asphere(
                    r_hyp,
                    AsphereTerms { conic: -1.0 / (n * n), ..Default::default() },
                    d_ell,
                    glass,
                    25.0,
                ),
                OpticalSurface::sphere(r2_concentric, z_focus_ell - d_ell, Glass::air(), 25.0),
            ],
        );
        for &y in &heights {
            let hit =
                trace_ray(&ell_lens, Ray3::new([0.0, y, -20.0], [0.0, 0.0, 1.0]), LAMBDA_D_NM, 25.0, 1.0, z_focus_ell)
                    .unwrap_or_else(|| panic!("ellipsoid ray y={y} must trace"));
            assert!(
                hit.sensor_xy[1].abs() < 1e-7,
                "cartesian ellipsoid y={y}mm residual spherical aberration = {:.3e}mm",
                hit.sensor_xy[1]
            );
        }
    }

    #[test]
    fn skew_ray_90_degree_rotational_symmetry_on_all_classic_lenses() {
        let skew_specs = [([0.38_f64, -0.22], [0.05_f64, 0.09, 1.0]), ([-0.28_f64, 0.44], [-0.07_f64, 0.03, 1.0])];

        for lens in builtin_lenses() {
            let p = lens.analyze_paraxial();
            let sensor_z = lens.sensor_z_mm(f64::INFINITY);
            let stop_r = p.stop_radius_full_mm * 1.25;
            let ep_r = p.entrance_pupil_radius_mm.min(10.0);
            let dz = -50.0 - p.entrance_pupil_z_mm;

            for ([fx, fy], dir) in skew_specs {
                let origin = [ep_r * fx + dir[0] * dz, ep_r * fy + dir[1] * dz, -50.0];
                let base = trace_ray(&lens, Ray3::new(origin, dir), LAMBDA_D_NM, stop_r, 1.0, sensor_z)
                    .unwrap_or_else(|| panic!("{}: base skew ray should trace", lens.id));

                let mut rot_o = origin;
                let mut rot_d = dir;
                let mut exp_xy = base.sensor_xy;
                let mut exp_dir = base.exit_dir;

                for step in 1..=3 {
                    rot_o = [-rot_o[1], rot_o[0], rot_o[2]];
                    rot_d = [-rot_d[1], rot_d[0], rot_d[2]];
                    exp_xy = [-exp_xy[1], exp_xy[0]];
                    exp_dir = [-exp_dir[1], exp_dir[0], exp_dir[2]];

                    let hit = trace_ray(&lens, Ray3::new(rot_o, rot_d), LAMBDA_D_NM, stop_r, 1.0, sensor_z)
                        .unwrap_or_else(|| panic!("{}: rotated skew ray ({} deg) should trace", lens.id, step * 90));
                    let pos_err = (hit.sensor_xy[0] - exp_xy[0]).hypot(hit.sensor_xy[1] - exp_xy[1]);
                    let dir_err = (hit.exit_dir[0] - exp_dir[0]).hypot(hit.exit_dir[1] - exp_dir[1]);
                    assert!(
                        pos_err < 1e-10 && dir_err < 1e-10,
                        "{}: {} deg symmetry error pos={pos_err:.3e}, dir={dir_err:.3e}",
                        lens.id,
                        step * 90
                    );
                }
            }
        }
    }

    #[test]
    fn rk4_fourth_order_convergence_in_gravitational_well() {
        // Test pure smooth O(h^4) RK4 truncation convergence across N=1,2,4,8 subdivisions of a
        // fixed-potential gravitational field (using negative-mass repulsive 1/r potential where
        // splitting into N slabs preserves the identical ODE exactly).
        let field = OpticalField {
            kind: FieldKind::GravitationalWell,
            strength: -1.6,
            softening_mm: 2.0,
            offset_x_mm: 0.0,
            offset_y_mm: 5.5,
            param: 0.0,
            spin: 0.0,
            charge: 0.0,
        };
        let total_len = 12.0_f64;
        let sensor_z = 30.0_f64;
        let ray = Ray3::new([0.2, 0.5, -5.0], [0.04, -0.05, 1.0]);

        let trace_split = |n_slabs: usize| -> [f64; 2] {
            let slab_len = total_len / n_slabs as f64;
            let mut surfaces = Vec::with_capacity(n_slabs + 1);
            for _ in 0..n_slabs {
                surfaces.push(OpticalSurface::field(field, slab_len, 40.0));
            }
            surfaces.push(OpticalSurface::stop(sensor_z - total_len, 40.0));
            let lens = make_test_lens(&format!("rk4-n{n_slabs}"), surfaces);
            let prep = PreparedLens::new(&lens, &[LAMBDA_D_NM]);
            prep.trace_fast(ray, 0, 40.0, 1.0, sensor_z).expect("RK4 convergence ray must trace").sensor_xy
        };

        let ref_xy = trace_split(64);
        let errs: Vec<f64> = [1usize, 2, 4, 8]
            .into_iter()
            .map(|n| {
                let xy = trace_split(n);
                (xy[0] - ref_xy[0]).hypot(xy[1] - ref_xy[1])
            })
            .collect();

        assert!(errs[0] > 1e-6, "expected measurable N=1 truncation error, got {:.3e}", errs[0]);
        assert!(errs[3] < 1e-9, "expected sub-picometer N=8 error (< 1e-9 mm), got {:.3e}", errs[3]);
        for i in 0..3 {
            let ratio = errs[i] / errs[i + 1];
            assert!(
                (15.0..=17.0).contains(&ratio),
                "expected ~16x (4th-order RK4) error reduction at refinement step {i}, got {ratio:.2}x (errs={errs:?})"
            );
        }
    }

    #[test]
    fn schwarzschild_quad_50_full_optical_verification() {
        let lens = singulux_50();
        assert_eq!(lens.id, "singulux-50");
        assert_eq!(lens.full_name, "Singulux 50mm f/2.8 APO-GR");
        assert_eq!(find_lens("blackhole-quad-50").map(|l| l.id), Some("singulux-50".to_string()));
        assert_eq!(lens.elements, 0);
        assert_eq!(lens.groups, 0);
        let bh_count =
            lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole())).count();
        assert_eq!(bh_count, 40);
        assert!(lens.primary_field().is_some());
        assert!(lens.unbalanced_primary_field().is_none());

        // 0. STRICT GENERAL-RELATIVITY HORIZON & PHOTON-SPHERE SHADOW SAFETY:
        //    Every single black hole must sit well outside its own event horizon (r_s) AND critical
        //    photon-sphere shadow (b_crit = 2.598 r_s) relative to the optical clear aperture!
        let mut idx = 0usize;
        while idx < lens.surfaces.len() {
            if let SurfaceKind::Field(_) = lens.surfaces[idx].kind {
                let mut end = idx;
                while end + 1 < lens.surfaces.len()
                    && lens.surfaces[end].thickness_mm <= 1e-6
                    && matches!(lens.surfaces[end + 1].kind, SurfaceKind::Field(_))
                {
                    end += 1;
                }
                let eff_len = lens.surfaces[end].thickness_mm.max(1e-6);
                for s in &lens.surfaces[idx..=end] {
                    if let SurfaceKind::Field(f) = s.kind
                        && f.kind.is_black_hole()
                    {
                        let r_bh = f.offset_x_mm.hypot(f.offset_y_mm);
                        let rs = f.schwarzschild_radius_mm(eff_len);
                        let b_crit = f.max_shadow_radius_mm(eff_len);
                        let clear_tunnel_r = r_bh - b_crit;
                        assert!(
                            clear_tunnel_r > 18.0,
                            "Singulux BH at R={r_bh:.1}mm (r_s={rs:.2}mm, b_crit={b_crit:.2}mm) encroaches on beam: tunnel={clear_tunnel_r:.2}mm"
                        );
                        assert!(
                            !f.is_captured(0.0, 0.0, eff_len),
                            "optical axis must never be inside a Singulux black-hole shadow"
                        );
                    }
                }
                idx = end + 1;
            } else {
                idx += 1;
            }
        }

        // 1. Stigmatic 50 mm focal length and back focus in both X and Y meridians.
        let p = lens.analyze_paraxial();
        let (efl_x, efl_y, bfl_x, bfl_y) = lens.analyze_paraxial_xy();
        assert!((efl_x - 50.0).abs() < 0.25, "EFL_x = {efl_x:.4} mm");
        assert!((efl_y - 50.0).abs() < 0.25, "EFL_y = {efl_y:.4} mm");
        assert!((efl_x - efl_y).abs() < 0.25, "astigmatic EFL mismatch: {efl_x:.4} vs {efl_y:.4}");
        assert!((18.0..=45.0).contains(&bfl_x) && (18.0..=45.0).contains(&bfl_y), "BFL X/Y = {bfl_x:.4}/{bfl_y:.4}");
        assert!((bfl_x - bfl_y).abs() < 0.25, "astigmatic BFL mismatch: {bfl_x:.4} vs {bfl_y:.4}");
        assert!((p.efl_mm - 50.0).abs() < 0.25);

        // 2. Crisp wide-open f/2.8 3D RMS spot at infinity and 2.0m, sharpening dramatically at f/4.0.
        let rms_inf_um = on_axis_rms_spot_mm(&lens, 2.8, f64::INFINITY, LAMBDA_D_NM) * 1000.0;
        let rms_2m_um = on_axis_rms_spot_mm(&lens, 2.8, 2.0, LAMBDA_D_NM) * 1000.0;
        let rms_f4_um = on_axis_rms_spot_mm(&lens, 4.0, f64::INFINITY, LAMBDA_D_NM) * 1000.0;
        assert!(rms_inf_um < 110.0, "f/2.8 inf 3D RMS {rms_inf_um:.2} um exceeds 110 um");
        assert!(rms_2m_um < 110.0, "f/2.8 2m 3D RMS {rms_2m_um:.2} um exceeds 110 um");
        assert!(rms_f4_um < 45.0, "f/4.0 inf 3D RMS {rms_f4_um:.2} um exceeds 45 um");
        assert!(
            rms_f4_um < rms_inf_um * 0.55,
            "stopping down to f/4.0 ({rms_f4_um:.2} um) must sharpen f/2.8 ({rms_inf_um:.2} um)"
        );

        // 3. Exact zero chromatic aberration (General Relativity equivalence principle).
        let z_f = real_ray_best_focus_z(&lens, 2.8, f64::INFINITY, LAMBDA_F_NM);
        let z_c = real_ray_best_focus_z(&lens, 2.8, f64::INFINITY, LAMBDA_C_NM);
        assert!((z_f - z_c).abs() < 1e-6, "gravitational lens must have zero axial CA, got {:.3e} mm", z_f - z_c);

        let sensor_inf = lens.sensor_z_mm(f64::INFINITY);
        // Launch an oblique 3D skew ray aimed through the entrance pupil so it passes the stop cleanly.
        let z0 = -50.0_f64;
        let dz_ep = p.entrance_pupil_z_mm - z0;
        let test_ray = Ray3::new([2.0 - 0.08 * dz_ep, 3.0 - 0.12 * dz_ep, z0], [0.08, 0.12, 1.0]);
        let hit_f = trace_ray(&lens, test_ray, LAMBDA_F_NM, p.stop_radius_full_mm, 1.0, sensor_inf).expect("F ray");
        let hit_c = trace_ray(&lens, test_ray, LAMBDA_C_NM, p.stop_radius_full_mm, 1.0, sensor_inf).expect("C ray");
        assert!((hit_f.sensor_xy[0] - hit_c.sensor_xy[0]).hypot(hit_f.sensor_xy[1] - hit_c.sensor_xy[1]) < 1e-12);

        // 4. Low distortion (< 8% across full-frame corner).
        let dist = distortion_curve(&lens, f64::INFINITY, 6);
        assert!(dist[0].abs() < 1e-6);
        let max_dist = dist.iter().map(|d| d.abs()).fold(0.0_f32, f32::max);
        assert!(max_dist < 0.08, "corner distortion {:.2}% exceeds 8%: {dist:?}", max_dist * 100.0);

        // 5. Full PSF atlas at f/2.8 (2.0 m): clean on-axis, exact [1,1,1] vacuum material throughput, >30% corner.
        let cfg = PsfAtlasConfig {
            kernel_size: 25,
            num_fields: 5,
            num_defocus: 5,
            rays_per_wavelength: 512,
            spectral_target: SpectralTarget::LinearDisplayP3,
            realistic_materials: true,
        };
        let atlas = generate_psf_atlas(&lens, 2.8, 2.0, &cfg);
        assert!(atlas.vignetting_curve[0] > 0.98, "on-axis transmittance {}", atlas.vignetting_curve[0]);
        let corner_t = *atlas.vignetting_curve.last().unwrap();
        assert!(corner_t > 0.30, "corner transmittance {:.1}% must exceed 30%", corner_t * 100.0);
        assert!((atlas.material_tint_rgb[0] - 1.0).abs() < 1e-5 && atlas.material_haze < 1e-5);

        // 6. Both 2D cross-section and 3D isometric optical bench render cleanly.
        let png_2d = render_ray_diagram_png(&lens, 2.8, 720, 360).expect("2D diagram");
        assert_eq!(&png_2d[..8], b"\x89PNG\r\n\x1a\n");
        let png_3d = render_lens_3d_png(&lens, 2.8, 720, 420, Lens3dCamera::isometric()).expect("3D diagram");
        assert_eq!(&png_3d[..8], b"\x89PNG\r\n\x1a\n");
        let rgba_3d = render_lens_3d_iso_rgba(&lens, 2.8, 320, 180, [8, 9, 12, 255]);
        assert_eq!(rgba_3d.len(), 320 * 180 * 4);
    }

    #[test]
    fn kerr_reissner_and_material_optics_beer_lambert_and_mie_haze() {
        // 1. Kerr Spinning & Reissner-Nordström Charged catalog presets compute exact spin/charge & trace cleanly.
        let kerr = kerr_spin_50();
        let rn = reissner_charged_50();
        assert_eq!(kerr.id, "kerr-spin-50");
        assert_eq!(rn.id, "reissner-charged-50");
        assert!(find_lens("kerr-spin-50").is_some() && find_lens("reissner-charged-50").is_some());
        let mk = estimate_lens_mass(&kerr);
        let mr = estimate_lens_mass(&rn);
        assert!(mk.has_black_holes() && (mk.max_spin_dimensionless - 0.95).abs() < 1e-6);
        assert!(mk.total_spin_angular_momentum_js > 1e25 && mk.format_compact().contains("a*=+0.95"));
        assert!(mr.has_black_holes() && (mr.max_charge_dimensionless - 0.92).abs() < 1e-6);
        assert!(mr.total_charge_coulombs > 1e12 && mr.format_compact().contains("q=0.92"));

        // 2. Realistic material optics: Liquid Cheddar gives rich golden-amber Beer-Lambert tint + Mie haze;
        //    Melted Mozzarella gives milky-ivory Mie haze; Water gives cool-aqua red absorption;
        //    toggling `realistic_materials = false` restores pure lossless [1,1,1] tint and 0 haze!
        let mut cheddar_lens = zeiss_planar_50();
        for s in &mut cheddar_lens.surfaces {
            if !s.glass.is_air() {
                s.glass = Glass::liquid_cheddar();
            }
        }
        let mut mozz_lens = zeiss_planar_50();
        for s in &mut mozz_lens.surfaces {
            if !s.glass.is_air() {
                s.glass = Glass::melted_mozzarella();
            }
        }
        let mut water_lens = zeiss_planar_50();
        for s in &mut water_lens.surfaces {
            if !s.glass.is_air() {
                s.glass = Glass::water();
            }
        }

        let r_cheddar = measure_lens_material_response(&cheddar_lens, 2.0, 2.0, SpectralTarget::LinearSrgb);
        let r_mozz = measure_lens_material_response(&mozz_lens, 2.0, 2.0, SpectralTarget::LinearSrgb);
        let r_water = measure_lens_material_response(&water_lens, 2.0, 2.0, SpectralTarget::LinearSrgb);

        // Cheddar absorbs blue heavily and passes red/amber strongly + strong dairy haze!
        assert!(
            r_cheddar.tint_rgb[0] > r_cheddar.tint_rgb[1] * 1.4 && r_cheddar.tint_rgb[1] > r_cheddar.tint_rgb[2] * 3.0,
            "cheddar should have strong golden-amber tint, got {:?}",
            r_cheddar.tint_rgb
        );
        assert!(r_cheddar.haze > 0.50 && r_cheddar.blur_mm > 0.15, "cheddar haze={r_cheddar:?}");

        // Mozzarella has strong milky Mie haze and warm ivory transmission (far less blue absorption than cheddar).
        assert!(
            r_mozz.haze > r_cheddar.haze,
            "mozzarella ({}) should be milkier than cheddar ({})",
            r_mozz.haze,
            r_cheddar.haze
        );
        assert!(r_mozz.tint_rgb[2] > r_cheddar.tint_rgb[2] * 3.0, "mozzarella should be ivory, not orange");

        // Water absorbs red preferentially -> blue > green > red (pure aqua tint!) with virtually zero haze.
        assert!(
            r_water.tint_rgb[2] > r_water.tint_rgb[0] * 1.15 && r_water.haze < 0.05,
            "water should have clear aqua tint, got {r_water:?}"
        );

        // Toggling `realistic_materials = false` on a Liquid Cheddar lens turns it into lossless ideal dielectric!
        let cfg_ideal = PsfAtlasConfig {
            kernel_size: 17,
            num_fields: 3,
            num_defocus: 3,
            rays_per_wavelength: 128,
            spectral_target: SpectralTarget::LinearSrgb,
            realistic_materials: false,
        };
        let cfg_real = PsfAtlasConfig { realistic_materials: true, ..cfg_ideal.clone() };
        assert_ne!(
            LensPsfAtlas::compute_cache_key_for_lens(&cheddar_lens, 2.0, 2.0, &cfg_ideal),
            LensPsfAtlas::compute_cache_key_for_lens(&cheddar_lens, 2.0, 2.0, &cfg_real),
            "realistic_materials toggle must invalidate PSF cache key"
        );
        let atlas_ideal = generate_psf_atlas(&cheddar_lens, 2.0, 2.0, &cfg_ideal);
        let atlas_real = generate_psf_atlas(&cheddar_lens, 2.0, 2.0, &cfg_real);
        assert_eq!(atlas_ideal.material_tint_rgb, [1.0, 1.0, 1.0]);
        assert_eq!(atlas_ideal.material_haze, 0.0);
        assert_eq!(atlas_ideal.material_blur_mm, 0.0);
        assert!(atlas_real.material_tint_rgb[0] > atlas_real.material_tint_rgb[2] * 5.0);
        assert!(atlas_real.material_haze > 0.50);
    }

    #[test]
    fn ergolux_coulomblux_and_fromagelux_full_physics_verification() {
        // 1. Ergolux 50mm f/2.4 APO-Kerr: 40 pure Kerr BHs (a* = +0.98), balanced, horizon/D-shadow-safe,
        //    and spin genuinely participates in focusing & stigmatism!
        let ergo = ergolux_50();
        assert_eq!(ergo.elements, 0);
        assert!(ergo.unbalanced_primary_field().is_none());
        let (efl_x, efl_y, bfl_x, bfl_y) = ergo.analyze_paraxial_xy();
        assert!((efl_x - 50.0).abs() < 0.05 && (efl_y - 50.0).abs() < 0.05, "ergo efl=({efl_x},{efl_y})");
        assert!((bfl_x - bfl_y).abs() < 0.02 && bfl_x > 18.0, "ergo bfl=({bfl_x},{bfl_y})");
        let rms_ergo_24 = on_axis_rms_spot_mm(&ergo, 2.4, f64::INFINITY, LAMBDA_D_NM);
        let rms_ergo_28 = on_axis_rms_spot_mm(&ergo, 2.8, f64::INFINITY, LAMBDA_D_NM);
        assert!(rms_ergo_24 < 0.090 && rms_ergo_28 < 0.035, "ergo rms=({rms_ergo_24:.4}, {rms_ergo_28:.4})");
        let m_ergo = estimate_lens_mass(&ergo);
        assert_eq!(m_ergo.black_hole_count, 40);
        assert!((m_ergo.max_spin_dimensionless - 0.98).abs() < 1e-6);
        assert!(m_ergo.total_spin_angular_momentum_js > 1e31);
        // Ablation: zeroing Kerr spin shifts EFL substantially and breaks stigmatism!
        let mut ergo_nospin = ergo.clone();
        for s in &mut ergo_nospin.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                f.spin = 0.0;
            }
        }
        let (efl_ns_x, _, bfl_ns_x, bfl_ns_y) = ergo_nospin.analyze_paraxial_xy();
        assert!(
            (efl_ns_x - efl_x).abs() > 10.0 && (bfl_ns_x - bfl_ns_y).abs() > 5.0,
            "Kerr spin ablation must strongly alter EFL/stigmatism: efl={efl_ns_x}, bfl=({bfl_ns_x},{bfl_ns_y})"
        );

        // 2. Coulomblux 50mm f/2.0 APO-RN: 28 pure RN charged BHs (q = 0.98), faster f/2.0, balanced,
        //    strictly shadow-safe, and removing charge breaks shadow clearance & stigmatism!
        let coul = coulomblux_50();
        assert_eq!(coul.elements, 0);
        assert!(coul.unbalanced_primary_field().is_none());
        let (ce_x, ce_y, cb_x, cb_y) = coul.analyze_paraxial_xy();
        assert!((ce_x - 50.0).abs() < 0.05 && (ce_y - 50.0).abs() < 0.05, "coul efl=({ce_x},{ce_y})");
        assert!((cb_x - cb_y).abs() < 0.02 && cb_x > 20.0, "coul bfl=({cb_x},{cb_y})");
        let rms_coul_20 = on_axis_rms_spot_mm(&coul, 2.0, f64::INFINITY, LAMBDA_D_NM);
        let rms_coul_28 = on_axis_rms_spot_mm(&coul, 2.8, f64::INFINITY, LAMBDA_D_NM);
        assert!(rms_coul_20 < 0.050 && rms_coul_28 < 0.030, "coul rms=({rms_coul_20:.4}, {rms_coul_28:.4})");
        let m_coul = estimate_lens_mass(&coul);
        assert_eq!(m_coul.black_hole_count, 28);
        assert!((m_coul.max_charge_dimensionless - 0.98).abs() < 1e-6);
        assert!(m_coul.total_charge_coulombs > 1e15);
        // Ablation: zeroing charge introduces huge astigmatism!
        let mut coul_noq = coul.clone();
        for s in &mut coul_noq.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                f.charge = 0.0;
            }
        }
        let (q0_x, q0_y, _, _) = coul_noq.analyze_paraxial_xy();
        assert!((q0_x - q0_y).abs() > 4.0, "RN charge ablation must strongly alter astigmatism: ({q0_x},{q0_y})");

        // 3. Fromagelux 85mm f/4.0 ASPH: 4 pure-cheese elements (3 Cheddar + 1 Mozzarella), sharp even with
        //    realistic_materials = true (material_blur_mm <= 0.045 mm), warm Beer-Lambert cheddar tint!
        let cheese = fromagelux_85();
        assert_eq!(cheese.elements, 4);
        assert!(
            cheese
                .surfaces
                .iter()
                .filter(|s| matches!(s.kind, SurfaceKind::Refract { .. }) && !s.glass.is_air())
                .all(|s| s.glass.name == "Liquid Cheddar" || s.glass.name == "Melted Mozzarella"),
            "Fromagelux 85 must be 100% pure cheese elements"
        );
        let pc = cheese.analyze_paraxial();
        assert!((pc.efl_mm - 85.0).abs() < 0.3 && pc.bfl_mm > 25.0, "cheese paraxial={pc:?}");
        let (min_edge, worst_s) = min_surface_edge_clearance(&cheese);
        assert!(min_edge >= 0.08, "cheese min edge clearance {min_edge:.4}mm at s{worst_s} < 0.08mm");
        let rms_d = on_axis_rms_spot_mm(&cheese, 4.0, f64::INFINITY, LAMBDA_D_NM);
        assert!(rms_d < 0.008, "cheese d-line RMS {rms_d:.5}mm should be < 8 um");
        let mat = measure_lens_material_response(&cheese, 4.0, f64::INFINITY, SpectralTarget::LinearDisplayP3);
        assert!(
            mat.blur_mm <= 0.045,
            "cheese realistic blur_mm={} must stay <= 0.045 mm for sharp images",
            mat.blur_mm
        );
        assert!(
            mat.tint_rgb[0] / mat.tint_rgb[2] >= 1.25,
            "cheese must keep warm Beer-Lambert cheddar tint: {:?}",
            mat.tint_rgb
        );
    }

    #[test]
    fn radioactive_thoriated_apo_and_vintage_signature_verification() {
        // 1. Radioactive thoriated lenses: strong aged tea-amber Beer-Lambert blue absorption
        //    with ZERO Mie haze, and UV-bleached neutral transmission when ideal mode is used.
        let aero = kodak_aero_ektar_178();
        let takumar = super_takumar_50();
        assert!(aero.has_thoriated_glass() && takumar.has_thoriated_glass());
        assert_eq!(aero.optical_badge(), Some("☢ ThO₂"));
        assert_eq!(takumar.optical_badge(), Some("☢ ThO₂"));

        let mat_aero = measure_lens_material_response(&aero, 2.5, f64::INFINITY, SpectralTarget::LinearDisplayP3);
        let mat_tak = measure_lens_material_response(&takumar, 1.4, f64::INFINITY, SpectralTarget::LinearDisplayP3);
        assert!(
            mat_aero.tint_rgb[0] / mat_aero.tint_rgb[2] > 3.5 && mat_aero.haze == 0.0 && mat_aero.blur_mm == 0.0,
            "Aero-Ektar ThO2 response={mat_aero:?}"
        );
        assert!(
            mat_tak.tint_rgb[0] / mat_tak.tint_rgb[2] > 2.2 && mat_tak.haze == 0.0 && mat_tak.blur_mm == 0.0,
            "Super-Takumar ThO2 response={mat_tak:?}"
        );

        // 2. APO-Lanthar 50mm f/2: true apochromatic secondary-spectrum suppression.
        let apo = apo_lanthar_50();
        assert!(apo.has_fluorite_ed());
        let gd_shift = (paraxial_bfl_at_wl(&apo, LAMBDA_G_NM) - paraxial_bfl_at_wl(&apo, LAMBDA_D_NM)).abs();
        assert!(gd_shift < 0.05, "APO-Lanthar |bfl_g - bfl_d| = {gd_shift:.4} mm should be < 0.05 mm");

        // 3. Biogon 21mm f/4.5: orthoscopic near-zero distortion across 91.7° full frame.
        let bio = zeiss_biogon_21();
        let bio_dist = distortion_curve(&bio, f64::INFINITY, 6);
        assert!(bio_dist.last().unwrap().abs() < 0.01, "Biogon 21 corner distortion={:?}", bio_dist);

        // 4. Distagon 28mm f/2: true retrofocus SLR BFL > EFL.
        let dist28 = zeiss_distagon_28();
        let pd28 = dist28.analyze_paraxial();
        assert!(pd28.bfl_mm > pd28.efl_mm * 1.2, "Distagon 28 must be retrofocus: {pd28:?}");

        // 5. Ultra-fast f/0.7 NASA Planar & f/0.95 Noctilux trace cleanly with huge entrance pupils.
        let nasa = zeiss_planar_50_f07();
        let noct = leica_noctilux_50();
        assert!(nasa.analyze_paraxial().entrance_pupil_radius_mm > 35.0);
        assert!(noct.analyze_paraxial().entrance_pupil_radius_mm > 26.0);
    }
}
