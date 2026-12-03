//! Physically-simulated, ray-traced photographic film emulsion engine for ErisCamera.
//!
//! Models the complete photochemical and optical pipeline of real silver-halide photographic film:
//! - [`spectral`]: 7-wavelength scene SPD reconstruction (`[440, 470, 505, 545, 585, 620, 655]` nm),
//!   emulsion spectral sensitivities (C-41, ECN-2, E-6, panchromatic B&W), subtractive chromogenic
//!   CMY dye absorption spectra with integral orange coupler mask, Beer-Lambert spectral transmission,
//!   Kodak Endura RA-4 paper, and Noritsu HS-1800 / Fujifilm Frontier SP-3000 narrowband LED scanners.
//! - [`emulsion`]: Multi-layer emulsion stack (`Overcoat / Blue / Yellow Filter / Green / Red / Base / Backing`)
//!   with a deterministic 3D stratified Monte-Carlo photon ray-tracer computing physical Mie
//!   irradiation and unpolarized Fresnel + Total Internal Reflection (`θ_c ≈ 42.1°`) halation profiles.
//! - [`chemistry`]: Per-layer Hurter-Driffield (H&D) sensitometry, push/pull development, DIR chemical
//!   interlayer coupling, Schwarzschild long-exposure reciprocity failure, white-point-calibrated
//!   evaluation, and parallel `rayon` log-shaper 3D LUT baking (`-10 EV..=+6 EV` around `0.18`).
//! - [`grain`]: Film gate formats (`HalfFrame` through `LargeFormat4x5`), tabular vs cubic crystal
//!   morphology, exposure-dependent RMS granularity envelope, and 16-byte-aligned WGSL uniform packing.
//! - [`catalog`]: 16 sensitometrically calibrated film stocks and `.erisfilm` JSON preset I/O.
//! - [`gpu`]: Ready-to-upload [`FilmGpuPackage`] bundling 3D LUT, 1D halation PSF, irradiation sigma,
//!   grain uniforms, and a deterministic 64-bit cache key.
//! - [`diagram`]: Pure-Rust dark-instrument sensitometric H&D & emulsion cross-section rasterizer.

pub mod catalog;
pub mod chemistry;
pub mod diagram;
pub mod emulsion;
pub mod error;
pub mod gpu;
pub mod grain;
pub mod lab;
pub mod spectral;

pub use catalog::{
    ERISFILM_SCHEMA_VERSION, ErisFilmDocument, FilmStock, builtin_films, find_film, load_erisfilm, save_erisfilm,
};
pub use chemistry::{
    CalibratedFilmEvaluator, Film3dLut, FilmOutputMode, FilmProcess, FilmProcessSettings, HdCurve, LUT_LOG2_MAX,
    LUT_LOG2_MIN, LUT_MID_GRAY, bake_film_3d_lut, evaluate_film_color, linear_to_lut_coord, lut_coord_to_linear,
    reciprocity_multipliers,
};
pub use diagram::{render_film_diagram_png, render_film_hd_card_rgba, render_film_hd_card_rgba_with_bg};
pub use emulsion::{
    AntiHalationBacking, EmulsionPsf, EmulsionStack, FilmBaseMaterial, HALATION_MAX_RADIUS_UM, HALATION_PROFILE_BINS,
    fresnel_unpolarized, trace_emulsion_psf, trace_emulsion_psf_rays,
};
pub use error::FilmError;
pub use gpu::{
    DEFAULT_LUT_SIZE, FilmGpuPackage, FilmShaderHeaderUniforms, HALATION_SAMPLES, LIVE_LUT_SIZE, compute_package_hash,
    compute_package_hash_with_lut_size,
};
pub use grain::{FilmFormat, FilmGrainGpuParams, GrainMorphology, GrainSpec};
pub use lab::{CrystalMaterial, exotic_films, format_film_lab_telemetry};
pub use spectral::{
    CIE_1931_2DEG_CMF, CIE_D65_SPD, CIE_D65_XYZ, DyePreset, DyeSet, FRONTIER_SP3000_LED, NORITSU_HS1800_LED,
    NUM_WAVELENGTHS, Ra4PrintPaper, SpectralProfile, SpectralSensitivity, WAVELENGTH_WEIGHTS_NM, WAVELENGTHS_NM,
    WorkingColorSpace, blackbody_spd, display_p3_to_spectrum, rgb_to_spectrum, scan_channel_transmittance,
    spectrum_to_xyz, srgb_to_spectrum, xyz_to_linear_rgb,
};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn catalog_contains_16_unique_stocks_and_resolves_aliases() {
        let films = builtin_films();
        assert_eq!(films.len(), 16, "expected 16 built-in film stocks");

        let mut ids = HashSet::new();
        for f in &films {
            assert!(ids.insert(f.id.clone()), "duplicate film stock id: {}", f.id);
            assert!(find_film(&f.id).is_some(), "failed canonical lookup for {}", f.id);
        }

        let expected_aliases = [
            ("portra", "kodak-portra-400"),
            ("portra400", "kodak-portra-400"),
            ("PORTRA-160", "kodak-portra-160"),
            ("gold", "kodak-gold-200"),
            ("ektar", "kodak-ektar-100"),
            ("pro400h", "fuji-pro-400h"),
            ("superia", "fuji-superia-400"),
            ("vision3", "kodak-vision3-500t"),
            ("cinestill", "cinestill-800t"),
            ("800t", "cinestill-800t"),
            ("250d", "kodak-vision3-250d"),
            ("velvia", "fuji-velvia-50"),
            ("provia", "fuji-provia-100f"),
            ("ektachrome", "kodak-ektachrome-e100"),
            ("trix", "kodak-trix-400"),
            ("hp5", "ilford-hp5-400"),
            ("tmax", "kodak-tmax-100"),
            ("delta3200", "ilford-delta-3200"),
        ];
        for (alias, expected_id) in expected_aliases {
            let found = find_film(alias).unwrap_or_else(|| panic!("alias {alias:?} not found"));
            assert_eq!(found.id, expected_id, "alias {alias:?} resolved to {}", found.id);
        }
        assert!(find_film("nonexistent-stock-999").is_none());
    }

    #[test]
    fn fresnel_tir_halation_cinestill_and_strip_remjet_dominate_vision3() {
        let v3 = find_film("kodak-vision3-500t").unwrap();
        let cs = find_film("cinestill-800t").unwrap();

        let pkg_v3 = FilmGpuPackage::build(&v3, &FilmProcessSettings::default());
        let pkg_v3_stripped =
            FilmGpuPackage::build(&v3, &FilmProcessSettings { strip_remjet: true, ..FilmProcessSettings::default() });
        let pkg_cs = FilmGpuPackage::build(&cs, &FilmProcessSettings::default());

        // Cinestill 800T & Vision3 with strip_remjet=true produce dramatic halation >> Vision3 with remjet.
        assert!(
            pkg_cs.halation_energy_rgb[0] > pkg_v3.halation_energy_rgb[0] * 20.0,
            "Cinestill R={} vs Vision3 R={}",
            pkg_cs.halation_energy_rgb[0],
            pkg_v3.halation_energy_rgb[0]
        );
        assert!(
            pkg_v3_stripped.halation_energy_rgb[0] > pkg_v3.halation_energy_rgb[0] * 20.0,
            "Stripped V3 R={} vs Vision3 R={}",
            pkg_v3_stripped.halation_energy_rgb[0],
            pkg_v3.halation_energy_rgb[0]
        );

        // Strong Red >> Green >> Blue halation hierarchy.
        assert!(pkg_cs.halation_energy_rgb[0] > pkg_cs.halation_energy_rgb[1] * 2.5);
        assert!(pkg_cs.halation_energy_rgb[1] > pkg_cs.halation_energy_rgb[2] * 5.0);

        // TIR peak ring sits right near analytical `2 * 0.125 mm * tan(42.15 deg) ≈ 0.226 mm` (+ emulsion spread).
        assert!(
            pkg_cs.tir_peak_radius_mm >= 0.20 && pkg_cs.tir_peak_radius_mm <= 0.34,
            "unexpected TIR peak radius {} mm",
            pkg_cs.tir_peak_radius_mm
        );

        // Finite, non-negative 64-bin 1D radial profile.
        assert_eq!(pkg_cs.halation_profile_rgba32f.len(), HALATION_SAMPLES);
        for px in &pkg_cs.halation_profile_rgba32f {
            for &v in px {
                assert!(v.is_finite() && v >= 0.0);
            }
        }
    }

    #[test]
    fn neutral_18_percent_gray_balance_across_all_16_stocks() {
        let gray = [0.18_f32, 0.18, 0.18];
        for stock in builtin_films() {
            for mode in [FilmOutputMode::NoritsuScan, FilmOutputMode::FrontierScan, FilmOutputMode::Ra4Print] {
                let settings = FilmProcessSettings { output_mode: mode, ..FilmProcessSettings::default() };
                let out = evaluate_film_color(&stock, &settings, gray);
                for &v in &out {
                    assert!(v.is_finite() && v > 0.05 && v < 0.40, "{} {mode:?} gray={out:?}", stock.id);
                }

                let spread = (out[0] - out[1]).abs().max((out[1] - out[2]).abs()).max((out[0] - out[2]).abs());
                if stock.process.is_monochrome() {
                    assert!(spread < 1e-5, "B&W {} {mode:?} not strictly neutral: {out:?}", stock.id);
                    // Also check chromatic input produces exact R == G == B for B&W!
                    let chrom = evaluate_film_color(&stock, &settings, [0.55, 0.14, 0.08]);
                    let c_spread =
                        (chrom[0] - chrom[1]).abs().max((chrom[1] - chrom[2]).abs()).max((chrom[0] - chrom[2]).abs());
                    assert!(c_spread < 1e-5, "B&W {} {mode:?} chromatic not monochrome: {chrom:?}", stock.id);
                } else {
                    assert!(spread < 0.015, "color stock {} {mode:?} gray spread {spread} too high: {out:?}", stock.id);
                    assert!(
                        (out[1] - 0.18).abs() < 0.02,
                        "color stock {} {mode:?} mid-gray luminance drifted: {out:?}",
                        stock.id
                    );
                }
            }
        }

        // Verify RawNegative shows orange-masked inversion on C-41 color negative.
        let portra = find_film("portra").unwrap();
        let raw_settings = FilmProcessSettings { output_mode: FilmOutputMode::RawNegative, ..Default::default() };
        let raw_dark_scene = evaluate_film_color(&portra, &raw_settings, [0.005, 0.005, 0.005]);
        let raw_bright_scene = evaluate_film_color(&portra, &raw_settings, [1.5, 1.5, 1.5]);
        // Unexposed negative transmits warm amber-orange (`R > G > B`) and is brighter than exposed negative!
        assert!(raw_dark_scene[0] > raw_dark_scene[1] && raw_dark_scene[1] > raw_dark_scene[2]);
        assert!(raw_dark_scene[1] > raw_bright_scene[1] * 2.0);
    }

    #[test]
    fn hd_monotonicity_push_pull_contrast_and_schwarzschild_reciprocity() {
        for stock in builtin_films() {
            for curve in &stock.hd_curves {
                let mut prev = f64::NEG_INFINITY;
                for i in -30..=30 {
                    let x = (i as f64) * 0.15;
                    let d = curve.evaluate(x);
                    assert!(d.is_finite() && d >= curve.d_min as f64 - 1e-6 && d <= curve.d_max as f64 + 1e-6);
                    assert!(d >= prev, "{} curve not monotonic at log10_h={x}: {d} < {prev}", stock.id);
                    prev = d;
                }
            }
        }

        // Push/pull development (+2 > 0 > -1 in H&D gamma, end-to-end midtone contrast, and grain RMS).
        let hp5 = find_film("hp5").unwrap();
        let pull_curve = hp5.hd_curves[1].with_push_pull(-1.0);
        let std_curve = hp5.hd_curves[1].with_push_pull(0.0);
        let push_curve = hp5.hd_curves[1].with_push_pull(2.0);
        assert!(push_curve.gamma > std_curve.gamma && std_curve.gamma > pull_curve.gamma);
        assert!(push_curve.d_min > std_curve.d_min);

        let contrast_ratio = |push: f32| -> f32 {
            let s = FilmProcessSettings { push_pull_stops: push, ..Default::default() };
            let eval = CalibratedFilmEvaluator::new(&hp5, s);
            let hi = eval.evaluate([0.36, 0.36, 0.36])[1];
            let lo = eval.evaluate([0.09, 0.09, 0.09])[1];
            hi / lo.max(1e-5)
        };
        let c_pull = contrast_ratio(-1.0);
        let c_std = contrast_ratio(0.0);
        let c_push = contrast_ratio(2.0);
        assert!(c_push > c_std && c_std > c_pull, "contrast pull={c_pull} std={c_std} push={c_push}");

        let g_pull = hp5.grain_spec.effective_rms(FilmFormat::FullFrame35mm, -1.0, 1.0);
        let g_std = hp5.grain_spec.effective_rms(FilmFormat::FullFrame35mm, 0.0, 1.0);
        let g_push = hp5.grain_spec.effective_rms(FilmFormat::FullFrame35mm, 2.0, 1.0);
        assert!(g_push > g_std && g_std > g_pull, "grain pull={g_pull} std={g_std} push={g_push}");

        // Schwarzschild reciprocity failure: 30s exposure attenuates brightness relative to 1/125s.
        let velvia = find_film("velvia").unwrap();
        let fast = evaluate_film_color(
            &velvia,
            &FilmProcessSettings { shutter_time_s: Some(1.0 / 125.0), ..Default::default() },
            [0.18, 0.18, 0.18],
        );
        let long = evaluate_film_color(
            &velvia,
            &FilmProcessSettings { shutter_time_s: Some(30.0), ..Default::default() },
            [0.18, 0.18, 0.18],
        );
        assert!(long[1] < fast[1] * 0.70, "expected strong 30s reciprocity darkening: fast={fast:?} long={long:?}");
        // Velvia 50 has lower green reciprocity exponent `p_G < p_R, p_B` -> authentic magenta shift on 30s exposure!
        assert!(long[1] < long[0] && long[1] < long[2], "expected Velvia magenta reciprocity shift: {long:?}");
    }

    #[test]
    fn format_grain_scaling_and_monochrome_chroma_coupling() {
        let portra = find_film("portra").unwrap();
        let trix = find_film("trix").unwrap();

        let rms_for = |fmt: FilmFormat| {
            portra.grain_spec.to_gpu_params(fmt, 0.0, 1.0, portra.process.is_monochrome()).effective_rms()
        };
        assert!(rms_for(FilmFormat::LargeFormat4x5) < rms_for(FilmFormat::MediumFormat6x7));
        assert!(rms_for(FilmFormat::MediumFormat6x7) < rms_for(FilmFormat::FullFrame35mm));
        assert!(rms_for(FilmFormat::FullFrame35mm) < rms_for(FilmFormat::HalfFrame));

        let g_bw = trix.grain_spec.to_gpu_params(FilmFormat::FullFrame35mm, 0.0, 1.0, true);
        let g_col = portra.grain_spec.to_gpu_params(FilmFormat::FullFrame35mm, 0.0, 1.0, false);
        assert_eq!(g_bw.chroma_coupling(), 0.0);
        assert!(g_bw.is_monochrome());
        assert!(g_col.chroma_coupling() > 0.25);
        assert!(!g_col.is_monochrome());
    }

    #[test]
    fn baked_3d_lut_matches_direct_cpu_evaluation_across_color_checker() {
        // Representative Macbeth ColorChecker linear-sRGB patches + deep shadow + bright highlight.
        let patches: [[f32; 3]; 12] = [
            [0.18, 0.18, 0.18], // 18% neutral gray (exact node on 33^3 LUT!)
            [0.03, 0.03, 0.03], // dark shadow gray
            [0.65, 0.65, 0.65], // bright neutral
            [2.40, 2.20, 1.95], // HDR warm specular highlight (+3.7 EV)
            [0.42, 0.24, 0.17], // light skin
            [0.17, 0.10, 0.07], // dark skin
            [0.12, 0.22, 0.39], // blue sky
            [0.11, 0.19, 0.08], // foliage
            [0.48, 0.08, 0.06], // vivid red
            [0.68, 0.56, 0.07], // yellow
            [0.08, 0.34, 0.14], // green
            [0.34, 0.10, 0.26], // magenta
        ];

        for stock in builtin_films() {
            for mode in [FilmOutputMode::NoritsuScan, FilmOutputMode::FrontierScan, FilmOutputMode::Ra4Print] {
                let settings = FilmProcessSettings { output_mode: mode, ..Default::default() };
                let eval = CalibratedFilmEvaluator::new(&stock, settings);
                let lut = bake_film_3d_lut(&stock, &settings, DEFAULT_LUT_SIZE);
                assert_eq!(lut.data.len(), DEFAULT_LUT_SIZE * DEFAULT_LUT_SIZE * DEFAULT_LUT_SIZE);

                let mut max_err = 0.0_f32;
                for &rgb in &patches {
                    let direct = eval.evaluate(rgb);
                    let sampled = lut.sample_trilinear(rgb);
                    for c in 0..3 {
                        let err = (direct[c] - sampled[c]).abs();
                        max_err = max_err.max(err);
                    }
                }
                assert!(max_err < 0.015, "{} {mode:?} 3D LUT max_err = {max_err:.5} exceeded 0.015", stock.id);
            }
        }
    }

    #[test]
    fn tir_ring_radius_scales_with_physical_base_thickness_and_refractive_index() {
        // 125 µm TAC (n = 1.49): θ_c = 42.16°, 2 * 125 * tan(θ_c) = 226.3 µm
        let tac_125 = EmulsionStack::cinestill_stripped_125();
        // 100 µm Estar/PET (n = 1.54): θ_c = 40.49°, 2 * 100 * tan(θ_c) = 170.8 µm
        let estar_100 = EmulsionStack { base_thickness_um: 100.0, n_base: 1.54, ..tac_125 };

        let psf_tac = trace_emulsion_psf(&tac_125);
        let psf_estar = trace_emulsion_psf(&estar_100);

        assert!(
            psf_estar.tir_peak_radius_um < psf_tac.tir_peak_radius_um - 30.0,
            "100µm Estar TIR peak ({} µm) should be substantially smaller than 125µm TAC ({} µm)",
            psf_estar.tir_peak_radius_um,
            psf_tac.tir_peak_radius_um
        );
        assert!(
            psf_estar.tir_peak_radius_um >= psf_estar.theoretical_tir_radius_um * 0.90
                && psf_estar.tir_peak_radius_um <= psf_estar.theoretical_tir_radius_um * 1.45,
            "Estar TIR peak {} µm outside expected window around {} µm",
            psf_estar.tir_peak_radius_um,
            psf_estar.theoretical_tir_radius_um
        );
    }

    #[test]
    fn stocks_and_output_modes_produce_distinct_authentic_color_and_contrast_signatures() {
        let portra160 = find_film("portra160").unwrap();
        let portra400 = find_film("portra400").unwrap();
        let ektar = find_film("ektar").unwrap();
        let velvia = find_film("velvia").unwrap();
        let gold = find_film("gold").unwrap();
        let vision3 = find_film("vision3").unwrap();

        let chroma = |rgb: [f32; 3]| -> f32 {
            let max = rgb[0].max(rgb[1]).max(rgb[2]);
            let min = rgb[0].min(rgb[1]).min(rgb[2]);
            (max - min) / max.max(1e-5)
        };

        let settings = FilmProcessSettings::default();
        let red_patch = [0.45, 0.10, 0.08];
        let c_portra160 = chroma(evaluate_film_color(&portra160, &settings, red_patch));
        let c_ektar = chroma(evaluate_film_color(&ektar, &settings, red_patch));
        let c_velvia = chroma(evaluate_film_color(&velvia, &settings, red_patch));
        assert!(
            c_ektar > c_portra160 && c_velvia > c_portra160,
            "expected Ektar ({c_ektar:.3}) & Velvia ({c_velvia:.3}) > Portra 160 ({c_portra160:.3}) chroma"
        );

        // Frontier SP-3000 produces steeper midtone contrast than Noritsu HS-1800 on the same stock.
        let ratio_for_mode = |mode: FilmOutputMode| -> f32 {
            let eval = CalibratedFilmEvaluator::new(
                &portra400,
                FilmProcessSettings { output_mode: mode, ..Default::default() },
            );
            eval.evaluate([0.36, 0.36, 0.36])[1] / eval.evaluate([0.09, 0.09, 0.09])[1].max(1e-5)
        };
        assert!(ratio_for_mode(FilmOutputMode::FrontierScan) > ratio_for_mode(FilmOutputMode::NoritsuScan));

        // Exposure compensation moves output monotonically (-2 EV < 0 EV < +2 EV).
        let dark = evaluate_film_color(
            &portra400,
            &FilmProcessSettings { exposure_comp_ev: -2.0, ..Default::default() },
            [0.18, 0.18, 0.18],
        )[1];
        let mid = evaluate_film_color(&portra400, &settings, [0.18, 0.18, 0.18])[1];
        let bright = evaluate_film_color(
            &portra400,
            &FilmProcessSettings { exposure_comp_ev: 2.0, ..Default::default() },
            [0.18, 0.18, 0.18],
        )[1];
        assert!(dark < mid && mid < bright, "exp comp not monotonic: {dark} < {mid} < {bright}");

        // Vision3 500T tungsten stock exhibits cooler shadow balance than Kodak Gold 200 in deep shadows.
        let shadow_rgb = [0.025, 0.025, 0.025];
        let s_500t = evaluate_film_color(&vision3, &settings, shadow_rgb);
        let s_gold = evaluate_film_color(&gold, &settings, shadow_rgb);
        let cool_500t = s_500t[2] / s_500t[0].max(1e-5);
        let cool_gold = s_gold[2] / s_gold[0].max(1e-5);
        assert!(
            cool_500t > cool_gold,
            "expected Vision3 500T cooler shadows ({cool_500t:.3}) than Gold 200 ({cool_gold:.3})"
        );
    }

    #[test]
    fn diagrams_render_cleanly_across_all_processes_and_reject_tiny_sizes() {
        for id in ["kodak-portra-400", "kodak-vision3-500t", "cinestill-800t", "fuji-velvia-50", "kodak-trix-400"] {
            let stock = find_film(id).unwrap();
            let png = render_film_diagram_png(&stock, &FilmProcessSettings::default(), 320, 180)
                .unwrap_or_else(|e| panic!("failed diagram for {id}: {e}"));
            assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
        }
        let portra = find_film("portra").unwrap();
        assert!(render_film_diagram_png(&portra, &FilmProcessSettings::default(), 32, 32).is_err());
    }

    #[test]
    fn print_physics_telemetry_summary() {
        let v3 = find_film("kodak-vision3-500t").unwrap();
        let cs = find_film("cinestill-800t").unwrap();
        let portra = find_film("kodak-portra-400").unwrap();
        let velvia = find_film("fuji-velvia-50").unwrap();
        let hp5 = find_film("ilford-hp5-400").unwrap();

        let psf_v3 = trace_emulsion_psf(&v3.emulsion);
        let psf_sv3 = trace_emulsion_psf(&v3.emulsion.with_strip_remjet(true));
        let psf_cs = trace_emulsion_psf(&cs.emulsion);
        let psf_p = trace_emulsion_psf(&portra.emulsion);
        let psf_estar = trace_emulsion_psf(&EmulsionStack { base_thickness_um: 100.0, n_base: 1.54, ..cs.emulsion });

        println!(
            "HALATION Vision3 500T (Remjet):   E_rgb={:?} irrad_um={:?}",
            psf_v3.integrated_halation_rgb, psf_v3.irradiation_sigma_um
        );
        println!(
            "HALATION Vision3 500T (Stripped): E_rgb={:?} tir_peak={:.1}um (theor={:.1}um)",
            psf_sv3.integrated_halation_rgb, psf_sv3.tir_peak_radius_um, psf_sv3.theoretical_tir_radius_um
        );
        println!(
            "HALATION CineStill 800T (Air):    E_rgb={:?} tir_peak={:.1}um (theor={:.1}um) irrad_um={:?}",
            psf_cs.integrated_halation_rgb,
            psf_cs.tir_peak_radius_um,
            psf_cs.theoretical_tir_radius_um,
            psf_cs.irradiation_sigma_um
        );
        println!(
            "HALATION Portra 400 (AHU):        E_rgb={:?} irrad_um={:?}",
            psf_p.integrated_halation_rgb, psf_p.irradiation_sigma_um
        );
        println!(
            "HALATION 100um Estar (n=1.54):    tir_peak={:.1}um (theor={:.1}um)",
            psf_estar.tir_peak_radius_um, psf_estar.theoretical_tir_radius_um
        );

        let fast = evaluate_film_color(
            &velvia,
            &FilmProcessSettings { shutter_time_s: Some(1.0 / 125.0), ..Default::default() },
            [0.18, 0.18, 0.18],
        );
        let long = evaluate_film_color(
            &velvia,
            &FilmProcessSettings { shutter_time_s: Some(30.0), ..Default::default() },
            [0.18, 0.18, 0.18],
        );
        println!("RECIPROCITY Velvia 50: 1/125s={fast:?} vs 30s={long:?}");

        let g_lf = hp5.grain_spec.effective_rms(FilmFormat::LargeFormat4x5, 0.0, 1.0);
        let g_mf = hp5.grain_spec.effective_rms(FilmFormat::MediumFormat6x7, 0.0, 1.0);
        let g_35 = hp5.grain_spec.effective_rms(FilmFormat::FullFrame35mm, 0.0, 1.0);
        let g_hf = hp5.grain_spec.effective_rms(FilmFormat::HalfFrame, 0.0, 1.0);
        println!("GRAIN HP5+ RMS: 4x5={g_lf:.2} < 6x7={g_mf:.2} < 35mm={g_35:.2} < Half={g_hf:.2}");

        assert!(psf_cs.integrated_halation_rgb[0] > 0.05);
    }

    #[test]
    fn gpu_package_hash_is_deterministic_and_tracks_changes() {
        let portra = find_film("portra").unwrap();
        let gold = find_film("gold").unwrap();
        let s0 = FilmProcessSettings::default();
        let s_push = FilmProcessSettings { push_pull_stops: 1.5, ..s0 };
        let s_remjet = FilmProcessSettings { strip_remjet: true, ..s0 };

        let pkg = FilmGpuPackage::build(&portra, &s0);
        assert_eq!(pkg.package_hash(), compute_package_hash(&portra, &s0));
        assert_ne!(pkg.package_hash(), compute_package_hash(&gold, &s0));
        assert_ne!(pkg.package_hash(), compute_package_hash(&portra, &s_push));
        assert_ne!(pkg.package_hash(), compute_package_hash(&portra, &s_remjet));
        assert_eq!(pkg.lut_bytes().len(), DEFAULT_LUT_SIZE.pow(3) * 16);
        assert_eq!(pkg.halation_profile_bytes().len(), HALATION_SAMPLES * 16);
    }

    #[test]
    fn erisfilm_json_roundtrip_and_diagram_png_validity() {
        let stock = find_film("cinestill-800t").unwrap();
        let tmp_path = std::env::temp_dir().join("eriscamera_film_roundtrip_test.erisfilm");
        save_erisfilm(&stock, &tmp_path).expect("save_erisfilm failed");
        let loaded = load_erisfilm(&tmp_path).expect("load_erisfilm failed");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(loaded, stock);

        // Render compact card RGBA and full PNG diagram.
        let settings = FilmProcessSettings { push_pull_stops: 1.0, ..Default::default() };
        let rgba = render_film_hd_card_rgba(&stock, &settings, 320, 180);
        assert_eq!(rgba.len(), 320 * 180 * 4);
        // Ensure curves & emulsion bands actually painted distinct colors over the dark canvas.
        let non_bg_pixels =
            rgba.as_chunks::<4>().0.iter().filter(|px| px[0] != 12 || px[1] != 15 || px[2] != 22).count();
        assert!(non_bg_pixels > 5_000, "diagram rendered too few non-background pixels: {non_bg_pixels}");

        let png_bytes = render_film_diagram_png(&stock, &settings, 640, 360).expect("PNG render failed");
        assert!(png_bytes.len() > 256);
        assert_eq!(&png_bytes[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");

        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let reader = decoder.read_info().expect("PNG decode header failed");
        assert_eq!(reader.info().width, 640);
        assert_eq!(reader.info().height, 360);
    }

    #[test]
    fn exotic_films_crystals_mirror_backing_and_live_bake_physics() {
        let exotics = exotic_films();
        assert_eq!(exotics.len(), 8);
        let settings = FilmProcessSettings::default();

        for stock in &exotics {
            assert!(find_film(&stock.id).is_some(), "exotic {} not found", stock.id);
            let pkg = FilmGpuPackage::build_live(stock, &settings);
            assert_eq!(pkg.lut_size as usize, LIVE_LUT_SIZE);
            assert_eq!(pkg.lut_rgba32f.len(), LIVE_LUT_SIZE.pow(3));
            for px in &pkg.lut_rgba32f {
                for &v in px {
                    assert!(v.is_finite() && v >= 0.0, "non-finite LUT value in {}", stock.id);
                }
            }
            let png = render_film_diagram_png(stock, &settings, 480, 270).expect("exotic diagram failed");
            assert!(png.len() > 200);
        }

        // Cyanotype Prussian Blue: mid-gray develops intensely blue (`B > G > R`), deep shadows darken
        // to navy-indigo, highlights brighten toward cotton paper, and GPU package keeps color!
        let cyano = find_film("cyanotype").unwrap();
        let c_shd = evaluate_film_color(&cyano, &settings, [0.02, 0.02, 0.02]);
        let c_mid = evaluate_film_color(&cyano, &settings, [0.18, 0.18, 0.18]);
        let c_hi = evaluate_film_color(&cyano, &settings, [0.90, 0.90, 0.90]);
        assert!(c_mid[2] > c_mid[1] && c_mid[1] > c_mid[0], "Cyanotype should be Prussian Blue: {c_mid:?}");
        assert!(
            c_shd[2] < c_mid[2] && c_hi[2] > c_mid[2] * 1.4,
            "Cyanotype tonal range: {c_shd:?} < {c_mid:?} < {c_hi:?}"
        );
        let pkg_cyano = FilmGpuPackage::build_live(&cyano, &settings);
        assert!(
            !pkg_cyano.is_monochrome && !pkg_cyano.grain_params.is_monochrome(),
            "Cyanotype must keep Prussian Blue color on GPU!"
        );
        assert_eq!(pkg_cyano.grain_params.chroma_coupling(), 0.0, "Cyanotype should keep monochrome pigment grain");

        // Radioactive Uranotype 1858: mid-gray develops rich brick-red terracotta (`R > G > B`) on GPU.
        let urano = find_film("uranotype").unwrap();
        let u_mid = evaluate_film_color(&urano, &settings, [0.18, 0.18, 0.18]);
        assert!(u_mid[0] > u_mid[1] && u_mid[1] > u_mid[2], "Uranotype should be terracotta red: {u_mid:?}");
        assert!(!FilmGpuPackage::build_live(&urano, &settings).is_monochrome);
        // Pure silver Tri-X must still remain strictly monochrome on GPU!
        let trix = find_film("trix").unwrap();
        assert!(FilmGpuPackage::build_live(&trix, &settings).is_monochrome);

        // CheddarChrome 200: golden molten warmth (`R > G > B`).
        let cheddar = find_film("cheddar").unwrap();
        let ch_mid = evaluate_film_color(&cheddar, &settings, [0.18, 0.18, 0.18]);
        assert!(ch_mid[0] > ch_mid[2] * 1.4, "CheddarChrome should be golden-warm: {ch_mid:?}");

        // Aerochrome III IR: green foliage (`[0.08, 0.35, 0.06]`) turns fiery crimson (`R > G`).
        let aero = find_film("aerochrome").unwrap();
        let foliage = evaluate_film_color(&aero, &settings, [0.08, 0.35, 0.06]);
        assert!(foliage[0] > foliage[1] * 1.25, "Aerochrome IR foliage should shift crimson: {foliage:?}");

        // Perovskite Q-Dot on Mirror backing produces strong rear-mirror halation (>10× Vision3 Remjet).
        let qdot = find_film("perovskite").unwrap();
        let v3 = find_film("vision3").unwrap();
        let pkg_q = FilmGpuPackage::build(&qdot, &settings);
        let pkg_v3 = FilmGpuPackage::build(&v3, &settings);
        assert!(
            pkg_q.halation_energy_rgb[0] > pkg_v3.halation_energy_rgb[0] * 10.0,
            "Mirror backing halation R={} vs Remjet R={}",
            pkg_q.halation_energy_rgb[0],
            pkg_v3.halation_energy_rgb[0]
        );

        // All 12 CrystalMaterials & 7 FilmBaseMaterials & 15 DyePresets apply & evaluate cleanly!
        for &mat in &CrystalMaterial::ALL {
            let mut custom = find_film("portra").unwrap();
            custom.apply_crystal_material(mat, true);
            let out = evaluate_film_color(&custom, &settings, [0.22, 0.18, 0.14]);
            assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0), "crystal {mat:?} failed: {out:?}");
            let tel = format_film_lab_telemetry(&custom, &settings);
            assert!(tel.contains(mat.short_label()), "telemetry={tel}");
        }
        for &base in &FilmBaseMaterial::ALL {
            let mut custom = find_film("cinestill").unwrap();
            custom.apply_base_material(base);
            let psf = trace_emulsion_psf_rays(&custom.emulsion, 1_200);
            assert!(psf.tir_peak_radius_um.is_finite() && psf.tir_peak_radius_um >= 0.0);
        }
        for &dye in &DyePreset::ALL {
            let mut custom = find_film("portra").unwrap();
            custom.apply_dye_preset(dye);
            let out = evaluate_film_color(&custom, &settings, [0.18, 0.18, 0.18]);
            assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0), "dye {dye:?} failed: {out:?}");
        }

        // Procedural wacky film synthesizer builds distinct, valid, JSON-roundtrippable stocks!
        let r1 = FilmStock::randomize_wacky(42);
        let r2 = FilmStock::randomize_wacky(1337);
        assert_ne!(r1.id, r2.id);
        let json = r1.to_json_pretty().unwrap();
        assert_eq!(FilmStock::from_json(&json).unwrap(), r1);
    }
}
