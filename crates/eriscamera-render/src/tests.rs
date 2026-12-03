use eriscamera_depth::{DepthMap, DistanceMapping, FocalSource};
use eriscamera_image::{ColorSpace, LinearRgbImage, ToneMapCurve};
use eriscamera_optics::{
    Glass, LensPsfAtlas, PerspectiveMode, PsfAtlasConfig, SpectralTarget, SurfaceKind, einstein_grav_50,
    generate_psf_atlas, helios_44_2_58, hypercentric_35, kerr_spin_50, leica_summilux_35, reissner_charged_50,
    schwarzschild_quad_50, singulux_50, veselago_meta_50, zeiss_planar_50,
};

use crate::{BokehQuality, OpticalRenderer, RenderParams, ViewMode};

/// Minimal test-only optical bench calibration chart (3 depth planes: 0.55 m near target,
/// 1.25 m neutral bar-chart target, and 4.5 m+ background point sources) for verifying GPU
/// focus racking, bokeh expansion, stop-down, white balance, and absorption mathematically.
fn make_optical_calibration_scene(w: u32, h: u32) -> (LinearRgbImage, DepthMap) {
    let aspect = w as f32 / h as f32;
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    let mut meters = vec![5.0_f32; (w as usize) * (h as usize)];

    const POINTS: &[(f32, f32, [f32; 3])] = &[
        (0.10, 0.14, [10.0, 5.5, 1.5]),
        (0.24, 0.12, [9.5, 5.2, 1.6]),
        (0.64, 0.14, [11.0, 6.0, 1.8]),
        (0.76, 0.24, [9.5, 4.8, 1.2]),
        (0.88, 0.14, [10.5, 5.4, 1.4]),
        (0.84, 0.30, [1.2, 7.6, 10.5]),
        (0.14, 0.42, [1.0, 7.2, 10.0]),
        (0.44, 0.15, [9.0, 2.5, 3.0]),
    ];

    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let mut rgb = [0.025, 0.025, 0.032];
            let mut d = 4.50 + 2.50 * (1.0 - v).clamp(0.0, 1.0);

            // Background HDR point sources (4.5m..7.0m)
            if v < 0.60 {
                let r = (0.011_f32).max(1.2 / h as f32);
                let r2 = r * r;
                for &(pu, pv, col) in POINTS {
                    let dx = (u - pu) * aspect;
                    let dy = v - pv;
                    let d2 = dx * dx + dy * dy;
                    if d2 < r2 * 16.0 {
                        let wgt = (-d2 / (r2 * 0.55)).exp();
                        rgb[0] += col[0] * 2.5 * wgt;
                        rgb[1] += col[1] * 2.5 * wgt;
                        rgb[2] += col[2] * 2.5 * wgt;
                    }
                }
            }

            // Midground neutral gray resolution bar target (1.25 m, u = 0.64..0.82, v = 0.39..0.69)
            if (0.64..=0.82).contains(&u) && (0.39..=0.69).contains(&v) {
                d = 1.25;
                let cu = (u - 0.64) / 0.18;
                let cv = (v - 0.39) / 0.30;
                let dark_bar = (cv > 0.12 && cv < 0.88 && cu > 0.10 && cu < 0.90)
                    && if cv < 0.50 { (cu * 36.0).sin() < 0.0 } else { (cv * 32.0).sin() < 0.0 };
                rgb = if dark_bar { [0.04, 0.04, 0.04] } else { [0.60, 0.60, 0.60] };
            }

            // Foreground high-contrast bar target (0.55 m, u = 0.15..0.32, v = 0.70..0.94)
            if (0.15..=0.32).contains(&u) && (0.70..=0.94).contains(&v) {
                d = 0.55;
                let fu = (u - 0.15) / 0.17;
                let fv = (v - 0.70) / 0.24;
                let check = ((fu * 16.0).sin() > 0.0) ^ ((fv * 16.0).sin() > 0.0);
                rgb = if check { [0.75, 0.75, 0.75] } else { [0.05, 0.08, 0.12] };
            }

            img.set(x, y, rgb);
            meters[(y * w + x) as usize] = d;
        }
    }
    let focal_px = (50.0 / 43.2666) * ((w * w + h * h) as f32).sqrt();
    let depth = DepthMap::from_meters(w, h, meters, focal_px, FocalSource::Exif, "Calibration", 0.0);
    (img, depth)
}

fn fast_atlas_config() -> PsfAtlasConfig {
    PsfAtlasConfig {
        kernel_size: 33,
        num_fields: 8,
        num_defocus: 11,
        rays_per_wavelength: 2048,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    }
}

fn assert_finite_output(out: &crate::RenderedOutput, w: u32, h: u32) {
    assert_eq!(out.linear.width, w);
    assert_eq!(out.linear.height, h);
    assert_eq!(out.linear.pixels.len(), (w as usize) * (h as usize));
    assert_eq!(out.srgb_rgba8.len(), (w as usize) * (h as usize) * 4);
    for (i, px) in out.linear.pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(v.is_finite() && v >= 0.0, "invalid linear pixel[{i}][{c}] = {v}");
        }
    }
    for (i, px) in out.srgb_rgba8.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(px[3], 255, "alpha must be 255 at pixel {i}");
    }
}

/// Computes horizontal + vertical gradient energy (Laplacian / Sobel sharpness proxy) inside a box.
fn region_sharpness(img: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32) -> f64 {
    let x0 = ((u0 * img.width as f32) as u32).clamp(1, img.width.saturating_sub(2));
    let x1 = ((u1 * img.width as f32) as u32).clamp(x0 + 1, img.width.saturating_sub(1));
    let y0 = ((v0 * img.height as f32) as u32).clamp(1, img.height.saturating_sub(2));
    let y1 = ((v1 * img.height as f32) as u32).clamp(y0 + 1, img.height.saturating_sub(1));

    let luma = |x: u32, y: u32| -> f64 {
        let p = img.get(x, y);
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };

    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let gx = luma(x + 1, y) - luma(x - 1, y);
            let gy = luma(x, y + 1) - luma(x, y - 1);
            sum += gx * gx + gy * gy;
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// Counts pixels above `luma_thresh` inside a normalized ROI (measures luminous bokeh disc footprint).
fn bright_footprint_count(img: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32, luma_thresh: f32) -> usize {
    let x0 = ((u0 * img.width as f32) as u32).min(img.width.saturating_sub(1));
    let x1 = ((u1 * img.width as f32) as u32).min(img.width);
    let y0 = ((v0 * img.height as f32) as u32).min(img.height.saturating_sub(1));
    let y1 = ((v1 * img.height as f32) as u32).min(img.height);

    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get(x, y);
            let y_lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if y_lum >= luma_thresh {
                count += 1;
            }
        }
    }
    count
}

/// Computes local luminance-weighted `(sigma_tangent, sigma_radial, total_flux)` around `(cx, cy)`.
fn measure_bokeh_blob_axes(img: &LinearRgbImage, cx: f32, cy: f32, half_box: i32) -> (f64, f64, f64) {
    let img_cx = img.width as f64 * 0.5;
    let img_cy = img.height as f64 * 0.5;
    let vx = f64::from(cx) - img_cx;
    let vy = f64::from(cy) - img_cy;
    let vlen = vx.hypot(vy);
    let (rx, ry, tx, ty) = if vlen > 1e-3 {
        let rx = vx / vlen;
        let ry = vy / vlen;
        (rx, ry, -ry, rx)
    } else {
        (0.0, 1.0, 1.0, 0.0)
    };

    let x0 = (cx.round() as i32 - half_box).max(0) as u32;
    let x1 = (cx.round() as i32 + half_box).min(img.width as i32 - 1) as u32;
    let y0 = (cy.round() as i32 - half_box).max(0) as u32;
    let y1 = (cy.round() as i32 + half_box).min(img.height as i32 - 1) as u32;

    let mut sum_w = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;

    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = img.get(x, y);
            let l = 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            // Subtract minimal ambient floor so only the bokeh disc contributes to second moments.
            let w = (l - 0.005).max(0.0);
            sum_w += w;
            sum_x += w * (x as f64 + 0.5);
            sum_y += w * (y as f64 + 0.5);
        }
    }
    if sum_w <= 1e-9 {
        return (0.0, 0.0, 0.0);
    }
    let mx = sum_x / sum_w;
    let my = sum_y / sum_w;

    let mut var_t = 0.0_f64;
    let mut var_r = 0.0_f64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = img.get(x, y);
            let l = 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            let w = (l - 0.005).max(0.0);
            let dx = (x as f64 + 0.5) - mx;
            let dy = (y as f64 + 0.5) - my;
            let dt = dx * tx + dy * ty;
            let dr = dx * rx + dy * ry;
            var_t += w * dt * dt;
            var_r += w * dr * dr;
        }
    }

    ((var_t / sum_w).sqrt(), (var_r / sum_w).sqrt(), sum_w)
}

#[test]
fn headless_metal_pipeline_bokeh_focus_rack_and_view_modes() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let info = renderer.adapter_info();
    eprintln!("wgpu adapter: {} ({:?}, {:?})", info.name, info.backend, info.device_type);

    let (w, h) = (640u32, 426u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);

    let planar = zeiss_planar_50();
    let helios = helios_44_2_58();
    let cfg = fast_atlas_config();
    let atlas_planar_055: LensPsfAtlas = generate_psf_atlas(&planar, 1.4, 0.55, &cfg);
    let atlas_planar_125: LensPsfAtlas = generate_psf_atlas(&planar, 1.4, 1.25, &cfg);
    let atlas_helios_055: LensPsfAtlas = generate_psf_atlas(&helios, 2.0, 0.55, &cfg);

    renderer.upload_photo(1, &photo_img, &depth).expect("upload calibration photo");
    // Uploading same ID again should hit the cache seamlessly.
    renderer.upload_photo(1, &photo_img, &depth).expect("cached photo upload");
    assert_eq!(renderer.photo_dimensions(), Some((w, h)));

    // 1. Bypass baseline.
    renderer.upload_psf_atlas(&atlas_planar_055).expect("upload planar 0.55m atlas");
    let mut bypass_params = RenderParams::for_lens(&planar, 0.55, 1.4, 50.0);
    bypass_params.view_mode = ViewMode::Bypass;
    bypass_params.output_color_space = ColorSpace::LinearSrgb;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render bypass");
    assert_finite_output(&out_bypass, w, h);

    // 2. Zeiss Planar 50mm f/1.4 focused on foreground cup (0.55m) -> huge glowing background bokeh!
    let mut planar_055_params = RenderParams::for_lens(&planar, 0.55, 1.4, 50.0);
    planar_055_params.output_color_space = ColorSpace::LinearSrgb;
    planar_055_params.character.bokeh_quality = BokehQuality::Export;
    let out_planar_055 = renderer.render_readback(&planar_055_params).expect("render planar 0.55m");
    assert_finite_output(&out_planar_055, w, h);
    eprintln!(
        "Zeiss Planar 50mm f/1.4 (640x426, Export, 0.55m): total={:.2}ms, bokeh={:.2}ms",
        out_planar_055.timing.total_ms, out_planar_055.timing.bokeh_ms
    );

    // Also measure interactive timing.
    let mut interactive_params = planar_055_params.clone();
    interactive_params.character.bokeh_quality = BokehQuality::Interactive;
    let out_interactive = renderer.render_readback(&interactive_params).expect("render interactive");
    assert_finite_output(&out_interactive, w, h);
    eprintln!(
        "Zeiss Planar 50mm f/1.4 (640x426, Interactive, 0.55m): total={:.2}ms, bokeh={:.2}ms",
        out_interactive.timing.total_ms, out_interactive.timing.bokeh_ms
    );

    // Verify zero-readback `render_to_texture` path works cleanly.
    let tex_timing = renderer.render_to_texture(&interactive_params).expect("render_to_texture");
    assert_eq!((tex_timing.width, tex_timing.height), (w, h));
    assert!(renderer.display_texture_view().is_some());

    // Assert upper background bokeh point lights (`v = 0.0..0.27`, above vase/card) spread into
    // significantly larger luminous discs than Bypass!
    let bg_footprint_bypass = bright_footprint_count(&out_bypass.linear, 0.0, 0.0, 1.0, 0.27, 0.12);
    let bg_footprint_bokeh = bright_footprint_count(&out_planar_055.linear, 0.0, 0.0, 1.0, 0.27, 0.12);
    eprintln!(
        "BG luminous footprint (v<0.27, >0.12 lin): bypass={bg_footprint_bypass} px vs planar_055={bg_footprint_bokeh} px"
    );
    assert!(
        bg_footprint_bokeh > bg_footprint_bypass * 2,
        "expected background bokeh footprint ({bg_footprint_bokeh}) > 2x bypass ({bg_footprint_bypass})"
    );

    // 3. Zeiss Planar 50mm f/1.4 focused on midground vase & resolution card (1.25m).
    renderer.upload_psf_atlas(&atlas_planar_125).expect("upload planar 1.25m atlas");
    let mut planar_125_params = RenderParams::for_lens(&planar, 1.25, 1.4, 50.0);
    planar_125_params.output_color_space = ColorSpace::LinearSrgb;
    planar_125_params.character.bokeh_quality = BokehQuality::Export;
    let out_planar_125 = renderer.render_readback(&planar_125_params).expect("render planar 1.25m");
    assert_finite_output(&out_planar_125, w, h);

    // 4. Focus racking test: focus 0.55m (foreground cup) vs focus 4.5m (background lights).
    let mut planar_450_params = RenderParams::for_lens(&planar, 4.50, 1.4, 50.0);
    planar_450_params.output_color_space = ColorSpace::LinearSrgb;
    let out_planar_450 = renderer.render_readback(&planar_450_params).expect("render planar 4.5m");
    assert_finite_output(&out_planar_450, w, h);

    // Foreground cup sharpness ROI (`u = 0.15..0.32, v = 0.70..0.94`).
    let fg_sharp_at_055 = region_sharpness(&out_planar_055.linear, 0.15, 0.70, 0.32, 0.94);
    let fg_sharp_at_450 = region_sharpness(&out_planar_450.linear, 0.15, 0.70, 0.32, 0.94);
    // Background lights sharpness ROI (`u = 0.58..0.95, v = 0.06..0.36`).
    let bg_sharp_at_055 = region_sharpness(&out_planar_055.linear, 0.58, 0.06, 0.95, 0.36);
    let bg_sharp_at_450 = region_sharpness(&out_planar_450.linear, 0.58, 0.06, 0.95, 0.36);

    eprintln!(
        "Focus rack sharpness: FG cup (0.55m={fg_sharp_at_055:.4} vs 4.5m={fg_sharp_at_450:.4}), BG lights (0.55m={bg_sharp_at_055:.4} vs 4.5m={bg_sharp_at_450:.4})"
    );
    assert!(
        fg_sharp_at_055 > fg_sharp_at_450 * 2.0,
        "foreground cup should be much sharper at 0.55m ({fg_sharp_at_055:.4}) than 4.5m ({fg_sharp_at_450:.4})"
    );
    assert!(
        bg_sharp_at_450 > bg_sharp_at_055 * 2.0,
        "background lights should be much sharper at 4.5m ({bg_sharp_at_450:.4}) than 0.55m ({bg_sharp_at_055:.4})"
    );

    // 5. EquivMag vs RealDist comparison when source_focal_35mm (24mm) != emulated_focal_mm (50mm).
    let mut eq_params = RenderParams::for_lens(&planar, 1.25, 1.4, 24.0);
    eq_params.distance_mapping = DistanceMapping::EquivMag;
    eq_params.output_color_space = ColorSpace::LinearSrgb;
    let out_equiv = renderer.render_readback(&eq_params).expect("render EquivMag");

    let mut real_params = eq_params.clone();
    real_params.distance_mapping = DistanceMapping::RealDist;
    let out_real = renderer.render_readback(&real_params).expect("render RealDist");

    // With source=24mm < emulated=50mm, EquivMag scales scene depths up by 50/24 (~2.08x),
    // reducing diopter defocus & bokeh blur compared to RealDist.
    let bg_sharp_equiv = region_sharpness(&out_equiv.linear, 0.58, 0.06, 0.95, 0.36);
    let bg_sharp_real = region_sharpness(&out_real.linear, 0.58, 0.06, 0.95, 0.36);
    eprintln!(
        "DistanceMapping (24mm -> 50mm): BG sharpness EquivMag={bg_sharp_equiv:.4} vs RealDist={bg_sharp_real:.4}"
    );
    assert!(
        bg_sharp_equiv > bg_sharp_real * 1.4,
        "EquivMag ({bg_sharp_equiv:.4}) should produce less blur (higher residual sharpness) than RealDist ({bg_sharp_real:.4}) when emulated > source focal"
    );

    // 6. Helios 44-2 58mm f/2.0 render for iconic Biotar cat's-eye swirl & vintage veiling glare.
    renderer.upload_psf_atlas(&atlas_helios_055).expect("upload helios atlas");
    // Re-uploading the same atlas must hit the cache.
    renderer.upload_psf_atlas(&atlas_helios_055).expect("cached helios upload");
    let mut helios_params = RenderParams::for_lens(&helios, 0.55, 2.0, 50.0);
    helios_params.output_color_space = ColorSpace::LinearSrgb;
    helios_params.character.bokeh_quality = BokehQuality::Export;
    let out_helios_055 = renderer.render_readback(&helios_params).expect("render helios 0.55m");
    assert_finite_output(&out_helios_055, w, h);

    // 7. DepthHeatmap view mode (Turbo + signal-orange #E55A2B focus contour band).
    let mut heat_params = planar_125_params.clone();
    heat_params.view_mode = ViewMode::DepthHeatmap;
    let out_heatmap = renderer.render_readback(&heat_params).expect("render depth heatmap");
    assert_finite_output(&out_heatmap, w, h);
    // Verify orange focus-contour pixels exist on the midground focus resolution card (`u = 0.72, v = 0.54`).
    let mid_idx = ((h * 54 / 100) * w + (w * 72 / 100)) as usize * 4;
    let (mr, mg, mb) =
        (out_heatmap.srgb_rgba8[mid_idx], out_heatmap.srgb_rgba8[mid_idx + 1], out_heatmap.srgb_rgba8[mid_idx + 2]);
    assert!(
        mr > 180 && mr > mg + 40 && mr > mb + 80,
        "expected orange focus contour on midground, got RGB=({mr},{mg},{mb})"
    );

    // 8. SplitCompare view mode (left = Bypass, right = Rendered, hairline at split_x).
    renderer.upload_psf_atlas(&atlas_planar_055).expect("re-select planar 0.55m atlas");
    let mut split_params = planar_055_params.clone();
    split_params.view_mode = ViewMode::SplitCompare { split_x: 0.5 };
    let out_split = renderer.render_readback(&split_params).expect("render split compare");
    assert_finite_output(&out_split, w, h);

    // Verify left quarter matches Bypass and right quarter matches Rendered.
    let sample_diff = |a: &LinearRgbImage, b: &LinearRgbImage, x: u32, y: u32| -> f32 {
        let pa = a.get(x, y);
        let pb = b.get(x, y);
        (pa[0] - pb[0]).abs() + (pa[1] - pb[1]).abs() + (pa[2] - pb[2]).abs()
    };
    assert!(sample_diff(&out_split.linear, &out_bypass.linear, w / 4, h / 4) < 1e-3);
    assert!(sample_diff(&out_split.linear, &out_planar_055.linear, 3 * w / 4, h / 4) < 1e-3);
}

#[test]
fn corner_psf_exhibits_tangential_cats_eye_swirl_and_vignetting() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (640u32, 426u32);

    // Build a dark synthetic starfield with crisp HDR white point lights across center & corners
    // at 6.0m depth, focused at 0.90m through Helios 44-2 58mm f/2.0!
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    let points: &[(f32, f32)] = &[
        (0.50, 0.50), // Exact optical center (round disc)
        (0.12, 0.14), // Top-left corner (tangential lemon along +45 deg)
        (0.50, 0.12), // Top-center edge (horizontal lemon)
        (0.88, 0.14), // Top-right corner (tangential lemon along -45 deg)
        (0.10, 0.50), // Mid-left edge (vertical lemon)
        (0.90, 0.50), // Mid-right edge (vertical lemon)
        (0.12, 0.86), // Bottom-left corner
        (0.50, 0.88), // Bottom-center edge
        (0.88, 0.86), // Bottom-right corner
        (0.30, 0.30), // Mid-field upper-left
        (0.70, 0.30), // Mid-field upper-right
        (0.30, 0.70), // Mid-field lower-left
        (0.70, 0.70), // Mid-field lower-right
    ];

    for &(pu, pv) in points {
        let cx = pu * w as f32;
        let cy = pv * h as f32;
        for dy in -4..=4 {
            for dx in -4..=4 {
                let x = (cx.round() as i32 + dx).clamp(0, w as i32 - 1) as u32;
                let y = (cy.round() as i32 + dy).clamp(0, h as i32 - 1) as u32;
                let d2 = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)) / 3.2;
                let intensity = 22.0 * (-d2).exp();
                let cur = img.get(x, y);
                img.set(x, y, [cur[0] + intensity, cur[1] + intensity, cur[2] + intensity]);
            }
        }
    }

    let depth = DepthMap::from_meters(w, h, vec![6.0_f32; (w * h) as usize], 750.0, FocalSource::Exif, "Flat6m", 0.0);
    let helios = helios_44_2_58();
    let atlas = generate_psf_atlas(&helios, 2.0, 0.90, &fast_atlas_config());

    renderer.upload_photo(42, &img, &depth).expect("upload starfield");
    renderer.upload_psf_atlas(&atlas).expect("upload helios atlas");

    let mut params = RenderParams::for_lens(&helios, 0.90, 2.0, 58.0);
    params.output_color_space = ColorSpace::LinearSrgb;
    params.character.bokeh_quality = BokehQuality::Export;
    params.character.distortion_strength = 0.0; // Isolate pure PSF shape at exact known pixel coordinates
    params.character.grain_strength = 0.0;
    params.character.veiling_glare_strength = 0.0;

    let out = renderer.render_readback(&params).expect("render helios starfield");
    assert_finite_output(&out, w, h);

    // Measure center bokeh ball vs top-right corner bokeh ball.
    let (center_sig_t, center_sig_r, center_flux) =
        measure_bokeh_blob_axes(&out.linear, 0.50 * w as f32, 0.50 * h as f32, 34);
    let (corner_sig_t, corner_sig_r, corner_flux) =
        measure_bokeh_blob_axes(&out.linear, 0.88 * w as f32, 0.14 * h as f32, 34);

    let center_ratio = center_sig_t / center_sig_r.max(1e-6);
    let corner_ratio = corner_sig_t / corner_sig_r.max(1e-6);
    eprintln!(
        "Helios 44-2 PSF axes: center (sig_t={center_sig_t:.2}, sig_r={center_sig_r:.2}, ratio={center_ratio:.3}, flux={center_flux:.1}); corner (sig_t={corner_sig_t:.2}, sig_r={corner_sig_r:.2}, ratio={corner_ratio:.3}, flux={corner_flux:.1})"
    );

    // Center must be nearly circular (ratio ~ 1.0).
    assert!(
        (0.88..=1.12).contains(&center_ratio),
        "center bokeh should be circular, got tangent/radial ratio {center_ratio:.3}"
    );
    // Corner cat's-eye MUST be pinched radially so tangential spread significantly exceeds radial spread!
    assert!(
        corner_ratio > 1.25,
        "corner cat's-eye must be wider tangentially than radially (swirl!), got ratio {corner_ratio:.3}"
    );
    // Corner mechanical + optical vignetting must measurably attenuate total bokeh flux compared to center!
    // At default `vignetting_strength = 0.55` and close-focus corner transmittance (~0.60), expected ratio is ~0.78.
    assert!(
        corner_flux < center_flux * 0.83,
        "corner bokeh total flux ({corner_flux:.1}) should be vignetted well below center ({center_flux:.1})"
    );
}

#[test]
fn params_defaults_serde_validation_tonemaps_aperture_and_resize() {
    // 1. Default values & JSON round-trip.
    let defaults = crate::OpticalCharacterParams::default();
    assert!((defaults.vignetting_strength - 0.55).abs() < 1e-6);
    assert!((defaults.distortion_strength - 0.35).abs() < 1e-6);
    assert!((defaults.veiling_glare_strength - 0.25).abs() < 1e-6);
    assert!((defaults.highlight_rolloff - 0.75).abs() < 1e-6);
    assert_eq!(defaults.tonemap_curve, ToneMapCurve::Natural);
    assert!((defaults.grain_strength - 0.0).abs() < 1e-6);
    assert!((defaults.grain_size - 1.2).abs() < 1e-6);
    assert!((defaults.micro_contrast_strength - 0.15).abs() < 1e-6);
    assert!((defaults.exposure_ev - 0.0).abs() < 1e-6);
    assert_eq!(defaults.bokeh_quality, BokehQuality::Interactive);

    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<BokehQuality>();
    assert_serde::<ViewMode>();
    assert_serde::<crate::OpticalCharacterParams>();
    assert_serde::<RenderParams>();
    assert_serde::<crate::RenderTiming>();
    assert_serde::<crate::ViewportTransform>();

    let params = RenderParams::default();
    assert_eq!(params.output_color_space, ColorSpace::LinearDisplayP3);
    assert_eq!(params.seed, 1337);
    assert_eq!(params.clone(), params);

    let vt = crate::ViewportTransform::default();
    assert_eq!(vt, crate::ViewportTransform { zoom: 1.0, pan_x: 0.0, pan_y: 0.0 });

    // 2. Headless GPU validation: invalid input, bypass_lens, tonemap curves, color spaces, f-stop, & resize.
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let empty_img = LinearRgbImage::zeros(0, 0, ColorSpace::LinearSrgb);
    let empty_depth = DepthMap::from_meters(0, 0, Vec::new(), 1.0, FocalSource::FallbackDefault, "Empty", 0.0);
    assert!(matches!(renderer.upload_photo(1, &empty_img, &empty_depth), Err(crate::RenderError::InvalidInput(_))));

    let (w, h) = (320u32, 214u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);
    renderer.upload_photo(10, &photo_img, &depth).expect("upload 320x214");

    // Verify `bypass_lens = true` works cleanly even before uploading a custom PSF atlas.
    let bp = RenderParams { bypass_lens: true, ..RenderParams::default() };
    let out_bp = renderer.render_readback(&bp).expect("bypass render");
    assert_finite_output(&out_bp, w, h);
    assert_eq!(out_bp.linear.color_space, ColorSpace::LinearDisplayP3);

    // Verify all 4 ToneMapCurve modes + both working color spaces produce finite output.
    let planar = zeiss_planar_50();
    let cfg = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 6,
        num_defocus: 7,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };
    let atlas_f14 = generate_psf_atlas(&planar, 1.4, 0.55, &cfg);
    let atlas_f40 = generate_psf_atlas(&planar, 4.0, 0.55, &cfg);
    renderer.upload_psf_atlas(&atlas_f14).expect("upload f/1.4 atlas");

    for curve in
        [ToneMapCurve::Natural, ToneMapCurve::None, ToneMapCurve::AgX, ToneMapCurve::FilmicAces, ToneMapCurve::Reinhard]
    {
        for cs in [ColorSpace::LinearDisplayP3, ColorSpace::LinearSrgb] {
            let mut p = RenderParams::for_lens(&planar, 0.55, 1.4, 50.0);
            p.character.tonemap_curve = curve;
            p.output_color_space = cs;
            let out = renderer.render_readback(&p).expect("render curve/cs");
            assert_finite_output(&out, w, h);
            assert_eq!(out.linear.color_space, cs);
        }
    }

    // Verify stopping down from f/1.4 to f/4.0 reduces background blur (higher background sharpness).
    let mut p14 = RenderParams::for_lens(&planar, 0.55, 1.4, 50.0);
    p14.output_color_space = ColorSpace::LinearSrgb;
    let out_f14 = renderer.render_readback(&p14).expect("render f/1.4");

    renderer.upload_psf_atlas(&atlas_f40).expect("upload f/4.0 atlas");
    let mut p40 = RenderParams::for_lens(&planar, 0.55, 4.0, 50.0);
    p40.output_color_space = ColorSpace::LinearSrgb;
    let out_f40 = renderer.render_readback(&p40).expect("render f/4.0");

    let sharp_f14 = region_sharpness(&out_f14.linear, 0.58, 0.06, 0.95, 0.36);
    let sharp_f40 = region_sharpness(&out_f40.linear, 0.58, 0.06, 0.95, 0.36);
    eprintln!("Aperture stop-down BG sharpness: f/1.4={sharp_f14:.5} vs f/4.0={sharp_f40:.5}");
    assert!(
        sharp_f40 > sharp_f14 * 2.0,
        "f/4.0 ({sharp_f40:.5}) should have smaller bokeh blur than f/1.4 ({sharp_f14:.5})"
    );

    // Verify dynamic target reallocation when uploading a photo with new dimensions (160x120).
    let (small_img, small_depth) = make_optical_calibration_scene(160, 120);
    renderer.upload_photo(11, &small_img, &small_depth).expect("upload 160x120");
    assert_eq!(renderer.photo_dimensions(), Some((160, 120)));
    let out_small = renderer.render_readback(&p40).expect("render 160x120");
    assert_finite_output(&out_small, 160, 120);
}

#[test]
fn daylight_color_fidelity_and_infocus_sharpness() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (512u32, 342u32);

    // Bright daylight scene in LinearDisplayP3:
    // - Upper half (v < 0.45, depth = 8.0m): out-of-focus sunlit white walls ([0.92, 0.94, 0.96]
    //   and [1.0, 1.0, 1.0]) + background resolution bars for verifying active bokeh defocus.
    // - Lower half (v >= 0.45, depth = 1.5m = exact focus plane): in-focus sunlit white wall
    //   ([0.92, 0.94, 0.96]), crisp high-contrast 3px resolution bars, and pure white ([1.0, 1.0, 1.0]).
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearDisplayP3);
    let mut depth_m = vec![1.5_f32; (w * h) as usize];

    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let idx = (y * w + x) as usize;
            if v < 0.45 {
                depth_m[idx] = 8.0;
                let rgb = if u < 0.45 {
                    [0.92, 0.94, 0.96]
                } else if u < 0.70 {
                    [1.0, 1.0, 1.0]
                } else if (x / 4) % 2 == 0 {
                    [0.92, 0.94, 0.96]
                } else {
                    [0.10, 0.12, 0.14]
                };
                img.set(x, y, rgb);
            } else {
                depth_m[idx] = 1.5;
                let rgb = if (0.50..0.85).contains(&v) && (0.22..0.44).contains(&u) {
                    [0.92, 0.94, 0.96]
                } else if (0.50..0.85).contains(&v) && (0.44..0.62).contains(&u) {
                    let bright = if v < 0.68 { (x / 3) % 2 == 0 } else { (y / 3) % 2 == 0 };
                    if bright { [0.92, 0.94, 0.96] } else { [0.06, 0.06, 0.07] }
                } else if (0.50..0.85).contains(&v) && (0.62..0.82).contains(&u) {
                    [1.0, 1.0, 1.0]
                } else {
                    [0.45, 0.45, 0.45]
                };
                img.set(x, y, rgb);
            }
        }
    }

    let depth = DepthMap::from_meters(w, h, depth_m, 700.0, FocalSource::Exif, "DaylightWall", 0.0);
    let planar = zeiss_planar_50();
    let helios = helios_44_2_58();
    let cfg = fast_atlas_config();
    let atlas_planar = generate_psf_atlas(&planar, 1.4, 1.5, &cfg);
    let atlas_helios = generate_psf_atlas(&helios, 2.0, 1.5, &cfg);

    renderer.upload_photo(77, &img, &depth).expect("upload daylight scene");
    renderer.upload_psf_atlas(&atlas_planar).expect("upload planar atlas");

    // 1. Bypass baseline.
    let mut bypass_params = RenderParams::for_lens(&planar, 1.5, 1.4, 50.0);
    bypass_params.view_mode = ViewMode::Bypass;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render daylight bypass");
    assert_finite_output(&out_bypass, w, h);

    // 2. Default Zeiss Planar 50mm f/1.4 (with default distortion = 0.35 -> Catmull-Rom bicubic).
    let planar_params = RenderParams::for_lens(&planar, 1.5, 1.4, 50.0);
    let out_planar = renderer.render_readback(&planar_params).expect("render daylight planar");
    assert_finite_output(&out_planar, w, h);

    // 3. Exact zero-distortion fast path (`textureLoad` direct copy for in-focus pixels).
    let mut planar_nodist_params = planar_params.clone();
    planar_nodist_params.character.distortion_strength = 0.0;
    let out_nodist = renderer.render_readback(&planar_nodist_params).expect("render daylight nodist");
    assert_finite_output(&out_nodist, w, h);

    // Helper checking linear + display highlight neutrality and absence of glare blowout.
    let assert_clean_highlight = |out: &crate::RenderedOutput, u: f32, v: f32, label: &str| {
        let x = ((u * w as f32) as u32).min(w - 1);
        let y = ((v * h as f32) as u32).min(h - 1);
        let lin = out.linear.get(x, y);
        let lin_delta = (lin[0] - lin[1]).abs().max((lin[1] - lin[2]).abs()).max((lin[0] - lin[2]).abs());
        let lin_max = lin[0].max(lin[1]).max(lin[2]);
        let lin_min = lin[0].min(lin[1]).min(lin[2]);
        assert!(lin_delta < 0.06, "{label}: linear channel tint too high ({lin_delta:.4}), rgb={lin:?}");
        assert!(lin_max < 1.10 && lin_min > 0.78, "{label}: linear highlight blown out or dimmed, rgb={lin:?}");

        let idx = ((y * w + x) as usize) * 4;
        let dr = f32::from(out.srgb_rgba8[idx]) / 255.0;
        let dg = f32::from(out.srgb_rgba8[idx + 1]) / 255.0;
        let db = f32::from(out.srgb_rgba8[idx + 2]) / 255.0;
        let disp_delta = (dr - dg).abs().max((dg - db).abs()).max((dr - db).abs());
        assert!(
            disp_delta < 0.06,
            "{label}: display RGBA8 channel tint too high ({disp_delta:.4}), rgba=({},{},{})",
            out.srgb_rgba8[idx],
            out.srgb_rgba8[idx + 1],
            out.srgb_rgba8[idx + 2]
        );
    };

    // Verify sunlit white wall [0.92, 0.94, 0.96] and pure white [1.0, 1.0, 1.0] stay neutral
    // with zero glare blowout both in-focus and in the out-of-focus background!
    assert_clean_highlight(&out_planar, 0.33, 0.67, "Planar in-focus sunlit wall");
    assert_clean_highlight(&out_planar, 0.70, 0.67, "Planar in-focus pure white");
    assert_clean_highlight(&out_planar, 0.25, 0.22, "Planar defocused sunlit wall");
    assert_clean_highlight(&out_planar, 0.56, 0.22, "Planar defocused pure white");

    // Verify in-focus foreground resolution bars stay razor-sharp under BOTH Catmull-Rom distortion
    // and zero-distortion exact `textureLoad`, while background bars visibly defocus!
    let fg_sharp_bypass = region_sharpness(&out_bypass.linear, 0.46, 0.53, 0.60, 0.82);
    let fg_sharp_planar = region_sharpness(&out_planar.linear, 0.46, 0.53, 0.60, 0.82);
    let fg_sharp_nodist = region_sharpness(&out_nodist.linear, 0.46, 0.53, 0.60, 0.82);
    let bg_sharp_bypass = region_sharpness(&out_bypass.linear, 0.74, 0.08, 0.94, 0.38);
    let bg_sharp_planar = region_sharpness(&out_planar.linear, 0.74, 0.08, 0.94, 0.38);

    eprintln!(
        "Daylight sharpness: FG bypass={fg_sharp_bypass:.4}, planar(Catmull-Rom)={fg_sharp_planar:.4}, nodist(exact)={fg_sharp_nodist:.4}; BG bypass={bg_sharp_bypass:.4}, planar={bg_sharp_planar:.4}"
    );
    assert!(
        fg_sharp_nodist >= fg_sharp_bypass * 0.92,
        "in-focus zero-distortion path lost sharpness: {fg_sharp_nodist:.4} vs bypass {fg_sharp_bypass:.4}"
    );
    assert!(
        fg_sharp_planar >= fg_sharp_bypass * 0.70,
        "in-focus Catmull-Rom distortion path lost too much sharpness: {fg_sharp_planar:.4} vs bypass {fg_sharp_bypass:.4}"
    );
    assert!(
        bg_sharp_planar < bg_sharp_bypass * 0.35,
        "background bars should be defocused by bokeh: {bg_sharp_planar:.4} vs bypass {bg_sharp_bypass:.4}"
    );

    // 4. Even vintage Helios 44-2 (highest veiling glare in catalog) must not blow out daylight walls!
    renderer.upload_psf_atlas(&atlas_helios).expect("upload helios atlas");
    let helios_params = RenderParams::for_lens(&helios, 1.5, 2.0, 50.0);
    let out_helios = renderer.render_readback(&helios_params).expect("render daylight helios");
    assert_finite_output(&out_helios, w, h);
    assert_clean_highlight(&out_helios, 0.33, 0.67, "Helios in-focus sunlit wall");
    assert_clean_highlight(&out_helios, 0.25, 0.22, "Helios defocused sunlit wall");
}

#[test]
fn render_params_for_exotic_lenses_and_neutral_defaults() {
    // Default values are clean and neutral including center=[0.5, 0.5] and softening=0.12.
    let defaults = RenderParams::default();
    assert!(defaults.realistic_materials);
    assert!(defaults.extra_focus_distances_m.is_empty());
    assert!((defaults.perspective_warp - 0.0).abs() < 1e-6);
    assert!((defaults.field_curvature - 0.0).abs() < 1e-6);
    assert!((defaults.lateral_ca - 0.0).abs() < 1e-6);
    assert_eq!(defaults.field_warp_kind, 0);
    assert!((defaults.field_warp_strength - 0.0).abs() < 1e-6);
    assert_eq!(defaults.field_warp_center, [0.5, 0.5]);
    assert!((defaults.field_warp_softening - 0.12).abs() < 1e-6);
    assert!((defaults.field_warp_param - 0.0).abs() < 1e-6);
    assert!((defaults.field_warp_spin - 0.0).abs() < 1e-6);
    assert!((defaults.field_warp_charge - 0.0).abs() < 1e-6);

    // Einstein Gravity 50mm auto-populates GravitationalWell field parameters.
    let einstein = einstein_grav_50();
    let p_ein = RenderParams::for_lens(&einstein, 1.25, 1.4, 50.0);
    assert_eq!(p_ein.field_warp_kind, 1);
    assert!((p_ein.field_warp_strength - 1.8).abs() < 1e-4);
    assert_eq!(p_ein.field_warp_center, [0.5, 0.5]);
    assert!((p_ein.field_warp_softening - 3.5 / 25.0).abs() < 1e-4);
    assert!((p_ein.field_warp_spin - 0.0).abs() < 1e-6);
    assert!((p_ein.field_warp_charge - 0.0).abs() < 1e-6);

    // Kerr Spinning BH 50mm auto-populates kind=6 and spin=+0.95.
    let kerr = kerr_spin_50();
    let p_kerr = RenderParams::for_lens(&kerr, 1.25, 1.4, 50.0);
    assert_eq!(p_kerr.field_warp_kind, 6);
    assert!((p_kerr.field_warp_spin - 0.95).abs() < 1e-4);
    assert!((p_kerr.field_warp_charge - 0.0).abs() < 1e-6);

    // Reissner-Nordström Charged BH 50mm auto-populates kind=7 and charge=0.92.
    let rn = reissner_charged_50();
    let p_rn = RenderParams::for_lens(&rn, 1.25, 1.4, 50.0);
    assert_eq!(p_rn.field_warp_kind, 7);
    assert!((p_rn.field_warp_spin - 0.0).abs() < 1e-6);
    assert!((p_rn.field_warp_charge - 0.92).abs() < 1e-4);

    // Balanced 40-BH Singulux leaves field_warp_kind == 0.
    let sing = singulux_50();
    let p_sing = RenderParams::for_lens(&sing, 1.25, 2.8, 50.0);
    assert_eq!(p_sing.field_warp_kind, 0);
    assert!((p_sing.field_warp_strength - 0.0).abs() < 1e-6);

    // Hypercentric 35mm auto-populates positive hypercentric perspective_warp.
    let hyper = hypercentric_35();
    let p_hyp = RenderParams::for_lens(&hyper, 1.25, 2.0, 35.0);
    assert!((p_hyp.perspective_warp - 0.72).abs() < 1e-4);

    // Telecentric mode yields negative perspective_warp.
    let mut tele = zeiss_planar_50();
    tele.perspective_mode = PerspectiveMode::Telecentric;
    let p_tele = RenderParams::for_lens(&tele, 1.25, 1.4, 50.0);
    assert!(p_tele.perspective_warp < -0.5);

    // Veselago Metamaterial 50mm allows unconstrained f/0.25 and propagates aberrations.
    let mut veselago = veselago_meta_50();
    veselago.aberrations.field_curvature = 0.85;
    veselago.aberrations.lateral_ca = -0.65;
    let p_ves = RenderParams::for_lens(&veselago, 1.0, 0.25, 50.0);
    assert!((p_ves.f_stop - 0.25).abs() < 1e-4);
    assert!((p_ves.field_curvature - 0.85).abs() < 1e-4);
    assert!((p_ves.lateral_ca - (-0.65)).abs() < 1e-4);
}

#[test]
fn advanced_multifocus_hypercentric_and_gravitational_field() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (480u32, 320u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);

    let cfg = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 6,
        num_defocus: 7,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };

    let planar = zeiss_planar_50();
    let atlas_planar = generate_psf_atlas(&planar, 1.4, 0.55, &cfg);
    renderer.upload_photo(101, &photo_img, &depth).expect("upload calibration photo");
    renderer.upload_psf_atlas(&atlas_planar).expect("upload planar atlas");

    // 1. Multi-focus: simultaneously focus on foreground cup (0.55m) AND background lights (4.5m).
    let mut single_055 = RenderParams::for_lens(&planar, 0.55, 1.4, 50.0);
    single_055.output_color_space = ColorSpace::LinearSrgb;
    single_055.character.bokeh_quality = BokehQuality::Export;
    let out_single_055 = renderer.render_readback(&single_055).expect("render single 0.55m");
    assert_finite_output(&out_single_055, w, h);

    let mut single_450 = single_055.clone();
    single_450.focus_distance_m = 4.50;
    let out_single_450 = renderer.render_readback(&single_450).expect("render single 4.5m");
    assert_finite_output(&out_single_450, w, h);

    let mut multi_params = single_055.clone();
    multi_params.extra_focus_distances_m = vec![4.50];
    let out_multi = renderer.render_readback(&multi_params).expect("render multi-focus 0.55m + 4.5m");
    assert_finite_output(&out_multi, w, h);

    let fg_single_450 = region_sharpness(&out_single_450.linear, 0.15, 0.70, 0.32, 0.94);
    let fg_multi = region_sharpness(&out_multi.linear, 0.15, 0.70, 0.32, 0.94);
    let bg_single_055 = region_sharpness(&out_single_055.linear, 0.58, 0.06, 0.95, 0.36);
    let bg_multi = region_sharpness(&out_multi.linear, 0.58, 0.06, 0.95, 0.36);

    eprintln!(
        "Multi-focus sharpness: FG (single@4.5m={fg_single_450:.4} -> multi={fg_multi:.4}), BG (single@0.55m={bg_single_055:.4} -> multi={bg_multi:.4})"
    );
    assert!(
        fg_multi > fg_single_450 * 2.0,
        "multi-focus foreground cup ({fg_multi:.4}) must be much sharper than single@4.5m ({fg_single_450:.4})"
    );
    assert!(
        bg_multi > bg_single_055 * 2.0,
        "multi-focus background lights ({bg_multi:.4}) must be much sharper than single@0.55m ({bg_single_055:.4})"
    );

    // Also verify DepthHeatmap highlights BOTH focus planes (0.55m and 4.50m) with orange contour bands.
    let mut multi_heat = multi_params.clone();
    multi_heat.view_mode = ViewMode::DepthHeatmap;
    let out_multi_heat = renderer.render_readback(&multi_heat).expect("render multi-focus heatmap");
    assert_finite_output(&out_multi_heat, w, h);
    for (target_m, label) in [(0.55_f32, "FG 0.55m"), (4.50_f32, "BG 4.50m")] {
        let best_px = depth
            .meters
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| ((*a - target_m).abs()).total_cmp(&((*b - target_m).abs())))
            .map(|(i, _)| i)
            .expect("non-empty depth");
        let off = best_px * 4;
        let (r, g, b) =
            (out_multi_heat.srgb_rgba8[off], out_multi_heat.srgb_rgba8[off + 1], out_multi_heat.srgb_rgba8[off + 2]);
        assert!(r > 170 && r > g + 35 && r > b + 70, "expected orange contour on {label}, got ({r},{g},{b})");
    }

    // 2. Hypercentric (perspective_warp = 0.72) + Gravitational Well (kind = 1, strength = 1.8) + impossible f/0.25!
    let mean_abs_diff = |a: &LinearRgbImage, b: &LinearRgbImage| -> f64 {
        let mut sum = 0.0_f64;
        for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
            sum += f64::from((pa[0] - pb[0]).abs() + (pa[1] - pb[1]).abs() + (pa[2] - pb[2]).abs());
        }
        sum / (a.pixels.len().max(1) as f64 * 3.0)
    };

    let mut hyper_params = single_055.clone();
    hyper_params.focus_distance_m = 1.25;
    hyper_params.perspective_warp = 0.72;
    let out_hyper = renderer.render_readback(&hyper_params).expect("render hypercentric");
    assert_finite_output(&out_hyper, w, h);

    let mut neutral_125 = single_055.clone();
    neutral_125.focus_distance_m = 1.25;
    let out_neutral_125 = renderer.render_readback(&neutral_125).expect("render neutral 1.25m");
    assert_finite_output(&out_neutral_125, w, h);

    let diff_hyper = mean_abs_diff(&out_hyper.linear, &out_neutral_125.linear);
    eprintln!("Hypercentric (0.72) mean abs diff vs neutral: {diff_hyper:.5}");
    assert!(diff_hyper > 0.01, "hypercentric projection had no measurable visual effect ({diff_hyper:.6})");

    let einstein = einstein_grav_50();
    let atlas_einstein = generate_psf_atlas(&einstein, 1.4, 1.25, &cfg);
    renderer.upload_psf_atlas(&atlas_einstein).expect("upload einstein atlas");
    let mut grav_params = RenderParams::for_lens(&einstein, 1.25, 1.4, 50.0);
    grav_params.output_color_space = ColorSpace::LinearSrgb;
    grav_params.field_warp_kind = 1;
    grav_params.field_warp_strength = 1.8;
    let out_grav = renderer.render_readback(&grav_params).expect("render gravitational well");
    assert_finite_output(&out_grav, w, h);

    let mut grav_off = grav_params.clone();
    grav_off.field_warp_kind = 0;
    grav_off.field_warp_strength = 0.0;
    let out_grav_off = renderer.render_readback(&grav_off).expect("render gravitational off");
    let diff_grav = mean_abs_diff(&out_grav.linear, &out_grav_off.linear);
    eprintln!("Gravitational Well (1.8) mean abs diff vs off: {diff_grav:.5}");
    assert!(diff_grav > 0.01, "gravitational well field had no measurable visual effect ({diff_grav:.6})");

    // Combined Hypercentric + Gravitational Well + Lateral CA + Field Curvature + impossible f/0.25!
    let veselago = veselago_meta_50();
    let atlas_f025 = generate_psf_atlas(&veselago, 0.25, 0.55, &cfg);
    renderer.upload_psf_atlas(&atlas_f025).expect("upload veselago f/0.25 atlas");
    let mut combo_params = RenderParams::for_lens(&veselago, 0.55, 0.25, 50.0);
    combo_params.output_color_space = ColorSpace::LinearSrgb;
    combo_params.perspective_warp = 0.72;
    combo_params.field_warp_kind = 1;
    combo_params.field_warp_strength = 1.8;
    combo_params.field_curvature = 0.75;
    combo_params.lateral_ca = 0.90;
    let out_combo = renderer.render_readback(&combo_params).expect("render combo impossible f/0.25");
    assert_finite_output(&out_combo, w, h);

    // Impossible f/0.25 bokeh should produce dramatically softer / larger background blur than f/1.4!
    let mut planar_unconstrained = zeiss_planar_50();
    planar_unconstrained.allow_unconstrained_aperture = true;
    let atlas_planar_f025 = generate_psf_atlas(&planar_unconstrained, 0.25, 0.55, &cfg);
    renderer.upload_psf_atlas(&atlas_planar_f025).expect("upload planar f/0.25 atlas");
    let mut pure_f025 = RenderParams::for_lens(&planar_unconstrained, 0.55, 0.25, 50.0);
    pure_f025.output_color_space = ColorSpace::LinearSrgb;
    pure_f025.character.bokeh_quality = BokehQuality::Export;
    let out_f025 = renderer.render_readback(&pure_f025).expect("render pure impossible f/0.25");
    assert_finite_output(&out_f025, w, h);
    let bg_sharp_f025 = region_sharpness(&out_f025.linear, 0.58, 0.06, 0.95, 0.36);
    let bg_fp_f14 = bright_footprint_count(&out_single_055.linear, 0.0, 0.0, 1.0, 0.27, 0.08);
    let bg_fp_f025 = bright_footprint_count(&out_f025.linear, 0.0, 0.0, 1.0, 0.27, 0.08);
    eprintln!(
        "Impossible f/0.25 vs f/1.4: BG sharpness={bg_sharp_f025:.5} vs {bg_single_055:.5}, footprint={bg_fp_f025} vs {bg_fp_f14}"
    );
    assert!(
        bg_sharp_f025 < bg_single_055 * 0.90 || bg_fp_f025 > bg_fp_f14,
        "impossible f/0.25 should blur background further than f/1.4 (sharp {bg_sharp_f025:.5} vs {bg_single_055:.5}, fp {bg_fp_f025} vs {bg_fp_f14})"
    );
}

#[test]
fn summilux_35_corners_blur_smoothly_at_typical_focus() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (640u32, 426u32);

    // High-contrast 3px checkerboard across the entire frame (including all four corners) with
    // an in-focus central subject island at 1.8m and distant background at 8.0m.
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    let mut depth_m = vec![8.0_f32; (w * h) as usize];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let checker = ((x / 3) + (y / 3)).is_multiple_of(2);
            let rgb = if checker { [0.85, 0.85, 0.85] } else { [0.08, 0.08, 0.08] };
            img.set(x, y, rgb);
            if (0.38..=0.62).contains(&u) && (0.36..=0.64).contains(&v) {
                depth_m[(y * w + x) as usize] = 1.8;
            }
        }
    }

    let depth = DepthMap::from_meters(w, h, depth_m, 640.0, FocalSource::Exif, "CornerChecker", 0.0);
    let summilux = leica_summilux_35();
    let atlas = generate_psf_atlas(&summilux, 1.4, 1.8, &fast_atlas_config());

    renderer.upload_photo(201, &img, &depth).expect("upload corner checker photo");
    renderer.upload_psf_atlas(&atlas).expect("upload summilux 35 atlas");

    let mut bypass_params = RenderParams::for_lens(&summilux, 1.8, 1.4, 35.0);
    bypass_params.view_mode = ViewMode::Bypass;
    bypass_params.output_color_space = ColorSpace::LinearSrgb;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render summilux bypass");
    assert_finite_output(&out_bypass, w, h);

    let center_bypass = region_sharpness(&out_bypass.linear, 0.42, 0.40, 0.58, 0.60);
    let corners: &[(&str, f32, f32, f32, f32)] = &[
        ("top-left", 0.02, 0.02, 0.14, 0.16),
        ("top-right", 0.86, 0.02, 0.98, 0.16),
        ("bottom-left", 0.02, 0.84, 0.14, 0.98),
        ("bottom-right", 0.86, 0.84, 0.98, 0.98),
    ];

    for quality in [BokehQuality::Interactive, BokehQuality::Export] {
        let mut params = RenderParams::for_lens(&summilux, 1.8, 1.4, 35.0);
        params.output_color_space = ColorSpace::LinearSrgb;
        params.character.bokeh_quality = quality;
        // Isolate pure optical bokeh blur (prevent vignetting/distortion from artificially changing corner energy).
        params.character.vignetting_strength = 0.0;
        params.character.distortion_strength = 0.0;
        params.character.grain_strength = 0.0;
        params.character.veiling_glare_strength = 0.0;

        let out = renderer.render_readback(&params).expect("render summilux 35");
        assert_finite_output(&out, w, h);

        let center_sharp = region_sharpness(&out.linear, 0.42, 0.40, 0.58, 0.60);
        eprintln!(
            "Summilux 35mm f/1.4 ({quality:?}) center sharpness: rendered={center_sharp:.4} vs bypass={center_bypass:.4}"
        );
        assert!(
            center_sharp >= center_bypass * 0.90,
            "Summilux 35 ({quality:?}) in-focus center lost sharpness: {center_sharp:.4} vs bypass {center_bypass:.4}"
        );

        for &(label, u0, v0, u1, v1) in corners {
            let corner_bypass = region_sharpness(&out_bypass.linear, u0, v0, u1, v1);
            let corner_sharp = region_sharpness(&out.linear, u0, v0, u1, v1);
            let drop_pct = (1.0 - corner_sharp / corner_bypass.max(1e-9)) * 100.0;
            eprintln!(
                "Summilux 35mm f/1.4 ({quality:?}) {label} corner: rendered={corner_sharp:.4} vs bypass={corner_bypass:.4} (drop={drop_pct:.1}%)"
            );
            assert!(
                corner_sharp < corner_bypass * 0.35,
                "Summilux 35 ({quality:?}) {label} corner was not sufficiently blurred: {corner_sharp:.4} vs bypass {corner_bypass:.4} (drop {drop_pct:.1}%, expected > 65%)"
            );
        }
    }
}

#[test]
fn subphysical_f020_blurs_all_regions_without_tile_seams() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (800u32, 534u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);

    let mut planar = zeiss_planar_50();
    planar.allow_unconstrained_aperture = true;
    let atlas = generate_psf_atlas(&planar, 0.20, 1.25, &fast_atlas_config());

    renderer.upload_photo(202, &photo_img, &depth).expect("upload calibration photo");
    renderer.upload_psf_atlas(&atlas).expect("upload planar f/0.20 atlas");

    let mut bypass_params = RenderParams::for_lens(&planar, 1.25, 0.20, 50.0);
    bypass_params.view_mode = ViewMode::Bypass;
    bypass_params.output_color_space = ColorSpace::LinearSrgb;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render f/0.20 bypass");
    assert_finite_output(&out_bypass, w, h);

    let bg_sharp_bypass = region_sharpness(&out_bypass.linear, 0.58, 0.06, 0.95, 0.36);
    let fg_sharp_bypass = region_sharpness(&out_bypass.linear, 0.17, 0.76, 0.27, 0.94);

    let luma_at = |img: &LinearRgbImage, x: u32, y: u32| -> f64 {
        let p = img.get(x, y);
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };

    let roi_mean_luma = |img: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32| -> f64 {
        let x0 = ((u0 * img.width as f32) as u32).min(img.width.saturating_sub(1));
        let x1 = ((u1 * img.width as f32) as u32).clamp(x0 + 1, img.width);
        let y0 = ((v0 * img.height as f32) as u32).min(img.height.saturating_sub(1));
        let y1 = ((v1 * img.height as f32) as u32).clamp(y0 + 1, img.height);
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += luma_at(img, x, y);
                count += 1;
            }
        }
        sum / count.max(1) as f64
    };

    let vase_left_bypass = roi_mean_luma(&out_bypass.linear, 0.435, 0.46, 0.475, 0.55);
    let vase_right_bypass = roi_mean_luma(&out_bypass.linear, 0.485, 0.46, 0.525, 0.55);

    for quality in [BokehQuality::Interactive, BokehQuality::Export] {
        let mut params = RenderParams::for_lens(&planar, 1.25, 0.20, 50.0);
        params.output_color_space = ColorSpace::LinearSrgb;
        params.character.bokeh_quality = quality;
        // Disable radial distortion so 8x8 tile boundaries stay aligned to pixel multiples of 8.
        params.character.distortion_strength = 0.0;
        params.character.grain_strength = 0.0;

        let out = renderer.render_readback(&params).expect("render f/0.20 studio");
        assert_finite_output(&out, w, h);

        // 1. Background is smoothly blurred.
        let bg_sharp = region_sharpness(&out.linear, 0.58, 0.06, 0.95, 0.36);
        assert!(
            bg_sharp < bg_sharp_bypass * 0.25,
            "f/0.20 ({quality:?}) background not strongly blurred: {bg_sharp:.5} vs bypass {bg_sharp_bypass:.5}"
        );

        // 2. Foreground cup is smoothly blurred with NO sharp horizontal step discontinuity across its interior.
        let fg_sharp = region_sharpness(&out.linear, 0.17, 0.76, 0.27, 0.94);
        assert!(
            fg_sharp < fg_sharp_bypass * 0.30,
            "f/0.20 ({quality:?}) foreground cup not smoothly blurred: {fg_sharp:.5} vs bypass {fg_sharp_bypass:.5}"
        );

        let cup_x0 = (0.18 * w as f32) as u32;
        let cup_x1 = (0.26 * w as f32) as u32;
        let cup_y0 = (0.78 * h as f32) as u32;
        let cup_y1 = (0.94 * h as f32) as u32;
        let mut cup_rows = Vec::with_capacity((cup_y1 - cup_y0) as usize);
        for y in cup_y0..cup_y1 {
            let mut sum = 0.0_f64;
            for x in cup_x0..cup_x1 {
                sum += luma_at(&out.linear, x, y);
            }
            cup_rows.push(sum / (cup_x1 - cup_x0).max(1) as f64);
        }
        let max_cup_row_diff = cup_rows.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0_f64, f64::max);
        let max_cup_second_diff = cup_rows.windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]).abs()).fold(0.0_f64, f64::max);
        eprintln!(
            "f/0.20 ({quality:?}) cup interior vertical smoothness: max_d1={max_cup_row_diff:.5}, max_d2={max_cup_second_diff:.5}"
        );
        assert!(
            max_cup_row_diff < 0.025 && max_cup_second_diff < 0.015,
            "f/0.20 ({quality:?}) detected sharp horizontal step across foreground cup interior: max_d1={max_cup_row_diff:.5}, max_d2={max_cup_second_diff:.5}"
        );

        // 3. Mid-focus vase has NO 8x8 tile staircase seam across its terracotta belly (which
        // straddles the foreground cup's dilated 8x8 tile boundary).
        let vx0 = (0.435 * w as f32) as u32;
        let vx1 = (0.525 * w as f32) as u32;
        let vy0 = (0.46 * h as f32) as u32;
        let vy1 = (0.55 * h as f32) as u32;

        let mut max_tile_col_diff = 0.0_f64;
        let mut max_nontile_col_diff = 0.0_f64;
        for x in (vx0 + 1)..vx1 {
            let mut sum = 0.0_f64;
            for y in vy0..vy1 {
                sum += (luma_at(&out.linear, x, y) - luma_at(&out.linear, x - 1, y)).abs();
            }
            let d = sum / (vy1 - vy0).max(1) as f64;
            if x.is_multiple_of(8) {
                max_tile_col_diff = max_tile_col_diff.max(d);
            } else {
                max_nontile_col_diff = max_nontile_col_diff.max(d);
            }
        }

        let mut max_tile_row_diff = 0.0_f64;
        let mut max_nontile_row_diff = 0.0_f64;
        for y in (vy0 + 1)..vy1 {
            let mut sum = 0.0_f64;
            for x in vx0..vx1 {
                sum += (luma_at(&out.linear, x, y) - luma_at(&out.linear, x, y - 1)).abs();
            }
            let d = sum / (vx1 - vx0).max(1) as f64;
            if y.is_multiple_of(8) {
                max_tile_row_diff = max_tile_row_diff.max(d);
            } else {
                max_nontile_row_diff = max_nontile_row_diff.max(d);
            }
        }

        let vase_left_ratio = roi_mean_luma(&out.linear, 0.435, 0.46, 0.475, 0.55) / vase_left_bypass.max(1e-5);
        let vase_right_ratio = roi_mean_luma(&out.linear, 0.485, 0.46, 0.525, 0.55) / vase_right_bypass.max(1e-5);
        let lr_rel_diff = (vase_left_ratio - vase_right_ratio).abs() / vase_right_ratio.max(1e-5);

        eprintln!(
            "f/0.20 ({quality:?}) vase seam check: col(tile={max_tile_col_diff:.5} vs non={max_nontile_col_diff:.5}), row(tile={max_tile_row_diff:.5} vs non={max_nontile_row_diff:.5}), L/R ratio=({vase_left_ratio:.3} vs {vase_right_ratio:.3}, rel={lr_rel_diff:.3})"
        );
        assert!(
            max_tile_col_diff <= max_nontile_col_diff * 1.8 + 0.008,
            "f/0.20 ({quality:?}) detected vertical 8x8 tile seam across vase: tile={max_tile_col_diff:.5} vs non-tile={max_nontile_col_diff:.5}"
        );
        assert!(
            max_tile_row_diff <= max_nontile_row_diff * 1.8 + 0.008,
            "f/0.20 ({quality:?}) detected horizontal 8x8 tile seam across vase: tile={max_tile_row_diff:.5} vs non-tile={max_nontile_row_diff:.5}"
        );
        assert!(
            lr_rel_diff < 0.25,
            "f/0.20 ({quality:?}) vase left vs right luminance ratio diverged across tile halo: left={vase_left_ratio:.3} vs right={vase_right_ratio:.3} (rel={lr_rel_diff:.3})"
        );
    }
}

#[test]
fn blackhole_quadruplet_produces_sharp_normal_image() {
    let lens = schwarzschild_quad_50();
    assert_eq!(lens.elements, 0);
    assert_eq!(lens.groups, 0);
    assert!(lens.unbalanced_primary_field().is_none());

    // 16-BH Scherzer-Krivanek quadruplet must use 100% pure ray-traced optics (no fake single-BH screen-space warp).
    let mut bh_params = RenderParams::for_lens(&lens, 1.25, 2.8, 50.0);
    assert_eq!(bh_params.field_warp_kind, 0, "16-BH quadruplet must not activate single-BH screen-space Einstein warp");
    assert!(bh_params.field_warp_strength.abs() < 1e-6);

    let cfg = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 6,
        num_defocus: 9,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };
    let atlas = generate_psf_atlas(&lens, 2.8, 1.25, &cfg);

    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (640u32, 426u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);

    renderer.upload_photo(303, &photo_img, &depth).expect("upload calibration photo");
    renderer.upload_psf_atlas(&atlas).expect("upload 16-BH quadruplet PSF atlas");

    // Bypass baseline.
    let mut bypass_params = RenderParams::for_lens(&lens, 1.25, 2.8, 50.0);
    bypass_params.view_mode = ViewMode::Bypass;
    bypass_params.output_color_space = ColorSpace::LinearSrgb;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render 16-BH bypass");
    assert_finite_output(&out_bypass, w, h);

    // Full Metal render through 16 black holes and 0 glass elements at f/2.8, focus = 1.25 m.
    bh_params.output_color_space = ColorSpace::LinearSrgb;
    bh_params.character.bokeh_quality = BokehQuality::Export;
    let out_bh = renderer.render_readback(&bh_params).expect("render 16-BH quadruplet");
    // 1. All output pixels are finite and non-NaN.
    assert_finite_output(&out_bh, w, h);

    // 2. In-focus resolution target (~1.25 m, u = 0.66..0.80, v = 0.42..0.66) stays crisp and sharp!
    let target_sharp_bypass = region_sharpness(&out_bypass.linear, 0.66, 0.42, 0.80, 0.66);
    let target_sharp_bh = region_sharpness(&out_bh.linear, 0.66, 0.42, 0.80, 0.66);

    // 3. Background lights (4.5 m+, u = 0.58..0.95, v = 0.06..0.36) blur smoothly vs Bypass!
    let bg_sharp_bypass = region_sharpness(&out_bypass.linear, 0.58, 0.06, 0.95, 0.36);
    let bg_sharp_bh = region_sharpness(&out_bh.linear, 0.58, 0.06, 0.95, 0.36);

    eprintln!(
        "Singulux 50mm f/2.8 APO-GR @ 1.25m: target sharp={target_sharp_bh:.4} vs bypass={target_sharp_bypass:.4} ({:.1}%); BG sharp={bg_sharp_bh:.4} vs bypass={bg_sharp_bypass:.4} ({:.1}%)",
        100.0 * target_sharp_bh / target_sharp_bypass.max(1e-9),
        100.0 * bg_sharp_bh / bg_sharp_bypass.max(1e-9),
    );
    assert!(
        target_sharp_bh >= target_sharp_bypass * 0.55,
        "40-BH Singulux in-focus resolution target lost too much sharpness: {target_sharp_bh:.4} vs bypass {target_sharp_bypass:.4}"
    );
    assert!(
        bg_sharp_bh < bg_sharp_bypass * 0.58,
        "40-BH Singulux f/2.8 background lights should blur smoothly: {bg_sharp_bh:.4} vs bypass {bg_sharp_bypass:.4}"
    );

    // 4a. Zero white-balance color cast on the Studio resolution card relative to Bypass.
    let roi_mean_rgb = |img: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32| -> [f64; 3] {
        let x0 = ((u0 * img.width as f32) as u32).min(img.width.saturating_sub(1));
        let x1 = ((u1 * img.width as f32) as u32).clamp(x0 + 1, img.width);
        let y0 = ((v0 * img.height as f32) as u32).min(img.height.saturating_sub(1));
        let y1 = ((v1 * img.height as f32) as u32).clamp(y0 + 1, img.height);
        let mut sum = [0.0_f64; 3];
        let mut count = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = img.get(x, y);
                for c in 0..3 {
                    sum[c] += f64::from(p[c]);
                }
                count += 1;
            }
        }
        let inv = 1.0 / count.max(1) as f64;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };

    let card_bp = roi_mean_rgb(&out_bypass.linear, 0.67, 0.43, 0.79, 0.65);
    let card_bh = roi_mean_rgb(&out_bh.linear, 0.67, 0.43, 0.79, 0.65);
    let gains =
        [card_bh[0] / card_bp[0].max(1e-6), card_bh[1] / card_bp[1].max(1e-6), card_bh[2] / card_bp[2].max(1e-6)];
    let mean_gain = (gains[0] + gains[1] + gains[2]) / 3.0;
    let norm_gains = [gains[0] / mean_gain, gains[1] / mean_gain, gains[2] / mean_gain];
    let card_wb_spread =
        norm_gains.into_iter().fold(f64::NEG_INFINITY, f64::max) - norm_gains.into_iter().fold(f64::INFINITY, f64::min);
    assert!(
        card_wb_spread < 0.03,
        "16-BH quadruplet introduced color cast on resolution card: spread={card_wb_spread:.5}, norm_gains={norm_gains:?}"
    );

    // 4b. Direct achromatic white-balance check on a pure neutral gray target at 1.25 m
    // (zero chromatic aberration — General Relativity's exact equivalence principle).
    let (gw, gh) = (160u32, 120u32);
    let gray_img =
        LinearRgbImage::from_pixels(gw, gh, vec![[0.50, 0.50, 0.50]; (gw * gh) as usize], ColorSpace::LinearSrgb);
    let gray_depth =
        DepthMap::from_meters(gw, gh, vec![1.25_f32; (gw * gh) as usize], 222.0, FocalSource::Exif, "NeutralGray", 0.0);
    renderer.upload_photo(304, &gray_img, &gray_depth).expect("upload neutral gray target");
    let out_gray = renderer.render_readback(&bh_params).expect("render neutral gray through 16-BH");
    assert_finite_output(&out_gray, gw, gh);

    let gray_rgb = roi_mean_rgb(&out_gray.linear, 0.35, 0.35, 0.65, 0.65);
    let gray_spread =
        gray_rgb.into_iter().fold(f64::NEG_INFINITY, f64::max) - gray_rgb.into_iter().fold(f64::INFINITY, f64::min);
    eprintln!(
        "16-BH neutral gray target mean RGB={gray_rgb:?}, channel spread={gray_spread:.6}, card_wb_spread={card_wb_spread:.6}"
    );
    assert!(
        gray_spread < 0.03,
        "16-BH quadruplet neutral gray target must stay achromatic (spread < 0.03), got {gray_spread:.5} (rgb={gray_rgb:?})"
    );
}

#[test]
fn black_hole_kerr_asymmetry_and_reissner_smaller_shadow() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (480u32, 320u32);

    // Horizontally and vertically mirror-symmetric bright grid at exact focus plane 1.25 m.
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    for y in 0..h {
        let dy = ((y as f32 + 0.5) - h as f32 * 0.5).abs();
        for x in 0..w {
            let dx = ((x as f32 + 0.5) - w as f32 * 0.5).abs();
            let on_line = (dx % 18.0) < 2.2 || (dy % 18.0) < 2.2;
            let v = if on_line { 0.85 } else { 0.42 };
            img.set(x, y, [v, v, v]);
        }
    }
    let depth = DepthMap::from_meters(w, h, vec![1.25_f32; (w * h) as usize], 640.0, FocalSource::Exif, "SymGrid", 0.0);
    renderer.upload_photo(401, &img, &depth).expect("upload symmetric grid");

    let cfg = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 6,
        num_defocus: 7,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };

    let render_bh =
        |renderer: &mut OpticalRenderer, lens: &eriscamera_optics::LensPrescription| -> crate::RenderedOutput {
            let atlas = generate_psf_atlas(lens, 1.4, 1.25, &cfg);
            renderer.upload_psf_atlas(&atlas).expect("upload BH atlas");
            let mut p = RenderParams::for_lens(lens, 1.25, 1.4, 50.0);
            p.output_color_space = ColorSpace::LinearSrgb;
            p.character.distortion_strength = 0.0;
            p.character.vignetting_strength = 0.0;
            p.character.veiling_glare_strength = 0.0;
            p.character.grain_strength = 0.0;
            let out = renderer.render_readback(&p).expect("render BH");
            assert_finite_output(&out, w, h);
            out
        };

    let out_schw = render_bh(&mut renderer, &einstein_grav_50());
    let out_kerr = render_bh(&mut renderer, &kerr_spin_50());
    let out_rn = render_bh(&mut renderer, &reissner_charged_50());

    let luma = |p: [f32; 3]| -> f64 { 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]) };

    let mirror_lr_diff = |im: &LinearRgbImage, u0: f32, v0: f32, v1: f32| -> f64 {
        let x0 = ((u0 * im.width as f32) as u32).min(im.width / 2);
        let y0 = ((v0 * im.height as f32) as u32).min(im.height.saturating_sub(1));
        let y1 = ((v1 * im.height as f32) as u32).clamp(y0 + 1, im.height);
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for y in y0..y1 {
            for x in x0..(im.width / 2) {
                let pl = im.get(x, y);
                let pr = im.get(im.width - 1 - x, y);
                sum += f64::from((pl[0] - pr[0]).abs() + (pl[1] - pr[1]).abs() + (pl[2] - pr[2]).abs()) / 3.0;
                count += 1;
            }
        }
        sum / count.max(1) as f64
    };

    let dark_count_and_luma = |im: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32| -> (usize, f64) {
        let x0 = ((u0 * im.width as f32) as u32).min(im.width.saturating_sub(1));
        let x1 = ((u1 * im.width as f32) as u32).clamp(x0 + 1, im.width);
        let y0 = ((v0 * im.height as f32) as u32).min(im.height.saturating_sub(1));
        let y1 = ((v1 * im.height as f32) as u32).clamp(y0 + 1, im.height);
        let mut dark = 0usize;
        let mut lsum = 0.0_f64;
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let l = luma(im.get(x, y));
                if l < 0.08 {
                    dark += 1;
                }
                lsum += l;
                cnt += 1;
            }
        }
        (dark, lsum / cnt.max(1) as f64)
    };

    let roi_diff = |a: &LinearRgbImage, b: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32| -> f64 {
        let x0 = ((u0 * a.width as f32) as u32).min(a.width.saturating_sub(1));
        let x1 = ((u1 * a.width as f32) as u32).clamp(x0 + 1, a.width);
        let y0 = ((v0 * a.height as f32) as u32).min(a.height.saturating_sub(1));
        let y1 = ((v1 * a.height as f32) as u32).clamp(y0 + 1, a.height);
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let pa = a.get(x, y);
                let pb = b.get(x, y);
                sum += f64::from((pa[0] - pb[0]).abs() + (pa[1] - pb[1]).abs() + (pa[2] - pb[2]).abs()) / 3.0;
                cnt += 1;
            }
        }
        sum / cnt.max(1) as f64
    };

    let schw_lr = mirror_lr_diff(&out_schw.linear, 0.28, 0.18, 0.82);
    let kerr_lr = mirror_lr_diff(&out_kerr.linear, 0.28, 0.18, 0.82);
    let rn_lr = mirror_lr_diff(&out_rn.linear, 0.28, 0.18, 0.82);

    let (schw_dark, _) = dark_count_and_luma(&out_schw.linear, 0.28, 0.18, 0.72, 0.82);
    let (rn_dark, _) = dark_count_and_luma(&out_rn.linear, 0.28, 0.18, 0.72, 0.82);
    let (kerr_dark_left, _) = dark_count_and_luma(&out_kerr.linear, 0.28, 0.18, 0.50, 0.82);
    let (kerr_dark_right, _) = dark_count_and_luma(&out_kerr.linear, 0.50, 0.18, 0.72, 0.82);
    let (_, kerr_luma_left) = dark_count_and_luma(&out_kerr.linear, 0.38, 0.30, 0.50, 0.70);
    let (_, kerr_luma_right) = dark_count_and_luma(&out_kerr.linear, 0.50, 0.30, 0.62, 0.70);
    let rn_vs_schw = roi_diff(&out_rn.linear, &out_schw.linear, 0.28, 0.18, 0.72, 0.82);

    eprintln!(
        "BH GPU render: LR diff (Schw={schw_lr:.5}, Kerr={kerr_lr:.5}, RN={rn_lr:.5}); shadow px (Schw={schw_dark}, RN={rn_dark}, Kerr L={kerr_dark_left} vs R={kerr_dark_right}); Kerr luma (L={kerr_luma_left:.4} vs R={kerr_luma_right:.4}); RN vs Schw diff={rn_vs_schw:.5}"
    );

    assert!(schw_lr < 0.02, "Schwarzschild BH must stay horizontally symmetric, got lr_diff={schw_lr:.5}");
    assert!(
        kerr_lr > 0.06 && kerr_lr > schw_lr * 4.0,
        "Kerr spinning BH must produce strong left-vs-right asymmetry: kerr={kerr_lr:.5} vs schw={schw_lr:.5}"
    );
    assert!(
        kerr_dark_left > kerr_dark_right * 3 / 2,
        "Kerr retrograde (left) shadow ({kerr_dark_left}) must exceed prograde (right) shadow ({kerr_dark_right})"
    );
    assert!(
        kerr_luma_right > kerr_luma_left * 1.15,
        "Kerr prograde Doppler crescent (right={kerr_luma_right:.4}) must be brighter than retrograde side (left={kerr_luma_left:.4})"
    );
    assert!(rn_lr < 0.02, "Reissner-Nordström BH must stay horizontally symmetric, got lr_diff={rn_lr:.5}");
    assert!(
        schw_dark > 400 && rn_dark > 100 && rn_dark < (schw_dark * 82) / 100,
        "Charged RN BH shadow ({rn_dark} px) must be visibly smaller than Schwarzschild ({schw_dark} px)"
    );
    assert!(
        rn_vs_schw > 0.02,
        "Reissner-Nordström BH must be visibly distinct from Schwarzschild (diff={rn_vs_schw:.5})"
    );
}

#[test]
fn realistic_materials_liquid_cheddar_tint_haze_vs_ideal_toggle() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (480u32, 320u32);

    // Neutral in-focus test chart at 1.25 m: left half uniform neutral gray patch,
    // right half crisp 3 px neutral checkerboard for measuring Mie subsurface blur.
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    for y in 0..h {
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let rgb = if u < 0.50 {
                [0.65, 0.65, 0.65]
            } else if ((x / 3) + (y / 3)).is_multiple_of(2) {
                [0.85, 0.85, 0.85]
            } else {
                [0.08, 0.08, 0.08]
            };
            img.set(x, y, rgb);
        }
    }
    let depth =
        DepthMap::from_meters(w, h, vec![1.25_f32; (w * h) as usize], 640.0, FocalSource::Exif, "CheddarChart", 0.0);
    renderer.upload_photo(402, &img, &depth).expect("upload cheddar chart");

    // Build a Liquid Cheddar Double-Gauss 50mm lens with neutral coating cast so ONLY physical
    // Beer-Lambert absorption & Mie dairy scattering act on the image.
    let mut cheddar = zeiss_planar_50();
    cheddar.id = "liquid-cheddar-50".to_string();
    cheddar.character.color_cast_rgb = [1.0, 1.0, 1.0];
    for s in &mut cheddar.surfaces {
        if matches!(s.kind, SurfaceKind::Refract { .. }) && !s.glass.is_air() {
            s.glass = Glass::liquid_cheddar();
        }
    }

    let cfg_real = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 6,
        num_defocus: 7,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };
    let cfg_ideal = PsfAtlasConfig { realistic_materials: false, ..cfg_real.clone() };

    let atlas_real = generate_psf_atlas(&cheddar, 1.4, 1.25, &cfg_real);
    let atlas_ideal = generate_psf_atlas(&cheddar, 1.4, 1.25, &cfg_ideal);
    assert!(atlas_real.material_haze > 0.45, "cheddar haze={}", atlas_real.material_haze);
    assert!(atlas_real.material_blur_mm > 0.12, "cheddar blur_mm={}", atlas_real.material_blur_mm);

    let mean_rgb = |im: &LinearRgbImage, u0: f32, v0: f32, u1: f32, v1: f32| -> [f64; 3] {
        let x0 = ((u0 * im.width as f32) as u32).min(im.width.saturating_sub(1));
        let x1 = ((u1 * im.width as f32) as u32).clamp(x0 + 1, im.width);
        let y0 = ((v0 * im.height as f32) as u32).min(im.height.saturating_sub(1));
        let y1 = ((v1 * im.height as f32) as u32).clamp(y0 + 1, im.height);
        let mut sum = [0.0_f64; 3];
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = im.get(x, y);
                for c in 0..3 {
                    sum[c] += f64::from(p[c]);
                }
                cnt += 1;
            }
        }
        let inv = 1.0 / cnt.max(1) as f64;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };

    // 1. Render with `realistic_materials = true` (even with veiling_glare_strength = 0.0,
    //    Pass 3 MUST still execute to supply the creamy volumetric Mie haze field!).
    renderer.upload_psf_atlas(&atlas_real).expect("upload realistic cheddar atlas");
    let mut p_real = RenderParams::for_lens(&cheddar, 1.25, 1.4, 50.0);
    p_real.realistic_materials = true;
    p_real.output_color_space = ColorSpace::LinearSrgb;
    p_real.character.distortion_strength = 0.0;
    p_real.character.vignetting_strength = 0.0;
    p_real.character.veiling_glare_strength = 0.0;
    p_real.character.grain_strength = 0.0;
    let out_real = renderer.render_readback(&p_real).expect("render realistic cheddar");
    assert_finite_output(&out_real, w, h);

    // 2. Toggle `realistic_materials = false` on GPU with ideal lossless atlas.
    renderer.upload_psf_atlas(&atlas_ideal).expect("upload ideal cheddar atlas");
    let mut p_ideal = p_real.clone();
    p_ideal.realistic_materials = false;
    let out_ideal = renderer.render_readback(&p_ideal).expect("render ideal cheddar");
    assert_finite_output(&out_ideal, w, h);

    let rgb_real = mean_rgb(&out_real.linear, 0.14, 0.24, 0.40, 0.76);
    let rgb_ideal = mean_rgb(&out_ideal.linear, 0.14, 0.24, 0.40, 0.76);
    let sharp_real = region_sharpness(&out_real.linear, 0.58, 0.22, 0.88, 0.78);
    let sharp_ideal = region_sharpness(&out_ideal.linear, 0.58, 0.22, 0.88, 0.78);

    let ideal_mean = (rgb_ideal[0] + rgb_ideal[1] + rgb_ideal[2]) / 3.0;
    let ideal_spread = (rgb_ideal.into_iter().fold(f64::NEG_INFINITY, f64::max)
        - rgb_ideal.into_iter().fold(f64::INFINITY, f64::min))
        / ideal_mean.max(1e-6);

    eprintln!(
        "Liquid Cheddar GPU: real RGB={rgb_real:?} sharp={sharp_real:.5} vs ideal RGB={rgb_ideal:?} (spread={ideal_spread:.5}) sharp={sharp_ideal:.5}"
    );

    assert!(
        rgb_real[0] > rgb_real[1] && rgb_real[1] > rgb_real[2] * 2.5,
        "Liquid Cheddar (realistic_materials=true) must produce strong golden-amber tint (R > G > 2.5*B), got {rgb_real:?}"
    );
    assert!(
        ideal_spread < 0.05,
        "Liquid Cheddar (realistic_materials=false) must restore near-neutral white balance, got spread={ideal_spread:.5} ({rgb_ideal:?})"
    );
    assert!(
        sharp_real < sharp_ideal * 0.60,
        "Liquid Cheddar (realistic_materials=true) must soften in-focus detail via Mie haze/blur: real={sharp_real:.5} vs ideal={sharp_ideal:.5}"
    );
}

#[test]
fn ergolux_coulomblux_and_fromagelux_render_sharp_images_on_metal() {
    use eriscamera_optics::{coulomblux_50, ergolux_50, fromagelux_85};

    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (640u32, 426u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);
    renderer.upload_photo(505, &photo_img, &depth).expect("upload calibration photo");

    let cfg = PsfAtlasConfig {
        kernel_size: 33,
        num_fields: 6,
        num_defocus: 7,
        rays_per_wavelength: 1024,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };

    let mut bypass_params = RenderParams::for_lens(&ergolux_50(), 1.25, 2.4, 50.0);
    bypass_params.view_mode = ViewMode::Bypass;
    bypass_params.output_color_space = ColorSpace::LinearSrgb;
    let out_bypass = renderer.render_readback(&bypass_params).expect("render bypass");
    let bypass_target = region_sharpness(&out_bypass.linear, 0.66, 0.42, 0.80, 0.66);

    for lens in [ergolux_50(), coulomblux_50(), fromagelux_85()] {
        let f_stop = lens.max_aperture as f32;
        let atlas = generate_psf_atlas(&lens, f64::from(f_stop), 1.25, &cfg);
        renderer.upload_psf_atlas(&atlas).expect("upload atlas");
        let mut p = RenderParams::for_lens(&lens, 1.25, f_stop, 50.0);
        assert_eq!(p.field_warp_kind, 0, "{} must render clean without single-BH screen warp", lens.id);
        p.realistic_materials = true;
        p.output_color_space = ColorSpace::LinearSrgb;
        p.character.bokeh_quality = BokehQuality::Export;
        let out = renderer.render_readback(&p).expect("render lens");
        assert_finite_output(&out, w, h);

        let sharp = region_sharpness(&out.linear, 0.66, 0.42, 0.80, 0.66);
        let ratio = sharp / bypass_target.max(1e-9);
        eprintln!(
            "{} @ f/{:.1} (realistic_materials=true): target sharp={sharp:.4} vs bypass={bypass_target:.4} ({:.1}%), blur_mm={:.4}",
            lens.id,
            f_stop,
            100.0 * ratio,
            atlas.material_blur_mm,
        );
        let min_ratio = if lens.id == "fromagelux-85" { 0.45 } else { 0.65 };
        assert!(
            ratio >= min_ratio,
            "{} lost too much sharpness in realistic mode: {ratio:.3} < {min_ratio:.2}",
            lens.id
        );
    }
}

#[test]
fn thoriated_and_new_real_lenses_render_on_metal() {
    use eriscamera_optics::{
        apo_lanthar_50, kodak_aero_ektar_178, leica_noctilux_50, petzval_85, super_takumar_50, trioplan_100,
        zeiss_planar_50_f07,
    };

    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (480u32, 320u32);
    let (photo_img, depth) = make_optical_calibration_scene(w, h);
    renderer.upload_photo(606, &photo_img, &depth).expect("upload calibration photo");

    let cfg_real = PsfAtlasConfig {
        kernel_size: 25,
        num_fields: 5,
        num_defocus: 5,
        rays_per_wavelength: 512,
        spectral_target: SpectralTarget::LinearDisplayP3,
        realistic_materials: true,
    };
    let cfg_ideal = PsfAtlasConfig { realistic_materials: false, ..cfg_real.clone() };

    let card_mean_rgb = |im: &LinearRgbImage| -> [f64; 3] {
        let mut s = [0.0_f64; 3];
        let mut n = 0usize;
        for y in (h * 46 / 100)..(h * 64 / 100) {
            for x in (w * 67 / 100)..(w * 79 / 100) {
                let px = im.get(x, y);
                s[0] += f64::from(px[0]);
                s[1] += f64::from(px[1]);
                s[2] += f64::from(px[2]);
                n += 1;
            }
        }
        let inv = 1.0 / n.max(1) as f64;
        [s[0] * inv, s[1] * inv, s[2] * inv]
    };

    // 1. Radioactive thoriated Aero-Ektar & Super-Takumar: strong authentic amber tint (R >> B)
    //    with crisp zero-haze focus in realistic mode, UV-cured neutral in ideal mode!
    for (lens, min_rb) in [(kodak_aero_ektar_178(), 2.5_f64), (super_takumar_50(), 1.7_f64)] {
        let f_stop = lens.max_aperture as f32;
        let atlas_real = generate_psf_atlas(&lens, f64::from(f_stop), 1.25, &cfg_real);
        assert_eq!(atlas_real.material_haze, 0.0, "{} must have zero haze", lens.id);
        renderer.upload_psf_atlas(&atlas_real).expect("upload thoriated real atlas");
        let mut p_real = RenderParams::for_lens(&lens, 1.25, f_stop, 50.0);
        p_real.realistic_materials = true;
        p_real.output_color_space = ColorSpace::LinearSrgb;
        let out_real = renderer.render_readback(&p_real).expect("render thoriated realistic");
        assert_finite_output(&out_real, w, h);
        let rgb_real = card_mean_rgb(&out_real.linear);

        let atlas_ideal = generate_psf_atlas(&lens, f64::from(f_stop), 1.25, &cfg_ideal);
        renderer.upload_psf_atlas(&atlas_ideal).expect("upload thoriated ideal atlas");
        let mut p_ideal = RenderParams::for_lens(&lens, 1.25, f_stop, 50.0);
        p_ideal.realistic_materials = false;
        p_ideal.output_color_space = ColorSpace::LinearSrgb;
        let out_ideal = renderer.render_readback(&p_ideal).expect("render thoriated ideal");
        let rgb_ideal = card_mean_rgb(&out_ideal.linear);

        let rb_real = rgb_real[0] / rgb_real[2].max(1e-6);
        let rb_ideal = rgb_ideal[0] / rgb_ideal[2].max(1e-6);
        eprintln!(
            "{} GPU card RGB: real={rgb_real:?} (R/B={rb_real:.2}) vs ideal={rgb_ideal:?} (R/B={rb_ideal:.2})",
            lens.id
        );
        assert!(rb_real >= min_rb, "{} realistic R/B={rb_real:.2} < {min_rb:.2}", lens.id);
        assert!((rb_ideal - 1.0).abs() < 0.15, "{} ideal R/B={rb_ideal:.2} should be neutral", lens.id);
    }

    // 2. Signature new real lenses render cleanly on Metal wide open.
    for lens in [zeiss_planar_50_f07(), leica_noctilux_50(), trioplan_100(), petzval_85(), apo_lanthar_50()] {
        let f_stop = lens.max_aperture as f32;
        let atlas = generate_psf_atlas(&lens, f64::from(f_stop), 1.25, &cfg_real);
        renderer.upload_psf_atlas(&atlas).expect("upload lens atlas");
        let mut p = RenderParams::for_lens(&lens, 1.25, f_stop, 50.0);
        p.output_color_space = ColorSpace::LinearSrgb;
        let out = renderer.render_readback(&p).expect("render new real lens");
        assert_finite_output(&out, w, h);
    }
}

#[test]
fn raw_linear_passthrough_native_blur_subtraction_and_taking_lens_compensation() {
    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (320u32, 240u32);

    // Build a calibration scene with:
    // - An in-focus HDR specular block (> 6.0 linear) on the left at 1.25 m
    // - A crisp high-frequency 3 px checkerboard background at 8.0 m across the right half
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    let mut depth_m = vec![8.0_f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut rgb = if ((x / 3) + (y / 3)).is_multiple_of(2) { [0.80, 0.80, 0.80] } else { [0.10, 0.10, 0.10] };
            if (32..96).contains(&x) && (80..160).contains(&y) {
                depth_m[(y * w + x) as usize] = 1.25;
                rgb = [6.5, 4.2, 2.0];
            }
            img.set(x, y, rgb);
        }
    }
    let depth = DepthMap::from_meters(w, h, depth_m, 444.0, FocalSource::Exif, "RawExifTest", 0.0);
    let planar = zeiss_planar_50();
    let atlas = generate_psf_atlas(&planar, 1.4, 1.25, &fast_atlas_config());

    renderer.upload_photo(707, &img, &depth).expect("upload test photo");
    renderer.upload_psf_atlas(&atlas).expect("upload planar atlas");

    // 1. Optical-only linear pass-through preserves HDR specular peak > 5.0 unclipped in `linear`!
    let mut p_lin = RenderParams::for_lens(&planar, 1.25, 1.4, 50.0);
    p_lin.output_color_space = ColorSpace::LinearSrgb;
    p_lin.linear_passthrough = true;
    p_lin.character.vignetting_strength = 0.0;
    p_lin.character.distortion_strength = 0.0;
    p_lin.character.veiling_glare_strength = 0.0;
    p_lin.character.grain_strength = 0.5; // Must NOT affect linear output!
    let out_lin = renderer.render_readback(&p_lin).expect("render linear passthrough");
    assert_finite_output(&out_lin, w, h);
    let hdr_px = out_lin.linear.get(64, 120);
    assert!(hdr_px[0] > 5.5, "linear_passthrough clipped HDR specular peak: {hdr_px:?}");

    // 2. Native aperture blur subtraction: on a full-frame 50mm f/1.4 source photo, stopping down
    //    the emulated lens to f/2.8 with `subtract_native_blur = true` adds ZERO extra background
    //    blur (background stays much sharper than `subtract_native_blur = false`)!
    let mut p_no_sub = p_lin.clone();
    p_no_sub.f_stop = 2.8;
    p_no_sub.source_f_number = 1.4;
    p_no_sub.source_crop_factor = 1.0;
    p_no_sub.subtract_native_blur = false;
    let out_no_sub = renderer.render_readback(&p_no_sub).expect("render without native blur sub");

    let mut p_sub = p_no_sub.clone();
    p_sub.subtract_native_blur = true;
    let out_sub = renderer.render_readback(&p_sub).expect("render with native blur sub");

    let bg_no_sub = region_sharpness(&out_no_sub.linear, 0.55, 0.15, 0.92, 0.85);
    let bg_sub = region_sharpness(&out_sub.linear, 0.55, 0.15, 0.92, 0.85);
    eprintln!(
        "Native blur subtraction (FF 50mm f/1.4 -> emu f/2.8): bg sharp sub={bg_sub:.4} vs no_sub={bg_no_sub:.4}"
    );
    assert!(
        bg_sub > bg_no_sub * 1.8,
        "native blur subtraction should avoid double-blurring FF f/1.4 @ f/2.8: sub={bg_sub:.4} vs no_sub={bg_no_sub:.4}"
    );

    // 3. DNG FixVignetteRadial taking-lens compensation lifts dark corners when enabled!
    let mut p_vig_off = p_lin.clone();
    p_vig_off.native_vignette_k = [0.40, 0.20, 0.0, 0.0];
    p_vig_off.compensate_taking_lens = false;
    let out_vig_off = renderer.render_readback(&p_vig_off).expect("render vignette comp off");

    let mut p_vig_on = p_vig_off.clone();
    p_vig_on.compensate_taking_lens = true;
    let out_vig_on = renderer.render_readback(&p_vig_on).expect("render vignette comp on");

    let corner_off = out_vig_off.linear.get(w - 6, h - 6);
    let corner_on = out_vig_on.linear.get(w - 6, h - 6);
    assert!(
        corner_on[0] > corner_off[0] * 1.35,
        "taking-lens vignette compensation should lift corner brightness: on={corner_on:?} vs off={corner_off:?}"
    );
}

#[test]
fn gpu_film_emulsion_cinestill_halation_trix_bw_and_linear_passthrough_skip() {
    use eriscamera_film::{FilmGpuPackage, FilmProcessSettings, find_film};

    let mut renderer = OpticalRenderer::new_headless().expect("create headless wgpu renderer");
    let (w, h) = (360u32, 240u32);

    // Night scene: dark [0.02, 0.02, 0.02] backdrop with a bright white HDR streetlight [8.0, 8.0, 8.0]
    // at center (180, 120, radius 8 px) plus a vivid chromatic color patch on the left.
    let mut img = LinearRgbImage::zeros(w, h, ColorSpace::LinearSrgb);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - 180.0;
            let dy = y as f32 - 120.0;
            let r2 = dx * dx + dy * dy;
            let rgb = if r2 <= 64.0 {
                [8.0, 8.0, 8.0]
            } else if x < 80 && (80..160).contains(&y) {
                [0.65, 0.14, 0.08]
            } else {
                [0.02, 0.02, 0.02]
            };
            img.set(x, y, rgb);
        }
    }
    let depth = DepthMap::from_meters(w, h, vec![2.0_f32; (w * h) as usize], 500.0, FocalSource::Exif, "FilmTest", 0.0);
    let planar = zeiss_planar_50();
    let atlas = generate_psf_atlas(&planar, 2.8, 2.0, &fast_atlas_config());

    renderer.upload_photo(808, &img, &depth).expect("upload film test photo");
    renderer.upload_psf_atlas(&atlas).expect("upload planar atlas");

    let mut base_params = RenderParams::for_lens(&planar, 2.0, 2.8, 50.0);
    base_params.bypass_lens = true; // Isolate pure Pass 5 film emulsion physics!
    base_params.output_color_space = ColorSpace::LinearSrgb;
    base_params.film_enabled = true;

    // Helper: average RGB in an annular halo ~10..15 px from the bright light center (just outside the 8px lamp!).
    let halo_mean_rgb = |im: &LinearRgbImage| -> [f64; 3] {
        let mut s = [0.0_f64; 3];
        let mut n = 0usize;
        for y in 104..=136 {
            for x in 164..=196 {
                let r = ((x as f32 - 180.0).hypot(y as f32 - 120.0)) as f64;
                if (9.5..=14.0).contains(&r) {
                    let p = im.get(x, y);
                    s[0] += f64::from(p[0]);
                    s[1] += f64::from(p[1]);
                    s[2] += f64::from(p[2]);
                    n += 1;
                }
            }
        }
        let inv = 1.0 / n.max(1) as f64;
        [s[0] * inv, s[1] * inv, s[2] * inv]
    };

    // 1. CineStill 800T (stripped remjet) vs Kodak Vision3 500T (intact remjet).
    let cs_stock = find_film("cinestill-800t").unwrap();
    let v3_stock = find_film("kodak-vision3-500t").unwrap();
    let no_grain = FilmProcessSettings { grain_strength: 0.0, ..FilmProcessSettings::default() };

    let pkg_cs = FilmGpuPackage::build(&cs_stock, &no_grain);
    let pkg_v3 = FilmGpuPackage::build(&v3_stock, &no_grain);
    let pkg_v3_strip = FilmGpuPackage::build(&v3_stock, &FilmProcessSettings { strip_remjet: true, ..no_grain });

    renderer.upload_film_package(Some(&pkg_cs));
    let out_cs = renderer.render_readback(&base_params).expect("render CineStill 800T");
    assert_finite_output(&out_cs, w, h);

    renderer.upload_film_package(Some(&pkg_v3));
    let out_v3 = renderer.render_readback(&base_params).expect("render Vision3 500T");
    assert_finite_output(&out_v3, w, h);

    renderer.upload_film_package(Some(&pkg_v3_strip));
    let out_v3_strip = renderer.render_readback(&base_params).expect("render Vision3 500T stripped");
    assert_finite_output(&out_v3_strip, w, h);

    let halo_cs = halo_mean_rgb(&out_cs.linear);
    let halo_v3 = halo_mean_rgb(&out_v3.linear);
    let halo_v3_strip = halo_mean_rgb(&out_v3_strip.linear);
    eprintln!("GPU Halation halo RGB: CineStill={halo_cs:?} | V3_strip={halo_v3_strip:?} | V3_remjet={halo_v3:?}");

    // CineStill 800T and stripped Vision3 must exhibit a strong red-orange halation halo (R >> B, R >> Remjet)!
    assert!(
        halo_cs[0] > halo_v3[0] * 3.0 && halo_cs[0] > halo_cs[2] * 3.0,
        "CineStill 800T failed to produce red halation halo: cs={halo_cs:?} vs v3={halo_v3:?}"
    );
    assert!(
        halo_v3_strip[0] > halo_v3[0] * 3.0 && halo_v3_strip[0] > halo_v3_strip[2] * 3.0,
        "Stripped Vision3 500T failed to produce red halation halo: strip={halo_v3_strip:?} vs remjet={halo_v3:?}"
    );

    // 2. Kodak Tri-X 400 B&W produces strictly neutral monochrome output (R == G == B) even on vivid red!
    let trix_stock = find_film("kodak-trix-400").unwrap();
    let pkg_trix = FilmGpuPackage::build(&trix_stock, &FilmProcessSettings::default());
    renderer.upload_film_package(Some(&pkg_trix));
    let out_trix = renderer.render_readback(&base_params).expect("render Tri-X 400");
    assert_finite_output(&out_trix, w, h);
    let bw_px = out_trix.linear.get(40, 120);
    let bw_spread = (bw_px[0] - bw_px[1]).abs().max((bw_px[1] - bw_px[2]).abs());
    assert!(bw_spread < 1e-4, "Tri-X 400 B&W not strictly monochrome on red patch: {bw_px:?}");

    // 3. Linear DNG pass-through mode (`linear_passthrough = true`) skips film curve & preserves HDR peak > 6.0!
    let mut p_raw = base_params.clone();
    p_raw.linear_passthrough = true;
    let out_raw = renderer.render_readback(&p_raw).expect("render linear passthrough with film enabled");
    let raw_peak = out_raw.linear.get(180, 120);
    assert!(raw_peak[0] > 6.0, "linear_passthrough should skip film compression and preserve HDR peak: {raw_peak:?}");
}
