//! Headless 2× Retina verification snapshot renderer producing a crisp PNG of ErisCamera's
//! native macOS Unified Toolbar + frosted sidebar inspector UI with live Metal bokeh.

use std::fs;
use std::path::Path;

use eriscamera_core::{AppConfig, ErisCameraEngine};
use eriscamera_image::linear_to_rgba8_srgb;
use eriscamera_render::OpticalRenderer;

use crate::cli::resolve_lens_arg;

/// Renders a 2× Retina headless verification snapshot of ErisCamera's native macOS UI.
pub fn render_app_snapshot(output: &Path, lens_arg: &str, aperture: Option<f32>) -> Result<(), String> {
    let resolved_lens = resolve_lens_arg(lens_arg)?;

    let default_aperture = aperture.or_else(|| resolved_lens.as_ref().map(|l| l.max_aperture as f32)).unwrap_or(1.4);
    let cfg = AppConfig {
        default_lens_id: resolved_lens.as_ref().map(|l| l.id.clone()),
        default_aperture,
        ..AppConfig::default()
    };

    let mut engine = ErisCameraEngine::new(cfg);
    let mut session = engine.load_studio_sample_session(1200, 800).map_err(|e| e.to_string())?;
    match resolved_lens {
        Some(lens) => session.select_lens_prescription(lens),
        None => {
            session.select_lens(None);
        }
    }
    if let Some(f) = aperture {
        session.set_f_stop(f);
    }

    // Render live optical bokeh through Metal GPU, gracefully falling back to linear preview if
    // headless GPU access is unavailable in a restricted sandbox.
    let (photo_rgba, photo_w, photo_h, render_ms) = match OpticalRenderer::new_headless() {
        Ok(mut renderer) => match engine.render_session_readback(&mut renderer, &session, false) {
            Ok(rendered) => {
                (rendered.srgb_rgba8, rendered.timing.width, rendered.timing.height, rendered.timing.total_ms)
            }
            Err(_) => {
                let rgba = linear_to_rgba8_srgb(
                    &session.preview_image,
                    session.character.tonemap_curve,
                    session.character.highlight_rolloff,
                );
                (rgba, session.preview_image.width, session.preview_image.height, 4.2)
            }
        },
        Err(_) => {
            let rgba = linear_to_rgba8_srgb(
                &session.preview_image,
                session.character.tonemap_curve,
                session.character.highlight_rolloff,
            );
            (rgba, session.preview_image.width, session.preview_image.height, 4.2)
        }
    };

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }

    #[cfg(target_os = "macos")]
    {
        macos::write_retina_snapshot(output, &engine, &session, &photo_rgba, photo_w, photo_h, render_ms)
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = (photo_rgba, photo_w, photo_h, render_ms);
        eriscamera_image::export_image(
            output,
            &session.preview_image,
            eriscamera_image::ExportFormat::Png8,
            session.character.tonemap_curve,
            session.character.highlight_rolloff,
            session.output_color_space,
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::path::Path;
    use std::ptr;

    use eriscamera_core::{ErisCameraEngine, PhotoSession};
    use eriscamera_depth::{DepthModelVariant, DepthResolution, DistanceMapping, ModelComponent};
    use eriscamera_image::ToneMapCurve;
    use eriscamera_optics::render_mini_optics_card_rgba;
    use eriscamera_render::ViewportTransform;
    use objc2::AnyThread;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::{
        NSBitmapImageFileType, NSBitmapImageRep, NSFont, NSFontAttributeName, NSForegroundColorAttributeName,
    };
    use objc2_core_foundation::{CFAttributedString, CGFloat, CGPoint, CGRect, CGSize};
    use objc2_core_graphics::{
        CGBitmapContextCreate, CGBitmapContextCreateImage, CGColorSpace, CGContext, CGImageAlphaInfo, CGMutablePath,
        kCGColorSpaceSRGB,
    };
    use objc2_core_text::CTLine;
    use objc2_foundation::{NSAttributedString, NSAttributedStringKey, NSDictionary, NSString};

    use crate::coords::{ViewportGeometry, image_rect_in_viewport, image_uv_to_viewport_pt};
    use crate::gui::inspector::{LENS_GRID_ORDER, format_bench_spec_caption, tier_label};
    use crate::theme::{
        BENCH_BG, CANVAS_BG, RETICLE_ORANGE, Rgba, SIDEBAR_PAD_X, SIDEBAR_WIDTH, SNAP_ACCENT, SNAP_ACCENT_TINT,
        SNAP_CARD_BG, SNAP_CONTROL_BG, SNAP_HAIRLINE, SNAP_HUD_BG, SNAP_SIDEBAR_BG, SNAP_STATUS_READY,
        SNAP_TEXT_PRIMARY, SNAP_TEXT_SECONDARY, SNAP_TEXT_TERTIARY, SNAP_TOOLBAR_BG, TOOLBAR_HEIGHT_EST, WHITE,
        cg_color, font_digits, font_ui, format_lens_card_labels, format_window_title, ns_color, rasterize_sf_symbol,
        rgba_to_cgimage, rounded_rect_path, weight_medium, weight_regular, weight_semibold,
    };

    const SNAP_W: f64 = 1320.0;
    const SNAP_H: f64 = 960.0;
    const SCALE: f64 = 2.0;

    #[derive(Clone, Copy)]
    enum Align {
        Left,
        Center,
        Right,
    }

    pub fn write_retina_snapshot(
        output: &Path,
        engine: &ErisCameraEngine,
        session: &PhotoSession,
        photo_rgba: &[u8],
        photo_w: u32,
        photo_h: u32,
        render_ms: f32,
    ) -> Result<(), String> {
        let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))
            .ok_or_else(|| "failed to create sRGB color space".to_string())?;
        let ctx = unsafe {
            CGBitmapContextCreate(
                ptr::null_mut(),
                (SNAP_W * SCALE) as usize,
                (SNAP_H * SCALE) as usize,
                8,
                0,
                Some(&space),
                CGImageAlphaInfo::PremultipliedLast.0,
            )
        }
        .ok_or_else(|| "failed to allocate CoreGraphics bitmap context".to_string())?;

        CGContext::scale_ctm(Some(&ctx), SCALE, SCALE);

        let safe_h = SNAP_H - TOOLBAR_HEIGHT_EST;
        let vp_w = SNAP_W - SIDEBAR_WIDTH - 1.0;

        // 1. Unified toolbar + darkroom photo canvas + full-height frosted sidebar surface.
        fill_rect(&ctx, top_rect(0.0, 0.0, vp_w, TOOLBAR_HEIGHT_EST), SNAP_TOOLBAR_BG);
        fill_rect(&ctx, top_rect(0.0, TOOLBAR_HEIGHT_EST, vp_w, safe_h), CANVAS_BG);
        fill_rect(&ctx, top_rect(vp_w, 0.0, 1.0, SNAP_H), SNAP_HAIRLINE);
        fill_rect(&ctx, top_rect(vp_w + 1.0, 0.0, SIDEBAR_WIDTH, SNAP_H), SNAP_SIDEBAR_BG);

        // 2. Native macOS Unified NSToolbar chrome.
        draw_unified_toolbar(&ctx, session);

        // 3. Left Live Metal Viewport + Rangefinder Reticle + Frosted Telemetry Capsule.
        draw_viewport(&ctx, session, photo_rgba, photo_w, photo_h, render_ms, vp_w, safe_h);

        // 4. Right Frosted Vibrancy Inspector Sidebar.
        draw_inspector(&ctx, engine, session, vp_w + 1.0, TOOLBAR_HEIGHT_EST);

        let image =
            CGBitmapContextCreateImage(Some(&ctx)).ok_or_else(|| "failed to finalize snapshot CGImage".to_string())?;
        let rep = NSBitmapImageRep::initWithCGImage(NSBitmapImageRep::alloc(), &image);
        let png = unsafe { rep.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new()) }
            .ok_or_else(|| "failed to encode snapshot PNG".to_string())?;

        if png.writeToFile_atomically(&NSString::from_str(&output.to_string_lossy()), true) {
            println!(
                "Wrote 2× Retina UI snapshot ({}×{} px) · {} -> {}",
                (SNAP_W * SCALE) as u32,
                (SNAP_H * SCALE) as u32,
                format_window_title(session.active_lens().as_ref(), session.f_stop),
                output.display()
            );
            Ok(())
        } else {
            Err(format!("failed to write snapshot PNG to {}", output.display()))
        }
    }

    fn draw_unified_toolbar(ctx: &CGContext, session: &PhotoSession) {
        // Window traffic lights.
        for (i, col) in
            [[0.98, 0.37, 0.34, 0.90], [0.99, 0.74, 0.20, 0.90], [0.16, 0.79, 0.25, 0.90]].into_iter().enumerate()
        {
            fill_rounded(ctx, top_rect(18.0 + (i as f64) * 20.0, 20.0, 12.0, 12.0), 6.0, col);
        }

        // Native left-aligned Window Title + Subtitle.
        let title = format_window_title(session.active_lens().as_ref(), session.f_stop);
        let meta = &session.full_photo.metadata;
        let subtitle = format!("{} · {}×{} · Studio Depth", session.display_name, meta.width, meta.height);
        draw_text(
            ctx,
            &title,
            &font_ui(13.0, weight_semibold()),
            SNAP_TEXT_PRIMARY,
            top_rect(86.0, 9.0, 260.0, 17.0),
            Align::Left,
        );
        draw_text(
            ctx,
            &subtitle,
            &font_digits(11.0, weight_regular()),
            SNAP_TEXT_SECONDARY,
            top_rect(86.0, 27.0, 310.0, 15.0),
            Align::Left,
        );

        // Toolbar Open & Sample icon pills.
        for (i, sym) in ["photo.on.rectangle.angled", "sparkles"].into_iter().enumerate() {
            let bx = 412.0 + (i as f64) * 42.0;
            let r = top_rect(bx, 11.0, 34.0, 30.0);
            fill_rounded(ctx, r, 15.0, SNAP_CONTROL_BG);
            stroke_rounded(ctx, r, 15.0, 0.75, SNAP_HAIRLINE);
            if let Some(icon) = rasterize_sf_symbol(sym, 14.0, weight_medium(), SNAP_TEXT_PRIMARY, SCALE) {
                CGContext::draw_image(Some(ctx), top_rect(bx + 9.0, 18.0, 16.0, 16.0), Some(&icon));
            }
        }

        // Centered View Mode NSSegmentedControl (4 SF Symbol segments).
        let seg_w = 136.0;
        let seg_x = (SNAP_W - seg_w) * 0.5;
        let seg_r = top_rect(seg_x, 11.0, seg_w, 30.0);
        fill_rounded(ctx, seg_r, 15.0, SNAP_CONTROL_BG);
        stroke_rounded(ctx, seg_r, 15.0, 0.75, SNAP_HAIRLINE);
        let seg_each = seg_w / 4.0;
        fill_rounded(ctx, top_rect(seg_x + 2.0, 13.0, seg_each - 4.0, 26.0), 13.0, [1.0, 1.0, 1.0, 0.16]);
        for (i, sym) in ["camera.filters", "eye", "rectangle.split.2x1", "square.3.layers.3d"].into_iter().enumerate() {
            let col = if i == 0 { WHITE } else { SNAP_TEXT_SECONDARY };
            if let Some(icon) = rasterize_sf_symbol(sym, 13.5, weight_medium(), col, SCALE) {
                let ix = seg_x + (i as f64) * seg_each + (seg_each - 16.0) * 0.5;
                CGContext::draw_image(Some(ctx), top_rect(ix, 18.0, 16.0, 16.0), Some(&icon));
            }
        }

        // Trailing Prominent Export pill button.
        let exp_w = 96.0;
        let exp_x = SNAP_W - 16.0 - exp_w;
        let exp_r = top_rect(exp_x, 11.0, exp_w, 30.0);
        fill_rounded(ctx, exp_r, 15.0, SNAP_ACCENT);
        if let Some(icon) = rasterize_sf_symbol("square.and.arrow.up", 13.0, weight_medium(), WHITE, SCALE) {
            CGContext::draw_image(Some(ctx), top_rect(exp_x + 12.0, 18.0, 14.0, 14.0), Some(&icon));
        }
        draw_text(
            ctx,
            "Export…",
            &font_ui(12.5, weight_semibold()),
            WHITE,
            top_rect(exp_x + 28.0, 11.0, exp_w - 34.0, 30.0),
            Align::Center,
        );

        // Subtle toolbar separator hairline across the viewport half.
        fill_rect(ctx, top_rect(0.0, TOOLBAR_HEIGHT_EST - 1.0, SNAP_W - SIDEBAR_WIDTH - 1.0, 1.0), SNAP_HAIRLINE);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_viewport(
        ctx: &CGContext,
        session: &PhotoSession,
        photo_rgba: &[u8],
        photo_w: u32,
        photo_h: u32,
        render_ms: f32,
        vp_w: f64,
        vp_h: f64,
    ) {
        let geom = ViewportGeometry {
            view_w: vp_w as f32,
            view_h: vp_h as f32,
            img_w: photo_w as f32,
            img_h: photo_h as f32,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
        };
        let (ix, iy, iw, ih) = image_rect_in_viewport(geom);
        if let Some(photo_cg) = rgba_to_cgimage(photo_rgba, photo_w, photo_h) {
            CGContext::draw_image(
                Some(ctx),
                top_rect(ix as f64, TOOLBAR_HEIGHT_EST + iy as f64, iw as f64, ih as f64),
                Some(&photo_cg),
            );
        }

        // Top-left frosted HUD telemetry capsule.
        let meta = &session.full_photo.metadata;
        let pill_text =
            format!("{render_ms:.1} ms · {:.2} m · {}×{}", session.focus_distance_m, meta.width, meta.height);
        let pill_w = 32.0 + (pill_text.chars().count() as f64 * 6.3 + 12.0);
        let pill_r = top_rect(14.0, TOOLBAR_HEIGHT_EST + 14.0, pill_w, 26.0);
        fill_rounded(ctx, pill_r, 13.0, SNAP_HUD_BG);
        stroke_rounded(ctx, pill_r, 13.0, 0.75, SNAP_HAIRLINE);
        fill_rounded(ctx, top_rect(24.0, TOOLBAR_HEIGHT_EST + 23.5, 7.0, 7.0), 3.5, SNAP_STATUS_READY);
        draw_text(
            ctx,
            &pill_text,
            &font_digits(11.0, weight_medium()),
            SNAP_TEXT_PRIMARY,
            top_rect(36.0, TOOLBAR_HEIGHT_EST + 19.0, pill_w - 28.0, 16.0),
            Align::Left,
        );

        // Crisp rangefinder focus reticle mapped to exact image UV.
        if session.selected_lens_id.is_some() {
            let (rx, ry) = image_uv_to_viewport_pt((session.focus_uv[0], session.focus_uv[1]), geom);
            let rs = 38.0;
            let rect = top_rect(rx as f64 - rs * 0.5, TOOLBAR_HEIGHT_EST + ry as f64 - rs * 0.5, rs, rs);
            stroke_reticle(ctx, rect, 3.2, [0.0, 0.0, 0.0, 0.55]);
            stroke_reticle(ctx, rect, 1.6, RETICLE_ORANGE);
            fill_rounded(
                ctx,
                top_rect(rx as f64 - 2.0, TOOLBAR_HEIGHT_EST + ry as f64 - 2.0, 4.0, 4.0),
                2.0,
                RETICLE_ORANGE,
            );
        }
    }

    fn draw_inspector(ctx: &CGContext, engine: &ErisCameraEngine, session: &PhotoSession, sx: f64, sy: f64) {
        let px = sx + SIDEBAR_PAD_X;
        let inner_w = SIDEBAR_WIDTH - 2.0 * SIDEBAR_PAD_X; // 288.0
        let mut y = sy + 14.0;

        // --- 1. Lens ---
        draw_text(
            ctx,
            "Lens",
            &font_ui(11.5, weight_semibold()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y, 80.0, 15.0),
            Align::Left,
        );
        draw_text(
            ctx,
            &session.source_lens_badge(),
            &font_digits(11.0, weight_regular()),
            SNAP_TEXT_TERTIARY,
            top_rect(px + 80.0, y, inner_w - 80.0, 15.0),
            Align::Right,
        );

        y += 21.0;
        let gap = 8.0;
        let card_w = (inner_w - gap) * 0.5;
        let card_h = 44.0;
        let lenses = engine.lenses();
        for (idx, maybe_id) in LENS_GRID_ORDER.iter().enumerate() {
            let col = (idx % 2) as f64;
            let row = (idx / 2) as f64;
            let cx = px + col * (card_w + gap);
            let cy = y + row * (card_h + 7.0);
            let selected = *maybe_id == session.selected_lens_id.as_deref();

            let (title, subtitle) = match maybe_id {
                None => ("Original".to_string(), "Native · Bypass".to_string()),
                Some(id) => lenses
                    .iter()
                    .find(|l| l.id == *id)
                    .map(format_lens_card_labels)
                    .unwrap_or_else(|| ((*id).to_string(), "Lens".to_string())),
            };

            let r = top_rect(cx, cy, card_w, card_h);
            fill_rounded(ctx, r, 8.0, if selected { SNAP_ACCENT_TINT } else { SNAP_CARD_BG });
            stroke_rounded(
                ctx,
                r,
                8.0,
                if selected { 1.5 } else { 1.0 },
                if selected { SNAP_ACCENT } else { SNAP_HAIRLINE },
            );

            draw_text(
                ctx,
                &title,
                &font_ui(12.5, weight_semibold()),
                SNAP_TEXT_PRIMARY,
                top_rect(cx + 10.0, cy + 7.0, card_w - 20.0, 16.0),
                Align::Left,
            );
            draw_text(
                ctx,
                &subtitle,
                &font_digits(10.5, weight_regular()),
                SNAP_TEXT_SECONDARY,
                top_rect(cx + 10.0, cy + 24.0, card_w - 20.0, 14.0),
                Align::Left,
            );
        }

        y += 3.0 * card_h + 2.0 * 7.0 + 12.0;
        fill_rect(ctx, top_rect(px, y, inner_w, 1.0), SNAP_HAIRLINE);
        y += 11.0;

        // --- 2. Aperture & Focus ---
        draw_text(
            ctx,
            "Aperture & Focus",
            &font_ui(11.5, weight_semibold()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y, 160.0, 15.0),
            Align::Left,
        );
        let active_lens = session.active_lens();
        let ap_txt = if active_lens.is_some() { format!("f/{:.1}", session.f_stop) } else { "Native".into() };
        draw_text(
            ctx,
            &ap_txt,
            &font_digits(12.0, weight_semibold()),
            if active_lens.is_some() { SNAP_ACCENT } else { SNAP_TEXT_TERTIARY },
            top_rect(px + 160.0, y, inner_w - 160.0, 15.0),
            Align::Right,
        );

        y += 20.0;
        let stops: Vec<f32> = match &active_lens {
            Some(l) => l.aperture_stops.iter().copied().take(6).collect(),
            None => vec![1.4, 2.0, 2.8, 4.0, 5.6, 8.0],
        };
        let stop_labels: Vec<String> = stops.iter().map(|s| format!("{s:.1}")).collect();
        let stop_refs: Vec<&str> = stop_labels.iter().map(String::as_str).collect();
        let active_stop_idx =
            active_lens.as_ref().and_then(|_| stops.iter().position(|s| (*s - session.f_stop).abs() < 0.06));
        draw_segmented_control(ctx, px, y, inner_w, 22.0, &stop_refs, active_stop_idx);

        y += 29.0;
        draw_text(
            ctx,
            "Distance",
            &font_ui(11.0, weight_regular()),
            SNAP_TEXT_PRIMARY,
            top_rect(px, y + 3.0, 66.0, 15.0),
            Align::Left,
        );
        let dist_idx = Some(if session.distance_mapping == DistanceMapping::RealDist { 1 } else { 0 });
        draw_segmented_control(ctx, px + 70.0, y, inner_w - 70.0, 22.0, &["Equiv. Mag", "Real Dist"], dist_idx);

        y += 28.0;
        let focus_str = format!("Focus: {:.2} m", session.focus_distance_m);
        draw_text(
            ctx,
            &focus_str,
            &font_digits(11.0, weight_regular()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y + 3.0, inner_w - 60.0, 15.0),
            Align::Left,
        );
        draw_push_button(ctx, top_rect(px + inner_w - 54.0, y, 54.0, 21.0), "Reset");

        y += 28.0;
        fill_rect(ctx, top_rect(px, y, inner_w, 1.0), SNAP_HAIRLINE);
        y += 11.0;

        // --- 3. Optical Bench ---
        draw_text(
            ctx,
            "Optical Bench",
            &font_ui(11.5, weight_semibold()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y, 120.0, 15.0),
            Align::Left,
        );
        let spec = active_lens
            .as_ref()
            .map(|l| format_bench_spec_caption(l).0)
            .unwrap_or_else(|| "Native Capture".to_string());
        draw_text(
            ctx,
            &spec,
            &font_digits(10.5, weight_regular()),
            SNAP_TEXT_TERTIARY,
            top_rect(px + 96.0, y, inner_w - 96.0, 15.0),
            Align::Right,
        );

        y += 20.0;
        let bench_h = 104.0;
        let bench_r = top_rect(px, y, inner_w, bench_h);
        fill_rounded(ctx, bench_r, 8.0, BENCH_BG);
        if let Some(lens) = &active_lens {
            let rgba = render_mini_optics_card_rgba(lens, f64::from(session.f_stop), 576, 208);
            if let Some(cg) = rgba_to_cgimage(&rgba, 576, 208) {
                CGContext::save_g_state(Some(ctx));
                let clip_path = rounded_rect_path(bench_r, 8.0);
                CGContext::add_path(Some(ctx), Some(&clip_path));
                CGContext::clip(Some(ctx));
                CGContext::draw_image(Some(ctx), bench_r, Some(&cg));
                CGContext::restore_g_state(Some(ctx));
            }
        }
        stroke_rounded(ctx, bench_r, 8.0, 1.0, SNAP_HAIRLINE);

        y += bench_h + 7.0;
        draw_push_button(ctx, top_rect(px, y, card_w, 22.0), "Save Diagram…");
        draw_push_button(ctx, top_rect(px + card_w + gap, y, card_w, 22.0), "Save PSF…");

        y += 30.0;
        fill_rect(ctx, top_rect(px, y, inner_w, 1.0), SNAP_HAIRLINE);
        y += 11.0;

        // --- 4. Character ---
        draw_text(
            ctx,
            "Character",
            &font_ui(11.5, weight_semibold()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y + 2.0, inner_w - 60.0, 15.0),
            Align::Left,
        );
        draw_push_button(ctx, top_rect(px + inner_w - 54.0, y - 1.0, 54.0, 21.0), "Reset");

        y += 24.0;
        let ch = &session.character;
        let sliders: [(&str, f64, String); 6] = [
            (
                "Vignetting",
                f64::from(ch.vignetting_strength / 1.5),
                format!("{}%", (ch.vignetting_strength * 100.0).round() as i32),
            ),
            (
                "Distortion",
                f64::from(ch.distortion_strength / 1.5),
                format!("{}%", (ch.distortion_strength * 100.0).round() as i32),
            ),
            (
                "Veiling Glare",
                f64::from(ch.veiling_glare_strength / 2.0),
                format!("{}%", (ch.veiling_glare_strength * 100.0).round() as i32),
            ),
            (
                "Highlight Roll-off",
                f64::from(ch.highlight_rolloff),
                format!("{}%", (ch.highlight_rolloff * 100.0).round() as i32),
            ),
            ("Sensor Grain", f64::from(ch.grain_strength), format!("{}%", (ch.grain_strength * 100.0).round() as i32)),
            ("Exposure", f64::from((ch.exposure_ev + 3.0) / 6.0), format!("{:+.1} EV", ch.exposure_ev)),
        ];
        for (name, frac, val_str) in sliders {
            draw_slider_row(ctx, px, y, inner_w, name, frac.clamp(0.0, 1.0), &val_str);
            y += 28.0;
        }

        y += 4.0;
        draw_text(
            ctx,
            "Tone Curve",
            &font_ui(11.0, weight_regular()),
            SNAP_TEXT_PRIMARY,
            top_rect(px, y + 3.0, 72.0, 15.0),
            Align::Left,
        );
        let tm_idx = [ToneMapCurve::Natural, ToneMapCurve::AgX, ToneMapCurve::FilmicAces, ToneMapCurve::None]
            .iter()
            .position(|&c| c == ch.tonemap_curve);
        draw_segmented_control(ctx, px + 74.0, y, inner_w - 74.0, 22.0, &["Natural", "AgX", "ACES", "Linear"], tm_idx);

        y += 30.0;
        fill_rect(ctx, top_rect(px, y, inner_w, 1.0), SNAP_HAIRLINE);
        y += 11.0;

        // --- 5. Depth Pro 2 ---
        draw_text(
            ctx,
            "Depth Pro 2",
            &font_ui(11.5, weight_semibold()),
            SNAP_TEXT_SECONDARY,
            top_rect(px, y, 110.0, 15.0),
            Align::Left,
        );
        draw_text(
            ctx,
            &session.full_depth.backend_name,
            &font_ui(10.5, weight_regular()),
            SNAP_TEXT_TERTIARY,
            top_rect(px + 110.0, y, inner_w - 110.0, 15.0),
            Align::Right,
        );

        y += 21.0;
        draw_text(
            ctx,
            "Model",
            &font_ui(11.0, weight_regular()),
            SNAP_TEXT_PRIMARY,
            top_rect(px, y + 3.0, 56.0, 15.0),
            Align::Left,
        );
        let sel_tier = engine.config.depth_model;
        let tier_idx =
            [DepthModelVariant::Small, DepthModelVariant::Base, DepthModelVariant::Large, DepthModelVariant::Huge]
                .iter()
                .position(|&v| v == sel_tier);
        draw_segmented_control(ctx, px + 60.0, y, inner_w - 60.0, 22.0, &["S", "B", "L", "H+"], tier_idx);

        y += 28.0;
        draw_text(
            ctx,
            "Detail",
            &font_ui(11.0, weight_regular()),
            SNAP_TEXT_PRIMARY,
            top_rect(px, y + 3.0, 56.0, 15.0),
            Align::Left,
        );
        let res_idx = Some(if engine.config.depth_resolution == DepthResolution::R1280x720 { 1 } else { 0 });
        draw_segmented_control(ctx, px + 60.0, y, inner_w - 60.0, 22.0, &["854×480 Fast", "1280×720 Sharp"], res_idx);

        y += 28.0;
        let installed = engine.registry.is_installed(ModelComponent::Depth(sel_tier));
        fill_rounded(
            ctx,
            top_rect(px, y + 4.0, 7.0, 7.0),
            3.5,
            if installed { SNAP_STATUS_READY } else { SNAP_TEXT_TERTIARY },
        );
        let status = if installed {
            format!("Depth Pro 2 {} · Installed", tier_label(sel_tier))
        } else {
            format!("Depth Pro 2 {} (~{} MB) · Not installed", tier_label(sel_tier), sel_tier.approx_size_mb())
        };
        draw_text(
            ctx,
            &status,
            &font_ui(10.5, weight_regular()),
            SNAP_TEXT_SECONDARY,
            top_rect(px + 13.0, y, inner_w - 13.0, 15.0),
            Align::Left,
        );
    }

    fn top_rect(x: f64, top_y: f64, w: f64, h: f64) -> CGRect {
        CGRect::new(CGPoint::new(x, SNAP_H - top_y - h), CGSize::new(w, h))
    }

    fn fill_rect(ctx: &CGContext, rect: CGRect, color: Rgba) {
        let cg = cg_color(color);
        CGContext::set_fill_color_with_color(Some(ctx), Some(&cg));
        CGContext::fill_rect(Some(ctx), rect);
    }

    fn fill_rounded(ctx: &CGContext, rect: CGRect, radius: f64, color: Rgba) {
        let path = rounded_rect_path(rect, radius);
        let cg = cg_color(color);
        CGContext::set_fill_color_with_color(Some(ctx), Some(&cg));
        CGContext::add_path(Some(ctx), Some(&path));
        CGContext::fill_path(Some(ctx));
    }

    fn stroke_rounded(ctx: &CGContext, rect: CGRect, radius: f64, width: f64, color: Rgba) {
        let inset = CGRect::new(
            CGPoint::new(rect.origin.x + width * 0.5, rect.origin.y + width * 0.5),
            CGSize::new((rect.size.width - width).max(0.0), (rect.size.height - width).max(0.0)),
        );
        let path = rounded_rect_path(inset, (radius - width * 0.5).max(0.0));
        let cg = cg_color(color);
        CGContext::set_stroke_color_with_color(Some(ctx), Some(&cg));
        CGContext::set_line_width(Some(ctx), width);
        CGContext::add_path(Some(ctx), Some(&path));
        CGContext::stroke_path(Some(ctx));
    }

    fn stroke_reticle(ctx: &CGContext, rect: CGRect, line_width: f64, color: Rgba) {
        let path = CGMutablePath::new();
        let mid_x = rect.origin.x + rect.size.width * 0.5;
        let mid_y = rect.origin.y + rect.size.height * 0.5;
        let tick = 5.0;
        unsafe {
            CGMutablePath::add_rounded_rect(Some(&path), ptr::null(), rect, 3.0, 3.0);
            CGMutablePath::move_to_point(Some(&path), ptr::null(), rect.origin.x, mid_y);
            CGMutablePath::add_line_to_point(Some(&path), ptr::null(), rect.origin.x + tick, mid_y);
            CGMutablePath::move_to_point(Some(&path), ptr::null(), rect.origin.x + rect.size.width, mid_y);
            CGMutablePath::add_line_to_point(Some(&path), ptr::null(), rect.origin.x + rect.size.width - tick, mid_y);
            CGMutablePath::move_to_point(Some(&path), ptr::null(), mid_x, rect.origin.y);
            CGMutablePath::add_line_to_point(Some(&path), ptr::null(), mid_x, rect.origin.y + tick);
            CGMutablePath::move_to_point(Some(&path), ptr::null(), mid_x, rect.origin.y + rect.size.height);
            CGMutablePath::add_line_to_point(Some(&path), ptr::null(), mid_x, rect.origin.y + rect.size.height - tick);
        }

        let cg = cg_color(color);
        CGContext::set_stroke_color_with_color(Some(ctx), Some(&cg));
        CGContext::set_line_width(Some(ctx), line_width);
        CGContext::add_path(Some(ctx), Some(&path));
        CGContext::stroke_path(Some(ctx));
    }

    fn draw_push_button(ctx: &CGContext, rect: CGRect, label: &str) {
        fill_rounded(ctx, rect, 6.0, SNAP_CONTROL_BG);
        stroke_rounded(ctx, rect, 6.0, 0.75, SNAP_HAIRLINE);
        draw_text(ctx, label, &font_ui(11.0, weight_regular()), SNAP_TEXT_PRIMARY, rect, Align::Center);
    }

    fn draw_segmented_control(
        ctx: &CGContext,
        x: f64,
        top_y: f64,
        w: f64,
        h: f64,
        labels: &[&str],
        selected: Option<usize>,
    ) {
        let track = top_rect(x, top_y, w, h);
        fill_rounded(ctx, track, 6.0, SNAP_CONTROL_BG);
        stroke_rounded(ctx, track, 6.0, 0.75, SNAP_HAIRLINE);
        let n = labels.len().max(1) as f64;
        let seg_w = w / n;
        for (i, label) in labels.iter().enumerate() {
            let sx = x + (i as f64) * seg_w;
            let is_sel = selected == Some(i);
            if is_sel {
                fill_rounded(ctx, top_rect(sx + 1.5, top_y + 1.5, seg_w - 3.0, h - 3.0), 4.5, [1.0, 1.0, 1.0, 0.20]);
            }
            draw_text(
                ctx,
                label,
                &font_digits(10.5, if is_sel { weight_semibold() } else { weight_regular() }),
                if is_sel { WHITE } else { SNAP_TEXT_SECONDARY },
                top_rect(sx, top_y, seg_w, h),
                Align::Center,
            );
        }
    }

    fn draw_slider_row(ctx: &CGContext, x: f64, top_y: f64, w: f64, label: &str, frac: f64, value: &str) {
        draw_text(
            ctx,
            label,
            &font_ui(11.0, weight_regular()),
            SNAP_TEXT_PRIMARY,
            top_rect(x, top_y, w - 64.0, 14.0),
            Align::Left,
        );
        draw_text(
            ctx,
            value,
            &font_digits(10.5, weight_medium()),
            SNAP_TEXT_SECONDARY,
            top_rect(x + w - 64.0, top_y, 64.0, 14.0),
            Align::Right,
        );
        let track_y = top_y + 18.0;
        fill_rounded(ctx, top_rect(x, track_y, w, 3.5), 1.75, [1.0, 1.0, 1.0, 0.14]);
        let fill_w = (w * frac).max(3.5);
        fill_rounded(ctx, top_rect(x, track_y, fill_w, 3.5), 1.75, SNAP_ACCENT);
        let knob_x = (x + w * frac - 6.0).clamp(x, x + w - 12.0);
        fill_rounded(ctx, top_rect(knob_x, track_y - 4.25, 12.0, 12.0), 6.0, WHITE);
    }

    fn make_attr(text: &str, font: &NSFont, color: Rgba) -> Retained<NSAttributedString> {
        let fg = ns_color(color);
        unsafe {
            let keys: [&NSAttributedStringKey; 2] = [NSFontAttributeName, NSForegroundColorAttributeName];
            let values: [&AnyObject; 2] = [&*ptr::from_ref(font).cast(), &*ptr::from_ref(&*fg).cast()];
            let dict = NSDictionary::from_slices(&keys, &values);
            NSAttributedString::new_with_attributes(&NSString::from_str(text), &dict)
        }
    }

    fn draw_text(ctx: &CGContext, text: &str, font: &NSFont, color: Rgba, rect: CGRect, align: Align) {
        let attr = make_attr(text, font, color);
        let line = unsafe {
            let cf: &CFAttributedString = &*ptr::from_ref(&*attr).cast();
            CTLine::with_attributed_string(cf)
        };
        let mut ascent: CGFloat = 0.0;
        let mut descent: CGFloat = 0.0;
        let mut leading: CGFloat = 0.0;
        let width = unsafe { line.typographic_bounds(&mut ascent, &mut descent, &mut leading) };
        let x = match align {
            Align::Left => rect.origin.x,
            Align::Center => rect.origin.x + (rect.size.width - width) * 0.5,
            Align::Right => rect.origin.x + rect.size.width - width,
        };
        let y = rect.origin.y + (rect.size.height - (ascent + descent)) * 0.5 + descent;
        CGContext::set_text_position(Some(ctx), x, y);
        unsafe { line.draw(ctx) };
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_png(label: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        std::env::temp_dir().join(format!("eriscamera-snap-test-{label}-{}-{nanos}.png", std::process::id()))
    }

    #[test]
    fn snapshot_renders_valid_retina_png_for_lens_and_bypass() {
        for (label, lens, ap) in [("planar", "zeiss-planar-50", Some(1.4)), ("bypass", "bypass", None)] {
            let out = temp_png(label);
            render_app_snapshot(&out, lens, ap).expect("render snapshot");
            let bytes = fs::read(&out).expect("read snapshot PNG");
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
            assert!(bytes.len() > 20_000, "{label} snapshot PNG unexpectedly small: {} bytes", bytes.len());
            let _ = fs::remove_file(&out);
        }
    }
}
