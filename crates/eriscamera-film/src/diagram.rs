//! Pure-Rust dark-instrument sensitometric H&D characteristic curve & emulsion cross-section rasterizer.
//!
//! Zero platform or AppKit dependencies; encodes directly to RGBA8 byte buffers or PNG files.

use crate::catalog::FilmStock;
use crate::chemistry::FilmProcessSettings;
use crate::emulsion::AntiHalationBacking;
use crate::error::FilmError;

/// Default dark matte instrument canvas color matching ErisCamera inspector cards (`#0C0F16`).
const DEFAULT_BG_RGBA: [u8; 4] = [12, 15, 22, 255];

/// Renders a dark-instrument sensitometric H&D characteristic curve & emulsion cross-section card
/// as tightly packed straight RGBA8 bytes (`width * height * 4`).
pub fn render_film_hd_card_rgba(stock: &FilmStock, settings: &FilmProcessSettings, width: u32, height: u32) -> Vec<u8> {
    render_film_hd_card_rgba_with_bg(stock, settings, width, height, DEFAULT_BG_RGBA)
}

/// Renders the sensitometric H&D card onto a custom RGBA8 background color.
pub fn render_film_hd_card_rgba_with_bg(
    stock: &FilmStock,
    settings: &FilmProcessSettings,
    width: u32,
    height: u32,
    bg_rgba: [u8; 4],
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut canvas = Canvas::new(width, height, bg_rgba);
    draw_film_instrument_card(&mut canvas, stock, settings);
    canvas.data
}

/// Renders a publication-grade dark-instrument sensitometric H&D & emulsion cross-section diagram to PNG bytes.
pub fn render_film_diagram_png(
    stock: &FilmStock,
    settings: &FilmProcessSettings,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, FilmError> {
    if width < 64 || height < 64 {
        return Err(FilmError::InvalidConfig(format!("diagram dimensions too small: {width}x{height}")));
    }
    let rgba = render_film_hd_card_rgba(stock, settings, width, height);
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| FilmError::PngEncode(e.to_string()))?;
        writer.write_image_data(&rgba).map_err(|e| FilmError::PngEncode(e.to_string()))?;
    }
    Ok(out)
}

fn draw_film_instrument_card(canvas: &mut Canvas, stock: &FilmStock, settings: &FilmProcessSettings) {
    let w = canvas.width as f32;
    let h = canvas.height as f32;
    let scale = (h / 260.0).clamp(0.75, 2.4);
    let font_scale = if h >= 320.0 { 2 } else { 1 };

    // Subtle outer hairline border.
    canvas.stroke_rect(0, 0, canvas.width, canvas.height, [34, 42, 58, 255]);

    // Header strip (for cards tall enough to show stock telemetry).
    let show_header = h >= 115.0;
    let pad = (10.0 * scale).round();
    let header_h = if show_header { (18.0 * scale).round().max((font_scale * 9 + 6) as f32) } else { 4.0 };
    let footer_h = if h >= 135.0 { (14.0 * scale).round().max((font_scale * 8 + 4) as f32) } else { 6.0 };

    if show_header {
        let mut title = format!("{}  ISO {}  {}", stock.short_name, stock.iso, stock.process.short_label());
        if settings.push_pull_stops.abs() > 0.05 {
            title.push_str(&format!("  {:+.1}EV", settings.push_pull_stops));
        }
        canvas.draw_text(pad as i32, (pad * 0.65) as i32, &title, font_scale, [215, 224, 238, 255]);

        let eff_stack = stock.emulsion.with_strip_remjet(settings.strip_remjet);
        let badge = match eff_stack.anti_halation_backing {
            AntiHalationBacking::StrippedAir => ("TIR HALATION", [249, 115, 22, 255]),
            AntiHalationBacking::Mirror { .. } => ("MIRROR BACK", [56, 189, 248, 255]),
            AntiHalationBacking::Remjet { .. } => ("REMJET", [130, 148, 174, 255]),
            AntiHalationBacking::DyedBase { .. } => ("AHU BASE", [138, 132, 176, 255]),
        };
        let badge_w = text_width(badge.0, font_scale) as f32;
        if w - pad - badge_w > pad + text_width(&title, font_scale) as f32 + 8.0 {
            canvas.draw_text((w - pad - badge_w) as i32, (pad * 0.65) as i32, badge.0, font_scale, badge.1);
        }
    }

    let body_top = pad * 0.6 + header_h;
    let body_bot = (h - footer_h - pad * 0.4).max(body_top + 20.0);
    let body_h = body_bot - body_top;

    // Split horizontal space: ~72% H&D curve plot on left, ~24% emulsion cross-section strip on right.
    let gap = (10.0 * scale).round();
    let plot_left = pad + if h >= 135.0 { (14.0 * scale).round() } else { 2.0 };
    let stack_w = ((w - 2.0 * pad - gap) * 0.24).clamp(38.0, 210.0);
    let stack_left = (w - pad - stack_w).max(plot_left + 40.0);
    let plot_right = (stack_left - gap).max(plot_left + 32.0);
    let plot_w = plot_right - plot_left;

    // ------------------------------------------------------------------------
    // 1. H&D Characteristic Curve Plot (Density vs Log Exposure EV)
    // ------------------------------------------------------------------------
    canvas.fill_rect(plot_left as i32, body_top as i32, plot_w as u32, body_h as u32, [16, 20, 30, 255]);
    canvas.stroke_rect(plot_left as i32, body_top as i32, plot_w as u32, body_h as u32, [38, 47, 66, 255]);

    let ev_min = -5.0_f64;
    let ev_max = 5.0_f64;
    let d_min_axis = 0.0_f64;
    let d_max_axis = 3.3_f64;

    let ev_to_x = |ev: f64| -> f32 { plot_left + ((ev - ev_min) / (ev_max - ev_min)) as f32 * plot_w };
    let d_to_y =
        |d: f64| -> f32 { body_bot - ((d - d_min_axis) / (d_max_axis - d_min_axis)).clamp(0.0, 1.0) as f32 * body_h };

    // Grid lines: every 1 EV vertical, every 0.5 D horizontal.
    for ev_i in -4..=4 {
        let x = ev_to_x(ev_i as f64);
        if ev_i == 0 {
            canvas.draw_dashed_line_aa(x, body_top + 1.0, x, body_bot - 1.0, 1.0, 4.0, 3.0, [94, 112, 140, 190]);
        } else {
            canvas.draw_line_aa(x, body_top + 1.0, x, body_bot - 1.0, 1.0, [28, 35, 50, 200]);
        }
    }
    for step in 1..=6 {
        let d_val = 0.5 * (step as f64);
        if d_val < d_max_axis {
            let y = d_to_y(d_val);
            canvas.draw_line_aa(plot_left + 1.0, y, plot_right - 1.0, y, 1.0, [28, 35, 50, 200]);
        }
    }

    let log10_2 = std::f64::consts::LOG10_2;
    let n_samples = (plot_w as usize).clamp(48, 260);
    let curve_thickness = (1.8 * scale).clamp(1.4, 3.4);

    // Optional dashed un-pushed reference curve when push/pull is active.
    if settings.push_pull_stops.abs() > 0.05 {
        let base_pts: Vec<(f32, f32)> = (0..=n_samples)
            .map(|i| {
                let t = (i as f64) / (n_samples as f64);
                let ev = ev_min + t * (ev_max - ev_min);
                let d = stock.hd_curves[1].evaluate_for_process(ev * log10_2, stock.process);
                (ev_to_x(ev), d_to_y(d))
            })
            .collect();
        for pair in base_pts.windows(2).step_by(2) {
            canvas.draw_line_aa(pair[0].0, pair[0].1, pair[1].0, pair[1].1, 1.1, [120, 134, 156, 130]);
        }
    }

    if stock.process.is_monochrome() {
        let curve = stock.hd_curves[1].with_push_pull(settings.push_pull_stops);
        let pts: Vec<(f32, f32)> = (0..=n_samples)
            .map(|i| {
                let t = (i as f64) / (n_samples as f64);
                let ev = ev_min + t * (ev_max - ev_min);
                let d = curve.evaluate_for_process(ev * log10_2, stock.process);
                (ev_to_x(ev), d_to_y(d))
            })
            .collect();
        canvas.fill_under_curve(&pts, body_bot - 1.0, [185, 198, 218, 28]);
        canvas.draw_polyline_aa(&pts, curve_thickness, [226, 232, 242, 255]);
        let d0 = curve.evaluate_for_process(0.0, stock.process);
        canvas.draw_dot_aa(ev_to_x(0.0), d_to_y(d0), curve_thickness * 1.45, [248, 250, 255, 255]);
    } else {
        let colors = [[239, 83, 80, 240], [82, 201, 123, 240], [75, 158, 255, 240]];
        let fills = [[239, 83, 80, 14], [82, 201, 123, 14], [75, 158, 255, 14]];
        // Draw Blue, Green, Red so Red stays crisp on top where curves converge.
        for ch in [2usize, 1, 0] {
            let curve = stock.hd_curves[ch].with_push_pull(settings.push_pull_stops);
            let pts: Vec<(f32, f32)> = (0..=n_samples)
                .map(|i| {
                    let t = (i as f64) / (n_samples as f64);
                    let ev = ev_min + t * (ev_max - ev_min);
                    let d = curve.evaluate_for_process(ev * log10_2, stock.process);
                    (ev_to_x(ev), d_to_y(d))
                })
                .collect();
            canvas.fill_under_curve(&pts, body_bot - 1.0, fills[ch]);
            canvas.draw_polyline_aa(&pts, curve_thickness, colors[ch]);
            let d0 = curve.evaluate_for_process(0.0, stock.process);
            canvas.draw_dot_aa(ev_to_x(0.0), d_to_y(d0), curve_thickness * 1.25, colors[ch]);
        }
    }

    // Subtle plot annotations & axis ticks.
    if h >= 135.0 {
        let label_col = [126, 142, 168, 225];
        let y_axis_text = (body_bot + 4.0) as i32;
        canvas.draw_text((ev_to_x(-4.0) - 6.0) as i32, y_axis_text, "-4", font_scale, label_col);
        let mid_lbl = "0 EV";
        canvas.draw_text(
            (ev_to_x(0.0) - text_width(mid_lbl, font_scale) as f32 * 0.5) as i32,
            y_axis_text,
            mid_lbl,
            font_scale,
            [176, 192, 214, 245],
        );
        canvas.draw_text((ev_to_x(4.0) - 8.0) as i32, y_axis_text, "+4", font_scale, label_col);

        // Y-axis density ticks (`0`, `1`, `2`, `3`).
        for d_i in 0..=3 {
            let y = d_to_y(d_i as f64) - (3.5 * font_scale as f32);
            let s = format!("{d_i}");
            canvas.draw_text((pad * 0.8) as i32, y as i32, &s, font_scale, label_col);
        }

        // Small corner legend ("H&D").
        canvas.draw_text((plot_left + 5.0) as i32, (body_top + 5.0) as i32, "H&D", font_scale, [120, 136, 164, 210]);
    }

    // ------------------------------------------------------------------------
    // 2. Physical Multi-Layer Emulsion Cross-Section Strip
    // ------------------------------------------------------------------------
    let eff_stack = stock.emulsion.with_strip_remjet(settings.strip_remjet);
    let sx = stack_left as i32;
    let sw = stack_w as u32;
    canvas.fill_rect(sx, body_top as i32, sw, body_h as u32, [15, 19, 28, 255]);

    // Visually legible proportional band fractions summing to 1.0.
    type EmulsionBand = (&'static str, f32, [u8; 4]);
    let (bands, red_band_idx, base_band_idx): (Vec<EmulsionBand>, usize, usize) = if eff_stack.is_panchromatic_bw() {
        (
            vec![
                ("OC", 0.08, [110, 132, 156, 220]),
                ("AGX PAN", 0.42, [168, 178, 192, 235]),
                ("BASE", 0.36, [66, 78, 98, 225]),
                (backing_label(eff_stack.anti_halation_backing), 0.14, backing_color(eff_stack.anti_halation_backing)),
            ],
            1,
            2,
        )
    } else {
        (
            vec![
                ("OC", 0.06, [112, 134, 158, 220]),
                ("BLUE", 0.13, [59, 130, 246, 235]),
                ("Y-FLT", 0.06, [234, 179, 8, 240]),
                ("GREEN", 0.13, [34, 197, 94, 235]),
                ("RED", 0.13, [239, 68, 68, 235]),
                ("BASE", 0.35, [76, 86, 108, 215]),
                (backing_label(eff_stack.anti_halation_backing), 0.14, backing_color(eff_stack.anti_halation_backing)),
            ],
            4,
            5,
        )
    };

    let mut y_cursor = body_top;
    let mut band_rects: Vec<(f32, f32)> = Vec::with_capacity(bands.len());
    for (idx, &(lbl, frac, col)) in bands.iter().enumerate() {
        let y_next = if idx + 1 == bands.len() { body_bot } else { y_cursor + frac * body_h };
        let bh = (y_next - y_cursor).max(1.0);
        canvas.fill_rect(sx + 1, y_cursor as i32, sw.saturating_sub(2), bh.ceil() as u32, col);
        canvas.draw_line_aa(stack_left + 1.0, y_cursor, stack_left + stack_w - 1.0, y_cursor, 1.0, [14, 18, 26, 180]);

        // Layer micro-label if band height and strip width permit.
        let text_h = (7 * font_scale) as f32;
        if bh >= text_h + 3.0 && stack_w >= text_width(lbl, font_scale) as f32 + 6.0 {
            let tx = stack_left + 4.0;
            let ty = y_cursor + 0.5 * (bh - text_h);
            let txt_col = if col[0] as u16 + col[1] as u16 + col[2] as u16 > 420 {
                [14, 18, 26, 235]
            } else {
                [230, 236, 246, 230]
            };
            canvas.draw_text(tx as i32, ty as i32, lbl, font_scale, txt_col);
        }

        band_rects.push((y_cursor, y_next));
        y_cursor = y_next;
    }

    // Draw an incident optical ray entering the emulsion and showing physical TIR halation when StrippedAir!
    let ray_x0 = stack_left + stack_w * 0.68;
    let base_bot_y = band_rects[base_band_idx].1;
    let red_mid_y = 0.5 * (band_rects[red_band_idx].0 + band_rects[red_band_idx].1);
    canvas.draw_line_aa(
        ray_x0,
        body_top + 1.0,
        ray_x0,
        base_bot_y - 1.0,
        (1.3 * scale).clamp(1.0, 2.2),
        [255, 245, 210, 195],
    );

    match eff_stack.anti_halation_backing {
        AntiHalationBacking::StrippedAir => {
            // Dramatic TIR bounce at ~42 deg back up into the Red emulsion layer!
            let rx_left = (stack_left + stack_w * 0.28).max(stack_left + 4.0);
            let rx_right = (stack_left + stack_w * 0.92).min(stack_left + stack_w - 4.0);
            let hal_col = [255, 118, 36, 245];
            let ray_w = (1.5 * scale).clamp(1.2, 2.4);
            canvas.draw_line_aa(ray_x0, base_bot_y - 1.0, rx_left, red_mid_y, ray_w, hal_col);
            canvas.draw_line_aa(ray_x0, base_bot_y - 1.0, rx_right, red_mid_y, ray_w, [255, 92, 36, 210]);
            canvas.draw_dot_aa(rx_left, red_mid_y, ray_w * 1.4, [255, 152, 64, 255]);
            canvas.draw_dot_aa(ray_x0, base_bot_y - 1.0, ray_w * 1.1, [255, 190, 95, 255]);
        }
        AntiHalationBacking::DyedBase { .. } => {
            // Subtle damped AHU bounce.
            let rx_left = (stack_left + stack_w * 0.38).max(stack_left + 4.0);
            canvas.draw_dashed_line_aa(
                ray_x0,
                base_bot_y - 1.0,
                rx_left,
                red_mid_y,
                1.0,
                3.0,
                3.0,
                [245, 130, 75, 120],
            );
        }
        AntiHalationBacking::Remjet { .. } => {
            // Absorbed cleanly inside carbon-black remjet!
            canvas.draw_dot_aa(ray_x0, base_bot_y, (1.6 * scale).clamp(1.2, 2.4), [140, 152, 170, 180]);
        }
        AntiHalationBacking::Mirror { .. } => {
            // Full specular silver-mirror reflection right back up through the entire emulsion stack!
            let rx_left = (stack_left + stack_w * 0.24).max(stack_left + 4.0);
            let rx_mid = (stack_left + stack_w * 0.50).max(stack_left + 4.0);
            let rx_right = (stack_left + stack_w * 0.92).min(stack_left + stack_w - 4.0);
            let ray_w = (1.6 * scale).clamp(1.2, 2.5);
            canvas.draw_line_aa(ray_x0, base_bot_y - 1.0, rx_left, red_mid_y, ray_w, [56, 189, 248, 245]);
            canvas.draw_line_aa(ray_x0, base_bot_y - 1.0, rx_mid, body_top + 6.0, ray_w * 0.9, [255, 168, 72, 230]);
            canvas.draw_line_aa(ray_x0, base_bot_y - 1.0, rx_right, red_mid_y, ray_w, [56, 189, 248, 225]);
            canvas.draw_dot_aa(ray_x0, base_bot_y - 1.0, ray_w * 1.4, [235, 248, 255, 255]);
        }
    }

    canvas.stroke_rect(sx, body_top as i32, sw, body_h as u32, [44, 54, 74, 255]);

    if h >= 135.0 {
        let base_lbl = format!("{}UM", eff_stack.base_thickness_um.round() as u32);
        let tw = text_width(&base_lbl, font_scale) as f32;
        canvas.draw_text(
            (stack_left + (stack_w - tw) * 0.5) as i32,
            (body_bot + 4.0) as i32,
            &base_lbl,
            font_scale,
            [126, 142, 168, 225],
        );
    }
}

fn backing_label(backing: AntiHalationBacking) -> &'static str {
    match backing {
        AntiHalationBacking::Remjet { .. } => "REMJET",
        AntiHalationBacking::DyedBase { .. } => "AHU",
        AntiHalationBacking::StrippedAir => "AIR",
        AntiHalationBacking::Mirror { .. } => "MIRROR",
    }
}

fn backing_color(backing: AntiHalationBacking) -> [u8; 4] {
    match backing {
        AntiHalationBacking::Remjet { .. } => [10, 12, 16, 255],
        AntiHalationBacking::DyedBase { .. } => [58, 48, 86, 240],
        AntiHalationBacking::StrippedAir => [76, 30, 18, 235],
        AntiHalationBacking::Mirror { .. } => [165, 198, 222, 245],
    }
}

// ============================================================================
// Pure-Rust Anti-Aliased Software Rasterizer & 5×7 Instrument Bitmap Font
// ============================================================================

struct Canvas {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl Canvas {
    fn new(width: u32, height: u32, bg: [u8; 4]) -> Self {
        let count = (width as usize) * (height as usize);
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&bg);
        }
        Self { width, height, data }
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, color: [u8; 4], coverage: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = ((color[3] as f32) / 255.0) * coverage.clamp(0.0, 1.0);
        if a <= 0.001 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let inv = 1.0 - a;
        self.data[idx] = (color[0] as f32 * a + self.data[idx] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        self.data[idx + 1] = (color[1] as f32 * a + self.data[idx + 1] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        self.data[idx + 2] = (color[2] as f32 * a + self.data[idx + 2] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        self.data[idx + 3] = 255;
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: u32, h: u32, color: [u8; 4]) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w as i32).min(self.width as i32);
        let y1 = (y + h as i32).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_px(px, py, color, 1.0);
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: u32, h: u32, color: [u8; 4]) {
        if w == 0 || h == 0 {
            return;
        }
        let x1 = x + w as i32 - 1;
        let y1 = y + h as i32 - 1;
        for px in x..=x1 {
            self.blend_px(px, y, color, 1.0);
            self.blend_px(px, y1, color, 1.0);
        }
        for py in (y + 1)..y1 {
            self.blend_px(x, py, color, 1.0);
            self.blend_px(x1, py, color, 1.0);
        }
    }

    fn draw_line_aa(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, color: [u8; 4]) {
        let half_w = (thickness * 0.5).max(0.45);
        let pad = half_w + 1.2;
        let min_x = (x0.min(x1) - pad).floor() as i32;
        let max_x = (x0.max(x1) + pad).ceil() as i32;
        let min_y = (y0.min(y1) - pad).floor() as i32;
        let max_y = (y0.max(y1) + pad).ceil() as i32;

        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;

        for py in min_y.max(0)..=max_y.min(self.height as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(self.width as i32 - 1) {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let t = if len_sq > 1e-6 { (((fx - x0) * dx + (fy - y0) * dy) / len_sq).clamp(0.0, 1.0) } else { 0.0 };
                let dist = ((fx - (x0 + t * dx)).hypot(fy - (y0 + t * dy))).max(0.0);
                let cov = (half_w + 0.65 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_px(px, py, color, cov);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_dashed_line_aa(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        thickness: f32,
        dash: f32,
        gap: f32,
        color: [u8; 4],
    ) {
        let total = (x1 - x0).hypot(y1 - y0);
        if total < 1e-3 {
            return;
        }
        let ux = (x1 - x0) / total;
        let uy = (y1 - y0) / total;
        let mut s = 0.0_f32;
        let stride = (dash + gap).max(1.0);
        while s < total {
            let s_end = (s + dash).min(total);
            self.draw_line_aa(x0 + ux * s, y0 + uy * s, x0 + ux * s_end, y0 + uy * s_end, thickness, color);
            s += stride;
        }
    }

    fn draw_polyline_aa(&mut self, pts: &[(f32, f32)], thickness: f32, color: [u8; 4]) {
        for seg in pts.windows(2) {
            self.draw_line_aa(seg[0].0, seg[0].1, seg[1].0, seg[1].1, thickness, color);
        }
    }

    fn fill_under_curve(&mut self, pts: &[(f32, f32)], baseline_y: f32, color: [u8; 4]) {
        if pts.len() < 2 {
            return;
        }
        let y_bot = baseline_y.round() as i32;
        for seg in pts.windows(2) {
            let x0 = seg[0].0.floor() as i32;
            let x1 = seg[1].0.ceil() as i32;
            let dx = (seg[1].0 - seg[0].0).max(1e-4);
            for px in x0.max(0)..x1.min(self.width as i32) {
                let t = ((px as f32 + 0.5 - seg[0].0) / dx).clamp(0.0, 1.0);
                let y_top = (seg[0].1 + t * (seg[1].1 - seg[0].1)).ceil() as i32;
                for py in y_top.max(0)..=y_bot.min(self.height as i32 - 1) {
                    self.blend_px(px, py, color, 1.0);
                }
            }
        }
    }

    fn draw_dot_aa(&mut self, cx: f32, cy: f32, radius: f32, color: [u8; 4]) {
        let min_x = (cx - radius - 1.2).floor() as i32;
        let max_x = (cx + radius + 1.2).ceil() as i32;
        let min_y = (cy - radius - 1.2).floor() as i32;
        let max_y = (cy + radius + 1.2).ceil() as i32;
        for py in min_y.max(0)..=max_y.min(self.height as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(self.width as i32 - 1) {
                let dist = (px as f32 + 0.5 - cx).hypot(py as f32 + 0.5 - cy);
                let cov = (radius + 0.65 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_px(px, py, color, cov);
                }
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: usize, color: [u8; 4]) {
        let s = scale.max(1) as i32;
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits & (1 << (4 - col))) != 0 {
                        for dy in 0..s {
                            for dx in 0..s {
                                self.blend_px(cursor_x + col * s + dx, y + (row as i32) * s + dy, color, 1.0);
                            }
                        }
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }
}

fn text_width(text: &str, scale: usize) -> usize {
    let n = text.chars().count();
    if n == 0 { 0 } else { (n * 6 - 1) * scale.max(1) }
}

/// Compact 5×7 bitmap micro-font (5-bit rows, MSB on left) for instrument diagram labels.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        _ => [0; 7],
    }
}
