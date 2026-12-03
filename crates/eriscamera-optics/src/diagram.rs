//! Optical cross-section ray diagrams, compact inspector cards, and polychromatic PSF contact sheets.

use rayon::prelude::*;
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, StrokeDash, Transform};

use crate::error::OpticsError;
use crate::field::{FieldKind, OpticalField};
use crate::glass::LAMBDA_D_NM;
use crate::prescription::LensPrescription;
use crate::psf::{PsfSlice, recommended_max_defocus_diopters, trace_single_psf_diopters};
use crate::spectral::SpectralTarget;
use crate::surface::SurfaceKind;
use crate::trace::{PreparedLens, Ray3, find_chief_ray_ep_y, trace_ray};

/// Encodes a `tiny_skia::Pixmap` (premultiplied RGBA8) as standard un-premultiplied RGBA8 PNG bytes.
fn encode_pixmap_png(pixmap: &Pixmap) -> Result<Vec<u8>, OpticsError> {
    let rgba = premul_to_straight_rgba(pixmap.data());
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, pixmap.width(), pixmap.height());
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| OpticsError::PngEncode(e.to_string()))?;
        writer.write_image_data(&rgba).map_err(|e| OpticsError::PngEncode(e.to_string()))?;
    }
    Ok(out)
}

/// Converts premultiplied RGBA8 buffer from `tiny_skia` into straight RGBA8 bytes.
fn premul_to_straight_rgba(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    let (src_chunks, _) = data.as_chunks::<4>();
    let (dst_chunks, _) = out.as_chunks_mut::<4>();
    for (src, dst) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let a = src[3];
        if a == 255 {
            *dst = *src;
        } else if a == 0 {
            *dst = [0, 0, 0, 0];
        } else {
            let af = a as f32 / 255.0;
            dst[0] = ((src[0] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            dst[1] = ((src[1] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            dst[2] = ((src[2] as f32 / af).round().clamp(0.0, 255.0)) as u8;
            dst[3] = a;
        }
    }
    out
}

/// Renders a publication-grade dark-themed optical cross-section ray diagram to PNG bytes.
pub fn render_ray_diagram_png(
    lens: &LensPrescription,
    f_stop: f64,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, OpticsError> {
    if width < 64 || height < 64 {
        return Err(OpticsError::InvalidConfig(format!("diagram dimensions too small: {width}x{height}")));
    }
    let mut pixmap = Pixmap::new(width, height)
        .ok_or_else(|| OpticsError::Render(format!("failed to allocate {width}x{height}")))?;

    draw_optical_cross_section(&mut pixmap, lens, f_stop, true, [10, 15, 26, 255]);
    encode_pixmap_png(&pixmap)
}

/// Renders a compact dark optical cross-section diagram as tightly packed straight RGBA8 bytes
/// (`width * height * 4`), suitable for embedding in a sidebar inspector card.
pub fn render_mini_optics_card_rgba(lens: &LensPrescription, f_stop: f64, width: u32, height: u32) -> Vec<u8> {
    render_mini_optics_card_rgba_with_bg(lens, f_stop, width, height, [14, 18, 28, 255])
}

/// Renders a compact optical cross-section diagram onto a custom RGBA8 background (e.g. seamless
/// `[8, 9, 12, 255]` matte black for the top photo lens banner).
pub fn render_mini_optics_card_rgba_with_bg(
    lens: &LensPrescription,
    f_stop: f64,
    width: u32,
    height: u32,
    bg_rgba: [u8; 4],
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let Some(mut pixmap) = Pixmap::new(width, height) else {
        return vec![0u8; (width as usize) * (height as usize) * 4];
    };
    draw_optical_cross_section(&mut pixmap, lens, f_stop, false, bg_rgba);
    premul_to_straight_rgba(pixmap.data())
}

fn draw_optical_cross_section(
    pixmap: &mut Pixmap,
    lens: &LensPrescription,
    f_stop: f64,
    detailed: bool,
    bg_rgba: [u8; 4],
) {
    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;

    pixmap.fill(Color::from_rgba8(bg_rgba[0], bg_rgba[1], bg_rgba[2], bg_rgba[3]));

    let paraxial = lens.analyze_paraxial();
    let ap = lens.aperture_trace_params(&paraxial, f_stop);
    let clamped_f = ap.eff_f;
    let stop_radius = ap.stop_radius;
    let open_fraction = ap.open_fraction;
    let sensor_z = lens.sensor_z_mm_at_fstop(f64::INFINITY, clamped_f);
    let z_positions = lens.surface_z_positions();

    let max_semi = lens
        .surfaces
        .iter()
        .map(|s| s.semi_diameter_mm.abs())
        .fold(lens.sensor_half_diag_mm.max(5.0), f64::max)
        .max(5.0);

    let last_z = lens.last_surface_z_mm();
    let front_min_z =
        lens.surfaces.first().map_or(0.0, |s| s.kind.sag(s.semi_diameter_mm.abs()).unwrap_or(0.0).min(0.0));
    let z_hi_ref = sensor_z.max(paraxial.total_track_mm).max(last_z + 10.0);
    let z_span_nom = z_hi_ref.abs().max(20.0);
    let z_min = (-0.18 * z_span_nom).min(front_min_z - 6.0).min(-5.0);
    let z_max = (z_hi_ref + 0.08 * z_span_nom).max(z_min + 20.0);

    // Extend y_max modestly (up to max_semi * 2.2) when off-axis gravitational wells flank the optical beam.
    let max_bh_y = lens
        .surfaces
        .iter()
        .filter_map(|s| match s.kind {
            SurfaceKind::Field(f) if f.kind.is_black_hole() => Some(f.offset_y_mm.abs()),
            _ => None,
        })
        .fold(0.0_f64, f64::max);
    let base_y_max = max_semi * if detailed { 1.32 } else { 1.22 };
    let y_max = if max_bh_y > max_semi { (max_bh_y * 1.15).min(max_semi * 2.2).max(base_y_max) } else { base_y_max };

    let pad_top = if detailed { 46.0 } else { 8.0 };
    let pad_bottom = if detailed { 38.0 } else { 8.0 };
    let pad_x = if detailed { 28.0 } else { 10.0 };

    let avail_w = (w - 2.0 * pad_x).max(16.0) as f64;
    let avail_h = (h - pad_top - pad_bottom).max(16.0) as f64;

    // Isotropic mm -> px scale so spherical radii render accurately without squashing.
    let scale = (avail_w / (z_max - z_min)).min(avail_h / (2.0 * y_max));
    let used_w = (z_max - z_min) * scale;
    let x_origin = pad_x as f64 + 0.5 * (avail_w - used_w) - z_min * scale;
    let y_origin = pad_top as f64 + 0.5 * avail_h;

    let to_px =
        |z_mm: f64, y_mm: f64| -> (f32, f32) { ((x_origin + z_mm * scale) as f32, (y_origin - y_mm * scale) as f32) };

    // 1. Technical grid & optical axis.
    if detailed {
        let mut grid_paint = Paint::default();
        grid_paint.set_color_rgba8(22, 32, 51, 255);
        grid_paint.anti_alias = true;
        let grid_stroke = Stroke { width: 1.0, ..Stroke::default() };

        let step_mm = if z_span_nom > 120.0 { 20.0 } else { 10.0 };
        let z_start_tick = (z_min / step_mm).ceil() as i32;
        let z_end_tick = (z_max / step_mm).floor() as i32;
        for iz in z_start_tick..=z_end_tick {
            let zm = iz as f64 * step_mm;
            let (gx, _) = to_px(zm, 0.0);
            let mut pb = PathBuilder::new();
            pb.move_to(gx, pad_top);
            pb.line_to(gx, h - pad_bottom);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &grid_paint, &grid_stroke, Transform::identity(), None);
            }
            let label = format!("{zm:.0}");
            let lw = text_width(&label, 1) as f32;
            draw_text(pixmap, (gx - lw * 0.5) as i32, (h - pad_bottom + 7.0) as i32, &label, 1, [110, 132, 165, 255]);
        }

        let y_end_tick = (y_max / step_mm).floor() as i32;
        for iy in -y_end_tick..=y_end_tick {
            if iy == 0 {
                continue;
            }
            let ym = iy as f64 * step_mm;
            let (_, gy) = to_px(0.0, ym);
            let mut pb = PathBuilder::new();
            pb.move_to(pad_x, gy);
            pb.line_to(w - pad_x, gy);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &grid_paint, &grid_stroke, Transform::identity(), None);
            }
        }
    }

    // Optical axis line.
    {
        let mut axis_paint = Paint::default();
        axis_paint.set_color_rgba8(54, 74, 108, 255);
        axis_paint.anti_alias = true;
        let (x0, y0) = to_px(z_min, 0.0);
        let (x1, y1) = to_px(z_max, 0.0);
        let mut pb = PathBuilder::new();
        pb.move_to(x0, y0);
        pb.line_to(x1, y1);
        if let Some(path) = pb.finish() {
            pixmap.stroke_path(
                &path,
                &axis_paint,
                &Stroke { width: 1.0, ..Stroke::default() },
                Transform::identity(),
                None,
            );
        }
    }

    // 2. Ray fans traced behind glass outlines (drawn before outlines so edges stay crisp,
    // or drawn over translucent glass fills). We draw glass fills first, then rays, then glass strokes!
    let mut glass_elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..lens.surfaces.len().saturating_sub(1) {
        if !lens.surfaces[i].glass.is_air() {
            glass_elements.push((i, i + 1));
        }
    }

    // Draw translucent glass fills.
    for &(i0, i1) in &glass_elements {
        let s0 = &lens.surfaces[i0];
        let s1 = &lens.surfaces[i1];
        let z0 = z_positions[i0];
        let z1 = z_positions[i1];
        if let Some(path) =
            build_glass_polygon(s0.kind, z0, s0.semi_diameter_mm, s1.kind, z1, s1.semi_diameter_mm, to_px)
        {
            let mut fill_paint = Paint::default();
            let g = &s0.glass;
            if g.n_d < 0.0 {
                // Negative-index Veselago metamaterial: vibrant magenta-violet tint.
                fill_paint.set_color_rgba8(216, 86, 232, 84);
            } else if g.is_thoriated() {
                // Radioactive thoriated optical glass (ThO₂): luminous uranium-amber gold.
                fill_paint.set_color_rgba8(242, 206, 52, 92);
            } else if g.is_fluorite_ed() {
                // Crystalline fluorite / ED crown (CaF₂, N-FK51A): crisp emerald-mint crystal.
                fill_paint.set_color_rgba8(96, 236, 194, 72);
            } else if g.name == "Liquid Cheddar" {
                // Rich warm cheddar-amber emulsion tint.
                fill_paint.set_color_rgba8(248, 174, 48, 92);
            } else if g.name == "Melted Mozzarella" {
                // Creamy ivory-gold mozzarella emulsion tint.
                fill_paint.set_color_rgba8(246, 232, 184, 84);
            } else if g.n_d > 2.2 {
                // Ultra-high-index exotic glass: warm gold tint.
                fill_paint.set_color_rgba8(244, 194, 78, 82);
            } else if g.n_d > 1.0 && g.n_d <= 1.42 {
                // Low-index aquatic media (e.g. pure liquid water): translucent crystal-aqua tint.
                fill_paint.set_color_rgba8(56, 206, 235, 64);
            } else if g.v_d < 40.0 {
                // High-dispersion flint: indigo-violet tint.
                fill_paint.set_color_rgba8(148, 122, 245, 76);
            } else if g.n_d >= 1.72 {
                // High-index lanthanum glass: cyan-teal tint.
                fill_paint.set_color_rgba8(74, 202, 224, 68);
            } else {
                // Optical crown: cool ice-blue tint.
                fill_paint.set_color_rgba8(96, 174, 248, 56);
            }
            fill_paint.anti_alias = true;
            pixmap.fill_path(&path, &fill_paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    // 2b. Open-air optical force-field slabs drawn behind rays so curved ray trajectories read cleanly.
    // Co-located field groups (consecutive zero-thickness fields followed by a thick field) share one
    // slab backdrop and center every member's marker inside the group's axial span `[z0, z1]`.
    let mut field_groups_2d: Vec<(f64, f64, f64, Vec<OpticalField>)> = Vec::new();
    let mut fi_idx = 0usize;
    while fi_idx < lens.surfaces.len() {
        if let SurfaceKind::Field(_) = lens.surfaces[fi_idx].kind {
            let mut j = fi_idx;
            while lens.surfaces[j].thickness_mm <= 1e-6
                && j + 1 < lens.surfaces.len()
                && matches!(lens.surfaces[j + 1].kind, SurfaceKind::Field(_))
            {
                j += 1;
            }
            let z0 = z_positions[fi_idx];
            let z1 = z_positions[j] + lens.surfaces[j].thickness_mm.max(0.0);
            let group_semi =
                lens.surfaces[fi_idx..=j].iter().map(|s| s.semi_diameter_mm.abs()).fold(0.0_f64, f64::max).max(1.0);
            let group_fields: Vec<OpticalField> = lens.surfaces[fi_idx..=j]
                .iter()
                .filter_map(|s| match s.kind {
                    SurfaceKind::Field(f) => Some(f),
                    _ => None,
                })
                .collect();
            field_groups_2d.push((z0, z1, group_semi, group_fields));
            fi_idx = j + 1;
        } else {
            fi_idx += 1;
        }
    }

    let bh_layout = compute_bh_layout_2d(&field_groups_2d);
    for (z0, z1, group_semi, group_fields) in &field_groups_2d {
        draw_optical_field_slab_group(
            pixmap,
            group_fields,
            *z0,
            *z1,
            *group_semi,
            y_max,
            detailed,
            bh_layout,
            &to_px,
            scale,
        );
    }

    // 3. Real collimated 3-field ray fans at Fraunhofer d-line.
    let prep_d = PreparedLens::new(lens, &[LAMBDA_D_NM]);
    let r_ep = ap.trace_r_ep;
    let field_specs: [(f64, [u8; 4]); 3] = [
        (0.0, [82, 182, 255, if detailed { 210 } else { 195 }]), // 0% on-axis blue
        (0.6, [76, 226, 148, if detailed { 195 } else { 180 }]), // 60% mid-field green
        (1.0, [255, 166, 68, if detailed { 205 } else { 190 }]), // 100% corner orange
    ];
    let rays_per_fan = if detailed { 9usize } else { 5usize };
    let ray_stroke = Stroke {
        width: if detailed { 1.35 } else { 1.0 },
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };

    for &(field_h, rgba) in &field_specs {
        let field_tan = (field_h * lens.sensor_half_diag_mm) / paraxial.efl_mm;
        let y_aim = find_chief_ray_ep_y(&prep_d, &paraxial, f64::INFINITY, field_tan, 0);
        let mut paint = Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = true;

        // Sample across a slightly wider fan so off-axis cat's-eye clipping is authentically visible.
        for k in 0..rays_per_fan {
            let t = if rays_per_fan == 1 { 0.0 } else { -1.0 + 2.0 * (k as f64 / (rays_per_fan - 1) as f64) };
            let py_ep = y_aim + t * r_ep * 0.96;
            let z_start = z_min;
            let y_start = py_ep + field_tan * (z_start - paraxial.entrance_pupil_z_mm);
            let ray = Ray3::new([0.0, y_start, z_start], [0.0, field_tan, 1.0]);

            if let Some(hit) = trace_ray(lens, ray, LAMBDA_D_NM, stop_radius, open_fraction, sensor_z)
                && hit.path.len() >= 2
            {
                let mut pb = PathBuilder::new();
                let (x0, y0) = to_px(hit.path[0][2], hit.path[0][1]);
                pb.move_to(x0, y0);
                for pt in &hit.path[1..] {
                    let (px, py) = to_px(pt[2], pt[1]);
                    pb.line_to(px, py);
                }
                if let Some(path) = pb.finish() {
                    pixmap.stroke_path(&path, &paint, &ray_stroke, Transform::identity(), None);
                }
            }
        }
    }

    // 4. Crisp glass outlines and asphere accents.
    let outline_stroke = Stroke {
        width: if detailed { 1.65 } else { 1.15 },
        line_join: LineJoin::Round,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let mut outline_paint = Paint::default();
    outline_paint.set_color_rgba8(130, 204, 255, 235);
    outline_paint.anti_alias = true;

    let mut meta_outline_paint = Paint::default();
    meta_outline_paint.set_color_rgba8(236, 128, 255, 240);
    meta_outline_paint.anti_alias = true;

    let mut exotic_outline_paint = Paint::default();
    exotic_outline_paint.set_color_rgba8(255, 214, 110, 240);
    exotic_outline_paint.anti_alias = true;

    let mut water_outline_paint = Paint::default();
    water_outline_paint.set_color_rgba8(110, 232, 255, 240);
    water_outline_paint.anti_alias = true;

    let mut cheddar_outline_paint = Paint::default();
    cheddar_outline_paint.set_color_rgba8(255, 198, 76, 240);
    cheddar_outline_paint.anti_alias = true;

    let mut mozzarella_outline_paint = Paint::default();
    mozzarella_outline_paint.set_color_rgba8(255, 244, 206, 235);
    mozzarella_outline_paint.anti_alias = true;

    let mut thorium_outline_paint = Paint::default();
    thorium_outline_paint.set_color_rgba8(255, 230, 88, 250);
    thorium_outline_paint.anti_alias = true;

    let mut fluorite_outline_paint = Paint::default();
    fluorite_outline_paint.set_color_rgba8(130, 255, 218, 240);
    fluorite_outline_paint.anti_alias = true;

    let mut asph_paint = Paint::default();
    asph_paint.set_color_rgba8(96, 255, 226, 255);
    asph_paint.anti_alias = true;
    let asph_stroke = Stroke { width: if detailed { 2.3 } else { 1.5 }, line_cap: LineCap::Round, ..Stroke::default() };

    for &(i0, i1) in &glass_elements {
        let s0 = &lens.surfaces[i0];
        let s1 = &lens.surfaces[i1];
        let z0 = z_positions[i0];
        let z1 = z_positions[i1];
        if let Some(path) =
            build_glass_polygon(s0.kind, z0, s0.semi_diameter_mm, s1.kind, z1, s1.semi_diameter_mm, to_px)
        {
            let stroke_paint = if s0.glass.n_d < 0.0 {
                &meta_outline_paint
            } else if s0.glass.is_thoriated() {
                &thorium_outline_paint
            } else if s0.glass.is_fluorite_ed() {
                &fluorite_outline_paint
            } else if s0.glass.name == "Liquid Cheddar" {
                &cheddar_outline_paint
            } else if s0.glass.name == "Melted Mozzarella" {
                &mozzarella_outline_paint
            } else if s0.glass.n_d > 2.2 {
                &exotic_outline_paint
            } else if s0.glass.n_d > 1.0 && s0.glass.n_d <= 1.42 {
                &water_outline_paint
            } else {
                &outline_paint
            };
            pixmap.stroke_path(&path, stroke_paint, &outline_stroke, Transform::identity(), None);
        }
        // Highlight aspheric surfaces specifically.
        for (surf, zv) in [(s0, z0), (s1, z1)] {
            if matches!(surf.kind, SurfaceKind::Refract { asphere: Some(a), .. } if !a.is_spherical())
                && let Some(curve) = build_surface_arc(surf.kind, zv, surf.semi_diameter_mm, to_px)
            {
                pixmap.stroke_path(&curve, &asph_paint, &asph_stroke, Transform::identity(), None);
            }
        }
    }

    // 5. Red aperture stop blades.
    if let Some(stop_idx) = lens.stop_index() {
        let z_stop = z_positions[stop_idx];
        let outer_y = (max_semi * 1.06).max(stop_radius + 3.0);
        let mut stop_paint = Paint::default();
        stop_paint.set_color_rgba8(242, 76, 98, 255);
        stop_paint.anti_alias = true;
        let stop_stroke =
            Stroke { width: if detailed { 3.0 } else { 2.0 }, line_cap: LineCap::Butt, ..Stroke::default() };

        for sign in [-1.0_f64, 1.0_f64] {
            let (x0, y0) = to_px(z_stop, sign * stop_radius);
            let (x1, y1) = to_px(z_stop, sign * outer_y);
            let mut pb = PathBuilder::new();
            pb.move_to(x0, y0);
            pb.line_to(x1, y1);
            // Small horizontal blade tip cap.
            let cap = if detailed { 4.5 } else { 2.5 };
            pb.move_to(x0 - cap, y0);
            pb.line_to(x0 + cap, y0);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &stop_paint, &stop_stroke, Transform::identity(), None);
            }
        }
    }

    // 6. Gold Full-Frame sensor plane line.
    {
        let mut sensor_paint = Paint::default();
        sensor_paint.set_color_rgba8(245, 198, 82, 255);
        sensor_paint.anti_alias = true;
        let sensor_stroke =
            Stroke { width: if detailed { 2.6 } else { 1.8 }, line_cap: LineCap::Round, ..Stroke::default() };
        let (sx0, sy0) = to_px(sensor_z, -lens.sensor_half_diag_mm);
        let (sx1, sy1) = to_px(sensor_z, lens.sensor_half_diag_mm);
        let mut pb = PathBuilder::new();
        pb.move_to(sx0, sy0);
        pb.line_to(sx1, sy1);
        if let Some(path) = pb.finish() {
            pixmap.stroke_path(&path, &sensor_paint, &sensor_stroke, Transform::identity(), None);
        }
        if detailed {
            let lbl = format!("FF {:.1}mm", lens.sensor_half_diag_mm);
            let lw = text_width(&lbl, 1) as f32;
            draw_text(
                pixmap,
                (sx0 - lw * 0.5).min(w - lw - 6.0) as i32,
                (sy1 - 14.0).max(pad_top) as i32,
                &lbl,
                1,
                [245, 198, 82, 255],
            );
        }
    }

    // 7. Header title & compact legend (detailed diagram only).
    if detailed {
        let title = format!(
            "{}  (f/{:.2}, EFL={:.2}mm, BFL={:.2}mm)",
            lens.full_name, clamped_f, paraxial.efl_mm, paraxial.bfl_mm
        );
        let title_scale = if width_fits(&title, 2, pixmap.width() - 28) { 2 } else { 1 };
        draw_text(pixmap, 16, 12, &title, title_scale, [232, 240, 255, 255]);

        let sub = format!("{}E/{}G · {} · {}", lens.elements, lens.groups, lens.subtitle, lens.formula_note);
        draw_text(pixmap, 16, if title_scale == 2 { 30 } else { 24 }, &sub, 1, [142, 166, 204, 255]);

        // Bottom-right legend.
        let items: [(&str, [u8; 4]); 5] = [
            ("0% AXIS", [82, 182, 255, 255]),
            ("60% FIELD", [76, 226, 148, 255]),
            ("100% CORNER", [255, 166, 68, 255]),
            ("STOP", [242, 76, 98, 255]),
            ("SENSOR", [245, 198, 82, 255]),
        ];
        let mut lx = pixmap.width() as i32 - 14;
        let ly = pixmap.height() as i32 - 14;
        for (label, col) in items.iter().rev() {
            let tw = text_width(label, 1) as i32;
            lx -= tw;
            draw_text(pixmap, lx, ly, label, 1, *col);
            lx -= 12;
            fill_rect_rgba(pixmap, lx + 2, ly + 2, 6, 4, *col);
            lx -= 10;
        }
    }
}

#[derive(Clone, Copy)]
struct BhLayout2d {
    total_bh_count: usize,
    min_group_dz_mm: f64,
    max_bh_strength: f64,
}

fn compute_bh_layout_2d(groups: &[(f64, f64, f64, Vec<OpticalField>)]) -> BhLayout2d {
    let mut total_bh_count = 0usize;
    let mut max_bh_strength = 0.0_f64;
    let mut bh_group_zs: Vec<f64> = Vec::new();

    for (z0, z1, _, fields) in groups {
        let mut group_has_bh = false;
        for f in fields {
            if f.kind.is_black_hole() {
                total_bh_count += 1;
                max_bh_strength = max_bh_strength.max(f.strength.abs());
                group_has_bh = true;
            }
        }
        if group_has_bh {
            bh_group_zs.push(0.5 * (z0 + z1));
        }
    }

    let mut min_group_dz_mm = f64::INFINITY;
    for i in 0..bh_group_zs.len() {
        for j in (i + 1)..bh_group_zs.len() {
            let dz = (bh_group_zs[i] - bh_group_zs[j]).abs();
            if dz > 1e-3 {
                min_group_dz_mm = min_group_dz_mm.min(dz);
            }
        }
    }

    BhLayout2d { total_bh_count, min_group_dz_mm, max_bh_strength }
}

/// Exact Reissner-Nordström critical shadow radius ratio `b_RN(q) / b_Schw` in `[0.72, 1.0]`.
#[inline]
fn rn_shadow_scale(q: f64) -> f64 {
    let q_clamped = q.abs().clamp(0.0, 1.0);
    let q2 = q_clamped * q_clamped;
    let x_ph = 0.5 * (3.0 + (9.0 - 8.0 * q2).max(0.0).sqrt());
    let denom = (x_ph * x_ph - 2.0 * x_ph + q2).max(1e-9).sqrt();
    let b_rn = (x_ph * x_ph) / denom;
    let b_schw = 3.0 * 3.0_f64.sqrt();
    (b_rn / b_schw).clamp(0.72, 1.0)
}

fn build_rotated_ellipse_path(
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    eq_v: (f32, f32),
    ax_v: (f32, f32),
    segs: usize,
) -> Option<tiny_skia::Path> {
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.25 || ry <= 0.25 {
        return None;
    }
    let steps = segs.max(12);
    let mut pb = PathBuilder::new();
    for k in 0..=steps {
        let a = std::f32::consts::TAU * (k as f32 / steps as f32);
        let (sa, ca) = a.sin_cos();
        let px = cx + rx * ca * eq_v.0 + ry * sa * ax_v.0;
        let py = cy + rx * ca * eq_v.1 + ry * sa * ax_v.1;
        if k == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    pb.close();
    pb.finish()
}

#[allow(clippy::too_many_arguments)]
fn build_rotated_arc_path(
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    eq_v: (f32, f32),
    ax_v: (f32, f32),
    a0: f32,
    a1: f32,
    segs: usize,
) -> Option<tiny_skia::Path> {
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.25 || ry <= 0.25 {
        return None;
    }
    let steps = segs.max(6);
    let mut pb = PathBuilder::new();
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let a = a0 + (a1 - a0) * t;
        let (sa, ca) = a.sin_cos();
        let px = cx + rx * ca * eq_v.0 + ry * sa * ax_v.0;
        let py = cy + rx * ca * eq_v.1 + ry * sa * ax_v.1;
        if k == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    pb.finish()
}

#[allow(clippy::too_many_arguments)]
fn draw_spin_axis_arrow_2d(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r_hor: f32,
    ax_v: (f32, f32),
    eq_v: (f32, f32),
    spin_mag: f32,
    detailed: bool,
    rgba: [u8; 4],
) {
    let tail_len = r_hor * (1.42 + 0.35 * spin_mag);
    let tip_len = r_hor * (2.28 + 0.62 * spin_mag);
    let pole_gap = r_hor * 1.02;
    let head_len = (r_hor * 0.62).clamp(if detailed { 3.6 } else { 2.2 }, 8.0);
    let head_half_w = head_len * 0.56;

    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    paint.anti_alias = true;

    let shaft_stroke =
        Stroke { width: if detailed { 1.65 } else { 1.1 }, line_cap: LineCap::Round, ..Stroke::default() };

    // Lower polar tail emerging from the south pole.
    let mut tail_pb = PathBuilder::new();
    tail_pb.move_to(cx - tail_len * ax_v.0, cy - tail_len * ax_v.1);
    tail_pb.line_to(cx - pole_gap * ax_v.0, cy - pole_gap * ax_v.1);
    if let Some(path) = tail_pb.finish() {
        pixmap.stroke_path(&path, &paint, &shaft_stroke, Transform::identity(), None);
    }

    // Upper polar shaft from north pole to arrowhead base.
    let shaft_end = (tip_len - head_len * 0.65).max(pole_gap + 0.5);
    let mut shaft_pb = PathBuilder::new();
    shaft_pb.move_to(cx + pole_gap * ax_v.0, cy + pole_gap * ax_v.1);
    shaft_pb.line_to(cx + shaft_end * ax_v.0, cy + shaft_end * ax_v.1);
    if let Some(path) = shaft_pb.finish() {
        pixmap.stroke_path(&path, &paint, &shaft_stroke, Transform::identity(), None);
    }

    // Crisp filled arrowhead triangle at the +spin_dir tip.
    let tip_x = cx + tip_len * ax_v.0;
    let tip_y = cy + tip_len * ax_v.1;
    let base_x = tip_x - head_len * ax_v.0;
    let base_y = tip_y - head_len * ax_v.1;
    let mut head_pb = PathBuilder::new();
    head_pb.move_to(tip_x, tip_y);
    head_pb.line_to(base_x + head_half_w * eq_v.0, base_y + head_half_w * eq_v.1);
    head_pb.line_to(base_x - head_half_w * eq_v.0, base_y - head_half_w * eq_v.1);
    head_pb.close();
    if let Some(path) = head_pb.finish() {
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_black_hole_2d(
    pixmap: &mut Pixmap,
    field: OpticalField,
    cx: f32,
    cy: f32,
    semi: f64,
    y_max: f64,
    detailed: bool,
    layout: BhLayout2d,
    scale: f64,
    is_out_of_plane: bool,
    has_paired_x: bool,
) {
    let (a_sub, q_sub) = field.subextremal_spin_charge();
    let raw_spin = field.effective_spin();
    let raw_charge = field.effective_charge();
    let has_spin = field.kind.supports_spin() || raw_spin.abs() > 1e-3;
    let has_charge = field.kind.supports_charge() || raw_charge > 1e-3;
    let attractive = field.strength >= 0.0;
    let dense_bh = layout.total_bh_count >= 12;

    if is_out_of_plane {
        let dz_px = (layout.min_group_dz_mm * scale) as f32;
        let outer_r = if dense_bh {
            if detailed { (dz_px * 0.42).clamp(2.6, 4.8) } else { (dz_px * 0.36).clamp(1.4, 2.3) }
        } else if detailed {
            9.5_f32
        } else {
            5.2_f32
        };
        let inner_r = outer_r * 0.52;
        let alpha = if dense_bh { if detailed { 138 } else { 112 } } else { 195 };
        let ring_rgb = if has_spin && has_charge {
            [236, 154, 255]
        } else if has_spin {
            [255, 192, 96]
        } else if has_charge {
            [102, 236, 255]
        } else if attractive {
            [186, 132, 255]
        } else {
            [112, 224, 255]
        };
        let dashed_stroke = Stroke {
            width: if dense_bh {
                if detailed { 1.0 } else { 0.75 }
            } else if detailed {
                1.35
            } else {
                0.95
            },
            line_cap: LineCap::Round,
            dash: StrokeDash::new(if dense_bh { vec![2.2, 1.8] } else { vec![3.5, 2.5] }, 0.0),
            ..Stroke::default()
        };
        let solid_stroke = Stroke {
            width: if dense_bh {
                if detailed { 0.9 } else { 0.7 }
            } else if detailed {
                1.15
            } else {
                0.85
            },
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        let mut ring_paint = Paint::default();
        ring_paint.set_color_rgba8(ring_rgb[0], ring_rgb[1], ring_rgb[2], alpha);
        ring_paint.anti_alias = true;

        if let Some(outer) = PathBuilder::from_circle(cx, cy, outer_r) {
            pixmap.stroke_path(&outer, &ring_paint, &dashed_stroke, Transform::identity(), None);
        }
        if let Some(inner) = PathBuilder::from_circle(cx, cy, inner_r) {
            pixmap.stroke_path(&inner, &ring_paint, &solid_stroke, Transform::identity(), None);
        }
        if has_paired_x {
            // Paired ±X out-of-plane quadrupole wells: clean center dot + fine inner cross.
            let arm = inner_r * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx - arm, cy - arm);
            pb.line_to(cx + arm, cy + arm);
            pb.move_to(cx - arm, cy + arm);
            pb.line_to(cx + arm, cy - arm);
            if let Some(cross) = pb.finish() {
                pixmap.stroke_path(&cross, &ring_paint, &solid_stroke, Transform::identity(), None);
            }
        } else if field.offset_x_mm > 0.0 {
            // +x (out of page): centered ⊙ dot.
            if let Some(dot) = PathBuilder::from_circle(cx, cy, (inner_r * 0.36).max(1.0)) {
                pixmap.fill_path(&dot, &ring_paint, FillRule::Winding, Transform::identity(), None);
            }
        } else {
            // -x (into page): diagonal ⊗ cross inside inner ring.
            let arm = inner_r * 0.65;
            let mut pb = PathBuilder::new();
            pb.move_to(cx - arm, cy - arm);
            pb.line_to(cx + arm, cy + arm);
            pb.move_to(cx - arm, cy + arm);
            pb.line_to(cx + arm, cy - arm);
            if let Some(cross) = pb.finish() {
                pixmap.stroke_path(&cross, &ring_paint, &solid_stroke, Transform::identity(), None);
            }
        }
        return;
    }

    let charge_scale = if has_charge { rn_shadow_scale(q_sub) as f32 } else { 1.0_f32 };
    let spin_mag = if has_spin { (0.25 + 0.75 * a_sub.abs()) as f32 } else { 0.0_f32 };
    let q_vis = if has_charge { q_sub.max(0.25) as f32 } else { 0.0_f32 };

    // Spin axis (+Y rotated CCW by `field.param`, flipped downward when `spin < 0`)
    // and orthogonal equatorial prograde vector in 2D screen coordinates (+X right, -Y up).
    let ang = if field.param.is_finite() { (field.param as f32).to_radians() } else { 0.0_f32 };
    let (sn, cs) = ang.sin_cos();
    let spin_sign = if raw_spin >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let ax_v = (-sn * spin_sign, -cs * spin_sign);
    let eq_v = (cs * spin_sign, -sn * spin_sign);

    if dense_bh {
        // Dense multi-BH array (e.g., 40-BH Singulux): scale each obsidian horizon cleanly
        // to the inter-ring spacing so individual wells stay crisp and never muddy the rays.
        let dz_px = (layout.min_group_dz_mm * scale) as f32;
        let mass_rel = if layout.max_bh_strength > 1e-6 {
            (field.strength.abs() / layout.max_bh_strength).clamp(0.15, 1.0).powf(0.18) as f32
        } else {
            1.0_f32
        };
        let r_hor = if detailed {
            (dz_px * 0.30 * mass_rel * charge_scale).clamp(1.9, 3.8)
        } else {
            (dz_px * 0.30 * mass_rel * charge_scale).clamp(1.15, 2.0)
        };
        let (ring_rgb, rim_rgb) = if has_spin && has_charge {
            ([240, 152, 232], [140, 244, 255])
        } else if has_spin {
            ([255, 188, 86], [255, 224, 148])
        } else if has_charge {
            ([96, 232, 255], [168, 248, 255])
        } else if attractive {
            ([188, 128, 255], [234, 202, 255])
        } else {
            ([112, 224, 255], [188, 244, 255])
        };

        let outer_stroke =
            Stroke { width: if detailed { 0.95 } else { 0.7 }, line_cap: LineCap::Round, ..Stroke::default() };
        if let Some(halo) = PathBuilder::from_circle(cx, cy, r_hor * 1.72) {
            let mut hp = Paint::default();
            hp.set_color_rgba8(ring_rgb[0], ring_rgb[1], ring_rgb[2], if detailed { 118 } else { 88 });
            hp.anti_alias = true;
            pixmap.stroke_path(&halo, &hp, &outer_stroke, Transform::identity(), None);
        }
        if has_paired_x && detailed {
            // Subtle dashed twin-orbit cue when a ±X pair (e.g. diagonal octupole) shares this Y projection.
            let twin_stroke = Stroke {
                width: 0.85,
                line_cap: LineCap::Round,
                dash: StrokeDash::new(vec![2.0, 2.0], 0.0),
                ..Stroke::default()
            };
            if let Some(twin) = PathBuilder::from_circle(cx, cy, r_hor * 2.25) {
                let mut tp = Paint::default();
                tp.set_color_rgba8(ring_rgb[0], ring_rgb[1], ring_rgb[2], 84);
                tp.anti_alias = true;
                pixmap.stroke_path(&twin, &tp, &twin_stroke, Transform::identity(), None);
            }
        }
        if let Some(disc) = PathBuilder::from_circle(cx, cy, r_hor) {
            let mut dp = Paint::default();
            dp.set_color_rgba8(8, 6, 16, 255);
            dp.anti_alias = true;
            pixmap.fill_path(&disc, &dp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(rim) = PathBuilder::from_circle(cx, cy, r_hor * 1.05) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(rim_rgb[0], rim_rgb[1], rim_rgb[2], 235);
            rp.anti_alias = true;
            let rim_stroke = Stroke { width: if detailed { 1.05 } else { 0.75 }, ..Stroke::default() };
            pixmap.stroke_path(&rim, &rp, &rim_stroke, Transform::identity(), None);
        }
        if has_spin {
            draw_spin_axis_arrow_2d(pixmap, cx, cy, r_hor, ax_v, eq_v, spin_mag, detailed, [255, 226, 148, 225]);
        }
        return;
    }

    // Single or sparse multi-BH assembly: full-fidelity metric-specific visual signature.
    let base_r_mm = field.softening_mm.abs().max(1.5);
    let max_ring_mm = if field.offset_y_mm.abs() > semi { y_max * 0.22 } else { semi * 0.96 };
    let max_ring_px = (max_ring_mm * scale) as f32;
    let multi_damp = if layout.total_bh_count > 1 { 0.78_f32 } else { 1.0_f32 };
    let nom_hor = if detailed { (base_r_mm * 0.46 * scale) as f32 } else { (base_r_mm * 0.42 * scale) as f32 };
    let r_hor_base = if detailed { nom_hor.clamp(5.2, 11.5) } else { nom_hor.clamp(2.8, 5.4) } * multi_damp;
    let r_hor = (r_hor_base * charge_scale).max(if detailed { 3.2 } else { 1.9 });

    if has_spin && has_charge {
        // Kerr-Newman: oblate magenta-gold ergosphere + Doppler accretion + cyan Cauchy inner ring + spin arrow.
        let r_ergo_eq = (r_hor * (1.58 + 0.80 * spin_mag)).min(max_ring_px.max(r_hor * 1.5));
        let r_ergo_pol = (r_hor * (1.14 + 0.14 * (1.0 - spin_mag))).min(max_ring_px.max(r_hor * 1.15));

        // 1. Soft outer glow ellipse.
        if let Some(glow) = build_rotated_ellipse_path(cx, cy, r_ergo_eq * 1.24, r_ergo_pol * 1.24, eq_v, ax_v, 36) {
            let mut gp = Paint::default();
            gp.set_color_rgba8(192, 98, 232, 28);
            gp.anti_alias = true;
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
        }

        // 2. Subtle cyan radial electric-field ticks.
        let n_ticks = if detailed { 8usize } else { 6usize };
        let tick_r0 = (r_ergo_eq * 1.08).max(r_hor * 1.85);
        let tick_r1 = (tick_r0 + r_hor * (0.45 + 0.25 * q_vis)).min(max_ring_px.max(tick_r0 + 2.0));
        let tick_stroke =
            Stroke { width: if detailed { 1.0 } else { 0.75 }, line_cap: LineCap::Round, ..Stroke::default() };
        let mut tick_paint = Paint::default();
        tick_paint.set_color_rgba8(94, 234, 255, 148);
        tick_paint.anti_alias = true;
        for k in 0..n_ticks {
            let a = std::f32::consts::TAU * ((k as f32 + 0.5) / n_ticks as f32);
            let (sa, ca) = a.sin_cos();
            let dir_x = ca * eq_v.0 + sa * ax_v.0;
            let dir_y = ca * eq_v.1 + sa * ax_v.1;
            let mut pb = PathBuilder::new();
            pb.move_to(cx + tick_r0 * dir_x, cy + tick_r0 * dir_y);
            pb.line_to(cx + tick_r1 * dir_x, cy + tick_r1 * dir_y);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &tick_paint, &tick_stroke, Transform::identity(), None);
            }
        }

        // 3. Oblate magenta-gold ergosphere ellipse (fill + crisp stroke).
        if let Some(ergo) = build_rotated_ellipse_path(cx, cy, r_ergo_eq, r_ergo_pol, eq_v, ax_v, 40) {
            let mut ef = Paint::default();
            ef.set_color_rgba8(220, 110, 212, 38);
            ef.anti_alias = true;
            pixmap.fill_path(&ergo, &ef, FillRule::Winding, Transform::identity(), None);

            let mut es = Paint::default();
            es.set_color_rgba8(252, 174, 134, 215);
            es.anti_alias = true;
            let estroke = Stroke { width: if detailed { 1.4 } else { 0.95 }, ..Stroke::default() };
            pixmap.stroke_path(&ergo, &es, &estroke, Transform::identity(), None);
        }

        // 4. Doppler-brightened equatorial accretion arcs (prograde bright gold vs retrograde dimmer magenta).
        let acc_rx = (r_ergo_eq * 1.14).min(max_ring_px.max(r_hor * 1.7));
        let acc_ry = r_hor * 0.52;
        if let Some(retro) = build_rotated_arc_path(
            cx,
            cy,
            acc_rx,
            acc_ry,
            eq_v,
            ax_v,
            std::f32::consts::PI - 0.95,
            std::f32::consts::PI + 0.95,
            16,
        ) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(176, 98, 210, 118);
            rp.anti_alias = true;
            let rstroke =
                Stroke { width: if detailed { 1.0 } else { 0.7 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&retro, &rp, &rstroke, Transform::identity(), None);
        }
        if let Some(pro) = build_rotated_arc_path(cx, cy, acc_rx, acc_ry, eq_v, ax_v, -1.05, 1.05, 18) {
            let mut glow_p = Paint::default();
            glow_p.set_color_rgba8(255, 186, 108, 165);
            glow_p.anti_alias = true;
            let gstroke =
                Stroke { width: if detailed { 2.5 } else { 1.5 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&pro, &glow_p, &gstroke, Transform::identity(), None);

            let mut core_p = Paint::default();
            core_p.set_color_rgba8(255, 236, 174, 245);
            core_p.anti_alias = true;
            let cstroke =
                Stroke { width: if detailed { 1.35 } else { 0.9 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&pro, &core_p, &cstroke, Transform::identity(), None);
        }

        // 5. Electric-cyan Cauchy / charge inner ring tightly ringing the horizon.
        if let Some(cauchy) = PathBuilder::from_circle(cx, cy, r_hor * 1.28) {
            let mut cp = Paint::default();
            cp.set_color_rgba8(102, 242, 255, 245);
            cp.anti_alias = true;
            let cstroke = Stroke { width: if detailed { 1.45 } else { 1.0 }, ..Stroke::default() };
            pixmap.stroke_path(&cauchy, &cp, &cstroke, Transform::identity(), None);
        }

        // 6. Obsidian event horizon + electric-cyan rim.
        if let Some(disc) = PathBuilder::from_circle(cx, cy, r_hor) {
            let mut dp = Paint::default();
            dp.set_color_rgba8(7, 8, 18, 255);
            dp.anti_alias = true;
            pixmap.fill_path(&disc, &dp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(rim) = PathBuilder::from_circle(cx, cy, r_hor * 1.03) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(150, 246, 255, 248);
            rp.anti_alias = true;
            let rstroke = Stroke { width: if detailed { 1.2 } else { 0.85 }, ..Stroke::default() };
            pixmap.stroke_path(&rim, &rp, &rstroke, Transform::identity(), None);
        }

        // 7. Crisp tilted spin-axis vector arrow.
        draw_spin_axis_arrow_2d(pixmap, cx, cy, r_hor, ax_v, eq_v, spin_mag, detailed, [255, 220, 168, 248]);
    } else if has_spin {
        // Kerr (Spinning): obsidian horizon + warm gold/amber oblate ergosphere ellipse +
        // asymmetric Doppler-brightened equatorial accretion/frame-dragging swirl arcs + spin-axis arrow.
        let r_ergo_eq = (r_hor * (1.62 + 0.86 * spin_mag)).min(max_ring_px.max(r_hor * 1.55));
        let r_ergo_pol = (r_hor * (1.12 + 0.14 * (1.0 - spin_mag))).min(max_ring_px.max(r_hor * 1.15));

        // 1. Soft outer amber lensing halo.
        if let Some(glow) = build_rotated_ellipse_path(cx, cy, r_ergo_eq * 1.30, r_ergo_pol * 1.28, eq_v, ax_v, 36) {
            let mut gp = Paint::default();
            gp.set_color_rgba8(238, 132, 48, 28);
            gp.anti_alias = true;
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);

            let mut gs = Paint::default();
            gs.set_color_rgba8(236, 146, 62, 108);
            gs.anti_alias = true;
            let gstroke = Stroke { width: if detailed { 1.0 } else { 0.7 }, ..Stroke::default() };
            pixmap.stroke_path(&glow, &gs, &gstroke, Transform::identity(), None);
        }

        // 2. Warm gold/amber oblate ergosphere ellipse.
        if let Some(ergo) = build_rotated_ellipse_path(cx, cy, r_ergo_eq, r_ergo_pol, eq_v, ax_v, 40) {
            let mut ef = Paint::default();
            ef.set_color_rgba8(248, 162, 58, 44);
            ef.anti_alias = true;
            pixmap.fill_path(&ergo, &ef, FillRule::Winding, Transform::identity(), None);

            let mut es = Paint::default();
            es.set_color_rgba8(255, 198, 92, 224);
            es.anti_alias = true;
            let estroke = Stroke { width: if detailed { 1.5 } else { 1.0 }, ..Stroke::default() };
            pixmap.stroke_path(&ergo, &es, &estroke, Transform::identity(), None);
        }

        // 3. Asymmetric Doppler-brightened equatorial accretion & frame-dragging swirl arcs.
        let acc_rx = (r_ergo_eq * 1.16).min(max_ring_px.max(r_hor * 1.75));
        let acc_ry = r_hor * 0.54;

        // Dimmer retrograde side (-eq_v).
        if let Some(retro) = build_rotated_arc_path(
            cx,
            cy,
            acc_rx,
            acc_ry,
            eq_v,
            ax_v,
            std::f32::consts::PI - 0.98,
            std::f32::consts::PI + 0.98,
            16,
        ) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(176, 102, 152, 122);
            rp.anti_alias = true;
            let rstroke =
                Stroke { width: if detailed { 1.05 } else { 0.7 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&retro, &rp, &rstroke, Transform::identity(), None);
        }
        // Brighter Doppler-beamed prograde side (+eq_v).
        if let Some(pro) = build_rotated_arc_path(cx, cy, acc_rx, acc_ry, eq_v, ax_v, -1.08, 1.08, 18) {
            let mut glow_p = Paint::default();
            glow_p.set_color_rgba8(255, 182, 68, 180);
            glow_p.anti_alias = true;
            let gstroke =
                Stroke { width: if detailed { 2.9 } else { 1.7 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&pro, &glow_p, &gstroke, Transform::identity(), None);

            let mut core_p = Paint::default();
            core_p.set_color_rgba8(255, 240, 174, 250);
            core_p.anti_alias = true;
            let cstroke =
                Stroke { width: if detailed { 1.55 } else { 0.95 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&pro, &core_p, &cstroke, Transform::identity(), None);
        }
        // Subtle frame-dragging swirl arcs peeling off the prograde & retrograde equatorial shoulders.
        if detailed {
            let sw_rx = (acc_rx * 1.12).min(max_ring_px.max(acc_rx + 1.0));
            let sw_ry = r_hor * 0.92;
            if let Some(sw_pro) = build_rotated_arc_path(cx, cy, sw_rx, sw_ry, eq_v, ax_v, -0.58, 0.78, 12) {
                let mut sp = Paint::default();
                sp.set_color_rgba8(255, 212, 118, 172);
                sp.anti_alias = true;
                let sstroke = Stroke { width: 1.15, line_cap: LineCap::Round, ..Stroke::default() };
                pixmap.stroke_path(&sw_pro, &sp, &sstroke, Transform::identity(), None);
            }
            if let Some(sw_ret) = build_rotated_arc_path(
                cx,
                cy,
                sw_rx,
                sw_ry,
                eq_v,
                ax_v,
                std::f32::consts::PI - 0.52,
                std::f32::consts::PI + 0.65,
                12,
            ) {
                let mut sp = Paint::default();
                sp.set_color_rgba8(186, 114, 138, 102);
                sp.anti_alias = true;
                let sstroke = Stroke { width: 0.9, line_cap: LineCap::Round, ..Stroke::default() };
                pixmap.stroke_path(&sw_ret, &sp, &sstroke, Transform::identity(), None);
            }
        }

        // 4. Obsidian black event horizon + golden photon-ring rim (brighter on prograde crescent).
        if let Some(disc) = PathBuilder::from_circle(cx, cy, r_hor) {
            let mut dp = Paint::default();
            dp.set_color_rgba8(7, 5, 12, 255);
            dp.anti_alias = true;
            pixmap.fill_path(&disc, &dp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(rim) = PathBuilder::from_circle(cx, cy, r_hor * 1.03) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(248, 198, 108, 220);
            rp.anti_alias = true;
            let rstroke = Stroke { width: if detailed { 1.25 } else { 0.85 }, ..Stroke::default() };
            pixmap.stroke_path(&rim, &rp, &rstroke, Transform::identity(), None);
        }
        if let Some(crescent) = build_rotated_arc_path(cx, cy, r_hor * 1.05, r_hor * 1.05, eq_v, ax_v, -1.0, 1.0, 14) {
            let mut cp = Paint::default();
            cp.set_color_rgba8(255, 246, 206, 250);
            cp.anti_alias = true;
            let cstroke =
                Stroke { width: if detailed { 1.6 } else { 1.05 }, line_cap: LineCap::Round, ..Stroke::default() };
            pixmap.stroke_path(&crescent, &cp, &cstroke, Transform::identity(), None);
        }

        // 5. Crisp vertical/tilted spin-axis vector arrow.
        draw_spin_axis_arrow_2d(pixmap, cx, cy, r_hor, ax_v, eq_v, spin_mag, detailed, [255, 232, 154, 248]);
    } else if has_charge {
        // Reissner-Nordström (Charged): slightly smaller obsidian horizon scaled by b_RN(q)/b_Schw +
        // luminous electric-cyan double Cauchy/photon rings + crisp subtle radial electric-field ticks.
        let r_photon = (r_hor * 1.72).min(max_ring_px.max(r_hor * 1.4));
        let r_outer = (r_hor * 2.28).min(max_ring_px.max(r_photon + 1.5));

        // 1. Soft cyan electrostatic outer halo.
        if let Some(glow) = PathBuilder::from_circle(cx, cy, r_outer * 1.12) {
            let mut gp = Paint::default();
            gp.set_color_rgba8(38, 198, 248, 24);
            gp.anti_alias = true;
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
        }

        // 2. Crisp subtle radial electric-field ticks around the outer photon sphere.
        let n_ticks = if detailed { 12usize } else { 8usize };
        let tick_r0 = r_photon * 1.08;
        let tick_r1 = (tick_r0 + r_hor * (0.58 + 0.34 * q_vis)).min(max_ring_px.max(tick_r0 + 2.0));
        let tick_stroke =
            Stroke { width: if detailed { 1.1 } else { 0.8 }, line_cap: LineCap::Round, ..Stroke::default() };
        let mut tick_paint = Paint::default();
        tick_paint.set_color_rgba8(92, 234, 255, 168);
        tick_paint.anti_alias = true;
        for k in 0..n_ticks {
            let a = std::f32::consts::TAU * (k as f32 / n_ticks as f32);
            let (sa, ca) = a.sin_cos();
            let mut pb = PathBuilder::new();
            pb.move_to(cx + tick_r0 * ca, cy + tick_r0 * sa);
            pb.line_to(cx + tick_r1 * ca, cy + tick_r1 * sa);
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &tick_paint, &tick_stroke, Transform::identity(), None);
            }
        }

        // 3. Luminous electric-cyan outer halo + double Cauchy/photon rings.
        if let Some(outer) = PathBuilder::from_circle(cx, cy, r_outer) {
            let mut op = Paint::default();
            op.set_color_rgba8(64, 206, 252, 108);
            op.anti_alias = true;
            let ostroke = Stroke { width: if detailed { 1.0 } else { 0.7 }, ..Stroke::default() };
            pixmap.stroke_path(&outer, &op, &ostroke, Transform::identity(), None);
        }
        if let Some(photon) = PathBuilder::from_circle(cx, cy, r_photon) {
            let mut pp = Paint::default();
            pp.set_color_rgba8(102, 236, 255, 228);
            pp.anti_alias = true;
            let pstroke = Stroke { width: if detailed { 1.5 } else { 1.0 }, ..Stroke::default() };
            pixmap.stroke_path(&photon, &pp, &pstroke, Transform::identity(), None);
        }
        if let Some(cauchy) = PathBuilder::from_circle(cx, cy, r_hor * 1.26) {
            let mut cp = Paint::default();
            cp.set_color_rgba8(178, 250, 255, 248);
            cp.anti_alias = true;
            let cstroke = Stroke { width: if detailed { 1.4 } else { 0.95 }, ..Stroke::default() };
            pixmap.stroke_path(&cauchy, &cp, &cstroke, Transform::identity(), None);
        }

        // 4. Tighter obsidian black event horizon + luminous cyan rim + inner Cauchy horizon accent.
        if let Some(disc) = PathBuilder::from_circle(cx, cy, r_hor) {
            let mut dp = Paint::default();
            dp.set_color_rgba8(5, 11, 20, 255);
            dp.anti_alias = true;
            pixmap.fill_path(&disc, &dp, FillRule::Winding, Transform::identity(), None);
        }
        if detailed
            && r_hor >= 4.5
            && let Some(inner_c) = PathBuilder::from_circle(cx, cy, r_hor * 0.64)
        {
            let mut ip = Paint::default();
            ip.set_color_rgba8(82, 228, 255, 148);
            ip.anti_alias = true;
            let istroke = Stroke { width: 0.9, dash: StrokeDash::new(vec![2.2, 2.0], 0.0), ..Stroke::default() };
            pixmap.stroke_path(&inner_c, &ip, &istroke, Transform::identity(), None);
        }
        if let Some(rim) = PathBuilder::from_circle(cx, cy, r_hor * 1.03) {
            let mut rp = Paint::default();
            rp.set_color_rgba8(152, 248, 255, 250);
            rp.anti_alias = true;
            let rstroke = Stroke { width: if detailed { 1.3 } else { 0.9 }, ..Stroke::default() };
            pixmap.stroke_path(&rim, &rp, &rstroke, Transform::identity(), None);
        }
    } else {
        // Schwarzschild: obsidian black event horizon + violet/lavender photon rings (or cyan for repulsive mass).
        let ring_mults = [1.36_f32, 1.88, 2.50, 3.20];
        let ring_stroke =
            Stroke { width: if detailed { 1.3 } else { 0.9 }, line_cap: LineCap::Round, ..Stroke::default() };

        if let Some(glow) = PathBuilder::from_circle(cx, cy, (r_hor * 1.58).min(max_ring_px.max(r_hor * 1.3))) {
            let mut gp = Paint::default();
            if attractive {
                gp.set_color_rgba8(168, 108, 255, 58);
            } else {
                gp.set_color_rgba8(82, 212, 255, 58);
            }
            gp.anti_alias = true;
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
        }

        for (idx, &mult) in ring_mults.iter().enumerate() {
            let r_px = (r_hor * mult).min(max_ring_px.max(r_hor * 1.25));
            if r_px >= 1.5
                && let Some(circle) = PathBuilder::from_circle(cx, cy, r_px)
            {
                let alpha = (182u16.saturating_sub(idx as u16 * 36)) as u8;
                let mut p = Paint::default();
                if attractive {
                    p.set_color_rgba8(192, 132, 255, alpha);
                } else {
                    p.set_color_rgba8(112, 224, 255, alpha);
                }
                p.anti_alias = true;
                pixmap.stroke_path(&circle, &p, &ring_stroke, Transform::identity(), None);
            }
        }

        // Obsidian black event horizon + luminous lavender (or ice-cyan) photon-ring rim.
        if let Some(disc) = PathBuilder::from_circle(cx, cy, r_hor) {
            let mut dp = Paint::default();
            if attractive {
                dp.set_color_rgba8(8, 6, 16, 255);
            } else {
                dp.set_color_rgba8(8, 18, 30, 255);
            }
            dp.anti_alias = true;
            pixmap.fill_path(&disc, &dp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(rim) = PathBuilder::from_circle(cx, cy, r_hor * 1.04) {
            let mut rp = Paint::default();
            if attractive {
                rp.set_color_rgba8(236, 204, 255, 248);
            } else {
                rp.set_color_rgba8(184, 244, 255, 248);
            }
            rp.anti_alias = true;
            let rim_stroke = Stroke { width: if detailed { 1.45 } else { 0.95 }, ..Stroke::default() };
            pixmap.stroke_path(&rim, &rp, &rim_stroke, Transform::identity(), None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_optical_field_slab_group<F>(
    pixmap: &mut Pixmap,
    fields: &[OpticalField],
    z0: f64,
    z1: f64,
    semi_d: f64,
    y_max: f64,
    detailed: bool,
    bh_layout: BhLayout2d,
    to_px: &F,
    scale: f64,
) where
    F: Fn(f64, f64) -> (f32, f32),
{
    let Some(&primary) = fields.first() else {
        return;
    };
    let semi = semi_d.abs().max(1.0);
    let (za, zb) = if (z1 - z0).abs() < 0.5 {
        let zm = 0.5 * (z0 + z1);
        (zm - 0.75, zm + 0.75)
    } else {
        (z0, z1)
    };
    let z_mid = 0.5 * (za + zb);
    let (x0, y_top) = to_px(za, semi);
    let (x1, y_bot) = to_px(zb, -semi);
    let slab_w = (x1 - x0).max(2.0);
    let slab_h = (y_bot - y_top).max(2.0);

    let slab_rect = tiny_skia::Rect::from_xywh(x0, y_top, slab_w, slab_h);
    let dense_bh = bh_layout.total_bh_count >= 12 && primary.kind.is_black_hole();

    let (mut fill_rgba, mut border_rgba) = match primary.kind {
        FieldKind::GravitationalWell if primary.strength < 0.0 => ([48, 194, 242, 34], [112, 224, 255, 138]),
        FieldKind::GravitationalWell => ([142, 78, 248, 38], [182, 130, 255, 140]),
        FieldKind::KerrBlackHole => ([238, 128, 64, 38], [255, 178, 96, 145]),
        FieldKind::ChargedBlackHole => ([44, 198, 244, 38], [116, 232, 255, 145]),
        FieldKind::KerrNewmanBlackHole => ([210, 110, 232, 38], [242, 164, 255, 145]),
        FieldKind::RadialGrin => ([36, 212, 148, 32], [86, 236, 182, 132]),
        FieldKind::VortexTwist => ([232, 98, 178, 32], [252, 168, 112, 136]),
        FieldKind::ChromaticPrism => ([168, 154, 242, 24], [210, 198, 255, 128]),
        FieldKind::AcousticWave => ([46, 202, 244, 30], [102, 228, 255, 136]),
    };
    if dense_bh {
        // Keep dense multi-BH vacuum stage bands whisper-light so rays stay razor-sharp.
        fill_rgba[3] = 12;
        border_rgba[3] = 46;
    }

    if let Some(rect) = slab_rect {
        let mut fill_paint = Paint::default();
        fill_paint.set_color_rgba8(fill_rgba[0], fill_rgba[1], fill_rgba[2], fill_rgba[3]);
        fill_paint.anti_alias = true;
        pixmap.fill_rect(rect, &fill_paint, Transform::identity(), None);
    }

    // Track projected BH stations already rendered in this slab group to avoid double-stamping
    // identical ±X pairs (e.g. (±44, 0) or (±16.97, +16.97) in 40-BH Singulux).
    let mut rendered_bh_y: Vec<(i32, bool)> = Vec::new();

    for (idx, &field) in fields.iter().enumerate() {
        match field.kind {
            FieldKind::GravitationalWell
            | FieldKind::KerrBlackHole
            | FieldKind::ChargedBlackHole
            | FieldKind::KerrNewmanBlackHole => {
                let is_out_of_plane = field.offset_x_mm.abs() > 1.0 && field.offset_y_mm.abs() < 1.0;
                let cy_mm = field.offset_y_mm.clamp(-y_max * 0.94, y_max * 0.94);
                let y_key = (cy_mm * 10.0).round() as i32;
                let has_paired_x = fields.iter().enumerate().any(|(other_idx, other)| {
                    other_idx != idx
                        && other.kind.is_black_hole()
                        && ((other.offset_y_mm.clamp(-y_max * 0.94, y_max * 0.94) * 10.0).round() as i32) == y_key
                        && other.offset_x_mm * field.offset_x_mm < -1.0
                });
                if (dense_bh || has_paired_x) && rendered_bh_y.contains(&(y_key, is_out_of_plane)) {
                    continue;
                }
                rendered_bh_y.push((y_key, is_out_of_plane));

                let (cx, cy) = to_px(z_mid, cy_mm);
                draw_black_hole_2d(
                    pixmap,
                    field,
                    cx,
                    cy,
                    semi,
                    y_max,
                    detailed,
                    bh_layout,
                    scale,
                    is_out_of_plane,
                    has_paired_x,
                );
            }
            FieldKind::RadialGrin => {
                // Emerald horizontal gradient bands visualizing radial refractive index profile.
                let bands = if detailed { 7usize } else { 5usize };
                let center_y = field.offset_y_mm.clamp(-semi, semi);
                for b in 0..bands {
                    let f0 = -1.0 + 2.0 * (b as f64 / bands as f64);
                    let f1 = -1.0 + 2.0 * ((b + 1) as f64 / bands as f64);
                    let ym = 0.5 * (f0 + f1) * semi;
                    let dist_norm = ((ym - center_y).abs() / semi).clamp(0.0, 1.0);
                    let alpha = ((1.0 - dist_norm * 0.78) * 68.0) as u8;
                    let (_, py_hi) = to_px(za, f1 * semi);
                    let (_, py_lo) = to_px(za, f0 * semi);
                    if let Some(rect) = tiny_skia::Rect::from_xywh(x0, py_hi, slab_w, (py_lo - py_hi).max(1.0)) {
                        let mut p = Paint::default();
                        p.set_color_rgba8(54, 228, 164, alpha);
                        pixmap.fill_rect(rect, &p, Transform::identity(), None);
                    }
                }
            }
            FieldKind::VortexTwist => {
                // Magenta-amber chevrons indicating azimuthal vortex twist.
                let count = if detailed { 7usize } else { 4usize };
                let dir = if field.strength >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let chev_w = (slab_w * 0.32).clamp(2.5, 9.0);
                let chev_h = (slab_h / (count as f32 * 2.2)).clamp(2.5, 8.0);
                let stroke =
                    Stroke { width: if detailed { 1.4 } else { 1.0 }, line_cap: LineCap::Round, ..Stroke::default() };
                for idx in 0..count {
                    let frac = (idx as f64 + 0.5) / count as f64;
                    let y_mm = -semi * 0.84 + 2.0 * semi * 0.84 * frac;
                    let (cx, cy) = to_px(z_mid, y_mm);
                    let mut pb = PathBuilder::new();
                    pb.move_to(cx - dir * chev_w, cy - chev_h);
                    pb.line_to(cx + dir * chev_w, cy);
                    pb.line_to(cx - dir * chev_w, cy + chev_h);
                    if let Some(path) = pb.finish() {
                        let mut p = Paint::default();
                        if idx % 2 == 0 {
                            p.set_color_rgba8(242, 114, 206, 175);
                        } else {
                            p.set_color_rgba8(255, 186, 86, 175);
                        }
                        p.anti_alias = true;
                        pixmap.stroke_path(&path, &p, &stroke, Transform::identity(), None);
                    }
                }
            }
            FieldKind::ChromaticPrism => {
                // Subtle 7-band visible spectral stripes inside the slab.
                let spectrum: [[u8; 3]; 7] = [
                    [132, 88, 255], // 440 violet
                    [64, 152, 255], // 480 blue
                    [56, 226, 184], // 520 cyan-green
                    [122, 236, 98], // 560 green-yellow
                    [248, 206, 74], // 600 amber
                    [255, 134, 68], // 640 orange-red
                    [238, 72, 92],  // 680 deep red
                ];
                let stripe_w = (slab_w / spectrum.len() as f32).max(1.0);
                for (idx, col) in spectrum.iter().enumerate() {
                    let sx = x0 + idx as f32 * stripe_w;
                    if let Some(rect) = tiny_skia::Rect::from_xywh(sx, y_top, stripe_w, slab_h) {
                        let mut p = Paint::default();
                        p.set_color_rgba8(col[0], col[1], col[2], 52);
                        pixmap.fill_rect(rect, &p, Transform::identity(), None);
                    }
                }
            }
            FieldKind::AcousticWave => {
                // Cyan periodic radial wavefront arcs matching spatial frequency.
                let cy_mm = field.offset_y_mm.clamp(-semi, semi);
                let freq = field.param.max(0.1);
                let period_mm = (std::f64::consts::PI / freq).clamp(1.5, semi * 0.45);
                let stroke =
                    Stroke { width: if detailed { 1.3 } else { 0.9 }, line_cap: LineCap::Round, ..Stroke::default() };
                let mut wave_paint = Paint::default();
                wave_paint.set_color_rgba8(82, 224, 255, 155);
                wave_paint.anti_alias = true;
                let mut r_mm = period_mm;
                let mut arcs = 0usize;
                while r_mm < semi * 0.96 && arcs < 8 {
                    for sign in [-1.0_f64, 1.0_f64] {
                        let y_arc = cy_mm + sign * r_mm;
                        if y_arc.abs() <= semi * 0.96 {
                            let (ax0, ay) = to_px(za, y_arc);
                            let (ax1, _) = to_px(zb, y_arc);
                            let bulge = (sign * (slab_w as f64) * 0.14) as f32;
                            let mut pb = PathBuilder::new();
                            pb.move_to(ax0, ay);
                            pb.quad_to(0.5 * (ax0 + ax1), ay - bulge, ax1, ay);
                            if let Some(path) = pb.finish() {
                                pixmap.stroke_path(&path, &wave_paint, &stroke, Transform::identity(), None);
                            }
                        }
                    }
                    r_mm += period_mm;
                    arcs += 1;
                }
            }
        }
    }

    // Crisp translucent border around the optical field slab.
    let mut border_pb = PathBuilder::new();
    border_pb.move_to(x0, y_top);
    border_pb.line_to(x1, y_top);
    border_pb.line_to(x1, y_bot);
    border_pb.line_to(x0, y_bot);
    border_pb.close();
    if let Some(path) = border_pb.finish() {
        let mut bp = Paint::default();
        bp.set_color_rgba8(border_rgba[0], border_rgba[1], border_rgba[2], border_rgba[3]);
        bp.anti_alias = true;
        let bstroke = Stroke { width: if detailed { 1.25 } else { 0.9 }, ..Stroke::default() };
        pixmap.stroke_path(&path, &bp, &bstroke, Transform::identity(), None);
    }
}

fn build_surface_arc<F>(kind: SurfaceKind, z_vertex: f64, semi_d: f64, to_px: F) -> Option<tiny_skia::Path>
where
    F: Fn(f64, f64) -> (f32, f32),
{
    let steps = 40usize;
    let mut pb = PathBuilder::new();
    for k in 0..=steps {
        let y = -semi_d + 2.0 * semi_d * (k as f64 / steps as f64);
        let z = z_vertex + kind.sag(y.abs()).unwrap_or(0.0);
        let (px, py) = to_px(z, y);
        if k == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    pb.finish()
}

fn build_glass_polygon<F>(
    k0: SurfaceKind,
    z0: f64,
    r0: f64,
    k1: SurfaceKind,
    z1: f64,
    r1: f64,
    to_px: F,
) -> Option<tiny_skia::Path>
where
    F: Fn(f64, f64) -> (f32, f32),
{
    let steps = 40usize;
    let mut pb = PathBuilder::new();

    // Front face from -r0 to +r0.
    for k in 0..=steps {
        let y = -r0 + 2.0 * r0 * (k as f64 / steps as f64);
        let z = z0 + k0.sag(y.abs()).unwrap_or(0.0);
        let (px, py) = to_px(z, y);
        if k == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }

    // Rear face from +r1 down to -r1.
    for k in 0..=steps {
        let y = r1 - 2.0 * r1 * (k as f64 / steps as f64);
        let z = z1 + k1.sag(y.abs()).unwrap_or(0.0);
        let (px, py) = to_px(z, y);
        pb.line_to(px, py);
    }

    pb.close();
    pb.finish()
}

/// Renders a dark-themed polychromatic 7-wavelength PSF gallery contact sheet to PNG bytes.
///
/// For each f-stop in `f_stops`, renders a 5x5 grid:
/// - Columns: `h = 0%, 35%, 65%, 85%, 100%`
/// - Rows: `Front Strong`, `Front Mild`, `In-Focus`, `Back Mild`, `Back Strong`
///
/// Annotated with relative transmittance `%`, physical extent `±µm`, and lens summary.
pub fn render_psf_gallery_png(
    lens: &LensPrescription,
    focus_distance_m: f64,
    f_stops: &[f64],
) -> Result<Vec<u8>, OpticsError> {
    if f_stops.is_empty() {
        return Err(OpticsError::InvalidConfig("f_stops must contain at least one aperture".to_string()));
    }

    let fields = [0.0_f64, 0.35, 0.65, 0.85, 1.0];
    let max_d = recommended_max_defocus_diopters(lens, focus_distance_m);
    let defocus_specs: [(&str, f64); 5] = [
        ("FRONT STRONG", -max_d),
        ("FRONT MILD", -0.35 * max_d),
        ("IN-FOCUS", 0.0),
        ("BACK MILD", 0.35 * max_d),
        ("BACK STRONG", max_d),
    ];

    let psf_kernel = 55u32;
    let rays_per_wl = 6144usize;

    // Trace all (f_stop, row, col) slices in parallel.
    let jobs: Vec<(usize, usize, usize)> = (0..f_stops.len())
        .flat_map(|fi| (0..defocus_specs.len()).flat_map(move |ri| (0..fields.len()).map(move |ci| (fi, ri, ci))))
        .collect();

    let slices: Vec<PsfSlice> = jobs
        .par_iter()
        .map(|&(fi, ri, ci)| {
            trace_single_psf_diopters(
                lens,
                f_stops[fi],
                focus_distance_m,
                defocus_specs[ri].1,
                fields[ci],
                psf_kernel,
                rays_per_wl,
                SpectralTarget::LinearSrgb,
            )
        })
        .collect();

    // Layout geometry.
    let tile_px = 96u32;
    let cell_w = 112u32;
    let cell_h = 118u32;
    let gap = 8u32;
    let left_label_w = 96u32;
    let pad = 18u32;
    let top_banner_h = 50u32;
    let section_header_h = 34u32;
    let section_gap = 18u32;

    let cols = fields.len() as u32;
    let rows = defocus_specs.len() as u32;
    let section_h = section_header_h + rows * cell_h + (rows - 1) * gap;
    let width = pad * 2 + left_label_w + cols * cell_w + (cols - 1) * gap;
    let height = top_banner_h
        + pad
        + (f_stops.len() as u32) * section_h
        + (f_stops.len().saturating_sub(1) as u32) * section_gap
        + pad;

    let mut pixmap = Pixmap::new(width, height)
        .ok_or_else(|| OpticsError::Render(format!("failed to allocate {width}x{height}")))?;
    pixmap.fill(Color::from_rgba8(10, 13, 20, 255));

    // Top banner.
    let focus_lbl = if focus_distance_m.is_finite() { format!("{focus_distance_m:.1}m") } else { "INF".to_string() };
    let banner = format!("{}  ·  7-λ PSF GALLERY  (FOCUS {focus_lbl})", lens.full_name);
    let b_scale = if width_fits(&banner, 2, width - pad * 2) { 2 } else { 1 };
    draw_text(&mut pixmap, pad as i32, 12, &banner, b_scale, [236, 242, 255, 255]);

    let paraxial = lens.analyze_paraxial();
    let sub_full = format!(
        "EFL {:.2}mm · BFL {:.2}mm · {}E/{}G · {} BLADES · ±{:.2}D · {}",
        paraxial.efl_mm,
        paraxial.bfl_mm,
        lens.elements,
        lens.groups,
        lens.iris.blades,
        max_d,
        lens.character.swirl_note
    );
    let sub_short = format!(
        "EFL {:.2}mm · BFL {:.2}mm · {}E/{}G · {} BLADES · ±{:.2}D SPAN",
        paraxial.efl_mm, paraxial.bfl_mm, lens.elements, lens.groups, lens.iris.blades, max_d
    );
    let sub = if width_fits(&sub_full, 1, width - pad * 2) { &sub_full } else { &sub_short };
    draw_text(&mut pixmap, pad as i32, if b_scale == 2 { 31 } else { 25 }, sub, 1, [142, 162, 196, 255]);

    for (fi, &f_stop) in f_stops.iter().enumerate() {
        let sec_y = top_banner_h + pad + (fi as u32) * (section_h + section_gap);
        let eff_f = lens.effective_f_stop(f_stop);

        // Section divider & f-stop header.
        fill_rect_rgba(&mut pixmap, pad as i32, sec_y as i32, (width - 2 * pad) as i32, 1, [34, 46, 70, 255]);
        let f_lbl = format!("f/{eff_f:.1}");
        draw_text(&mut pixmap, pad as i32, (sec_y + 10) as i32, &f_lbl, 2, [245, 198, 82, 255]);

        // Field column headers.
        for (ci, &fh) in fields.iter().enumerate() {
            let cx = pad + left_label_w + (ci as u32) * (cell_w + gap);
            let h_lbl = format!("h={:.0}%", fh * 100.0);
            let tw = text_width(&h_lbl, 1);
            draw_text(
                &mut pixmap,
                (cx + (cell_w.saturating_sub(tw)) / 2) as i32,
                (sec_y + 14) as i32,
                &h_lbl,
                1,
                [168, 188, 222, 255],
            );
        }

        // Rows & cells.
        for (ri, &(row_label, _)) in defocus_specs.iter().enumerate() {
            let cy = sec_y + section_header_h + (ri as u32) * (cell_h + gap);
            let row_col = if ri == 2 { [245, 198, 82, 255] } else { [152, 172, 206, 255] };
            draw_text(&mut pixmap, pad as i32, (cy + cell_h / 2 - 4) as i32, row_label, 1, row_col);

            for ci in 0..fields.len() {
                let cx = pad + left_label_w + (ci as u32) * (cell_w + gap);
                let slice_idx = fi * (defocus_specs.len() * fields.len()) + ri * fields.len() + ci;
                let slice = &slices[slice_idx];

                // Cell frame & pure black PSF canvas.
                fill_rect_rgba(&mut pixmap, cx as i32, cy as i32, cell_w as i32, cell_h as i32, [20, 26, 39, 255]);
                let sx = cx + (cell_w - tile_px) / 2;
                let sy = cy + 12;
                fill_rect_rgba(&mut pixmap, sx as i32, sy as i32, tile_px as i32, tile_px as i32, [0, 0, 0, 255]);

                // Blit scalar-normalized gamma-encoded polychromatic PSF sprite (preserves LoCA tints!).
                blit_psf_tile(&mut pixmap, slice, sx, sy, tile_px);

                // Top-left transmittance % annotation.
                let t_lbl = format!("{:.0}%", slice.transmittance * 100.0);
                draw_text(&mut pixmap, (cx + 4) as i32, (cy + 3) as i32, &t_lbl, 1, [120, 208, 240, 255]);

                // Bottom-right physical half-extent annotation.
                let ext_um = slice.half_extent_mm * 1000.0;
                let ext_lbl = if ext_um >= 1000.0 {
                    format!("±{:.2}mm", slice.half_extent_mm)
                } else {
                    format!("±{:.0}µm", ext_um)
                };
                let ew = text_width(&ext_lbl, 1);
                draw_text(
                    &mut pixmap,
                    (cx + cell_w - ew - 4) as i32,
                    (cy + cell_h - 9) as i32,
                    &ext_lbl,
                    1,
                    [154, 170, 198, 255],
                );
            }
        }
    }

    encode_pixmap_png(&pixmap)
}

fn blit_psf_tile(pixmap: &mut Pixmap, slice: &PsfSlice, dst_x: u32, dst_y: u32, tile_px: u32) {
    let k = slice.kernel_size as usize;
    if k == 0 || slice.rgb.len() != k * k {
        return;
    }

    // Scalar peak across all channels preserves true polychromatic color balance (LoCA green/purple).
    let mut peak = 0.0_f32;
    for px in &slice.rgb {
        peak = peak.max(px[0]).max(px[1]).max(px[2]);
    }
    if peak <= 1e-12 {
        return;
    }

    // Mild display exposure gain (1.15x with soft shoulder) so subtle bokeh rings and fringes are legible.
    let inv_peak = 1.15 / peak;
    let pw = pixmap.width() as usize;
    let ph = pixmap.height() as usize;
    let data = pixmap.data_mut();

    for ty in 0..tile_px {
        // Flip v so row k-1 (+y radially outward) displays at the top of the sprite.
        let v = (1.0 - (ty as f32 + 0.5) / tile_px as f32) * (k as f32 - 1.0);
        let y0 = (v.floor() as usize).min(k - 1);
        let y1 = (y0 + 1).min(k - 1);
        let fy = v - y0 as f32;

        let py = (dst_y + ty) as usize;
        if py >= ph {
            continue;
        }

        for tx in 0..tile_px {
            let u = ((tx as f32 + 0.5) / tile_px as f32) * (k as f32 - 1.0);
            let x0 = (u.floor() as usize).min(k - 1);
            let x1 = (x0 + 1).min(k - 1);
            let fx = u - x0 as f32;

            let p00 = slice.rgb[y0 * k + x0];
            let p10 = slice.rgb[y0 * k + x1];
            let p01 = slice.rgb[y1 * k + x0];
            let p11 = slice.rgb[y1 * k + x1];

            let mut out_u8 = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] * (1.0 - fx) + p10[c] * fx;
                let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                let lin = ((top * (1.0 - fy) + bot * fy) * inv_peak).max(0.0);
                // Smooth filmic rolloff above 0.9 to preserve hue without harsh channel clipping.
                let mapped = lin / (1.0 + 0.15 * lin);
                let srgb = linear_to_srgb(mapped.min(1.0));
                out_u8[c] = (srgb * 255.0 + 0.5) as u8;
            }

            let px = (dst_x + tx) as usize;
            if px < pw {
                let idx = (py * pw + px) * 4;
                data[idx] = out_u8[0];
                data[idx + 1] = out_u8[1];
                data[idx + 2] = out_u8[2];
                data[idx + 3] = 255;
            }
        }
    }
}

#[inline]
fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn fill_rect_rgba(pixmap: &mut Pixmap, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(pw);
    let y1 = (y + h).min(ph);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let data = pixmap.data_mut();
    let a = rgba[3] as f32 / 255.0;
    let pr = (rgba[0] as f32 * a + 0.5) as u8;
    let pg = (rgba[1] as f32 * a + 0.5) as u8;
    let pb = (rgba[2] as f32 * a + 0.5) as u8;
    for py in y0..y1 {
        let row = (py as usize) * (pw as usize) * 4;
        for px in x0..x1 {
            let idx = row + (px as usize) * 4;
            data[idx] = pr;
            data[idx + 1] = pg;
            data[idx + 2] = pb;
            data[idx + 3] = rgba[3];
        }
    }
}

fn width_fits(text: &str, scale: u32, max_w: u32) -> bool {
    text_width(text, scale) <= max_w
}

fn text_width(text: &str, scale: u32) -> u32 {
    let count = text.chars().count() as u32;
    if count == 0 { 0 } else { (count * 6 - 1) * scale }
}

fn draw_text(pixmap: &mut Pixmap, x: i32, y: i32, text: &str, scale: u32, rgba: [u8; 4]) {
    let s = scale.max(1) as i32;
    let mut cx = x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch);
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5 {
                if (bits >> (4 - col_idx)) & 1 != 0 {
                    fill_rect_rgba(pixmap, cx + col_idx * s, y + (row_idx as i32) * s, s, s, rgba);
                }
            }
        }
        cx += 6 * s;
    }
}

/// Crisp built-in 5x7 pixel font supporting uppercase/lowercase ASCII and optical symbols (`·`, `µ`, `±`, `λ`).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],

        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],

        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],

        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
        '±' => [0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x1F],
        'µ' => [0x00, 0x11, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'λ' => [0x10, 0x08, 0x04, 0x0A, 0x0A, 0x11, 0x11],
        '×' => [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
        'ö' => [0x0A, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'Ö' => [0x0A, 0x0E, 0x11, 0x11, 0x11, 0x11, 0x0E],
        '°' => [0x06, 0x09, 0x06, 0x00, 0x00, 0x00, 0x00],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        ' ' => [0x00; 7],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{einstein_grav_50, kerr_spin_50, reissner_charged_50, singulux_50};

    #[test]
    fn black_hole_metrics_and_singulux_40bh_render_distinct_valid_2d_diagrams_and_mini_cards() {
        let schw = einstein_grav_50();
        let kerr = kerr_spin_50();
        let rn = reissner_charged_50();
        let singulux = singulux_50();

        let mut kn = einstein_grav_50();
        for s in &mut kn.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                *f = OpticalField::kerr_newman_black_hole(1.8, 3.5, 0.72, 0.68, 22.0);
            }
        }

        let mut kerr_retro = kerr.clone();
        for s in &mut kerr_retro.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                *f = OpticalField::kerr_black_hole(1.8, 3.5, -0.95, 25.0);
            }
        }

        let cases = [
            ("schwarzschild", &schw),
            ("kerr", &kerr),
            ("kerr_retro", &kerr_retro),
            ("reissner", &rn),
            ("kerr_newman", &kn),
            ("singulux_40bh", &singulux),
        ];

        let mut full_pngs: Vec<(&str, Vec<u8>)> = Vec::with_capacity(cases.len());
        let mut mini_rgbas: Vec<(&str, Vec<u8>)> = Vec::with_capacity(cases.len());

        for (label, lens) in cases {
            let png = render_ray_diagram_png(lens, lens.max_aperture, 640, 340).expect("render 2D BH PNG");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{label} 2D PNG header invalid");

            let mini = render_mini_optics_card_rgba(lens, lens.max_aperture, 220, 110);
            assert_eq!(mini.len(), 220 * 110 * 4, "{label} mini card RGBA length mismatch");

            full_pngs.push((label, png));
            mini_rgbas.push((label, mini));
        }

        for i in 0..cases.len() {
            for j in (i + 1)..cases.len() {
                assert_ne!(
                    full_pngs[i].1, full_pngs[j].1,
                    "2D full diagrams for '{}' and '{}' must differ",
                    full_pngs[i].0, full_pngs[j].0
                );
                assert_ne!(
                    mini_rgbas[i].1, mini_rgbas[j].1,
                    "2D mini cards for '{}' and '{}' must differ",
                    mini_rgbas[i].0, mini_rgbas[j].0
                );
            }
        }
    }
}
