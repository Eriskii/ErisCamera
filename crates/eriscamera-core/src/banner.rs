//! Museum-grade, Leica/Zeiss-inspired **Top Black Lens Banner** compositor for ErisCamera.
//!
//! Composites a deep matte obsidian gallery header strip (`#08090C`) containing:
//! - Left side: precision accent tick, razor-sharp anti-aliased lens title & optical subtitle,
//!   and an optional subtle brand/tier micro-pill (`ZEISS`, `LEICA`, `LAB`, `CUSTOM`, `NATIVE`).
//! - Right side: 1:1 blitted 2D optical cross-section slice and 3D isometric lens schematic
//!   separated by a delicate vertical hairline.
//!
//! Uses native macOS CoreText / CoreGraphics (`SF Pro Display`) when compiled for `target_os = "macos"`
//! with zero extra Cargo dependencies, and falls back seamlessly to a pure-Rust analytical SDF
//! anti-aliased geometric vector stroke font on all other platforms.

use eriscamera_image::{ColorSpace, LinearRgbImage, linear_srgb_to_linear_p3, srgb_to_linear_channel};
use eriscamera_optics::{
    LensPrescription, SurfaceKind, estimate_lens_mass, render_lens_3d_iso_rgba, render_mini_optics_card_rgba_with_bg,
};
use rayon::prelude::*;

/// Deep matte obsidian black background matching ErisCamera's darkroom gallery aesthetic (`#08090C`).
pub const BANNER_BG_RGBA: [u8; 4] = [8, 9, 12, 255];

const TITLE_COLOR: [u8; 4] = [244, 246, 250, 255]; // #F4F6FA
const SUBTITLE_COLOR: [u8; 4] = [152, 164, 184, 255]; // #98A4B8
const BOTTOM_HAIRLINE_RGBA: [u8; 4] = [255, 255, 255, 22];
const VERT_DIVIDER_RGBA: [u8; 4] = [255, 255, 255, 28];
const PLATE_BORDER_RGBA: [u8; 4] = [255, 255, 255, 18];

const ACCENT_CLASSIC_RGBA: [u8; 4] = [229, 90, 43, 255]; // #E55A2B Leica signal orange
const ACCENT_LAB_RGBA: [u8; 4] = [178, 122, 255, 255]; // #B27AFF Optical Lab violet
const ACCENT_CUSTOM_RGBA: [u8; 4] = [56, 204, 232, 255]; // #38CCE8 Custom lens cyan
const ACCENT_NATIVE_RGBA: [u8; 4] = [172, 182, 198, 255]; // #ACB6C6 Minimal silver

/// Typography and metadata specification for the top black lens banner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BannerSpec {
    /// Primary lens title (e.g. `"Carl Zeiss Planar T* 50mm f/1.4"` or `"Native · Bypass"`).
    pub title: String,
    /// Technical optical summary line (e.g. `"f/1.4 · 50mm · 7E/6G · Focus 1.25 m"`).
    pub subtitle: String,
    /// Optional subtle uppercase brand or tier pill (e.g. `"ZEISS"`, `"LEICA"`, `"LAB"`, `"CUSTOM"`).
    pub badge: Option<String>,
}

impl BannerSpec {
    /// Builds a formatted gallery [`BannerSpec`] directly from the active lens prescription,
    /// current aperture f-stop, and focus distance in meters.
    pub fn from_lens(lens: Option<&LensPrescription>, f_stop: f32, focus_distance_m: f32) -> Self {
        let Some(lens) = lens else {
            return Self {
                title: "Native · Bypass".to_string(),
                subtitle: "Original Optical Capture · No Emulation".to_string(),
                badge: Some("NATIVE".to_string()),
            };
        };

        let f_str = if f_stop < 1.0 { format!("f/{f_stop:.2}") } else { format!("f/{f_stop:.1}") };
        let fl_str = format!("{:.0}mm", lens.nominal_focal_mm);

        let bh_count =
            lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(f) if f.kind.is_black_hole())).count();
        let field_count = lens.surfaces.iter().filter(|s| matches!(s.kind, SurfaceKind::Field(_))).count();
        let mass = estimate_lens_mass(lens);

        let bh_tag = if bh_count > 0 {
            let has_spin = mass.max_spin_dimensionless.abs() > 1e-3;
            let has_charge = mass.max_charge_dimensionless > 1e-3;
            if has_spin && has_charge {
                Some(format!("KN a*={:+.2} q={:.2}", mass.max_spin_dimensionless, mass.max_charge_dimensionless))
            } else if has_spin {
                Some(format!("Kerr a*={:+.2}", mass.max_spin_dimensionless))
            } else if has_charge {
                Some(format!("RN q={:.2}", mass.max_charge_dimensionless))
            } else {
                None
            }
        } else {
            None
        };

        let construction = if lens.elements == 0 && bh_count > 0 {
            let base = if bh_count == 1 { "1 Black Hole".to_string() } else { format!("{bh_count} Black Holes") };
            match &bh_tag {
                Some(tag) => format!("{base} · {tag}"),
                None => base,
            }
        } else if lens.elements == 0 && field_count > 0 {
            if field_count == 1 { "1 Optical Field".to_string() } else { format!("{field_count} Optical Fields") }
        } else if let Some(tag) = &bh_tag {
            format!("{}E/{}G · {tag}", lens.elements, lens.groups)
        } else if field_count > 0 {
            format!("{}E/{}G · {}F", lens.elements, lens.groups, field_count)
        } else if lens.has_thoriated_glass() {
            format!("{}E/{}G · ThO₂", lens.elements, lens.groups)
        } else {
            format!("{}E/{}G", lens.elements, lens.groups)
        };

        let focus_str = if !focus_distance_m.is_finite() || focus_distance_m >= 50.0 {
            "Focus ∞".to_string()
        } else {
            format!("Focus {focus_distance_m:.2} m")
        };

        let weight_compact = mass.format_compact();
        let weight_str = if bh_tag.is_some() {
            weight_compact.split(" · ").next().unwrap_or(&weight_compact)
        } else {
            weight_compact.as_str()
        };
        let brand_trimmed = lens.brand.trim();
        let badge = if brand_trimmed.is_empty() { None } else { Some(brand_trimmed.to_uppercase()) };

        Self {
            title: lens.full_name.clone(),
            subtitle: format!("{f_str} · {fl_str} · {construction} · {weight_str} · {focus_str}"),
            badge,
        }
    }
}

/// Renders a complete top black lens banner (typography on left + 1:1 2D cross-section slice and
/// 3D isometric lens render on right) at `img_width × recommended_banner_height(img_width, img_height)`.
///
/// Returns `(banner_height, straight_rgba8_bytes)`.
pub fn render_lens_banner_rgba8(
    lens: Option<&LensPrescription>,
    f_stop: f32,
    focus_distance_m: f32,
    img_width: u32,
    img_height: u32,
) -> (u32, Vec<u8>) {
    render_lens_and_film_banner_rgba8(lens, None, f_stop, focus_distance_m, img_width, img_height)
}

/// Renders a complete top black lens + optional film stock banner at
/// `img_width × recommended_banner_height(img_width, img_height)`.
pub fn render_lens_and_film_banner_rgba8(
    lens: Option<&LensPrescription>,
    film_note: Option<&str>,
    f_stop: f32,
    focus_distance_m: f32,
    img_width: u32,
    img_height: u32,
) -> (u32, Vec<u8>) {
    let banner_h = recommended_banner_height(img_width, img_height);
    let mut spec = BannerSpec::from_lens(lens, f_stop, focus_distance_m);
    if let Some(film) = film_note.filter(|s| !s.trim().is_empty()) {
        spec.subtitle = format!("{} · {film}", spec.subtitle);
    }
    let ((w_2d, h_2d), (w_3d, h_3d)) = banner_diagram_sizes(img_width, banner_h);

    let (slice_2d, iso_3d) = if let Some(l) = lens {
        let s2 = render_mini_optics_card_rgba_with_bg(l, f64::from(f_stop), w_2d, h_2d, BANNER_BG_RGBA);
        let s3 = render_lens_3d_iso_rgba(l, f64::from(f_stop), w_3d, h_3d, BANNER_BG_RGBA);
        (Some(s2), Some(s3))
    } else {
        (None, None)
    };

    let rgba = compose_lens_banner_rgba8(
        img_width,
        banner_h,
        &spec,
        slice_2d.as_deref().map(|b| (b, w_2d, h_2d)),
        iso_3d.as_deref().map(|b| (b, w_3d, h_3d)),
    );
    (banner_h, rgba)
}

/// Computes the proportional, gallery-balanced top banner height (always an even integer in `[76, 520]`)
/// for a photo of dimensions `img_width × img_height`.
///
/// Reference sizes:
/// - `1200×800` -> `106 px`
/// - `1600×1066` -> `140 px`
/// - `4000×3000` -> `352 px`
/// - `3000×4000` -> `264 px`
pub fn recommended_banner_height(img_width: u32, img_height: u32) -> u32 {
    let raw = (img_width as f32 * 0.088).round() as u32;
    let max_h = ((img_height as f32 * 0.22).round() as u32).clamp(76, 520);
    let clamped = raw.clamp(76, max_h);
    (clamped & !1).max(76)
}

#[derive(Debug, Clone, Copy)]
struct BannerLayout {
    pad_x: u32,
    pad_y: u32,
    diag_h: u32,
    diag_gap: u32,
    w_2d: u32,
    w_3d: u32,
}

fn compute_banner_layout(img_width: u32, banner_h: u32) -> BannerLayout {
    let pad_y = (banner_h as f32 * 0.08).round().max(4.0) as u32;
    let pad_x = (banner_h as f32 * 0.22).round().max(12.0) as u32;
    let diag_h = banner_h.saturating_sub(2 * pad_y).max(16);
    let diag_gap = (banner_h as f32 * 0.14).round().clamp(10.0, 44.0) as u32;

    let ideal_2d = (diag_h as f32 * 2.0).round().max(16.0);
    let ideal_3d = (diag_h as f32 * 1.55).round().max(16.0);

    let max_group_w = (img_width as f32 * 0.48).floor().max(32.0);
    let avail_w = (max_group_w - diag_gap as f32).max(32.0);
    let ideal_sum = ideal_2d + ideal_3d;
    let scale = if ideal_sum > avail_w { avail_w / ideal_sum } else { 1.0 };

    let w_2d = (ideal_2d * scale).round().max(16.0) as u32;
    let w_3d = (ideal_3d * scale).round().max(16.0) as u32;

    BannerLayout { pad_x, pad_y, diag_h, diag_gap, w_2d, w_3d }
}

/// Returns the exact pixel dimensions `((w_2d, h_2d), (w_3d, h_3d))` for the 2D optical cross-section
/// slice and 3D isometric lens schematic inside a banner of size `img_width × banner_h`.
///
/// Callers should render both diagrams at these exact dimensions for 1:1 zero-blur blitting.
pub fn banner_diagram_sizes(img_width: u32, banner_h: u32) -> ((u32, u32), (u32, u32)) {
    let layout = compute_banner_layout(img_width, banner_h);
    ((layout.w_2d, layout.diag_h), (layout.w_3d, layout.diag_h))
}

/// Composites a complete straight RGBA8 top black lens banner of size `width × banner_h`.
///
/// - `slice_2d_rgba`: optional `(rgba8_bytes, src_w, src_h)` for the 2D optical cross-section.
/// - `iso_3d_rgba`: optional `(rgba8_bytes, src_w, src_h)` for the 3D isometric lens render.
pub fn compose_lens_banner_rgba8(
    width: u32,
    banner_h: u32,
    spec: &BannerSpec,
    slice_2d_rgba: Option<(&[u8], u32, u32)>,
    iso_3d_rgba: Option<(&[u8], u32, u32)>,
) -> Vec<u8> {
    if width == 0 || banner_h == 0 {
        return Vec::new();
    }

    let w = width as usize;
    let h = banner_h as usize;
    let mut canvas = vec![0u8; w * h * 4];
    for px in canvas.as_chunks_mut::<4>().0 {
        *px = BANNER_BG_RGBA;
    }

    let layout = compute_banner_layout(width, banner_h);
    let accent = accent_color_for_badge(spec.badge.as_deref());

    // 1. Subtle bottom separator hairline between banner and photo.
    let hairline_h = (banner_h / 120).max(1).min(banner_h);
    fill_rect_blend(&mut canvas, width, banner_h, 0, banner_h - hairline_h, width, hairline_h, BOTTOM_HAIRLINE_RGBA);

    // 2. Right-side 2D slice & 3D isometric optical diagram plates.
    let valid_2d =
        slice_2d_rgba.filter(|(b, sw, sh)| *sw > 0 && *sh > 0 && b.len() >= (*sw as usize) * (*sh as usize) * 4);
    let valid_3d =
        iso_3d_rgba.filter(|(b, sw, sh)| *sw > 0 && *sh > 0 && b.len() >= (*sw as usize) * (*sh as usize) * 4);

    let plate_radius = (layout.diag_h as f32 * 0.075).clamp(3.0, 12.0);
    let plate_border_w = (banner_h as f32 / 140.0).clamp(1.0, 2.0);

    let right_edge = width.saturating_sub(layout.pad_x);
    let diagram_left_x = match (valid_2d, valid_3d) {
        (Some(d2), Some(d3)) => {
            let x_3d = right_edge.saturating_sub(layout.w_3d);
            let x_2d = x_3d.saturating_sub(layout.diag_gap + layout.w_2d);
            blit_diagram_plate(
                &mut canvas,
                width,
                banner_h,
                d2,
                x_2d,
                layout.pad_y,
                layout.w_2d,
                layout.diag_h,
                plate_radius,
                plate_border_w,
            );
            blit_diagram_plate(
                &mut canvas,
                width,
                banner_h,
                d3,
                x_3d,
                layout.pad_y,
                layout.w_3d,
                layout.diag_h,
                plate_radius,
                plate_border_w,
            );

            // Delicate vertical divider hairline spanning 20%..80% height between 2D and 3D plates.
            let div_w = (banner_h / 120).max(1);
            let div_x = x_2d + layout.w_2d + layout.diag_gap.saturating_sub(div_w) / 2;
            let div_y0 = (banner_h as f32 * 0.20).round() as u32;
            let div_y1 = (banner_h as f32 * 0.80).round() as u32;
            if div_y1 > div_y0 {
                fill_rect_blend(&mut canvas, width, banner_h, div_x, div_y0, div_w, div_y1 - div_y0, VERT_DIVIDER_RGBA);
            }
            x_2d
        }
        (Some(d2), None) => {
            let x_2d = right_edge.saturating_sub(layout.w_2d);
            blit_diagram_plate(
                &mut canvas,
                width,
                banner_h,
                d2,
                x_2d,
                layout.pad_y,
                layout.w_2d,
                layout.diag_h,
                plate_radius,
                plate_border_w,
            );
            x_2d
        }
        (None, Some(d3)) => {
            let x_3d = right_edge.saturating_sub(layout.w_3d);
            blit_diagram_plate(
                &mut canvas,
                width,
                banner_h,
                d3,
                x_3d,
                layout.pad_y,
                layout.w_3d,
                layout.diag_h,
                plate_radius,
                plate_border_w,
            );
            x_3d
        }
        (None, None) => right_edge,
    };

    // 3. Left vertical accent tick bar (sleek rounded signal-orange / violet / cyan gallery marker).
    let bar_w = (banner_h as f32 * 0.024).clamp(2.0, 7.0);
    let bar_x = layout.pad_x as f32;
    let bar_y0 = banner_h as f32 * 0.22;
    let bar_y1 = banner_h as f32 * 0.78;
    draw_rounded_rect_aa(
        &mut canvas,
        width,
        banner_h,
        bar_x,
        bar_y0,
        bar_w,
        (bar_y1 - bar_y0).max(4.0),
        bar_w * 0.5,
        accent,
        None,
        0.0,
    );

    // 4. Left typography block: Title + optional inline badge pill + Subtitle.
    let text_x = (bar_x + bar_w + (banner_h as f32 * 0.14).max(10.0)).round();
    let text_right_guard = (banner_h as f32 * 0.22).max(14.0);
    let max_text_w = ((diagram_left_x as f32) - text_x - text_right_guard).max(32.0);

    let title_base_px = (banner_h as f32 * 0.30).clamp(15.0, 120.0);
    let title_min_px = (banner_h as f32 * 0.15).clamp(11.0, title_base_px);
    let sub_base_px = (banner_h as f32 * 0.18).clamp(11.0, 74.0);
    let sub_min_px = (banner_h as f32 * 0.11).clamp(9.0, sub_base_px);

    let badge_text = spec.badge.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_uppercase);
    let has_sub = !spec.subtitle.trim().is_empty() || badge_text.is_some();

    // Vertical baseline geometry (top-down coordinates) centered harmoniously within the banner.
    let row_gap = banner_h as f32 * 0.11;
    let (title_center_y, sub_center_y) = if has_sub {
        let total_h = title_base_px * 0.92 + row_gap + sub_base_px * 1.05;
        let top_y = ((banner_h as f32 - total_h) * 0.5).max(layout.pad_y as f32);
        let tc = top_y + title_base_px * 0.46;
        let sc = top_y + title_base_px * 0.92 + row_gap + sub_base_px * 0.52;
        (tc, sc)
    } else {
        (banner_h as f32 * 0.5, banner_h as f32 * 0.5)
    };

    // Draw optional inline badge pill at the start of the subtitle row and measure horizontal offset.
    let mut sub_start_x = text_x;
    let badge_draw_info: Option<(String, f32, f32, f32, [u8; 4])> = if let Some(ref badge) = badge_text {
        let badge_font_px = (sub_base_px * 0.72).clamp(9.5, 48.0);
        let measured_w = measure_text_width(badge, badge_font_px, true);
        let pill_pad_x = (badge_font_px * 0.56).max(6.0);
        let pill_h = (sub_base_px * 1.24).clamp(15.0, banner_h as f32 * 0.28);
        let pill_w = (measured_w + 2.0 * pill_pad_x).min(max_text_w * 0.38);

        if pill_w >= 16.0 && pill_w < max_text_w * 0.65 {
            let pill_y = sub_center_y - pill_h * 0.5;
            let pill_fill = [accent[0], accent[1], accent[2], 32];
            let pill_stroke = [accent[0], accent[1], accent[2], 112];
            let border_w = (banner_h as f32 / 115.0).clamp(1.0, 2.2);
            draw_rounded_rect_aa(
                &mut canvas,
                width,
                banner_h,
                text_x,
                pill_y,
                pill_w,
                pill_h,
                pill_h * 0.28,
                pill_fill,
                Some(pill_stroke),
                border_w,
            );
            sub_start_x = text_x + pill_w + (banner_h as f32 * 0.11).max(8.0);
            // Bright tinted label inside pill for high legibility on deep obsidian.
            let pill_text_col = [
                ((u16::from(accent[0]) * 2 + 255) / 3) as u8,
                ((u16::from(accent[1]) * 2 + 255) / 3) as u8,
                ((u16::from(accent[2]) * 2 + 255) / 3) as u8,
                255,
            ];
            Some((
                badge.clone(),
                text_x + pill_pad_x,
                (pill_w - 2.0 * pill_pad_x).max(8.0),
                badge_font_px,
                pill_text_col,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let sub_max_w = ((diagram_left_x as f32) - sub_start_x - text_right_guard).max(24.0);
    let text_clip_w = diagram_left_x.min(width);

    let mut runs = Vec::with_capacity(3);
    if !spec.title.trim().is_empty() {
        runs.push(TextRun {
            text: spec.title.trim(),
            x: text_x,
            center_y: title_center_y,
            max_width: max_text_w,
            base_px: title_base_px,
            min_px: title_min_px,
            bold: true,
            color: TITLE_COLOR,
        });
    }
    if let Some((ref badge_str, bx, bw, bpx, bcol)) = badge_draw_info {
        runs.push(TextRun {
            text: badge_str.as_str(),
            x: bx,
            center_y: sub_center_y,
            max_width: bw,
            base_px: bpx,
            min_px: (bpx * 0.7).max(8.0),
            bold: true,
            color: bcol,
        });
    }
    if !spec.subtitle.trim().is_empty() {
        runs.push(TextRun {
            text: spec.subtitle.trim(),
            x: sub_start_x,
            center_y: sub_center_y,
            max_width: sub_max_w,
            base_px: sub_base_px,
            min_px: sub_min_px,
            bold: false,
            color: SUBTITLE_COLOR,
        });
    }

    render_text_runs(&mut canvas, width, banner_h, text_clip_w, &runs);
    canvas
}

/// Prepends an RGBA8 banner buffer (`width × banner_h`) directly above an RGBA8 photo (`width × photo_h`).
pub fn prepend_banner_rgba8(
    banner_rgba8: &[u8],
    banner_h: u32,
    photo_rgba8: &[u8],
    width: u32,
    photo_h: u32,
) -> Vec<u8> {
    if width == 0 {
        return Vec::new();
    }
    let banner_bytes = (width as usize) * (banner_h as usize) * 4;
    let photo_bytes = (width as usize) * (photo_h as usize) * 4;
    let mut out = vec![0u8; banner_bytes + photo_bytes];

    let copy_banner = banner_bytes.min(banner_rgba8.len());
    out[..copy_banner].copy_from_slice(&banner_rgba8[..copy_banner]);

    let copy_photo = photo_bytes.min(photo_rgba8.len());
    out[banner_bytes..(banner_bytes + copy_photo)].copy_from_slice(&photo_rgba8[..copy_photo]);

    out
}

/// Converts an sRGB RGBA8 top lens banner (`photo.width × banner_h`) into linear light matching
/// `photo.color_space` (`LinearSrgb` or `LinearDisplayP3`) and prepends it cleanly above `photo`
/// for 16-bit PNG / TIFF exports.
pub fn prepend_banner_linear(banner_rgba8: &[u8], banner_h: u32, photo: &LinearRgbImage) -> LinearRgbImage {
    if banner_h == 0 || photo.width == 0 {
        return photo.clone();
    }
    let w = photo.width as usize;
    let bh = banner_h as usize;
    let banner_px_count = w * bh;
    let total_px = banner_px_count + photo.pixels.len();
    let mut out = vec![[0.0_f32; 3]; total_px];

    let target_cs = photo.color_space;
    let available_px = (banner_rgba8.len() / 4).min(banner_px_count);
    let src_bytes = &banner_rgba8[..(available_px * 4)];

    out[..available_px].par_iter_mut().enumerate().for_each(|(i, dst)| {
        let base = i * 4;
        let lin_srgb = [
            srgb_to_linear_channel(f32::from(src_bytes[base]) / 255.0),
            srgb_to_linear_channel(f32::from(src_bytes[base + 1]) / 255.0),
            srgb_to_linear_channel(f32::from(src_bytes[base + 2]) / 255.0),
        ];
        *dst = match target_cs {
            ColorSpace::LinearSrgb => lin_srgb,
            ColorSpace::LinearDisplayP3 => linear_srgb_to_linear_p3(lin_srgb),
        };
    });

    out[banner_px_count..].copy_from_slice(&photo.pixels);
    LinearRgbImage::from_pixels(photo.width, banner_h + photo.height, out, photo.color_space)
}

// ---------------------------------------------------------------------------
// Internal Drawing & Blitting Helpers
// ---------------------------------------------------------------------------

fn accent_color_for_badge(badge: Option<&str>) -> [u8; 4] {
    match badge.map(str::trim).map(str::to_ascii_uppercase).as_deref() {
        Some("LAB" | "EXOTIC" | "RELATIVISTIC" | "OPTICAL LAB") => ACCENT_LAB_RGBA,
        Some("CUSTOM") => ACCENT_CUSTOM_RGBA,
        Some("NATIVE" | "BYPASS") => ACCENT_NATIVE_RGBA,
        _ => ACCENT_CLASSIC_RGBA,
    }
}

#[inline]
fn blend_pixel_straight(dst: &mut [u8], src: [u8; 4]) {
    let a = src[3];
    if a == 0 {
        return;
    }
    if a == 255 {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = 255;
        return;
    }
    let a16 = u16::from(a);
    let inv = 255 - a16;
    dst[0] = ((u16::from(src[0]) * a16 + u16::from(dst[0]) * inv + 127) / 255) as u8;
    dst[1] = ((u16::from(src[1]) * a16 + u16::from(dst[1]) * inv + 127) / 255) as u8;
    dst[2] = ((u16::from(src[2]) * a16 + u16::from(dst[2]) * inv + 127) / 255) as u8;
    dst[3] = 255;
}

#[inline]
fn blend_pixel_premul(dst: &mut [u8], src_premul: [u8; 4]) {
    let sa = src_premul[3];
    if sa == 0 {
        return;
    }
    if sa == 255 {
        dst[0] = src_premul[0];
        dst[1] = src_premul[1];
        dst[2] = src_premul[2];
        dst[3] = 255;
        return;
    }
    let inv = 255 - u16::from(sa);
    dst[0] = (u16::from(src_premul[0]) + (u16::from(dst[0]) * inv + 127) / 255).min(255) as u8;
    dst[1] = (u16::from(src_premul[1]) + (u16::from(dst[1]) * inv + 127) / 255).min(255) as u8;
    dst[2] = (u16::from(src_premul[2]) + (u16::from(dst[2]) * inv + 127) / 255).min(255) as u8;
    dst[3] = 255;
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_blend(canvas: &mut [u8], cw: u32, ch: u32, x: u32, y: u32, w: u32, h: u32, rgba: [u8; 4]) {
    let x1 = x.saturating_add(w).min(cw);
    let y1 = y.saturating_add(h).min(ch);
    for py in y..y1 {
        let row = (py as usize) * (cw as usize) * 4;
        for px in x..x1 {
            let idx = row + (px as usize) * 4;
            blend_pixel_straight(&mut canvas[idx..(idx + 4)], rgba);
        }
    }
}

/// Signed distance to an axis-aligned rounded rectangle centered at `(cx, cy)` with half-extents `(hx, hy)`.
#[inline]
fn rounded_rect_sdf(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let r = r.min(hx).min(hy).max(0.0);
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let out_x = qx.max(0.0);
    let out_y = qy.max(0.0);
    (out_x * out_x + out_y * out_y).sqrt() + qx.max(qy).min(0.0) - r
}

#[allow(clippy::too_many_arguments)]
fn draw_rounded_rect_aa(
    canvas: &mut [u8],
    cw: u32,
    ch: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    fill: [u8; 4],
    stroke: Option<[u8; 4]>,
    stroke_w: f32,
) {
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let hx = w * 0.5;
    let hy = h * 0.5;
    let x0 = (x.floor() as i32 - 2).max(0) as u32;
    let y0 = (y.floor() as i32 - 2).max(0) as u32;
    let x1 = ((x + w).ceil() as i32 + 2).clamp(0, cw as i32) as u32;
    let y1 = ((y + h).ceil() as i32 + 2).clamp(0, ch as i32) as u32;

    for py in y0..y1 {
        let row = (py as usize) * (cw as usize) * 4;
        let fy = py as f32 + 0.5;
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let sd = rounded_rect_sdf(fx, fy, cx, cy, hx, hy, radius);
            let idx = row + (px as usize) * 4;

            if fill[3] > 0 {
                let cov = (0.5 - sd).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let a = ((f32::from(fill[3]) * cov).round() as u8).min(fill[3]);
                    blend_pixel_straight(&mut canvas[idx..(idx + 4)], [fill[0], fill[1], fill[2], a]);
                }
            }
            if let Some(sc) = stroke
                && sc[3] > 0
                && stroke_w > 0.0
            {
                let dist_to_edge = (sd + stroke_w * 0.5).abs() - stroke_w * 0.5;
                let cov = (0.5 - dist_to_edge).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let a = ((f32::from(sc[3]) * cov).round() as u8).min(sc[3]);
                    blend_pixel_straight(&mut canvas[idx..(idx + 4)], [sc[0], sc[1], sc[2], a]);
                }
            }
        }
    }
}

/// Blits a straight RGBA8 diagram plate into `(dst_x, dst_y, dst_w, dst_h)` with exact 1:1 copying
/// when source dimensions match, crisp bilinear resampling otherwise, anti-aliased rounded corner
/// masking, and a delicate museum schematic hairline frame.
#[allow(clippy::too_many_arguments)]
fn blit_diagram_plate(
    canvas: &mut [u8],
    cw: u32,
    ch: u32,
    src: (&[u8], u32, u32),
    dst_x: u32,
    dst_y: u32,
    dst_w: u32,
    dst_h: u32,
    radius: f32,
    border_w: f32,
) {
    let (src_bytes, src_w, src_h) = src;
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return;
    }

    let exact_1to1 = src_w == dst_w && src_h == dst_h;
    let cx = dst_x as f32 + dst_w as f32 * 0.5;
    let cy = dst_y as f32 + dst_h as f32 * 0.5;
    let hx = dst_w as f32 * 0.5;
    let hy = dst_h as f32 * 0.5;

    let x_end = dst_x.saturating_add(dst_w).min(cw);
    let y_end = dst_y.saturating_add(dst_h).min(ch);

    for py in dst_y..y_end {
        let ly = py - dst_y;
        let fy = py as f32 + 0.5;
        let dst_row = (py as usize) * (cw as usize) * 4;

        for px in dst_x..x_end {
            let lx = px - dst_x;
            let fx = px as f32 + 0.5;
            let sd = rounded_rect_sdf(fx, fy, cx, cy, hx, hy, radius);
            let mask_cov = (0.5 - sd).clamp(0.0, 1.0);
            if mask_cov <= 0.0 {
                continue;
            }

            let sample = if exact_1to1 {
                let s_idx = ((ly as usize) * (src_w as usize) + (lx as usize)) * 4;
                [src_bytes[s_idx], src_bytes[s_idx + 1], src_bytes[s_idx + 2], src_bytes[s_idx + 3]]
            } else {
                sample_rgba8_bilinear(
                    src_bytes,
                    src_w,
                    src_h,
                    (lx as f32 + 0.5) / dst_w as f32,
                    (ly as f32 + 0.5) / dst_h as f32,
                )
            };

            let eff_a = ((f32::from(sample[3]) * mask_cov).round() as u8).min(sample[3]);
            let d_idx = dst_row + (px as usize) * 4;
            blend_pixel_straight(&mut canvas[d_idx..(d_idx + 4)], [sample[0], sample[1], sample[2], eff_a]);
        }
    }

    // Subtle schematic frame hairline around the plate.
    draw_rounded_rect_aa(
        canvas,
        cw,
        ch,
        dst_x as f32,
        dst_y as f32,
        dst_w as f32,
        dst_h as f32,
        radius,
        [0, 0, 0, 0],
        Some(PLATE_BORDER_RGBA),
        border_w,
    );
}

fn sample_rgba8_bilinear(src: &[u8], sw: u32, sh: u32, u: f32, v: f32) -> [u8; 4] {
    let fx = (u * sw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
    let fy = (v * sh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(sw - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let get = |x: u32, y: u32| -> [f32; 4] {
        let i = ((y as usize) * (sw as usize) + (x as usize)) * 4;
        [f32::from(src[i]), f32::from(src[i + 1]), f32::from(src[i + 2]), f32::from(src[i + 3])]
    };

    let c00 = get(x0, y0);
    let c10 = get(x1, y0);
    let c01 = get(x0, y1);
    let c11 = get(x1, y1);

    let mut out = [0u8; 4];
    for ch in 0..4 {
        let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
        let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
        out[ch] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
    }
    out
}

// ---------------------------------------------------------------------------
// Typography Engine: Native macOS CoreText (SF Pro Display) + Pure-Rust SDF Fallback
// ---------------------------------------------------------------------------

struct TextRun<'a> {
    text: &'a str,
    x: f32,
    center_y: f32,
    max_width: f32,
    base_px: f32,
    min_px: f32,
    bold: bool,
    color: [u8; 4],
}

fn measure_text_width(text: &str, font_px: f32, bold: bool) -> f32 {
    #[cfg(target_os = "macos")]
    {
        if let Some(w) = macos_coretext::measure_width(text, font_px, bold) {
            return w;
        }
    }
    vector_font::measure_width(text, font_px, bold)
}

fn render_text_runs(canvas: &mut [u8], canvas_w: u32, canvas_h: u32, clip_w: u32, runs: &[TextRun<'_>]) {
    if runs.is_empty() || clip_w == 0 || canvas_h == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if macos_coretext::render_runs(canvas, canvas_w, canvas_h, clip_w, runs) {
            return;
        }
    }
    vector_font::render_runs(canvas, canvas_w, canvas_h, clip_w, runs);
}

#[cfg(target_os = "macos")]
mod macos_coretext {
    use std::ffi::c_void;
    use std::ptr;

    use super::{TextRun, blend_pixel_premul};

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
    const K_CT_FONT_UI_FONT_SYSTEM: u32 = 2;
    const K_CT_FONT_UI_FONT_EMPHASIZED_SYSTEM: u32 = 3;

    #[repr(C)]
    struct CfDictCallBacks {
        _private: [u8; 0],
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFTypeDictionaryKeyCallBacks: CfDictCallBacks;
        static kCFTypeDictionaryValueCallBacks: CfDictCallBacks;

        fn CFRelease(cf: *const c_void);
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external_representation: u8,
        ) -> *const c_void;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const CfDictCallBacks,
            value_callbacks: *const CfDictCallBacks,
        ) -> *const c_void;
        fn CFAttributedStringCreate(
            alloc: *const c_void,
            str_ref: *const c_void,
            attributes: *const c_void,
        ) -> *const c_void;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        static kCGColorSpaceSRGB: *const c_void;

        fn CGColorSpaceCreateWithName(name: *const c_void) -> *const c_void;
        fn CGColorCreateSRGB(red: f64, green: f64, blue: f64, alpha: f64) -> *const c_void;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextSetAllowsAntialiasing(ctx: *const c_void, allows: bool);
        fn CGContextSetShouldAntialias(ctx: *const c_void, should: bool);
        fn CGContextSetShouldSmoothFonts(ctx: *const c_void, should: bool);
        fn CGContextSetAllowsFontSubpixelPositioning(ctx: *const c_void, allows: bool);
        fn CGContextSetShouldSubpixelPositionFonts(ctx: *const c_void, should: bool);
        fn CGContextSetTextPosition(ctx: *const c_void, x: f64, y: f64);
    }

    #[link(name = "CoreText", kind = "framework")]
    unsafe extern "C" {
        static kCTFontAttributeName: *const c_void;
        static kCTForegroundColorAttributeName: *const c_void;

        fn CTFontCreateUIFontForLanguage(ui_type: u32, size: f64, language: *const c_void) -> *const c_void;
        fn CTFontCreateWithName(name: *const c_void, size: f64, matrix: *const c_void) -> *const c_void;
        fn CTLineCreateWithAttributedString(attr_str: *const c_void) -> *const c_void;
        fn CTLineGetTypographicBounds(
            line: *const c_void,
            ascent: *mut f64,
            descent: *mut f64,
            leading: *mut f64,
        ) -> f64;
        fn CTLineDraw(line: *const c_void, ctx: *const c_void);
    }

    struct CfGuard(*const c_void);

    impl CfGuard {
        fn new(ptr: *const c_void) -> Option<Self> {
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }
    }

    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn cf_string(s: &str) -> Option<CfGuard> {
        let p =
            unsafe { CFStringCreateWithBytes(ptr::null(), s.as_ptr(), s.len() as isize, K_CF_STRING_ENCODING_UTF8, 0) };
        CfGuard::new(p)
    }

    fn create_font(size_px: f32, bold: bool) -> Option<CfGuard> {
        let ui_type = if bold { K_CT_FONT_UI_FONT_EMPHASIZED_SYSTEM } else { K_CT_FONT_UI_FONT_SYSTEM };
        let ui_font = unsafe { CTFontCreateUIFontForLanguage(ui_type, f64::from(size_px), ptr::null()) };
        if let Some(g) = CfGuard::new(ui_font) {
            return Some(g);
        }
        let fallback_name = if bold { cf_string("HelveticaNeue-Medium")? } else { cf_string("HelveticaNeue")? };
        let fb = unsafe { CTFontCreateWithName(fallback_name.0, f64::from(size_px), ptr::null()) };
        CfGuard::new(fb)
    }

    struct PreparedLine {
        line: CfGuard,
        width: f64,
        ascent: f64,
        descent: f64,
    }

    fn build_line(text: &str, size_px: f32, bold: bool, color: [u8; 4]) -> Option<PreparedLine> {
        let cf_str = cf_string(text)?;
        let font = create_font(size_px, bold)?;
        let cg_color = CfGuard::new(unsafe {
            CGColorCreateSRGB(
                f64::from(color[0]) / 255.0,
                f64::from(color[1]) / 255.0,
                f64::from(color[2]) / 255.0,
                f64::from(color[3]) / 255.0,
            )
        })?;

        let keys = [unsafe { kCTFontAttributeName }, unsafe { kCTForegroundColorAttributeName }];
        let values = [font.0, cg_color.0];
        let dict = CfGuard::new(unsafe {
            CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                2,
                ptr::addr_of!(kCFTypeDictionaryKeyCallBacks),
                ptr::addr_of!(kCFTypeDictionaryValueCallBacks),
            )
        })?;
        let attr = CfGuard::new(unsafe { CFAttributedStringCreate(ptr::null(), cf_str.0, dict.0) })?;
        let line = CfGuard::new(unsafe { CTLineCreateWithAttributedString(attr.0) })?;

        let mut ascent = 0.0_f64;
        let mut descent = 0.0_f64;
        let mut leading = 0.0_f64;
        let width = unsafe { CTLineGetTypographicBounds(line.0, &mut ascent, &mut descent, &mut leading) };
        Some(PreparedLine { line, width, ascent, descent })
    }

    pub(super) fn measure_width(text: &str, size_px: f32, bold: bool) -> Option<f32> {
        let prepared = build_line(text, size_px, bold, [255, 255, 255, 255])?;
        Some(prepared.width as f32)
    }

    pub(super) fn render_runs(
        canvas: &mut [u8],
        canvas_w: u32,
        canvas_h: u32,
        clip_w: u32,
        runs: &[TextRun<'_>],
    ) -> bool {
        let w = clip_w.min(canvas_w) as usize;
        let h = canvas_h as usize;
        if w == 0 || h == 0 {
            return true;
        }

        let Some(space) = CfGuard::new(unsafe { CGColorSpaceCreateWithName(kCGColorSpaceSRGB) }) else {
            return false;
        };

        let mut text_buf = vec![0u8; w * h * 4];
        {
            let Some(ctx) = CfGuard::new(unsafe {
                CGBitmapContextCreate(
                    text_buf.as_mut_ptr().cast(),
                    w,
                    h,
                    8,
                    w * 4,
                    space.0,
                    K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
                )
            }) else {
                return false;
            };

            unsafe {
                CGContextSetAllowsAntialiasing(ctx.0, true);
                CGContextSetShouldAntialias(ctx.0, true);
                CGContextSetShouldSmoothFonts(ctx.0, false);
                CGContextSetAllowsFontSubpixelPositioning(ctx.0, true);
                CGContextSetShouldSubpixelPositionFonts(ctx.0, true);
            }

            let h_f64 = h as f64;
            for run in runs {
                if run.text.is_empty() {
                    continue;
                }
                let Some(mut prepared) = build_line(run.text, run.base_px, run.bold, run.color) else {
                    return false;
                };
                if prepared.width > f64::from(run.max_width) && prepared.width > 1.0 {
                    let scale = (f64::from(run.max_width) / prepared.width) * 0.985;
                    let fitted = (run.base_px * scale as f32).clamp(run.min_px, run.base_px);
                    if let Some(shrunk) = build_line(run.text, fitted, run.bold, run.color) {
                        prepared = shrunk;
                    }
                }

                // Visually center cap/x-height body around `run.center_y` (top-down -> CG bottom-up).
                let baseline_top = f64::from(run.center_y) + (prepared.ascent - prepared.descent) * 0.38;
                let baseline_cg = h_f64 - baseline_top;
                unsafe {
                    CGContextSetTextPosition(ctx.0, f64::from(run.x), baseline_cg);
                    CTLineDraw(prepared.line.0, ctx.0);
                }
            }
        } // `ctx` drops here, flushing all rasterized CoreText glyphs into `text_buf`.

        let cw = canvas_w as usize;
        for py in 0..h {
            let src_row = py * w * 4;
            let dst_row = py * cw * 4;
            for px in 0..w {
                let si = src_row + px * 4;
                let sa = text_buf[si + 3];
                if sa != 0 {
                    let di = dst_row + px * 4;
                    blend_pixel_premul(
                        &mut canvas[di..(di + 4)],
                        [text_buf[si], text_buf[si + 1], text_buf[si + 2], sa],
                    );
                }
            }
        }
        true
    }
}

/// Pure-Rust analytical SDF anti-aliased geometric sans-serif stroke font.
///
/// Serves as the platform-neutral fallback on non-macOS targets (Linux/Android/Windows) and is
/// directly unit-tested across all platforms.
mod vector_font {
    use super::{TextRun, blend_pixel_straight};

    /// A line segment `((x0, y0), (x1, y1))` in normalized glyph cell coordinates `x in [0, 1], y in [0, 1]`
    /// where `y = 0` is cap top and `y = 1` is baseline.
    type Seg = (f32, f32, f32, f32);

    fn glyph_advance(ch: char) -> f32 {
        match ch {
            ' ' => 0.42,
            'I' | 'i' | 'l' | '!' | '|' | '.' | ',' | ':' | '\'' | '·' => 0.34,
            '1' | 'f' | 'j' | 'r' | 't' | '(' | ')' | '/' | '-' => 0.48,
            'M' | 'W' | 'm' | 'w' => 0.86,
            _ => 0.66,
        }
    }

    pub(super) fn measure_width(text: &str, font_px: f32, bold: bool) -> f32 {
        let track = if bold { 0.10 } else { 0.08 };
        let mut units = 0.0_f32;
        let mut first = true;
        for ch in text.chars() {
            if !first {
                units += track;
            }
            units += glyph_advance(ch);
            first = false;
        }
        units * font_px
    }

    pub(super) fn render_runs(canvas: &mut [u8], canvas_w: u32, canvas_h: u32, clip_w: u32, runs: &[TextRun<'_>]) {
        for run in runs {
            if run.text.is_empty() {
                continue;
            }
            let raw_w = measure_width(run.text, run.base_px, run.bold);
            let font_px = if raw_w > run.max_width && raw_w > 1.0 {
                (run.base_px * (run.max_width / raw_w) * 0.985).clamp(run.min_px, run.base_px)
            } else {
                run.base_px
            };
            draw_string_sdf(
                canvas,
                canvas_w,
                canvas_h,
                clip_w,
                run.text,
                run.x,
                run.center_y - font_px * 0.42,
                font_px,
                run.bold,
                run.color,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_string_sdf(
        canvas: &mut [u8],
        canvas_w: u32,
        canvas_h: u32,
        clip_w: u32,
        text: &str,
        start_x: f32,
        top_y: f32,
        font_px: f32,
        bold: bool,
        color: [u8; 4],
    ) {
        let stroke_r = (font_px * if bold { 0.068 } else { 0.048 }).max(0.65);
        let track = if bold { 0.10 } else { 0.08 } * font_px;
        let max_x = clip_w.min(canvas_w) as f32;

        let mut cursor_x = start_x;
        for ch in text.chars() {
            let adv = glyph_advance(ch) * font_px;
            if cursor_x >= max_x {
                break;
            }
            let segs = glyph_segments(ch);
            if !segs.is_empty() {
                let gx0 = cursor_x;
                let gy0 = top_y;
                let gw = adv;
                let gh = font_px * 0.84;

                let bx0 = (gx0 - stroke_r - 2.0).floor().max(0.0) as u32;
                let by0 = (gy0 - stroke_r - 2.0).floor().max(0.0) as u32;
                let bx1 = (gx0 + gw + stroke_r + 2.0).ceil().clamp(0.0, max_x) as u32;
                let by1 = (gy0 + gh * 1.25 + stroke_r + 2.0).ceil().clamp(0.0, canvas_h as f32) as u32;

                for py in by0..by1 {
                    let fy = py as f32 + 0.5;
                    let row = (py as usize) * (canvas_w as usize) * 4;
                    for px in bx0..bx1 {
                        let fx = px as f32 + 0.5;
                        let mut min_d = f32::INFINITY;
                        for &(sx0, sy0, sx1, sy1) in segs {
                            let d =
                                dist_to_segment(fx, fy, gx0 + sx0 * gw, gy0 + sy0 * gh, gx0 + sx1 * gw, gy0 + sy1 * gh);
                            if d < min_d {
                                min_d = d;
                            }
                        }
                        let sd = min_d - stroke_r;
                        let cov = (0.65 - sd).clamp(0.0, 1.3) / 1.3;
                        if cov > 0.0 {
                            let a = ((f32::from(color[3]) * cov).round() as u8).min(color[3]);
                            let idx = row + (px as usize) * 4;
                            blend_pixel_straight(&mut canvas[idx..(idx + 4)], [color[0], color[1], color[2], a]);
                        }
                    }
                }
            }
            cursor_x += adv + track;
        }
    }

    #[inline]
    fn dist_to_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
        let vx = x1 - x0;
        let vy = y1 - y0;
        let len_sq = vx * vx + vy * vy;
        if len_sq <= 1e-8 {
            return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
        }
        let t = (((px - x0) * vx + (py - y0) * vy) / len_sq).clamp(0.0, 1.0);
        let cx = x0 + t * vx;
        let cy = y0 + t * vy;
        ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
    }

    fn glyph_segments(ch: char) -> &'static [Seg] {
        // Clean geometric sans-serif stroke definitions (uppercase + key lowercase + numerals + optical symbols).
        match ch {
            '0' => &[
                (0.22, 0.08, 0.78, 0.08),
                (0.78, 0.08, 0.90, 0.25),
                (0.90, 0.25, 0.90, 0.75),
                (0.90, 0.75, 0.78, 0.94),
                (0.78, 0.94, 0.22, 0.94),
                (0.22, 0.94, 0.10, 0.75),
                (0.10, 0.75, 0.10, 0.25),
                (0.10, 0.25, 0.22, 0.08),
            ],
            '1' => &[(0.28, 0.22, 0.56, 0.08), (0.56, 0.08, 0.56, 0.94), (0.24, 0.94, 0.86, 0.94)],
            '2' => &[
                (0.14, 0.24, 0.30, 0.08),
                (0.30, 0.08, 0.74, 0.08),
                (0.74, 0.08, 0.88, 0.24),
                (0.88, 0.24, 0.84, 0.44),
                (0.84, 0.44, 0.12, 0.94),
                (0.12, 0.94, 0.90, 0.94),
            ],
            '3' => &[
                (0.16, 0.14, 0.76, 0.08),
                (0.76, 0.08, 0.88, 0.26),
                (0.88, 0.26, 0.72, 0.48),
                (0.42, 0.48, 0.72, 0.48),
                (0.72, 0.48, 0.90, 0.70),
                (0.90, 0.70, 0.76, 0.94),
                (0.76, 0.94, 0.16, 0.88),
            ],
            '4' => &[(0.72, 0.94, 0.72, 0.08), (0.72, 0.08, 0.10, 0.66), (0.10, 0.66, 0.92, 0.66)],
            '5' => &[
                (0.84, 0.08, 0.18, 0.08),
                (0.18, 0.08, 0.14, 0.48),
                (0.14, 0.48, 0.72, 0.46),
                (0.72, 0.46, 0.88, 0.64),
                (0.88, 0.64, 0.86, 0.82),
                (0.86, 0.82, 0.68, 0.94),
                (0.68, 0.94, 0.14, 0.90),
            ],
            '6' => &[
                (0.80, 0.12, 0.36, 0.08),
                (0.36, 0.08, 0.12, 0.36),
                (0.12, 0.36, 0.12, 0.78),
                (0.12, 0.78, 0.32, 0.94),
                (0.32, 0.94, 0.74, 0.94),
                (0.74, 0.94, 0.88, 0.72),
                (0.88, 0.72, 0.74, 0.50),
                (0.74, 0.50, 0.12, 0.50),
            ],
            '7' => &[(0.12, 0.08, 0.90, 0.08), (0.90, 0.08, 0.36, 0.94)],
            '8' => &[
                (0.24, 0.08, 0.76, 0.08),
                (0.76, 0.08, 0.86, 0.28),
                (0.86, 0.28, 0.72, 0.48),
                (0.72, 0.48, 0.28, 0.48),
                (0.28, 0.48, 0.14, 0.28),
                (0.14, 0.28, 0.24, 0.08),
                (0.28, 0.48, 0.12, 0.72),
                (0.12, 0.72, 0.24, 0.94),
                (0.24, 0.94, 0.76, 0.94),
                (0.76, 0.94, 0.88, 0.72),
                (0.88, 0.72, 0.72, 0.48),
            ],
            '9' => &[
                (0.88, 0.48, 0.26, 0.48),
                (0.26, 0.48, 0.12, 0.28),
                (0.12, 0.28, 0.28, 0.08),
                (0.28, 0.08, 0.74, 0.08),
                (0.74, 0.08, 0.88, 0.26),
                (0.88, 0.26, 0.88, 0.72),
                (0.88, 0.72, 0.64, 0.94),
                (0.64, 0.94, 0.20, 0.90),
            ],
            'A' => &[(0.08, 0.94, 0.50, 0.08), (0.50, 0.08, 0.92, 0.94), (0.22, 0.66, 0.78, 0.66)],
            'B' => &[
                (0.14, 0.08, 0.14, 0.94),
                (0.14, 0.08, 0.72, 0.08),
                (0.72, 0.08, 0.86, 0.24),
                (0.86, 0.24, 0.72, 0.48),
                (0.14, 0.48, 0.76, 0.48),
                (0.76, 0.48, 0.90, 0.70),
                (0.90, 0.70, 0.74, 0.94),
                (0.74, 0.94, 0.14, 0.94),
            ],
            'C' => &[
                (0.88, 0.22, 0.68, 0.08),
                (0.68, 0.08, 0.30, 0.08),
                (0.30, 0.08, 0.10, 0.30),
                (0.10, 0.30, 0.10, 0.72),
                (0.10, 0.72, 0.30, 0.94),
                (0.30, 0.94, 0.68, 0.94),
                (0.68, 0.94, 0.88, 0.80),
            ],
            'D' => &[
                (0.14, 0.08, 0.14, 0.94),
                (0.14, 0.08, 0.62, 0.08),
                (0.62, 0.08, 0.88, 0.30),
                (0.88, 0.30, 0.88, 0.72),
                (0.88, 0.72, 0.62, 0.94),
                (0.62, 0.94, 0.14, 0.94),
            ],
            'E' => &[
                (0.14, 0.08, 0.14, 0.94),
                (0.14, 0.08, 0.86, 0.08),
                (0.14, 0.50, 0.74, 0.50),
                (0.14, 0.94, 0.86, 0.94),
            ],
            'F' => &[(0.16, 0.08, 0.16, 0.94), (0.16, 0.08, 0.86, 0.08), (0.16, 0.50, 0.72, 0.50)],
            'G' => &[
                (0.86, 0.22, 0.66, 0.08),
                (0.66, 0.08, 0.30, 0.08),
                (0.30, 0.08, 0.10, 0.30),
                (0.10, 0.30, 0.10, 0.72),
                (0.10, 0.72, 0.30, 0.94),
                (0.30, 0.94, 0.76, 0.94),
                (0.76, 0.94, 0.88, 0.76),
                (0.88, 0.76, 0.88, 0.54),
                (0.54, 0.54, 0.88, 0.54),
            ],
            'H' => &[(0.14, 0.08, 0.14, 0.94), (0.86, 0.08, 0.86, 0.94), (0.14, 0.50, 0.86, 0.50)],
            'I' => &[(0.50, 0.08, 0.50, 0.94)],
            'J' => &[
                (0.78, 0.08, 0.78, 0.74),
                (0.78, 0.74, 0.60, 0.94),
                (0.60, 0.94, 0.28, 0.94),
                (0.28, 0.94, 0.14, 0.78),
            ],
            'K' => &[(0.14, 0.08, 0.14, 0.94), (0.86, 0.08, 0.14, 0.56), (0.38, 0.42, 0.88, 0.94)],
            'L' => &[(0.16, 0.08, 0.16, 0.94), (0.16, 0.94, 0.86, 0.94)],
            'M' => &[
                (0.08, 0.94, 0.08, 0.08),
                (0.08, 0.08, 0.50, 0.62),
                (0.50, 0.62, 0.92, 0.08),
                (0.92, 0.08, 0.92, 0.94),
            ],
            'N' => &[(0.14, 0.94, 0.14, 0.08), (0.14, 0.08, 0.86, 0.94), (0.86, 0.94, 0.86, 0.08)],
            'O' => &[
                (0.28, 0.08, 0.72, 0.08),
                (0.72, 0.08, 0.90, 0.28),
                (0.90, 0.28, 0.90, 0.74),
                (0.90, 0.74, 0.72, 0.94),
                (0.72, 0.94, 0.28, 0.94),
                (0.28, 0.94, 0.10, 0.74),
                (0.10, 0.74, 0.10, 0.28),
                (0.10, 0.28, 0.28, 0.08),
            ],
            'P' => &[
                (0.14, 0.94, 0.14, 0.08),
                (0.14, 0.08, 0.72, 0.08),
                (0.72, 0.08, 0.88, 0.26),
                (0.88, 0.26, 0.88, 0.42),
                (0.88, 0.42, 0.72, 0.56),
                (0.72, 0.56, 0.14, 0.56),
            ],
            'Q' => &[
                (0.28, 0.08, 0.72, 0.08),
                (0.72, 0.08, 0.90, 0.28),
                (0.90, 0.28, 0.90, 0.74),
                (0.90, 0.74, 0.72, 0.94),
                (0.72, 0.94, 0.28, 0.94),
                (0.28, 0.94, 0.10, 0.74),
                (0.10, 0.74, 0.10, 0.28),
                (0.10, 0.28, 0.28, 0.08),
                (0.58, 0.70, 0.92, 0.98),
            ],
            'R' => &[
                (0.14, 0.94, 0.14, 0.08),
                (0.14, 0.08, 0.72, 0.08),
                (0.72, 0.08, 0.88, 0.26),
                (0.88, 0.26, 0.88, 0.40),
                (0.88, 0.40, 0.72, 0.54),
                (0.72, 0.54, 0.14, 0.54),
                (0.54, 0.54, 0.88, 0.94),
            ],
            'S' => &[
                (0.86, 0.20, 0.68, 0.08),
                (0.68, 0.08, 0.28, 0.08),
                (0.28, 0.08, 0.12, 0.24),
                (0.12, 0.24, 0.24, 0.44),
                (0.24, 0.44, 0.76, 0.56),
                (0.76, 0.56, 0.88, 0.76),
                (0.88, 0.76, 0.70, 0.94),
                (0.70, 0.94, 0.28, 0.94),
                (0.28, 0.94, 0.12, 0.80),
            ],
            'T' => &[(0.08, 0.08, 0.92, 0.08), (0.50, 0.08, 0.50, 0.94)],
            'U' => &[
                (0.14, 0.08, 0.14, 0.72),
                (0.14, 0.72, 0.30, 0.94),
                (0.30, 0.94, 0.70, 0.94),
                (0.70, 0.94, 0.86, 0.72),
                (0.86, 0.72, 0.86, 0.08),
            ],
            'V' => &[(0.10, 0.08, 0.50, 0.94), (0.50, 0.94, 0.90, 0.08)],
            'W' => &[
                (0.06, 0.08, 0.26, 0.94),
                (0.26, 0.94, 0.50, 0.36),
                (0.50, 0.36, 0.74, 0.94),
                (0.74, 0.94, 0.94, 0.08),
            ],
            'X' => &[(0.12, 0.08, 0.88, 0.94), (0.88, 0.08, 0.12, 0.94)],
            'Y' => &[(0.10, 0.08, 0.50, 0.52), (0.90, 0.08, 0.50, 0.52), (0.50, 0.52, 0.50, 0.94)],
            'Z' => &[(0.12, 0.08, 0.88, 0.08), (0.88, 0.08, 0.12, 0.94), (0.12, 0.94, 0.88, 0.94)],
            'f' => &[
                (0.78, 0.08, 0.52, 0.08),
                (0.52, 0.08, 0.42, 0.24),
                (0.42, 0.24, 0.42, 0.94),
                (0.18, 0.42, 0.72, 0.42),
            ],
            'm' => &[
                (0.08, 0.94, 0.08, 0.34),
                (0.08, 0.46, 0.28, 0.34),
                (0.28, 0.34, 0.50, 0.46),
                (0.50, 0.46, 0.50, 0.94),
                (0.50, 0.46, 0.72, 0.34),
                (0.72, 0.34, 0.92, 0.46),
                (0.92, 0.46, 0.92, 0.94),
            ],
            'a'..='z' => glyph_segments(ch.to_ascii_uppercase()),
            '.' => &[(0.48, 0.88, 0.52, 0.92)],
            ',' => &[(0.52, 0.86, 0.42, 1.06)],
            ':' => &[(0.48, 0.34, 0.52, 0.38), (0.48, 0.82, 0.52, 0.86)],
            '-' => &[(0.14, 0.54, 0.86, 0.54)],
            '+' => &[(0.14, 0.54, 0.86, 0.54), (0.50, 0.24, 0.50, 0.84)],
            '=' => &[(0.14, 0.40, 0.86, 0.40), (0.14, 0.68, 0.86, 0.68)],
            '/' => &[(0.80, 0.08, 0.20, 0.94)],
            '(' => &[(0.72, 0.08, 0.40, 0.34), (0.40, 0.34, 0.40, 0.70), (0.40, 0.70, 0.72, 0.94)],
            ')' => &[(0.28, 0.08, 0.60, 0.34), (0.60, 0.34, 0.60, 0.70), (0.60, 0.70, 0.28, 0.94)],
            '*' => &[(0.50, 0.14, 0.50, 0.56), (0.22, 0.24, 0.78, 0.46), (0.78, 0.24, 0.22, 0.46)],
            '|' => &[(0.50, 0.06, 0.50, 0.96)],
            '·' => &[(0.48, 0.50, 0.52, 0.54)],
            '×' => &[(0.18, 0.26, 0.82, 0.84), (0.82, 0.26, 0.18, 0.84)],
            '∞' => &[
                (0.10, 0.52, 0.24, 0.34),
                (0.24, 0.34, 0.42, 0.34),
                (0.42, 0.34, 0.58, 0.70),
                (0.58, 0.70, 0.76, 0.70),
                (0.76, 0.70, 0.90, 0.52),
                (0.90, 0.52, 0.76, 0.34),
                (0.76, 0.34, 0.58, 0.34),
                (0.58, 0.34, 0.42, 0.70),
                (0.42, 0.70, 0.24, 0.70),
                (0.24, 0.70, 0.10, 0.52),
            ],
            ' ' => &[],
            _ => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use eriscamera_optics::{einstein_grav_50, kerr_spin_50, reissner_charged_50, singulux_50, zeiss_planar_50};

    use super::*;

    #[test]
    fn recommended_banner_height_matches_gallery_proportions_and_is_even() {
        assert_eq!(recommended_banner_height(1200, 800), 106);
        assert_eq!(recommended_banner_height(1600, 1066), 140);
        assert_eq!(recommended_banner_height(4000, 3000), 352);
        assert_eq!(recommended_banner_height(3000, 4000), 264);

        // Edge cases: tiny and gigantic dimensions stay safely clamped and even.
        let tiny = recommended_banner_height(320, 240);
        assert_eq!(tiny, 76);
        assert_eq!(tiny % 2, 0);

        let huge = recommended_banner_height(12000, 8000);
        assert_eq!(huge, 520);
        assert_eq!(huge % 2, 0);
    }

    #[test]
    fn banner_diagram_sizes_stay_within_budget_and_preserve_aspect() {
        for (w, h) in [(1200, 800), (1600, 1066), (4000, 3000), (600, 1000), (400, 600)] {
            let bh = recommended_banner_height(w, h);
            let ((w2, h2), (w3, h3)) = banner_diagram_sizes(w, bh);
            assert_eq!(h2, h3);
            assert!(h2 < bh && h2 >= 16);
            assert!(w2 >= 16 && w3 >= 16);
            assert!(w2 + w3 < w / 2, "diagrams ({w2} + {w3}) should leave >= 50% width for text on {w}x{h}");
        }
    }

    #[test]
    fn compose_banner_renders_text_and_diagrams_and_prepends_cleanly() {
        let w = 1200u32;
        let photo_h = 800u32;
        let bh = recommended_banner_height(w, photo_h);
        let ((w2, h2), (w3, h3)) = banner_diagram_sizes(w, bh);

        // Distinct solid colors for 2D slice (cyan) and 3D iso (amber) to verify exact placement.
        let mut slice_2d = vec![0u8; (w2 * h2 * 4) as usize];
        for px in slice_2d.as_chunks_mut::<4>().0 {
            *px = [24, 160, 220, 255];
        }
        let mut iso_3d = vec![0u8; (w3 * h3 * 4) as usize];
        for px in iso_3d.as_chunks_mut::<4>().0 {
            *px = [220, 145, 40, 255];
        }

        let spec = BannerSpec::from_lens(Some(&zeiss_planar_50()), 1.4, 1.25);
        assert_eq!(spec.badge.as_deref(), Some("ZEISS"));
        assert!(spec.subtitle.contains("f/1.4"));
        assert!(spec.subtitle.contains("Focus 1.25 m"));

        let banner = compose_lens_banner_rgba8(w, bh, &spec, Some((&slice_2d, w2, h2)), Some((&iso_3d, w3, h3)));
        assert_eq!(banner.len(), (w * bh * 4) as usize);

        // Verify left region has rendered bright white typography pixels (not blank obsidian).
        let mut bright_text_px = 0usize;
        for py in 0..bh {
            for px in 0..(w / 2) {
                let i = ((py * w + px) * 4) as usize;
                if banner[i] > 180 && banner[i + 1] > 180 && banner[i + 2] > 180 {
                    bright_text_px += 1;
                }
            }
        }
        assert!(bright_text_px > 200, "expected crisp title typography pixels on left, got {bright_text_px}");

        // Verify right region contains both blitted diagram colors.
        let mut has_2d_cyan = false;
        let mut has_3d_amber = false;
        for py in 0..bh {
            for px in (w / 2)..w {
                let i = ((py * w + px) * 4) as usize;
                if banner[i + 2] > 190 && banner[i] < 60 {
                    has_2d_cyan = true;
                }
                if banner[i] > 190 && banner[i + 2] < 70 {
                    has_3d_amber = true;
                }
            }
        }
        assert!(has_2d_cyan, "expected 2D slice diagram blitted on right side");
        assert!(has_3d_amber, "expected 3D iso diagram blitted on right side");

        // Verify RGBA8 prepend preserves exact dimensions and photo pixel integrity.
        let photo_rgba = vec![123u8; (w * photo_h * 4) as usize];
        let combined_rgba = prepend_banner_rgba8(&banner, bh, &photo_rgba, w, photo_h);
        assert_eq!(combined_rgba.len(), (w * (bh + photo_h) * 4) as usize);
        assert_eq!(&combined_rgba[..(w * bh * 4) as usize], banner.as_slice());
        assert_eq!(combined_rgba[(w * bh * 4) as usize], 123);

        // Verify LinearRgbImage prepend converts sRGB banner cleanly into Display P3 linear space.
        let linear_photo =
            LinearRgbImage::from_pixels(w, 16, vec![[0.5, 0.25, 0.75]; (w * 16) as usize], ColorSpace::LinearDisplayP3);
        let combined_lin = prepend_banner_linear(&banner, bh, &linear_photo);
        assert_eq!(combined_lin.width, w);
        assert_eq!(combined_lin.height, bh + 16);
        assert_eq!(combined_lin.color_space, ColorSpace::LinearDisplayP3);
        assert_eq!(combined_lin.get(10, bh), [0.5, 0.25, 0.75]);
        // Matte obsidian top-left pixel should be near black in linear light.
        let top_left = combined_lin.get(0, 0);
        assert!(top_left[0] < 0.01 && top_left[1] < 0.01 && top_left[2] < 0.01);
    }

    #[test]
    fn banner_spec_formats_exotic_and_bypass_lenses_and_vector_fallback_draws() {
        let exotic = BannerSpec::from_lens(Some(&einstein_grav_50()), 2.0, 2.5);
        assert_eq!(exotic.badge.as_deref(), Some("LAB"));
        assert!(exotic.subtitle.contains("7E/6G"), "subtitle={}", exotic.subtitle);

        // Pure gravitational black-hole lens (0 glass elements + gravitational wells).
        let mut pure_bh = einstein_grav_50();
        pure_bh.surfaces = vec![
            eriscamera_optics::OpticalSurface::field(
                eriscamera_optics::OpticalField::gravitational_well(1.5, 3.0),
                8.0,
                18.0,
            ),
            eriscamera_optics::OpticalSurface::field(
                eriscamera_optics::OpticalField::gravitational_well(1.5, 3.0),
                8.0,
                18.0,
            ),
        ];
        pure_bh.recompute_element_counts();
        let bh_spec = BannerSpec::from_lens(Some(&pure_bh), 2.0, 1.25);
        assert!(bh_spec.subtitle.contains("2 Black Holes"), "subtitle={}", bh_spec.subtitle);

        let singulux_spec = BannerSpec::from_lens(Some(&singulux_50()), 2.8, 1.25);
        assert!(singulux_spec.subtitle.contains("40 Black Holes"), "subtitle={}", singulux_spec.subtitle);
        assert!(singulux_spec.subtitle.contains("Earths"), "subtitle={}", singulux_spec.subtitle);

        let kerr_spec = BannerSpec::from_lens(Some(&kerr_spin_50()), 1.4, 1.25);
        assert!(kerr_spec.subtitle.contains("Kerr a*=+0.95"), "subtitle={}", kerr_spec.subtitle);

        let rn_spec = BannerSpec::from_lens(Some(&reissner_charged_50()), 1.4, 1.25);
        assert!(rn_spec.subtitle.contains("RN q=0.92"), "subtitle={}", rn_spec.subtitle);

        // Pure spinning Kerr BH pair (0 glass elements, counts non-Schwarzschild BHs).
        let mut pure_kerr = einstein_grav_50();
        pure_kerr.surfaces = vec![
            eriscamera_optics::OpticalSurface::field(
                eriscamera_optics::OpticalField::kerr_black_hole(1.5, 3.0, 0.9, 0.0),
                8.0,
                18.0,
            ),
            eriscamera_optics::OpticalSurface::field(
                eriscamera_optics::OpticalField::charged_black_hole(1.5, 3.0, 0.8),
                8.0,
                18.0,
            ),
        ];
        pure_kerr.recompute_element_counts();
        let pure_kerr_spec = BannerSpec::from_lens(Some(&pure_kerr), 2.0, 1.25);
        assert!(pure_kerr_spec.subtitle.contains("2 Black Holes"), "subtitle={}", pure_kerr_spec.subtitle);
        assert!(pure_kerr_spec.subtitle.contains("KN a*=+0.90 q=0.80"), "subtitle={}", pure_kerr_spec.subtitle);

        let bypass = BannerSpec::from_lens(None, 1.4, 1.0);
        assert_eq!(bypass.title, "Native · Bypass");
        assert_eq!(bypass.badge.as_deref(), Some("NATIVE"));

        // Directly exercise the pure-Rust SDF vector font fallback so non-macOS path stays verified.
        let mut buf = vec![0u8; 400 * 80 * 4];
        for px in buf.as_chunks_mut::<4>().0 {
            *px = BANNER_BG_RGBA;
        }
        let runs = [TextRun {
            text: "ZEISS PLANAR 50mm f/1.4 · ∞",
            x: 16.0,
            center_y: 40.0,
            max_width: 360.0,
            base_px: 26.0,
            min_px: 12.0,
            bold: true,
            color: TITLE_COLOR,
        }];
        vector_font::render_runs(&mut buf, 400, 80, 400, &runs);
        let lit = buf.as_chunks::<4>().0.iter().filter(|p| p[0] > 140 && p[1] > 140 && p[2] > 140).count();
        assert!(lit > 100, "pure-Rust SDF fallback should light anti-aliased glyph pixels, got {lit}");
    }
}
