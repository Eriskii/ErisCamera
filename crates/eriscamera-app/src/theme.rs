//! Native macOS semantic colors, SF Pro / tabular-digit typography, SF Symbol helpers,
//! and CoreGraphics drawing utilities shared by the AppKit UI and headless Retina snapshot.

#![cfg(target_os = "macos")]

use std::ptr;

use eriscamera_optics::LensPrescription;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::{
    NSColor, NSCompositingOperation, NSFont, NSFontAttributeName, NSFontWeight, NSFontWeightMedium,
    NSFontWeightRegular, NSFontWeightSemibold, NSForegroundColorAttributeName, NSGraphicsContext, NSImage,
    NSImageSymbolConfiguration,
};
use objc2_core_foundation::{CFAttributedString, CFRetained, CFType, CGFloat, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGBitmapContextCreateImage, CGBlendMode, CGColor, CGColorSpace, CGContext, CGImage,
    CGImageAlphaInfo, CGMutablePath, CGPath, kCGColorSpaceSRGB,
};
use objc2_core_text::CTLine;
use objc2_foundation::{NSAttributedString, NSAttributedStringKey, NSDictionary, NSRect, NSString};
use objc2_quartz_core::CATransaction;

/// Window and layout metrics shared by the live AppKit window and headless Retina snapshot.
pub const DEFAULT_WIN_W: f64 = 1320.0;
pub const DEFAULT_WIN_H: f64 = 840.0;
pub const MIN_WIN_W: f64 = 960.0;
pub const MIN_WIN_H: f64 = 640.0;
pub const TOOLBAR_HEIGHT_EST: f64 = 52.0;
pub const SIDEBAR_WIDTH: f64 = 320.0;
pub const SIDEBAR_PAD_X: f64 = 16.0;

/// sRGB normalized color tuple `[r, g, b, a]` for optical canvas overlays & headless snapshots.
pub type Rgba = [f64; 4];

const fn rgb(r: u8, g: u8, b: u8) -> Rgba {
    [r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0, 1.0]
}

const fn rgba(r: u8, g: u8, b: u8, a: f64) -> Rgba {
    [r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0, a]
}

/// Neutral darkroom canvas backdrop behind the photo (`#0B0C0E`, matching `present.wgsl`).
pub const CANVAS_BG: Rgba = rgb(0x0B, 0x0C, 0x0E);
/// Deep optical bench surface (`#0E1117`) so glowing polychromatic ray traces remain crisp in Light & Dark Mode.
pub const BENCH_BG: Rgba = rgb(0x0E, 0x11, 0x17);
/// Warm Leica/rangefinder orange for the primary on-photo focus reticle (`#E55A2B`).
pub const RETICLE_ORANGE: Rgba = rgb(0xE5, 0x5A, 0x2B);
/// Distinct vibrant rangefinder accents for secondary multi-focus reticles (`#2..#16`).
pub const EXTRA_RETICLE_COLORS: [Rgba; 7] = [
    rgb(0x22, 0xD3, 0xEE), // Cyan / Teal
    rgb(0xF5, 0x9E, 0x0B), // Warm Amber
    rgb(0xA8, 0x55, 0xF7), // Vivid Violet
    rgb(0x34, 0xD3, 0x99), // Emerald Mint
    rgb(0xF4, 0x3F, 0x5E), // Rose Crimson
    rgb(0x60, 0xA5, 0xFA), // Sky Blue
    rgb(0xFA, 0xCC, 0x15), // Bright Gold
];

/// Returns the rangefinder accent color for focus reticle `index` (`0` = primary orange, `1..` = vibrant cycling).
#[inline]
pub fn reticle_color(index: usize) -> Rgba {
    if index == 0 { RETICLE_ORANGE } else { EXTRA_RETICLE_COLORS[(index - 1) % EXTRA_RETICLE_COLORS.len()] }
}

/// Formats an aperture f-number with crisp precision (`f/0.15` below f/1.0, `f/1.4` at or above f/1.0).
#[inline]
pub fn format_f_stop(f_stop: f32) -> String {
    if f_stop < 1.0 { format!("f/{f_stop:.2}") } else { format!("f/{f_stop:.1}") }
}
/// Transparent color.
pub const CLEAR: Rgba = [0.0, 0.0, 0.0, 0.0];
/// Pure white.
pub const WHITE: Rgba = [1.0, 1.0, 1.0, 1.0];

// Snapshot reference palette (macOS dark vibrancy approximation for headless CoreGraphics snapshot).
pub const SNAP_TOOLBAR_BG: Rgba = rgb(0x1E, 0x1F, 0x22);
pub const SNAP_SIDEBAR_BG: Rgba = rgb(0x1A, 0x1B, 0x1E);
pub const SNAP_CONTROL_BG: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.08);
pub const SNAP_CARD_BG: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.055);
pub const SNAP_ACCENT: Rgba = rgb(0x0A, 0x84, 0xFF);
pub const SNAP_ACCENT_TINT: Rgba = rgba(0x0A, 0x84, 0xFF, 0.18);
pub const SNAP_HAIRLINE: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.11);
pub const SNAP_HUD_BG: Rgba = rgba(0x1C, 0x1E, 0x22, 0.78);
pub const SNAP_TEXT_PRIMARY: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.92);
pub const SNAP_TEXT_SECONDARY: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.62);
pub const SNAP_TEXT_TERTIARY: Rgba = rgba(0xFF, 0xFF, 0xFF, 0.42);
pub const SNAP_STATUS_READY: Rgba = rgb(0x30, 0xD1, 0x58);

/// Dynamic semantic macOS `NSColor` helpers (automatically adapt to Light/Dark Mode & System Accent).
#[inline]
pub fn color_label() -> Retained<NSColor> {
    NSColor::labelColor()
}

#[inline]
pub fn color_secondary_label() -> Retained<NSColor> {
    NSColor::secondaryLabelColor()
}

#[inline]
pub fn color_tertiary_label() -> Retained<NSColor> {
    NSColor::tertiaryLabelColor()
}

#[inline]
pub fn color_quaternary_label() -> Retained<NSColor> {
    NSColor::quaternaryLabelColor()
}

#[inline]
pub fn color_separator() -> Retained<NSColor> {
    NSColor::separatorColor()
}

#[inline]
pub fn color_accent() -> Retained<NSColor> {
    NSColor::controlAccentColor()
}

#[inline]
pub fn color_status_ready() -> Retained<NSColor> {
    NSColor::systemGreenColor()
}

#[inline]
pub fn color_status_busy() -> Retained<NSColor> {
    NSColor::systemOrangeColor()
}

#[inline]
pub fn color_status_inactive() -> Retained<NSColor> {
    NSColor::tertiaryLabelColor()
}

/// Converts an sRGB `[r, g, b, a]` tuple into an `NSColor`.
pub fn ns_color(c: Rgba) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(c[0], c[1], c[2], c[3])
}

/// Converts an sRGB `[r, g, b, a]` tuple into a `CGColor`.
pub fn cg_color(c: Rgba) -> CFRetained<CGColor> {
    CGColor::new_srgb(c[0], c[1], c[2], c[3])
}

/// Returns the native SF Pro system UI font at `size` and `weight`.
pub fn font_ui(size: f64, weight: NSFontWeight) -> Retained<NSFont> {
    NSFont::systemFontOfSize_weight(size, weight)
}

/// Returns the native SF Pro proportional font with tabular monospaced digits for numeric readouts.
pub fn font_digits(size: f64, weight: NSFontWeight) -> Retained<NSFont> {
    NSFont::monospacedDigitSystemFontOfSize_weight(size, weight)
}

/// Convenience weight wrappers so callers avoid repeated `unsafe` blocks for `extern static` weights.
#[inline]
pub fn weight_regular() -> NSFontWeight {
    unsafe { NSFontWeightRegular }
}

#[inline]
pub fn weight_medium() -> NSFontWeight {
    unsafe { NSFontWeightMedium }
}

#[inline]
pub fn weight_semibold() -> NSFontWeight {
    unsafe { NSFontWeightSemibold }
}

/// Creates a native template SF Symbol `NSImage` configured at `point_size` and `weight`.
pub fn sf_symbol_image(
    name: &str,
    point_size: f64,
    weight: NSFontWeight,
    accessibility: &str,
) -> Option<Retained<NSImage>> {
    let desc = NSString::from_str(accessibility);
    let base = NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(name), Some(&desc))?;
    let cfg = NSImageSymbolConfiguration::configurationWithPointSize_weight(point_size, weight);
    let configured = base.imageWithSymbolConfiguration(&cfg).unwrap_or(base);
    configured.setTemplate(true);
    Some(configured)
}

/// Formats a refined title-case display name and compact subtitle for a lens card.
pub fn format_lens_card_labels(lens: &LensPrescription) -> (String, String) {
    let title = format_lens_short_title(lens);
    let brand = format_brand_name(&lens.brand);
    let subtitle = format!("{brand} · f/{:.1}", lens.max_aperture);
    (title, subtitle)
}

/// Formats a refined title-case short lens title (e.g. `"Planar 50"`, `"Summilux 35"`, `"FD 55 AL"`).
pub fn format_lens_short_title(lens: &LensPrescription) -> String {
    match lens.id.as_str() {
        "zeiss-planar-50" => "Planar 50".to_string(),
        "leica-summilux-35" => "Summilux 35".to_string(),
        "helios-44-2-58" => "Helios 58".to_string(),
        "zeiss-planar-85" => "Planar 85".to_string(),
        "canon-fd-55" => "FD 55 AL".to_string(),
        "einstein-grav-50" => "Einstein 50".to_string(),
        "hypercentric-35" => "Hyper 35".to_string(),
        "veselago-meta-50" => "Veselago 50".to_string(),
        _ => smart_title_case(&lens.short_name),
    }
}

/// Formats the native `NSWindow` title for the active lens and f-stop (e.g. `"Planar 50 · f/1.4"`).
pub fn format_window_title(active_lens: Option<&LensPrescription>, f_stop: f32) -> String {
    match active_lens {
        Some(lens) => format!("{} · {}", format_lens_short_title(lens), format_f_stop(f_stop)),
        None => "Bypass · Native".to_string(),
    }
}

fn format_brand_name(brand: &str) -> String {
    match brand.trim() {
        "ZEISS" => "Zeiss".to_string(),
        "LEICA" => "Leica".to_string(),
        "CANON" => "Canon".to_string(),
        "KMZ" => "KMZ".to_string(),
        other => smart_title_case(other),
    }
}

fn smart_title_case(input: &str) -> String {
    input
        .split_whitespace()
        .map(|word| {
            if word.len() <= 2 && word.chars().all(|c| c.is_ascii_uppercase()) {
                return word.to_string();
            }
            let mut chars = word.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let mut out = String::with_capacity(word.len());
                    out.extend(first.to_uppercase());
                    for ch in chars {
                        out.extend(ch.to_lowercase());
                    }
                    out
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Executes Core Animation layer mutations with implicit animations disabled.
pub fn disable_ca_actions(f: impl FnOnce()) {
    CATransaction::begin();
    CATransaction::setDisableActions(true);
    f();
    CATransaction::commit();
}

/// Casts a Core Foundation object reference for `CALayer::setContents`.
#[inline]
pub fn cf_as_any_object(cf: &CFType) -> &AnyObject {
    cf.as_ref()
}

/// Converts a tightly packed straight RGBA8 pixel buffer (`width * height * 4`) into an sRGB `CGImage`.
pub fn rgba_to_cgimage(rgba_bytes: &[u8], width: u32, height: u32) -> Option<CFRetained<CGImage>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba_bytes.len() < w * h * 4 {
        return None;
    }
    let mut premul = vec![0u8; w * h * 4];
    let (src_chunks, _) = rgba_bytes[..(w * h * 4)].as_chunks::<4>();
    let (dst_chunks, _) = premul.as_chunks_mut::<4>();
    for (src, dst) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let a = src[3];
        if a == 255 {
            *dst = *src;
        } else if a == 0 {
            *dst = [0, 0, 0, 0];
        } else {
            let af = u16::from(a);
            dst[0] = ((u16::from(src[0]) * af + 127) / 255) as u8;
            dst[1] = ((u16::from(src[1]) * af + 127) / 255) as u8;
            dst[2] = ((u16::from(src[2]) * af + 127) / 255) as u8;
            dst[3] = a;
        }
    }

    let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))?;
    let ctx = unsafe {
        CGBitmapContextCreate(
            premul.as_mut_ptr().cast(),
            w,
            h,
            8,
            w * 4,
            Some(&space),
            CGImageAlphaInfo::PremultipliedLast.0,
        )
    }?;
    CGBitmapContextCreateImage(Some(&ctx))
}

/// Rasterizes an SF Symbol into a crisp square Retina `CGImage` tinted with `color`.
pub fn rasterize_sf_symbol(
    name: &str,
    point_size: f64,
    weight: NSFontWeight,
    color: Rgba,
    scale: f64,
) -> Option<CFRetained<CGImage>> {
    let base = NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(name), None)?;
    let cfg = NSImageSymbolConfiguration::configurationWithPointSize_weight(point_size, weight);
    let configured = base.imageWithSymbolConfiguration(&cfg).unwrap_or(base);
    let size = configured.size();
    if size.width <= 0.0 || size.height <= 0.0 {
        return None;
    }
    let scale = scale.max(1.0);
    let box_pt = size.width.max(size.height).max(point_size).ceil() + 2.0;
    let side_px = (box_pt * scale).ceil() as usize;
    let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))?;
    let ctx = unsafe {
        CGBitmapContextCreate(
            ptr::null_mut(),
            side_px,
            side_px,
            8,
            0,
            Some(&space),
            CGImageAlphaInfo::PremultipliedLast.0,
        )
    }?;
    CGContext::scale_ctm(Some(&ctx), scale, scale);
    let draw_rect = NSRect::new(
        CGPoint::new((box_pt - size.width) / 2.0, (box_pt - size.height) / 2.0),
        CGSize::new(size.width, size.height),
    );
    let graphics = NSGraphicsContext::graphicsContextWithCGContext_flipped(&ctx, false);
    NSGraphicsContext::saveGraphicsState_class();
    NSGraphicsContext::setCurrentContext(Some(&graphics));
    configured.drawInRect_fromRect_operation_fraction(draw_rect, NSRect::ZERO, NSCompositingOperation::SourceOver, 1.0);
    NSGraphicsContext::restoreGraphicsState_class();

    CGContext::set_blend_mode(Some(&ctx), CGBlendMode::SourceIn);
    let tint = cg_color(color);
    CGContext::set_fill_color_with_color(Some(&ctx), Some(&tint));
    CGContext::fill_rect(Some(&ctx), CGRect::new(CGPoint::ZERO, CGSize::new(box_pt, box_pt)));

    CGBitmapContextCreateImage(Some(&ctx))
}

/// Builds a rounded rectangle `CGPath` safely clamping the corner radius to half the shortest edge.
pub fn rounded_rect_path(rect: CGRect, radius: f64) -> CFRetained<CGPath> {
    let r = radius.max(0.0).min(rect.size.width * 0.5).min(rect.size.height * 0.5);
    let path = CGMutablePath::new();
    unsafe { CGMutablePath::add_rounded_rect(Some(&path), ptr::null(), rect, r, r) };
    (&path).into()
}

/// Rasterizes a crisp Retina circular/pill numbered focus reticle badge (`"1"`..`"16"`) onto `CGImage`.
pub fn rasterize_reticle_badge(
    number: usize,
    bg: Rgba,
    width_pt: f64,
    height_pt: f64,
    scale: f64,
) -> Option<CFRetained<CGImage>> {
    let scale = scale.max(1.0);
    let w_px = (width_pt * scale).ceil().max(1.0) as usize;
    let h_px = (height_pt * scale).ceil().max(1.0) as usize;
    let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))?;
    let ctx = unsafe {
        CGBitmapContextCreate(ptr::null_mut(), w_px, h_px, 8, 0, Some(&space), CGImageAlphaInfo::PremultipliedLast.0)
    }?;
    CGContext::scale_ctm(Some(&ctx), scale, scale);

    let pill_rect = CGRect::new(CGPoint::new(0.75, 0.75), CGSize::new(width_pt - 1.5, height_pt - 1.5));
    let radius = (height_pt - 1.5) * 0.5;
    let path = rounded_rect_path(pill_rect, radius);

    // Fill pill with reticle accent color and crisp dark halo stroke for contrast on bright photos.
    let fill_cg = cg_color(bg);
    CGContext::set_fill_color_with_color(Some(&ctx), Some(&fill_cg));
    CGContext::add_path(Some(&ctx), Some(&path));
    CGContext::fill_path(Some(&ctx));

    let stroke_cg = cg_color([0.0, 0.0, 0.0, 0.65]);
    CGContext::set_stroke_color_with_color(Some(&ctx), Some(&stroke_cg));
    CGContext::set_line_width(Some(&ctx), 1.1);
    CGContext::add_path(Some(&ctx), Some(&path));
    CGContext::stroke_path(Some(&ctx));

    // Centered bold white digit(s) via CoreText.
    let text = number.to_string();
    let font = font_digits(if number >= 10 { 8.5 } else { 9.5 }, weight_semibold());
    let fg = ns_color([0.05, 0.06, 0.08, 0.95]);
    let white = ns_color(WHITE);
    // Use dark ink on bright yellow/cyan/mint badges for maximum WCAG legibility, white on orange/violet/rose.
    let luma = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2];
    let text_color = if luma > 0.58 { fg } else { white };

    let attr = unsafe {
        let keys: [&NSAttributedStringKey; 2] = [NSFontAttributeName, NSForegroundColorAttributeName];
        let values: [&AnyObject; 2] = [&*ptr::from_ref(&*font).cast(), &*ptr::from_ref(&*text_color).cast()];
        let dict = NSDictionary::from_slices(&keys, &values);
        NSAttributedString::new_with_attributes(&NSString::from_str(&text), &dict)
    };
    let line = unsafe {
        let cf: &CFAttributedString = &*ptr::from_ref(&*attr).cast();
        CTLine::with_attributed_string(cf)
    };
    let mut ascent: CGFloat = 0.0;
    let mut descent: CGFloat = 0.0;
    let mut leading: CGFloat = 0.0;
    let tw = unsafe { line.typographic_bounds(&mut ascent, &mut descent, &mut leading) };
    let tx = (width_pt - tw) * 0.5;
    let ty = (height_pt - (ascent + descent)) * 0.5 + descent - 0.25;
    CGContext::set_text_position(Some(&ctx), tx, ty);
    unsafe { line.draw(&ctx) };

    CGBitmapContextCreateImage(Some(&ctx))
}
