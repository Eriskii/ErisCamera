//! Interactive 3D orthographic/isometric optical bench renderer with cutaway glass elements,
//! 3D relativistic black-hole wells, polygonal iris diaphragm, real 3D optical ray bundles,
//! and full-frame sensor plane.

use std::f64::consts::{PI, TAU};

use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::error::OpticsError;
use crate::field::{FieldKind, OpticalField};
use crate::glass::{Glass, LAMBDA_D_NM};
use crate::prescription::{FULL_FRAME_HALF_DIAG_MM, LensPrescription, ParaxialAnalysis};
use crate::surface::{IrisShape, OpticalSurface, SurfaceKind};
use crate::trace::{PreparedLens, Ray3, find_chief_ray_ep_y, trace_ray};

type Vec3 = [f64; 3];

/// Camera and style configuration for the 3D optical bench renderer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lens3dCamera {
    /// Horizontal orbit angle around the optical assembly center in degrees (`-34.0` = classic 3/4 isometric).
    pub yaw_deg: f32,
    /// Vertical elevation pitch in degrees (`22.0` = classic isometric elevation).
    pub pitch_deg: f32,
    /// When `true`, slices away the viewer-facing 90° cutaway quadrant of glass elements
    /// so internal surfaces and rays shine through.
    pub cutaway: bool,
    /// Whether to trace and overlay 3D optical ray fans (0% on-axis, 60% field, 100% corner across X & Y meridians).
    pub show_rays: bool,
    /// Background fill RGBA8 color (e.g. `[10, 15, 26, 255]` for viewer, `[8, 9, 12, 255]` for top photo banner).
    pub background_rgba: [u8; 4],
}

impl Default for Lens3dCamera {
    fn default() -> Self {
        Self::isometric()
    }
}

impl Lens3dCamera {
    /// Classic 3/4 isometric cutaway view (`yaw = -34°`, `pitch = 22°`, cutaway enabled, rays enabled).
    pub fn isometric() -> Self {
        Self { yaw_deg: -34.0, pitch_deg: 22.0, cutaway: true, show_rays: true, background_rgba: [10, 15, 26, 255] }
    }

    /// Isometric cutaway view configured for a photo header banner with a custom background RGBA8 color.
    pub fn banner_iso(bg_rgba: [u8; 4]) -> Self {
        Self { yaw_deg: -34.0, pitch_deg: 22.0, cutaway: true, show_rays: true, background_rgba: bg_rgba }
    }
}

/// Renders an interactive 3D optical bench view of `lens` at `f_stop` as straight RGBA8 bytes (`width * height * 4`).
pub fn render_lens_3d_rgba(
    lens: &LensPrescription,
    f_stop: f64,
    width: u32,
    height: u32,
    camera: Lens3dCamera,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let Some(mut pixmap) = Pixmap::new(width, height) else {
        return vec![0u8; (width as usize).saturating_mul(height as usize).saturating_mul(4)];
    };
    draw_lens_3d_scene(&mut pixmap, lens, f_stop, camera);
    premul_to_straight_rgba(pixmap.data())
}

/// Convenience wrapper rendering a classic isometric cutaway banner view with custom `bg_rgba`.
pub fn render_lens_3d_iso_rgba(
    lens: &LensPrescription,
    f_stop: f64,
    width: u32,
    height: u32,
    bg_rgba: [u8; 4],
) -> Vec<u8> {
    render_lens_3d_rgba(lens, f_stop, width, height, Lens3dCamera::banner_iso(bg_rgba))
}

/// Renders a 3D optical bench view of `lens` at `f_stop` and encodes it as straight RGBA8 PNG bytes.
pub fn render_lens_3d_png(
    lens: &LensPrescription,
    f_stop: f64,
    width: u32,
    height: u32,
    camera: Lens3dCamera,
) -> Result<Vec<u8>, OpticsError> {
    if width == 0 || height == 0 {
        return Err(OpticsError::InvalidConfig(format!("3D diagram dimensions must be positive: {width}x{height}")));
    }
    let mut pixmap = Pixmap::new(width, height)
        .ok_or_else(|| OpticsError::Render(format!("failed to allocate {width}x{height} 3D pixmap")))?;
    draw_lens_3d_scene(&mut pixmap, lens, f_stop, camera);
    encode_pixmap_png(&pixmap)
}

/// Encodes a `tiny_skia::Pixmap` (premultiplied RGBA8) as standard straight RGBA8 PNG bytes.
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

/// Converts premultiplied RGBA8 pixels from `tiny_skia` into straight RGBA8 bytes.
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
            dst[0] = (src[0] as f32 / af).round().clamp(0.0, 255.0) as u8;
            dst[1] = (src[1] as f32 / af).round().clamp(0.0, 255.0) as u8;
            dst[2] = (src[2] as f32 / af).round().clamp(0.0, 255.0) as u8;
            dst[3] = a;
        }
    }
    out
}

#[inline]
fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn len3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: Vec3) -> Vec3 {
    let l = len3(a);
    if l.is_finite() && l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 0.0, 1.0] }
}

/// Constructs an orthonormal pair `(u, v)` spanning the plane perpendicular to unit normal `n`.
fn orthonormal_basis_from_normal(n: Vec3) -> (Vec3, Vec3) {
    let nn = normalize3(n);
    let helper = if nn[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let u = normalize3(cross3(helper, nn));
    let v = normalize3(cross3(nn, u));
    (u, v)
}

/// Orthonormal orthographic isometric camera basis in optical `(x, y, z)` coordinates.
///
/// At `yaw = 0°, pitch = 0°`:
/// - Optical `+Z` maps to screen right (`right = (0, 0, 1)`)
/// - Optical `+Y` maps to screen up (`up = (0, 1, 0)`)
/// - Optical `+X` maps toward the viewer (`back = (1, 0, 0)`)
#[derive(Debug, Clone, Copy)]
struct CameraBasis {
    center_z: f64,
    right: Vec3,
    up: Vec3,
    back: Vec3,
}

impl CameraBasis {
    fn new(center_z: f64, yaw_deg: f32, pitch_deg: f32) -> Self {
        let yaw = if yaw_deg.is_finite() { (yaw_deg as f64).to_radians() } else { (-34.0_f64).to_radians() };
        let pitch = if pitch_deg.is_finite() { (pitch_deg as f64).to_radians() } else { 22.0_f64.to_radians() };
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();

        Self { center_z, right: [-sy, 0.0, cy], up: [-sp * cy, cp, -sp * sy], back: [cp * cy, sp, cp * sy] }
    }

    #[inline]
    fn project_cam(&self, p: Vec3) -> Vec3 {
        let rel = [p[0], p[1], p[2] - self.center_z];
        [dot3(rel, self.right), dot3(rel, self.up), dot3(rel, self.back)]
    }

    #[inline]
    fn normal_cam(&self, n: Vec3) -> Vec3 {
        [dot3(n, self.right), dot3(n, self.up), dot3(n, self.back)]
    }
}

#[derive(Debug, Clone, Copy)]
struct ScreenMapper {
    basis: CameraBasis,
    u_mid: f64,
    v_mid: f64,
    scale: f64,
    cx_px: f64,
    cy_px: f64,
}

impl ScreenMapper {
    #[inline]
    fn project(&self, p: Vec3) -> Option<((f32, f32), f64)> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return None;
        }
        let cam = self.basis.project_cam(p);
        let px = (self.cx_px + (cam[0] - self.u_mid) * self.scale) as f32;
        let py = (self.cy_px - (cam[1] - self.v_mid) * self.scale) as f32;
        if px.is_finite() && py.is_finite() && cam[2].is_finite() { Some(((px, py), cam[2])) } else { None }
    }
}

#[derive(Clone, Copy)]
struct LineStyle {
    color: [u8; 4],
    width: f32,
    layer: i8,
    depth_bias: f64,
}

impl LineStyle {
    #[inline]
    const fn new(color: [u8; 4], width: f32, layer: i8) -> Self {
        Self { color, width, layer, depth_bias: 0.0 }
    }

    #[inline]
    const fn with_bias(mut self, depth_bias: f64) -> Self {
        self.depth_bias = depth_bias;
        self
    }
}

/// Zero-allocation painter-sorted 2D screen primitive.
enum PrimKind {
    Poly { pts: [(f32, f32); 4], len: u8, fill: [u8; 4], stroke: Option<([u8; 4], f32)> },
    Segment { p0: (f32, f32), p1: (f32, f32), color: [u8; 4], width: f32 },
    Circle { cx: f32, cy: f32, radius: f32, fill: Option<[u8; 4]>, stroke: Option<([u8; 4], f32)> },
}

struct DrawPrim {
    /// Camera-space depth (`dot(p, cam_back)`): smaller is further away (drawn first).
    depth: f64,
    /// Secondary ordering tie-breaker for co-planar primitives at identical depth.
    layer: i8,
    kind: PrimKind,
}

struct SceneBuilder {
    mapper: ScreenMapper,
    stroke_scale: f32,
    prims: Vec<DrawPrim>,
}

impl SceneBuilder {
    fn new(mapper: ScreenMapper, width: u32, height: u32) -> Self {
        let min_dim = (width.min(height) as f32).max(1.0);
        let stroke_scale = (min_dim / 360.0).clamp(0.55, 1.35);
        Self { mapper, stroke_scale, prims: Vec::with_capacity(4096) }
    }

    fn push_tri(&mut self, p0: Vec3, p1: Vec3, p2: Vec3, fill: [u8; 4], layer: i8) {
        let Some((xy0, d0)) = self.mapper.project(p0) else {
            return;
        };
        let Some((xy1, d1)) = self.mapper.project(p1) else {
            return;
        };
        let Some((xy2, d2)) = self.mapper.project(p2) else {
            return;
        };
        self.prims.push(DrawPrim {
            depth: (d0 + d1 + d2) / 3.0,
            layer,
            kind: PrimKind::Poly { pts: [xy0, xy1, xy2, (0.0, 0.0)], len: 3, fill, stroke: None },
        });
    }

    fn push_quad(&mut self, pts_3d: [Vec3; 4], fill: [u8; 4], stroke: Option<([u8; 4], f32)>, layer: i8) {
        let mut pts = [(0.0_f32, 0.0_f32); 4];
        let mut depth_sum = 0.0_f64;
        for (i, &p) in pts_3d.iter().enumerate() {
            let Some((xy, d)) = self.mapper.project(p) else {
                return;
            };
            pts[i] = xy;
            depth_sum += d;
        }
        let scaled_stroke = stroke.map(|(col, w)| (col, (w * self.stroke_scale).max(0.45)));
        self.prims.push(DrawPrim {
            depth: depth_sum * 0.25,
            layer,
            kind: PrimKind::Poly { pts, len: 4, fill, stroke: scaled_stroke },
        });
    }

    fn push_segment(&mut self, p0: Vec3, p1: Vec3, style: LineStyle) {
        let Some((xy0, d0)) = self.mapper.project(p0) else {
            return;
        };
        let Some((xy1, d1)) = self.mapper.project(p1) else {
            return;
        };
        self.prims.push(DrawPrim {
            depth: 0.5 * (d0 + d1) + style.depth_bias,
            layer: style.layer,
            kind: PrimKind::Segment {
                p0: xy0,
                p1: xy1,
                color: style.color,
                width: (style.width * self.stroke_scale).max(0.45),
            },
        });
    }

    fn push_subdivided_segment(&mut self, p0: Vec3, p1: Vec3, max_len_mm: f64, style: LineStyle) {
        let seg_len = len3(sub3(p1, p0));
        if !seg_len.is_finite() || seg_len <= 1e-6 {
            return;
        }
        let n_sub = ((seg_len / max_len_mm.max(0.5)).ceil() as usize).clamp(1, 18);
        let mut prev = p0;
        for k in 1..=n_sub {
            let t = k as f64 / n_sub as f64;
            let cur = [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, p0[2] + (p1[2] - p0[2]) * t];
            self.push_segment(prev, cur, style);
            prev = cur;
        }
    }

    fn push_circle_ring(
        &mut self,
        center: Vec3,
        u_axis: Vec3,
        v_axis: Vec3,
        radius: f64,
        segs: usize,
        style: LineStyle,
    ) {
        self.push_ellipse_ring(center, u_axis, v_axis, radius, radius, segs, style);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_ellipse_ring(
        &mut self,
        center: Vec3,
        u_axis: Vec3,
        v_axis: Vec3,
        r_u: f64,
        r_v: f64,
        segs: usize,
        style: LineStyle,
    ) {
        if segs < 3 || !r_u.is_finite() || !r_v.is_finite() || r_u <= 1e-4 || r_v <= 1e-4 {
            return;
        }
        let point_at = |k: usize| -> Vec3 {
            let a = TAU * (k as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            add3(center, add3(scale3(u_axis, r_u * ca), scale3(v_axis, r_v * sa)))
        };
        let mut prev = point_at(0);
        for k in 1..=segs {
            let cur = point_at(k % segs);
            self.push_segment(prev, cur, style);
            prev = cur;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_arc_ring(
        &mut self,
        center: Vec3,
        u_axis: Vec3,
        v_axis: Vec3,
        r_u: f64,
        r_v: f64,
        a0: f64,
        a1: f64,
        segs: usize,
        style: LineStyle,
    ) {
        if segs == 0 || !r_u.is_finite() || !r_v.is_finite() || r_u <= 1e-4 || r_v <= 1e-4 {
            return;
        }
        let point_at = |k: usize| -> Vec3 {
            let t = k as f64 / segs as f64;
            let a = a0 + (a1 - a0) * t;
            let (sa, ca) = a.sin_cos();
            add3(center, add3(scale3(u_axis, r_u * ca), scale3(v_axis, r_v * sa)))
        };
        let mut prev = point_at(0);
        for k in 1..=segs {
            let cur = point_at(k);
            self.push_segment(prev, cur, style);
            prev = cur;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_doppler_ring(
        &mut self,
        center: Vec3,
        pro_axis: Vec3,
        ortho_axis: Vec3,
        r_pro: f64,
        r_ortho: f64,
        segs: usize,
        pro_col: [u8; 4],
        retro_col: [u8; 4],
        pro_width: f32,
        retro_width: f32,
        layer: i8,
    ) {
        if segs < 6 || !r_pro.is_finite() || !r_ortho.is_finite() || r_pro <= 1e-4 || r_ortho <= 1e-4 {
            return;
        }
        let point_at = |a: f64| -> Vec3 {
            let (sa, ca) = a.sin_cos();
            add3(center, add3(scale3(pro_axis, r_pro * ca), scale3(ortho_axis, r_ortho * sa)))
        };
        let lerp_u8 =
            |a: u8, b: u8, t: f64| -> u8 { (a as f64 + (b as f64 - a as f64) * t).round().clamp(0.0, 255.0) as u8 };

        let mut prev = point_at(0.0);
        for k in 0..segs {
            let a0 = TAU * (k as f64 / segs as f64);
            let a1 = TAU * ((k + 1) as f64 / segs as f64);
            let cur = point_at(a1);
            let am = 0.5 * (a0 + a1);
            // Smooth relativistic Doppler beaming: +pro_axis (cos = +1) blazes bright warm-gold,
            // -pro_axis (cos = -1) dims into cool retrograde amber/violet.
            let beam = (0.5 + 0.5 * am.cos()).powf(1.35);
            let col = [
                lerp_u8(retro_col[0], pro_col[0], beam),
                lerp_u8(retro_col[1], pro_col[1], beam),
                lerp_u8(retro_col[2], pro_col[2], beam),
                lerp_u8(retro_col[3], pro_col[3], beam),
            ];
            let width = retro_width + (pro_width - retro_width) * (beam as f32);
            self.push_segment(prev, cur, LineStyle::new(col, width, layer));
            prev = cur;
        }
    }

    fn push_arrow_3d(&mut self, start: Vec3, tip: Vec3, head_len: f64, head_radius: f64, style: LineStyle) {
        let delta = sub3(tip, start);
        let total_len = len3(delta);
        if !total_len.is_finite() || total_len <= 1e-5 {
            return;
        }
        let dir = scale3(delta, 1.0 / total_len);
        self.push_subdivided_segment(start, tip, (total_len * 0.25).max(0.6), style);

        let eff_head = head_len.min(total_len * 0.45).max(0.2);
        let base_center = sub3(tip, scale3(dir, eff_head));
        let (u, v) = orthonormal_basis_from_normal(dir);
        let head_style = LineStyle::new(style.color, (style.width * 0.95).max(0.8), style.layer);
        let n_fins = 4usize;
        let mut ring_pts = [[0.0_f64; 3]; 4];
        for (k, pt) in ring_pts.iter_mut().enumerate() {
            let a = TAU * (k as f64 / n_fins as f64);
            let (sa, ca) = a.sin_cos();
            *pt = add3(base_center, add3(scale3(u, head_radius * ca), scale3(v, head_radius * sa)));
            self.push_segment(tip, *pt, head_style);
        }
        // Subtle cone base ring + filled triangular facets for unmistakable 3D silhouette at all angles.
        for k in 0..n_fins {
            let p0 = ring_pts[k];
            let p1 = ring_pts[(k + 1) % n_fins];
            self.push_tri(tip, p0, p1, style.color, style.layer);
        }
    }

    fn push_screen_circle(
        &mut self,
        center: Vec3,
        radius_px: f32,
        fill: Option<[u8; 4]>,
        stroke: Option<([u8; 4], f32)>,
        layer: i8,
    ) {
        if !radius_px.is_finite() || radius_px <= 0.1 {
            return;
        }
        let Some(((cx, cy), depth)) = self.mapper.project(center) else {
            return;
        };
        let scaled_stroke = stroke.map(|(col, w)| (col, (w * self.stroke_scale).max(0.45)));
        self.prims.push(DrawPrim {
            depth,
            layer,
            kind: PrimKind::Circle { cx, cy, radius: radius_px, fill, stroke: scaled_stroke },
        });
    }

    fn rasterize(mut self, pixmap: &mut Pixmap) {
        self.prims.sort_by(|a, b| a.depth.total_cmp(&b.depth).then_with(|| a.layer.cmp(&b.layer)));

        for prim in self.prims {
            match prim.kind {
                PrimKind::Poly { pts, len, fill, stroke } => {
                    let count = (len as usize).min(4);
                    if count < 3 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(pts[0].0, pts[0].1);
                    for &(x, y) in &pts[1..count] {
                        pb.line_to(x, y);
                    }
                    pb.close();
                    if let Some(path) = pb.finish() {
                        if fill[3] > 0 {
                            let mut paint = Paint::default();
                            paint.set_color_rgba8(fill[0], fill[1], fill[2], fill[3]);
                            paint.anti_alias = true;
                            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                        }
                        if let Some((scol, sw)) = stroke
                            && scol[3] > 0
                        {
                            let mut paint = Paint::default();
                            paint.set_color_rgba8(scol[0], scol[1], scol[2], scol[3]);
                            paint.anti_alias = true;
                            let st = Stroke {
                                width: sw,
                                line_cap: LineCap::Round,
                                line_join: LineJoin::Round,
                                ..Stroke::default()
                            };
                            pixmap.stroke_path(&path, &paint, &st, Transform::identity(), None);
                        }
                    }
                }
                PrimKind::Segment { p0, p1, color, width } => {
                    if color[3] == 0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(p0.0, p0.1);
                    pb.line_to(p1.0, p1.1);
                    if let Some(path) = pb.finish() {
                        let mut paint = Paint::default();
                        paint.set_color_rgba8(color[0], color[1], color[2], color[3]);
                        paint.anti_alias = true;
                        let st =
                            Stroke { width, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() };
                        pixmap.stroke_path(&path, &paint, &st, Transform::identity(), None);
                    }
                }
                PrimKind::Circle { cx, cy, radius, fill, stroke } => {
                    if let Some(path) = PathBuilder::from_circle(cx, cy, radius) {
                        if let Some(fcol) = fill
                            && fcol[3] > 0
                        {
                            let mut paint = Paint::default();
                            paint.set_color_rgba8(fcol[0], fcol[1], fcol[2], fcol[3]);
                            paint.anti_alias = true;
                            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                        }
                        if let Some((scol, sw)) = stroke
                            && scol[3] > 0
                        {
                            let mut paint = Paint::default();
                            paint.set_color_rgba8(scol[0], scol[1], scol[2], scol[3]);
                            paint.anti_alias = true;
                            let st = Stroke { width: sw, line_cap: LineCap::Round, ..Stroke::default() };
                            pixmap.stroke_path(&path, &paint, &st, Transform::identity(), None);
                        }
                    }
                }
            }
        }
    }
}

/// Co-located open-air optical field stage spanning `[z0, z1]`.
struct FieldGroup {
    indices: Vec<usize>,
    z0: f64,
    z1: f64,
    z_mid: f64,
    max_semi: f64,
}

fn collect_field_groups(lens: &LensPrescription, z_positions: &[f64]) -> Vec<FieldGroup> {
    let mut groups = Vec::new();
    let n = lens.surfaces.len();
    let mut i = 0usize;
    while i < n {
        if matches!(lens.surfaces[i].kind, SurfaceKind::Field(_)) {
            let mut indices = vec![i];
            let mut max_semi = lens.surfaces[i].semi_diameter_mm.abs().max(1.0);
            let mut j = i;
            while lens.surfaces[j].thickness_mm <= 1e-6
                && j + 1 < n
                && matches!(lens.surfaces[j + 1].kind, SurfaceKind::Field(_))
            {
                j += 1;
                indices.push(j);
                max_semi = max_semi.max(lens.surfaces[j].semi_diameter_mm.abs().max(1.0));
            }
            let z0 = z_positions[i];
            let z1 = z_positions[j] + lens.surfaces[j].thickness_mm.max(0.0);
            let z_mid = 0.5 * (z0 + z1);
            groups.push(FieldGroup { indices, z0, z1, z_mid, max_semi });
            i = j + 1;
        } else {
            i += 1;
        }
    }
    groups
}

/// Computes the full 3D scene and rasterizes it into `pixmap`.
fn draw_lens_3d_scene(pixmap: &mut Pixmap, lens: &LensPrescription, f_stop: f64, camera: Lens3dCamera) {
    let bg = camera.background_rgba;
    pixmap.fill(Color::from_rgba8(bg[0], bg[1], bg[2], bg[3]));

    let paraxial = lens.analyze_paraxial();
    let ap = lens.aperture_trace_params(&paraxial, f_stop);
    let sensor_z = {
        let sz = lens.sensor_z_mm_at_fstop(f64::INFINITY, ap.eff_f);
        if sz.is_finite() { sz } else { paraxial.total_track_mm }
    };
    let z_positions = lens.surface_z_positions();
    let field_groups = collect_field_groups(lens, &z_positions);

    // Full-frame 36x24 mm sensor half-extents scaled proportionally if sensor_half_diag_mm differs.
    let sensor_diag = if lens.sensor_half_diag_mm.is_finite() && lens.sensor_half_diag_mm > 1.0 {
        lens.sensor_half_diag_mm
    } else {
        FULL_FRAME_HALF_DIAG_MM
    };
    let sensor_scale = sensor_diag / FULL_FRAME_HALF_DIAG_MM;
    let sensor_half_w = 18.0 * sensor_scale;
    let sensor_half_h = 12.0 * sensor_scale;

    let max_semi =
        lens.surfaces.iter().map(|s| s.semi_diameter_mm.abs()).fold(sensor_half_w.max(6.0), f64::max).max(6.0);

    // Determine axial extent of the entire optical assembly (surfaces + fields + sensor).
    let mut z_lo = 0.0_f64;
    let mut z_hi = sensor_z.max(lens.last_surface_z_mm()).max(20.0);
    for (i, surf) in lens.surfaces.iter().enumerate() {
        let zv = z_positions[i];
        z_lo = z_lo.min(zv);
        z_hi = z_hi.max(zv);
        match surf.kind {
            SurfaceKind::Refract { .. } => {
                let z_edge = zv + eval_sag_clamped(surf.kind, surf.semi_diameter_mm.abs());
                z_lo = z_lo.min(z_edge);
                z_hi = z_hi.max(z_edge);
            }
            SurfaceKind::Field(_) => {
                z_hi = z_hi.max(zv + surf.thickness_mm.max(0.0));
            }
            SurfaceKind::Stop => {}
        }
    }
    let z_span = (z_hi - z_lo).abs().max(20.0);
    let z_ray_start = z_lo - 0.14 * z_span;
    let z_axis_min = z_ray_start;
    let z_axis_max = z_hi + 0.06 * z_span;
    let z_center = 0.5 * (z_lo + z_hi);

    let basis = CameraBasis::new(z_center, camera.yaw_deg, camera.pitch_deg);

    // Compute exact physical 3D bounding cube of the optical assembly (glass, stop, black holes, sensor)
    // for CAD corner axis dimension markers (`W`, `H`, `L` in mm).
    let dim_cube = compute_dim_cube(lens, &z_positions, sensor_z, sensor_half_w, sensor_half_h, z_lo, z_hi);
    let bh_layout = compute_bh_assembly_layout(lens, &field_groups);
    let show_dims = pixmap.width() >= 320 && pixmap.height() >= 220;

    // Compute exact projected 2D bounding box across glass, stop, off-axis black holes, fields, and sensor.
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    let mut include_pt = |p: Vec3| {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            let cam = basis.project_cam(p);
            u_min = u_min.min(cam[0]);
            u_max = u_max.max(cam[0]);
            v_min = v_min.min(cam[1]);
            v_max = v_max.max(cam[1]);
        }
    };

    if show_dims {
        let corners = dim_cube.axis_endpoints(&basis);
        for pt in corners {
            include_pt(pt);
        }
    }

    include_pt([0.0, 0.0, z_axis_min]);
    include_pt([0.0, 0.0, z_axis_max]);

    for (i, surf) in lens.surfaces.iter().enumerate() {
        let zv = z_positions[i];
        let r = surf.semi_diameter_mm.abs().max(1.0);
        let z_rim = match surf.kind {
            SurfaceKind::Refract { .. } => zv + eval_sag_clamped(surf.kind, r),
            SurfaceKind::Stop | SurfaceKind::Field(_) => zv,
        };
        include_pt([0.0, 0.0, zv]);
        for k in 0..16 {
            let a = TAU * (k as f64 / 16.0);
            let (sa, ca) = a.sin_cos();
            include_pt([r * ca, r * sa, z_rim]);
        }
    }

    // Explicitly include stop outer ring & all optical field groups (including off-axis black holes!).
    if let Some(stop_idx) = lens.stop_index() {
        let z_stop = z_positions[stop_idx];
        let outer_r = (lens.surfaces[stop_idx].semi_diameter_mm.abs() * 1.12).max(ap.stop_radius + 3.0);
        for k in 0..16 {
            let a = TAU * (k as f64 / 16.0);
            let (sa, ca) = a.sin_cos();
            include_pt([outer_r * ca, outer_r * sa, z_stop]);
        }
    }

    for group in &field_groups {
        for &idx in &group.indices {
            let SurfaceKind::Field(field) = lens.surfaces[idx].kind else {
                continue;
            };
            if field.kind.is_black_hole() {
                let r_core = black_hole_core_radius_in_assembly(field, bh_layout);
                let halo = r_core * if bh_layout.is_dense() { 2.15 } else { 2.85 };
                let bx = field.offset_x_mm;
                let by = field.offset_y_mm;
                let bz = group.z_mid;
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        for sz in [-1.0, 1.0] {
                            include_pt([bx + sx * halo, by + sy * halo, bz + sz * halo]);
                        }
                    }
                }
                if field.kind.supports_spin() || field.effective_spin().abs() > 1e-3 {
                    let (spin_dir, _) = kerr_spin_and_prograde_axes(field);
                    let tip_r = r_core * 3.15;
                    include_pt(add3([bx, by, bz], scale3(spin_dir, tip_r)));
                    include_pt(sub3([bx, by, bz], scale3(spin_dir, r_core * 2.0)));
                }
            } else {
                let r = lens.surfaces[idx].semi_diameter_mm.abs().max(1.0);
                for z_end in [group.z0, group.z1] {
                    for k in 0..8 {
                        let a = TAU * (k as f64 / 8.0);
                        let (sa, ca) = a.sin_cos();
                        include_pt([field.offset_x_mm + r * ca, field.offset_y_mm + r * sa, z_end]);
                    }
                }
            }
        }
    }

    // Full-frame sensor corners.
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            include_pt([sx * sensor_half_w, sy * sensor_half_h, sensor_z]);
        }
    }

    if !u_min.is_finite() || !u_max.is_finite() || !v_min.is_finite() || !v_max.is_finite() {
        u_min = -25.0;
        u_max = 25.0;
        v_min = -20.0;
        v_max = 20.0;
    }

    let u_span = (u_max - u_min).max(10.0);
    let v_span = (v_max - v_min).max(10.0);
    let pad_frac = if pixmap.width().min(pixmap.height()) < 120 { 0.08 } else { 0.10 };
    let avail_w = (pixmap.width() as f64) * (1.0 - 2.0 * pad_frac);
    let avail_h = (pixmap.height() as f64) * (1.0 - 2.0 * pad_frac);
    let scale = (avail_w / u_span).min(avail_h / v_span).max(1e-3);

    let mapper = ScreenMapper {
        basis,
        u_mid: 0.5 * (u_min + u_max),
        v_mid: 0.5 * (v_min + v_max),
        scale,
        cx_px: 0.5 * pixmap.width() as f64,
        cy_px: 0.5 * pixmap.height() as f64,
    };

    let mut scene = SceneBuilder::new(mapper, pixmap.width(), pixmap.height());
    let show_ticks = pixmap.width().min(pixmap.height()) >= 120;

    // 1. 3D optical axis.
    emit_optical_axis(&mut scene, z_axis_min, z_axis_max, z_span, show_ticks);

    // 2. 3D revolved glass elements (front face, rear face, rim, cutaway walls, wireframes, aspheres).
    for i in 0..lens.surfaces.len().saturating_sub(1) {
        let s0 = &lens.surfaces[i];
        if matches!(s0.kind, SurfaceKind::Refract { .. }) && !s0.glass.is_air() {
            let s1 = &lens.surfaces[i + 1];
            emit_glass_element(&mut scene, s0, z_positions[i], s1, z_positions[i + 1], camera.cutaway);
        }
    }

    // 3. 3D open-air optical force fields (black holes, GRIN, vortex, prism, acoustic waves).
    emit_optical_field_groups(&mut scene, lens, &field_groups, bh_layout);

    // 4. 3D polygonal iris aperture stop.
    if let Some(stop_idx) = lens.stop_index() {
        emit_iris_stop(
            &mut scene,
            z_positions[stop_idx],
            lens.surfaces[stop_idx].semi_diameter_mm.abs(),
            ap.stop_radius,
            ap.open_fraction,
            lens.iris,
            max_semi,
        );
    }

    // 5. Real 3D optical ray bundles (on-axis X & Y meridians + 60% field + 100% corner).
    if camera.show_rays {
        let ray_ctx = RayBundleCtx {
            paraxial: &paraxial,
            r_ep: ap.trace_r_ep,
            stop_radius: ap.stop_radius,
            open_fraction: ap.open_fraction,
            z_ray_start,
            sensor_z,
            sensor_half_h,
        };
        emit_3d_ray_bundles(&mut scene, lens, &ray_ctx);
    }

    // 6. 3D Full-Frame 36x24 mm golden sensor plane with 3x2 grid.
    emit_sensor_plane(&mut scene, sensor_z, sensor_half_w, sensor_half_h);

    // 6b. CAD bounding-cube corner axis dimension lines (one line per axis X, Y, Z).
    if show_dims {
        emit_dimension_axes(&mut scene, &dim_cube, &basis);
    }

    // 7. Painter-sort back-to-front and rasterize into pixmap.
    scene.rasterize(pixmap);

    // 8. Crisp vector CAD dimension labels alongside the 3 corner axis lines.
    if show_dims {
        draw_dimension_labels(pixmap, &mapper, &dim_cube, &basis);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_dim_cube(
    lens: &LensPrescription,
    z_positions: &[f64],
    sensor_z: f64,
    sensor_half_w: f64,
    sensor_half_h: f64,
    z_lo: f64,
    z_hi: f64,
) -> DimCube {
    let mut bx_min = -sensor_half_w;
    let mut bx_max = sensor_half_w;
    let mut by_min = -sensor_half_h;
    let mut by_max = sensor_half_h;
    let mut bz_min = z_lo.min(sensor_z);
    let mut bz_max = z_hi.max(sensor_z);

    for (i, surf) in lens.surfaces.iter().enumerate() {
        let zv = z_positions[i];
        let r = surf.semi_diameter_mm.abs();
        match surf.kind {
            SurfaceKind::Refract { .. } if !surf.glass.is_air() || i > 0 => {
                bx_min = bx_min.min(-r);
                bx_max = bx_max.max(r);
                by_min = by_min.min(-r);
                by_max = by_max.max(r);
                let z_edge = zv + eval_sag_clamped(surf.kind, r);
                bz_min = bz_min.min(zv).min(z_edge);
                bz_max = bz_max.max(zv).max(z_edge);
            }
            SurfaceKind::Stop => {
                bx_min = bx_min.min(-r);
                bx_max = bx_max.max(r);
                by_min = by_min.min(-r);
                by_max = by_max.max(r);
                bz_min = bz_min.min(zv);
                bz_max = bz_max.max(zv);
            }
            SurfaceKind::Field(field) => {
                if field.kind.is_black_hole() {
                    bx_min = bx_min.min(field.offset_x_mm);
                    bx_max = bx_max.max(field.offset_x_mm);
                    by_min = by_min.min(field.offset_y_mm);
                    by_max = by_max.max(field.offset_y_mm);
                } else {
                    bx_min = bx_min.min(field.offset_x_mm - r);
                    bx_max = bx_max.max(field.offset_x_mm + r);
                    by_min = by_min.min(field.offset_y_mm - r);
                    by_max = by_max.max(field.offset_y_mm + r);
                }
                bz_min = bz_min.min(zv);
                bz_max = bz_max.max(zv + surf.thickness_mm.max(0.0));
            }
            SurfaceKind::Refract { .. } => {}
        }
    }

    DimCube { x_min: bx_min, x_max: bx_max, y_min: by_min, y_max: by_max, z_min: bz_min, z_max: bz_max }
}

#[derive(Debug, Clone, Copy)]
struct DimCube {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    z_max: f64,
}

#[derive(Debug, Clone, Copy)]
struct DimAxisSeg {
    a: Vec3,
    b: Vec3,
    len_mm: f64,
    axis: &'static str,
    color: [u8; 4],
}

impl DimCube {
    fn corner_and_margin(&self, basis: &CameraBasis) -> (Vec3, Vec3, f64) {
        let span = (self.x_max - self.x_min).max(self.y_max - self.y_min).max(self.z_max - self.z_min).max(20.0);
        let pad = (span * 0.075).clamp(3.0, 14.0);
        // Place the shared axis origin at the screen-leftmost, bottom outer corner of the bounding
        // cube so the vertical Y ruler stands cleanly outside the lens silhouette and X / Z frame
        // the bottom edges without cutting across the optical interior.
        let sx = if basis.right[0] >= 0.0 { -1.0 } else { 1.0 };
        let sy = -1.0;
        let sz = if basis.right[2] >= 0.0 { -1.0 } else { 1.0 };
        let cx = if sx < 0.0 { self.x_min - pad } else { self.x_max + pad };
        let cy = self.y_min - pad;
        let cz = if sz < 0.0 { self.z_min - pad } else { self.z_max + pad };
        ([cx, cy, cz], [sx, sy, sz], pad)
    }

    fn axis_segments(&self, basis: &CameraBasis) -> [DimAxisSeg; 3] {
        let ([cx, cy, cz], _, _) = self.corner_and_margin(basis);
        let dx = (self.x_max - self.x_min).max(0.0);
        let dy = (self.y_max - self.y_min).max(0.0);
        let dz = (self.z_max - self.z_min).max(0.0);
        [
            DimAxisSeg {
                a: [self.x_min, cy, cz],
                b: [self.x_max, cy, cz],
                len_mm: dx,
                axis: "X",
                color: [232, 138, 138, 200],
            },
            DimAxisSeg {
                a: [cx, self.y_min, cz],
                b: [cx, self.y_max, cz],
                len_mm: dy,
                axis: "Y",
                color: [122, 222, 168, 200],
            },
            DimAxisSeg {
                a: [cx, cy, self.z_min],
                b: [cx, cy, self.z_max],
                len_mm: dz,
                axis: "Z",
                color: [132, 194, 246, 200],
            },
        ]
    }

    fn axis_endpoints(&self, basis: &CameraBasis) -> [Vec3; 7] {
        let (corner, _, _) = self.corner_and_margin(basis);
        let segs = self.axis_segments(basis);
        [corner, segs[0].a, segs[0].b, segs[1].a, segs[1].b, segs[2].a, segs[2].b]
    }
}

fn emit_dimension_axes(scene: &mut SceneBuilder, cube: &DimCube, basis: &CameraBasis) {
    let (_, [sx, sy, sz], pad) = cube.corner_and_margin(basis);
    let tick = (pad * 0.42).clamp(1.5, 5.5);
    let segs = cube.axis_segments(basis);

    // Subtle corner-origin guide brackets connecting the offset axis lines at the cube corner.
    let (corner, _, _) = cube.corner_and_margin(basis);
    let guide_style = LineStyle::new([130, 152, 186, 82], 0.85, -3);
    let near_x = if sx < 0.0 { cube.x_min } else { cube.x_max };
    let near_z = if sz < 0.0 { cube.z_min } else { cube.z_max };
    scene.push_segment(corner, [near_x, corner[1], corner[2]], guide_style);
    scene.push_segment(corner, [corner[0], cube.y_min, corner[2]], guide_style);
    scene.push_segment(corner, [corner[0], corner[1], near_z], guide_style);

    for (idx, seg) in segs.into_iter().enumerate() {
        if seg.len_mm < 0.5 {
            continue;
        }
        let col = seg.color;
        let line_style = LineStyle::new(col, 1.25, -2);
        let tick_style = LineStyle::new([col[0], col[1], col[2], 185], 1.1, -2);
        scene.push_segment(seg.a, seg.b, line_style);

        // Crisp perpendicular end-ticks pointing inward toward the physical lens boundary.
        let (t0, t1) = match idx {
            0 => ([0.0, -sy * tick, 0.0], [0.0, 0.0, -sz * tick]),
            1 => ([-sx * tick, 0.0, 0.0], [0.0, 0.0, -sz * tick]),
            _ => ([-sx * tick, 0.0, 0.0], [0.0, -sy * tick, 0.0]),
        };
        for end in [seg.a, seg.b] {
            scene.push_segment(sub3(end, scale3(t0, 0.35)), add3(end, t0), tick_style);
            scene.push_segment(sub3(end, scale3(t1, 0.35)), add3(end, t1), tick_style);
        }
    }
}

fn draw_dimension_labels(pixmap: &mut Pixmap, mapper: &ScreenMapper, cube: &DimCube, basis: &CameraBasis) {
    let segs = cube.axis_segments(basis);
    let center_px = mapper
        .project([0.0, 0.0, mapper.basis.center_z])
        .map_or((pixmap.width() as f32 * 0.5, pixmap.height() as f32 * 0.5), |(p, _)| p);
    let char_h = (pixmap.height() as f32 * 0.017).clamp(8.0, 14.0);
    let pad_edge = 8.0_f32;

    for seg in segs {
        if seg.len_mm < 0.5 {
            continue;
        }
        let (Some((pa, _)), Some((pb, _))) = (mapper.project(seg.a), mapper.project(seg.b)) else {
            continue;
        };
        let seg_px = (pb.0 - pa.0).hypot(pb.1 - pa.1);
        if seg_px < 18.0 {
            continue;
        }

        let label = format!("{} {:.1}mm", seg.axis, seg.len_mm);
        let col = seg.color;
        let text_w = cad_label_width(&label, char_h);

        let mid_x = 0.5 * (pa.0 + pb.0);
        let mid_y = 0.5 * (pa.1 + pb.1);
        // Push label outward perpendicular to the segment away from the optical center.
        let mut nx = -(pb.1 - pa.1) / seg_px;
        let mut ny = (pb.0 - pa.0) / seg_px;
        let out_dot = nx * (mid_x - center_px.0) + ny * (mid_y - center_px.1);
        if out_dot < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        let offset = char_h * 1.15;
        let cx = (mid_x + nx * offset).clamp(pad_edge + text_w * 0.5, pixmap.width() as f32 - pad_edge - text_w * 0.5);
        let cy = (mid_y + ny * offset).clamp(pad_edge + char_h * 0.6, pixmap.height() as f32 - pad_edge - char_h * 0.6);

        // Subtle translucent dark pill backing so the dimension text is always crisp.
        let pill_pad_x = char_h * 0.45;
        let pill_pad_y = char_h * 0.30;
        if let Some(rect) = tiny_skia::Rect::from_xywh(
            cx - text_w * 0.5 - pill_pad_x,
            cy - char_h * 0.5 - pill_pad_y,
            text_w + 2.0 * pill_pad_x,
            char_h + 2.0 * pill_pad_y,
        ) {
            let mut bg = Paint::default();
            bg.set_color_rgba8(10, 14, 22, 185);
            pixmap.fill_rect(rect, &bg, Transform::identity(), None);
        }

        draw_cad_label(pixmap, &label, cx - text_w * 0.5, cy - char_h * 0.5, char_h, [col[0], col[1], col[2], 235]);
    }
}

fn cad_label_width(text: &str, h: f32) -> f32 {
    let cw = h * 0.58;
    let adv = h * 0.74;
    let mut w = 0.0_f32;
    for ch in text.chars() {
        w += match ch {
            ' ' => h * 0.38,
            '.' => h * 0.30,
            'm' => h * 0.84,
            _ => adv,
        };
    }
    (w - (adv - cw)).max(0.0)
}

fn draw_cad_label(pixmap: &mut Pixmap, text: &str, start_x: f32, top_y: f32, h: f32, rgba: [u8; 4]) {
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: (h * 0.135).clamp(1.0, 2.0),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };

    let cw = h * 0.58;
    let mut x = start_x;
    let mut pb = PathBuilder::new();
    let mut seg = |x0: f32, y0: f32, x1: f32, y1: f32| {
        pb.move_to(x0, y0);
        pb.line_to(x1, y1);
    };

    for ch in text.chars() {
        let y0 = top_y;
        let ym = top_y + h * 0.5;
        let y1 = top_y + h;
        let xm = x + cw * 0.5;
        let xr = x + cw;
        match ch {
            'X' => {
                seg(x, y0, xr, y1);
                seg(xr, y0, x, y1);
                x += h * 0.74;
            }
            'Y' => {
                seg(x, y0, xm, ym);
                seg(xr, y0, xm, ym);
                seg(xm, ym, xm, y1);
                x += h * 0.74;
            }
            'Z' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, x, y1);
                seg(x, y1, xr, y1);
                x += h * 0.74;
            }
            'm' => {
                let mw = h * 0.70;
                let yt = top_y + h * 0.34;
                seg(x, yt, x, y1);
                seg(x, yt, x + mw * 0.5, yt);
                seg(x + mw * 0.5, yt, x + mw * 0.5, y1);
                seg(x + mw * 0.5, yt, x + mw, yt);
                seg(x + mw, yt, x + mw, y1);
                x += h * 0.84;
            }
            '.' => {
                seg(x + h * 0.10, y1 - h * 0.06, x + h * 0.10, y1);
                x += h * 0.30;
            }
            ' ' => {
                x += h * 0.38;
            }
            '0' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, xr, y1);
                seg(xr, y1, x, y1);
                seg(x, y1, x, y0);
                x += h * 0.74;
            }
            '1' => {
                seg(xm, y0, xm, y1);
                seg(x + cw * 0.2, y0 + h * 0.22, xm, y0);
                seg(x + cw * 0.15, y1, xr - cw * 0.15, y1);
                x += h * 0.74;
            }
            '2' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, xr, ym);
                seg(xr, ym, x, ym);
                seg(x, ym, x, y1);
                seg(x, y1, xr, y1);
                x += h * 0.74;
            }
            '3' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, xr, y1);
                seg(x, ym, xr, ym);
                seg(x, y1, xr, y1);
                x += h * 0.74;
            }
            '4' => {
                seg(x, y0, x, ym);
                seg(x, ym, xr, ym);
                seg(xr, y0, xr, y1);
                x += h * 0.74;
            }
            '5' => {
                seg(xr, y0, x, y0);
                seg(x, y0, x, ym);
                seg(x, ym, xr, ym);
                seg(xr, ym, xr, y1);
                seg(xr, y1, x, y1);
                x += h * 0.74;
            }
            '6' => {
                seg(xr, y0, x, y0);
                seg(x, y0, x, y1);
                seg(x, ym, xr, ym);
                seg(xr, ym, xr, y1);
                seg(xr, y1, x, y1);
                x += h * 0.74;
            }
            '7' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, xm, y1);
                x += h * 0.74;
            }
            '8' => {
                seg(x, y0, xr, y0);
                seg(xr, y0, xr, y1);
                seg(xr, y1, x, y1);
                seg(x, y1, x, y0);
                seg(x, ym, xr, ym);
                x += h * 0.74;
            }
            '9' => {
                seg(xr, y1, xr, y0);
                seg(xr, y0, x, y0);
                seg(x, y0, x, ym);
                seg(x, ym, xr, ym);
                seg(x, y1, xr, y1);
                x += h * 0.74;
            }
            _ => {
                x += h * 0.65;
            }
        }
    }

    if let Some(path) = pb.finish() {
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn emit_optical_axis(scene: &mut SceneBuilder, z_min: f64, z_max: f64, z_span: f64, show_ticks: bool) {
    let dash_len = (z_span / 26.0).max(1.8);
    let gap_len = dash_len * 0.65;
    let step = dash_len + gap_len;
    let dash_style = LineStyle::new([66, 92, 132, 155], 0.95, -2);

    let mut z = z_min;
    while z < z_max {
        let z_end = (z + dash_len).min(z_max);
        scene.push_segment([0.0, 0.0, z], [0.0, 0.0, z_end], dash_style);
        z += step;
    }

    if show_ticks {
        let tick_step = if z_span > 500.0 {
            (z_span / 10.0).round().max(50.0)
        } else if z_span > 120.0 {
            20.0
        } else {
            10.0
        };
        let tick_r = (z_span * 0.015).clamp(0.9, 1.8);
        let tick_style = LineStyle::new([80, 110, 156, 128], 0.8, -2);
        let start_k = (z_min / tick_step).ceil() as i32;
        let end_k = (z_max / tick_step).floor() as i32;
        for k in start_k..=end_k {
            let zm = k as f64 * tick_step;
            scene.push_segment([0.0, -tick_r, zm], [0.0, tick_r, zm], tick_style);
            scene.push_segment([-tick_r, 0.0, zm], [tick_r, 0.0, zm], tick_style);
        }
    }
}

fn eval_sag_clamped(kind: SurfaceKind, r: f64) -> f64 {
    let r_abs = r.abs();
    if let Some(s) = kind.sag(r_abs)
        && s.is_finite()
    {
        return s;
    }
    let mut lo = 0.0_f64;
    let mut hi = r_abs;
    let mut best = 0.0_f64;
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if let Some(s) = kind.sag(mid)
            && s.is_finite()
        {
            best = s;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

fn surface_normal(kind: SurfaceKind, x: f64, y: f64, is_front: bool) -> Vec3 {
    let r2 = x * x + y * y;
    let slope = kind.sag_slope_over_r(r2).filter(|v| v.is_finite()).unwrap_or(0.0);
    if is_front { normalize3([slope * x, slope * y, -1.0]) } else { normalize3([-slope * x, -slope * y, 1.0]) }
}

fn is_aspheric(kind: SurfaceKind) -> bool {
    matches!(kind, SurfaceKind::Refract { asphere: Some(a), .. } if !a.is_spherical())
}

fn glass_base_rgb(g: &Glass) -> [u8; 3] {
    if g.n_d < 0.0 {
        [218, 92, 240] // Veselago negative-index metamaterial: vibrant magenta-violet
    } else if g.is_thoriated() {
        [244, 210, 54] // Radioactive thoriated optical glass (ThO₂): luminous uranium-amber gold
    } else if g.is_fluorite_ed() {
        [98, 238, 198] // Crystalline fluorite / ED crown (CaF₂, N-FK51A): emerald-mint crystal
    } else if g.name == "Liquid Cheddar" {
        [248, 174, 48] // Melted cheddar emulsion: warm cheddar-amber
    } else if g.name == "Melted Mozzarella" {
        [246, 232, 184] // Melted mozzarella emulsion: creamy ivory-gold
    } else if g.n_d > 2.2 {
        [246, 198, 86] // Unobtainium / ultra-high index: warm gold
    } else if g.n_d > 1.0 && g.n_d <= 1.42 {
        [62, 212, 240] // Water (H2O) / low-index: crystal aqua
    } else if g.v_d < 40.0 {
        [152, 126, 246] // High-dispersion flint: indigo-violet
    } else if g.n_d >= 1.72 {
        [76, 204, 228] // High-index lanthanum: cyan-teal
    } else {
        [98, 178, 248] // Optical crown: ice-blue
    }
}

fn glass_outline_rgb(g: &Glass) -> [u8; 3] {
    let base = glass_base_rgb(g);
    [(base[0] as u16 + 46).min(255) as u8, (base[1] as u16 + 44).min(255) as u8, (base[2] as u16 + 38).min(255) as u8]
}

fn shade_glass_surface(base_rgb: [u8; 3], normal_world: Vec3, basis: &CameraBasis, is_cutaway_wall: bool) -> [u8; 4] {
    let mut nc = normalize3(basis.normal_cam(normal_world));
    let side_factor = if nc[2] < 0.0 {
        nc = [-nc[0], -nc[1], -nc[2]];
        0.84
    } else {
        1.0
    };

    // Camera-space directional key + cool fill + Blinn-Phong specular + Fresnel rim glow.
    let l_key = normalize3([-0.42, 0.72, 0.55]);
    let l_fill = normalize3([0.55, -0.32, 0.77]);
    let half_vec = normalize3([l_key[0], l_key[1], l_key[2] + 1.0]);

    let ndotv = nc[2].clamp(0.0, 1.0);
    let fresnel = (1.0 - ndotv).powf(2.35);
    let diff_key = dot3(nc, l_key).max(0.0);
    let diff_fill = dot3(nc, l_fill).max(0.0);
    let spec = dot3(nc, half_vec).max(0.0).powf(18.0);

    let shade = if is_cutaway_wall {
        (0.68 + 0.34 * diff_key + 0.14 * diff_fill + 0.18 * fresnel) * side_factor
    } else {
        (0.46 + 0.44 * diff_key + 0.16 * diff_fill + 0.36 * fresnel) * side_factor
    };

    let spec_boost = spec * if is_cutaway_wall { 72.0 } else { 112.0 };
    let rim_boost = fresnel * if is_cutaway_wall { 24.0 } else { 38.0 };

    let r = (base_rgb[0] as f64 * shade + spec_boost + rim_boost * 0.72).clamp(0.0, 255.0) as u8;
    let g = (base_rgb[1] as f64 * shade + spec_boost + rim_boost * 0.88).clamp(0.0, 255.0) as u8;
    let b = (base_rgb[2] as f64 * shade + spec_boost + rim_boost).clamp(0.0, 255.0) as u8;

    let alpha = if is_cutaway_wall {
        (118.0 + 18.0 * diff_key).clamp(115.0, 136.0) as u8
    } else {
        (65.0 + 58.0 * fresnel + 16.0 * spec).clamp(65.0, 135.0) as u8
    };

    [r, g, b, alpha]
}

fn emit_glass_element(
    scene: &mut SceneBuilder,
    s0: &OpticalSurface,
    z0: f64,
    s1: &OpticalSurface,
    z1: f64,
    cutaway: bool,
) {
    const N_SEG: usize = 36;
    const N_RAD: usize = 4;

    let r0 = s0.semi_diameter_mm.abs().max(0.5);
    let r1 = s1.semi_diameter_mm.abs().max(0.5);
    let base_rgb = glass_base_rgb(&s0.glass);
    let outline_rgb = glass_outline_rgb(&s0.glass);
    let basis = scene.mapper.basis;

    // Cutaway sweeps 270° from phi = 0 (top +Y) through -X and -Y to phi = 3π/2 (front +X),
    // cleanly removing the viewer-facing upper-front 90° quadrant (x > 0, y > 0).
    let phi_max = if cutaway { 1.5 * PI } else { TAU };
    let ring_pt = |r: f64, phi: f64, zv: f64, kind: SurfaceKind| -> Vec3 {
        let x = -r * phi.sin();
        let y = r * phi.cos();
        let z = zv + eval_sag_clamped(kind, r);
        [x, y, z]
    };

    // 1. Revolved front & rear curved optical surfaces.
    for (surf, zv, r_max, is_front) in [(s0, z0, r0, true), (s1, z1, r1, false)] {
        for ir in 0..N_RAD {
            let ra = r_max * (ir as f64 / N_RAD as f64);
            let rb = r_max * ((ir + 1) as f64 / N_RAD as f64);
            let rm = 0.5 * (ra + rb);
            for ia in 0..N_SEG {
                let phi0 = phi_max * (ia as f64 / N_SEG as f64);
                let phi1 = phi_max * ((ia + 1) as f64 / N_SEG as f64);
                let phim = 0.5 * (phi0 + phi1);

                let xm = -rm * phim.sin();
                let ym = rm * phim.cos();
                let normal = surface_normal(surf.kind, xm, ym, is_front);
                let fill = shade_glass_surface(base_rgb, normal, &basis, false);

                if ir == 0 {
                    let p_c = [0.0, 0.0, zv];
                    let p_b0 = ring_pt(rb, phi0, zv, surf.kind);
                    let p_b1 = ring_pt(rb, phi1, zv, surf.kind);
                    scene.push_tri(p_c, p_b0, p_b1, fill, 0);
                } else {
                    let p_a0 = ring_pt(ra, phi0, zv, surf.kind);
                    let p_b0 = ring_pt(rb, phi0, zv, surf.kind);
                    let p_b1 = ring_pt(rb, phi1, zv, surf.kind);
                    let p_a1 = ring_pt(ra, phi1, zv, surf.kind);
                    scene.push_quad([p_a0, p_b0, p_b1, p_a1], fill, None, 0);
                }
            }
        }
    }

    // 2. Outer cylindrical / frustum rim connecting front edge to rear edge.
    let z0_edge = z0 + eval_sag_clamped(s0.kind, r0);
    let z1_edge = z1 + eval_sag_clamped(s1.kind, r1);
    let dz_rim = z1_edge - z0_edge;
    let dr_rim = r1 - r0;

    for ia in 0..N_SEG {
        let phi0 = phi_max * (ia as f64 / N_SEG as f64);
        let phi1 = phi_max * ((ia + 1) as f64 / N_SEG as f64);
        let phim = 0.5 * (phi0 + phi1);

        let p00 = [-r0 * phi0.sin(), r0 * phi0.cos(), z0_edge];
        let p01 = [-r0 * phi1.sin(), r0 * phi1.cos(), z0_edge];
        let p11 = [-r1 * phi1.sin(), r1 * phi1.cos(), z1_edge];
        let p10 = [-r1 * phi0.sin(), r1 * phi0.cos(), z1_edge];

        let rad_out = [-phim.sin(), phim.cos(), 0.0];
        let normal =
            if dz_rim.abs() > 1e-4 { normalize3([rad_out[0] * dz_rim, rad_out[1] * dz_rim, -dr_rim]) } else { rad_out };
        let fill = shade_glass_surface(base_rgb, normal, &basis, false);
        scene.push_quad([p00, p01, p11, p10], fill, None, 0);
    }

    // 3. Crisp circular rim wireframe arcs (with mint-cyan glow for aspheric surfaces).
    let asph0 = is_aspheric(s0.kind);
    let asph1 = is_aspheric(s1.kind);
    let asph_rim = LineStyle::new([96, 255, 226, 230], 1.75, 3);
    let std_rim = LineStyle::new([outline_rgb[0], outline_rgb[1], outline_rgb[2], 205], 1.05, 1);

    for (r_edge, z_edge, is_asph) in [(r0, z0_edge, asph0), (r1, z1_edge, asph1)] {
        let style = if is_asph { asph_rim } else { std_rim };
        for ia in 0..N_SEG {
            let phi0 = phi_max * (ia as f64 / N_SEG as f64);
            let phi1 = phi_max * ((ia + 1) as f64 / N_SEG as f64);
            let pa = [-r_edge * phi0.sin(), r_edge * phi0.cos(), z_edge];
            let pb = [-r_edge * phi1.sin(), r_edge * phi1.cos(), z_edge];
            scene.push_segment(pa, pb, style);
        }
    }

    // Subtle longitudinal meridian wireframe ribs so full 360° glass silhouettes read cleanly too.
    let meridian_phis: &[f64] = if cutaway { &[0.5 * PI, PI] } else { &[0.0, 0.5 * PI, PI, 1.5 * PI] };
    let rib_edge_style = LineStyle::new([outline_rgb[0], outline_rgb[1], outline_rgb[2], 108], 0.85, 1);
    let rib_face_style = LineStyle::new([outline_rgb[0], outline_rgb[1], outline_rgb[2], 108], 0.80, 1);
    let rib_asph_style = LineStyle::new([96, 255, 226, 190], 1.25, 2);

    for &phi in meridian_phis {
        let p_f_edge = [-r0 * phi.sin(), r0 * phi.cos(), z0_edge];
        let p_r_edge = [-r1 * phi.sin(), r1 * phi.cos(), z1_edge];
        scene.push_segment(p_f_edge, p_r_edge, rib_edge_style);

        for (surf, zv, r_max, is_asph) in [(s0, z0, r0, asph0), (s1, z1, r1, asph1)] {
            let style = if is_asph { rib_asph_style } else { rib_face_style };
            let mut prev = ring_pt(0.0, phi, zv, surf.kind);
            for k in 1..=8 {
                let r = r_max * (k as f64 / 8.0);
                let cur = ring_pt(r, phi, zv, surf.kind);
                scene.push_segment(prev, cur, style);
                prev = cur;
            }
        }
    }

    // 4. Two crisp radial cutaway cross-section walls (at phi = 0 along +Y and phi = 3π/2 along +X).
    if cutaway {
        let wall_specs: [(f64, Vec3); 2] = [
            (0.0, [1.0, 0.0, 0.0]),      // Vertical Y-Z cutaway wall (x = 0, y >= 0), normal toward +X
            (1.5 * PI, [0.0, 1.0, 0.0]), // Horizontal X-Z cutaway wall (y = 0, x >= 0), normal toward +Y
        ];
        let cut_edge_style = LineStyle::new([outline_rgb[0], outline_rgb[1], outline_rgb[2], 238], 1.35, 2);
        let cut_axis_style = LineStyle::new([outline_rgb[0], outline_rgb[1], outline_rgb[2], 238], 1.10, 2);
        let cut_asph_style = LineStyle::new([96, 255, 226, 245], 1.85, 3);
        let n_wall = 10usize;

        for (phi, wall_normal) in wall_specs {
            let wall_fill = shade_glass_surface(base_rgb, wall_normal, &basis, true);
            for k in 0..n_wall {
                let fa = k as f64 / n_wall as f64;
                let fb = (k + 1) as f64 / n_wall as f64;

                let pf0 = ring_pt(r0 * fa, phi, z0, s0.kind);
                let pf1 = ring_pt(r0 * fb, phi, z0, s0.kind);
                let pr1 = ring_pt(r1 * fb, phi, z1, s1.kind);
                let pr0 = ring_pt(r1 * fa, phi, z1, s1.kind);
                scene.push_quad([pf0, pf1, pr1, pr0], wall_fill, None, 0);

                // Crisp front & rear cross-section profile curves (mint-cyan on aspheres).
                scene.push_segment(pf0, pf1, if asph0 { cut_asph_style } else { cut_edge_style });
                scene.push_segment(pr0, pr1, if asph1 { cut_asph_style } else { cut_edge_style });
            }

            // Outer rim edge and inner optical-axis edge of the cutaway wall.
            let p_front_rim = ring_pt(r0, phi, z0, s0.kind);
            let p_rear_rim = ring_pt(r1, phi, z1, s1.kind);
            scene.push_segment(p_front_rim, p_rear_rim, cut_edge_style);
            scene.push_segment([0.0, 0.0, z0], [0.0, 0.0, z1], cut_axis_style);
        }
    }
}

/// Evaluates the exact inner iris opening radius at polar angle `theta = atan2(y, x)` matching `IrisShape::contains_point`.
fn iris_inner_radius(iris: IrisShape, theta: f64, stop_radius: f64, open_fraction: f64) -> f64 {
    if stop_radius <= 0.0 {
        return 0.0;
    }
    if iris.blades < 3 || open_fraction >= 0.995 || iris.roundness >= 0.999 {
        return stop_radius;
    }
    let blade_engagement = ((1.0 - open_fraction.clamp(0.0, 1.0)) / 0.25).clamp(0.0, 1.0);
    let eff_roundness = 1.0 - blade_engagement * (1.0 - iris.roundness.clamp(0.0, 1.0));
    if eff_roundness >= 0.999 {
        return stop_radius;
    }

    let n = iris.blades as f64;
    let half_sector = PI / n;
    let sector = 2.0 * half_sector;
    let apothem = stop_radius * (PI / (n * half_sector.tan())).sqrt();

    let folded = (theta + half_sector).rem_euclid(sector) - half_sector;
    let poly_r = apothem / folded.cos().max(0.2);
    (1.0 - eff_roundness) * poly_r + eff_roundness * stop_radius
}

fn emit_iris_stop(
    scene: &mut SceneBuilder,
    z_stop: f64,
    stop_semi: f64,
    stop_radius: f64,
    open_fraction: f64,
    iris: IrisShape,
    max_semi: f64,
) {
    let raw_outer = (stop_semi * 1.12).max(stop_radius + 3.0);
    let cap_outer = (max_semi * 1.14).max(stop_radius + 1.4);
    let outer_r = raw_outer.min(cap_outer);
    let inner_hi = (outer_r - 0.35).max(0.15);

    let n_blades = if iris.blades >= 3 { (iris.blades as usize).min(64) } else { 9 };
    let subs_per_blade = 4usize;
    let total_steps = (n_blades * subs_per_blade).max(36);
    let blade_angle = TAU / n_blades as f64;
    // Align step 0 with a polygon corner (half_sector) so polygonal blade vertices are exact.
    let phase = 0.5 * blade_angle;

    let nc = scene.mapper.basis.normal_cam([0.0, 0.0, 1.0]);
    let facing = nc[2].abs().clamp(0.25, 1.0);

    let pt_ring = |r: f64, theta: f64| -> Vec3 { [r * theta.cos(), r * theta.sin(), z_stop] };
    let inner_edge = LineStyle::new([255, 118, 138, 245], 1.55, 2);
    let outer_edge = LineStyle::new([205, 62, 86, 210], 1.10, 1);
    let seam_style = LineStyle::new([140, 32, 52, 165], 0.90, 1);

    for k in 0..total_steps {
        let a0 = phase + TAU * (k as f64 / total_steps as f64);
        let a1 = phase + TAU * ((k + 1) as f64 / total_steps as f64);
        let r_in0 = iris_inner_radius(iris, a0, stop_radius, open_fraction).clamp(0.15, inner_hi);
        let r_in1 = iris_inner_radius(iris, a1, stop_radius, open_fraction).clamp(0.15, inner_hi);

        let blade_idx = (k * n_blades) / total_steps;
        let leaf_sheen = 0.78 + 0.22 * ((blade_idx as f64 * 1.35 + 0.5).sin() * 0.5 + 0.5) * facing;
        let fill = [
            (226.0 * leaf_sheen).clamp(0.0, 255.0) as u8,
            (62.0 * leaf_sheen).clamp(0.0, 255.0) as u8,
            (86.0 * leaf_sheen).clamp(0.0, 255.0) as u8,
            172,
        ];

        let p_in0 = pt_ring(r_in0, a0);
        let p_out0 = pt_ring(outer_r, a0);
        let p_out1 = pt_ring(outer_r, a1);
        let p_in1 = pt_ring(r_in1, a1);

        scene.push_quad([p_in0, p_out0, p_out1, p_in1], fill, None, 0);
        scene.push_segment(p_in0, p_in1, inner_edge);
        scene.push_segment(p_out0, p_out1, outer_edge);
    }

    // Crisp radial iris leaf seam lines at each blade vertex.
    for b in 0..n_blades {
        let a = phase + b as f64 * blade_angle;
        let r_in = iris_inner_radius(iris, a, stop_radius, open_fraction).clamp(0.15, inner_hi);
        let p0 = pt_ring(r_in, a);
        let p1 = pt_ring(outer_r, a + 0.22 * blade_angle);
        scene.push_segment(p0, p1, seam_style);
    }
}

#[derive(Clone, Copy)]
struct BhAssemblyLayout {
    total_bh_count: usize,
    min_neighbor_dist_mm: Option<f64>,
    max_bh_strength: f64,
}

impl BhAssemblyLayout {
    #[inline]
    fn is_dense(self) -> bool {
        self.total_bh_count >= 12
    }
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

/// Returns `(spin_dir, prograde_dir)` orthonormal 3D unit vectors in the XY plane for a spinning
/// Kerr / Kerr-Newman black hole (`param = 0°` => `+Y` spin axis, `+X` prograde equator; both flip
/// cleanly when `spin < 0`).
#[inline]
fn kerr_spin_and_prograde_axes(field: OpticalField) -> (Vec3, Vec3) {
    let ang = if field.param.is_finite() { field.param.to_radians() } else { 0.0 };
    let (sn, cs) = ang.sin_cos();
    let spin_sign = if field.effective_spin() >= 0.0 { 1.0 } else { -1.0 };
    let spin_dir = [-sn * spin_sign, cs * spin_sign, 0.0];
    let pro_dir = [cs * spin_sign, sn * spin_sign, 0.0];
    (spin_dir, pro_dir)
}

fn compute_bh_assembly_layout(lens: &LensPrescription, groups: &[FieldGroup]) -> BhAssemblyLayout {
    let mut centers: Vec<Vec3> = Vec::new();
    let mut max_bh_strength = 0.0_f64;

    for group in groups {
        for &idx in &group.indices {
            if let SurfaceKind::Field(field) = lens.surfaces[idx].kind
                && field.kind.is_black_hole()
            {
                centers.push([field.offset_x_mm, field.offset_y_mm, group.z_mid]);
                max_bh_strength = max_bh_strength.max(field.strength.abs());
            }
        }
    }

    let mut min_dist = f64::INFINITY;
    for i in 0..centers.len() {
        for j in (i + 1)..centers.len() {
            let d = len3(sub3(centers[i], centers[j]));
            if d.is_finite() && d > 0.1 {
                min_dist = min_dist.min(d);
            }
        }
    }

    BhAssemblyLayout {
        total_bh_count: centers.len(),
        min_neighbor_dist_mm: if min_dist.is_finite() { Some(min_dist) } else { None },
        max_bh_strength,
    }
}

fn black_hole_core_radius(field: OpticalField) -> f64 {
    let (_, q_sub) = field.subextremal_spin_charge();
    let charge_scale = if field.kind.supports_charge() || q_sub > 1e-3 { rn_shadow_scale(q_sub) } else { 1.0 };
    (field.softening_mm.abs() * 0.9).clamp(1.8, 5.5) * charge_scale
}

fn black_hole_core_radius_in_assembly(field: OpticalField, layout: BhAssemblyLayout) -> f64 {
    let base = black_hole_core_radius(field);
    let (_, q_sub) = field.subextremal_spin_charge();
    let charge_scale = if field.kind.supports_charge() || q_sub > 1e-3 { rn_shadow_scale(q_sub) } else { 1.0 };

    if let Some(d_min) = layout.min_neighbor_dist_mm {
        let spacing_cap = (d_min * 0.39).clamp(0.50, 5.5);
        if spacing_cap < base {
            let mass_rel = if layout.max_bh_strength > 1e-6 {
                (field.strength.abs() / layout.max_bh_strength).clamp(0.15, 1.0).powf(0.18)
            } else {
                1.0
            };
            return (spacing_cap * mass_rel * charge_scale).max(0.45);
        }
    }
    base
}

struct MultiBhGroupInfo<'a> {
    group: &'a FieldGroup,
    centers: Vec<Vec3>,
    primary_field: OpticalField,
    avg_r: f64,
    cx: f64,
    cy: f64,
}

fn emit_optical_field_groups(
    scene: &mut SceneBuilder,
    lens: &LensPrescription,
    groups: &[FieldGroup],
    bh_layout: BhAssemblyLayout,
) {
    let mut multi_bh_groups: Vec<MultiBhGroupInfo<'_>> = Vec::new();

    for group in groups {
        let mut grav_centers: Vec<Vec3> = Vec::new();
        let mut primary_bh: Option<OpticalField> = None;

        for &idx in &group.indices {
            let surf = &lens.surfaces[idx];
            let SurfaceKind::Field(field) = surf.kind else {
                continue;
            };
            let semi = surf.semi_diameter_mm.abs().max(1.5);
            let (za, zb) = if (group.z1 - group.z0).abs() < 1.0 {
                (group.z_mid - 1.4, group.z_mid + 1.4)
            } else {
                (group.z0, group.z1)
            };

            match field.kind {
                FieldKind::GravitationalWell
                | FieldKind::KerrBlackHole
                | FieldKind::ChargedBlackHole
                | FieldKind::KerrNewmanBlackHole => {
                    let center = [field.offset_x_mm, field.offset_y_mm, group.z_mid];
                    grav_centers.push(center);
                    if primary_bh.is_none() {
                        primary_bh = Some(field);
                    }
                    emit_black_hole(scene, field, center, bh_layout);
                }
                FieldKind::RadialGrin => emit_radial_grin(scene, field, za, zb, semi),
                FieldKind::VortexTwist => emit_vortex_twist(scene, field, za, zb, semi),
                FieldKind::ChromaticPrism => emit_chromatic_prism(scene, field, za, zb, semi),
                FieldKind::AcousticWave => emit_acoustic_wave(scene, field, za, zb, semi),
            }
        }

        if grav_centers.len() >= 2
            && let Some(primary_field) = primary_bh
        {
            let inv_n = 1.0 / grav_centers.len() as f64;
            let cx = grav_centers.iter().map(|c| c[0]).sum::<f64>() * inv_n;
            let cy = grav_centers.iter().map(|c| c[1]).sum::<f64>() * inv_n;
            let avg_r =
                grav_centers.iter().map(|c| ((c[0] - cx).powi(2) + (c[1] - cy).powi(2)).sqrt()).sum::<f64>() * inv_n;
            multi_bh_groups.push(MultiBhGroupInfo { group, centers: grav_centers, primary_field, avg_r, cx, cy });
        }
    }

    emit_multi_black_hole_stage_frame(scene, &multi_bh_groups);
}

fn emit_black_hole(scene: &mut SceneBuilder, field: OpticalField, center: Vec3, layout: BhAssemblyLayout) {
    let r_core = black_hole_core_radius_in_assembly(field, layout);
    let dense = layout.is_dense();
    let min_px = if dense { 1.25_f32 } else { 2.0_f32 };
    let r_px = ((r_core * scene.mapper.scale) as f32).max(min_px);
    let attractive = field.strength >= 0.0;

    let (a_sub, q_sub) = field.subextremal_spin_charge();
    let raw_spin = field.effective_spin();
    let raw_charge = field.effective_charge();
    let has_spin = field.kind.supports_spin() || raw_spin.abs() > 1e-3;
    let has_charge = field.kind.supports_charge() || raw_charge > 1e-3;
    let ring_segs = if dense { 20usize } else { 32usize };

    if has_spin && has_charge {
        // Kerr-Newman (Spin + Charge): oblate magenta-gold ergosphere + Doppler-brightened accretion +
        // electric-cyan inner Cauchy ring + cyan field ticks + crisp 3D spin-axis arrow.
        let spin_mag = 0.28 + 0.72 * a_sub.abs();
        let q_vis = q_sub.max(0.25);
        let (spin_dir, pro_dir) = kerr_spin_and_prograde_axes(field);
        let eq_z = [0.0, 0.0, 1.0];

        // 1. Dual-hue magenta/cyan spacetime lensing halo.
        let halo_layers: [(f32, [u8; 4], i8); 3] =
            [(2.45, [186, 88, 232, 26], -4), (1.85, [96, 198, 250, 46], -3), (1.36, [232, 148, 255, 80], -2)];
        for (mult, col, layer) in halo_layers {
            scene.push_screen_circle(center, r_px * mult, Some(col), None, layer);
        }

        // 2. Oblate magenta-gold 3D ergosphere rings (flaring at equator, hugging poles).
        let r_ergo_eq = r_core * (1.62 + 0.56 * spin_mag);
        let r_ergo_pol = r_core * (1.10 + 0.12 * (1.0 - spin_mag));
        scene.push_circle_ring(
            center,
            pro_dir,
            eq_z,
            r_ergo_eq,
            ring_segs,
            LineStyle::new([250, 168, 128, 178], 1.15, 0),
        );
        scene.push_ellipse_ring(
            center,
            pro_dir,
            spin_dir,
            r_ergo_eq,
            r_ergo_pol,
            ring_segs,
            LineStyle::new([228, 114, 238, 162], 1.05, 0),
        );
        scene.push_ellipse_ring(
            center,
            eq_z,
            spin_dir,
            r_ergo_eq,
            r_ergo_pol,
            ring_segs,
            LineStyle::new([246, 152, 168, 142], 0.95, 0),
        );

        // 3. Doppler-brightened equatorial accretion arc (warm gold prograde vs dimmer violet retrograde).
        scene.push_doppler_ring(
            center,
            pro_dir,
            eq_z,
            r_core * 2.18,
            r_core * 2.18,
            ring_segs,
            [255, 238, 178, 245],
            [168, 92, 214, 102],
            2.05,
            0.85,
            1,
        );

        // 4. Electric-cyan inner Cauchy / charge rings + subtle cyan electrostatic spokes.
        let (u_tilt, v_tilt) = orthonormal_basis_from_normal(normalize3(add3(spin_dir, scale3(pro_dir, 0.55))));
        scene.push_circle_ring(
            center,
            pro_dir,
            eq_z,
            r_core * 1.38,
            ring_segs,
            LineStyle::new([102, 244, 255, 248], 1.40, 1),
        );
        scene.push_circle_ring(
            center,
            u_tilt,
            v_tilt,
            r_core * 1.46,
            ring_segs,
            LineStyle::new([108, 246, 255, 228], 1.25, 1),
        );
        if !dense {
            let spoke_style = LineStyle::new([98, 236, 255, 142], 0.85, -1);
            let r_s0 = r_ergo_eq * 1.06;
            let r_s1 = r_s0 + r_core * (0.48 + 0.30 * q_vis);
            for k in 0..8 {
                let a = TAU * ((k as f64 + 0.5) / 8.0);
                let (sa, ca) = a.sin_cos();
                let dir = add3(scale3(pro_dir, ca), scale3(spin_dir, sa));
                scene.push_segment(add3(center, scale3(dir, r_s0)), add3(center, scale3(dir, r_s1)), spoke_style);
            }
        }

        // 5. Pitch-black event horizon + luminous electric-cyan Cauchy rim + magenta-gold outer highlight.
        scene.push_screen_circle(center, r_px, Some([6, 8, 16, 255]), None, 0);
        scene.push_screen_circle(center, r_px * 1.04, None, Some(([138, 246, 255, 250], 1.45)), 1);
        scene.push_screen_circle(center, r_px * 0.96, None, Some(([255, 214, 174, 165], 0.72)), 2);

        // 6. Crisp 3D spin-axis arrow emerging from north & south poles.
        let arrow_style = LineStyle::new([255, 224, 172, 248], 1.55, 2);
        let south_tail = sub3(center, scale3(spin_dir, r_core * (1.55 + 0.25 * spin_mag)));
        let south_pole = sub3(center, scale3(spin_dir, r_core * 0.96));
        let north_pole = add3(center, scale3(spin_dir, r_core * 0.96));
        let north_tip = add3(center, scale3(spin_dir, r_core * (2.45 + 0.52 * spin_mag)));
        scene.push_subdivided_segment(south_tail, south_pole, (r_core * 0.6).max(0.5), arrow_style);
        scene.push_arrow_3d(north_pole, north_tip, r_core * 0.68, r_core * 0.28, arrow_style);
    } else if has_spin {
        // Kerr (Spinning): pitch-black horizon + oblate golden-amber/magenta 3D ergosphere rings +
        // Doppler-brightened prograde accretion arc + crisp 3D spin-axis arrow.
        let spin_mag = 0.28 + 0.72 * a_sub.abs();
        let (spin_dir, pro_dir) = kerr_spin_and_prograde_axes(field);
        let eq_z = [0.0, 0.0, 1.0];

        // 1. Warm golden-amber glowing lensing halo.
        let halo_layers: [(f32, [u8; 4], i8); 3] =
            [(2.55, [232, 120, 48, 28], -4), (1.92, [248, 158, 66, 50], -3), (1.38, [255, 202, 110, 86], -2)];
        for (mult, col, layer) in halo_layers {
            scene.push_screen_circle(center, r_px * mult, Some(col), None, layer);
        }

        // 2. Oblate golden-amber / magenta 3D ergosphere rings.
        let r_ergo_eq = r_core * (1.64 + 0.58 * spin_mag);
        let r_ergo_pol = r_core * (1.08 + 0.14 * (1.0 - spin_mag));
        scene.push_circle_ring(
            center,
            pro_dir,
            eq_z,
            r_ergo_eq,
            ring_segs,
            LineStyle::new([255, 188, 86, 178], 1.15, 0),
        );
        scene.push_ellipse_ring(
            center,
            pro_dir,
            spin_dir,
            r_ergo_eq,
            r_ergo_pol,
            ring_segs,
            LineStyle::new([236, 118, 178, 162], 1.10, 0),
        );
        scene.push_ellipse_ring(
            center,
            eq_z,
            spin_dir,
            r_ergo_eq,
            r_ergo_pol,
            ring_segs,
            LineStyle::new([248, 162, 92, 148], 0.95, 0),
        );

        // 3. Doppler-brightened prograde accretion arcs (blazing warm white-gold on +pro_dir vs dimmer violet-amber on -pro_dir).
        scene.push_doppler_ring(
            center,
            pro_dir,
            eq_z,
            r_core * 2.16,
            r_core * 2.16,
            ring_segs,
            [255, 242, 186, 250],
            [166, 92, 152, 102],
            2.20,
            0.85,
            1,
        );
        scene.push_doppler_ring(
            center,
            pro_dir,
            eq_z,
            r_core * 2.68,
            r_core * 2.68,
            ring_segs,
            [255, 206, 108, 178],
            [138, 74, 136, 66],
            1.30,
            0.65,
            0,
        );
        // Blazing inner prograde photon-crescent highlight hugging the prograde limb.
        scene.push_arc_ring(
            center,
            pro_dir,
            eq_z,
            r_core * 1.48,
            r_core * 1.48,
            -1.08,
            1.08,
            14,
            LineStyle::new([255, 246, 206, 248], 1.85, 2),
        );

        // 4. Pitch-black event horizon sphere + warm golden photon-ring rim.
        scene.push_screen_circle(center, r_px, Some([6, 4, 10, 255]), None, 0);
        scene.push_screen_circle(center, r_px * 1.04, None, Some(([255, 214, 128, 248], 1.45)), 1);
        scene.push_screen_circle(center, r_px * 0.97, None, Some(([255, 244, 212, 175], 0.75)), 2);

        // 5. Crisp 3D spin-axis arrow along ±spin_dir (`±Y` rotated by `field.param`, flipping for negative `spin`).
        let arrow_style = LineStyle::new([255, 232, 156, 250], 1.65, 2);
        let south_tail = sub3(center, scale3(spin_dir, r_core * (1.60 + 0.25 * spin_mag)));
        let south_pole = sub3(center, scale3(spin_dir, r_core * 0.96));
        let north_pole = add3(center, scale3(spin_dir, r_core * 0.96));
        let north_tip = add3(center, scale3(spin_dir, r_core * (2.52 + 0.50 * spin_mag)));
        scene.push_subdivided_segment(south_tail, south_pole, (r_core * 0.6).max(0.5), arrow_style);
        scene.push_arrow_3d(north_pole, north_tip, r_core * 0.72, r_core * 0.30, arrow_style);
    } else if has_charge {
        // Reissner-Nordström (Charged): visibly tighter shadow radius + electric-cyan / ice-blue
        // 3D Cauchy & photon rings + subtle cyan electrostatic field spokes.
        let q_vis = q_sub.max(0.25);

        // 1. Electric-cyan / ice-blue lensing halo.
        let halo_layers: [(f32, [u8; 4], i8); 3] =
            [(2.50, [28, 174, 244, 26], -4), (1.88, [58, 208, 255, 50], -3), (1.36, [122, 238, 255, 88], -2)];
        for (mult, col, layer) in halo_layers {
            scene.push_screen_circle(center, r_px * mult, Some(col), None, layer);
        }

        // 2. Electric-cyan / ice-blue 3D Cauchy & photon rings.
        let (u_eq, v_eq) = orthonormal_basis_from_normal([-0.15, 0.96, -0.23]);
        let (u_pol, v_pol) = orthonormal_basis_from_normal([0.22, -0.18, 0.96]);
        scene.push_circle_ring(
            center,
            u_eq,
            v_eq,
            r_core * 1.34,
            ring_segs,
            LineStyle::new([192, 252, 255, 245], 1.30, 1),
        );
        scene.push_circle_ring(
            center,
            u_eq,
            v_eq,
            r_core * 2.02,
            ring_segs,
            LineStyle::new([102, 238, 255, 232], 1.40, 1),
        );
        scene.push_circle_ring(
            center,
            u_eq,
            v_eq,
            r_core * 2.54,
            ring_segs,
            LineStyle::new([64, 198, 252, 122], 0.85, 0),
        );
        scene.push_circle_ring(
            center,
            u_pol,
            v_pol,
            r_core * 1.72,
            ring_segs,
            LineStyle::new([136, 244, 255, 186], 1.18, 1),
        );

        // 3. Subtle 3D cyan electrostatic field spokes radiating symmetrically outward.
        if !dense {
            let spoke_style = LineStyle::new([112, 240, 255, 185], 0.98, -1);
            let r_in = r_core * 1.94;
            let r_out = r_core * (2.70 + 0.45 * q_vis);
            // 8 radial spokes in XY plane + 4 out-of-plane axial-diagonal spokes for true 3D readability.
            for k in 0..8 {
                let a = TAU * (k as f64 / 8.0);
                let (sa, ca) = a.sin_cos();
                let dir = [ca, sa, 0.0];
                scene.push_segment(add3(center, scale3(dir, r_in)), add3(center, scale3(dir, r_out)), spoke_style);
            }
            let diag_dirs: [Vec3; 4] = [
                normalize3([0.65, 0.0, 0.76]),
                normalize3([-0.65, 0.0, 0.76]),
                normalize3([0.0, 0.65, -0.76]),
                normalize3([0.0, -0.65, -0.76]),
            ];
            for dir in diag_dirs {
                scene.push_segment(add3(center, scale3(dir, r_in)), add3(center, scale3(dir, r_out)), spoke_style);
            }
        }

        // 4. Visibly tighter pitch-black event horizon + luminous electric-cyan photon/Cauchy rim.
        scene.push_screen_circle(center, r_px, Some([4, 10, 18, 255]), None, 0);
        scene.push_screen_circle(center, r_px * 1.04, None, Some(([152, 248, 255, 250], 1.45)), 1);
        scene.push_screen_circle(center, r_px * 0.96, None, Some(([218, 254, 255, 182], 0.72)), 2);
    } else {
        // Schwarzschild: classic pitch-black horizon + lavender/violet 3D lensing rings
        // (or ice-cyan for repulsive negative mass). Streamlined cleanly for dense 40-BH arrays.
        if dense {
            let halo_layers: [(f32, [u8; 4], i8); 2] = if attractive {
                [(2.05, [142, 76, 248, 28], -3), (1.46, [192, 134, 255, 62], -2)]
            } else {
                [(2.05, [56, 188, 246, 28], -3), (1.46, [132, 228, 255, 62], -2)]
            };
            for (mult, col, layer) in halo_layers {
                scene.push_screen_circle(center, r_px * mult, Some(col), None, layer);
            }

            let (u_eq, v_eq) = orthonormal_basis_from_normal([-0.15, 0.96, -0.23]);
            let (u_pol, v_pol) = orthonormal_basis_from_normal([0.22, -0.18, 0.96]);
            let (ring_eq_col, ring_pol_col, photon_col) = if attractive {
                ([214, 162, 255, 195], [182, 128, 255, 145], [238, 208, 255, 242])
            } else {
                ([150, 234, 255, 195], [110, 222, 255, 145], [216, 248, 255, 242])
            };

            scene.push_circle_ring(center, u_eq, v_eq, r_core * 1.78, ring_segs, LineStyle::new(ring_eq_col, 0.95, 1));
            scene.push_circle_ring(
                center,
                u_pol,
                v_pol,
                r_core * 1.48,
                ring_segs,
                LineStyle::new(ring_pol_col, 0.78, 1),
            );

            scene.push_screen_circle(center, r_px, Some([6, 4, 12, 255]), None, 0);
            scene.push_screen_circle(center, r_px * 1.05, None, Some((photon_col, 1.05)), 1);
        } else {
            let halo_layers: [(f32, [u8; 4], i8); 3] = if attractive {
                [(2.55, [132, 68, 246, 26], -4), (1.90, [162, 96, 255, 48], -3), (1.38, [198, 140, 255, 82], -2)]
            } else {
                [(2.55, [52, 186, 246, 26], -4), (1.90, [86, 212, 255, 48], -3), (1.38, [142, 232, 255, 82], -2)]
            };
            for (mult, col, layer) in halo_layers {
                scene.push_screen_circle(center, r_px * mult, Some(col), None, layer);
            }

            let (u_eq, v_eq) = orthonormal_basis_from_normal([-0.15, 0.96, -0.23]);
            let (u_pol, v_pol) = orthonormal_basis_from_normal([0.22, -0.18, 0.96]);

            let (ring_eq_col, ring_eq_outer_col, ring_pol_col, photon_col) = if attractive {
                ([218, 166, 255, 220], [156, 98, 248, 118], [188, 134, 255, 168], [240, 212, 255, 248])
            } else {
                ([156, 236, 255, 220], [82, 198, 246, 118], [116, 224, 255, 168], [218, 248, 255, 248])
            };

            scene.push_circle_ring(center, u_eq, v_eq, r_core * 2.10, ring_segs, LineStyle::new(ring_eq_col, 1.35, 1));
            scene.push_circle_ring(
                center,
                u_eq,
                v_eq,
                r_core * 2.65,
                ring_segs,
                LineStyle::new(ring_eq_outer_col, 0.85, 0),
            );
            scene.push_circle_ring(
                center,
                u_pol,
                v_pol,
                r_core * 1.72,
                ring_segs,
                LineStyle::new(ring_pol_col, 1.15, 1),
            );

            scene.push_screen_circle(center, r_px, Some([6, 4, 12, 255]), None, 0);
            scene.push_screen_circle(center, r_px * 1.04, None, Some((photon_col, 1.45)), 1);
            scene.push_screen_circle(center, r_px * 0.98, None, Some(([252, 240, 255, 155], 0.7)), 2);
        }
    }
}

fn bh_stage_accent_rgb(field: OpticalField) -> [u8; 3] {
    let has_spin = field.kind.supports_spin() || field.effective_spin().abs() > 1e-3;
    let has_charge = field.kind.supports_charge() || field.effective_charge() > 1e-3;
    if has_spin && has_charge {
        [232, 148, 248]
    } else if has_spin {
        [252, 186, 94]
    } else if has_charge {
        [96, 232, 255]
    } else if field.strength < 0.0 {
        [102, 222, 255]
    } else {
        [176, 124, 255]
    }
}

fn same_stage_azimuth_layout(a: &MultiBhGroupInfo<'_>, b: &MultiBhGroupInfo<'_>) -> bool {
    if a.centers.len() != b.centers.len() {
        return false;
    }
    let mut angs_a: Vec<f64> = a.centers.iter().map(|c| (c[1] - a.cy).atan2(c[0] - a.cx)).collect();
    let mut angs_b: Vec<f64> = b.centers.iter().map(|c| (c[1] - b.cy).atan2(c[0] - b.cx)).collect();
    angs_a.sort_by(f64::total_cmp);
    angs_b.sort_by(f64::total_cmp);
    angs_a.iter().zip(angs_b.iter()).all(|(x, y)| (x - y).abs() < 0.08)
}

fn emit_multi_black_hole_stage_frame(scene: &mut SceneBuilder, groups: &[MultiBhGroupInfo<'_>]) {
    if groups.is_empty() {
        return;
    }

    let max_cluster_r = groups.iter().map(|g| g.avg_r).fold(0.0_f64, f64::max);

    // Cluster consecutive tightly stacked sub-rings of identical radius & angular layout
    // (e.g. 40-BH Singulux's 3-4 sub-ring outer quadrupole & nested inner 45° octupole cages)
    // so each stage renders as one sleek architectural cage instead of dozens of overlapping rings.
    let mut start = 0usize;
    while start < groups.len() {
        let mut end = start;
        while end + 1 < groups.len() {
            let cur = &groups[end];
            let next = &groups[end + 1];
            let gap_z = (next.group.z0 - cur.group.z1).abs();
            let same_r = (next.avg_r - cur.avg_r).abs() <= 1.5;
            if gap_z <= 2.0 && same_r && same_stage_azimuth_layout(cur, next) {
                end += 1;
            } else {
                break;
            }
        }

        let cluster = &groups[start..=end];
        let first = &cluster[0];
        let last = &cluster[cluster.len() - 1];
        let rgb = bh_stage_accent_rgb(first.primary_field);
        let is_nested_inner = max_cluster_r > 1.0 && first.avg_r < max_cluster_r * 0.75;

        let ring_col = if is_nested_inner {
            [rgb[0].saturating_add(24), rgb[1].saturating_add(34), rgb[2], 145]
        } else {
            [rgb[0], rgb[1], rgb[2], 112]
        };
        let chord_col = if is_nested_inner {
            [rgb[0].saturating_add(30), rgb[1].saturating_add(38), rgb[2], 118]
        } else {
            [rgb[0].saturating_add(20), rgb[1].saturating_add(22), rgb[2], 92]
        };
        let rail_col = [rgb[0].saturating_add(36), rgb[1].saturating_add(40), rgb[2], 138];

        if cluster.len() == 1 {
            // Single-ring multi-BH stage (e.g. 4-BH quadrupole): orbit ring + polygon chords (if >= 3) + bounds.
            let stage_center = [first.cx, first.cy, first.group.z_mid];
            if first.avg_r > 1.0 {
                scene.push_circle_ring(
                    stage_center,
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    first.avg_r,
                    36,
                    LineStyle::new(ring_col, 1.1, -1),
                );
            }
            if first.centers.len() >= 3 {
                let mut ordered: Vec<(f64, Vec3)> =
                    first.centers.iter().map(|&c| ((c[1] - first.cy).atan2(c[0] - first.cx), c)).collect();
                ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
                let chord_style = LineStyle::new(chord_col, 0.95, -1);
                for (k, &(_, p0)) in ordered.iter().enumerate() {
                    let p1 = ordered[(k + 1) % ordered.len()].1;
                    scene.push_subdivided_segment(p0, p1, 4.0, chord_style);
                }
            }
            if (first.group.z1 - first.group.z0).abs() > 1.5 {
                let r_frame = first.group.max_semi.max(first.avg_r);
                let bound_style = LineStyle::new([rgb[0], rgb[1], rgb[2], 56], 0.85, -2);
                for zv in [first.group.z0, first.group.z1] {
                    scene.push_circle_ring([0.0, 0.0, zv], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], r_frame, 32, bound_style);
                }
            }
        } else {
            // Stacked multi-sub-ring architectural stage cage: sleek front & rear containment rings,
            // crisp longitudinal rail struts linking stacked BH stations, and polygon frames for >= 3 stations.
            let ring_style = LineStyle::new(ring_col, if is_nested_inner { 1.12 } else { 0.96 }, -1);
            if first.avg_r > 1.0 {
                for zv in [first.group.z_mid, last.group.z_mid] {
                    scene.push_circle_ring(
                        [first.cx, first.cy, zv],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        first.avg_r,
                        40,
                        ring_style,
                    );
                }
            }

            let mut ordered_first: Vec<(f64, Vec3)> =
                first.centers.iter().map(|&c| ((c[1] - first.cy).atan2(c[0] - first.cx), c)).collect();
            let mut ordered_last: Vec<(f64, Vec3)> =
                last.centers.iter().map(|&c| ((c[1] - last.cy).atan2(c[0] - last.cx), c)).collect();
            ordered_first.sort_by(|a, b| a.0.total_cmp(&b.0));
            ordered_last.sort_by(|a, b| a.0.total_cmp(&b.0));

            // Longitudinal rail struts linking each stacked BH station from stage front to rear.
            let rail_style = LineStyle::new(rail_col, 1.05, -1);
            for (&(_, p_start), &(_, p_end)) in ordered_first.iter().zip(ordered_last.iter()) {
                scene.push_subdivided_segment(p_start, p_end, 3.0, rail_style);
            }

            // Polygon frame chords at front & rear ONLY for >= 3-station stages (e.g. 45° inner octupole),
            // never cutting across the central optical beam on 2-BH dipole/quadrupole pairs.
            if ordered_first.len() >= 3 {
                let chord_style = LineStyle::new(chord_col, 0.92, -1);
                for ordered in [&ordered_first, &ordered_last] {
                    for (k, &(_, p0)) in ordered.iter().enumerate() {
                        let p1 = ordered[(k + 1) % ordered.len()].1;
                        scene.push_subdivided_segment(p0, p1, 4.0, chord_style);
                    }
                }
            }
        }

        start = end + 1;
    }
}

fn emit_radial_grin(scene: &mut SceneBuilder, field: OpticalField, za: f64, zb: f64, semi: f64) {
    let cx = field.offset_x_mm;
    let cy = field.offset_y_mm;
    let stations = 4usize;
    let ring_specs: [(f64, LineStyle); 3] = [
        (0.38, LineStyle::new([92, 244, 186, 175], 1.15, -1)),
        (0.68, LineStyle::new([64, 226, 166, 138], 1.00, -1)),
        (0.98, LineStyle::new([46, 204, 148, 108], 0.95, -1)),
    ];

    for s in 0..stations {
        let t = s as f64 / (stations - 1) as f64;
        let z = za + (zb - za) * t;
        for &(frac, style) in &ring_specs {
            scene.push_circle_ring([cx, cy, z], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], semi * frac, 28, style);
        }
    }

    // Subtle translucent outer emerald cylinder shell + longitudinal guide struts.
    let segs = 24usize;
    for k in 0..segs {
        let a0 = TAU * (k as f64 / segs as f64);
        let a1 = TAU * ((k + 1) as f64 / segs as f64);
        let p00 = [cx + semi * a0.cos(), cy + semi * a0.sin(), za];
        let p01 = [cx + semi * a1.cos(), cy + semi * a1.sin(), za];
        let p11 = [cx + semi * a1.cos(), cy + semi * a1.sin(), zb];
        let p10 = [cx + semi * a0.cos(), cy + semi * a0.sin(), zb];
        scene.push_quad([p00, p01, p11, p10], [42, 214, 152, 24], None, -2);
    }

    let strut_style = LineStyle::new([74, 232, 174, 96], 0.85, -1);
    for k in 0..4 {
        let a = TAU * (k as f64 / 4.0);
        let p0 = [cx + semi * a.cos(), cy + semi * a.sin(), za];
        let p1 = [cx + semi * a.cos(), cy + semi * a.sin(), zb];
        scene.push_subdivided_segment(p0, p1, 4.0, strut_style);
    }
}

fn emit_vortex_twist(scene: &mut SceneBuilder, field: OpticalField, za: f64, zb: f64, semi: f64) {
    let cx = field.offset_x_mm;
    let cy = field.offset_y_mm;
    let dir = if field.strength >= 0.0 { 1.0 } else { -1.0 };
    let steps = 28usize;
    let turns = 1.15 * TAU * dir;

    let ribbons: [(f64, f64, [u8; 4]); 4] = [
        (0.55 * semi, 0.0, [242, 108, 206, 205]),
        (0.55 * semi, PI, [255, 184, 82, 205]),
        (0.92 * semi, 0.5 * PI, [244, 114, 210, 175]),
        (0.92 * semi, 1.5 * PI, [255, 188, 92, 175]),
    ];

    for &(r, phase, col) in &ribbons {
        let style = LineStyle::new(col, 1.35, 1);
        let mut prev = [cx + r * phase.cos(), cy + r * phase.sin(), za];
        for k in 1..=steps {
            let t = k as f64 / steps as f64;
            let a = phase + turns * t;
            let cur = [cx + r * a.cos(), cy + r * a.sin(), za + (zb - za) * t];
            scene.push_segment(prev, cur, style);
            prev = cur;
        }
    }

    let bound_style = LineStyle::new([236, 134, 198, 92], 0.9, -1);
    for zv in [za, zb] {
        scene.push_circle_ring([cx, cy, zv], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], semi, 28, bound_style);
    }
}

fn emit_chromatic_prism(scene: &mut SceneBuilder, field: OpticalField, za: f64, zb: f64, semi: f64) {
    let spectrum: [[u8; 3]; 7] = [
        [136, 92, 255],  // 440 violet
        [68, 156, 255],  // 480 blue
        [58, 228, 186],  // 520 cyan-green
        [124, 238, 102], // 560 green-yellow
        [250, 208, 76],  // 600 amber
        [255, 136, 70],  // 640 orange-red
        [240, 74, 96],   // 680 deep red
    ];
    let ang = field.param.to_radians();
    let (sa, ca) = ang.sin_cos();
    let u = [ca, sa, 0.0];
    let v = [-sa, ca, 0.0];
    let half = semi * 0.86;

    for (idx, col) in spectrum.iter().enumerate() {
        let t = (idx as f64 + 0.5) / spectrum.len() as f64;
        let z = za + (zb - za) * t;
        let c = [field.offset_x_mm, field.offset_y_mm, z];
        let p0 = add3(c, add3(scale3(u, -half), scale3(v, -half)));
        let p1 = add3(c, add3(scale3(u, half), scale3(v, -half)));
        let p2 = add3(c, add3(scale3(u, half), scale3(v, half)));
        let p3 = add3(c, add3(scale3(u, -half), scale3(v, half)));
        let fill = [col[0], col[1], col[2], 34];
        let edge = Some(([col[0], col[1], col[2], 145], 0.95));
        scene.push_quad([p0, p1, p2, p3], fill, edge, -1);
    }
}

fn emit_acoustic_wave(scene: &mut SceneBuilder, field: OpticalField, za: f64, zb: f64, semi: f64) {
    let cx = field.offset_x_mm;
    let cy = field.offset_y_mm;
    let freq = field.param.max(0.1);
    let period = (PI / freq).clamp(2.2, semi * 0.42);
    let z_amp = 0.16 * (zb - za);

    for tz in [0.0_f64, 0.5, 1.0] {
        let z_base = za + (zb - za) * tz;
        let mut r = period;
        let mut rings = 0usize;
        while r < semi * 0.98 && rings < 5 {
            let bulge = z_amp * (freq * r).sin();
            let alpha = (170u16.saturating_sub(rings as u16 * 22)) as u8;
            let style = LineStyle::new([76, 224, 255, alpha], 1.15, 0);
            scene.push_circle_ring([cx, cy, z_base + bulge], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], r, 28, style);
            r += period;
            rings += 1;
        }
    }
}

struct RayBundleCtx<'a> {
    paraxial: &'a ParaxialAnalysis,
    r_ep: f64,
    stop_radius: f64,
    open_fraction: f64,
    z_ray_start: f64,
    sensor_z: f64,
    sensor_half_h: f64,
}

fn emit_3d_ray_bundles(scene: &mut SceneBuilder, lens: &LensPrescription, ctx: &RayBundleCtx<'_>) {
    let prep_d = PreparedLens::new(lens, &[LAMBDA_D_NM]);
    let safe_efl = ctx.paraxial.efl_mm.abs().max(10.0);
    let safe_r_ep = if ctx.r_ep.is_finite() { ctx.r_ep.max(0.05) } else { 5.0 };

    let mut emit_traced_ray = |ray: Ray3, color: [u8; 4], width: f32| {
        if let Some(hit) = trace_ray(lens, ray, LAMBDA_D_NM, ctx.stop_radius, ctx.open_fraction, ctx.sensor_z)
            && hit.path.len() >= 2
        {
            let style = LineStyle::new(color, width, 2).with_bias(0.15);
            for pair in hit.path.windows(2) {
                scene.push_subdivided_segment(pair[0], pair[1], 2.6, style);
            }
        }
    };

    // 1. On-axis 0% field: 5 rays in Y-Z meridian + 5 rays in X-Z meridian (skipping duplicate axis ray)
    // so the full 3D converging light cone (and quadrupole X/Y astigmatic refocusing!) shines clearly.
    let axis_fracs = [-0.92_f64, -0.46, 0.0, 0.46, 0.92];
    for &t in &axis_fracs {
        let ray_y = Ray3::new([0.0, t * safe_r_ep, ctx.z_ray_start], [0.0, 0.0, 1.0]);
        emit_traced_ray(ray_y, [82, 188, 255, 220], 1.40);
    }
    for &t in &axis_fracs {
        if t.abs() < 1e-9 {
            continue;
        }
        let ray_x = Ray3::new([t * safe_r_ep, 0.0, ctx.z_ray_start], [0.0, 0.0, 1.0]);
        emit_traced_ray(ray_x, [118, 220, 255, 205], 1.32);
    }

    // 2. Off-axis 60% mid-field (emerald) & 100% corner/edge (amber-orange), 3 rays each in Y-Z plane.
    let off_axis_specs: [(f64, [u8; 4]); 2] = [(0.60, [76, 228, 152, 185]), (1.00, [255, 168, 70, 200])];
    let fan_fracs = [-0.86_f64, 0.0, 0.86];

    for &(field_h, color) in &off_axis_specs {
        let field_tan = (field_h * ctx.sensor_half_h) / safe_efl;
        let y_aim = find_chief_ray_ep_y(&prep_d, ctx.paraxial, f64::INFINITY, field_tan, 0);
        for &t in &fan_fracs {
            let py_ep = y_aim + t * safe_r_ep;
            let y_start = py_ep + field_tan * (ctx.z_ray_start - ctx.paraxial.entrance_pupil_z_mm);
            let ray = Ray3::new([0.0, y_start, ctx.z_ray_start], [0.0, field_tan, 1.0]);
            emit_traced_ray(ray, color, 1.32);
        }
    }
}

fn emit_sensor_plane(scene: &mut SceneBuilder, sensor_z: f64, half_w: f64, half_h: f64) {
    let nc = scene.mapper.basis.normal_cam([0.0, 0.0, 1.0]);
    let facing = nc[2].abs().clamp(0.15, 1.0);
    let plate_alpha = (46.0 + 30.0 * facing).clamp(44.0, 82.0) as u8;
    let plate_fill = [245, 198, 82, plate_alpha];
    let grid_style = LineStyle::new([246, 208, 108, 105], 0.85, 1);
    let border_style = LineStyle::new([250, 210, 94, 240], 1.75, 2);
    let cross_style = LineStyle::new([255, 230, 142, 185], 1.00, 2);

    // 3x2 grid of 12x12 mm cells across the 36x24 mm full-frame sensor.
    let cols = 3usize;
    let rows = 2usize;
    for ix in 0..cols {
        let x0 = -half_w + (2.0 * half_w) * (ix as f64 / cols as f64);
        let x1 = -half_w + (2.0 * half_w) * ((ix + 1) as f64 / cols as f64);
        for iy in 0..rows {
            let y0 = -half_h + (2.0 * half_h) * (iy as f64 / rows as f64);
            let y1 = -half_h + (2.0 * half_h) * ((iy + 1) as f64 / rows as f64);
            scene.push_quad(
                [[x0, y0, sensor_z], [x1, y0, sensor_z], [x1, y1, sensor_z], [x0, y1, sensor_z]],
                plate_fill,
                None,
                0,
            );
        }
    }

    // Subtle interior 3x2 grid lines.
    for ix in 1..cols {
        let xm = -half_w + (2.0 * half_w) * (ix as f64 / cols as f64);
        scene.push_subdivided_segment([xm, -half_h, sensor_z], [xm, half_h, sensor_z], 4.0, grid_style);
    }
    for iy in 1..rows {
        let ym = -half_h + (2.0 * half_h) * (iy as f64 / rows as f64);
        scene.push_subdivided_segment([-half_w, ym, sensor_z], [half_w, ym, sensor_z], 4.0, grid_style);
    }

    // Crisp outer golden sensor border.
    let corners = [
        [-half_w, -half_h, sensor_z],
        [half_w, -half_h, sensor_z],
        [half_w, half_h, sensor_z],
        [-half_w, half_h, sensor_z],
    ];
    for k in 0..4 {
        scene.push_subdivided_segment(corners[k], corners[(k + 1) % 4], 4.0, border_style);
    }

    // Subtle center focus crosshair on the sensor plane.
    let cross_r = (half_h * 0.14).clamp(1.2, 2.4);
    scene.push_segment([-cross_r, 0.0, sensor_z], [cross_r, 0.0, sensor_z], cross_style);
    scene.push_segment([0.0, -cross_r, sensor_z], [0.0, cross_r, sensor_z], cross_style);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{
        einstein_grav_50, kerr_spin_50, leica_summilux_35, reissner_charged_50, singulux_50, veselago_meta_50,
        zeiss_planar_50,
    };

    fn count_non_bg_pixels(rgba: &[u8], bg: [u8; 4]) -> usize {
        let (chunks, _) = rgba.as_chunks::<4>();
        chunks
            .iter()
            .filter(|px| px[0].abs_diff(bg[0]) > 4 || px[1].abs_diff(bg[1]) > 4 || px[2].abs_diff(bg[2]) > 4)
            .count()
    }

    #[test]
    fn renders_valid_rgba_png_and_banner_sizes() {
        let planar = zeiss_planar_50();
        let cam = Lens3dCamera::default();
        assert_eq!(cam, Lens3dCamera::isometric());

        // Standard viewer RGBA render.
        let rgba = render_lens_3d_rgba(&planar, 1.4, 480, 280, cam);
        assert_eq!(rgba.len(), 480 * 280 * 4);
        assert!(count_non_bg_pixels(&rgba, cam.background_rgba) > 4_000);

        // Compact photo-banner RGBA helper (140x80).
        let banner_bg = [8, 9, 12, 255];
        let banner = render_lens_3d_iso_rgba(&planar, 2.0, 140, 80, banner_bg);
        assert_eq!(banner.len(), 140 * 80 * 4);
        assert!(count_non_bg_pixels(&banner, banner_bg) > 400);

        // PNG output header & dimensions.
        let png = render_lens_3d_png(&planar, 2.8, 360, 220, cam).expect("render 3D PNG");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let decoder = png::Decoder::new(std::io::Cursor::new(&png));
        let reader = decoder.read_info().expect("decode 3D PNG header");
        assert_eq!(reader.info().width, 360);
        assert_eq!(reader.info().height, 220);

        // Zero dimensions handled safely without panics.
        assert!(render_lens_3d_rgba(&planar, 1.4, 0, 100, cam).is_empty());
        assert!(render_lens_3d_rgba(&planar, 1.4, 100, 0, cam).is_empty());
        assert!(render_lens_3d_png(&planar, 1.4, 0, 100, cam).is_err());
    }

    #[test]
    fn cutaway_rays_and_orbit_angles_produce_distinct_renders() {
        let leica = leica_summilux_35();
        let cam_cut = Lens3dCamera::isometric();
        let cam_full = Lens3dCamera { cutaway: false, ..cam_cut };
        let cam_no_rays = Lens3dCamera { show_rays: false, ..cam_cut };

        let img_cut = render_lens_3d_rgba(&leica, 2.8, 280, 180, cam_cut);
        let img_full = render_lens_3d_rgba(&leica, 2.8, 280, 180, cam_full);
        let img_no_rays = render_lens_3d_rgba(&leica, 2.8, 280, 180, cam_no_rays);

        assert_ne!(img_cut, img_full, "cutaway vs full glass must visibly differ");
        assert_ne!(img_cut, img_no_rays, "show_rays toggle must visibly differ");

        // Orbiting around diverse yaw/pitch angles never panics and frames cleanly.
        let angles = [(0.0, 0.0), (-34.0, 22.0), (-90.0, 0.0), (52.0, -24.0), (145.0, 35.0), (0.0, 90.0)];
        let mut prev: Option<Vec<u8>> = None;
        for (yaw_deg, pitch_deg) in angles {
            let cam = Lens3dCamera { yaw_deg, pitch_deg, ..cam_cut };
            let out = render_lens_3d_rgba(&leica, 1.4, 200, 140, cam);
            assert_eq!(out.len(), 200 * 140 * 4);
            assert!(count_non_bg_pixels(&out, cam.background_rgba) > 500, "empty render at ({yaw_deg}, {pitch_deg})");
            if let Some(p) = &prev {
                assert_ne!(p, &out, "orbit view ({yaw_deg}, {pitch_deg}) must differ from previous angle");
            }
            prev = Some(out);
        }
    }

    #[test]
    fn exotic_black_hole_quadruplet_all_fields_and_degenerate_lenses_never_panic() {
        let cam = Lens3dCamera::isometric();

        // Exotic catalog lenses (Einstein black hole + Veselago negative-index metamaterial).
        for lens in [einstein_grav_50(), veselago_meta_50()] {
            let out = render_lens_3d_rgba(&lens, lens.max_aperture, 320, 200, cam);
            assert_eq!(out.len(), 320 * 200 * 4);
            assert!(count_non_bg_pixels(&out, cam.background_rgba) > 1_500);
        }

        // Synthetic co-located 4-black-hole quadrupole stage + all other FieldKinds + water & unobtainium glasses.
        let mut bh_quad = zeiss_planar_50();
        let make_bh = |ox: f64, oy: f64, strength: f64| {
            let mut f = OpticalField::gravitational_well(strength, 3.0);
            f.offset_x_mm = ox;
            f.offset_y_mm = oy;
            f
        };
        bh_quad.surfaces = vec![
            OpticalSurface::sphere(60.0, 6.0, Glass::from_nd_vd("Water", 1.333, 55.8), 20.0),
            OpticalSurface::sphere(-80.0, 4.0, Glass::air(), 20.0),
            // Co-located 4-black-hole quadrupole stage.
            OpticalSurface::field(make_bh(14.0, 0.0, 2.2), 0.0, 22.0),
            OpticalSurface::field(make_bh(-14.0, 0.0, 2.2), 0.0, 22.0),
            OpticalSurface::field(make_bh(0.0, 14.0, -2.2), 0.0, 22.0),
            OpticalSurface::field(make_bh(0.0, -14.0, -2.2), 10.0, 22.0),
            // Remaining optical field kinds.
            OpticalSurface::field(OpticalField::radial_grin(2.5), 8.0, 18.0),
            OpticalSurface::field(OpticalField::vortex_twist(2.0, 2.0), 8.0, 18.0),
            OpticalSurface::field(OpticalField::chromatic_prism(2.0, 30.0), 6.0, 18.0),
            OpticalSurface::field(OpticalField::acoustic_wave(2.0, 0.6), 6.0, 18.0),
            OpticalSurface::stop(6.0, 16.0),
            OpticalSurface::sphere(95.0, 4.0, Glass::unobtainium(), 18.0),
            OpticalSurface::sphere(-95.0, 32.0, Glass::air(), 18.0),
        ];
        let quad_out = render_lens_3d_rgba(&bh_quad, 2.0, 360, 220, cam);
        assert_eq!(quad_out.len(), 360 * 220 * 4);
        assert!(count_non_bg_pixels(&quad_out, cam.background_rgba) > 2_000);

        // Degenerate 0-surface and 1-surface lenses + non-finite camera/f_stop values never panic.
        for surfaces in [vec![], vec![OpticalSurface::flat(25.0, Glass::air(), 15.0)]] {
            let mut degen = zeiss_planar_50();
            degen.surfaces = surfaces;
            let weird_cam = Lens3dCamera { yaw_deg: f32::NAN, pitch_deg: f32::INFINITY, ..cam };
            let out = render_lens_3d_rgba(&degen, f64::NAN, 180, 120, weird_cam);
            assert_eq!(out.len(), 180 * 120 * 4);
            assert!(count_non_bg_pixels(&out, weird_cam.background_rgba) > 100);
        }
    }

    #[test]
    fn kerr_reissner_kerr_newman_and_singulux_40bh_render_distinct_valid_3d_images() {
        let cam = Lens3dCamera::isometric();
        let schw = einstein_grav_50();
        let kerr = kerr_spin_50();
        let rn = reissner_charged_50();
        let singulux = singulux_50();

        // Construct a Kerr-Newman (spinning + charged) lens sharing the Double-Gauss host.
        let mut kn = einstein_grav_50();
        for s in &mut kn.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                *f = OpticalField::kerr_newman_black_hole(1.8, 3.5, 0.72, 0.68, 22.0);
            }
        }

        // Negative-spin & tilted Kerr variant to verify spin-arrow flip and tilt visually alter output.
        let mut kerr_retro = kerr.clone();
        for s in &mut kerr_retro.surfaces {
            if let SurfaceKind::Field(ref mut f) = s.kind {
                *f = OpticalField::kerr_black_hole(1.8, 3.5, -0.95, 25.0);
            }
        }

        // Verify RN horizon radius is strictly tighter than Schwarzschild of identical softening.
        let schw_f = OpticalField::gravitational_well(1.8, 3.5);
        let rn_f = OpticalField::charged_black_hole(1.8, 3.5, 0.92);
        assert!(
            black_hole_core_radius(rn_f) < black_hole_core_radius(schw_f) * 0.90,
            "RN core radius must scale visibly tighter with q=0.92"
        );

        // Verify 40-BH Singulux core radius stays sleek & non-overlapping (< 1.0 mm vs 2.1 mm sub-ring pitch)
        // and its CAD bounding cube matches X 88.0mm, Y 88.0mm, Z ~71.1mm!
        let z_pos = singulux.surface_z_positions();
        let fg = collect_field_groups(&singulux, &z_pos);
        let layout = compute_bh_assembly_layout(&singulux, &fg);
        assert_eq!(layout.total_bh_count, 40);
        assert!(layout.is_dense());
        let first_bh = singulux
            .surfaces
            .iter()
            .find_map(|s| match s.kind {
                SurfaceKind::Field(f) if f.kind.is_black_hole() => Some(f),
                _ => None,
            })
            .expect("singulux must contain black holes");
        let singulux_r = black_hole_core_radius_in_assembly(first_bh, layout);
        assert!((0.45..1.0).contains(&singulux_r), "singulux BH core radius should stay sleek: {singulux_r}");

        let paraxial = singulux.analyze_paraxial();
        let ap = singulux.aperture_trace_params(&paraxial, singulux.max_aperture);
        let sensor_z = singulux.sensor_z_mm_at_fstop(f64::INFINITY, ap.eff_f);
        let z_hi = sensor_z.max(singulux.last_surface_z_mm());
        let dim = compute_dim_cube(&singulux, &z_pos, sensor_z, 18.0, 12.0, 0.0, z_hi);
        let dx = dim.x_max - dim.x_min;
        let dy = dim.y_max - dim.y_min;
        let dz = dim.z_max - dim.z_min;
        assert!((dx - 88.0).abs() < 1e-6, "Singulux CAD X span expected 88.0mm, got {dx:.3}");
        assert!((dy - 88.0).abs() < 1e-6, "Singulux CAD Y span expected 88.0mm, got {dy:.3}");
        assert!((70.2..=71.5).contains(&dz), "Singulux CAD Z span expected ~70.6-71.1mm, got {dz:.3}");
        assert!(
            (paraxial.total_track_mm - 71.1).abs() < 0.1,
            "Singulux paraxial track expected ~71.1mm, got {:.3}",
            paraxial.total_track_mm
        );

        // Render RGBA + PNG for every metric family and confirm all outputs are valid and pairwise distinct.
        let lenses = [
            ("schwarzschild", &schw),
            ("kerr", &kerr),
            ("kerr_retro", &kerr_retro),
            ("reissner", &rn),
            ("kerr_newman", &kn),
            ("singulux_40bh", &singulux),
        ];

        let mut renders: Vec<(&str, Vec<u8>)> = Vec::with_capacity(lenses.len());
        for (label, lens) in lenses {
            let rgba = render_lens_3d_rgba(lens, lens.max_aperture, 420, 260, cam);
            assert_eq!(rgba.len(), 420 * 260 * 4, "{label} RGBA size mismatch");
            assert!(count_non_bg_pixels(&rgba, cam.background_rgba) > 2_500, "{label} rendered too few pixels");

            let png = render_lens_3d_png(lens, lens.max_aperture, 360, 240, cam).expect("render BH 3D PNG");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{label} PNG signature invalid");
            let decoder = png::Decoder::new(std::io::Cursor::new(&png));
            let reader = decoder.read_info().expect("decode BH 3D PNG header");
            assert_eq!(reader.info().width, 360);
            assert_eq!(reader.info().height, 240);

            // Compact banner render (140x80) also succeeds cleanly.
            let banner_bg = [8, 9, 12, 255];
            let banner = render_lens_3d_iso_rgba(lens, lens.max_aperture, 140, 80, banner_bg);
            assert_eq!(banner.len(), 140 * 80 * 4);
            assert!(count_non_bg_pixels(&banner, banner_bg) > 250, "{label} banner too empty");

            renders.push((label, rgba));
        }

        for i in 0..renders.len() {
            for j in (i + 1)..renders.len() {
                assert_ne!(
                    renders[i].1, renders[j].1,
                    "3D renders for '{}' and '{}' must be visibly distinct",
                    renders[i].0, renders[j].0
                );
            }
        }
    }
}
