//! Exact viewport-to-image coordinate transforms matching `eriscamera-render/src/shaders/present.wgsl`.
//!
//! Viewport point coordinates `(x, y)` in this module use a **top-left origin** (`x in [0, view_w]`
//! left-to-right, `y in [0, view_h]` top-to-bottom), matching WGSL UV conventions (`u` right, `v` down).
//! On macOS AppKit views with a bottom-left origin, convert `top_y = view_h - ns_y`.

use eriscamera_render::ViewportTransform;

/// Minimum allowed interactive zoom level (`1.0` = exact aspect-fit).
pub const MIN_ZOOM: f32 = 1.0;
/// Maximum allowed interactive zoom level.
pub const MAX_ZOOM: f32 = 6.0;
/// Horizontal hit-test tolerance (in points on either side of the Split Compare divider).
pub const SPLIT_HIT_TOLERANCE_PT: f32 = 16.0;
/// Radial hit-test tolerance (in points) for grabbing or right-clicking a focus reticle.
pub const RETICLE_HIT_RADIUS_PT: f32 = 22.0;
/// Minimum/maximum normalized `split_x` bounds so the grabber stays reachable on screen.
pub const SPLIT_MIN_X: f32 = 0.02;
pub const SPLIT_MAX_X: f32 = 0.98;

/// Combined viewport dimensions, photo dimensions, optional top banner height (in image pixels),
/// and interactive zoom/pan transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportGeometry {
    pub view_w: f32,
    pub view_h: f32,
    pub img_w: f32,
    pub img_h: f32,
    /// Height of the optional top black lens banner in image pixels (`0.0` when disabled).
    pub banner_h: f32,
    pub transform: ViewportTransform,
}

impl ViewportGeometry {
    /// Returns a copy of this geometry with the given top banner height (clamped to `>= 0.0`).
    #[allow(dead_code)]
    #[inline]
    pub fn with_banner(mut self, banner_h: f32) -> Self {
        self.banner_h = if banner_h.is_finite() { banner_h.max(0.0) } else { 0.0 };
        self
    }

    /// Returns the sanitized non-negative banner height in image pixels.
    #[inline]
    pub fn clamped_banner_h(&self) -> f32 {
        if self.banner_h.is_finite() { self.banner_h.max(0.0) } else { 0.0 }
    }

    /// Combined presented canvas height (`img_h + banner_h`) in image pixels, matching `present.wgsl`.
    #[inline]
    pub fn total_height(&self) -> f32 {
        self.img_h.max(1.0) + self.clamped_banner_h()
    }

    /// Computes the `(fit_x, fit_y)` aspect-fit scale identical to `present.wgsl`
    /// for the full presented canvas (`img_w` × `img_h + banner_h`).
    #[inline]
    pub fn fit_scale(&self) -> (f32, f32) {
        let vw = self.view_w.max(1.0);
        let vh = self.view_h.max(1.0);
        let iw = self.img_w.max(1.0);
        let total_h = self.total_height();
        let surf_aspect = vw / vh;
        let canvas_aspect = iw / total_h;
        if surf_aspect > canvas_aspect {
            (canvas_aspect / surf_aspect, 1.0)
        } else {
            (1.0, surf_aspect / canvas_aspect)
        }
    }
}

/// Projects a top-left viewport point `(x, y)` into normalized full-canvas UV `(canvas_u, canvas_v)`.
///
/// When `banner_h == 0`, this is identical to photo UV; when `banner_h > 0`, `canvas_v in
/// [0, banner_h / total_h)` lies on the top black banner and `[banner_h / total_h, 1]` lies on the photo.
#[inline]
pub fn viewport_pt_to_canvas_uv(pt: (f32, f32), geom: ViewportGeometry) -> (f32, f32) {
    let vw = geom.view_w.max(1.0);
    let vh = geom.view_h.max(1.0);
    let sx = pt.0 / vw;
    let sy = pt.1 / vh;
    let (fit_x, fit_y) = geom.fit_scale();
    let zoom = geom.transform.zoom.max(0.05);
    let canvas_u = (sx - 0.5 - geom.transform.pan_x) / (fit_x * zoom) + 0.5;
    let canvas_v = (sy - 0.5 - geom.transform.pan_y) / (fit_y * zoom) + 0.5;
    (canvas_u, canvas_v)
}

/// Projects normalized full-canvas UV `(canvas_u, canvas_v)` into top-left viewport point `(x, y)`.
#[inline]
pub fn canvas_uv_to_viewport_pt(uv: (f32, f32), geom: ViewportGeometry) -> (f32, f32) {
    let vw = geom.view_w.max(1.0);
    let vh = geom.view_h.max(1.0);
    let (fit_x, fit_y) = geom.fit_scale();
    let zoom = geom.transform.zoom.max(0.05);
    let sx = (uv.0 - 0.5) * (fit_x * zoom) + 0.5 + geom.transform.pan_x;
    let sy = (uv.1 - 0.5) * (fit_y * zoom) + 0.5 + geom.transform.pan_y;
    (sx * vw, sy * vh)
}

/// Projects a top-left viewport point `(x, y)` into normalized **photo** UV coordinates `(u, v)`.
///
/// Values inside `[0.0, 1.0] x [0.0, 1.0]` lie on the photo region (below any top black lens banner);
/// clicks inside the top banner map to `v < 0.0`, and values outside lie on the matte obsidian backdrop.
#[inline]
pub fn viewport_pt_to_image_uv(pt: (f32, f32), geom: ViewportGeometry) -> (f32, f32) {
    let (canvas_u, canvas_v) = viewport_pt_to_canvas_uv(pt, geom);
    let ih = geom.img_h.max(1.0);
    let bh = geom.clamped_banner_h();
    let total_h = ih + bh;
    let v = (canvas_v * total_h - bh) / ih;
    (canvas_u, v)
}

/// Exact inverse of [`viewport_pt_to_image_uv`]: projects normalized **photo** UV `(u, v)` into
/// top-left viewport point coordinates `(x, y)`, offsetting below any active top banner.
#[inline]
pub fn image_uv_to_viewport_pt(uv: (f32, f32), geom: ViewportGeometry) -> (f32, f32) {
    let ih = geom.img_h.max(1.0);
    let bh = geom.clamped_banner_h();
    let total_h = ih + bh;
    let canvas_v = (uv.1 * ih + bh) / total_h;
    canvas_uv_to_viewport_pt((uv.0, canvas_v), geom)
}

/// Returns the rendered **photo** rectangle `(left, top, width, height)` in top-left viewport points
/// (strictly below the top black lens banner when `banner_h > 0`).
#[inline]
pub fn image_rect_in_viewport(geom: ViewportGeometry) -> (f32, f32, f32, f32) {
    let (x0, y0) = image_uv_to_viewport_pt((0.0, 0.0), geom);
    let (x1, y1) = image_uv_to_viewport_pt((1.0, 1.0), geom);
    (x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

/// Returns the full presented canvas rectangle `(left, top, width, height)` (top banner + photo)
/// in top-left viewport points.
#[allow(dead_code)]
#[inline]
pub fn canvas_rect_in_viewport(geom: ViewportGeometry) -> (f32, f32, f32, f32) {
    let (x0, y0) = canvas_uv_to_viewport_pt((0.0, 0.0), geom);
    let (x1, y1) = canvas_uv_to_viewport_pt((1.0, 1.0), geom);
    (x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

/// Returns the rendered top banner rectangle `(left, top, width, height)` in top-left viewport points
/// (`height == 0.0` when `banner_h == 0.0`).
#[allow(dead_code)]
#[inline]
pub fn banner_rect_in_viewport(geom: ViewportGeometry) -> (f32, f32, f32, f32) {
    let (x0, y0) = canvas_uv_to_viewport_pt((0.0, 0.0), geom);
    let (x1, y1) = image_uv_to_viewport_pt((1.0, 0.0), geom);
    (x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

/// Clamps `transform` zoom to `[MIN_ZOOM, MAX_ZOOM]` and keeps pan within reachable canvas bounds.
pub fn clamp_transform(transform: ViewportTransform, geom: ViewportGeometry) -> ViewportTransform {
    let zoom = if transform.zoom.is_finite() { transform.zoom.clamp(MIN_ZOOM, MAX_ZOOM) } else { MIN_ZOOM };
    if zoom <= MIN_ZOOM + 1e-3 {
        return ViewportTransform { zoom: MIN_ZOOM, pan_x: 0.0, pan_y: 0.0 };
    }
    let (fit_x, fit_y) = geom.fit_scale();
    let max_pan_x = ((fit_x * zoom - 1.0) * 0.5).max(0.0);
    let max_pan_y = ((fit_y * zoom - 1.0) * 0.5).max(0.0);
    let pan_x = if transform.pan_x.is_finite() { transform.pan_x.clamp(-max_pan_x, max_pan_x) } else { 0.0 };
    let pan_y = if transform.pan_y.is_finite() { transform.pan_y.clamp(-max_pan_y, max_pan_y) } else { 0.0 };
    ViewportTransform { zoom, pan_x, pan_y }
}

/// Computes a new [`ViewportTransform`] after multiplying zoom by `zoom_factor` while keeping the
/// photo/canvas point currently under top-left viewport point `cursor_pt` anchored under the cursor.
pub fn zoom_around_cursor(cursor_pt: (f32, f32), zoom_factor: f32, geom: ViewportGeometry) -> ViewportTransform {
    if !zoom_factor.is_finite() || zoom_factor <= 0.0 {
        return geom.transform;
    }
    let new_zoom = (geom.transform.zoom * zoom_factor).clamp(MIN_ZOOM, MAX_ZOOM);
    if new_zoom <= MIN_ZOOM + 1e-3 {
        return ViewportTransform::default();
    }
    let (canvas_u, canvas_v) = viewport_pt_to_canvas_uv(cursor_pt, geom);
    let sx = cursor_pt.0 / geom.view_w.max(1.0);
    let sy = cursor_pt.1 / geom.view_h.max(1.0);
    let (fit_x, fit_y) = geom.fit_scale();
    let pan_x = sx - 0.5 - (canvas_u - 0.5) * fit_x * new_zoom;
    let pan_y = sy - 0.5 - (canvas_v - 0.5) * fit_y * new_zoom;
    clamp_transform(ViewportTransform { zoom: new_zoom, pan_x, pan_y }, geom)
}

/// Applies a cursor drag delta `(dx_pt, dy_top_pt)` in top-left viewport points to the pan offset.
pub fn pan_by_delta(dx_pt: f32, dy_top_pt: f32, geom: ViewportGeometry) -> ViewportTransform {
    let vw = geom.view_w.max(1.0);
    let vh = geom.view_h.max(1.0);
    let next = ViewportTransform {
        zoom: geom.transform.zoom,
        pan_x: geom.transform.pan_x + dx_pt / vw,
        pan_y: geom.transform.pan_y + dy_top_pt / vh,
    };
    clamp_transform(next, geom)
}

/// Returns `true` when top-left viewport point `top` lies within [`SPLIT_HIT_TOLERANCE_PT`]
/// horizontally of the Split Compare divider at normalized image coordinate `split_x` and vertically
/// within the photo bounds (with small padding).
#[inline]
pub fn hit_test_split_divider(top: (f32, f32), split_x: f32, geom: ViewportGeometry) -> bool {
    let clamped_split = if split_x.is_finite() { split_x.clamp(SPLIT_MIN_X, SPLIT_MAX_X) } else { 0.5 };
    let (div_x, _) = image_uv_to_viewport_pt((clamped_split, 0.5), geom);
    let (_, img_top, _, img_h) = image_rect_in_viewport(geom);
    let within_x = (top.0 - div_x).abs() <= SPLIT_HIT_TOLERANCE_PT;
    let within_y = top.1 >= img_top - SPLIT_HIT_TOLERANCE_PT && top.1 <= img_top + img_h + SPLIT_HIT_TOLERANCE_PT;
    within_x && within_y
}

/// Projects top-left viewport point `top` into a clamped normalized `split_x` in `[SPLIT_MIN_X, SPLIT_MAX_X]`.
#[inline]
pub fn split_x_for_viewport_pt(top: (f32, f32), geom: ViewportGeometry) -> f32 {
    let (u, _) = viewport_pt_to_image_uv(top, geom);
    if u.is_finite() { u.clamp(SPLIT_MIN_X, SPLIT_MAX_X) } else { 0.5 }
}

/// Finds the nearest active focus reticle within [`RETICLE_HIT_RADIUS_PT`] of top-left viewport
/// point `top`, returning its index in `focus_points` (where `0` is the primary reticle).
pub fn hit_test_focus_point(top: (f32, f32), focus_points: &[[f32; 2]], geom: ViewportGeometry) -> Option<usize> {
    let max_dist_sq = RETICLE_HIT_RADIUS_PT * RETICLE_HIT_RADIUS_PT;
    let mut best: Option<(usize, f32)> = None;
    for (idx, &[u, v]) in focus_points.iter().enumerate() {
        let (rx, ry) = image_uv_to_viewport_pt((u, v), geom);
        let dx = top.0 - rx;
        let dy = top.1 - ry;
        let dist_sq = dx * dx + dy * dy;
        if dist_sq <= max_dist_sq && best.is_none_or(|(_, best_sq)| dist_sq < best_sq) {
            best = Some((idx, dist_sq));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Chooses a clean, visually distinct normalized UV coordinate for a newly added focus point
/// (used by the Inspector `+ Add Focus` button so points never pile directly atop one another).
pub fn next_focus_offset_uv(existing: &[[f32; 2]]) -> [f32; 2] {
    const CANDIDATES: [[f32; 2]; 16] = [
        [0.72, 0.32],
        [0.28, 0.34],
        [0.74, 0.72],
        [0.50, 0.24],
        [0.50, 0.78],
        [0.24, 0.60],
        [0.78, 0.52],
        [0.38, 0.48],
        [0.62, 0.56],
        [0.34, 0.22],
        [0.66, 0.22],
        [0.32, 0.80],
        [0.68, 0.82],
        [0.18, 0.42],
        [0.82, 0.36],
        [0.50, 0.50],
    ];
    for cand in CANDIDATES {
        let too_close = existing.iter().any(|&[u, v]| {
            let du = cand[0] - u;
            let dv = cand[1] - v;
            du * du + dv * dv < 0.08 * 0.08
        });
        if !too_close {
            return cand;
        }
    }
    let idx = existing.len() % CANDIDATES.len();
    CANDIDATES[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, eps: f32, label: &str) {
        assert!((a - b).abs() <= eps, "{label}: expected {b}, got {a} (diff {})", (a - b).abs());
    }

    #[test]
    fn viewport_and_image_uv_are_exact_inverses_across_aspects_and_transforms() {
        let cases = [
            // Landscape image in wider landscape viewport (pillarboxed)
            ViewportGeometry {
                view_w: 1200.0,
                view_h: 700.0,
                img_w: 1440.0,
                img_h: 960.0,
                banner_h: 0.0,
                transform: ViewportTransform::default(),
            },
            // Landscape image in tall portrait viewport (letterboxed)
            ViewportGeometry {
                view_w: 600.0,
                view_h: 900.0,
                img_w: 1600.0,
                img_h: 900.0,
                banner_h: 0.0,
                transform: ViewportTransform::default(),
            },
            // Portrait image in landscape viewport (pillarboxed)
            ViewportGeometry {
                view_w: 1004.0,
                view_h: 788.0,
                img_w: 3000.0,
                img_h: 4000.0,
                banner_h: 0.0,
                transform: ViewportTransform::default(),
            },
            // Zoomed + panned landscape
            ViewportGeometry {
                view_w: 1004.0,
                view_h: 788.0,
                img_w: 1600.0,
                img_h: 1066.0,
                banner_h: 0.0,
                transform: ViewportTransform { zoom: 2.75, pan_x: 0.22, pan_y: -0.18 },
            },
            // Zoomed + panned portrait
            ViewportGeometry {
                view_w: 960.0,
                view_h: 720.0,
                img_w: 2400.0,
                img_h: 3600.0,
                banner_h: 0.0,
                transform: ViewportTransform { zoom: 4.2, pan_x: -0.35, pan_y: 0.41 },
            },
        ];

        let uv_samples = [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.22, 0.80), (0.73, 0.31), (0.05, 0.92)];

        for (ci, geom) in cases.iter().enumerate() {
            for &(u, v) in &uv_samples {
                let pt = image_uv_to_viewport_pt((u, v), *geom);
                let (u2, v2) = viewport_pt_to_image_uv(pt, *geom);
                assert_close(u2, u, 1e-4, &format!("case {ci} roundtrip u"));
                assert_close(v2, v, 1e-4, &format!("case {ci} roundtrip v"));

                let pt2 = image_uv_to_viewport_pt((u2, v2), *geom);
                assert_close(pt2.0, pt.0, 1e-2, &format!("case {ci} roundtrip x"));
                assert_close(pt2.1, pt.1, 1e-2, &format!("case {ci} roundtrip y"));
            }

            // Image center (0.5, 0.5) with zero pan maps to exact viewport center.
            if geom.transform.pan_x == 0.0 && geom.transform.pan_y == 0.0 {
                let c = image_uv_to_viewport_pt((0.5, 0.5), *geom);
                assert_close(c.0, geom.view_w * 0.5, 1e-3, &format!("case {ci} center x"));
                assert_close(c.1, geom.view_h * 0.5, 1e-3, &format!("case {ci} center y"));
            }
        }
    }

    #[test]
    fn zoom_around_cursor_keeps_pointed_image_uv_stationary() {
        let geom = ViewportGeometry {
            view_w: 1000.0,
            view_h: 800.0,
            img_w: 1500.0,
            img_h: 1000.0,
            banner_h: 0.0,
            transform: ViewportTransform { zoom: 1.5, pan_x: 0.0, pan_y: 0.0 },
        };
        let cursor = (640.0, 310.0);
        let uv_before = viewport_pt_to_image_uv(cursor, geom);

        let next = zoom_around_cursor(cursor, 1.8, geom);
        assert!(next.zoom > geom.transform.zoom);
        let geom_after = ViewportGeometry { transform: next, ..geom };
        let uv_after = viewport_pt_to_image_uv(cursor, geom_after);

        assert_close(uv_after.0, uv_before.0, 1e-3, "zoom anchor u");
        assert_close(uv_after.1, uv_before.1, 1e-3, "zoom anchor v");
    }

    #[test]
    fn image_rect_matches_aspect_fit_bounds() {
        let geom = ViewportGeometry {
            view_w: 1000.0,
            view_h: 500.0,
            img_w: 1000.0,
            img_h: 1000.0,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
        };
        let (x, y, w, h) = image_rect_in_viewport(geom);
        assert_close(x, 250.0, 1e-3, "pillarbox left");
        assert_close(y, 0.0, 1e-3, "pillarbox top");
        assert_close(w, 500.0, 1e-3, "pillarbox width");
        assert_close(h, 500.0, 1e-3, "pillarbox height");
    }

    #[test]
    fn split_compare_hit_test_and_clamping() {
        let geom = ViewportGeometry {
            view_w: 1000.0,
            view_h: 500.0,
            img_w: 1000.0,
            img_h: 1000.0,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
        };
        // Image occupies x = 250..750, y = 0..500; split_x = 0.5 maps to x = 500.
        assert!(hit_test_split_divider((500.0, 250.0), 0.5, geom));
        assert!(hit_test_split_divider((515.5, 250.0), 0.5, geom));
        assert!(hit_test_split_divider((484.5, 10.0), 0.5, geom));
        assert!(!hit_test_split_divider((520.0, 250.0), 0.5, geom));
        assert!(!hit_test_split_divider((480.0, 250.0), 0.5, geom));

        // Dragging past edges clamps safely to [SPLIT_MIN_X, SPLIT_MAX_X].
        assert_close(split_x_for_viewport_pt((0.0, 250.0), geom), SPLIT_MIN_X, 1e-5, "left clamp");
        assert_close(split_x_for_viewport_pt((1000.0, 250.0), geom), SPLIT_MAX_X, 1e-5, "right clamp");
        assert_close(split_x_for_viewport_pt((500.0, 250.0), geom), 0.5, 1e-5, "center split");
        assert_close(split_x_for_viewport_pt((625.0, 250.0), geom), 0.75, 1e-5, "quarter split");
    }

    #[test]
    fn multi_focus_reticle_hit_test_picks_nearest_within_radius_and_respects_zoom() {
        let geom = ViewportGeometry {
            view_w: 1000.0,
            view_h: 500.0,
            img_w: 1000.0,
            img_h: 1000.0,
            banner_h: 0.0,
            transform: ViewportTransform::default(),
        };
        // Image occupies x = 250..750, y = 0..500.
        // Point 0 at (0.5, 0.5) -> (500, 250)
        // Point 1 at (0.52, 0.5) -> (510, 250)
        // Point 2 at (0.8, 0.2) -> (650, 100)
        let pts = [[0.5, 0.5], [0.52, 0.5], [0.8, 0.2]];

        assert_eq!(hit_test_focus_point((500.0, 250.0), &pts, geom), Some(0));
        assert_eq!(hit_test_focus_point((504.0, 250.0), &pts, geom), Some(0));
        assert_eq!(hit_test_focus_point((506.0, 250.0), &pts, geom), Some(1));
        assert_eq!(hit_test_focus_point((650.0, 121.5), &pts, geom), Some(2));
        assert_eq!(hit_test_focus_point((650.0, 123.0), &pts, geom), None);
        assert_eq!(hit_test_focus_point((300.0, 300.0), &pts, geom), None);
        assert_eq!(hit_test_focus_point((500.0, 250.0), &[], geom), None);

        // Zoomed & panned viewport still hits exact projected point.
        let zoomed = ViewportGeometry { transform: ViewportTransform { zoom: 2.5, pan_x: 0.1, pan_y: -0.15 }, ..geom };
        let projected = image_uv_to_viewport_pt((0.8, 0.2), zoomed);
        assert_eq!(hit_test_focus_point((projected.0 + 10.0, projected.1 - 10.0), &pts, zoomed), Some(2));
        assert_eq!(hit_test_focus_point((projected.0 + 25.0, projected.1), &pts, zoomed), None);
    }

    #[test]
    fn top_banner_offsets_photo_uv_and_roundtrips_with_zoom_and_pan() {
        // 1600x1000 photo + 200px top banner -> 1600x1200 (exact 4:3 canvas) inside 1200x900 viewport.
        let geom = ViewportGeometry {
            view_w: 1200.0,
            view_h: 900.0,
            img_w: 1600.0,
            img_h: 1000.0,
            banner_h: 200.0,
            transform: ViewportTransform::default(),
        };

        // Combined canvas fills 0..1200 x 0..900; banner occupies top 150 pt, photo occupies y = 150..900.
        let (fx, fy) = geom.fit_scale();
        assert_close(fx, 1.0, 1e-5, "banner 4:3 fit_x");
        assert_close(fy, 1.0, 1e-5, "banner 4:3 fit_y");

        let (bx, by, bw, bh) = banner_rect_in_viewport(geom);
        assert_close(bx, 0.0, 1e-3, "banner left");
        assert_close(by, 0.0, 1e-3, "banner top");
        assert_close(bw, 1200.0, 1e-3, "banner width");
        assert_close(bh, 150.0, 1e-3, "banner height");

        let (ix, iy, iw, ih) = image_rect_in_viewport(geom);
        assert_close(ix, 0.0, 1e-3, "photo left below banner");
        assert_close(iy, 150.0, 1e-3, "photo top below banner");
        assert_close(iw, 1200.0, 1e-3, "photo width below banner");
        assert_close(ih, 750.0, 1e-3, "photo height below banner");

        // Photo center (0.5, 0.5) lands at center of photo region (600, 150 + 375 = 525), NOT (600, 450).
        let center_pt = image_uv_to_viewport_pt((0.5, 0.5), geom);
        assert_close(center_pt.0, 600.0, 1e-3, "photo center x");
        assert_close(center_pt.1, 525.0, 1e-3, "photo center y shifted below banner");

        // Clicking inside the top banner produces negative photo v (< 0.0).
        let (banner_u, banner_v) = viewport_pt_to_image_uv((600.0, 75.0), geom);
        assert_close(banner_u, 0.5, 1e-4, "banner click u");
        assert_close(banner_v, -0.1, 1e-4, "banner click yields negative photo v");

        // Split divider hit-test respects the photo bounds below the banner and rejects clicks near top of banner.
        assert!(hit_test_split_divider((600.0, 525.0), 0.5, geom));
        assert!(!hit_test_split_divider((600.0, 40.0), 0.5, geom));

        // Exact round-trip across zoomed & panned landscape and portrait views with top banners.
        let banner_cases = [
            geom,
            ViewportGeometry {
                view_w: 1004.0,
                view_h: 788.0,
                img_w: 1600.0,
                img_h: 1066.0,
                banner_h: 140.0,
                transform: ViewportTransform { zoom: 2.4, pan_x: 0.19, pan_y: -0.23 },
            },
            ViewportGeometry {
                view_w: 960.0,
                view_h: 720.0,
                img_w: 3000.0,
                img_h: 4000.0,
                banner_h: 264.0,
                transform: ViewportTransform { zoom: 3.6, pan_x: -0.28, pan_y: 0.34 },
            },
        ];
        let uv_samples = [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.22, 0.80), (0.78, 0.15)];

        for (ci, g) in banner_cases.iter().enumerate() {
            for &(u, v) in &uv_samples {
                let pt = image_uv_to_viewport_pt((u, v), *g);
                let (u2, v2) = viewport_pt_to_image_uv(pt, *g);
                assert_close(u2, u, 1e-4, &format!("banner case {ci} roundtrip u"));
                assert_close(v2, v, 1e-4, &format!("banner case {ci} roundtrip v"));
            }
        }

        // Zooming around a cursor point on the photo keeps that exact photo (u, v) anchored under the cursor!
        let zoomed_base = ViewportGeometry {
            view_w: 1004.0,
            view_h: 788.0,
            img_w: 1600.0,
            img_h: 1066.0,
            banner_h: 140.0,
            transform: ViewportTransform { zoom: 1.4, pan_x: 0.05, pan_y: -0.04 },
        };
        let cursor = (680.0, 470.0);
        let uv_before = viewport_pt_to_image_uv(cursor, zoomed_base);
        let next = zoom_around_cursor(cursor, 1.75, zoomed_base);
        let zoomed_after = ViewportGeometry { transform: next, ..zoomed_base };
        let uv_after = viewport_pt_to_image_uv(cursor, zoomed_after);
        assert_close(uv_after.0, uv_before.0, 1e-3, "banner zoom anchor u");
        assert_close(uv_after.1, uv_before.1, 1e-3, "banner zoom anchor v");

        // Focus reticle hit-testing hits exact offset photo point when zoomed & panned with a banner.
        let focus_pts = [[0.25, 0.75], [0.70, 0.30]];
        let target_pt = image_uv_to_viewport_pt((0.70, 0.30), zoomed_after);
        assert_eq!(hit_test_focus_point((target_pt.0 + 8.0, target_pt.1 - 6.0), &focus_pts, zoomed_after), Some(1));
    }

    #[test]
    fn next_focus_offset_uv_avoids_overlapping_existing_points() {
        let mut pts = vec![[0.5, 0.5]];
        for _ in 0..8 {
            let next = next_focus_offset_uv(&pts);
            assert!((0.0..=1.0).contains(&next[0]) && (0.0..=1.0).contains(&next[1]));
            for &[u, v] in &pts {
                let d = ((next[0] - u).powi(2) + (next[1] - v).powi(2)).sqrt();
                assert!(d >= 0.08, "next focus {next:?} too close to existing [{u}, {v}]");
            }
            pts.push(next);
        }
    }
}
