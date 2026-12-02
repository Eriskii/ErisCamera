//! Optical depth conversions, letterboxed tensor preprocessing, fast guided upsampling,
//! and thin-lens Circle-of-Confusion physics.

use eriscamera_image::{ColorSpace, LinearRgbImage, linear_p3_to_linear_srgb, linear_to_srgb_channel};
use half::f16;
use rayon::prelude::*;

use crate::types::DistanceMapping;

/// Minimum supported metric depth in meters (5 cm).
pub const MIN_DEPTH_M: f32 = 0.05;
/// Maximum supported metric depth in meters (500 m).
pub const MAX_DEPTH_M: f32 = 500.0;
/// Full-frame 35mm sensor diagonal in millimeters (`sqrt(36^2 + 24^2)`).
pub const FULL_FRAME_DIAGONAL_MM: f32 = 43.266_615;

/// Preprocessed letterboxed frame ready for Depth Pro 2 / FOV model inference.
///
/// Tracks whether a portrait source image was rotated 90° clockwise to fill a landscape
/// inference tensor, along with the exact active crop box so predicted depth maps can be
/// unprojected cleanly back to the original photo's orientation and aspect ratio.
#[derive(Debug, Clone)]
pub struct PreparedFrame {
    /// Original source image width in pixels.
    pub source_width: u32,
    /// Original source image height in pixels.
    pub source_height: u32,
    /// Inference tensor width in pixels.
    pub target_width: u32,
    /// Inference tensor height in pixels.
    pub target_height: u32,
    /// True if the source image was rotated 90° CW into landscape before letterboxing.
    pub rotated: bool,
    /// Left X offset of the active content region inside the tensor.
    pub crop_x: u32,
    /// Top Y offset of the active content region inside the tensor.
    pub crop_y: u32,
    /// Width of the active content region inside the tensor.
    pub crop_w: u32,
    /// Height of the active content region inside the tensor.
    pub crop_h: u32,
    /// Uniform pixel scale factor from oriented source pixels to tensor pixels.
    pub scale: f32,
    /// NCHW `[1, 3, target_height, target_width]` sRGB `[0, 1]` tensor in IEEE-754 `f16`.
    pub nchw_f16: Vec<f16>,
}

impl PreparedFrame {
    /// Converts the prepared `f16` NCHW tensor to `f32` (useful for ONNX Runtime / CPU backends).
    pub fn to_nchw_f32(&self) -> Vec<f32> {
        self.nchw_f16.iter().map(|v| v.to_f32()).collect()
    }

    /// Converts a source-image focal length in pixels into tensor-pixel units.
    #[inline]
    pub fn focal_px_in_tensor(&self, source_f_px: f32) -> f32 {
        source_f_px * self.scale
    }

    /// Converts a tensor-space focal length in pixels back into source-image pixel units.
    #[inline]
    pub fn focal_px_from_tensor(&self, tensor_f_px: f32) -> f32 {
        tensor_f_px / self.scale.max(1e-6)
    }
}

/// Converts Apple Depth Pro 2 canonical inverse depth into metric depth in meters.
///
/// Exact Depth Pro 2 formula:
/// `depth_m = f_px / (width * max(inv_d, 1e-5))`, clamped to `[MIN_DEPTH_M, MAX_DEPTH_M]`.
pub fn inverse_depth_to_meters(inverse_depth: &[f32], width: u32, f_px: f32) -> Vec<f32> {
    let safe_w = width.max(1) as f32;
    let safe_f = if f_px.is_finite() && f_px > 0.0 { f_px } else { safe_w };
    let scale = safe_f / safe_w;

    inverse_depth
        .iter()
        .map(|&inv_d| {
            let safe_inv = if inv_d.is_finite() { inv_d.max(1e-5) } else { 1e-5 };
            (scale / safe_inv).clamp(MIN_DEPTH_M, MAX_DEPTH_M)
        })
        .collect()
}

/// Prepares a scene-referred `LinearRgbImage` into a letterboxed `(1, 3, target_h, target_w)`
/// NCHW sRGB `[0, 1]` `f16` tensor.
///
/// If the source image is portrait (`height > width`) and the target tensor is landscape
/// (`target_w > target_h`), the image is rotated 90° CW first so portrait smartphone photos
/// use full 16:9 pixel density rather than narrow pillarboxed columns.
pub fn prepare_letterboxed_tensor(image: &LinearRgbImage, target_w: u32, target_h: u32) -> PreparedFrame {
    let target_w = target_w.max(1);
    let target_h = target_h.max(1);

    if image.width == 0 || image.height == 0 {
        let plane_len = (target_w as usize) * (target_h as usize);
        return PreparedFrame {
            source_width: image.width,
            source_height: image.height,
            target_width: target_w,
            target_height: target_h,
            rotated: false,
            crop_x: 0,
            crop_y: 0,
            crop_w: target_w,
            crop_h: target_h,
            scale: 1.0,
            nchw_f16: vec![f16::ZERO; 3 * plane_len],
        };
    }

    let rotated = image.height > image.width && target_w > target_h;
    let rotated_img;
    let work: &LinearRgbImage = if rotated {
        rotated_img = image.rotate_90_cw();
        &rotated_img
    } else {
        image
    };

    let scale = (target_w as f32 / work.width as f32).min(target_h as f32 / work.height as f32);
    let crop_w = ((work.width as f32 * scale).round() as u32).clamp(1, target_w);
    let crop_h = ((work.height as f32 * scale).round() as u32).clamp(1, target_h);
    let crop_x = (target_w - crop_w) / 2;
    let crop_y = (target_h - crop_h) / 2;

    let tw = target_w as usize;
    let th = target_h as usize;
    let plane_len = tw * th;
    let mut nchw_f16 = vec![f16::ZERO; 3 * plane_len];
    let (r_plane, gb_planes) = nchw_f16.split_at_mut(plane_len);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane_len);

    r_plane.par_chunks_mut(tw).zip(g_plane.par_chunks_mut(tw)).zip(b_plane.par_chunks_mut(tw)).enumerate().for_each(
        |(y, ((r_row, g_row), b_row))| {
            let v = (((y as f32 - crop_y as f32) + 0.5) / crop_h as f32).clamp(0.0, 1.0);
            for x in 0..tw {
                let u = (((x as f32 - crop_x as f32) + 0.5) / crop_w as f32).clamp(0.0, 1.0);
                let lin = work.sample_bilinear(u, v);
                let lin_srgb = match work.color_space {
                    ColorSpace::LinearSrgb => lin,
                    ColorSpace::LinearDisplayP3 => linear_p3_to_linear_srgb(lin),
                };
                r_row[x] = f16::from_f32(linear_to_srgb_channel(lin_srgb[0].clamp(0.0, 1.0)));
                g_row[x] = f16::from_f32(linear_to_srgb_channel(lin_srgb[1].clamp(0.0, 1.0)));
                b_row[x] = f16::from_f32(linear_to_srgb_channel(lin_srgb[2].clamp(0.0, 1.0)));
            }
        },
    );

    PreparedFrame {
        source_width: image.width,
        source_height: image.height,
        target_width: target_w,
        target_height: target_h,
        rotated,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        scale,
        nchw_f16,
    }
}

/// Convenience helper returning both the `PreparedFrame` metadata and an `f32` NCHW tensor.
pub fn prepare_letterboxed_tensor_f32(
    image: &LinearRgbImage,
    target_w: u32,
    target_h: u32,
) -> (PreparedFrame, Vec<f32>) {
    let frame = prepare_letterboxed_tensor(image, target_w, target_h);
    let f32_data = frame.to_nchw_f32();
    (frame, f32_data)
}

/// Crops the letterboxed region and rotates back (90° CCW if `frame.rotated` is true) so the
/// depth map matches the original source photo's exact orientation and aspect ratio.
///
/// Returns `(depth_meters, out_width, out_height)` at model resolution.
pub fn unproject_depth_to_source(depth_tensor: &[f32], frame: &PreparedFrame) -> (Vec<f32>, u32, u32) {
    unproject_depth_with_dims(depth_tensor, frame.target_width, frame.target_height, frame)
}

/// Same as [`unproject_depth_to_source`], allowing an output tensor whose spatial dimensions
/// `(tensor_w, tensor_h)` differ from `(frame.target_width, frame.target_height)`.
pub fn unproject_depth_with_dims(
    depth_tensor: &[f32],
    tensor_w: u32,
    tensor_h: u32,
    frame: &PreparedFrame,
) -> (Vec<f32>, u32, u32) {
    if depth_tensor.is_empty() || tensor_w == 0 || tensor_h == 0 {
        return (Vec::new(), 0, 0);
    }
    assert_eq!(depth_tensor.len(), (tensor_w as usize) * (tensor_h as usize));

    let sx = tensor_w as f32 / frame.target_width.max(1) as f32;
    let sy = tensor_h as f32 / frame.target_height.max(1) as f32;

    let cx = ((frame.crop_x as f32 * sx).round() as u32).min(tensor_w - 1);
    let cy = ((frame.crop_y as f32 * sy).round() as u32).min(tensor_h - 1);
    let cw = ((frame.crop_w as f32 * sx).round() as u32).clamp(1, tensor_w - cx);
    let ch = ((frame.crop_h as f32 * sy).round() as u32).clamp(1, tensor_h - cy);

    let tw = tensor_w as usize;
    let mut cropped = Vec::with_capacity((cw as usize) * (ch as usize));
    for y in cy..(cy + ch) {
        let row_start = (y as usize) * tw + (cx as usize);
        cropped.extend_from_slice(&depth_tensor[row_start..(row_start + cw as usize)]);
    }

    if !frame.rotated {
        return (cropped, cw, ch);
    }

    // Undo the 90° CW rotation applied in `prepare_letterboxed_tensor` by rotating 90° CCW.
    // For `(x, y)` in `(cw, ch)`, CCW maps to `(y, cw - 1 - x)` in `(ch, cw)`.
    let out_w = ch;
    let out_h = cw;
    let mut unrotated = vec![0.0f32; (out_w as usize) * (out_h as usize)];
    for y in 0..ch {
        for x in 0..cw {
            let val = cropped[(y as usize) * (cw as usize) + (x as usize)];
            let dx = y;
            let dy = cw - 1 - x;
            unrotated[(dy as usize) * (out_w as usize) + (dx as usize)] = val;
        }
    }
    (unrotated, out_w, out_h)
}

/// Fast O(N) edge-aware Guided Filter upsampling (He et al.) operating in the inverse-depth
/// (disparity) domain, guided by full-resolution image luminance.
///
/// Output values are clamped within the local low-resolution disparity neighborhood `[min, max]`
/// to guarantee zero ringing, zero NaNs, and strictly positive metric depths.
#[allow(clippy::too_many_arguments)]
pub fn guided_upsample_depth(
    depth_low: &[f32],
    low_w: u32,
    low_h: u32,
    guide_luma: &[f32],
    full_w: u32,
    full_h: u32,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    if depth_low.is_empty() || guide_luma.is_empty() || low_w == 0 || low_h == 0 || full_w == 0 || full_h == 0 {
        return Vec::new();
    }
    assert_eq!(depth_low.len(), (low_w as usize) * (low_h as usize));
    assert_eq!(guide_luma.len(), (full_w as usize) * (full_h as usize));

    let inv_max_depth = 1.0 / MAX_DEPTH_M;
    let inv_min_depth = 1.0 / MIN_DEPTH_M;
    let safe_eps = if eps.is_finite() { eps.max(1e-6) } else { 1e-4 };

    // Convert low-res depth to inverse depth (disparity) — linear in Circle of Confusion.
    let p_low: Vec<f32> = depth_low
        .iter()
        .map(|&d| {
            let clamped = if d.is_finite() { d.clamp(MIN_DEPTH_M, MAX_DEPTH_M) } else { MAX_DEPTH_M };
            1.0 / clamped
        })
        .collect();

    // Soft-compress HDR luminance above 1.0 so bright speculars do not distort local variance,
    // while keeping standard `[0, 1]` luminance untouched.
    let guide_full: Vec<f32> = guide_luma.par_iter().map(|&y| compress_guide_luma(y)).collect();

    // Fast Guided Filter (He & Sun 2015): compute linear coefficients `(a, b)` at the
    // low-res depth grid (using area-averaged guide luminance) so `I` and `p` match grids
    // with zero bilinear pre-blur attenuation, then bilinearly upsample `(mean_a, mean_b)`
    // and evaluate `q = mean_a * I_full + mean_b` at full image resolution.
    let work_w = low_w.min(full_w).max(1);
    let work_h = low_h.min(full_h).max(1);
    let r_work = ((radius.max(1) as f32 * (work_w as f32 / full_w as f32)).round() as usize).max(1);

    let i_work = if work_w == full_w && work_h == full_h {
        guide_full.clone()
    } else {
        downsample_plane_area(&guide_full, full_w, full_h, work_w, work_h)
    };
    let p_work = if work_w == low_w && work_h == low_h {
        p_low.clone()
    } else {
        downsample_plane_area(&p_low, low_w, low_h, work_w, work_h)
    };

    let n_work = (work_w as usize) * (work_h as usize);
    let ii_work: Vec<f32> = i_work.par_iter().map(|&v| v * v).collect();
    let ip_work: Vec<f32> = i_work.par_iter().zip(p_work.par_iter()).map(|(&iv, &pv)| iv * pv).collect();

    let mean_i = box_filter_f32(&i_work, work_w, work_h, r_work);
    let mean_p = box_filter_f32(&p_work, work_w, work_h, r_work);
    let corr_ii = box_filter_f32(&ii_work, work_w, work_h, r_work);
    let corr_ip = box_filter_f32(&ip_work, work_w, work_h, r_work);

    let mut a = vec![0.0f32; n_work];
    let mut b = vec![0.0f32; n_work];
    a.par_iter_mut().zip(b.par_iter_mut()).enumerate().for_each(|(idx, (a_out, b_out))| {
        let mi = mean_i[idx];
        let mp = mean_p[idx];
        let var_i = (corr_ii[idx] - mi * mi).max(0.0);
        let cov_ip = corr_ip[idx] - mi * mp;
        let av = cov_ip / (var_i + safe_eps);
        *a_out = av;
        *b_out = mp - av * mi;
    });

    let mean_a = box_filter_f32(&a, work_w, work_h, r_work);
    let mean_b = box_filter_f32(&b, work_w, work_h, r_work);

    // Local min/max envelope on low-res disparity prevents any ringing or negative depth overshoot.
    let clamp_r = ((radius.max(1) as f32 * (low_w as f32 / full_w as f32)).ceil() as usize).clamp(1, 3);
    let p_min_low = separable_extrema_filter(&p_low, low_w, low_h, clamp_r, false);
    let p_max_low = separable_extrema_filter(&p_low, low_w, low_h, clamp_r, true);

    let fw = full_w as usize;
    let fh = full_h as usize;
    let same_work = work_w == full_w && work_h == full_h;
    let mut out = vec![0.0f32; fw * fh];

    out.par_chunks_mut(fw).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / full_h as f32;
        let fy_low = (v * low_h as f32 - 0.5).clamp(0.0, (low_h - 1) as f32);
        let ly0 = fy_low.floor() as usize;
        let ly1 = (ly0 + 1).min((low_h - 1) as usize);
        let lw = low_w as usize;
        let row_base = y * fw;

        for (x, dst) in row.iter_mut().enumerate() {
            let u = (x as f32 + 0.5) / full_w as f32;
            let (ma, mb) = if same_work {
                let idx = row_base + x;
                (mean_a[idx], mean_b[idx])
            } else {
                (
                    sample_plane_bilinear(&mean_a, work_w, work_h, u, v),
                    sample_plane_bilinear(&mean_b, work_w, work_h, u, v),
                )
            };

            let q = ma * guide_full[row_base + x] + mb;

            let fx_low = (u * low_w as f32 - 0.5).clamp(0.0, (low_w - 1) as f32);
            let lx0 = fx_low.floor() as usize;
            let lx1 = (lx0 + 1).min((low_w - 1) as usize);

            let lo_p = p_min_low[ly0 * lw + lx0]
                .min(p_min_low[ly0 * lw + lx1])
                .min(p_min_low[ly1 * lw + lx0])
                .min(p_min_low[ly1 * lw + lx1])
                .max(inv_max_depth);
            let hi_p = p_max_low[ly0 * lw + lx0]
                .max(p_max_low[ly0 * lw + lx1])
                .max(p_max_low[ly1 * lw + lx0])
                .max(p_max_low[ly1 * lw + lx1])
                .min(inv_min_depth);

            let q_safe = if q.is_finite() { q.clamp(lo_p, hi_p.max(lo_p)) } else { lo_p };
            *dst = (1.0 / q_safe).clamp(MIN_DEPTH_M, MAX_DEPTH_M);
        }
    });

    out
}

/// Bilinearly resizes a single-channel `f32` plane from `(src_w, src_h)` to `(dst_w, dst_h)`.
pub fn resize_plane_bilinear(src: &[f32], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<f32> {
    if src.is_empty() || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / dst_h as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let u = (x as f32 + 0.5) / dst_w as f32;
            *dst = sample_plane_bilinear(src, src_w, src_h, u, v);
        }
    });
    out
}

/// Maps a scene depth value in meters for a target emulated full-frame lens focal length.
///
/// - [`DistanceMapping::RealDist`]: keeps physical metric distance unchanged.
/// - [`DistanceMapping::EquivMag`]: scales depth by `emulated_focal_mm / source_focal_35mm.max(8.0)`
///   to match shooting at equivalent subject framing magnification with the emulated focal length.
#[inline]
pub fn map_depth_for_lens(
    depth_m: f32,
    mapping: DistanceMapping,
    source_focal_35mm: f32,
    emulated_focal_mm: f32,
) -> f32 {
    match mapping {
        DistanceMapping::RealDist => depth_m,
        DistanceMapping::EquivMag => depth_m * (emulated_focal_mm / source_focal_35mm.max(8.0)),
    }
}

/// Computes the physical signed Circle of Confusion diameter in sensor millimeters using the
/// thin-lens optical equation.
///
/// Sign convention:
/// - Negative (`< 0.0`): foreground (closer than `focus_m`)
/// - Zero (`== 0.0`): in-focus plane (`depth_m == focus_m`)
/// - Positive (`> 0.0`): background (farther than `focus_m`)
#[inline]
pub fn thin_lens_signed_coc_mm(depth_m: f32, focus_m: f32, focal_mm: f32, f_stop: f32) -> f32 {
    let z = depth_m * 1000.0;
    let zf = focus_m * 1000.0;
    let f = focal_mm.max(1.0);
    let n = f_stop.max(0.5);
    let mag = f / (zf - f).max(1.0);
    (f / n) * mag * (z - zf) / z.max(1.0)
}

#[inline]
fn compress_guide_luma(y: f32) -> f32 {
    let y = if y.is_finite() { y.max(0.0) } else { 0.0 };
    if y <= 1.0 { y } else { 1.0 + (y - 1.0) / (1.0 + (y - 1.0)) }
}

#[inline]
fn sample_plane_bilinear(plane: &[f32], width: u32, height: u32, u: f32, v: f32) -> f32 {
    let fx = (u * width as f32 - 0.5).clamp(0.0, (width - 1) as f32);
    let fy = (v * height as f32 - 0.5).clamp(0.0, (height - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min((width - 1) as usize);
    let y1 = (y0 + 1).min((height - 1) as usize);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w = width as usize;

    let v00 = plane[y0 * w + x0];
    let v10 = plane[y0 * w + x1];
    let v01 = plane[y1 * w + x0];
    let v11 = plane[y1 * w + x1];

    let top = v00 * (1.0 - tx) + v10 * tx;
    let bot = v01 * (1.0 - tx) + v11 * tx;
    top * (1.0 - ty) + bot * ty
}

/// Exact box-area downsampling for anti-aliased guide luminance reduction.
fn downsample_plane_area(src: &[f32], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<f32> {
    if src_w <= dst_w && src_h <= dst_h {
        return resize_plane_bilinear(src, src_w, src_h, dst_w, dst_h);
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_mut(dw).enumerate().for_each(|(dy, row)| {
        let sy0 = ((dy as f32 * scale_y).floor() as usize).min(sh - 1);
        let sy1 = (((dy + 1) as f32 * scale_y).ceil() as usize).clamp(sy0 + 1, sh);
        for (dx, dst) in row.iter_mut().enumerate() {
            let sx0 = ((dx as f32 * scale_x).floor() as usize).min(sw - 1);
            let sx1 = (((dx + 1) as f32 * scale_x).ceil() as usize).clamp(sx0 + 1, sw);
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for y in sy0..sy1 {
                let row_off = y * sw;
                for x in sx0..sx1 {
                    sum += src[row_off + x] as f64;
                    count += 1;
                }
            }
            *dst = (sum / count.max(1) as f64) as f32;
        }
    });
    out
}

/// O(N) separable box filter using `f64` prefix/sliding accumulators for zero drift.
fn box_filter_f32(src: &[f32], width: u32, height: u32, radius: usize) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return src.to_vec();
    }

    // Horizontal pass via per-row prefix sums in f64.
    let mut horiz = vec![0.0f32; w * h];
    horiz.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        let src_row = &src[(y * w)..((y + 1) * w)];
        let mut prefix = Vec::with_capacity(w + 1);
        prefix.push(0.0f64);
        let mut acc = 0.0f64;
        for &v in src_row {
            acc += v as f64;
            prefix.push(acc);
        }
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            *dst = ((prefix[hi + 1] - prefix[lo]) / (hi - lo + 1) as f64) as f32;
        }
    });

    // Vertical pass tiled across 64-column strips for cache locality + parallelism.
    const TILE_W: usize = 64;
    let mut out = vec![0.0f32; w * h];
    let num_tiles = w.div_ceil(TILE_W);
    let tile_results: Vec<(usize, usize, Vec<f32>)> = (0..num_tiles)
        .into_par_iter()
        .map(|tile_idx| {
            let x0 = tile_idx * TILE_W;
            let tw = (w - x0).min(TILE_W);
            let mut tile_buf = vec![0.0f32; h * tw];
            let mut col_sum = [0.0f64; TILE_W];

            let init_hi = radius.min(h - 1);
            for y in 0..=init_hi {
                let row = &horiz[(y * w + x0)..(y * w + x0 + tw)];
                for dx in 0..tw {
                    col_sum[dx] += row[dx] as f64;
                }
            }

            for y in 0..h {
                let lo = y.saturating_sub(radius);
                let hi = (y + radius).min(h - 1);
                let inv_cnt = 1.0 / (hi - lo + 1) as f64;
                let dst = &mut tile_buf[(y * tw)..((y + 1) * tw)];
                for dx in 0..tw {
                    dst[dx] = (col_sum[dx] * inv_cnt) as f32;
                }

                let add_y = y + radius + 1;
                if add_y < h {
                    let add_row = &horiz[(add_y * w + x0)..(add_y * w + x0 + tw)];
                    for dx in 0..tw {
                        col_sum[dx] += add_row[dx] as f64;
                    }
                }
                if y >= radius {
                    let sub_row = &horiz[((y - radius) * w + x0)..((y - radius) * w + x0 + tw)];
                    for dx in 0..tw {
                        col_sum[dx] -= sub_row[dx] as f64;
                    }
                }
            }
            (x0, tw, tile_buf)
        })
        .collect();

    for (x0, tw, tile_buf) in tile_results {
        for y in 0..h {
            out[(y * w + x0)..(y * w + x0 + tw)].copy_from_slice(&tile_buf[(y * tw)..((y + 1) * tw)]);
        }
    }

    out
}

/// Separable 1D min or max filter used for small-radius clamping envelopes (`radius <= 3`).
fn separable_extrema_filter(src: &[f32], width: u32, height: u32, radius: usize, is_max: bool) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[(y * w)..((y + 1) * w)];
        let dst = &mut horiz[(y * w)..((y + 1) * w)];
        for (x, out_val) in dst.iter_mut().enumerate() {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            let mut best = row[lo];
            for &v in &row[(lo + 1)..=hi] {
                best = if is_max { best.max(v) } else { best.min(v) };
            }
            *out_val = best;
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(h - 1);
        for x in 0..w {
            let mut best = horiz[lo * w + x];
            for yy in (lo + 1)..=hi {
                let v = horiz[yy * w + x];
                best = if is_max { best.max(v) } else { best.min(v) };
            }
            out[y * w + x] = best;
        }
    }
    out
}
