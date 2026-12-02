//! Scene-referred linear RGB image buffer and color-space conversions.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Linear RGB gamut for scene-referred buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ColorSpace {
    /// Linear sRGB / Rec. 709 primaries.
    #[default]
    LinearSrgb,
    /// Linear Display P3 primaries (Apple wide color).
    LinearDisplayP3,
}

/// Scene-referred linear floating-point RGB image.
///
/// Pixel values are linear light (`0.0` = black, `1.0` = diffuse paper white).
/// Values above `1.0` preserve HDR specular highlights (crucial for realistic optical bokeh).
#[derive(Debug, Clone)]
pub struct LinearRgbImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 3]>,
    pub color_space: ColorSpace,
}

impl LinearRgbImage {
    /// Creates a black image of the given dimensions.
    pub fn zeros(width: u32, height: u32, color_space: ColorSpace) -> Self {
        Self { width, height, pixels: vec![[0.0; 3]; (width as usize) * (height as usize)], color_space }
    }

    /// Creates an image from an existing pixel buffer.
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<[f32; 3]>, color_space: ColorSpace) -> Self {
        assert_eq!(pixels.len(), (width as usize) * (height as usize));
        Self { width, height, pixels, color_space }
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> [f32; 3] {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)]
    }

    #[inline]
    pub fn get_mut(&mut self, x: u32, y: u32) -> &mut [f32; 3] {
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        &mut self.pixels[idx]
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, rgb: [f32; 3]) {
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        self.pixels[idx] = rgb;
    }

    /// Bilinear sample at normalized coordinates `u, v in [0, 1]`.
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 3] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 3];
        }
        let fx = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.get(x0, y0);
        let c10 = self.get(x1, y0);
        let c01 = self.get(x0, y1);
        let c11 = self.get(x1, y1);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }

    /// Resizes using bilinear interpolation (fast, suitable for previews and ML inputs).
    pub fn resize_bilinear(&self, new_width: u32, new_height: u32) -> Self {
        if new_width == self.width && new_height == self.height {
            return self.clone();
        }
        let mut out = Vec::with_capacity((new_width as usize) * (new_height as usize));
        for y in 0..new_height {
            let v = (y as f32 + 0.5) / new_height as f32;
            for x in 0..new_width {
                let u = (x as f32 + 0.5) / new_width as f32;
                out.push(self.sample_bilinear(u, v));
            }
        }
        Self::from_pixels(new_width, new_height, out, self.color_space)
    }

    /// Resizes using a fast `rayon`-parallel separable Lanczos2 filter scaled to the downsampling
    /// footprint, preserving crisp detail without aliasing when downscaling high-resolution photos.
    pub fn resize_downscale_lanczos(&self, new_width: u32, new_height: u32) -> Self {
        if new_width == 0 || new_height == 0 || self.width == 0 || self.height == 0 {
            return Self::zeros(new_width, new_height, self.color_space);
        }
        if new_width == self.width && new_height == self.height {
            return self.clone();
        }

        let src_w = self.width as usize;
        let src_h = self.height as usize;
        let dst_w = new_width as usize;
        let dst_h = new_height as usize;

        // Pass 1: Horizontal separable Lanczos2 (`src_w x src_h` -> `dst_w x src_h`).
        let horiz_buf: Vec<[f32; 3]>;
        let horiz: &[[f32; 3]] = if dst_w == src_w {
            &self.pixels
        } else {
            let (spans_x, weights_x) = build_lanczos2_taps(src_w, dst_w);
            let mut tmp = vec![[0.0_f32; 3]; dst_w * src_h];
            tmp.par_chunks_exact_mut(dst_w).enumerate().for_each(|(y, out_row)| {
                let src_row = &self.pixels[(y * src_w)..((y + 1) * src_w)];
                for (dx, out_px) in out_row.iter_mut().enumerate() {
                    let span = spans_x[dx];
                    let w_slice = &weights_x[span.weight_offset..(span.weight_offset + span.len)];
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    for (k, &w) in w_slice.iter().enumerate() {
                        let p = src_row[span.start + k];
                        r += p[0] * w;
                        g += p[1] * w;
                        b += p[2] * w;
                    }
                    *out_px = [r.max(0.0), g.max(0.0), b.max(0.0)];
                }
            });
            horiz_buf = tmp;
            &horiz_buf
        };

        // Pass 2: Vertical separable Lanczos2 (`dst_w x src_h` -> `dst_w x dst_h`).
        let out_pixels: Vec<[f32; 3]> = if dst_h == src_h {
            horiz.to_vec()
        } else {
            let (spans_y, weights_y) = build_lanczos2_taps(src_h, dst_h);
            let mut out = vec![[0.0_f32; 3]; dst_w * dst_h];
            out.par_chunks_exact_mut(dst_w).enumerate().for_each(|(dy, out_row)| {
                let span = spans_y[dy];
                let w_slice = &weights_y[span.weight_offset..(span.weight_offset + span.len)];
                for (k, &w) in w_slice.iter().enumerate() {
                    let src_row = &horiz[((span.start + k) * dst_w)..((span.start + k + 1) * dst_w)];
                    for (dst_px, src_px) in out_row.iter_mut().zip(src_row.iter()) {
                        dst_px[0] += src_px[0] * w;
                        dst_px[1] += src_px[1] * w;
                        dst_px[2] += src_px[2] * w;
                    }
                }
                for dst_px in out_row.iter_mut() {
                    dst_px[0] = dst_px[0].max(0.0);
                    dst_px[1] = dst_px[1].max(0.0);
                    dst_px[2] = dst_px[2].max(0.0);
                }
            });
            out
        };

        Self::from_pixels(new_width, new_height, out_pixels, self.color_space)
    }

    /// Fits within `max_dim` on the longest edge while preserving aspect ratio.
    pub fn resize_fit(&self, max_dim: u32) -> Self {
        let longest = self.width.max(self.height);
        if longest <= max_dim || longest == 0 {
            return self.clone();
        }
        let scale = max_dim as f32 / longest as f32;
        let nw = ((self.width as f32 * scale).round() as u32).max(1);
        let nh = ((self.height as f32 * scale).round() as u32).max(1);
        self.resize_downscale_lanczos(nw, nh)
    }

    /// Rotates 90 degrees clockwise.
    pub fn rotate_90_cw(&self) -> Self {
        let mut out = Self::zeros(self.height, self.width, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(self.height - 1 - y, x, self.get(x, y));
            }
        }
        out
    }

    /// Rotates 90 degrees counter-clockwise.
    pub fn rotate_90_ccw(&self) -> Self {
        let mut out = Self::zeros(self.height, self.width, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(y, self.width - 1 - x, self.get(x, y));
            }
        }
        out
    }

    /// Rotates 180 degrees.
    pub fn rotate_180(&self) -> Self {
        let mut out = Self::zeros(self.width, self.height, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(self.width - 1 - x, self.height - 1 - y, self.get(x, y));
            }
        }
        out
    }

    /// Flips horizontally.
    pub fn flip_horizontal(&self) -> Self {
        let mut out = Self::zeros(self.width, self.height, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(self.width - 1 - x, y, self.get(x, y));
            }
        }
        out
    }

    /// Flips vertically.
    pub fn flip_vertical(&self) -> Self {
        let mut out = Self::zeros(self.width, self.height, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(x, self.height - 1 - y, self.get(x, y));
            }
        }
        out
    }

    /// Transposes across the main diagonal (top-left to bottom-right).
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.height, self.width, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(y, x, self.get(x, y));
            }
        }
        out
    }

    /// Transposes across the anti-diagonal (top-right to bottom-left).
    pub fn transverse(&self) -> Self {
        let mut out = Self::zeros(self.height, self.width, self.color_space);
        for y in 0..self.height {
            for x in 0..self.width {
                out.set(self.height - 1 - y, self.width - 1 - x, self.get(x, y));
            }
        }
        out
    }

    /// Converts pixels in-place to the requested linear working color space.
    pub fn convert_color_space_in_place(&mut self, target: ColorSpace) {
        if self.color_space == target {
            return;
        }
        match (self.color_space, target) {
            (ColorSpace::LinearSrgb, ColorSpace::LinearDisplayP3) => {
                self.pixels.par_iter_mut().for_each(|p| *p = linear_srgb_to_linear_p3(*p));
            }
            (ColorSpace::LinearDisplayP3, ColorSpace::LinearSrgb) => {
                self.pixels.par_iter_mut().for_each(|p| *p = linear_p3_to_linear_srgb(*p));
            }
            _ => {}
        }
        self.color_space = target;
    }

    /// Returns a copy converted to the requested linear working color space.
    pub fn to_color_space(&self, target: ColorSpace) -> Self {
        if self.color_space == target {
            return self.clone();
        }
        let mut copy = self.clone();
        copy.convert_color_space_in_place(target);
        copy
    }

    /// Scales linear radiance in-place by `2^ev`.
    pub fn scale_exposure(&mut self, ev: f32) {
        if !ev.is_finite() || ev.abs() <= 1e-6 {
            return;
        }
        let gain = 2.0_f32.powf(ev);
        self.pixels.par_iter_mut().for_each(|p| {
            p[0] *= gain;
            p[1] *= gain;
            p[2] *= gain;
        });
    }

    /// Returns the maximum finite RGB channel value in the image (0.0 for empty images).
    pub fn max_channel_value(&self) -> f32 {
        self.pixels.par_iter().map(|p| p[0].max(p[1]).max(p[2])).filter(|v| v.is_finite()).reduce(|| 0.0_f32, f32::max)
    }

    /// Computes relative luminance (Rec. 709 / sRGB weights) for every pixel.
    pub fn luminance_plane(&self) -> Vec<f32> {
        self.pixels.iter().map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect()
    }

    /// Converts to sRGB-encoded `[0, 1]` f32 channels (suitable for neural networks expecting sRGB `[0, 1]`).
    pub fn to_srgb_f32(&self) -> Vec<[f32; 3]> {
        self.pixels
            .iter()
            .map(|&p| {
                let srgb = match self.color_space {
                    ColorSpace::LinearSrgb => p,
                    ColorSpace::LinearDisplayP3 => linear_p3_to_linear_srgb(p),
                };
                [
                    linear_to_srgb_channel(srgb[0].clamp(0.0, 1.0)),
                    linear_to_srgb_channel(srgb[1].clamp(0.0, 1.0)),
                    linear_to_srgb_channel(srgb[2].clamp(0.0, 1.0)),
                ]
            })
            .collect()
    }
}

/// Standard sRGB EOTF: sRGB `[0, 1]` -> linear light `[0, 1]`.
#[inline]
pub fn srgb_to_linear_channel(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Standard sRGB OETF: linear light `[0, 1]` -> sRGB `[0, 1]`.
#[inline]
pub fn linear_to_srgb_channel(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// Converts linear sRGB to linear Display P3 (D65).
#[inline]
#[allow(clippy::excessive_precision)]
pub fn linear_srgb_to_linear_p3(rgb: [f32; 3]) -> [f32; 3] {
    [
        0.8224621 * rgb[0] + 0.1775380 * rgb[1] + 0.0000000 * rgb[2],
        0.0331942 * rgb[0] + 0.9668058 * rgb[1] + 0.0000000 * rgb[2],
        0.0170826 * rgb[0] + 0.0723974 * rgb[1] + 0.9105200 * rgb[2],
    ]
}

/// Converts linear Display P3 to linear sRGB (D65).
#[inline]
pub fn linear_p3_to_linear_srgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        1.2249401 * rgb[0] - 0.2249402 * rgb[1] + 0.0000000 * rgb[2],
        -0.0420569 * rgb[0] + 1.0420571 * rgb[1] + 0.0000000 * rgb[2],
        -0.0196376 * rgb[0] - 0.0786361 * rgb[1] + 1.0982735 * rgb[2],
    ]
}

#[derive(Clone, Copy)]
struct FilterTapSpan {
    start: usize,
    len: usize,
    weight_offset: usize,
}

#[inline]
fn lanczos2(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else if ax < 2.0 {
        let px = std::f64::consts::PI * ax;
        let px2 = px * 0.5;
        (px.sin() / px) * (px2.sin() / px2)
    } else {
        0.0
    }
}

fn build_lanczos2_taps(src_len: usize, dst_len: usize) -> (Vec<FilterTapSpan>, Vec<f32>) {
    let ratio = src_len as f64 / dst_len as f64;
    let support_scale = ratio.max(1.0);
    let radius = 2.0 * support_scale;
    let max_src = src_len.saturating_sub(1);

    let est_taps = ((radius * 2.0).ceil() as usize + 2) * dst_len;
    let mut spans = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(est_taps);
    let mut raw_w = Vec::new();

    for i in 0..dst_len {
        let center = (i as f64 + 0.5) * ratio - 0.5;
        let start = (center - radius).floor().max(0.0) as usize;
        let end = (center + radius).ceil().clamp(0.0, max_src as f64) as usize;

        raw_w.clear();
        let mut sum = 0.0_f64;
        for j in start..=end {
            let x = (j as f64 - center) / support_scale;
            let w = lanczos2(x);
            raw_w.push(w);
            sum += w;
        }

        let weight_offset = weights.len();
        if sum.abs() > 1e-12 {
            let inv_sum = 1.0 / sum;
            for &w in &raw_w {
                weights.push((w * inv_sum) as f32);
            }
            spans.push(FilterTapSpan { start, len: raw_w.len(), weight_offset });
        } else {
            let nearest = center.round().clamp(0.0, max_src as f64) as usize;
            weights.push(1.0);
            spans.push(FilterTapSpan { start: nearest, len: 1, weight_offset });
        }
    }

    (spans, weights)
}
