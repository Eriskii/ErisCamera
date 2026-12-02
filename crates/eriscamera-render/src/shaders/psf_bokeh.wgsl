// Pass 2: Spatially-varying, azimuth-rotated, polychromatic ray-traced PSF bokeh gather.
//
// Implements a physically-based two-layer (foreground + background) occlusion-aware
// scatter-equivalent gather over adaptive hexagonal concentric disk rings in linear HDR light.
//
// PSF Atlas Orientation (verified against `eriscamera-optics/src/psf.rs`):
// - Texture U (`local_x`): sagittal / tangential axis perpendicular to the radial direction.
// - Texture V (`local_y`): radial axis (`v = 0` radially inward, `v = 1` radially outward).
// - Mechanical barrel clipping pinches off-axis bokeh along V (radially) so the long axis
//   aligns along U (tangential to circles centered on the optical axis), producing authentic
//   circular Helios Biotar / Zeiss Planar swirl.
// - Because gather visits neighbor `q = p + offset`, light from point source `q` scatters to
//   `p` along `d_scatter = p - q = -offset`. Evaluating `(field_h, r_hat, t_hat, defocus)` at `q`
//   makes the impulse response of any point light an exact azimuth-rotated copy of the ray-traced PSF.

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

struct BokehUniforms {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    max_radius_px: f32,
    target_ring_step_px: f32,
    max_rings: u32,
    bypass_lens: u32,
};

struct PsfAtlasHeader {
    num_fields: u32,
    num_defocus: u32,
    kernel_size: u32,
    spectral_target: u32,
    efl_mm: f32,
    sensor_half_diag_mm: f32,
    max_defocus_diopters: f32,
    f_stop: f32,
    focus_distance_m: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: BokehUniforms;
@group(0) @binding(1) var<uniform> atlas: PsfAtlasHeader;
@group(0) @binding(2) var src_hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var coc_tex: texture_2d<f32>;
@group(0) @binding(4) var fg_tile_tex: texture_2d<f32>;
@group(0) @binding(5) var psf_atlas_tex: texture_2d_array<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var bokeh_out_tex: texture_storage_2d<rgba16float, write>;

// Evaluates the polychromatic area-normalized PSF density at `(field_h, defocus_d, psf_uv)`
// with bilinear interpolation across both radial field height and signed optical defocus.
// `is_front` selects the front-defocus (`< 0`) vs back-defocus (`> 0`) branch so defocused bokeh
// discs never mix in the sharp central in-focus impulse slice.
fn sample_psf_atlas(field_h: f32, defocus_d: f32, psf_uv: vec2<f32>, is_front: bool) -> vec4<f32> {
    if (psf_uv.x <= 0.0 || psf_uv.x >= 1.0 || psf_uv.y <= 0.0 || psf_uv.y >= 1.0) {
        return vec4<f32>(0.0);
    }

    let nf = max(atlas.num_fields, 2u);
    let nd = max(atlas.num_defocus, 3u);
    let mid = nd / 2u;
    let max_d = max(atlas.max_defocus_diopters, 1e-4);

    let f_pos = clamp(field_h, 0.0, 1.0) * f32(nf - 1u);
    let f0 = u32(floor(f_pos));
    let f1 = min(f0 + 1u, nf - 1u);
    let ft = f_pos - f32(f0);

    let d_norm = clamp(defocus_d / max_d, -1.0, 1.0);
    var d_pos = (d_norm * 0.5 + 0.5) * f32(nd - 1u);
    if (is_front) {
        d_pos = clamp(d_pos, 0.0, f32(mid - 1u));
    } else {
        d_pos = clamp(d_pos, f32(mid + 1u), f32(nd - 1u));
    }

    let d0 = u32(floor(d_pos));
    let d1 = min(d0 + 1u, nd - 1u);
    let dt = d_pos - f32(d0);

    let l00 = i32(f0 * nd + d0);
    let l01 = i32(f0 * nd + d1);
    let l10 = i32(f1 * nd + d0);
    let l11 = i32(f1 * nd + d1);

    let s00 = textureSampleLevel(psf_atlas_tex, linear_sampler, psf_uv, l00, 0.0);
    let s01 = textureSampleLevel(psf_atlas_tex, linear_sampler, psf_uv, l01, 0.0);
    let s10 = textureSampleLevel(psf_atlas_tex, linear_sampler, psf_uv, l10, 0.0);
    let s11 = textureSampleLevel(psf_atlas_tex, linear_sampler, psf_uv, l11, 0.0);

    let psf = mix(mix(s00, s01, dt), mix(s10, s11, dt), ft);

    // Smoothly taper outermost half-texel border to eliminate any square box clipping edge.
    let edge_dist = min(min(psf_uv.x, 1.0 - psf_uv.x), min(psf_uv.y, 1.0 - psf_uv.y));
    let border_fade = smoothstep(0.0, 0.03, edge_dist);
    return max(psf, vec4<f32>(0.0)) * border_fade;
}

// Projects scatter displacement `d_scatter = p - q` into sample `q`'s local `(tangent, radial)`
// PSF box UV coordinates `[0, 1]^2`.
fn compute_psf_uv(q_pos: vec2<f32>, img_center: vec2<f32>, d_scatter: vec2<f32>, sample_radius_px: f32) -> vec2<f32> {
    let v_rad = q_pos - img_center;
    let rad_len = length(v_rad);
    var r_hat = vec2<f32>(0.0, 1.0);
    var t_hat = vec2<f32>(1.0, 0.0);
    if (rad_len > 1e-3) {
        r_hat = v_rad / rad_len;
        t_hat = vec2<f32>(-r_hat.y, r_hat.x);
    }

    let local_x = dot(d_scatter, t_hat);
    let local_y = dot(d_scatter, r_hat);
    let inv_two_r = 0.5 / max(sample_radius_px, 0.5);
    return vec2<f32>(0.5 + local_x * inv_two_r, 0.5 + local_y * inv_two_r);
}

// Jimenez Interleaved Gradient Noise (pure blue-noise spatial phase distribution) to eliminate
// concentric ring echoes on thin bright highlights without introducing visible low-frequency grain.
fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Attenuates sub-Nyquist PSF chromatic separation when `sample_r < 2 * dr` so sloping depth
// ramps crossing the focus plane never alias the green core vs magenta rim of a tiny CoC.
fn nyquist_psf_rgb(psf: vec4<f32>, sample_r: f32, dr: f32) -> vec3<f32> {
    let chroma_t = smoothstep(0.75 * dr, 2.2 * dr, sample_r);
    return mix(vec3<f32>(psf.a), psf.rgb, chroma_t);
}

@compute @workgroup_size(8, 8, 1)
fn psf_bokeh_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let center_rgb = textureLoad(src_hdr_tex, coord, 0).rgb;

    if (u.bypass_lens != 0u) {
        textureStore(bokeh_out_tex, coord, vec4<f32>(center_rgb, 1.0));
        return;
    }

    let center_coc_info = textureLoad(coc_tex, coord, 0);
    let center_coc = center_coc_info.x;
    let center_abs_coc = abs(center_coc);

    let tile_coord = vec2<i32>(
        min(i32(gid.x / 8u), i32(u.tile_w) - 1),
        min(i32(gid.y / 8u), i32(u.tile_h) - 1),
    );
    let fg_tile = textureLoad(fg_tile_tex, tile_coord, 0);
    let tile_fg_r = fg_tile.x;

    let search_r = min(max(center_abs_coc, tile_fg_r), u.max_radius_px);

    // Fast path for sharp in-focus pixels with no nearby foreground blur bleed.
    if (search_r < 0.75) {
        textureStore(bokeh_out_tex, coord, vec4<f32>(center_rgb, 1.0));
        return;
    }

    let dims_f = vec2<f32>(f32(u.width), f32(u.height));
    let inv_dims = vec2<f32>(1.0 / dims_f.x, 1.0 / dims_f.y);
    let img_center = dims_f * 0.5;
    let p_pos = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let max_coord = vec2<i32>(i32(u.width) - 1, i32(u.height) - 1);

    let rings = clamp(u32(ceil(search_r / max(u.target_ring_step_px, 0.5))), 2u, max(u.max_rings, 2u));
    let dr_uniform = search_r / (f32(rings) + 0.5);

    // Exact area-conserving two-zone concentric ring quadrature:
    // When a nearby foreground object dilates `tile_fg_r` far beyond `center_abs_coc`, uniform
    // ring spacing `dr_uniform` can exceed `center_abs_coc`, leaving pixel `p`'s own CoC disk
    // completely unsampled (a blind hole inside ring 1). Reserve dense inner rings spanning
    // `[0, r_core]` and outer rings spanning `[r_core, search_r]` with exact telescoping annular
    // areas summing to `PI * search_r^2`. Note that as `r_core -> (rings_in + 0.5) * dr_uniform`,
    // both `dr_in` and `dr_out` converge continuously to `dr_uniform`.
    let rings_in_cand = select(2u, 3u, rings >= 7u);
    let r_core_hi = max(search_r * 0.45, 1.5);
    let r_core = clamp(center_abs_coc * 1.15, 1.5, r_core_hi);
    let dr_in_cand = r_core / (f32(rings_in_cand) + 0.5);
    let use_split = center_abs_coc > 0.55
        && dr_uniform > 1.6
        && dr_in_cand < dr_uniform
        && search_r > center_abs_coc * 1.45
        && rings >= 5u;

    let rings_in = select(0u, rings_in_cand, use_split);
    let rings_out = rings - rings_in;
    let dr_in = select(dr_uniform, dr_in_cand, use_split);
    let dr_out = select(dr_uniform, (search_r - r_core) / f32(max(rings_out, 1u)), use_split);
    let r0_hi = 0.5 * dr_in;
    let da_center = PI * r0_hi * r0_hi;
    let ign_r = interleaved_gradient_noise(p_pos) - 0.5;
    let ign_a = interleaved_gradient_noise(p_pos + vec2<f32>(17.0, 31.0));

    let center_is_fg = center_coc < -0.5;
    let center_fg_gate = smoothstep(0.5, 1.5, center_abs_coc);
    let bg_occlusion_ramp = smoothstep(0.5, 2.5, center_coc);
    let fg_bg_sigma_inv2 = 1.0 / max(2.0 * (0.38 * search_r) * (0.38 * search_r), 1.0);

    var bg_rgb = vec3<f32>(0.0);
    var bg_w_rgb = vec3<f32>(0.0);
    var bg_psf_cov_rgb = vec3<f32>(0.0);

    var fg_rgb_premul = vec3<f32>(0.0);
    var fg_w_rgb = vec3<f32>(0.0);

    // 1. Center tap (ring 0, offset = 0, disk [0, r0_hi]).
    {
        if (center_is_fg) {
            let r_q = -center_coc;
            let r_eff = max(r_q, 0.85 * dr_in);
            let psf = sample_psf_atlas(center_coc_info.w, center_coc_info.y, vec2<f32>(0.5, 0.5), true);
            let psf_rgb = nyquist_psf_rgb(psf, r_q, dr_in);
            let area_norm = da_center / (4.0 * r_eff * r_eff);
            let w_rgb = psf_rgb * area_norm * center_fg_gate;
            fg_rgb_premul += center_rgb * w_rgb;
            fg_w_rgb += w_rgb;
        } else {
            let r_q = max(center_coc, 1.5);
            let r_eff = max(r_q, 0.85 * dr_in);
            let psf = select(
                vec4<f32>(1.0),
                sample_psf_atlas(center_coc_info.w, center_coc_info.y, vec2<f32>(0.5, 0.5), false),
                center_coc > 0.75,
            );
            let psf_rgb = select(vec3<f32>(1.0), nyquist_psf_rgb(psf, center_coc, dr_in), center_coc > 0.75);
            let area_norm = da_center / (4.0 * r_eff * r_eff);
            let w_rgb = psf_rgb * area_norm;
            bg_rgb += center_rgb * w_rgb;
            bg_w_rgb += w_rgb;
        }
    }

    // 2. Concentric hexagonal disk rings (rings 1..=rings, 6*k taps per ring).
    for (var ring = 1u; ring <= rings; ring = ring + 1u) {
        var r_lo: f32;
        var r_hi: f32;
        if (!use_split) {
            r_lo = (f32(ring) - 0.5) * dr_uniform;
            r_hi = (f32(ring) + 0.5) * dr_uniform;
        } else if (ring <= rings_in) {
            r_lo = (f32(ring) - 0.5) * dr_in;
            r_hi = (f32(ring) + 0.5) * dr_in;
        } else {
            let j = ring - rings_in;
            r_lo = r_core + f32(j - 1u) * dr_out;
            r_hi = r_core + f32(j) * dr_out;
        }
        let ring_dr = max(r_hi - r_lo, 1e-4);
        let r_k_lo = max(r_lo, 0.35 * dr_in);
        let r_k_hi = max(min(r_hi, search_r), r_k_lo);
        let r_k = clamp(0.5 * (r_lo + r_hi) + ign_r * 0.72 * ring_dr, r_k_lo, r_k_hi);
        let taps_in_ring = 6u * ring;
        let da_ring = PI * max(r_hi * r_hi - r_lo * r_lo, 0.0) / f32(taps_in_ring);
        let angle_step = TWO_PI / f32(taps_in_ring);
        let angle_base = (fract(f32(ring) * 0.61803398875 + ign_a)) * angle_step;

        for (var t = 0u; t < taps_in_ring; t = t + 1u) {
            let theta = angle_base + f32(t) * angle_step;
            let offset = vec2<f32>(cos(theta), sin(theta)) * r_k;
            let q_pos = clamp(p_pos + offset, vec2<f32>(0.5), dims_f - vec2<f32>(0.5));
            let q_coord = clamp(vec2<i32>(floor(q_pos)), vec2<i32>(0), max_coord);

            // Nearest-pixel CoC lookup avoids smearing depth discontinuities across edges.
            let q_coc_info = textureLoad(coc_tex, q_coord, 0);
            let q_coc = q_coc_info.x;
            let q_defocus = q_coc_info.y;
            let q_field_h = q_coc_info.w;

            // Scatter vector from source point `q` to destination pixel `p`.
            let d_scatter = p_pos - q_pos;

            if (q_coc < -0.5) {
                // --- Foreground defocus layer ---
                let r_q = -q_coc;
                if (r_k <= r_q * 1.02) {
                    let psf_uv = compute_psf_uv(q_pos, img_center, d_scatter, r_q);
                    let psf = sample_psf_atlas(q_field_h, q_defocus, psf_uv, true);
                    if (psf.a > 1e-6) {
                        let q_rgb = textureSampleLevel(src_hdr_tex, linear_sampler, q_pos * inv_dims, 0.0).rgb;
                        let r_eff = max(r_q, 0.85 * ring_dr);
                        let area_norm = da_ring / (4.0 * r_eff * r_eff);
                        let fg_gate = smoothstep(0.5, 1.5, r_q);
                        let psf_rgb = nyquist_psf_rgb(psf, r_q, ring_dr);
                        let w_rgb = psf_rgb * area_norm * fg_gate;
                        fg_rgb_premul += q_rgb * w_rgb;
                        fg_w_rgb += w_rgb;
                    }
                }
            } else {
                // --- Background / in-focus layer ---
                if (center_is_fg) {
                    // Track complementary foreground-PSF coverage over non-foreground taps within
                    // pixel `p`'s own foreground CoC radius so interior opacity transitions C^1
                    // smoothly from 1.0 deep inside the object to 0.5 at its silhouette edge.
                    if (r_k <= center_abs_coc * 1.02) {
                        let c_uv = compute_psf_uv(p_pos, img_center, d_scatter, center_abs_coc);
                        let c_psf = sample_psf_atlas(center_coc_info.w, center_coc_info.y, c_uv, true);
                        if (c_psf.a > 1e-6) {
                            let r_eff_c = max(center_abs_coc, 0.85 * ring_dr);
                            let area_norm_c = (da_ring / (4.0 * r_eff_c * r_eff_c)) * center_fg_gate;
                            bg_psf_cov_rgb += nyquist_psf_rgb(c_psf, center_abs_coc, ring_dr) * area_norm_c;
                        }
                    }

                    // Pixel `p` sits inside a blurry foreground object: background pixels seen
                    // around the foreground silhouette provide clean background color behind the
                    // translucent foreground bokeh edge.
                    let q_rgb = textureSampleLevel(src_hdr_tex, linear_sampler, q_pos * inv_dims, 0.0).rgb;
                    var used_bg_psf = false;
                    if (q_coc > 1.0 && r_k <= q_coc * 1.02) {
                        let psf_uv = compute_psf_uv(q_pos, img_center, d_scatter, q_coc);
                        let psf = sample_psf_atlas(q_field_h, q_defocus, psf_uv, false);
                        if (psf.a > 1e-6) {
                            let r_eff = max(q_coc, 0.85 * ring_dr);
                            let area_norm = da_ring / (4.0 * r_eff * r_eff);
                            let w_rgb = nyquist_psf_rgb(psf, q_coc, ring_dr) * area_norm;
                            bg_rgb += q_rgb * w_rgb;
                            bg_w_rgb += w_rgb;
                            used_bg_psf = true;
                        }
                    }
                    if (!used_bg_psf) {
                        let falloff = exp(-r_k * r_k * fg_bg_sigma_inv2) * 0.05;
                        let w = vec3<f32>(falloff);
                        bg_rgb += q_rgb * w;
                        bg_w_rgb += w;
                    }
                } else if (q_coc > 0.5 && r_k <= q_coc * 1.02) {
                    // Occlusion gating:
                    // - Samples nearer than or at `center_coc` are unoccluded (`occl = 1.0`) and
                    //   naturally gated by their own PSF support `r_k <= q_coc`.
                    // - Samples farther behind `center` cannot bleed over sharp foreground/in-focus
                    //   edges (`bg_occlusion_ramp == 0` when `center_coc <= 0.5`), while smoothly
                    //   blending across continuous background depth ramps.
                    var occl: f32 = 1.0;
                    if (q_coc > center_coc + 0.5) {
                        occl = bg_occlusion_ramp * clamp(center_coc / max(q_coc, 1e-4), 0.0, 1.0);
                    }
                    if (occl > 1e-4) {
                        let psf_uv = compute_psf_uv(q_pos, img_center, d_scatter, q_coc);
                        let psf = sample_psf_atlas(q_field_h, q_defocus, psf_uv, false);
                        if (psf.a > 1e-6) {
                            let q_rgb = textureSampleLevel(src_hdr_tex, linear_sampler, q_pos * inv_dims, 0.0).rgb;
                            let r_eff = max(max(q_coc, 1.5), 0.85 * ring_dr);
                            let blur_gate = smoothstep(0.5, 1.5, q_coc);
                            let area_norm = (da_ring / (4.0 * r_eff * r_eff)) * occl * blur_gate;
                            let w_rgb = nyquist_psf_rgb(psf, q_coc, ring_dr) * area_norm;
                            bg_rgb += q_rgb * w_rgb;
                            bg_w_rgb += w_rgb;
                        }
                    }
                }
            }
        }
    }

    // Resolve background color (per-channel weight normalization preserves exact white balance on
    // uniform surfaces while faithfully rendering polychromatic LoCA rims on specular bokeh discs).
    let bg_has_weight = (bg_w_rgb.r + bg_w_rgb.g + bg_w_rgb.b) > 1e-5;
    var bg_resolved = center_rgb;
    if (bg_has_weight) {
        bg_resolved = bg_rgb / max(bg_w_rgb, vec3<f32>(1e-5));
    }

    // Smoothly transition sharp in-focus center pixels into background bokeh over 0.5..1.5 px.
    if (!center_is_fg) {
        let bg_blur_blend = smoothstep(0.5, 1.5, center_coc);
        bg_resolved = mix(center_rgb, bg_resolved, bg_blur_blend);
    }

    // Per-channel spectral foreground compositing:
    // Each RGB wavelength band occludes independently (`fg_alpha_c = min(fg_w_rgb[c], 1.0)`),
    // which guarantees exact color neutrality on continuous uniform depth ramps (zero false green
    // or magenta bands on sloping surfaces) while preserving authentic polychromatic front-defocus
    // LoCA fringes on bright foreground rims and high-contrast backlit silhouettes.
    let fg_alpha_rgb = clamp(fg_w_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let fg_contrib = vec3<f32>(
        select(fg_rgb_premul.r, fg_rgb_premul.r / max(fg_w_rgb.r, 1e-5), fg_w_rgb.r > 1.0),
        select(fg_rgb_premul.g, fg_rgb_premul.g / max(fg_w_rgb.g, 1e-5), fg_w_rgb.g > 1.0),
        select(fg_rgb_premul.b, fg_rgb_premul.b / max(fg_w_rgb.b, 1e-5), fg_w_rgb.b > 1.0),
    );
    let fg_has_weight = (fg_w_rgb.r + fg_w_rgb.g + fg_w_rgb.b) > 1e-5;

    var out_rgb: vec3<f32>;
    if (center_is_fg && fg_has_weight) {
        // Premultiplied foreground-over-center fallback (exact as `center_coc -> -0.5` where
        // `center_fg_gate -> 0.0`, preserving crispness of barely-front-of-focus pixels even
        // underneath a larger closer foreground bokeh halo).
        let premul_out = fg_contrib + (vec3<f32>(1.0) - fg_alpha_rgb) * center_rgb;

        // Smooth C^1 interior foreground coverage:
        // Deep inside a solid foreground object (`bg_psf_cov_rgb == 0`), `norm_fg_alpha == 1.0`
        // regardless of whether distant outer rings touch background pixels (`bg_has_weight`),
        // eliminating hard step seams across large foreground blurs while preserving exact 50%
        // translucency right at foreground silhouettes (`fg_w_rgb == bg_psf_cov_rgb`).
        let fg_resolved = fg_rgb_premul / max(fg_w_rgb, vec3<f32>(1e-6));
        let bg_for_fg = select(fg_resolved, bg_resolved, bg_has_weight);
        let total_cov = max(fg_w_rgb + bg_psf_cov_rgb, vec3<f32>(1e-6));
        let norm_fg_alpha = clamp(fg_w_rgb / total_cov, vec3<f32>(0.0), vec3<f32>(1.0));
        let fg_interior_out = mix(bg_for_fg, fg_resolved, norm_fg_alpha);

        out_rgb = max(mix(premul_out, fg_interior_out, center_fg_gate), vec3<f32>(0.0));
    } else {
        let base_bg = select(bg_resolved, center_rgb, center_is_fg);
        out_rgb = max(fg_contrib + (vec3<f32>(1.0) - fg_alpha_rgb) * base_bg, vec3<f32>(0.0));
    }
    textureStore(bokeh_out_tex, coord, vec4<f32>(out_rgb, 1.0));
}
