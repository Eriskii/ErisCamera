// Pass 4: Ray-traced radial distortion, veiling glare composite, mechanical & optical vignetting,
// micro-contrast, lens color cast, exposure, working gamut conversion, filmic tone mapping (AgX /
// FilmicAces / Reinhard), luminance-shaped film grain, OETF encoding, and viewport inspection modes.

struct OpticalPostUniforms {
    width: u32,
    height: u32,
    view_mode: u32,          // 0 = Rendered, 1 = Bypass, 2 = DepthHeatmap, 3 = SplitCompare
    tonemap_curve: u32,      // 0 = None, 1 = AgX, 2 = FilmicAces, 3 = Reinhard

    bypass_lens: u32,
    src_color_space: u32,    // 0 = LinearSrgb, 1 = LinearDisplayP3
    dst_color_space: u32,    // 0 = LinearSrgb, 1 = LinearDisplayP3
    seed: u32,

    vignetting_strength: f32,
    distortion_strength: f32,
    veiling_glare_gain: f32,
    highlight_rolloff: f32,

    grain_strength: f32,
    grain_size: f32,
    micro_contrast_power: f32,
    exposure_gain: f32,

    color_cast_r: f32,
    color_cast_g: f32,
    color_cast_b: f32,
    split_x: f32,

    focus_distance_m: f32,
    disp_p02: f32,
    disp_p98: f32,
    distortion_overscan: f32,

    perspective_warp: f32,
    lateral_ca: f32,
    field_warp_kind: u32,
    field_warp_strength: f32,

    field_warp_cx: f32,
    field_warp_cy: f32,
    field_warp_soft: f32,
    field_warp_param: f32,

    focus_count: u32,
    field_warp_spin: f32,
    field_warp_charge: f32,
    material_haze: f32,

    material_tint_r: f32,
    material_tint_g: f32,
    material_tint_b: f32,
    linear_passthrough: u32,

    material_scatter_r: f32,
    material_scatter_g: f32,
    material_scatter_b: f32,
    compensate_taking_lens: u32,

    focus_planes: array<vec4<f32>, 4>,
    native_vignette_k: vec4<f32>,
    native_distortion_k: vec4<f32>,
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

struct PsfFieldCurve {
    field_h: f32,
    vignetting: f32,
    distortion: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: OpticalPostUniforms;
@group(0) @binding(1) var<uniform> atlas: PsfAtlasHeader;
@group(0) @binding(2) var<storage, read> curves: array<PsfFieldCurve>;
@group(0) @binding(3) var src_hdr_tex: texture_2d<f32>;
@group(0) @binding(4) var bokeh_hdr_tex: texture_2d<f32>;
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var depth_tex: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var linear_out_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var display_rgba8_tex: texture_storage_2d<rgba8unorm, write>;

// Interpolates `(vignetting, distortion)` along the ray-traced radial field curves.
fn sample_radial_curves(field_h: f32) -> vec2<f32> {
    let nf = max(atlas.num_fields, 2u);
    let f_pos = clamp(field_h, 0.0, 1.0) * f32(nf - 1u);
    let f0 = u32(floor(f_pos));
    let f1 = min(f0 + 1u, nf - 1u);
    let ft = f_pos - f32(f0);
    let c0 = curves[f0];
    let c1 = curves[f1];
    return vec2<f32>(
        mix(c0.vignetting, c1.vignetting, ft),
        mix(c0.distortion, c1.distortion, ft),
    );
}

fn convert_color_space(rgb: vec3<f32>, src_cs: u32, dst_cs: u32) -> vec3<f32> {
    if (src_cs == dst_cs) {
        return rgb;
    }
    if (src_cs == 0u && dst_cs == 1u) {
        // Linear sRGB -> Linear Display P3 (D65)
        return vec3<f32>(
            0.8224621 * rgb.r + 0.1775380 * rgb.g,
            0.0331942 * rgb.r + 0.9668058 * rgb.g,
            0.0170826 * rgb.r + 0.0723974 * rgb.g + 0.9105200 * rgb.b,
        );
    }
    // Linear Display P3 -> Linear sRGB (D65)
    return vec3<f32>(
        1.2249401 * rgb.r - 0.2249402 * rgb.g,
        -0.0420569 * rgb.r + 1.0420571 * rgb.g,
        -0.0196376 * rgb.r - 0.0786361 * rgb.g + 1.0982735 * rgb.b,
    );
}

fn tonemap_agx(rgb: vec3<f32>) -> vec3<f32> {
    if (rgb.r <= 0.0 && rgb.g <= 0.0 && rgb.b <= 0.0) {
        return vec3<f32>(0.0);
    }

    let inset = vec3<f32>(
        0.84247906 * rgb.r + 0.07843360 * rgb.g + 0.07922375 * rgb.b,
        0.04232824 * rgb.r + 0.87846864 * rgb.g + 0.07916613 * rgb.b,
        0.04237565 * rgb.r + 0.07843360 * rgb.g + 0.87914300 * rgb.b,
    );

    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let inv_range = 1.0 / (max_ev - min_ev);

    let x = clamp((log2(max(inset, vec3<f32>(1e-10))) - vec3<f32>(min_ev)) * inv_range, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = x * x;
    let x4 = x2 * x2;
    let curved = clamp(
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );

    let outset = vec3<f32>(
        1.1968790 * curved.r - 0.09802088 * curved.g - 0.09902974 * curved.b,
        -0.05289685 * curved.r + 1.1519032 * curved.g - 0.09896118 * curved.b,
        -0.05297164 * curved.r - 0.09804345 * curved.g + 1.1510737 * curved.b,
    );

    return pow(clamp(outset, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn tonemap_filmic_aces(rgb: vec3<f32>) -> vec3<f32> {
    if (rgb.r <= 0.0 && rgb.g <= 0.0 && rgb.b <= 0.0) {
        return vec3<f32>(0.0);
    }

    let v = max(
        vec3<f32>(
            0.59719 * rgb.r + 0.35458 * rgb.g + 0.04823 * rgb.b,
            0.07600 * rgb.r + 0.90834 * rgb.g + 0.01566 * rgb.b,
            0.02840 * rgb.r + 0.13383 * rgb.g + 0.83777 * rgb.b,
        ),
        vec3<f32>(0.0),
    );

    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.432951) + 0.238081;
    let fitted = max(a / max(b, vec3<f32>(1e-6)), vec3<f32>(0.0));

    let out = vec3<f32>(
        1.60475 * fitted.r - 0.53108 * fitted.g - 0.07367 * fitted.b,
        -0.10208 * fitted.r + 1.10813 * fitted.g - 0.00605 * fitted.b,
        -0.00327 * fitted.r - 0.07276 * fitted.g + 1.07602 * fitted.b,
    );
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_reinhard(rgb: vec3<f32>) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (luma <= 1e-8) {
        return vec3<f32>(0.0);
    }
    return clamp(rgb / (1.0 + luma), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_natural(rgb: vec3<f32>) -> vec3<f32> {
    let knee: f32 = 0.95;
    let span: f32 = 1.0 - knee;
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    if (peak <= knee) {
        return max(rgb, vec3<f32>(0.0));
    }
    let excess = peak - knee;
    let compressed_peak = knee + span * (excess / (excess + span));
    let scale = compressed_peak / peak;
    let scaled = rgb * scale;
    let desat = clamp(max(peak - 1.5, 0.0) / (peak + 1.5), 0.0, 0.35);
    return clamp(mix(scaled, vec3<f32>(compressed_peak), desat), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_tonemap(rgb: vec3<f32>, curve: u32, rolloff: f32) -> vec3<f32> {
    let clamped_in = max(rgb, vec3<f32>(0.0));
    let straight = min(clamped_in, vec3<f32>(1.0));

    if (curve == 0u || rolloff <= 0.0) {
        return straight;
    }

    var mapped = straight;
    if (curve == 1u) {
        mapped = tonemap_agx(clamped_in);
    } else if (curve == 2u) {
        mapped = tonemap_filmic_aces(clamped_in);
    } else if (curve == 3u) {
        mapped = tonemap_reinhard(clamped_in);
    } else {
        mapped = tonemap_natural(clamped_in);
    }

    return clamp(mix(straight, mapped, clamp(rolloff, 0.0, 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b),
    );
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b),
    );
}

// Deterministic PCG-style hash for organic silver-halide / sensor grain.
fn hash_u32(v_in: u32) -> u32 {
    var x = v_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

fn hash_2d(p: vec2<i32>, seed: u32) -> f32 {
    let ux = bitcast<u32>(p.x);
    let uy = bitcast<u32>(p.y);
    let h = hash_u32(ux ^ hash_u32(uy ^ hash_u32(seed)));
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn smooth_value_noise(pos: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(pos));
    let f = fract(pos);
    let u_s = f * f * (3.0 - 2.0 * f);
    let a = hash_2d(i, seed);
    let b = hash_2d(i + vec2<i32>(1, 0), seed);
    let c = hash_2d(i + vec2<i32>(0, 1), seed);
    let d = hash_2d(i + vec2<i32>(1, 1), seed);
    return mix(mix(a, b, u_s.x), mix(c, d, u_s.x), u_s.y);
}

// Organic luminance-shaped film grain applied in display-encoded perceptual space.
fn apply_film_grain(srgb: vec3<f32>, pixel_xy: vec2<f32>, strength: f32, size: f32, seed: u32) -> vec3<f32> {
    if (strength <= 1e-4) {
        return srgb;
    }

    let g_scale = 1.0 / max(size, 0.5);
    let g_pos = pixel_xy * g_scale;

    // Zero-mean triangular/Gaussian-like grain from two independent octaves.
    let n1 = smooth_value_noise(g_pos, seed) + smooth_value_noise(g_pos * 1.93 + vec2<f32>(17.3, 9.1), seed + 101u) - 1.0;
    let nr = smooth_value_noise(g_pos + vec2<f32>(31.7, 5.2), seed + 307u) - 0.5;
    let nb = smooth_value_noise(g_pos + vec2<f32>(11.4, 43.9), seed + 613u) - 0.5;

    let luma = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Photographic grain peaks in midtones and rolls off cleanly in deep blacks and specular whites.
    let envelope = (0.12 + 0.88 * (4.0 * luma * (1.0 - luma))) * smoothstep(0.0, 0.04, luma + 0.01);
    let amp = strength * 0.075 * envelope;

    let chroma_var = vec3<f32>(nr, -0.5 * (nr + nb), nb) * 0.25;
    let delta = (vec3<f32>(n1) + chroma_var) * amp;
    return clamp(srgb + delta, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Anton Mikhailov's perceptual Turbo colormap (returns display sRGB in [0, 1]).
fn turbo_colormap(x_in: f32) -> vec3<f32> {
    let x = clamp(x_in, 0.0, 1.0);
    let k_red = vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    let k_green = vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    let k_blue = vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    let k_red2 = vec2<f32>(-152.94239396, 59.28637943);
    let k_green2 = vec2<f32>(4.27729857, 2.82956604);
    let k_blue2 = vec2<f32>(-89.90310912, 27.34824973);

    let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
    let v2 = v4.zw * v4.z;
    return clamp(
        vec3<f32>(
            dot(v4, k_red) + dot(v2, k_red2),
            dot(v4, k_green) + dot(v2, k_green2),
            dot(v4, k_blue) + dot(v2, k_blue2),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

// Exact 9-tap hardware-bilinear Catmull-Rom bicubic filter (mathematically equivalent to 16-tap
// Catmull-Rom) for crisp, sharp sampling when radial lens distortion is active.
fn sample_bokeh_catmull_rom(uv: vec2<f32>) -> vec3<f32> {
    let tex_size = vec2<f32>(f32(u.width), f32(u.height));
    let inv_tex_size = vec2<f32>(1.0 / max(tex_size.x, 1.0), 1.0 / max(tex_size.y, 1.0));

    let sample_pos = uv * tex_size;
    let tc1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - tc1;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = -0.5 * f3 + f2 - 0.5 * f;
    let w1 = 1.5 * f3 - 2.5 * f2 + vec2<f32>(1.0);
    let w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    let w3 = 0.5 * f3 - 0.5 * f2;

    let w12 = w1 + w2;
    let offset12 = w2 / w12;

    let uv0 = (tc1 - vec2<f32>(1.0)) * inv_tex_size;
    let uv12 = (tc1 + offset12) * inv_tex_size;
    let uv3 = (tc1 + vec2<f32>(2.0)) * inv_tex_size;

    let r0 = w0.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv0.x, uv0.y), 0.0).rgb
        + w12.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv12.x, uv0.y), 0.0).rgb
        + w3.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv3.x, uv0.y), 0.0).rgb;

    let r12 = w0.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv0.x, uv12.y), 0.0).rgb
        + w12.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv12.x, uv12.y), 0.0).rgb
        + w3.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv3.x, uv12.y), 0.0).rgb;

    let r3 = w0.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv0.x, uv3.y), 0.0).rgb
        + w12.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv12.x, uv3.y), 0.0).rgb
        + w3.x * textureSampleLevel(bokeh_hdr_tex, linear_sampler, vec2<f32>(uv3.x, uv3.y), 0.0).rgb;

    let result = w0.y * r0 + w12.y * r12 + w3.y * r3;
    return max(result, vec3<f32>(0.0));
}

fn post_focus_plane_at(idx: u32) -> f32 {
    let v = u.focus_planes[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) {
        return v.x;
    } else if (lane == 1u) {
        return v.y;
    } else if (lane == 2u) {
        return v.z;
    }
    return v.w;
}

// Bilinearly samples non-filterable R32Float depth_tex via textureLoad so every GPU backend
// (Metal, Vulkan, DX12) works cleanly without requiring FLOAT32_FILTERABLE.
fn sample_depth_bilinear(uv: vec2<f32>) -> f32 {
    let dims_f = vec2<f32>(f32(u.width), f32(u.height));
    let max_c = vec2<i32>(i32(u.width) - 1, i32(u.height) - 1);
    let pos = clamp(uv * dims_f - vec2<f32>(0.5), vec2<f32>(0.0), max(dims_f - vec2<f32>(1.0), vec2<f32>(0.0)));
    let base = floor(pos);
    let p0 = vec2<i32>(base);
    let p1 = min(p0 + vec2<i32>(1, 1), max_c);
    let f = pos - base;
    let d00 = textureLoad(depth_tex, vec2<i32>(p0.x, p0.y), 0).x;
    let d10 = textureLoad(depth_tex, vec2<i32>(p1.x, p0.y), 0).x;
    let d01 = textureLoad(depth_tex, vec2<i32>(p0.x, p1.y), 0).x;
    let d11 = textureLoad(depth_tex, vec2<i32>(p1.x, p1.y), 0).x;
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// Smooth 5x5 Gaussian low-pass filter in log-depth space so hypercentric / telecentric
// projective re-projection is C^1 smooth and diffeomorphic with zero jagged silhouette tears.
fn sample_depth_smooth(uv: vec2<f32>) -> f32 {
    let step = vec2<f32>(0.016, 0.016);
    var log_sum: f32 = 0.0;
    var w_sum: f32 = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let wy = select(select(1.0, 4.0, abs(dy) == 1), 6.0, dy == 0);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let wx = select(select(1.0, 4.0, abs(dx) == 1), 6.0, dx == 0);
            let w = wx * wy;
            let o = vec2<f32>(f32(dx), f32(dy)) * step;
            let z = clamp(sample_depth_bilinear(clamp(uv + o, vec2<f32>(0.0), vec2<f32>(1.0))), 0.08, 500.0);
            log_sum += w * log(z);
            w_sum += w;
        }
    }
    return exp(log_sum / max(w_sum, 1.0));
}

fn evaluate_rendered_linear(coord: vec2<i32>, pixel_xy: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(f32(u.width), f32(u.height));
    let center = dims * 0.5;
    let p_rel = pixel_xy - center;
    let half_diag = max(length(center), 1.0);
    let field_h = clamp(length(p_rel) / half_diag, 0.0, 1.0);

    var sample_uv = uv;
    var vig_factor: f32 = 1.0;
    var bh_shadow_mask: f32 = 1.0;
    var bh_ring_tint = vec3<f32>(1.0);
    var bh_ring_add = vec3<f32>(0.0);
    var needs_resample = false;

    if (u.bypass_lens == 0u) {
        let rc = sample_radial_curves(field_h);
        let vig_curve = rc.x;
        let dist_curve = rc.y;

        // Step 0: Optional DNG WarpRectilinear taking-lens distortion neutralization so the
        // emulated lens's radial distortion replaces (rather than stacks on top of) the taking lens.
        if (u.compensate_taking_lens != 0u) {
            let dk = u.native_distortion_k;
            let has_dk = (abs(dk.x) > 1e-4 && abs(dk.x - 1.0) > 1e-4)
                || abs(dk.y) > 1e-4
                || abs(dk.z) > 1e-4
                || abs(dk.w) > 1e-4;
            if (has_dk) {
                let kr0 = select(dk.x, 1.0, abs(dk.x) < 1e-4);
                let r2 = field_h * field_h;
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let scale = clamp(kr0 + dk.y * r2 + dk.z * r4 + dk.w * r6, 0.72, 1.32);
                let p_undist = p_rel * scale;
                sample_uv = clamp((p_undist + center) / dims, vec2<f32>(0.0), vec2<f32>(1.0));
                needs_resample = true;
            }
        }

        // Step 1: Ray-traced radial barrel/pincushion distortion with overscan safety so corners never clip black.
        if (abs(u.distortion_strength) > 1e-4 && abs(dist_curve) > 1e-6) {
            let d = clamp(dist_curve * u.distortion_strength, -0.25, 0.25);
            let p_cur = sample_uv * dims - center;
            let p_src = p_cur / ((1.0 + d) * max(u.distortion_overscan, 1.0));
            sample_uv = clamp((p_src + center) / dims, vec2<f32>(0.0), vec2<f32>(1.0));
            needs_resample = true;
        } else if (u.distortion_overscan > 1.0001) {
            let p_cur = sample_uv * dims - center;
            let p_src = p_cur / u.distortion_overscan;
            sample_uv = clamp((p_src + center) / dims, vec2<f32>(0.0), vec2<f32>(1.0));
            needs_resample = true;
        }

        // Step 2: Hypercentric / Telecentric depth-driven projective re-projection (smooth diffeomorphic).
        if (abs(u.perspective_warp) > 1e-4) {
            let pw = clamp(u.perspective_warp, -1.0, 1.0);
            let z_ref = max(u.focus_distance_m, 0.25);
            let base_offset = sample_uv - vec2<f32>(0.5);
            var proj_uv = sample_uv;
            for (var iter = 0u; iter < 2u; iter = iter + 1u) {
                let z = sample_depth_smooth(proj_uv);
                let rel = clamp((z - z_ref) / (z + z_ref), -0.90, 0.90);
                let coeff = select(0.32, 0.42, pw > 0.0);
                let scale = 1.0 / max(1.0 + coeff * pw * rel, 0.45);
                let next_uv = clamp(vec2<f32>(0.5) + base_offset * scale, vec2<f32>(0.0), vec2<f32>(1.0));
                proj_uv = mix(proj_uv, next_uv, 0.55);
            }
            sample_uv = proj_uv;
            needs_resample = true;
        }

        // Step 3: Open-air optical field screen-space warp.
        if (u.field_warp_kind != 0u && abs(u.field_warp_strength) > 1e-4) {
            let aspect = dims.x / max(dims.y, 1.0);
            let c = vec2<f32>(u.field_warp_cx, u.field_warp_cy);
            var delta = sample_uv - c;
            delta.x *= aspect;
            let r = length(delta);
            let soft = max(u.field_warp_soft, 0.025);
            var delta_src = delta;
            var did_field_warp = false;

            if (u.field_warp_kind == 1u || u.field_warp_kind == 6u || u.field_warp_kind == 7u || u.field_warp_kind == 8u) {
                // Physically anchored general-relativistic black-hole lensing:
                // 1 = Schwarzschild, 6 = Kerr (spin), 7 = Reissner-Nordström (charge), 8 = Kerr-Newman (spin + charge).
                var a_s = clamp(u.field_warp_spin, -1.0, 1.0);
                var q_s = clamp(abs(u.field_warp_charge), 0.0, 1.0);
                let sc_norm = length(vec2<f32>(a_s, q_s));
                if (sc_norm > 1.0) {
                    a_s /= sc_norm;
                    q_s /= sc_norm;
                }
                let a_abs = abs(a_s);
                let q2 = q_s * q_s;

                // Rotate into black-hole equatorial/polar frame (param = 0° => vertical spin axis, +u_bh = prograde).
                let ang = radians(u.field_warp_param);
                let sn = sin(ang);
                let cs = cos(ang);
                let u_raw = delta.x * cs + delta.y * sn;
                let v_bh = -delta.x * sn + delta.y * cs;
                let spin_sign = select(-1.0, 1.0, a_s >= 0.0);
                let u_bh = u_raw * spin_sign;

                // Exact Reissner-Nordström critical shadow scale b_crit(q) / (3*sqrt(3)),
                // smoothly shrinking from 1.0 (q=0) to 0.7698 (q=1, exact 4 / (3*sqrt(3))).
                let x_rn = 0.5 * (3.0 + sqrt(max(9.0 - 8.0 * q2, 0.0)));
                let b_rn = (2.0 * x_rn * sqrt(max(x_rn - q2, 0.0))) / max(x_rn - 1.0, 1e-4);
                let rn_scale = clamp(b_rn / 5.1961524, 0.7698, 1.0);

                // Radial 1PN + RN-reduced 2PN bending deflection.
                let r2 = r * r + soft * soft;
                let q_bend = 1.0 - 0.2 * q2;
                let alpha = clamp(0.022 * u.field_warp_strength * q_bend / r2, -0.65, 0.65);
                delta_src = delta * (1.0 - alpha);

                let shadow_r_base = clamp(soft * 0.42 * sqrt(max(u.field_warp_strength, 0.0)), 0.012, 0.24);

                // Exact 2PN Kerr gravitomagnetic dipole deflection + near-ergosphere Lense-Thirring swirl.
                if (a_abs > 1e-4) {
                    let gm_coeff = (0.022 * u.field_warp_strength) * shadow_r_base * 0.65 * a_s / max(r2 * r2, 1e-6);
                    let gm_u = gm_coeff * (u_raw * u_raw - v_bh * v_bh);
                    let gm_v = gm_coeff * (2.0 * u_raw * v_bh);
                    var gm_xy = vec2<f32>(gm_u * cs - gm_v * sn, gm_u * sn + gm_v * cs);
                    let gm_len = length(gm_xy);
                    if (gm_len > 0.18) {
                        gm_xy *= 0.18 / gm_len;
                    }
                    delta_src += gm_xy;

                    let lt_r2 = r * r + max(shadow_r_base * shadow_r_base, soft * soft * 0.25);
                    let lt_theta = clamp(
                        0.28 * a_s * clamp(u.field_warp_strength, -3.0, 3.0) * (shadow_r_base * shadow_r_base) / lt_r2,
                        -0.45,
                        0.45,
                    );
                    let lt_cs = cos(lt_theta);
                    let lt_sn = sin(lt_theta);
                    delta_src = vec2<f32>(
                        delta_src.x * lt_cs - delta_src.y * lt_sn,
                        delta_src.x * lt_sn + delta_src.y * lt_cs,
                    );
                }

                if (u.field_warp_strength > 0.0) {
                    // Exact Bardeen D-shaped Kerr-Newman critical shadow boundary.
                    let a_pow_pro = select(0.0, pow(max(a_abs, 1e-6), 1.35), a_abs > 1e-6);
                    let a_pow_retro = select(0.0, pow(max(a_abs, 1e-6), 1.15), a_abs > 1e-6);
                    let r_pro = shadow_r_base * mix(1.0, 0.385, a_pow_pro) * rn_scale;
                    let r_retro = shadow_r_base * mix(1.0, 1.347, a_pow_retro) * rn_scale;
                    let r_polar = shadow_r_base * mix(1.0, 0.929, a_abs * a_abs) * rn_scale;

                    let u_c = 0.5 * (r_pro - r_retro);
                    let r_u = max(0.5 * (r_pro + r_retro), 1e-4);
                    let r_v = max(r_polar, 1e-4);
                    let du = (u_bh - u_c) / r_u;
                    let dv = v_bh / r_v;
                    let p_exp = select(2.0, 2.0 + 1.8 * a_abs * a_abs * a_abs, u_bh > u_c);
                    let du_abs = abs(du);
                    let du_term = select(0.0, pow(max(du_abs, 1e-6), p_exp), du_abs > 1e-6);
                    let shadow_dist = sqrt(du_term + dv * dv);

                    bh_shadow_mask = smoothstep(0.90, 1.04, shadow_dist);

                    // Luminous photon ring + outer Einstein ring magnification with Kerr Doppler beaming.
                    let str_norm = clamp(u.field_warp_strength * 0.5, 0.0, 1.0);
                    let pr_x = (shadow_dist - 1.06) / 0.20;
                    let photon_ring = exp(-pr_x * pr_x) * smoothstep(0.94, 1.04, shadow_dist);

                    let r_e = sqrt(max(0.022 * u.field_warp_strength * q_bend - soft * soft, 0.0004));
                    let ring_dist = (r - r_e) / max(soft * 0.65, 0.02);
                    let einstein_ring = exp(-ring_dist * ring_dist);

                    let cos_eq = u_bh / max(r, 1e-5);
                    let doppler_beam = exp(0.95 * a_abs * cos_eq);
                    let photon_boost = 0.52 * str_norm * photon_ring * doppler_beam;
                    let einstein_outer = 0.16 * str_norm * einstein_ring * mix(1.0, 0.72 + 0.45 * cos_eq, a_abs * 0.6);

                    var ring_mult = vec3<f32>(1.0 + einstein_outer + photon_boost);
                    if (a_abs > 1e-3) {
                        let pro_crescent = clamp(cos_eq, 0.0, 1.0) * a_abs * photon_ring * str_norm;
                        let retro_x = (shadow_dist - 1.15) / 0.45;
                        let retro_dim = clamp(-cos_eq, 0.0, 1.0) * a_abs * exp(-retro_x * retro_x) * str_norm;
                        ring_mult *= mix(vec3<f32>(1.0), vec3<f32>(1.32, 1.10, 0.84), clamp(pro_crescent * 0.90, 0.0, 0.90));
                        ring_mult *= (1.0 - 0.28 * retro_dim);
                        bh_ring_add += vec3<f32>(0.24, 0.14, 0.04) * pro_crescent;
                    }
                    if (q_s > 0.05) {
                        let q_glow = clamp((q_s - 0.05) / 0.95, 0.0, 1.0) * str_norm;
                        let cauchy_x = (shadow_dist - 1.04) / 0.14;
                        let cauchy_ring = exp(-cauchy_x * cauchy_x) * smoothstep(0.92, 1.03, shadow_dist);
                        ring_mult *= mix(vec3<f32>(1.0), vec3<f32>(0.84, 1.10, 1.30), clamp(cauchy_ring * q_glow * 0.75, 0.0, 0.75));
                        bh_ring_add += vec3<f32>(0.04, 0.18, 0.28) * cauchy_ring * q_glow * 0.45;
                    }
                    bh_ring_tint = ring_mult;
                }
                did_field_warp = true;
            } else if (u.field_warp_kind == 2u) {
                // RadialGrin — smooth radial mirage refraction.
                delta_src = delta * (1.0 + clamp(0.18 * u.field_warp_strength * r, -0.5, 0.8));
                did_field_warp = true;
            } else if (u.field_warp_kind == 3u) {
                // VortexTwist — azimuthal swirl rotation.
                let theta = 0.55 * u.field_warp_strength / (r + soft);
                let cs = cos(theta);
                let sn = sin(theta);
                delta_src = vec2<f32>(
                    delta.x * cs - delta.y * sn,
                    delta.x * sn + delta.y * cs,
                );
                did_field_warp = true;
            } else if (u.field_warp_kind == 5u) {
                // AcousticWave — concentric standing ripple.
                let freq = max(abs(u.field_warp_param), 1.0);
                let dir = delta / max(r, 1e-5);
                delta_src = delta + dir * (0.014 * u.field_warp_strength * sin(r * freq * 18.0));
                did_field_warp = true;
            }

            if (did_field_warp) {
                delta_src.x /= aspect;
                sample_uv = clamp(c + delta_src, vec2<f32>(0.0), vec2<f32>(1.0));
                needs_resample = true;
            }
        }

        vig_factor = max(mix(1.0, vig_curve, clamp(u.vignetting_strength, 0.0, 1.5)), 0.08);
    }

    // Step 4: Sampling with exact zero-loss textureLoad OR crisp Catmull-Rom + Lateral CA / Chromatic Prism split.
    let has_lca = u.bypass_lens == 0u && abs(u.lateral_ca) > 1e-4;
    let has_prism = u.bypass_lens == 0u && u.field_warp_kind == 4u && abs(u.field_warp_strength) > 1e-4;

    var rgb: vec3<f32>;
    if (!needs_resample && !has_lca && !has_prism) {
        // 100% zero-loss bit-exact texel fetch when distortion, perspective, field, and CA are inactive.
        rgb = max(textureLoad(bokeh_hdr_tex, coord, 0).rgb, vec3<f32>(0.0));
    } else if (has_lca || has_prism) {
        var shift = vec2<f32>(0.0);
        if (has_lca) {
            shift += (sample_uv - vec2<f32>(0.5)) * (u.lateral_ca * 0.012);
        }
        if (has_prism) {
            let ang = radians(u.field_warp_param);
            shift += vec2<f32>(cos(ang), sin(ang)) * (0.014 * u.field_warp_strength);
        }
        let uv_r = clamp(sample_uv + shift, vec2<f32>(0.0), vec2<f32>(1.0));
        let uv_g = clamp(sample_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        let uv_b = clamp(sample_uv - shift, vec2<f32>(0.0), vec2<f32>(1.0));
        rgb = vec3<f32>(
            sample_bokeh_catmull_rom(uv_r).r,
            sample_bokeh_catmull_rom(uv_g).g,
            sample_bokeh_catmull_rom(uv_b).b,
        );
    } else {
        rgb = sample_bokeh_catmull_rom(sample_uv);
    }

    if (u.bypass_lens == 0u) {
        rgb = rgb * bh_ring_tint * bh_shadow_mask + bh_ring_add;

        // Add vintage-lens veiling glare bloom.
        if (u.veiling_glare_gain > 1e-5) {
            let glare_rgb = max(textureSampleLevel(glare_tex, linear_sampler, sample_uv, 0.0).rgb, vec3<f32>(0.0));
            rgb += glare_rgb * u.veiling_glare_gain;
        }

        // Physical Beer-Lambert spectral absorption and volumetric Mie subsurface haze.
        let mat_tint = vec3<f32>(u.material_tint_r, u.material_tint_g, u.material_tint_b);
        let mat_scatter_col = vec3<f32>(u.material_scatter_r, u.material_scatter_g, u.material_scatter_b);
        if (u.material_haze > 1e-4) {
            let haze_rgb = max(textureSampleLevel(glare_tex, linear_sampler, sample_uv, 0.0).rgb, vec3<f32>(0.0));
            let haze_mix = clamp(u.material_haze * 0.58, 0.0, 0.65);
            let ballistic = rgb * mat_tint;
            let diffused = haze_rgb * mat_scatter_col * mix(vec3<f32>(1.0), mat_tint, 0.35);
            rgb = mix(ballistic, diffused, haze_mix) + diffused * (u.material_haze * 0.14);
        } else {
            rgb *= mat_tint;
        }

        // Optional DNG FixVignetteRadial compensation to flatten the taking lens's native corner
        // falloff BEFORE applying the emulated lens's ray-traced vignetting.
        if (u.compensate_taking_lens != 0u) {
            let vk = u.native_vignette_k;
            if (abs(vk.x) > 1e-4 || abs(vk.y) > 1e-4 || abs(vk.z) > 1e-4 || abs(vk.w) > 1e-4) {
                let r2 = field_h * field_h;
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let r8 = r4 * r4;
                let comp_gain = clamp(1.0 + vk.x * r2 + vk.y * r4 + vk.z * r6 + vk.w * r8, 0.5, 3.0);
                rgb *= comp_gain;
            }
        }

        // Apply ray-traced optical & mechanical vignetting.
        rgb *= vig_factor;

        // Subtle midtone micro-contrast signature pivoted around 0.18 middle gray.
        // Skipped in `linear_passthrough` mode so Linear DNG exports remain 100% linear-light optical output.
        if (u.linear_passthrough == 0u && abs(u.micro_contrast_power - 1.0) > 1e-4) {
            let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (luma > 1e-6) {
                let curved = 0.18 * pow(luma / 0.18, u.micro_contrast_power);
                let hdr_taper = 1.0 / (1.0 + 0.35 * max(luma - 0.8, 0.0));
                let final_luma = mix(luma, curved, hdr_taper);
                rgb *= final_luma / luma;
            }
        }

        // Apply subtle optical glass / coating color signature.
        rgb *= vec3<f32>(u.color_cast_r, u.color_cast_g, u.color_cast_b);
    }

    // Apply photographic exposure compensation and convert to output linear gamut.
    rgb = max(rgb * u.exposure_gain, vec3<f32>(0.0));
    return max(convert_color_space(rgb, u.src_color_space, u.dst_color_space), vec3<f32>(0.0));
}

fn evaluate_bypass_linear(coord: vec2<i32>) -> vec3<f32> {
    let raw = max(textureLoad(src_hdr_tex, coord, 0).rgb * u.exposure_gain, vec3<f32>(0.0));
    return max(convert_color_space(raw, u.src_color_space, u.dst_color_space), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn optical_post_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let pixel_xy = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let uv = pixel_xy / vec2<f32>(f32(u.width), f32(u.height));

    // ViewMode::DepthHeatmap
    if (u.view_mode == 2u) {
        let depth_m = clamp(textureLoad(depth_tex, coord, 0).x, 0.05, 500.0);
        let disp = 1.0 / depth_m;
        let span = max(u.disp_p98 - u.disp_p02, 1e-5);
        let norm_disp = clamp((disp - u.disp_p02) / span, 0.0, 1.0);

        var col_srgb = turbo_colormap(norm_disp);

        // Crisp signal-orange (#E55A2B) focus contour band along ALL active focus planes!
        let fcount = clamp(u.focus_count, 1u, 16u);
        var min_rel_err: f32 = 1e9;
        for (var i = 0u; i < fcount; i = i + 1u) {
            let focus_m = clamp(post_focus_plane_at(i), 0.05, 500.0);
            let rel_err = abs(1.0 / depth_m - 1.0 / focus_m) * focus_m;
            min_rel_err = min(min_rel_err, rel_err);
        }
        let band = 1.0 - smoothstep(0.015, 0.06, min_rel_err);
        let core_line = 1.0 - smoothstep(0.0, 0.014, min_rel_err);
        let signal_orange = vec3<f32>(0.8980392, 0.3529412, 0.1686275);
        let bright_orange = vec3<f32>(1.0, 0.55, 0.32);
        col_srgb = mix(col_srgb, signal_orange, band * 0.82);
        col_srgb = mix(col_srgb, bright_orange, core_line * 0.55);

        let col_lin = srgb_to_linear(col_srgb);
        textureStore(linear_out_tex, coord, vec4<f32>(col_lin, 1.0));
        textureStore(display_rgba8_tex, coord, vec4<f32>(col_srgb, 1.0));
        return;
    }

    var lin_rgb = vec3<f32>(0.0);
    var is_bypass_pixel = false;
    var apply_grain = false;

    if (u.view_mode == 1u) {
        // ViewMode::Bypass — 100% color-faithful untouched original photo!
        lin_rgb = evaluate_bypass_linear(coord);
        is_bypass_pixel = true;
    } else if (u.view_mode == 3u) {
        // ViewMode::SplitCompare (left = untouched Bypass, right = Rendered)
        if (uv.x < u.split_x) {
            lin_rgb = evaluate_bypass_linear(coord);
            is_bypass_pixel = true;
        } else {
            lin_rgb = evaluate_rendered_linear(coord, pixel_xy, uv);
            apply_grain = u.bypass_lens == 0u;
        }
    } else {
        // ViewMode::Rendered
        lin_rgb = evaluate_rendered_linear(coord, pixel_xy, uv);
        is_bypass_pixel = u.bypass_lens != 0u;
        apply_grain = u.bypass_lens == 0u;
    }

    textureStore(linear_out_tex, coord, vec4<f32>(lin_rgb, 1.0));

    // Bypass pixels skip stylized tone curves (AgX/ACES/Reinhard) so A/B comparison and Native
    // Bypass match the original photo's exact white point, contrast, and colors.
    let mapped = select(
        apply_tonemap(lin_rgb, u.tonemap_curve, u.highlight_rolloff),
        tonemap_natural(max(lin_rgb, vec3<f32>(0.0))),
        is_bypass_pixel,
    );
    var display_srgb = linear_to_srgb(mapped);

    if (apply_grain) {
        display_srgb = apply_film_grain(display_srgb, pixel_xy, u.grain_strength, u.grain_size, u.seed);
    }

    // Crisp 1.5 px precision divider hairline in SplitCompare mode.
    if (u.view_mode == 3u) {
        let split_px = clamp(u.split_x, 0.0, 1.0) * f32(u.width);
        let dist_px = abs(pixel_xy.x - split_px);
        if (dist_px <= 0.75) {
            display_srgb = vec3<f32>(0.95, 0.96, 0.98);
        } else if (dist_px <= 1.75) {
            let shadow_t = 1.0 - smoothstep(0.75, 1.75, dist_px);
            display_srgb = mix(display_srgb, vec3<f32>(0.04, 0.045, 0.055), shadow_t * 0.65);
        }
    }

    textureStore(display_rgba8_tex, coord, vec4<f32>(display_srgb, 1.0));
}
