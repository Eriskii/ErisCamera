// Pass 5: Fullscreen aspect-preserving surface presentation with optional top lens banner,
// supersampled Retina downsampling, automatic Display P3 -> sRGB fallback conversion, zoom/pan,
// and matte obsidian backdrop.

struct PresentUniforms {
    surface_width: f32,
    surface_height: f32,
    image_width: f32,
    image_height: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    surface_is_srgb: u32,
    convert_p3_to_srgb: u32,
    banner_height: f32,
    _pad1: u32,
    _pad2: u32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: PresentUniforms;
@group(0) @binding(1) var display_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var banner_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    // Fullscreen triangle covering clip-space [-1, 1]^2 with zero vertex buffer overhead.
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let p = pos[vid];
    var out: VertexOutput;
    out.position = vec4<f32>(p, 0.0, 1.0);
    // Map clip-space (-1, +1) top-left -> UV (0, 0), (+1, -1) bottom-right -> UV (1, 1).
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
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

fn display_p3_oetf_to_srgb_oetf(p3_oetf: vec3<f32>) -> vec3<f32> {
    let lin_p3 = srgb_to_linear(p3_oetf);
    let lin_srgb = clamp(
        vec3<f32>(
            1.2249401 * lin_p3.r - 0.2249402 * lin_p3.g,
            -0.0420569 * lin_p3.r + 1.0420571 * lin_p3.g,
            -0.0196376 * lin_p3.r - 0.0786361 * lin_p3.g + 1.0982735 * lin_p3.b,
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return linear_to_srgb(lin_srgb);
}

fn sample_display_clamped(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(display_tex, linear_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

fn sample_banner_clamped(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(banner_tex, linear_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

fn sample_display_supersampled(uv: vec2<f32>, px_uv: vec2<f32>, texels_per_px: f32) -> vec3<f32> {
    if (texels_per_px > 3.0) {
        // 3x3 bilinear supersampled box (9 taps covering [-1/3, 0, +1/3] pixel footprint) for
        // crisp, alias-free Retina presentation of 24-48 MP photos fitted into the viewport.
        let tap_step = px_uv * (1.0 / 3.0);
        var acc = vec3<f32>(0.0);
        for (var iy: i32 = -1; iy <= 1; iy = iy + 1) {
            for (var ix: i32 = -1; ix <= 1; ix = ix + 1) {
                acc += sample_display_clamped(uv + vec2<f32>(f32(ix), f32(iy)) * tap_step);
            }
        }
        return acc * (1.0 / 9.0);
    } else if (texels_per_px > 1.35) {
        // 2x2 bilinear supersampled box (4 taps covering [-0.25, +0.25] pixel footprint = 16 texels).
        let q = px_uv * 0.25;
        let s00 = sample_display_clamped(uv + vec2<f32>(-q.x, -q.y));
        let s10 = sample_display_clamped(uv + vec2<f32>( q.x, -q.y));
        let s01 = sample_display_clamped(uv + vec2<f32>(-q.x,  q.y));
        let s11 = sample_display_clamped(uv + vec2<f32>( q.x,  q.y));
        return (s00 + s10 + s01 + s11) * 0.25;
    }
    return sample_display_clamped(uv);
}

fn sample_banner_supersampled(uv: vec2<f32>, px_uv: vec2<f32>, texels_per_px: f32) -> vec3<f32> {
    if (texels_per_px > 3.0) {
        let tap_step = px_uv * (1.0 / 3.0);
        var acc = vec3<f32>(0.0);
        for (var iy: i32 = -1; iy <= 1; iy = iy + 1) {
            for (var ix: i32 = -1; ix <= 1; ix = ix + 1) {
                acc += sample_banner_clamped(uv + vec2<f32>(f32(ix), f32(iy)) * tap_step);
            }
        }
        return acc * (1.0 / 9.0);
    } else if (texels_per_px > 1.35) {
        let q = px_uv * 0.25;
        let s00 = sample_banner_clamped(uv + vec2<f32>(-q.x, -q.y));
        let s10 = sample_banner_clamped(uv + vec2<f32>( q.x, -q.y));
        let s01 = sample_banner_clamped(uv + vec2<f32>(-q.x,  q.y));
        let s11 = sample_banner_clamped(uv + vec2<f32>( q.x,  q.y));
        return (s00 + s10 + s01 + s11) * 0.25;
    }
    return sample_banner_clamped(uv);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let surf_aspect = max(u.surface_width, 1.0) / max(u.surface_height, 1.0);
    let banner_h = max(u.banner_height, 0.0);
    let total_h = max(u.image_height + banner_h, 1.0);
    let img_aspect = max(u.image_width, 1.0) / total_h;

    var fit_scale = vec2<f32>(1.0, 1.0);
    if (surf_aspect > img_aspect) {
        fit_scale = vec2<f32>(img_aspect / surf_aspect, 1.0);
    } else {
        fit_scale = vec2<f32>(1.0, surf_aspect / img_aspect);
    }

    let zoom = max(u.zoom, 0.05);
    let centered = (in.uv - vec2<f32>(0.5, 0.5) - vec2<f32>(u.pan_x, u.pan_y)) / (fit_scale * zoom);
    let canvas_uv = centered + vec2<f32>(0.5, 0.5);

    let obsidian_srgb = vec3<f32>(11.0 / 255.0, 12.0 / 255.0, 14.0 / 255.0);
    let in_bounds = canvas_uv.x >= 0.0 && canvas_uv.x <= 1.0 && canvas_uv.y >= 0.0 && canvas_uv.y <= 1.0;

    var color = obsidian_srgb;
    if (in_bounds) {
        let view_size = vec2<f32>(
            max(u.surface_width * fit_scale.x * zoom, 1.0),
            max(u.surface_height * fit_scale.y * zoom, 1.0),
        );
        let texels_per_px = max(u.image_width / view_size.x, total_h / view_size.y);
        let px_uv = vec2<f32>(1.0 / view_size.x, 1.0 / view_size.y);
        let banner_frac = banner_h / total_h;

        if (banner_h > 0.5 && canvas_uv.y < banner_frac) {
            let b_denom = max(banner_frac, 1e-6);
            let b_uv = vec2<f32>(canvas_uv.x, canvas_uv.y / b_denom);
            let b_px_uv = vec2<f32>(px_uv.x, px_uv.y / b_denom);
            color = sample_banner_supersampled(b_uv, b_px_uv, texels_per_px);
        } else {
            let p_denom = max(1.0 - banner_frac, 1e-6);
            let photo_uv = vec2<f32>(canvas_uv.x, (canvas_uv.y - banner_frac) / p_denom);
            let p_px_uv = vec2<f32>(px_uv.x, px_uv.y / p_denom);
            var sampled = sample_display_supersampled(photo_uv, p_px_uv, texels_per_px);
            if (u.convert_p3_to_srgb != 0u) {
                sampled = display_p3_oetf_to_srgb_oetf(sampled);
            }
            color = sampled;
        }
    }

    if (u.surface_is_srgb != 0u) {
        color = srgb_to_linear(color);
    }

    return vec4<f32>(color, 1.0);
}
