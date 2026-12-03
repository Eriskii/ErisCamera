// Pass 3: Vintage-lens veiling glare / highlight halation (1/4-resolution extract + separable Gaussian).

struct GlareUniforms {
    src_width: u32,
    src_height: u32,
    glare_width: u32,
    glare_height: u32,
    threshold: f32,
    knee: f32,
    sigma: f32,
    radius: u32,
};

@group(0) @binding(0) var<uniform> u: GlareUniforms;
@group(0) @binding(1) var in_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn glare_extract_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.glare_width || gid.y >= u.glare_height) {
        return;
    }

    let uv_center = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2<f32>(f32(u.glare_width), f32(u.glare_height));
    let texel = vec2<f32>(1.0 / f32(u.src_width), 1.0 / f32(u.src_height));

    // Anti-aliased 4-tap bilinear box downsample across the 4x4 full-res footprint.
    let s0 = textureSampleLevel(in_tex, linear_sampler, uv_center + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
    let s1 = textureSampleLevel(in_tex, linear_sampler, uv_center + vec2<f32>( texel.x, -texel.y), 0.0).rgb;
    let s2 = textureSampleLevel(in_tex, linear_sampler, uv_center + vec2<f32>(-texel.x,  texel.y), 0.0).rgb;
    let s3 = textureSampleLevel(in_tex, linear_sampler, uv_center + vec2<f32>( texel.x,  texel.y), 0.0).rgb;
    let rgb = max((s0 + s1 + s2 + s3) * 0.25, vec3<f32>(0.0));

    let peak = max(rgb.r, max(rgb.g, rgb.b));
    var glare_rgb: vec3<f32>;
    if (u.threshold <= 1e-4) {
        // Full-scene volumetric subsurface scattering field for turbid media (e.g. melted cheese).
        glare_rgb = max(rgb / (1.0 + 0.04 * peak), vec3<f32>(0.0));
    } else {
        let knee = clamp(u.knee, 1e-4, u.threshold);
        let soft = clamp(peak - u.threshold + knee, 0.0, 2.0 * knee);
        let soft_contrib = (soft * soft) / (4.0 * knee);
        let excess = max(peak - u.threshold, soft_contrib);

        // Soft compression prevents extreme >100.0 HDR spikes from flooding the entire frame.
        let scale = (excess / max(peak, 1e-5)) / (1.0 + 0.04 * peak);
        glare_rgb = max(rgb * scale, vec3<f32>(0.0));
    }

    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(glare_rgb, 1.0));
}

fn blur_separable(gid: vec3<u32>, dir: vec2<f32>) {
    if (gid.x >= u.glare_width || gid.y >= u.glare_height) {
        return;
    }

    let inv_dims = vec2<f32>(1.0 / f32(u.glare_width), 1.0 / f32(u.glare_height));
    let uv0 = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) * inv_dims;
    let r = i32(u.radius);
    let inv_2sigma2 = 0.5 / max(u.sigma * u.sigma, 0.25);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w: f32 = 0.0;

    for (var i = -r; i <= r; i = i + 1) {
        let fi = f32(i);
        let w = exp(-(fi * fi) * inv_2sigma2);
        let uv = clamp(uv0 + dir * fi * inv_dims, vec2<f32>(0.0), vec2<f32>(1.0));
        sum_rgb += textureSampleLevel(in_tex, linear_sampler, uv, 0.0).rgb * w;
        sum_w += w;
    }

    let out_rgb = sum_rgb / max(sum_w, 1e-5);
    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_rgb, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn glare_blur_h_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_separable(gid, vec2<f32>(1.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn glare_blur_v_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_separable(gid, vec2<f32>(0.0, 1.0));
}
