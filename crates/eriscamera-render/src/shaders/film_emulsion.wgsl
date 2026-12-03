// Pass 5: Physically-simulated, ray-traced photographic film emulsion pass.
//
// Stage 5a (`film_downsample_main`):
//   2×2 linear-sRGB downsample into a universally filterable Rgba16Float buffer for spatial
//   intra-layer Mie irradiation and 3D Monte-Carlo Fresnel + TIR halation convolution.
//
// Stage 5b (`film_emulsion_main`):
//   1. Convert scene-referred optical linear RGB to Linear sRGB.
//   2. Intra-layer Mie irradiation blur (channel-dependent sigma_R > sigma_G > sigma_B).
//   3. Ray-traced Fresnel + Total Internal Reflection (TIR) halation convolution using the
//      64-bin Monte-Carlo radial PSF (`mm^-2`) scaled physically by `FilmFormat::sensor_width_mm`,
//      applied in linear light BEFORE photochemical H&D curve compression.
//   4. 33^3 log-shaper 3D LUT lookup (7-λ spectral sensitivity + H&D sensitometry + DIR interlayer
//      coupling + Schwarzschild reciprocity + CMY dyes + RA-4 / Noritsu / Frontier / RawNegative).
//   5. Format-scaled physical silver-halide / chromogenic dye-cloud grain (Selwyn/Siedentopf
//      exposure-dependent RMS envelope, tabular vs cubic morphology, monochrome vs CMY coupling).
//   6. Convert back to working gamut (`LinearDisplayP3` / `LinearSrgb`), write full-precision
//      `linear_out_tex`, and write OETF-encoded `display_rgba8_tex` (respecting `SplitCompare`).

struct FilmPassUniforms {
    width: u32,
    height: u32,
    half_w: u32,
    half_h: u32,

    view_mode: u32,        // 0 = Rendered, 3 = SplitCompare
    dst_color_space: u32,  // 0 = LinearSrgb, 1 = LinearDisplayP3
    seed: u32,
    lut_size: u32,

    split_x: f32,
    halation_bins: u32,
    _pad0: u32,
    _pad1: u32,

    // From FilmShaderHeaderUniforms:
    lut_shaper: vec4<f32>,                     // [log2_min, log2_max, mid_gray, lut_size]
    halation_energy_and_radius_mm: vec4<f32>,  // [E_r, E_g, E_b, max_radius_mm]
    irradiation_sigma_and_sensor_mm: vec4<f32>,// [sigma_r_mm, sigma_g_mm, sigma_b_mm, sensor_width_mm]

    // From FilmGrainGpuParams:
    grain_crystal_and_sensor: vec4<f32>,       // [d_norm_r, d_norm_g, d_norm_b, sensor_width_mm]
    grain_amp_and_chroma: vec4<f32>,           // [amp_r, amp_g, amp_b, chroma_coupling]
    grain_env_and_clump: vec4<f32>,            // [midtone_peak, shadow_rolloff, highlight_rolloff, clumping]
    grain_morph_mono_rms_scale: vec4<f32>,     // [morphology_id, is_monochrome, effective_rms, format_scale]
};

@group(0) @binding(0) var<uniform> u: FilmPassUniforms;
@group(0) @binding(1) var linear_in_tex: texture_2d<f32>;
@group(0) @binding(2) var half_in_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var<storage, read> lut_3d: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> halation_profile: array<vec4<f32>>;
@group(0) @binding(6) var linear_out_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var display_rgba8_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var half_out_tex: texture_storage_2d<rgba16float, write>;

fn to_linear_srgb(rgb: vec3<f32>, cs: u32) -> vec3<f32> {
    if (cs == 0u) {
        return max(rgb, vec3<f32>(0.0));
    }
    // Linear Display P3 -> Linear sRGB (D65)
    return max(
        vec3<f32>(
            1.2249401 * rgb.r - 0.2249402 * rgb.g,
            -0.0420569 * rgb.r + 1.0420571 * rgb.g,
            -0.0196376 * rgb.r - 0.0786361 * rgb.g + 1.0982735 * rgb.b,
        ),
        vec3<f32>(0.0),
    );
}

fn from_linear_srgb(rgb: vec3<f32>, cs: u32) -> vec3<f32> {
    if (cs == 0u) {
        return max(rgb, vec3<f32>(0.0));
    }
    // Linear sRGB -> Linear Display P3 (D65)
    return max(
        vec3<f32>(
            0.8224621 * rgb.r + 0.1775380 * rgb.g,
            0.0331942 * rgb.r + 0.9668058 * rgb.g,
            0.0170826 * rgb.r + 0.0723974 * rgb.g + 0.9105200 * rgb.b,
        ),
        vec3<f32>(0.0),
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
    return vec3<f32>(linear_to_srgb_ch(rgb.r), linear_to_srgb_ch(rgb.g), linear_to_srgb_ch(rgb.b));
}

fn tonemap_natural_safety(rgb: vec3<f32>) -> vec3<f32> {
    let knee: f32 = 0.96;
    let span: f32 = 1.0 - knee;
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    if (peak <= knee) {
        return max(rgb, vec3<f32>(0.0));
    }
    let excess = peak - knee;
    let compressed_peak = knee + span * (excess / (excess + span));
    return clamp(rgb * (compressed_peak / peak), vec3<f32>(0.0), vec3<f32>(1.0));
}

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

fn smooth_noise(pos: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(pos));
    let f = fract(pos);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash_2d(i, seed);
    let b = hash_2d(i + vec2<i32>(1, 0), seed);
    let c = hash_2d(i + vec2<i32>(0, 1), seed);
    let d = hash_2d(i + vec2<i32>(1, 1), seed);
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// Samples the 64-bin ray-traced 1D radial halation PSF surface density `P(r)` in `mm^-2`.
fn sample_halation_psf(r_norm: f32) -> vec3<f32> {
    let bins = max(u.halation_bins, 2u);
    let pos = clamp(r_norm, 0.0, 1.0) * f32(bins - 1u);
    let i0 = u32(floor(pos));
    let i1 = min(i0 + 1u, bins - 1u);
    let t = pos - f32(i0);
    return mix(halation_profile[i0].rgb, halation_profile[i1].rgb, t);
}

// Trilinear interpolation of the baked `size^3` photochemical log-shaper 3D LUT.
fn sample_film_lut(lin_srgb: vec3<f32>) -> vec3<f32> {
    let log2_min = u.lut_shaper.x;
    let log2_max = u.lut_shaper.y;
    let mid_gray = max(u.lut_shaper.z, 1e-4);
    let size = max(u.lut_size, 2u);
    let max_idx = f32(size - 1u);
    let inv_span = 1.0 / max(log2_max - log2_min, 1e-4);

    let safe_rgb = max(lin_srgb, vec3<f32>(1e-10));
    let ev = log2(safe_rgb / vec3<f32>(mid_gray));
    let coord = clamp((ev - vec3<f32>(log2_min)) * inv_span, vec3<f32>(0.0), vec3<f32>(1.0)) * max_idx;

    let p0 = vec3<u32>(floor(coord));
    let p1 = min(p0 + vec3<u32>(1u), vec3<u32>(size - 1u));
    let f = coord - vec3<f32>(p0);

    let stride_y = size;
    let stride_z = size * size;

    let c000 = lut_3d[p0.z * stride_z + p0.y * stride_y + p0.x].rgb;
    let c100 = lut_3d[p0.z * stride_z + p0.y * stride_y + p1.x].rgb;
    let c010 = lut_3d[p0.z * stride_z + p1.y * stride_y + p0.x].rgb;
    let c110 = lut_3d[p0.z * stride_z + p1.y * stride_y + p1.x].rgb;
    let c001 = lut_3d[p1.z * stride_z + p0.y * stride_y + p0.x].rgb;
    let c101 = lut_3d[p1.z * stride_z + p0.y * stride_y + p1.x].rgb;
    let c011 = lut_3d[p1.z * stride_z + p1.y * stride_y + p0.x].rgb;
    let c111 = lut_3d[p1.z * stride_z + p1.y * stride_y + p1.x].rgb;

    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);

    let c0 = mix(c00, c10, f.y);
    let c1 = mix(c01, c11, f.y);
    return max(mix(c0, c1, f.z), vec3<f32>(0.0));
}

// Physical Selwyn/Siedentopf exposure-dependent RMS granularity envelope.
fn grain_rms_envelope(luma: f32) -> f32 {
    let peak = clamp(u.grain_env_and_clump.x, 0.08, 0.70);
    let sh_exp = clamp(u.grain_env_and_clump.y, 0.4, 3.0);
    let hi_exp = clamp(u.grain_env_and_clump.z, 0.4, 3.0);
    let l = max(luma, 0.0);
    let ratio = l / (l + peak);
    let bell = clamp(4.0 * ratio * (1.0 - ratio), 0.0, 1.0);
    let exp_v = select(hi_exp, sh_exp, ratio < 0.5);
    return 0.08 + 0.92 * pow(bell, exp_v);
}

// Applies format-scaled physical silver-halide / chromogenic dye-cloud grain in perceptual space.
fn apply_physical_film_grain(lin_srgb: vec3<f32>, pixel_xy: vec2<f32>) -> vec3<f32> {
    let amp_rgb = u.grain_amp_and_chroma.xyz;
    let max_amp = max(amp_rgb.r, max(amp_rgb.g, amp_rgb.b));
    if (max_amp <= 1e-5) {
        return lin_srgb;
    }

    let chroma_coupling = clamp(u.grain_amp_and_chroma.w, 0.0, 1.0);
    let clumping = clamp(u.grain_env_and_clump.w, 0.0, 1.0);
    let is_cubic = u.grain_morph_mono_rms_scale.x > 0.5;
    let is_mono = u.grain_morph_mono_rms_scale.y > 0.5;
    let format_scale = clamp(u.grain_morph_mono_rms_scale.w, 0.25, 3.0);

    // Physical silver-halide / dye-cloud diameter in pixels (`crystal_um / sensor_width_um * long_edge`).
    // Real film grain is crisp high-frequency micro-stipple (0.9..2.6 px) with subtle micro-clumping (2..4 px),
    // never low-frequency cloudy blotches.
    let long_edge = f32(max(u.width, u.height));
    let crystal_px = clamp(u.grain_crystal_and_sensor.xyz * long_edge * 1.65, vec3<f32>(0.90), vec3<f32>(2.80));
    let inv_micro = 1.0 / max(crystal_px.g, 0.90);
    let inv_mid = 1.0 / max(crystal_px.g * 1.75, 1.45);
    let inv_clump = 1.0 / clamp(crystal_px.g * 2.65, 2.0, 4.2);

    // Multi-octave silver-halide grain: crisp micro-crystals dominate, with modest cubic clumping.
    let n_micro = smooth_noise(pixel_xy * inv_micro + vec2<f32>(0.37, 0.71), u.seed + 17u) - 0.5;
    let n_mid = smooth_noise(pixel_xy * inv_mid + vec2<f32>(13.1, 7.7), u.seed + 131u) - 0.5;
    let n_clump = smooth_noise(pixel_xy * inv_clump + vec2<f32>(5.3, 19.4), u.seed + 257u) - 0.5;
    let clump_weight = select(0.14 + 0.10 * clumping, 0.22 + 0.14 * clumping, is_cubic);
    let n_luma = n_micro * 0.78 + n_mid * 0.62 + n_clump * (clump_weight * 0.95);

    let luma = dot(lin_srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let env = grain_rms_envelope(luma);
    // Scale shader delta cleanly into perceptual display amplitude.
    let perceptual_gain = env * (1.28 + 0.16 * clamp(format_scale - 1.0, 0.0, 1.0));

    let srgb_base = linear_to_srgb(tonemap_natural_safety(lin_srgb));
    var delta = vec3<f32>(0.0);
    if (is_mono) {
        let d = n_luma * amp_rgb.g * perceptual_gain;
        delta = vec3<f32>(d, d, d);
    } else {
        // Independent per-emulsion dye-cloud noise at each layer's own crystal size.
        let cr = max(crystal_px.r * 1.35, 1.0);
        let cg = max(crystal_px.g * 1.35, 1.0);
        let cb = max(crystal_px.b * 1.35, 1.0);
        let nr = smooth_noise(pixel_xy / cr + vec2<f32>(29.3, 11.7), u.seed + 401u) - 0.5;
        let ng = smooth_noise(pixel_xy / cg + vec2<f32>(7.1, 41.9), u.seed + 547u) - 0.5;
        let nb = smooth_noise(pixel_xy / cb + vec2<f32>(53.2, 3.8), u.seed + 709u) - 0.5;
        let layer_noise = vec3<f32>(nr, ng, nb) * 1.35;
        let combined = mix(vec3<f32>(n_luma), layer_noise, chroma_coupling);
        delta = combined * amp_rgb * perceptual_gain;
    }

    let grainy_srgb = clamp(srgb_base + delta, vec3<f32>(0.0), vec3<f32>(1.0));
    // Invert back to linear while preserving any super-white HDR headroom above 0.96 cleanly.
    let srgb_to_lin = vec3<f32>(
        select(pow((grainy_srgb.r + 0.055) / 1.055, 2.4), grainy_srgb.r / 12.92, grainy_srgb.r <= 0.04045),
        select(pow((grainy_srgb.g + 0.055) / 1.055, 2.4), grainy_srgb.g / 12.92, grainy_srgb.g <= 0.04045),
        select(pow((grainy_srgb.b + 0.055) / 1.055, 2.4), grainy_srgb.b / 12.92, grainy_srgb.b <= 0.04045),
    );
    let hdr_excess = max(lin_srgb - vec3<f32>(0.96), vec3<f32>(0.0));
    return max(srgb_to_lin + hdr_excess, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn film_downsample_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.half_w || gid.y >= u.half_h) {
        return;
    }

    let x0 = min(gid.x * 2u, u.width - 1u);
    let y0 = min(gid.y * 2u, u.height - 1u);
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);

    let c00 = to_linear_srgb(textureLoad(linear_in_tex, vec2<i32>(i32(x0), i32(y0)), 0).rgb, u.dst_color_space);
    let c10 = to_linear_srgb(textureLoad(linear_in_tex, vec2<i32>(i32(x1), i32(y0)), 0).rgb, u.dst_color_space);
    let c01 = to_linear_srgb(textureLoad(linear_in_tex, vec2<i32>(i32(x0), i32(y1)), 0).rgb, u.dst_color_space);
    let c11 = to_linear_srgb(textureLoad(linear_in_tex, vec2<i32>(i32(x1), i32(y1)), 0).rgb, u.dst_color_space);

    let avg = 0.25 * (c00 + c10 + c01 + c11);
    textureStore(half_out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(avg, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn film_emulsion_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let dims = vec2<f32>(f32(u.width), f32(u.height));
    let pixel_xy = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let uv = pixel_xy / dims;

    let raw_in = max(textureLoad(linear_in_tex, coord, 0).rgb, vec3<f32>(0.0));

    // In SplitCompare mode, leave the left half untouched (original Bypass) and re-draw the divider hairline.
    if (u.view_mode == 3u && uv.x < u.split_x) {
        textureStore(linear_out_tex, coord, vec4<f32>(raw_in, 1.0));
        var srgb_bp = linear_to_srgb(tonemap_natural_safety(raw_in));
        let split_px = clamp(u.split_x, 0.0, 1.0) * f32(u.width);
        let dist_px = abs(pixel_xy.x - split_px);
        if (dist_px < 1.5) {
            let line_alpha = 1.0 - smoothstep(0.6, 1.5, dist_px);
            srgb_bp = mix(srgb_bp, vec3<f32>(0.96, 0.96, 0.96), line_alpha * 0.85);
        }
        textureStore(display_rgba8_tex, coord, vec4<f32>(srgb_bp, 1.0));
        return;
    }

    var lin_srgb = to_linear_srgb(raw_in, u.dst_color_space);

    let sensor_w_mm = max(u.irradiation_sigma_and_sensor_mm.w, 8.0);
    let px_per_mm = f32(max(u.width, u.height)) / sensor_w_mm;
    let inv_dims = vec2<f32>(1.0 / dims.x, 1.0 / dims.y);

    // Stage 1: Subtle per-layer intra-emulsion Mie scattering irradiation (red bottom layer
    // diffuses wider than top blue layer, softening harsh digital acutance organically).
    let irrad_px = u.irradiation_sigma_and_sensor_mm.xyz * px_per_mm;
    if (irrad_px.r > 0.35) {
        let step_r = clamp(irrad_px.r, 0.4, 4.0) * inv_dims;
        let blur_r = 0.25 * (
            textureSampleLevel(half_in_tex, linear_sampler, clamp(uv + vec2<f32>(step_r.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv - vec2<f32>(step_r.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv + vec2<f32>(0.0, step_r.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv - vec2<f32>(0.0, step_r.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r
        );
        let step_g = clamp(irrad_px.g, 0.25, 2.5) * inv_dims;
        let blur_g = 0.25 * (
            textureSampleLevel(half_in_tex, linear_sampler, clamp(uv + vec2<f32>(step_g.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).g
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv - vec2<f32>(step_g.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).g
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv + vec2<f32>(0.0, step_g.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).g
            + textureSampleLevel(half_in_tex, linear_sampler, clamp(uv - vec2<f32>(0.0, step_g.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).g
        );
        let mix_r = clamp((irrad_px.r - 0.35) * 0.16, 0.0, 0.26);
        let mix_g = clamp((irrad_px.g - 0.25) * 0.10, 0.0, 0.14);
        lin_srgb.r = mix(lin_srgb.r, blur_r, mix_r);
        lin_srgb.g = mix(lin_srgb.g, blur_g, mix_g);
    }

    // Stage 2: Ray-traced 3D Monte-Carlo Fresnel + Total Internal Reflection (TIR) Halation!
    // Convolves the scene in linear light BEFORE H&D curve compression using the exact 64-bin
    // radial PSF density `P(r)` (mm^-2) from `eriscamera-film::emulsion::trace_emulsion_psf`.
    let hal_energy = u.halation_energy_and_radius_mm.xyz;
    let total_hal_e = hal_energy.r + hal_energy.g + hal_energy.b;
    let max_rad_mm = u.halation_energy_and_radius_mm.w;
    if (total_hal_e > 1e-4 && max_rad_mm > 1e-3) {
        let two_pi: f32 = 6.283185307;
        let num_rings: u32 = 8u;
        let num_angles: u32 = 12u;
        let dr_mm = max_rad_mm / f32(num_rings);
        let px_jitter = hash_2d(coord, u.seed + 911u) * (two_pi / f32(num_angles));

        var hal_accum = vec3<f32>(0.0);
        var w_accum = vec3<f32>(0.0);

        for (var ri = 0u; ri < num_rings; ri = ri + 1u) {
            let r_norm = (f32(ri) + 0.5) / f32(num_rings);
            let r_mm = r_norm * max_rad_mm;
            let psf_density = sample_halation_psf(r_norm);
            let ring_w = psf_density * (two_pi * r_mm * dr_mm);
            if (ring_w.r + ring_w.g + ring_w.b <= 1e-6) {
                continue;
            }

            let r_px = r_mm * px_per_mm;
            var ring_sum = vec3<f32>(0.0);
            let ring_phase = px_jitter + f32(ri) * 2.3999632; // Golden-angle ring decorrelation
            for (var ai = 0u; ai < num_angles; ai = ai + 1u) {
                let ang = ring_phase + (f32(ai) / f32(num_angles)) * two_pi;
                let offset = vec2<f32>(cos(ang), sin(ang)) * r_px * inv_dims;
                let s_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
                ring_sum += max(textureSampleLevel(half_in_tex, linear_sampler, s_uv, 0.0).rgb, vec3<f32>(0.0));
            }
            let ring_mean = ring_sum * (1.0 / f32(num_angles));
            hal_accum += ring_mean * ring_w;
            w_accum += ring_w;
        }

        // Preserve exact Monte-Carlo integrated halation energy per channel, then normalize by
        // `(1 + E)` (matching lab gray-card white balance so uniform neutrals stay balanced while
        // bright highlights next to shadows emit fiery crimson-orange halation halos!).
        let norm_r = select(0.0, hal_accum.r * (hal_energy.r / w_accum.r), w_accum.r > 1e-6);
        let norm_g = select(0.0, hal_accum.g * (hal_energy.g / w_accum.g), w_accum.g > 1e-6);
        let norm_b = select(0.0, hal_accum.b * (hal_energy.b / w_accum.b), w_accum.b > 1e-6);
        let hal_rgb = vec3<f32>(norm_r, norm_g, norm_b);
        lin_srgb = (lin_srgb + hal_rgb) / (vec3<f32>(1.0) + hal_energy);
    }

    // Stage 3: Full photochemical 3D LUT (7-λ spectral sensitivity, H&D curves, DIR coupling,
    // push/pull, Schwarzschild reciprocity, CMY subtractive dyes, and RA-4 / Noritsu / Frontier).
    var developed_srgb = sample_film_lut(lin_srgb);

    // Stage 4: Format-scaled physical silver-halide / chromogenic dye-cloud grain.
    developed_srgb = apply_physical_film_grain(developed_srgb, pixel_xy);

    // Enforce exact achromatic neutrality for monochrome B&W stocks after grain.
    if (u.grain_morph_mono_rms_scale.y > 0.5) {
        let m = dot(developed_srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        developed_srgb = vec3<f32>(m, m, m);
    }

    let out_linear = from_linear_srgb(developed_srgb, u.dst_color_space);
    textureStore(linear_out_tex, coord, vec4<f32>(out_linear, 1.0));

    var display_srgb = linear_to_srgb(tonemap_natural_safety(out_linear));
    if (u.view_mode == 3u) {
        let split_px = clamp(u.split_x, 0.0, 1.0) * f32(u.width);
        let dist_px = abs(pixel_xy.x - split_px);
        if (dist_px < 1.5) {
            let line_alpha = 1.0 - smoothstep(0.6, 1.5, dist_px);
            display_srgb = mix(display_srgb, vec3<f32>(0.96, 0.96, 0.96), line_alpha * 0.85);
        }
    }
    textureStore(display_rgba8_tex, coord, vec4<f32>(display_srgb, 1.0));
}
