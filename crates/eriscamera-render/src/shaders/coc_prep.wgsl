// Pass 1: Circle-of-Confusion preparation and foreground tile dilation.
//
// Computes per-pixel `(signed_coc_px, defocus_diopters, mapped_depth_m, field_h)` from the
// full-resolution metric depth map and ray-traced PSF atlas metadata, then reduces and dilates
// maximum foreground bokeh reach into a 1/8-resolution tile texture.

struct CocPrepUniforms {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    focus_distance_m: f32,
    depth_scale: f32,
    px_per_mm: f32,
    f_stop_ratio: f32,
    max_bokeh_radius_px: f32,
    dilate_radius_tiles: u32,
    bypass_lens: u32,
    _pad0: u32,
    focus_count: u32,
    field_curvature: f32,
    material_blur_mm: f32,
    native_coc_mm_per_diopter: f32,
    focus_planes: array<vec4<f32>, 4>,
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

struct PsfSliceMeta {
    half_extent_mm: f32,
    transmittance: f32,
    defocus_diopters: f32,
    centroid_offset_mm: f32,
};

@group(0) @binding(0) var<uniform> u: CocPrepUniforms;
@group(0) @binding(1) var<uniform> atlas: PsfAtlasHeader;
@group(0) @binding(2) var<storage, read> slices: array<PsfSliceMeta>;
@group(0) @binding(3) var depth_tex: texture_2d<f32>;
@group(0) @binding(4) var coc_out_tex: texture_storage_2d<rgba32float, write>;

// Bilinearly interpolates ray-traced PSF box half-extent (mm on full-frame sensor) at `(field_h, defocus_d)`.
fn sample_half_extent_mm(field_h: f32, defocus_d: f32) -> f32 {
    let nf = max(atlas.num_fields, 2u);
    let nd = max(atlas.num_defocus, 3u);
    let max_d = max(atlas.max_defocus_diopters, 1e-4);

    let f_pos = clamp(field_h, 0.0, 1.0) * f32(nf - 1u);
    let f0 = u32(floor(f_pos));
    let f1 = min(f0 + 1u, nf - 1u);
    let ft = f_pos - f32(f0);

    let d_abs = abs(defocus_d);
    let d_clamped = clamp(defocus_d, -max_d, max_d);
    let d_norm = d_clamped / max_d;
    let d_pos = (d_norm * 0.5 + 0.5) * f32(nd - 1u);
    let d0 = u32(floor(d_pos));
    let d1 = min(d0 + 1u, nd - 1u);
    let dt = d_pos - f32(d0);

    let e00 = slices[f0 * nd + d0].half_extent_mm;
    let e01 = slices[f0 * nd + d1].half_extent_mm;
    let e10 = slices[f1 * nd + d0].half_extent_mm;
    let e11 = slices[f1 * nd + d1].half_extent_mm;

    let ext_clamped = mix(mix(e00, e01, dt), mix(e10, e11, dt), ft);

    // Linearly continue geometric CoC growth beyond the atlas's symmetric diopter span.
    if (d_abs > max_d) {
        return ext_clamped * (d_abs / max_d);
    }
    return ext_clamped;
}

fn focus_plane_at(idx: u32) -> f32 {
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

@compute @workgroup_size(8, 8, 1)
fn coc_prep_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_depth = clamp(textureLoad(depth_tex, coord, 0).x, 0.05, 500.0);
    let mapped_depth = clamp(raw_depth * u.depth_scale, 0.05, 500.0);

    let center = vec2<f32>(f32(u.width) * 0.5, f32(u.height) * 0.5);
    let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5) - center;
    let half_diag = max(length(center), 1.0);
    let field_h = clamp(length(p) / half_diag, 0.0, 1.0);

    // Signed optical defocus in diopters: < 0 front (closer than focus), 0 focus, > 0 back.
    // Supports up to 16 simultaneous focus planes (selecting minimum |defocus|) + Petzval field curvature.
    let fcount = clamp(u.focus_count, 1u, 16u);
    let curvature_shift = u.field_curvature * 0.45 * field_h * field_h;
    var best_defocus: f32 = 1e9;
    var best_raw_defocus: f32 = 0.0;
    var best_abs: f32 = 1e9;
    for (var i = 0u; i < fcount; i = i + 1u) {
        let fm = focus_plane_at(i);
        let mf = clamp(fm * u.depth_scale, 0.05, 500.0);
        let d_i = (1.0 / mf) - (1.0 / mapped_depth) + curvature_shift;
        let abs_d = abs(d_i);
        if (abs_d < best_abs) {
            best_abs = abs_d;
            best_defocus = d_i;
            best_raw_defocus = (1.0 / clamp(fm, 0.05, 500.0)) - (1.0 / raw_depth);
        }
    }
    var defocus_d = best_defocus;

    var signed_coc_px: f32 = 0.0;
    if (u.bypass_lens == 0u) {
        // Derive a smooth, linear focus-plane ramp from on-axis defocus (where `field_h = 0.0` is
        // focused cleanly and grows monotonically with `|defocus_d|`), plus a thin-lens geometric
        // reference for exotic lenses with large on-axis spherical aberration. Using linear
        // `r_axis_total - r_axis_focus` avoids the `sqrt(t)` derivative singularity near focus
        // caused by linearly interpolating `half_extent_mm` between atlas slices, while capping
        // off-axis scaled extent prevents large off-axis coma/astigmatism from inflating near-focus
        // CoC without ever clamping true out-of-focus corner bokeh to 0.0.
        let r_axis_total = sample_half_extent_mm(0.0, defocus_d) * u.f_stop_ratio;
        let r_axis_focus = sample_half_extent_mm(0.0, 0.0) * u.f_stop_ratio;
        let eff_f = max(atlas.f_stop / max(u.f_stop_ratio, 1e-4), 0.05);
        let r_thin_mm = (atlas.efl_mm * atlas.efl_mm * 0.0005 / eff_f) * abs(defocus_d);
        let r_axis_lin = max(r_axis_total - r_axis_focus, 0.0);
        let r_axis_defocus = max(r_axis_lin, r_thin_mm * 0.85);
        let defocus_ramp = clamp(r_axis_defocus / max(max(r_axis_total, r_axis_defocus), 1e-4), 0.0, 1.0);
        let r_total_mm = sample_half_extent_mm(field_h, defocus_d) * u.f_stop_ratio;
        let r_scaled_mm = min(r_total_mm * defocus_ramp, r_axis_defocus * 1.65);
        var r_defocus_mm = max(r_scaled_mm, r_axis_defocus * 0.45);
        // Quadrature subtraction of the taking camera's native optical blur from EXIF (FNumber +
        // sensor crop factor) so shallow-DOF DSLR/mirrorless photos never double-blur.
        if (u.native_coc_mm_per_diopter > 1e-5) {
            let r_native_mm = u.native_coc_mm_per_diopter * abs(best_raw_defocus);
            r_defocus_mm = sqrt(max(r_defocus_mm * r_defocus_mm - r_native_mm * r_native_mm, 0.0));
        }
        if (u.material_blur_mm > 1e-4) {
            r_defocus_mm = sqrt(r_defocus_mm * r_defocus_mm + u.material_blur_mm * u.material_blur_mm);
            if (abs(defocus_d) < 0.02) {
                defocus_d = 0.02;
            }
        }
        let r_px = min(r_defocus_mm * u.px_per_mm, u.max_bokeh_radius_px);
        signed_coc_px = select(-r_px, r_px, defocus_d >= 0.0);
    }

    textureStore(coc_out_tex, coord, vec4<f32>(signed_coc_px, defocus_d, mapped_depth, field_h));
}

// --- Foreground 1/8-resolution tile reduction & separable dilation ---
// Uses bindings 5 & 6 alongside shared `u` (binding 0) so every module binding is unique.

@group(0) @binding(5) var tile_in_tex: texture_2d<f32>;
@group(0) @binding(6) var tile_out_tex: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8, 1)
fn fg_tile_reduce_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.tile_w || gid.y >= u.tile_h) {
        return;
    }

    let x0 = gid.x * 8u;
    let y0 = gid.y * 8u;
    let x1 = min(x0 + 8u, u.width);
    let y1 = min(y0 + 8u, u.height);

    var max_fg_r: f32 = 0.0;
    var min_fg_depth: f32 = 500.0;
    var min_fg_defocus: f32 = 0.0;
    var max_any_r: f32 = 0.0;

    for (var y = y0; y < y1; y = y + 1u) {
        for (var x = x0; x < x1; x = x + 1u) {
            let c = textureLoad(tile_in_tex, vec2<i32>(i32(x), i32(y)), 0);
            let scoc = c.x;
            max_any_r = max(max_any_r, abs(scoc));
            if (scoc < -0.5) {
                let fg_r = min(-scoc, u.max_bokeh_radius_px);
                if (fg_r > max_fg_r) {
                    max_fg_r = fg_r;
                }
                min_fg_depth = min(min_fg_depth, c.z);
                min_fg_defocus = min(min_fg_defocus, c.y);
            }
        }
    }

    textureStore(
        tile_out_tex,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(max_fg_r, min_fg_depth, min_fg_defocus, max_any_r),
    );
}

@compute @workgroup_size(8, 8, 1)
fn fg_tile_dilate_h_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.tile_w || gid.y >= u.tile_h) {
        return;
    }

    let r = i32(u.dilate_radius_tiles);
    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let max_x = i32(u.tile_w) - 1;

    var best = textureLoad(tile_in_tex, vec2<i32>(cx, cy), 0);

    for (var dx = -r; dx <= r; dx = dx + 1) {
        if (dx == 0) {
            continue;
        }
        let nx = clamp(cx + dx, 0, max_x);
        let n = textureLoad(tile_in_tex, vec2<i32>(nx, cy), 0);
        // Minimum pixel distance between tile cx and neighbor tile nx.
        let tile_gap_px = max(0.0, f32(abs(dx) - 1) * 8.0);
        if (n.x > tile_gap_px) {
            best.x = max(best.x, n.x);
            best.y = min(best.y, n.y);
            best.z = min(best.z, n.z);
        }
        best.w = max(best.w, n.w);
    }

    textureStore(tile_out_tex, vec2<i32>(cx, cy), best);
}

@compute @workgroup_size(8, 8, 1)
fn fg_tile_dilate_v_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.tile_w || gid.y >= u.tile_h) {
        return;
    }

    let r = i32(u.dilate_radius_tiles);
    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let max_y = i32(u.tile_h) - 1;

    var best = textureLoad(tile_in_tex, vec2<i32>(cx, cy), 0);

    for (var dy = -r; dy <= r; dy = dy + 1) {
        if (dy == 0) {
            continue;
        }
        let ny = clamp(cy + dy, 0, max_y);
        let n = textureLoad(tile_in_tex, vec2<i32>(cx, ny), 0);
        let tile_gap_px = max(0.0, f32(abs(dy) - 1) * 8.0);
        if (n.x > tile_gap_px) {
            best.x = max(best.x, n.x);
            best.y = min(best.y, n.y);
            best.z = min(best.z, n.z);
        }
        best.w = max(best.w, n.w);
    }

    textureStore(tile_out_tex, vec2<i32>(cx, cy), best);
}
