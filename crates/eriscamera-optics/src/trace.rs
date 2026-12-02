//! Exact 3D sequential skew-ray optical tracer with sphere, even-asphere, Snell/TIR,
//! clear-aperture clipping, polygonal iris stop, and distortion analysis.

use crate::field::OpticalField;
use crate::glass::LAMBDA_D_NM;
use crate::prescription::{LensPrescription, ParaxialAnalysis};
use crate::surface::{AsphereTerms, IrisShape, SurfaceKind};

/// 3D optical ray in millimeters with unit direction vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray3 {
    /// Ray origin `(x, y, z)` in millimeters.
    pub origin: [f64; 3],
    /// Normalized ray direction `(dx, dy, dz)`.
    pub dir: [f64; 3],
}

impl Ray3 {
    /// Constructs a ray and normalizes `dir`.
    pub fn new(origin: [f64; 3], dir: [f64; 3]) -> Self {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let inv = if len > 0.0 { 1.0 / len } else { 1.0 };
        Self { origin, dir: [dir[0] * inv, dir[1] * inv, dir[2] * inv] }
    }
}

/// Complete sensor hit produced by `trace_ray`, including full 3D ray trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct RayHit {
    /// Intersection coordinates `(x, y)` on the sensor plane (mm).
    pub sensor_xy: [f64; 2],
    /// Unit exit direction vector in image space after the final optical surface.
    pub exit_dir: [f64; 3],
    /// Sequential 3D intersection vertices from ray start through every surface to the sensor.
    pub path: Vec<[f64; 3]>,
}

/// Zero-allocation ray hit returned by high-throughput PSF ray tracing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastRayHit {
    /// Intersection coordinates `(x, y)` on the sensor plane (mm).
    pub sensor_xy: [f64; 2],
    /// Unit exit direction vector in image space.
    pub exit_dir: [f64; 3],
}

#[derive(Debug, Clone)]
struct PreparedSurface {
    z_vertex: f64,
    thickness_mm: f64,
    kind: SurfaceKind,
    curvature: f64,
    semi_diameter_sq: f64,
    field_group_end: usize,
    field_pool_start: usize,
    field_pool_len: usize,
    field_group_length_mm: f64,
    field_group_semi_sq: f64,
}

/// Precomputed per-wavelength refractive indices and vertex positions for fast multi-million-ray tracing.
#[derive(Debug, Clone)]
pub struct PreparedLens {
    surfaces: Vec<PreparedSurface>,
    field_pool: Vec<OpticalField>,
    iris: IrisShape,
    /// Wavelengths (nm) corresponding to each row of `n_after`.
    wavelengths_nm: Vec<f64>,
    /// `n_after[wl_idx][surface_idx]` = refractive index of the medium following `surface_idx`.
    n_after: Vec<Vec<f64>>,
    stop_idx: usize,
    inf_z_start_mm: f64,
}

impl PreparedLens {
    /// Precomputes surface coordinates and dispersion tables for the given wavelengths (nm).
    pub fn new(lens: &LensPrescription, wavelengths_nm: &[f64]) -> Self {
        let n_surf = lens.surfaces.len();
        let mut surfaces = Vec::with_capacity(n_surf);
        let mut field_pool = Vec::new();
        let mut z = 0.0;
        let mut stop_idx = n_surf / 2;

        for (i, s) in lens.surfaces.iter().enumerate() {
            if matches!(s.kind, SurfaceKind::Stop) {
                stop_idx = i;
            }
            let semi_sq = s.semi_diameter_mm * s.semi_diameter_mm;
            surfaces.push(PreparedSurface {
                z_vertex: z,
                thickness_mm: s.thickness_mm,
                kind: s.kind,
                curvature: s.kind.curvature(),
                semi_diameter_sq: semi_sq,
                field_group_end: i,
                field_pool_start: 0,
                field_pool_len: 0,
                field_group_length_mm: s.thickness_mm,
                field_group_semi_sq: semi_sq,
            });
            z += s.thickness_mm;
        }

        // Precompute co-located open-air field groups (consecutive zero-thickness Field surfaces
        // followed by a Field surface) so `trace_fast` stays 100% zero-allocation.
        for i in 0..n_surf {
            if matches!(surfaces[i].kind, SurfaceKind::Field(_)) {
                let mut j = i;
                while surfaces[j].thickness_mm <= 1e-6
                    && j + 1 < n_surf
                    && matches!(surfaces[j + 1].kind, SurfaceKind::Field(_))
                {
                    j += 1;
                }
                let start = field_pool.len();
                let mut group_len = 0.0_f64;
                let mut min_semi_sq = f64::INFINITY;
                for surf in &surfaces[i..=j] {
                    if let SurfaceKind::Field(f) = surf.kind {
                        field_pool.push(f);
                    }
                    group_len += surf.thickness_mm;
                    min_semi_sq = min_semi_sq.min(surf.semi_diameter_sq);
                }
                surfaces[i].field_group_end = j;
                surfaces[i].field_pool_start = start;
                surfaces[i].field_pool_len = field_pool.len() - start;
                surfaces[i].field_group_length_mm = group_len;
                surfaces[i].field_group_semi_sq = min_semi_sq;
            }
        }

        let mut n_after = Vec::with_capacity(wavelengths_nm.len());
        for &wl in wavelengths_nm {
            let mut row = Vec::with_capacity(n_surf);
            let mut cur_n = 1.0;
            for s in &lens.surfaces {
                match s.kind {
                    SurfaceKind::Stop | SurfaceKind::Field(_) => row.push(cur_n),
                    SurfaceKind::Refract { .. } => {
                        cur_n = s.glass.refractive_index(wl);
                        row.push(cur_n);
                    }
                }
            }
            n_after.push(row);
        }

        let inf_z_start_mm = lens.infinity_ray_z_start_mm();
        Self {
            surfaces,
            field_pool,
            iris: lens.iris,
            wavelengths_nm: wavelengths_nm.to_vec(),
            n_after,
            stop_idx,
            inf_z_start_mm,
        }
    }

    /// Returns the index of the aperture stop surface.
    pub fn stop_index(&self) -> usize {
        self.stop_idx
    }

    /// Safe axial start coordinate (mm) for collimated rays from infinity.
    pub(crate) fn infinity_ray_z_start_mm(&self) -> f64 {
        self.inf_z_start_mm
    }

    /// Traces a ray with zero heap allocations using precomputed dispersion index `wl_idx`.
    #[inline]
    pub fn trace_fast(
        &self,
        ray: Ray3,
        wl_idx: usize,
        stop_radius: f64,
        open_fraction: f64,
        sensor_z_mm: f64,
    ) -> Option<FastRayHit> {
        let n_row = &self.n_after[wl_idx];
        let wavelength_nm = self.wavelengths_nm[wl_idx];
        let mut o = ray.origin;
        let mut d = ray.dir;
        let mut n_prev = 1.0_f64;

        let mut i = 0usize;
        while i < self.surfaces.len() {
            let surf = &self.surfaces[i];
            if d[2] <= 1e-9 {
                return None;
            }
            match surf.kind {
                SurfaceKind::Stop => {
                    let t = (surf.z_vertex - o[2]) / d[2];
                    if i > 0 && t < -1e-6 {
                        return None;
                    }
                    let px = o[0] + t * d[0];
                    let py = o[1] + t * d[1];
                    let r2 = px * px + py * py;
                    if r2 > surf.semi_diameter_sq {
                        return None;
                    }
                    if !self.iris.contains_point(px, py, stop_radius, open_fraction) {
                        return None;
                    }
                    o = [px, py, surf.z_vertex];
                    i += 1;
                }
                SurfaceKind::Field(_) => {
                    let fields = &self.field_pool[surf.field_pool_start..surf.field_pool_start + surf.field_pool_len];
                    let (next_o, next_d) = propagate_optical_field_group(
                        o,
                        d,
                        surf.z_vertex,
                        surf.field_group_length_mm,
                        surf.field_group_semi_sq,
                        fields,
                        wavelength_nm,
                        12,
                        i == 0,
                        true,
                        None,
                    )?;
                    o = next_o;
                    d = next_d;
                    i = surf.field_group_end + 1;
                }
                SurfaceKind::Refract { asphere, .. } => {
                    let (hit_p, normal, t) = intersect_refract_surface(o, d, surf.z_vertex, surf.curvature, asphere)?;
                    if i > 0 && t < -1e-6 {
                        return None;
                    }
                    let r2 = hit_p[0] * hit_p[0] + hit_p[1] * hit_p[1];
                    if r2 > surf.semi_diameter_sq {
                        return None;
                    }
                    let n_next = n_row[i];
                    if (n_prev - n_next).abs() > 1e-12 {
                        d = refract_snell(d, normal, n_prev / n_next)?;
                    }
                    o = hit_p;
                    n_prev = n_next;
                    i += 1;
                }
            }
        }

        if d[2] <= 1e-9 {
            return None;
        }
        let t_sensor = (sensor_z_mm - o[2]) / d[2];
        let sx = o[0] + t_sensor * d[0];
        let sy = o[1] + t_sensor * d[1];
        Some(FastRayHit { sensor_xy: [sx, sy], exit_dir: d })
    }

    /// Traces a ray only up to the aperture stop surface (ignoring stop clipping) and returns
    /// its `(x, y)` intersection at the stop plane. Used for exact chief-ray aiming.
    pub fn trace_to_stop_unclipped(&self, ray: Ray3, wl_idx: usize) -> Option<[f64; 2]> {
        if self.stop_idx >= self.surfaces.len() {
            return None;
        }
        let z_stop = self.surfaces[self.stop_idx].z_vertex;
        self.trace_unclipped_range(0, self.stop_idx, 1.0, ray, wl_idx, z_stop).map(|h| h.sensor_xy)
    }

    /// Traces a ray unclipped through surfaces `start_idx..end_idx`, starting in medium `n_init`,
    /// and projects linearly to the axial reference plane `z_ref_mm`. Used for exact finite-difference
    /// paraxial ABCD matrix analysis and chief-ray aiming.
    pub(crate) fn trace_unclipped_range(
        &self,
        start_idx: usize,
        end_idx: usize,
        n_init: f64,
        ray: Ray3,
        wl_idx: usize,
        z_ref_mm: f64,
    ) -> Option<FastRayHit> {
        let n_row = &self.n_after[wl_idx];
        let wavelength_nm = self.wavelengths_nm[wl_idx];
        let limit = end_idx.min(self.surfaces.len());
        let mut o = ray.origin;
        let mut d = ray.dir;
        let mut n_prev = n_init;

        let mut i = start_idx;
        while i < limit {
            let surf = &self.surfaces[i];
            if d[2] <= 1e-9 {
                return None;
            }
            match surf.kind {
                SurfaceKind::Stop => {
                    let t = (surf.z_vertex - o[2]) / d[2];
                    o = [o[0] + t * d[0], o[1] + t * d[1], surf.z_vertex];
                    i += 1;
                }
                SurfaceKind::Field(_) => {
                    let (fields, group_len, next_i) = if surf.field_group_end < limit {
                        (
                            &self.field_pool[surf.field_pool_start..surf.field_pool_start + surf.field_pool_len],
                            surf.field_group_length_mm,
                            surf.field_group_end + 1,
                        )
                    } else {
                        let sub_len = limit - i;
                        let len_mm: f64 = self.surfaces[i..limit].iter().map(|s| s.thickness_mm).sum();
                        (&self.field_pool[surf.field_pool_start..surf.field_pool_start + sub_len], len_mm, limit)
                    };
                    let (next_o, next_d) = propagate_optical_field_group(
                        o,
                        d,
                        surf.z_vertex,
                        group_len,
                        surf.field_group_semi_sq,
                        fields,
                        wavelength_nm,
                        12,
                        true,
                        false,
                        None,
                    )?;
                    o = next_o;
                    d = next_d;
                    i = next_i;
                }
                SurfaceKind::Refract { asphere, .. } => {
                    let (hit_p, normal, _) = intersect_refract_surface(o, d, surf.z_vertex, surf.curvature, asphere)?;
                    let n_next = n_row[i];
                    if (n_prev - n_next).abs() > 1e-12 {
                        d = refract_snell(d, normal, n_prev / n_next)?;
                    }
                    o = hit_p;
                    n_prev = n_next;
                    i += 1;
                }
            }
        }

        if d[2] <= 1e-9 {
            return None;
        }
        let t_ref = (z_ref_mm - o[2]) / d[2];
        let sx = o[0] + t_ref * d[0];
        let sy = o[1] + t_ref * d[1];
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        Some(FastRayHit { sensor_xy: [sx, sy], exit_dir: d })
    }
}

/// Exact Feder sphere/flat intersection or Newton-Raphson even-asphere intersection.
/// Returns `(intersection_point, outward_unit_normal_toward_-z, ray_t)`.
#[inline]
fn intersect_refract_surface(
    o: [f64; 3],
    d: [f64; 3],
    z_vertex: f64,
    c: f64,
    asphere: Option<AsphereTerms>,
) -> Option<([f64; 3], [f64; 3], f64)> {
    // 1. Shift ray to the vertex tangent plane z = z_vertex.
    let t0 = (z_vertex - o[2]) / d[2];
    let x0 = o[0] + t0 * d[0];
    let y0 = o[1] + t0 * d[1];

    // Pure flat surface without asphere.
    let has_asphere = asphere.is_some_and(|a| !a.is_spherical());
    if c == 0.0 && !has_asphere {
        return Some(([x0, y0, z_vertex], [0.0, 0.0, -1.0], t0));
    }

    // 2. Exact Feder spherical solution: c*s^2 - 2*G*s + F = 0.
    let r0_sq = x0 * x0 + y0 * y0;
    let f = c * r0_sq;
    let g = d[2] - c * (x0 * d[0] + y0 * d[1]);
    let disc = g * g - c * f;

    let mut s = if disc >= 0.0 {
        let sqrt_disc = disc.sqrt();
        if g >= 0.0 {
            let denom = g + sqrt_disc;
            if denom.abs() > 1e-12 {
                f / denom
            } else if has_asphere {
                0.0
            } else {
                return None;
            }
        } else if c.abs() > 1e-12 {
            (g - sqrt_disc) / c
        } else if has_asphere {
            0.0
        } else {
            return None;
        }
    } else if has_asphere {
        // Initialize from asphere sag at vertex tangent plane when base sphere has no real root (e.g. steep hyperboloid).
        let terms = asphere.unwrap();
        let rad = 1.0 - (1.0 + terms.conic) * c * c * r0_sq;
        if rad > 1e-10 {
            let r4 = r0_sq * r0_sq;
            let r6 = r4 * r0_sq;
            let r8 = r4 * r4;
            let r10 = r8 * r0_sq;
            let sag0 =
                (c * r0_sq) / (1.0 + rad.sqrt()) + terms.a4 * r4 + terms.a6 * r6 + terms.a8 * r8 + terms.a10 * r10;
            sag0 / d[2]
        } else {
            0.0
        }
    } else {
        return None;
    };

    if !has_asphere {
        let px = x0 + s * d[0];
        let py = y0 + s * d[1];
        let zeta = s * d[2];
        // Reject intersections past the hemisphere equator.
        if 1.0 - c * zeta <= 1e-9 {
            return None;
        }
        let normal = [c * px, c * py, c * zeta - 1.0];
        return Some(([px, py, z_vertex + zeta], normal, t0 + s));
    }

    // 3. Even-asphere Newton-Raphson refinement initialized from base sphere.
    let terms = asphere.unwrap();
    let k = terms.conic;

    for _ in 0..20 {
        let px = x0 + s * d[0];
        let py = y0 + s * d[1];
        let zeta = s * d[2];
        let r2 = px * px + py * py;
        let rad = 1.0 - (1.0 + k) * c * c * r2;
        if rad <= 1e-10 {
            return None;
        }
        let sqrt_rad = rad.sqrt();
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let r10 = r8 * r2;
        let sag = (c * r2) / (1.0 + sqrt_rad) + terms.a4 * r4 + terms.a6 * r6 + terms.a8 * r8 + terms.a10 * r10;
        let err = zeta - sag;
        if err.abs() < 1e-12 {
            let slope_over_r =
                c / sqrt_rad + 4.0 * terms.a4 * r2 + 6.0 * terms.a6 * r4 + 8.0 * terms.a8 * r6 + 10.0 * terms.a10 * r8;
            let nx = slope_over_r * px;
            let ny = slope_over_r * py;
            let nz = -1.0;
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            return Some(([px, py, z_vertex + zeta], [nx * inv_len, ny * inv_len, nz * inv_len], t0 + s));
        }

        let slope_over_r =
            c / sqrt_rad + 4.0 * terms.a4 * r2 + 6.0 * terms.a6 * r4 + 8.0 * terms.a8 * r6 + 10.0 * terms.a10 * r8;
        let df_ds = d[2] - slope_over_r * (px * d[0] + py * d[1]);
        if df_ds.abs() < 1e-12 {
            return None;
        }
        s -= err / df_ds;
    }

    // Final convergence check after max iterations.
    let px = x0 + s * d[0];
    let py = y0 + s * d[1];
    let zeta = s * d[2];
    let r2 = px * px + py * py;
    let rad = 1.0 - (1.0 + k) * c * c * r2;
    if rad <= 1e-10 {
        return None;
    }
    let sqrt_rad = rad.sqrt();
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let r10 = r8 * r2;
    let sag = (c * r2) / (1.0 + sqrt_rad) + terms.a4 * r4 + terms.a6 * r6 + terms.a8 * r8 + terms.a10 * r10;
    if (zeta - sag).abs() > 1e-7 {
        return None;
    }
    let slope_over_r =
        c / sqrt_rad + 4.0 * terms.a4 * r2 + 6.0 * terms.a6 * r4 + 8.0 * terms.a8 * r6 + 10.0 * terms.a10 * r8;
    let nx = slope_over_r * px;
    let ny = slope_over_r * py;
    let nz = -1.0;
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
    Some(([px, py, z_vertex + zeta], [nx * inv_len, ny * inv_len, nz * inv_len], t0 + s))
}

/// 4th-order Runge-Kutta (RK4) ray propagation through one or more co-located open-air continuous
/// optical force fields spanning `[z_start, z_start + length_mm]`.
///
/// Integrates the exact non-paraxial Fermat / eikonal ODE:
/// `d(ux, uy)/dz = (1 + ux^2 + uy^2) * sum_k accel_k(x, y, wl)`.
/// When `length_mm <= 1e-6`, applies the superposed thin-slab impulse kick at `z_start`.
/// Rejects rays that exit the clear aperture or get captured/backscattered (`ux^2 + uy^2 > 16.0`).
#[allow(clippy::too_many_arguments)]
fn propagate_optical_field_group(
    o: [f64; 3],
    d: [f64; 3],
    z_start: f64,
    length_mm: f64,
    semi_diameter_sq: f64,
    fields: &[OpticalField],
    wavelength_nm: f64,
    steps: usize,
    allow_backward_entry: bool,
    check_aperture: bool,
    mut path_out: Option<&mut Vec<[f64; 3]>>,
) -> Option<([f64; 3], [f64; 3])> {
    if d[2] <= 1e-9 {
        return None;
    }
    let t = (z_start - o[2]) / d[2];
    if !allow_backward_entry && t < -1e-6 {
        return None;
    }

    let mut x = o[0] + t * d[0];
    let mut y = o[1] + t * d[1];
    let mut z = z_start;
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if check_aperture && x * x + y * y > semi_diameter_sq {
        return None;
    }
    if let Some(path) = path_out.as_deref_mut() {
        path.push([x, y, z]);
    }

    let mut ux = d[0] / d[2];
    let mut uy = d[1] / d[2];
    if !ux.is_finite() || !uy.is_finite() {
        return None;
    }

    let eval_eikonal_accel = |px: f64, py: f64, sux: f64, suy: f64| -> [f64; 2] {
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for field in fields {
            let [fx, fy] = field.accel_xy(px, py, wavelength_nm);
            ax += fx;
            ay += fy;
        }
        let fermat_factor = 1.0 + sux * sux + suy * suy;
        [fermat_factor * ax, fermat_factor * ay]
    };

    if length_mm <= 1e-6 {
        let [ax, ay] = eval_eikonal_accel(x, y, ux, uy);
        ux += ax;
        uy += ay;
    } else {
        let n_steps = steps.max(1);
        let h = length_mm / n_steps as f64;
        for step in 0..n_steps {
            let [k1_ux, k1_uy] = eval_eikonal_accel(x, y, ux, uy);
            let (k1_x, k1_y) = (ux, uy);

            let x2 = x + 0.5 * h * k1_x;
            let y2 = y + 0.5 * h * k1_y;
            let ux2 = ux + 0.5 * h * k1_ux;
            let uy2 = uy + 0.5 * h * k1_uy;
            let [k2_ux, k2_uy] = eval_eikonal_accel(x2, y2, ux2, uy2);
            let (k2_x, k2_y) = (ux2, uy2);

            let x3 = x + 0.5 * h * k2_x;
            let y3 = y + 0.5 * h * k2_y;
            let ux3 = ux + 0.5 * h * k2_ux;
            let uy3 = uy + 0.5 * h * k2_uy;
            let [k3_ux, k3_uy] = eval_eikonal_accel(x3, y3, ux3, uy3);
            let (k3_x, k3_y) = (ux3, uy3);

            let x4 = x + h * k3_x;
            let y4 = y + h * k3_y;
            let ux4 = ux + h * k3_ux;
            let uy4 = uy + h * k3_uy;
            let [k4_ux, k4_uy] = eval_eikonal_accel(x4, y4, ux4, uy4);
            let (k4_x, k4_y) = (ux4, uy4);

            x += (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
            y += (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y);
            ux += (h / 6.0) * (k1_ux + 2.0 * k2_ux + 2.0 * k3_ux + k4_ux);
            uy += (h / 6.0) * (k1_uy + 2.0 * k2_uy + 2.0 * k3_uy + k4_uy);
            z = if step + 1 == n_steps { z_start + length_mm } else { z_start + (step + 1) as f64 * h };

            if !x.is_finite() || !y.is_finite() || !ux.is_finite() || !uy.is_finite() {
                return None;
            }
            if ux * ux + uy * uy > 16.0 {
                return None;
            }
            if check_aperture && x * x + y * y > semi_diameter_sq {
                return None;
            }
            if let Some(path) = path_out.as_deref_mut() {
                path.push([x, y, z]);
            }
        }
    }

    let slope_sq = ux * ux + uy * uy;
    if !slope_sq.is_finite() || slope_sq > 16.0 {
        return None;
    }
    let inv_len = 1.0 / (slope_sq + 1.0).sqrt();
    Some(([x, y, z], [ux * inv_len, uy * inv_len, inv_len]))
}

/// Exact 3D vector Snell's law refraction supporting signed refractive indices (`eta = n_prev / n_next`
/// may be negative when crossing into or out of a Veselago negative-index metamaterial).
/// Returns `None` on total internal reflection (TIR) or backward-propagating exit rays.
#[inline]
fn refract_snell(d: [f64; 3], mut n: [f64; 3], eta: f64) -> Option<[f64; 3]> {
    if !eta.is_finite() || eta.abs() < 1e-12 {
        return None;
    }
    let mut cos_i = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    if cos_i < 0.0 {
        n = [-n[0], -n[1], -n[2]];
        cos_i = -cos_i;
    }
    let sin_t2 = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
    if sin_t2 >= 1.0 {
        return None; // Total internal reflection
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let factor = eta * cos_i - cos_t;
    let rx = eta * d[0] + factor * n[0];
    let ry = eta * d[1] + factor * n[1];
    let rz = eta * d[2] + factor * n[2];
    let len = (rx * rx + ry * ry + rz * rz).sqrt();
    if !len.is_finite() || len <= 1e-12 || rz <= 1e-6 {
        return None;
    }
    Some([rx / len, ry / len, rz / len])
}

/// Traces a single 3D ray sequentially through `lens` at `wavelength_nm`, enforcing clear-aperture
/// clipping at every surface and polygonal iris clipping at the stop, and returns the sensor hit
/// along with the full 3D ray path (for optical cross-section rendering and diagnostics).
pub fn trace_ray(
    lens: &LensPrescription,
    ray: Ray3,
    wavelength_nm: f64,
    stop_radius: f64,
    open_fraction: f64,
    sensor_z_mm: f64,
) -> Option<RayHit> {
    let mut path = Vec::with_capacity(lens.surfaces.len() + 2);
    path.push(ray.origin);

    let mut o = ray.origin;
    let mut d = ray.dir;
    let mut n_prev = 1.0_f64;
    let mut z_vertex = 0.0_f64;

    let mut i = 0usize;
    let n_surf = lens.surfaces.len();
    while i < n_surf {
        let surf = &lens.surfaces[i];
        if d[2] <= 1e-9 {
            return None;
        }
        match surf.kind {
            SurfaceKind::Stop => {
                let t = (z_vertex - o[2]) / d[2];
                if i > 0 && t < -1e-6 {
                    return None;
                }
                let px = o[0] + t * d[0];
                let py = o[1] + t * d[1];
                let r2 = px * px + py * py;
                if r2 > surf.semi_diameter_mm * surf.semi_diameter_mm {
                    return None;
                }
                if !lens.iris.contains_point(px, py, stop_radius, open_fraction) {
                    return None;
                }
                o = [px, py, z_vertex];
                path.push(o);
                z_vertex += surf.thickness_mm;
                i += 1;
            }
            SurfaceKind::Field(_) => {
                let mut j = i;
                while lens.surfaces[j].thickness_mm <= 1e-6
                    && j + 1 < n_surf
                    && matches!(lens.surfaces[j + 1].kind, SurfaceKind::Field(_))
                {
                    j += 1;
                }
                let mut fields = Vec::with_capacity(j - i + 1);
                let mut group_len = 0.0_f64;
                let mut min_semi_sq = f64::INFINITY;
                for s in &lens.surfaces[i..=j] {
                    if let SurfaceKind::Field(f) = s.kind {
                        fields.push(f);
                    }
                    group_len += s.thickness_mm;
                    min_semi_sq = min_semi_sq.min(s.semi_diameter_mm * s.semi_diameter_mm);
                }
                let (next_o, next_d) = propagate_optical_field_group(
                    o,
                    d,
                    z_vertex,
                    group_len,
                    min_semi_sq,
                    &fields,
                    wavelength_nm,
                    24,
                    i == 0,
                    true,
                    Some(&mut path),
                )?;
                o = next_o;
                d = next_d;
                z_vertex += group_len;
                i = j + 1;
            }
            SurfaceKind::Refract { asphere, .. } => {
                let c = surf.kind.curvature();
                let (hit_p, normal, t) = intersect_refract_surface(o, d, z_vertex, c, asphere)?;
                if i > 0 && t < -1e-6 {
                    return None;
                }
                let r2 = hit_p[0] * hit_p[0] + hit_p[1] * hit_p[1];
                if r2 > surf.semi_diameter_mm * surf.semi_diameter_mm {
                    return None;
                }
                let n_next = surf.glass.refractive_index(wavelength_nm);
                if (n_prev - n_next).abs() > 1e-12 {
                    d = refract_snell(d, normal, n_prev / n_next)?;
                }
                o = hit_p;
                path.push(o);
                n_prev = n_next;
                z_vertex += surf.thickness_mm;
                i += 1;
            }
        }
    }

    if d[2] <= 1e-9 {
        return None;
    }
    let t_sensor = (sensor_z_mm - o[2]) / d[2];
    let sx = o[0] + t_sensor * d[0];
    let sy = o[1] + t_sensor * d[1];
    path.push([sx, sy, sensor_z_mm]);

    Some(RayHit { sensor_xy: [sx, sy], exit_dir: d, path })
}

/// Computes the exact aim offset `y_ep` on the entrance pupil plane `z = paraxial.entrance_pupil_z_mm`
/// so that the chief ray at `field_tan = tan(theta)` (imaging toward `+y` on the sensor) passes
/// through the center `(0, 0)` of the aperture stop at `wl_idx`.
pub fn find_chief_ray_ep_y(
    prep: &PreparedLens,
    paraxial: &ParaxialAnalysis,
    object_distance_m: f64,
    field_tan: f64,
    wl_idx: usize,
) -> f64 {
    if field_tan.abs() < 1e-10 {
        return 0.0;
    }
    let is_inf = !object_distance_m.is_finite() || object_distance_m > 1e5;
    let z_start = prep.infinity_ray_z_start_mm();
    let make_ray = |y_aim: f64| -> Ray3 {
        if is_inf {
            let dir = [0.0, field_tan, 1.0];
            let y_start = y_aim + field_tan * (z_start - paraxial.entrance_pupil_z_mm);
            Ray3::new([0.0, y_start, z_start], dir)
        } else {
            let d_mm = object_distance_m * 1000.0;
            let obj_z = paraxial.entrance_pupil_z_mm - d_mm;
            let obj_y = -d_mm * field_tan;
            Ray3::new([0.0, obj_y, obj_z], [0.0, y_aim - obj_y, d_mm])
        }
    };

    // Secant iteration starting at paraxial EP center y_aim = 0.0.
    let mut y0 = 0.0_f64;
    let Some(s0) = prep.trace_to_stop_unclipped(make_ray(y0), wl_idx) else {
        return 0.0;
    };
    let mut f0 = s0[1];
    if f0.abs() < 1e-6 {
        return y0;
    }
    let mut y1 = y0 - 0.5 * f0;
    for _ in 0..8 {
        let Some(s1) = prep.trace_to_stop_unclipped(make_ray(y1), wl_idx) else {
            return y0;
        };
        let f1 = s1[1];
        if f1.abs() < 1e-6 {
            return y1;
        }
        let denom = f1 - f0;
        if denom.abs() < 1e-12 {
            return y1;
        }
        let y2 = (y1 - f1 * (y1 - y0) / denom)
            .clamp(-paraxial.entrance_pupil_radius_mm * 1.5, paraxial.entrance_pupil_radius_mm * 1.5);
        y0 = y1;
        f0 = f1;
        y1 = y2;
    }
    y1
}

/// Computes the radial distortion curve `(r_actual - r_paraxial) / r_paraxial` across `num_samples`
/// uniformly spaced normalized field heights `h` in `[0.0, 1.0]` at the d-line (587.56 nm).
///
/// Positive values indicate pincushion distortion; negative values indicate barrel distortion.
pub fn distortion_curve(lens: &LensPrescription, focus_distance_m: f64, num_samples: usize) -> Vec<f32> {
    if num_samples == 0 {
        return Vec::new();
    }
    if num_samples == 1 {
        return vec![0.0];
    }

    let p = lens.analyze_paraxial();
    let sensor_z = lens.sensor_z_mm(focus_distance_m);
    let prep = PreparedLens::new(lens, &[LAMBDA_D_NM]);
    let stop_r = p.stop_radius_full_mm;
    let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;

    let z_start = prep.infinity_ray_z_start_mm();
    let trace_chief = |field_h: f64| -> Option<f64> {
        let field_tan = (field_h * lens.sensor_half_diag_mm) / p.efl_mm;
        let y_aim = find_chief_ray_ep_y(&prep, &p, focus_distance_m, field_tan, 0);
        let ray = if is_inf {
            let y_start = y_aim + field_tan * (z_start - p.entrance_pupil_z_mm);
            Ray3::new([0.0, y_start, z_start], [0.0, field_tan, 1.0])
        } else {
            let d_mm = focus_distance_m * 1000.0;
            let obj_z = p.entrance_pupil_z_mm - d_mm;
            let obj_y = -d_mm * field_tan;
            Ray3::new([0.0, obj_y, obj_z], [0.0, y_aim - obj_y, d_mm])
        };
        prep.trace_fast(ray, 0, stop_r, 1.0, sensor_z).map(|h| h.sensor_xy[1])
    };

    // Establish exact paraxial linear magnification at tiny field h_eps = 0.002.
    let h_eps = 0.002;
    let paraxial_scale = trace_chief(h_eps).map_or(lens.sensor_half_diag_mm, |y| y / h_eps);

    let mut out = Vec::with_capacity(num_samples);
    for i in 0..num_samples {
        let h = i as f64 / (num_samples - 1) as f64;
        if i == 0 {
            out.push(0.0);
            continue;
        }
        let r_paraxial = paraxial_scale * h;
        if let Some(r_actual) = trace_chief(h)
            && r_paraxial.abs() > 1e-6
        {
            let dist = ((r_actual - r_paraxial) / r_paraxial).clamp(-0.95, 0.95);
            out.push(dist as f32);
        } else {
            out.push(*out.last().unwrap_or(&0.0));
        }
    }
    out
}

/// Computes the 3D on-axis geometric RMS spot radius (mm) at `f_stop`, `focus_distance_m`, and `wavelength_nm`,
/// averaged across equal-area zones along 4 azimuths (`0°`, `45°`, `90°`, `135°`) so both axisymmetric
/// glass lenses and non-axisymmetric 3D field/black-hole lenses are measured accurately.
pub fn on_axis_rms_spot_mm(lens: &LensPrescription, f_stop: f64, focus_distance_m: f64, wavelength_nm: f64) -> f64 {
    let p = lens.analyze_paraxial();
    let sensor_z = lens.sensor_z_mm_at_fstop(focus_distance_m, f_stop);
    let prep = PreparedLens::new(lens, &[wavelength_nm]);
    let ap = lens.aperture_trace_params(&p, f_stop);
    let is_inf = !focus_distance_m.is_finite() || focus_distance_m > 1e5;
    let obj_z = if is_inf { 0.0 } else { p.entrance_pupil_z_mm - focus_distance_m * 1000.0 };
    let z_start = prep.infinity_ray_z_start_mm();

    const AZIMUTHS: [(f64, f64); 4] = [
        (1.0, 0.0),
        (std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2),
        (0.0, 1.0),
        (-std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2),
    ];

    let zones = 48usize;
    let mut sum_r2 = 0.0_f64;
    let mut count = 0usize;
    for k in 0..zones {
        let frac = ((k as f64 + 0.5) / zones as f64).sqrt();
        let r_ep = frac * ap.trace_r_ep * 0.995;
        for &(ca, sa) in &AZIMUTHS {
            let x_ep = r_ep * ca;
            let y_ep = r_ep * sa;
            let ray = if is_inf {
                Ray3::new([x_ep, y_ep, z_start], [0.0, 0.0, 1.0])
            } else {
                Ray3::new([0.0, 0.0, obj_z], [x_ep, y_ep, p.entrance_pupil_z_mm - obj_z])
            };
            if let Some(hit) = prep.trace_fast(ray, 0, ap.stop_radius, ap.open_fraction, sensor_z) {
                sum_r2 += hit.sensor_xy[0] * hit.sensor_xy[0] + hit.sensor_xy[1] * hit.sensor_xy[1];
                count += 1;
            }
        }
    }
    if count == 0 { f64::INFINITY } else { (sum_r2 / count as f64).sqrt() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_index_metamaterial_exhibits_exact_veselago_refraction_and_tir() {
        // Incident ray in air (+1.0) at 30 deg toward +y hitting flat metamaterial (n = -1.5, normal -z).
        let d_in = [0.0, 0.5, (0.75_f64).sqrt()];
        let normal = [0.0, 0.0, -1.0];
        let eta_in = 1.0 / (-1.5);
        let d_meta = refract_snell(d_in, normal, eta_in).expect("must refract into n=-1.5");

        // Veselago negative refraction: transverse component flips sign (same side of normal!) while rz > 0.
        assert!((d_meta[1] - (-1.0 / 3.0)).abs() < 1e-12, "expected -1/3, got {}", d_meta[1]);
        assert!(d_meta[2] > 0.9, "must propagate forward along +z, got {}", d_meta[2]);
        let len = (d_meta[0] * d_meta[0] + d_meta[1] * d_meta[1] + d_meta[2] * d_meta[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-12);

        // Exiting back into air (eta = -1.5 / 1.0) restores the exact original ray direction!
        let d_out = refract_snell(d_meta, normal, -1.5).expect("must exit cleanly back to air");
        assert!((d_out[1] - d_in[1]).abs() < 1e-12);
        assert!((d_out[2] - d_in[2]).abs() < 1e-12);

        // Steep angle inside n=-1.5 exceeding critical angle arcsin(1/1.5) triggers TIR -> None.
        let d_steep = [0.0, 0.8, 0.6];
        assert!(refract_snell(d_steep, normal, -1.5).is_none());
    }
}
