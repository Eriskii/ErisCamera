//! `.erislens` JSON import/export for custom and experimental optical lab prescriptions.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::OpticsError;
use crate::prescription::{FULL_FRAME_HALF_DIAG_MM, LensPrescription};
use crate::surface::SurfaceKind;

/// Current `.erislens` JSON envelope schema version.
pub const ERISLENS_SCHEMA_VERSION: u32 = 1;

/// Versioned `.erislens` JSON file envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErisLensFile {
    /// Format schema version (`ERISLENS_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Full optical lens prescription.
    pub lens: LensPrescription,
}

impl LensPrescription {
    /// Serializes this lens prescription to a pretty-printed versioned `.erislens` JSON string.
    pub fn to_erislens_json(&self) -> Result<String, OpticsError> {
        let mut sanitized = self.clone();
        sanitize_prescription(&mut sanitized);
        let file = ErisLensFile { schema_version: ERISLENS_SCHEMA_VERSION, lens: sanitized };
        serde_json::to_string_pretty(&file).map_err(|e| OpticsError::Json(e.to_string()))
    }

    /// Parses a `LensPrescription` from `.erislens` JSON text.
    ///
    /// Accepts both the versioned [`ErisLensFile`] envelope and a bare [`LensPrescription`] JSON
    /// object. Validates non-empty `id` and name, sanitizes any non-finite floats, and refreshes
    /// `elements` / `groups` counts via [`LensPrescription::recompute_element_counts`].
    pub fn from_erislens_json(json: &str) -> Result<Self, OpticsError> {
        let val: serde_json::Value = serde_json::from_str(json).map_err(|e| OpticsError::Json(e.to_string()))?;

        let mut lens = if val.get("lens").is_some() {
            let file: ErisLensFile = serde_json::from_value(val).map_err(|e| OpticsError::Json(e.to_string()))?;
            if file.schema_version == 0 || file.schema_version > ERISLENS_SCHEMA_VERSION {
                return Err(OpticsError::InvalidConfig(format!(
                    "unsupported .erislens schema version {} (max supported: {ERISLENS_SCHEMA_VERSION})",
                    file.schema_version
                )));
            }
            file.lens
        } else {
            serde_json::from_value::<Self>(val).map_err(|e| OpticsError::Json(e.to_string()))?
        };

        if lens.id.trim().is_empty() {
            return Err(OpticsError::InvalidConfig("lens prescription id must not be empty".to_string()));
        }
        if lens.full_name.trim().is_empty() && lens.short_name.trim().is_empty() {
            return Err(OpticsError::InvalidConfig("lens prescription name must not be empty".to_string()));
        }
        if lens.full_name.trim().is_empty() {
            lens.full_name = lens.short_name.clone();
        }
        if lens.short_name.trim().is_empty() {
            lens.short_name = lens.full_name.clone();
        }

        sanitize_prescription(&mut lens);
        lens.recompute_element_counts();
        Ok(lens)
    }

    /// Writes this lens prescription as `.erislens` JSON to `path`.
    pub fn save_erislens(&self, path: &Path) -> Result<(), OpticsError> {
        let json = self.to_erislens_json()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, json)?;
        Ok(())
    }

    /// Loads and validates a `LensPrescription` from a `.erislens` JSON file on disk.
    pub fn load_erislens(path: &Path) -> Result<Self, OpticsError> {
        let json = fs::read_to_string(path)?;
        Self::from_erislens_json(&json)
    }
}

fn sanitize_f64(v: &mut f64, fallback: f64) {
    if !v.is_finite() {
        *v = fallback;
    }
}

fn sanitize_f32(v: &mut f32, fallback: f32) {
    if !v.is_finite() {
        *v = fallback;
    }
}

fn sanitize_prescription(lens: &mut LensPrescription) {
    if !lens.nominal_focal_mm.is_finite() || lens.nominal_focal_mm <= 0.0 {
        lens.nominal_focal_mm = 50.0;
    }
    if !lens.max_aperture.is_finite() || lens.max_aperture < 0.05 {
        lens.max_aperture = 2.0;
    }
    if !lens.min_focus_m.is_finite() || lens.min_focus_m <= 0.0 {
        lens.min_focus_m = 0.5;
    }
    if !lens.sensor_half_diag_mm.is_finite() || lens.sensor_half_diag_mm <= 0.0 {
        lens.sensor_half_diag_mm = FULL_FRAME_HALF_DIAG_MM;
    }

    lens.aperture_stops.retain(|f| f.is_finite() && *f >= 0.05);
    if lens.aperture_stops.is_empty() {
        lens.aperture_stops.push(lens.max_aperture as f32);
    }

    if lens.iris.roundness.is_finite() {
        lens.iris.roundness = lens.iris.roundness.clamp(0.0, 1.0);
    } else {
        lens.iris.roundness = 0.2;
    }

    for surf in &mut lens.surfaces {
        sanitize_f64(&mut surf.thickness_mm, 0.0);
        if !surf.semi_diameter_mm.is_finite() || surf.semi_diameter_mm <= 0.0 {
            surf.semi_diameter_mm = 15.0;
        }
        sanitize_f64(&mut surf.glass.n_d, 1.0);
        sanitize_f64(&mut surf.glass.v_d, 0.0);
        if let Some(p) = surf.glass.p_g_f
            && !p.is_finite()
        {
            surf.glass.p_g_f = None;
        }
        match &mut surf.kind {
            SurfaceKind::Refract { radius_mm, asphere } => {
                sanitize_f64(radius_mm, 0.0);
                if let Some(a) = asphere {
                    sanitize_f64(&mut a.conic, 0.0);
                    sanitize_f64(&mut a.a4, 0.0);
                    sanitize_f64(&mut a.a6, 0.0);
                    sanitize_f64(&mut a.a8, 0.0);
                    sanitize_f64(&mut a.a10, 0.0);
                }
            }
            SurfaceKind::Stop => {}
            SurfaceKind::Field(field) => {
                sanitize_f64(&mut field.strength, 0.0);
                sanitize_f64(&mut field.softening_mm, 1.0);
                sanitize_f64(&mut field.offset_x_mm, 0.0);
                sanitize_f64(&mut field.offset_y_mm, 0.0);
                sanitize_f64(&mut field.param, 0.0);
            }
        }
    }

    sanitize_f32(&mut lens.character.veiling_glare, 0.0);
    sanitize_f32(&mut lens.character.micro_contrast, 1.0);
    for c in &mut lens.character.color_cast_rgb {
        sanitize_f32(c, 1.0);
    }
    sanitize_f32(&mut lens.character.highlight_rolloff, 0.0);

    sanitize_f32(&mut lens.aberrations.spherical, 0.0);
    sanitize_f32(&mut lens.aberrations.coma, 0.0);
    sanitize_f32(&mut lens.aberrations.astigmatism, 0.0);
    sanitize_f32(&mut lens.aberrations.loca, 0.0);
    sanitize_f32(&mut lens.aberrations.lateral_ca, 0.0);
    sanitize_f32(&mut lens.aberrations.field_curvature, 0.0);
    if !lens.aberrations.cats_eye_boost.is_finite() || lens.aberrations.cats_eye_boost < 0.0 {
        lens.aberrations.cats_eye_boost = 1.0;
    }

    sanitize_f32(&mut lens.hypercentric_strength, 0.0);
    if let Some(diam) = lens.entrance_pupil_override_mm
        && (!diam.is_finite() || diam <= 0.0)
    {
        lens.entrance_pupil_override_mm = None;
    }
}
