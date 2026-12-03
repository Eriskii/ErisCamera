//! Optical lens prescription importers for Zemax / OpticStudio (`.zmx`), PBRT (`.dat`),
//! PhotonsToPhotos Optical Bench (`.txt`), and `.erislens` JSON documents.
//!
//! All external formats are parsed with zero additional crate dependencies, normalized to
//! millimeters, verified by exact paraxial tracing, and finalized into ready-to-trace
//! [`LensPrescription`] instances.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::OpticsError;
use crate::glass::{Glass, LAMBDA_D_NM};
use crate::prescription::{
    AberrationOverrides, FULL_FRAME_HALF_DIAG_MM, LensCharacter, LensPrescription, PerspectiveMode,
};
use crate::surface::{AsphereTerms, IrisShape, OpticalSurface, SurfaceKind};

/// Unified auto-detecting lens importer supporting `.erislens`, `.json`, Zemax `.zmx`
/// (UTF-8, UTF-16LE/BE with or without BOM, Latin-1), PBRT `.dat`, and PhotonsToPhotos `.txt`.
///
/// Dispatches by file extension when recognized and falls back to content sniffing for `.txt`
/// or extensionless inputs.
pub fn import_lens_from_bytes(bytes: &[u8], filename: &str) -> Result<LensPrescription, OpticsError> {
    if bytes.is_empty() {
        return Err(OpticsError::InvalidConfig("lens file is empty".to_string()));
    }

    let name_hint = file_stem_hint(filename);
    let ext = Path::new(filename).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();

    match ext.as_str() {
        "erislens" | "json" => {
            let text = decode_text_bytes(bytes);
            LensPrescription::from_erislens_json(text.trim_start_matches('\u{feff}'))
        }
        "zmx" => import_zemax_zmx_bytes(bytes, &name_hint),
        "dat" => {
            let text = decode_text_bytes(bytes);
            import_pbrt_dat(&text, &name_hint)
        }
        _ => {
            let text = decode_text_bytes(bytes);
            let trimmed = text.trim_start_matches('\u{feff}').trim_start();
            if trimmed.starts_with('{') {
                return LensPrescription::from_erislens_json(trimmed);
            }
            if looks_like_photonstophotos(&text) {
                return import_photonstophotos_txt(&text, &name_hint);
            }
            if looks_like_zemax(&text) {
                return import_zemax_zmx(&text, &name_hint);
            }
            if looks_like_pbrt(&text) {
                return import_pbrt_dat(&text, &name_hint);
            }
            Err(OpticsError::InvalidConfig(format!(
                "unrecognized optical prescription format for '{filename}' (expected .erislens, .json, .zmx, .dat, or .txt)"
            )))
        }
    }
}

/// Convenience wrapper that reads `path` from disk and imports it via [`import_lens_from_bytes`].
pub fn import_lens_from_path(path: &Path) -> Result<LensPrescription, OpticsError> {
    let bytes = fs::read(path)?;
    let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("imported_lens");
    import_lens_from_bytes(&bytes, filename)
}

/// Imports a Zemax / OpticStudio sequential `.zmx` prescription from raw bytes.
///
/// Automatically decodes UTF-16LE with BOM (`FF FE`), UTF-16BE with BOM (`FE FF`),
/// BOM-less UTF-16, UTF-8 with optional BOM (`EF BB BF`), or ISO-8859-1 / ASCII.
pub fn import_zemax_zmx_bytes(bytes: &[u8], name_hint: &str) -> Result<LensPrescription, OpticsError> {
    if bytes.is_empty() {
        return Err(OpticsError::InvalidConfig("Zemax .zmx file is empty".to_string()));
    }
    let text = decode_text_bytes(bytes);
    import_zemax_zmx(&text, name_hint)
}

/// Imports a Zemax / OpticStudio sequential `.zmx` prescription from decoded text.
pub fn import_zemax_zmx(text: &str, name_hint: &str) -> Result<LensPrescription, OpticsError> {
    let mut title: Option<String> = None;
    let mut note: Option<String> = None;
    let mut unit_scale_mm = 1.0_f64;
    let mut enpd_raw: Option<f64> = None;
    let mut fno_hint: Option<f64> = None;

    let mut raw_surfs: Vec<ZemaxRawSurface> = Vec::new();
    let mut cur_surf: Option<ZemaxRawSurface> = None;

    for raw_line in text.trim_start_matches('\u{feff}').lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };

        if let Some(surf) = cur_surf.as_mut()
            && !cmd.eq_ignore_ascii_case("SURF")
        {
            parse_zemax_surf_directive(surf, cmd, line)?;
            continue;
        }

        if cmd.eq_ignore_ascii_case("SURF") {
            if let Some(prev) = cur_surf.take() {
                raw_surfs.push(prev);
            }
            let idx = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(raw_surfs.len());
            cur_surf = Some(ZemaxRawSurface::new(idx));
        } else if cmd.eq_ignore_ascii_case("MODE") {
            if let Some(mode) = parts.next()
                && mode.eq_ignore_ascii_case("NSC")
            {
                return Err(OpticsError::InvalidConfig(
                    "non-sequential Zemax (MODE NSC) files are not supported".to_string(),
                ));
            }
        } else if cmd.eq_ignore_ascii_case("NAME") {
            let rest = rest_after_keyword(line);
            if !rest.is_empty() {
                title = Some(rest.to_string());
            }
        } else if cmd.eq_ignore_ascii_case("NOTE") {
            if let Some(idx_tok) = parts.next() {
                let after_cmd = rest_after_keyword(line);
                let note_text = after_cmd.strip_prefix(idx_tok).map(str::trim).unwrap_or("");
                if !note_text.is_empty() && (idx_tok == "0" || note.is_none()) {
                    note = Some(note_text.to_string());
                }
            }
        } else if cmd.eq_ignore_ascii_case("UNIT") {
            if let Some(u) = parts.next() {
                unit_scale_mm = parse_zemax_unit_scale_mm(u)?;
            }
        } else if cmd.eq_ignore_ascii_case("ENPD") {
            if let Some(v) = parts.next().and_then(parse_optical_f64)
                && v.is_finite()
                && v > 0.0
            {
                enpd_raw = Some(v);
            }
        } else if (cmd.eq_ignore_ascii_case("FNO") || cmd.eq_ignore_ascii_case("FNUM"))
            && let Some(v) = parts.next().and_then(parse_optical_f64)
            && v.is_finite()
            && v > 0.0
        {
            fno_hint = Some(v);
        }
    }

    if let Some(last) = cur_surf.take() {
        raw_surfs.push(last);
    }

    if raw_surfs.is_empty() {
        return Err(OpticsError::InvalidConfig("Zemax .zmx file contains no SURF blocks".to_string()));
    }

    // Drop Object surface (SURF 0 or leading infinite/huge object distance).
    let start_idx = if raw_surfs.first().is_some_and(|s| s.index == 0 || !s.disz.is_finite() || s.disz.abs() > 1e6) {
        1
    } else {
        0
    };
    let mut active = raw_surfs[start_idx..].to_vec();

    // Drop trailing Image plane surface when it is an air-to-air non-stop surface with zero thickness.
    while active.len() >= 2 {
        let last_is_image = {
            let last = &active[active.len() - 1];
            let prev = &active[active.len() - 2];
            !last.is_stop
                && last.glass.is_air()
                && prev.glass.is_air()
                && (!last.disz.is_finite() || last.disz.abs() < 1e-9)
        };
        if last_is_image {
            active.pop();
        } else {
            break;
        }
    }

    let mut surfaces: Vec<OpticalSurface> = Vec::with_capacity(active.len() + 1);
    let mut explicit_semi: Vec<bool> = Vec::with_capacity(active.len() + 1);

    for surf in active {
        let disz_mm = if surf.disz.is_finite() { surf.disz * unit_scale_mm } else { 0.0 };
        let has_semi = surf.diam.is_some_and(|d| d.is_finite() && d > 0.0);
        let semi_mm = if has_semi { surf.diam.unwrap_or(0.0) * unit_scale_mm } else { 0.0 };

        match surf.surf_type.as_str() {
            "COORDBRK" => {
                let has_tilt_or_decenter = (1..=5).any(|k| surf.parm(k).abs() > 1e-9);
                if has_tilt_or_decenter {
                    return Err(OpticsError::InvalidConfig(format!(
                        "unsupported tilted/decentered Zemax COORDBRK surface at SURF {}",
                        surf.index
                    )));
                }
                if disz_mm.abs() > 0.0
                    && let Some(prev) = surfaces.last_mut()
                {
                    prev.thickness_mm += disz_mm;
                }
                continue;
            }
            "STANDARD" | "EVENASPH" => {}
            other => {
                return Err(OpticsError::InvalidConfig(format!(
                    "unsupported Zemax surface type '{other}' at SURF {}",
                    surf.index
                )));
            }
        }

        let a2_raw = if surf.surf_type == "EVENASPH" { surf.parm(1) } else { 0.0 };
        let c_eff_mm = (surf.curv + 2.0 * a2_raw) / unit_scale_mm;
        let radius_mm = if c_eff_mm.abs() < 1e-12 { 0.0 } else { 1.0 / c_eff_mm };

        let asphere = if surf.surf_type == "EVENASPH" {
            let terms = AsphereTerms {
                conic: surf.conic,
                a4: surf.parm(2) / unit_scale_mm.powi(3),
                a6: surf.parm(3) / unit_scale_mm.powi(5),
                a8: surf.parm(4) / unit_scale_mm.powi(7),
                a10: surf.parm(5) / unit_scale_mm.powi(9),
            };
            if terms.is_spherical() { None } else { Some(terms) }
        } else if surf.conic != 0.0 {
            Some(AsphereTerms { conic: surf.conic, ..AsphereTerms::default() })
        } else {
            None
        };

        let is_refractive_or_curved = !surf.glass.is_air() || radius_mm != 0.0 || asphere.is_some();

        if surf.is_stop && !is_refractive_or_curved {
            surfaces.push(OpticalSurface::stop(disz_mm, semi_mm));
            explicit_semi.push(has_semi);
        } else {
            if surf.is_stop {
                // Zemax STOP placed directly on a curved/glass surface: emit a zero-thickness
                // aperture stop immediately ahead of the refractive surface so both are preserved.
                surfaces.push(OpticalSurface::stop(0.0, semi_mm));
                explicit_semi.push(has_semi);
            }
            let kind = match asphere {
                Some(terms) => SurfaceKind::asphere(radius_mm, terms),
                None => SurfaceKind::sphere(radius_mm),
            };
            surfaces.push(OpticalSurface { kind, thickness_mm: disz_mm, glass: surf.glass, semi_diameter_mm: semi_mm });
            explicit_semi.push(has_semi);
        }
    }

    let meta = ImportedMetadata {
        title,
        formula_note: note,
        source_format: "Zemax .zmx",
        enpd_mm: enpd_raw.map(|d| d * unit_scale_mm),
        fno_hint,
    };

    finalize_imported_lens(surfaces, explicit_semi, name_hint, meta)
}

/// Imports a PBRT `.dat` sequential lens prescription (`radius thickness ior aperture_diameter [vd]`).
///
/// Follows PBRT conventions: `aperture_diameter` is full diameter (halved to semi-diameter),
/// `#` begins comments, and `radius == 0` with `ior == 0` (or interior air `ior == 1`) marks the
/// aperture stop.
pub fn import_pbrt_dat(text: &str, name_hint: &str) -> Result<LensPrescription, OpticsError> {
    let mut rows: Vec<PbrtRow> = Vec::new();
    let mut first_comment: Option<String> = None;

    for (line_idx, raw_line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let trimmed_full = raw_line.trim();
        if trimmed_full.is_empty() {
            continue;
        }
        if let Some(comment) = trimmed_full.strip_prefix('#') {
            let c = comment.trim();
            if first_comment.is_none()
                && !c.is_empty()
                && !c.to_ascii_lowercase().starts_with("radius")
                && !c.to_ascii_lowercase().starts_with("focal")
            {
                first_comment = Some(c.to_string());
            }
            continue;
        }

        let data_part = raw_line.split('#').next().unwrap_or("").trim();
        if data_part.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = data_part.split_whitespace().collect();
        if tokens.len() != 4 && tokens.len() != 5 {
            return Err(OpticsError::InvalidConfig(format!(
                "invalid PBRT .dat row on line {}: expected 4 or 5 numeric columns, found {}",
                line_idx + 1,
                tokens.len()
            )));
        }

        let radius_mm = parse_radius_token(tokens[0]).ok_or_else(|| {
            OpticsError::InvalidConfig(format!("invalid PBRT radius '{}' on line {}", tokens[0], line_idx + 1))
        })?;
        let thickness_mm = parse_optical_f64(tokens[1]).filter(|v| v.is_finite()).ok_or_else(|| {
            OpticsError::InvalidConfig(format!("invalid PBRT thickness '{}' on line {}", tokens[1], line_idx + 1))
        })?;
        let ior = parse_optical_f64(tokens[2]).filter(|v| v.is_finite()).ok_or_else(|| {
            OpticsError::InvalidConfig(format!("invalid PBRT IOR '{}' on line {}", tokens[2], line_idx + 1))
        })?;
        let aperture_diam_mm =
            parse_optical_f64(tokens[3]).filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| {
                OpticsError::InvalidConfig(format!(
                    "invalid PBRT aperture diameter '{}' on line {}",
                    tokens[3],
                    line_idx + 1
                ))
            })?;
        let v_d = if tokens.len() == 5 {
            let v = parse_optical_f64(tokens[4]).filter(|v| v.is_finite()).ok_or_else(|| {
                OpticsError::InvalidConfig(format!("invalid PBRT Abbe number '{}' on line {}", tokens[4], line_idx + 1))
            })?;
            Some(v)
        } else {
            None
        };

        rows.push(PbrtRow { radius_mm, thickness_mm, ior, semi_diameter_mm: aperture_diam_mm * 0.5, v_d });
    }

    if rows.is_empty() {
        return Err(OpticsError::InvalidConfig("PBRT .dat file contains no lens surfaces".to_string()));
    }

    let has_explicit_zero_stop = rows.iter().any(|r| r.radius_mm == 0.0 && r.ior.abs() < 1e-6);

    let mut surfaces: Vec<OpticalSurface> = Vec::with_capacity(rows.len());
    let mut explicit_semi: Vec<bool> = Vec::with_capacity(rows.len());
    let mut prev_is_air = true;
    let mut stop_emitted = false;
    let total_rows = rows.len();

    for (idx, row) in rows.into_iter().enumerate() {
        let has_semi = row.semi_diameter_mm > 0.0;
        let is_zero_stop = row.radius_mm == 0.0 && row.ior.abs() < 1e-6;
        let is_interior_air_stop = !has_explicit_zero_stop
            && !stop_emitted
            && row.radius_mm == 0.0
            && (row.ior - 1.0).abs() < 1e-6
            && prev_is_air
            && idx > 0
            && idx + 1 < total_rows;

        if is_zero_stop || is_interior_air_stop {
            surfaces.push(OpticalSurface::stop(row.thickness_mm, row.semi_diameter_mm));
            explicit_semi.push(has_semi);
            stop_emitted = true;
            continue;
        }

        let glass = if row.ior <= 1.001 {
            Glass::air()
        } else {
            let vd = match row.v_d {
                Some(v) if v > 1.0 => v,
                _ => estimate_abbe_from_nd(row.ior),
            };
            Glass::from_nd_vd(format!("Glass ({:.4}/{vd:.1})", row.ior), row.ior, vd)
        };

        prev_is_air = glass.is_air();
        surfaces.push(OpticalSurface::sphere(row.radius_mm, row.thickness_mm, glass, row.semi_diameter_mm));
        explicit_semi.push(has_semi);
    }

    let meta = ImportedMetadata {
        title: None,
        formula_note: first_comment,
        source_format: "PBRT .dat",
        enpd_mm: None,
        fno_hint: None,
    };

    finalize_imported_lens(surfaces, explicit_semi, name_hint, meta)
}

/// Imports a PhotonsToPhotos Optical Bench `.txt` lens prescription.
///
/// Supports `[descriptive data]`, `[constants]`, `[variable distances]`, `[lens data]`, and
/// `[aspheric data]` sections, tab-delimited empty fields, `Infinity` radii, `AS` aperture stops,
/// `FS` field stops, variable distance references (`d0`, `d1`, `Bf`, ...), and inline or sectioned
/// even-asphere coefficients (`conic, a4, a6, a8, a10`).
pub fn import_photonstophotos_txt(text: &str, name_hint: &str) -> Result<LensPrescription, OpticsError> {
    let mut section = P2pSection::None;
    let mut title: Option<String> = None;
    let mut patent: Option<String> = None;
    let mut fno_hint: Option<f64> = None;
    let mut asphere_has_a2 = false;
    let mut var_distances: HashMap<String, f64> = HashMap::new();
    let mut raw_rows: Vec<P2pRawRow> = Vec::new();
    let mut asphere_map: HashMap<String, (f64, AsphereTerms)> = HashMap::new();

    for (line_idx, raw_line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") || trimmed.starts_with(';') {
            continue;
        }

        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let header = trimmed[1..trimmed.len() - 1].trim().to_ascii_lowercase();
            section = match header.as_str() {
                "descriptive data" => P2pSection::Descriptive,
                "constants" => P2pSection::Constants,
                "variable distances" => P2pSection::VariableDistances,
                "lens data" => P2pSection::LensData,
                "aspheric data" => P2pSection::AsphericData,
                _ => P2pSection::Other,
            };
            continue;
        }

        let fields = split_p2p_row(raw_line);
        if fields.is_empty() {
            continue;
        }

        match section {
            P2pSection::Descriptive => {
                let key = fields[0].trim().to_ascii_lowercase();
                let val = fields.get(1).map(|s| s.trim()).unwrap_or("");
                if !val.is_empty() {
                    match key.as_str() {
                        "title" | "name" => title = Some(val.to_string()),
                        "patent" | "description" | "notes" => {
                            if patent.is_none() {
                                patent = Some(val.to_string());
                            }
                        }
                        "f-number" | "fnumber" | "aperture" => {
                            if let Some(f) = parse_fnumber_str(val) {
                                fno_hint = Some(f);
                            }
                        }
                        _ => {}
                    }
                }
            }
            P2pSection::Constants => {
                let key = fields[0].trim().to_ascii_lowercase();
                let val = fields.get(1).map(|s| s.trim()).unwrap_or("");
                if matches!(key.as_str(), "aspherica2" | "asphericusea2" | "aspheric_a2")
                    && let Some(v) = parse_optical_f64(val)
                {
                    asphere_has_a2 = v.abs() > 0.5;
                }
            }
            P2pSection::VariableDistances => {
                let key = fields[0].trim().to_ascii_lowercase();
                if let Some(first_val) = fields.get(1).map(|s| s.trim()) {
                    if let Some(dist) = parse_p2p_distance_value(first_val) {
                        if matches!(key.as_str(), "f-number" | "fnumber" | "f/#") {
                            if dist.is_finite() && dist > 0.0 {
                                fno_hint = Some(dist);
                            }
                        } else {
                            var_distances.insert(key, dist);
                        }
                    } else if matches!(key.as_str(), "f-number" | "fnumber" | "f/#")
                        && let Some(f) = parse_fnumber_str(first_val)
                    {
                        fno_hint = Some(f);
                    }
                }
            }
            P2pSection::LensData => {
                if fields.len() < 2 {
                    return Err(OpticsError::InvalidConfig(format!(
                        "PhotonsToPhotos [lens data] row on line {} has fewer than 2 columns",
                        line_idx + 1
                    )));
                }
                raw_rows.push(P2pRawRow {
                    line_no: line_idx + 1,
                    surf_id: fields[0].trim().to_string(),
                    radius_str: fields.get(1).map(|s| s.trim()).unwrap_or("").to_string(),
                    thickness_str: fields.get(2).map(|s| s.trim()).unwrap_or("").to_string(),
                    nd_str: fields.get(3).map(|s| s.trim()).unwrap_or("").to_string(),
                    semi_diam_str: fields.get(4).map(|s| s.trim()).unwrap_or("").to_string(),
                    vd_str: fields.get(5).map(|s| s.trim()).unwrap_or("").to_string(),
                    inline_asph: fields.get(6..).unwrap_or(&[]).iter().map(|s| s.trim().to_string()).collect(),
                });
            }
            P2pSection::AsphericData => {
                let surf_key = normalize_p2p_surf_id(fields[0].trim());
                if surf_key.is_empty() {
                    continue;
                }
                let conic = fields.get(1).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
                let (a2, offset) = if asphere_has_a2 {
                    (fields.get(2).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0), 3usize)
                } else {
                    (0.0, 2usize)
                };
                let terms = AsphereTerms {
                    conic,
                    a4: fields.get(offset).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0),
                    a6: fields.get(offset + 1).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0),
                    a8: fields.get(offset + 2).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0),
                    a10: fields.get(offset + 3).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0),
                };
                asphere_map.insert(surf_key, (a2, terms));
            }
            P2pSection::None | P2pSection::Other => {}
        }
    }

    if raw_rows.is_empty() {
        return Err(OpticsError::InvalidConfig("PhotonsToPhotos file contains no rows in [lens data]".to_string()));
    }

    let mut surfaces: Vec<OpticalSurface> = Vec::with_capacity(raw_rows.len() + 1);
    let mut explicit_semi: Vec<bool> = Vec::with_capacity(raw_rows.len() + 1);

    for (idx, row) in raw_rows.iter().enumerate() {
        let id_upper = row.surf_id.to_ascii_uppercase();
        let id_clean = id_upper.trim_end_matches('*');

        if matches!(id_clean, "OBJ" | "OBJECT" | "IMG" | "IMA" | "IMAGE") {
            continue;
        }

        // Field stop (FS): skip, folding any non-zero interior spacing into the previous surface.
        if id_clean == "FS" {
            if let Ok(t) = resolve_p2p_thickness(&row.thickness_str, &var_distances)
                && t.is_finite()
                && t.abs() > 0.0
                && idx + 1 < raw_rows.len()
                && let Some(prev) = surfaces.last_mut()
            {
                prev.thickness_mm += t;
            }
            continue;
        }

        let thickness = resolve_p2p_thickness(&row.thickness_str, &var_distances)
            .map_err(|msg| OpticsError::InvalidConfig(format!("PhotonsToPhotos line {}: {msg}", row.line_no)))?;
        // Skip a leading object surface with infinite object distance.
        if surfaces.is_empty() && (!thickness.is_finite() || thickness.abs() > 1e6) {
            continue;
        }
        let thickness_mm = if thickness.is_finite() { thickness } else { 0.0 };

        let mut radius_mm = parse_radius_token(&row.radius_str).ok_or_else(|| {
            OpticsError::InvalidConfig(format!(
                "invalid PhotonsToPhotos radius '{}' on line {}",
                row.radius_str, row.line_no
            ))
        })?;

        let glass = parse_p2p_glass(&row.nd_str, &row.vd_str, row.line_no)?;

        let (has_semi, semi_mm) = if row.semi_diam_str.is_empty() {
            (false, 0.0)
        } else {
            let sd = parse_optical_f64(&row.semi_diam_str).filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| {
                OpticsError::InvalidConfig(format!(
                    "invalid PhotonsToPhotos semi-diameter '{}' on line {}",
                    row.semi_diam_str, row.line_no
                ))
            })?;
            (sd > 0.0, sd)
        };

        // Gather inline asphere terms, overridden/augmented by `[aspheric data]`.
        let mut terms = AsphereTerms::default();
        let mut a2 = 0.0_f64;
        if !row.inline_asph.is_empty() {
            terms.conic = row.inline_asph.first().and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
            terms.a4 = row.inline_asph.get(1).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
            terms.a6 = row.inline_asph.get(2).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
            terms.a8 = row.inline_asph.get(3).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
            terms.a10 = row.inline_asph.get(4).and_then(|s| parse_optional_zero_f64(s)).unwrap_or(0.0);
        }
        let lookup_key = normalize_p2p_surf_id(&row.surf_id);
        if let Some(&(sec_a2, sec_terms)) = asphere_map.get(&lookup_key) {
            a2 = sec_a2;
            terms = sec_terms;
        }
        if a2.abs() > 0.0 {
            let base_c = if radius_mm == 0.0 { 0.0 } else { 1.0 / radius_mm };
            let eff_c = base_c + 2.0 * a2;
            radius_mm = if eff_c.abs() < 1e-12 { 0.0 } else { 1.0 / eff_c };
        }

        let asphere = if terms.is_spherical() { None } else { Some(terms) };
        let is_stop = id_clean == "AS" || id_clean == "STOP";
        let is_refractive_or_curved = !glass.is_air() || radius_mm != 0.0 || asphere.is_some();

        if is_stop && !is_refractive_or_curved {
            surfaces.push(OpticalSurface::stop(thickness_mm, semi_mm));
            explicit_semi.push(has_semi);
        } else {
            if is_stop {
                surfaces.push(OpticalSurface::stop(0.0, semi_mm));
                explicit_semi.push(has_semi);
            }
            let kind = match asphere {
                Some(t) => SurfaceKind::asphere(radius_mm, t),
                None => SurfaceKind::sphere(radius_mm),
            };
            surfaces.push(OpticalSurface { kind, thickness_mm, glass, semi_diameter_mm: semi_mm });
            explicit_semi.push(has_semi);
        }
    }

    let meta = ImportedMetadata {
        title,
        formula_note: patent,
        source_format: "PhotonsToPhotos .txt",
        enpd_mm: None,
        fno_hint,
    };

    finalize_imported_lens(surfaces, explicit_semi, name_hint, meta)
}

/// Resolves an optical glass designation (Schott, Ohara, Hoya, CDGM, crystalline, liquid,
/// polymer, or 6-digit MIL-G-174 glass code) into a [`Glass`] with accurate `n_d`, `v_d`, and
/// relative partial dispersion `P_{g,F}`.
///
/// Lookup is case-insensitive and automatically strips common manufacturer prefixes (`N-`, `S-`,
/// `E-`, `H-`, `D-`) as a fallback.
pub fn lookup_optical_glass(name: &str) -> Option<Glass> {
    let cleaned = name.trim().trim_matches('"').trim();
    if cleaned.is_empty() {
        return None;
    }
    let upper = cleaned.to_ascii_uppercase();

    match upper.as_str() {
        "AIR" | "VACUUM" => return Some(Glass::air()),
        "WATER" | "H2O" | "WATER (H2O)" => return Some(Glass::water()),
        "SILICA" | "F_SILICA" | "FUSED_SILICA" | "FUSEDSILICA" | "FUSED SILICA" | "JGS1" | "JGS2" | "JGS3"
        | "SUPRASIL" | "CORNING7980" | "QUARTZ" => {
            return Some(Glass::with_partial_dispersion("Fused Silica", 1.45846, 67.82, 0.5323));
        }
        "CAF2" | "FLUORITE" | "CALCIUM FLUORIDE" => {
            return Some(Glass::with_partial_dispersion("CaF2", 1.43387, 95.23, 0.5382));
        }
        _ => {}
    }

    // 1. Exact canonical match (preserves Schott vs Ohara vs Hoya distinction when prefixed).
    for entry in GLASS_TABLE {
        if entry.canonical.eq_ignore_ascii_case(&upper) {
            return Some(Glass::with_partial_dispersion(entry.canonical, entry.n_d, entry.v_d, entry.p_g_f));
        }
    }

    // 2. Strip catalog vendor suffix (`_SCHOTT`, `_OHARA`, `_HOYA`, `_CDGM`) and manufacturer prefix.
    let without_vendor = upper
        .strip_suffix("_SCHOTT")
        .or_else(|| upper.strip_suffix("_OHARA"))
        .or_else(|| upper.strip_suffix("_HOYA"))
        .or_else(|| upper.strip_suffix("_CDGM"))
        .unwrap_or(&upper);

    let stripped_prefix = strip_glass_vendor_prefix(without_vendor);
    let key = compact_alnum(stripped_prefix);

    let resolved_key = match key.as_str() {
        "FK51" => "FK51A",
        "LASF31" => "LASF31A",
        "LAK33A" | "LAK33B" => "LAK33",
        "LASF46" => "LASF46A",
        "SF56" => "SF56A",
        "LAH55V" => "LAH55",
        "LAH65V" => "LAH65",
        "NBH53V" => "NBH53",
        "TAFD5F" => "TAFD5",
        "TAFD305" => "TAFD30",
        "TAFD55W" => "TAFD55",
        "TAF3D" => "TAF3",
        "FD60" => "FD6",
        "FD110" => "FD10",
        "K9" => "K9L",
        "ACRYLIC" => "PMMA",
        "PC" | "POLYCARBONATE" => "POLYCARB",
        "COP" | "E48R" => "ZEONEX",
        other => other,
    };

    for entry in GLASS_TABLE {
        if entry.key == resolved_key {
            return Some(Glass::with_partial_dispersion(entry.canonical, entry.n_d, entry.v_d, entry.p_g_f));
        }
    }

    // 3. Compact prefix-less Schott fallback (e.g. `NBK7`, `NSK16`, `NSF11`, `NLAK9`).
    let compact_full = compact_alnum(without_vendor);
    if let Some(rest) = compact_full.strip_prefix('N')
        && matches!(
            rest.get(..2),
            Some("BK" | "SK" | "SF" | "LA" | "BA" | "FK" | "PK" | "SS" | "LF" | "KZ" | "F2" | "F5" | "K5" | "KF")
        )
    {
        for entry in GLASS_TABLE {
            if entry.key == rest {
                return Some(Glass::with_partial_dispersion(entry.canonical, entry.n_d, entry.v_d, entry.p_g_f));
            }
        }
    }

    // 4. 6-digit MIL-G-174 glass code fallback (e.g., `517642` or `517.642`).
    parse_mil_glass_code(&upper)
}

// ---------------------------------------------------------------------------
// Text decoding and format sniffing
// ---------------------------------------------------------------------------

fn decode_text_bytes(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        return decode_utf16_le(&bytes[2..]);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        return decode_utf16_be(&bytes[2..]);
    }
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        return match std::str::from_utf8(&bytes[3..]) {
            Ok(s) => s.to_string(),
            Err(_) => bytes[3..].iter().map(|&b| char::from(b)).collect(),
        };
    }

    // Heuristic for BOM-less UTF-16LE/BE ASCII-dominant files (occasional Zemax exports).
    if bytes.len() >= 8 {
        let sample_len = bytes.len().min(128) & !1;
        let pairs = sample_len / 2;
        let mut even_zeros = 0usize;
        let mut odd_zeros = 0usize;
        let mut even_ascii = 0usize;
        let mut odd_ascii = 0usize;
        for &[b0, b1] in bytes[..sample_len].as_chunks::<2>().0 {
            if b0 == 0 {
                even_zeros += 1;
            } else if is_text_ascii(b0) {
                even_ascii += 1;
            }
            if b1 == 0 {
                odd_zeros += 1;
            } else if is_text_ascii(b1) {
                odd_ascii += 1;
            }
        }
        if odd_zeros * 2 > pairs && even_zeros == 0 && even_ascii * 2 > pairs {
            return decode_utf16_le(bytes);
        }
        if even_zeros * 2 > pairs && odd_zeros == 0 && odd_ascii * 2 > pairs {
            return decode_utf16_be(bytes);
        }
    }

    match std::str::from_utf8(bytes) {
        Ok(s) => s.trim_start_matches('\u{feff}').to_string(),
        Err(_) => bytes.iter().map(|&b| char::from(b)).collect(),
    }
}

fn is_text_ascii(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E)
}

fn decode_utf16_le(bytes: &[u8]) -> String {
    let units = bytes.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes);
    char::decode_utf16(units).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

fn decode_utf16_be(bytes: &[u8]) -> String {
    let units = bytes.as_chunks::<2>().0.iter().copied().map(u16::from_be_bytes);
    char::decode_utf16(units).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

fn looks_like_photonstophotos(text: &str) -> bool {
    text.lines().any(|l| {
        let t = l.trim();
        t.eq_ignore_ascii_case("[lens data]") || t.eq_ignore_ascii_case("[descriptive data]")
    })
}

fn looks_like_zemax(text: &str) -> bool {
    let mut has_surf = false;
    let mut has_zmx_cmd = false;
    for raw in text.lines() {
        let t = raw.trim();
        let Some(first) = t.split_whitespace().next() else {
            continue;
        };
        if first.eq_ignore_ascii_case("SURF") {
            has_surf = true;
        } else if first.eq_ignore_ascii_case("CURV")
            || first.eq_ignore_ascii_case("DISZ")
            || first.eq_ignore_ascii_case("VERS")
            || first.eq_ignore_ascii_case("MODE")
        {
            has_zmx_cmd = true;
        }
        if has_surf && has_zmx_cmd {
            return true;
        }
    }
    false
}

fn looks_like_pbrt(text: &str) -> bool {
    let mut numeric_rows = 0usize;
    for raw in text.lines() {
        let data = raw.split('#').next().unwrap_or("").trim();
        if data.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = data.split_whitespace().collect();
        if (tokens.len() == 4 || tokens.len() == 5) && tokens.iter().all(|t| parse_optical_f64(t).is_some()) {
            numeric_rows += 1;
            if numeric_rows >= 2 {
                return true;
            }
        } else {
            return false;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Zemax parser helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ZemaxRawSurface {
    index: usize,
    surf_type: String,
    curv: f64,
    disz: f64,
    glass: Glass,
    diam: Option<f64>,
    is_stop: bool,
    conic: f64,
    parms: [f64; 9],
}

impl ZemaxRawSurface {
    fn new(index: usize) -> Self {
        Self {
            index,
            surf_type: "STANDARD".to_string(),
            curv: 0.0,
            disz: 0.0,
            glass: Glass::air(),
            diam: None,
            is_stop: false,
            conic: 0.0,
            parms: [0.0; 9],
        }
    }

    fn parm(&self, k: usize) -> f64 {
        self.parms.get(k).copied().unwrap_or(0.0)
    }
}

fn parse_zemax_unit_scale_mm(unit: &str) -> Result<f64, OpticsError> {
    match unit.to_ascii_uppercase().as_str() {
        "MM" => Ok(1.0),
        "CM" => Ok(10.0),
        "IN" | "INCH" | "INCHES" => Ok(25.4),
        "METER" | "METERS" | "M" => Ok(1000.0),
        other => Err(OpticsError::InvalidConfig(format!("unsupported Zemax UNIT '{other}'"))),
    }
}

fn parse_zemax_surf_directive(surf: &mut ZemaxRawSurface, cmd: &str, line: &str) -> Result<(), OpticsError> {
    let mut parts = line.split_whitespace();
    let _ = parts.next(); // skip cmd

    if cmd.eq_ignore_ascii_case("TYPE") {
        if let Some(ty) = parts.next() {
            surf.surf_type = ty.to_ascii_uppercase();
        }
    } else if cmd.eq_ignore_ascii_case("CURV") {
        if let Some(tok) = parts.next() {
            let v = parse_optical_f64(tok).filter(|v| v.is_finite()).ok_or_else(|| {
                OpticsError::InvalidConfig(format!("invalid Zemax CURV '{tok}' at SURF {}", surf.index))
            })?;
            surf.curv = v;
        }
    } else if cmd.eq_ignore_ascii_case("DISZ") {
        if let Some(tok) = parts.next() {
            if tok.eq_ignore_ascii_case("INFINITY") || tok.eq_ignore_ascii_case("INF") {
                surf.disz = f64::INFINITY;
            } else {
                let v = parse_optical_f64(tok).filter(|v| v.is_finite()).ok_or_else(|| {
                    OpticsError::InvalidConfig(format!("invalid Zemax DISZ '{tok}' at SURF {}", surf.index))
                })?;
                surf.disz = v;
            }
        }
    } else if cmd.eq_ignore_ascii_case("STOP") {
        surf.is_stop = true;
    } else if cmd.eq_ignore_ascii_case("DIAM") {
        if let Some(tok) = parts.next()
            && let Some(v) = parse_optical_f64(tok)
            && v.is_finite()
            && v >= 0.0
        {
            surf.diam = Some(v);
        }
    } else if cmd.eq_ignore_ascii_case("CONI") {
        if let Some(tok) = parts.next()
            && let Some(v) = parse_optical_f64(tok)
            && v.is_finite()
        {
            surf.conic = v;
        }
    } else if cmd.eq_ignore_ascii_case("PARM") {
        if let (Some(idx_tok), Some(val_tok)) = (parts.next(), parts.next())
            && let (Ok(k), Some(v)) = (idx_tok.parse::<usize>(), parse_optical_f64(val_tok))
            && v.is_finite()
            && k < surf.parms.len()
        {
            surf.parms[k] = v;
        }
    } else if cmd.eq_ignore_ascii_case("GLAS") {
        surf.glass = parse_zemax_glas_line(line, surf.index)?;
    }

    Ok(())
}

fn parse_zemax_glas_line(line: &str, surf_idx: usize) -> Result<Glass, OpticsError> {
    let rest = rest_after_keyword(line);
    if rest.is_empty() {
        return Ok(Glass::air());
    }

    // Parse the first argument respecting optional double quotes (e.g. `GLAS "" 0 0 1.72 50.2`).
    let (raw_name, trailing) = if let Some(after_open) = rest.strip_prefix('"') {
        if let Some(close_pos) = after_open.find('"') {
            (&after_open[..close_pos], after_open[close_pos + 1..].trim())
        } else {
            (after_open.trim(), "")
        }
    } else {
        let mut split = rest.splitn(2, char::is_whitespace);
        let first = split.next().unwrap_or("").trim();
        let tail = split.next().unwrap_or("").trim();
        (first, tail)
    };

    if raw_name.eq_ignore_ascii_case("MIRROR") {
        return Err(OpticsError::InvalidConfig(format!(
            "reflective Zemax MIRROR surface at SURF {surf_idx} is not supported"
        )));
    }
    if raw_name.eq_ignore_ascii_case("AIR") || raw_name.eq_ignore_ascii_case("VACUUM") {
        return Ok(Glass::air());
    }

    let num_tokens: Vec<&str> = trailing.split_whitespace().collect();
    // Standard Zemax syntax: `GLAS <name> <code> <status> <nd> <vd> [<dpgf> ...]`
    // Trailing tokens after `<name>`: [0]=code, [1]=status, [2]=nd, [3]=vd.
    // Also accept shorthand `GLAS <name> <nd> <vd>` when only 2 numeric tokens follow.
    let (explicit_nd, explicit_vd) = if num_tokens.len() >= 4 {
        (parse_optical_f64(num_tokens[2]), parse_optical_f64(num_tokens[3]))
    } else if num_tokens.len() == 2 {
        (parse_optical_f64(num_tokens[0]), parse_optical_f64(num_tokens[1]))
    } else {
        (None, None)
    };

    let is_placeholder = raw_name.is_empty()
        || raw_name.eq_ignore_ascii_case("___BLANK")
        || raw_name.eq_ignore_ascii_case("BLANK")
        || raw_name == "-";
    let catalog_match = if is_placeholder { None } else { lookup_optical_glass(raw_name) };

    if let (Some(nd), Some(vd)) = (explicit_nd, explicit_vd)
        && nd.is_finite()
        && vd.is_finite()
        && nd > 1.0001
        && vd > 1.0
    {
        if let Some(cat) = catalog_match {
            let p_g_f = if (cat.n_d - nd).abs() < 0.005 && (cat.v_d - vd).abs() < 1.0 { cat.p_g_f } else { None };
            return Ok(Glass { name: cat.name, n_d: nd, v_d: vd, p_g_f });
        }
        let label = if is_placeholder { format!("Model ({nd:.4}/{vd:.1})") } else { raw_name.to_string() };
        return Ok(Glass::from_nd_vd(label, nd, vd));
    }

    if let Some(cat) = catalog_match {
        return Ok(cat);
    }

    if let Some(nd) = explicit_nd
        && nd.is_finite()
    {
        if (nd - 1.0).abs() <= 1e-4 {
            return Ok(Glass::air());
        }
        if nd > 1.0001 {
            let vd = estimate_abbe_from_nd(nd);
            let label = if is_placeholder { format!("Model ({nd:.4}/{vd:.1})") } else { raw_name.to_string() };
            return Ok(Glass::from_nd_vd(label, nd, vd));
        }
    }

    if is_placeholder {
        return Ok(Glass::air());
    }

    Err(OpticsError::InvalidConfig(format!(
        "unknown Zemax optical glass '{raw_name}' at SURF {surf_idx} without explicit numeric nd/vd"
    )))
}

// ---------------------------------------------------------------------------
// PBRT & PhotonsToPhotos parser helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PbrtRow {
    radius_mm: f64,
    thickness_mm: f64,
    ior: f64,
    semi_diameter_mm: f64,
    v_d: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum P2pSection {
    None,
    Descriptive,
    Constants,
    VariableDistances,
    LensData,
    AsphericData,
    Other,
}

#[derive(Debug, Clone)]
struct P2pRawRow {
    line_no: usize,
    surf_id: String,
    radius_str: String,
    thickness_str: String,
    nd_str: String,
    semi_diam_str: String,
    vd_str: String,
    inline_asph: Vec<String>,
}

fn split_p2p_row(raw_line: &str) -> Vec<&str> {
    let cleaned = raw_line.trim_end_matches(['\r', '\n']);
    if cleaned.contains('\t') { cleaned.split('\t').collect() } else { cleaned.split_whitespace().collect() }
}

fn normalize_p2p_surf_id(id: &str) -> String {
    id.trim().trim_end_matches('*').to_ascii_lowercase()
}

fn parse_p2p_distance_value(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("infinity") || t.eq_ignore_ascii_case("inf") {
        return Some(f64::INFINITY);
    }
    parse_optical_f64(t)
}

fn resolve_p2p_thickness(token: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    let t = token.trim();
    if t.is_empty() {
        return Ok(0.0);
    }
    if t.eq_ignore_ascii_case("infinity") || t.eq_ignore_ascii_case("inf") {
        return Ok(f64::INFINITY);
    }
    if let Some(v) = parse_optical_f64(t) {
        return Ok(v);
    }
    let (neg, key_raw) = match t.strip_prefix('-') {
        Some(rest) => (true, rest.trim()),
        None => (false, t),
    };
    let key = key_raw.to_ascii_lowercase();
    if let Some(&v) = vars.get(&key) {
        return Ok(if neg { -v } else { v });
    }
    Err(format!("unresolved thickness or variable distance '{t}'"))
}

fn parse_p2p_glass(nd_str: &str, vd_str: &str, line_no: usize) -> Result<Glass, OpticsError> {
    let nd_trim = nd_str.trim();
    if nd_trim.is_empty() || nd_trim == "-" || nd_trim.eq_ignore_ascii_case("air") {
        return Ok(Glass::air());
    }

    if let Some(nd) = parse_optical_f64(nd_trim) {
        if !nd.is_finite() {
            return Err(OpticsError::InvalidConfig(format!(
                "non-finite PhotonsToPhotos nd '{nd_trim}' on line {line_no}"
            )));
        }
        if nd <= 1.001 {
            return Ok(Glass::air());
        }
        let vd = match parse_optical_f64(vd_str.trim()) {
            Some(v) if v.is_finite() && v > 1.0 => v,
            _ => estimate_abbe_from_nd(nd),
        };
        return Ok(Glass::from_nd_vd(format!("Glass ({nd:.4}/{vd:.1})"), nd, vd));
    }

    lookup_optical_glass(nd_trim).ok_or_else(|| {
        OpticsError::InvalidConfig(format!("unrecognized PhotonsToPhotos glass or nd '{nd_trim}' on line {line_no}"))
    })
}

fn parse_fnumber_str(s: &str) -> Option<f64> {
    let cleaned = s.trim().trim_start_matches(['f', 'F', '/', ':']).trim();
    parse_optical_f64(cleaned).filter(|v| v.is_finite() && *v > 0.0)
}

// ---------------------------------------------------------------------------
// Post-processing, paraxial verification, and metadata synthesis
// ---------------------------------------------------------------------------

struct ImportedMetadata {
    title: Option<String>,
    formula_note: Option<String>,
    source_format: &'static str,
    enpd_mm: Option<f64>,
    fno_hint: Option<f64>,
}

fn finalize_imported_lens(
    mut surfaces: Vec<OpticalSurface>,
    mut explicit_semi: Vec<bool>,
    name_hint: &str,
    meta: ImportedMetadata,
) -> Result<LensPrescription, OpticsError> {
    if surfaces.is_empty() {
        return Err(OpticsError::InvalidConfig("imported prescription contains no optical surfaces".to_string()));
    }

    let has_glass_element = surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Refract { .. }) && !s.glass.is_air());
    if !has_glass_element {
        return Err(OpticsError::InvalidConfig(
            "imported prescription contains no refractive optical glass elements".to_string(),
        ));
    }

    // Fill missing or zero semi-diameters from neighboring surfaces before stop placement.
    let fallback_semi =
        meta.enpd_mm.filter(|d| d.is_finite() && *d > 0.0).map_or(15.0, |d| (d * 0.6).clamp(2.0, 200.0));
    fill_missing_semi_diameters(&mut surfaces, fallback_semi);

    // Ensure at least one aperture stop exists.
    if !surfaces.iter().any(|s| matches!(s.kind, SurfaceKind::Stop)) {
        insert_default_stop(&mut surfaces, &mut explicit_semi);
    }

    let stop_idx = surfaces.iter().position(|s| matches!(s.kind, SurfaceKind::Stop)).unwrap_or(0);

    // Run direct paraxial marginal trace to guarantee a real converging positive focal length
    // (avoiding `analyze_paraxial()`'s silent fallback on afocal/flat inputs).
    let (efl_mm, bfl_mm, y_heights) = paraxial_marginal_trace(&surfaces)?;
    if !efl_mm.is_finite() || efl_mm <= 0.5 || efl_mm > 50_000.0 {
        return Err(OpticsError::InvalidConfig(format!(
            "imported lens is not a valid converging system (EFL = {efl_mm:.2} mm)"
        )));
    }
    if !bfl_mm.is_finite() {
        return Err(OpticsError::InvalidConfig("imported lens has non-finite back focal length".to_string()));
    }

    // If the final surface has zero or non-positive thickness, place the sensor at paraxial BFL.
    if let Some(last) = surfaces.last_mut()
        && (!last.thickness_mm.is_finite() || last.thickness_mm <= 0.0)
    {
        last.thickness_mm = bfl_mm.max(1.0);
    }

    // Determine wide-open f-number from ENPD -> FNO -> paraxial mechanical aperture limit.
    let raw_f_number = if let Some(enpd) = meta.enpd_mm.filter(|d| d.is_finite() && *d > 0.0) {
        efl_mm / enpd
    } else if let Some(fno) = meta.fno_hint.filter(|f| f.is_finite() && *f > 0.0) {
        fno
    } else {
        infer_fnumber_from_apertures(efl_mm, &surfaces, &y_heights, stop_idx)
    };
    let max_aperture = round_f_number(raw_f_number.clamp(0.5, 22.0));

    // Ensure the mechanical stop and any inferred clear apertures accommodate `max_aperture`.
    let ep_radius_full = efl_mm / (2.0 * max_aperture);
    let stop_y = y_heights[stop_idx].abs().max(1e-6);
    let stop_radius_full = ep_radius_full * stop_y;

    if !explicit_semi[stop_idx] {
        surfaces[stop_idx].semi_diameter_mm = (stop_radius_full * 1.02).max(0.5);
    } else if surfaces[stop_idx].semi_diameter_mm < stop_radius_full {
        surfaces[stop_idx].semi_diameter_mm = stop_radius_full * 1.01;
    }

    for (i, surf) in surfaces.iter_mut().enumerate() {
        if !explicit_semi[i] {
            let needed = (ep_radius_full * y_heights[i].abs() * 1.12).max(1.0);
            if surf.semi_diameter_mm < needed {
                surf.semi_diameter_mm = needed;
            }
        }
    }

    let nominal_focal_mm = ((efl_mm * 10.0).round() / 10.0).max(1.0);
    let min_focus_m = ((nominal_focal_mm * 0.009).clamp(0.15, 2.5) * 20.0).round() / 20.0;
    let aperture_stops = build_aperture_stops(max_aperture);

    let full_name =
        meta.title.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(ToOwned::to_owned).unwrap_or_else(|| {
            let cleaned = name_hint.trim();
            if cleaned.is_empty() {
                format!("Imported {nominal_focal_mm:.0}mm {}", format_fstop(max_aperture))
            } else {
                cleaned.to_string()
            }
        });

    let short_name = make_short_name(&full_name, nominal_focal_mm);
    let id = format!("imported-{}", slugify(&full_name));
    let subtitle = format!("{nominal_focal_mm:.0}MM · {}", format_fstop(max_aperture));

    let mut lens = LensPrescription {
        id,
        brand: "IMPORT".to_string(),
        short_name,
        full_name,
        subtitle,
        formula_note: String::new(),
        elements: 0,
        groups: 0,
        nominal_focal_mm,
        max_aperture,
        min_focus_m,
        sensor_half_diag_mm: FULL_FRAME_HALF_DIAG_MM,
        aperture_stops,
        iris: IrisShape::new(9, 0.25),
        surfaces,
        character: LensCharacter {
            veiling_glare: 0.012,
            micro_contrast: 1.05,
            color_cast_rgb: [1.0, 1.0, 1.0],
            highlight_rolloff: 0.25,
            swirl_note: format!("Imported sequential prescription ({})", meta.source_format),
        },
        aberrations: AberrationOverrides::default(),
        perspective_mode: PerspectiveMode::Entocentric,
        hypercentric_strength: 0.0,
        entrance_pupil_override_mm: None,
        allow_unconstrained_aperture: false,
    };

    lens.recompute_element_counts();
    lens.formula_note = match meta.formula_note.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(note) => {
            format!("{}-Element / {}-Group · {note} ({})", lens.elements, lens.groups, meta.source_format)
        }
        None => format!("{}-Element / {}-Group ({})", lens.elements, lens.groups, meta.source_format),
    };

    // Final cross-check through `LensPrescription::analyze_paraxial`.
    let paraxial = lens.analyze_paraxial();
    if !paraxial.efl_mm.is_finite() || paraxial.efl_mm <= 0.0 {
        return Err(OpticsError::InvalidConfig(format!(
            "imported prescription failed paraxial validation (EFL = {:.2} mm)",
            paraxial.efl_mm
        )));
    }

    Ok(lens)
}

fn fill_missing_semi_diameters(surfaces: &mut [OpticalSurface], fallback: f64) {
    let n = surfaces.len();
    let valid: Vec<Option<f64>> = surfaces
        .iter()
        .map(|s| (s.semi_diameter_mm.is_finite() && s.semi_diameter_mm > 0.0).then_some(s.semi_diameter_mm))
        .collect();

    for i in 0..n {
        if valid[i].is_some() {
            continue;
        }
        let left = (0..i).rev().find_map(|j| valid[j]);
        let right = (i + 1..n).find_map(|j| valid[j]);
        surfaces[i].semi_diameter_mm = match (left, right) {
            (Some(l), Some(r)) => 0.5 * (l + r),
            (Some(l), None) => l,
            (None, Some(r)) => r,
            (None, None) => fallback,
        };
    }
}

fn insert_default_stop(surfaces: &mut Vec<OpticalSurface>, explicit_semi: &mut Vec<bool>) {
    let n = surfaces.len();
    let mid = n as f64 * 0.5;

    // Prefer the interior air gap with the narrowest clear semi-diameter (breaking ties near middle).
    let mut best_gap: Option<(usize, f64, f64)> = None;
    for i in 0..n.saturating_sub(1) {
        if surfaces[i].glass.is_air() && surfaces[i].thickness_mm > 1e-4 {
            let narrow_semi = surfaces[i].semi_diameter_mm.min(surfaces[i + 1].semi_diameter_mm);
            let dist_mid = (i as f64 - mid).abs();
            let better = match best_gap {
                None => true,
                Some((_, best_semi, best_dist)) => {
                    narrow_semi < best_semi - 1e-6 || ((narrow_semi - best_semi).abs() <= 1e-6 && dist_mid < best_dist)
                }
            };
            if better {
                best_gap = Some((i, narrow_semi, dist_mid));
            }
        }
    }

    if let Some((gap_idx, stop_semi, _)) = best_gap {
        let half_gap = surfaces[gap_idx].thickness_mm * 0.5;
        surfaces[gap_idx].thickness_mm = half_gap;
        surfaces.insert(gap_idx + 1, OpticalSurface::stop(half_gap, stop_semi));
        explicit_semi.insert(gap_idx + 1, false);
    } else {
        // Single element or cemented group without interior air gaps: place stop at the front.
        let front_semi = surfaces[0].semi_diameter_mm;
        let front_neg_sag = surfaces[0].kind.sag(front_semi).unwrap_or(0.0).min(0.0).abs();
        let clearance = if front_neg_sag > 1e-6 { front_neg_sag + 0.5 } else { 0.0 };
        surfaces.insert(0, OpticalSurface::stop(clearance, front_semi));
        explicit_semi.insert(0, false);
    }
}

fn paraxial_marginal_trace(surfaces: &[OpticalSurface]) -> Result<(f64, f64, Vec<f64>), OpticsError> {
    let n_surf = surfaces.len();
    let mut y = 1.0_f64;
    let mut u = 0.0_f64;
    let mut n_prev = 1.0_f64;
    let mut y_heights = Vec::with_capacity(n_surf);

    for (i, surf) in surfaces.iter().enumerate() {
        y_heights.push(y);
        let n_next = match surf.kind {
            SurfaceKind::Stop | SurfaceKind::Field(_) => n_prev,
            SurfaceKind::Refract { .. } => {
                let nn = surf.glass.refractive_index(LAMBDA_D_NM);
                let c = surf.kind.curvature();
                let phi = (nn - n_prev) * c;
                u = (n_prev * u - y * phi) / nn;
                nn
            }
        };
        if i + 1 < n_surf {
            if !surf.thickness_mm.is_finite() {
                return Err(OpticsError::InvalidConfig(format!(
                    "non-finite interior surface thickness at surface {i}"
                )));
            }
            y += surf.thickness_mm * u;
        }
        n_prev = n_next;
    }

    if !u.is_finite() || u.abs() < 1e-6 {
        return Err(OpticsError::InvalidConfig("imported prescription has zero optical power (afocal)".to_string()));
    }

    let efl = -1.0 / u;
    let bfl = -y / u;
    Ok((efl, bfl, y_heights))
}

fn infer_fnumber_from_apertures(efl_mm: f64, surfaces: &[OpticalSurface], y_heights: &[f64], stop_idx: usize) -> f64 {
    let stop_y = y_heights[stop_idx].abs();
    let r_ep_stop = if stop_y > 1e-6 { surfaces[stop_idx].semi_diameter_mm / stop_y } else { f64::INFINITY };

    let mut r_ep_min = r_ep_stop;
    for (surf, &y) in surfaces.iter().zip(y_heights) {
        let ay = y.abs();
        if ay > 1e-6 && surf.semi_diameter_mm > 0.0 {
            let candidate = surf.semi_diameter_mm / ay;
            if candidate < r_ep_min {
                r_ep_min = candidate;
            }
        }
    }

    if r_ep_min.is_finite() && r_ep_min > 0.05 { efl_mm / (2.0 * r_ep_min) } else { 2.8 }
}

fn round_f_number(f: f64) -> f64 {
    let clamped = f.clamp(0.5, 22.0);
    if clamped < 4.0 { (clamped * 20.0).round() / 20.0 } else { (clamped * 10.0).round() / 10.0 }
}

fn build_aperture_stops(max_aperture: f64) -> Vec<f32> {
    const STANDARD_STOPS: [f64; 11] = [0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0, 22.0];
    let mut stops = vec![max_aperture as f32];
    let upper_limit = if max_aperture <= 2.8 { 16.0 } else { 22.0 };
    for &s in &STANDARD_STOPS {
        if s > max_aperture * 1.09 && s <= upper_limit + 1e-6 {
            stops.push(s as f32);
        }
    }
    stops
}

fn format_fstop(f: f64) -> String {
    let hundredths = (f * 100.0).round() as i64 % 10;
    if hundredths == 0 { format!("f/{f:.1}") } else { format!("f/{f:.2}") }
}

fn make_short_name(full_name: &str, nominal_focal_mm: f64) -> String {
    let upper: String = full_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '-')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_uppercase();
    if upper.is_empty() {
        return format!("IMPORT {nominal_focal_mm:.0}");
    }
    if upper.len() <= 18 { upper } else { upper.chars().take(18).collect::<String>().trim_end().to_string() }
}

fn slugify(text: &str) -> String {
    let mut slug = String::with_capacity(text.len().min(48));
    let mut prev_dash = true;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && slug.len() < 48 {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() { "lens".to_string() } else { trimmed.to_string() }
}

fn file_stem_hint(filename: &str) -> String {
    // Handle both POSIX `/` and Windows `\` path separators cleanly on all platforms.
    let base = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
    let stem = Path::new(base).file_stem().and_then(|s| s.to_str()).unwrap_or(base).trim();
    if stem.is_empty() { "Imported Lens".to_string() } else { stem.replace('_', " ") }
}

// ---------------------------------------------------------------------------
// Generic numeric & string parsing helpers
// ---------------------------------------------------------------------------

fn rest_after_keyword(line: &str) -> &str {
    match line.find(char::is_whitespace) {
        Some(pos) => line[pos..].trim(),
        None => "",
    }
}

fn parse_optical_f64(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if let Ok(v) = t.parse::<f64>() {
        return Some(v);
    }
    // Support Fortran D-exponent notation (e.g. `1.25D-05`).
    if t.contains(['D', 'd']) && !t.eq_ignore_ascii_case("inf") && !t.eq_ignore_ascii_case("infinity") {
        let normalized = t.replace(['D', 'd'], "e");
        return normalized.parse::<f64>().ok();
    }
    None
}

fn parse_optional_zero_f64(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() || t == "-" {
        return Some(0.0);
    }
    parse_optical_f64(t).filter(|v| v.is_finite())
}

fn parse_radius_token(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("infinity")
        || t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("-infinity")
        || t.eq_ignore_ascii_case("-inf")
        || t.eq_ignore_ascii_case("+infinity")
        || t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("flat")
        || t.eq_ignore_ascii_case("plano")
    {
        return Some(0.0);
    }
    let v = parse_optical_f64(t)?;
    if v.is_nan() {
        None
    } else if !v.is_finite() {
        Some(0.0)
    } else {
        Some(v)
    }
}

// ---------------------------------------------------------------------------
// Empirical glass-line Abbe estimator and built-in optical glass catalog
// ---------------------------------------------------------------------------

/// Estimates a realistic photographic Abbe number `V_d` from `n_d` along the optical glass map
/// when a prescription (such as PBRT `.dat`) omits dispersion data.
fn estimate_abbe_from_nd(n_d: f64) -> f64 {
    const ANCHORS: [(f64, f64); 11] = [
        (1.44, 95.0),
        (1.48, 72.0),
        (1.52, 64.0),
        (1.58, 58.5),
        (1.62, 55.0),
        (1.67, 49.5),
        (1.72, 45.0),
        (1.76, 36.0),
        (1.80, 28.0),
        (1.85, 24.0),
        (1.95, 21.0),
    ];

    if n_d <= ANCHORS[0].0 {
        return ANCHORS[0].1;
    }
    let last = ANCHORS[ANCHORS.len() - 1];
    if n_d >= last.0 {
        return last.1;
    }
    for win in ANCHORS.windows(2) {
        let (n0, v0) = win[0];
        let (n1, v1) = win[1];
        if n_d >= n0 && n_d <= n1 {
            let t = (n_d - n0) / (n1 - n0);
            return v0 + t * (v1 - v0);
        }
    }
    50.0
}

fn strip_glass_vendor_prefix(name: &str) -> &str {
    for prefix in ["N-", "S-", "E-", "H-", "D-", "P-", "L-", "K-", "J-"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return rest;
        }
    }
    name
}

fn compact_alnum(s: &str) -> String {
    s.chars().filter(char::is_ascii_alphanumeric).collect()
}

fn parse_mil_glass_code(upper: &str) -> Option<Glass> {
    let digits: String = upper.chars().filter(char::is_ascii_digit).collect();
    if digits.len() != 6 || upper.chars().any(|c| !c.is_ascii_digit() && c != '.' && c != '-') {
        return None;
    }
    let nnn: u32 = digits[..3].parse().ok()?;
    let vvv: u32 = digits[3..].parse().ok()?;
    let n_d = if nnn < 300 { 2.0 + f64::from(nnn) / 1000.0 } else { 1.0 + f64::from(nnn) / 1000.0 };
    let v_d = f64::from(vvv) / 10.0;
    if (1.30..=2.30).contains(&n_d) && (10.0..=100.0).contains(&v_d) {
        Some(Glass::from_nd_vd(upper, n_d, v_d))
    } else {
        None
    }
}

struct GlassEntry {
    canonical: &'static str,
    key: &'static str,
    n_d: f64,
    v_d: f64,
    p_g_f: f64,
}

const GLASS_TABLE: &[GlassEntry] = &[
    // Schott optical glasses
    GlassEntry { canonical: "N-BK7", key: "BK7", n_d: 1.51680, v_d: 64.17, p_g_f: 0.5349 },
    GlassEntry { canonical: "N-SK16", key: "SK16", n_d: 1.62041, v_d: 60.32, p_g_f: 0.5427 },
    GlassEntry { canonical: "N-LAK9", key: "LAK9", n_d: 1.69100, v_d: 54.71, p_g_f: 0.5484 },
    GlassEntry { canonical: "N-LAF2", key: "LAF2", n_d: 1.74400, v_d: 44.85, p_g_f: 0.5641 },
    GlassEntry { canonical: "N-LASF44", key: "LASF44", n_d: 1.80420, v_d: 46.50, p_g_f: 0.5582 },
    GlassEntry { canonical: "N-LASF41", key: "LASF41", n_d: 1.83500, v_d: 43.13, p_g_f: 0.5638 },
    GlassEntry { canonical: "N-SF1", key: "SF1", n_d: 1.71736, v_d: 29.62, p_g_f: 0.6020 },
    GlassEntry { canonical: "N-SF6", key: "SF6", n_d: 1.80518, v_d: 25.36, p_g_f: 0.6149 },
    GlassEntry { canonical: "N-SF11", key: "SF11", n_d: 1.78472, v_d: 25.68, p_g_f: 0.6137 },
    GlassEntry { canonical: "N-SF57", key: "SF57", n_d: 1.84666, v_d: 23.78, p_g_f: 0.6204 },
    GlassEntry { canonical: "N-F2", key: "F2", n_d: 1.62004, v_d: 36.37, p_g_f: 0.5829 },
    GlassEntry { canonical: "N-BAF10", key: "BAF10", n_d: 1.67003, v_d: 47.11, p_g_f: 0.5629 },
    GlassEntry { canonical: "N-FK51A", key: "FK51A", n_d: 1.48656, v_d: 84.47, p_g_f: 0.5347 },
    GlassEntry { canonical: "N-FK5", key: "FK5", n_d: 1.48749, v_d: 70.41, p_g_f: 0.5304 },
    GlassEntry { canonical: "N-FK58", key: "FK58", n_d: 1.45600, v_d: 90.90, p_g_f: 0.5365 },
    GlassEntry { canonical: "N-PK51", key: "PK51", n_d: 1.52855, v_d: 76.98, p_g_f: 0.5403 },
    GlassEntry { canonical: "N-PK52A", key: "PK52A", n_d: 1.49700, v_d: 81.61, p_g_f: 0.5387 },
    GlassEntry { canonical: "N-K5", key: "K5", n_d: 1.52249, v_d: 59.48, p_g_f: 0.5439 },
    GlassEntry { canonical: "N-KF9", key: "KF9", n_d: 1.52346, v_d: 51.54, p_g_f: 0.5559 },
    GlassEntry { canonical: "N-BALF4", key: "BALF4", n_d: 1.57956, v_d: 53.87, p_g_f: 0.5522 },
    GlassEntry { canonical: "N-BALF5", key: "BALF5", n_d: 1.54739, v_d: 53.63, p_g_f: 0.5527 },
    GlassEntry { canonical: "N-BAF4", key: "BAF4", n_d: 1.60568, v_d: 43.72, p_g_f: 0.5701 },
    GlassEntry { canonical: "N-BAF51", key: "BAF51", n_d: 1.65224, v_d: 44.96, p_g_f: 0.5665 },
    GlassEntry { canonical: "N-BAF52", key: "BAF52", n_d: 1.60863, v_d: 46.60, p_g_f: 0.5646 },
    GlassEntry { canonical: "N-BAK1", key: "BAK1", n_d: 1.57250, v_d: 57.55, p_g_f: 0.5452 },
    GlassEntry { canonical: "N-BAK2", key: "BAK2", n_d: 1.53996, v_d: 59.71, p_g_f: 0.5425 },
    GlassEntry { canonical: "N-BAK4", key: "BAK4", n_d: 1.56883, v_d: 55.98, p_g_f: 0.5471 },
    GlassEntry { canonical: "N-SK2", key: "SK2", n_d: 1.60738, v_d: 56.65, p_g_f: 0.5467 },
    GlassEntry { canonical: "N-SK4", key: "SK4", n_d: 1.61272, v_d: 58.63, p_g_f: 0.5438 },
    GlassEntry { canonical: "N-SK5", key: "SK5", n_d: 1.58913, v_d: 61.27, p_g_f: 0.5403 },
    GlassEntry { canonical: "N-SK10", key: "SK10", n_d: 1.62280, v_d: 57.03, p_g_f: 0.5466 },
    GlassEntry { canonical: "N-SK11", key: "SK11", n_d: 1.56384, v_d: 60.80, p_g_f: 0.5415 },
    GlassEntry { canonical: "N-SK14", key: "SK14", n_d: 1.60311, v_d: 60.60, p_g_f: 0.5415 },
    GlassEntry { canonical: "N-SSK2", key: "SSK2", n_d: 1.62229, v_d: 53.27, p_g_f: 0.5528 },
    GlassEntry { canonical: "N-SSK5", key: "SSK5", n_d: 1.65844, v_d: 50.88, p_g_f: 0.5561 },
    GlassEntry { canonical: "N-SSK8", key: "SSK8", n_d: 1.61773, v_d: 49.83, p_g_f: 0.5597 },
    GlassEntry { canonical: "N-LAK7", key: "LAK7", n_d: 1.65160, v_d: 58.52, p_g_f: 0.5433 },
    GlassEntry { canonical: "N-LAK8", key: "LAK8", n_d: 1.71300, v_d: 53.83, p_g_f: 0.5493 },
    GlassEntry { canonical: "N-LAK10", key: "LAK10", n_d: 1.72003, v_d: 50.62, p_g_f: 0.5535 },
    GlassEntry { canonical: "N-LAK12", key: "LAK12", n_d: 1.67790, v_d: 55.20, p_g_f: 0.5476 },
    GlassEntry { canonical: "N-LAK14", key: "LAK14", n_d: 1.69680, v_d: 55.41, p_g_f: 0.5464 },
    GlassEntry { canonical: "N-LAK21", key: "LAK21", n_d: 1.64050, v_d: 60.10, p_g_f: 0.5419 },
    GlassEntry { canonical: "N-LAK22", key: "LAK22", n_d: 1.65113, v_d: 55.89, p_g_f: 0.5475 },
    GlassEntry { canonical: "N-LAK33", key: "LAK33", n_d: 1.75393, v_d: 52.27, p_g_f: 0.5504 },
    GlassEntry { canonical: "N-LAF3", key: "LAF3", n_d: 1.71700, v_d: 47.92, p_g_f: 0.5588 },
    GlassEntry { canonical: "N-LAF7", key: "LAF7", n_d: 1.74950, v_d: 34.82, p_g_f: 0.5882 },
    GlassEntry { canonical: "N-LAF21", key: "LAF21", n_d: 1.78800, v_d: 47.49, p_g_f: 0.5569 },
    GlassEntry { canonical: "N-LAF33", key: "LAF33", n_d: 1.78590, v_d: 44.20, p_g_f: 0.5625 },
    GlassEntry { canonical: "N-LAF34", key: "LAF34", n_d: 1.77250, v_d: 49.62, p_g_f: 0.5529 },
    GlassEntry { canonical: "N-LASF9", key: "LASF9", n_d: 1.85025, v_d: 32.17, p_g_f: 0.5944 },
    GlassEntry { canonical: "N-LASF31A", key: "LASF31A", n_d: 1.88300, v_d: 40.76, p_g_f: 0.5691 },
    GlassEntry { canonical: "N-LASF40", key: "LASF40", n_d: 1.83404, v_d: 37.30, p_g_f: 0.5798 },
    GlassEntry { canonical: "N-LASF43", key: "LASF43", n_d: 1.80610, v_d: 40.61, p_g_f: 0.5718 },
    GlassEntry { canonical: "N-LASF46A", key: "LASF46A", n_d: 1.90366, v_d: 31.32, p_g_f: 0.5959 },
    GlassEntry { canonical: "N-LF5", key: "LF5", n_d: 1.58144, v_d: 40.85, p_g_f: 0.5750 },
    GlassEntry { canonical: "N-F5", key: "F5", n_d: 1.60342, v_d: 38.03, p_g_f: 0.5800 },
    GlassEntry { canonical: "N-BASF2", key: "BASF2", n_d: 1.66446, v_d: 35.83, p_g_f: 0.5858 },
    GlassEntry { canonical: "N-BASF64", key: "BASF64", n_d: 1.70400, v_d: 39.38, p_g_f: 0.5777 },
    GlassEntry { canonical: "N-SF2", key: "SF2", n_d: 1.64769, v_d: 33.82, p_g_f: 0.5900 },
    GlassEntry { canonical: "N-SF4", key: "SF4", n_d: 1.75513, v_d: 27.38, p_g_f: 0.6085 },
    GlassEntry { canonical: "N-SF5", key: "SF5", n_d: 1.67271, v_d: 32.25, p_g_f: 0.5944 },
    GlassEntry { canonical: "N-SF8", key: "SF8", n_d: 1.68894, v_d: 31.31, p_g_f: 0.5969 },
    GlassEntry { canonical: "N-SF10", key: "SF10", n_d: 1.72828, v_d: 28.53, p_g_f: 0.6054 },
    GlassEntry { canonical: "N-SF14", key: "SF14", n_d: 1.76182, v_d: 26.53, p_g_f: 0.6119 },
    GlassEntry { canonical: "N-SF15", key: "SF15", n_d: 1.69892, v_d: 30.20, p_g_f: 0.6001 },
    GlassEntry { canonical: "N-SF56A", key: "SF56A", n_d: 1.78470, v_d: 26.08, p_g_f: 0.6130 },
    GlassEntry { canonical: "N-SF66", key: "SF66", n_d: 1.92286, v_d: 20.88, p_g_f: 0.6317 },
    GlassEntry { canonical: "N-KZFS4", key: "KZFS4", n_d: 1.61336, v_d: 44.49, p_g_f: 0.5620 },
    GlassEntry { canonical: "N-KZFS11", key: "KZFS11", n_d: 1.63775, v_d: 42.41, p_g_f: 0.5655 },
    // Ohara optical glasses
    GlassEntry { canonical: "S-FPL51", key: "FPL51", n_d: 1.49700, v_d: 81.54, p_g_f: 0.5375 },
    GlassEntry { canonical: "S-FPL53", key: "FPL53", n_d: 1.43875, v_d: 94.94, p_g_f: 0.5343 },
    GlassEntry { canonical: "S-FPL55", key: "FPL55", n_d: 1.43875, v_d: 94.66, p_g_f: 0.5345 },
    GlassEntry { canonical: "S-BSL7", key: "BSL7", n_d: 1.51633, v_d: 64.14, p_g_f: 0.5353 },
    GlassEntry { canonical: "S-BSM16", key: "BSM16", n_d: 1.62041, v_d: 60.32, p_g_f: 0.5426 },
    GlassEntry { canonical: "S-BSM18", key: "BSM18", n_d: 1.63854, v_d: 55.38, p_g_f: 0.5485 },
    GlassEntry { canonical: "S-BSM22", key: "BSM22", n_d: 1.62280, v_d: 57.05, p_g_f: 0.5464 },
    GlassEntry { canonical: "S-BAL35", key: "BAL35", n_d: 1.58913, v_d: 61.14, p_g_f: 0.5406 },
    GlassEntry { canonical: "S-LAL7", key: "LAL7", n_d: 1.65160, v_d: 58.55, p_g_f: 0.5427 },
    GlassEntry { canonical: "S-LAL8", key: "LAL8", n_d: 1.71300, v_d: 53.87, p_g_f: 0.5489 },
    GlassEntry { canonical: "S-LAL10", key: "LAL10", n_d: 1.72000, v_d: 50.23, p_g_f: 0.5521 },
    GlassEntry { canonical: "S-LAL12", key: "LAL12", n_d: 1.67790, v_d: 55.34, p_g_f: 0.5472 },
    GlassEntry { canonical: "S-LAL14", key: "LAL14", n_d: 1.69680, v_d: 55.53, p_g_f: 0.5453 },
    GlassEntry { canonical: "S-LAL18", key: "LAL18", n_d: 1.72916, v_d: 54.68, p_g_f: 0.5453 },
    GlassEntry { canonical: "S-LAH55", key: "LAH55", n_d: 1.83481, v_d: 42.73, p_g_f: 0.5648 },
    GlassEntry { canonical: "S-LAH58", key: "LAH58", n_d: 1.88300, v_d: 40.76, p_g_f: 0.5667 },
    GlassEntry { canonical: "S-LAH60", key: "LAH60", n_d: 1.83400, v_d: 37.16, p_g_f: 0.5776 },
    GlassEntry { canonical: "S-LAH64", key: "LAH64", n_d: 1.78800, v_d: 47.37, p_g_f: 0.5559 },
    GlassEntry { canonical: "S-LAH65", key: "LAH65", n_d: 1.80400, v_d: 46.58, p_g_f: 0.5573 },
    GlassEntry { canonical: "S-LAH66", key: "LAH66", n_d: 1.77250, v_d: 49.60, p_g_f: 0.5521 },
    GlassEntry { canonical: "S-LAH79", key: "LAH79", n_d: 2.00330, v_d: 28.27, p_g_f: 0.5980 },
    GlassEntry { canonical: "S-TIH6", key: "TIH6", n_d: 1.80518, v_d: 25.42, p_g_f: 0.6161 },
    GlassEntry { canonical: "S-TIH10", key: "TIH10", n_d: 1.72825, v_d: 28.46, p_g_f: 0.6075 },
    GlassEntry { canonical: "S-TIH11", key: "TIH11", n_d: 1.78472, v_d: 25.68, p_g_f: 0.6162 },
    GlassEntry { canonical: "S-TIH14", key: "TIH14", n_d: 1.76182, v_d: 26.52, p_g_f: 0.6136 },
    GlassEntry { canonical: "S-TIH53", key: "TIH53", n_d: 1.84666, v_d: 23.78, p_g_f: 0.6207 },
    GlassEntry { canonical: "S-TIM2", key: "TIM2", n_d: 1.62004, v_d: 36.26, p_g_f: 0.5880 },
    GlassEntry { canonical: "S-TIM8", key: "TIM8", n_d: 1.59551, v_d: 39.24, p_g_f: 0.5804 },
    GlassEntry { canonical: "S-TIM22", key: "TIM22", n_d: 1.64769, v_d: 33.79, p_g_f: 0.5939 },
    GlassEntry { canonical: "S-TIM25", key: "TIM25", n_d: 1.67270, v_d: 32.10, p_g_f: 0.5988 },
    GlassEntry { canonical: "S-TIM28", key: "TIM28", n_d: 1.68893, v_d: 31.07, p_g_f: 0.6004 },
    GlassEntry { canonical: "S-NBH5", key: "NBH5", n_d: 1.65412, v_d: 39.68, p_g_f: 0.5737 },
    GlassEntry { canonical: "S-NBH8", key: "NBH8", n_d: 1.72047, v_d: 34.71, p_g_f: 0.5835 },
    GlassEntry { canonical: "S-NBH51", key: "NBH51", n_d: 1.74950, v_d: 35.33, p_g_f: 0.5819 },
    GlassEntry { canonical: "S-NBH53", key: "NBH53", n_d: 1.73800, v_d: 32.26, p_g_f: 0.5900 },
    GlassEntry { canonical: "S-PHM52", key: "PHM52", n_d: 1.61800, v_d: 63.33, p_g_f: 0.5441 },
    // Hoya optical glasses
    GlassEntry { canonical: "FCD1", key: "FCD1", n_d: 1.49700, v_d: 81.61, p_g_f: 0.5388 },
    GlassEntry { canonical: "FCD100", key: "FCD100", n_d: 1.43700, v_d: 95.10, p_g_f: 0.5326 },
    GlassEntry { canonical: "TAFD5", key: "TAFD5", n_d: 1.83500, v_d: 42.98, p_g_f: 0.5637 },
    GlassEntry { canonical: "TAFD30", key: "TAFD30", n_d: 1.88300, v_d: 40.80, p_g_f: 0.5665 },
    GlassEntry { canonical: "TAFD55", key: "TAFD55", n_d: 2.00100, v_d: 29.13, p_g_f: 0.5997 },
    GlassEntry { canonical: "TAF3", key: "TAF3", n_d: 1.80420, v_d: 46.50, p_g_f: 0.5579 },
    GlassEntry { canonical: "LAC8", key: "LAC8", n_d: 1.71300, v_d: 53.83, p_g_f: 0.5487 },
    GlassEntry { canonical: "LAC9", key: "LAC9", n_d: 1.69100, v_d: 54.70, p_g_f: 0.5477 },
    GlassEntry { canonical: "LAC10", key: "LAC10", n_d: 1.72000, v_d: 50.34, p_g_f: 0.5521 },
    GlassEntry { canonical: "LAC14", key: "LAC14", n_d: 1.69680, v_d: 55.46, p_g_f: 0.5459 },
    GlassEntry { canonical: "FDS90", key: "FDS90", n_d: 1.84666, v_d: 23.78, p_g_f: 0.6203 },
    GlassEntry { canonical: "E-FD6", key: "FD6", n_d: 1.80518, v_d: 25.46, p_g_f: 0.6157 },
    GlassEntry { canonical: "FD10", key: "FD10", n_d: 1.72825, v_d: 28.32, p_g_f: 0.6064 },
    GlassEntry { canonical: "E-FD11", key: "FD11", n_d: 1.78472, v_d: 25.72, p_g_f: 0.6143 },
    GlassEntry { canonical: "FL5", key: "FL5", n_d: 1.58144, v_d: 40.89, p_g_f: 0.5767 },
    GlassEntry { canonical: "BSC7", key: "BSC7", n_d: 1.51680, v_d: 64.20, p_g_f: 0.5349 },
    GlassEntry { canonical: "BACD5", key: "BACD5", n_d: 1.58913, v_d: 61.25, p_g_f: 0.5403 },
    GlassEntry { canonical: "BACD16", key: "BACD16", n_d: 1.62041, v_d: 60.34, p_g_f: 0.5426 },
    // CDGM optical glasses
    GlassEntry { canonical: "H-K9L", key: "K9L", n_d: 1.51680, v_d: 64.17, p_g_f: 0.5349 },
    GlassEntry { canonical: "H-FK61", key: "FK61", n_d: 1.49700, v_d: 81.61, p_g_f: 0.5387 },
    GlassEntry { canonical: "H-FK95N", key: "FK95N", n_d: 1.43700, v_d: 95.10, p_g_f: 0.5343 },
    GlassEntry { canonical: "H-ZF1", key: "ZF1", n_d: 1.64769, v_d: 33.85, p_g_f: 0.5900 },
    GlassEntry { canonical: "H-ZF2", key: "ZF2", n_d: 1.67270, v_d: 32.21, p_g_f: 0.5944 },
    GlassEntry { canonical: "H-ZF6", key: "ZF6", n_d: 1.75520, v_d: 27.58, p_g_f: 0.6085 },
    GlassEntry { canonical: "H-ZF13", key: "ZF13", n_d: 1.78472, v_d: 25.76, p_g_f: 0.6137 },
    GlassEntry { canonical: "H-ZF52", key: "ZF52", n_d: 1.84666, v_d: 23.78, p_g_f: 0.6204 },
    GlassEntry { canonical: "H-LAK1", key: "LAK1", n_d: 1.65160, v_d: 58.55, p_g_f: 0.5427 },
    GlassEntry { canonical: "H-LAK2", key: "LAK2", n_d: 1.69100, v_d: 54.71, p_g_f: 0.5484 },
    GlassEntry { canonical: "H-LAK7A", key: "LAK7A", n_d: 1.65160, v_d: 58.40, p_g_f: 0.5433 },
    GlassEntry { canonical: "H-LAF50B", key: "LAF50B", n_d: 1.77250, v_d: 49.62, p_g_f: 0.5529 },
    GlassEntry { canonical: "H-ZLAF50D", key: "ZLAF50D", n_d: 1.80420, v_d: 46.50, p_g_f: 0.5582 },
    GlassEntry { canonical: "H-ZLAF52", key: "ZLAF52", n_d: 1.80400, v_d: 46.57, p_g_f: 0.5582 },
    GlassEntry { canonical: "H-ZLAF68", key: "ZLAF68", n_d: 1.88300, v_d: 40.76, p_g_f: 0.5691 },
    // Optical polymers
    GlassEntry { canonical: "PMMA", key: "PMMA", n_d: 1.49176, v_d: 57.44, p_g_f: 0.5419 },
    GlassEntry { canonical: "POLYCARB", key: "POLYCARB", n_d: 1.58547, v_d: 29.91, p_g_f: 0.6040 },
    GlassEntry { canonical: "ZEONEX", key: "ZEONEX", n_d: 1.53116, v_d: 56.04, p_g_f: 0.5430 },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::zeiss_planar_50;
    use crate::trace::{Ray3, trace_ray};

    // Classic 50mm f/2.0 Double-Gauss (US Patent 2,532,751 / PBRT dgauss scaled to 50mm).
    const PBRT_DGAUSS_50MM: &str = "\
# Double-Gauss 50mm f/2.0 (6 elements / 4 groups)
# radius   axpos    N      aperture
29.475     3.760    1.670  25.2
84.830     0.120    1.0    25.2
19.275     4.025    1.670  23.0
40.770     3.275    1.699  23.0
12.750     5.705    1.0    18.0
0.0        4.500    0.0    17.1
-14.495    1.180    1.603  17.0
40.770     6.065    1.658  20.0
-20.385    0.190    1.0    20.0
437.065    3.220    1.717  20.0
-39.730    36.114   1.0    20.0
";

    fn encode_utf16_le_with_bom(s: &str) -> Vec<u8> {
        let mut out = vec![0xFF, 0xFE];
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }

    fn encode_utf16_be_with_bom(s: &str) -> Vec<u8> {
        let mut out = vec![0xFE, 0xFF];
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_be_bytes());
        }
        out
    }

    #[test]
    fn import_pbrt_double_gauss_matches_optical_properties_and_traces_rays() {
        let lens = import_pbrt_dat(PBRT_DGAUSS_50MM, "Double Gauss 50mm").expect("valid PBRT Double-Gauss");
        assert_eq!(lens.brand, "IMPORT");
        assert_eq!(lens.id, "imported-double-gauss-50mm");
        assert_eq!(lens.elements, 6);
        assert_eq!(lens.groups, 4);
        assert_eq!(lens.stop_index(), Some(5));

        let p = lens.analyze_paraxial();
        let efl_err = ((p.efl_mm - 50.0) / 50.0).abs();
        assert!(efl_err < 0.01, "expected EFL ~50mm within 1%, got {:.3}mm", p.efl_mm);
        assert!(p.bfl_mm > 25.0, "expected positive BFL > 25mm, got {:.3}mm", p.bfl_mm);
        assert!((lens.max_aperture - 2.0).abs() <= 0.15, "expected ~f/2.0, got f/{:.2}", lens.max_aperture);

        // Verify PBRT full diameter -> semi-diameter conversion (`25.2 / 2 = 12.6`).
        assert!((lens.surfaces[0].semi_diameter_mm - 12.6).abs() < 1e-9);

        // Trace on-axis marginal ray cleanly through the imported prescription.
        let sensor_z = lens.sensor_z_mm(f64::INFINITY);
        let ray = Ray3::new([0.0, p.entrance_pupil_radius_mm * 0.7, -50.0], [0.0, 0.0, 1.0]);
        let hit = trace_ray(&lens, ray, LAMBDA_D_NM, p.stop_radius_full_mm, 1.0, sensor_z);
        assert!(hit.is_some(), "marginal ray must trace cleanly through imported PBRT lens");
    }

    #[test]
    fn import_pbrt_with_explicit_abbe_and_interior_air_stop() {
        let dat = "\
# Cooke Triplet 50mm with optional 5th Abbe column and ior=1.0 interior stop
22.0135  3.2589  1.62041  19.0  60.32
-435.760 6.0076  1.0      19.0
-22.2133 0.9997  1.61659  15.0  36.63
20.2919  2.0000  1.0      14.5
0.0      2.7504  1.0      13.6
79.6836  2.9521  1.62041  18.0  60.32
-18.3953 0.0     1.0      18.0
";
        let lens = import_pbrt_dat(dat, "Cooke Triplet").expect("valid PBRT triplet");
        assert_eq!(lens.elements, 3);
        assert_eq!(lens.groups, 3);
        assert_eq!(lens.stop_index(), Some(4));
        assert!((lens.surfaces[0].glass.v_d - 60.32).abs() < 1e-6);
        assert!((lens.surfaces[2].glass.v_d - 36.63).abs() < 1e-6);

        // Final surface thickness was 0.0 in input -> filled automatically from paraxial BFL.
        let p = lens.analyze_paraxial();
        assert!(p.bfl_mm > 30.0);
        assert!((lens.surfaces.last().unwrap().thickness_mm - p.bfl_mm).abs() < 1e-6);
    }

    #[test]
    fn import_zemax_utf8_and_utf16le_with_asphere_stop_on_glass_cm_units_and_glasses() {
        // Cooke 50mm triplet in CM units with:
        // - ENPD declared before UNIT CM (verifies order-independent unit scaling)
        // - Named Schott glass (`N-SK16`), `___BLANK` explicit nd/vd, and `""` model glass
        // - Zero-tilt COORDBRK skipped cleanly
        // - STOP placed directly on a convex curved EVENASPH glass surface (SURF 6),
        //   emitting a zero-thickness Stop immediately ahead of the refractive asphere!
        let zmx_cm = "\
VERS 190513 258 36214
MODE SEQ
NAME Triplet Test 50mm ASPH
NOTE 0 Experimental CM-unit aspheric triplet
ENPD 1.785714
UNIT CM X W X CM MR CPMM
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
  DIAM 0.0
SURF 1
  TYPE STANDARD
  CURV 0.454266
  DISZ 0.32589
  GLAS N-SK16 0 0 0 0 0 0
  DIAM 0.95
SURF 2
  TYPE STANDARD
  CURV -0.022948
  DISZ 0.60076
  DIAM 0.95
SURF 3
  TYPE STANDARD
  CURV -0.450181
  DISZ 0.09997
  GLAS ___BLANK 1 0 1.62004 36.37 0 0 0 0 0 0
  DIAM 0.75
SURF 4
  TYPE STANDARD
  CURV 0.492807
  DISZ 0.47504
  DIAM 0.75
SURF 5
  TYPE COORDBRK
  DISZ 0.0
  PARM 1 0.0
  PARM 2 0.0
  PARM 3 0.0
  PARM 4 0.0
  PARM 5 0.0
SURF 6
  STOP
  TYPE EVENASPH
  CURV 0.125496
  DISZ 0.29521
  GLAS \"\" 0 0 1.62041 60.32 0 0 0 0 0 0
  DIAM 0.90
  CONI -0.35
  PARM 1 0.0
  PARM 2 1.5E-4
  PARM 3 -2.0E-6
SURF 7
  TYPE STANDARD
  CURV -0.543617
  DISZ 4.22
  DIAM 0.90
SURF 8
  TYPE STANDARD
  CURV 0.0
  DISZ 0.0
  DIAM 2.1633
";

        let zmx_mm = "\
MODE SEQ
NAME Triplet Test 50mm ASPH
NOTE 0 Experimental CM-unit aspheric triplet
UNIT MM
ENPD 17.85714
SURF 0
  CURV 0.0
  DISZ INFINITY
SURF 1
  CURV 0.0454266
  DISZ 3.2589
  GLAS N-SK16
  DIAM 9.5
SURF 2
  CURV -0.0022948
  DISZ 6.0076
  DIAM 9.5
SURF 3
  CURV -0.0450181
  DISZ 0.9997
  GLAS ___BLANK 1 0 1.62004 36.37
  DIAM 7.5
SURF 4
  CURV 0.0492807
  DISZ 4.7504
  DIAM 7.5
SURF 5
  STOP
  TYPE EVENASPH
  CURV 0.0125496
  DISZ 2.9521
  GLAS \"\" 0 0 1.62041 60.32
  DIAM 9.0
  CONI -0.35
  PARM 2 1.5E-7
  PARM 3 -2.0E-11
SURF 6
  CURV -0.0543617
  DISZ 42.2
  DIAM 9.0
SURF 7
  CURV 0.0
  DISZ 0.0
  DIAM 21.633
";

        let lens_utf8 = import_zemax_zmx(zmx_cm, "fallback").expect("UTF-8 Zemax import");
        let lens_mm = import_zemax_zmx(zmx_mm, "fallback").expect("MM Zemax import");
        let utf16le_bytes = encode_utf16_le_with_bom(zmx_cm);
        let lens_utf16le = import_zemax_zmx_bytes(&utf16le_bytes, "triplet.zmx").expect("UTF-16LE Zemax import");
        let utf16be_bytes = encode_utf16_be_with_bom(zmx_cm);
        let lens_utf16be = import_lens_from_bytes(&utf16be_bytes, "triplet.zmx").expect("UTF-16BE auto dispatch");
        let mut utf8_bom_bytes = vec![0xEF, 0xBB, 0xBF];
        utf8_bom_bytes.extend_from_slice(zmx_cm.as_bytes());
        let lens_utf8_bom = import_zemax_zmx_bytes(&utf8_bom_bytes, "triplet.zmx").expect("UTF-8 BOM Zemax import");

        assert_eq!(lens_utf8, lens_utf16le);
        assert_eq!(lens_utf8, lens_utf16be);
        assert_eq!(lens_utf8, lens_utf8_bom);

        // Verify UNIT CM conversion matches the equivalent UNIT MM prescription to machine precision.
        assert_eq!(lens_utf8.surfaces.len(), lens_mm.surfaces.len());
        for (a, b) in lens_utf8.surfaces.iter().zip(&lens_mm.surfaces) {
            assert!((a.thickness_mm - b.thickness_mm).abs() < 1e-9);
            assert!((a.semi_diameter_mm - b.semi_diameter_mm).abs() < 1e-9);
            assert!((a.kind.curvature() - b.kind.curvature()).abs() < 1e-12);
            assert!((a.glass.n_d - b.glass.n_d).abs() < 1e-12);
        }

        assert_eq!(lens_utf8.full_name, "Triplet Test 50mm ASPH");
        assert_eq!(lens_utf8.brand, "IMPORT");
        assert_eq!(lens_utf8.elements, 3);
        assert_eq!(lens_utf8.groups, 3);
        assert!(lens_utf8.formula_note.contains("Experimental CM-unit aspheric triplet"));

        // Verify STOP on SURF 6 emitted zero-thickness Stop immediately BEFORE SURF 6's refractive asphere.
        let stop_idx = lens_utf8.stop_index().expect("stop present");
        assert_eq!(stop_idx, 4);
        assert_eq!(lens_utf8.surfaces[stop_idx].thickness_mm, 0.0);
        let asph_surf = &lens_utf8.surfaces[stop_idx + 1];
        assert!(!asph_surf.glass.is_air());
        assert!((asph_surf.glass.n_d - 1.62041).abs() < 1e-6);
        assert!((asph_surf.glass.v_d - 60.32).abs() < 1e-6);
        match asph_surf.kind {
            SurfaceKind::Refract { asphere: Some(a), .. } => {
                assert!((a.conic - (-0.35)).abs() < 1e-12);
                assert!((a.a4 - 1.5e-7).abs() < 1e-15);
                assert!((a.a6 - (-2.0e-11)).abs() < 1e-18);
            }
            other => panic!("expected asphere surface after stop, got {other:?}"),
        }

        // Verify ___BLANK explicit nd/vd on SURF 3 (index 2).
        assert!((lens_utf8.surfaces[2].glass.n_d - 1.62004).abs() < 1e-6);
        assert!((lens_utf8.surfaces[2].glass.v_d - 36.37).abs() < 1e-6);

        // Verify ENPD (1.785714 cm = 17.85714 mm) -> max_aperture = efl / 17.85714 ≈ 2.8.
        let p = lens_utf8.analyze_paraxial();
        assert!((p.efl_mm - 50.0).abs() < 0.75, "expected EFL ~50mm, got {:.3}", p.efl_mm);
        assert!((lens_utf8.max_aperture - 2.8).abs() <= 0.1, "expected ~f/2.8, got f/{:.2}", lens_utf8.max_aperture);

        // Trace a real marginal ray cleanly through the imported Zemax lens with stop-on-asphere.
        let sensor_z = lens_utf8.sensor_z_mm(f64::INFINITY);
        let ray = Ray3::new([0.0, p.entrance_pupil_radius_mm * 0.75, -50.0], [0.0, 0.0, 1.0]);
        assert!(trace_ray(&lens_utf8, ray, LAMBDA_D_NM, p.stop_radius_full_mm, 1.0, sensor_z).is_some());
    }

    #[test]
    fn import_zemax_fno_fallback_and_glass_table_coverage() {
        for name in [
            "N-BK7",
            "BK7",
            "n-sk16",
            "S-FPL53",
            "S-FPL51",
            "FCD1",
            "FCD100",
            "CAF2",
            "N-FK51A",
            "N-LASF31A",
            "LASF31",
            "S-LAH79",
            "S-TIH53",
            "S-NBH53",
            "TAFD55",
            "E-FD6",
            "FD6",
            "FDS90",
            "SILICA",
            "F_SILICA",
            "JGS1",
            "WATER",
            "517642",
        ] {
            let g = lookup_optical_glass(name).unwrap_or_else(|| panic!("missing glass '{name}'"));
            assert!(!g.is_air() && g.n_d > 1.3 && g.v_d > 20.0, "bad constants for {name}: {g:?}");
        }

        // Test FNO fallback when ENPD is absent and final surface has DISZ 0.
        let zmx = "\
MODE SEQ
UNIT MM
FNO 4.0
SURF 0
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  CURV 0
  DISZ 0.5
  DIAM 10.0
SURF 2
  CURV 0.016
  DISZ 5.0
  GLAS S-FPL53
  DIAM 12.0
SURF 3
  CURV -0.025
  DISZ 1.5
  GLAS N-SF57
  DIAM 12.0
SURF 4
  CURV -0.005
  DISZ 0.0
  DIAM 12.0
";
        let lens = import_zemax_zmx(zmx, "APO Doublet").expect("FNO fallback doublet");
        assert_eq!(lens.elements, 2);
        assert_eq!(lens.groups, 1);
        assert!((lens.max_aperture - 4.0).abs() < 1e-6);
        let p = lens.analyze_paraxial();
        assert!(p.efl_mm > 10.0);
        assert!((lens.surfaces.last().unwrap().thickness_mm - p.bfl_mm.max(1.0)).abs() < 1e-6);
    }

    #[test]
    fn import_photonstophotos_with_sections_variable_distances_and_asphere() {
        let p2p = "\
[descriptive data]
title\tZeiss Planar 50mm f/1.4 Benchmark
patent\tUS3874771

[constants]
AsphericOddCount\t0
AsphericEvenCount\t4

[variable distances]
d0\tInfinity\t450.0
d6\t5.660\t5.660
d14\t34.270\t39.800

[lens data]
1\t48.817\t4.754\t1.80420\t19.87\t46.50
2\t509.283\t0.476\t\t19.65
3\t30.176\t5.907\t1.69100\t17.12\t54.71
4\t54.928\t1.763\t\t16.22
5\t120.755\t2.367\t1.71736\t15.90\t29.62
6\t22.515\t5.212\t\t13.65
AS\tInfinity\td6\t\t12.99
8\t-20.223\t3.126\t1.71736\t13.38\t29.62
9\t153.649\t6.360\t1.80420\t15.65\t46.50
10\t-29.227\t0.476\t\t15.78
11\t-272.762\t2.773\t1.80420\t16.35\t46.50
12\t-60.763\t0.476\t\t16.39
13*\t98.445\t3.023\t1.69100\t16.33\t54.71
14\t-193.019\td14\t\t16.11
FS\tInfinity\t0\t\t21.633

[aspheric data]
13\t-0.25\t2.1e-8\t-1.2e-11\t3.0e-15\t0.0
";

        let lens = import_lens_from_bytes(p2p.as_bytes(), "planar_bench.txt").expect("PhotonsToPhotos import");
        assert_eq!(lens.full_name, "Zeiss Planar 50mm f/1.4 Benchmark");
        assert_eq!(lens.elements, 7);
        assert_eq!(lens.groups, 6);
        assert_eq!(lens.stop_index(), Some(6));
        assert!(lens.formula_note.contains("US3874771"));

        // Verify variable distance substitution for `d6` and `d14`.
        assert!((lens.surfaces[6].thickness_mm - 5.660).abs() < 1e-6);
        assert!((lens.surfaces.last().unwrap().thickness_mm - 34.270).abs() < 1e-6);

        // Verify `[aspheric data]` matched surface `13*` (index 12).
        match lens.surfaces[12].kind {
            SurfaceKind::Refract { asphere: Some(a), .. } => {
                assert!((a.conic - (-0.25)).abs() < 1e-12);
                assert!((a.a4 - 2.1e-8).abs() < 1e-15);
                assert!((a.a6 - (-1.2e-11)).abs() < 1e-18);
                assert!((a.a8 - 3.0e-15).abs() < 1e-22);
            }
            other => panic!("expected aspheric surface 13, got {other:?}"),
        }

        let p = lens.analyze_paraxial();
        assert!((p.efl_mm - 50.0).abs() < 0.75, "expected EFL ~50mm, got {:.3}", p.efl_mm);
        assert!((lens.max_aperture - 1.4).abs() <= 0.1, "expected ~f/1.4, got f/{:.2}", lens.max_aperture);

        let sensor_z = lens.sensor_z_mm(f64::INFINITY);
        let ray = Ray3::new([0.0, p.entrance_pupil_radius_mm * 0.8, -50.0], [0.0, 0.0, 1.0]);
        assert!(trace_ray(&lens, ray, LAMBDA_D_NM, p.stop_radius_full_mm, 1.0, sensor_z).is_some());
    }

    #[test]
    fn auto_detect_erislens_json_extensionless_and_stop_insertion() {
        // 1. `.erislens` JSON dispatch
        let planar = zeiss_planar_50();
        let json = planar.to_erislens_json().expect("serialize planar");
        let loaded = import_lens_from_bytes(json.as_bytes(), "my_planar.erislens").expect("erislens dispatch");
        assert_eq!(loaded.id, planar.id);
        assert_eq!(loaded.elements, planar.elements);

        // Extensionless JSON sniffing
        let loaded_extless = import_lens_from_bytes(json.as_bytes(), "upload").expect("extensionless JSON");
        assert_eq!(loaded_extless.id, planar.id);

        // Extensionless PBRT sniffing
        let pbrt_extless = import_lens_from_bytes(PBRT_DGAUSS_50MM.as_bytes(), "dgauss").expect("extensionless PBRT");
        assert_eq!(pbrt_extless.elements, 6);

        // Prescription without explicit stop -> auto-inserts stop at narrowest interior air gap.
        let no_stop_dat = "\
# Air-spaced doublet without explicit stop
35.0   4.0   1.5168  24.0
-60.0  6.0   1.0     16.0
-40.0  2.0   1.6200  16.0
-120.0 0.0   1.0     22.0
";
        let auto_stop = import_pbrt_dat(no_stop_dat, "Auto Stop Doublet").expect("auto stop insertion");
        let stop_idx = auto_stop.stop_index().expect("must auto-insert a stop");
        assert_eq!(stop_idx, 2, "stop should be inserted inside the narrowest interior air gap");
        assert!((auto_stop.surfaces[1].thickness_mm - 3.0).abs() < 1e-6);
        assert!((auto_stop.surfaces[2].thickness_mm - 3.0).abs() < 1e-6);
    }

    #[test]
    fn invalid_and_malformed_inputs_return_errors_without_panicking() {
        // Empty and garbage inputs
        assert!(import_lens_from_bytes(&[], "empty.zmx").is_err());
        assert!(import_lens_from_bytes(b"\x00\xFF\xFE\x13\x37garbage\x80\x99", "junk.bin").is_err());
        assert!(import_lens_from_bytes(&[0xFF, 0xFE, 0x41], "truncated_utf16.zmx").is_err());
        assert!(import_lens_from_bytes(b"{not valid json", "broken.erislens").is_err());
        assert!(import_zemax_zmx("SURF 0\n  CURV 0\n  DISZ INFINITY\n", "empty").is_err());
        assert!(import_pbrt_dat("not numbers at all\n", "bad").is_err());
        assert!(import_photonstophotos_txt("[lens data]\n1\t50\td99\t1.5\t10\n", "missing_var").is_err());

        // Tilted COORDBRK rejected cleanly
        let tilted_zmx = "\
MODE SEQ
SURF 0
  DISZ INFINITY
SURF 1
  TYPE COORDBRK
  PARM 3 15.0
SURF 2
  CURV 0.02
  DISZ 4.0
  GLAS N-BK7
  DIAM 12.0
SURF 3
  CURV -0.02
  DISZ 45.0
  DIAM 12.0
";
        assert!(import_zemax_zmx(tilted_zmx, "tilted").is_err());

        // MIRROR rejected cleanly
        let mirror_zmx = "\
MODE SEQ
SURF 0
  DISZ INFINITY
SURF 1
  CURV -0.01
  DISZ -50.0
  GLAS MIRROR
  DIAM 25.0
";
        assert!(import_zemax_zmx(mirror_zmx, "mirror").is_err());

        // Diverging negative lens rejected cleanly
        let diverging_dat = "\
-30.0  2.0  1.5168  20.0
30.0   10.0 1.0     20.0
";
        assert!(import_pbrt_dat(diverging_dat, "diverging").is_err());
    }

    #[test]
    fn import_zemax_inches_meters_bomless_utf16_and_txt_sniffing() {
        // Simple biconvex singlet: R1 = +50.8 mm (2.0 in), R2 = -50.8 mm (-2.0 in), t = 5.08 mm (0.2 in),
        // semi-diam = 12.7 mm (0.5 in), N-BK7 -> EFL ≈ 50.0 mm.
        let zmx_in = "\
MODE SEQ
NAME Inch Singlet
UNIT IN X W X CM MR CPMM
ENPD 0.5
SURF 0
  CURV 0.0
  DISZ INFINITY
SURF 1
  STOP
  CURV 0.5
  DISZ 0.2
  GLAS BK7
  DIAM 0.5
SURF 2
  CURV -0.5
  DISZ 1.9
  DIAM 0.5
SURF 3
  CURV 0.0
  DISZ 0.0
  DIAM 0.85
";
        let lens_in = import_lens_from_bytes(zmx_in.as_bytes(), "singlet_from_txt.txt").expect("Zemax IN via .txt");
        assert_eq!(lens_in.elements, 1);
        assert_eq!(lens_in.groups, 1);
        assert!((lens_in.surfaces[1].thickness_mm - 5.08).abs() < 1e-9);
        assert!((lens_in.surfaces[1].semi_diameter_mm - 12.7).abs() < 1e-9);
        assert!((lens_in.surfaces[2].thickness_mm - 48.26).abs() < 1e-9);

        // Equivalent in METER units (R = 0.0508 m -> curv = 19.68503937007874 m^-1).
        let zmx_m = "\
MODE SEQ
NAME Inch Singlet
UNIT METER
ENPD 0.0127
SURF 0
  DISZ INFINITY
SURF 1
  STOP
  CURV 19.68503937007874
  DISZ 0.00508
  GLAS N-BK7
  DIAM 0.0127
SURF 2
  CURV -19.68503937007874
  DISZ 0.04826
  DIAM 0.0127
SURF 3
  CURV 0.0
  DISZ 0.0
";
        let lens_m = import_zemax_zmx(zmx_m, "meter").expect("Zemax METER");
        assert!((lens_in.analyze_paraxial().efl_mm - lens_m.analyze_paraxial().efl_mm).abs() < 1e-6);

        // BOM-less UTF-16LE decoding without BOM prefix.
        let bomless_utf16le: Vec<u8> = zmx_in.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let lens_bomless = import_zemax_zmx_bytes(&bomless_utf16le, "bomless.zmx").expect("BOM-less UTF-16LE");
        assert_eq!(lens_in, lens_bomless);

        // Latin-1 note bytes (0xE9 = 'é') decode without panicking or failing UTF-8.
        let mut latin1 = b"MODE SEQ\nNAME Lentille \xE9tude\nUNIT MM\nSURF 0\n  DISZ INFINITY\n".to_vec();
        latin1.extend_from_slice(
            b"SURF 1\n  STOP\n  CURV 0.02\n  DISZ 5.0\n  GLAS N-BK7\n  DIAM 12.0\nSURF 2\n  CURV -0.02\n  DISZ 46.0\n  DIAM 12.0\n",
        );
        let lens_latin1 = import_zemax_zmx_bytes(&latin1, "latin1.zmx").expect("Latin-1 fallback");
        assert_eq!(lens_latin1.full_name, "Lentille étude");
    }

    #[test]
    fn import_photonstophotos_inline_asphere_named_glass_and_as_on_glass() {
        let p2p = "\
[descriptive data]
title\tAspheric Doublet Bench
f-number\tf/2.8

[lens data]
AS\t32.0\t4.5\tN-SK16\t12.0\t\t-0.4\t1.0e-7\t-2.0e-10
2\t-45.0\t1.8\tN-SF1\t10.0
3\t-180.0\t\t\t10.0
";
        let lens = import_photonstophotos_txt(p2p, "fallback").expect("P2P inline asphere + named glass");
        assert_eq!(lens.elements, 2);
        assert_eq!(lens.groups, 1);
        assert!((lens.max_aperture - 2.8).abs() < 1e-6);
        // AS was on curved aspheric front glass surface -> emits Stop(0.0) at index 0 ahead of N-SK16 at index 1.
        assert_eq!(lens.stop_index(), Some(0));
        assert_eq!(lens.surfaces[0].thickness_mm, 0.0);
        assert!((lens.surfaces[1].glass.n_d - 1.62041).abs() < 1e-6);
        assert!((lens.surfaces[2].glass.n_d - 1.71736).abs() < 1e-6);
        match lens.surfaces[1].kind {
            SurfaceKind::Refract { asphere: Some(a), .. } => {
                assert!((a.conic - (-0.4)).abs() < 1e-12);
                assert!((a.a4 - 1.0e-7).abs() < 1e-15);
                assert!((a.a6 - (-2.0e-10)).abs() < 1e-17);
            }
            other => panic!("expected inline asphere on surface 1, got {other:?}"),
        }
        // Empty thickness on final surface filled automatically from paraxial BFL.
        let p = lens.analyze_paraxial();
        assert!((lens.surfaces.last().unwrap().thickness_mm - p.bfl_mm.max(1.0)).abs() < 1e-6);
        // Trace on-axis marginal ray cleanly through the front-stop aspheric doublet.
        let sensor_z = lens.sensor_z_mm(f64::INFINITY);
        let ray = Ray3::new([0.0, p.entrance_pupil_radius_mm * 0.8, -50.0], [0.0, 0.0, 1.0]);
        assert!(trace_ray(&lens, ray, LAMBDA_D_NM, p.stop_radius_full_mm, 1.0, sensor_z).is_some());
    }
}
