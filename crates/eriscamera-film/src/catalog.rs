//! Built-in catalog of 16 physically-calibrated photographic film stocks and `.erisfilm` JSON I/O.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::chemistry::{FilmProcess, HdCurve};
use crate::emulsion::EmulsionStack;
use crate::error::FilmError;
use crate::grain::{GrainMorphology, GrainSpec};
use crate::lab::{CrystalMaterial, exotic_films};
use crate::spectral::{DyeSet, SpectralProfile};

/// Current schema version for `.erisfilm` JSON preset files.
pub const ERISFILM_SCHEMA_VERSION: u32 = 1;

const fn default_auto_white_balance() -> f32 {
    1.0
}

/// Complete physical, optical, sensitometric, and granularity specification of a photographic film stock.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilmStock {
    /// Stable kebab-case identifier (e.g. `"kodak-portra-400"`, `"cinestill-800t"`).
    pub id: String,
    /// Compact display name for HUD badges and dropdowns (e.g. `"Portra 400"`).
    pub short_name: String,
    /// Full manufacturer + stock designation (e.g. `"Kodak Vision3 500T 5219"`).
    pub full_name: String,
    /// Film manufacturer (`"Kodak"`, `"Fujifilm"`, `"CineStill"`, `"Ilford"`).
    pub manufacturer: String,
    /// Chemical development process (`C-41`, `ECN-2`, `E-6`, or `B&W`).
    pub process: FilmProcess,
    /// Box speed ISO rating (e.g. `50`, `100`, `160`, `200`, `250`, `400`, `500`, `800`, `3200`).
    pub iso: u32,
    /// Native color balance illuminant temperature in Kelvin (`3200` tungsten or `5500` daylight).
    pub balance_kelvin: u32,
    /// Concise physical and aesthetic summary of the film stock.
    pub description: String,
    /// Photosensitive crystal or organic photopolymer material forming the light-catching emulsion.
    #[serde(default)]
    pub crystal_material: CrystalMaterial,
    /// Scanner / enlarger dichroic auto-white-balance strength (`1.0` = full neutral lab calibration
    /// for realistic C-41/ECN-2/E-6; `0.0` = fixed neutral lamp preserving raw dye/base/toning cast).
    #[serde(default = "default_auto_white_balance")]
    pub auto_white_balance: f32,
    /// Multi-layer emulsion and clear base optical stack for 3D ray-traced halation and irradiation.
    pub emulsion: EmulsionStack,
    /// 7-wavelength emulsion spectral sensitivity curve family.
    pub spectral_profile: SpectralProfile,
    /// Per-layer Hurter-Driffield characteristic curves `[Red, Green, Blue]`.
    pub hd_curves: [HdCurve; 3],
    /// 3×3 DIR (Developer Inhibitor Releasing) interlayer coupling matrix (rows normalized to sum `1.0`).
    pub dir_matrix: [[f32; 3]; 3],
    /// Subtractive chromogenic CMY (or metallic silver) dye absorption spectra and orange coupler mask.
    pub dye_set: DyeSet,
    /// Physical silver-halide / dye-cloud granularity specification.
    pub grain_spec: GrainSpec,
    /// Per-layer Schwarzschild long-exposure reciprocity exponents `[R, G, B]` (`0.4..=1.0`, `t > 1 s`).
    pub reciprocity_p: [f32; 3],
}

impl FilmStock {
    /// Serializes this film stock as a pretty-printed versioned `.erisfilm` JSON string.
    pub fn to_json_pretty(&self) -> Result<String, FilmError> {
        let doc = ErisFilmDocument { schema_version: ERISFILM_SCHEMA_VERSION, film: self.clone() };
        serde_json::to_string_pretty(&doc).map_err(|e| FilmError::Json(e.to_string()))
    }

    /// Parses a `.erisfilm` JSON string (accepts either a versioned [`ErisFilmDocument`] or a bare [`FilmStock`]).
    pub fn from_json(json: &str) -> Result<Self, FilmError> {
        if let Ok(doc) = serde_json::from_str::<ErisFilmDocument>(json) {
            if doc.schema_version != ERISFILM_SCHEMA_VERSION {
                return Err(FilmError::UnsupportedSchemaVersion {
                    expected: ERISFILM_SCHEMA_VERSION,
                    found: doc.schema_version,
                });
            }
            return Ok(doc.film);
        }
        serde_json::from_str::<Self>(json).map_err(|e| FilmError::Json(e.to_string()))
    }
}

/// Versioned `.erisfilm` JSON envelope written by [`save_erisfilm`] and parsed by [`load_erisfilm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErisFilmDocument {
    /// Schema format version (currently [`ERISFILM_SCHEMA_VERSION`] = `1`).
    pub schema_version: u32,
    /// Embedded physical film stock specification.
    pub film: FilmStock,
}

/// Writes a [`FilmStock`] to disk as a pretty-printed `.erisfilm` JSON file.
pub fn save_erisfilm(stock: &FilmStock, path: impl AsRef<Path>) -> Result<(), FilmError> {
    let json = stock.to_json_pretty()?;
    fs::write(path, json)?;
    Ok(())
}

/// Reads a [`FilmStock`] from a `.erisfilm` JSON file on disk.
pub fn load_erisfilm(path: impl AsRef<Path>) -> Result<FilmStock, FilmError> {
    let text = fs::read_to_string(path)?;
    FilmStock::from_json(&text)
}

/// Returns all 16 built-in physically-calibrated photographic film stock presets.
pub fn builtin_films() -> Vec<FilmStock> {
    vec![
        kodak_portra_400(),
        kodak_portra_160(),
        kodak_gold_200(),
        kodak_ektar_100(),
        fuji_pro_400h(),
        fuji_superia_400(),
        kodak_vision3_500t(),
        cinestill_800t(),
        kodak_vision3_250d(),
        fuji_velvia_50(),
        fuji_provia_100f(),
        kodak_ektachrome_e100(),
        kodak_trix_400(),
        ilford_hp5_400(),
        kodak_tmax_100(),
        ilford_delta_3200(),
    ]
}

/// Looks up a built-in film stock by canonical ID, short/full name, or convenient alias (case-insensitive).
///
/// Examples: `"kodak-portra-400"`, `"portra"`, `"portra400"`, `"cinestill"`, `"800t"`, `"velvia"`,
/// `"trix"`, `"hp5"`, `"gold"`, `"ektar"`, `"vision3"`, `"tmax"`, `"delta3200"`.
pub fn find_film(id_or_alias: &str) -> Option<FilmStock> {
    let key = normalize_key(id_or_alias);
    if key.is_empty() {
        return None;
    }

    let canonical = match key.as_str() {
        "portra" | "portra400" | "p400" | "kodakportra" | "kodakportra400" => "kodak-portra-400",
        "portra160" | "p160" | "kodakportra160" => "kodak-portra-160",
        "gold" | "gold200" | "kodakgold" | "kodakgold200" => "kodak-gold-200",
        "ektar" | "ektar100" | "kodakektar" | "kodakektar100" => "kodak-ektar-100",
        "pro400h" | "400h" | "fuji400h" | "fujipro400h" | "fujifilmpro400h" => "fuji-pro-400h",
        "superia" | "superia400" | "xtra400" | "superiaxtra400" | "fujisuperia400" => "fuji-superia-400",
        "vision3" | "500t" | "5219" | "vision3500t" | "kodakvision3500t" | "kodak500t" => "kodak-vision3-500t",
        "cinestill" | "800t" | "cinestill800t" | "cs800t" => "cinestill-800t",
        "250d" | "5207" | "vision3250d" | "kodakvision3250d" | "kodak250d" => "kodak-vision3-250d",
        "velvia" | "velvia50" | "rvp" | "rvp50" | "fujivelvia" | "fujivelvia50" => "fuji-velvia-50",
        "provia" | "provia100" | "provia100f" | "rdp" | "rdpiii" | "fujiprovia100f" => "fuji-provia-100f",
        "ektachrome" | "e100" | "ektachromee100" | "kodakektachrome" | "kodakektachromee100" => "kodak-ektachrome-e100",
        "trix" | "trix400" | "400tx" | "tx400" | "kodaktrix" | "kodaktrix400" => "kodak-trix-400",
        "hp5" | "hp5plus" | "hp5400" | "hp5plus400" | "ilfordhp5" | "ilfordhp5400" => "ilford-hp5-400",
        "tmax" | "tmax100" | "tmx" | "100tmx" | "kodaktmax" | "kodaktmax100" => "kodak-tmax-100",
        "delta" | "delta3200" | "3200" | "ilforddelta3200" => "ilford-delta-3200",
        // Experimental Film Lab stock aliases
        "aerochrome" | "aerochromeir" | "ir" | "infrared" | "1443" => "kodak-aerochrome-ir",
        "purple" | "lomopurple" | "lomochromepurple" | "lomo400" => "lomo-purple-400",
        "redscale" | "redscale200" | "redscalexr" => "redscale-xr-200",
        "bleach" | "bleachbypass" | "skipbleach" => "bleach-bypass-500t",
        "cyanotype" | "cyanotype1842" | "blueprint" | "prussian" => "cyanotype-1842",
        "uranotype" | "uranotype1858" | "uranium" | "radioactive" => "uranotype-1858",
        "perovskite" | "qdot" | "quantumdot" | "perovskite1600" => "perovskite-qdot-1600",
        "cheddar" | "cheddarchrome" | "cheese" | "cheesefilm" | "dairy" => "cheddarchrome-200",
        _ => "",
    };

    let mut all = builtin_films();
    all.extend(exotic_films());
    if !canonical.is_empty() {
        return all.into_iter().find(|s| s.id == canonical);
    }

    all.into_iter().find(|s| {
        normalize_key(&s.id) == key || normalize_key(&s.short_name) == key || normalize_key(&s.full_name) == key
    })
}

fn normalize_key(input: &str) -> String {
    input.trim().chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect()
}

// ============================================================================
// C-41 Color Negative Stocks (6)
// ============================================================================

fn kodak_portra_400() -> FilmStock {
    FilmStock {
        id: "kodak-portra-400".into(),
        short_name: "Portra 400".into(),
        full_name: "Kodak Portra 400".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 400,
        balance_kelvin: 5500,
        description: "Fine T-Grain portrait negative with legendary overexposure highlight latitude, warm natural skin tones, and restrained midtone contrast.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.25, [19.0, 16.0, 13.0]),
        spectral_profile: SpectralProfile::C41KodakPortra,
        hd_curves: [
            HdCurve { d_min: 0.18, d_max: 2.38, gamma: 0.61, toe_softness: 1.05, shoulder_softness: 1.42, speed_offset_ev: 0.05 },
            HdCurve { d_min: 0.22, d_max: 2.42, gamma: 0.62, toe_softness: 1.02, shoulder_softness: 1.38, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.26, d_max: 2.45, gamma: 0.61, toe_softness: 1.00, shoulder_softness: 1.32, speed_offset_ev: -0.02 },
        ],
        dir_matrix: [
            [1.08, -0.05, -0.03],
            [-0.04, 1.08, -0.04],
            [-0.03, -0.05, 1.08],
        ],
        dye_set: DyeSet::c41_kodak_portra(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 10.4,
            crystal_diameter_um: [10.5, 11.5, 13.0],
            chroma_coupling: 0.46,
            clumping: 0.30,
            midtone_peak: 0.34,
            shadow_rolloff: 1.15,
            highlight_rolloff: 1.35,
        },
        reciprocity_p: [0.85, 0.83, 0.81],
    }
}

fn kodak_portra_160() -> FilmStock {
    FilmStock {
        id: "kodak-portra-160".into(),
        short_name: "Portra 160".into(),
        full_name: "Kodak Portra 160".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 160,
        balance_kelvin: 5500,
        description: "Ultra-fine T-Grain portrait negative with creamy pastel highlight roll-off, gentle contrast, and delicate tonal smoothness.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.32, [22.5, 19.0, 15.5]),
        spectral_profile: SpectralProfile::C41KodakPortra,
        hd_curves: [
            HdCurve { d_min: 0.16, d_max: 2.34, gamma: 0.57, toe_softness: 1.12, shoulder_softness: 1.50, speed_offset_ev: 0.03 },
            HdCurve { d_min: 0.20, d_max: 2.38, gamma: 0.58, toe_softness: 1.10, shoulder_softness: 1.48, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.40, gamma: 0.58, toe_softness: 1.08, shoulder_softness: 1.44, speed_offset_ev: -0.01 },
        ],
        dir_matrix: [
            [1.05, -0.03, -0.02],
            [-0.03, 1.05, -0.02],
            [-0.02, -0.03, 1.05],
        ],
        dye_set: DyeSet::c41_kodak_portra(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 6.8,
            crystal_diameter_um: [8.0, 8.8, 9.8],
            chroma_coupling: 0.38,
            clumping: 0.22,
            midtone_peak: 0.35,
            shadow_rolloff: 1.20,
            highlight_rolloff: 1.40,
        },
        reciprocity_p: [0.87, 0.85, 0.84],
    }
}

fn kodak_gold_200() -> FilmStock {
    FilmStock {
        id: "kodak-gold-200".into(),
        short_name: "Gold 200".into(),
        full_name: "Kodak Gold 200".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 200,
        balance_kelvin: 5500,
        description: "Classic consumer color negative with nostalgic golden-amber warmth, punchy midtones, and organic cubic-crystal grain.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.08, [16.5, 14.0, 11.5]),
        spectral_profile: SpectralProfile::C41KodakVivid,
        hd_curves: [
            HdCurve { d_min: 0.19, d_max: 2.46, gamma: 0.65, toe_softness: 1.04, shoulder_softness: 1.20, speed_offset_ev: 0.06 },
            HdCurve { d_min: 0.23, d_max: 2.48, gamma: 0.67, toe_softness: 0.92, shoulder_softness: 1.15, speed_offset_ev: 0.02 },
            HdCurve { d_min: 0.28, d_max: 2.46, gamma: 0.69, toe_softness: 0.82, shoulder_softness: 1.06, speed_offset_ev: -0.04 },
        ],
        dir_matrix: [
            [1.13, -0.08, -0.05],
            [-0.06, 1.12, -0.06],
            [-0.04, -0.07, 1.11],
        ],
        dye_set: DyeSet::c41_kodak_vivid(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 11.6,
            crystal_diameter_um: [12.0, 13.0, 14.8],
            chroma_coupling: 0.60,
            clumping: 0.54,
            midtone_peak: 0.34,
            shadow_rolloff: 1.05,
            highlight_rolloff: 1.25,
        },
        reciprocity_p: [0.83, 0.80, 0.77],
    }
}

fn kodak_ektar_100() -> FilmStock {
    FilmStock {
        id: "kodak-ektar-100".into(),
        short_name: "Ektar 100".into(),
        full_name: "Kodak Ektar 100".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 100,
        balance_kelvin: 5500,
        description: "World's finest-grain color negative with high micro-contrast, strong DIR saturation boost, vivid reds, and crisp shadows.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.42, [24.0, 21.0, 17.5]),
        spectral_profile: SpectralProfile::C41KodakVivid,
        hd_curves: [
            HdCurve { d_min: 0.16, d_max: 2.58, gamma: 0.75, toe_softness: 0.64, shoulder_softness: 0.95, speed_offset_ev: 0.04 },
            HdCurve { d_min: 0.20, d_max: 2.60, gamma: 0.74, toe_softness: 0.66, shoulder_softness: 0.96, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.62, gamma: 0.73, toe_softness: 0.68, shoulder_softness: 0.98, speed_offset_ev: -0.02 },
        ],
        dir_matrix: [
            [1.19, -0.12, -0.07],
            [-0.09, 1.18, -0.09],
            [-0.05, -0.11, 1.16],
        ],
        dye_set: DyeSet::c41_kodak_vivid(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 5.4,
            crystal_diameter_um: [6.8, 7.4, 8.2],
            chroma_coupling: 0.42,
            clumping: 0.18,
            midtone_peak: 0.36,
            shadow_rolloff: 1.25,
            highlight_rolloff: 1.42,
        },
        reciprocity_p: [0.86, 0.84, 0.82],
    }
}

fn fuji_pro_400h() -> FilmStock {
    FilmStock {
        id: "fuji-pro-400h".into(),
        short_name: "Pro 400H".into(),
        full_name: "Fujifilm Pro 400H".into(),
        manufacturer: "Fujifilm".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 400,
        balance_kelvin: 5500,
        description: "Fujifilm 4th cyan-sensitive layer portrait negative prized for airy pastel highlights, cool mint-emerald greens, and clean skin.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.28, [19.5, 16.5, 13.5]),
        spectral_profile: SpectralProfile::C41FujiFourthLayer,
        hd_curves: [
            HdCurve { d_min: 0.17, d_max: 2.36, gamma: 0.59, toe_softness: 1.08, shoulder_softness: 1.44, speed_offset_ev: -0.04 },
            HdCurve { d_min: 0.21, d_max: 2.42, gamma: 0.62, toe_softness: 1.10, shoulder_softness: 1.46, speed_offset_ev: 0.03 },
            HdCurve { d_min: 0.25, d_max: 2.44, gamma: 0.62, toe_softness: 1.06, shoulder_softness: 1.42, speed_offset_ev: 0.02 },
        ],
        dir_matrix: [
            [1.07, -0.05, -0.02],
            [-0.04, 1.09, -0.05],
            [-0.02, -0.05, 1.07],
        ],
        dye_set: DyeSet::c41_fuji(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 9.8,
            crystal_diameter_um: [10.0, 11.0, 12.4],
            chroma_coupling: 0.44,
            clumping: 0.28,
            midtone_peak: 0.35,
            shadow_rolloff: 1.15,
            highlight_rolloff: 1.38,
        },
        reciprocity_p: [0.85, 0.84, 0.82],
    }
}

fn fuji_superia_400() -> FilmStock {
    FilmStock {
        id: "fuji-superia-400".into(),
        short_name: "Superia 400".into(),
        full_name: "Fujifilm Superia X-TRA 400".into(),
        manufacturer: "Fujifilm".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 400,
        balance_kelvin: 5500,
        description: "Versatile 4th-layer consumer color negative with punchy contrast, signature emerald-green shadow character, and lively grain.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::c41_tac_125(1.12, [16.0, 13.5, 11.0]),
        spectral_profile: SpectralProfile::C41FujiFourthLayer,
        hd_curves: [
            HdCurve { d_min: 0.20, d_max: 2.48, gamma: 0.69, toe_softness: 0.86, shoulder_softness: 1.12, speed_offset_ev: -0.02 },
            HdCurve { d_min: 0.23, d_max: 2.52, gamma: 0.66, toe_softness: 1.06, shoulder_softness: 1.18, speed_offset_ev: 0.04 },
            HdCurve { d_min: 0.27, d_max: 2.50, gamma: 0.68, toe_softness: 0.94, shoulder_softness: 1.10, speed_offset_ev: 0.00 },
        ],
        dir_matrix: [
            [1.12, -0.08, -0.04],
            [-0.06, 1.14, -0.08],
            [-0.04, -0.08, 1.12],
        ],
        dye_set: DyeSet::c41_fuji(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 13.4,
            crystal_diameter_um: [12.5, 13.6, 15.2],
            chroma_coupling: 0.62,
            clumping: 0.56,
            midtone_peak: 0.33,
            shadow_rolloff: 1.02,
            highlight_rolloff: 1.24,
        },
        reciprocity_p: [0.82, 0.81, 0.78],
    }
}

// ============================================================================
// ECN-2 Cinema Motion Picture Stocks (3)
// ============================================================================

fn kodak_vision3_500t() -> FilmStock {
    FilmStock {
        id: "kodak-vision3-500t".into(),
        short_name: "Vision3 500T".into(),
        full_name: "Kodak Vision3 500T 5219".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::CinemaEcn2,
        iso: 500,
        balance_kelvin: 3200,
        description: "Flagship 3200K tungsten motion-picture negative with immense highlight latitude, carbon-black remjet backing, and cool shadow depth.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::ecn2_remjet_125([17.5, 14.5, 11.8]),
        spectral_profile: SpectralProfile::Ecn2Tungsten3200K,
        hd_curves: [
            HdCurve { d_min: 0.16, d_max: 2.36, gamma: 0.60, toe_softness: 1.04, shoulder_softness: 1.54, speed_offset_ev: 0.02 },
            HdCurve { d_min: 0.20, d_max: 2.36, gamma: 0.58, toe_softness: 1.24, shoulder_softness: 1.52, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.34, gamma: 0.55, toe_softness: 1.42, shoulder_softness: 1.46, speed_offset_ev: -0.02 },
        ],
        dir_matrix: [
            [1.09, -0.06, -0.03],
            [-0.05, 1.09, -0.04],
            [-0.03, -0.05, 1.08],
        ],
        dye_set: DyeSet::ecn2_vision3(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 11.8,
            crystal_diameter_um: [11.0, 12.2, 13.8],
            chroma_coupling: 0.50,
            clumping: 0.34,
            midtone_peak: 0.33,
            shadow_rolloff: 1.12,
            highlight_rolloff: 1.34,
        },
        reciprocity_p: [0.85, 0.83, 0.80],
    }
}

fn cinestill_800t() -> FilmStock {
    FilmStock {
        id: "cinestill-800t".into(),
        short_name: "CineStill 800T".into(),
        full_name: "CineStill 800T".into(),
        manufacturer: "CineStill".into(),
        process: FilmProcess::CinemaEcn2,
        iso: 800,
        balance_kelvin: 3200,
        description: "Remjet-stripped tungsten cinema stock for C-41 chemistry, creating dramatic red-orange TIR halation rings around bright specular highlights.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::cinestill_stripped_125(),
        spectral_profile: SpectralProfile::Ecn2Tungsten3200K,
        hd_curves: [
            HdCurve { d_min: 0.19, d_max: 2.50, gamma: 0.69, toe_softness: 0.94, shoulder_softness: 1.34, speed_offset_ev: 0.18 },
            HdCurve { d_min: 0.23, d_max: 2.50, gamma: 0.67, toe_softness: 1.10, shoulder_softness: 1.30, speed_offset_ev: 0.16 },
            HdCurve { d_min: 0.27, d_max: 2.48, gamma: 0.63, toe_softness: 1.28, shoulder_softness: 1.24, speed_offset_ev: 0.14 },
        ],
        dir_matrix: [
            [1.12, -0.07, -0.05],
            [-0.06, 1.11, -0.05],
            [-0.04, -0.06, 1.10],
        ],
        dye_set: DyeSet::ecn2_vision3(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 15.2,
            crystal_diameter_um: [13.2, 14.5, 16.5],
            chroma_coupling: 0.64,
            clumping: 0.58,
            midtone_peak: 0.32,
            shadow_rolloff: 1.00,
            highlight_rolloff: 1.22,
        },
        reciprocity_p: [0.83, 0.80, 0.77],
    }
}

fn kodak_vision3_250d() -> FilmStock {
    FilmStock {
        id: "kodak-vision3-250d".into(),
        short_name: "Vision3 250D".into(),
        full_name: "Kodak Vision3 250D 5207".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::CinemaEcn2,
        iso: 250,
        balance_kelvin: 5500,
        description: "Daylight-balanced 5500K cinema negative with carbon-black remjet backing, ultra-wide highlight shoulder, and balanced cinematic skin tones.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::ecn2_remjet_125([20.5, 17.5, 14.5]),
        spectral_profile: SpectralProfile::Ecn2Daylight5500K,
        hd_curves: [
            HdCurve { d_min: 0.16, d_max: 2.34, gamma: 0.57, toe_softness: 1.20, shoulder_softness: 1.52, speed_offset_ev: 0.02 },
            HdCurve { d_min: 0.20, d_max: 2.38, gamma: 0.58, toe_softness: 1.20, shoulder_softness: 1.50, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.40, gamma: 0.58, toe_softness: 1.18, shoulder_softness: 1.48, speed_offset_ev: -0.01 },
        ],
        dir_matrix: [
            [1.08, -0.05, -0.03],
            [-0.04, 1.08, -0.04],
            [-0.03, -0.05, 1.08],
        ],
        dye_set: DyeSet::ecn2_vision3(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 8.4,
            crystal_diameter_um: [9.2, 10.0, 11.2],
            chroma_coupling: 0.44,
            clumping: 0.26,
            midtone_peak: 0.35,
            shadow_rolloff: 1.18,
            highlight_rolloff: 1.38,
        },
        reciprocity_p: [0.87, 0.85, 0.84],
    }
}

// ============================================================================
// E-6 Color Reversal Slide Stocks (3)
// ============================================================================

fn fuji_velvia_50() -> FilmStock {
    FilmStock {
        id: "fuji-velvia-50".into(),
        short_name: "Velvia 50".into(),
        full_name: "Fujifilm Velvia 50 RVP".into(),
        manufacturer: "Fujifilm".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 50,
        balance_kelvin: 5500,
        description: "Legendary high-saturation landscape transparency with steep slide gamma, vivid emerald/magenta separation, and razor-fine grain.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::e6_slide_120(1.55, [25.0, 22.0, 18.5]),
        spectral_profile: SpectralProfile::E6SlideVelvia,
        hd_curves: [
            HdCurve { d_min: 0.08, d_max: 3.10, gamma: 1.74, toe_softness: 0.54, shoulder_softness: 0.48, speed_offset_ev: 0.02 },
            HdCurve { d_min: 0.08, d_max: 3.15, gamma: 1.78, toe_softness: 0.52, shoulder_softness: 0.46, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.09, d_max: 3.08, gamma: 1.72, toe_softness: 0.55, shoulder_softness: 0.50, speed_offset_ev: -0.02 },
        ],
        dir_matrix: [
            [1.22, -0.14, -0.08],
            [-0.10, 1.22, -0.12],
            [-0.07, -0.12, 1.19],
        ],
        dye_set: DyeSet::e6_velvia(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 5.2,
            crystal_diameter_um: [6.5, 7.0, 7.8],
            chroma_coupling: 0.34,
            clumping: 0.24,
            midtone_peak: 0.38,
            shadow_rolloff: 1.30,
            highlight_rolloff: 1.45,
        },
        // Velvia 50 famously shifts toward magenta/green quickly past 4 seconds!
        reciprocity_p: [0.78, 0.72, 0.79],
    }
}

fn fuji_provia_100f() -> FilmStock {
    FilmStock {
        id: "fuji-provia-100f".into(),
        short_name: "Provia 100F".into(),
        full_name: "Fujifilm Provia 100F RDP III".into(),
        manufacturer: "Fujifilm".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 100,
        balance_kelvin: 5500,
        description: "Reference neutral daylight transparency with fine smooth granularity, crisp clean shadows, and exceptional long-exposure reciprocity.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::e6_slide_120(1.50, [23.5, 20.5, 17.0]),
        spectral_profile: SpectralProfile::E6SlideNeutral,
        hd_curves: [
            HdCurve { d_min: 0.08, d_max: 3.02, gamma: 1.52, toe_softness: 0.66, shoulder_softness: 0.62, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.08, d_max: 3.04, gamma: 1.54, toe_softness: 0.65, shoulder_softness: 0.62, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.08, d_max: 3.04, gamma: 1.55, toe_softness: 0.64, shoulder_softness: 0.60, speed_offset_ev: 0.02 },
        ],
        dir_matrix: [
            [1.11, -0.07, -0.04],
            [-0.05, 1.11, -0.06],
            [-0.03, -0.06, 1.09],
        ],
        dye_set: DyeSet::e6_neutral(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 5.8,
            crystal_diameter_um: [7.0, 7.6, 8.4],
            chroma_coupling: 0.30,
            clumping: 0.20,
            midtone_peak: 0.37,
            shadow_rolloff: 1.25,
            highlight_rolloff: 1.42,
        },
        // Provia 100F is famous for near-zero reciprocity loss up to ~2 minutes.
        reciprocity_p: [0.94, 0.93, 0.94],
    }
}

fn kodak_ektachrome_e100() -> FilmStock {
    FilmStock {
        id: "kodak-ektachrome-e100".into(),
        short_name: "Ektachrome E100".into(),
        full_name: "Kodak Ektachrome E100".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 100,
        balance_kelvin: 5500,
        description: "Crisp modern daylight reversal slide with clean neutral whites, rich azure skies, vibrant reds, and tight T-Grain micro-contrast.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::e6_slide_120(1.48, [23.0, 20.0, 16.5]),
        spectral_profile: SpectralProfile::E6SlideNeutral,
        hd_curves: [
            HdCurve { d_min: 0.07, d_max: 3.06, gamma: 1.60, toe_softness: 0.60, shoulder_softness: 0.56, speed_offset_ev: 0.01 },
            HdCurve { d_min: 0.07, d_max: 3.06, gamma: 1.58, toe_softness: 0.62, shoulder_softness: 0.58, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.07, d_max: 3.08, gamma: 1.63, toe_softness: 0.58, shoulder_softness: 0.54, speed_offset_ev: 0.03 },
        ],
        dir_matrix: [
            [1.15, -0.09, -0.06],
            [-0.06, 1.13, -0.07],
            [-0.04, -0.08, 1.12],
        ],
        dye_set: DyeSet::e6_neutral(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 6.2,
            crystal_diameter_um: [7.2, 7.8, 8.6],
            chroma_coupling: 0.32,
            clumping: 0.22,
            midtone_peak: 0.36,
            shadow_rolloff: 1.24,
            highlight_rolloff: 1.40,
        },
        reciprocity_p: [0.89, 0.88, 0.87],
    }
}

// ============================================================================
// Panchromatic Black & White Stocks (4)
// ============================================================================

fn kodak_trix_400() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.14,
        d_max: 2.38,
        gamma: 0.74,
        toe_softness: 0.78,
        shoulder_softness: 1.06,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "kodak-trix-400".into(),
        short_name: "Tri-X 400".into(),
        full_name: "Kodak Tri-X 400".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 400,
        balance_kelvin: 5500,
        description: "Iconic photojournalist cubic-grain panchromatic B&W negative with dramatic midtone snap, deep blacks, and unmistakable tactile grit.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::bw_panchromatic(125.0, 1.49, 1.18, 14.5),
        spectral_profile: SpectralProfile::PanchromaticBwClassic,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::silver_monochrome(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 16.5,
            crystal_diameter_um: [15.5, 15.5, 15.5],
            chroma_coupling: 0.0,
            clumping: 0.68,
            midtone_peak: 0.34,
            shadow_rolloff: 1.05,
            highlight_rolloff: 1.28,
        },
        reciprocity_p: [0.81, 0.81, 0.81],
    }
}

fn ilford_hp5_400() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.15,
        d_max: 2.32,
        gamma: 0.62,
        toe_softness: 1.28,
        shoulder_softness: 1.26,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "ilford-hp5-400".into(),
        short_name: "HP5 Plus 400".into(),
        full_name: "Ilford HP5 Plus 400".into(),
        manufacturer: "Ilford".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 400,
        balance_kelvin: 5500,
        description: "Wide-latitude classic cubic-grain B&W negative with open luminous shadow detail, gentle midtone gradation, and huge push tolerance.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::bw_panchromatic(125.0, 1.49, 1.22, 15.0),
        spectral_profile: SpectralProfile::PanchromaticBwClassic,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::silver_monochrome(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 15.8,
            crystal_diameter_um: [14.8, 14.8, 14.8],
            chroma_coupling: 0.0,
            clumping: 0.62,
            midtone_peak: 0.35,
            shadow_rolloff: 1.08,
            highlight_rolloff: 1.26,
        },
        reciprocity_p: [0.79, 0.79, 0.79],
    }
}

fn kodak_tmax_100() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.11,
        d_max: 2.48,
        gamma: 0.68,
        toe_softness: 0.94,
        shoulder_softness: 1.15,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "kodak-tmax-100".into(),
        short_name: "T-Max 100".into(),
        full_name: "Kodak T-Max 100".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 100,
        balance_kelvin: 5500,
        description: "Modern tabular T-Grain fine-art B&W emulsion on 100 µm Estar base with ultra-high resolving power, silky gradients, and low reciprocity loss.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::bw_panchromatic(100.0, 1.54, 1.45, 23.0),
        spectral_profile: SpectralProfile::PanchromaticBwTabular,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::silver_monochrome(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 6.0,
            crystal_diameter_um: [7.5, 7.5, 7.5],
            chroma_coupling: 0.0,
            clumping: 0.24,
            midtone_peak: 0.36,
            shadow_rolloff: 1.22,
            highlight_rolloff: 1.38,
        },
        reciprocity_p: [0.89, 0.89, 0.89],
    }
}

fn ilford_delta_3200() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.22,
        d_max: 2.24,
        gamma: 0.56,
        toe_softness: 1.38,
        shoulder_softness: 1.22,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "ilford-delta-3200".into(),
        short_name: "Delta 3200".into(),
        full_name: "Ilford Delta 3200 Professional".into(),
        manufacturer: "Ilford".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 3200,
        balance_kelvin: 5500,
        description: "Ultra-fast low-light tabular-crystal B&W film featuring prominent atmospheric grain structure, open shadow toe, and moody tonal softness.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 1.0,
        emulsion: EmulsionStack::bw_panchromatic(125.0, 1.49, 1.05, 11.5),
        spectral_profile: SpectralProfile::PanchromaticBwTabular,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::silver_monochrome(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::TabularTGrain,
            rms_granularity: 25.5,
            crystal_diameter_um: [22.0, 22.0, 22.0],
            chroma_coupling: 0.0,
            clumping: 0.72,
            midtone_peak: 0.32,
            shadow_rolloff: 0.95,
            highlight_rolloff: 1.18,
        },
        reciprocity_p: [0.80, 0.80, 0.80],
    }
}
