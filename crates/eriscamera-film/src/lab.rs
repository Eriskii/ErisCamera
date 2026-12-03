//! Experimental Film Lab physics: photosensitive crystal materials, wacky/historical chemistries,
//! 8 experimental lab film stocks, DIR coupling helpers, and procedural film synthesis.

use serde::{Deserialize, Serialize};

use crate::catalog::FilmStock;
use crate::chemistry::{FilmProcess, FilmProcessSettings, HdCurve};
use crate::emulsion::{AntiHalationBacking, EmulsionStack, FilmBaseMaterial, trace_emulsion_psf_rays};
use crate::grain::{GrainMorphology, GrainSpec};
use crate::spectral::{DyePreset, DyeSet, SpectralProfile};

/// Photosensitive crystal or organic photopolymer material forming the light-catching emulsion layer.
///
/// Every crystal governs real physical optical & sensitometric parameters: emulsion refractive index
/// `n_emulsion`, Mie grain scattering mean-free-path, crystal morphology, RMS granularity, and
/// Schwarzschild long-exposure reciprocity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CrystalMaterial {
    /// Modern hexagonal tabular silver bromoiodide (`Ag(Br,I)` T-Grain: Portra, Vision3, T-Max, Delta).
    #[default]
    SilverBromoiodideTabular,
    /// Classic octahedral/cubic silver bromide (`AgBr`: Tri-X, HP5+, Gold 200, CineStill, Velvia).
    SilverBromideCubic,
    /// Ultra-fine high-acutance silver chloride micro-crystals (`AgCl`: contact prints & lith films).
    SilverChlorideFine,
    /// 1851 Wet-Plate Collodion / Daguerreotype silver iodide (`AgI`: red-blind orthochromatic, steep contrast).
    SilverIodideDaguerre,
    /// 1842 Anna Atkins / Herschel iron-salt cyanotype (`Fe³⁺` -> Prussian Blue `Fe₄[Fe(CN)₆]₃`).
    FerricPrussianCyanotype,
    /// Hand-coated noble metal Platinum / Palladium (`Pt/Pd`: 10+ stop velvety latitude, whisper-fine grain).
    PlatinumPalladium,
    /// Botanical organic plant pigment emulsion (beetroot anthocyanin / turmeric / chlorophyll juice).
    AnthotypeBeetChlorophyll,
    /// Futuristic high-index halide perovskite semiconductor quantum dots (`CsPbBr₃`, `n = 1.92`!).
    PerovskiteQuantumDot,
    /// 1858 Radioactive uranyl nitrate (`UO₂(NO₃)₂` -> brick-red terracotta uranyl ferrocyanide!).
    UranylNitrateRadioactive,
    /// Luminescent copper-doped zinc sulfide phosphor (`ZnS:Cu`: heavy Mie glow & ethereal bloom!).
    PhosphorescentZincSulfide,
    /// 1842 John Herschel colloidal nanogold chrysotype (`Au⁰`: plasmonic royal plum-violet & gold!).
    GoldColloidChrysotype,
    /// Aged Liquid Cheddar β-carotene casein photopolymer (molten gold-orange dairy emulsion!).
    LiquidCheddarPhotopolymer,
}

impl CrystalMaterial {
    /// All 12 real, historical, and experimental photosensitive crystal materials in display order.
    pub const ALL: [Self; 12] = [
        Self::SilverBromoiodideTabular,
        Self::SilverBromideCubic,
        Self::SilverChlorideFine,
        Self::SilverIodideDaguerre,
        Self::FerricPrussianCyanotype,
        Self::PlatinumPalladium,
        Self::AnthotypeBeetChlorophyll,
        Self::PerovskiteQuantumDot,
        Self::UranylNitrateRadioactive,
        Self::PhosphorescentZincSulfide,
        Self::GoldColloidChrysotype,
        Self::LiquidCheddarPhotopolymer,
    ];

    /// Full human-readable display label for the Film Lab inspector.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SilverBromoiodideTabular => "Ag(Br,I) Tabular T-Grain (Modern)",
            Self::SilverBromideCubic => "AgBr Cubic Classic (Tri-X / Cine)",
            Self::SilverChlorideFine => "AgCl Fine Micro-Crystal (High Acutance)",
            Self::SilverIodideDaguerre => "AgI Wet-Plate Collodion (1851 Red-Blind)",
            Self::FerricPrussianCyanotype => "Fe³⁺ Ferric Cyanotype (1842 Prussian Blue)",
            Self::PlatinumPalladium => "Pt/Pd Noble Metal (Velvety 10-Stop)",
            Self::AnthotypeBeetChlorophyll => "Anthotype Beet / Turmeric Juice (Botanical)",
            Self::PerovskiteQuantumDot => "CsPbBr₃ Perovskite Quantum Dots (n=1.92)",
            Self::UranylNitrateRadioactive => "UO₂(NO₃)₂ Radioactive Uranotype (1858)",
            Self::PhosphorescentZincSulfide => "ZnS:Cu Glow Phosphor (Heavy Mie Bloom)",
            Self::GoldColloidChrysotype => "Au⁰ Nanogold Chrysotype (Violet-Gold)",
            Self::LiquidCheddarPhotopolymer => "Aged Liquid Cheddar Photopolymer (Dairy)",
        }
    }

    /// Compact badge label for diagrams and telemetry strips.
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::SilverBromoiodideTabular => "Ag(Br,I) T-Grain",
            Self::SilverBromideCubic => "AgBr Cubic",
            Self::SilverChlorideFine => "AgCl Fine",
            Self::SilverIodideDaguerre => "AgI Wet-Plate",
            Self::FerricPrussianCyanotype => "Fe3+ Cyanotype",
            Self::PlatinumPalladium => "Pt/Pd Noble",
            Self::AnthotypeBeetChlorophyll => "Anthotype Plant",
            Self::PerovskiteQuantumDot => "CsPbBr3 Q-Dot",
            Self::UranylNitrateRadioactive => "UO2 Uranotype",
            Self::PhosphorescentZincSulfide => "ZnS:Cu Phosphor",
            Self::GoldColloidChrysotype => "Au0 Chrysotype",
            Self::LiquidCheddarPhotopolymer => "Cheddar Polymer",
        }
    }

    /// Effective refractive index `n_emulsion` of the gelatin/binder + photosensitive crystal suspension.
    pub const fn n_emulsion(self) -> f32 {
        match self {
            Self::SilverBromoiodideTabular => 1.53,
            Self::SilverBromideCubic => 1.54,
            Self::SilverChlorideFine => 1.51,
            Self::SilverIodideDaguerre => 1.58,
            Self::FerricPrussianCyanotype => 1.46,
            Self::PlatinumPalladium => 1.52,
            Self::AnthotypeBeetChlorophyll => 1.42,
            Self::PerovskiteQuantumDot => 1.92,
            Self::UranylNitrateRadioactive => 1.62,
            Self::PhosphorescentZincSulfide => 1.78,
            Self::GoldColloidChrysotype => 1.56,
            Self::LiquidCheddarPhotopolymer => 1.47,
        }
    }

    /// Physical Mie scattering mean-free-path `[R, G, B]` in micrometers (smaller = heavier hazy glow).
    pub const fn scatter_um(self) -> [f32; 3] {
        match self {
            Self::SilverBromoiodideTabular => [20.0, 17.0, 14.0],
            Self::SilverBromideCubic => [15.5, 13.0, 10.5],
            Self::SilverChlorideFine => [28.0, 25.0, 22.0],
            Self::SilverIodideDaguerre => [11.0, 9.0, 7.5],
            Self::FerricPrussianCyanotype => [18.0, 15.0, 12.0],
            Self::PlatinumPalladium => [26.0, 24.0, 21.0],
            Self::AnthotypeBeetChlorophyll => [9.0, 7.5, 6.0],
            Self::PerovskiteQuantumDot => [10.5, 9.5, 8.5],
            Self::UranylNitrateRadioactive => [12.5, 11.0, 9.5],
            Self::PhosphorescentZincSulfide => [5.5, 4.8, 4.5],
            Self::GoldColloidChrysotype => [16.0, 13.5, 12.0],
            Self::LiquidCheddarPhotopolymer => [7.2, 6.2, 5.2],
        }
    }

    /// Default grain morphology for this crystal material.
    pub const fn grain_morphology(self) -> GrainMorphology {
        match self {
            Self::SilverBromoiodideTabular => GrainMorphology::TabularTGrain,
            Self::SilverBromideCubic | Self::UranylNitrateRadioactive => GrainMorphology::CubicClassic,
            Self::SilverChlorideFine
            | Self::FerricPrussianCyanotype
            | Self::PlatinumPalladium
            | Self::PerovskiteQuantumDot
            | Self::GoldColloidChrysotype => GrainMorphology::MicroFine,
            Self::SilverIodideDaguerre
            | Self::AnthotypeBeetChlorophyll
            | Self::PhosphorescentZincSulfide
            | Self::LiquidCheddarPhotopolymer => GrainMorphology::CoarseClumped,
        }
    }

    /// Default RMS granularity index, crystal diameter (µm), and clumping factor `(rms, diam_um, clumping)`.
    pub const fn grain_defaults(self) -> (f32, f32, f32) {
        match self {
            Self::SilverBromoiodideTabular => (9.5, 10.0, 0.30),
            Self::SilverBromideCubic => (15.0, 14.5, 0.58),
            Self::SilverChlorideFine => (4.5, 5.2, 0.16),
            Self::SilverIodideDaguerre => (18.5, 16.5, 0.72),
            Self::FerricPrussianCyanotype => (8.2, 8.5, 0.34),
            Self::PlatinumPalladium => (5.2, 6.0, 0.18),
            Self::AnthotypeBeetChlorophyll => (14.5, 15.0, 0.68),
            Self::PerovskiteQuantumDot => (11.0, 8.0, 0.28),
            Self::UranylNitrateRadioactive => (19.5, 15.5, 0.66),
            Self::PhosphorescentZincSulfide => (17.0, 16.0, 0.70),
            Self::GoldColloidChrysotype => (6.8, 7.2, 0.24),
            Self::LiquidCheddarPhotopolymer => (16.2, 17.5, 0.78),
        }
    }

    /// Default Schwarzschild long-exposure reciprocity exponents `[R, G, B]`.
    pub const fn reciprocity_p(self) -> [f32; 3] {
        match self {
            Self::SilverBromoiodideTabular => [0.87, 0.87, 0.86],
            Self::SilverBromideCubic => [0.81, 0.80, 0.79],
            Self::SilverChlorideFine => [0.84, 0.84, 0.84],
            Self::SilverIodideDaguerre => [0.64, 0.64, 0.64],
            Self::FerricPrussianCyanotype => [0.92, 0.92, 0.92],
            Self::PlatinumPalladium => [0.94, 0.94, 0.94],
            Self::AnthotypeBeetChlorophyll => [0.58, 0.56, 0.62],
            Self::PerovskiteQuantumDot => [0.96, 0.95, 0.97],
            Self::UranylNitrateRadioactive => [0.76, 0.72, 0.70],
            Self::PhosphorescentZincSulfide => [0.98, 0.99, 0.95],
            Self::GoldColloidChrysotype => [0.90, 0.88, 0.91],
            Self::LiquidCheddarPhotopolymer => [0.70, 0.68, 0.62],
        }
    }
}

impl FilmStock {
    /// Applies a [`CrystalMaterial`]'s optical & grain physics onto this stock.
    ///
    /// When `apply_full_chemistry` is `true`, exotic/historical crystals also configure their
    /// signature process, spectral sensitizer, dye chemistry, and auto-white-balance preservation
    /// so selecting e.g. **Cyanotype**, **Uranotype**, **Chrysotype**, or **Liquid Cheddar**
    /// immediately produces its authentic photochemical look!
    pub fn apply_crystal_material(&mut self, mat: CrystalMaterial, apply_full_chemistry: bool) {
        self.crystal_material = mat;
        self.emulsion.n_emulsion = mat.n_emulsion();
        self.emulsion.scatter_um = mat.scatter_um();
        let (rms, diam, clump) = mat.grain_defaults();
        self.grain_spec.morphology = mat.grain_morphology();
        self.grain_spec.rms_granularity = rms;
        self.grain_spec.crystal_diameter_um = [diam * 0.94, diam, diam * 1.08];
        self.grain_spec.clumping = clump;
        self.reciprocity_p = mat.reciprocity_p();

        if !apply_full_chemistry {
            return;
        }

        match mat {
            CrystalMaterial::SilverBromoiodideTabular => {
                if self.process.is_monochrome() {
                    self.spectral_profile = SpectralProfile::PanchromaticBwTabular;
                    self.dye_set = DyeSet::silver_monochrome();
                } else {
                    self.auto_white_balance = 1.0;
                }
            }
            CrystalMaterial::SilverBromideCubic => {
                if self.process.is_monochrome() {
                    self.spectral_profile = SpectralProfile::PanchromaticBwClassic;
                    self.dye_set = DyeSet::silver_monochrome();
                } else {
                    self.auto_white_balance = 1.0;
                }
            }
            CrystalMaterial::SilverChlorideFine => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::OrthochromaticBlue;
                self.dye_set = DyeSet::silver_monochrome();
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 1.0;
                for c in &mut self.hd_curves {
                    c.gamma = 0.88;
                    c.d_max = 2.75;
                }
            }
            CrystalMaterial::SilverIodideDaguerre => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::OrthochromaticBlue;
                self.dye_set = DyeSet::sepia_sulfide();
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 0.0;
                self.iso = 25;
                for c in &mut self.hd_curves {
                    c.d_min = 0.08;
                    c.d_max = 2.75;
                    c.gamma = 1.40;
                    c.toe_softness = 0.72;
                    c.shoulder_softness = 0.84;
                }
            }
            CrystalMaterial::FerricPrussianCyanotype => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::OrthochromaticBlue;
                self.dye_set = DyeSet::cyanotype_prussian_blue();
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 0.0;
                self.iso = 25;
                for c in &mut self.hd_curves {
                    c.d_min = 0.04;
                    c.d_max = 2.65;
                    c.gamma = 1.32;
                    c.toe_softness = 0.92;
                    c.shoulder_softness = 1.05;
                }
            }
            CrystalMaterial::PlatinumPalladium => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::PanchromaticBwTabular;
                self.dye_set = DyeSet::sepia_sulfide();
                // Subtle warm neutral-charcoal noble metal paper tone
                for i in 0..7 {
                    let t = i as f64 / 6.0;
                    let a = 0.42 - 0.12 * t;
                    self.dye_set.cyan[i] = a;
                    self.dye_set.magenta[i] = a;
                    self.dye_set.yellow[i] = a;
                }
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 0.0;
                for c in &mut self.hd_curves {
                    c.d_min = 0.06;
                    c.d_max = 2.35;
                    c.gamma = 0.96;
                    c.toe_softness = 1.50;
                    c.shoulder_softness = 1.60;
                }
            }
            CrystalMaterial::AnthotypeBeetChlorophyll => {
                self.process = FilmProcess::ColorNegativeC41;
                self.spectral_profile = SpectralProfile::DichromaticAutochrome;
                self.dye_set = DyeSet::soup_expired_acid();
                self.emulsion.yellow_filter_um = 0.8;
                self.auto_white_balance = 0.22;
                self.iso = 25;
                for c in &mut self.hd_curves {
                    c.d_min = 0.28;
                    c.d_max = 1.85;
                    c.gamma = 0.48;
                    c.toe_softness = 1.50;
                    c.shoulder_softness = 1.55;
                }
            }
            CrystalMaterial::PerovskiteQuantumDot => {
                self.process = FilmProcess::SlideReversalE6;
                self.spectral_profile = SpectralProfile::E6SlideVelvia;
                self.dye_set = DyeSet::e6_velvia();
                self.emulsion.yellow_filter_um = 1.4;
                self.auto_white_balance = 0.85;
                self.iso = 1600;
                self.dir_matrix = [[1.28, -0.16, -0.12], [-0.14, 1.28, -0.14], [-0.12, -0.16, 1.28]];
                for c in &mut self.hd_curves {
                    c.d_min = 0.06;
                    c.d_max = 3.35;
                    c.gamma = 2.05;
                }
            }
            CrystalMaterial::UranylNitrateRadioactive => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::OrthochromaticBlue;
                self.dye_set = DyeSet::uranotype_rust_red();
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 0.0;
                self.iso = 50;
                for c in &mut self.hd_curves {
                    c.d_min = 0.06;
                    c.d_max = 2.75;
                    c.gamma = 1.36;
                    c.toe_softness = 0.88;
                    c.shoulder_softness = 1.02;
                }
            }
            CrystalMaterial::PhosphorescentZincSulfide => {
                self.process = FilmProcess::SlideReversalE6;
                self.spectral_profile = SpectralProfile::Ecn2Tungsten3200K;
                self.dye_set = DyeSet::cross_process_e6_c41();
                self.emulsion.yellow_filter_um = 1.2;
                self.emulsion.anti_halation_backing = AntiHalationBacking::Mirror { reflectance: 0.92 };
                self.auto_white_balance = 0.45;
                self.iso = 800;
                for c in &mut self.hd_curves {
                    c.d_min = 0.10;
                    c.d_max = 2.95;
                    c.gamma = 1.55;
                }
            }
            CrystalMaterial::GoldColloidChrysotype => {
                self.process = FilmProcess::BlackAndWhite;
                self.spectral_profile = SpectralProfile::PanchromaticBwClassic;
                self.dye_set = DyeSet::chrysotype_gold_violet();
                self.emulsion.yellow_filter_um = 0.0;
                self.auto_white_balance = 0.0;
                self.iso = 50;
                for c in &mut self.hd_curves {
                    c.d_min = 0.05;
                    c.d_max = 2.65;
                    c.gamma = 1.28;
                    c.toe_softness = 1.05;
                    c.shoulder_softness = 1.12;
                }
            }
            CrystalMaterial::LiquidCheddarPhotopolymer => {
                self.process = FilmProcess::SlideReversalE6;
                self.spectral_profile = SpectralProfile::RedscaleReversed;
                self.dye_set = DyeSet::cheese_curd_carotene();
                self.emulsion.yellow_filter_um = 2.8;
                self.emulsion.anti_halation_backing = AntiHalationBacking::StrippedAir;
                self.auto_white_balance = 0.12;
                self.iso = 200;
                for c in &mut self.hd_curves {
                    c.d_min = 0.10;
                    c.d_max = 2.65;
                    c.gamma = 1.38;
                    c.toe_softness = 1.05;
                    c.shoulder_softness = 1.15;
                }
            }
        }
    }

    /// Applies a [`FilmBaseMaterial`] substrate's physical thickness, refractive index, and absorption.
    pub fn apply_base_material(&mut self, base: FilmBaseMaterial) {
        base.apply_to_stack(&mut self.emulsion);
    }

    /// Applies a [`DyePreset`] chromogenic or toning chemistry onto this stock.
    pub fn apply_dye_preset(&mut self, preset: DyePreset) {
        self.dye_set = preset.dye_set();
        if matches!(
            preset,
            DyePreset::CyanotypePrussianBlue
                | DyePreset::SepiaSulfide
                | DyePreset::UranotypeRustRed
                | DyePreset::ChrysotypeGoldViolet
                | DyePreset::CheeseCurdCarotene
        ) {
            self.auto_white_balance = 0.0;
        } else if matches!(preset, DyePreset::CrossProcessE6InC41 | DyePreset::SoupExpiredAcid) {
            self.auto_white_balance = 0.35;
        }
    }

    /// Updates this stock's 3×3 DIR interlayer matrix from intuitive `(saturation, twist)` parameters:
    /// - `saturation` in `-0.25..=+0.45`: positive = sharper vivid interlayer inhibition (Ektar / Velvia),
    ///   negative = muted vintage dye bleed.
    /// - `twist` in `-0.35..=+0.35`: asymmetric clockwise/counter-clockwise RGB interlayer crosstalk.
    pub fn set_dir_saturation_and_twist(&mut self, saturation: f32, twist: f32) {
        let s = saturation.clamp(-0.30, 0.50);
        let t = twist.clamp(-0.40, 0.40);
        let diag = 1.0 + s;
        let off_pos = -0.5 * s + t;
        let off_neg = -0.5 * s - t;
        self.dir_matrix = [[diag, off_pos, off_neg], [off_neg, diag, off_pos], [off_pos, off_neg, diag]];
    }

    /// Extracts `(saturation, twist)` summary values from the current 3×3 DIR matrix.
    pub fn dir_saturation_and_twist(&self) -> (f32, f32) {
        let diag_avg = (self.dir_matrix[0][0] + self.dir_matrix[1][1] + self.dir_matrix[2][2]) / 3.0;
        let sat = (diag_avg - 1.0).clamp(-0.30, 0.50);
        let twist = 0.5 * (self.dir_matrix[0][1] - self.dir_matrix[0][2]);
        (sat, twist.clamp(-0.40, 0.40))
    }

    /// Synthesizes a guaranteed-usable, physically valid wild experimental film stock from `seed`!
    pub fn randomize_wacky(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        let mut next = || -> u64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let next_f = |rng: &mut dyn FnMut() -> u64, lo: f32, hi: f32| -> f32 {
            let u = ((rng() >> 11) as f64) / ((1u64 << 53) as f64);
            lo + (hi - lo) * (u as f32)
        };

        // Pick among the wild crystals & spectral profiles for playful, vivid results.
        let wacky_crystals = [
            CrystalMaterial::PerovskiteQuantumDot,
            CrystalMaterial::UranylNitrateRadioactive,
            CrystalMaterial::FerricPrussianCyanotype,
            CrystalMaterial::GoldColloidChrysotype,
            CrystalMaterial::PhosphorescentZincSulfide,
            CrystalMaterial::LiquidCheddarPhotopolymer,
            CrystalMaterial::AnthotypeBeetChlorophyll,
            CrystalMaterial::SilverIodideDaguerre,
            CrystalMaterial::SilverBromideCubic,
        ];
        let crystal = wacky_crystals[(next() as usize) % wacky_crystals.len()];

        let wacky_profiles = [
            SpectralProfile::AerochromeInfrared,
            SpectralProfile::LomochromePurple,
            SpectralProfile::LomochromeTurquoise,
            SpectralProfile::RedscaleReversed,
            SpectralProfile::DichromaticAutochrome,
            SpectralProfile::E6SlideVelvia,
            SpectralProfile::Ecn2Tungsten3200K,
            SpectralProfile::OrthochromaticBlue,
        ];
        let profile = wacky_profiles[(next() as usize) % wacky_profiles.len()];

        let bases = FilmBaseMaterial::ALL;
        let base = bases[(next() as usize) % bases.len()];

        let backings = [
            AntiHalationBacking::StrippedAir,
            AntiHalationBacking::Mirror { reflectance: next_f(&mut next, 0.72, 0.96) },
            AntiHalationBacking::DyedBase { absorbance: next_f(&mut next, 0.25, 1.10) },
        ];
        let backing = backings[(next() as usize) % backings.len()];

        let mut stock = kodak_aerochrome_ir();
        let tag = (next() % 900) + 100;
        let prefixes = ["Hyper", "Proto", "Quantum", "Astro", "Psycho", "Bio", "Rad", "Neo", "Alchemy", "Flux"];
        let suffixes = ["Chrome", "Scope", "Pan", "Vision", "Grain", "Lux", "Lith", "Graph", "X", "Soup"];
        let pre = prefixes[(next() as usize) % prefixes.len()];
        let suf = suffixes[(next() as usize) % suffixes.len()];
        stock.id = format!("{}-{}-{tag}", pre.to_ascii_lowercase(), suf.to_ascii_lowercase());
        stock.short_name = format!("{pre}{suf} {tag}");
        stock.full_name = format!("ErisLab {pre}{suf} {tag} ({})", crystal.short_label());
        stock.manufacturer = "ErisLab".into();
        stock.iso = [50, 100, 200, 400, 800, 1600, 3200][(next() as usize) % 7];

        stock.apply_crystal_material(crystal, true);
        // Mix in a wild spectral profile when non-monochrome
        if !stock.process.is_monochrome() {
            stock.spectral_profile = profile;
            let sat = next_f(&mut next, -0.10, 0.34);
            let twist = next_f(&mut next, -0.18, 0.18);
            stock.set_dir_saturation_and_twist(sat, twist);
            stock.auto_white_balance = next_f(&mut next, 0.15, 0.80);
        }
        stock.apply_base_material(base);
        stock.emulsion.anti_halation_backing = backing;
        stock.description = format!(
            "Procedural Film Lab synthesis: {} crystals on {} with {}.",
            crystal.short_label(),
            base.label(),
            profile.label()
        );
        stock
    }
}

/// Formats a live scientific telemetry line for the Film Lab bench header readout.
pub fn format_film_lab_telemetry(stock: &FilmStock, settings: &FilmProcessSettings) -> String {
    let eff_stack = stock.emulsion.with_strip_remjet(settings.strip_remjet);
    let psf = trace_emulsion_psf_rays(&eff_stack, 1_400);
    let theta_c_deg = eff_stack.critical_angle_rad().to_degrees();
    let hal_r_pct = (psf.integrated_halation_rgb[0] * settings.halation_strength * 100.0).clamp(0.0, 999.0);
    let rms = stock.grain_spec.effective_rms(settings.format, settings.push_pull_stops, settings.grain_strength);
    format!(
        "{} · {} (n={:.2}) · Base {:.0}µm (n={:.2}, θc={:.1}°) · TIR {:.0}µm · Halation R {:.1}% · Irrad {:.1}µm · RMS {:.1}",
        stock.process.short_label(),
        stock.crystal_material.short_label(),
        eff_stack.n_emulsion,
        eff_stack.base_thickness_um,
        eff_stack.n_base,
        theta_c_deg,
        psf.tir_peak_radius_um,
        hal_r_pct,
        psf.irradiation_sigma_um[0],
        rms,
    )
}

/// Returns all 8 experimental, historical, and wacky Film Lab presets (just like `exotic_lenses()`).
pub fn exotic_films() -> Vec<FilmStock> {
    vec![
        kodak_aerochrome_ir(),
        lomochrome_purple_400(),
        redscale_xr_200(),
        bleach_bypass_500t(),
        herschel_cyanotype_1842(),
        radioactive_uranotype_1858(),
        perovskite_qdot_1600(),
        cheddarchrome_200(),
    ]
}

fn kodak_aerochrome_ir() -> FilmStock {
    FilmStock {
        id: "kodak-aerochrome-ir".into(),
        short_name: "Aerochrome IR".into(),
        full_name: "Kodak Aerochrome III 1443 (IR)".into(),
        manufacturer: "Kodak".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 400,
        balance_kelvin: 5500,
        description: "False-color infrared E-6 aerial transparency film transforming living foliage and warm reds into electric crimson-magenta against deep indigo skies.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 0.72,
        emulsion: EmulsionStack {
            overcoat_um: 1.4,
            blue_layer_um: 5.0,
            yellow_filter_um: 1.8,
            green_layer_um: 4.8,
            red_layer_um: 5.2,
            base_thickness_um: 120.0,
            n_emulsion: 1.54,
            n_base: 1.54,
            base_absorption_per_mm: 0.12,
            anti_halation_backing: AntiHalationBacking::DyedBase { absorbance: 0.75 },
            scatter_um: [13.5, 11.5, 10.0],
        },
        spectral_profile: SpectralProfile::AerochromeInfrared,
        hd_curves: [
            HdCurve { d_min: 0.08, d_max: 3.18, gamma: 1.85, toe_softness: 0.78, shoulder_softness: 0.85, speed_offset_ev: 0.08 },
            HdCurve { d_min: 0.08, d_max: 3.15, gamma: 1.78, toe_softness: 0.80, shoulder_softness: 0.86, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.09, d_max: 3.22, gamma: 1.82, toe_softness: 0.76, shoulder_softness: 0.84, speed_offset_ev: -0.05 },
        ],
        dir_matrix: [
            [1.24, -0.14, -0.10],
            [-0.12, 1.22, -0.10],
            [-0.10, -0.12, 1.22],
        ],
        dye_set: DyeSet::e6_velvia(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 12.2,
            crystal_diameter_um: [12.0, 12.4, 13.0],
            chroma_coupling: 0.56,
            clumping: 0.44,
            midtone_peak: 0.34,
            shadow_rolloff: 1.18,
            highlight_rolloff: 1.32,
        },
        reciprocity_p: [0.80, 0.78, 0.82],
    }
}

fn lomochrome_purple_400() -> FilmStock {
    FilmStock {
        id: "lomo-purple-400".into(),
        short_name: "Lomo Purple".into(),
        full_name: "LomoChrome Purple XR 400".into(),
        manufacturer: "Lomography".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 400,
        balance_kelvin: 5500,
        description: "Psychedelic channel-swapped C-41 emulsion shifting lush greens into vivid ultraviolet-plum and deep violet while preserving natural warm skin tones.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 0.68,
        emulsion: EmulsionStack::c41_tac_125(0.95, [15.0, 13.0, 11.0]),
        spectral_profile: SpectralProfile::LomochromePurple,
        hd_curves: [
            HdCurve { d_min: 0.20, d_max: 2.48, gamma: 0.68, toe_softness: 0.96, shoulder_softness: 1.18, speed_offset_ev: 0.04 },
            HdCurve { d_min: 0.22, d_max: 2.44, gamma: 0.66, toe_softness: 0.98, shoulder_softness: 1.20, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.50, gamma: 0.70, toe_softness: 0.94, shoulder_softness: 1.16, speed_offset_ev: 0.04 },
        ],
        dir_matrix: [
            [1.16, -0.09, -0.07],
            [-0.08, 1.16, -0.08],
            [-0.07, -0.09, 1.16],
        ],
        dye_set: DyeSet::c41_kodak_vivid(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 13.8,
            crystal_diameter_um: [13.0, 13.6, 14.5],
            chroma_coupling: 0.64,
            clumping: 0.54,
            midtone_peak: 0.35,
            shadow_rolloff: 1.08,
            highlight_rolloff: 1.26,
        },
        reciprocity_p: [0.80, 0.79, 0.78],
    }
}

fn redscale_xr_200() -> FilmStock {
    FilmStock {
        id: "redscale-xr-200".into(),
        short_name: "Redscale 200".into(),
        full_name: "Redscale XR 200 (Back-Exposed)".into(),
        manufacturer: "ErisLab".into(),
        process: FilmProcess::ColorNegativeC41,
        iso: 200,
        balance_kelvin: 3200,
        description: "Color negative spooled backwards so photons pass through the amber base into the Red emulsion first, bathing scenes in apocalyptic molten copper and crimson.".into(),
        crystal_material: CrystalMaterial::SilverBromideCubic,
        auto_white_balance: 0.14,
        emulsion: EmulsionStack {
            overcoat_um: 1.5,
            blue_layer_um: 5.5,
            yellow_filter_um: 2.0,
            green_layer_um: 5.2,
            red_layer_um: 5.8,
            base_thickness_um: 135.0,
            n_emulsion: 1.54,
            n_base: 1.50,
            base_absorption_per_mm: 0.42,
            anti_halation_backing: AntiHalationBacking::StrippedAir,
            scatter_um: [13.5, 11.5, 9.5],
        },
        spectral_profile: SpectralProfile::RedscaleReversed,
        hd_curves: [
            HdCurve { d_min: 0.16, d_max: 2.55, gamma: 0.70, toe_softness: 0.98, shoulder_softness: 1.28, speed_offset_ev: 0.35 },
            HdCurve { d_min: 0.22, d_max: 2.35, gamma: 0.64, toe_softness: 1.05, shoulder_softness: 1.24, speed_offset_ev: -0.25 },
            HdCurve { d_min: 0.30, d_max: 2.05, gamma: 0.56, toe_softness: 1.15, shoulder_softness: 1.20, speed_offset_ev: -0.90 },
        ],
        dir_matrix: [
            [1.12, -0.06, -0.06],
            [-0.06, 1.10, -0.04],
            [-0.04, -0.05, 1.09],
        ],
        dye_set: DyeSet::c41_kodak_vivid(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 14.2,
            crystal_diameter_um: [13.8, 14.2, 15.0],
            chroma_coupling: 0.52,
            clumping: 0.56,
            midtone_peak: 0.36,
            shadow_rolloff: 1.04,
            highlight_rolloff: 1.24,
        },
        reciprocity_p: [0.82, 0.78, 0.72],
    }
}

fn bleach_bypass_500t() -> FilmStock {
    FilmStock {
        id: "bleach-bypass-500t".into(),
        short_name: "Bleach Bypass".into(),
        full_name: "Vision3 500T Bleach Bypass".into(),
        manufacturer: "ErisLab".into(),
        process: FilmProcess::CinemaEcn2,
        iso: 500,
        balance_kelvin: 3200,
        description: "ECN-2 cinema negative processed skipping the bleach bath: developed metallic silver remains on top of CMY dyes for gritty crushed contrast, muted steel tones, and silver bite.".into(),
        crystal_material: CrystalMaterial::SilverBromoiodideTabular,
        auto_white_balance: 0.85,
        emulsion: EmulsionStack::cinestill_stripped_125(),
        spectral_profile: SpectralProfile::Ecn2Tungsten3200K,
        hd_curves: [
            HdCurve { d_min: 0.22, d_max: 2.85, gamma: 0.86, toe_softness: 0.72, shoulder_softness: 0.92, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.24, d_max: 2.88, gamma: 0.88, toe_softness: 0.70, shoulder_softness: 0.90, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.26, d_max: 2.84, gamma: 0.84, toe_softness: 0.74, shoulder_softness: 0.94, speed_offset_ev: -0.04 },
        ],
        dir_matrix: [
            [1.04, -0.02, -0.02],
            [-0.02, 1.04, -0.02],
            [-0.02, -0.02, 1.04],
        ],
        dye_set: DyeSet::bleach_bypass_silver(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 16.4,
            crystal_diameter_um: [14.2, 14.8, 15.8],
            chroma_coupling: 0.28,
            clumping: 0.64,
            midtone_peak: 0.32,
            shadow_rolloff: 1.02,
            highlight_rolloff: 1.20,
        },
        reciprocity_p: [0.85, 0.84, 0.84],
    }
}

fn herschel_cyanotype_1842() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.04,
        d_max: 2.65,
        gamma: 1.32,
        toe_softness: 0.92,
        shoulder_softness: 1.05,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "cyanotype-1842".into(),
        short_name: "Cyanotype 1842".into(),
        full_name: "Herschel Cyanotype 1842 (Fe³⁺)".into(),
        manufacturer: "Historic".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 25,
        balance_kelvin: 5500,
        description: "Sir John Herschel & Anna Atkins 1842 iron-salt blueprint photochemistry developing UV/blue exposure into deep Prussian Blue Fe₄[Fe(CN)₆]₃ pigment on cotton rag.".into(),
        crystal_material: CrystalMaterial::FerricPrussianCyanotype,
        auto_white_balance: 0.0,
        emulsion: EmulsionStack {
            overcoat_um: 0.8,
            blue_layer_um: 6.0,
            yellow_filter_um: 0.0,
            green_layer_um: 4.0,
            red_layer_um: 4.0,
            base_thickness_um: 240.0,
            n_emulsion: 1.46,
            n_base: 1.44,
            base_absorption_per_mm: 0.55,
            anti_halation_backing: AntiHalationBacking::DyedBase { absorbance: 1.2 },
            scatter_um: [18.0, 15.0, 12.0],
        },
        spectral_profile: SpectralProfile::OrthochromaticBlue,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::cyanotype_prussian_blue(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::MicroFine,
            rms_granularity: 8.2,
            crystal_diameter_um: [8.5, 8.5, 8.5],
            chroma_coupling: 0.0,
            clumping: 0.34,
            midtone_peak: 0.36,
            shadow_rolloff: 1.12,
            highlight_rolloff: 1.28,
        },
        reciprocity_p: [0.92, 0.92, 0.92],
    }
}

fn radioactive_uranotype_1858() -> FilmStock {
    let hd = HdCurve {
        d_min: 0.06,
        d_max: 2.75,
        gamma: 1.36,
        toe_softness: 0.88,
        shoulder_softness: 1.02,
        speed_offset_ev: 0.0,
    };
    FilmStock {
        id: "uranotype-1858".into(),
        short_name: "Uranotype 1858".into(),
        full_name: "Radioactive Uranotype 1858 (UO₂)".into(),
        manufacturer: "Historic".into(),
        process: FilmProcess::BlackAndWhite,
        iso: 50,
        balance_kelvin: 5500,
        description: "1858 radioactive uranyl nitrate print chemistry developing into rich terracotta brick-red uranyl ferrocyanide with faint yellow-green fluorescence fog. Pairs nicely with thoriated glass!".into(),
        crystal_material: CrystalMaterial::UranylNitrateRadioactive,
        auto_white_balance: 0.0,
        emulsion: EmulsionStack {
            overcoat_um: 1.2,
            blue_layer_um: 5.5,
            yellow_filter_um: 0.0,
            green_layer_um: 5.0,
            red_layer_um: 5.0,
            base_thickness_um: 480.0,
            n_emulsion: 1.62,
            n_base: 1.52,
            base_absorption_per_mm: 0.18,
            anti_halation_backing: AntiHalationBacking::StrippedAir,
            scatter_um: [12.5, 11.0, 9.5],
        },
        spectral_profile: SpectralProfile::OrthochromaticBlue,
        hd_curves: [hd, hd, hd],
        dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dye_set: DyeSet::uranotype_rust_red(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CubicClassic,
            rms_granularity: 18.0,
            crystal_diameter_um: [14.5, 14.5, 14.5],
            chroma_coupling: 0.0,
            clumping: 0.64,
            midtone_peak: 0.34,
            shadow_rolloff: 1.06,
            highlight_rolloff: 1.22,
        },
        reciprocity_p: [0.76, 0.72, 0.70],
    }
}

fn perovskite_qdot_1600() -> FilmStock {
    FilmStock {
        id: "perovskite-qdot-1600".into(),
        short_name: "Perovskite 1600".into(),
        full_name: "Perovskite Quantum-Dot 1600 (CsPbBr₃)".into(),
        manufacturer: "ErisLab".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 1600,
        balance_kelvin: 5500,
        description: "High-index CsPbBr₃ semiconductor nanocrystal emulsion (n=1.92) coated onto a 180 µm synthetic diamond wafer (n=2.42, θ_c=24.4°) with a specular rear silver mirror!".into(),
        crystal_material: CrystalMaterial::PerovskiteQuantumDot,
        auto_white_balance: 0.88,
        emulsion: EmulsionStack {
            overcoat_um: 1.0,
            blue_layer_um: 4.5,
            yellow_filter_um: 1.4,
            green_layer_um: 4.5,
            red_layer_um: 4.5,
            base_thickness_um: 180.0,
            n_emulsion: 1.92,
            n_base: 2.42,
            base_absorption_per_mm: 0.04,
            anti_halation_backing: AntiHalationBacking::Mirror { reflectance: 0.90 },
            scatter_um: [10.5, 9.5, 8.5],
        },
        spectral_profile: SpectralProfile::E6SlideVelvia,
        hd_curves: [
            HdCurve { d_min: 0.06, d_max: 3.35, gamma: 2.02, toe_softness: 0.68, shoulder_softness: 0.78, speed_offset_ev: 0.04 },
            HdCurve { d_min: 0.06, d_max: 3.35, gamma: 2.00, toe_softness: 0.70, shoulder_softness: 0.80, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.06, d_max: 3.38, gamma: 2.04, toe_softness: 0.68, shoulder_softness: 0.78, speed_offset_ev: 0.02 },
        ],
        dir_matrix: [
            [1.28, -0.15, -0.13],
            [-0.14, 1.28, -0.14],
            [-0.13, -0.15, 1.28],
        ],
        dye_set: DyeSet::e6_velvia(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::MicroFine,
            rms_granularity: 10.5,
            crystal_diameter_um: [8.2, 8.5, 9.0],
            chroma_coupling: 0.68,
            clumping: 0.28,
            midtone_peak: 0.34,
            shadow_rolloff: 1.20,
            highlight_rolloff: 1.35,
        },
        reciprocity_p: [0.96, 0.95, 0.97],
    }
}

fn cheddarchrome_200() -> FilmStock {
    FilmStock {
        id: "cheddarchrome-200".into(),
        short_name: "CheddarChrome".into(),
        full_name: "CheddarChrome 200 (Dairy Emulsion)".into(),
        manufacturer: "Fromage".into(),
        process: FilmProcess::SlideReversalE6,
        iso: 200,
        balance_kelvin: 3200,
        description: "Official companion slide film to the Fromagelux 85mm pure-cheese lens: aged Liquid Cheddar β-carotene casein photopolymer with heavy whey Mie haze, coarse curd grain, and molten golden warmth.".into(),
        crystal_material: CrystalMaterial::LiquidCheddarPhotopolymer,
        auto_white_balance: 0.12,
        emulsion: EmulsionStack {
            overcoat_um: 2.0,
            blue_layer_um: 6.5,
            yellow_filter_um: 2.8,
            green_layer_um: 6.0,
            red_layer_um: 6.0,
            base_thickness_um: 165.0,
            n_emulsion: 1.47,
            n_base: 1.48,
            base_absorption_per_mm: 0.24,
            anti_halation_backing: AntiHalationBacking::StrippedAir,
            scatter_um: [7.2, 6.2, 5.2],
        },
        spectral_profile: SpectralProfile::RedscaleReversed,
        hd_curves: [
            HdCurve { d_min: 0.10, d_max: 2.70, gamma: 1.42, toe_softness: 1.02, shoulder_softness: 1.15, speed_offset_ev: 0.15 },
            HdCurve { d_min: 0.10, d_max: 2.65, gamma: 1.38, toe_softness: 1.05, shoulder_softness: 1.15, speed_offset_ev: 0.00 },
            HdCurve { d_min: 0.12, d_max: 2.55, gamma: 1.32, toe_softness: 1.10, shoulder_softness: 1.18, speed_offset_ev: -0.25 },
        ],
        dir_matrix: [
            [1.10, -0.05, -0.05],
            [-0.05, 1.08, -0.03],
            [-0.04, -0.04, 1.08],
        ],
        dye_set: DyeSet::cheese_curd_carotene(),
        grain_spec: GrainSpec {
            morphology: GrainMorphology::CoarseClumped,
            rms_granularity: 16.0,
            crystal_diameter_um: [15.5, 16.5, 17.8],
            chroma_coupling: 0.45,
            clumping: 0.78,
            midtone_peak: 0.36,
            shadow_rolloff: 1.05,
            highlight_rolloff: 1.25,
        },
        reciprocity_p: [0.70, 0.68, 0.62],
    }
}
