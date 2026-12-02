//! Two-tier (in-memory + on-disk postcard) cache for ray-traced `LensPsfAtlas` instances.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eriscamera_optics::{LensPrescription, LensPsfAtlas, PsfAtlasConfig, generate_psf_atlas};

use crate::config::psf_cache_dir;

/// Quantizes a focus distance (meters) into optically uniform diopter buckets (`0.15 D` step)
/// so smoothly racking focus reuses nearby PSF atlases without regenerating every centimeter.
pub fn quantize_focus_distance_m(focus_distance_m: f32, min_focus_m: f32) -> f32 {
    let clamped = focus_distance_m.clamp(min_focus_m.max(0.15), 100.0);
    let diopters = 1.0 / clamped;
    let bucket_d = (diopters / 0.15).round() * 0.15;
    if bucket_d <= 0.02 { 50.0 } else { (1.0 / bucket_d).clamp(min_focus_m.max(0.15), 50.0) }
}

/// Quantizes an f-number to two decimal places for stable cache keys (`f/0.05..=f/64.0`).
pub fn quantize_f_stop(f_stop: f32) -> f32 {
    let clean = if f_stop.is_finite() { f_stop } else { 2.0 };
    (clean.clamp(0.05, 64.0) * 100.0).round() / 100.0
}

/// Caches ray-traced `LensPsfAtlas` artifacts in RAM and optionally on disk (`postcard`).
#[derive(Debug)]
pub struct PsfAtlasCache {
    disk_dir: Option<PathBuf>,
    memory: HashMap<String, Arc<LensPsfAtlas>>,
    max_memory_entries: usize,
}

impl Default for PsfAtlasCache {
    fn default() -> Self {
        Self::new(Some(psf_cache_dir()))
    }
}

impl PsfAtlasCache {
    /// Creates a cache backed by an optional disk directory (`None` = memory only).
    pub fn new(disk_dir: Option<PathBuf>) -> Self {
        Self { disk_dir, memory: HashMap::new(), max_memory_entries: 32 }
    }

    /// Returns the configured disk cache directory, if any.
    pub fn disk_dir(&self) -> Option<&Path> {
        self.disk_dir.as_deref()
    }

    /// Returns a cached atlas from RAM or disk, or ray-traces and caches it on miss.
    pub fn get_or_build(
        &mut self,
        lens: &LensPrescription,
        f_stop: f32,
        focus_distance_m: f32,
        config: &PsfAtlasConfig,
    ) -> Arc<LensPsfAtlas> {
        let eff_f = lens.effective_f_stop(f64::from(f_stop)) as f32;
        let q_fstop = quantize_f_stop(eff_f);
        let q_focus = quantize_focus_distance_m(focus_distance_m, lens.min_focus_m as f32);
        let key = LensPsfAtlas::compute_cache_key_for_lens(lens, q_fstop, q_focus, config);

        if let Some(hit) = self.memory.get(&key) {
            return Arc::clone(hit);
        }

        if let Some(atlas) = self.try_load_from_disk(&key) {
            let arc = Arc::new(atlas);
            self.insert_memory(key, Arc::clone(&arc));
            return arc;
        }

        let atlas = generate_psf_atlas(lens, f64::from(q_fstop), f64::from(q_focus), config);
        self.try_save_to_disk(&key, &atlas);
        let arc = Arc::new(atlas);
        self.insert_memory(key, Arc::clone(&arc));
        arc
    }

    /// Returns a cached atlas from RAM or ray-traces it into RAM only (never writes to disk),
    /// preventing disk cache bloat during interactive live Lens Editor slider drags.
    pub fn get_or_build_live(
        &mut self,
        lens: &LensPrescription,
        f_stop: f32,
        focus_distance_m: f32,
        config: &PsfAtlasConfig,
    ) -> Arc<LensPsfAtlas> {
        let eff_f = lens.effective_f_stop(f64::from(f_stop)) as f32;
        let q_fstop = quantize_f_stop(eff_f);
        let q_focus = quantize_focus_distance_m(focus_distance_m, lens.min_focus_m as f32);
        let key = LensPsfAtlas::compute_cache_key_for_lens(lens, q_fstop, q_focus, config);

        if let Some(hit) = self.memory.get(&key) {
            return Arc::clone(hit);
        }

        let atlas = generate_psf_atlas(lens, f64::from(q_fstop), f64::from(q_focus), config);
        let arc = Arc::new(atlas);
        self.insert_memory(key, Arc::clone(&arc));
        arc
    }

    /// Clears in-memory cached atlases (leaving disk cache intact).
    pub fn clear_memory(&mut self) {
        self.memory.clear();
    }

    /// Number of atlases currently cached in RAM.
    pub fn memory_len(&self) -> usize {
        self.memory.len()
    }

    fn insert_memory(&mut self, key: String, atlas: Arc<LensPsfAtlas>) {
        if self.memory.len() >= self.max_memory_entries {
            // Simple eviction of an arbitrary entry keeps memory bounded well under ~10 MB.
            if let Some(evict_key) = self.memory.keys().next().cloned() {
                self.memory.remove(&evict_key);
            }
        }
        self.memory.insert(key, atlas);
    }

    fn disk_file_path(&self, key: &str) -> Option<PathBuf> {
        self.disk_dir.as_ref().map(|dir| dir.join(format!("{key}.psf")))
    }

    fn try_load_from_disk(&self, key: &str) -> Option<LensPsfAtlas> {
        let path = self.disk_file_path(key)?;
        let bytes = fs::read(&path).ok()?;
        match LensPsfAtlas::from_bytes(&bytes) {
            Ok(atlas) => Some(atlas),
            Err(_) => {
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    fn try_save_to_disk(&self, key: &str, atlas: &LensPsfAtlas) {
        let Some(path) = self.disk_file_path(key) else {
            return;
        };
        if let Some(parent) = path.parent()
            && fs::create_dir_all(parent).is_err()
        {
            return;
        }
        if let Ok(bytes) = atlas.to_bytes() {
            let part = path.with_extension("psf.part");
            if fs::write(&part, &bytes).is_ok() {
                let _ = fs::rename(&part, &path);
            }
        }
    }
}
