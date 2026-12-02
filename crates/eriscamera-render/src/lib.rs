//! Cross-platform `wgpu` optical bokeh, aberration, and sensor character renderer (Metal + Vulkan).

pub mod atlas_gpu;
pub mod error;
pub mod params;
pub mod pipeline;
pub mod surface;

pub use atlas_gpu::{GpuPsfAtlas, PsfAtlasHeaderGpu, PsfFieldCurveGpu, PsfSliceGpu};
pub use error::RenderError;
pub use params::{
    BokehQuality, OpticalCharacterParams, RenderParams, RenderTiming, RenderedOutput, ViewMode, ViewportTransform,
};
pub use pipeline::OpticalRenderer;
pub use surface::RenderSurface;

#[cfg(test)]
mod tests;
