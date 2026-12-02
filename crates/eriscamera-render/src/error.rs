//! Error types for the `wgpu` optical bokeh and sensor character renderer.

use thiserror::Error;

/// Errors returned by [`crate::OpticalRenderer`] and surface presentation operations.
#[derive(Debug, Error)]
pub enum RenderError {
    /// No compatible GPU adapter (Metal, Vulkan, DX12, etc.) was discovered.
    #[error("no compatible GPU adapter found")]
    NoAdapter,

    /// Requesting a logical `wgpu::Device` and `wgpu::Queue` failed.
    #[error("GPU device request failed: {0}")]
    DeviceRequest(String),

    /// Creating, configuring, or presenting to a `wgpu::Surface` failed.
    #[error("GPU surface error: {0}")]
    Surface(String),

    /// Invalid input image, depth map, PSF atlas, or render parameter was supplied.
    #[error("invalid render input: {0}")]
    InvalidInput(String),

    /// Reading back a rendered GPU texture to CPU memory failed.
    #[error("GPU readback failed: {0}")]
    Readback(String),
}
