//! Cross-platform `wgpu::Surface` wrapper for interactive viewport presentation
//! (macOS `NSView`/`CAMetalLayer`, Android `ANativeWindow`, and desktop window targets).

use eriscamera_image::ColorSpace;

use crate::error::RenderError;

/// Configured presentation surface paired with a format-matched fullscreen render pipeline.
pub struct RenderSurface<'w> {
    pub(crate) surface: wgpu::Surface<'w>,
    pub(crate) config: wgpu::SurfaceConfiguration,
    pub(crate) pipeline: wgpu::RenderPipeline,
    pub(crate) supports_display_p3: bool,
}

impl<'w> RenderSurface<'w> {
    /// Creates and configures a [`RenderSurface`] with a format-matched presentation pipeline.
    pub(crate) fn new(
        surface: wgpu::Surface<'w>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        present_shader: &wgpu::ShaderModule,
        present_pipeline_layout: &wgpu::PipelineLayout,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let caps = surface.get_capabilities(adapter);
        if caps.formats.is_empty() {
            return Err(RenderError::Surface("surface reported zero compatible texture formats".into()));
        }

        // Prefer non-sRGB BGRA8/RGBA8 when available so our OETF-encoded display texture
        // (sRGB or Display P3) presents 1:1 without double transfer encoding. When only an
        // sRGB surface format is offered, `present.wgsl` automatically linearizes prior to output.
        let format = select_surface_format(&caps.formats);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto)
        };

        let supports_display_p3 = caps.color_spaces(format).contains(wgpu::SurfaceColorSpaces::DISPLAY_P3);
        let initial_color_space =
            if supports_display_p3 { wgpu::SurfaceColorSpace::DisplayP3 } else { wgpu::SurfaceColorSpace::Srgb };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: initial_color_space,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };

        surface.configure(device, &config);

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present_pipeline"),
            layout: Some(present_pipeline_layout),
            vertex: wgpu::VertexState {
                module: present_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: present_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self { surface, config, pipeline, supports_display_p3 })
    }

    /// Reconfigures the underlying swapchain color space (`DisplayP3` vs `Srgb`) if needed so the
    /// Metal/Vulkan swapchain always matches the rendered output gamut.
    pub(crate) fn sync_color_space(&mut self, device: &wgpu::Device, target: ColorSpace) {
        let desired = match target {
            ColorSpace::LinearDisplayP3 if self.supports_display_p3 => wgpu::SurfaceColorSpace::DisplayP3,
            _ => wgpu::SurfaceColorSpace::Srgb,
        };
        if self.config.color_space != desired {
            self.config.color_space = desired;
            self.surface.configure(device, &self.config);
        }
    }

    /// Reconfigures the underlying swapchain after a window resize.
    pub(crate) fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.config.width == w && self.config.height == h {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(device, &self.config);
    }

    /// Reconfigures the swapchain using the current cached configuration (e.g. after `Outdated`).
    pub(crate) fn reconfigure(&self, device: &wgpu::Device) {
        self.surface.configure(device, &self.config);
    }

    /// Current configured surface width in physical pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.config.width
    }

    /// Current configured surface height in physical pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.config.height
    }

    /// Active swapchain texture format.
    #[inline]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Whether the underlying swapchain supports native Display P3 presentation.
    #[inline]
    pub const fn supports_display_p3(&self) -> bool {
        self.supports_display_p3
    }

    /// Underlying `wgpu::Surface` reference.
    #[inline]
    pub fn surface(&self) -> &wgpu::Surface<'w> {
        &self.surface
    }

    /// Active `wgpu::SurfaceConfiguration`.
    #[inline]
    pub fn config(&self) -> &wgpu::SurfaceConfiguration {
        &self.config
    }
}

fn select_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    const PREFERRED: &[wgpu::TextureFormat] = &[
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ];
    for &candidate in PREFERRED {
        if formats.contains(&candidate) {
            return candidate;
        }
    }
    formats[0]
}
