# ErisCamera

Physically-based optical camera and lens emulation for macOS (with a shared, cross-platform Rust + `wgpu` core designed for Android next). ErisCamera combines **Apple Depth Pro 2** metric depth estimation with a built-in **7-wavelength polychromatic sequential optical ray-tracer** and **GPU scatter-equivalent bokeh renderer** to give any photo—RAW, DNG, HEIC, JPEG, PNG, or TIFF—the depth of field, spherical aberration, longitudinal chromatic aberration (LoCA), cat's-eye mechanical vignetting, radial distortion, veiling glare, highlight roll-off, and sensor texture of classic full-frame glass.

## Architecture

`ErisCamera` is organized as a modular Cargo workspace with strict separation between platform-neutral optical/imaging/GPU crates and the native macOS UI shell:

```text
crates/
  eriscamera-optics   Pure Rust sequential 3D skew-ray optical tracer, Schott/Ohara dispersion,
                      7-λ CIE 1931 -> Display P3 / sRGB spectral weights, polygonal iris blades,
                      3D PSF atlas generator (field × signed defocus), optical cross-section
                      and PSF gallery renderer, and 5 verified classic full-frame lens formulas.
  eriscamera-image    Linear-light HDR decoding (rawler RAW/DNG, image JPEG/PNG/TIFF/WebP,
                      macOS ImageIO HEIC/Apple ProRAW/CR3), EXIF focal/aperture/orientation
                      extraction, AgX/ACES/Reinhard tone mapping, and 8/16-bit export.
  eriscamera-depth    Pluggable DepthEstimator trait, native macOS objc2-core-ml runner for
                      apple/DepthPro2-coreml (S/B/L/H+ multi-function w4 + FOV estimator),
                      Hugging Face model downloader, Fast Guided Filter edge-aware upsampling,
                      and Equiv. Mag vs Real Dist optical mapping.
  eriscamera-render   Cross-platform wgpu (Metal on macOS, Vulkan on Android) WGSL compute &
                      render pipeline: two-layer occlusion-aware spatially-varying PSF bokeh,
                      tangential cat's-eye rotation, HDR veiling glare, radial distortion,
                      mechanical vignetting, AgX/ACES highlight roll-off, organic sensor grain,
                      and Turbo metric depth heatmap with active focus-plane contour.
  eriscamera-core     Platform-neutral PhotoSession state, TOML config, two-tier RAM + disk
                      PSF atlas cache, and ErisCameraEngine orchestration (shared by macOS GUI,
                      CLI, and future Android JNI).
  eriscamera-app      Pure-Rust objc2-app-kit native macOS dark camera-instrument GUI, clap CLI,
                      and 2× Retina headless snapshot tool (`eriscamera`).
```

## Built-In Optical Lens Catalog

Every lens is ray-traced from a full multi-element surface prescription (spherical & even-aspheric surfaces, crown/flint dispersion, mechanical clear apertures, and polygonal iris blades):

| Lens ID | Optical Formula | Layout | EFL | BFL | Max Aperture | Blades | Corner Illumination (Wide / f/4) |
|---|---|---|---:|---:|---:|---:|---:|
| `zeiss-planar-50` | Carl Zeiss Planar T* 50mm f/1.4 (C/Y & ZF) | 7E / 6G | 50.00 mm | 35.49 mm | f/1.4 | 6 | 43.2% / 90.7% |
| `leica-summilux-35` | Leica Summilux-M 35mm f/1.4 ASPH | 9E / 5G | 35.00 mm | 24.50 mm | f/1.4 | 9 | 35.0% / 91.9% |
| `helios-44-2-58` | KMZ Helios 44-2 58mm f/2 (Biotar) | 6E / 4G | 58.00 mm | 37.18 mm | f/2.0 | 8 | 35.1% / 79.9% |
| `zeiss-planar-85` | Carl Zeiss Planar T* 85mm f/1.4 | 6E / 5G | 85.00 mm | 44.03 mm | f/1.4 | 8 | 46.3% / 94.6% |
| `canon-fd-55` | Canon FD 55mm f/1.2 AL | 8E / 6G | 55.00 mm | 36.06 mm | f/1.2 | 8 | 39.1% / 91.9% |

## Install & Build

Building requires Rust (edition 2024) on Apple Silicon with macOS 26 or later:

```sh
make app        # builds target/dist/ErisCamera.app
make install    # installs into ~/Applications/ErisCamera.app
open ~/Applications/ErisCamera.app
```

Run tests and checks across the workspace:

```sh
make check
make test
```

## Using the macOS App

Launch `ErisCamera.app` (or run `eriscamera [photo]`). It opens into an interactive Studio HDR Sample scene immediately so you can test every lens, aperture stop, and focus plane before even opening a photo—or press **⌘O** / drag-and-drop any RAW, DNG, HEIC, JPEG, PNG, or TIFF onto the window.

- **Focus Reticle**: Click or drag anywhere on the image to rack focus in real time (`~4 ms` Metal frame time). Press **R** to reset focus.
- **Distance Mapping**:
  - **`Equiv. Mag`** scales scene depth by `f_emulated / f_source_35mm`, producing the exact physical depth of field you would get framing the same subject at the same magnification on the emulated lens.
  - **`Real Dist`** evaluates the emulated lens directly at the raw metric distances reported by Depth Pro 2.
- **Compare & Depth Overlays**: Hold **Space** for instant Bypass comparison, or press **1** (Rendered), **2** (Bypass), **3** (Metric Depth Heatmap with `#E55A2B` focus contour), **4** (Interactive Split Compare).
- **Zoom & Pan**: Scroll wheel zooms around the cursor (`1.0×`–`6.0×`), Option-drag or right-drag pans, double-click or **⌘0** resets view.
- **Apple Depth Pro 2 Core ML**: Download any tier (**S** ~51 MB, **B** ~188 MB, **L** ~891 MB, **H+** ~1.6 GB) plus the standalone **FOV** estimator (~91 MB) directly from the sidebar or CLI. Compiled `.mlmodelc` packages are cached under `~/Library/Application Support/ErisCamera/models/`.

## Command-Line Interface

```sh
# Launch GUI (optionally opening a photo)
eriscamera
eriscamera photo.dng

# Render a single photo with Zeiss Planar 50mm f/1.4
eriscamera render photo.dng -o out.png --lens zeiss-planar-50 --aperture 1.4 --focus-xy 0.50,0.45 --mapping equiv-mag

# Render the built-in Studio HDR sample scene
eriscamera render --studio-sample -o studio_planar50.png --lens zeiss-planar-50 --aperture 1.4 --focus 0.55

# Batch-process a folder of photos
eriscamera batch ./raws -o ./rendered --lens leica-summilux-35 --aperture 1.4 --format jpeg --quality 95

# Inspect the optical catalog, ray cross-sections, and 7-λ PSF galleries
eriscamera lenses
eriscamera ray-diagram --lens zeiss-planar-50 -o planar50_rays.png --aperture 1.4
eriscamera psf-gallery --lens zeiss-planar-50 -o planar50_psf.png --focus 2.0 --stops 1.4,2.8

# Manage Apple Depth Pro 2 Core ML models
eriscamera models status
eriscamera models download b
eriscamera models download fov

# Render a 2× Retina headless UI snapshot
eriscamera snapshot -o ui_snapshot.png --lens zeiss-planar-50 --aperture 1.4
```

## Paths & Settings

- Config: `~/.config/eriscamera/config.toml` (`$XDG_CONFIG_HOME/eriscamera/config.toml`)
- Depth Pro 2 Core ML models: `~/Library/Application Support/ErisCamera/models/` (`$ERISCAMERA_MODELS_DIR`)
- Ray-traced PSF atlas cache: `~/Library/Application Support/ErisCamera/psf_cache/` (`$ERISCAMERA_DATA_DIR`)

## License

`ErisCamera` is licensed under **GPL-3.0-or-later**. Apple Depth Pro 2 weights (`apple/DepthPro2-coreml`) are downloaded separately at runtime and remain subject to the Apple Machine Learning Research Model License.
