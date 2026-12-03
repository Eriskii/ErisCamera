# ErisCamera

Physically-based optical camera and lens simulator for macOS (with a shared, cross-platform Rust + `wgpu` core). ErisCamera combines **Apple Depth Pro 2** metric depth estimation with a built-in **7-wavelength polychromatic sequential optical ray-tracer** and **GPU scatter-equivalent bokeh renderer** to give any photo—RAW, DNG, HEIC, JPEG, PNG, or TIFF—the depth of field, spherical aberration, longitudinal chromatic aberration (LoCA), cat's-eye mechanical vignetting, radial distortion, realistic glass/material transmission, veiling glare, highlight roll-off, and sensor texture of real full-frame glass—and custom or exotic optical designs.

![ErisCamera macOS App — Canon EF 135mm f/2L USM rendered on a 3084×4096 photo with Apple Depth Pro 2 H+, multi-point focus, Top Lens Banner, and real-time Optical Bench](docs/images/app-canon-135l.jpg)

---

## Optical Cutaways & Real-Photo Lens Renders

Every lens is traced in 3D from its multi-element surface prescription (spherical & even-aspheric surfaces, Sellmeier/Cauchy glass dispersion, mechanical clear apertures, polygonal iris blades, Beer-Lambert absorption, Mie scattering, and relativistic geodesic deflection for black-hole lab presets). Below, the same real photograph is rendered through three very different optical systems using **Apple Depth Pro 2 H+** and Metal:

| Lens & 3D Optical Cutaway | Real-Photo Metal Render (Depth Pro 2 H+) |
| :---: | :---: |
| ![Canon EF 135mm f/2L USM 3D Cutaway](docs/images/canon-135l-3d.png)<br>**Canon EF 135mm f/2L USM**<br>`10E/8G · 952 g` · dual emerald-mint `N-FK51A` UD front elements | ![Canon EF 135mm f/2L USM Render](docs/images/canon-135l-render.jpg)<br>**Canon EF 135mm f/2L USM @ f/2.0**<br>Crisp subject separation & creamy 135mm telephoto compression |
| ![Kodak Aero-Ektar 178mm f/2.5 (ThO₂) 3D Cutaway](docs/images/aero-ektar-178-3d.png)<br>**Kodak Aero-Ektar 178mm f/2.5 (`ThO₂`)**<br>`7E/5G · 1.27 kg` · glowing uranium-amber thoriated rear elements | ![Kodak Aero-Ektar 178mm f/2.5 (ThO₂) Render](docs/images/aero-ektar-178-render.jpg)<br>**Kodak Aero-Ektar 178mm f/2.5 (`ThO₂`) @ f/2.5**<br>Medium-format blur with aged radioactive thorium amber tint (toggle *Realistic Materials* off for UV-cured clear glass) |
| ![Singulux 50mm f/2.8 APO-GR 3D Cutaway](docs/images/singulux-50-3d.png)<br>**Singulux 50mm f/2.8 APO-GR**<br>`40` Schwarzschild black holes in 4 rings · `1.19×10²⁶ kg` (`19.9 Earths`) | ![Singulux 50mm f/2.8 APO-GR Render](docs/images/singulux-50-render.jpg)<br>**Singulux 50mm f/2.8 APO-GR @ f/2.8**<br>Pure-vacuum gravitational focusing with zero glass and zero chromatic dispersion |

<sub>Source photograph rendered above: <em>Brown pelican in front of the Golden Gate Bridge</em> (CC0 Public Domain, Wikimedia Commons).</sub>

---

## Custom Lenses & Importing (`.zmx`, `.dat`, `.txt`, `.erislens`)

ErisCamera is not limited to its built-in lenses—you can design your own optical formulas from scratch or import real lens patents and optical bench prescriptions directly.

### Visual Lens Library (`⌘K`) & Custom Lens Designer (Lens Lab)

- **Visual Lens Library (`⌘K`)**: Browse all built-in and saved custom lenses in a live searchable card grid grouped by **Classic**, **Vintage**, **Ultra-Fast**, **Exotic Lab**, and **Custom**. Every card streams a **live Metal GPU preview of your active photo** through that lens alongside its **2× Retina 2D optical cutaway**, optical badge (`☢ ThO₂`, `APO / ED`, `FAST`, `ASPH`, `GR BH`, `KERR BH`, `RN BH`, `CHEESE`, `CUSTOM`), specs, and calculated glass mass.
- **Interactive Lens Lab / Custom Lens Editor**: Build or modify multi-element prescriptions surface by surface—editing radii, thicknesses, clear apertures, conic constants, even-asphere coefficients (`A₄`–`A₁₀`), iris blade counts, glass types, and exotic elements while watching the **2D ray-trace**, **3D interactive wireframe bench**, **EFL/BFL**, and **calculated weight** update live.
- **25 Optical & Exotic Materials**: Includes SCHOTT/OHARA crown & flint glasses (`N-BK7`, `N-SK16`, `N-LAK9`, `N-LAF2`, `N-LASF9`, `N-SF11`, `N-F2`, `N-BAF10`, etc.), apochromatic fluorite & ED glass (`CaF₂`, `N-FK51A`), radioactive thoriated glass (`ThO₂-LaK`, `ThO₂-LaSF` with F-center blue/violet absorption), diamond, sapphire, water, cheddar/mozzarella cheese (with physically modeled Mie scattering), negative-index Veselago metamaterial, and gravitational black-hole rings (Schwarzschild mass, Kerr dimensionless spin `a*`, and Reissner-Nordström charge `q`).
- **Saved Custom Lenses**: Custom and imported lenses are saved as portable `.erislens` JSON files in `~/.config/eriscamera/lenses/` and automatically appear in the **Visual Lens Library (`⌘K`)**, the Inspector, and `eriscamera lenses`.

### Importing Real Optical Prescriptions

Import prescriptions straight from patent databases, optical engineering tools, and rendering repositories with zero external conversion steps:

| Format | Extension | Supported Features |
| --- | :---: | --- |
| **Zemax OpticStudio** | `.zmx` | UTF-8 and UTF-16LE/BE (with or without BOM), `UNIT` (`MM`, `CM`, `IN`, `METER`), `STANDARD` & `EVENASPH` surfaces, `STOP` on curved glass surfaces, ~135 SCHOTT/OHARA/HOYA/CDGM glass catalog entries + 6-digit MIL-G-174 glass codes |
| **PBRT v3 / v4** | `.dat` | Standard PBRT camera lens tables (automatic full-diameter-to-semi-diameter conversion, aperture stop detection, and optional Abbe `v_d` dispersion column) |
| **PhotonsToPhotos Optical Bench** | `.txt` | `[lens data]`, `[variable distances]`, `[aspheric data]`, `AS`/`FS` aperture & field stop markers |
| **ErisCamera Native** | `.erislens` / `.json` | Full native prescriptions including custom glass parameters, coatings, and black-hole rings |

**In the macOS app**: Choose **Lens → Import Lens (`.zmx` / `.dat` / `.erislens`)… (`⇧⌘I`)** or click **Import `.zmx` / `.dat`…** inside the **Visual Lens Library (`⌘K`)**. Imported lenses are automatically analyzed (EFL, BFL, max f-stop, glass weight), saved to your custom library, and immediately active on your photo.

**From the CLI**:

```sh
# Inspect an optical prescription and save it to your custom lens library
eriscamera import-lens path/to/patent.zmx --save

# Convert a PBRT .dat or PhotonsToPhotos .txt file to portable .erislens JSON
eriscamera import-lens path/to/dgauss.dat -o dgauss.erislens

# Render or diagram directly from a .zmx / .dat / .txt file without saving
eriscamera render photo.dng --lens path/to/patent.zmx -o rendered.jpg --banner
eriscamera ray-diagram --lens path/to/patent.zmx -o patent_rays.png
eriscamera lens-3d --lens path/to/patent.zmx -o patent_3d.png
```

---

## Built-In Optical Lens Catalog (26 Lenses)

### Classic, Vintage & Ultra-Fast Real Lenses (17)

| Lens ID | Optical Formula | Category | Layout | EFL | Max f/ | Blades | Mass | Signature |
| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | --- |
| `zeiss-biogon-21` | Carl Zeiss Biogon 21mm f/4.5 | Classic | 8E/5G | 21.0 mm | f/4.5 | 9 | 213 g | 91.7° symmetrical orthoscopic wide (`-0.13%` distortion) |
| `zeiss-distagon-28` | Carl Zeiss Distagon T* 28mm f/2 | Classic | 9E/8G | 28.0 mm | f/2.0 | 9 | 291 g | Retrofocus SLR wide-angle (`BFL 36.2 mm`) |
| `leica-summilux-35` | Leica Summilux-M 35mm f/1.4 ASPH | Classic | 9E/5G | 35.0 mm | f/1.4 | 9 | 200 g | Modern aspheric wide with crisp focus & smooth bokeh |
| `zeiss-planar-50` | Carl Zeiss Planar T* 50mm f/1.4 | Classic | 7E/6G | 50.0 mm | f/1.4 | 6 | 210 g | Classic Double-Gauss standard |
| `apo-lanthar-50` | Voigtländer APO-Lanthar 50mm f/2 APO | Classic | 10E/8G | 50.0 mm | f/2.0 | 12 | 252 g | True apochromat (`2× CaF₂ + 2× N-FK51A + 2 asph`, `0.9 µm` RMS) |
| `zeiss-planar-85` | Carl Zeiss Planar T* 85mm f/1.4 | Classic | 6E/5G | 85.0 mm | f/1.4 | 8 | 454 g | Creamy portrait separation & classic Zeiss rendering |
| `canon-ef-135-f2l` | Canon EF 135mm f/2L USM | Classic | 10E/8G | 135.0 mm | f/2.0 | 8 | 952 g | Dual `N-FK51A` UD portrait telephoto compression |
| `kodak-aero-ektar-178` | Kodak Aero-Ektar 178mm f/2.5 (`ThO₂`) | Vintage | 7E/5G | 178.0 mm | f/2.5 | 12 | 1.27 kg | WWII radioactive thorium amber glass (`23.6 mm` `ThO₂` path) |
| `super-takumar-50` | Asahi Super-Takumar 50mm f/1.4 (`ThO₂`) | Vintage | 7E/6G | 50.0 mm | f/1.4 | 6 | 211 g | Warm honey radioactive `ThO₂` tint (`14.9 mm` `ThO₂` path) |
| `helios-44-2-58` | KMZ Helios 44-2 58mm f/2 | Vintage | 6E/4G | 58.0 mm | f/2.0 | 8 | 153 g | Biotar cat's-eye mechanical swirl |
| `petzval-85` | Joseph Petzval 85mm f/2.2 (1840) | Vintage | 4E/3G | 85.0 mm | f/2.2 | 12 | 197 g | Razor-sharp center with classic 1840 Petzval field swirl |
| `trioplan-100` | Meyer-Optik Trioplan 100mm f/2.8 | Vintage | 3E/3G | 100.0 mm | f/2.8 | 15 | 193 g | Cooke Triplet bright-rimmed soap-bubble bokeh |
| `zeiss-sonnar-50` | Carl Zeiss Sonnar 50mm f/1.5 | Vintage | 7E/3G | 50.0 mm | f/1.5 | 11 | 176 g | Bertele Contax classic wide-open spherical glow |
| `zeiss-planar-50-f07` | Carl Zeiss Planar 50mm f/0.7 (NASA) | Ultra-Fast | 7E/6G | 50.0 mm | f/0.70 | 9 | 1.26 kg | Apollo / *Barry Lyndon* all-spherical f/0.70 + rear flattener |
| `leica-noctilux-50` | Leica Noctilux-M 50mm f/0.95 ASPH | Ultra-Fast | 8E/5G | 50.0 mm | f/0.95 | 11 | 538 g | Dual-asphere high-index f/0.95 (`5.2 µm` RMS wide open) |
| `canon-fd-55` | Canon FD 55mm f/1.2 AL | Ultra-Fast | 8E/6G | 55.0 mm | f/1.2 | 8 | 313 g | Hand-ground aspheric ultra-fast standard |
| `noct-nikkor-58` | Nikon Noct-Nikkor 58mm f/1.2 AI-S | Ultra-Fast | 7E/6G | 58.0 mm | f/1.2 | 9 | 370 g | Front asphere suppressing corner sagittal coma for night lights |

### Exotic Lab Presets (9)

| Lens ID | Optical Formula | Layout | EFL | Max f/ | Mass | Physics |
| --- | --- | :---: | ---: | ---: | ---: | --- |
| `singulux-50` | Singulux 50mm f/2.8 APO-GR | 40 BH (0 glass) | 50.0 mm | f/2.8 | `1.19e26 kg` (19.9 Earths) | Pure-vacuum horizon-safe Schwarzschild gravitational focusing (zero chromatic aberration) |
| `ergolux-50` | Ergolux 50mm f/2.4 APO-Kerr | 40 BH (0 glass) | 50.0 mm | f/2.4 | `1.14e26 kg` (19.1 Earths) | Pure-vacuum spinning Kerr (`a* = +0.98`) Lense-Thirring frame-dragging optics |
| `coulomblux-50` | Coulomblux 50mm f/2.0 APO-RN | 28 BH (0 glass) | 50.0 mm | f/2.0 | `9.12e25 kg` (15.3 Earths) | Pure-vacuum charged Reissner-Nordström (`q = 0.98`) fast f/2.0 gravitational imaging |
| `einstein-grav-50` | Einstein Gravitational 50mm f/1.4 | 7E/6G + BH | 50.0 mm | f/1.4 | `3.81e23 kg` (5.2 Moons) | Schwarzschild black-hole shadow & Einstein-ring radial deflection |
| `kerr-spin-50` | Kerr Spinning Black Hole 50mm f/1.4 | 7E/6G + BH | 50.0 mm | f/1.4 | `3.81e23 kg` (5.2 Moons) | Kerr (`a* = +0.95`) D-shaped asymmetric shadow & frame-dragging swirl |
| `reissner-charged-50` | Reissner-Nordström Charged BH 50mm f/1.4 | 7E/6G + BH | 50.0 mm | f/1.4 | `3.81e23 kg` (5.2 Moons) | Charged (`q = 0.92`) electrostatic spacetime repulsion & shrunken photon sphere |
| `fromagelux-85` | Fromagelux 85mm f/4.0 ASPH | 4E/4G (Cheese) | 85.0 mm | f/4.0 | 167 g | Thin-shell dual-asphere sharp cheddar portrait lens (sharp even in Realistic mode) |
| `hypercentric-35` | Hypercentric Pericentric 35mm f/2.0 | 5E/4G | 35.4 mm | f/2.0 | 327 g | Inverted hypercentric perspective viewing around subjects |
| `veselago-meta-50` | Veselago Metamaterial 50mm f/1.0 | 4E/4G (`n < 0`) | 50.0 mm | f/1.0 | 431 g | Negative-index Veselago refraction with razor-flat field |

---

## Architecture

`ErisCamera` is organized as a modular Cargo workspace with strict separation between platform-neutral optical/imaging/GPU crates and the native macOS UI shell:

```text
crates/
  eriscamera-optics   Pure Rust sequential 3D skew-ray optical tracer, 25 optical & exotic
                      materials (incl. ThO₂ radioactive glass, CaF₂/ED, cheese, metamaterials),
                      Schwarzschild/Kerr/Reissner-Nordström GR black-hole geodesic ray-tracing,
                      7-λ CIE 1931 -> Display P3 / sRGB spectral weights, 3D PSF atlas builder,
                      2D & 3D isometric optical bench diagram renderers, 26 verified prescriptions,
                      and zero-dependency Zemax (.zmx), PBRT (.dat), and PhotonsToPhotos (.txt) importers.
  eriscamera-image    Linear-light HDR decoding (rawler RAW/DNG, image JPEG/PNG/TIFF/WebP,
                      macOS ImageIO HEIC/Apple ProRAW/CR3), EXIF focal/aperture/orientation
                      extraction, AgX/ACES/Reinhard tone mapping, and 8/16-bit export.
  eriscamera-depth    Pluggable DepthEstimator trait, native macOS objc2-core-ml runner for
                      apple/DepthPro2-coreml (S/B/L/H+ multi-function w4 + FOV estimator),
                      Hugging Face model downloader, Fast Guided Filter edge-aware upsampling,
                      and Equiv. Mag vs Real Dist optical mapping.
  eriscamera-render   Cross-platform wgpu (Metal on macOS, Vulkan on Android) WGSL compute &
                      render pipeline: two-layer occlusion-aware spatially-varying PSF bokeh,
                      tangential cat's-eye rotation, realistic Beer-Lambert spectral tint & Mie
                      scattering haze, gravitational lensing & photon shadows, HDR veiling glare,
                      radial distortion, mechanical vignetting, AgX/ACES roll-off, and depth heatmap.
  eriscamera-core     Platform-neutral PhotoSession state, TOML config, custom .erislens library
                      loader/saver, Top Lens Banner compositor (2D + 3D Iso diagrams), two-tier RAM
                      + disk PSF atlas cache, and ErisCameraEngine orchestration.
  eriscamera-app      Pure-Rust objc2-app-kit native macOS dark camera-instrument GUI (including
                      Visual Lens Picker ⌘K, interactive Lens Lab Editor, 3D Bench Viewer),
                      clap CLI, and 2× Retina headless snapshot tool (`eriscamera`).
```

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

Launch `ErisCamera.app` (or run `eriscamera [photo]`), then press **⌘O** or drag-and-drop any RAW, DNG, HEIC, JPEG, PNG, or TIFF onto the window. Even before opening a photo, you can browse lenses (`⌘K`), inspect 2D/3D optical cutaways, import `.zmx`/`.dat`/`.txt` files (`⇧⌘I`), and download Apple Depth Pro 2 Core ML weights.

- **Visual Lens Library (`⌘K`)**: Click **Lenses** in the toolbar or press **⌘K** to browse all 26+ lenses with live Metal previews of your active photo and 2D optical cutaways.
- **Import Prescriptions (`⇧⌘I`)**: Open any `.zmx`, `.dat`, `.txt`, or `.erislens` file straight into your custom library.
- **Multi-Point Focus**: Click or drag anywhere on the image to rack focus in real time (`~0.6–4 ms` Metal frame time), or place multiple focus points. Press **R** to reset focus.
- **Top Lens Banner & 3D Bench**: Toggle **Top Lens Banner (2D + 3D Iso)** in the Inspector for exhibition-ready framing with focal length, aperture, element count, `ThO₂`/mass telemetry, and 2D/3D cutaways, or click **3D View…** to orbit the optical bench interactively.
- **Distance Mapping**:
  - **`Equiv. Mag`** scales scene depth by `f_emulated / f_source_35mm`, matching the depth of field of framing the same subject on the emulated lens.
  - **`Real Dist`** evaluates the emulated lens directly at the raw metric distances reported by Depth Pro 2.
- **Compare & Depth Overlays**: Hold **Space** for instant Bypass comparison, or press **1** (Rendered), **2** (Bypass), **3** (Metric Depth Heatmap with `#E55A2B` focus contour), **4** (Interactive Split Compare).
- **Zoom & Pan**: Scroll wheel zooms around the cursor (`1.0×`–`6.0×`), Option-drag or right-drag pans, double-click or **⌘0** resets view.
- **Apple Depth Pro 2 Core ML**: Download any tier (**S** ~51 MB, **B** ~188 MB, **L** ~891 MB, **H+** ~1.6 GB) plus the standalone **FOV** estimator (~91 MB) directly from the sidebar or CLI. Compiled `.mlmodelc` packages are cached under `~/Library/Application Support/ErisCamera/models/`.

## Command-Line Interface

```sh
# Launch GUI (optionally opening a photo)
eriscamera
eriscamera photo.dng

# Render a photo with Canon EF 135mm f/2L USM and exhibition top banner
eriscamera render photo.dng -o out.jpg --lens canon-ef-135-f2l --aperture 2.0 --focus-xy 0.50,0.45 --banner

# Render a photo through radioactive Kodak Aero-Ektar 178mm (aged ThO₂ tint vs UV-cured clear glass)
eriscamera render photo.jpg --banner --lens kodak-aero-ektar-178 --aperture 2.5 --focus-xy 0.50,0.45 -o aero_ektar.jpg
eriscamera render photo.jpg --banner --lens kodak-aero-ektar-178 --ideal-materials -o aero_ektar_uv_cured.jpg

# Import Zemax (.zmx), PBRT (.dat), or PhotonsToPhotos (.txt) lenses
eriscamera import-lens patent.zmx --save
eriscamera import-lens dgauss.dat -o dgauss.erislens
eriscamera render photo.dng --lens patent.zmx -o rendered_from_zmx.jpg

# Batch-process a folder of photos
eriscamera batch ./raws -o ./rendered --lens leica-summilux-35 --aperture 1.4 --format jpeg --quality 95

# Inspect the optical catalog, 2D ray diagrams, 3D benches, and 7-λ PSF galleries
eriscamera lenses
eriscamera ray-diagram --lens kodak-aero-ektar-178 -o aero_ektar_rays.png
eriscamera lens-3d --lens singulux-50 -o singulux_3d.png
eriscamera psf-gallery --lens trioplan-100 -o trioplan_psf.png --focus 2.0 --stops 2.8,5.6

# Manage Apple Depth Pro 2 Core ML models
eriscamera models status
eriscamera models download h+
eriscamera models download fov

# Render a 2× Retina headless UI or Visual Lens Picker snapshot on a photo
eriscamera snapshot --photo photo.jpg -o ui_snapshot.png --lens zeiss-planar-50 --aperture 1.4
eriscamera snapshot --picker --photo photo.jpg --filter vintage -o picker_vintage.png
```

## Paths & Settings

- Config: `~/.config/eriscamera/config.toml` (`$XDG_CONFIG_HOME/eriscamera/config.toml`)
- Custom & imported lenses: `~/.config/eriscamera/lenses/*.erislens`
- Depth Pro 2 Core ML models: `~/Library/Application Support/ErisCamera/models/` (`$ERISCAMERA_MODELS_DIR`)
- Ray-traced PSF atlas cache: `~/Library/Application Support/ErisCamera/psf_cache/` (`$ERISCAMERA_DATA_DIR`)

## License

`ErisCamera` is licensed under **GPL-3.0-or-later**. Apple Depth Pro 2 weights (`apple/DepthPro2-coreml`) are downloaded separately at runtime and remain subject to the Apple Machine Learning Research Model License.
