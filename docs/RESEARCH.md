# StretchLab: Research on Existing Stretching Solutions

*Compiled 2026-12-27. Sources were checked against GitHub/GitLab source and docs where possible. Anything marked **[unverified]** comes from memory or secondary sources and should be checked before relying on it.*

---

## 1. Summary

- **Everything is single-shot or tile-by-tile.** Every tool we found applies one stretch at a time. The only exception is **SmartStretch**, which shows a 6-tile gallery. No tool generates variants in large batches, ranks them by objective metrics, or learns from what the user picks. That gap is where StretchLab adds something new.
- **None of the stretch code uses the GPU.** Siril is C with OpenMP. SASpro uses numba on the CPU. SmartStretch, VeraLux, Statistical Stretch and Umbra are NumPy. Every global stretch is a per-pixel curve plus a few statistics, so it ports to the GPU easily.
- **Almost every reusable codebase is GPL-3.** That includes Siril, sirilpy, SmartStretch, Seti Astro Suite Pro, GraXpert, the GHS reference code and VeraLux. Two ways forward:
  - **(a)** License StretchLab as GPL-3.0-or-later and reuse code freely. This is the recommended option for a free Siril companion.
  - **(b)** Use a permissive license and reimplement everything from the published equations.
- **No AI auto-stretch exists.** We found no published deep-learning model for astro tone mapping and no dataset of linear images paired with reference stretches. The AI tools in astro processing do denoise, deconvolution, star removal and background extraction. They are useful as pre-steps, not as stretchers.
- **Recommended stack:**
  - Python with **PySide6** for the UI.
  - **PyTorch** for compute: CUDA, then MPS on macOS, then CPU.
  - **ONNX Runtime** for third-party AI models.
  - astropy, xisf and tifffile for file I/O.
  - **sirilpy** to round-trip images with Siril.

---

## 2. Open-source stretch tools and code

### 2.1 SmartStretch (SteffSarek)
- **URL:** https://github.com/SteffSarek/SmartStretch
- **Language and dependencies:** Python 3.10–3.12. PySide6, numpy, scipy, astropy, tifffile, opencv-headless, onnxruntime-directml.
- **License:** GPL-3.0-or-later, with a THIRD_PARTY_LICENSES.md.
- **Maturity:** Created 2026-12-06, v0.9 pushed 2026-12-24, single author, 0 stars. Very young. Windows only because of DirectML.
- **Scope:** A guided 10-step workflow: crop, gradient, sharpen, denoise, star removal, stretch, star recombination.
  - It is *not* a sirilpy plugin. Its only Siril link is reusing Siril's Cosmic Clarity model folder.
- **Stretch engines:**
  - `core/arcsinh_stretch_engine.py`:
    - **Arcsinh:** robust black and white points (0.05–99.99 percentile, capped at stars), then `asinh(f·x)/asinh(f)`.
    - **"Two-Point Deep":** an arcsinh whose factor and white point are found by bisection so that the sky maps to 0.13 and p99 maps to 0.59. A rational "soft shoulder" follows.
    - **GHS:** built as a LUT by numerically integrating the Payne kernel. Has an auto-SP estimate from the sky's 15th percentile.
  - `core/veralux_engines.py`: a port of **VeraLux HyperMetric Stretch v1.5.2** (see §3.5), plus Core-HDR, curves and StarComposer.
  - `core/stat_stretch_engine.py`: a port of **Statistical Stretch v3.1.3** (SetiAstro / Cyril Richard).
- **Gallery:** `gui/stretch_gallery.py` shows 6 tiles on a downsampled image capped at 480 px. Tiles render one after another. There is no ranking.
- **Reuse:** High, either as a reference or as code you can lift if StretchLab is GPL. The engines are small, clean NumPy functions.
  - Weaknesses: comments and presets are in German, there is no GPU path, it runs only on Windows, and the gallery is small and unranked.
  - **Treat it as the baseline to beat.**

### 2.2 Siril
- **URL:** https://gitlab.com/free-astro/siril (C, GPL-3.0-or-later, very active)
- **`src/filters/ght.c`:** the reference closed-form GHS, the best one to port.
  - Stretch types: Payne normal, Payne inverse, asinh, inverse asinh, linear with black point.
  - Colour models: human luminance (Rec.709), even luminance, independent channels, saturation (HSL).
  - Clip modes: CLIP, RGBBLEND (the default), RESCALE, RESCALEGLOBAL.
  - Uses OpenMP and SIMD over 1024-value blocks.
- **`src/filters/mtf.c`:**
  - Functions: `MTF`, `MTF_pseudoinverse`, `find_linked_midtones_balance`, `find_unlinked_midtones_balance`.
  - Autostretch is computed from the median and MAD.
- **`src/filters/asinh.c`:** asinh with black point, an optional Rec.709 luminance, and the same clip modes.
- **Also relevant:** `curve_transform.c`, `clahe.c`, `linear_match.c`, `unclip.c`.

### 2.3 siril-scripts (Python scripts for Siril)
- **URL:** https://gitlab.com/free-astro/siril-scripts
- **License:** MIT at the repo level, but **each script has its own SPDX header, mostly GPL-3**.

| Script | Author | License | What it does |
|---|---|---|---|
| `processing/Statistical_Stretch.py` | Cyril Richard ("exact port from SAS Pro") | GPL-3.0+ | Target-median stretch; NumPy and PyQt6 |
| `VeraLux/VeraLux_HyperMetric_Stretch.py` | Riccardo Paterniti | GPL-3.0+ | asinh-based, auto-solves for the target background, vector colour preservation |
| `VeraLux/VeraLux_Curves.py`, `VeraLux_StarComposer.py` | Paterniti | GPL-3.0+ | Curves and star recombination |
| `processing/Umbra_Isochromatic_Stretch.py` | Kishan Patel | **GPL-3.0-only** | Auto GHS with a noise budget and a shape search with limits. **It is effectively a built-in objective function; study it for auto-ranking.** |
| `processing/HDR_multiscale.py`, `HDR_Blender.py` | — | per header | Multiscale HDR |
| `utility/AutoStretch_Preview.py` | — | per header | Autostretch preview |
| `processing/GraXpert-AI.py`, `CosmicClarity_Native.py`, `SCUNet_Denoise.py` | — | per header | AI pre-steps |

### 2.4 Seti Astro Suite Pro (Franklin Marek)
- **URL:** https://github.com/setiastro/setiastrosuitepro (Python, PyQt6, **GPL-3.0**, v2.3.5, very active)
- **Stretch code**, under `src/setiastro/saspro/`:
  - `imageops/stretch.py`: Statistical Stretch core. Numba kernels with NumPy fallbacks.
  - `star_stretch*.py`: Star Stretch, `x' = f·x/((f−1)·x+1)` with `f = 3^amount`, plus saturation boost and SCNR.
  - `autostretch.py`: a fast LUT-based STF-style autostretch.
  - `histogram_transform_math.py`: MTF levels.
  - `ghs_dialog_pro.py`, `ghs_preset.py`: six hyperbolic functions, each pivot-aware with LP/HP protection.
    - Universal Hyperbolic
    - Cranfield–Payne GHS
    - ArcSinh
    - Log
    - Exp
    - Power of Inverted Pixels
  - `curves_math.py`, plus help pages in `docs/*.html` that document the equations.
- **Older repo:** https://github.com/setiastro/setiastrosuite is **MIT** (last push 2025-08). It is a permissive source for older versions of the same tools; not inspected in detail.
- **Reuse:** Very high. This is the most complete, maintained Python stretch math available.

### 2.5 GHS reference code (Mike Cranfield and Dave Payne)
- **Documentation:** https://ghsastro.co.uk, with equations and curve figures.
- **https://github.com/mikec1485/GHS:** the PixInsight JS script, GPL-3.0. The math is in `src/scripts/GeneralisedHyperbolicStretch/lib/GHSStretch.js`.
- **https://github.com/mikec1485/GHS-Module:** the C++ PixInsight module, GPL-3.0.
- **https://github.com/DAVESASTROPHOTOS/GHSScript:** an early JS version with no license, so it cannot be reused.
- There is no official Python version. Siril's `ght.c` is the de-facto port.

### 2.6 GraXpert
- **URL:** https://github.com/Steffenhir/GraXpert (Python, customtkinter UI, GPL-3.0)
- **Stretching:** `graxpert/stretch.py` is only an MTF display autostretch.
  - Presets: "10/15/20% Bg, 3σ" and "30% Bg, 2σ".
  - Linked or unlinked.
- **Main value:** AI background extraction, denoise and deconvolution (see §4).

### 2.7 Other repos

| Repo | Language | License | Notes |
|---|---|---|---|
| jhgjeraker/rnc-color-stretch | Python | GPL-3.0 | Port of Roger N. Clark's colour-preserving root/curve stretch. A good extra variant. |
| joxda/j3colorstretch | C++ | GPL-3.0 | rnc-style colour-preserving stretch |
| schmelly/arcsinh_stretch | Python | **MIT** | Small arcsinh LUT code under a permissive license |
| esitohi/ImageStretches.jl | Julia | MIT | Formula reference |
| scarter4work/astro-stretch-studio (now astro-pi) | C++/React | **none** | Interesting ideas: *Optimal Transport Stretch*, which matches the histogram to targets per object type, and *Starlet Arctan* multiscale stretch. No license, so ideas only, no code. |
| a42386054-max/ClariStretch | Python | GPL-3.0 | PyQt6 arcsinh plus wavelet denoise. Minor. |
| kstevica/LazyAstroPhotoSuite | Python | non-commercial, source-available | Don't copy code |
| ASTAP (SourceForge) | Pascal | MPL-2.0 | Basic viewer stretch only; its strength is plate solving |

GitHub search hit rate limits during this research, so smaller repos may have been missed.

### 2.8 Astropy visualization (BSD-3, safe to use as a dependency)
- **Stretches:** `LinearStretch`, `SqrtStretch`, `PowerStretch`, `LogStretch`, `AsinhStretch`, `SinhStretch`, `HistEqStretch`, `ContrastBiasStretch`, `LuptonAsinhStretch`, `CompositeStretch`.
- **Intervals:** `ZScaleInterval`, `PercentileInterval`, `AsymmetricPercentileInterval`.
- **RGB:** `make_lupton_rgb` (colour-preserving asinh) and `make_rgb`.
- These are scientific display stretches rather than aesthetic ones. They make good baseline variants and building blocks.

---

## 3. Algorithm reference (math)

Notation: x ∈ [0,1] is linear and normalised. MAD is the median absolute deviation, and MADN = 1.4826·MAD.

### 3.1 Midtones Transfer Function (MTF), HistogramTransformation, STF autostretch
- **MTF:** `MTF(x; m) = (m−1)·x / ((2m−1)·x − m)`.
  - MTF(0)=0, MTF(m)=0.5, MTF(1)=1. m < 0.5 brightens.
- **HistogramTransformation:** first `xp = clip((x−c0)/(c1−c0), 0, 1)`, then `y = MTF(xp; m)`.
- **Autostretch (PixInsight AutoSTF / Siril `autostretch`):**
  - `c0 = max(0, median + C·MADN)`, with C = −2.8.
  - `m = MTF(median − c0; t)`, with target background t = 0.25 (solving for the midtone that sends the background to t).
  - `c1 = 1`.
  - Linked mode uses averaged statistics across channels. Unlinked mode solves each channel separately; it neutralises the background but breaks the white balance.
  - The default constants come from the PixInsight convention. Siril's exact values were **[unverified]**.
- **Weakness:** too aggressive as a final stretch. It lifts noise and desaturates.

### 3.2 Generalized Hyperbolic Stretch (GHS)
- **Parameters:**
  - `D = e^SF − 1`: stretch factor. Siril's `ght` takes D directly.
  - `b`: local intensity, range −5..15.
  - `SP`: symmetry point.
  - `LP`: shadow protection, 0 ≤ LP ≤ SP.
  - `HP`: highlight protection, SP ≤ HP ≤ 1.
  - `BP`: black point, applied first.
- **Base transform T(x):**

  | Case | T(x) | T'(x) |
  |---|---|---|
  | b = −1 (log) | ln(1 + D·x) | D / (1 + D·x) |
  | b < 0, b ≠ −1 (integral) | [1 − (1 − b·D·x)^((b+1)/b)] / (D·(b+1)) | (1 − b·D·x)^(1/b) |
  | b = 0 (exponential) | 1 − e^(−D·x) | D·e^(−D·x) |
  | b > 0 (hyperbolic) | 1 − (1 + b·D·x)^(−1/b) | D·(1 + b·D·x)^(−(1+b)/b) |

- **Piecewise assembly:**
  - `T3(x) = T(x−SP)` on [SP, HP).
  - `T2(x) = −T(SP−x)` on [LP, SP).
  - `T1(x) = T2'(LP)·(x−LP) + T2(LP)` on [0, LP), a linear segment.
  - `T4(x) = T3'(HP)·(x−HP) + T3(HP)` on [HP, 1], a linear segment.
  - Normalise: `y = (Ti(x) − T1(0)) / (T4(1) − T1(0))`.
- **Colour modes:**
  - Independent channels.
  - Luminance-linked: `z = Σ wᵢ·cᵢ`, then `cᵢ' = cᵢ·T(z)/z`.
  - Saturation.
  - Clip modes: clip, rescale, rgbblend, rescaleglobal.
- **No auto-parameters in the core tool.** The user sets SP at the background peak and raises D and b step by step. **That iteration is exactly what StretchLab should automate**, for example by bisecting D until the output median reaches the target.

### 3.3 Arcsinh
- **Lupton et al. 2004 (PASP 116:133):**
  - `I = (R+G+B)/3`, `F(I) = asinh(Q·I/stretch)/Q`, `cᵢ' = cᵢ·F(I)/I`.
  - Then divide any pixel with max > 1 by that maximum.
  - This preserves the RGB ratio, so the hue is preserved.
- **Siril asinh:** `y = (x − BP)·asinh(β·L) / (L·asinh(β))`, with clip mode rgbblend by default.
- **Weaknesses:** high β leaves a grey, flat background and oversaturated star halos. A black point is required.

### 3.4 Statistical Stretch (SetiAstro, Siril port)
- **Black point:** `bp = max(min(img), med − σk·N)`.
  - N = MADN of the pixels at or below the median.
  - σk defaults to 5.
- **Rescale:** `r = (x−bp)/(1−bp)`. The median is rescaled the same way, giving M.
- **Stretch to target median t = 0.25:** `y = (M−1)·t·r / (M·(t + r − 1) − t·r)`.
  - This is an MTF that sends M to t, in one closed-form pass.
- **Curves boost:** a piecewise-linear curve through 6 knots, controlled by cb.
- **HDR knee:** at 0.75, a Hermite highlight compression.
- **Luma-only mode:** stretch the luminance and blend it with the linked result.
- **Order:** stretch → curves → HDR → normalise → clip.

### 3.5 VeraLux HyperMetric Stretch
- **Curve:** `y = [asinh(D·(x−SP) + b) − asinh(b)] / [asinh(D·(1−SP) + b) − asinh(b)]`.
  - `D = 10^logD`; protect b defaults to 6.
- **Auto mode:** bisect logD over [0, 7] until the output median equals the target (0.20). The target is damped when stars dominate the image.
- **Colour:** vector-preserving.
  - Ratios `rᵢ = cᵢ/L`.
  - Output `cᵢ' = L'·[rᵢ(1−k) + k]` with `k = L'^3.5`, so highlights converge to white.

### 3.6 Umbra Isochromatic Stretch
- **Curve:** a GHS-family curve on luminance, with D bisected so the sky peak lands at 0.20.
- **Black point:** raised until the output background grain reaches **0.03**, a noise budget.
- **Shape search:** try several values of b and keep the one with the most bright-area structure, subject to these limits:
  - core ≤ 0.92
  - top 3% ≤ 0.70
  - top 0.3% ≤ 0.85
- **Colour:** chromaticity preserved, with out-of-gamut values compressed in **Oklab**.
- **This is the closest existing thing to automatic best-stretch selection.**

### 3.7 Other methods
- **MaskedStretch (PixInsight) [unverified]:**
  - About 100 small MTF steps, each masked by the image itself: `x ← x·x + (1−x)·MTF(x; mₖ)`.
  - Strong on stars (less bloat) but gives a flat result.
  - Sequential, though each step is GPU-friendly.
- **EZ Soft Stretch (EZ Processing Suite) [unverified]:** an arcsinh pre-stretch, then iterative HT to a target with highlight protection. The PJSR source is public.
- **Star Stretch (SASpro):** `x' = f·x / ((f−1)·x + 1)`.
- **rnc-color-stretch (Roger Clark):** a root stretch with colour preservation.
- **Log and gamma:** `y = ln(1 + a·x)/ln(1 + a)` and `y = x^(1/γ)`.
- **Histogram equalisation and CLAHE:**
  - Not monotone globally. Causes halos and amplifies noise.
  - Use it only as a final local-contrast step on luminance.
  - On the GPU, Kornia and cuCIM provide it.
- **Optimal Transport Stretch [idea only, no reusable code]:** match the output histogram to a target distribution for each object type.
- **Iterative levels/curves (Photoshop style):** a chain of small MTF steps. This is the tedious manual workflow StretchLab is meant to replace.

### 3.8 Objective metrics for ranking variants
We found no published paper on quality assessment of astro stretches. The metrics below are proposals assembled from the code above and from general tone-mapping research.

| # | Metric | Measure |
|---|---|---|
| 1 | Background level | \|median(bg) − t\|, with t ≈ 0.10–0.25, on a sigma-clipped background mask |
| 2 | Noise visibility | Output background MADN, or analytically T'(bg)·σ_in. Penalise above a budget such as 0.03. |
| 3 | Clipping | % of pixels ≤ 1/65535 and ≥ 0.999 per channel. Also count crushed signal: input > bg + 1σ but output ≈ 0. |
| 4 | Colour fidelity | Angle between linear and output RGB vectors, ΔHue in Oklab, chroma ratio, spread of background channel medians (neutrality) |
| 5 | Tonal usage | Histogram entropy. Noise can inflate it. |
| 6 | Local contrast | RMS contrast per tile, gradient or Laplacian energy on a starless image, in mid and high tonal bands |
| 7 | Star bloat | Radius at which each detected star falls to half its peak above background, star-area fraction, saturated core count |
| 8 | Highlight headroom | p99.9 < 0.98, and the slope T' at bright percentiles stays above 0 |
| 9 | General tone-mapping quality | TMQI (Yeganeh & Wang 2013), lightness-order error, NIQE/BRISQUE (not validated on astro images) |

**Suggested approach:**
1. Apply hard limits in the style of Umbra.
2. Bisect each family's main parameter to hit the target background.
3. Combine the metrics into a weighted, normalised score.
4. Re-weight using the user's own picks over time.

---

## 4. AI tools (pre/post steps and ranking)

| Tool | License / open source | Notes | How StretchLab should use it |
|---|---|---|---|
| **GraXpert** (AI background extraction, denoise, deconvolution) | Code GPL-3.0. Model license not stated **[unverified]**. | ONNX models (≥3.0), downloaded at runtime. Execution providers: DirectML, CoreML, CUDA, CPU. Has a CLI. | Call as a subprocess or CLI, or through Siril |
| **StarNet++ v2** | Closed ("all rights reserved") | CLI for Win, Linux, Mac Intel and Apple Silicon. Siril calls it natively. | External tool; do not bundle |
| StarNet v1 (nekitmm/starnet) | Code MIT, **weights CC BY-NC-SA** | Old TensorFlow | Reference only |
| **Cosmic Clarity** (SetiAstro) | Code MIT (archived 2026-09). **Model license unclear:** the SASpro README calls the models proprietary, while the Siril native script says AI4 models are free and AI5 is paid. | PyTorch and ONNX | Use through Siril or the user's own install; do not redistribute the models |
| RC-Astro BXT/NXT/SXT | Closed, commercial | Siril scripts exist | Optional external tool |
| SCUNet denoise | Apache-2.0 upstream **[unverified]** | Siril script exists | Optional |

### 4.1 Learned stretch / tone mapping
- **No astro auto-stretch model or paired dataset has been published.** We searched GitHub and arXiv. This is a real gap.
- **Adaptable general models:**
  - **Image-Adaptive 3D LUT** (HuiZeng, Apache-2.0, PyTorch): a small CNN looks at a thumbnail and predicts a LUT, which is then applied to the full image. It has under 600K parameters. The architecture fits StretchLab well, but it would need a 1D or log-domain variant for linear input.
  - **Zero-DCE** (CC BY-NC): predicts per-pixel curves iteratively, with no reference images. Conceptually close to stretching. The license is non-commercial, so reimplement it from the paper.
- **Pragmatic path:** a small model predicts *stretch parameters* (GHS D/b/SP, black point and so on) from statistics and a thumbnail. Train it on the stretches the user accepts in StretchLab. Logging picks builds the dataset as a side effect.

### 4.2 AI ranking of variants
- **pyiqa / IQA-PyTorch** (NIMA, MUSIQ, TOPIQ, Q-Align…) is **PolyForm Noncommercial**. Fine for prototyping, not for redistribution.
- **LAION aesthetic predictor** (MIT): a linear head on CLIP embeddings. Cheap, and runs on CUDA or MPS through open_clip. It was trained on photos and art, not astro images.
- **Assessment:** generic aesthetic scores reward contrast and saturation and are blind to clipped cores and noise. Use a layered scheme:
  1. Hard metrics from §3.8.
  2. Optionally, a CLIP or LAION score as a secondary signal.
  3. A **personal pairwise preference model** on CLIP embeddings, trained from the user's A/B picks.
  4. Optionally, a vision LLM to critique the top few.

---

## 5. Tech stack

### 5.1 GPU compute (target: Windows, Linux and macOS, ~60 MP float32 RGB, about 720 MB per image)

| Option | Coverage | Verdict |
|---|---|---|
| **PyTorch** | CUDA, ROCm, **MPS**, XPU, CPU | **Main backend.** MPS has float32 but no float64. Handles per-pixel ops, histograms, convolution (kornia) and AI. Large install. |
| ONNX Runtime | CUDA, TensorRT, DirectML, CoreML, OpenVINO | For running third-party models. DirectML is in maintenance mode. |
| wgpu-py | Vulkan, Metal, DX12 | Optional: WGSL shaders for live preview in the viewer |
| Apple MLX | macOS only | Optional fast path on Mac only |
| CuPy | CUDA only | No macOS |
| JAX + jax-metal | Metal support experimental and stale | No |
| Taichi | Multi-backend | Development has slowed; risky |
| pyopencl | OpenCL | Deprecated on Apple |

**Note:** `sirilpy.gpuhelper` includes a `TorchHelper` (and an `ONNXHelper`) that picks the right torch backend inside Siril's virtual environment. Use it.

**Batching strategy:**
1. Generate variants on a downsampled preview of 2–4 MP.
2. Stack them as an `[N,3,H,W]` tensor, so one GPU pass evaluates dozens of variants.
3. Render full resolution only for the chosen variant.
4. Most stretches reduce to a 1D LUT. Compute curves on a 64K grid, then apply them with interpolation (`torch.searchsorted` / gather).

### 5.2 I/O and Siril integration
- **astropy.io.fits** (BSD-3) for FITS, **xisf** (GPL-3) for XISF, **tifffile** (BSD-3) for TIFF.
- **sirilpy** (Siril ≥1.4, GPL-3, ships with Siril rather than PyPI):
  ```python
  import sirilpy as s_
  s = s_.SirilInterface(); s.connect()
  fit = s.get_image(); data = fit.data            # or s.get_image_pixeldata(...)
  stats = s.get_image_stats(0)
  # ... StretchLab UI ...
  with s.image_lock():
      s.undo_save_state("StretchLab")
      s.set_image_pixeldata(result.astype("float32"))
  # s.cmd("ght ...") etc. — but never inside image_lock()
  ```
  - Other helpers: `ensure_installed()` installs pip packages into Siril's virtual environment; `is_cli()` / `is_headless()` check the context.
- **Proposed modes:** StretchLab runs **standalone** on FITS, XISF and TIFF files, *and* as a **Siril script launcher**. In script mode it pulls the linear image, opens its own window, and pushes the result back with an undo state.

### 5.3 UI

| Option | License | Verdict |
|---|---|---|
| **PySide6 (Qt 6)** | LGPL-3 | **Recommended.** Native on all three OSes. A QOpenGLWidget or QRhi grid of tiles with synced zoom and pan, and a live shader curve for the sliders. SmartStretch uses it. |
| PyQt6 | GPL-3 | Equivalent. Used by SASpro and the Siril scripts. |
| napari | BSD-3 | Good for prototypes; not a polished app |
| DearPyGui | MIT | Fast, but less suited to a document-style app |
| FastAPI + WebGL/WebGPU | — | Only if running on a remote or headless GPU |
| Gradio | Apache-2.0 | Demos only |

---

## 6. What StretchLab adds compared with existing tools

1. **Batched GPU variant generation** across families: MTF/STF, GHS (all b cases, auto-SP), Statistical, VeraLux HMS, arcsinh / Lupton / Two-Point, rnc-color, Star Stretch, MaskedStretch-like, and others. Each family's main parameter is auto-solved to a target background.
2. **Parameter sweeps**, not just one preset per family. Generate grids such as D × b × target, with or without colour linking.
3. **Objective metric scoring and ranking** (§3.8), with hard limits in the style of Umbra.
4. **A comparison UI:** a grid of tiles with synced zoom and pan, A/B blink, and 1:1 crops of key regions (background, faint nebula, bright core, stars).
5. **Refinement:**
   - Start from the pick and run a local parameter search around it, like a "more like this" button.
   - Then fine-tune: curves, local contrast with a CLAHE pass on L, saturation, and star-separate stretch with StarNet.
6. **A learned personal preference model** from the user's picks, and later a parameter predictor.
7. **Siril round-trip** through sirilpy, macOS support through MPS, and a CPU fallback.

## 7. Open questions / to verify
- Siril's autostretch constants (assumed to be −2.8 and 0.25).
- MaskedStretch and EZ Soft Stretch details; read the EZ PJSR source.
- Contents of the older MIT `setiastrosuite` repo, if a permissive license is preferred.
- Model licenses for GraXpert and Cosmic Clarity.
- The minimum Siril version for the `sirilpy.gpuhelper` features we would use.
- **Decided 2026-12-27:** StretchLab is **GPL-3.0-or-later**. See [LICENSING.md](LICENSING.md) for reuse rules and the compatibility catalogue.
