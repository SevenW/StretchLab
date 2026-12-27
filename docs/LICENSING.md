# Licensing & Code Reuse Policy

StretchLab is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](../LICENSE).

We chose GPL-3 because almost all the mature astro stretching code we want to reuse is GPL-3: Siril, Seti Astro Suite Pro, SmartStretch, VeraLux, GHS, GraXpert and sirilpy. See [RESEARCH.md](RESEARCH.md) for the full survey.

*This is a practical guide, not legal advice.*

---

## 1. Rules for adding third-party code

1. **Check the license of the specific file, not just the repository.** In siril-scripts, for example, the repo is MIT but most scripts carry their own `SPDX-License-Identifier: GPL-3.0-or-later` header.
2. **Compatible licenses (OK to copy or adapt into StretchLab):** GPL-3.0-or-later, **GPL-3.0-only** (see §3), LGPL-2.1+/LGPL-3, MIT, BSD-2/3, Apache-2.0, MPL-2.0, ISC, zlib, public domain / CC0.
3. **Incompatible licenses (do NOT copy code or bundle weights):**
   - Non-commercial licenses: PolyForm Noncommercial, CC BY-NC, CC BY-NC-SA
   - GPL-2.0-only
   - Proprietary or "all rights reserved" code
   - Code or repos with **no license**, which means all rights are reserved by default
4. **Preserve attribution.** Keep the original copyright lines and license headers in copied or adapted files. Add a line like `Adapted from <project> <version/commit> (<URL>) by <author>`.
5. **Record every reuse** in [THIRD_PARTY.md](../THIRD_PARTY.md): source URL, commit or version, license, what was taken, and where it lives in StretchLab.
6. **Every StretchLab source file** gets the header:
   ```python
   # SPDX-License-Identifier: GPL-3.0-or-later
   # Copyright (C) 2026 StretchLab contributors
   ```
7. **Ideas and math are free.** Equations, algorithms and published parameter defaults are not copyrightable. Reimplementing from papers or docs (GHS equations, Lupton 2004, MTF) needs no license, but credit the source anyway.

---

## 2. Reuse catalogue (from the research survey)

### 2.1 GPL-3.0-or-later: free to copy or adapt with attribution

| Source | What to reuse | Location |
|---|---|---|
| **Siril** (gitlab.com/free-astro/siril) | Closed-form GHS (all b cases, LP/SP/HP, colour and clip modes) | `src/filters/ght.c` |
| | MTF, autostretch (linked/unlinked midtone balance) | `src/filters/mtf.c` |
| | asinh with black point, rgbblend clip | `src/filters/asinh.c` |
| | curves, CLAHE, linear match, unclip | `src/filters/curve_transform.c`, `clahe.c`, `linear_match.c`, `unclip.c` |
| **sirilpy** (ships with Siril ≥1.4) | Siril round-trip, GPU backend helper (`sirilpy.gpuhelper.TorchHelper`, `ONNXHelper`) | `siril/python_module` |
| **Statistical Stretch** (Cyril Richard / SetiAstro) | Target-median stretch, MAD black point, curves boost, HDR knee | siril-scripts `processing/Statistical_Stretch.py` |
| **VeraLux HyperMetric Stretch** v1.5.2 (R. Paterniti) | asinh HMS, auto-solve of log D, vector colour preservation, ready-to-use mode | siril-scripts `VeraLux/VeraLux_HyperMetric_Stretch.py` (+ `VeraLux_Curves.py`, `VeraLux_StarComposer.py`) |
| **SmartStretch** (SteffSarek) | Arcsinh, Two-Point Deep, GHS LUT engine with auto-SP; ports of VeraLux and Stat Stretch; gallery UI pattern (PySide6) | `core/arcsinh_stretch_engine.py`, `core/veralux_engines.py`, `core/stat_stretch_engine.py`, `gui/stretch_gallery.py` |
| **Seti Astro Suite Pro** (F. Marek) | Statistical Stretch core, Star Stretch, STF autostretch, MTF levels, 6-function hyperbolic/GHS tool, curves math, equation docs | `src/setiastro/saspro/imageops/stretch.py`, `star_stretch*.py`, `autostretch.py`, `histogram_transform_math.py`, `ghs_dialog_pro.py`, `ghs_preset.py`, `curves_math.py`, `docs/*.html` |
| **GHS reference** (M. Cranfield / D. Payne) | Canonical GHS math | github.com/mikec1485/GHS `src/scripts/GeneralisedHyperbolicStretch/lib/GHSStretch.js`; github.com/mikec1485/GHS-Module (C++) |
| **GraXpert** (S. Hirsch) | MTF display autostretch presets; CLI integration pattern; ONNX provider selection | github.com/Steffenhir/GraXpert `graxpert/stretch.py` |
| **rnc-color-stretch** Python port | Roger Clark's colour-preserving root stretch | github.com/jhgjeraker/rnc-color-stretch |
| **j3colorstretch** | rnc-style stretch (C++) | github.com/joxda/j3colorstretch |
| **ClariStretch** | arcsinh + wavelet denoise (minor) | github.com/a42386054-max/ClariStretch |

### 2.2 GPL-3.0-only: compatible, with a caveat (see §3)

| Source | What to reuse | Location |
|---|---|---|
| **Umbra Isochromatic Stretch** (K. Patel) | Auto GHS with noise-budget black point, shape search under highlight limits, Oklab gamut compression. It is the key reference for auto-ranking. | siril-scripts `processing/Umbra_Isochromatic_Stretch.py` |

### 2.3 Permissive: free to use (keep the notices)

| Source | License | Use |
|---|---|---|
| astropy (`astropy.visualization`, `io.fits`) | BSD-3 | Dependency: Lupton RGB, ZScale/percentile intervals, stretch classes, FITS I/O |
| tifffile | BSD-3 | Dependency: TIFF I/O |
| PySide6 | LGPL-3 | Dependency: UI |
| PyTorch, numpy, scipy | BSD-style | Dependencies: compute |
| ONNX Runtime | MIT | Dependency: third-party AI models |
| schmelly/arcsinh_stretch | MIT | Arcsinh LUT code |
| setiastro/setiastrosuite (old repo) | MIT | Older versions of the SASpro tools |
| setiastro/cosmicclarity (code only) | MIT | Code only. **The model weights are a separate matter**, see §2.4 |
| esitohi/ImageStretches.jl | MIT | Formula reference |
| Image-Adaptive 3D LUT (HuiZeng) | Apache-2.0 | Possible learned tone-mapping architecture |
| LAION aesthetic predictor | MIT | Optional secondary ranking signal |
| ASTAP | MPL-2.0 | Low value for stretching |
| xisf (PyPI) | GPL-3.0-or-later | Dependency: XISF I/O |

### 2.4 Do NOT copy or bundle (call as an external tool, or reimplement from the paper)

| Source | Reason | How to use instead |
|---|---|---|
| StarNet++ v2 | Proprietary | Call the user-installed CLI, or call it through Siril |
| StarNet v1 weights | CC BY-NC-SA | Don't ship them |
| RC-Astro BXT/NXT/SXT | Commercial | Optional external tool through Siril |
| Cosmic Clarity models | Proprietary or unclear (AI4 free to use, AI5 paid) | Use the user's own install or Siril's model folder; don't redistribute |
| GraXpert AI models | Model license not stated | Run GraXpert as a subprocess; don't redistribute the weights |
| pyiqa / IQA-PyTorch | PolyForm Noncommercial | Local prototyping only; never ship it |
| Zero-DCE | CC BY-NC | Reimplement from the paper if needed |
| astro-stretch-studio / astro-pi | No license | Ideas only (Optimal Transport Stretch, Starlet Arctan) |
| DAVESASTROPHOTOS/GHSScript | No license | Use mikec1485/GHS instead |
| LazyAstroPhotoSuite | Non-commercial, source-available | Don't copy |

---

## 3. GPL-3.0-only vs GPL-3.0-or-later

StretchLab is `GPL-3.0-or-later`. We may include `GPL-3.0-only` code such as Umbra. Once we do, the **combined program can only be distributed under GPL-3.0**, so the option to use a future GPL-4 no longer applies to the whole program.

That is acceptable. Keep GPL-3.0-only code in its own clearly marked module that keeps its original header, so it could be removed or replaced later.

---

## 4. Practical consequences

- **Allowed:**
  - Private use and modification
  - Commercial use of the *images* you produce
  - Charging for distribution
  - Calling closed tools as separate processes
- **Required when distributing:**
  - Ship it under GPL-3 with the full source and the LICENSE file
  - Keep all copyright notices
  - Mark modified files
- **Not possible:**
  - A closed-source or proprietary edition
  - Apple App Store distribution (GPL-3 conflicts with its terms); use GitHub Releases or Homebrew instead
