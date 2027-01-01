# StretchLab

StretchLab is a tool for stretching linear astrophotos.

- **Generate:** a dozen stretch variants at once (STF, Statistical, GHS, VeraLux-style HyperMetric, arcsinh, masked stretch, root, log, histogram-target, …).
- **Compare:** see them side by side with synchronized zoom and pan, objective quality metrics and a score.
- **Refine:** sweep a parameter grid around the one you like, then fine-tune it with live sliders.
- **Use the result:** export at full resolution, or send it back to Siril.
- **Star-separated (optional):** with a starless layer from StarNet++, StarXTerminator or SyQon, stretch the starless image on its own statistics, put the stars back with their own curve, and compare that A/B against the classic stretch. See [docs/STARLESS.md](docs/STARLESS.md).

Status: **v0.1, first working version.** See [docs/RESEARCH.md](docs/RESEARCH.md) for the background research.

## Quick start

Each platform has its own launcher and its own virtual environment inside the project folder, so one checkout (for example on a shared drive) can be used from a Windows laptop and a MacBook without the two interfering:

| Platform | Launcher | Virtual environment |
|---|---|---|
| Windows | `run_stretchlab.bat` | `.venv-windows/` |
| macOS | `./run_stretchlab.sh` (or `bash run_stretchlab.sh`) | `.venv-macos/` |
| Linux | `./run_stretchlab.sh` | `.venv-linux/` |

On first run a launcher creates its environment and installs `requirements.txt`. It reinstalls when `requirements.txt` changes. The macOS launcher also finds Homebrew and python.org Pythons when they aren't on `PATH`, for example when started over ssh or from an IDE. Apple's own `/usr/bin/python3` (3.9) is too old.

```
run_stretchlab.bat path\to\stack.fit          # Windows
./run_stretchlab.sh path/to/stack.fit          # macOS / Linux
run_stretchlab.bat --demo                      # synthetic linear test image
```

- Needs Python 3.10 or newer. On macOS: `brew install python@3.12`.
- Set `STRETCHLAB_VENV` to put the environment somewhere else, for example on a local disk if the project lives on a slow network share. Imports and the first install are much slower from a network drive.
- The numba kernel cache is kept inside each environment, because compiled code is specific to the machine.
- Optional extras: `pip install xisf` (XISF input) and `pip install torch` (GPU export, opt-in, see below).

## Using it

1. **Open** a linear (unstretched) image: FITS (8/16/32-bit int, 32/64-bit float, `.fz` via astropy), XISF, TIFF, PNG or JPG. You can also drag a file onto the window.
2. The **gallery** shows 12 default stretches. Each tile shows a score (top right) and metrics (bottom): sky level, lift (how far faint signal clears the sky), sky noise, crushed shadows and blown highlights. A starless tile shows its core level instead of crushed shadows, and a stars-only tile shows background, noise, blown cores and speckle. The panel lists the largest point losses.
3. **Zoom** with the mouse wheel and **pan** by dragging. All tiles follow, so you compare the same stars, the same faint dust and the same core. Press `1` for 100 %, `0` to fit.
4. **Click** a tile to select it. The right panel shows its algorithm and parameters, its transfer curve on a log axis over the input histogram, and its output histogram.
5. **Refine:**
   - Parameters marked **auto** are solved from image statistics every time anything changes. For example, change GHS `b` and the sky stays on the target level.
   - Untick *auto* to set a value by hand.
   - `S` replaces the gallery with a 3×3 **sweep** over the two main parameters of the selected stretch. `Backspace` goes back.
   - `R` ranks the gallery by score.
   - `Ctrl+D` duplicates the selected variant, so you can fine-tune the copy next to the original.
6. **Focus mode** (`F`, `Enter` or double-click) shows the selected variant large. `←` and `→` step through the variants, which works as a blink comparison. Hold `Space` to see the plain STF autostretch as a reference.
7. **Export** (`Ctrl+E`) renders the full-resolution image with high-precision tables. Formats: TIFF 16-bit, FITS 32-bit float, PNG, JPG.

Colour handling applies to every stretch (*Colour* group):
- **linked:** the same curve on R, G and B.
- **unlinked:** a separate curve per channel, which neutralizes colour casts.
- **luminance:** colour-preserving. The luminance is stretched and the RGB ratios are kept. Pixels that would go out of range are handled with Siril-style *rgbblend*, and highlights can optionally converge to white.

The *Finish* group adds saturation, contrast and output black level.

## Inputs: linear, starless, stars

StretchLab takes up to three inputs, each optional. It adapts to whatever you give it:

| You give | What happens |
|---|---|
| **linear** | Classic stretch. A `starless_<name>` / `stars_<name>` file next to it is picked up automatically. |
| **starless** | The starless image is stretched on its own statistics. There are no stars to put back, so the star controls stay hidden. |
| **linear + starless** | Star-separated stretch (below). |
| **linear + stars** | The starless layer is derived as `linear − stars`, then as above. |
| **starless + stars** | The linear image is derived as `starless + stars` (light adds in linear data), then as above. |
| **all three** | Star-separated from linear and starless. The stars layer is cross-checked against `linear − starless`, with a warning if they disagree by more than 25 %. |
| **stars only** | Refused: one stars layer has nothing to stretch against. |

Give them with **File → Open inputs…** (`Ctrl+Shift+I`), with `run_stretchlab.bat image.fit --starless starless_image.fit --stars stars_image.fit` (`--starless` or `--stars` without an image works as above), by dropping one or several files on the window (roles follow the names: `…starless…`, `…stars…`, otherwise linear), or with Stars → *Load starless layer…* / *Load stars layer…* on an open image. All layers must come from the same image, uncropped and unrotated. The title bar shows which inputs are in use and which were derived.

## Star-separated stretching

A curve steep enough to lift faint dust also lifts the wings of every star, so stars bloat, and in a star field the bright percentile that sets the white point lands on star cores. With a **linear starless layer** of the same image, StretchLab can stretch the starless image with any of its stretches, solved on the *starless* statistics, and put the stars back with their own curve (unscreen + screen, or subtract + add). The recombination is exact: with the same curve on both layers the result equals the classic stretch. On the M45 test crop, a gentle asinh star curve kept the nebula unchanged and cut the frame area covered by star light from 5.4–7.5 % to about 3 %.

- Save the starless layer as `starless_<name>.fit` (and optionally the stars as `stars_<name>.fit`) next to `<name>.fit` and they are loaded automatically. Or use Stars → *Load starless layer…* (`Ctrl+Shift+O`), or `--starless path`.
- Nothing changes until you ask. `X` switches every tile between classic and star-separated, holding `B` flips the selected tile in place, `P` shows full · star-separated · starless · stars side by side, and `Shift+S` sweeps the star settings.
- `run_stretchlab.sh compare <name>.fit` writes an A/B contact sheet, 100 % crops, a metrics table and an HTML viewer for all stretches and all starless layers.
- `run_stretchlab.sh starnet <name>.fit` makes the linear starless layer with the StarNet CLI (2.0 or 2.5), like Siril's `starnet -stretch`.

[docs/STARLESS.md](docs/STARLESS.md) has the background, the M45 results and the Siril steps for StarXTerminator, StarNet and SyQon.

## Stretches

| Stretch | Idea | Auto parameter |
|---|---|---|
| STF Autostretch | Siril/PixInsight screen-transfer: black point at median − 2.8σ, MTF | midtone to target sky |
| Statistical Stretch | SetiAstro/Siril: lower-half MAD black point, MTF to target median, curves boost | midtone |
| Generalized Hyperbolic | Payne & Cranfield GHS: all `b` families, SP/LP/HP | symmetry point = sky, stretch factor to target |
| HyperMetric (VeraLux-style) | asinh(Dx+b) on percentile-anchored luminance, highlights to white | log D to target, white point to bright target |
| Arcsinh | asinh(βx)/asinh(β), colour preserving (Lupton 2004, Siril) | β to target, white point to bright target |
| Arcsinh 2-point | β and white point solved for a sky target *and* a bright-percentile target, soft shoulder | β |
| Masked Stretch | many small self-masked MTF steps: faint signal lifted, stars barely bloat | per-step midtone |
| Root (RNC-style) | root stretch with sky re-zeroing per pass (after R. N. Clark), final MTF if the root cannot reach the sky target | white point to bright target |
| Logarithmic | ln(1+ax)/ln(1+a) | a to target, white point to bright target |
| Contrast-limited equalization | base MTF plus global CLHE blend, sky re-anchored to the target | midtone |
| Histogram Target (OT) | maps the histogram onto a target shape: Gaussian sky of width *s* (sets visible noise directly) plus an exponential tail | sky fraction |
| Histogram Transformation | manual shadows / midtones / highlights | STF values |
| Linear | black and white point only (reference) | – |

**Bright target.** A single-knob curve (asinh, log, HyperMetric, root) that only pins the sky spends most of its output range on star cores, so faint dust stays flat and the object never gets near white. These curves therefore also pin a bright percentile (default: 99.5th → 0.85) through an automatic white point, with a soft shoulder above it. Set *Bright target* to 0 for the classic curve. See [docs/M45-GALLERY-REVIEW.md](docs/M45-GALLERY-REVIEW.md) for the analysis behind this.

All algorithms are implemented from the published equations. No third-party code was copied; see [THIRD_PARTY.md](THIRD_PARTY.md) for credits.

## Why it is fast

Every stretch is a 1-D curve, plus a black point and optional luminance colour handling. StretchLab exploits that.

- **Curves become lookup tables.** Each curve is evaluated on about 8 k knots, which are dense near the sky level. The knots are interpolated into a 2¹⁸-entry table (2²⁰ for export) and fused with the finishing curve straight into 8-bit display values. Preparing a variant takes about 5–40 ms.
- **Viewports stretch only what they show.** A resolution pyramid (2×2 binning) is built in the background. Each tile takes the pyramid level that matches its zoom, crops the visible area plus a margin, and stretches only those pixels. The work is done by nogil numba kernels split over CPU threads, then downsampled to device resolution in the worker and blitted 1:1.
- **Interaction never waits.** While a new frame is computing, the previous frame is drawn transformed to the current pan or zoom. Every producer uses *latest-wins coalescing*, so a slider drag never builds up a queue of stale work.
- **Statistics come from a strided sample.** Medians, MAD and percentiles use about 1 M full-resolution pixels, so the noise-based black points behave like Siril's.
- **The FITS reader is custom.** It does one read plus a byte-swap, flip and convert step in parallel row bands.
- **No GPU needed.** Previews are only milliseconds of CPU work, and even full-resolution export is table lookups, where the numba kernels beat the GPU. On an M1 Pro a 60 MP export takes 0.06–0.24 s with numba against 0.4–1.2 s with MPS, because copying data to and from the GPU dominates. An optional PyTorch backend (CUDA/MPS) is used for export only when you set `STRETCHLAB_GPU=on`, or automatically when numba isn't installed.

Measured with images on local SSD:

| | Windows laptop, Intel 4c/8t, 6 MP | same, 60 MP | MacBook M1 Pro, 6 MP | same, 60 MP |
|---|---|---|---|---|
| FITS load | 0.2 s | 2.0 s | 0.05 s | 0.3 s |
| full 12-tile gallery ready | ~1.5 s | 3.1 s | 0.45 s | – |
| slider change → prepare / render 1:1 focus view | 15 ms / 25 ms | 12 ms / 40 ms | 3 ms / 5 ms | – |
| full-resolution export (stretch only) | 0.1 s | 1.6 s | 0.02 s | 0.06–0.24 s |

## Siril

Siril keeps image rows in FITS order (bottom row first). StretchLab flips them on load and flips them back on save and send.

**With Siril ≥ 1.4 (Python scripting):**
1. Add the [siril/](siril/) folder to Siril's script directories (Preferences → Scripts).
2. Run **StretchLab** from the Scripts menu. It opens the current image.
3. Pick a variant and use **Send to Siril**. You can undo in Siril.

**Without the script:** save the linear stack from Siril as FITS and open it here.

> The sirilpy bridge is written against the documented API but **has not yet been tested with a live Siril**.

## Project layout

```
stretchlab/
  curves.py       transfer-curve math (MTF, GHS, asinh, HyperMetric, masked, …)
  stretches.py    stretch registry: parameters, auto-solvers, sweeps, default gallery
  engine.py       curve → LUT preparation; numba/numpy apply kernels
  stats.py        robust statistics on a strided sample
  metrics.py      quality metrics + heuristic score
  image.py        image + resolution pyramid, viewport region selection
  fileio.py       FITS (fast reader/writer), TIFF, XISF, PNG/JPG
  gpu.py          optional torch backend for full-resolution export
  siril_bridge.py sirilpy round-trip
  starsep.py      star-separated stretching: starless + stars plans, compose kernel, metrics
  compare.py      CLI: A/B contact sheets + HTML viewer, full vs star-separated
  starnet.py      CLI: linear starless layer with the StarNet command-line tool
  demo.py         synthetic linear test image (with an exact starless layer)
  ui/             PySide6 app: session (threads), views (synced tiles), panels, main window
siril/StretchLab.py   Siril script launcher
tests/                python -m unittest discover -s tests -v
```

## Known limitations / next steps

- The score is a transparent heuristic: sky level, noise budget, faint-signal lift, highlight use, crushed and blown pixels, colourfulness, colour cast, entropy. It is not an aesthetic judgment. Starless and stars-only frames are scored with their own profiles, and the panel lists where the points went (see [docs/STARLESS.md](docs/STARLESS.md#scores-and-checks-per-layer)). The plan is to learn the user's preference from their picks.
- No local operations yet: no CLAHE with tiles, no masks. Star-separated stretching needs a starless layer made by an external tool (see [docs/STARLESS.md](docs/STARLESS.md)).
- The Siril bridge is untested with a live Siril. The MPS path is tested on an M1 Pro and matches the CPU to 1e-4. CUDA is untested on real hardware, but the torch code path is unit-tested against the CPU result.
- The demo image is synthetic and very Hα-dominant, so luminance-mode stretches look deep red on it.

## License

StretchLab is licensed under the [GNU General Public License v3.0 or later](LICENSE) (`GPL-3.0-or-later`).

- [docs/PROCESSING-ORDER.md](docs/PROCESSING-ORDER.md) gives the recommended order of processing steps, before and after the stretch.
- [docs/LICENSING.md](docs/LICENSING.md) explains how third-party code may be reused and lists which projects are compatible.
- [THIRD_PARTY.md](THIRD_PARTY.md) records every piece of code taken from other projects.

```
StretchLab
Copyright (C) 2026 StretchLab contributors

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.
```
