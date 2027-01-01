# Star-separated stretching

StretchLab can stretch a **starless** version of the image on its own, then put the stars back. This page explains why that helps, how the recombination works, how to make a starless layer with Siril, and how to compare the two approaches A/B in the GUI or with the `compare` tool.

StretchLab accepts the linear image, the starless image and the stars layer in any combination except stars alone: the missing layer is derived (`starless = linear − stars`, `linear = starless + stars`), and a starless image alone is simply stretched. See *Inputs* in the [README](../README.md).

The classic single-image workflow is unchanged. Without a starless layer, nothing is different, and even with one loaded every tile stays a classic full-image stretch until you switch it.

## Why a starless layer helps

A stretch applies one curve to every pixel. Stars are the brightest, sharpest and most numerous objects in a deep-sky image, so that one curve has to serve two very different things.

1. **Faint signal needs a steep curve, and a steep curve bloats stars.** A star's profile spans several orders of magnitude, from the core down into faint wings. The curve that lifts faint dust 50–100× lifts the faint wings of every star by the same factor. Stars grow, their cores clip to white, and their colour goes with it.
2. **Stars pollute the statistics.** The automatic parameters are solved from the sky median, the sky noise and a bright percentile. The median is robust against stars, but the bright percentile is not. That percentile is the *bright target* that sets the white point of HyperMetric, Arcsinh, Log and Root. In a star field it falls on star cores, so the output range above the sky is spent on stars and the nebula stays dim. On the starless layer the same percentile falls on the nebula or galaxy.
3. **Aggressive curves make star problems worse.** Contrast, (contrast-limited) histogram equalization, histogram targets and saturation create halos, dark rings and blown cores around stars. On a starless layer they only act on the nebula.
4. **The stars come back on their own terms.** A gentle, colour-preserving star curve keeps stars small and coloured. *Star strength* sets how much the field stars dominate the picture.

What it does **not** do: if both layers get the same curve, the result is identical to the classic stretch. StretchLab checks this exactly (see below). Every difference in an A/B comparison therefore comes from treating the layers differently, not from the separation itself.

## What a real image shows (M45)

The test used a linear 2400×1800 crop of the M45 LRGB stack (`x 2000–4400`, `y 1000–2800`): the Pleiades cluster, its reflection nebula and dense surrounding dust. The starless layer was made with StarNet++ 2.0.2 on the MacBook M1 Pro, using `run_stretchlab.sh starnet` (61 s for 4.3 MP, under Rosetta). Both files are in `testimages/` (`M45crop.fit`, `starless_M45crop.fit`), so opening `M45crop.fit` in StretchLab picks up the starless layer automatically.

The star-separated column below uses an asinh star curve with star target 0.06:

| Stretch | Full image: score / lift / star area | Star-separated: score / lift / star area |
|---|---|---|
| Generalized Hyperbolic | 94 / 0.31 / 6.8 % | 92 / 0.31 / 2.9 % |
| HyperMetric | 98 / 0.19 / 5.4 % | 98 / 0.20 / 2.9 % |
| Contrast-limited equalization | 82 / 0.34 / 7.5 % | 82 / 0.33 / 2.8 % |

*Star area* is the share of the frame covered by visible star light (more than 0.04 above what the same pipeline gives for the starless layer).

- **Same nebula, half the star light.** The dust between the stars is unchanged, but the stars cover about 2.9 % of the frame instead of 5.4–7.5 %. The effect is largest on CLHE, where the full-image stretch bloats stars most. See `testresults/2026-12-27 M45 full vs star-separated.jpg` (100 % crops).
- **With `match` stars the two look almost the same.** The recombination is exact, and on this image the starless statistics only shift the curve a little (HyperMetric lift 0.19 → 0.21). The gain comes from the star curve.
- **Star target 0.06 is aggressive:** many faint stars disappear. The default is 0.10. *Shift+S* sweeps star target × star strength so you can pick one by eye.
- **StarNet leaves the brightest stars.** StarNet++ 2.0 kept the brightest Pleiades stars and their halos in the starless layer, so they stay large in the composite. It also left soft blobs where it removed a few stars imperfectly. StarXTerminator usually handles bright stars better, and the `compare` tool can show both tools side by side. See `testresults/2026-12-27 M45 star-separated layers.jpg` (full · star-separated · starless · stars).

## How the recombination works

Given the linear original `full` and its linear `starless` layer, a star-separated variant renders

```
out   = blend( S(starless),  k · stars )
stars = extract( G(full), G(starless) )
```

- **S** is the variant's own stretch, with its automatic parameters (black point, midtone, D, β, white point …) solved on the **starless statistics**.
- **G** is the star curve, solved on the full image:
  - `match`: the variant's own stretch, so stars look exactly as they do in the classic stretch.
  - `asinh`, `masked`, `mtf`: colour-preserving star stretches. Their strength is the *star target*, the sky level that curve would give the full image. Lower values give smaller, fainter stars.
- **extract / blend** are exact inverses. *Screen* uses unscreen `(a − b) / (1 − b)` and screen `1 − (1 − s)(1 − t)`; stars never clip on bright nebula. *Add* uses subtract and add, and keeps more star contrast on bright areas but can clip.
- With `S = G` and `k = 1` the composite equals `G(full)`. The test suite checks this to 2·10⁻⁴.
- **The star layer is signed.** A colour-preserving (luminance) curve scales all channels by `T(L)/L`, so a white star on blue nebula *lowers* the blue output. That makes `G(full) − G(starless)` negative in that channel. A PixelMath-style `original − starless` clips this at 0, which washes star colours out and adds half-rectified background noise. StretchLab only clips the final result.
- One genuine limit: screen cannot darken a channel that is already at 1. Where `G(starless)` saturates and a star lowers that channel, only *add* is exact.

## Making a starless layer with Siril (MacBook)

Rules for any tool:

- Feed it the **linear** image.
- Don't crop, rotate or bin it in between: StretchLab requires the starless layer to have exactly the image's size.
- Save the result next to the image as `starless_<name>.fit`.

When you open `<name>.fit`, StretchLab looks in its folder for files whose name contains both `starless` and `<name>`. It loads the newest; the status bar says how many others it found.

**StarXTerminator** (Siril → Scripts → RC-Astro → StarXTerminator, or `pyscript StarXTerminator.py`):

- It works on linear data directly.
- Leave *Unscreen* off; it is meant for stretched images.
- The starless result replaces the loaded image in Siril. Then save it with `save starless_sxt_<name>`.
- The `stars_<name>.fit` that *Output Difference* writes is not needed.

**StarNet:**

- Siril's `StarNet.py` targets StarNet 2.5 (`starnet2`, called as `-i in -o out`). With *Linear data* on, it writes `starless_<name>.fit`.
- The MacBook has the older StarNet++ 2.0.2 CLI in `~/Applications/StarNetv2CLI_MacOS`. That version takes positional arguments, so `StarNet.py` can't drive it as far as I can see; no StarNet settings had been saved either.
- Either install StarNet 2.5, or use StretchLab's own wrapper. The wrapper applies Siril's unlinked autostretch, runs StarNet, inverts the stretch and writes `starless_<name>.fit`:

  ```
  ./run_stretchlab.sh starnet /path/to/<name>.fit                 # finds ~/Applications/StarNetv2CLI_MacOS/starnet++
  ./run_stretchlab.sh starnet <name>.fit --exe /path/to/starnet2  # StarNet 2.5
  ./run_stretchlab.sh starnet <name>.fit --stars                  # also stars_<name>.fit (linear full − starless)
  ```

**SyQon Starless** (`pyscript Starless.py`):

- It handles linear data (it uses an invertible autostretch internally).
- It saves `starless_<name>.fit` in its output folder; the default is Siril's working directory.

**Several tools:** if more than one tool writes `starless_<name>.fit`, rename them, for example `starless_starnet_<name>.fit`, `starless_sxt_<name>.fit` and `starless_syqon_<name>.fit`. The GUI loads the newest (Stars → *Load starless layer…* picks another one). The `compare` tool uses all of them, one column per tool.

## In the GUI

| Action | How |
|---|---|
| Load the starless layer | automatic, when it is next to the image · Stars → *Load starless layer…* (`Ctrl+Shift+O`) · `--starless path` on the command line · Stars → *Starless from Siril* (e.g. right after StarXTerminator) |
| All tiles: classic ↔ star-separated | `X` (toolbar ★ Star-sep) |
| In-place A/B of the selected tile | hold `B` (the same variant, the other way) |
| A/B gallery of the selected tile | `P`: full · star-separated · starless · stars. `←/→` in focus mode blinks them, `Backspace` returns |
| Pick the star settings | `Shift+S`: 3×3 sweep over star target × star strength |

With a starless layer loaded, the panel has a **Stars** group per variant:

| Setting | Meaning |
|---|---|
| Show | `full` (classic) · `composite` (star-separated) · `starless` · `stars` |
| Star curve | `match` · `asinh` · `masked` · `mtf` (see above) |
| Star stretch (sky target) | strength of the asinh/masked/mtf star curve; lower = smaller stars |
| Star strength | multiplier on the star layer |
| Blend | `screen` or `add` |
| Star saturation | saturation of the star layer only |

The tile label shows the layer, for example *GHS · star-separated*, and the metrics line adds the star area. For star-separated variants, the curve plot shows the starless curve over the starless histogram, with the star curve dashed. Export (`Ctrl+E`) and *Send to Siril* render whatever the variant shows, at full resolution. That also lets you export the stretched starless or stars layer for further work elsewhere.

Rendering a star-separated frame takes three table passes plus one compose kernel. For a 3.8 MP 1:1 view that is 16–26 ms on the M1 Pro and 120–160 ms on the 4-core Intel laptop, against 2–8 ms and 10–47 ms for a classic stretch. Gallery tiles are much smaller, so this only shows in a large focus view, and the previous frame stays on screen while a new one computes.

## Comparison tool

```
./run_stretchlab.sh compare /path/to/M45.fit                         # every starless_*M45* next to it
run_stretchlab.bat compare M45.fit --starless starless_starnet_M45.fit --starless starless_sxt_M45.fit
./run_stretchlab.sh compare M45.fit --stretch ghs,hms,clhe --stars asinh --star-target 0.08 --layers
```

It renders every stretch of the default gallery (or `--stretch`) as the classic full-image stretch and as the star-separated version for every starless layer. With `--layers` it also renders the starless and stars layers on their own. The output goes to `<image folder>/<name>_starsep/` (or `--out`):

| File | Content |
|---|---|
| `index.html` | A/B viewer: **press and hold** an image to flip between the first two columns, keys `1`–`9` show a column everywhere |
| `overview.jpg` | contact sheet, one row per stretch, with score, sky, lift, noise, blown and star area |
| `crops_*.jpg` | the same at 100 % for detail regions: densest stars, brightest nebula, centre (or `--crop x,y,w,h`) |
| `metrics.csv` | every metric of every frame |

Star options: `--stars match|asinh|masked|mtf`, `--star-target`, `--strength`, `--blend screen|add`, `--star-sat`. The M45 crop with the default 12 stretches and `--layers` takes about 70 s on the Windows laptop (writing to the network share) and about 37 MB. The result is in `testimages/M45crop_starsep/`.

## Limitations

- **The result depends on the star removal.** Residual blobs, bright stars left behind, or nebula knots and small galaxies removed as "stars" all show up in the composite. Compare tools with `compare --starless … --starless …`.
- **The stars-only view can look tinted.** With a luminance-mode star curve (`match` on GHS/HMS/asinh), the stars layer is what each star adds *relative to its background*. On a strongly coloured nebula that looks tinted on its own; the composite is right. The asinh/masked/mtf star curves give a natural-looking stars layer.
- **The score is the same heuristic as for full-image stretches.** It does not reward small stars. Star area is reported next to it.
- The sirilpy bridge (*Starless from Siril*) has not been tested with a live Siril yet.
