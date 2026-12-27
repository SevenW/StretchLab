# Gallery review: M45, 2026-12-27

This review compares the 12 default stretches of StretchLab v0.1 on a real wide-field image of M45 (the Pleiades) against published reference images. It found why several tiles looked dark and flat, and records what was changed and what is still open.

## Summary

- In v0.1, four stretches (HyperMetric, Arcsinh, Root and Log) looked like grey fog. Histogram Target and Arcsinh 2-point were also dim. Faint dust was invisible in them, and the cluster never got near white.
- The cause was not the black point. Single-knob curves that pin only the sky spend most of their output range on star cores. Two black-point bugs and a Root bug made it worse.
- The score did not notice, because it only judged sky level and noise. A flat image is "clean", so the worst tiles scored 85–95.
- The fix: a second target point for single-knob curves (a bright percentile lands on a bright target through an automatic white point), the three bug fixes, new score terms and new defaults. After the fix, every tile shows the dust.
- Still open: the brown dust colour, which needs a vibrance control; star dominance in STF and CLHE; and a few smaller points (see [Not yet implemented](#not-yet-implemented)).

![before / after of the six weakest tiles](../testresults/2026-12-27%20dark%20tiles%20before-after.jpg)

## Test data

- **Image:** `M45_LRGB_SPCC_SirilP2BGE_BXTdefs_NXTdefs.fit`, 6205×4161, RGB, float.
  - Processing: Siril LRGB composition, SPCC colour calibration, background extraction, BlurXTerminator and NoiseXTerminator (default settings).
  - The file is not in the repo; `*.fit` is git-ignored.
- **Linear statistics:**
  - Sky pedestal about 0.038.
  - Sky noise σ ≈ 5.7e-5. This is very clean because of NoiseX.
  - The luminance 90th percentile is only +4σ above the sky, and the 95th is +11σ.
  - So the faint dust lives between about +1σ and +30σ, while star cores reach about 25× the sky level.
- **Screenshots:**
  - Original v0.1 gallery, taken on an M1 Pro: [`Screenshot 2026-12-27 at 15.09.45.png`](../testresults/Screenshot%202026-12-27%20at%2015.09.45.png).
  - Gallery after the changes: [`2026-12-27 gallery after two-point.jpg`](../testresults/2026-12-27%20gallery%20after%20two-point.jpg).

## Reference images

The reference images were used for measurement only. They are not stored in this repo.

| Name | Source | Licence | Framing |
|---|---|---|---|
| **IAU wide** (main yardstick) | [The Pleiades M45 with Majestic Dust](https://commons.wikimedia.org/wiki/File:The_Pleiades_M45_with_Majestic_Dust_(ann22042ab).jpg), Mohamed Usama / IAU OAE | CC BY 4.0 | Almost the same framing: the cluster spans about ¼ of the width, with Taurus dust around it |
| DSS | [Pleiades large](https://commons.wikimedia.org/wiki/File:Pleiades_large.jpg), NASA, ESA, AURA/Caltech, Palomar Observatory | Public domain | Tighter crop; reference for the nebula colour |
| Close-up | [Messier 45, The Seven Sisters](https://commons.wikimedia.org/wiki/File:Messier_45_,_The_Seven_Sisters_,_Plejades_in_Taurus.jpg), Keesscherer | CC BY-SA 4.0 | Cluster only; heavily saturated |

## Method

The tiles were cropped from the screenshot. Tiles and references were scaled to 700 px wide and measured display-referred, as luma:

| Measure | Definition |
|---|---|
| sky | median of the darker half |
| p90 | 90th percentile; **lift** = p90 − sky |
| dust | std. dev. of a star-free, smoothed luminance (median filter 9 px, Gaussian blur 6 px) over the darkest 70% of the frame: large-scale contrast of the background |
| grain | robust std. dev. of the small-scale residual (star-clipped) |
| colourfulness | Hasler–Süsstrunk |
| cluster blue | B − (R+G)/2 in the brightest 3% of the smoothed image |
| stars % | share of pixels well above the smoothed background |

In addition, every stretch was run on the linear FITS. Its **tone response** was measured as the output level at the sky + kσ, for k = 0, 3, 10, 30 and 100.

Only measurements made in the same way are compared. Screenshots taken at a different zoom give different absolute dust and grain values.

## Findings for v0.1

Measured from the original screenshot:

| Tile | Sky | Lift | Dust | Cluster blue | Score | Output at +10σ / +30σ (FITS) | 99.9th pct (FITS) |
|---|---|---|---|---|---|---|---|
| **REF IAU** | 0.19 | **0.19** | **0.044** | **0.36** | | | |
| STF linked | 0.22 | 0.25 | 0.048 | 0.12 | 85 | 0.59 / 0.78 | 0.99 |
| STF unlinked | 0.22 | 0.26 | 0.042 | 0.08 | 86 | 0.59 / 0.78 | 0.99 |
| Statistical | 0.23 | 0.21 | 0.037 | 0.12 | 87 | 0.52 / 0.72 | 0.99 |
| GHS | 0.15 | 0.22 | 0.030 | 0.32 | 97 | 0.47 / 0.62 | 0.91 |
| HyperMetric | 0.19 | **0.07** | **0.005** | 0.17 | 86 | 0.29 / 0.36 | **0.69** |
| Arcsinh | 0.19 | 0.10 | 0.012 | 0.24 | 93 | 0.33 / 0.41 | 0.72 |
| Arcsinh 2-point | **0.12** | 0.17 | 0.015 | 0.27 | 95 | 0.34 / 0.52 | 0.96 |
| Masked | 0.13 | 0.16 | 0.017 | 0.08 | 96 | 0.35 / 0.48 | 0.76 |
| Root | 0.14 | **0.04** | 0.016 | 0.15 | 85 | 0.21 / 0.26 | **0.53** |
| Log | 0.19 | 0.10 | 0.027 | 0.06 | 93 | 0.33 / 0.41 | 0.72 |
| CLHE | 0.14 | 0.29 | 0.040 | 0.12 | **81** | 0.53 / 0.71 | 0.98 |
| Histogram Target | 0.14 | 0.15 | 0.018 | 0.28 | 92 | 0.35 / 0.59 | 0.94 |

### Ranking against the IAU reference

1. **GHS:** the best balance. Sky level, lift and blue cluster are all close to the reference; the dust is somewhat weaker.
2. **CLHE:** dust structure closest to the reference, and the most dramatic tile. It is also the grainiest, low on colour and star-heavy. It had the lowest score despite being visually close.
3. **STF linked:** the familiar Siril look. Good dust, but too bright, grey and dominated by stars (8% star pixels vs 3% in the reference).
4. **Statistical:** like STF; slightly cleaner, too bright and grey.
5. **Histogram Target:** good colour, but the curve sags between +3σ and +10σ, exactly where the dust is.
6. **Arcsinh 2-point:** good colour and highlights, but the 0.13 sky target is too dark.
7. **Masked:** grey and dark-ish.
8. **STF unlinked:** on SPCC-calibrated data, unlinking undoes the colour calibration, leaving the least colour of all.
9. **Arcsinh** and 10. **Log:** the sky is fine, but everything above it is flat. Log is also nearly colourless (linked mode).
11. **HyperMetric:** grey fog. Almost no dust, and the brightest output is 0.69.
12. **Root:** darkest and flattest. The brightest output is 0.53.

### Root causes

1. **Single-knob curves pin only the sky.**
   - Asinh, log, HyperMetric and root give roughly equal output to every factor-of-ten step in brightness. With the sky pinned at about 0.2, the range from sky to star cores spans about four decades.
   - So the dust, within one decade of the sky, gets very little output, and the object never reaches white.
   - MTF-based curves (STF, Statistical, CLHE) concentrate their output just above the sky, which is why those tiles showed the dust.
2. **HyperMetric black point.** It used a fixed raw offset of 0.00025 below the 0.5th percentile. On clean data (σ = 5.7e-5) that puts the black point about 7σ below the sky, which leaves the curve nearly linear and flat at the sky.
3. **Root bug.** Each root pass can only *lower* the sky back onto its target. If one pass leaves the sky below the target, nothing lifts it. With root power 2, the sky came out at 0.013 instead of 0.15.
4. **Histogram Target sky fraction.** It counted pixels within ±3·MAD of the median as sky. Faint dust inflates the MAD, so 88% of the pixels, including most of the dust, were squeezed into the narrow "sky" Gaussian.
5. **The score rewarded flatness.** It penalised only sky level, noise, clipping and colour cast, so a flat, noise-free tile scored high.

## Changes implemented

**Bright target** (`curves.two_point`, `curves.shoulder`, `curves.bright_anchor`) for Arcsinh, Log, HyperMetric and Root:
- The curve family's strength and a white point *w* are solved together.
- The sky median lands on the sky target. A bright percentile (default: the 99.5th) lands on the bright target (default 0.85).
- The curve is `shoulder(f(x / w))`: identity up to 0.8, then a C1 exponential roll-off towards 1, so star cores are compressed rather than clipped.
- The white point never exceeds 1, so the white end is never darkened.
- The bright anchor is kept at least 50σ and 1.5× above the sky, so near-empty fields are not over-stretched to reach it.
- New sliders: *Bright target (0 = off)* and *Bright percentile*. A bright target of 0 gives the classic curve back.

**Root:**
- If the root passes cannot reach the sky target, a final MTF puts the sky on target.
- The white point is solved numerically for the bright target.
- `rnc_root` no longer clips above 1; the shoulder handles that range.

**Bug fixes:**
- **HyperMetric black point:** the margin is now one lower-half noise σ instead of 0.00025.
- **Histogram Target:** the sky fraction now uses the lower-half noise and a ±2σ window, and the default sky width went from 0.02 to 0.03.

**Score** (`metrics.compute`) gained three terms:

| Term | Rule | Penalty |
|---|---|---|
| lift | median output of the raw 80th–97th percentile band minus the sky level | below 0.12, ×150 |
| highlights | 99.9th percentile of the output | below 0.85, ×100 |
| colourfulness | (RGB only) | below 0.05, ×200 |

Lift is shown on each tile, and lift and highlights in the info panel.

**New defaults:**

| Setting | Before | After |
|---|---|---|
| Gallery STF linked sky target | 0.25 | 0.18 |
| Gallery tile 2 | STF unlinked | GHS vivid (luminance, saturation 1.3) |
| Arcsinh, Log, HyperMetric sky target | 0.20 | 0.18 |
| Masked sky target | 0.15 | 0.18 |
| Arcsinh 2-point sky target | 0.13 | 0.16 |
| Root sky target | 0.15 | 0.16 |
| CLHE amount | 0.6 | 0.45 |

The STF class default stays at 0.25, which matches Siril when the algorithm is picked manually.

**Tests:**
- `test_two_point_targets_hit`: both targets are hit, the curve is monotone, and the white point is at most 1.
- `test_root_reaches_sky_with_weak_root`.

### Results

Same file, same headless render and the same measurements for both columns:

| Tile | v0.1 lift / 99.9th pct / score | Now lift / 99.9th pct / score |
|---|---|---|
| HyperMetric | 0.06 / 0.69 / 86 | 0.10 / 0.99 / 93 |
| Arcsinh | 0.07 / 0.72 / 93 | 0.12 / 0.98 / 97 |
| Root | 0.04 / 0.53 / 85 | 0.11 / 1.00 / 95 |
| Log | 0.07 / 0.72 / 93 | 0.11 / 0.98 / 94 |
| Histogram Target | 0.05 / 0.94 / 92 | 0.11 / 0.96 / 95 |
| STF linked | sky 0.21 / 85 | sky 0.15 / 98 |

Here lift is measured on the FITS sample, and the 99.9th percentile is the output's.

- The dust, at +30σ, moved from 0.26–0.41 to 0.53–0.61 in the formerly flat tiles.
- On screen, the cluster blue of the colour-preserving tiles is now 0.28–0.43, against 0.36 for the reference.
- Preparing a slider step still takes about 3–7 ms.

## Not yet implemented

1. **Vibrance or chroma-aware saturation.** In every tile the background dust is almost neutral (screen chroma 0.008–0.020), while the reference's dust is brown (0.039).
   - Plain saturation also clips channels in the already-saturated cluster. On the synthetic demo image, GHS vivid clips about 6%.
   - Needed: a gamut-aware vibrance that boosts low-chroma pixels more than saturated ones, defaulting to about 1.3 in the colour-preserving tiles.
2. **Star protection.** STF and CLHE make the star field dominate (8–9% star pixels vs 3% in the reference).
   - Options: a highlight-protection default (as in GHS's HP), a star-aware variant of the masked stretch, or an optional star mask from a median-filter residual.
3. **Masked Stretch highlights.** Its 99.9th percentile stays at 0.77, so the cluster is dim. This is part of its star-protecting design, so it now scores 85. A bright target or a final white point could be added.
4. **Noise-aware CLHE.** CLHE still has the most grain (noise about 0.039 vs a budget of 0.025). The clip limit could be derived from the sky noise.
5. **Colour-calibration awareness.** Detect SPCC/PCC-calibrated input (FITS history or keywords) and then avoid unlinked or per-channel black points by default.
6. **Hard cases for the bright target.**
   - Not yet checked: fields dominated by one bright galaxy core or a bright star.
   - The 50σ / 1.5×-sky floor protects empty fields, but percentile choice and target may need per-image tuning.
   - Histogram Target's sky fraction is still a heuristic.
7. **Score calibration.** The weights were tuned on this one image and the synthetic demo. They are a heuristic, not an aesthetic model. Learning from the user's picks is the longer-term plan.
8. **Two-constraint solving for the other families.** For example, GHS could solve SF and b together for a sky target and a contrast target. This was proposed but not needed after the bright target.
