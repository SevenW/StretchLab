# Astro processing order

The recommended order of operations from a stacked RGB image to a finished picture, and why each step sits where it does. StretchLab covers the **stretch** step (and the star-separated variant). Everything before it should be done in other tools, on linear data.

The rule behind the whole order: steps that rely on pixel values being proportional to photon counts (gradient subtraction, photometric color calibration, deconvolution) must run **before** the stretch. Steps that shape the look of the picture run after it.

## Linear stage (before the stretch)

| # | Step | Why here |
|---|------|----------|
| 0 | **Stacked RGB**: calibrated, debayered, registered, integrated | The starting point. |
| 1 | **Crop stacking edges** | Ragged or low-coverage borders break background models and statistics. |
| 2 | **Plate solve** | SPCC needs the field's coordinates. |
| 3 | **Background and gradient removal** (DBE, ABE, GraXpert, Siril background extraction) | Light pollution adds signal, so subtracting it is only valid on linear data. A gradient also skews color, so remove it before color calibration. |
| 4 | **Color calibration** (SPCC, with background neutralization) | Uses star photometry against catalog spectra. This works only on linear data with the gradient already gone. |
| 5 | **Deconvolution** (or BlurXTerminator) | Blur is modelled as a convolution, which holds only on linear data. Run it after calibration and before noise reduction. A stretch would bloat stars and distort the PSF. |
| 6 | **Light noise reduction** (NoiseXTerminator, TGV) | Deconvolution amplifies noise, so reduce it afterwards. Keep it gentle: the stretch exposes the rest, and stronger reduction comes later. |
| 7 | **Star removal** (StarXTerminator on linear data) | Splits the image into a starless layer and a stars layer. StarNet++ needs stretched data, so with StarNet the split happens after a first stretch. |

## Stretch (StretchLab)

- **Starless layer:** stretch hard (GHS, arcsinh, histogram transform or the auto-solve) until the nebulosity shows.
- **Stars layer:** stretch gently (arcsinh or a masked stretch). This keeps star color and avoids bloated white blobs.

A single global stretch of the combined image forces one compromise on both layers. Stretching them separately removes it. See [STARLESS.md](STARLESS.md).

## Non-linear stage (after the stretch)

1. **Starless layer**
   - Contrast and curves.
   - Local contrast (LHE, CLAHE).
   - Saturation.
   - Stronger noise reduction, since noise is now visible.
   - SCNR to remove residual green.
2. **Stars layer**
   - Reduce star size (morphological transform).
   - Boost saturation.
3. **Recombine** with a screen blend, `~(~starless * ~stars)`, or by addition.
4. **Final touches**
   - Mild overall noise reduction and sharpening.
   - Final crop.
   - Export.

## Common mistakes

- Running SPCC or deconvolution after the stretch. Both are invalid on non-linear data.
- Doing noise reduction before deconvolution, which wastes it.
- Color-calibrating before gradient removal, which leaves a color cast.
- Stretching stars and nebulosity together.

## What to feed StretchLab

Linear data that has been through steps 3 to 6. For star-separated stretching, also supply the starless layer from step 7. The stars layer is the difference between the full image and the starless layer, so StretchLab can also take the stars layer instead of the starless one (or instead of the linear image) and derive the missing layer. A starless image alone is stretched as it is.
