# Third-Party Code & Attributions

Every piece of third-party code that is copied or adapted into StretchLab must be recorded here. The rules are in [docs/LICENSING.md](docs/LICENSING.md).

## Copied or adapted code

| StretchLab file | Source project | Version / commit | URL | License | Author(s) | What was taken |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | *(no third-party code yet)* |

## Algorithms implemented from published descriptions

No code was copied for these. They are listed for credit.

| StretchLab | Based on |
|---|---|
| `curves.mtf`, STF / HistogramTransformation stretches | PixInsight MTF and ScreenTransferFunction definitions; Siril autostretch documentation |
| `curves.ghs`, Generalized Hyperbolic stretch | D. Payne & M. Cranfield, GHS equations, ghsastro.co.uk |
| Arcsinh, luminance colour preservation | R. Lupton et al. 2004, PASP 116:133; Siril `asinh` documentation |
| *rgbblend* out-of-gamut handling | Siril stretch documentation (GHS/asinh clip modes) |
| HyperMetric (VeraLux-style) | VeraLux HyperMetric Stretch equations, R. Paterniti |
| Statistical Stretch | Seti Astro Suite / Siril Statistical Stretch method, F. Marek & C. Richard |
| Arcsinh 2-point | idea of SmartStretch's "Two-Point" stretch, SteffSarek |
| Masked Stretch | PixInsight MaskedStretch concept (iterative self-masked MTF) |
| Root (RNC-style) | R. N. Clark, rnc-color-stretch method |
| Histogram Target (OT) | optimal-transport / histogram-specification stretch idea (astro-stretch-studio, idea only) |

## Runtime dependencies (not bundled)

numpy (BSD-3), PySide6 (LGPL-3), numba (BSD-2), astropy (BSD-3), tifffile (BSD-3), optional torch (BSD-3), optional xisf (GPL-3.0).
