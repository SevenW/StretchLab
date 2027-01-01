# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Star-separated stretching: stretch a starless layer on its own, then put the
stars back.

Model
-----
Two aligned *linear* layers: the original image ``full`` and its ``starless``
version (StarNet++, StarXTerminator, SyQon, ...).  A star-separated variant
renders

    out   = blend(S(starless), k * stars)
    stars = extract(G(full), G(starless))

* ``S`` is the variant's own stretch with its automatic parameters solved on the
  *starless* statistics.  Sky level, noise and above all the bright percentile
  are then measured on the nebula or galaxy, not on star cores.
* ``G`` is the star curve. ``match`` uses the variant's stretch solved on the
  full image, so the stars look exactly as they do in the classic stretch.
  ``asinh``, ``masked`` and ``mtf`` are colour-preserving alternatives; their
  strength (and so the star size) is set by the star sky target.
* extract/blend are exact inverses: *unscreen + screen* or *subtract + add*.
  With S == G and k == 1 the composite equals G(full), so every difference in
  an A/B comparison comes from how the starless layer was stretched, never from
  the recombination itself.
* The star layer is kept *signed*.  A colour-preserving (luminance) curve
  scales every channel by T(L)/L, so a blue star on red nebula lowers the red
  output: G(full) - G(starless) is negative there.  Clipping it at 0, as a
  PixelMath ``original - starless`` does, would wash star colours out and add
  half-rectified background noise.  Only the final result is clipped.

Each layer only needs the existing 1-D lookup tables, so previews stay fast:
three table passes and one fused compose kernel per frame.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from . import engine
from .stats import MADN, ImageStats
from .stretches import Param

LAYERS = ("full", "composite", "starless", "stars")
LAYER_TAGS = {"composite": "star-separated", "starless": "starless", "stars": "stars only"}
STAR_CURVES = ("match", "asinh", "masked", "mtf")
BLENDS = ("screen", "add")

STAR_PARAMS: tuple[Param, ...] = (
    Param("sx_mode", "Show", default="full", kind="choice", choices=LAYERS, group="Stars",
          tip="full: classic stretch of the whole image · composite: stretch the starless layer, "
              "then put the stars back · starless / stars: one layer only"),
    Param("sx_stars", "Star curve", default="match", kind="choice", choices=STAR_CURVES,
          group="Stars",
          tip="match: stars exactly as in the full-image stretch of this variant · asinh / "
              "masked / mtf: colour-preserving star stretch, strength set by the star target"),
    Param("sx_star_target", "Star stretch (sky target)", 0.02, 0.35, 0.10, group="Stars",
          tip="Strength of the asinh/masked/mtf star curve, as the sky level it would give the "
              "full image. Lower = smaller, fainter stars (not used by 'match')"),
    Param("sx_strength", "Star strength", 0.0, 1.5, 1.0, decimals=2, group="Stars",
          tip="Multiplier on the star layer before it is blended back"),
    Param("sx_blend", "Blend", default="screen", kind="choice", choices=BLENDS, group="Stars",
          tip="screen (unscreen/screen): stars never clip on bright nebula · "
              "add (subtract/add): keeps more star contrast on bright areas, can clip"),
    Param("sx_star_sat", "Star saturation", 0.0, 2.5, 1.0, decimals=2, group="Stars",
          tip="Colour saturation of the star layer only"),
)
STAR_DEFAULTS = {p.key: p.default for p in STAR_PARAMS}
STAR_KEYS = frozenset(STAR_DEFAULTS)
STAR_SWEEP = (("sx_star_target", (0.05, 0.10, 0.18)), ("sx_strength", (0.6, 0.85, 1.0)))

STAR_THRESHOLD = 0.04       # star light above this (output units) counts as visible star area
_EPS = 1e-5


def settings(params: dict) -> dict:
    """Star settings of a variant, with defaults for missing keys."""
    return {k: params.get(k, d) for k, d in STAR_DEFAULTS.items()}


def mode_of(params: dict) -> str:
    m = params.get("sx_mode", "full")
    return m if m in LAYERS else "full"


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------


@dataclass
class Plan:
    """Render recipe of a star-separated variant (mode != 'full')."""
    mode: str                          # composite | starless | stars
    s: engine.Prepared | None          # starless stretch (on starless statistics)
    g: engine.Prepared | None          # star curve (on full-image statistics)
    blend: int                         # 0 screen, 1 add
    strength: float
    star_sat: float
    weights: np.ndarray                # (3,) float32

    @property
    def main(self) -> engine.Prepared:
        """The curve the panel shows: the starless stretch, or the star curve."""
        return self.s if self.s is not None else self.g

    @property
    def prep_ms(self) -> float:
        return sum(p.prep_ms for p in (self.s, self.g) if p is not None)


def star_curve(key: str, params: dict, sp: dict) -> tuple[str, dict]:
    """Stretch key and parameters of the star curve G."""
    choice = sp["sx_stars"]
    if choice not in STAR_CURVES or choice == "match":
        return key, params
    base = {k: params[k] for k in ("weights",) if k in params}
    t = float(sp["sx_star_target"])
    if choice == "asinh":
        return "asinh", {**base, "target": t, "hi": 0.0, "color": "luminance"}
    if choice == "masked":
        return "masked", {**base, "target": t, "color": "luminance"}
    return "stf", {**base, "target": t, "color": "luminance"}


def prepare(full_stats: ImageStats, sl_stats: ImageStats, key: str, params: dict,
            n: int = engine.N_PREVIEW, n_out: int = engine.N_OUT_PREVIEW) -> Plan:
    sp = settings(params)
    mode = mode_of(params)
    if mode == "full":
        raise ValueError("full mode has no star-separated plan")
    s = engine.prepare(sl_stats, key, params, n, n_out) if mode in ("composite", "starless") else None
    g = None
    if mode in ("composite", "stars"):
        gk, gp = star_curve(key, params, sp)
        g = engine.prepare(full_stats, gk, gp, n, n_out)
    main = s if s is not None else g
    return Plan(mode=mode, s=s, g=g, blend=BLENDS.index(sp["sx_blend"]) if sp["sx_blend"] in BLENDS else 0,
                strength=float(sp["sx_strength"]), star_sat=float(sp["sx_star_sat"]),
                weights=main.weights)


# --------------------------------------------------------------------------
# compose kernels
# --------------------------------------------------------------------------


def _compose_numpy(s, a, b, stars_only, blend, k, sat, wts, out):
    if blend == 0:                                   # unscreen
        d = 1.0 - b
        t = np.where(d > _EPS, (a - b) / np.maximum(d, _EPS), a - b)
    else:                                            # subtract
        t = a - b
    C = t.shape[-1]
    if sat != 1.0 and C == 3:
        L = np.tensordot(t, wts[:3].astype(np.float32), axes=([2], [0]))[..., None]
        t = L + np.float32(sat) * (t - L)
    t = np.minimum(t * np.float32(k), 1)
    if stars_only:
        y = t
    elif blend == 0:
        y = s + t - s * t                            # screen
    else:
        y = s + t                                    # add
    y = np.clip(y, 0, 1)
    if out.dtype == np.uint8:
        out[...] = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
    else:
        out[...] = y
    return out


try:  # pragma: no cover - availability depends on the environment
    if os.environ.get("STRETCHLAB_NO_NUMBA") or not engine.HAVE_NUMBA:
        raise ImportError
    from numba import njit

    @njit(nogil=True, cache=True, fastmath=True)
    def _k_compose(s, a, b, stars_only, blend, k, sat, wts, scale, out):
        h, w, C = a.shape
        tv = np.empty(3)
        for y in range(h):
            for x in range(w):
                for c in range(C):
                    av = a[y, x, c]
                    bv = b[y, x, c]
                    if blend == 0:
                        d = 1.0 - bv
                        t = (av - bv) / d if d > 1e-5 else av - bv
                    else:
                        t = av - bv
                    tv[c] = t                          # signed: see module docstring
                if sat != 1.0 and C == 3:
                    L = wts[0] * tv[0] + wts[1] * tv[1] + wts[2] * tv[2]
                    for c in range(3):
                        tv[c] = L + sat * (tv[c] - L)
                for c in range(C):
                    t = tv[c] * k
                    if t > 1.0:
                        t = 1.0
                    if stars_only:
                        v = t
                    else:
                        sv = s[y, x, c]
                        if blend == 0:
                            v = sv + t - sv * t
                        else:
                            v = sv + t
                    if v < 0.0:
                        v = 0.0
                    elif v > 1.0:
                        v = 1.0
                    out[y, x, c] = v * scale + (0.5 if scale > 1.0 else 0.0)

    HAVE_KERNEL = True
except Exception:  # noqa: BLE001
    HAVE_KERNEL = False


def compose(s, a, b, plan: Plan, out: np.ndarray) -> np.ndarray:
    """Blend the starless output ``s`` with the star layer extracted from
    ``a`` = G(full) and ``b`` = G(starless).  All (h, w, C) float32."""
    stars_only = plan.mode == "stars"
    if s is None:
        s = a
    if HAVE_KERNEL:
        _k_compose(s, a, b, stars_only, plan.blend, float(plan.strength), float(plan.star_sat),
                   plan.weights.astype(np.float64), 255.0 if out.dtype == np.uint8 else 1.0, out)
        return out
    return _compose_numpy(s, a, b, stars_only, plan.blend, plan.strength, plan.star_sat,
                          plan.weights, out)


def warmup() -> None:
    """Compile the compose kernel for both output types (cached on disk)."""
    z = np.zeros((1, 2, 3), np.float32)
    plan = Plan("composite", None, None, 0, 1.0, 1.1, np.full(3, 1 / 3, np.float32))
    for dt in (np.uint8, np.float32):
        compose(z, z, z, plan, np.empty((1, 2, 3), dt))


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------


def _render_band(full, sl, plan: Plan, out: np.ndarray) -> np.ndarray:
    a = engine.apply(full, plan.g, out_dtype=np.float32, parallel=False)
    b = engine.apply(sl, plan.g, out_dtype=np.float32, parallel=False)
    s = engine.apply(sl, plan.s, out_dtype=np.float32, parallel=False) \
        if plan.mode == "composite" else None
    return compose(s, a, b, plan, out)


def render(full: np.ndarray | None, sl: np.ndarray, plan: Plan, out_dtype=np.uint8,
           parallel: bool = True) -> np.ndarray:
    """Render aligned (C, h, w) crops of the full and starless layers to (h, w, C).

    Large crops are split into row bands; each band runs its three table passes
    and the compose kernel back to back on one thread (numba releases the GIL)."""
    if plan.mode == "starless":
        return engine.apply(sl, plan.s, out_dtype=out_dtype, parallel=parallel)
    C, h, w = sl.shape
    out = np.empty((h, w, C), out_dtype)
    if not parallel or h * w < 300_000 or h < 16:
        return _render_band(full, sl, plan, out)
    nb = min(h // 8, (os.cpu_count() or 4) * 2)
    edges = np.linspace(0, h, nb + 1).astype(int)
    futs = [engine._POOL.submit(_render_band, full[:, a0:a1], sl[:, a0:a1], plan, out[a0:a1])
            for a0, a1 in zip(edges[:-1], edges[1:]) if a1 > a0]
    for f in futs:
        f.result()
    return out


def render_full(full: np.ndarray, sl: np.ndarray, plan: Plan) -> np.ndarray:
    """Full-resolution float32 (H, W, C) render in concurrent row bands, so the
    temporaries stay small even for 60 MP images."""
    C, H, W = full.shape
    out = np.empty((H, W, C), np.float32)
    rows = max(16, min(H, 2_000_000 // max(W, 1)))
    edges = list(range(0, H, rows)) + [H]

    def band(a0, a1):
        out[a0:a1] = render(full[:, a0:a1], sl[:, a0:a1], plan, np.float32, parallel=False)

    futs = [engine._POOL.submit(band, a0, a1) for a0, a1 in zip(edges[:-1], edges[1:]) if a1 > a0]
    for f in futs:
        f.result()
    return out


# --------------------------------------------------------------------------
# metrics on aligned samples
# --------------------------------------------------------------------------


def aligned_samples(full: np.ndarray, sl: np.ndarray, target: int = 250_000):
    """Strided samples of both layers at the same pixels, (C, n) float32 each.
    All-zero registration borders (in the full image) are dropped from both."""
    C, H, W = full.shape
    stride = max(1, int(math.sqrt(H * W / target)))
    f = full[:, stride // 2::stride, stride // 2::stride].reshape(C, -1)
    s = sl[:, stride // 2::stride, stride // 2::stride].reshape(C, -1)
    valid = np.any(f > 0, axis=0)
    if 0.05 < valid.mean() < 1.0:
        f, s = f[:, valid], s[:, valid]
    return np.ascontiguousarray(f, np.float32), np.ascontiguousarray(s, np.float32)


def _sample_out(fs, ss, plan: Plan | None, prep: engine.Prepared | None) -> np.ndarray:
    if plan is None:
        return engine.apply_sample(fs, prep)
    out = render(fs[:, None, :], ss[:, None, :], plan, np.float32, parallel=False)
    return np.ascontiguousarray(out[0].T)


def profile_of(plan: Plan | None) -> str:
    """Scoring profile of a frame (see :mod:`stretchlab.metrics`)."""
    if plan is None or plan.mode == "composite":
        return "image"
    return plan.mode                    # starless | stars


def _real_stars(fs: np.ndarray, ss: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(n,) bool: sample pixels with real star light: linear full − starless more
    than 3 sigmas of its own noise above zero (robust: stars cover few pixels) and
    above the sky noise of the image (so an exact, noise-free difference does not
    turn every faint wing into a "star")."""
    C = fs.shape[0]
    w = weights[:C] / weights[:C].sum()
    d = np.tensordot(w, fs - ss, axes=1)
    med = float(np.median(d))
    sig = float(MADN * np.median(np.abs(d - med)))
    lf = np.tensordot(w, fs, axes=1)
    mf = float(np.median(lf))
    sky = float(MADN * np.median(mf - lf[lf <= mf]))
    return d > med + max(3 * sig, sky, 1e-7)


def evaluate(samples, prep: engine.Prepared | None, plan: Plan | None) -> dict:
    """Metrics of a variant on aligned samples, scored with the profile of the
    layer it shows, plus the visible star area.

    The star area is measured the same way for every mode that has stars:
    final output minus what the same pipeline gives when the full layer is
    replaced by the starless one.  So a classic stretch and its star-separated
    version get directly comparable numbers.  A starless frame has no star
    area; its sky and faint-signal masks come from the starless data."""
    from . import metrics
    fs, ss = samples
    profile = profile_of(plan)
    out = _sample_out(fs, ss, plan, prep)
    weights = (plan.weights if plan is not None else prep.weights)
    if profile == "stars":
        # where the star curve already saturates the starless layer, unscreen is
        # undefined and the composite is white either way: not the star layer's fault
        b = engine.apply_sample(ss, plan.g)
        C = b.shape[0]
        ok = np.tensordot(weights[:C] / weights[:C].sum(), b, axes=1) < 0.98
        real = _real_stars(fs, ss, weights)[ok]
        m = metrics.from_output(fs[:, ok], out[:, ok], weights, profile, real)
    else:
        m = metrics.from_output(ss if profile == "starless" else fs, out, weights, profile)
    if profile != "starless":
        base = _sample_out(ss, ss, plan, prep) if profile == "image" else np.zeros_like(out)
        m["star_area"] = float(np.mean((out - base).max(axis=0) > STAR_THRESHOLD))
    return m


# --------------------------------------------------------------------------
# quality of the star removal (once per starless layer)
# --------------------------------------------------------------------------

QUALITY_PIXELS = 2_000_000      # analysis scale: finest pyramid level at most this large
STAR_SIGMA = 8.0                # a detected star peaks this many local noise sigmas above its surroundings
RESIDUAL_VISIBLE = 0.3          # a star counts as left behind above this share of its peak
RESIDUAL_SIGMA = 5.0            # ... and this many local noise sigmas


def _lum(data: np.ndarray) -> np.ndarray:
    return data.mean(axis=0) if data.shape[0] > 1 else data[0]


def _analysis_level(levels: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """(C, h, w) level of at most QUALITY_PIXELS pixels and its binning factor."""
    from .image import bin2
    lv, f = levels[0], 1
    for i, a in enumerate(levels):
        lv, f = a, 2 ** i
        if a.shape[1] * a.shape[2] <= QUALITY_PIXELS:
            return lv, f
    while lv.shape[1] * lv.shape[2] > QUALITY_PIXELS and min(lv.shape[1:]) >= 64:
        lv, f = bin2(lv), f * 2
    return lv, f


def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)² box (edge padded), via an integral image."""
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), r + 1, mode="edge")
    ii = p.cumsum(0).cumsum(1)
    s = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    return (s[:a.shape[0], :a.shape[1]] / (k * k)).astype(np.float32)


COMPACT = 0.35                  # share of a peak's 15×15 excess that must sit inside 5×5


def noise_map(L: np.ndarray) -> np.ndarray:
    """Local pixel-noise sigma: mean |3×3 high-pass| over 25×25, clipped so stars
    and edges do not count, scaled to a Gaussian sigma.  Shot noise grows with the
    signal, so one sky sigma would turn every bright nebula into "detections"."""
    d = np.abs(L - _box(L, 1))
    d = np.minimum(d, 3 * _box(d, 12))
    return np.maximum(1.33 * _box(d, 12), 1e-7)


def _peaks(L: np.ndarray, sigma_k: float = STAR_SIGMA, limit: int = 4000, nm=None):
    """Compact bright peaks (stars): local 3×3 maxima that stand ``sigma_k`` local
    noise sigmas above a 15×15 box mean, with at least ``COMPACT`` of that excess
    inside 5×5 (extended nebula structure fails this).
    Returns (rows, cols, excess, noise map, excess map)."""
    ex = L - _box(L, 7)
    nm = noise_map(L) if nm is None else nm
    c = ex[1:-1, 1:-1]
    mx = np.maximum.reduce([ex[1 + dy:ex.shape[0] - 1 + dy, 1 + dx:ex.shape[1] - 1 + dx]
                            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    ys, xs = np.nonzero((c > sigma_k * nm[1:-1, 1:-1]) & (c >= mx))
    ys, xs = ys + 1, xs + 1
    e = ex[ys, xs]
    small = (L - _box(L, 2))[ys, xs]
    keep = small >= COMPACT * e
    ys, xs, e = ys[keep], xs[keep], e[keep]
    if e.size > limit:
        keep = np.argsort(e)[-limit:]
        ys, xs, e = ys[keep], xs[keep], e[keep]
    return ys, xs, e, nm, ex


def removal_quality(full_levels: list[np.ndarray] | None, sl_levels: list[np.ndarray]) -> dict:
    """How well the stars were removed, measured once per starless layer.

    With the linear image: stars are detected in the full image (compact peaks
    above ``STAR_SIGMA``) and looked up in the starless layer at the same place.
    ``left`` is the share of stars still visible there (above ``RESIDUAL_VISIBLE``
    of their peak and ``RESIDUAL_SIGMA`` local noise sigmas), ``left_bright`` the same for the brightest 10 % (StarNet, for
    example, tends to leave the brightest stars), ``residual`` the median share of
    star peak left.  ``holes`` is the share of pixels the removal dug below the
    local background (5 local noise sigmas below a 25×25 box mean of the layer
    clipped at +3σ, beyond what the full image has) and ``added`` the share it
    made brighter than the original by 5 local sigmas.  All at the analysis scale
    (at most ``QUALITY_PIXELS``).  A nebula knot that is bright and
    compact enough to be detected as a star, and correctly kept, counts as left.

    Without the linear image only ``peaks_per_mp`` is known: compact bright peaks
    per megapixel of the original resolution (possible residual stars)."""
    sl, f = _analysis_level(sl_levels)
    Ls = _lum(sl)
    mp = Ls.size * f * f / 1e6
    q: dict = {"scale": f}
    if full_levels is None:
        ys, xs, e, _, _ = _peaks(Ls)
        q["peaks_per_mp"] = float(len(e) / max(mp, 1e-9))
        return q
    full, ff = _analysis_level(full_levels)
    if full.shape != sl.shape:                    # pyramids at different stages: bin again
        from .image import bin2
        while full.shape[1] > sl.shape[1]:
            full = bin2(full)
        while sl.shape[1] > full.shape[1]:
            sl = bin2(sl)
        Ls = _lum(sl)
    Lf = _lum(full)
    nm = noise_map(Lf)
    ys, xs, e, _, _ = _peaks(Lf, nm=nm)
    exs = Ls - _box(Ls, 7)
    res = exs[ys, xs]
    r = np.clip(res / np.maximum(e, 1e-9), -1.0, 2.0) if e.size else np.zeros(0)
    # left behind: a visible share of the peak *and* clearly above the noise (the
    # starless layer usually keeps the noise of the original, so a faint star's
    # own noise peak would otherwise look like a residual)
    left = (r > RESIDUAL_VISIBLE) & (res > RESIDUAL_SIGMA * nm[ys, xs])
    q.update(stars=int(e.size), residual=float(np.median(r)) if r.size else 0.0,
             left=float(np.mean(left)) if r.size else 0.0)
    if r.size >= 10:
        top = e >= np.percentile(e, 90)
        q["left_bright"] = float(np.mean(left[top]))
    else:
        q["left_bright"] = q["left"]
    # holes / added light against the local background, in local noise sigmas
    def below(L):                       # clipped box mean: stars/filaments do not raise it
        bg = _box(np.minimum(L, _box(L, 12) + 3 * nm), 12)
        return float(np.mean(L < bg - 5 * nm))
    q["holes"] = max(0.0, below(Ls) - below(Lf))
    q["added"] = float(np.mean(Ls > Lf + 5 * nm))
    return q


def quality_text(q: dict | None) -> str:
    if not q:
        return ""
    if "stars" not in q:
        return f"starless check: {q['peaks_per_mp']:.0f} compact peaks/MP (possible residual stars)"
    return (f"star removal: {100 * q['left']:.1f}% of {q['stars']} stars left "
            f"(brightest {100 * q['left_bright']:.0f}%) · holes {100 * q['holes']:.2f}% · "
            f"added light {100 * q['added']:.2f}%")


# --------------------------------------------------------------------------
# finding the starless layer next to an image
# --------------------------------------------------------------------------

IMAGE_EXTS = (".fit", ".fits", ".fts", ".fz", ".xisf", ".tif", ".tiff")

# The three optional inputs.  Any combination except "stars alone" is meaningful:
#   linear                    classic stretch
#   starless                  the starless image is stretched on its own
#   linear + starless         star-separated stretch
#   linear + stars            starless = linear - stars (derived)
#   starless + stars          linear   = starless + stars (derived)
#   linear + starless + stars star-separated; the stars layer is only cross-checked
ROLES = ("linear", "starless", "stars")


def _candidates(path: str, must: str, forbid: str | None = None) -> list[str]:
    folder, fn = os.path.split(os.path.abspath(path))
    base = os.path.splitext(fn)[0].lower()
    if not base or "starless" in base or base.startswith("stars_") or base.endswith("_stars"):
        return []
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for f in names:
        b, e = os.path.splitext(f)
        bl = b.lower()
        if e.lower() in IMAGE_EXTS and must in bl and base in bl and not (forbid and forbid in bl):
            out.append(os.path.join(folder, f))

    def mtime(p):
        try:
            return os.path.getmtime(p)
        except OSError:
            return 0.0
    return sorted(out, key=mtime, reverse=True)


def find_starless(path: str) -> list[str]:
    """Starless candidates for ``path`` in the same folder, newest first.

    Matches the names the Siril scripts write - ``starless_<name>.fit``
    (StarNet.py), ``starless_sxt_<name>.fit`` (suggested ``save`` after
    StarXTerminator.py), ``<name>_starless.fit`` (SyQon and others) - and any
    other file whose name contains both the image name and "starless"."""
    return _candidates(path, "starless")


def find_stars(path: str) -> list[str]:
    """Stars-only candidates for ``path`` in the same folder, newest first:
    ``stars_<name>.fit`` (``run_stretchlab.sh starnet --stars``), ``<name>_stars.fit``
    and any other file whose name contains the image name and "stars" but not "starless"."""
    return _candidates(path, "stars", forbid="starless")


def guess_role(path: str) -> str:
    """Role a file most likely has, from its name: ``starless`` / ``stars`` / ``linear``."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    if "starless" in name:
        return "starless"
    return "stars" if "stars" in name else "linear"


def check_aligned(full: np.ndarray, sl: np.ndarray, what: str = "starless layer",
                  ref: str = "image") -> None:
    if full.shape != sl.shape:
        C, H, W = full.shape
        c, h, w = sl.shape
        raise ValueError(f"{what} is {w}×{h}×{c}, {ref} is {W}×{H}×{C} - "
                         f"they must come from the same image without cropping or rotating")


# --------------------------------------------------------------------------
# combining the three inputs
# --------------------------------------------------------------------------


def input_kind(have: set[str]) -> str:
    """Name of an input combination, e.g. ``linear+starless``; raises for the
    one combination that cannot be stretched (stars alone) or for no input."""
    kind = "+".join(r for r in ROLES if r in have)
    if not kind:
        raise ValueError("no input: give a linear image, a starless image, or both")
    if kind == "stars":
        raise ValueError("a stars layer alone cannot be stretched meaningfully - add the "
                         "linear image or the starless image it belongs to")
    return kind


def derive_linear(starless: np.ndarray, stars: np.ndarray) -> np.ndarray:
    """Linear image of a starless + stars pair: light adds in linear data."""
    out = np.add(starless, stars, dtype=np.float32)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def derive_starless(full: np.ndarray, stars: np.ndarray) -> np.ndarray:
    """Starless layer of a linear image and its stars layer: linear - stars."""
    out = np.subtract(full, stars, dtype=np.float32)
    np.maximum(out, 0.0, out=out)
    return out


def stars_residual(full: np.ndarray, sl: np.ndarray, stars: np.ndarray, target: int = 250_000) -> float:
    """How far a supplied stars layer is from ``full - starless``: mean |residual|
    relative to the mean star light (strided sample).  ~0 means they agree."""
    f, s = aligned_samples(full, sl, target)
    _, t = aligned_samples(full, stars, target)
    star_light = float(np.mean(np.abs(f - s))) or 1e-9
    return float(np.mean(np.abs(f - s - t))) / max(star_light, float(np.mean(np.abs(t))), 1e-9)
