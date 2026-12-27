# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Stretch algorithm registry.

A stretch only defines:

* ``black_point(cs, p)`` - raw-domain black point for one channel
* ``curve(ns, p, r)``    - a vectorized 1-D curve on the normalized domain,
                           with automatic parameters solved from ``ns``
                           (resolved values are written into ``r``)

Colour handling (linked / unlinked / luminance-preserving), finishing and the
lookup-table machinery are shared and live in :mod:`stretchlab.engine`.
A parameter whose value is ``None`` is *auto*: it is solved from image
statistics on every change, so e.g. the background stays on target while
you change the curve shape.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import curves as cv
from .stats import NStats, RobustStats


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    lo: float = 0.0
    hi: float = 1.0
    default: Any = None          # None -> auto
    auto: bool = False           # parameter can be auto-solved
    log: bool = False            # logarithmic slider
    kind: str = "float"          # float | int | choice | bool
    choices: tuple = ()
    decimals: int = 3
    tip: str = ""
    group: str = "Stretch"


COMMON_PARAMS: tuple[Param, ...] = (
    Param("color", "Colour mode", default="linked", kind="choice",
          choices=("linked", "unlinked", "luminance"), group="Colour",
          tip="linked: same curve on R,G,B · unlinked: per-channel (neutralizes casts) · "
              "luminance: stretch luminance and keep colour ratios (colour preserving)"),
    Param("weights", "Luminance weights", default="even", kind="choice",
          choices=("rec709", "even"), group="Colour"),
    Param("neutral", "Per-channel black point", default=False, kind="bool", group="Colour",
          tip="Use each channel's own black point (neutralizes the background colour)"),
    Param("white", "Highlights → white", 0.0, 8.0, 0.0, group="Colour",
          tip="Luminance mode: bright pixels converge to white, k = L'^p (0 = off)"),
    Param("saturation", "Saturation", 0.0, 2.5, 1.0, group="Finish", decimals=2),
    Param("chroma", "Signal colour boost", 0.0, 2.0, 0.0, group="Finish", decimals=2,
          tip="Saturation boost on the signal only (dust, nebula, galaxy): none on the sky, so "
              "background noise stays grey; less in the highlights; limited so no channel "
              "clips. 0 = off"),
    Param("contrast", "Contrast", -1.0, 1.0, 0.0, group="Finish", decimals=2),
    Param("black", "Output black level", 0.0, 0.3, 0.0, group="Finish"),
)


def bp_sigma(cs: RobustStats, sigma: float, lower: bool = False) -> float:
    noise = cs.lower_madn if lower else cs.madn
    return float(min(max(cs.min, cs.median - sigma * noise, 0.0), 0.99))


def _finish_two_point(base: Callable, w: float, hi: float) -> Callable:
    """Apply the white point ``w`` and, when the bright target is on, the soft
    shoulder that rolls everything above the white point off towards 1."""
    if hi <= 0:
        return base
    return lambda x: cv.shoulder(base(np.asarray(x, np.float64) / w))


class Stretch:
    key = ""
    name = ""
    short = ""
    description = ""
    params: tuple[Param, ...] = ()
    overrides: dict = {}                     # default overrides for common params
    sweep: tuple[tuple[str, tuple], ...] = ()

    def all_params(self) -> tuple[Param, ...]:
        return self.params + COMMON_PARAMS

    def defaults(self) -> dict:
        d = {p.key: p.default for p in self.all_params()}
        d.update(self.overrides)
        return d

    def black_point(self, cs: RobustStats, p: dict) -> float:
        return bp_sigma(cs, p.get("bp_sigma", 2.8))

    def curve(self, ns: NStats, p: dict, r: dict) -> Callable[[np.ndarray], np.ndarray]:
        raise NotImplementedError


BP_PARAM = Param("bp_sigma", "Black point (σ below sky)", 0.0, 10.0, 2.8, decimals=2,
                 tip="Black point = sky median − k·σ (MAD-based noise)")
TARGET = Param("target", "Target background", 0.02, 0.5, 0.20,
               tip="Output level of the sky median (used by Auto parameters)")


def _target(default):
    return Param(TARGET.key, TARGET.label, TARGET.lo, TARGET.hi, default, tip=TARGET.tip)


def _bp(default):
    return Param(BP_PARAM.key, BP_PARAM.label, BP_PARAM.lo, BP_PARAM.hi, default,
                 decimals=2, tip=BP_PARAM.tip)


def _bright(hi: float = 0.85, pct: float = 99.5) -> tuple[Param, Param]:
    """Second anchor for single-knob curves: a bright percentile (cluster, galaxy
    core, nebula) lands on ``hi`` through an automatic white point, so the output
    range is spent on the object instead of on star cores."""
    return (Param("hi", "Bright target (0 = off)", 0.0, 0.95, hi,
                  tip="Output level of the bright percentile; sets the white point. "
                      "0 = classic curve with white at the data maximum"),
            Param("hi_pct", "Bright percentile", 90.0, 99.999, pct, decimals=3))


# ==========================================================================
class Linear(Stretch):
    key, name, short = "linear", "Linear (levels)", "Linear"
    description = "Black/white point only - the unstretched reference."
    params = (
        Param("low_pct", "Black point percentile", 0.0, 20.0, 0.0, decimals=2),
        Param("high_pct", "White point percentile", 90.0, 100.0, 99.9, decimals=3),
    )
    sweep = (("high_pct", (99.0, 99.9, 99.99)), ("low_pct", (0.0, 1.0, 10.0)))

    def black_point(self, cs, p):
        return cs.pct(p["low_pct"])

    def curve(self, ns, p, r):
        wp = max(ns.pct(p["high_pct"]), 1e-6)
        r["white_point"] = wp
        return lambda x: np.clip(np.asarray(x, np.float64) / wp, 0, 1)


class STF(Stretch):
    key, name, short = "stf", "STF Autostretch", "STF"
    description = ("Siril/PixInsight screen-transfer autostretch: black point at median − k·σ, "
                   "midtones (MTF) so the sky lands on the target.")
    params = (
        Param("shadows", "Shadows clipping (σ)", -8.0, 0.0, -2.8, decimals=2),
        _target(0.25),
    )
    sweep = (("target", (0.12, 0.18, 0.25)), ("shadows", (-1.5, -2.8, -4.5)))

    def black_point(self, cs, p):
        return bp_sigma(cs, -p["shadows"])

    def curve(self, ns, p, r):
        m = cv.mtf_midtone_for(ns.median, p["target"])
        r["midtone"] = m
        return lambda x: cv.mtf(x, m)


class HistogramTransform(Stretch):
    key, name, short = "ht", "Histogram Transformation", "HT"
    description = "Manual shadows / midtones / highlights (MTF). Auto values = STF."
    params = (
        Param("shadows", "Shadows (raw)", 1e-6, 0.5, None, auto=True, log=True, decimals=6),
        Param("midtone", "Midtones balance", 1e-6, 0.99, None, auto=True, log=True, decimals=6),
        Param("highlights", "Highlights", 0.01, 1.0, 1.0, decimals=4),
    )
    sweep = (("highlights", (1.0, 0.8, 0.6)),)

    def black_point(self, cs, p):
        return p["shadows"] if p["shadows"] is not None else bp_sigma(cs, 2.8)

    def curve(self, ns, p, r):
        h = max(p["highlights"], 1e-4)
        m = p["midtone"] if p["midtone"] is not None else cv.mtf_midtone_for(ns.median / h, 0.25)
        r["midtone"] = m
        return lambda x: cv.mtf(np.clip(np.asarray(x, np.float64) / h, 0, 1), m)


class GHS(Stretch):
    key, name, short = "ghs", "Generalized Hyperbolic", "GHS"
    description = ("GHS (Payne & Cranfield). Auto: symmetry point at the sky, stretch factor "
                   "solved so the sky lands on the target. b shapes the curve.")
    params = (
        Param("sf", "Stretch factor ln(D+1)", 0.0, 15.0, None, auto=True, decimals=3),
        _target(0.18),
        Param("b", "Local intensity b", -5.0, 15.0, 3.0, decimals=2),
        Param("sp", "Symmetry point", 1e-6, 1.0, None, auto=True, log=True, decimals=6),
        Param("lp", "Shadow protection (×SP)", 0.0, 1.0, 0.0),
        Param("hp", "Highlight protection", 0.0, 1.0, 1.0),
        _bp(3.5),
    )
    overrides = {"color": "luminance"}
    sweep = (("target", (0.12, 0.18, 0.25)), ("b", (0.0, 3.0, 8.0)))

    def curve(self, ns, p, r):
        sp = p["sp"] if p["sp"] is not None else ns.median
        lp, hp, b = p["lp"] * sp, max(p["hp"], sp), p["b"]
        if p["sf"] is None:
            med = np.array([ns.median])
            sf = cv.solve_increasing(
                lambda s: float(cv.ghs(med, math.expm1(s), b, sp, lp, hp)[0]),
                p["target"], 0.0, 15.0)
        else:
            sf = p["sf"]
        D = math.expm1(sf)
        r.update(sf=sf, sp=sp)
        return lambda x: cv.ghs(x, D, b, sp, lp, hp)


class StatGHS(Stretch):
    key, name, short = "statghs", "Stat + GHS (two-stage)", "Stat+GHS"
    description = ("Two stages, as in the side-by-side viewer: an MTF puts the sky on a low "
                   "first target, then GHS with its symmetry point just above the sky of that "
                   "stretched image. Most contrast goes to the faint signal right above the "
                   "sky. D is solved so the sky lands on the target.")
    params = (
        Param("sf", "Stretch factor ln(D+1)", 0.0, 8.0, None, auto=True, decimals=3),
        _target(0.20),
        Param("t1", "First-stage target", 0.02, 0.4, 0.11,
              tip="Sky level after the MTF stage; the GHS stage lifts it to the target"),
        Param("sp_k", "Symmetry point (σ above sky)", -3.0, 10.0, 0.8, decimals=2,
              tip="GHS symmetry point, in units of the first-stage sky noise above the sky"),
        Param("lp_k", "Shadow protection (σ below sky)", 0.0, 10.0, 1.5, decimals=2),
        Param("b", "Local intensity b", -2.0, 15.0, 3.2, decimals=2),
        Param("hp", "Highlight protection", 0.0, 1.0, 0.75),
        _bp(2.8),
    )
    overrides = {"color": "unlinked", "chroma": 0.7}
    sweep = (("target", (0.15, 0.20, 0.25)), ("sp_k", (0.0, 0.8, 3.0)))

    T1_SHARE = 0.6       # first-stage target at most this share of the final target
    _GRID = np.linspace(0.0, 8.0, 33)

    def _stage(self, ns, p, t1):
        """First-stage MTF to ``t1`` and the GHS anchors placed in its output."""
        m = cv.mtf_midtone_for(ns.median, t1)

        def s1(x):
            return cv.mtf(np.clip(np.asarray(x, np.float64), 0, 1), m)
        # first-stage sky noise: half the spread of ±1 σ through the MTF
        sig = 0.5 * (float(s1(ns.median + ns.madn)) - float(s1(max(ns.median - ns.madn, 0.0))))
        sp = float(np.clip(t1 + p["sp_k"] * sig, 1e-5, 0.95))
        lp = float(np.clip(t1 - p["lp_k"] * sig, 0.0, 0.85 * sp))
        hp = float(np.clip(max(p["hp"], sp + 0.15), sp, 1.0))
        b = p["b"]

        def sky_out(sf):            # sky output for an array of stretch factors
            return cv.ghs_point(t1, np.expm1(sf), b, sp, lp, hp)
        return m, s1, (sp, lp, hp), sky_out

    def curve(self, ns, p, r):
        b, target = p["b"], p["target"]
        grid = self._GRID
        if p["sf"] is not None:
            t1 = p["t1"]
            m, s1, (sp, lp, hp), _ = self._stage(ns, p, t1)
            sf = p["sf"]
        else:
            # The GHS stage can only lift the sky by a limited factor (less on noisy
            # data), so the first stage stays below the target and is raised when
            # the target is still out of reach.
            t1 = min(p["t1"], self.T1_SHARE * target)
            m, s1, (sp, lp, hp), f = self._stage(ns, p, t1)
            vals = f(grid)
            if vals.max() < target:
                lo, hi = t1, min(target, 0.95)
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    if self._stage(ns, p, mid)[3](grid).max() >= target:
                        hi = mid
                    else:
                        lo = mid
                t1 = hi
                m, s1, (sp, lp, hp), f = self._stage(ns, p, t1)
                vals = f(grid)
            # with SP above the sky, the sky output rises with D, peaks, then falls (the
            # curve steepens around SP and pushes what is below it down): solve on the
            # rising branch
            top = int(np.argmax(vals))
            above = np.nonzero(vals[: top + 1] >= target)[0]
            if above.size == 0:
                sf = float(grid[top])
            elif above[0] == 0:
                sf = 0.0
            else:
                k = int(above[0])
                fine = np.linspace(grid[k - 1], grid[k], 257)
                fv = f(fine)
                j = max(1, int(np.searchsorted(fv, target)))
                j = min(j, len(fine) - 1)
                t = (target - fv[j - 1]) / max(fv[j] - fv[j - 1], 1e-15)
                sf = float(fine[j - 1] + np.clip(t, 0, 1) * (fine[j] - fine[j - 1]))
        D = math.expm1(sf)
        r.update(sf=sf, t1_used=t1, midtone=m, sp=sp)
        return lambda x: cv.ghs(s1(x), D, b, sp, lp, hp)


class Arcsinh(Stretch):
    key, name, short = "asinh", "Arcsinh", "Asinh"
    description = "asinh(βx)/asinh(β); colour preserving in luminance mode (Lupton 2004 / Siril)."
    params = (
        Param("beta", "Stretch β", 1.0, 1e6, None, auto=True, log=True, decimals=1),
        _target(0.18),
        *_bright(),
        _bp(2.8),
    )
    overrides = {"color": "luminance"}
    sweep = (("target", (0.12, 0.18, 0.25)), ("hi", (0.0, 0.75, 0.9)))

    def curve(self, ns, p, r):
        def inv(u, lb):
            b = 10 ** lb
            return math.sinh(u * math.asinh(b)) / b
        fixed = None if p["beta"] is None else math.log10(p["beta"])
        lb, w = cv.two_point(lambda x, lb: cv.asinh_stretch(x, 10 ** lb), inv, ns.median,
                             cv.bright_anchor(ns, p["hi_pct"]), p["target"], p["hi"],
                             -2.0, 7.0, fixed)
        beta = 10 ** lb
        r.update(beta=beta, white_point=w)
        return _finish_two_point(lambda x: cv.asinh_stretch(x, beta), w, p["hi"])


class Arcsinh2Point(Stretch):
    key, name, short = "asinh2", "Arcsinh 2-point", "Asinh2"
    description = ("Arcsinh whose β and white point are solved so the sky hits one target "
                   "and a bright percentile hits another (idea: SmartStretch 'Two-Point').")
    params = (
        Param("beta", "Stretch β", 1.0, 1e6, None, auto=True, log=True, decimals=1),
        Param("sky", "Sky target", 0.02, 0.4, 0.16),
        Param("hi", "Bright target", 0.2, 0.95, 0.59),
        Param("hi_pct", "Bright percentile", 90.0, 99.999, 99.0, decimals=3),
        _bp(2.8),
    )
    overrides = {"color": "luminance"}
    sweep = (("sky", (0.10, 0.16, 0.20)), ("hi", (0.45, 0.59, 0.75)))

    def curve(self, ns, p, r):
        ph = max(ns.pct(p["hi_pct"]), ns.median * 1.01, 1e-6)
        sky, hi = ns.median, p["hi"]

        def white(beta):
            return beta * ph / math.sinh(hi * math.asinh(beta))

        def ysky(lb):
            beta = 10 ** lb
            return math.asinh(beta * sky / white(beta)) / math.asinh(beta)

        if p["beta"] is None:
            beta = 10 ** cv.solve_increasing(ysky, p["sky"], -3.0, 8.0)
        else:
            beta = p["beta"]
        w = white(beta)
        r.update(beta=beta, white_point=w)
        knee = 0.8

        def f(x):   # arcsinh, then a C1 soft shoulder instead of a hard white clip
            u = np.arcsinh(beta * np.asarray(x, np.float64) / w) / math.asinh(beta)
            sh = knee + (1 - knee) * -np.expm1(-(u - knee) / (1 - knee))
            return np.where(u > knee, sh, u)
        return f


class Statistical(Stretch):
    key, name, short = "stat", "Statistical Stretch", "Stat"
    description = ("Seti Astro / Siril Statistical Stretch: lower-half MAD black point, "
                   "single MTF to a target median, optional curves boost.")
    params = (
        _target(0.25),
        _bp(5.0),
        Param("boost", "Curves boost", 0.0, 0.6, 0.0),
    )
    sweep = (("target", (0.15, 0.20, 0.25)), ("boost", (0.0, 0.2, 0.4)))

    def black_point(self, cs, p):
        return bp_sigma(cs, p["bp_sigma"], lower=True)

    def curve(self, ns, p, r):
        t = p["target"]
        m = cv.mtf_midtone_for(ns.median, t)
        r["midtone"] = m
        cb = p["boost"]
        if cb <= 0:
            return lambda x: cv.mtf(x, m)
        p3, p4 = 0.25 * (1 - t) + t, 0.75 * (1 - t) + t
        boost = cv.pchip([0, 0.5 * t, t, p3, p4, 1],
                         [0, 0.5 * t, t, p3 ** (1 - cb), p4 ** (1 - cb * 0.5), 1])
        return lambda x: boost(cv.mtf(x, m))


class HyperMetric(Stretch):
    key, name, short = "hms", "HyperMetric (VeraLux-style)", "HMS"
    description = ("VeraLux-style HyperMetric stretch: asinh(Dx+b) on a percentile-anchored "
                   "luminance, D solved for the target, highlights converge to white.")
    params = (
        Param("logd", "log₁₀ D", 0.0, 7.0, None, auto=True, decimals=3),
        _target(0.18),
        Param("b", "Protect b", 0.0, 15.0, 6.0, decimals=2),
        *_bright(),
        Param("anchor", "Anchor percentile", 0.0, 5.0, 0.5, decimals=2),
    )
    overrides = {"color": "luminance", "white": 3.5}
    sweep = (("target", (0.12, 0.18, 0.25)), ("b", (2.0, 6.0, 12.0)))

    def black_point(self, cs, p):
        # margin in units of the sky noise: a fixed raw offset lands many sigma
        # below the sky on clean (denoised) data and leaves the sky flat
        return max(cs.pct(p["anchor"]) - cs.lower_madn, 0.0)

    def curve(self, ns, p, r):
        b = p["b"]
        a0 = math.asinh(b)

        def inv(u, ld):
            D = 10 ** ld
            return (math.sinh(u * (math.asinh(D + b) - a0) + a0) - b) / D
        ld, w = cv.two_point(lambda x, ld: cv.hypermetric(x, 10 ** ld, b), inv, ns.median,
                             cv.bright_anchor(ns, p["hi_pct"]), p["target"], p["hi"],
                             0.0, 7.0, p["logd"])
        r.update(logd=ld, white_point=w)
        D = 10 ** ld
        return _finish_two_point(lambda x: cv.hypermetric(x, D, b), w, p["hi"])


class Log(Stretch):
    key, name, short = "log", "Logarithmic", "Log"
    description = "ln(1+ax)/ln(1+a), a solved for the target background."
    params = (
        Param("a", "Strength a", 1.0, 1e8, None, auto=True, log=True, decimals=1),
        _target(0.18),
        *_bright(),
        _bp(2.8),
    )
    sweep = (("target", (0.12, 0.18, 0.25)), ("hi", (0.0, 0.75, 0.9)))

    def curve(self, ns, p, r):
        def inv(u, la):
            a = 10 ** la
            return math.expm1(u * math.log1p(a)) / a
        fixed = None if p["a"] is None else math.log10(p["a"])
        la, w = cv.two_point(lambda x, la: cv.log_stretch(x, 10 ** la), inv, ns.median,
                             cv.bright_anchor(ns, p["hi_pct"]), p["target"], p["hi"],
                             -2.0, 9.0, fixed)
        a = 10 ** la
        r.update(a=a, white_point=w)
        return _finish_two_point(lambda x: cv.log_stretch(x, a), w, p["hi"])


class RootRNC(Stretch):
    key, name, short = "rnc", "Root (RNC-style)", "Root"
    description = ("Root stretch with sky re-zeroing after every pass, in the spirit of "
                   "Roger Clark's rnc-color-stretch. Colour preserving in luminance mode.")
    params = (
        Param("root", "Root power", 1.0, 12.0, 5.0, decimals=2),
        Param("passes", "Passes", 1, 3, 1, kind="int"),
        Param("sky", "Sky level out", 0.02, 0.4, 0.16),
        *_bright(),
        _bp(3.0),
    )
    overrides = {"color": "luminance"}
    sweep = (("root", (3.0, 5.0, 8.0)), ("hi", (0.0, 0.75, 0.9)))

    def curve(self, ns, p, r):
        sky = ns.median
        rp, n, so, hi = p["root"], int(p["passes"]), p["sky"], p["hi"]

        def make(w):
            # root passes re-zero the sky onto `so` when they can; a weak root
            # cannot lift the sky that far, so a final MTF puts it on target
            ys = float(cv.rnc_root(np.array([sky / w]), sky / w, rp, n, so)[0])
            m = cv.mtf_midtone_for(ys, so) if ys < so - 1e-6 else None

            def f(x):
                y = cv.rnc_root(np.asarray(x, np.float64) / w, sky / w, rp, n, so)
                if m is not None:
                    y = cv.mtf(y, m)
                return cv.shoulder(y) if hi > 0 else np.minimum(y, 1.0)
            return f

        w = 1.0
        if hi > 0:
            ph = cv.bright_anchor(ns, p["hi_pct"])
            tmax = -math.log10(max(sky * 1.05, 1e-12))
            t = cv.solve_increasing(lambda t: float(make(10 ** -t)(np.array([ph]))[0]),
                                    hi, 0.0, tmax)
            w = 10 ** -t
        r["white_point"] = w
        return make(w)


class MaskedStretch(Stretch):
    key, name, short = "masked", "Masked Stretch", "Masked"
    description = ("Many small MTF steps, each masked by the image itself: stars barely bloat, "
                   "faint signal is lifted (PixInsight MaskedStretch idea).")
    params = (
        _target(0.18),
        Param("iterations", "Iterations", 5, 300, 100, kind="int"),
        _bp(2.8),
    )
    sweep = (("target", (0.12, 0.18, 0.24)), ("iterations", (30, 100, 250)))

    def curve(self, ns, p, r):
        n = int(p["iterations"])
        m = cv.masked_midtone_for(ns.median, p["target"], n)
        r["midtone"] = m
        return lambda x: cv.masked_stretch(x, m, n)


class CLHE(Stretch):
    key, name, short = "clhe", "Contrast-limited equalization", "CLHE"
    description = ("STF-style base stretch, then a global contrast-limited histogram "
                   "equalization blended in: spreads tones where the image has them.")
    params = (
        _target(0.18),
        Param("clip", "Clip limit", 1.0, 20.0, 3.0, decimals=2),
        Param("amount", "Amount", 0.0, 1.0, 0.45),
        _bp(2.8),
    )
    sweep = (("clip", (1.5, 3.0, 6.0)), ("amount", (0.25, 0.45, 0.8)))

    def curve(self, ns, p, r):
        m = cv.mtf_midtone_for(ns.median, p["target"])
        s = ns.sorted()
        s = s[:: max(1, len(s) // 400_000)]
        xs, ys = cv.clipped_equalization(cv.mtf(s, m), p["clip"])
        a = p["amount"]

        def eq(x):
            base = cv.mtf(x, m)
            return (1 - a) * base + a * np.interp(base, xs, ys)
        # equalization moves the sky; a final MTF puts it back on the target
        m2 = cv.mtf_midtone_for(float(eq(np.array([ns.median]))[0]), p["target"])
        r["midtone"] = m
        return lambda x: cv.mtf(eq(x), m2)


class HistogramTarget(Stretch):
    key, name, short = "histtarget", "Histogram Target (OT)", "HistT"
    description = ("Optimal-transport style: maps the image histogram onto a target shape - "
                   "Gaussian sky at the target with width s (directly sets visible noise) "
                   "plus an exponential bright tail.")
    params = (
        _target(0.15),
        Param("width", "Sky width s (noise)", 0.003, 0.1, 0.03, log=True, decimals=4),
        Param("tail", "Tail scale λ", 0.02, 1.0, 0.25, decimals=3),
        Param("bgfrac", "Sky fraction", 0.2, 0.995, None, auto=True, decimals=3),
        _bp(3.0),
    )
    overrides = {"color": "luminance"}
    sweep = (("width", (0.015, 0.03, 0.05)), ("tail", (0.12, 0.25, 0.5)))

    def curve(self, ns, p, r):
        s = ns.sorted()
        n = len(s)
        if p["bgfrac"] is None:
            # sky = pixels within the sky noise (lower-half MAD: nebulosity and
            # dust inflate the full MAD and would otherwise be counted as sky)
            sg = ns.lower_madn
            lo = np.searchsorted(s, ns.median - 2 * sg)
            hi = np.searchsorted(s, ns.median + 2 * sg)
            w = float(np.clip((hi - lo) / n, 0.2, 0.995))
        else:
            w = p["bgfrac"]
        r["bgfrac"] = w
        yg, F = cv.target_cdf(p["target"], p["width"], p["tail"], w)
        step = max(1, n // 200_000)
        xs = s[::step].astype(np.float64)
        ps = (np.arange(len(xs)) * step + 0.5) / n
        xs, idx = np.unique(xs, return_index=True)
        ps = ps[idx]

        def f(x):
            pr = np.interp(x, xs, ps, left=0.0, right=1.0)
            return np.interp(pr, F, yg)
        return f


# ==========================================================================
REGISTRY: dict[str, Stretch] = {s.key: s for s in (
    STF(), Statistical(), GHS(), StatGHS(), HyperMetric(), Arcsinh(), Arcsinh2Point(),
    MaskedStretch(), RootRNC(), Log(), CLHE(), HistogramTarget(),
    HistogramTransform(), Linear(),
)}

DEFAULT_GALLERY: list[tuple[str, dict, str | None]] = [
    ("stf", {"target": 0.18}, "STF linked"),
    ("ghs", {"saturation": 1.3}, "GHS vivid"),
    ("stat", {}, None),
    ("statghs", {}, None),
    ("hms", {}, None),
    ("asinh", {}, None),
    ("asinh2", {}, None),
    ("masked", {}, None),
    ("rnc", {}, None),
    ("log", {}, None),
    ("clhe", {}, None),
    ("histtarget", {}, None),
]
