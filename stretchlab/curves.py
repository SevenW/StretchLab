# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Transfer-curve math.

Every curve maps normalized input x in [0, 1] (already black-point corrected)
to output y in [0, 1].  Functions accept numpy arrays (float64 recommended) and
are vectorized; they are evaluated on a few thousand knots only, then turned
into lookup tables by :mod:`stretchlab.engine`, so clarity beats speed here.

Implemented from published equations, no third-party code copied:

* MTF / HistogramTransformation - PixInsight documentation; Siril autostretch.
* Generalized Hyperbolic Stretch - D. Payne & M. Cranfield, ghsastro.co.uk.
* Arcsinh - Lupton et al. 2004 (PASP 116:133); Siril ``asinh``.
* HyperMetric - VeraLux HyperMetric Stretch equations (R. Paterniti).
* Masked stretch - iterative self-masked MTF as described for PixInsight.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def solve_increasing(f: Callable[[float], float], target: float, lo: float, hi: float,
                     iters: int = 64) -> float:
    """Bisection for p in [lo, hi] such that f(p) == target, f increasing."""
    flo, fhi = f(lo), f(hi)
    if not np.isfinite(flo) or target <= flo:
        return lo
    if not np.isfinite(fhi) or target >= fhi:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pchip(xk, yk) -> Callable[[np.ndarray], np.ndarray]:
    """Monotone piecewise-cubic Hermite interpolant (Fritsch-Carlson)."""
    xk = np.asarray(xk, dtype=np.float64)
    yk = np.asarray(yk, dtype=np.float64)
    h = np.diff(xk)
    d = np.diff(yk) / h
    m = np.zeros_like(yk)
    for i in range(1, len(xk) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]

    def f(x):
        x = np.clip(np.asarray(x, dtype=np.float64), xk[0], xk[-1])
        i = np.clip(np.searchsorted(xk, x) - 1, 0, len(xk) - 2)
        t = (x - xk[i]) / h[i]
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * yk[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
                + (-2 * t3 + 3 * t2) * yk[i + 1] + (t3 - t2) * h[i] * m[i + 1])

    return f


# --------------------------------------------------------------------------
# MTF (midtones transfer function)
# --------------------------------------------------------------------------


def mtf(x, m: float):
    """PixInsight/Siril midtones transfer function. MTF(m; m) = 0.5."""
    x = np.asarray(x, dtype=np.float64)
    m = min(max(float(m), 1e-12), 1 - 1e-12)
    return (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)


def mtf_midtone_for(xb: float, target: float) -> float:
    """Midtone balance m such that MTF(xb; m) == target."""
    xb = min(max(float(xb), 1e-12), 1 - 1e-9)
    t = min(max(float(target), 1e-6), 1 - 1e-6)
    return xb * (1 - t) / (xb * (1 - 2 * t) + t)


# --------------------------------------------------------------------------
# Generalized Hyperbolic Stretch
# --------------------------------------------------------------------------


def _ghs_T(u, D, b):
    if abs(b + 1) < 1e-6:          # logarithmic
        return np.log1p(D * u)
    if abs(b) < 1e-6:              # exponential
        return -np.expm1(-D * u)
    if b < 0:                      # integral
        return (1 - np.power(1 - b * D * u, (b + 1) / b)) / (D * (b + 1))
    return 1 - np.power(1 + b * D * u, -1.0 / b)   # hyperbolic / harmonic


def _ghs_dT(u, D, b):
    if abs(b + 1) < 1e-6:
        return D / (1 + D * u)
    if abs(b) < 1e-6:
        return D * np.exp(-D * u)
    if b < 0:
        return np.power(1 - b * D * u, 1.0 / b)
    return D * np.power(1 + b * D * u, -(1 + b) / b)


def ghs(x, D: float, b: float, SP: float = 0.0, LP: float = 0.0, HP: float = 1.0):
    """Generalized Hyperbolic Stretch (Payne & Cranfield).

    D  : stretch amount (D = exp(SF) - 1)
    b  : local intensity / curve family
    SP : symmetry point (highest contrast)
    LP : shadow protection, 0 <= LP <= SP (linear below LP)
    HP : highlight protection, SP <= HP <= 1 (linear above HP)
    """
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    if D < 1e-9:
        return x.copy()
    SP = min(max(SP, 0.0), 1.0)
    LP = min(max(LP, 0.0), SP)
    HP = min(max(HP, SP), 1.0)
    a2, s2 = -_ghs_T(SP - LP, D, b), _ghs_dT(SP - LP, D, b)   # value/slope at LP
    a3, s3 = _ghs_T(HP - SP, D, b), _ghs_dT(HP - SP, D, b)    # value/slope at HP
    y = np.empty_like(x)
    m1 = x < LP
    m2 = (x >= LP) & (x < SP)
    m3 = (x >= SP) & (x < HP)
    m4 = x >= HP
    y[m1] = s2 * (x[m1] - LP) + a2
    y[m2] = -_ghs_T(SP - x[m2], D, b)
    y[m3] = _ghs_T(x[m3] - SP, D, b)
    y[m4] = s3 * (x[m4] - HP) + a3
    y0 = s2 * (0.0 - LP) + a2
    y1 = s3 * (1.0 - HP) + a3
    return (y - y0) / (y1 - y0)


def ghs_point(x: float, D, b: float, SP: float = 0.0, LP: float = 0.0, HP: float = 1.0):
    """GHS output of one input value ``x`` for an array of stretch amounts ``D``
    (same curve as :func:`ghs`, vectorized over D for fast auto-solving)."""
    D = np.atleast_1d(np.asarray(D, np.float64))
    x = min(max(float(x), 0.0), 1.0)
    SP = min(max(SP, 0.0), 1.0)
    LP = min(max(LP, 0.0), SP)
    HP = min(max(HP, SP), 1.0)
    Dp = np.maximum(D, 1e-9)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a2, s2 = -_ghs_T(SP - LP, Dp, b), _ghs_dT(SP - LP, Dp, b)
        a3, s3 = _ghs_T(HP - SP, Dp, b), _ghs_dT(HP - SP, Dp, b)
        if x < LP:
            y = s2 * (x - LP) + a2
        elif x < SP:
            y = -_ghs_T(SP - x, Dp, b)
        elif x < HP:
            y = _ghs_T(x - SP, Dp, b)
        else:
            y = s3 * (x - HP) + a3
        y0 = s2 * (0.0 - LP) + a2
        y1 = s3 * (1.0 - HP) + a3
        out = (y - y0) / (y1 - y0)
    return np.where(D < 1e-9, x, out)


# --------------------------------------------------------------------------
# asinh family, log, power
# --------------------------------------------------------------------------


def asinh_stretch(x, beta: float):
    x = np.asarray(x, dtype=np.float64)
    if beta < 1e-6:
        return x.copy()
    return np.arcsinh(beta * x) / math.asinh(beta)


def hypermetric(x, D: float, b: float):
    """VeraLux-style HyperMetric: (asinh(Dx+b) - asinh(b)) / (asinh(D+b) - asinh(b))."""
    x = np.asarray(x, dtype=np.float64)
    if D < 1e-9:
        return x.copy()
    a0 = math.asinh(b)
    return (np.arcsinh(D * x + b) - a0) / (math.asinh(D + b) - a0)


def log_stretch(x, a: float):
    x = np.asarray(x, dtype=np.float64)
    if a < 1e-9:
        return x.copy()
    return np.log1p(a * x) / math.log1p(a)


def rnc_root(x, sky: float, rootpower: float, passes: int, sky_out: float):
    """Root stretch in the spirit of Roger N. Clark's rnc-color-stretch.

    Each pass applies y = x^(1/r) and then linearly re-zeroes the sky so it
    lands on ``sky_out`` (1 stays 1).  Inputs above 1 (a white point below the
    data maximum) are not clipped here; the caller rolls them off.
    """
    y = np.asarray(x, dtype=np.float64)
    s = float(sky)
    for _ in range(max(1, int(passes))):
        y = np.power(np.maximum(y, 0), 1.0 / rootpower)
        s = s ** (1.0 / rootpower)
        a = (s - sky_out) / (1 - sky_out)
        if a > 0:
            y = np.maximum((y - a) / (1 - a), 0)
            s = sky_out
    return y


# --------------------------------------------------------------------------
# two-point solving (sky target + bright target)
# --------------------------------------------------------------------------

KNEE = 0.8      # start of the soft highlight shoulder


def shoulder(u, knee: float = KNEE):
    """Identity below ``knee``, then a C1 exponential roll-off towards 1."""
    u = np.asarray(u, dtype=np.float64)
    sh = knee + (1 - knee) * -np.expm1(-(u - knee) / (1 - knee))
    return np.where(u > knee, sh, u)


def shoulder_inv(y: float, knee: float = KNEE) -> float:
    if y <= knee:
        return y
    y = min(y, 1 - 1e-9)
    return knee - (1 - knee) * math.log1p(-(y - knee) / (1 - knee))


def bright_anchor(ns, pct: float) -> float:
    """Normalized input level of the bright anchor percentile, kept well clear of
    the sky so near-empty fields are not over-stretched to reach it."""
    return max(ns.pct(pct), ns.median + 50.0 * ns.madn, 1.5 * ns.median, 1e-6)


def two_point(fam, inv, sky: float, bright: float, t_sky: float, t_hi: float,
              lo: float, hi: float, fixed: float | None = None):
    """Solve a one-parameter curve family plus a white point w.

    ``fam(x, t)`` is the curve (increasing in x, sky output increasing in t),
    ``inv(u, t)`` its inverse in x.  The output curve is
    ``shoulder(fam(x / w, t))``; w is chosen so ``bright`` lands on ``t_hi`` and
    t so ``sky`` lands on ``t_sky``.  w never exceeds 1 (the white end is never
    darkened); ``t_hi <= 0`` disables the bright target (w = 1).
    Returns (t, w).
    """
    if t_hi <= 0:
        w_of = lambda t: 1.0
    else:
        u_hi = shoulder_inv(t_hi)
        w_of = lambda t: min(1.0, bright / max(float(inv(u_hi, t)), 1e-300))
    if fixed is not None:
        return fixed, w_of(fixed)
    t = solve_increasing(lambda t: float(fam(sky / w_of(t), t)), t_sky, lo, hi)
    return t, w_of(t)


# --------------------------------------------------------------------------
# masked stretch (iterative, self-masked MTF)
# --------------------------------------------------------------------------


def masked_stretch(x, m: float, iterations: int):
    """x <- x*x + (1-x)*MTF(x; m), repeated: bright pixels mask themselves."""
    y = np.array(x, dtype=np.float64, copy=True)
    for _ in range(int(iterations)):
        y = y * y + (1 - y) * mtf(y, m)
    return y


def masked_midtone_for(xb: float, target: float, iterations: int) -> float:
    """Constant per-step midtone m so that ``iterations`` steps send xb to target."""
    xb_arr = np.array([xb], dtype=np.float64)

    def f(logm):   # increasing in -log m  ->  use g(t) = value at m = 10**(-t)
        return float(masked_stretch(xb_arr, 10 ** (-logm), iterations)[0])

    t = solve_increasing(f, target, 0.3, 9.0, iters=48)
    return 10 ** (-t)


# --------------------------------------------------------------------------
# histogram based
# --------------------------------------------------------------------------


def clipped_equalization(values: np.ndarray, clip: float, nbins: int = 1024):
    """Global contrast-limited histogram equalization mapping (xs, ys) on [0,1]."""
    hist, edges = np.histogram(values, bins=nbins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    limit = max(clip, 1.0) * hist.sum() / nbins
    excess = np.maximum(hist - limit, 0).sum()
    hist = np.minimum(hist, limit) + excess / nbins
    cdf = np.concatenate([[0.0], np.cumsum(hist)])
    cdf /= cdf[-1]
    return edges, cdf


def target_cdf(t: float, s: float, lam: float, w: float, n: int = 8192):
    """CDF of a target output histogram: Gaussian sky at t (width s) mixed with an
    exponential bright tail (scale lam) starting at t.  Returns (y, F)."""
    y = np.linspace(0.0, 1.0, n)
    z0 = (0.0 - t) / (s * math.sqrt(2))
    z1 = (1.0 - t) / (s * math.sqrt(2))
    erf = np.vectorize(math.erf)
    g = (erf((y - t) / (s * math.sqrt(2))) - math.erf(z0)) / (math.erf(z1) - math.erf(z0))
    tail = np.where(y > t, -np.expm1(-(y - t) / lam) / -math.expm1(-(1 - t) / lam), 0.0)
    F = w * g + (1 - w) * tail
    F += np.linspace(0, 1e-9, n)          # strictly increasing for inversion
    F = (F - F[0]) / (F[-1] - F[0])
    return y, F
