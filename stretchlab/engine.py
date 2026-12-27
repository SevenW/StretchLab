# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Stretch engine: curve -> lookup tables -> pixels.

Why it is fast
--------------
Every stretch is (black point) ∘ (1-D curve) ∘ (finishing curve), optionally
applied to luminance with colour ratios kept.  So instead of evaluating
transcendental functions per pixel we

1. evaluate the curve on ~8 k knots (dense near 0, where the sky lives),
2. interpolate that onto a 2^18 (preview) or 2^20 (export) entry table,
3. apply per pixel with a single table gather - fused with the finishing
   curve straight into uint8 for display.

Preparing a variant costs a few ms; applying it to a screen-sized crop costs
a few ms more.  Viewports only ever stretch the pixels they show.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .stats import ImageStats
from .stretches import REGISTRY, Stretch

N_PREVIEW = 1 << 18
N_EXPORT = 1 << 20
N_OUT_PREVIEW = 1 << 14
N_OUT_EXPORT = 1 << 20

WEIGHTS = {"rec709": (0.2126, 0.7152, 0.0722), "even": (1 / 3, 1 / 3, 1 / 3)}

_KNOTS = np.linspace(0.0, 1.0, 8193) ** 3           # dense near 0

import threading as _th
_WARM_LOCK = _th.Lock()
_POOL = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4)),
                           thread_name_prefix="stretchlab-band")

# --------------------------------------------------------------------------
# optional numba kernels
# --------------------------------------------------------------------------
try:  # pragma: no cover - availability depends on the environment
    if os.environ.get("STRETCHLAB_NO_NUMBA"):
        raise ImportError
    from numba import njit

    @njit(nogil=True, cache=True, fastmath=True)
    def _k_fused(src, luts, out):
        C, h, w = src.shape
        K = luts.shape[0]
        n1 = luts.shape[1] - 1
        for c in range(C):
            k = c if K > 1 else 0
            for y in range(h):
                for x in range(w):
                    v = src[c, y, x] * n1 + 0.5
                    i = int(v) if v > 0.0 else 0
                    if i > n1:
                        i = n1
                    out[y, x, c] = luts[k, i]

    @njit(nogil=True, cache=True, fastmath=True)
    def _k_general(src, lum_mode, tables, bp, inv, wts, white, sat, chroma, cmask, fin, out):
        C, h, w = src.shape
        K = tables.shape[0]
        n1 = tables.shape[1] - 1
        m1 = fin.shape[0] - 1
        c1 = cmask.shape[0] - 1
        yv = np.empty(3)
        xv = np.empty(3)
        for yy in range(h):
            for xx in range(w):
                if lum_mode:
                    L = 0.0
                    for c in range(C):
                        v = (src[c, yy, xx] - bp[c]) * inv[c]
                        if v < 0.0:
                            v = 0.0
                        xv[c] = v
                        yv[c] = v
                        L += wts[c] * v
                    q = L * n1                        # interpolated: T(L)/L is
                    if q <= 0.0:                      # ill-conditioned near black
                        Ly = tables[0, 0]
                    elif q >= n1:
                        Ly = tables[0, n1]
                    else:
                        i = int(q)
                        fr = q - i
                        Ly = tables[0, i] + fr * (tables[0, i + 1] - tables[0, i])
                    if L > 1e-9:
                        g = Ly / L
                        for c in range(C):
                            yv[c] *= g
                    else:
                        for c in range(C):
                            yv[c] = Ly
                    if white > 0.0:
                        kk = Ly ** white
                        for c in range(C):
                            yv[c] = yv[c] * (1.0 - kk) + Ly * kk
                    # rgbblend (Siril): blend toward the per-channel stretch just
                    # enough that no channel exceeds 1 - keeps hue, avoids clipping
                    mx = yv[0]
                    for c in range(1, C):
                        if yv[c] > mx:
                            mx = yv[c]
                    if mx > 1.0:
                        kb = 1.0
                        for c in range(C):
                            q = xv[c] * n1 + 0.5
                            i = int(q) if q > 0.0 else 0
                            if i > n1:
                                i = n1
                            xv[c] = tables[0, i]          # independent stretch
                            if yv[c] > 1.0:
                                den = yv[c] - xv[c]
                                if den > 1e-9:
                                    t = (1.0 - xv[c]) / den
                                    if t < kb:
                                        kb = t
                        if kb < 0.0:
                            kb = 0.0
                        for c in range(C):
                            v = kb * yv[c] + (1.0 - kb) * xv[c]
                            yv[c] = 1.0 if v > 1.0 else v
                else:
                    for c in range(C):
                        q = src[c, yy, xx] * n1 + 0.5
                        i = int(q) if q > 0.0 else 0
                        if i > n1:
                            i = n1
                        yv[c] = tables[c if K > 1 else 0, i]
                if sat != 1.0 and C == 3:
                    Lo = wts[0] * yv[0] + wts[1] * yv[1] + wts[2] * yv[2]
                    for c in range(3):
                        v = Lo + sat * (yv[c] - Lo)
                        yv[c] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
                if chroma > 0.0 and C == 3:
                    # signal colour boost: gain from the output luminance (0 on the
                    # sky), limited so no channel leaves [0, 1] - hue and L are kept
                    Lo = wts[0] * yv[0] + wts[1] * yv[1] + wts[2] * yv[2]
                    q = Lo * c1
                    if q <= 0.0:
                        mk = cmask[0]
                    elif q >= c1:
                        mk = cmask[c1]
                    else:
                        i = int(q)
                        mk = cmask[i] + (q - i) * (cmask[i + 1] - cmask[i])
                    g = 1.0 + chroma * mk
                    for c in range(3):
                        d = yv[c] - Lo
                        if d > 1e-7:
                            lim = (1.0 - Lo) / d
                            if lim < g:
                                g = lim
                        elif d < -1e-7:
                            lim = Lo / -d
                            if lim < g:
                                g = lim
                    if g > 1.0:
                        for c in range(3):
                            yv[c] = Lo + g * (yv[c] - Lo)
                for c in range(C):
                    q = yv[c] * m1 + 0.5
                    i = int(q) if q > 0.0 else 0
                    if i > m1:
                        i = m1
                    out[yy, xx, c] = fin[i]

    @njit(nogil=True, cache=True, fastmath=True)
    def _k_area(src, y0, y1, wy0, wy1, x0, x1, wx0, wx1, norm, r0, r1, out):
        """Exact box filter, separable: output rows r0..r1 of an area-average resample.
        Each footprint is a run of whole pixels plus a partial first and last one."""
        C = src.shape[2]
        W = out.shape[1]
        a0, a1 = y0[r0], y1[r1 - 1]
        tmp = np.empty((a1 - a0, W, C), np.float32)       # rows a0..a1, columns resampled
        for iy in range(a0, a1):
            row = src[iy]
            t = tmp[iy - a0]
            for ox in range(W):
                p, q = x0[ox], x1[ox]
                for c in range(C):
                    if q - p == 1:
                        v = wx0[ox] * row[p, c]
                    else:
                        v = wx0[ox] * row[p, c] + wx1[ox] * row[q - 1, c]
                        for ix in range(p + 1, q - 1):
                            v += row[ix, c]
                    t[ox, c] = v
        for oy in range(r0, r1):
            a, b = y0[oy] - a0, y1[oy] - a0
            for ox in range(W):
                for c in range(C):
                    if b - a == 1:
                        v = wy0[oy] * tmp[a, ox, c]
                    else:
                        v = wy0[oy] * tmp[a, ox, c] + wy1[oy] * tmp[b - 1, ox, c]
                        for iy in range(a + 1, b - 1):
                            v += tmp[iy, ox, c]
                    v = v * norm + 0.5
                    out[oy, ox, c] = 255 if v >= 255.0 else (0 if v < 0.0 else int(v))

    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False


def warmup() -> None:
    """Compile the numba kernels once for generic strided ('A' layout) arrays and
    freeze them, so contiguous and strided inputs share one machine-code version
    (cached on disk after the first run)."""
    if not HAVE_NUMBA:
        return
    from numba import types as nt
    f3, u3 = nt.Array(nt.float32, 3, "A"), nt.Array(nt.uint8, 3, "A")
    f2, u2 = nt.Array(nt.float32, 2, "A"), nt.Array(nt.uint8, 2, "A")
    f1, u1 = nt.Array(nt.float32, 1, "A"), nt.Array(nt.uint8, 1, "A")
    with _WARM_LOCK:
        if getattr(warmup, "done", False):
            return
        _k_fused.compile((f3, u2, u3))
        for fin, out in ((u1, u3), (f1, f3)):
            _k_general.compile((f3, nt.boolean, f2, f1, f1, f1, nt.float64, nt.float64,
                                nt.float64, f1, fin, out))
        i1, d1 = nt.Array(nt.int64, 1, "A"), nt.Array(nt.float64, 1, "A")
        _k_area.compile((u3, i1, i1, d1, d1, i1, i1, d1, d1, nt.float64, nt.int64, nt.int64, u3))
        _k_fused.disable_compile()
        _k_general.disable_compile()
        _k_area.disable_compile()
        warmup.done = True


# --------------------------------------------------------------------------
# signal colour boost
# --------------------------------------------------------------------------

CHROMA_N = 1024
_NO_MASK = np.zeros(2, np.float32)
CHROMA_SIGMA = 1.5        # boost starts this many output sky-noise σ above the sky ...
CHROMA_RAMP = 0.18        # ... and reaches full strength this far above that
CHROMA_KNEE = 0.78        # highlights above this get less boost ...
CHROMA_TAPER = 0.65       # ... down to (1 - this) at white


def chroma_mask(sky: float, sigma: float, n: int = CHROMA_N) -> np.ndarray:
    """Weight of the signal colour boost as a function of output luminance.

    Zero up to the sky plus 1.5 σ (background noise stays grey), a ramp over the
    faint signal, and a taper in the highlights. Same shape as the chroma boost of
    the side-by-side viewer (see docs/SIDEBYSIDE.md)."""
    L = np.linspace(0.0, 1.0, n)
    m = np.clip((L - (sky + CHROMA_SIGMA * sigma)) / CHROMA_RAMP, 0, 1) ** 1.2
    m *= 1 - CHROMA_TAPER * np.clip((L - CHROMA_KNEE) / (1 - CHROMA_KNEE), 0, 1)
    return m.astype(np.float32)


def _output_sky(stats: ImageStats, kind: str, tables: np.ndarray, bp, w) -> tuple[float, float]:
    """Output luminance of the sky and of its noise (half the spread of ±1 σ),
    read straight from the tables (before finishing)."""
    n1 = tables.shape[1] - 1

    def at(t, x):
        q = min(max(float(x), 0.0), 1.0) * n1
        i = min(int(q), n1 - 1)
        return float(t[i] + (q - i) * (t[i + 1] - t[i]))

    wn = np.asarray(w, np.float64) / max(float(np.sum(w)), 1e-12)
    if kind == "lum":
        ns = stats.luminance(list(bp), tuple(w))
        t = tables[0]
        return at(t, ns.median), 0.5 * (at(t, ns.median + ns.madn) - at(t, ns.median - ns.madn))
    sky = sig = 0.0
    for c, cs in enumerate(stats.channels):
        t = tables[c if tables.shape[0] > 1 else 0]
        sky += wn[c] * at(t, cs.median)
        sig += wn[c] * 0.5 * (at(t, cs.median + cs.madn) - at(t, cs.median - cs.madn))
    return sky, sig


# --------------------------------------------------------------------------
# prepared variant
# --------------------------------------------------------------------------


@dataclass
class Prepared:
    stretch_key: str
    mode: str                  # "channel" | "lum"
    nch: int
    bp: np.ndarray             # (C,) raw-domain black points
    inv: np.ndarray            # (C,) 1/(1-bp)
    weights: np.ndarray        # (3,)
    white: float
    saturation: float
    tables: np.ndarray         # (K, N) float32: raw-domain (channel) or normalized (lum)
    fin_u8: np.ndarray         # finishing table -> uint8
    fin_f: np.ndarray          # finishing table -> float32
    fused: np.ndarray | None   # (K, N) uint8 raw-domain display tables (fast path)
    resolved: dict = field(default_factory=dict)
    prep_ms: float = 0.0
    chroma: float = 0.0        # signal colour boost amount (0 = off)
    cmask: np.ndarray = field(default_factory=lambda: _NO_MASK)   # boost weight vs output L

    @property
    def fast(self) -> bool:
        return self.fused is not None


def finish_curve(y: np.ndarray, contrast: float, black: float) -> np.ndarray:
    y = np.asarray(y, np.float64)
    if black > 0:
        y = np.clip((y - black) / (1 - black), 0, 1)
    if contrast != 0:
        k = 0.95 * float(np.clip(contrast, -1, 1))
        y = y - k * np.sin(2 * np.pi * y) / (2 * np.pi)
    return np.clip(y, 0, 1)


def _merge_resolved(rs: list[dict]) -> dict:
    out: dict = {}
    for key in rs[0]:
        vals = [r[key] for r in rs if key in r]
        out[key] = float(np.mean(vals))
    return out


def prepare(stats: ImageStats, stretch_key: str, params: dict, n: int = N_PREVIEW,
            n_out: int = N_OUT_PREVIEW) -> Prepared:
    t0 = time.perf_counter()
    st: Stretch = REGISTRY[stretch_key]
    p = st.defaults()
    p.update({k: v for k, v in params.items()})
    C = stats.nch
    mode = p["color"] if C == 3 else "linked"
    w = np.asarray(WEIGHTS.get(p["weights"], WEIGHTS["rec709"]), np.float64)
    if C == 1:
        w = np.ones(1)

    bps = [st.black_point(stats.channels[c], p) for c in range(C)]
    if mode == "unlinked" or p["neutral"]:
        bp = list(bps)
    elif mode == "linked":
        bp = [float(np.mean(bps))] * C
    else:   # luminance: common black point that clips no channel
        bp = [float(min(bps))] * C
    bp_a = np.asarray(bp, np.float64)
    inv_a = 1.0 / np.maximum(1.0 - bp_a, 1e-9)
    grid = np.linspace(0.0, 1.0, n)

    resolved: list[dict] = []
    if mode == "luminance":
        r: dict = {}
        fn = st.curve(stats.luminance(bp, tuple(w)), p, r)
        resolved.append(r)
        tables = np.interp(grid, _KNOTS, fn(_KNOTS))[None]
        kind = "lum"
    else:
        if mode == "unlinked":
            ys = []
            for c in range(C):
                r = {}
                ys.append(st.curve(stats.channel(c, bp[c]), p, r)(_KNOTS))
                resolved.append(r)
        else:
            r = {}
            ns = stats.linked(bp) if C > 1 else stats.channel(0, bp[0])
            y = st.curve(ns, p, r)(_KNOTS)
            resolved.append(r)
            ys = [y] * (C if p["neutral"] else 1)
        tables = np.stack([np.interp(np.clip((grid - bp_a[c]) * inv_a[c], 0, 1), _KNOTS, ys[c])
                           for c in range(len(ys))])
        kind = "channel"
    tables = np.clip(tables, 0, 1).astype(np.float32)

    og = np.linspace(0.0, 1.0, n_out)
    fin = finish_curve(og, p["contrast"], p["black"])
    fin_u8 = np.clip(fin * 255.0 + 0.5, 0, 255).astype(np.uint8)
    fin_f = fin.astype(np.float32)
    sat = float(p["saturation"]) if C == 3 else 1.0
    chroma = max(float(p.get("chroma", 0.0) or 0.0), 0.0) if C == 3 else 0.0
    fused = None
    if kind == "channel" and sat == 1.0 and chroma == 0.0:
        fused = fin_u8[np.clip((tables * (n_out - 1) + 0.5).astype(np.int64), 0, n_out - 1)]

    res = _merge_resolved(resolved) if resolved and resolved[0] else {}
    res["bp"] = float(np.mean(bp_a))
    cmask = _NO_MASK
    if chroma > 0.0:
        sky, sig = _output_sky(stats, kind, tables, bp, w)
        cmask = chroma_mask(sky, sig)
        res["chroma_from"] = sky + CHROMA_SIGMA * sig
    return Prepared(stretch_key=stretch_key, mode=kind, nch=C, bp=bp_a.astype(np.float32),
                    inv=inv_a.astype(np.float32), weights=np.resize(w, 3).astype(np.float32),
                    white=float(p["white"]) if kind == "lum" else 0.0, saturation=sat,
                    tables=tables, fin_u8=fin_u8, fin_f=fin_f, fused=fused,
                    resolved=res, prep_ms=(time.perf_counter() - t0) * 1e3,
                    chroma=chroma, cmask=cmask)


# --------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------


def _q(x: np.ndarray, n1: int) -> np.ndarray:
    t = x * np.float32(n1)
    t += np.float32(0.5)
    np.clip(t, 0, n1, out=t)
    return t.astype(np.int32)


def _lerp(table: np.ndarray, x: np.ndarray, n1: int) -> np.ndarray:
    q = np.clip(x.astype(np.float64) * n1, 0, n1)
    i = np.minimum(q.astype(np.int64), n1 - 1)
    fr = q - i
    return (table[i] + fr * (table[i + 1] - table[i])).astype(np.float32)


def _numpy_apply(src: np.ndarray, prep: Prepared, fin: np.ndarray) -> np.ndarray:
    C = src.shape[0]
    n1 = prep.tables.shape[1] - 1
    m1 = fin.shape[0] - 1
    if prep.fast and fin.dtype == np.uint8:
        out = np.empty(src.shape[1:] + (C,), np.uint8)
        for c in range(C):
            out[..., c] = prep.fused[c if prep.fused.shape[0] > 1 else 0][_q(src[c], n1)]
        return out
    if prep.mode == "lum":
        bp = prep.bp[:C, None, None]
        xb = np.maximum((src - bp) * prep.inv[:C, None, None], 0)
        L = np.tensordot(prep.weights[:C].astype(np.float64), xb, axes=1)
        Ly = _lerp(prep.tables[0], L, n1)
        small = L <= 1e-9
        g = Ly / np.maximum(L, 1e-9)
        y = xb * g
        if small.any():
            y[:, small] = Ly[small]
        if prep.white > 0:
            k = Ly ** prep.white
            y = y * (1 - k) + Ly * k
        over = y.max(axis=0) > 1
        if over.any():                      # rgbblend toward per-channel stretch
            yo = y[:, over]
            yi = prep.tables[0][_q(xb[:, over], n1)]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(yo > 1, (1 - yi) / np.maximum(yo - yi, 1e-9), 1.0)
            kb = np.clip(t.min(axis=0), 0, 1)
            y[:, over] = np.minimum(kb * yo + (1 - kb) * yi, 1)
    else:
        K = prep.tables.shape[0]
        y = np.stack([prep.tables[c if K > 1 else 0][_q(src[c], n1)] for c in range(C)])
    if prep.saturation != 1.0 and C == 3:
        Lo = np.tensordot(prep.weights, y, axes=1)
        y = np.clip(Lo + prep.saturation * (y - Lo), 0, 1)
    if prep.chroma > 0.0 and C == 3:
        y = chroma_boost(y, prep.weights, prep.chroma, prep.cmask)
    out = fin[_q(np.ascontiguousarray(y, dtype=np.float32), m1)]
    return np.ascontiguousarray(np.moveaxis(out, 0, -1))


def chroma_boost(y: np.ndarray, weights: np.ndarray, amount: float, cmask: np.ndarray) -> np.ndarray:
    """Signal colour boost of (3, ...) output values (numpy reference of the kernel)."""
    w = np.asarray(weights[:3], np.float64).reshape((3,) + (1,) * (y.ndim - 1))
    Lo = (y * w).sum(axis=0)
    g = 1.0 + amount * np.interp(Lo, np.linspace(0.0, 1.0, cmask.shape[0]), cmask)
    d = y - Lo
    with np.errstate(divide="ignore", invalid="ignore"):
        lim = np.where(d > 1e-7, (1.0 - Lo) / d, np.where(d < -1e-7, Lo / -d, np.inf))
    g = np.minimum(g, lim.min(axis=0))
    g = np.maximum(g, 1.0)
    return (Lo + g * d).astype(np.float32)


def _apply_block(src: np.ndarray, prep: Prepared, fin: np.ndarray, out: np.ndarray | None):
    if not HAVE_NUMBA:
        res = _numpy_apply(src, prep, fin)
        if out is not None:
            out[...] = res
            return out
        return res
    if not getattr(warmup, "done", False):
        warmup()
    if out is None:
        out = np.empty(src.shape[1:] + (src.shape[0],), fin.dtype)
    if prep.fast and fin.dtype == np.uint8:
        _k_fused(src, prep.fused, out)
    else:
        _k_general(src, prep.mode == "lum", prep.tables, prep.bp, prep.inv, prep.weights,
                   float(prep.white), float(prep.saturation), float(prep.chroma), prep.cmask,
                   fin, out)
    return out


def apply(src: np.ndarray, prep: Prepared, out_dtype=np.uint8, fin: np.ndarray | None = None,
          parallel: bool = True) -> np.ndarray:
    """Stretch ``src`` (C, h, w) float32 -> (h, w, C) uint8 (display) or float32.

    Large inputs are split into row bands processed concurrently (numba and
    numpy both release the GIL)."""
    if fin is None:
        fin = prep.fin_u8 if out_dtype == np.uint8 else prep.fin_f
    C, h, w = src.shape
    out = np.empty((h, w, C), fin.dtype)
    if not parallel or h * w < 600_000 or h < 16:
        return _apply_block(src, prep, fin, out)
    nb = min(h // 8, (os.cpu_count() or 4) * 2)
    edges = np.linspace(0, h, nb + 1).astype(int)
    futs = [_POOL.submit(_apply_block, src[:, a:b], prep, fin, out[a:b])
            for a, b in zip(edges[:-1], edges[1:]) if b > a]
    for f in futs:
        f.result()
    return out


def _area_axis(n_in: int, n_out: int):
    """Box footprint of every output sample along one axis: input index range
    [i0, i1) and the covered fraction of its first and last input pixel."""
    scale = n_in / n_out
    lo = np.arange(n_out, dtype=np.float64) * scale
    hi = np.minimum(lo + scale, n_in)
    i0 = np.minimum(np.floor(lo).astype(np.int64), n_in - 1)
    i1 = np.maximum(np.minimum(np.ceil(hi - 1e-9).astype(np.int64), n_in), i0 + 1)
    w0 = np.where(i1 - i0 == 1, hi - lo, (i0 + 1) - lo)
    w1 = hi - (i1 - 1)
    return i0, i1, w0, w1, scale


def _area_numpy(buf: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    def axis(a, n_out, ax):
        n = a.shape[ax]
        edges = np.linspace(0.0, n, n_out + 1)
        z = np.zeros_like(np.take(a, [0], axis=ax))
        cs = np.cumsum(np.concatenate([z, a], axis=ax), axis=ax)
        shp = [1] * a.ndim
        shp[ax] = -1

        def at(pos):
            i = np.clip(np.floor(pos).astype(np.int64), 0, n - 1)
            lo, nx = np.take(cs, i, axis=ax), np.take(cs, i + 1, axis=ax)
            return lo + (nx - lo) * (pos - i).reshape(shp)
        return (at(edges[1:]) - at(edges[:-1])) / np.diff(edges).reshape(shp)
    y = axis(axis(buf.astype(np.float64), out_w, 1), out_h, 0)
    return np.clip(y + 0.5, 0, 255).astype(np.uint8)


def area_resize(buf: np.ndarray, out_w: int, out_h: int, parallel: bool = True) -> np.ndarray:
    """Exact box-filter (area-average) downsample of an (h, w, C) uint8 image.

    This is the display-space averaging of the *stretched* pixels that Siril's
    zoomed-out view does: stretch first, then average."""
    h, w, C = buf.shape
    out_w, out_h = max(1, int(out_w)), max(1, int(out_h))
    if not HAVE_NUMBA:
        return _area_numpy(buf, out_w, out_h)
    if not getattr(warmup, "done", False):
        warmup()
    y0, y1, wy0, wy1, sy = _area_axis(h, out_h)
    x0, x1, wx0, wx1, sx = _area_axis(w, out_w)
    out = np.empty((out_h, out_w, C), np.uint8)
    norm = 1.0 / (sx * sy)
    nb = min(out_h, (os.cpu_count() or 4) * 2) if parallel and h * w >= 400_000 else 1
    edges = np.linspace(0, out_h, nb + 1).astype(int)
    args = (buf, y0, y1, wy0, wy1, x0, x1, wx0, wx1, norm)
    if nb == 1:
        _k_area(*args, 0, out_h, out)
        return out
    futs = [_POOL.submit(_k_area, *args, a, b, out) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    for f in futs:
        f.result()
    return out


def apply_sample(sample: np.ndarray, prep: Prepared) -> np.ndarray:
    """Apply to a (C, n) sample, returning (C, n) float32 final output values."""
    out = apply(sample[:, None, :], prep, out_dtype=np.float32, parallel=False)
    return np.ascontiguousarray(out[0].T)


def curve_points(prep: Prepared, xs: np.ndarray) -> np.ndarray:
    """Transfer curve(s) at raw input values xs, shape (K, len(xs)), before finishing."""
    n1 = prep.tables.shape[1] - 1
    if prep.mode == "lum":
        xn = np.clip((xs - float(prep.bp.mean())) * float(prep.inv.mean()), 0, 1)
        return prep.tables[0][(xn * n1 + 0.5).astype(int)][None]
    idx = (np.clip(xs, 0, 1) * n1 + 0.5).astype(int)
    return np.stack([t[idx] for t in prep.tables])
