# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Robust image statistics computed on a strided full-resolution sample.

Sampling (not binning) keeps the per-pixel noise intact, so noise-based black
points (median - k * MADN) behave like Siril/PixInsight, while only ~1 M pixels
are touched instead of tens of millions.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

MADN = 1.4826
SAMPLE_TARGET = 1_000_000


@dataclass
class RobustStats:
    """Statistics of one 1-D sample (raw or normalized domain)."""
    sample: np.ndarray
    median: float
    madn: float
    lower_madn: float
    min: float
    max: float
    _sorted: np.ndarray | None = field(default=None, repr=False)

    def sorted(self) -> np.ndarray:
        if self._sorted is None:
            self._sorted = np.sort(self.sample)
        return self._sorted

    def pct(self, q: float) -> float:
        s = self.sorted()
        i = min(len(s) - 1, max(0, int(round(q / 100.0 * (len(s) - 1)))))
        return float(s[i])


def robust_stats(sample: np.ndarray) -> RobustStats:
    s = np.ascontiguousarray(sample, dtype=np.float32)
    if s.size == 0:
        s = np.zeros(1, np.float32)
    med = float(np.median(s))
    dev = np.abs(s - med)
    mad = float(np.median(dev))
    lower = dev[s <= med]
    lmad = float(np.median(lower)) if lower.size else mad
    return RobustStats(sample=s, median=med, madn=max(MADN * mad, 1e-7),
                       lower_madn=max(MADN * lmad, 1e-7),
                       min=float(s.min()), max=float(s.max()))


@dataclass
class NStats:
    """Statistics in the normalized (black-point corrected) domain that a
    stretch uses to derive its automatic parameters."""
    median: float
    madn: float
    lower_madn: float
    pct: Callable[[float], float]
    sorted: Callable[[], np.ndarray]


def _affine(rs: RobustStats, bp: float) -> NStats:
    inv = 1.0 / max(1.0 - bp, 1e-9)
    holder: dict = {}

    def srt():
        if "s" not in holder:
            holder["s"] = np.clip((rs.sorted() - bp) * inv, 0, 1)
        return holder["s"]

    return NStats(median=max((rs.median - bp) * inv, 1e-9), madn=rs.madn * inv,
                  lower_madn=rs.lower_madn * inv,
                  pct=lambda q: max((rs.pct(q) - bp) * inv, 0.0), sorted=srt)


def _from_rs(rs: RobustStats) -> NStats:
    return NStats(median=max(rs.median, 1e-9), madn=rs.madn, lower_madn=rs.lower_madn,
                  pct=rs.pct, sorted=rs.sorted)


def _combine(parts: Sequence[NStats]) -> NStats:
    holder: dict = {}

    def srt():
        if "s" not in holder:
            holder["s"] = np.sort(np.concatenate([p.sorted() for p in parts]))
        return holder["s"]

    def pct(q):
        vals = [p.pct(q) for p in parts]
        return max(vals) if q > 50 else float(np.mean(vals))

    return NStats(median=float(np.mean([p.median for p in parts])),
                  madn=float(np.mean([p.madn for p in parts])),
                  lower_madn=float(np.mean([p.lower_madn for p in parts])),
                  pct=pct, sorted=srt)


class ImageStats:
    """Per-image statistics with caches for the normalized views stretches need."""

    def __init__(self, data: np.ndarray, target: int = SAMPLE_TARGET):
        C, H, W = data.shape
        stride = max(1, int(math.sqrt(H * W / target)))
        s = data[:, stride // 2::stride, stride // 2::stride].reshape(C, -1)
        valid = np.any(s > 0, axis=0)          # drop all-zero registration borders
        if 0.05 < valid.mean() < 1.0:
            s = s[:, valid]
        self.sample = np.ascontiguousarray(s, dtype=np.float32)
        self.nch = C
        self.channels = [robust_stats(self.sample[c]) for c in range(C)]
        self._cache: dict = {}
        self._lock = threading.Lock()
        # small sample for fast metrics
        step = max(1, self.sample.shape[1] // 250_000)
        self.metric_sample = np.ascontiguousarray(self.sample[:, ::step])
        self.input_hist = self._log_hist()

    # -- histogram of the raw input on a log axis (for the curve plot) ------
    LOG_LO = 1e-5

    def _log_hist(self, bins: int = 200):
        lum = self.sample.mean(axis=0)
        edges = np.logspace(math.log10(self.LOG_LO), 0, bins + 1)
        h, _ = np.histogram(np.clip(lum, self.LOG_LO, 1), bins=edges)
        return edges, h

    # -- normalized views ----------------------------------------------------
    def channel(self, c: int, bp: float) -> NStats:
        return _affine(self.channels[c], bp)

    def linked(self, bps: Sequence[float]) -> NStats:
        return _combine([_affine(self.channels[c], bps[c]) for c in range(self.nch)])

    def luminance(self, bps: Sequence[float], weights: Sequence[float]) -> NStats:
        key = ("lum", tuple(round(b, 9) for b in bps), tuple(weights))
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        bp = np.asarray(bps, np.float32)[:, None]
        inv = 1.0 / np.maximum(1.0 - bp, 1e-9)
        xb = np.maximum((self.sample - bp) * inv, 0)
        lum = np.tensordot(np.asarray(weights, np.float32), xb, axes=1)
        ns = _from_rs(robust_stats(lum))
        with self._lock:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = ns
        return ns
