# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""In-memory image with a resolution pyramid for instant viewport rendering."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .stats import ImageStats


def bin2(a: np.ndarray) -> np.ndarray:
    """2x2 mean binning of (C, H, W), parallel over row bands."""
    C, H, W = a.shape
    h2, w2 = H // 2, W // 2
    out = np.empty((C, h2, w2), np.float32)

    def work(r0, r1):
        for c in range(C):
            v = a[c, 2 * r0:2 * r1, :2 * w2]
            s = v[0::2, 0::2] + v[1::2, 0::2]
            s += v[0::2, 1::2]
            s += v[1::2, 1::2]
            s *= np.float32(0.25)
            out[c, r0:r1] = s

    n = min(16, max(1, h2 // 128))
    edges = np.linspace(0, h2, n + 1).astype(int)
    with ThreadPoolExecutor(max_workers=min(n, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda ab: work(*ab), zip(edges[:-1], edges[1:])))
    return out


class AstroImage:
    def __init__(self, data: np.ndarray, meta: dict | None = None, name: str = "image"):
        assert data.ndim == 3 and data.dtype == np.float32
        self.levels: list[np.ndarray] = [data]
        self.meta = meta or {}
        self.name = name
        self.stats = ImageStats(data)
        self.pyramid_ready = False

    @property
    def data(self) -> np.ndarray:
        return self.levels[0]

    @property
    def nch(self) -> int:
        return self.data.shape[0]

    @property
    def height(self) -> int:
        return self.data.shape[1]

    @property
    def width(self) -> int:
        return self.data.shape[2]

    def build_pyramid(self, min_side: int = 96) -> None:
        lv = self.levels[0]
        while min(lv.shape[1], lv.shape[2]) >= 2 * min_side:
            lv = bin2(lv)
            self.levels.append(lv)
        self.pyramid_ready = True

    def level_for(self, x0: float, y0: float, x1: float, y1: float, device_scale: float,
                  oversample: int = 0, budget: int | None = None) -> int:
        """Pyramid level to stretch for a view of rect [x0,x1)×[y0,y1) at ``device_scale``.

        ``oversample = 0``: the level closest to the display resolution (fast preview).
        ``oversample = k``: k levels finer than the finest level that still matches the
        display, but no finer than the crop fits in ``budget`` pixels.  The caller
        stretches those pixels and averages them down in display space - the order
        Siril uses, so stars and noise look as they will in the exported image."""
        if device_scale >= 1:
            return 0
        if oversample <= 0:
            return int(round(math.log2(1.0 / device_scale)))
        base = int(math.floor(math.log2(1.0 / device_scale) + 1e-9))
        lvl = max(0, base - oversample)
        if budget:
            w = max(1.0, min(x1, self.width) - max(x0, 0.0))
            h = max(1.0, min(y1, self.height) - max(y0, 0.0))
            while lvl < base and w * h / 4 ** lvl > budget:
                lvl += 1
        return lvl

    def region(self, x0: float, y0: float, x1: float, y1: float, device_scale: float,
               max_level: int | None = None, oversample: int = 0, budget: int | None = None):
        """Pixels covering image rect [x0,x1)×[y0,y1) for display at ``device_scale``
        (device px per image px).  Returns (array (C,h,w) view, (ix0, iy0, ix1, iy1))
        where the second tuple is the exact image-space rect the array covers.
        ``max_level`` caps the pyramid level, so aligned layers whose pyramids are
        at different stages of building still return the same pixels.
        ``oversample`` / ``budget``: see :meth:`level_for`."""
        want = self.level_for(x0, y0, x1, y1, device_scale, oversample, budget)
        lvl = min(want, len(self.levels) - 1)
        if max_level is not None:
            lvl = max(0, min(lvl, max_level))
        stride = 2 ** (want - lvl)              # pyramid not built yet: decimate
        f = 2 ** lvl
        src = self.levels[lvl]
        H, W = src.shape[1], src.shape[2]
        step = f * stride
        a0 = max(0, int(math.floor(y0 / step)) * stride)
        b0 = max(0, int(math.floor(x0 / step)) * stride)
        a1 = min(H, int(math.ceil(y1 / step)) * stride)
        b1 = min(W, int(math.ceil(x1 / step)) * stride)
        if a1 <= a0 or b1 <= b0:
            return None, None
        arr = src[:, a0:a1:stride, b0:b1:stride]
        h, w = arr.shape[1], arr.shape[2]
        return arr, (b0 * f, a0 * f, (b0 + w * stride) * f, (a0 + h * stride) * f)
