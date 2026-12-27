# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Synthetic *linear* deep-sky image for testing and demos.

Sky background with gradient and noise, an emission nebula (Ha + OIII) made of
fractal noise, a galaxy with a bright core and a few thousand stars with
realistic flux spread, colours and some saturated cores.
"""
from __future__ import annotations

import numpy as np


def _fractal(h, w, beta, rng):
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    k = np.sqrt(kx * kx + ky * ky)
    k[0, 0] = 1.0
    spec = (rng.standard_normal((h, w // 2 + 1)) + 1j * rng.standard_normal((h, w // 2 + 1)))
    f = np.fft.irfft2(spec / k ** beta, s=(h, w)).astype(np.float32)
    f -= f.mean()
    f /= f.std()
    return f


def make_demo(h: int = 2000, w: int = 3000, seed: int = 7) -> np.ndarray:
    return make_demo_pair(h, w, seed, starless=False)[0]


def make_demo_pair(h: int = 2000, w: int = 3000, seed: int = 7, starless: bool = True):
    """(full, starless) linear images.  The starless layer is the exact ground
    truth: the same sky, nebula and galaxy with the same noise realization, only
    without the stars (and without their shot noise)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((3, h, w), np.float32)

    # sky: slightly warm background with a gradient
    sky = 0.0040 + 0.0005 * (xx / w) + 0.0003 * (yy / h)
    for c, k in enumerate((1.05, 1.0, 0.92)):
        img[c] += sky * k

    # emission nebula: fractal structure inside soft envelopes
    fr = _fractal(h, w, 1.6, rng)
    fr2 = _fractal(h, w, 1.9, rng)
    env = np.exp(-(((xx - 0.38 * w) / (0.30 * w)) ** 2 + ((yy - 0.45 * h) / (0.32 * h)) ** 2))
    env2 = np.exp(-(((xx - 0.30 * w) / (0.12 * w)) ** 2 + ((yy - 0.52 * h) / (0.14 * h)) ** 2))
    ha = 0.010 * env * np.clip(fr + 0.6, 0, None) ** 1.6 + 0.004 * env * np.clip(fr2 + 1.0, 0, None)
    oiii = 0.006 * env2 * np.clip(fr2 + 0.4, 0, None) ** 1.3
    for c, (a, b) in enumerate(((1.0, 0.05), (0.18, 0.75), (0.10, 0.85))):
        img[c] += a * ha + b * oiii

    # galaxy (de Vaucouleurs-like bulge + exponential disk), tilted
    gx, gy, ang = 0.76 * w, 0.30 * h, 0.6
    dx, dy = xx - gx, yy - gy
    u = dx * np.cos(ang) + dy * np.sin(ang)
    v = (-dx * np.sin(ang) + dy * np.cos(ang)) / 0.35
    r = np.sqrt(u * u + v * v) + 0.5
    bulge = 0.01 * np.exp(-7.67 * ((r / 18.0) ** 0.25 - 1))
    disk = 0.02 * np.exp(-r / 55.0) * (1 + 0.5 * np.sin(np.arctan2(v, u) * 2 + r / 18))
    for c, k in enumerate((1.0, 0.85, 0.62)):
        img[c] += bulge * k
    for c, k in enumerate((0.75, 0.85, 1.0)):
        img[c] += disk * k
    del xx, yy, u, v, r, dx, dy, env, env2, fr, fr2, ha, oiii, sky

    clean = img.copy() if starless else None

    # stars
    n = int(h * w / 1500)
    px, py = rng.uniform(0, w, n), rng.uniform(0, h, n)
    flux = 0.0015 * (rng.pareto(0.9, n) + 1) ** 1.5          # peak in linear units
    temp = rng.uniform(0, 1, n)
    colours = np.stack([1.0 - 0.25 * temp, 0.85 + 0.0 * temp, 0.6 + 0.45 * temp], 1)
    sig = 1.4
    for x0, y0, f, col in zip(px, py, flux, colours):
        rad = int(min(40, 4 * sig + 3 * np.log1p(f * 50)))
        xa, xb = int(max(0, x0 - rad)), int(min(w, x0 + rad + 1))
        ya, yb = int(max(0, y0 - rad)), int(min(h, y0 + rad + 1))
        if xa >= xb or ya >= yb:
            continue
        sx = np.arange(xa, xb, dtype=np.float32) - x0
        sy = np.arange(ya, yb, dtype=np.float32)[:, None] - y0
        r2 = sx * sx + sy * sy
        prof = np.exp(-r2 / (2 * sig * sig)) + 0.02 * (1 + r2 / (4 * sig * sig)) ** -2.5
        for c in range(3):
            img[c, ya:yb, xa:xb] += (f * col[c]) * prof

    # noise: read noise + shot noise
    z = rng.standard_normal(img.shape, dtype=np.float32)
    img += z * (0.00045 + 0.006 * np.sqrt(np.clip(img, 0, None))) * 0.6
    np.clip(img, 0, 1, out=img)
    if clean is not None:
        clean += z * (0.00045 + 0.006 * np.sqrt(np.clip(clean, 0, None))) * 0.6
        np.clip(clean, 0, 1, out=clean)
    return img, clean
