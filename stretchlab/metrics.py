# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Objective metrics used to annotate and rank stretch variants.

All metrics are computed on the stats sample (~250 k pixels, no spatial
context), so they are cheap enough to update on every slider move.  The
score is a transparent heuristic, not ground truth: it only flags common
failures (background too dark or bright, visible noise, crushed shadows,
blown highlights, unused tonal range).
"""
from __future__ import annotations

import math

import numpy as np

from .engine import Prepared, apply_sample
from .stats import MADN, ImageStats

BG_TARGET = 0.15          # preferred sky level for scoring
NOISE_BUDGET = 0.025      # output MADN of the sky that still looks clean


def compute(stats: ImageStats, prep: Prepared) -> dict:
    raw = stats.metric_sample
    out = apply_sample(raw, prep)                       # (C, n) final values
    C = out.shape[0]
    w = prep.weights[:C] / prep.weights[:C].sum()
    lin = np.tensordot(w, raw, axes=1)
    lout = np.tensordot(w, out, axes=1)
    sky = lin <= np.median(lin)                         # darker half ≈ sky
    bg = float(np.median(lout[sky]))
    noise = float(MADN * np.median(np.abs(lout[sky] - bg)))
    crushed = float(np.mean(np.all(out <= 0.5 / 255, axis=0)))
    blown = float(np.mean(np.all(out >= 254.5 / 255, axis=0)))      # clipped to white
    clipped = float(np.mean(np.any(out >= 254.5 / 255, axis=0)))    # any channel at 1
    hist, _ = np.histogram(lout, bins=256, range=(0, 1))
    pr = hist[hist > 0] / hist.sum()
    entropy = float(-(pr * np.log2(pr)).sum())
    if C == 3:
        rg = out[0] - out[1]
        yb = 0.5 * (out[0] + out[1]) - out[2]
        colour = float(math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean()))
        cast = float(np.ptp([np.median(out[c][sky]) for c in range(3)]))
    else:
        colour, cast = 0.0, 0.0

    score = 100.0
    score -= 300 * max(0.0, abs(bg - BG_TARGET) - 0.04)
    score -= 1200 * max(0.0, noise - NOISE_BUDGET)
    score -= 800 * max(0.0, crushed - 0.01)
    score -= 4000 * max(0.0, blown - 0.002)
    score -= 600 * max(0.0, clipped - blown - 0.01)
    score -= 150 * max(0.0, cast - 0.03)
    score += 6 * (entropy - 6.5)
    score = float(np.clip(score, 0, 100))

    out_hist = np.stack([np.histogram(out[c], bins=128, range=(0, 1))[0] for c in range(C)])
    return dict(bg=bg, noise=noise, crushed=crushed, blown=blown, clipped=clipped, entropy=entropy,
                colour=colour, cast=cast, score=score, out_hist=out_hist)


def summary(m: dict) -> str:
    return (f"bg {m['bg']:.3f} · noise {m['noise']:.3f} · "
            f"crush {100 * m['crushed']:.2f}% · blown {100 * m['blown']:.2f}% · "
            f"clip {100 * m['clipped']:.1f}%")
