# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Objective metrics used to annotate and rank stretch variants.

All metrics are computed on the stats sample (~250 k pixels, no spatial
context), so they are cheap enough to update on every slider move.  The
score is a transparent heuristic, not ground truth: it only flags common
failures (background too dark or bright, visible noise, crushed shadows,
blown highlights, unused tonal range, faint signal left flat on the sky,
highlights that never get near white, washed-out colour).
"""
from __future__ import annotations

import math

import numpy as np

from .engine import Prepared, apply_sample
from .stats import MADN, ImageStats

BG_TARGET = 0.15          # preferred sky level for scoring
NOISE_BUDGET = 0.025      # output MADN of the sky that still looks clean
LIFT_MIN = 0.12           # faint signal (raw 80-97th pct) should clear the sky by this
HIGHLIGHT_MIN = 0.85      # 99.9th percentile of the output should reach this
COLOUR_MIN = 0.05         # colourfulness below this looks washed out (RGB only)


def compute(stats: ImageStats, prep: Prepared) -> dict:
    raw = stats.metric_sample
    return from_output(raw, apply_sample(raw, prep), prep.weights)


def from_output(raw: np.ndarray, out: np.ndarray, weights: np.ndarray) -> dict:
    """Metrics from a (C, n) linear sample and its (C, n) final output values."""
    C = out.shape[0]
    w = weights[:C] / weights[:C].sum()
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
    q80, q97 = np.percentile(lin, (80.0, 97.0))
    faint = lout[(lin >= q80) & (lin <= q97)]
    lift = float(np.median(faint) - bg) if faint.size else 0.0
    highlights = float(np.percentile(lout, 99.9))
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
    score -= 150 * max(0.0, LIFT_MIN - lift)
    score -= 100 * max(0.0, HIGHLIGHT_MIN - highlights)
    if C == 3:
        score -= 200 * max(0.0, COLOUR_MIN - colour)
    score += 6 * (entropy - 6.5)
    score = float(np.clip(score, 0, 100))

    out_hist = np.stack([np.histogram(out[c], bins=128, range=(0, 1))[0] for c in range(C)])
    return dict(bg=bg, noise=noise, crushed=crushed, blown=blown, clipped=clipped, entropy=entropy,
                colour=colour, cast=cast, lift=lift, highlights=highlights, score=score,
                out_hist=out_hist)


def summary(m: dict) -> str:
    return (f"bg {m['bg']:.3f} · lift {m['lift']:.2f} · noise {m['noise']:.3f} · "
            f"crush {100 * m['crushed']:.2f}% · blown {100 * m['blown']:.2f}% · "
            f"clip {100 * m['clipped']:.1f}%")
