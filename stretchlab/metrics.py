# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Objective metrics used to annotate and rank stretch variants.

All metrics are computed on the stats sample (~250 k pixels, no spatial
context), so they are cheap enough to update on every slider move.  The
score is a transparent heuristic, not ground truth: it only flags common
failures.  Every score carries its ``penalties`` (points lost per term), so
the reason for a low score is always visible.

What a *good* stretch is depends on what the frame shows, so there are three
scoring profiles, chosen automatically from the layer:

``image``     anything with stars: the original, a derived linear image, the
              star-separated composite.  Background near the target, no
              visible noise, faint signal lifted off the sky, highlights near
              white (star cores may clip a little), colour not washed out.
``starless``  a starless layer.  Its brightest pixels are nebula or galaxy
              core, not stars, so "highlights near white" is wrong: the core
              should use the tonal range but keep headroom for the stars that
              are screened on top later, and clipping is judged much more
              strictly (no star cores excuse it).  Sky and faint-signal masks
              come from the starless linear data.
``stars``     a stars-only layer.  A black background is correct, not
              "crushed".  Scored: residual background and noise leaking into
              the layer, noise speckle (visible light where the linear data has
              no star), blown (white, colourless) star cores that were not
              already saturated in the input, star colour, and whether the
              stars are bright enough to show.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .engine import Prepared, apply_sample
from .stats import MADN, ImageStats

STAR_THRESHOLD = 0.04     # output luminance above this counts as visible star light


@dataclass(frozen=True)
class Profile:
    """Targets and tolerances of one scoring profile (output units, 0..1)."""
    name: str
    label: str
    bg_target: float = 0.15       # preferred sky level
    bg_tol: float = 0.04          # no penalty within bg_target ± bg_tol
    noise_budget: float = 0.025   # output MADN of the sky that still looks clean
    lift_min: float = 0.12        # faint signal (raw 80-97th pct) should clear the sky by this
    blown_tol: float = 0.002      # share of pixels clipped white in every channel
    clip_tol: float = 0.01        # extra share clipped in one or two channels
    hi_min: float = 0.85          # image: 99.9th pct of the output should reach this
    core_pct: float = 99.5        # starless: percentile that measures the nebula/galaxy core
    core_min: float = 0.55        # starless: core at least this bright (uses the range)
    core_max: float = 0.92        # starless: at most this (headroom for the stars)
    colour_min: float = 0.05      # colourfulness below this looks washed out (RGB only)
    entropy_mid: float = 6.5      # entropy bonus/penalty around this
    # stars-only layer
    floor_max: float = 0.01       # median output (the background) should stay below this
    floor_noise: float = 0.008    # noise of the background leaking into the star layer
    star_peak_min: float = 0.6    # 99.9th pct of the star pixels should reach this
    core_clip_tol: float = 0.05   # share of star pixels blown white
    star_colour_min: float = 0.10  # median chroma of star pixels (RGB only)
    speckle_tol: float = 0.005    # visible light where there is no star (amplified noise)


PROFILES = {
    "image": Profile("image", "image with stars"),
    "starless": Profile("starless", "starless layer", blown_tol=0.0005, clip_tol=0.003,
                        entropy_mid=6.3),
    "stars": Profile("stars", "stars layer"),
}

# legacy names (image profile)
BG_TARGET = PROFILES["image"].bg_target
NOISE_BUDGET = PROFILES["image"].noise_budget
LIFT_MIN = PROFILES["image"].lift_min
HIGHLIGHT_MIN = PROFILES["image"].hi_min
COLOUR_MIN = PROFILES["image"].colour_min

PENALTY_LABELS = {
    "bg": "sky level", "noise": "visible noise", "crushed": "crushed shadows",
    "blown": "blown highlights", "clipped": "clipped channels", "cast": "colour cast",
    "lift": "faint signal flat", "highlights": "highlights dim", "colour": "washed out",
    "entropy": "tonal range", "core_dim": "core too dim", "core_bright": "core too bright",
    "floor": "background in star layer", "floor_noise": "noise in star layer",
    "core_clip": "blown star cores", "star_peak": "stars faint", "star_colour": "star colour",
    "speckle": "noise speckle",
}


def compute(stats: ImageStats, prep: Prepared, profile: str = "image") -> dict:
    raw = stats.metric_sample
    return from_output(raw, apply_sample(raw, prep), prep.weights, profile)


def from_output(raw: np.ndarray, out: np.ndarray, weights: np.ndarray,
                profile: str = "image", real_stars: np.ndarray | None = None) -> dict:
    """Metrics from a (C, n) linear sample and its (C, n) final output values.
    ``profile``: ``image`` | ``starless`` | ``stars`` (see the module docstring).
    ``real_stars`` (stars profile, optional): (n,) bool, where the linear data
    really has star light.  Visible light elsewhere counts as noise speckle."""
    pf = PROFILES[profile]
    C = out.shape[0]
    w = weights[:C] / weights[:C].sum()
    lin = np.tensordot(w, raw, axes=1)
    lout = np.tensordot(w, out, axes=1)
    sky = lin <= np.median(lin)                         # darker half ≈ sky
    bg = float(np.median(lout[sky]))
    noise = float(MADN * np.median(np.abs(lout[sky] - bg)))
    crushed = float(np.mean(np.all(out <= 0.5 / 255, axis=0)))
    white = np.all(out >= 254.5 / 255, axis=0)
    blown = float(np.mean(white))                                    # clipped to white
    clipped = float(np.mean(np.any(out >= 254.5 / 255, axis=0)))     # any channel at 1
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
    m = dict(profile=profile, bg=bg, noise=noise, crushed=crushed, blown=blown, clipped=clipped,
             entropy=entropy, colour=colour, cast=cast, lift=lift, highlights=highlights)

    pen: dict[str, float] = {}
    total = [0.0]

    def p(key, value):
        total[0] += value
        if value > 0.05:                   # breakdown shows only terms that matter
            pen[key] = float(value)

    if profile == "stars":
        visible = lout > STAR_THRESHOLD
        dark = lout[~visible]
        floor = float(np.median(lout))
        fnoise = float(MADN * np.median(np.abs(dark - np.median(dark)))) if dark.size else 0.0
        if real_stars is not None:
            speckle = float(np.mean(visible & ~real_stars))
            star = visible & real_stars
            m["speckle"] = speckle
            p("speckle", 1000 * max(0.0, speckle - pf.speckle_tol))
        else:
            star = visible
        if star.sum() >= 10:
            peak = float(np.percentile(lout[star], 99.9))
            fixable = star & (raw.max(axis=0) < 0.999)        # saturated in the input: white anyway
            core_clip = float(np.mean(white[fixable])) if fixable.any() else 0.0
            if C == 3:
                so = out[:, star]
                mx, mn = so.max(axis=0), so.min(axis=0)
                star_colour = float(np.median((mx - mn) / np.maximum(mx, 1e-6)))
            else:
                star_colour = 0.0
        else:
            peak = core_clip = star_colour = 0.0
        m.update(floor=floor, floor_noise=fnoise, star_peak=peak, core_clip=core_clip,
                 star_colour=star_colour)
        p("floor", 400 * max(0.0, floor - pf.floor_max))
        p("floor_noise", 1500 * max(0.0, fnoise - pf.floor_noise))
        p("core_clip", 300 * max(0.0, core_clip - pf.core_clip_tol))
        p("star_peak", 100 * max(0.0, pf.star_peak_min - peak))
        if C == 3:
            p("star_colour", 150 * max(0.0, pf.star_colour_min - star_colour))
        bonus = 0.0
    else:
        p("bg", 300 * max(0.0, abs(bg - pf.bg_target) - pf.bg_tol))
        p("noise", 1200 * max(0.0, noise - pf.noise_budget))
        p("crushed", 800 * max(0.0, crushed - 0.01))
        p("blown", 4000 * max(0.0, blown - pf.blown_tol))
        p("clipped", 600 * max(0.0, clipped - blown - pf.clip_tol))
        p("cast", 150 * max(0.0, cast - 0.03))
        p("lift", 150 * max(0.0, pf.lift_min - lift))
        if C == 3:
            p("colour", 200 * max(0.0, pf.colour_min - colour))
        if profile == "starless":
            core = float(np.percentile(lout, pf.core_pct))
            m["core"] = core
            p("core_dim", 100 * max(0.0, pf.core_min - core))
            p("core_bright", 300 * max(0.0, core - pf.core_max))
        else:
            p("highlights", 100 * max(0.0, pf.hi_min - highlights))
        bonus = 6 * (entropy - pf.entropy_mid)
        if bonus < -0.05:
            pen["entropy"] = -bonus
    score = float(np.clip(100.0 - total[0] + bonus, 0, 100))
    m["score"] = score
    m["penalties"] = dict(sorted(pen.items(), key=lambda kv: -kv[1]))
    m["out_hist"] = np.stack([np.histogram(out[c], bins=128, range=(0, 1))[0] for c in range(C)])
    return m


def penalty_text(m: dict, n: int = 3) -> str:
    """The largest point losses, e.g. ``−9 core too dim · −2 visible noise``."""
    pen = m.get("penalties") or {}
    return " · ".join(f"−{v:.0f} {PENALTY_LABELS.get(k, k)}"
                      for k, v in list(pen.items())[:n] if v >= 0.5)


def tile_line(m: dict, wide: bool = True) -> str:
    """Compact metrics line for the bottom of a gallery tile."""
    prof = m.get("profile", "image")
    if prof == "stars":
        line = (f"floor {m['floor']:.3f}  noise {m['floor_noise']:.3f}  "
                f"cores blown {100 * m['core_clip']:.1f}%")
        if "speckle" in m:
            line += f"  speckle {100 * m['speckle']:.1f}%"
    else:
        line = f"bg {m['bg']:.2f}  lift {m['lift']:.2f}  noise {m['noise']:.3f}  "
        line += (f"core {m['core']:.2f}  " if prof == "starless"
                 else f"crush {100 * m['crushed']:.1f}%  ")
        line += f"blown {100 * m['blown']:.2f}%"
    if wide and "star_area" in m:
        line += f"  stars {100 * m['star_area']:.1f}%"
    return line


def summary(m: dict) -> str:
    """One line for tile overlays and captions, with the terms of the profile."""
    prof = m.get("profile", "image")
    if prof == "stars":
        s = (f"floor {m['floor']:.3f} · noise {m['floor_noise']:.3f} · "
             f"peak {m['star_peak']:.2f} · cores blown {100 * m['core_clip']:.1f}%")
        if "speckle" in m:
            s += f" · speckle {100 * m['speckle']:.1f}%"
        if m.get("star_colour"):
            s += f" · colour {m['star_colour']:.2f}"
        return s
    s = f"bg {m['bg']:.3f} · lift {m['lift']:.2f} · noise {m['noise']:.3f} · "
    if prof == "starless":
        s += f"core {m['core']:.2f} · "
    return s + (f"crush {100 * m['crushed']:.2f}% · blown {100 * m['blown']:.2f}% · "
                f"clip {100 * m['clipped']:.1f}%")
