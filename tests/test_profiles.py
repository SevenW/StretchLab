# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Scoring profiles (image with stars / starless / stars layer) and the
star-removal check.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretchlab import engine, metrics, starsep  # noqa: E402
from stretchlab.demo import make_demo_pair  # noqa: E402
from stretchlab.image import AstroImage  # noqa: E402


def _img(a):
    im = AstroImage(a)
    im.build_pyramid()
    return im


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f, s = make_demo_pair(600, 900, seed=3)
        cls.f, cls.s = f, s
        cls.F, cls.S = _img(f), _img(s)
        cls.samples = starsep.aligned_samples(f, s)
        rng = np.random.default_rng(1)          # a starless layer with its own noise texture
        cls.s_noisy = np.clip(s + rng.standard_normal(s.shape, dtype=np.float32) * 0.0004, 0, 1)
        engine.warmup()

    def ev(self, mode, key="stf", samples=None, sl=None, **kw):
        sl = sl or self.S
        plan = starsep.prepare(self.F.stats, sl.stats, key, {"sx_mode": mode, **kw})
        return starsep.evaluate(samples or self.samples, plan.main, plan)

    def test_profile_by_layer(self):
        prep = engine.prepare(self.F.stats, "stf", {})
        self.assertEqual(starsep.evaluate(self.samples, prep, None)["profile"], "image")
        self.assertEqual(self.ev("composite")["profile"], "image")
        self.assertEqual(self.ev("starless")["profile"], "starless")
        self.assertEqual(self.ev("stars")["profile"], "stars")
        self.assertEqual(metrics.compute(self.S.stats, prep)["profile"], "image")   # default

    def test_penalties_explain_score(self):
        for mode in ("composite", "starless", "stars"):
            for key in ("stf", "ghs", "masked"):
                m = self.ev(mode, key)
                pen = {k: v for k, v in m["penalties"].items() if k != "entropy"}
                bonus = 6 * (m["entropy"] - metrics.PROFILES[m["profile"]].entropy_mid) \
                    if m["profile"] != "stars" else 0.0
                expect = float(np.clip(100 - sum(pen.values()) + bonus, 0, 100))
                self.assertAlmostEqual(m["score"], expect, delta=1.0, msg=(mode, key))

    def test_starless_not_judged_on_star_highlights(self):
        """A starless frame whose core stays below white is not penalised for dim
        highlights, as the image profile would; its core is in the window."""
        for key in ("stf", "stat", "log"):
            m = self.ev("starless", key)
            old = self.as_image(key)
            self.assertLess(m["highlights"], metrics.PROFILES["image"].hi_min, key)
            self.assertIn("highlights", old["penalties"], key)
            self.assertNotIn("highlights", m["penalties"], key)
            self.assertGreater(m["score"], old["score"], key)

    def as_image(self, key):
        """The starless frame of ``key`` scored with the image profile (the old way)."""
        plan = starsep.prepare(self.F.stats, self.S.stats, key, {"sx_mode": "starless"})
        out = starsep._sample_out(*self.samples, plan, None)
        return metrics.from_output(self.samples[1], out, plan.weights, "image")

    def test_starless_core_window(self):
        """The core (99.5th pct) should use the range but keep headroom for stars."""
        pf = metrics.PROFILES["starless"]
        plan = starsep.prepare(self.F.stats, self.S.stats, "stf", {"sx_mode": "starless"})
        out = starsep._sample_out(*self.samples, plan, None)
        ss = self.samples[1]
        core0 = metrics.from_output(ss, out, plan.weights, "starless")["core"]

        def at(level):                  # the same frame, scaled so its core sits at ``level``
            return metrics.from_output(ss, np.minimum(out * (level / core0), 1.0),
                                       plan.weights, "starless")
        ok = at(0.75)
        self.assertAlmostEqual(ok["core"], 0.75, delta=0.01)
        self.assertFalse({"core_dim", "core_bright"} & set(ok["penalties"]))
        self.assertIn("core_bright", at(0.97)["penalties"])
        self.assertIn("core_dim", at(0.40)["penalties"])

    def test_starless_stricter_clipping(self):
        m = self.ev("starless", "ghs")
        im = self.as_image("ghs")
        self.assertGreater(m["penalties"].get("clipped", 0), im["penalties"].get("clipped", 0))

    def test_stars_layer(self):
        """Black background is right for a stars layer; amplified noise and grey
        stars are not."""
        good = self.ev("stars", sx_stars="asinh", sx_star_target=0.08)
        self.assertGreater(good["score"], 95)
        self.assertNotIn("crushed", good["penalties"])
        self.assertNotIn("bg", good["penalties"])
        grey = self.ev("stars", sx_stars="asinh", sx_star_target=0.08, sx_star_sat=0.0)
        self.assertIn("star_colour", grey["penalties"])
        Sn = AstroImage(self.s_noisy)
        smp = starsep.aligned_samples(self.f, self.s_noisy)
        gentle = self.ev("stars", samples=smp, sl=Sn, sx_stars="asinh", sx_star_target=0.08)
        harsh = self.ev("stars", samples=smp, sl=Sn, sx_stars="asinh", sx_star_target=0.30)
        self.assertGreater(harsh["speckle"], gentle["speckle"])
        self.assertIn("speckle", harsh["penalties"])
        self.assertLess(harsh["score"], gentle["score"] - 20)

    def test_text_helpers(self):
        for mode in ("composite", "starless", "stars"):
            m = self.ev(mode, "ghs")
            self.assertTrue(metrics.summary(m))
            self.assertTrue(metrics.tile_line(m))
        self.assertIn("core", metrics.tile_line(self.ev("starless")))
        self.assertIn("floor", metrics.tile_line(self.ev("stars")))


class RemovalQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f, s = make_demo_pair(1200, 1800, seed=4)
        cls.f, cls.s = f, s
        cls.F, cls.S = _img(f), _img(s)

    def q(self, sl):
        return starsep.removal_quality(self.F.levels, _img(sl).levels)

    def test_exact_removal(self):
        q = starsep.removal_quality(self.F.levels, self.S.levels)
        self.assertGreater(q["stars"], 100)
        self.assertLess(q["left"], 0.08)
        self.assertLess(q["left_bright"], 0.1)
        self.assertLess(q["holes"], 1e-4)
        self.assertLess(q["added"], 1e-4)
        self.assertTrue(starsep.quality_text(q).startswith("star removal"))

    def test_bright_stars_left(self):
        stars = self.f - self.s
        sl = self.s + np.where(stars > np.percentile(stars, 99.7), stars, 0).astype(np.float32)
        q = self.q(sl)
        self.assertGreater(q["left_bright"], 0.8)
        self.assertGreater(q["left"], 0.2)

    def test_holes_and_added_light(self):
        ys, xs, _, _, _ = starsep._peaks(self.f.mean(0))
        pits = self.s.copy()
        for y, x in list(zip(ys, xs))[:200]:
            pits[:, max(0, y - 3):y + 4, max(0, x - 3):x + 4] *= 0.5
        self.assertGreater(self.q(pits)["holes"], 2e-4)
        blobs = self.s.copy()
        for y, x in np.random.default_rng(0).integers(50, 1100, (150, 2)):
            blobs[:, y - 4:y + 5, x - 4:x + 5] += 0.01
        self.assertGreater(self.q(blobs)["added"], 1e-3)

    def test_starless_only(self):
        q_sl = starsep.removal_quality(None, self.S.levels)
        q_full = starsep.removal_quality(None, self.F.levels)
        self.assertLess(q_sl["peaks_per_mp"], 0.3 * q_full["peaks_per_mp"])
        self.assertIn("compact peaks", starsep.quality_text(q_sl))


if __name__ == "__main__":
    unittest.main()
