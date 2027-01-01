# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Star-separated stretching: recombination identity, kernels, metrics, detection.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretchlab import engine, starsep  # noqa: E402
from stretchlab.demo import make_demo_pair  # noqa: E402
from stretchlab.image import AstroImage  # noqa: E402
from stretchlab.stretches import REGISTRY  # noqa: E402


class StarSeparated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        full, sl = make_demo_pair(300, 450, seed=3)
        cls.full = AstroImage(full)
        cls.sl = AstroImage(sl)
        cls.samples = starsep.aligned_samples(full, sl)
        engine.warmup()

    def plan(self, key="ghs", **kw):
        p = {"sx_mode": "composite", **kw}
        return starsep.prepare(self.full.stats, self.sl.stats, key, p)

    def test_identity_when_curves_match(self):
        """screen(G(sl), unscreen(G(full), G(sl))) == G(full), and the same for add.

        Screen cannot darken a channel that is already 1, so where G(starless)
        saturates and a star *lowers* that channel (luminance mode) only add is
        exact; those pixels are excluded for screen."""
        for key in ("ghs", "stf", "asinh", "hms"):
            for blend in ("screen", "add"):
                plan = self.plan(key, sx_blend=blend)
                same = replace(plan, s=plan.g)         # starless curve == star curve
                out = starsep.render(self.full.data, self.sl.data, same, np.float32)
                ref = engine.apply(self.full.data, plan.g, out_dtype=np.float32)
                ok = np.ones(ref.shape, bool)
                if blend == "screen":
                    ok = engine.apply(self.sl.data, plan.g, out_dtype=np.float32) < 0.9999
                    self.assertGreater(float(ok.mean()), 0.95, key)
                self.assertLess(float(np.abs(out - ref)[ok].max()), 2e-4, (key, blend))

    def test_numba_matches_numpy(self):
        if not starsep.HAVE_KERNEL:
            self.skipTest("numba not installed")
        rng = np.random.default_rng(1)
        a, b, s = (rng.random((40, 60, 3), dtype=np.float32) for _ in range(3))
        b *= 0.9
        for mode in ("composite", "stars"):
            for blend in (0, 1):
                for sat, k in ((1.0, 1.0), (1.6, 0.7)):
                    plan = starsep.Plan(mode, None, None, blend, k, sat,
                                        np.array([0.3, 0.5, 0.2], np.float32))
                    for dt, tol in ((np.float32, 1e-5), (np.uint8, 1)):
                        o1 = starsep.compose(s, a, b, plan, np.empty(a.shape, dt))
                        o2 = starsep._compose_numpy(s, a, b, mode == "stars", blend, k, sat,
                                                    plan.weights, np.empty(a.shape, dt))
                        self.assertLessEqual(
                            float(np.abs(o1.astype(float) - o2.astype(float)).max()), tol,
                            (mode, blend, sat, dt))

    def test_starless_stats_drive_the_stretch(self):
        """The starless curve is solved on starless statistics: its bright anchor
        sits on the nebula, so the white point is lower than on the full image."""
        p = {"sx_mode": "composite", "hi": 0.85}
        plan = starsep.prepare(self.full.stats, self.sl.stats, "asinh", p)
        full = engine.prepare(self.full.stats, "asinh", p)
        self.assertLess(plan.s.resolved["white_point"], full.resolved["white_point"])

    def test_layers_render(self):
        crop = (slice(None), slice(20, 140), slice(30, 200))
        for mode in ("composite", "starless", "stars"):
            plan = self.plan("hms", sx_mode=mode)
            out = starsep.render(self.full.data[crop], self.sl.data[crop], plan)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.shape, (120, 170, 3))
        stars = starsep.render(self.full.data, self.sl.data, self.plan(sx_mode="stars"),
                               np.float32)
        self.assertLess(float(np.median(stars)), 0.01)          # black background
        self.assertGreater(float(stars.max()), 0.5)             # but bright stars

    def test_render_full_matches_render(self):
        plan = self.plan("asinh", sx_stars="masked", sx_strength=0.8, sx_star_sat=1.4)
        a = starsep.render_full(self.full.data, self.sl.data, plan)
        b = starsep.render(self.full.data, self.sl.data, plan, np.float32, parallel=False)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_star_curves_and_strength(self):
        """Gentler star curves and lower strength cover less of the frame."""
        area = {}
        for name, kw in (("match", {}), ("asinh", {"sx_stars": "asinh", "sx_star_target": 0.06}),
                         ("weak", {"sx_strength": 0.3})):
            plan = self.plan("ghs", **kw)
            area[name] = starsep.evaluate(self.samples, plan.main, plan)["star_area"]
        self.assertGreater(area["match"], 0.0)
        self.assertLess(area["asinh"], area["match"])
        self.assertLess(area["weak"], area["match"])

    def test_evaluate_full_vs_layers(self):
        prep = engine.prepare(self.full.stats, "ghs", {})
        m_full = starsep.evaluate(self.samples, prep, None)
        m_sl = starsep.evaluate(self.samples, *(lambda p: (p.main, p))(self.plan(sx_mode="starless")))
        self.assertGreater(m_full["star_area"], 0.0)
        self.assertNotIn("star_area", m_sl)              # a starless frame has no stars
        self.assertEqual((m_full["profile"], m_sl["profile"]), ("image", "starless"))
        for m in (m_full, m_sl):
            self.assertTrue(0 <= m["score"] <= 100)

    def test_every_stretch_composite(self):
        for key in REGISTRY:
            plan = self.plan(key)
            out = starsep.render(self.full.levels[0][:, :64, :64], self.sl.data[:, :64, :64], plan)
            self.assertTrue(np.isfinite(plan.s.tables).all(), key)
            self.assertEqual(out.shape, (64, 64, 3))

    def test_mono(self):
        f = AstroImage(np.ascontiguousarray(self.full.data[1:2]))
        s = AstroImage(np.ascontiguousarray(self.sl.data[1:2]))
        plan = starsep.prepare(f.stats, s.stats, "stf", {"sx_mode": "composite",
                                                         "sx_star_sat": 1.5})
        self.assertEqual(starsep.render(f.data, s.data, plan).shape[-1], 1)

    def test_region_max_level_aligns_layers(self):
        a = AstroImage(self.full.data.copy())
        b = AstroImage(self.sl.data.copy())
        a.build_pyramid(min_side=32)                 # b has no pyramid yet
        maxl = min(len(a.levels), len(b.levels)) - 1
        ra, rect_a = a.region(0, 0, 450, 300, 0.25, max_level=maxl)
        rb, rect_b = b.region(0, 0, 450, 300, 0.25, max_level=maxl)
        self.assertEqual(ra.shape, rb.shape)
        self.assertEqual(rect_a, rect_b)

    def test_find_starless_and_check(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("M45.fit", "starless_M45.fit", "M45_starless.tif", "starless_M31.fit",
                         "notes_starless_M45.txt"):
                open(os.path.join(d, name), "wb").close()
            found = sorted(os.path.basename(p) for p in starsep.find_starless(
                os.path.join(d, "M45.fit")))
            self.assertEqual(found, ["M45_starless.tif", "starless_M45.fit"])
            self.assertEqual(starsep.find_starless(os.path.join(d, "starless_M45.fit")), [])
        with self.assertRaises(ValueError):
            starsep.check_aligned(self.full.data, self.sl.data[:, :10])

    def test_starnet_prestretch_roundtrip(self):
        """The StarNet wrapper's autostretch is inverted exactly (up to 16-bit)."""
        from stretchlab import starnet
        params = starnet.autostretch_params(self.full.data)
        y = starnet.stretch(self.full.data, params)
        sky = float(np.median(y[1]))
        self.assertAlmostEqual(sky, starnet.TARGET, delta=0.02)
        q = np.round(y * 65535) / 65535
        back = starnet.unstretch(q, params)
        lo = min(p[0] for p in params)
        above = self.full.data > lo + 1e-4           # the black point clips what is below
        rel = np.abs(back - self.full.data)[above] / self.full.data[above]
        self.assertLess(float(np.percentile(rel, 99.9)), 0.01)

    def test_compare_cli(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if sys.platform == "win32":
            os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
        from stretchlab import compare, fileio
        with tempfile.TemporaryDirectory() as d:
            fp = os.path.join(d, "demo.fit")
            fileio.write_fits(fp, np.moveaxis(self.full.data, 0, -1))
            fileio.write_fits(os.path.join(d, "starless_demo.fit"), np.moveaxis(self.sl.data, 0, -1))
            out = os.path.join(d, "out")
            rc = compare.main([fp, "--stretch", "stf,hms", "--stars", "asinh", "--layers",
                               "--width", "200", "--crop-size", "64", "--out", out])
            self.assertEqual(rc, 0)
            files = set(os.listdir(out))
            for f in ("index.html", "overview.jpg", "crops_1.jpg", "metrics.csv",
                      "00_stf_full.jpg", "01_hms_sep0.jpg", "01_hms_stars_crop1.jpg"):
                self.assertIn(f, files)
            import csv
            with open(os.path.join(out, "metrics.csv"), encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2 * 4)
            self.assertEqual([r["profile"] for r in rows[:4]],
                             ["image", "image", "starless", "stars"])
            self.assertTrue(rows[2]["core"] and not rows[2]["star_area"])
            self.assertTrue(rows[3]["floor"] and "penalties" in rows[0])

    def test_settings_defaults(self):
        sp = starsep.settings({"sx_mode": "stars"})
        self.assertEqual(sp["sx_mode"], "stars")
        self.assertEqual(sp["sx_blend"], "screen")
        self.assertEqual(starsep.mode_of({}), "full")
        self.assertEqual(starsep.mode_of({"sx_mode": "bogus"}), "full")


if __name__ == "__main__":
    unittest.main()
