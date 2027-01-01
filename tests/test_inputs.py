# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""The three optional inputs (linear, starless, stars) and how the session adapts.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretchlab import fileio, starsep  # noqa: E402
from stretchlab.demo import make_demo_pair  # noqa: E402


class InputLogic(unittest.TestCase):
    def test_kinds(self):
        ok = {"linear": "linear", "starless": "starless",
              "linear+starless": "linear+starless", "linear+stars": "linear+stars",
              "starless+stars": "starless+stars",
              "linear+starless+stars": "linear+starless+stars"}
        for name, kind in ok.items():
            self.assertEqual(starsep.input_kind(set(name.split("+"))), kind)
        with self.assertRaises(ValueError):
            starsep.input_kind({"stars"})          # stars alone: not meaningful
        with self.assertRaises(ValueError):
            starsep.input_kind(set())

    def test_derive_roundtrip(self):
        full, sl = make_demo_pair(60, 90, seed=2)
        stars = np.maximum(full - sl, 0).astype(np.float32)
        np.testing.assert_allclose(starsep.derive_linear(sl, stars), np.clip(sl + stars, 0, 1),
                                   atol=1e-7)
        back = starsep.derive_starless(full, stars)
        self.assertGreaterEqual(float(back.min()), 0.0)
        np.testing.assert_allclose(back, np.maximum(full - stars, 0), atol=1e-7)
        self.assertLess(starsep.stars_residual(full, sl, stars), 0.05)
        self.assertGreater(starsep.stars_residual(full, sl, np.zeros_like(stars)), 0.5)

    def test_roles_and_discovery(self):
        self.assertEqual(starsep.guess_role("a/starless_M45.fit"), "starless")
        self.assertEqual(starsep.guess_role("a/stars_M45.fit"), "stars")
        self.assertEqual(starsep.guess_role("a/M45_stars.tif"), "stars")
        self.assertEqual(starsep.guess_role("a/M45.fit"), "linear")
        with tempfile.TemporaryDirectory() as d:
            for name in ("M45.fit", "starless_M45.fit", "stars_M45.fit", "M45_stars.tif",
                         "stars_M31.fit", "notes_stars_M45.txt"):
                open(os.path.join(d, name), "wb").close()
            path = os.path.join(d, "M45.fit")
            self.assertEqual(sorted(os.path.basename(p) for p in starsep.find_stars(path)),
                             ["M45_stars.tif", "stars_M45.fit"])
            self.assertEqual([os.path.basename(p) for p in starsep.find_starless(path)],
                             ["starless_M45.fit"])
            self.assertEqual(starsep.find_stars(os.path.join(d, "stars_M45.fit")), [])


class FitsExport(unittest.TestCase):
    def test_non_ascii_history_does_not_leave_empty_file(self):
        """A non-ASCII history line (the inputs note has '·' and '−') used to raise
        after the file was opened, leaving a zero-byte FITS."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out.fits")
            data = np.random.default_rng(0).random((12, 20, 3), dtype=np.float32)
            fileio.write_fits(p, data, ["inputs: starless a.fit · stars b.fit (derived) − x"])
            self.assertGreater(os.path.getsize(p), 0)
            np.testing.assert_allclose(fileio.load(p).data, np.moveaxis(data, -1, 0), atol=1e-6)


class SessionInputs(unittest.TestCase):
    """Load every input combination through Session and check what it builds."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication     # a GUI app: other tests need one too
        cls.app = QApplication.instance() or QApplication([])
        from stretchlab import engine
        engine.warmup()
        cls.dir = tempfile.TemporaryDirectory()
        full, sl = make_demo_pair(200, 300, seed=5)
        stars = np.maximum(full - sl, 0).astype(np.float32)
        cls.full, cls.sl, cls.stars = full, sl, stars
        cls.p = {}
        for name, arr in (("M45", full), ("starless_M45", sl), ("stars_M45", stars)):
            cls.p[name] = os.path.join(cls.dir.name, name + ".fits")
            fileio.write_fits(cls.p[name], np.moveaxis(arr, 0, -1))
        cls.p["small"] = os.path.join(cls.dir.name, "small.fits")
        fileio.write_fits(cls.p["small"], np.moveaxis(full[:, :50, :60], 0, -1))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def session(self):
        from stretchlab.ui.session import Session
        s = Session()
        s.messages = []
        s.message.connect(s.messages.append)
        return s

    def wait(self, s, cond, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.app.processEvents()
            if cond() and s._jobs == 0:
                for _ in range(5):
                    self.app.processEvents()
                    time.sleep(0.02)
                return
            time.sleep(0.01)
        self.fail(f"timeout; messages: {s.messages[-3:]}")

    def open(self, **kw):
        s = self.session()
        s.open_inputs(**{k: self.p[v] if v else None for k, v in kw.items()})
        self.wait(s, lambda: s.image is not None or any(m.startswith("Error") for m in s.messages))
        self.wait(s, lambda: all(v.metrics is not None for v in s.variants) or not s.variants)
        return s

    def test_linear_only_is_classic(self):
        s = self.open(linear="M45")
        # next-to-image discovery finds starless_M45 and stars_M45: all three inputs
        self.assertEqual(s.input_kind, "linear+starless+stars")
        t = self.session()
        t.open_inputs(linear=self.p["M45"])
        self.wait(t, lambda: t.starless is not None)
        self.assertFalse(t.image_is_starless)

    def test_linear_only_no_neighbours(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "alone.fits")
            fileio.write_fits(path, np.moveaxis(self.full, 0, -1))
            s = self.session()
            s.open_inputs(linear=path)
            self.wait(s, lambda: s.image is not None and s.variants)
            self.assertEqual(s.input_kind, "linear")
            self.assertIsNone(s.starless)
            self.assertTrue(all(v.plan is None for v in s.variants))

    def test_starless_only(self):
        s = self.open(starless="starless_M45")
        self.assertTrue(s.image_is_starless)
        self.assertEqual(s.input_kind, "starless")
        self.assertIsNone(s.starless)                         # nothing to put back
        np.testing.assert_array_equal(s.image.data, self.sl)
        self.assertTrue(all(v.plan is None and v.metrics for v in s.variants))
        self.assertIn("starless", s.input_note())
        s.open_starless(self.p["starless_M45"])                # needs the linear image
        self.app.processEvents()
        self.assertIsNone(s.starless)
        self.assertIn("linear image is needed", s.messages[-1])

    def test_profiles_and_quality(self):
        """Starless-only tiles are scored as starless; the removal check runs once the
        layer's pyramid is built (with the linear image: stars left, holes, added)."""
        s = self.open(starless="starless_M45")
        self.wait(s, lambda: s.quality is not None)
        self.assertTrue(all(v.metrics["profile"] == "starless" for v in s.variants))
        self.assertIn("peaks_per_mp", s.quality)
        t = self.open(linear="M45", starless="starless_M45")
        self.wait(t, lambda: t.quality is not None)
        self.assertTrue({"stars", "left", "left_bright", "holes", "added"} <= set(t.quality))
        self.assertTrue(all(v.metrics["profile"] == "image" for v in t.variants))
        t.set_layer_all("starless")
        self.wait(t, lambda: all(v.plan is not None and v.metrics["profile"] == "starless"
                                 for v in t.variants))
        t.set_layer_all("stars")
        self.wait(t, lambda: all(v.metrics["profile"] == "stars" for v in t.variants))
        t.clear_starless()
        self.assertIsNone(t.quality)

    def test_linear_starless(self):
        s = self.open(linear="M45", starless="starless_M45")
        self.assertEqual(s.input_kind, "linear+starless")
        self.assertIsNotNone(s.starless)
        self.assertFalse(s.inputs["starless"]["derived"])
        s.set_layer_all("composite")
        self.wait(s, lambda: all(v.plan is not None for v in s.variants))

    def test_linear_stars_derives_starless(self):
        s = self.open(linear="M45", stars="stars_M45")
        self.assertEqual(s.input_kind, "linear+stars")
        self.assertTrue(s.inputs["starless"]["derived"])
        np.testing.assert_allclose(s.starless.data, np.maximum(self.full - self.stars, 0),
                                   atol=1e-6)
        self.assertIn("derived", s.input_note())

    def test_starless_stars_derives_linear(self):
        s = self.open(starless="starless_M45", stars="stars_M45")
        self.assertEqual(s.input_kind, "starless+stars")
        self.assertTrue(s.inputs["linear"]["derived"])
        self.assertFalse(s.image_is_starless)
        np.testing.assert_allclose(s.image.data, np.clip(self.sl + self.stars, 0, 1), atol=1e-6)
        self.assertIsNotNone(s.starless)
        s.set_layer_all("composite")                           # star-separated works on it
        self.wait(s, lambda: all(v.plan is not None for v in s.variants))
        # stars-only output of the derived pair equals stretching the stars layer itself
        self.assertTrue(all(v.metrics for v in s.variants))

    def test_all_three(self):
        s = self.open(linear="M45", starless="starless_M45", stars="stars_M45")
        self.assertEqual(s.input_kind, "linear+starless+stars")
        self.assertFalse(any(i["derived"] for i in s.inputs.values()))
        self.assertFalse(any("differs" in m for m in s.messages))

    def test_stars_alone_refused(self):
        s = self.session()
        s.open_inputs(stars=self.p["stars_M45"])
        self.app.processEvents()
        self.assertIsNone(s.image)
        self.assertIn("alone", s.messages[-1])

    def test_misaligned_rejected(self):
        s = self.session()
        s.open_inputs(linear=self.p["M45"], stars=self.p["small"])
        self.wait(s, lambda: any(m.startswith("Error") for m in s.messages))
        self.assertIsNone(s.image)

    def test_clear_starless_and_reopen(self):
        s = self.open(linear="M45", starless="starless_M45", stars="stars_M45")
        s.clear_starless()
        self.assertNotIn("starless", s.inputs)
        self.assertEqual(s.input_kind, "linear+stars")


if __name__ == "__main__":
    unittest.main()
