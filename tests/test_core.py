# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Core tests: curve math, auto-solvers, engine paths, file I/O.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stretchlab import curves as cv  # noqa: E402
from stretchlab import engine, fileio, metrics  # noqa: E402
from stretchlab.demo import make_demo  # noqa: E402
from stretchlab.image import AstroImage  # noqa: E402
from stretchlab.stretches import REGISTRY  # noqa: E402

X = np.linspace(0, 1, 20001)


def _monotone(y, tol=1e-9):
    return bool(np.all(np.diff(y) >= -tol))


class CurveMath(unittest.TestCase):
    def test_mtf(self):
        for m in (0.001, 0.1, 0.5, 0.9):
            self.assertAlmostEqual(float(cv.mtf(m, m)), 0.5, places=9)
            self.assertAlmostEqual(float(cv.mtf(0.0, m)), 0.0)
            self.assertAlmostEqual(float(cv.mtf(1.0, m)), 1.0)
            self.assertTrue(_monotone(cv.mtf(X, m)))

    def test_mtf_midtone_solver(self):
        for xb, t in ((0.002, 0.25), (0.01, 0.15), (0.3, 0.6)):
            m = cv.mtf_midtone_for(xb, t)
            self.assertAlmostEqual(float(cv.mtf(xb, m)), t, places=9)

    def test_ghs_all_families(self):
        for b in (-3.0, -1.0, -0.4, 0.0, 1.0, 3.0, 9.0):
            for D, SP, LP, HP in ((5.0, 0.0, 0.0, 1.0), (40.0, 0.05, 0.02, 0.8),
                                  (300.0, 0.003, 0.0, 1.0)):
                y = cv.ghs(X, D, b, SP, LP, HP)
                self.assertAlmostEqual(y[0], 0.0, places=9, msg=(b, D))
                self.assertAlmostEqual(y[-1], 1.0, places=9, msg=(b, D))
                self.assertTrue(_monotone(y), msg=(b, D, SP))
                self.assertLess(np.abs(np.diff(y)).max(), 0.05, msg=("continuity", b, D))

    def test_ghs_identity_at_zero_D(self):
        np.testing.assert_allclose(cv.ghs(X, 0.0, 2.0, 0.1), X)

    def test_other_curves_monotone_and_bounded(self):
        for y in (cv.asinh_stretch(X, 500), cv.hypermetric(X, 3000, 6), cv.log_stretch(X, 1e4),
                  cv.masked_stretch(X, 0.3, 50), cv.rnc_root(X, 0.003, 5, 2, 0.12)):
            self.assertTrue(_monotone(y))
            self.assertGreaterEqual(y.min(), -1e-12)
            self.assertLessEqual(y.max(), 1 + 1e-9)

    def test_masked_solver(self):
        m = cv.masked_midtone_for(0.004, 0.15, 80)
        self.assertAlmostEqual(float(cv.masked_stretch(np.array([0.004]), m, 80)[0]), 0.15, 3)

    def test_pchip_monotone(self):
        f = cv.pchip([0, 0.1, 0.2, 0.6, 1], [0, 0.1, 0.35, 0.8, 1])
        self.assertTrue(_monotone(f(X)))
        self.assertAlmostEqual(float(f(0.2)), 0.35)


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = AstroImage(make_demo(300, 450, seed=3))
        cls.img.build_pyramid(min_side=32)
        engine.warmup()

    def test_every_stretch_every_mode(self):
        for key in REGISTRY:
            for mode in ("linked", "unlinked", "luminance"):
                prep = engine.prepare(self.img.stats, key, {"color": mode})
                self.assertTrue(np.isfinite(prep.tables).all(), (key, mode))
                out = engine.apply(self.img.levels[1], prep)
                self.assertEqual(out.dtype, np.uint8)
                m = metrics.compute(self.img.stats, prep)
                self.assertTrue(0 <= m["score"] <= 100)

    def test_auto_targets_hit(self):
        """Auto parameters put the (linked) image median exactly on the target."""
        med = float(np.mean([c.median for c in self.img.stats.channels]))
        for key in ("stf", "ghs", "asinh", "hms", "log", "stat", "masked", "clhe"):
            prep = engine.prepare(self.img.stats, key, {"color": "linked", "target": 0.2})
            y = float(engine.curve_points(prep, np.array([med]))[0, 0])
            self.assertAlmostEqual(y, 0.2, delta=0.01, msg=key)

    def test_two_point_targets_hit(self):
        """Single-knob curves with a bright target hit both the sky and the bright
        anchor, stay monotone and never darken the white end."""
        stats = self.img.stats
        med = float(np.mean([c.median for c in stats.channels]))
        for key, sky_key in (("asinh", "target"), ("log", "target"), ("hms", "target"),
                             ("rnc", "sky")):
            prep = engine.prepare(stats, key, {"color": "linked", sky_key: 0.17,
                                               "hi": 0.85, "hi_pct": 99.5})
            ns = stats.linked([float(b) for b in prep.bp])
            bright = cv.bright_anchor(ns, 99.5) * (1 - prep.bp[0]) + prep.bp[0]
            y = engine.curve_points(prep, np.array([med, bright]))[0]
            self.assertAlmostEqual(float(y[0]), 0.17, delta=0.01, msg=key)
            self.assertAlmostEqual(float(y[1]), 0.85, delta=0.02, msg=key)
            curve = engine.curve_points(prep, X)[0]
            self.assertTrue(_monotone(curve, 1e-6), key)
            self.assertLessEqual(prep.resolved["white_point"], 1.0, key)

    def test_root_reaches_sky_with_weak_root(self):
        """A weak root cannot lift the sky on its own; the final MTF must."""
        med = float(np.mean([c.median for c in self.img.stats.channels]))
        for root in (1.5, 2.0, 5.0):
            for hi in (0.0, 0.85):
                prep = engine.prepare(self.img.stats, "rnc",
                                      {"color": "linked", "root": root, "sky": 0.16, "hi": hi})
                y = float(engine.curve_points(prep, np.array([med]))[0, 0])
                self.assertAlmostEqual(y, 0.16, delta=0.01, msg=(root, hi))

    def test_numba_matches_numpy(self):
        if not engine.HAVE_NUMBA:
            self.skipTest("numba not installed")
        crop = self.img.data[:, 10:200, 20:300]
        for key, p in (("stf", {}), ("hms", {}), ("ghs", {"saturation": 1.5}),
                       ("asinh", {"color": "unlinked", "contrast": 0.4})):
            prep = engine.prepare(self.img.stats, key, p)
            for fin in (prep.fin_u8, prep.fin_f):
                a = engine.apply(crop, prep, fin=fin)
                b = engine._numpy_apply(crop, prep, fin)
                tol = 1 if fin.dtype == np.uint8 else 2e-3
                self.assertLessEqual(float(np.abs(a.astype(float) - b.astype(float)).max()), tol,
                                     (key, fin.dtype))

    def test_mono(self):
        mono = AstroImage(np.ascontiguousarray(self.img.data[1:2]))
        for key in REGISTRY:
            out = engine.apply(mono.data, engine.prepare(mono.stats, key, {}))
            self.assertEqual(out.shape[-1], 1)

    def test_torch_matches_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from stretchlab import gpu
        for key, p in (("hms", {}), ("stat", {"saturation": 1.3}), ("stf", {"color": "unlinked"})):
            prep = engine.prepare(self.img.stats, key, p, n=engine.N_EXPORT,
                                  n_out=engine.N_OUT_EXPORT)
            a = engine.apply(self.img.data, prep, out_dtype=np.float32)
            b = gpu._apply_torch(self.img.data, prep, torch.device("cpu"))
            self.assertLess(float(np.abs(a - b).max()), 2e-3, key)

    def test_region_covers_request(self):
        arr, rect = self.img.region(10.3, 20.7, 200.2, 150.9, 0.3)
        self.assertLessEqual(rect[0], 10.3)
        self.assertLessEqual(rect[1], 20.7)
        self.assertGreaterEqual(rect[2], 200.2 - 4)
        self.assertGreater(arr.shape[1], 0)


class FileIO(unittest.TestCase):
    def test_fits_float_roundtrip_and_orientation(self):
        rng = np.random.default_rng(0)
        hwc = rng.random((37, 53, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.fits")
            fileio.write_fits(p, hwc)
            back = fileio.load(p).data
            np.testing.assert_array_equal(np.moveaxis(back, 0, -1), hwc)
            from astropy.io import fits
            raw = fits.getdata(p, memmap=False)   # FITS convention: bottom row first
            np.testing.assert_allclose(raw[:, ::-1], np.moveaxis(hwc, -1, 0))

    def test_fits_u16(self):
        vals = np.array([[0, 1, 32768, 65535]], np.uint16)
        hdr = "".join(c.ljust(80) for c in [
            "SIMPLE  =                    T", "BITPIX  =                   16",
            "NAXIS   =                    2", "NAXIS1  =                    4",
            "NAXIS2  =                    1", "BZERO   =                32768", "END"])
        hdr += " " * ((2880 - len(hdr) % 2880) % 2880)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "u.fits")
            with open(p, "wb") as f:
                f.write(hdr.encode())
                f.write((vals.astype(np.int32) - 32768).astype(">i2").tobytes())
                f.write(b"\0" * (2880 - 8))
            got = fileio.load(p).data[0, 0]
        np.testing.assert_allclose(got, vals[0] / 65535.0, atol=1e-7)

    def test_tiff_roundtrip(self):
        try:
            import tifffile  # noqa: F401
        except ImportError:
            self.skipTest("tifffile not installed")
        hwc = np.linspace(0, 1, 2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.tif")
            fileio.save(p, hwc)
            back = np.moveaxis(fileio.load(p).data, 0, -1)
        self.assertLess(float(np.abs(back - hwc).max()), 1 / 65535 + 1e-7)


if __name__ == "__main__":
    unittest.main()
