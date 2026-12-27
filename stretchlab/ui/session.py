# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Application state and background work.

All heavy work (loading, preparing variants, rendering viewports, export)
runs on a thread pool.  Results come back to the GUI thread through
:class:`Bus`.  Every producer uses *latest-wins coalescing*: while a job for a
target is running, newer requests only set a dirty flag, so a fast slider
drag never builds a queue - you always see the newest state.
"""
from __future__ import annotations

import itertools
import json
import os
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from .. import engine, fileio, gpu, metrics
from ..image import AstroImage
from ..stretches import COMMON_PARAMS, DEFAULT_GALLERY, REGISTRY

_COMMON_KEYS = {p.key for p in COMMON_PARAMS}


class Bus(QObject):
    call = Signal(object)

    def __init__(self):
        super().__init__()
        self.call.connect(self._run)

    @Slot(object)
    def _run(self, payload):
        fn, arg = payload
        try:
            fn(arg)
        except RuntimeError as e:          # target widget already deleted
            if "deleted" not in str(e):
                raise


@dataclass(eq=False)
class Variant:
    uid: int
    key: str
    params: dict
    label: str | None = None
    prepared: engine.Prepared | None = None
    metrics: dict | None = None
    busy: bool = False
    dirty: bool = False

    @property
    def name(self) -> str:
        return self.label or REGISTRY[self.key].name

    def snapshot(self):
        return (self.key, dict(self.params), self.label)


class Session(QObject):
    imageChanged = Signal()
    variantsChanged = Signal()
    variantUpdated = Signal(int)      # new prepared curve -> re-render
    metricsUpdated = Signal(int)      # metrics only -> repaint overlays/panel
    selectionChanged = Signal(int)
    referenceChanged = Signal()
    message = Signal(str)
    busy = Signal(bool)

    def __init__(self):
        super().__init__()
        self.pool = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1),
                                       thread_name_prefix="stretchlab")
        self.bus = Bus()
        self.image: AstroImage | None = None
        self.variants: list[Variant] = []
        self.selected_uid: int | None = None
        self.history: list[list[tuple]] = []
        self.reference: engine.Prepared | None = None
        self.reference_active = False
        self._uids = itertools.count(1)
        self._jobs = 0
        self.siril = None

    # ------------------------------------------------------------------ jobs
    def submit(self, fn, *args, on_done=None, on_error=None, track=False):
        if track:
            self._jobs += 1
            self.busy.emit(True)

        def job():
            try:
                res = fn(*args)
                if on_done is not None:
                    self.bus.call.emit((on_done, res))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.bus.call.emit((on_error or self._error, e))
            finally:
                if track:
                    self.bus.call.emit((self._job_done, None))
        return self.pool.submit(job)

    def _job_done(self, _):
        self._jobs -= 1
        if self._jobs <= 0:
            self._jobs = 0
            self.busy.emit(False)

    def _error(self, e: Exception):
        self.message.emit(f"Error: {e}")

    # ----------------------------------------------------------------- image
    def open_file(self, path: str):
        t0 = time.perf_counter()
        self.message.emit(f"Loading {os.path.basename(path)} …")

        def load():
            img = fileio.load(path, progress=lambda s: self.bus.call.emit((self.message.emit, s)))
            return AstroImage(img.data, img.meta, os.path.basename(path)), t0
        self.submit(load, on_done=self._loaded, track=True)

    def load_demo(self):
        t0 = time.perf_counter()
        self.message.emit("Generating synthetic linear demo image …")
        cache = os.path.join(tempfile.gettempdir(), "stretchlab_demo_v1.fits")

        def make():
            if os.path.exists(cache):
                img = fileio.load(cache)
            else:
                from ..demo import make_demo
                data = make_demo()
                fileio.write_fits(cache, np.moveaxis(data, 0, -1))
                img = fileio.load(cache)
            return AstroImage(img.data, img.meta, "demo (synthetic)"), t0
        self.submit(make, on_done=self._loaded, track=True)

    def load_array(self, data: np.ndarray, meta: dict, name: str):
        self._loaded((AstroImage(data, meta, name), time.perf_counter()))

    def _loaded(self, res):
        img, t0 = res
        self.image = img
        self.reference = engine.prepare(img.stats, "stf", {})
        if not self.variants:
            self._set_gallery([(k, dict(p), lbl) for k, p, lbl in DEFAULT_GALLERY], push=False)
        else:
            for v in self.variants:
                v.prepared = v.metrics = None
                self.prepare(v)
        self.imageChanged.emit()
        self.message.emit(f"Loaded {img.name}: {img.width}×{img.height}×{img.nch} "
                          f"in {time.perf_counter() - t0:.2f} s - building preview pyramid …")

        def pyr(im=img):
            t = time.perf_counter()
            im.build_pyramid()
            return im, time.perf_counter() - t
        self.submit(pyr, on_done=self._pyramid_done, track=True)

    def _pyramid_done(self, res):
        img, dt = res
        if img is self.image:
            self.imageChanged.emit()
            self.message.emit(f"{img.name}: {img.width}×{img.height}×{img.nch} · "
                              f"pyramid {len(img.levels)} levels in {dt:.2f} s · "
                              f"{'numba' if engine.HAVE_NUMBA else 'numpy'} kernels · "
                              f"export: {gpu.backend_name()}")

    # -------------------------------------------------------------- variants
    def variant(self, uid: int | None) -> Variant | None:
        for v in self.variants:
            if v.uid == uid:
                return v
        return None

    @property
    def selected(self) -> Variant | None:
        return self.variant(self.selected_uid)

    def prepare(self, v: Variant):
        if self.image is None:
            return
        if v.busy:
            v.dirty = True
            return
        v.busy = True
        img, key, params = self.image, v.key, dict(v.params)

        def show(res, v=v):              # frame first, metrics follow
            im, prep = res
            if im is self.image and v in self.variants:
                v.prepared = prep
                self.variantUpdated.emit(v.uid)

        def work():
            prep = engine.prepare(img.stats, key, params)
            self.bus.call.emit((show, (img, prep)))
            return img, prep, metrics.compute(img.stats, prep)

        def done(res, v=v):
            v.busy = False
            im, prep, m = res
            if im is self.image and v in self.variants and v.prepared is prep:
                v.metrics = m
                self.metricsUpdated.emit(v.uid)
            if v.dirty:
                v.dirty = False
                self.prepare(v)

        def fail(e, v=v):
            v.busy = False
            v.dirty = False
            self._error(e)
        self.submit(work, on_done=done, on_error=fail)

    def _new_variant(self, key, params, label=None) -> Variant:
        p = REGISTRY[key].defaults()
        p.update(params)
        return Variant(next(self._uids), key, p, label)

    def _set_gallery(self, items, push=True, select_index=0):
        if push and self.variants:
            self.history.append([v.snapshot() for v in self.variants])
            del self.history[:-30]
        self.variants = [self._new_variant(k, p, lbl) for k, p, lbl in items]
        self.variantsChanged.emit()
        for v in self.variants:
            self.prepare(v)
        if self.variants:
            self.select(self.variants[min(select_index, len(self.variants) - 1)].uid)

    def select(self, uid: int):
        if self.variant(uid) is None:
            return
        self.selected_uid = uid
        self.selectionChanged.emit(uid)

    def select_step(self, step: int):
        if not self.variants:
            return
        idx = next((i for i, v in enumerate(self.variants) if v.uid == self.selected_uid), 0)
        self.select(self.variants[(idx + step) % len(self.variants)].uid)

    def set_param(self, uid: int, key: str, value):
        v = self.variant(uid)
        if v is None:
            return
        v.params[key] = value
        self.prepare(v)

    def set_stretch(self, uid: int, key: str):
        v = self.variant(uid)
        if v is None or v.key == key:
            return
        new = REGISTRY[key].defaults()
        for k in _COMMON_KEYS:          # keep the user's colour/finish settings
            if k in v.params and k not in REGISTRY[key].overrides:
                new[k] = v.params[k]
        v.key, v.params, v.label = key, new, None
        v.prepared = v.metrics = None
        self.variantsChanged.emit()
        self.selectionChanged.emit(uid)
        self.prepare(v)

    def reset_params(self, uid: int):
        v = self.variant(uid)
        if v:
            v.params = REGISTRY[v.key].defaults()
            self.selectionChanged.emit(uid)
            self.prepare(v)

    def add_variant(self, key: str, params: dict | None = None, label=None):
        v = self._new_variant(key, params or {}, label)
        self.variants.append(v)
        self.variantsChanged.emit()
        self.prepare(v)
        self.select(v.uid)

    def duplicate(self, uid: int):
        v = self.variant(uid)
        if v is None:
            return
        idx = self.variants.index(v)
        nv = Variant(next(self._uids), v.key, dict(v.params), (v.name + " (copy)"))
        self.variants.insert(idx + 1, nv)
        self.variantsChanged.emit()
        self.prepare(nv)
        self.select(nv.uid)

    def remove(self, uid: int):
        v = self.variant(uid)
        if v is None or len(self.variants) <= 1:
            return
        idx = self.variants.index(v)
        self.variants.remove(v)
        self.variantsChanged.emit()
        self.select(self.variants[min(idx, len(self.variants) - 1)].uid)

    def sweep(self, uid: int):
        """Replace the gallery with a parameter grid around the selected variant."""
        v = self.variant(uid)
        if v is None:
            return
        st = REGISTRY[v.key]
        if not st.sweep:
            self.message.emit(f"{st.name} has no sweep axes")
            return
        axes = st.sweep[:2]
        items = []
        for combo in itertools.product(*[vals for _, vals in axes]):
            p = dict(v.params)
            parts = []
            for (k, _), val in zip(axes, combo):
                p[k] = val
                parts.append(f"{k}={val:g}")
            items.append((v.key, p, f"{st.short} " + " ".join(parts)))
        self._set_gallery(items, select_index=len(items) // 2)
        self.message.emit(f"Sweep of {st.name}: {' × '.join(k for k, _ in axes)} "
                          f"- Backspace returns to the previous gallery")

    def sort_by_score(self):
        if not self.variants:
            return
        self.variants.sort(key=lambda v: -(v.metrics or {}).get("score", -1))
        self.variantsChanged.emit()
        self.select(self.variants[0].uid)

    def back(self):
        if not self.history:
            self.message.emit("No previous gallery")
            return
        items = self.history.pop()
        self._set_gallery(items, push=False)

    def reset_gallery(self):
        self._set_gallery([(k, dict(p), lbl) for k, p, lbl in DEFAULT_GALLERY])

    def save_gallery(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump([dict(stretch=k, params=p, label=lbl)
                       for k, p, lbl in (v.snapshot() for v in self.variants)], f, indent=1)

    def load_gallery(self, path: str):
        with open(path, encoding="utf-8") as f:
            items = [(d["stretch"], d.get("params", {}), d.get("label"))
                     for d in json.load(f) if d.get("stretch") in REGISTRY]
        if items:
            self._set_gallery(items)

    def set_reference(self, on: bool):
        if on != self.reference_active:
            self.reference_active = on
            self.referenceChanged.emit()

    # ---------------------------------------------------------------- output
    def render_full(self, v: Variant) -> np.ndarray:
        """Full-resolution, high-precision float32 (H, W, C) output."""
        prep = engine.prepare(self.image.stats, v.key, dict(v.params),
                              n=engine.N_EXPORT, n_out=engine.N_OUT_EXPORT)
        return gpu.apply_full(self.image.data, prep)

    def history_lines(self, v: Variant) -> list[str]:
        p = ", ".join(f"{k}={val}" for k, val in v.params.items())
        return [f"StretchLab {v.name} [{v.key}]", p]

    def export(self, uid: int, path: str):
        v = self.variant(uid)
        if v is None or self.image is None:
            return
        t0 = time.perf_counter()
        self.message.emit(f"Exporting {v.name} at full resolution …")

        def work():
            out = self.render_full(v)
            t1 = time.perf_counter()
            fileio.save(path, out, self.history_lines(v))
            return t1 - t0, time.perf_counter() - t1

        def done(r):
            self.message.emit(f"Saved {os.path.basename(path)} - stretch {r[0]:.2f} s, "
                              f"write {r[1]:.2f} s ({gpu.backend_name()})")
        self.submit(work, on_done=done, track=True)

    def send_to_siril(self, uid: int):
        v = self.variant(uid)
        if v is None or self.siril is None:
            return
        self.message.emit(f"Sending {v.name} to Siril …")

        def work():
            self.siril.send(self.render_full(v), f"StretchLab: {v.name}")
        self.submit(work, on_done=lambda _: self.message.emit("Sent to Siril (undo available "
                                                              "in Siril)"), track=True)

    def load_from_siril(self):
        if self.siril is None:
            return
        self.message.emit("Fetching image from Siril …")

        def work():
            data, meta = self.siril.get_image()
            return AstroImage(data, meta, "Siril image"), time.perf_counter()
        self.submit(work, on_done=self._loaded, track=True)

    def probe(self, v: Variant | None, ix: float, iy: float):
        """Raw and displayed values at an image pixel."""
        img = self.image
        if img is None:
            return None
        x, y = int(ix), int(iy)
        if not (0 <= x < img.width and 0 <= y < img.height):
            return None
        raw = img.data[:, y:y + 1, x:x + 1]
        out = None
        if v is not None and v.prepared is not None:
            out = engine.apply(raw, v.prepared, parallel=False)[0, 0]
        return x, y, raw[:, 0, 0].copy(), out
