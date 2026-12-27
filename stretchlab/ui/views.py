# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Viewports.

``ImageView`` renders exactly what it shows: it asks the image pyramid for the
level matching its zoom, crops the visible rect (+ margin), stretches only
those pixels in a worker, resamples to device resolution, and blits 1:1.
While a new frame is computing, the previous frame is drawn transformed to
the current pan/zoom, so interaction never waits for computation.

Accurate preview (default): the stretched level is ``OVERSAMPLE`` levels finer
than the display, within a pixel budget, and the stretched pixels are averaged
down to the screen.  Stretching binned (averaged) linear data instead makes
stars bigger and the sky smoother than the real image, because a stretch is a
concave curve: on the M45 test image the fast preview showed 4-5x more star
pixels than the full-resolution result (docs/SIDEBYSIDE.md).

``ViewGrid`` lays out one view per variant. Views share one ``ViewState`` in
sync mode, so zooming/panning any tile compares the same region everywhere.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .. import engine, starsep

MARGIN = 0.12          # extra crop around the visible rect (fraction of span)
MAX_SCALE = 32.0
OVERSAMPLE = 2         # accurate preview: stretch this many pyramid levels finer
BUDGET = 12_000_000    # ... but at most this many source pixels per frame
BUDGET_LAYERS = 4_000_000   # star-separated frames do three table passes


class ViewState(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.fit = True
        self.scale = 1.0
        self.cx = 0.0
        self.cy = 0.0

    def set(self, fit: bool, scale: float | None = None, cx: float | None = None,
            cy: float | None = None):
        self.fit = fit
        if scale is not None:
            self.scale = scale
        if cx is not None:
            self.cx = cx
        if cy is not None:
            self.cy = cy
        self.changed.emit()


def _qimage(buf: np.ndarray) -> QImage:
    h, w, c = buf.shape
    fmt = QImage.Format.Format_RGB888 if c == 3 else QImage.Format.Format_Grayscale8
    return QImage(buf.data, w, h, w * c, fmt)


def _render_job(arr, prep, out_w, out_h, dpr, rect):
    t0 = time.perf_counter()
    return _finish(engine.apply(arr, prep), out_w, out_h, rect, t0)


def _render_layers_job(arr, sarr, plan, out_w, out_h, dpr, rect):
    t0 = time.perf_counter()
    return _finish(starsep.render(arr, sarr, plan), out_w, out_h, rect, t0)


def _finish(buf, out_w, out_h, rect, t0):
    h, w = buf.shape[:2]
    if out_w < w * 0.98 or out_h < h * 0.98:          # average down in the worker
        buf = engine.area_resize(buf, max(1, out_w), max(1, out_h))
    img = _qimage(buf).copy()                           # detach from numpy buffer
    img.setDevicePixelRatio(1.0)
    return img, rect, (time.perf_counter() - t0) * 1e3


class ImageView(QWidget):
    clicked = Signal(int)
    activated = Signal(int)
    hovered = Signal(int, float, float)
    rendered = Signal(int, float)

    def __init__(self, session, uid: int, state: ViewState, parent=None):
        super().__init__(parent)
        self.session = session
        self.uid = uid
        self.state = state
        self.selected = False
        self.show_overlay = True
        self._img: QImage | None = None
        self._rect = None
        self._busy = False
        self._dirty = False
        self._alive = True
        self._drag = None
        self._last_ms = 0.0
        self.setMouseTracking(True)
        self.setMinimumSize(40, 30)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        state.changed.connect(self.request)

    # ---------------------------------------------------------------- state
    def dispose(self):
        self._alive = False
        try:
            self.state.changed.disconnect(self.request)
        except (RuntimeError, TypeError):
            pass

    def set_state(self, state: ViewState):
        if state is self.state:
            return
        try:
            self.state.changed.disconnect(self.request)
        except (RuntimeError, TypeError):
            pass
        self.state = state
        state.changed.connect(self.request)
        self.request()

    def invalidate(self):
        self._img = None
        self.request()

    def fit_scale(self) -> float:
        img = self.session.image
        if img is None:
            return 1.0
        return min(self.width() / img.width, self.height() / img.height)

    def effective(self):
        img = self.session.image
        if img is None or self.state.fit:
            return (self.fit_scale(), (img.width / 2 if img else 0), (img.height / 2 if img else 0))
        return self.state.scale, self.state.cx, self.state.cy

    def to_image(self, pos: QPointF):
        s, cx, cy = self.effective()
        return (pos.x() - self.width() / 2) / s + cx, (pos.y() - self.height() / 2) / s + cy

    def _plan(self):
        """(prepared, star-separated plan or None, label override or None)."""
        s = self.session
        if s.reference_active and self.selected and s.reference is not None:
            return s.reference, None, "REFERENCE (STF)"
        if s.flip_active and self.selected and s.flip is not None and s.flip[0] == self.uid:
            return s.flip[1], s.flip[2], s.flip[3]
        v = s.variant(self.uid)
        if v is None:
            return None, None, None
        return v.prepared, (v.plan if s.starless is not None else None), None

    # --------------------------------------------------------------- render
    def request(self, *_):
        if not self._alive or not self.isVisible() or self.session.image is None:
            return
        if self._busy:
            self._dirty = True
            return
        prep, plan, _ = self._plan()
        if prep is None:
            self.update()
            return
        img = self.session.image
        sl = self.session.starless if plan is not None else None
        s, cx, cy = self.effective()
        W, H = self.width(), self.height()
        if W < 2 or H < 2:
            return
        dpr = self.devicePixelRatioF()
        hw, hh = W / (2 * s), H / (2 * s)
        mx, my = hw * 2 * MARGIN, hh * 2 * MARGIN
        box = (cx - hw - mx, cy - hh - my, cx + hw + mx, cy + hh + my, s * dpr)
        maxl = None if sl is None else min(len(img.levels), len(sl.levels)) - 1
        over = OVERSAMPLE if self.session.accurate_preview else 0
        budget = BUDGET if sl is None else BUDGET_LAYERS
        arr, rect = img.region(*box, max_level=maxl, oversample=over, budget=budget)
        if arr is None:
            self._img = None
            self.update()
            return
        out_w = int(round((rect[2] - rect[0]) * s * dpr))
        out_h = int(round((rect[3] - rect[1]) * s * dpr))
        self._busy = True
        if sl is not None:
            sarr, _ = sl.region(*box, max_level=maxl, oversample=over, budget=budget)
            self.session.submit(_render_layers_job, arr, sarr, plan, out_w, out_h, dpr, rect,
                                on_done=self._done, on_error=self._failed)
        else:
            self.session.submit(_render_job, arr, prep, out_w, out_h, dpr, rect,
                                on_done=self._done, on_error=self._failed)

    def _done(self, res):
        if not self._alive:
            return
        self._busy = False
        self._img, self._rect, self._last_ms = res
        self.rendered.emit(self.uid, self._last_ms)
        self.update()
        if self._dirty:
            self._dirty = False
            self.request()

    def _failed(self, e):
        self._busy = False
        self._dirty = False
        self.session._error(e)

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(16, 16, 18))
        v = self.session.variant(self.uid)
        if self._img is not None and self._rect is not None and self.session.image is not None:
            s, cx, cy = self.effective()
            x0, y0, x1, y1 = self._rect
            W, H = self.width(), self.height()
            target = QRectF((x0 - cx) * s + W / 2, (y0 - cy) * s + H / 2,
                            (x1 - x0) * s, (y1 - y0) * s)
            dpr = self.devicePixelRatioF()
            ratio = self._img.width() / max(target.width() * dpr, 1e-6)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, ratio > 1.02)
            p.drawImage(target, self._img)
        elif v is not None and v.prepared is None:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "preparing …")
        if self.show_overlay and v is not None:
            self._overlay(p, v)
        if self.selected:
            p.setPen(QPen(QColor(74, 163, 255), 3))
            p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        p.end()

    def _overlay(self, p: QPainter, v):
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, min(10.0, self.width() / 45)))
        p.setFont(f)
        fm = p.fontMetrics()
        _, _, override = self._plan()
        name = override or v.name
        tag = starsep.LAYER_TAGS.get(v.layer) if self.session.starless is not None else None
        if tag and not override:
            name = f"{name} · {tag}"
        pad = 4
        tw = fm.horizontalAdvance(name) + 2 * pad
        p.fillRect(QRectF(0, 0, tw, fm.height() + 2 * pad), QColor(0, 0, 0, 150))
        p.setPen(QColor(235, 235, 235))
        p.drawText(QPointF(pad, pad + fm.ascent()), name)
        m = v.metrics
        if m:
            sc = f"{m['score']:.0f}"
            sw = fm.horizontalAdvance(sc) + 2 * pad
            col = QColor(80, 200, 120) if m["score"] >= 85 else (
                QColor(230, 190, 70) if m["score"] >= 65 else QColor(230, 90, 80))
            p.fillRect(QRectF(self.width() - sw, 0, sw, fm.height() + 2 * pad), QColor(0, 0, 0, 150))
            p.setPen(col)
            p.drawText(QPointF(self.width() - sw + pad, pad + fm.ascent()), sc)
            if self.width() > 260:
                line = (f"bg {m['bg']:.2f}  lift {m['lift']:.2f}  noise {m['noise']:.3f}  "
                        f"crush {100 * m['crushed']:.1f}%  blown {100 * m['blown']:.2f}%")
                if "star_area" in m and self.width() > 340:
                    line += f"  stars {100 * m['star_area']:.1f}%"
                lw = fm.horizontalAdvance(line) + 2 * pad
                y = self.height() - fm.height() - 2 * pad
                p.fillRect(QRectF(0, y, lw, fm.height() + 2 * pad), QColor(0, 0, 0, 130))
                p.setPen(QColor(200, 200, 200))
                p.drawText(QPointF(pad, y + pad + fm.ascent()), line)

    # ------------------------------------------------------------- events
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.request()

    def showEvent(self, e):
        super().showEvent(e)
        self.request()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.uid)
            self._drag = (e.position(), self.effective())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.unsetCursor()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            p0, (s, cx, cy) = self._drag
            d = e.position() - p0
            self.state.set(False, s, cx - d.x() / s, cy - d.y() / s)
        else:
            ix, iy = self.to_image(e.position())
            self.hovered.emit(self.uid, ix, iy)

    def mouseDoubleClickEvent(self, e):
        self.activated.emit(self.uid)

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps == 0:
            return
        s, cx, cy = self.effective()
        ns = min(max(s * (1.25 ** steps), self.fit_scale() * 0.5), MAX_SCALE)
        pos = e.position()
        ix, iy = self.to_image(pos)
        self.state.set(False, ns, ix - (pos.x() - self.width() / 2) / ns,
                       iy - (pos.y() - self.height() / 2) / ns)

    def zoom_to(self, scale: float | None):
        """scale=None -> fit; otherwise device px per image px (1 = 100 %)."""
        if scale is None:
            self.state.set(True)
            return
        s, cx, cy = self.effective()
        self.state.set(False, scale / self.devicePixelRatioF(), cx, cy)


class ViewGrid(QWidget):
    """Grid of synchronized viewports; focus mode shows only the selection."""
    activated = Signal(int)
    hovered = Signal(int, float, float)
    rendered = Signal(int, float)
    GAP = 4

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.views: dict[int, ImageView] = {}
        self.focus = False
        self.sync = True
        self.shared = ViewState()
        self._own: dict[int, ViewState] = {}
        self.setAcceptDrops(False)
        session.variantsChanged.connect(self.rebuild)
        session.selectionChanged.connect(self._on_select)
        session.variantUpdated.connect(self._on_updated)
        session.metricsUpdated.connect(lambda uid: self.views[uid].update()
                                       if uid in self.views else None)
        session.imageChanged.connect(self._on_image)
        session.referenceChanged.connect(self._on_reference)
        session.layersChanged.connect(self._on_layers)
        session.previewChanged.connect(self._on_layers)

    def _state_for(self, uid: int) -> ViewState:
        if self.sync:
            return self.shared
        if uid not in self._own:
            st = ViewState()
            st.fit, st.scale, st.cx, st.cy = (self.shared.fit, self.shared.scale,
                                              self.shared.cx, self.shared.cy)
            self._own[uid] = st
        return self._own[uid]

    def rebuild(self):
        uids = [v.uid for v in self.session.variants]
        for uid in list(self.views):
            if uid not in uids:
                w = self.views.pop(uid)
                w.dispose()
                w.hide()
                w.deleteLater()
        for uid in uids:
            if uid not in self.views:
                w = ImageView(self.session, uid, self._state_for(uid), self)
                w.clicked.connect(self.session.select)
                w.activated.connect(self.activated.emit)
                w.hovered.connect(self.hovered.emit)
                w.rendered.connect(self.rendered.emit)
                self.views[uid] = w
        self._on_select(self.session.selected_uid)
        self.relayout()

    def set_sync(self, on: bool):
        self.sync = on
        if on:
            sel = self._own.get(self.session.selected_uid)
            if sel is not None:
                self.shared.fit, self.shared.scale = sel.fit, sel.scale
                self.shared.cx, self.shared.cy = sel.cx, sel.cy
            self._own.clear()
        for uid, w in self.views.items():
            w.set_state(self._state_for(uid))
        self.shared.changed.emit()

    def set_focus(self, on: bool):
        self.focus = on
        self.relayout()

    def current_view(self) -> ImageView | None:
        return self.views.get(self.session.selected_uid)

    def relayout(self):
        order = [v.uid for v in self.session.variants if v.uid in self.views]
        if self.focus and self.session.selected_uid in self.views:
            show = [self.session.selected_uid]
        else:
            show = order
        W, H, g = self.width(), self.height(), self.GAP
        n = len(show)
        if n == 0:
            for w in self.views.values():
                w.hide()
            self.update()
            return
        img = self.session.image
        aspect = (img.width / img.height) if img else 1.5
        best = (0.0, 1)
        for cols in range(1, n + 1):
            rows = math.ceil(n / cols)
            tw, th = (W - g * (cols - 1)) / cols, (H - g * (rows - 1)) / rows
            fit = min(tw / aspect, th)
            if fit > best[0]:
                best = (fit, cols)
        cols = best[1]
        rows = math.ceil(n / cols)
        tw = (W - g * (cols - 1)) / cols
        th = (H - g * (rows - 1)) / rows
        for i, uid in enumerate(show):
            r, c = divmod(i, cols)
            w = self.views[uid]
            w.setGeometry(int(c * (tw + g)), int(r * (th + g)), int(tw), int(th))
            w.show()
        for uid, w in self.views.items():
            if uid not in show:
                w.hide()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.relayout()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(8, 8, 10))
        if self.session.image is None:
            p.setPen(QColor(150, 150, 150))
            f = QFont(self.font())
            f.setPointSize(12)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "StretchLab\n\nOpen a linear image (Ctrl+O) or drop a FITS / XISF / TIFF here\n"
                       "Try the synthetic demo: Ctrl+Shift+D")
        p.end()

    # ------------------------------------------------------------- signals
    def _on_select(self, uid):
        for u, w in self.views.items():
            if w.selected != (u == uid):
                w.selected = (u == uid)
                w.update()
        if self.focus:
            self.relayout()

    def _on_updated(self, uid):
        w = self.views.get(uid)
        if w is not None:
            w.request()

    def _on_image(self):
        self.shared.fit = True
        for st in self._own.values():
            st.fit = True
        self.relayout()
        for w in self.views.values():
            w.invalidate()
        self.update()

    def _on_reference(self):
        w = self.current_view()
        if w is not None:
            w.request()
            w.update()

    def _on_layers(self):
        for w in self.views.values():
            w.request()
            w.update()
