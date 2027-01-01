# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Right-hand panel: algorithm, parameters (with Auto), curve and histograms."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget)

from .. import engine, metrics, starsep
from ..stretches import COMMON_PARAMS, REGISTRY, Param

STEPS = 1000


class ParamRow(QWidget):
    changed = Signal(str, object)

    def __init__(self, param: Param, parent=None):
        super().__init__(parent)
        self.p = param
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lab = QLabel(param.label)
        lab.setToolTip(param.tip or param.label)
        lab.setMinimumWidth(120)
        lay.addWidget(lab, 2)
        self.slider = self.spin = self.auto = self.combo = self.check = None
        if param.kind in ("float", "int"):
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, STEPS)
            self.slider.setToolTip(param.tip or param.label)
            if param.kind == "int":
                self.spin = QSpinBox()
                self.spin.setRange(int(param.lo), int(param.hi))
            else:
                self.spin = QDoubleSpinBox()
                self.spin.setDecimals(param.decimals)
                self.spin.setRange(param.lo, param.hi)
                self.spin.setSingleStep(10 ** -min(param.decimals, 3)
                                        if not param.log else param.lo)
            self.spin.setKeyboardTracking(False)
            self.spin.setFixedWidth(84)
            lay.addWidget(self.slider, 3)
            lay.addWidget(self.spin)
            self.slider.valueChanged.connect(self._from_slider)
            self.spin.valueChanged.connect(self._from_spin)
            if param.auto:
                self.auto = QCheckBox("auto")
                self.auto.setToolTip("Solve automatically from image statistics")
                self.auto.toggled.connect(self._auto_toggled)
                lay.addWidget(self.auto)
        elif param.kind == "choice":
            self.combo = QComboBox()
            self.combo.addItems(list(param.choices))
            self.combo.setToolTip(param.tip)
            self.combo.currentTextChanged.connect(lambda t: self.changed.emit(self.p.key, t))
            lay.addWidget(self.combo, 3)
        elif param.kind == "bool":
            self.check = QCheckBox()
            self.check.setToolTip(param.tip)
            self.check.toggled.connect(lambda b: self.changed.emit(self.p.key, bool(b)))
            lay.addWidget(self.check, 3)

    # mapping -------------------------------------------------------------
    def _to_pos(self, v: float) -> int:
        p = self.p
        v = min(max(v, p.lo), p.hi)
        if p.log and p.lo > 0:
            t = math.log(v / p.lo) / math.log(p.hi / p.lo)
        else:
            t = (v - p.lo) / (p.hi - p.lo)
        return int(round(t * STEPS))

    def _from_pos(self, pos: int) -> float:
        p, t = self.p, pos / STEPS
        v = p.lo * (p.hi / p.lo) ** t if (p.log and p.lo > 0) else p.lo + t * (p.hi - p.lo)
        return int(round(v)) if p.kind == "int" else v

    def _from_slider(self, pos):
        v = self._from_pos(pos)
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.changed.emit(self.p.key, v)

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_pos(v))
        self.slider.blockSignals(False)
        self.changed.emit(self.p.key, int(v) if self.p.kind == "int" else float(v))

    def _auto_toggled(self, on):
        self.slider.setEnabled(not on)
        self.spin.setEnabled(not on)
        self.changed.emit(self.p.key, None if on else float(self.spin.value()))

    # state ---------------------------------------------------------------
    def set_value(self, value, resolved=None):
        for w in (self.slider, self.spin, self.auto, self.combo, self.check):
            if w is not None:
                w.blockSignals(True)
        try:
            if self.combo is not None:
                self.combo.setCurrentText(str(value))
            elif self.check is not None:
                self.check.setChecked(bool(value))
            else:
                is_auto = value is None
                if self.auto is not None:
                    self.auto.setChecked(is_auto)
                shown = resolved if is_auto else value
                if shown is not None:
                    self.spin.setValue(shown)
                    self.slider.setValue(self._to_pos(shown))
                self.slider.setEnabled(not is_auto)
                self.spin.setEnabled(not is_auto)
        finally:
            for w in (self.slider, self.spin, self.auto, self.combo, self.check):
                if w is not None:
                    w.blockSignals(False)


class CurvePlot(QWidget):
    """Transfer curve on a log input axis over the input histogram, plus the
    output histogram."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.prep = None
        self.metrics = None
        self.stats = None
        self.star_prep = None
        self.setMinimumHeight(250)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_data(self, prep, metrics, stats=None, star_prep=None):
        """``stats``: statistics of the layer the curve acts on (default: the image);
        ``star_prep``: star curve of a star-separated variant, drawn dashed."""
        self.prep, self.metrics, self.stats, self.star_prep = prep, metrics, stats, star_prep
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(22, 22, 26))
        W, H = self.width(), self.height()
        top = QRectF(30, 8, W - 38, H * 0.60 - 16)
        bot = QRectF(30, H * 0.60 + 10, W - 38, H * 0.40 - 22)
        img = self.session.image
        f = QFont(self.font())
        f.setPointSizeF(7.5)
        p.setFont(f)
        for r in (top, bot):
            p.setPen(QPen(QColor(60, 60, 66), 1))
            p.drawRect(r)
        if img is None or self.prep is None:
            p.end()
            return
        stats = self.stats or img.stats
        lo = stats.LOG_LO
        lmin, lmax = math.log10(lo), 0.0

        def X(v):
            return top.left() + (math.log10(max(v, lo)) - lmin) / (lmax - lmin) * top.width()

        # grid + labels
        p.setPen(QPen(QColor(48, 48, 54), 1, Qt.PenStyle.DotLine))
        for e in range(int(lmin), 1):
            x = X(10 ** e)
            p.drawLine(QPointF(x, top.top()), QPointF(x, top.bottom()))
            p.setPen(QColor(130, 130, 130))
            p.drawText(QPointF(x - 10, top.bottom() + 10), f"1e{e}" if e < 0 else "1")
            p.setPen(QPen(QColor(48, 48, 54), 1, Qt.PenStyle.DotLine))
        # input histogram
        edges, hist = stats.input_hist
        hv = np.sqrt(hist / max(hist.max(), 1))
        poly = QPolygonF([QPointF(top.left(), top.bottom())])
        for i, h in enumerate(hv):
            poly.append(QPointF(X(edges[i]), top.bottom() - h * top.height()))
            poly.append(QPointF(X(edges[i + 1]), top.bottom() - h * top.height()))
        poly.append(QPointF(top.right(), top.bottom()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(90, 90, 100, 120))
        p.drawPolygon(poly)
        # markers: black point and sky median
        med = float(np.mean([c.median for c in stats.channels]))
        bp = float(self.prep.bp.mean())
        for v, col, name in ((bp, QColor(255, 150, 60), "bp"), (med, QColor(80, 200, 255), "sky")):
            if v > 0:
                p.setPen(QPen(col, 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(X(v), top.top()), QPointF(X(v), top.bottom()))
                p.drawText(QPointF(X(v) + 2, top.top() + 22 + (12 if name == "sky" else 0)), name)
        # curves
        xs = np.logspace(lmin, 0, 400)
        curves = [(self.prep, Qt.PenStyle.SolidLine)]
        if self.star_prep is not None and self.star_prep is not self.prep:
            curves.insert(0, (self.star_prep, Qt.PenStyle.DashLine))     # main curve on top
        for prep, style in curves:
            ys = engine.curve_points(prep, xs)
            fin = prep.fin_f
            ys = fin[np.clip((ys * (len(fin) - 1)).astype(int), 0, len(fin) - 1)]
            cols = ([QColor(240, 240, 240)] if ys.shape[0] == 1 else
                    [QColor(255, 90, 90), QColor(90, 230, 110), QColor(100, 150, 255)])
            if style != Qt.PenStyle.SolidLine:
                cols = [QColor(255, 210, 90)]
            for k in range(ys.shape[0]):
                path = QPainterPath()
                for i, (x, y) in enumerate(zip(xs, ys[k])):
                    pt = QPointF(X(x), top.bottom() - y * top.height())
                    path.moveTo(pt) if i == 0 else path.lineTo(pt)
                p.setPen(QPen(cols[k % len(cols)], 1.6, style))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
        p.setPen(QColor(150, 150, 150))
        label = "curve (log input)"
        if self.stats is not None and self.stats is not img.stats:
            label = "starless curve + histogram" + (" · dashed: stars" if len(curves) > 1 else "")
        p.drawText(QPointF(top.left() + 4, top.top() + 10), label)
        # output histogram
        if self.metrics is not None:
            oh = self.metrics["out_hist"].astype(np.float64)
            oh = np.sqrt(oh / max(oh.max(), 1))
            hc = ([QColor(220, 220, 220)] if oh.shape[0] == 1 else
                  [QColor(255, 90, 90, 220), QColor(90, 230, 110, 220), QColor(100, 150, 255, 220)])
            n = oh.shape[1]
            for k in range(oh.shape[0]):
                path = QPainterPath()
                for i in range(n):
                    pt = QPointF(bot.left() + (i + 0.5) / n * bot.width(),
                                 bot.bottom() - oh[k, i] * bot.height())
                    path.moveTo(pt) if i == 0 else path.lineTo(pt)
                p.setPen(QPen(hc[k], 1.2))
                p.drawPath(path)
            p.setPen(QColor(150, 150, 150))
            p.drawText(QPointF(bot.left() + 4, bot.top() + 10), "output histogram")
        p.end()


class ParamsPanel(QWidget):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.uid = None
        self.key = None
        self.rows: dict[str, ParamRow] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self.title = QLabel("—")
        tf = QFont(self.font())
        tf.setPointSizeF(tf.pointSizeF() + 2)
        tf.setBold(True)
        self.title.setFont(tf)
        outer.addWidget(self.title)

        row = QHBoxLayout()
        row.addWidget(QLabel("Algorithm"))
        self.algo = QComboBox()
        for st in REGISTRY.values():
            self.algo.addItem(st.name, st.key)
        self.algo.currentIndexChanged.connect(self._algo_changed)
        row.addWidget(self.algo, 1)
        outer.addLayout(row)

        self.desc = QLabel()
        self.desc.setWordWrap(True)
        self.desc.setStyleSheet("color: #9a9a9a;")
        outer.addWidget(self.desc)

        btns = QGridLayout()
        self.b_dup = QPushButton("Duplicate")
        self.b_sweep = QPushButton("Sweep ▦")
        self.b_reset = QPushButton("Reset")
        self.b_remove = QPushButton("Remove")
        self.b_sweep.setToolTip("Replace the gallery with a 3×3 parameter grid around this variant (S)")
        self.b_dup.setToolTip("Copy this variant to fine-tune it side by side (Ctrl+D)")
        for i, b in enumerate((self.b_dup, self.b_sweep, self.b_reset, self.b_remove)):
            btns.addWidget(b, 0, i)
        self.b_dup.clicked.connect(lambda: self.uid and session.duplicate(self.uid))
        self.b_sweep.clicked.connect(lambda: self.uid and session.sweep(self.uid))
        self.b_reset.clicked.connect(lambda: self.uid and session.reset_params(self.uid))
        self.b_remove.clicked.connect(lambda: self.uid and session.remove(self.uid))
        outer.addLayout(btns)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.form_host = QWidget()
        self.form = QVBoxLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.form_host)
        outer.addWidget(self.scroll, 1)

        self.plot = CurvePlot(session)
        outer.addWidget(self.plot)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #b0b0b0;")
        outer.addWidget(self.info)

        session.selectionChanged.connect(self.show_variant)
        session.variantUpdated.connect(self._updated)
        session.metricsUpdated.connect(self._updated)
        session.imageChanged.connect(lambda: self.show_variant(self.uid))
        session.layersChanged.connect(self._layers_changed)
        session.qualityChanged.connect(lambda: self._info(self.session.variant(self.uid)))

    # -------------------------------------------------------------------
    def _algo_changed(self, _):
        key = self.algo.currentData()
        if self.uid is not None and key:
            self.session.set_stretch(self.uid, key)

    def _layers_changed(self):
        self.key = None                     # force a rebuild: the Stars group comes and goes
        self.show_variant(self.uid)

    def _plot(self, v):
        sl = self.session.starless
        plan = v.plan if sl is not None else None
        stats = sl.stats if (plan is not None and plan.s is not None) else None
        self.plot.set_data(v.prepared, v.metrics, stats, plan.g if plan is not None else None)

    def show_variant(self, uid):
        v = self.session.variant(uid)
        if v is None:
            return
        rebuild = (uid != self.uid) or (v.key != self.key)
        self.uid, self.key = uid, v.key
        st = REGISTRY[v.key]
        self.title.setText(v.name)
        self.algo.blockSignals(True)
        self.algo.setCurrentIndex(self.algo.findData(v.key))
        self.algo.blockSignals(False)
        self.desc.setText(st.description)
        if rebuild:
            self._build(st)
        self._sync_values(v)
        self._plot(v)
        self._info(v)

    def _build(self, st):
        while self.form.count():
            it = self.form.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.rows.clear()
        mono = self.session.image is not None and self.session.image.nch == 1
        groups: dict[str, QVBoxLayout] = {}
        extra = starsep.STAR_PARAMS if self.session.starless is not None else ()
        for prm in st.params + extra + COMMON_PARAMS:
            if mono and prm.group == "Colour":
                continue
            if mono and prm.key == "sx_star_sat":
                continue
            if prm.group not in groups:
                box = QGroupBox(prm.group)
                lay = QVBoxLayout(box)
                lay.setContentsMargins(6, 4, 6, 4)
                lay.setSpacing(3)
                groups[prm.group] = lay
                self.form.addWidget(box)
            r = ParamRow(prm)
            r.changed.connect(self._param_changed)
            groups[prm.group].addWidget(r)
            self.rows[prm.key] = r
        self.form.addStretch(1)

    def _sync_values(self, v):
        res = v.prepared.resolved if v.prepared else {}
        for k, r in self.rows.items():
            r.set_value(v.params.get(k, starsep.STAR_DEFAULTS.get(k)), res.get(k))

    def _param_changed(self, key, value):
        if self.uid is not None:
            self.session.set_param(self.uid, key, value)

    def _updated(self, uid):
        if uid != self.uid:
            return
        v = self.session.variant(uid)
        res = v.prepared.resolved if v.prepared else {}
        for k, r in self.rows.items():
            if v.params.get(k) is None and k in res:
                r.set_value(None, res[k])
        self._plot(v)
        self._info(v)

    def _info(self, v):
        m, prep = (v.metrics, v.prepared) if v is not None else (None, None)
        if not m or not prep:
            self.info.setText("")
            return
        res = ", ".join(f"{k}={val:.4g}" for k, val in prep.resolved.items())
        plan = v.plan if self.session.starless is not None else None
        if plan is not None and plan.g is not None and plan.g is not prep:
            res += " · star curve: " + ", ".join(f"{k}={val:.4g}"
                                                  for k, val in plan.g.resolved.items())
        stars = f" · star area {100 * m['star_area']:.2f}%" if "star_area" in m else ""
        ms = plan.prep_ms if plan is not None else prep.prep_ms
        prof = metrics.PROFILES[m.get("profile", "image")]
        if prof.name == "stars":
            body = (f"floor {m['floor']:.3f} · noise {m['floor_noise']:.4f} · "
                    f"peak {m['star_peak']:.2f} · cores blown {100 * m['core_clip']:.1f}% · "
                    f"colour {m['star_colour']:.2f}"
                    + (f" · speckle {100 * m['speckle']:.2f}%" if "speckle" in m else ""))
        else:
            hi = (f"core {m['core']:.2f} (p{prof.core_pct:g}, aim "
                  f"{prof.core_min:g}–{prof.core_max:g})" if prof.name == "starless"
                  else f"highlights {m['highlights']:.2f}")
            body = (f"sky {m['bg']:.3f} · lift {m['lift']:.3f} · {hi} · noise {m['noise']:.4f} · "
                    f"crushed {100 * m['crushed']:.2f}% · blown {100 * m['blown']:.2f}% · "
                    f"clipped {100 * m['clipped']:.1f}% · entropy {m['entropy']:.2f} · "
                    f"colour {m['colour']:.3f}")
        why = metrics.penalty_text(m)
        why = f"<br><span style='color:#d0a060'>{why}</span>" if why else ""
        q = starsep.quality_text(self.session.quality) if self.session.quality else ""
        q = f"<br><span style='color:#a0a0c0'>{q}</span>" if q else ""
        self.info.setText(
            f"<b>score {m['score']:.0f}</b> <span style='color:#808080'>({prof.label})</span> · "
            f"{body}{stars}{why}{q}<br><span style='color:#808080'>{res} · "
            f"prepare {ms:.1f} ms</span>")
