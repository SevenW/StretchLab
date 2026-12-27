# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Main window and application entry point."""
from __future__ import annotations

import argparse
import os
import sys
import threading

from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QDockWidget,
                               QFileDialog, QLabel, QLineEdit, QMainWindow, QMenu,
                               QMessageBox, QToolButton)

from .. import __version__, engine, fileio, siril_bridge
from ..stretches import REGISTRY
from .panels import ParamsPanel
from .session import Session
from .views import ViewGrid

SHORTCUTS = """
<table cellspacing=4>
<tr><td><b>Click</b></td><td>select variant</td></tr>
<tr><td><b>Wheel / drag</b></td><td>zoom / pan (all tiles in sync)</td></tr>
<tr><td><b>Double-click, F, Enter</b></td><td>focus mode (single large view) on/off</td></tr>
<tr><td><b>← / →</b></td><td>previous / next variant (blink-compare in focus mode)</td></tr>
<tr><td><b>Hold Space</b></td><td>show reference STF autostretch in the selected view</td></tr>
<tr><td><b>0 · 1 · 2</b></td><td>fit · 100 % · 200 %</td></tr>
<tr><td><b>S</b></td><td>sweep: 3×3 parameter grid around selection</td></tr>
<tr><td><b>R</b></td><td>rank gallery by score</td></tr>
<tr><td><b>Backspace</b></td><td>previous gallery</td></tr>
<tr><td><b>Ctrl+D / Del</b></td><td>duplicate / remove variant</td></tr>
<tr><td><b>L</b></td><td>toggle synchronized zoom</td></tr>
<tr><td><b>A</b></td><td>accurate ↔ fast preview (zoomed out: stretch, then average down)</td></tr>
<tr><td><b>Ctrl+E</b></td><td>export selected at full resolution</td></tr>
<tr><td colspan=2><br><i>with a starless layer (Stars menu)</i></td></tr>
<tr><td><b>Ctrl+Shift+O</b></td><td>load the starless layer of the open image</td></tr>
<tr><td><b>X</b></td><td>all tiles: full-image stretch ↔ star-separated</td></tr>
<tr><td><b>Hold B</b></td><td>flip the selected tile full ↔ star-separated (in-place A/B)</td></tr>
<tr><td><b>P</b></td><td>A/B layers of selection: full · star-separated · starless · stars</td></tr>
<tr><td><b>Shift+S</b></td><td>sweep star settings (star target × strength)</td></tr>
</table>
"""


def dark_palette(app: QApplication):
    app.setStyle("Fusion")
    pal = QPalette()
    base, alt, text = QColor(30, 30, 34), QColor(40, 40, 46), QColor(220, 220, 220)
    pal.setColor(QPalette.ColorRole.Window, base)
    pal.setColor(QPalette.ColorRole.WindowText, text)
    pal.setColor(QPalette.ColorRole.Base, QColor(22, 22, 26))
    pal.setColor(QPalette.ColorRole.AlternateBase, alt)
    pal.setColor(QPalette.ColorRole.ToolTipBase, alt)
    pal.setColor(QPalette.ColorRole.ToolTipText, text)
    pal.setColor(QPalette.ColorRole.Text, text)
    pal.setColor(QPalette.ColorRole.Button, alt)
    pal.setColor(QPalette.ColorRole.ButtonText, text)
    pal.setColor(QPalette.ColorRole.Highlight, QColor(52, 120, 200))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(110, 110, 110))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(110, 110, 110))
    app.setPalette(pal)


class SpaceFilter(QObject):
    """Hold keys anywhere (except text inputs): Space shows the reference stretch,
    B flips the selected tile between full-image and star-separated."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.keys = {Qt.Key.Key_Space: session.set_reference, Qt.Key.Key_B: session.set_flip}

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and ev.key() in self.keys:
            if (t == QEvent.Type.KeyPress and ev.key() == Qt.Key.Key_B
                    and ev.modifiers() & ~Qt.KeyboardModifier.KeypadModifier):
                return False                     # Ctrl+B etc. stay free; release always ends a flip
            fw = QApplication.focusWidget()
            if isinstance(fw, (QLineEdit, QAbstractSpinBox)) or (
                    isinstance(fw, QComboBox) and fw.isEditable()):
                return False
            if not ev.isAutoRepeat():
                self.keys[ev.key()](t == QEvent.Type.KeyPress)
            return True
        return False


class MainWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.settings = QSettings("StretchLab", "StretchLab")
        self.setWindowTitle(f"StretchLab {__version__}")
        self.resize(1600, 980)
        self.setAcceptDrops(True)

        self.grid = ViewGrid(session)
        self.setCentralWidget(self.grid)
        self.panel = ParamsPanel(session)
        dock = QDockWidget("Variant", self)
        dock.setObjectName("variant")
        dock.setWidget(self.panel)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                         QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dock.setMinimumWidth(400)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        self.msg = QLabel()
        self.pix = QLabel()
        self.perf = QLabel()
        self.statusBar().addWidget(self.msg, 1)
        self.statusBar().addPermanentWidget(self.pix)
        self.statusBar().addPermanentWidget(self.perf)

        self._build_actions()
        session.message.connect(self.msg.setText)
        session.imageChanged.connect(self._title)
        session.layersChanged.connect(self._title)
        session.layersChanged.connect(self._star_actions)
        session.busy.connect(lambda b: self.setCursor(Qt.CursorShape.BusyCursor) if b
                             else self.unsetCursor())
        self.grid.activated.connect(lambda _: self.toggle_focus())
        self.grid.hovered.connect(self._hover)
        self.grid.rendered.connect(self._rendered)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ------------------------------------------------------------ actions
    def _act(self, text, slot, shortcut=None, menu=None, tip=None, checkable=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        a.setCheckable(checkable)
        a.triggered.connect(slot)
        self.addAction(a)
        if menu is not None:
            menu.addAction(a)
        return a

    def _build_actions(self):
        s = self.session
        mb = self.menuBar()
        mf = mb.addMenu("&File")
        mv = mb.addMenu("&View")
        mg = mb.addMenu("&Gallery")
        ms = mb.addMenu("&Stars")
        mh = mb.addMenu("&Help")

        a_open = self._act("Open…", self.open_dialog, "Ctrl+O", mf)
        a_demo = self._act("Demo image", s.load_demo, "Ctrl+Shift+D", mf,
                           "Synthetic linear nebula/galaxy/star field")
        mf.addSeparator()
        a_exp = self._act("Export selected…", self.export_dialog, "Ctrl+E", mf,
                          "Full-resolution, high-precision render (TIFF 16-bit, FITS 32-bit, PNG, JPG)")
        self.a_from_siril = self._act("Load from Siril", s.load_from_siril, None, mf)
        self.a_to_siril = self._act("Send to Siril", lambda: s.send_to_siril(s.selected_uid),
                                    None, mf)
        mf.addSeparator()
        self._act("Save gallery…", self.save_gallery, None, mf)
        self._act("Load gallery…", self.load_gallery, None, mf)
        mf.addSeparator()
        self._act("Quit", self.close, "Ctrl+Q", mf)

        a_fit = self._act("Fit", lambda: self._zoom(None), "0", mv)
        a_100 = self._act("100 %", lambda: self._zoom(1.0), "1", mv)
        self._act("200 %", lambda: self._zoom(2.0), "2", mv)
        self.a_focus = self._act("Focus mode", self.toggle_focus, "F", mv, checkable=True)
        self._act("Focus mode (Enter)", self.toggle_focus, "Return")
        self._act("Leave focus", lambda: self.toggle_focus(False), "Esc")
        self.a_sync = self._act("Synchronized zoom", self._sync, "L", mv, checkable=True)
        self.a_sync.setChecked(True)
        self.a_overlay = self._act("Tile labels", self._overlay, "I", mv, checkable=True)
        self.a_overlay.setChecked(True)
        mv.addSeparator()
        self.a_accurate = self._act(
            "Accurate preview", self._accurate, "A", mv,
            "Stretch finer pyramid levels and average down on screen, as Siril and the exported "
            "image look. Off: stretch the binned pyramid - faster, but stars look bigger",
            checkable=True)
        on = self.settings.value("accurate_preview", True, type=bool)
        self.a_accurate.setChecked(on)
        s.set_accurate_preview(on)
        self._act("Previous variant", lambda: s.select_step(-1), "Left")
        self._act("Next variant", lambda: s.select_step(1), "Right")

        add_menu = QMenu("Add variant", self)
        for st in REGISTRY.values():
            a = QAction(st.name, self)
            a.triggered.connect(lambda _=False, k=st.key: s.add_variant(k))
            add_menu.addAction(a)
        mg.addMenu(add_menu)
        a_dup = self._act("Duplicate", lambda: s.duplicate(s.selected_uid), "Ctrl+D", mg)
        self._act("Remove", lambda: s.remove(s.selected_uid), "Delete", mg)
        a_sweep = self._act("Sweep selected", lambda: s.sweep(s.selected_uid), "S", mg,
                            "3×3 grid over the two main parameters of the selected stretch")
        a_rank = self._act("Rank by score", s.sort_by_score, "R", mg,
                           "Sort tiles by the heuristic quality score")
        a_back = self._act("Previous gallery", s.back, "Backspace", mg)
        a_reset = self._act("Reset to default gallery", s.reset_gallery, "Ctrl+R", mg)

        self._act("Load starless layer…", self.starless_dialog, "Ctrl+Shift+O", ms,
                  "Linear starless version of the open image (StarNet++, StarXTerminator, …)")
        self.a_sl_siril = self._act("Starless from Siril", s.starless_from_siril, None, ms,
                                    "Use Siril's current image (e.g. after StarXTerminator) "
                                    "as the starless layer")
        self.a_sl_clear = self._act("Remove starless layer", s.clear_starless, None, ms)
        ms.addSeparator()
        self.a_starsep = self._act("Star-separated (all tiles)", s.toggle_star_separated, "X", ms,
                                   "Stretch the starless layer on its own statistics and put the "
                                   "stars back - or the classic full-image stretch")
        self.a_layers = self._act("A/B layers of selected", lambda: s.layer_gallery(s.selected_uid),
                                  "P", ms, "Gallery: full · star-separated · starless · stars "
                                           "of the selected variant")
        self.a_sweep_stars = self._act("Sweep star settings",
                                       lambda: s.sweep(s.selected_uid, stars=True), "Shift+S", ms,
                                       "3×3 grid over star target × star strength")
        a_hold = QAction("Hold B: flip selected full ↔ star-separated", self)
        a_hold.setEnabled(False)
        ms.addAction(a_hold)

        self._act("Shortcuts", self.show_help, "F1", mh)
        self._act("About", self.about, None, mh)

        tb = self.addToolBar("Main")
        tb.setObjectName("main")
        tb.setMovable(False)
        for a in (a_open, a_demo, a_exp):
            tb.addAction(a)
        tb.addSeparator()
        btn = QToolButton()
        btn.setText("Add ▾")
        btn.setMenu(add_menu)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tb.addWidget(btn)
        for a in (a_dup, a_sweep, a_rank, a_back, a_reset):
            tb.addAction(a)
        tb.addSeparator()
        for a in (a_fit, a_100, self.a_focus, self.a_sync):
            tb.addAction(a)
        tb.addSeparator()
        self.a_starsep.setIconText("★ Star-sep")
        self.a_layers.setIconText("A/B layers")
        for a in (self.a_starsep, self.a_layers):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.a_from_siril)
        tb.addAction(self.a_to_siril)
        self._siril_actions()
        self._star_actions()

    def _siril_actions(self):
        on = self.session.siril is not None
        self.a_from_siril.setVisible(on)
        self.a_to_siril.setVisible(on)
        self.a_sl_siril.setVisible(on)

    def _star_actions(self):
        on = self.session.starless is not None
        for a in (self.a_starsep, self.a_layers, self.a_sweep_stars, self.a_sl_clear):
            a.setEnabled(on)

    # ------------------------------------------------------------- slots
    def _zoom(self, scale):
        v = self.grid.current_view()
        if v is not None:
            v.zoom_to(scale)

    def _sync(self):
        self.grid.set_sync(self.a_sync.isChecked())

    def _accurate(self):
        on = self.a_accurate.isChecked()
        self.settings.setValue("accurate_preview", on)
        self.session.set_accurate_preview(on)

    def _overlay(self):
        for w in self.grid.views.values():
            w.show_overlay = self.a_overlay.isChecked()
            w.update()

    def toggle_focus(self, on=None):
        on = (not self.grid.focus) if on is None else on
        self.grid.set_focus(on)
        self.a_focus.setChecked(on)

    def _title(self):
        img = self.session.image
        if img:
            sl = self.session.starless
            extra = f" + starless {sl.name}" if sl is not None else ""
            self.setWindowTitle(f"StretchLab {__version__} - {img.name} "
                                f"({img.width}×{img.height}, {img.nch} ch){extra}")

    def _hover(self, uid, ix, iy):
        r = self.session.probe(self.session.variant(uid), ix, iy)
        if r is None:
            self.pix.setText("")
            return
        x, y, raw, out = r
        txt = f"x {x} y {y} · raw " + " ".join(f"{v:.5f}" for v in raw)
        if out is not None:
            txt += " → " + " ".join(str(int(v)) for v in out)
        self.pix.setText(txt)

    def _rendered(self, uid, ms):
        if uid == self.session.selected_uid:
            self.perf.setText(f"render {ms:.1f} ms")

    def open_dialog(self):
        d = self.settings.value("lastdir", "")
        path, _ = QFileDialog.getOpenFileName(self, "Open linear image", d, fileio.OPEN_FILTER)
        if path:
            self.settings.setValue("lastdir", os.path.dirname(path))
            self.session.open_file(path)

    def starless_dialog(self):
        img = self.session.image
        if img is None:
            self.session.message.emit("Open the original (linear) image first")
            return
        path = img.meta.get("path")
        d = os.path.dirname(path) if path else self.settings.value("lastdir", "")
        path, _ = QFileDialog.getOpenFileName(self, f"Starless layer of {img.name}", d,
                                              fileio.OPEN_FILTER)
        if path:
            self.session.open_starless(path)

    def export_dialog(self):
        v = self.session.selected
        if v is None or self.session.image is None:
            return
        d = self.settings.value("exportdir", self.settings.value("lastdir", ""))
        base = os.path.splitext(self.session.image.name)[0]
        name = v.name
        if self.session.starless is not None and v.layer != "full":
            name += "_" + v.layer
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export stretched image", os.path.join(d, f"{base}_{safe}.tif"),
            "TIFF 16-bit (*.tif);;FITS 32-bit float (*.fits);;PNG 8-bit (*.png);;JPEG (*.jpg)")
        if path:
            self.settings.setValue("exportdir", os.path.dirname(path))
            self.session.export(v.uid, path)

    def save_gallery(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save gallery", "", "Gallery (*.json)")
        if path:
            self.session.save_gallery(path)

    def load_gallery(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load gallery", "", "Gallery (*.json)")
        if path:
            self.session.load_gallery(path)

    def show_help(self):
        QMessageBox.information(self, "StretchLab shortcuts", SHORTCUTS)

    def about(self):
        QMessageBox.about(self, "About StretchLab",
                          f"<b>StretchLab {__version__}</b><br>Compare many astrophoto stretches, "
                          "then fine-tune.<br><br>GPL-3.0-or-later. See THIRD_PARTY.md and "
                          "docs/LICENSING.md for credits.")

    # ------------------------------------------------------------ events
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.session.open_file(urls[0].toLocalFile())

    def closeEvent(self, e):
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stretchlab")
    ap.add_argument("image", nargs="?", help="linear image to open")
    ap.add_argument("--demo", action="store_true", help="open the synthetic demo image")
    ap.add_argument("--siril", action="store_true", help="connect to running Siril (sirilpy)")
    ap.add_argument("--starless", help="linear starless layer of the image "
                                       "(default: a starless_* file found next to the image)")
    args = ap.parse_args(argv)

    threading.Thread(target=engine.warmup, daemon=True).start()   # compile kernels early
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("StretchLab")
    dark_palette(app)
    session = Session()
    if args.siril:
        if siril_bridge.available():
            try:
                session.siril = siril_bridge.SirilBridge()
            except Exception as e:  # noqa: BLE001
                print("Siril connection failed:", e, file=sys.stderr)
        else:
            print("sirilpy not available - run StretchLab from Siril's script menu",
                  file=sys.stderr)
    win = MainWindow(session)
    space = SpaceFilter(session)
    app.installEventFilter(space)
    win.show()
    if session.siril is not None:
        session.load_from_siril()
    elif args.image:
        session.open_file(args.image, starless=args.starless)
    elif args.demo:
        session.load_demo()
    return app.exec()
