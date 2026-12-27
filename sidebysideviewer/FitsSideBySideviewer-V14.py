import sirilpy as s
s.ensure_installed("astropy", "pyqtgraph", "numpy", "PyQt6", "scipy")

import sys
import os
import traceback
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QComboBox, QCheckBox, QSlider,
    QGroupBox, QMessageBox
)
from PyQt6.QtCore import Qt, QTimer, QEvent, QThread, pyqtSignal
from PyQt6.QtGui import QShortcut, QKeySequence
import pyqtgraph as pg
from astropy.io import fits
from scipy.ndimage import gaussian_filter

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

FITS_EXTS = (".fit", ".fits", ".fts", ".fit.gz", ".fits.gz")


# =====================================================================
# CORE ASTROPHOTOGRAPHY STRETCH & COLOR ALGORITHMS (FLOAT32)
# =====================================================================

def normalize_global(arr):
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    dmin, dmax = float(np.min(arr)), float(np.max(arr))
    if dmax <= dmin:
        return np.zeros_like(arr), dmin, dmax
    return (arr - dmin) / (dmax - dmin), dmin, dmax


def mtf_curve(x, m):
    x = np.clip(x, 0.0, 1.0)
    return ((m - 1.0) * x) / (((2.0 * m - 1.0) * x) - m + 1e-12)


def ghs_curve(x, D=2.5, b=2.0, SP=0.15, LP=0.0, HP=0.75):
    """
    Generalized Hyperbolic Stretch (GHS) analytical transfer function.
    """
    x = np.clip(x, 0.0, 1.0)
    if D <= 1e-4:
        return x

    b = max(1e-3, float(b))
    SP = float(np.clip(SP, 1e-5, 0.95))
    LP = float(np.clip(LP, 0.0, SP))
    HP = float(np.clip(HP, SP + 1e-4, 1.0))

    grid = np.linspace(0.0, 1.0, 65536, dtype=np.float64)

    c_lp = (1.0 + D * b * (SP - LP)) ** (-1.0 / b)
    c_hp = (1.0 + D * b * (HP - SP)) ** (-1.0 / b)

    a2_denom = (
        D * LP * (1.0 + D * b * (SP - LP)) ** (-(b + 1.0) / b)
        + (1.0 - c_lp)
        + (1.0 - c_hp)
        + D * (1.0 - HP) * (1.0 + D * b * (HP - SP)) ** (-(b + 1.0) / b)
    )
    a2 = 1.0 / max(1e-12, a2_denom)

    y = np.zeros_like(grid)

    m1 = grid < LP
    if np.any(m1):
        slope_lp = a2 * D * (1.0 + D * b * (SP - LP)) ** (-(b + 1.0) / b)
        y[m1] = slope_lp * grid[m1]

    y_lp = a2 * D * LP * (1.0 + D * b * (SP - LP)) ** (-(b + 1.0) / b)

    m2 = (grid >= LP) & (grid < SP)
    if np.any(m2):
        y[m2] = y_lp + a2 * ((1.0 + D * b * (SP - grid[m2])) ** (-1.0 / b) - c_lp)

    y_sp = y_lp + a2 * (1.0 - c_lp)

    m3 = (grid >= SP) & (grid <= HP)
    if np.any(m3):
        y[m3] = y_sp + a2 * (1.0 - (1.0 + D * b * (grid[m3] - SP)) ** (-1.0 / b))

    y_hp = y_sp + a2 * (1.0 - c_hp)

    m4 = grid > HP
    if np.any(m4):
        slope_hp = a2 * D * (1.0 + D * b * (HP - SP)) ** (-(b + 1.0) / b)
        y[m4] = y_hp + slope_hp * (grid[m4] - HP)

    y = np.clip(y, 0.0, 1.0).astype(np.float32)
    idx = np.clip(x * 65535.0, 0.0, 65535.0).astype(np.int32)
    return y[idx]


def neutral_pedestal_norm(norm, sigma=2.8):
    if norm.ndim == 2:
        s_c = norm[::4, ::4]
        med = float(np.median(s_c))
        mad = float(np.median(np.abs(s_c - med))) * 1.4826
        bp = max(0.0, med - sigma * mad)
        return np.clip((norm - bp) / (1.0 - bp + 1e-12), 0.0, 1.0)

    out = np.empty_like(norm)
    for c in range(3):
        s_c = norm[::4, ::4, c]
        med = float(np.median(s_c))
        mad = float(np.median(np.abs(s_c - med))) * 1.4826
        bp = max(0.0, med - sigma * mad)
        out[:, :, c] = np.clip((norm[:, :, c] - bp) / (1.0 - bp + 1e-12), 0.0, 1.0)
    return out


def algo_statistical_stretch(norm, target_median=0.22, shadow_sigma=2.8, link_rgb=False, s_curve=0.0):
    def stretch_ch(ch):
        sample = ch[::4, ::4]
        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med))) * 1.4826
        if mad < 1e-8:
            return ch
        bp = max(0.0, med - shadow_sigma * mad)
        clipped = np.clip((ch - bp) / (1.0 - bp + 1e-12), 0.0, 1.0)
        new_med = float(np.median(clipped[::4, ::4]))
        x = np.clip(new_med, 1e-6, 1.0 - 1e-6)
        m = (x * (target_median - 1.0)) / (x * (2.0 * target_median - 1.0) - target_median)
        m = float(np.clip(m, 1e-5, 1.0 - 1e-5))
        return mtf_curve(clipped, m)

    if norm.ndim == 3:
        if link_rgb:
            work = neutral_pedestal_norm(norm, sigma=shadow_sigma)
            lum = 0.2126 * work[:, :, 0] + 0.7152 * work[:, :, 1] + 0.0722 * work[:, :, 2]
            slum = stretch_ch(lum)
            ratio = slum[:, :, None] / (lum[:, :, None] + 1e-6)
            out = np.clip(work * ratio, 0.0, 1.0)
        else:
            out = np.empty_like(norm)
            for c in range(3):
                out[:, :, c] = stretch_ch(norm[:, :, c])
    else:
        out = stretch_ch(norm)

    if s_curve > 0.01:
        boost = s_curve * 0.12
        out = np.clip(out - boost * np.sin(2.0 * np.pi * out), 0.0, 1.0)

    return out


def algo_stat_plus_auto_ghs(norm, stat_target=0.11, ghs_D=2.8, ghs_b=3.5, highlight_protect=0.65, link_rgb=False):
    stage1 = algo_statistical_stretch(norm, target_median=stat_target, shadow_sigma=2.8, link_rgb=link_rgb)

    def apply_auto_ghs_ch(ch):
        sample = ch[::4, ::4]
        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med))) * 1.4826
        sp = float(np.clip(med + 0.8 * mad, 0.03, 0.45))
        lp = float(np.clip(med - 1.5 * mad, 0.0, sp * 0.85))
        hp = float(np.clip(1.0 - highlight_protect * 0.45, sp + 0.15, 1.0))
        return ghs_curve(ch, D=ghs_D, b=ghs_b, SP=sp, LP=lp, HP=hp)

    if stage1.ndim == 3:
        if link_rgb:
            lum = 0.2126 * stage1[:, :, 0] + 0.7152 * stage1[:, :, 1] + 0.0722 * stage1[:, :, 2]
            glum = apply_auto_ghs_ch(lum)
            ratio = glum[:, :, None] / (lum[:, :, None] + 1e-6)
            return np.clip(stage1 * ratio, 0.0, 1.0)
        out = np.empty_like(stage1)
        for c in range(3):
            out[:, :, c] = apply_auto_ghs_ch(stage1[:, :, c])
        return np.clip(out, 0.0, 1.0)
    else:
        return np.clip(apply_auto_ghs_ch(stage1), 0.0, 1.0)


def algo_photometric_hyperbolic(norm, strength=1.0, star_protect=0.65, color_damp=0.45):
    if norm.ndim == 2:
        return algo_stat_plus_auto_ghs(
            norm,
            stat_target=0.10 + 0.03 * strength,
            ghs_D=2.2 * strength,
            ghs_b=3.0,
            highlight_protect=star_protect,
            link_rgb=False
        )

    work = neutral_pedestal_norm(norm, sigma=2.8)
    lum = 0.2126 * work[:, :, 0] + 0.7152 * work[:, :, 1] + 0.0722 * work[:, :, 2]

    slum = algo_stat_plus_auto_ghs(
        lum,
        stat_target=0.11,
        ghs_D=2.5 * strength,
        ghs_b=3.2,
        highlight_protect=star_protect,
        link_rgb=False
    )

    ratio = slum[:, :, None] / (lum[:, :, None] + 1e-6)
    pure_color = np.clip(work * ratio, 0.0, 1.0)

    neutral_ref = algo_stat_plus_auto_ghs(
        work,
        stat_target=0.11,
        ghs_D=2.5 * strength,
        ghs_b=3.2,
        highlight_protect=star_protect,
        link_rgb=False
    )

    med_l = float(np.median(slum[::4, ::4]))
    signal_weight = np.clip((slum[:, :, None] - med_l) / 0.25, 0.0, 1.0)
    blend = (1.0 - color_damp) * signal_weight
    out = neutral_ref * (1.0 - blend) + pure_color * blend

    core_mask = np.clip((slum[:, :, None] - 0.88) / 0.12, 0.0, 1.0) ** 2
    out = out * (1.0 - 0.4 * core_mask) + slum[:, :, None] * (0.4 * core_mask)
    return np.clip(out, 0.0, 1.0)


def algo_stat_ghs_then_veralux(norm, ghs_D=2.6, veralux_finish=0.50, link_rgb=False):
    stage1 = algo_stat_plus_auto_ghs(
        norm,
        stat_target=0.11,
        ghs_D=ghs_D,
        ghs_b=3.2,
        highlight_protect=0.65,
        link_rgb=link_rgb
    )

    if stage1.ndim == 2 or veralux_finish <= 0.01:
        return stage1

    lum = 0.2126 * stage1[:, :, 0] + 0.7152 * stage1[:, :, 1] + 0.0722 * stage1[:, :, 2]
    med = float(np.median(lum[::4, ::4]))
    mad = float(np.median(np.abs(lum[::4, ::4] - med))) * 1.4826

    sp = float(np.clip(med + 1.2 * mad, 0.12, 0.55))
    slum = ghs_curve(lum, D=0.8 + 1.4 * veralux_finish, b=2.5, SP=sp, LP=0.0, HP=0.85)

    ratio = slum[:, :, None] / (lum[:, :, None] + 1e-6)
    photometric = np.clip(stage1 * ratio, 0.0, 1.0)

    neb_mask = np.clip((lum[:, :, None] - (med + 0.5 * mad)) / 0.22, 0.0, 1.0)
    alpha = veralux_finish * 0.75 * neb_mask
    return np.clip(stage1 * (1.0 - alpha) + photometric * alpha, 0.0, 1.0)


def algo_stat_ghs_plus_color_chroma(norm, ghs_D=2.8, color_boost=0.55, link_rgb=False):
    base = algo_stat_plus_auto_ghs(
        norm,
        stat_target=0.11,
        ghs_D=ghs_D,
        ghs_b=3.2,
        highlight_protect=0.65,
        link_rgb=link_rgb
    )

    if base.ndim == 2 or color_boost <= 0.01:
        return base

    lum = 0.2126 * base[:, :, 0] + 0.7152 * base[:, :, 1] + 0.0722 * base[:, :, 2]
    chroma = base - lum[:, :, None]

    med = float(np.median(lum[::4, ::4]))
    mad = float(np.median(np.abs(lum[::4, ::4] - med))) * 1.4826
    bg_thresh = med + 1.5 * mad
    signal_mask = np.clip((lum - bg_thresh) / 0.18, 0.0, 1.0) ** 1.2

    highlight_taper = 1.0 - 0.65 * np.clip((lum - 0.78) / 0.22, 0.0, 1.0)

    sat_gain = 1.0 + (color_boost * 1.25) * signal_mask * highlight_taper
    enhanced = lum[:, :, None] + chroma * sat_gain[:, :, None]
    return np.clip(enhanced, 0.0, 1.0)


def algo_nebula_detail_boost(norm, detail_amount=0.55, star_protect=0.60):
    base = algo_stat_plus_auto_ghs(
        norm,
        stat_target=0.12,
        ghs_D=2.4,
        ghs_b=3.0,
        highlight_protect=star_protect,
        link_rgb=True
    )

    if detail_amount <= 0.01:
        return base

    if base.ndim == 3:
        lum = 0.2126 * base[:, :, 0] + 0.7152 * base[:, :, 1] + 0.0722 * base[:, :, 2]
    else:
        lum = base

    blur_fine = gaussian_filter(lum, sigma=4.0)
    blur_coarse = gaussian_filter(lum, sigma=18.0)

    detail_fine = lum - blur_fine
    detail_coarse = blur_fine - blur_coarse

    med = float(np.median(lum[::4, ::4]))
    bg_mask = np.clip((lum - (med + 0.02)) / 0.12, 0.0, 1.0)
    star_mask = 1.0 - np.clip((lum - 0.65) / 0.25, 0.0, 1.0)
    nebula_mask = (bg_mask * star_mask) ** 1.5

    boost = detail_amount * (0.65 * detail_fine + 0.85 * detail_coarse) * nebula_mask
    enhanced_lum = np.clip(lum + boost, 0.0, 1.0)

    if base.ndim == 3:
        ratio = enhanced_lum[:, :, None] / (lum[:, :, None] + 1e-6)
        return np.clip(base * ratio, 0.0, 1.0)
    return enhanced_lum


def run_stretch_recipe(
    raw_data,
    recipe="Quick Auto-MTF (Siril Style)",
    param1=50,
    param2=50,
    link_rgb=False
):
    norm, _, _ = normalize_global(raw_data)
    if norm.size == 0:
        return norm

    p1 = param1 / 100.0
    p2 = param2 / 100.0

    if recipe == "Linear (No Stretch)":
        return norm

    if recipe == "Quick Auto-MTF (Siril Style)":
        target_bg = 0.12 + 0.16 * p1
        return algo_statistical_stretch(norm, target_median=target_bg, shadow_sigma=2.8, link_rgb=link_rgb)

    if recipe == "Statistical Stretch":
        target_med = 0.12 + 0.20 * p1
        return algo_statistical_stretch(
            norm,
            target_median=target_med,
            shadow_sigma=2.8,
            link_rgb=link_rgb,
            s_curve=p2
        )

    if recipe == "Stat Stretch -> Auto-GHS":
        ghs_D = 1.0 + 4.0 * p1
        return algo_stat_plus_auto_ghs(
            norm,
            stat_target=0.11,
            ghs_D=ghs_D,
            ghs_b=3.2,
            highlight_protect=p2,
            link_rgb=link_rgb
        )

    if recipe == "Stat+GHS -> VeraLux":
        ghs_D = 1.0 + 3.8 * p1
        return algo_stat_ghs_then_veralux(
            norm,
            ghs_D=ghs_D,
            veralux_finish=p2,
            link_rgb=link_rgb
        )

    if recipe == "Stat+GHS + Chroma Boost":
        ghs_D = 1.0 + 4.0 * p1
        return algo_stat_ghs_plus_color_chroma(
            norm,
            ghs_D=ghs_D,
            color_boost=p2,
            link_rgb=link_rgb
        )

    if recipe == "Photometric Hyperbolic (VeraLux)":
        strength = 0.5 + 1.2 * p1
        return algo_photometric_hyperbolic(norm, strength=strength, star_protect=p2, color_damp=0.45)

    if recipe == "Nebula Boost (Revela)":
        return algo_nebula_detail_boost(norm, detail_amount=p2, star_protect=0.65)

    return norm


# =====================================================================
# BACKGROUND WORKER THREAD
# =====================================================================

class StretchWorker(QThread):
    finished_signal = pyqtSignal(int, int, object)
    error_signal = pyqtSignal(int, str)

    def __init__(self, slot, job_id, raw_data, recipe, param1, param2, link_rgb):
        super().__init__()
        self.slot = slot
        self.job_id = job_id
        self.raw_data = raw_data
        self.recipe = recipe
        self.param1 = param1
        self.param2 = param2
        self.link_rgb = link_rgb

    def run(self):
        try:
            res = run_stretch_recipe(
                self.raw_data,
                recipe=self.recipe,
                param1=self.param1,
                param2=self.param2,
                link_rgb=self.link_rgb
            )
            self.finished_signal.emit(self.slot, self.job_id, res)
        except Exception as e:
            err_text = str(e) + "\n" + traceback.format_exc()
            self.error_signal.emit(self.slot, err_text)


def apply_antialias_prefilter(disp_uint8, sigma=1.60):
    if sigma <= 0.05:
        return disp_uint8
    if disp_uint8.ndim == 3:
        return gaussian_filter(disp_uint8, sigma=(sigma, sigma, 0.0))
    return gaussian_filter(disp_uint8, sigma=sigma)


# =====================================================================
# MAIN COMPARATOR & STRETCH LAB GUI
# =====================================================================

class FitsStretchLabWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Siril Side-by-Side FITS Comparator & Stretch Lab")
        self.resize(1760, 950)

        self.raw_data = [None, None]
        self.float_stretched = [None, None]
        self.uint8_base = [None, None]
        self.display_cache = [None, None]
        self.applied_sigma = [None, None]
        self.filenames = ["No file loaded", "No file loaded"]
        self.filepaths = [None, None]
        self.folder_files = [[], []]
        self.last_dir = ""

        self.job_counter = [0, 0]
        self.workers = [None, None]

        # Blink state
        self.blink_active = False
        self.blink_showing_slot = 0
        self._restoring_view = False

        self.zoom_timer = QTimer(self)
        self.zoom_timer.setSingleShot(True)
        self.zoom_timer.setInterval(120)
        self.zoom_timer.timeout.connect(self.update_zoom_smoothing)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(6)

        # -------------------------------------------------------------
        # ROW 1: View, Blink, Anti-Aliasing & Push-to-Siril Controls
        # -------------------------------------------------------------
        top_bar = QHBoxLayout()

        self.btn_reset = QPushButton("Fit View")
        self.btn_reset.clicked.connect(self.fit_views)
        top_bar.addWidget(self.btn_reset)

        self.btn_blink = QPushButton("Blink Mode: OFF (Space)")
        self.btn_blink.setCheckable(True)
        self.btn_blink.setToolTip("Press Spacebar to flip Left [A] and Right [B] in place. Press B to exit.")
        self.btn_blink.clicked.connect(self.toggle_blink_mode)
        top_bar.addWidget(self.btn_blink)

        top_bar.addSpacing(12)
        self.link_rgb_cb = QCheckBox("Link RGB Channels")
        self.link_rgb_cb.setChecked(False)
        self.link_rgb_cb.setToolTip("Unchecked = Neutralizes background color casts; Checked = Preserves true RGB balance.")
        self.link_rgb_cb.stateChanged.connect(self.recompute_all)
        top_bar.addWidget(self.link_rgb_cb)

        top_bar.addSpacing(12)
        self.smooth_label = QLabel("Downsample Smooth: 1.60px")
        top_bar.addWidget(self.smooth_label)

        self.smooth_slider = QSlider(Qt.Orientation.Horizontal)
        self.smooth_slider.setRange(0, 250)
        self.smooth_slider.setValue(160)
        self.smooth_slider.setFixedWidth(105)
        self.smooth_slider.valueChanged.connect(self.on_smooth_slider_changed)
        top_bar.addWidget(self.smooth_slider)

        top_bar.addStretch()

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #90caf9; font-weight: bold;")
        top_bar.addWidget(self.status_label)

        top_bar.addSpacing(12)
        self.btn_push_left = QPushButton("Push Left -> Siril")
        self.btn_push_left.setStyleSheet("background-color: #1e4620; color: white; font-weight: bold; padding: 4px 10px;")
        self.btn_push_left.setToolTip("Send Left viewport's stretched 32-bit image directly into Siril's active image buffer.")
        self.btn_push_left.clicked.connect(lambda: self.push_to_siril(0))
        top_bar.addWidget(self.btn_push_left)

        self.btn_push_right = QPushButton("Push Right -> Siril")
        self.btn_push_right.setStyleSheet("background-color: #153e5c; color: white; font-weight: bold; padding: 4px 10px;")
        self.btn_push_right.setToolTip("Send Right viewport's stretched 32-bit image directly into Siril's active image buffer.")
        self.btn_push_right.clicked.connect(lambda: self.push_to_siril(1))
        top_bar.addWidget(self.btn_push_right)

        main_layout.addLayout(top_bar)

        # -------------------------------------------------------------
        # ROW 2: Stretch Lab Quick Algorithm Buttons & Fine-Tune Sliders
        # -------------------------------------------------------------
        lab_box = QGroupBox("Stretch Lab (Applies to Target Viewport)")
        lab_layout = QHBoxLayout(lab_box)
        lab_layout.setContentsMargins(8, 6, 8, 6)

        lab_layout.addWidget(QLabel("Target:"))
        self.target_combo = QComboBox()
        self.target_combo.addItems(["Right Viewport [B]", "Left Viewport [A]", "Both Viewports"])
        self.target_combo.setCurrentIndex(0)
        self.target_combo.currentIndexChanged.connect(self.sync_ui_from_target_slot)
        lab_layout.addWidget(self.target_combo)

        lab_layout.addSpacing(6)

        self.slot_recipe = ["Quick Auto-MTF (Siril Style)", "Stat+GHS + Chroma Boost"]
        self.slot_p1 = [50, 55]
        self.slot_p2 = [50, 55]

        self.algo_buttons = {}
        recipes = [
            ("Linear", "Linear (No Stretch)", 50, 50),
            ("Quick Auto-MTF", "Quick Auto-MTF (Siril Style)", 50, 50),
            ("Stat Stretch", "Statistical Stretch", 50, 25),
            ("Stat -> Auto-GHS", "Stat Stretch -> Auto-GHS", 55, 65),
            ("Stat+GHS -> VeraLux", "Stat+GHS -> VeraLux", 55, 50),
            ("Stat+GHS + Chroma", "Stat+GHS + Chroma Boost", 55, 55),
            ("VeraLux Solo", "Photometric Hyperbolic (VeraLux)", 50, 65),
            ("Nebula Boost", "Nebula Boost (Revela)", 50, 55),
        ]

        for btn_text, recipe_name, def_p1, def_p2 in recipes:
            btn = QPushButton(btn_text)
            btn.setCheckable(True)
            btn.clicked.connect(
                lambda checked=False, r=recipe_name, d1=def_p1, d2=def_p2: self.select_recipe(r, d1, d2)
            )
            lab_layout.addWidget(btn)
            self.algo_buttons[recipe_name] = btn

        lab_layout.addSpacing(10)
        self.p1_label = QLabel("Strength / Lift: 55%")
        lab_layout.addWidget(self.p1_label)
        self.p1_slider = QSlider(Qt.Orientation.Horizontal)
        self.p1_slider.setRange(0, 100)
        self.p1_slider.setValue(55)
        self.p1_slider.setFixedWidth(95)
        self.p1_slider.sliderReleased.connect(self.on_lab_sliders_released)
        self.p1_slider.valueChanged.connect(lambda v: self.p1_label.setText(f"Strength / Lift: {v}%"))
        lab_layout.addWidget(self.p1_slider)

        lab_layout.addSpacing(6)
        self.p2_label = QLabel("Color / Protect: 55%")
        lab_layout.addWidget(self.p2_label)
        self.p2_slider = QSlider(Qt.Orientation.Horizontal)
        self.p2_slider.setRange(0, 100)
        self.p2_slider.setValue(55)
        self.p2_slider.setFixedWidth(95)
        self.p2_slider.sliderReleased.connect(self.on_lab_sliders_released)
        self.p2_slider.valueChanged.connect(lambda v: self.p2_label.setText(f"Color / Protect: {v}%"))
        lab_layout.addWidget(self.p2_slider)

        lab_layout.addStretch()
        main_layout.addWidget(lab_box)

        # -------------------------------------------------------------
        # ROW 3: Per-Viewport File Loaders + Quick Folder Walk Selectors
        # -------------------------------------------------------------
        file_bar = QHBoxLayout()

        self.file_combos = []
        for slot in range(2):
            side_name = "Left" if slot == 0 else "Right"
            btn_load = QPushButton(f"Load {side_name}...")
            btn_load.clicked.connect(lambda checked=False, s=slot: self.load_fits_dialog(s))
            file_bar.addWidget(btn_load)

            btn_prev = QPushButton("<")
            btn_prev.setFixedWidth(28)
            btn_prev.setToolTip(f"Previous FITS in {side_name} folder")
            btn_prev.clicked.connect(lambda checked=False, s=slot: self.step_folder_file(s, -1))
            file_bar.addWidget(btn_prev)

            combo = QComboBox()
            combo.setMinimumWidth(250)
            combo.setMaxVisibleItems(25)
            combo.currentIndexChanged.connect(lambda idx, s=slot: self.on_folder_combo_changed(s, idx))
            file_bar.addWidget(combo, stretch=1)
            self.file_combos.append(combo)

            btn_next = QPushButton(">")
            btn_next.setFixedWidth(28)
            btn_next.setToolTip(f"Next FITS in {side_name} folder")
            btn_next.clicked.connect(lambda checked=False, s=slot: self.step_folder_file(s, 1))
            file_bar.addWidget(btn_next)

            if slot == 0:
                btn_copy_r = QPushButton("Copy L -> R")
                btn_copy_r.setToolTip("Load the exact same Left FITS into the Right viewport to compare two stretches side by side.")
                btn_copy_r.clicked.connect(self.copy_left_to_right)
                file_bar.addWidget(btn_copy_r)
                file_bar.addSpacing(12)

        main_layout.addLayout(file_bar)

        # -------------------------------------------------------------
        # VIEWPORTS (Two Equal 50% / 50% GraphicsLayoutWidgets)
        # -------------------------------------------------------------
        self.viewports_layout = QHBoxLayout()
        self.viewports_layout.setContentsMargins(0, 0, 0, 0)
        self.viewports_layout.setSpacing(6)
        main_layout.addLayout(self.viewports_layout, stretch=1)

        self.glws = []
        self.plots = []
        self.img_items = []

        for idx in range(2):
            glw = pg.GraphicsLayoutWidget()
            glw.setBackground("#121212")
            glw.ci.layout.setContentsMargins(0, 0, 0, 0)
            glw.ci.layout.setSpacing(0)
            self.viewports_layout.addWidget(glw, stretch=1)
            self.glws.append(glw)

            p = glw.addPlot(row=0, col=0, title="No file loaded")
            p.setAspectLocked(True)
            p.hideAxis("bottom")
            p.hideAxis("left")
            p.hideButtons()
            p.setMenuEnabled(False)
            p.layout.setContentsMargins(0, 0, 0, 0)
            vb = p.getViewBox()
            vb.setDefaultPadding(0.0)
            vb.disableAutoRange()
            img = pg.ImageItem()
            img.setOpts(smooth=True)
            p.addItem(img)
            self.plots.append(p)
            self.img_items.append(img)

        self.plots[1].setXLink(self.plots[0])
        self.plots[1].setYLink(self.plots[0])
        self.plots[0].sigRangeChanged.connect(self.on_view_range_changed)

        QApplication.instance().installEventFilter(self)

        self.shortcut_toggle_blink = QShortcut(QKeySequence("B"), self)
        self.shortcut_toggle_blink.activated.connect(self.toggle_blink_mode)

        self.sync_ui_from_target_slot()

    # -----------------------------------------------------------------
    # STRETCH LAB CONTROLS & ASYNC EXECUTION
    # -----------------------------------------------------------------

    def get_target_slots(self):
        idx = self.target_combo.currentIndex()
        if idx == 0:
            return [1]
        elif idx == 1:
            return [0]
        return [0, 1]

    def sync_ui_from_target_slot(self):
        slots = self.get_target_slots()
        ref_slot = slots[0]
        active_recipe = self.slot_recipe[ref_slot]
        for r_name, btn in self.algo_buttons.items():
            btn.setChecked(r_name == active_recipe)
        self.p1_slider.blockSignals(True)
        self.p2_slider.blockSignals(True)
        self.p1_slider.setValue(self.slot_p1[ref_slot])
        self.p2_slider.setValue(self.slot_p2[ref_slot])
        self.p1_label.setText(f"Strength / Lift: {self.slot_p1[ref_slot]}%")
        self.p2_label.setText(f"Color / Protect: {self.slot_p2[ref_slot]}%")
        self.p1_slider.blockSignals(False)
        self.p2_slider.blockSignals(False)

    def select_recipe(self, recipe_name, def_p1, def_p2):
        slots = self.get_target_slots()
        for s in slots:
            self.slot_recipe[s] = recipe_name
            self.slot_p1[s] = def_p1
            self.slot_p2[s] = def_p2
        self.sync_ui_from_target_slot()
        for s in slots:
            self.trigger_slot_recompute(s)

    def on_lab_sliders_released(self):
        slots = self.get_target_slots()
        v1 = self.p1_slider.value()
        v2 = self.p2_slider.value()
        for s in slots:
            self.slot_p1[s] = v1
            self.slot_p2[s] = v2
            self.trigger_slot_recompute(s)

    def recompute_all(self):
        self.trigger_slot_recompute(0)
        self.trigger_slot_recompute(1)

    def trigger_slot_recompute(self, slot):
        if self.raw_data[slot] is None:
            return

        self.job_counter[slot] += 1
        job_id = self.job_counter[slot]
        side_str = "Left" if slot == 0 else "Right"
        recipe = self.slot_recipe[slot]
        self.status_label.setText(f"Computing {side_str}: {recipe}...")

        worker = StretchWorker(
            slot=slot,
            job_id=job_id,
            raw_data=self.raw_data[slot],
            recipe=recipe,
            param1=self.slot_p1[slot],
            param2=self.slot_p2[slot],
            link_rgb=self.link_rgb_cb.isChecked()
        )
        worker.finished_signal.connect(self.on_worker_finished)
        worker.error_signal.connect(self.on_worker_error)
        self.workers[slot] = worker
        worker.start()

    def on_worker_finished(self, slot, job_id, float_result):
        if job_id != self.job_counter[slot]:
            return

        self.float_stretched[slot] = float_result
        self.uint8_base[slot] = np.clip(float_result * 255.0, 0.0, 255.0).astype(np.uint8)
        self.applied_sigma[slot] = None

        eff = self.get_effective_sigma(slot)
        use_smooth = eff > 0.0
        pg.setConfigOptions(antialias=use_smooth)
        self.img_items[slot].setOpts(smooth=use_smooth)
        disp = apply_antialias_prefilter(self.uint8_base[slot], eff)
        self.display_cache[slot] = disp
        self.applied_sigma[slot] = eff

        title_text = f"{self.filenames[slot]}  [{self.slot_recipe[slot]}]"
        if self.blink_active:
            if self.blink_showing_slot == slot:
                self.update_blink_frame()
        else:
            self.plots[slot].setTitle(title_text, color="w", size="10pt")
            self.img_items[slot].setImage(disp, autoLevels=False)

        self.status_label.setText("Ready")

    def on_worker_error(self, slot, err_msg):
        self.status_label.setText(f"Error on {'Left' if slot == 0 else 'Right'}")
        QMessageBox.warning(self, "Stretch Calculation Error", err_msg)

    # -----------------------------------------------------------------
    # PUSH STRETCHED 32-BIT IMAGE BACK TO SIRIL
    # -----------------------------------------------------------------

    def push_to_siril(self, slot):
        if self.float_stretched[slot] is None:
            QMessageBox.information(
                self,
                "No Image Loaded",
                f"Load and stretch an image in the {'Left' if slot == 0 else 'Right'} viewport first."
            )
            return

        side_str = "Left" if slot == 0 else "Right"
        self.status_label.setText(f"Pushing {side_str} image to Siril...")
        QApplication.processEvents()

        try:
            siril = s.SirilInterface()
            siril.connect()

            img = self.float_stretched[slot].astype(np.float32)
            if img.ndim == 3:
                siril_data = np.ascontiguousarray(np.moveaxis(img, -1, 0))
            else:
                siril_data = np.ascontiguousarray(img)

            with siril.image_lock():
                siril.set_image_pixeldata(siril_data)

            self.status_label.setText(f"Sent {side_str} [{self.slot_recipe[slot]}] to Siril!")
        except Exception as e:
            self.status_label.setText("Push to Siril failed")
            QMessageBox.warning(
                self,
                "Push to Siril Failed",
                f"Could not write image into Siril's active buffer.\n"
                f"Make sure an image with matching dimensions is open in Siril (or save as FITS).\n\nDetails: {e}"
            )

    def copy_left_to_right(self):
        if self.raw_data[0] is None:
            return
        self.raw_data[1] = self.raw_data[0]
        self.filenames[1] = self.filenames[0]
        self.filepaths[1] = self.filepaths[0]
        if self.filepaths[0]:
            self.scan_folder_for_fits(1, self.filepaths[0])
        self.trigger_slot_recompute(1)

    # -----------------------------------------------------------------
    # BLINK MODE, ZOOM SYNC & FOLDER NAVIGATION
    # -----------------------------------------------------------------

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
            if event.key() == Qt.Key.Key_Space:
                if not isinstance(obj, QComboBox) or not obj.isEditable():
                    self.handle_spacebar_blink()
                    return True
        return super().eventFilter(obj, event)

    def get_active_image_shape(self):
        for slot in (0, 1):
            if self.raw_data[slot] is not None:
                return self.raw_data[slot].shape[:2]
        return None

    def get_zoom_state(self):
        vb = self.plots[0].getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        vis_w = max(1.0, abs(x1 - x0))
        vis_h = max(1.0, abs(y1 - y0))
        rect = vb.sceneBoundingRect()
        scr_w = max(1.0, float(rect.width()))
        scr_h = max(1.0, float(rect.height()))
        px_scale = max(vis_w / scr_w, vis_h / scr_h)
        return cx, cy, px_scale

    def restore_zoom_state(self, cx, cy, px_scale):
        vb = self.plots[0].getViewBox()
        rect = vb.sceneBoundingRect()
        scr_w = max(1.0, float(rect.width()))
        scr_h = max(1.0, float(rect.height()))
        half_w = 0.5 * px_scale * scr_w
        half_h = 0.5 * px_scale * scr_h
        self._restoring_view = True
        try:
            vb.setRange(
                xRange=(cx - half_w, cx + half_w),
                yRange=(cy - half_h, cy + half_h),
                padding=0.0,
                disableAutoRange=True
            )
        finally:
            self._restoring_view = False
        self.on_view_range_changed()

    def fit_views(self):
        shape = self.get_active_image_shape()
        if shape is None:
            return
        img_h, img_w = float(shape[0]), float(shape[1])

        QApplication.processEvents()
        vb = self.plots[0].getViewBox()
        rect = vb.sceneBoundingRect()
        scr_w = max(1.0, float(rect.width()))
        scr_h = max(1.0, float(rect.height()))

        px_scale = max(img_w / scr_w, img_h / scr_h)
        vis_w = px_scale * scr_w
        vis_h = px_scale * scr_h

        cx = 0.5 * img_w
        cy = 0.5 * img_h

        self._restoring_view = True
        try:
            vb.setRange(
                xRange=(cx - 0.5 * vis_w, cx + 0.5 * vis_w),
                yRange=(cy - 0.5 * vis_h, cy + 0.5 * vis_h),
                padding=0.0,
                disableAutoRange=True
            )
        finally:
            self._restoring_view = False
        self.on_view_range_changed()

    def handle_spacebar_blink(self):
        if self.raw_data[0] is None and self.raw_data[1] is None:
            return
        if not self.blink_active:
            self.blink_active = True
            self.btn_blink.setChecked(True)
            self.blink_showing_slot = 1 if self.raw_data[1] is not None else 0
            self.apply_blink_layout()
        else:
            self.blink_showing_slot = 1 - self.blink_showing_slot
            self.update_blink_frame()

    def toggle_blink_mode(self):
        self.blink_active = not self.blink_active
        self.btn_blink.setChecked(self.blink_active)
        if self.blink_active:
            self.blink_showing_slot = 0
        self.apply_blink_layout()

    def apply_blink_layout(self):
        has_img = self.get_active_image_shape() is not None
        if has_img:
            cx, cy, px_scale = self.get_zoom_state()

        if self.blink_active:
            self.glws[1].hide()
            self.update_blink_frame()
        else:
            self.btn_blink.setText("Blink Mode: OFF (Space)")
            self.glws[1].show()
            if self.display_cache[0] is not None:
                self.img_items[0].setImage(self.display_cache[0], autoLevels=False)
            self.plots[0].setTitle(f"{self.filenames[0]}  [{self.slot_recipe[0]}]", color="w", size="10pt")

        if has_img:
            QApplication.processEvents()
            self.restore_zoom_state(cx, cy, px_scale)

    def update_blink_frame(self):
        slot = self.blink_showing_slot
        side_tag = "LEFT [A]" if slot == 0 else "RIGHT [B]"
        color = "#4fc3f7" if slot == 0 else "#ffb74d"
        self.btn_blink.setText(f"Blink: {side_tag} (Space=Flip | B=Split)")
        self.plots[0].setTitle(
            f"[{side_tag}]  {self.filenames[slot]}  [{self.slot_recipe[slot]}]",
            color=color,
            size="11pt"
        )
        if self.display_cache[slot] is not None:
            self.img_items[0].setImage(self.display_cache[slot], autoLevels=False)
        else:
            self.img_items[0].clear()

    def scan_folder_for_fits(self, slot, selected_filepath):
        folder = os.path.dirname(selected_filepath)
        files = []
        try:
            for entry in os.scandir(folder):
                if entry.is_file() and entry.name.lower().endswith(FITS_EXTS):
                    files.append(entry.path)
        except OSError:
            files = [selected_filepath]

        files.sort(key=lambda p: os.path.basename(p).lower())
        if selected_filepath not in files:
            files.insert(0, selected_filepath)

        self.folder_files[slot] = files
        combo = self.file_combos[slot]
        combo.blockSignals(True)
        combo.clear()
        total = len(files)
        for i, fpath in enumerate(files):
            combo.addItem(f"[{i + 1}/{total}] {os.path.basename(fpath)}", fpath)
        idx = files.index(selected_filepath)
        combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def on_folder_combo_changed(self, slot, idx):
        if idx < 0 or idx >= len(self.folder_files[slot]):
            return
        filepath = self.folder_files[slot][idx]
        self.load_fits_file(slot, filepath, rescan_folder=False)

    def step_folder_file(self, slot, delta):
        files = self.folder_files[slot]
        if not files:
            return
        combo = self.file_combos[slot]
        new_idx = (combo.currentIndex() + delta) % len(files)
        combo.setCurrentIndex(new_idx)

    def load_fits_dialog(self, slot):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {'Left' if slot == 0 else 'Right'} FITS File",
            self.last_dir,
            "FITS files (*.fit *.fits *.fts *.fit.gz *.fits.gz);;All files (*)"
        )
        if not filepath:
            return
        self.load_fits_file(slot, filepath, rescan_folder=True)

    def load_fits_file(self, slot, filepath, rescan_folder=True):
        self.last_dir = os.path.dirname(filepath)
        self.filepaths[slot] = filepath
        if rescan_folder:
            self.scan_folder_for_fits(slot, filepath)

        was_empty = (self.raw_data[0] is None and self.raw_data[1] is None)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = fits.getdata(filepath, memmap=False)
            if data.ndim == 3 and data.shape[0] in (3, 4):
                data = np.ascontiguousarray(np.moveaxis(data[:3], 0, -1))

            self.raw_data[slot] = data
            self.filenames[slot] = os.path.basename(filepath)
            self.plots[slot].setTitle(f"{self.filenames[slot]}  [{self.slot_recipe[slot]}]", color="w", size="10pt")

            if was_empty:
                QTimer.singleShot(0, self.fit_views)

            self.trigger_slot_recompute(slot)
        finally:
            QApplication.restoreOverrideCursor()

    def get_effective_sigma(self, slot):
        base_sigma = self.smooth_slider.value() / 100.0
        if base_sigma <= 0.01:
            return 0.0

        data = self.raw_data[slot] if self.raw_data[slot] is not None else self.raw_data[0]
        if data is None:
            return base_sigma

        vb = self.plots[0].getViewBox()
        view_range = vb.viewRange()
        visible_img_w = max(1.0, abs(view_range[0][1] - view_range[0][0]))
        rect = vb.sceneBoundingRect()
        screen_w = max(1.0, float(rect.width()))

        img_px_per_screen_px = visible_img_w / screen_w
        if img_px_per_screen_px <= 1.0:
            return 0.0

        img_w = float(data.shape[1])
        fit_ratio = max(1.5, img_w / screen_w)

        factor = min(1.0, (img_px_per_screen_px - 1.0) / (fit_ratio - 1.0))
        return round(base_sigma * factor, 2)

    def on_view_range_changed(self):
        if self._restoring_view:
            return
        base_sigma = self.smooth_slider.value() / 100.0
        eff = self.get_effective_sigma(0)
        self.smooth_label.setText(f"Downsample Smooth: {eff:.2f}px / {base_sigma:.2f}px")
        self.zoom_timer.start()

    def update_zoom_smoothing(self):
        for slot in range(2):
            if self.uint8_base[slot] is None:
                continue
            eff = self.get_effective_sigma(slot)
            if self.applied_sigma[slot] == eff:
                continue
            use_smooth = eff > 0.0
            pg.setConfigOptions(antialias=use_smooth)
            self.img_items[slot].setOpts(smooth=use_smooth)
            disp = apply_antialias_prefilter(self.uint8_base[slot], eff)
            self.display_cache[slot] = disp
            self.applied_sigma[slot] = eff

            if self.blink_active:
                if self.blink_showing_slot == slot:
                    self.img_items[0].setImage(disp, autoLevels=False)
            else:
                self.img_items[slot].setImage(disp, autoLevels=False)

    def on_smooth_slider_changed(self, val):
        base_sigma = val / 100.0
        eff = self.get_effective_sigma(0)
        self.smooth_label.setText(f"Downsample Smooth: {eff:.2f}px / {base_sigma:.2f}px")
        self.applied_sigma = [None, None]
        self.update_zoom_smoothing()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    win = FitsStretchLabWindow()
    win.show()
    app.exec()

