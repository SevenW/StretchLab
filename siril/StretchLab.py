# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Siril (>= 1.4) script: open the current Siril image in StretchLab.

Install: in Siril, Preferences → Scripts → add the folder containing this file
to the script directories, then run it from the Scripts menu.  The stretched
result is sent back with "Send to Siril" (undo works in Siril).

NOTE: first version - not yet tested against a live Siril instance.
"""
import os
import sys

import sirilpy

for pkg in ("numpy", "PySide6", "numba", "tifffile", "astropy"):
    try:
        sirilpy.ensure_installed(pkg)
    except Exception as e:  # noqa: BLE001
        print(f"StretchLab: could not ensure {pkg}: {e}")

try:
    _here = os.path.dirname(os.path.abspath(__file__))
    REPO = os.path.dirname(_here)
except NameError:   # some script runners do not define __file__
    REPO = os.environ.get("STRETCHLAB_HOME", "")
if REPO and REPO not in sys.path:
    sys.path.insert(0, REPO)

from stretchlab.ui.mainwindow import main  # noqa: E402

main(["--siril"])
