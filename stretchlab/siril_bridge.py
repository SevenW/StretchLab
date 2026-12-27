# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Round-trip images with a running Siril (>= 1.4) through ``sirilpy``.

Siril keeps pixel rows in FITS order (bottom row first); StretchLab works
top-down, so rows are flipped on the way in and out.

NOTE: written against the documented sirilpy API but not yet tested against
a live Siril instance.
"""
from __future__ import annotations

import numpy as np


def available() -> bool:
    try:
        import sirilpy  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class SirilBridge:
    def __init__(self):
        import sirilpy
        self.s = sirilpy.SirilInterface()
        self.s.connect()

    def get_image(self) -> tuple[np.ndarray, dict]:
        arr = np.asarray(self.s.get_image_pixeldata())
        if arr.ndim == 2:
            arr = arr[None]
        if np.issubdtype(arr.dtype, np.integer):
            data = arr.astype(np.float32) * np.float32(1.0 / np.iinfo(arr.dtype).max)
        else:
            data = arr.astype(np.float32, copy=True)
        data = np.ascontiguousarray(data[:, ::-1, :])
        np.nan_to_num(data, copy=False)
        np.clip(data, 0, 1, out=data)
        return data, {"format": "Siril", "flipped": True}

    def send(self, out_hwc: np.ndarray, label: str = "StretchLab") -> None:
        data = np.ascontiguousarray(np.moveaxis(out_hwc, -1, 0)[:, ::-1, :], dtype=np.float32)
        if data.shape[0] == 1:
            data = data[0]
        with self.s.image_lock():
            try:
                self.s.undo_save_state(label)
            except Exception:  # noqa: BLE001 - older sirilpy
                pass
            self.s.set_image_pixeldata(data)
