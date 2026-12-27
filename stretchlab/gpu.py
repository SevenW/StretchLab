# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Optional GPU backend (PyTorch: CUDA / Apple MPS) for full-resolution output.

Previews never need the GPU: they only stretch screen-sized crops, which the
CPU kernels do in milliseconds.  Full-resolution export (e.g. 60 MP) is where
a GPU helps, so only that path is routed here.  It applies the same lookup
tables as the CPU engine, in row chunks to bound device memory.

Environment overrides:
  STRETCHLAB_GPU=off    never use torch
  STRETCHLAB_GPU=cpu    use torch on the CPU (testing)
"""
from __future__ import annotations

import os

import numpy as np

from . import engine

_DEVICE = "unset"


def _gpu_candidate() -> bool:
    """Cheap check (no torch import) whether a CUDA or Apple-Silicon GPU may exist.
    Without one, torch would only run on the CPU, where numba is faster."""
    import ctypes.util
    import platform
    import sys
    if sys.platform == "darwin":
        return platform.machine() == "arm64"
    return any(ctypes.util.find_library(n) for n in ("nvcuda", "cuda", "libcuda.so.1"))


def _device():
    global _DEVICE
    if _DEVICE != "unset":
        return _DEVICE
    _DEVICE = None
    mode = os.environ.get("STRETCHLAB_GPU", "auto").lower()
    if mode == "off" or (mode == "auto" and not _gpu_candidate()):
        return None
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    if mode == "cpu":
        _DEVICE = torch.device("cpu")
    elif torch.cuda.is_available():
        _DEVICE = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        _DEVICE = torch.device("mps")
    return _DEVICE


def backend_name() -> str:
    """Never imports torch (that takes seconds): safe to call from the GUI thread."""
    cpu = "numba (CPU threads)" if engine.HAVE_NUMBA else "numpy (CPU threads)"
    if _DEVICE == "unset":
        import importlib.util
        mode = os.environ.get("STRETCHLAB_GPU", "auto").lower()
        if (mode == "cpu" or (mode == "auto" and _gpu_candidate())) and \
                importlib.util.find_spec("torch") is not None:
            return f"{cpu}; torch GPU probed on first export"
        return cpu
    return f"torch/{_DEVICE.type}" if _DEVICE is not None else cpu


def apply_full(data: np.ndarray, prep: engine.Prepared) -> np.ndarray:
    """Stretch the full image -> float32 (H, W, C)."""
    dev = _device()
    if dev is None:
        return engine.apply(data, prep, out_dtype=np.float32)
    try:
        return _apply_torch(data, prep, dev)
    except Exception:  # noqa: BLE001 - e.g. out of device memory: fall back to CPU
        import traceback
        traceback.print_exc()
        return engine.apply(data, prep, out_dtype=np.float32)


def _apply_torch(data: np.ndarray, prep: engine.Prepared, dev) -> np.ndarray:
    import torch
    C, H, W = data.shape
    tables = torch.from_numpy(prep.tables).to(dev)
    fin = torch.from_numpy(prep.fin_f).to(dev)
    bp = torch.from_numpy(prep.bp[:C].copy()).to(dev).view(C, 1, 1)
    inv = torch.from_numpy(prep.inv[:C].copy()).to(dev).view(C, 1, 1)
    w = torch.from_numpy(prep.weights[:C].copy()).to(dev).view(C, 1, 1)
    n1 = tables.shape[1] - 1
    m1 = fin.shape[0] - 1
    out = np.empty((H, W, C), np.float32)
    rows = max(1, int(8_000_000 // max(W, 1)))

    def q(x, n):
        return (x.clamp(0, 1) * n + 0.5).long().clamp_(0, n)

    def lerp(t, x, n):
        qq = (x.double() * n).clamp(0, n)
        i = qq.long().clamp_(max=n - 1)
        fr = (qq - i).float()
        return t[i] + fr * (t[i + 1] - t[i])

    with torch.no_grad():
        for a in range(0, H, rows):
            b = min(H, a + rows)
            x = torch.from_numpy(np.ascontiguousarray(data[:, a:b])).to(dev)
            if prep.mode == "lum":
                xb = ((x - bp) * inv).clamp_(min=0)
                L = (xb.double() * w.double()).sum(0)
                Ly = lerp(tables[0], L, n1)
                L = L.float()
                g = torch.where(L > 1e-9, Ly / L.clamp(min=1e-9), torch.zeros_like(L))
                y = torch.where(L > 1e-9, xb * g, Ly.expand_as(xb))
                if prep.white > 0:
                    k = Ly ** prep.white
                    y = y * (1 - k) + Ly * k
                mx = y.max(0).values
                over = mx > 1
                if bool(over.any()):
                    yi = tables[0][q(xb, n1)]
                    t = torch.where(y > 1, (1 - yi) / (y - yi).clamp(min=1e-9),
                                    torch.ones_like(y))
                    kb = t.min(0).values.clamp(0, 1)
                    blend = (kb * y + (1 - kb) * yi).clamp(max=1)
                    y = torch.where(over, blend, y)
            else:
                K = tables.shape[0]
                y = torch.stack([tables[c if K > 1 else 0][q(x[c], n1)] for c in range(C)])
            if prep.saturation != 1.0 and C == 3:
                Lo = (y * w).sum(0, keepdim=True)
                y = (Lo + prep.saturation * (y - Lo)).clamp(0, 1)
            res = fin[q(y, m1)]
            out[a:b] = res.permute(1, 2, 0).cpu().numpy()
    return out
