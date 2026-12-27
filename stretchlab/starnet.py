# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Make a *linear* starless layer with the StarNet command-line tool.

    run_stretchlab.sh starnet M45.fit --exe ~/Applications/StarNetv2CLI_MacOS/starnet++
    python -m stretchlab starnet M45.fit --exe "C:\\Program Files\\StarNet2\\bin\\starnet2.exe"

StarNet expects a stretched 16-bit TIFF.  Like Siril's ``starnet -stretch``,
this applies Siril's default unlinked autostretch (black point median − 2.8σ,
sky to 0.25), runs StarNet, then inverts the stretch.  The result,
``starless_<name>.fit`` next to the image, is what StretchLab picks up
automatically when you open ``<name>.fit``.

Supports StarNet 2.5 (``starnet2 -i in -o out -s stride``) and the older
StarNet++ 2.0 CLI (``starnet++ in out stride``, run from its own folder so it
finds its weights).  StarNet is a separate program (https://starnetastro.com);
it is not bundled with StretchLab.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import curves as cv
from . import fileio
from .stats import MADN

SHADOWS = -2.8
TARGET = 0.25
EXE_NAMES = ("starnet2", "starnet2.exe", "starnet++", "starnet++.exe")


def autostretch_params(data: np.ndarray) -> list[tuple[float, float]]:
    """Per-channel (black point, midtone) of Siril's unlinked autostretch."""
    C, H, W = data.shape
    step = max(1, int(np.sqrt(H * W / 2_000_000)))
    out = []
    for c in range(C):
        s = data[c, ::step, ::step]
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) * MADN or 1e-3
        lo = min(max(med + SHADOWS * mad, 0.0), 0.99)
        out.append((lo, cv.mtf_midtone_for((med - lo) / (1 - lo), TARGET)))
    return out


def stretch(data: np.ndarray, params) -> np.ndarray:
    out = np.empty_like(data)
    for c, (lo, m) in enumerate(params):
        out[c] = cv.mtf(np.clip((data[c] - lo) / (1 - lo), 0, 1), m)
    return out


def unstretch(y: np.ndarray, params) -> np.ndarray:
    """Inverse of :func:`stretch` (MTF(·, 1 − m) inverts MTF(·, m))."""
    out = np.empty_like(y, dtype=np.float32)
    for c, (lo, m) in enumerate(params):
        out[c] = lo + (1 - lo) * cv.mtf(np.clip(y[c], 0, 1), 1 - m)
    return out


def find_exe(given: str | None) -> str:
    cands = [given] if given else []
    cands += [shutil.which(n) for n in EXE_NAMES]
    home = os.path.expanduser("~")
    cands += [os.path.join(home, "Applications", "StarNetv2CLI_MacOS", "starnet++"),
              r"C:\Program Files\StarNet2\bin\starnet2.exe", "/usr/local/bin/starnet2"]
    for c in cands:
        if c and os.path.isdir(c):
            for n in EXE_NAMES:
                if os.path.isfile(os.path.join(c, n)):
                    return os.path.join(c, n)
        if c and os.path.isfile(os.path.expanduser(c)):
            return os.path.abspath(os.path.expanduser(c))
    raise FileNotFoundError("StarNet executable not found - pass --exe /path/to/starnet2 "
                            "(or starnet++)")


def run_starnet(exe: str, in_tif: str, out_tif: str, stride: int | None = None) -> None:
    exe_dir = os.path.dirname(exe)
    if "starnet2" in os.path.basename(exe).lower():
        argv = [exe, "-i", in_tif, "-o", out_tif] + (["-s", str(stride)] if stride else [])
    else:                                   # StarNet++ 2.0: positional arguments
        argv = [exe, in_tif, out_tif] + ([str(stride)] if stride else [])
    proc = subprocess.run(argv, cwd=exe_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace")
    if proc.returncode != 0 or not os.path.exists(out_tif):
        raise RuntimeError(f"StarNet failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}")


def make_starless(path: str, exe: str, out: str | None = None, stars: bool = False,
                  stride: int | None = None, log=print) -> str:
    import tifffile
    t0 = time.perf_counter()
    img = fileio.load(path)
    data = img.data
    params = autostretch_params(data)
    log("autostretch (black point, midtone) per channel: "
        + ", ".join(f"({lo:.5f}, {m:.5f})" for lo, m in params))
    folder, name = os.path.split(os.path.abspath(path))
    base = os.path.splitext(name)[0]
    out = out or os.path.join(folder, f"starless_{base}.fit")
    with tempfile.TemporaryDirectory(prefix="stretchlab_starnet_") as tmp:
        tin, tout = os.path.join(tmp, "in.tif"), os.path.join(tmp, "out.tif")
        u16 = np.clip(stretch(data, params) * 65535 + 0.5, 0, 65535).astype(np.uint16)
        u16 = np.moveaxis(u16, 0, -1)
        tifffile.imwrite(tin, u16[..., 0] if u16.shape[-1] == 1 else u16,
                         photometric="minisblack" if u16.shape[-1] == 1 else "rgb")
        del u16
        log(f"running {os.path.basename(exe)} on {data.shape[2]}×{data.shape[1]} …")
        t1 = time.perf_counter()
        run_starnet(exe, tin, tout, stride)
        log(f"StarNet done in {time.perf_counter() - t1:.0f} s")
        res = tifffile.imread(tout)
    if res.ndim == 2:
        res = res[None]
    else:
        res = np.moveaxis(res, -1, 0)
    if res.shape[0] != data.shape[0]:
        res = res[:data.shape[0]] if res.shape[0] > data.shape[0] else np.repeat(res, data.shape[0], 0)
    scale = float(np.iinfo(res.dtype).max) if np.issubdtype(res.dtype, np.integer) else 1.0
    # not clipped to <= original: StarNet also smooths the sky a little, in both
    # directions, and StretchLab's signed star layer restores that exactly
    starless = unstretch(res.astype(np.float32) / np.float32(scale), params)
    hist = [f"StretchLab starnet: {os.path.basename(exe)} on {name}",
            "Siril-style unlinked autostretch, StarNet, inverse stretch"]
    fileio.write_fits(out, np.moveaxis(starless, 0, -1), hist)
    log(f"wrote {out}")
    if stars:
        sp = os.path.join(os.path.dirname(out), f"stars_{base}.fit")
        fileio.write_fits(sp, np.moveaxis(np.clip(data - starless, 0, 1), 0, -1), hist)
        log(f"wrote {sp}")
    log(f"total {time.perf_counter() - t0:.0f} s")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stretchlab starnet", description=__doc__.split("\n\n")[0])
    ap.add_argument("image", help="linear image (FITS, XISF, TIFF)")
    ap.add_argument("--exe", help="StarNet executable (starnet2 or starnet++) or its folder")
    ap.add_argument("--out", help="output FITS (default: starless_<name>.fit next to the image)")
    ap.add_argument("--stride", type=int, help="StarNet tile stride (default: StarNet's own)")
    ap.add_argument("--stars", action="store_true", help="also write stars_<name>.fit "
                                                         "(full − starless, linear)")
    a = ap.parse_args(argv)
    try:
        make_starless(a.image, find_exe(a.exe), a.out, a.stars, a.stride)
    except (OSError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
