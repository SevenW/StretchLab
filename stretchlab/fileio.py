# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Image loading and saving.

All images are held in memory as float32 (C, H, W) in [0, 1], top row first
(display orientation).  FITS stores the bottom row first, so FITS data is
flipped on load (unless ``ROWORDER = 'TOP-DOWN'``) and flipped back on save.

FITS uses a built-in reader: it parses the header and reads the data with one
``np.fromfile`` and a fused byte-swap/flip/convert copy, done in parallel row
bands.  Compressed or unusual FITS files fall back to astropy.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

FITS_EXT = (".fit", ".fits", ".fts")
TIFF_EXT = (".tif", ".tiff")
XISF_EXT = (".xisf",)
QT_EXT = (".png", ".jpg", ".jpeg", ".bmp")
OPEN_FILTER = ("Images (*.fit *.fits *.fts *.fz *.xisf *.tif *.tiff *.png *.jpg *.jpeg);;"
               "All files (*)")

Progress = Callable[[str], None]


class ImageData:
    def __init__(self, data: np.ndarray, meta: dict):
        self.data = data          # (C, H, W) float32, C-contiguous
        self.meta = meta


# ==========================================================================
# FITS
# ==========================================================================


def _parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith("'"):
        end = raw.find("'", 1)
        while end != -1 and end + 1 < len(raw) and raw[end + 1] == "'":
            end = raw.find("'", end + 2)
        return raw[1:end].replace("''", "'").rstrip()
    v = raw.split("/", 1)[0].strip()
    if v in ("T", "F"):
        return v == "T"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v.replace("D", "E"))
        except ValueError:
            return v


def _read_header(f) -> tuple[dict, list[str]] | None:
    cards: list[str] = []
    hdr: dict = {}
    while True:
        block = f.read(2880)
        if len(block) < 2880:
            return None
        text = block.decode("ascii", errors="replace")
        for i in range(0, 2880, 80):
            card = text[i:i + 80]
            key = card[:8].strip()
            if key == "END":
                return hdr, cards
            cards.append(card)
            if card[8:10] == "= " and key not in hdr:
                hdr[key] = _parse_value(card[10:])


_BITPIX = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def _parallel_rows(fn, H: int):
    n = min(16, max(1, H // 256))
    edges = np.linspace(0, H, n + 1).astype(int)
    with ThreadPoolExecutor(max_workers=min(n, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda ab: fn(*ab), zip(edges[:-1], edges[1:])))


def read_fits(path: str, progress: Progress | None = None) -> ImageData:
    try:
        return _read_fits_fast(path, progress)
    except _NeedAstropy:
        return _read_fits_astropy(path)


class _NeedAstropy(Exception):
    pass


def _read_fits_fast(path: str, progress: Progress | None) -> ImageData:
    if path.lower().endswith(".fz"):
        raise _NeedAstropy
    with open(path, "rb") as f:
        primary = True
        while True:
            start = f.tell()
            got = _read_header(f)
            if got is None:
                raise ValueError("No image data found in FITS file")
            hdr, cards = got
            naxis = int(hdr.get("NAXIS", 0))
            dims = [int(hdr.get(f"NAXIS{i}", 0)) for i in range(1, naxis + 1)]
            bitpix = int(hdr.get("BITPIX", 8))
            nbytes = abs(bitpix) // 8 * (math.prod(dims) if dims else 0)
            if hdr.get("ZIMAGE") or hdr.get("XTENSION", "") == "BINTABLE" and hdr.get("ZBITPIX"):
                raise _NeedAstropy
            is_image = primary or str(hdr.get("XTENSION", "")).strip() == "IMAGE"
            if is_image and naxis >= 2 and nbytes > 0:
                break
            f.seek(f.tell() + (nbytes + 2879) // 2880 * 2880)
            primary = False
        if bitpix not in _BITPIX:
            raise _NeedAstropy
        W, H = dims[0], dims[1]
        C = dims[2] if naxis >= 3 else 1
        if naxis > 3 and any(d > 1 for d in dims[3:]):
            raise ValueError(f"Unsupported FITS dimensions {dims}")
        if progress:
            progress(f"Reading {W}×{H}×{C} BITPIX={bitpix} …")
        raw = np.fromfile(f, dtype=_BITPIX[bitpix], count=W * H * C).reshape(C, H, W)
    if C == 4 or C == 2:
        raw, C = raw[:1] if C == 2 else raw[:3], (1 if C == 2 else 3)
    elif C > 4:
        raw, C = raw[:1], 1

    bscale = float(hdr.get("BSCALE", 1.0))
    bzero = float(hdr.get("BZERO", 0.0))
    flip = str(hdr.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
    out = np.empty((C, H, W), np.float32)

    if bitpix == 16 and bscale == 1 and bzero == 32768:
        offset, scale = 32768.0, 1 / 65535.0
    elif bitpix == 32 and bscale == 1 and bzero == 2147483648:
        offset, scale = 2147483648.0, 1 / 4294967295.0
    elif bitpix > 0:
        bscale = bscale or 1.0
        full = {8: 255.0, 16: 65535.0}.get(bitpix, 4294967295.0)
        offset, scale = bzero / bscale, bscale / full
    else:
        bscale = bscale or 1.0
        offset, scale = bzero / bscale, bscale

    def work(a, b):
        for c in range(C):
            src = raw[c, H - b:H - a][::-1] if flip else raw[c, a:b]
            dst = out[c, a:b]
            np.copyto(dst, src, casting="unsafe")
            if offset:
                dst += np.float32(offset)
            if scale != 1:
                dst *= np.float32(scale)

    _parallel_rows(work, H)
    meta = dict(format="FITS", bitpix=bitpix, header=hdr, cards=cards, flipped=flip,
                source_dtype=_BITPIX[bitpix])
    return ImageData(_normalize_float(out, meta, progress), meta)


def _read_fits_astropy(path: str) -> ImageData:
    from astropy.io import fits  # optional dependency
    with fits.open(path, memmap=False) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim >= 2)
        data = np.asarray(hdu.data, dtype=np.float32)
        hdr = dict(hdu.header)
    if data.ndim == 2:
        data = data[None]
    flip = str(hdr.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
    if flip:
        data = data[:, ::-1]
    if data.shape[0] not in (1, 3):
        data = data[:3] if data.shape[0] > 3 else data[:1]
    bitpix = int(hdr.get("BITPIX", -32))
    if bitpix == 16:
        data = data / 65535.0
    elif bitpix == 8:
        data = data / 255.0
    meta = dict(format="FITS", bitpix=bitpix, header=hdr, cards=[], flipped=flip)
    return ImageData(_normalize_float(np.ascontiguousarray(data, np.float32), meta), meta)


def _normalize_float(a: np.ndarray, meta: dict, progress: Progress | None = None) -> np.ndarray:
    """Clean NaN/inf, clip negatives, rescale to [0, 1] if needed (in place)."""
    if progress:
        progress("Checking value range …")
    np.nan_to_num(a, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(a.max())
    mn = float(a.min())
    meta["raw_min"], meta["raw_max"] = mn, mx
    if mn < 0:
        np.maximum(a, 0, out=a)
    if mx > 1.0 + 1e-6:
        s = 65535.0 if mx <= 65535.5 else mx
        a *= np.float32(1.0 / s)
        meta["rescaled_by"] = s
    return a


def write_fits(path: str, data_hwc: np.ndarray, history: list[str] | None = None) -> None:
    """Write float32 image (H, W, C) as a standard bottom-up FITS file."""
    H, W, C = data_hwc.shape
    cards = [("SIMPLE", True), ("BITPIX", -32), ("NAXIS", 2 if C == 1 else 3),
             ("NAXIS1", W), ("NAXIS2", H)]
    if C > 1:
        cards.append(("NAXIS3", C))
    cards += [("BZERO", 0.0), ("BSCALE", 1.0), ("CREATOR", "StretchLab")]

    def card(k, v):
        if isinstance(v, bool):
            s = f"{'T' if v else 'F':>20}"
        elif isinstance(v, str):
            s = f"'{v:<8}'"
        elif isinstance(v, int):
            s = f"{v:>20}"
        else:
            s = f"{v:>20.10G}"
        return f"{k:<8}= {s}".ljust(80)[:80]

    lines = [card(k, v) for k, v in cards]
    for h in history or []:
        h = h.encode("ascii", "replace").decode("ascii").replace("?", "-") if not h.isascii() else h
        while h:
            lines.append(("HISTORY " + h[:72]).ljust(80))
            h = h[72:]
    lines.append("END".ljust(80))
    header = "".join(lines)
    header += " " * ((2880 - len(header) % 2880) % 2880)
    planes = np.ascontiguousarray(np.moveaxis(data_hwc, -1, 0)[:, ::-1, :], dtype=">f4")
    raw = header.encode("ascii", "replace")          # before open(): never leave an empty file
    with open(path, "wb") as f:
        f.write(raw)
        planes.tofile(f)
        pad = (2880 - planes.nbytes % 2880) % 2880
        f.write(b"\0" * pad)


# ==========================================================================
# other formats
# ==========================================================================


def _from_hwc(arr: np.ndarray, meta: dict) -> ImageData:
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            pass                                   # planar already
        else:
            arr = np.moveaxis(arr, -1, 0)
    if arr.shape[0] == 4:
        arr = arr[:3]
    elif arr.shape[0] == 2:
        arr = arr[:1]
    if np.issubdtype(arr.dtype, np.integer):
        scale = 1.0 / float(np.iinfo(arr.dtype).max)
        out = np.ascontiguousarray(arr, dtype=np.float32)
        out *= np.float32(scale)
        meta["source_dtype"] = str(arr.dtype)
        return ImageData(out, meta)
    out = np.ascontiguousarray(arr, dtype=np.float32)
    return ImageData(_normalize_float(out, meta), meta)


def read_tiff(path: str) -> ImageData:
    import tifffile
    return _from_hwc(tifffile.imread(path), dict(format="TIFF", flipped=False))


def read_xisf(path: str) -> ImageData:
    try:
        from xisf import XISF
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("XISF support needs the 'xisf' package: pip install xisf") from e
    return _from_hwc(XISF.read(path), dict(format="XISF", flipped=False))


def read_qt(path: str) -> ImageData:
    from PySide6.QtGui import QImage
    img = QImage(path)
    if img.isNull():
        raise ValueError(f"Cannot read {path}")
    gray = img.isGrayscale()
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), np.uint8, count=img.bytesPerLine() * h)
    arr = buf.reshape(h, img.bytesPerLine())[:, :w * 3].reshape(h, w, 3).copy()
    if gray:
        arr = arr[..., :1]
    return _from_hwc(arr, dict(format=os.path.splitext(path)[1][1:].upper(), flipped=False))


def load(path: str, progress: Progress | None = None) -> ImageData:
    ext = os.path.splitext(path)[1].lower()
    if ext in FITS_EXT or ext == ".fz":
        img = read_fits(path, progress)
    elif ext in TIFF_EXT:
        img = read_tiff(path)
    elif ext in XISF_EXT:
        img = read_xisf(path)
    else:
        img = read_qt(path)
    img.meta["path"] = path
    return img


def save(path: str, out_hwc: np.ndarray, history: list[str] | None = None) -> None:
    """Save stretched output. ``out_hwc`` is float32 (H, W, C) in [0, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext in FITS_EXT:
        write_fits(path, out_hwc.astype(np.float32, copy=False), history)
    elif ext in TIFF_EXT:
        import tifffile
        u16 = np.clip(out_hwc * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        if u16.shape[2] == 1:
            u16 = u16[..., 0]
        tifffile.imwrite(path, u16, photometric="rgb" if u16.ndim == 3 else "minisblack",
                         software="StretchLab")
    else:
        from PySide6.QtGui import QImage
        u8 = np.ascontiguousarray(np.clip(out_hwc * 255.0 + 0.5, 0, 255).astype(np.uint8))
        h, w, c = u8.shape
        fmt = QImage.Format.Format_RGB888 if c == 3 else QImage.Format.Format_Grayscale8
        img = QImage(u8.data, w, h, w * c, fmt)
        if not img.save(path, quality=95):
            raise IOError(f"Could not write {path}")
