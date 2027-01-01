# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
"""Batch A/B comparison: classic full-image stretch vs star-separated.

    run_stretchlab.sh compare M45.fit                       # starless_* found next to it
    run_stretchlab.bat compare M45.fit --starless starless_M45.fit --starless starless_sxt_M45.fit
    python -m stretchlab compare M45.fit --stretch ghs,hms,asinh --stars asinh --star-target 0.08

For every stretch of the default gallery (or ``--stretch``) it renders the
classic stretch of the whole image and the star-separated version for every
starless layer (so StarNet and StarXTerminator can be compared too), and writes
to ``<image folder>/<name>_starsep/`` (or ``--out``):

  index.html      A/B viewer: press and hold an image to flip, keys 1-9 pick a column
  overview.jpg    contact sheet, one row per stretch
  crops_*.jpg     the same at 100 % for detail regions (densest stars, brightest
                  nebula, centre; or ``--crop x,y,w,h``)
  metrics.csv     score, sky, lift, noise, star area, blown … of every frame
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
import time

import numpy as np

from . import engine, fileio, metrics, starsep
from .image import AstroImage
from .stretches import DEFAULT_GALLERY, REGISTRY

CELL_LABEL_H = 34


# --------------------------------------------------------------------------
# Qt (only for drawing labels and writing JPEG/PNG)
# --------------------------------------------------------------------------

def _qt():
    if not os.environ.get("QT_QPA_PLATFORM"):
        headless = (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
                    and not os.environ.get("WAYLAND_DISPLAY")) or \
                   (sys.platform == "darwin" and os.environ.get("SSH_CONNECTION"))
        if headless:
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.instance() or QGuiApplication(["stretchlab-compare"])


def _qimage(buf: np.ndarray):
    from PySide6.QtGui import QImage
    buf = np.ascontiguousarray(buf)
    h, w, c = buf.shape
    if c == 1:
        buf = np.ascontiguousarray(np.repeat(buf, 3, axis=2))
    return QImage(buf.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _scaled(img, width: int):
    from PySide6.QtCore import Qt
    if img.width() <= width:
        return img
    return img.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)


OVERSAMPLE = 2      # overview: stretch this many pyramid levels finer, then average down


def _downsample(buf: np.ndarray, width: int) -> np.ndarray:
    """Area-average a stretched (h, w, C) uint8 frame down to ``width``."""
    h, w = buf.shape[:2]
    if w <= width:
        return buf
    return engine.area_resize(buf, width, max(1, int(round(width * h / w))))


def _sheet(rows: list[list], col_titles: list[str], row_titles: list[str], cell_w: int,
           path: str, title: str):
    """rows[r][c] = (QImage, caption).  Writes a labelled contact sheet."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    ncol = len(col_titles)
    cells = [[_scaled(im, cell_w) for im, _ in r] for r in rows]
    cell_h = max(im.height() for r in cells for im in r)
    gap, head, side = 6, 40, 0
    W = side + ncol * (cell_w + gap) + gap
    H = head + len(rows) * (cell_h + CELL_LABEL_H + gap) + gap
    sheet = QImage(W, H, QImage.Format.Format_RGB888)
    sheet.fill(QColor(12, 12, 14))
    p = QPainter(sheet)
    f = QFont()
    f.setPixelSize(16)
    p.setFont(f)
    p.setPen(QColor(230, 230, 230))
    p.drawText(QRectF(gap, 4, W - 2 * gap, 18), Qt.AlignmentFlag.AlignLeft, title)
    f.setPixelSize(13)
    p.setFont(f)
    for c, t in enumerate(col_titles):
        p.drawText(QRectF(side + gap + c * (cell_w + gap), 22, cell_w, 16),
                   Qt.AlignmentFlag.AlignCenter, t)
    for r, row in enumerate(cells):
        y = head + r * (cell_h + CELL_LABEL_H + gap)
        for c, im in enumerate(row):
            x = side + gap + c * (cell_w + gap)
            p.drawImage(x, y, im)
            p.setPen(QColor(230, 230, 230))
            p.drawText(QRectF(x + 2, y + cell_h + 1, cell_w - 4, 16), Qt.AlignmentFlag.AlignLeft,
                       row_titles[r] if c == 0 else "")
            p.setPen(QColor(170, 170, 170))
            p.drawText(QRectF(x + 2, y + cell_h + 17, cell_w - 4, 16), Qt.AlignmentFlag.AlignLeft,
                       rows[r][c][1])
    p.end()
    sheet.save(path, quality=90)


# --------------------------------------------------------------------------
# detail regions
# --------------------------------------------------------------------------

def _best_window(score: np.ndarray, win: int) -> tuple[int, int]:
    """Top-left (y, x) of the win×win window with the largest sum."""
    ii = np.pad(np.cumsum(np.cumsum(score, 0), 1), ((1, 0), (1, 0)))
    s = ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(y), int(x)


def auto_crops(full: AstroImage, sl: AstroImage | None, size: int) -> list[tuple[str, tuple]]:
    W, H = full.width, full.height
    size = min(size, W, H)
    crops = []
    if sl is not None:
        lvl = min(3, len(full.levels) - 1, len(sl.levels) - 1)
        f = 2 ** lvl
        a, b = full.levels[lvl].mean(axis=0), sl.levels[lvl].mean(axis=0)
        win = max(2, size // f)
        if win < min(a.shape):
            stars = np.clip(a - b, 0, None)
            y, x = _best_window(stars / (stars.max() + 1e-12), win)
            crops.append(("densest stars", (x * f, y * f, size, size)))
            neb = np.clip(b - np.median(b), 0, None)
            y, x = _best_window(neb / (neb.max() + 1e-12), win)
            crops.append(("brightest nebula", (x * f, y * f, size, size)))
    crops.append(("centre", ((W - size) // 2, (H - size) // 2, size, size)))
    out, seen = [], set()
    for name, (x, y, w, h) in crops:       # drop near-duplicates
        key = (round(x / (size / 2)), round(y / (size / 2)))
        if key not in seen:
            seen.add(key)
            out.append((name, (max(0, min(x, W - w)), max(0, min(y, H - h)), w, h)))
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _caption(m: dict) -> str:
    return f"score {m['score']:.0f}  " + metrics.tile_line(m)


def _level_for(img: AstroImage, width: int) -> int:
    """Coarsest pyramid level that is still at least ``width`` wide."""
    best = 0
    for i, lv in enumerate(img.levels):
        if lv.shape[2] >= width:
            best = i
    return best


def _items(args) -> list[tuple[str, dict, str]]:
    if not args.stretch:
        return [(k, dict(p), lbl or REGISTRY[k].name) for k, p, lbl in DEFAULT_GALLERY]
    out = []
    for k in args.stretch.split(","):
        k = k.strip()
        if k not in REGISTRY:
            raise ValueError(f"unknown stretch {k!r}; choose from {', '.join(REGISTRY)}")
        out.append((k, {}, REGISTRY[k].name))
    return out


def run(args, log=print) -> str:
    t0 = time.perf_counter()
    _qt()
    engine.warmup()
    full_d = fileio.load(args.image)
    full = AstroImage(full_d.data, full_d.meta, os.path.basename(args.image))
    full.build_pyramid()
    sl_paths = args.starless or starsep.find_starless(args.image)
    if not sl_paths:
        raise ValueError(f"no starless layer given and no *starless* file with the name of "
                         f"{os.path.basename(args.image)} next to it")
    layers = []
    for p in sl_paths:
        d = fileio.load(p)
        starsep.check_aligned(full.data, d.data)
        sl = AstroImage(d.data, d.meta, os.path.basename(p))
        sl.build_pyramid()
        layers.append((sl, starsep.aligned_samples(full.data, sl.data)))
        log(f"starless layer: {p}")
        log("  " + starsep.quality_text(starsep.removal_quality(full.levels, sl.levels)))
    starsep.warmup()
    base = os.path.splitext(os.path.basename(args.image))[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.image)), f"{base}_starsep")
    os.makedirs(out, exist_ok=True)

    star = {"sx_stars": args.stars, "sx_star_target": args.star_target,
            "sx_strength": args.strength, "sx_blend": args.blend, "sx_star_sat": args.star_sat}
    cols = [("full", "full image stretch", None, "full")]
    for i, (sl, _) in enumerate(layers):
        tag = sl.name if len(layers) > 1 else "star-separated"
        cols.append((f"sep{i}", f"star-separated ({sl.name})" if len(layers) > 1 else tag, i,
                     "composite"))
    if args.layers:
        cols += [("starless", "starless layer", 0, "starless"), ("stars", "stars layer", 0, "stars")]

    # stretch OVERSAMPLE levels finer than the overview needs, then average down:
    # stretching binned linear data would make the stars look bigger than they are
    lvl = min(_level_for(full, args.width), *(len(sl.levels) - 1 for sl, _ in layers))
    lvl = max(0, lvl - OVERSAMPLE)
    crops = [(f"crop {i + 1}", tuple(int(v) for v in c.split(","))) for i, c in enumerate(args.crop)] \
        if args.crop else auto_crops(full, layers[0][0], args.crop_size)
    log(f"overview stretched at pyramid level {lvl} ({full.levels[lvl].shape[2]} px wide), "
        f"crops: " + "; ".join(f"{n} {r}" for n, r in crops))

    items = _items(args)
    overview_rows, crop_rows = [], [[] for _ in crops]
    records, page = [], []
    for si, (key, params, label) in enumerate(items):
        p = {**params, **star}
        row, crow = [], [[] for _ in crops]
        frames = []
        for cid, ctitle, li, mode in cols:
            sl, samples = layers[li if li is not None else 0]
            if mode == "full":
                prep, plan = engine.prepare(full.stats, key, p), None
            else:
                plan = starsep.prepare(full.stats, sl.stats, key, {**p, "sx_mode": mode})
                prep = plan.main
            m = starsep.evaluate(samples, prep, plan)

            def render(a, b):
                return starsep.render(a, b, plan) if plan is not None else engine.apply(a, prep)
            ov = _qimage(_downsample(render(full.levels[lvl], sl.levels[lvl]), args.width))
            fn = f"{si:02d}_{key}_{cid}.jpg"
            ov.save(os.path.join(out, fn), quality=92)
            row.append((ov, _caption(m)))
            cfiles = []
            for k, (_, (x, y, w, h)) in enumerate(crops):
                region = (slice(None), slice(y, y + h), slice(x, x + w))
                ci = _qimage(render(full.data[region], sl.data[region]))
                cfn = f"{si:02d}_{key}_{cid}_crop{k + 1}.jpg"
                ci.save(os.path.join(out, cfn), quality=94)
                crow[k].append((ci, _caption(m)))
                cfiles.append(cfn)
            frames.append(dict(col=ctitle, file=fn, crops=cfiles, caption=_caption(m)))
            rec = {"stretch": label, "key": key, "column": ctitle, "profile": m["profile"]}
            rec.update({k: round(float(v), 5) for k, v in m.items()
                        if k not in ("out_hist", "penalties", "profile")})
            rec["penalties"] = metrics.penalty_text(m, n=5)
            records.append(rec)
        overview_rows.append(row)
        for k in range(len(crops)):
            crop_rows[k].append(crow[k])
        page.append(dict(label=label, key=key, frames=frames))
        log(f"  {label:28s} " + " | ".join(
            f"{c[1]}: {r['score']:.0f}" + (f" / stars {100 * r['star_area']:.1f}%"
                                           if "star_area" in r else "")
            for c, r in zip(cols, records[-len(cols):])))

    titles = [c[1] for c in cols]
    labels = [lbl for _, _, lbl in items]
    cell_w = max(240, min(args.width, 1800 // len(cols)))
    _sheet(overview_rows, titles, labels, cell_w, os.path.join(out, "overview.jpg"),
           f"{full.name}: full-image stretch vs star-separated")
    for k, (name, rect) in enumerate(crops):
        _sheet(crop_rows[k], titles, labels, min(rect[2], max(240, 1800 // len(cols))),
               os.path.join(out, f"crops_{k + 1}.jpg"),
               f"{full.name}: 100 % crop '{name}' at x={rect[0]} y={rect[1]} ({rect[2]}×{rect[3]})")
    with open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for r in records for k in r))     # union, first-seen order
        keys.append(keys.pop(keys.index("penalties")))
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(records)
    _html(os.path.join(out, "index.html"), full.name, [sl.name for sl, _ in layers], titles,
          crops, page, star)
    log(f"wrote {out} in {time.perf_counter() - t0:.1f} s")
    return out


def _html(path, name, sl_names, titles, crops, page, star):
    e = html.escape
    parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<title>StretchLab A/B - {e(name)}</title>
<style>
body {{ background:#111; color:#ddd; font:14px system-ui, sans-serif; margin:16px; }}
h2 {{ margin:28px 0 6px; font-size:17px; }}
.ab {{ position:relative; display:inline-block; margin:4px 8px 4px 0; vertical-align:top; }}
.ab img {{ display:block; max-width:96vw; cursor:pointer; user-select:none; }}
.ab .tag {{ position:absolute; left:0; top:0; background:#000a; padding:3px 7px; }}
.cap {{ color:#999; font-size:12px; margin:2px 0 8px; }}
.tabs button {{ background:#222; color:#ccc; border:1px solid #444; margin-right:4px;
               padding:3px 8px; cursor:pointer; }}
.tabs button.on {{ background:#2a5c9a; color:#fff; }}
.crops {{ display:flex; flex-wrap:wrap; }}
code {{ color:#9cf; }}
</style></head><body>
<h1 style="font-size:20px">{e(name)}: full-image stretch vs star-separated</h1>
<p>Starless layer{'s' * (len(sl_names) > 1)}: {', '.join(f'<code>{e(n)}</code>' for n in sl_names)}.
Star settings: <code>{e(json.dumps(star))}</code><br>
<b>Press and hold</b> an image to flip between the first two columns (A/B blink) ·
keys <b>1–{len(titles)}</b> show that column everywhere · ‘stars’ = share of the frame
covered by visible star light.</p>
"""]
    for i, s in enumerate(page):
        fr = s["frames"]
        parts.append(f'<h2>{e(s["label"])} <span style="color:#777">[{e(s["key"])}]</span></h2>')
        sets = [[f["file"] for f in fr]] + [[f["crops"][k] for f in fr] for k in range(len(crops))]
        caps = [f["caption"] for f in fr]
        tabs = "".join(f'<button data-c="{c}">{c + 1}: {e(t)}</button>' for c, t in enumerate(titles))
        parts.append(f'<div class="tabs" data-s="{i}">{tabs}</div>')
        parts.append(f'<div class="cap" id="cap{i}">{e(caps[0])}</div>')
        parts.append('<div>')
        for k, srcs in enumerate(sets):
            if k == 1:
                parts.append('</div><div class="crops">')
            sub = "" if k == 0 else crops[k - 1][0]
            parts.append(f'<div class="ab" data-s="{i}" data-sub="{e(sub)}" '
                         f'data-srcs=\'{e(json.dumps(srcs))}\' data-caps=\'{e(json.dumps(caps))}\'>'
                         f'<img src="{e(srcs[0])}" loading="lazy">'
                         f'<span class="tag">{e(titles[0])}{" · " + e(sub) if sub else ""}'
                         f'</span></div>')
        parts.append('</div>')
    parts.append(f"""<script>
const titles = {json.dumps(titles)};
function show(s, c) {{
  document.querySelectorAll('.ab[data-s="' + s + '"]').forEach(d => {{
    const srcs = JSON.parse(d.dataset.srcs), caps = JSON.parse(d.dataset.caps);
    d.querySelector('img').src = srcs[c];
    d.querySelector('.tag').textContent = titles[c] + (d.dataset.sub ? ' · ' + d.dataset.sub : '');
    document.getElementById('cap' + s).textContent = caps[c];
  }});
  document.querySelectorAll('.tabs[data-s="' + s + '"] button').forEach(b =>
    b.classList.toggle('on', +b.dataset.c === c));
}}
const cur = {{}};
document.querySelectorAll('.tabs').forEach(t => {{ cur[t.dataset.s] = 0; show(t.dataset.s, 0); }});
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {{
  const s = b.parentNode.dataset.s; cur[s] = +b.dataset.c; show(s, cur[s]); }});
document.querySelectorAll('.ab img').forEach(im => {{
  const s = im.parentNode.dataset.s;
  const flip = on => show(s, on ? (cur[s] === 1 ? 0 : 1) : cur[s]);
  im.addEventListener('pointerdown', ev => {{ ev.preventDefault(); flip(true); }});
  ['pointerup', 'pointerleave'].forEach(t => im.addEventListener(t, () => flip(false)));
}});
document.addEventListener('keydown', ev => {{
  const c = parseInt(ev.key) - 1;
  if (c >= 0 && c < titles.length) Object.keys(cur).forEach(s => {{ cur[s] = c; show(s, c); }});
}});
</script></body></html>""")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stretchlab compare",
                                 description="A/B: full-image stretch vs star-separated stretch")
    ap.add_argument("image", help="original linear image")
    ap.add_argument("--starless", action="append",
                    help="linear starless layer (repeat to compare tools; default: every "
                         "*starless* file with the image name next to it)")
    ap.add_argument("--stretch", help="comma-separated stretch keys (default: the default "
                                      f"gallery). Keys: {', '.join(REGISTRY)}")
    ap.add_argument("--stars", default="match", choices=starsep.STAR_CURVES,
                    help="star curve (default: match = stars as in the full-image stretch)")
    ap.add_argument("--star-target", type=float, default=0.10,
                    help="strength of the asinh/masked/mtf star curve (default 0.10)")
    ap.add_argument("--strength", type=float, default=1.0, help="star strength (default 1)")
    ap.add_argument("--blend", default="screen", choices=starsep.BLENDS)
    ap.add_argument("--star-sat", type=float, default=1.0, help="star saturation (default 1)")
    ap.add_argument("--layers", action="store_true",
                    help="also show the starless and stars layers on their own")
    ap.add_argument("--width", type=int, default=1400, help="overview width in px (default 1400)")
    ap.add_argument("--crop", action="append", help="detail region x,y,w,h in full-resolution "
                                                    "pixels (repeatable; default: automatic)")
    ap.add_argument("--crop-size", type=int, default=600, help="automatic crop size (default 600)")
    ap.add_argument("--out", help="output folder (default: <image folder>/<name>_starsep)")
    a = ap.parse_args(argv)
    try:
        run(a)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
