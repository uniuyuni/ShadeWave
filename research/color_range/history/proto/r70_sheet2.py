"""Prototype: R70 judgement sheet that shows WHERE the range is seeded and WHERE its edge is.

usage: python r70_sheet2.py <worktree> <RAW dir> <out dir> [names...]
Per image: row 1 = full frame (original + A..E), row 2 = 2x crop around the seed.
- seed: ring + crosshair at the eyedropper point, seed colour swatch next to the title
- edge: m = 0.5 contour in magenta (the "selected" line), m = 0.15 in cyan (outer fringe)
- selected keeps its colour, unselected is dark grey (same as R70)
Does not change any research code.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

wt, raw, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(wt))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r68 import layers as L  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

# same tables as run_r70.py (importing it would run it)
RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF',
       'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF', 'yellow': '_DSF9281.RAF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
METHODS = ['spot', 'spot_ml', 'acm_base', 'acm_adapt', 'spot_norm']
LABEL = {'spot': 'A spot m', 'spot_ml': 'B spot ml (R68)', 'acm_base': 'C ACM fixed',
         'acm_adapt': 'D ACM adaptive', 'spot_norm': 'E candidate'}
MAG, CYA = np.array([255, 0, 255], np.uint8), np.array([0, 230, 255], np.uint8)


def seeds(name, h, w):
    """Seed points in full-res pixel coords, mirroring layers.layer1_range."""
    if name == 'yellow':
        return [(271 * w / 320, 117 * h / 214), (265 * w / 320, 143 * h / 214)]
    sp = L.SPOTS[name]
    if sp is None:
        fx, fy = {'red': (.51, .45), 'glass': (.69, .42)}[name]; sp = (fx * 640, fy * h / w * 640)
    return [(sp[0] * w / 640, sp[1] * w / 640)]


def overlay(disp, m):
    d = disp.astype(np.float32); g = d.mean(-1, keepdims=True) * .35
    o = np.uint8(np.clip(g + (d - g) * m[..., None], 0, 255))
    for thr, col in ((.15, CYA), (.5, MAG)):
        b = m > thr
        o[b & ~binary_erosion(b, iterations=1)] = col
    return o


def mark(dr, x, y, sc=1.0):
    r = 9 * sc
    for c, wd in (('black', 4), ('white', 2)):
        dr.ellipse((x - r, y - r, x + r, y + r), outline=c, width=wd)
        dr.line((x - 2 * r, y, x - r, y), fill=c, width=wd); dr.line((x + r, y, x + 2 * r, y), fill=c, width=wd)
        dr.line((x, y - 2 * r, x, y - r), fill=c, width=wd); dr.line((x, y + r, x, y + 2 * r), fill=c, width=wd)


names = sys.argv[4:] or list(RAW)
for name in names:
    x = P.decode_raw(raw / RAW[name])
    ms, r, ci = RM.all_methods(x, name)
    disp = P.to_display(x); h, w = disp.shape[:2]
    pts = seeds(name, h, w)
    sw = [tuple(int(v) for v in disp[int(np.clip(py, 0, h - 1)), int(np.clip(px, 0, w - 1))]) for px, py in pts]
    tiles = [('original', disp, None)] + [(LABEL[k], overlay(disp, ms[k]), ms[k]) for k in METHODS]
    TW = 400; s = TW / w; TH = int(h * s); HD = 26
    # crop around the first seed, shown at 2x of the full-res pixels
    cx, cy = pts[0]; cw, ch = TW // 2, int(TH / 2)
    x0 = int(np.clip(cx - cw / 2, 0, w - cw)); y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    sheet = Image.new('RGB', (TW * 6, (TH + HD) * 2 + 24), 'white'); dr = ImageDraw.Draw(sheet)
    dr.text((4, 4), f'{name}  category={["red","orange","yellow","green","cyan","blue","purple","magenta"][ci]}  '
            'ring = eyedropper seed / magenta line = m 0.5 (selected edge) / cyan line = m 0.15 (fringe) / '
            'row 2 = 2x around the seed', fill='black')
    for i, (sx, sy) in enumerate(pts):
        dr.rectangle((TW * 6 - 30 * (len(pts) - i) - 4, 2, TW * 6 - 30 * (len(pts) - i) + 20, 20), fill=sw[i], outline='black')
    for i, (lab, im, m) in enumerate(tiles):
        X = i * TW
        for row in range(2):
            Y = 24 + row * (TH + HD)
            if row == 0:
                tile = Image.fromarray(im).resize((TW, TH), Image.LANCZOS); off, sc = (0, 0), s
            else:
                tile = Image.fromarray(im[y0:y0 + ch, x0:x0 + cw]).resize((TW, TH), Image.NEAREST); off, sc = (x0, y0), TW / cw
            sheet.paste(tile, (X, Y + HD)); td = ImageDraw.Draw(sheet)
            for px, py in pts:
                mark(td, X + (px - off[0]) * sc, Y + HD + (py - off[1]) * sc, 1.0 if row == 0 else 1.4)
            if row == 0 and m is not None:
                lab2 = f'{lab}  area {100 * (m > .5).mean():.1f}%'
            else:
                lab2 = lab if row == 0 else f'{lab} (2x)'
            td.text((X + 4, Y + 6), lab2, fill='black')
            if row == 0:
                td.rectangle((X + x0 * s, Y + HD + y0 * s, X + (x0 + cw) * s, Y + HD + (y0 + ch) * s), outline='yellow', width=1)
    sheet.save(out / f'{name}_range_v2.png')
    print(name, 'seed px', [(round(a), round(b)) for a, b in pts], 'colour', sw, flush=True)
