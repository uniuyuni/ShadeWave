"""R78 shared: R73b pipeline pieces (stage-b image with night scaling, guided-filter smoothing) and marking."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r76 import wb_consistency as W  # noqa: E402

OUT = W.D / 'runs/r78'
EDITS = {'hue+30': dict(hue=1.0), 'sat-1.5': dict(sat=-1.5), 'light+1': dict(light=1.0)}


def image(key):
    """R73b input: camera WB, median .18; night images (p99 luminance > 10) rescaled to p99 = 1.5."""
    x = W.decode_camwb(W.RAWD / W.RAW[key])
    p99 = float(np.quantile(x @ W.Y, .99))
    if p99 > 10:
        x = (x * (1.5 / p99)).astype(np.float32)
    return x


def guided(m, guide, r=8, eps=1e-3):
    """He et al. guided filter, grey guide, box radius r (long edge 1024)."""
    f = lambda a: uniform_filter(a, 2 * r + 1, mode='reflect')
    mI, mp = f(guide), f(m)
    a = (f(guide * m) - mI * mp) / (f(guide * guide) - mI * mI + eps)
    b = mp - a * mI
    return np.clip(f(a) * guide + f(b), 0, 1).astype(np.float32)


def smooth_range(m, q):
    return guided(m.astype(np.float64), q[..., 0].astype(np.float64)).astype(np.float32)


def apply(x, m, edit):
    return x + m[..., None] * (P.target_rgb(x, ('acm', EDITS[edit])) - x)


def mark(arr, pts, labels=None):
    im = Image.fromarray(arr).convert('RGB')
    d = ImageDraw.Draw(im); r = 12
    for i, (x, y) in enumerate(pts):
        for col, wd in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=wd)
            d.line([x - 2 * r, y, x + 2 * r, y], fill=col, width=wd); d.line([x, y - 2 * r, x, y + 2 * r], fill=col, width=wd)
        lab = (labels or ['1', '2', '3'])[i]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            d.text((x + r + 4 + dx, y - r - 10 + dy), lab, fill=(0, 0, 0))
        d.text((x + r + 4, y - r - 10), lab, fill=(255, 255, 255))
    return im
