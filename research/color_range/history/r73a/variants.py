"""R73a: one family of eyedropper ranges built on R70 F/G (r70/range_methods.spot_full).

spot_range(q, px, l_weight, tail)
  l_weight : 0 (= F), .25, .5 (= G) - weight of the lightness distance around the seed
  tail     : 'cut'  - R70 F as is: absolute chroma gate smooth((C-.0125)/.0125) and the weak-tail cut
                      m * smooth((m-.08)/.17) (zero below m=.08)
             'soft' - no zero region. Pixels close to grey get a higher power of m (m**(1+2n), n = 1 at grey,
                      0 well away from it, width tied to the seed chroma), then a soft knee m * smooth(m/.25).
                      Continuous in value and slope; the low-chroma tail is lowered, not cut.
All in OKLab of the post-WB/exposure linear ProPhoto image. Research only.
"""
from __future__ import annotations

import numpy as np

from research.color_range.history.r70.range_methods import _cdist, _hue_deg


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


NEUTRAL_C = .025  # seed chroma below which hue is meaningless (same as F)


def spot_range(q, px, l_weight=0.0, tail='cut', half=3):
    h, w = q.shape[:2]
    x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
    win = (slice(max(y0 - half, 0), y0 + half + 1), slice(max(x0 - half, 0), x0 + half + 1))
    patch = q[win].reshape(-1, 3)
    seed = np.median(patch, 0)
    Ls, Cs = float(seed[0]), float(np.hypot(seed[1], seed[2]))
    zl = (q[..., 0] - Ls) / max(.06, 2.5 * float(patch[:, 0].std()))
    C = np.hypot(q[..., 1], q[..., 2])
    if Cs < NEUTRAL_C:
        sab = max(.012, 2.5 * float(np.sqrt(((patch[:, 1:] - seed[1:]) ** 2).sum(1).mean())))
        zab = np.hypot(q[..., 1] - seed[1], q[..., 2] - seed[2]) / sab
        m = np.exp(-.5 * (zab ** 2 + l_weight * zl ** 2))
    else:
        hs = float(np.degrees(np.arctan2(seed[2], seed[1])) % 360)
        hw = max(8.0, 2.5 * float(np.sqrt(np.mean(_cdist(_hue_deg(patch[None])[0], hs) ** 2))))
        zc = np.log(np.maximum(C, 1e-6) / Cs) / np.log(1.7)
        zh = _cdist(_hue_deg(q), hs) / hw
        m = np.exp(-.5 * (zc ** 2 + zh ** 2 + l_weight * zl ** 2))
        if tail == 'cut':
            m = m * smooth((C - .5 * NEUTRAL_C) / (.5 * NEUTRAL_C))
        else:
            n = np.exp(-.5 * (C / max(.012, .35 * Cs)) ** 2)  # 1 at grey, ~0 at the seed chroma
            m = m ** (1 + 2 * n)
    if tail == 'cut':
        m = m * smooth((m - .08) / .17)
    else:
        m = m * smooth(m / .25)
    ref = float(np.quantile(m[win], .5))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)


VARIANTS = {f'L{lw:g}_{t}': (lw, t) for t in ('cut', 'soft') for lw in (0.0, .25, .5)}
# L0_cut == R70 F, L0.5_cut == R70 G
