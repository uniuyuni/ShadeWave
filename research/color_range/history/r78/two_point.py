"""R78: lightness tolerance slider (A) vs two-point selection (B), on the R73b pipeline.

A   one eyedropper, lightness weight lw (R73b default .25; looser .1, 0) - the slider.
B_union  two eyedroppers, union of two R73b hills: max(m1, m2) (Lightroom-style additive eyedropper).
B_seg    two eyedroppers, one range around the SEGMENT between the two seed colours in the R70 F distance
         space (lightness/sqrt(lw), log chroma / log 1.7, hue / hue width): every colour "between" the two
         clicked colours is fully in, falloff around it is the same as for one point.
All memberships then get the R73b guided filter (guide OKLab L, r 8, eps 1e-3). Research only.
usage: python two_point.py   -> runs/r78/r78_metrics.json, display JPEGs
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r70.range_methods import _cdist, _hue_deg  # noqa: E402
from research.color_range.history.r73a import variants as V  # noqa: E402
from research.color_range.history.r78 import common as C  # noqa: E402

# second points (pixel at long edge 1024), chosen by looking at the R73b mask (pick.py) and probing the colour
SECOND = {'IMGP1322': (560, 560),   # shaded base of the centre plume: L .42 vs seed .58, same hue/chroma
          'IMG2338': (440, 310)}    # dark berries left of the seed: L .52 vs .81, chroma .053 vs .155
KEYS = ['IMGP1322', 'IMG2338', 'glass']


def _seed(q, px, half=3):
    h, w = q.shape[:2]; x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
    win = (slice(max(y0 - half, 0), y0 + half + 1), slice(max(x0 - half, 0), x0 + half + 1))
    patch = q[win].reshape(-1, 3); s = np.median(patch, 0)
    hs = float(np.degrees(np.arctan2(s[2], s[1])) % 360)
    return dict(win=win, q=s.tolist(), L=float(s[0]), C=float(np.hypot(s[1], s[2])), h=hs,
                sL=max(.06, 2.5 * float(patch[:, 0].std())),
                hw=max(8.0, 2.5 * float(np.sqrt(np.mean(_cdist(_hue_deg(patch[None])[0], hs) ** 2)))))


def seg_range(q, p1, p2, lw=.25):
    """B_seg. Chromatic seeds: polar (log chroma, hue) like F. If either seed is near grey (F's neutral limit),
    the segment is taken in plain (L, a, b) with F's grey a/b width, as F does for one grey seed."""
    a, b = _seed(q, p1), _seed(q, p2)
    sL, hw = max(a['sL'], b['sL']), max(a['hw'], b['hw'])
    C_ = np.hypot(q[..., 1], q[..., 2])
    if min(a['C'], b['C']) < V.NEUTRAL_C:
        sab = .012 * 2.5  # F's grey width floor x 2.5 (patch spread not tracked here; simplification)
        k = np.array([np.sqrt(lw) / sL, 1 / sab, 1 / sab])
        u = q * k; z1, z2 = np.array(a['q']) * k, np.array(b['q']) * k
        d = z2 - z1; t = np.clip(((u - z1) @ d) / max(d @ d, 1e-12), 0, 1)
        m = np.exp(-.5 * ((u - z1 - t[..., None] * d) ** 2).sum(-1))
        m = m * V.smooth((m - .08) / .17)
        ref = min(float(np.quantile(m[a['win']], .5)), float(np.quantile(m[b['win']], .5)))
        return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
    dh = ((_hue_deg(q) - a['h'] + 540) % 360) - 180                       # signed hue relative to seed 1
    u = np.stack([np.sqrt(lw) * q[..., 0] / sL, np.log(np.maximum(C_, 1e-6)) / np.log(1.7), dh / hw], -1)
    z1 = np.array([np.sqrt(lw) * a['L'] / sL, np.log(a['C']) / np.log(1.7), 0.])
    dh2 = ((b['h'] - a['h'] + 540) % 360) - 180
    z2 = np.array([np.sqrt(lw) * b['L'] / sL, np.log(b['C']) / np.log(1.7), dh2 / hw])
    d = z2 - z1; t = np.clip(((u - z1) @ d) / max(d @ d, 1e-12), 0, 1)
    r2 = ((u - z1 - t[..., None] * d) ** 2).sum(-1)
    m = np.exp(-.5 * r2) * V.smooth((C_ - .5 * V.NEUTRAL_C) / (.5 * V.NEUTRAL_C))
    m = m * V.smooth((m - .08) / .17)
    ref = min(float(np.quantile(m[a['win']], .5)), float(np.quantile(m[b['win']], .5)))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)


def methods(q, p1, p2):
    out = {f'A{lw:g}': V.spot_range(q, p1, lw) for lw in (.25, .1, 0.)}
    if p2 is not None:
        out['B_union'] = np.maximum(V.spot_range(q, p1, .25), V.spot_range(q, p2, .25))
        out['B_seg'] = seg_range(q, p1, p2, .25)
    return {k: C.smooth_range(m, q) for k, m in out.items()}


def iou(a, b):
    a, b = a > .5, b > .5; u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main():
    t0 = time.time(); res = {}
    for key in KEYS:
        x = C.image(key); h, w = x.shape[:2]; p1 = C.W.eyedropper(key, h, w); p2 = SECOND.get(key)
        q = C.cc.prophoto_to_oklab(x); M = methods(q, p1, p2)
        L_, Cq = q[..., 0], np.hypot(q[..., 1], q[..., 2])
        r = dict(p1=p1, p2=p2, area={k: round(100 * float((m > .5).mean()), 2) for k, m in M.items()},
                 m_at_p2={k: round(float(m[p2[1], p2[0]]), 2) for k, m in M.items()} if p2 else None,
                 # membership mass on low-chroma pixels (sky/glass/grey leak proxy)
                 lowC_mass={k: round(float(m[Cq < .03].sum() / max(m.sum(), 1e-6)), 3) for k, m in M.items()},
                 # median lightness of selected pixels (does the range reach the darker part?)
                 L_sel={k: round(float(np.median(L_[m > .5])), 3) if (m > .5).any() else None for k, m in M.items()})
        # WB robustness: scene re-lit 4000K / 6500K, user re-picks the same pixels on the visible colour
        r['wb_iou'] = {}
        for s in ('4000K', '6500K'):
            qs = C.cc.prophoto_to_oklab(C.W.shift(x, s)); Ms = methods(qs, p1, p2)
            r['wb_iou'][s] = {k: round(iou(Ms[k], M[k]), 3) for k in M}
        res[key] = r; print(key, json.dumps(r['area']), flush=True)
        save_display(key, x, M, [p1] + ([p2] if p2 else []))
    (C.OUT / 'r78_metrics.json').write_text(json.dumps(res, indent=1))
    print(f'{time.time() - t0:.0f}s')


def save_display(key, x, M, pts):
    disp = C.P.to_display(x)
    C.mark(disp, pts).save(C.OUT / f'{key}_0_original.jpg', quality=92)
    show = ['A0.25', 'A0'] + [k for k in ('B_union', 'B_seg') if k in M]
    for k in show:
        y = C.apply(x, M[k], 'light+1')
        nm = 'B_seg' if k == 'B_seg' else k
        p = pts if k.startswith('B') else pts[:1]
        C.mark(C.P.to_display(y), p).save(C.OUT / f'{key}_{nm}_light+1.jpg', quality=92)
        C.mark(np.uint8(np.clip(M[k] * 255 + .5, 0, 255)), p).save(C.OUT / f'{key}_{nm}_mask.jpg', quality=90)


if __name__ == '__main__':
    main()
