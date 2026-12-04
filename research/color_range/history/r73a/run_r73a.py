"""R73a: run the variant family on 11 RAWs (stage b = camera WB, exposure median->.18, ProPhoto linear) and synthetic.
usage: python research/color_range/history/r73a/run_r73a.py [<out dir>]   (default ResearchData/ShadeWave/runs/r73a)

Edit: hue +30 deg (ACM P0 op, r68 pure.target_rgb), direct blend y = x + m (T(x) - x), no layers 2/4.
Cutoff (fixed before results; ranking is NOT done with these):
  per image and metric, known-bad reference = hard mask (F > .5) with the same edit.
  halo_a, halo_b, band_a, band_m, inv_L, inv_h, steep: fail if value > F + .5 (hard - F) (and hard > F)
  leak_a, scatter: fail if value > max(2 F, F + .002)
  a variant is cut on an image if it fails >= 2 metrics, and cut overall if cut on >= 2 images.
Writes r73a_metrics.json, r73a_synthetic.json, r73a_compare.json (areas, IoU vs A-G on the same stage-b image).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, gaussian_filter as gf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402
from research.color_range.history.r73a import variants as V  # noqa: E402
from research.color_range.history.r76 import naturalness as N  # noqa: E402
from research.color_range.history.r76 import wb_consistency as W  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else W.D / 'runs/r73a'
OUT.mkdir(parents=True, exist_ok=True)
J = json.loads((Path(__file__).resolve().parents[1] / 'r70/judgments_round2.json').read_text())['judgments']
REL = ['halo_a', 'halo_b', 'band_a', 'band_m', 'inv_L', 'inv_h', 'steep']
LEAK = ['leak_a', 'scatter']
A_G = dict(zip(['spot', 'spot_ml', 'acm_base', 'acm_adapt', 'spot_norm', 'spot_full', 'spot_full_l'], 'ABCDEFG'))
EDIT = ('acm', dict(hue=1.0))


def iou(a, b):
    a, b = a > .5, b > .5; u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def fails(v, f, hard):
    out = []
    for k in REL:
        if hard[k] > f[k] and v[k] > f[k] + .5 * (hard[k] - f[k]):
            out.append(k)
    for k in LEAK:
        if v[k] > max(2 * f[k], f[k] + .002):
            out.append(k)
    return out


def tilted_streak(mats, seed=1):  # copy of r74/run_r74.py tilted_streak (that file runs on import)
    rng = np.random.default_rng(seed)
    body = np.median(mats['F'].reshape(-1, 3), 0).astype(np.float64)
    illum = np.array([1.0, .85, .65])

    def field(lo, hi):
        f = gf(rng.normal(size=(S.H, S.W)), 10); r = f.ravel().argsort().argsort().reshape(f.shape) / f.size
        return (lo + (hi - lo) * r).astype(np.float32)

    def material(b):
        s, k = field(0, .6)[..., None], field(.3, 1)[..., None]
        return (k * (b * (1 - s) + illum * s) * (1 + rng.normal(0, .01, (S.H, S.W, 1)))).astype(np.float32)
    F = material(body)
    B = material(S.hue_rotate(body[None, None].astype(np.float32), 25)[0, 0].astype(np.float64))
    a = np.clip(convolve(S.shape('edge', rng), S.disc(5), mode='nearest'), 0, 1).astype(np.float32)
    return S.Case('tilted_streak', (a[..., None] * F + (1 - a[..., None]) * B).astype(np.float32), a, F,
                  (520 / S.W * 640, 190 / S.W * 640))


def synthetic():
    mats = S.materials(W.RAWD); rows = []
    for src in S.SOURCES:
        for case in S.CASES + ['tilted_streak']:
            c = tilted_streak(mats[src]) if case == 'tilted_streak' else S.make(case, mats[src], seed=1)
            q = cc.prophoto_to_oklab(c.I); px = RM.spot_pixel('synthetic', *q.shape[:2], c.spot)
            for name, (lw, t) in V.VARIANTS.items():
                m = V.spot_range(q, px, lw, t)
                rows.append(dict(src=src, case=case, var=name, iou=iou(m, c.alpha),
                                 core=float(m[c.alpha >= .98].mean()), leak=float(m[c.alpha <= .02].mean())))
    return rows


def real():
    met, cmp_ = {}, {}
    for key in W.RAW:
        t0 = time.time()
        x = W.stage_image(key, 'b'); h, w = x.shape[:2]; px = W.eyedropper(key, h, w)
        q = cc.prophoto_to_oklab(x)
        ms = {n: V.spot_range(q, px, lw, t) for n, (lw, t) in V.VARIANTS.items()}
        ms['hard'] = (ms['L0_cut'] > .5).astype(np.float32)
        T = P.target_rgb(x, EDIT)
        qx = N.disp_to_oklab(P.to_display(x)); qT = N.disp_to_oklab(P.to_display(T))
        x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
        seed = np.median(qx[max(y0 - 3, 0):y0 + 4, max(x0 - 3, 0):x0 + 4].reshape(-1, 3), 0)
        met[key] = {n: N.all_metrics(qx, N.disp_to_oklab(P.to_display(x + m[..., None] * (T - x))), qT, m, seed)
                    for n, m in ms.items()}
        # rejected/accepted methods A-G recomputed on the same stage-b image and eyedropper
        lname = W.LAYER_NAME.get(key, key); u = W.USER.get(lname) or W.USER.get(key)
        spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
        ag, _, _ = RM.all_methods(x, lname, spot=spot)
        ag = {A_G[k]: v for k, v in ag.items()}
        cmp_[key] = {n: dict(area=float(100 * (m > .5).mean()), iou={l: iou(m, ag[l]) for l in ag},
                             seed_m=float(m[y0, x0])) for n, m in ms.items() if n != 'hard'}
        cmp_[key]['A-G_area'] = {l: float(100 * (v > .5).mean()) for l, v in ag.items()}
        print(key, f'{time.time() - t0:.0f}s', flush=True)
    return met, cmp_


if __name__ == '__main__':
    t0 = time.time()
    syn = synthetic(); (OUT / 'r73a_synthetic.json').write_text(json.dumps(syn, indent=1))
    print(f'synthetic {time.time() - t0:.0f}s', flush=True)
    met, cmp_ = real()
    cut = {k: {n: fails(met[k][n], met[k]['L0_cut'], met[k]['hard']) for n in V.VARIANTS} for k in met}
    (OUT / 'r73a_metrics.json').write_text(json.dumps(dict(metrics=met, fails=cut), indent=1))
    (OUT / 'r73a_compare.json').write_text(json.dumps(cmp_, indent=1))
    print(f'total {time.time() - t0:.0f}s')
