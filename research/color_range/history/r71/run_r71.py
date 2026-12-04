"""R71: layer 2 (mixing estimate) x layer 3 (allocation) on the R69 ground truth.

usage: python run_r71.py <RAW dir> <out dir>
Variants
  membership (layer 1 weight for the direct edit): ml (R68) | E (R70 candidate)
  sigma      (layer 2 endpoint window)            : 24 (R67) | 8 | multi = per pixel most confident of 4/8/24
  allocation (layer 3)                            : guards = gate*hg*tg*local (R68) | smooth = Gaussian(guards, 3)
                                                    | gate = endpoint confidence only
Layer 4 is not involved (scores are in ProPhoto linear).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter as gf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import layers as L, pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

OPS = {'light+': dict(light=.5), 'light-': dict(light=-.5), 'sat+': dict(sat=.5), 'hue+': dict(hue=.5)}
VARIANTS = list(itertools.product(['ml', 'E'], ['24', '8', 'multi'], ['guards', 'smooth', 'gate']))


def mixing(x, r, sigma):
    if sigma != 'multi':
        return L.layer2_mixing(x, r, int(sigma))
    ms = [L.layer2_mixing(x, r, s) for s in (4, 8, 24)]
    pick = np.argmax(np.stack([m.gate for m in ms]), 0)
    sel = lambda attr: np.choose(pick[..., None] if getattr(ms[0], attr).ndim == 3 else pick,
                                 [getattr(m, attr) for m in ms]) if getattr(ms[0], attr).ndim == 2 else \
        np.take_along_axis(np.stack([getattr(m, attr) for m in ms]), pick[None, ..., None].repeat(3, -1), 0)[0]
    return L.Mixing(sel('F'), sel('alpha'), sel('gate'), ms[0].hg, ms[0].tg, ms[0].local)


def run(c, kw, cache):
    T = lambda v: cc.oklab_to_prophoto(P.op_acm(cc.prophoto_to_oklab(v), **kw))
    r, E = cache['r'], cache['E']
    d = T(c.I) - c.I
    out = {}
    for mem, sig, alloc in VARIANTS:
        w = r.ml if mem == 'ml' else E
        direct = c.I + w[..., None] * d
        key = sig
        if key not in cache:
            cache[key] = mixing(c.I, r, sig)
        mx = cache[key]
        target = c.I + mx.alpha[..., None] * (T(mx.F.astype(np.float32)) - mx.F)
        g = mx.gate * mx.hg * mx.tg * mx.local
        g = {'guards': g, 'smooth': gf(g, 3), 'gate': mx.gate}[alloc]
        out[(mem, sig, alloc)] = direct + g[..., None] * (target - direct)
        out[(mem, 'none', 'none')] = direct
    return out


raw, outdir = Path(sys.argv[1]), Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
mats = S.materials(raw)
rows = []
for src in S.SOURCES:
    for case in S.CASES:
        c = S.make(case, mats[src], seed=1)
        r = L.layer1_range(c.I, 'synthetic', to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto, spot=c.spot)
        cache = dict(r=r, E=RM.spot_norm(r.q, r))
        for opn, kw in OPS.items():
            T = lambda v, kw=kw: cc.oklab_to_prophoto(P.op_acm(cc.prophoto_to_oklab(v), **kw))
            gt = S.truth(c, T)
            for (mem, sig, alloc), o in run(c, kw, cache).items():
                rows.append(dict(source=src, case=case, op=opn, membership=mem, sigma=sig, allocation=alloc, **S.score(o, c, gt)))
        print(src, case, flush=True)
(outdir / 'r71_metrics.json').write_text(json.dumps(rows, indent=1))

keys = sorted({(r['membership'], r['sigma'], r['allocation']) for r in rows})
med = lambda g, k: float(np.median([r[k] for r in g]))
print(f"{'membership/sigma/alloc':24s} {'band(all)':>9s} {'core':>6s} {'leak':>6s} {'grad':>6s} {'thin':>6s} {'near':>6s} {'mat':>6s} {'worst':>6s}")
table = []
for k in keys:
    g = [r for r in rows if (r['membership'], r['sigma'], r['allocation']) == k]
    per_case = {cs: med([r for r in g if r['case'] == cs], 'band') for cs in S.CASES}
    t = dict(variant='/'.join(k), band=med(g, 'band'), core=med(g, 'core'), leak=float(np.mean([r['leak'] for r in g])),
             grad=med(g, 'grad_band'), thin=per_case['thin_psf1.5'], near=per_case['near_colour'],
             material=per_case['material_change'], worst=max(per_case.values()))
    table.append(t)
    print(f"{t['variant']:24s} {t['band']:9.3f} {t['core']:6.3f} {t['leak']:6.3f} {t['grad']:6.3f} {t['thin']:6.3f} {t['near']:6.3f} {t['material']:6.3f} {t['worst']:6.3f}")
(outdir / 'r71_table.json').write_text(json.dumps(table, indent=1))
