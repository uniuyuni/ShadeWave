import numpy as np, time
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
from research.color_range.history.r89 import common as C, candidates as K, run as R
from research.color_range.history.r89.stops_eval import evaluate
import cand
V = {'isos': lambda x, m: cand.isos(x, m), 'isos_d2': lambda x, m: cand.isos(x, m, delta=.2),
     'isos_s2': lambda x, m: cand.isos(x, m, sig=2, gs=2, delta=.2)}
for n, f in V.items():
    print('==', n); r = evaluate(f, verbose=False)
    for k, v in r.items():
        print(' ', k, 'in %+.3f/%+.3f out %.3f p99 %.3f' % (v['inside_d'], v['inside_p01'], v['out_mean'], v['out_p99']),
              ' '.join('%s dip %.3f viol %+.3f rmse %.3f' % (p, v[p]['dip'], v[p]['viol_excess'], v[p]['rmse']) for p in ('bottom','left','top') if p in v), flush=True)
P = {'before': lambda x, m: x, 'current': C.apply_current, 'wgf32n': K.wgf_n,
     'isov_min': lambda x, m: cand.isov(x, m, rs=0, delta=.4, mpow=2, sup0=.06, mix='min'),
     'isov': lambda x, m: cand.isov(x, m, rs=0, delta=.4, mpow=2, sup0=.06), 'isos': V['isos'], 'isos_d2': V['isos_d2']}
crops = {'yellow': {k: v['crop'] for k, v in R.PROFILES.items()}, 'IMGP1322': {'c': (352, 461, 160, 120)}, 'glass': {'c': (614, 415, 160, 120)}}
for key, cs in crops.items():
    x = C.load(key); m, _ = C.rng(x, C.eyedropper(key)); outs = {}
    for n, f in P.items():
        t = time.time(); outs[n] = f(x, m); print(key, n, '%.1fs' % (time.time() - t))
    for cn, (cx, cy, cw, ch) in cs.items():
        strip = np.concatenate([np.asarray(Image.fromarray(C.display(o)[cy:cy + ch, cx:cx + cw]).resize((cw * 2, ch * 2), Image.LANCZOS)) for o in outs.values()], 1)
        Image.fromarray(strip).save(f'/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_theory/{key}_{cn}_cmp.jpg', quality=92)
    if key == 'yellow':  # ground texture just below the bottom edge: high-pass log-luminance std relative to the input
        hp = lambda y: (lambda l: l - gf(l, 3))(np.log2(np.maximum(y @ C.YP, 1e-6)))[558:600, 485:560].std()
        print('texture hp-std ratio vs before:', {n: round(hp(o) / hp(x), 2) for n, o in outs.items()})
print('panels:', list(P))
