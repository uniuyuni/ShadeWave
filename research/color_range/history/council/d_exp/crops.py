import sys, numpy as np
from PIL import Image
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp'); sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
import e1, e3
from research.color_range.history.r89 import common as C, run as R, stops_eval as S, candidates as K
O = '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp/'
fns = {'current': K.CANDS['current'], 'wgf32n': lambda x, m: x + e1.strong(x, m), 'a_lo25': e1.make(lo=.25, hi=.6), 'cmin': e3.make()}
spots = {'yellow': [('bottom', *R.PROFILES['bottom']['crop']), ('left', *R.PROFILES['left']['crop'])],
         'IMGP1322': [('gap', 521 - 40, 432 - 40, 80, 80)], 'glass': [('gap', 694 - 40, 475 - 40, 80, 80)]}
for key, lst in spots.items():
    x, m, *_ = S._prep(key); ims = {'before': C.display(x)}; ims.update({k: C.display(f(x, m)) for k, f in fns.items()})
    for nm, cx, cy, cw, ch in lst:
        sc = 3 if cw > 100 else 4
        row = [Image.fromarray(ims[k][cy:cy + ch, cx:cx + cw]).resize((cw * sc, ch * sc), Image.LANCZOS) for k in ims]
        W = Image.new('RGB', ((cw * sc + 6) * len(row), ch * sc), 'white')
        for i, r in enumerate(row): W.paste(r, (i * (cw * sc + 6), 0))
        W.save(O + f'crop_{key}_{nm}.png'); print(key, nm, list(ims))
