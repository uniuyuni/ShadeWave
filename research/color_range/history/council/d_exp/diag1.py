import sys, numpy as np
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp'); sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
import e1
from research.color_range.history.r89 import common as C, run as R, stops_eval as S
x, m, Yi, d, Li = S._prep('yellow')
a, F, B, g = e1.afrac(x, m)
Dw = e1.strong(x, m); D = m[..., None] * (C.T(x) - x)
st = lambda y: np.log2(np.maximum((x + y) @ C.YP, 1e-6) / Yi)
for pn in ['bottom', 'left']:
    p = R.PROFILES[pn]; f = lambda z: np.round(R.profile(z, p)[::4], 2)
    print(pn); print(' m ', f(m)); print(' a ', f(a)); print(' g ', f(g)); print(' sD', f(st(D))); print(' sW', f(st(Dw)))
    print(' FY', f(F @ C.YP)); print(' BY', f(B @ C.YP)); print(' xY', f(x @ C.YP))
for key in ['IMGP2139', 'IMGP1322', 'glass']:
    x, m, Yi, d, Li = S._prep(key); a, F, B, g = e1.afrac(x, m)
    Dw = e1.strong(x, m); D = m[..., None] * (C.T(x) - x)
    ex = np.log2(np.maximum((x + Dw) @ C.YP, 1e-6) / np.maximum((x + D) @ C.YP, 1e-6))
    o = (m < .05) & (d <= 12)
    print(key, 'extra stops on o: mean %.3f' % ex[o].mean())
    for lo, hi in [(0, .1), (.1, .3), (.3, .6), (.6, 1.01)]:
        s = o & (a >= lo) & (a < hi); print('  a in [%.1f,%.1f): frac %.2f extra mean %.3f  grad med %.3f' % (lo, hi, s.mean() / o.mean(), ex[s].mean() if s.any() else 0, np.median(g[s]) if s.any() else 0))
x, m, Yi, d, Li = S._prep('yellow'); a, F, B, g = e1.afrac(x, m); Dw = e1.strong(x, m); D = m[..., None] * (C.T(x) - x)
ex = np.log2(np.maximum((x + Dw) @ C.YP, 1e-6) / np.maximum((x + D) @ C.YP, 1e-6)); o = (m < .05) & (d <= 12)
for lo, hi in [(0, .1), (.1, .3), (.3, .6), (.6, 1.01)]:
    s = o & (a >= lo) & (a < hi); print('yellow a in [%.1f,%.1f): frac %.2f extra %.3f grad %.3f' % (lo, hi, s.mean() / o.mean(), ex[s].mean(), np.median(g[s])))
