"""Contour-consistency gate: a mixed (defocus) band has the same mixing fraction a along the edge at equal
distance from the range; texture in the excluded side does not. a_d = local mean of a over pixels at the same
(integer) distance from the range (s px window); gate = smooth((min(a, a_d) - lo)/(hi - lo))."""
import sys, numpy as np
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp'); sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
import e1
from scipy.ndimage import distance_transform_edt
from research.color_range.history.r89 import common as C, stops_eval as S

def a_level(a, d, s=10, nmax=20):
    out = np.zeros_like(a); db = np.round(d).astype(int)
    for k in range(1, nmax + 1):
        sel = (db == k)
        if not sel.any(): continue
        w = sel * 1.0; v = C.gblur(a * w, s) / (C.gblur(w, s) + 1e-6); out[sel] = v[sel]
    return out

def gate(x, m, lo=.15, hi=.45, s=10, mode='min', blur=2.5):
    a, *_ = e1.afrac(x, m); d = distance_transform_edt(m <= .5)
    ad = a_level(a, d, s)
    g = {'min': np.minimum(a, ad), 'ad': ad, 'geo': np.sqrt(a * ad)}[mode]
    q = C.gblur(C.smooth((g - lo) / (hi - lo)) * (d > 0), blur)
    return np.where(m > .5, 1.0, q), a, ad, d

def make(**kw):
    def fn(x, m):
        D = m[..., None] * (C.T(x) - x); Dw = e1.strong(x, m); q = gate(x, m, **kw)[0]
        return x + D + q[..., None] * (Dw - D)
    return fn

if __name__ == '__main__':
    cfgs = {'min': dict(), 'ad': dict(mode='ad'), 'geo': dict(mode='geo'), 'ad_s6': dict(mode='ad', s=6),
            'ad_lo25': dict(mode='ad', lo=.25, hi=.5)}
    for n, c in cfgs.items():
        print('==', n, c); S.evaluate(make(**c))
