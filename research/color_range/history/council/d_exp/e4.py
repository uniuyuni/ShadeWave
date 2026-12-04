"""Defocus signature gate: high-frequency fraction of the guide's local detail energy,
hf = box|Y - G1.5(Y)| / box|Y - G6(Y)| (r=4). Defocused ramps keep detail only at coarse scale (hf low);
sharp edges/texture have hf high. Gate E = (Dw-D) by smooth((h1 - hf)/(h1 - h0))."""
import sys, numpy as np
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp'); sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
import e1
from scipy.ndimage import gaussian_filter as gf
from research.color_range.history.r89 import common as C, stops_eval as S

def hfrac(x, r=4):
    Y = np.log2(np.maximum(x @ C.YP, 1e-4))
    return C.box(np.abs(Y - gf(Y, 1.5)), r) / (C.box(np.abs(Y - gf(Y, 6)), r) + 1e-3)

def make(h0=.25, h1=.45, r=4, blur=2.5):
    def fn(x, m):
        D = m[..., None] * (C.T(x) - x); Dw = e1.strong(x, m); hf = hfrac(x, r)
        q = C.gblur(C.smooth((h1 - hf) / (h1 - h0)), blur); q = np.where(m > .5, 1.0, q)
        return x + D + q[..., None] * (Dw - D)
    return fn

if __name__ == '__main__':
    for key in S._CACHE or C.RAW:
        x, m, Yi, d, Li = S._prep(key); hf = hfrac(x); o = (m < .05) & (d <= 12)
        print(key, 'hf on o-band quantiles 10/50/90:', np.round(np.quantile(hf[o], [.1, .5, .9]), 3))
    from research.color_range.history.r89 import run as R
    x, m, *_ = S._prep('yellow'); hf = hfrac(x)
    print('bottom hf', np.round(R.profile(hf, R.PROFILES['bottom'])[::4], 2))
    for c in [dict(), dict(h0=.2, h1=.35), dict(h0=.3, h1=.55)]:
        print('==', c); S.evaluate(make(**c))
