"""R89d experiment member: gate the wgf32n extra lift by a per-pixel mixing fraction a computed against
clean local endpoint fields (F: m>.9 low-gradient, B: m<.02 low-gradient), no residual gate."""
import sys, numpy as np
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C, candidates as K, stops_eval as S

def lgrad(x, r=2):
    """local relative gradient magnitude of luminance (level-normalised)."""
    Y = x @ C.YP; lv = np.maximum(C.box(Y, 4), 1e-3)
    gy, gx = np.gradient(Y); return C.box(np.hypot(gx, gy), r) / lv

def field(x, wt, s):
    den, den3 = C.gblur(wt, s), C.gblur(wt, 3 * s); out = np.empty(x.shape)
    for c in range(3):
        v = x[..., c] * wt; a, a3 = C.gblur(v, s), C.gblur(v, 3 * s)
        out[..., c] = (a + .002 * (a3 / (den3 + 1e-9))) / (den + .002)
    return out, den

def afrac(x, m, s=12, gcut=.06, space='lin'):
    g = lgrad(x); clean = 1 - C.smooth((g - gcut) / gcut)
    F, _ = field(x, (m > .9) * 1.0, s); B, _ = field(x, (m < .02) * clean, s)
    if space == 'lab':
        from research.color_common import oklab as cc
        f = lambda z: cc.prophoto_to_oklab(z.astype(np.float32)).astype(np.float64)
        X, F, B = f(x), f(F), f(B)
    else:
        X = x
    d, e = F - B, X - B
    return np.clip((e * d).sum(-1) / ((d * d).sum(-1) + 1e-8), 0, 1), F, B, g

_W = {}
def strong(x, m):
    k = id(x)
    if k not in _W: _W[k] = K.wgf_n(x, m, 32) - x
    return _W[k]

def make(lo=.15, hi=.45, s=12, gcut=.06, space='lin', blur=2.5):
    def fn(x, m):
        D = m[..., None] * (C.T(x) - x); Dw = strong(x, m)
        a, *_ = afrac(x, m, s, gcut, space)
        q = C.gblur(C.smooth((a - lo) / (hi - lo)), blur) if blur else C.smooth((a - lo) / (hi - lo))
        q = np.where(m > .5, 1.0, q)
        return x + D + q[..., None] * (Dw - D)
    return fn

if __name__ == '__main__':
    import json
    cfgs = {'a_lin': dict(), 'a_lin_lo25': dict(lo=.25, hi=.6), 'a_lab': dict(space='lab'),
            'a_lin_s20': dict(s=20)}
    for n, c in cfgs.items():
        print('==', n, c); S.evaluate(make(**c))
