"""Spatial-consistency gates on the per-pixel mixing fraction a: erosion (kills thin texture), geodesic
reconstruction from the range (only ramps connected to F), local variance of a (texture vs smooth ramp)."""
import sys, numpy as np
sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/d_exp'); sys.path.insert(0, '/Users/uniuyuni/ResearchData/ShadeWave/worktree')
import e1
from scipy.ndimage import grey_erosion
from skimage.morphology import reconstruction
from research.color_range.history.r89 import common as C, stops_eval as S

def make(lo=.15, hi=.45, er=2, recon=True, vs=0., blur=2.5):
    def fn(x, m):
        D = m[..., None] * (C.T(x) - x); Dw = e1.strong(x, m); a, *_ = e1.afrac(x, m)
        a = np.where(m > .5, 1.0, a)
        if vs:
            mu = C.gblur(a, 2); v = np.maximum(C.gblur(a * a, 2) - mu * mu, 0); a = a * np.exp(-v / vs)
        if er: a = grey_erosion(a, size=2 * er + 1)
        q = C.smooth((a - lo) / (hi - lo))
        if recon: q = reconstruction(np.where(m > .5, q, 0), q)
        q = C.gblur(q, blur); q = np.where(m > .5, 1.0, q)
        return x + D + q[..., None] * (Dw - D)
    return fn

if __name__ == '__main__':
    cfgs = {'er2_rec': dict(), 'er1_rec': dict(er=1), 'rec_only': dict(er=0), 'var01_rec': dict(er=0, vs=.01),
            'er2_rec_lo05': dict(lo=.05, hi=.35)}
    for n, c in cfgs.items():
        print('==', n, c); S.evaluate(make(**c))
