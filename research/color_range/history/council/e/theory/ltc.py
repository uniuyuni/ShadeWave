"""R90 theory: local tone curve (LTC). Partial-m pixels are re-decided by a locally fitted monotone curve
l_out = phi(l_in) estimated from confident pixels (m>~.85 edited, m<~.03 unedited). Applied as a smooth stops field."""
import numpy as np
from research.color_range.history.r89 import common as C

def ltc(x, m, r=24, step=.25, sl=.2, sig=3., gs=2., wout=1., base=None, ret=False):
    Yi = np.maximum(x @ C.YP, 1e-6); li = np.log2(Yi); yc = C.apply_current(x, m) if base is None else base
    lc = np.log2(np.maximum(yc @ C.YP, 1e-6)); lis, lcs = C.gblur(li, sig), C.gblur(lc, sig)
    conf = C.smooth((m - .7) / .25) + wout * C.smooth((.04 - m) / .03)          # voters: decided pixels only
    lv = np.arange(np.floor(li.min()), li.max() + step, step); bx = lambda z: C.box(C.box(z, r), r)
    num = np.empty((len(lv),) + li.shape, np.float32); den = np.empty_like(num)
    for k, t in enumerate(lv):
        w = conf * np.exp(-.5 * ((li - t) / sl) ** 2); num[k], den[k] = bx(w * lc), bx(w)
    phi = num / np.maximum(den, 1e-9); ok = den > 1e-4
    phi = np.where(ok, phi, -99); phi = np.maximum.accumulate(phi, 0)            # isotonic in l_in (per pixel)
    f = np.clip((lis - lv[0]) / step, 0, len(lv) - 1.001); k0 = f.astype(int); u = f - k0
    ii, jj = np.indices(li.shape); pick = lambda A: A[k0, ii, jj] * (1 - u) + A[k0 + 1, ii, jj] * u
    p, d = pick(phi), pick(den)
    part = C.smooth((m - .02) / .06) * C.smooth((.97 - m) / .12)                 # only undecided pixels move
    g = C.gblur(part * C.smooth(d / .02) * np.where(p > -50, p - lcs, 0), gs)
    g = np.clip(g, -1.6, 1.6)
    y = yc * (2 ** g)[..., None]
    return (y, g) if ret else y
