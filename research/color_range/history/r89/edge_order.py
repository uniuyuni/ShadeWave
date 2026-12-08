"""R89d (council, theory member): edge extra lift by order preservation, applied as a smooth stops field.
Idea: the dark band is a local tone inversion. After the edit, a pixel should not be darker than the edited in-range
pixels whose input was at least delta stops darker. The deficit is measured on low-passed log luminance, so texture
in the band shares one gain (texture kept). It is capped by a 49 px grey closing of the edited luminance and by the
wgf32n excess, then applied as a multiplier on the current result. Inside the range = current."""
import numpy as np
from . import common as C, candidates as K


def isos(x, m, sig=4., gs=2., r=32, step=.25, soft=.15, delta=.4, sup0=.06, mpow=2, rb=24, mix='min', ret=False):
    """Round 2: order-preservation applied as a SMOOTH stops field. The deficit is measured on low-passed (sigma sig,
    geometric) input/edited luminance, so texture pixels in the band share one gain and keep their contrast."""
    from scipy.ndimage import grey_closing
    Yi = np.maximum(x @ C.YP, 1e-6); li = np.log2(Yi); yc = C.apply_current(x, m); Yc = np.maximum(yc @ C.YP, 1e-6)
    lis, lcs = C.gblur(li, sig), C.gblur(np.log2(Yc), sig)
    lv = np.arange(np.floor(li.min()), li.max() + step, step); wm = m ** mpow; bx = lambda z: C.box(C.box(z, r), r)
    num = np.empty((len(lv),) + li.shape, np.float32); den = np.empty_like(num)
    for k, t in enumerate(lv):
        w = wm / (1 + np.exp(np.clip((li - t) / soft, -40, 40))); num[k], den[k] = bx(w * Yc), bx(w)
    f = np.clip((lis - delta - lv[0]) / step, 0, len(lv) - 1.001); k0 = f.astype(int); u = f - k0
    ii, jj = np.indices(li.shape); pick = lambda A: A[k0, ii, jj] * (1 - u) + A[k0 + 1, ii, jj] * u
    n, d = pick(num), pick(den); lfl = np.log2(np.maximum(n / np.maximum(d, 1e-9), 1e-6))
    top = np.minimum(lfl, C.box(grey_closing(lcs, size=2 * rb + 1), 2))
    g = C.smooth(d / sup0) * np.maximum(top - lcs, 0)
    if mix == 'min':
        gw = C.gblur(np.log2(np.maximum(K.wgf_n(x, m) @ C.YP, 1e-6) / Yc), sig); g = np.minimum(g, np.maximum(gw, 0))
    g = C.gblur(g, gs)
    y = yc * (2 ** g)[..., None]
    return (y, g) if ret else y
