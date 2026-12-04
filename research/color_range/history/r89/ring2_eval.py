"""R90c shared check for the yellow-leaf ring "2" (upper-left diagonal edge, flare-lit notch in m at x~500-630, y~270-410).
usage: from research.color_range.history.r89.ring2_eval import ring2; ring2(fn, name)   fn(x, m) -> edited linear ProPhoto image.
Prints the region-2 valley (dark band along the smoothed-m normal, minus the input's own valleys; current .098/.072,
isos .074/.068), the notch mean L, white-clip share in the notch, and writes a 2x crop to OUT/r90c/<name>.jpg.
Run stops_eval.evaluate(fn) as well for the acceptance on the other images."""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates
from PIL import Image
from . import common as C

_P = {}


def _prep():
    if not _P:
        x = C.load('yellow'); m, q = C.rng(x, C.eyedropper('yellow')); gm = gf(m, 8); gy, gx = np.gradient(gm)
        nn = np.hypot(gx, gy) + 1e-9; Y, X = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        _P.update(x=x, m=m, q=q, ny=gy / nn, nx=gx / nn, Y=Y, X=X, sel=(X >= 440) & (X < 720) & (Y >= 180) & (Y < 500) & (nn > 2e-4))
        _P['vi'] = _valley(gf(C.L_of(x), 1.5))
    return _P


def _valley(L):
    P = _P; d = np.zeros_like(L)
    for k in (4, 8, 12, 16, 24):
        a = map_coordinates(L, [P['Y'] + k * P['ny'], P['X'] + k * P['nx']], order=1, mode='nearest')
        b = map_coordinates(L, [P['Y'] - k * P['ny'], P['X'] - k * P['nx']], order=1, mode='nearest'); d = np.maximum(d, np.minimum(a, b) - L)
    return d


def ring2(fn, name=None):
    P = _prep(); y = fn(P['x'], P['m']); L = C.L_of(y); v = _valley(gf(L, 1.5)) - np.maximum(P['vi'], 0); s = P['sel']
    n = np.s_[330:400, 540:610]
    r = dict(valley_frac=float((v[s] > .01).mean()), valley_p99=float(np.quantile(v[s], .99)), notch_L=float(L[n].mean()),
             notch_clip=float((y[n] @ C.YP > .95).mean()), interior_L=float(L[400:440, 640:680].mean()))
    if name:
        (C.OUT / 'r90c').mkdir(exist_ok=True, parents=True)
        Image.fromarray(C.display(y)[180:500, 440:720]).resize((560, 640), Image.LANCZOS).save(C.OUT / 'r90c' / f'{name}.jpg', quality=92)
    print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    return r
