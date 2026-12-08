"""R89d acceptance check for 'edge-only extra lift' variants (stops domain + yellow profiles).
usage: from research.color_range.history.r89.stops_eval import evaluate; evaluate(fn)   where fn(x, m) -> edited image.
Acceptance (lead, R89d): yellow bottom dip <= .03 and rmse <= .028; inside (m>.9) stops within .02 of current;
sharp images (IMGP2139, IMGP1322, glass): outside 0-12 px mean <= .05 stops and p99 <= .25 stops."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from . import common as C, run as R

_CACHE = {}


def _prep(key):
    if key not in _CACHE:
        x = C.load(key); m, _ = C.rng(x, C.eyedropper(key))
        _CACHE[key] = (x, m, np.maximum(x @ C.YP, 1e-6), distance_transform_edt(m <= .5), C.L_of(x))
    return _CACHE[key]


def evaluate(fn, keys=tuple(C.RAW), verbose=True):
    out = {}
    for key in keys:
        x, m, Yi, d, Li = _prep(key); y = fn(x, m)
        st = np.log2(np.maximum(y @ C.YP, 1e-6) / Yi); sc = np.log2(np.maximum(C.apply_current(x, m) @ C.YP, 1e-6) / Yi)
        o = (m < .05) & (d <= 12)
        r = dict(inside_d=float((st - sc)[m > .9].mean()), inside_p01=float(np.quantile((st - sc)[m > .9], .01)),
                 out_mean=float(st[o].mean()), out_p99=float(np.quantile(st[o], .99)))
        if key == 'yellow':
            L = C.L_of(y)
            for pn, pp in R.PROFILES.items():
                v = R.profile(L, pp); s = R.prof_stats(v, R.profile(Li, pp))
                r[pn] = dict(dip=s['dip'], over=s['over'], viol_excess=s['viol_excess'],
                             rmse=float(np.sqrt(np.mean((v - R.ideal_profile(x, m, pp)) ** 2))))
        out[key] = r
        if verbose: print(key, {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in r.items()}, flush=True)
    return out
