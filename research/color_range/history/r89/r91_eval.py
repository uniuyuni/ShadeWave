"""R91 shared yardstick: blue fringe around the clipped sky, lantern _DSF6470 top right (user: "remove the fringe colour").
Setting (user): A = blue fringe (880,180): saturation down, lightness up, shade .75; B = cream wall (960,200): lightness up,
shade .25. Python stand-in for the simulator: pair_edge.shade_range ranges, ops A = sat x0.3 and +1 stop, B = +1 stop.
fn(x, ms, ops, pxs) -> edited linear ProPhoto; ms = [mA, mB] decided ranges, ops = [dict(dh, sat, stops)], pxs = eyedroppers.
usage: from research.color_range.history.r89.r91_eval import lantern, others; lantern(fn, name); others(fn)"""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, distance_transform_edt
from PIL import Image, ImageDraw
from . import common as C
from .pair_edge import shade_range, sequential
from .run import profile

PX = [(880, 180), (960, 200)]; SHADE = [.75, .25]; OPS = [dict(sat=.3, stops=1.), dict(stops=1.)]
LINES = [((840, 180), (960, 180)), ((760, 140), (700, 200)), ((900, 100), (1010, 160))]
OTHERS = {'yellow': ((788, 400), .0), 'DSF9235': ((399, 165), .0), 'DSF7937': ((434, 416), .0)}   # one anchor, same op as A
_P = {}


def _lab(y): q = C.cc.prophoto_to_oklab(y.astype(np.float32)).astype(np.float64); return q, np.hypot(q[..., 1], q[..., 2]), np.degrees(np.arctan2(q[..., 2], q[..., 1])) % 360


def _prep():
    if not _P:
        x = np.load(C.CACHE / 'DSF6470.npy'); ms = [shade_range(x, p, t) for p, t in zip(PX, SHADE)]
        q, Cc, H = _lab(x); R = np.zeros(Cc.shape, bool); R[0:384, 640:1024] = True
        F = R & (H > 230) & (H < 300) & (Cc > .02) & (Cc < .2) & (q[..., 0] > .55) & (q[..., 0] < 1.05)   # fringe band (input)
        cream = R & (ms[1] > .7) & (Cc < .03)
        out = R & (ms[0] + ms[1] < .05) & (distance_transform_edt(ms[0] + ms[1] < .3) > 12)
        _P.update(x=x, ms=ms, F=F, cream=cream, out=out)
    return _P


def _viol(u):
    u = gf(u, 1.5); s = np.sign(u[-4:].mean() - u[:4].mean()) or 1.; w = s * u; return float((np.maximum.accumulate(w) - w).max())


def lantern(fn, name=None):
    P = _prep(); x, ms = P['x'], P['ms']; y = fn(x, ms, OPS, PX); q, Cc, H = _lab(y); F = P['F']
    blue = (H > 220) & (H < 310) & (Cc > .03)
    cr = q[P['cream']]; cref = np.median(cr[:, 1:], 0)
    de = np.hypot(q[..., 1] - cref[0], q[..., 2] - cref[1])           # chroma-plane distance to the edited cream wall
    L = q[..., 0]; qi = _lab(x)[0]
    r = dict(fringe_C=float(Cc[F].mean()), fringe_C_p90=float(np.quantile(Cc[F], .9)), fringe_blue=float(blue[F].mean()),
             fringe_dab_cream=float(np.median(de[F])), Lviol=[round(_viol(profile(L, dict(a=list(a), b=list(b)))), 3) for a, b in LINES],
             Lviol_input=[round(_viol(profile(qi[..., 0], dict(a=list(a), b=list(b)))), 3) for a, b in LINES],
             out_dC=float(np.abs(Cc - _lab(x)[1])[P['out']].mean()), out_dL=float(np.abs(L - qi[..., 0])[P['out']].mean()))
    if name:
        d = (C.OUT / 'r91'); d.mkdir(parents=True, exist_ok=True); im = Image.fromarray(C.display(y)[0:384, 640:1024]); dr = ImageDraw.Draw(im)
        for (px, py), nm in zip(PX, 'AB'):
            X, Y = px - 640, py
            for c, wd in [((0, 0, 0), 4), ((255, 255, 255), 2)]: dr.ellipse([X - 8, Y - 8, X + 8, Y + 8], outline=c, width=wd)
            dr.text((X + 10, Y - 18), nm, fill=(255, 255, 255))
        im.save(d / f'{name}.png'); im.resize((768, 768), Image.LANCZOS).save(d / f'{name}_2x.jpg', quality=92)
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r


def others(fn):
    """Single-anchor A-type edit (sat x0.3, +1 stop) on other photos: in-range result vs sequential, out-of-range change."""
    res = {}
    for key, (px, t) in OTHERS.items():
        x = np.load(C.CACHE / f'{key}.npy'); m = shade_range(x, px, t); y = fn(x, [m], [OPS[0]], [px]); y0 = sequential(x, [m], [OPS[0]])
        q, Cc, _ = _lab(y); q0, C0, _ = _lab(y0); qi, Ci, _ = _lab(x); far = distance_transform_edt(m < .3) > 12
        o = (m < .05) & far
        res[key] = dict(in_dC=float(np.abs(Cc - C0)[m > .9].mean()), in_dL=float(np.abs(q[..., 0] - q0[..., 0])[m > .9].mean()),
                        out_dC=float(np.abs(Cc - Ci)[o].mean()), out_dC_p99=float(np.quantile(np.abs(Cc - Ci)[o], .99)),
                        near_dC_p99=float(np.quantile(np.abs(Cc - Ci)[(m < .05) & ~far], .99)))
        print(key, {k: round(v, 4) for k, v in res[key].items()}, flush=True)
    return res


def current(x, ms, ops, pxs): return sequential(x, ms, ops)
