"""R89 evaluation: profiles across the yellow leaf edges, bulge/halo metrics over 4 images, display JPEGs.
usage: python -m research.color_range.history.r89.run   (outputs to /Users/uniuyuni/ResearchData/ShadeWave/runs/r89)"""
import json, time
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter as gf, maximum_filter, distance_transform_edt, map_coordinates
from . import common as C
from .candidates import CANDS

# profile lines on the 1024 yellow image: (x0,y0) inside the leaf -> (x1,y1) on the background; 5 parallel lines averaged
PROFILES = json.loads((C.Path(__file__).with_name('profiles.json')).read_text())
SHOW = ['current', 'endpoints', 'wgf32s', 'wgfmix32']


def profile(L, p):
    (x0, y0), (x1, y1) = p['a'], p['b']; n = int(np.hypot(x1 - x0, y1 - y0)) + 1
    t = np.linspace(0, 1, n); nx, ny = -(y1 - y0) / (n - 1), (x1 - x0) / (n - 1)
    rows = [map_coordinates(L, [y0 + t * (y1 - y0) + k * ny, x0 + t * (x1 - x0) + k * nx], order=1) for k in range(-2, 3)]
    return np.mean(rows, 0)


def prof_stats(v, vin=None):
    """over/dip vs the end levels and the monotonicity violation (minus that of the before profile)."""
    v = gf(v, 1.5); a, b = v[:4].mean(), v[-4:].mean()
    def viol(u):
        u = gf(u, 1.5); s = np.sign(u[-4:].mean() - u[:4].mean()) or 1.; w = s * u
        return float((np.maximum.accumulate(w) - w).max())
    r = dict(over=float(max(0, v.max() - max(a, b))), dip=float(max(0, min(a, b) - v.min())), viol=viol(v))
    if vin is not None: r['viol_excess'] = r['viol'] - viol(vin)
    return r


def ideal_profile(x, m, p):
    """Two-colour reference: F, B = linear colours at the profile ends, a = projection of x on B->F,
    ideal = x + a*mF*(T(F)-F) (the leaf layer edited as much as its interior)."""
    X = np.stack([profile(x[..., c], p) for c in range(3)], -1); F, B = X[:4].mean(0), X[-4:].mean(0)
    mF = profile(m, p)[:4].mean(); d = F - B
    a = np.clip(((X - B) @ d) / (d @ d), 0, 1)
    y = X + (a * mF)[:, None] * (C.T(F[None])[0] - F)
    return C.L_of(y[None])[0]


def metrics(Lin, Lcur, Lout, m):
    """rim/dark: extremum along the normal of m in the band .02<m<.98, minus the input's own extremum (texture);
    halo bands: Lout-Lcur on m<.05 at distances 0-4,4-12,12-24,24-48 px from m>.5 (valid on sharp-edge images)."""
    Ls, Li = gf(Lout, 1.5), gf(Lin, 1.5); gm = gf(m, 2); gy, gx = np.gradient(gm); nn = np.hypot(gx, gy) + 1e-9
    band = (m > .02) & (m < .98) & (nn > 1e-3); Y, X = np.nonzero(band); ny, nx = gy[band] / nn[band], gx[band] / nn[band]
    rim = np.zeros(len(Y)); dark = np.zeros(len(Y))
    for k in (6, 10, 14, 20):
        def ext(L):
            a = map_coordinates(L, [Y + k * ny, X + k * nx], order=1, mode='nearest')
            b = map_coordinates(L, [Y - k * ny, X - k * nx], order=1, mode='nearest'); c = L[Y, X]
            return c - np.maximum(a, b), np.minimum(a, b) - c
        (ro, do), (ri, di) = ext(Ls), ext(Li)
        rim = np.maximum(rim, ro - np.maximum(ri, 0)); dark = np.maximum(dark, do - np.maximum(di, 0))
    dist = distance_transform_edt(m <= .5); dn = Lout - Lcur; r = {}
    r['rim_frac'] = float((rim > .005).mean()); r['rim_p99'] = float(np.quantile(rim, .99))
    r['dark_frac'] = float((dark > .005).mean()); r['dark_p99'] = float(np.quantile(dark, .99))
    for lo, hi in [(0, 4), (4, 12), (12, 24), (24, 48)]:
        s = (m < .05) & (dist > lo) & (dist <= hi)
        r[f'halo_{lo}_{hi}'] = float(dn[s].mean()); r[f'halo_{lo}_{hi}_p99'] = float(np.quantile(dn[s], .99))
    r['leak_far'] = float(np.abs(dn[(m < .05) & (dist > 48)]).mean())
    r['lift_m<.3'] = float(dn[(m < .3) & (dist <= 24)].mean())
    return r


def mark(img, px):
    im = Image.fromarray(img); d = ImageDraw.Draw(im); x, y = px
    for c, wd in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=c, width=wd); d.line([x - 14, y, x + 14, y], fill=c, width=wd - 1)
        d.line([x, y - 14, x, y + 14], fill=c, width=wd - 1)
    return im


def main():
    out = C.OUT; out.mkdir(parents=True, exist_ok=True); res = {'metrics': {}, 'profiles': {}, 'time_s': {}}
    for key in C.RAW:
        x = C.load(key); px = C.eyedropper(key); m, _ = C.rng(x, px); Lin = C.L_of(x); outs = {}
        for name, f in CANDS.items():
            t = time.time(); outs[name] = f(x, m); res['time_s'].setdefault(name, {})[key] = round(time.time() - t, 2)
        L = {k: C.L_of(v) for k, v in outs.items()}
        res['metrics'][key] = {k: metrics(Lin, L['current'], L[k], m) for k in outs}
        if key == 'yellow':
            for pn, p in PROFILES.items():
                res['profiles'][pn] = {'line': p, 'before': np.round(profile(Lin, p), 3).tolist(), 'm': np.round(profile(m, p), 2).tolist()}
                vin = profile(Lin, p); idl = ideal_profile(x, m, p); res['profiles'][pn]['ideal'] = np.round(idl, 3).tolist()
                for k in outs:
                    v = profile(L[k], p); res['profiles'][pn][k] = np.round(v, 3).tolist()
                    st = prof_stats(v, vin); st['rmse_ideal'] = float(np.sqrt(np.mean((v - idl) ** 2)))
                    st['maxerr_ideal'] = float(np.abs(v - idl).max()); res['profiles'][pn][k + '_stats'] = st
                res['profiles'][pn]['before_stats'] = prof_stats(vin)
            crops = {pn: p['crop'] for pn, p in PROFILES.items()}
            for k in ['before'] + list(outs):
                img = C.display(x if k == 'before' else outs[k])
                if k in ['before'] + SHOW: mark(img, px).save(out / f'yellow_{k}.jpg', quality=92)
                for pn, (cx, cy, cw, ch) in crops.items():
                    assert cx + cw <= img.shape[1] and cy + ch <= img.shape[0]
                    Image.fromarray(img[cy:cy + ch, cx:cx + cw]).resize((cw * 3, ch * 3), Image.LANCZOS).save(out / f'crop_{pn}_{k}.jpg', quality=92)
        else:
            for k in ['before'] + SHOW:
                mark(C.display(x if k == 'before' else outs[k]), px).save(out / f'{key}_{k}.jpg', quality=92)
        print(key, json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in res['metrics'][key].items()}), flush=True)
    (out / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
