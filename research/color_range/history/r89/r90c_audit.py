"""R90c audit: whole-ring, display-referred band metric for the yellow leaf (replaces/extends ring2_eval for the verdict).
usage: from research.color_range.history.r89.r90c_audit import ring; ring(fn, name)     fn(x, m) -> edited linear ProPhoto image.
       python -m research.color_range.history.r89.r90c_audit                            # current + isos, maps and crops

What it measures (all on the DISPLAYED image: common.display -> sRGB -> OKLab, so clipping to white counts):
  valley(p) = max over 8 directions and half-widths k of  min(L(p+k), L(p-k)) - L(p), minus the input's own valley at the
              same direction/scale (texture, real shading). No m-normal: the band is found wherever it runs.
  ridge(p)  = same with the sign flipped (bright rim / bulge).
  fine scale: L blurred 1.5 px, k 4..32 (1:1 view).  wide scale: L blurred 4 px, k 16..48 (thumbnail view, bands > 48 px).
Regions (no box): edge zone Z = within 48 px of the outline (m=.5) of the picked leaf. Sectors: r2 (x<700, y<420: the
  hook from the notch up to the top-left corner), top (x>=700, y<340: the R90 ring), left (x<560, y 420-520: textured
  background, noisy), bottom (the rest: R89 bottom dip, right edge).
  B0 = the band the user sees in 'current' (fine valley > .01, connected components with >= 150 px in r2; it runs on
  into the top ring where they join);
  it is fixed, so 'B0_left' answers "how much of the band the user pointed at is still there".
Outputs per sector: area (px) with valley > .01 and > .02, p99, longest connected band (px, bbox diagonal), the same for
  ridge, plus B0_left (mean valley on B0 / current's), B0_dE (chroma+L step of the band against the brighter side),
  newly white-clipped px in Z, and 'thumb' = wide-scale valley area/p99 over the whole zone."""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, distance_transform_edt as edt, label, find_objects, binary_dilation
from PIL import Image
from . import common as C

_P = {}
DIRS = [(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 8]
FINE, WIDE = (1.5, (4, 8, 12, 16, 24, 32)), (4., (16, 24, 32, 48))
_M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
_M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])


def shown_lab(y):
    """OKLab of what the screen shows (8-bit sRGB from common.display)."""
    s = C.display(y) / 255.; lin = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    return np.cbrt(lin @ _M1.T) @ _M2.T


def _sh(L, dy, dx):
    h, w = L.shape; p = 48; Lp = np.pad(L, p, mode='edge'); return Lp[p + dy:p + dy + h, p + dx:p + dx + w]


def _pairs(L, ks):
    for c, s in DIRS:
        for k in ks:
            dy, dx = int(round(k * s)), int(round(k * c)); a, b = _sh(L, dy, dx), _sh(L, -dy, -dx)
            yield np.minimum(a, b) - L, L - np.maximum(a, b)


def vr(L, Lin, Lfull, scale):
    """(valley, ridge) excess, max over directions and half-widths. The excess is over the larger of the input's own
    valley and the valley of the fully edited image T(x) (m=1 everywhere): real shading and texture, however the edit
    scales them, are not counted; only what the range's shape adds."""
    sig, ks = scale; Ls, Li, Lf = gf(L, sig), gf(Lin, sig), gf(Lfull, sig); v = np.zeros_like(L); r = np.zeros_like(L)
    for (vo, ro), (vi, ri), (vf, rf) in zip(_pairs(Ls, ks), _pairs(Li, ks), _pairs(Lf, ks)):
        v = np.maximum(v, vo - np.maximum(np.maximum(vi, vf), 0)); r = np.maximum(r, ro - np.maximum(np.maximum(ri, rf), 0))
    return v, r


def _longest(mask):
    lab, n = label(mask, structure=np.ones((3, 3)))
    return max((float(np.hypot(s[0].stop - s[0].start, s[1].stop - s[1].start)) for s in find_objects(lab)), default=0.)


def _prep():
    if not _P:
        x = C.load('yellow'); m, _ = C.rng(x, C.eyedropper('yellow')); h, w = m.shape; Y, X = np.mgrid[0:h, 0:w]
        lab, _ = label(m > .5); leaf = lab == lab[C.eyedropper('yellow')[1], C.eyedropper('yellow')[0]]   # the picked leaf only
        d = np.where(leaf, edt(leaf), edt(~leaf)); Z = d <= 48; qf = shown_lab(C.T(x))
        sec = dict(r2=Z & (X < 700) & (Y < 420), top=Z & (X >= 700) & (Y < 340), left=Z & (X < 560) & (Y >= 420) & (Y < 520))
        sec['bottom'] = Z & ~sec['r2'] & ~sec['top'] & ~sec['left']
        qi = shown_lab(x); qc = shown_lab(C.apply_current(x, m)); v0, _ = vr(qc[..., 0], qi[..., 0], qf[..., 0], FINE)
        lab, n = label((v0 > .01) & Z, structure=np.ones((3, 3))); B0 = np.zeros_like(Z)
        for i, s in enumerate(find_objects(lab), 1):
            c = lab[s] == i
            if (c & sec['r2'][s]).sum() >= 150: B0[s] |= c
        _P.update(x=x, m=m, Z=Z, qf=qf, sec=sec, qi=qi, B0=B0, v0B=float(v0[B0].mean()), clip0=(qi[..., 0] > .985))
    return _P


def _side_dE(q, B0):
    """Mean OKLab distance (L, a, b) between each band pixel and the brighter of its two neighbours 16 px away,
    best direction: how different the band looks from the lifted leaf next to it (chroma step included)."""
    qs = np.stack([gf(q[..., i], 1.5) for i in range(3)], -1); best = np.zeros(q.shape[:2]); L = qs[..., 0]
    for c, s in DIRS:
        dy, dx = int(round(16 * s)), int(round(16 * c)); val = np.minimum(_sh(L, dy, dx), _sh(L, -dy, -dx)) - L
        A = np.stack([_sh(qs[..., i], dy, dx) for i in range(3)], -1); Bn = np.stack([_sh(qs[..., i], -dy, -dx) for i in range(3)], -1)
        dE = np.minimum(np.linalg.norm(A - qs, axis=-1), np.linalg.norm(Bn - qs, axis=-1))
        best = np.maximum(best, np.where(val > 0, dE, 0))
    return float(best[B0].mean())


def ring(fn, name=None, save=True):
    P = _prep(); y = fn(P['x'], P['m']); q = shown_lab(y); L, Li = q[..., 0], P['qi'][..., 0]
    Lf = P['qf'][..., 0]; v, r = vr(L, Li, Lf, FINE); vw, rw = vr(L, Li, Lf, WIDE); out = {}
    for sn, s in P['sec'].items():
        out[sn] = dict(v_px01=int((v[s] > .01).sum()), v_px02=int((v[s] > .02).sum()), v_p99=float(np.quantile(v[s], .99)),
                       v_len=_longest((v > .015) & s), r_px02=int((r[s] > .02).sum()), r_p99=float(np.quantile(r[s], .99)),
                       r_len=_longest((r > .02) & s))
    Z = P['Z']
    out['B0'] = dict(px=int(P['B0'].sum()), left=float(v[P['B0']].mean() / P['v0B']), mean=float(v[P['B0']].mean()),
                     still01=float((v[P['B0']] > .01).mean()), dE=_side_dE(q, P['B0']))
    out['thumb'] = dict(v_px01=int((vw[Z] > .01).sum()), v_p99=float(np.quantile(vw[Z], .99)), v_len=_longest((vw > .015) & Z),
                        r_px02=int((rw[Z] > .02).sum()), r_p99=float(np.quantile(rw[Z], .99)))
    out['clip_new_px'] = int(((L > .985) & ~P['clip0'] & Z).sum())
    if name:
        print(name, {k: ({a: round(b, 3) for a, b in u.items()} if isinstance(u, dict) else u) for k, u in out.items()}, flush=True)
        if save:
            o = C.OUT / 'council/r90c/audit'; o.mkdir(parents=True, exist_ok=True); img = C.display(y)
            Image.fromarray(img[140:560, 400:1024]).save(o / f'{name}_ring_1to1.png')            # whole ring 2 + top ring, 1:1
            Image.fromarray(img[200:440, 480:700]).resize((660, 720), Image.LANCZOS).save(o / f'{name}_hook_3x.png')
            Image.fromarray(img).resize((512, img.shape[0] // 2), Image.LANCZOS).save(o / f'{name}_thumb.png')
            g = np.stack([gf(L, 1)] * 3, -1) * .35; g[..., 0] += np.clip(v / .05, 0, 1) * .65; g[..., 2] += np.clip(r / .05, 0, 1) * .65
            g[..., 1] += .25 * (binary_dilation(P['B0']) & ~P['B0'])
            Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)[100:600, 360:1024]).save(o / f'{name}_map.png')  # red valley, blue ridge, green B0
    return out


def leak(fn, keys=tuple(C.RAW), verbose=True):
    """Side effects that stops_eval does not look at. stops = log2(Y_out / Y_in), d = distance to the decided m > .5.
    near: m<.05, d<=12 (same as stops_eval, for reference). far: m<.05, d>12 (a range that grows reaches here: window
    frame, chandelier). mid: .05<=m<=.9, extra stops over current (sky gaps with a little m, partial edges).
    grow = px gaining > .5 stops over current / px with m > .5 (range growth in units of the decided range)."""
    out = {}
    for key in keys:
        x = C.load(key); m, _ = C.rng(x, C.eyedropper(key)); Yi = np.maximum(x @ C.YP, 1e-6); d = edt(m <= .5)
        st = np.log2(np.maximum(fn(x, m) @ C.YP, 1e-6) / Yi); ex = st - np.log2(np.maximum(C.apply_current(x, m) @ C.YP, 1e-6) / Yi)
        r = {}
        for n, s, a in (('near', (m < .05) & (d <= 12), st), ('far', (m < .05) & (d > 12), st), ('mid', (m >= .05) & (m <= .9), ex)):
            r[n] = dict(mean=float(a[s].mean()), p99=float(np.quantile(a[s], .99)), px25=int((a[s] > .25).sum()))
        r['grow'] = float((ex > .5).sum() / (m > .5).sum()); r['max_ex'] = float(ex.max()); out[key] = r
        if verbose: print(key, {k: ({a: round(b, 3) for a, b in u.items()} if isinstance(u, dict) else round(u, 3)) for k, u in r.items()}, flush=True)
    return out


if __name__ == '__main__':
    from . import edge_order as E
    ring(C.apply_current, 'current'); ring(E.isos, 'isos')
