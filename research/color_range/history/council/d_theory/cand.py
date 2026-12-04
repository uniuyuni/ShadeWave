"""R89d theory: additive extra E on mixed edge pixels. Fit = weighted affine (guided) fit of D=m(T(x)-x) on level-normalised
linear RGB; knobs: who votes (purity), how errors are weighted (additive vs relative=stops), and keep (voters get E=0)."""
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter
from research.color_range.history.r89 import common as C, candidates as K


def tpos(pl, rw, rs):
    lo, hi = C.box(minimum_filter(pl, 2 * rw + 1), rs), C.box(maximum_filter(pl, 2 * rw + 1), rs); rg = hi - lo
    return np.clip((pl - lo) / np.maximum(rg, 1e-6), 0, 1), rg


def wfit(G, P, w, r, eps):
    W = C.box(w, r); bw = lambda z: C.box(w * z, r) / W
    mG = np.stack([bw(G[..., i]) for i in range(3)], -1); V = np.empty(G.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3): V[..., i, j] = V[..., j, i] = bw(G[..., i] * G[..., j]) - mG[..., i] * mG[..., j]
    Vi = np.linalg.inv(V + eps * np.eye(3)); out = np.empty(P.shape)
    for k in range(3):
        mp = bw(P[..., k]); cov = np.stack([bw(G[..., i] * P[..., k]) - mG[..., i] * mp for i in range(3)], -1)
        a = np.einsum('...ij,...j->...i', Vi, cov); b = mp - (a * mG).sum(-1)
        out[..., k] = (np.stack([C.box(a[..., i], r) for i in range(3)], -1) * G).sum(-1) + C.box(b, r)
    return out


def edge(x, m, r=32, eps=4e-3, small=0, rel=0., keep=0, large=True, pw=4, flat=(.05, .1), ret=False):
    """small: half-window (px) of the small-scale extremum test (0=off). rel: c of the relative-error weight
    1/(pl^2+c) (0=off). keep: exponent; voters keep D (E scaled by 1-purity^keep)."""
    Df = C.T(x) - x; D = m[..., None] * Df; mu = K.level(x, r)[..., None]; G, P = x / mu, D / mu; pl = G @ C.YP
    pur = np.zeros(pl.shape)
    if large:
        t, rg = tpos(pl, 2 * r, r); fl = 1 - C.smooth((rg - .05) / .1); pur = (1 - fl) * np.abs(2 * t - 1) ** pw + fl
    if small:
        t, rg = tpos(pl, small, max(1, small // 2)); fl = 1 - C.smooth((rg - flat[0]) / flat[1])
        ps = (1 - fl) * np.abs(2 * t - 1) ** pw + fl; pur = np.maximum(pur, ps) if large else ps
    w = pur + 1e-3
    if rel: w = w / (pl ** 2 + rel)
    Dp = np.clip(wfit(G, P, w, r, eps) * mu, np.minimum(0, Df), np.maximum(0, Df))
    s = np.sign(Df); E = s * np.maximum(s * Dp - s * D, 0)
    if keep: E = E * (1 - pur ** keep)[..., None]
    return (x + D + E, pur, E) if ret else x + D + E


def nblur(x, wt, sig=(4, 12, 36), k=.002):
    """Nearest-dominant normalised blur of x with weights wt: fine scale where it has support, else coarser."""
    out = None; den_c = None
    for s in sig[::-1]:
        den = C.gblur(wt, s); v = np.stack([C.gblur(x[..., c] * wt, s) for c in range(3)], -1)
        out = v / (den[..., None] + 1e-9) if out is None else (v + k * out) / (den[..., None] + k)
        if den_c is None: den_c = den
    return out, den_c


def alpha_cap(x, m, small=6, sig=(4, 12, 36), pw=4, flat=(.05, .1), bpur=True):
    """Two-colour alpha against the nearest PURE out-of-range colour (pure = flat or local luminance extreme in a
    (2*small+1) window, i.e. not on a monotone ramp). A pure gap pixel is its own B -> a=0; a defocus-ramp pixel is not
    pure, so its B comes from beyond the ramp -> a>0."""
    mu = K.level(x, 32); pl = (x @ C.YP) / mu
    t, rg = tpos(pl, small, max(1, small // 2)); fl = 1 - C.smooth((rg - flat[0]) / flat[1])
    pur = (1 - fl) * np.abs(2 * t - 1) ** pw + fl
    wF, wB = C.smooth((m - .72) / .23), C.smooth((.18 - m) / .15) * (pur if bpur else 1) + 1e-6
    F, dF = nblur(x, wF + 1e-6, sig); B, dB = nblur(x, wB, sig)
    mF = nblur(np.repeat(m[..., None], 3, -1), wF + 1e-6, sig)[0][..., 0]
    d, e = F - B, x - B; dd = (d * d).sum(-1); a = np.clip((e * d).sum(-1) / (dd + 1e-8), 0, 1)
    res = np.sqrt(((e - a[..., None] * d) ** 2).sum(-1)); sep = np.sqrt(dd)
    return F, B, mF, a, res, sep, dF, pur


def capped(x, m, r=32, small=6, sig=(4, 12, 36), mode='cap', bpur=True, resgate=0., ret=False, **kw):
    """E = min(E_wgf, a*mF*(T(F)-F) - D) (sign-aware): the fitted extra may not exceed what the two-colour model with
    the nearest pure out-of-range colour allows."""
    Df = C.T(x) - x; D = m[..., None] * Df; s = np.sign(Df)
    Efit = s * (edge(x, m, r, **kw) - x - D)                                  # >= 0
    F, B, mF, a, res, sep, dF, pur = alpha_cap(x, m, small, sig, bpur=bpur)
    a = a * C.smooth(dF / .02)
    if resgate: a = a * np.exp(-.5 * (res / (resgate * sep + 1e-6)) ** 2)
    a = C.gblur(a, 1.5)
    cap = np.maximum(s * ((a * mF)[..., None] * (C.T(F) - F)) - s * D, 0)
    if mode == 'cap': E = np.minimum(Efit, cap)
    elif mode == 'only': E = cap
    else: E = Efit * C.smooth(a / float(mode))[..., None]
    y = x + D + s * E
    return (y, a, pur, B, F) if ret else y


def iso_floor(x, m, r=32, step=.25, soft=.15, delta=0., sup0=.03, mpow=1, passes=2):
    """Order-preservation floor (brightening edit). For pixel q: mean edited luminance of the in-range pixels p within
    ~r px whose INPUT luminance is <= that of q. If q's own edited luminance is below it, the edit inverted the local
    order (the dark band). Returns floor luminance and support."""
    Yi = np.maximum(x @ C.YP, 1e-6); li = np.log2(Yi); Yc = C.apply_current(x, m) @ C.YP
    lv = np.arange(np.floor(li.min()), li.max() + step, step); wm = m ** mpow
    bx = lambda z: (C.box(C.box(z, r), r) if passes == 2 else C.box(z, r))
    num = np.empty((len(lv),) + li.shape, np.float32); den = np.empty_like(num)
    for k, t in enumerate(lv):
        w = wm / (1 + np.exp(np.clip((li - t) / soft, -40, 40))); num[k], den[k] = bx(w * Yc), bx(w)
    f = np.clip((li - delta - lv[0]) / step, 0, len(lv) - 1.001); k0 = f.astype(int); u = f - k0
    ii, jj = np.indices(li.shape); pick = lambda A: A[k0, ii, jj] * (1 - u) + A[k0 + 1, ii, jj] * u
    n, d = pick(num), pick(den)
    return n / np.maximum(d, 1e-9), d, Yc


def iso(x, m, mix=None, gain=1., **kw):
    """Edge extra = just enough to undo the order inversion: Y_out = max(Y_cur, floor) faded by support."""
    fl, sup, Yc = iso_floor(x, m, **{k: v for k, v in kw.items() if k != 'sup0'}); sup0 = kw.get('sup0', .03)
    tgt = Yc + gain * C.smooth(sup / sup0) * np.maximum(fl - Yc, 0)
    y = C.apply_current(x, m) * (tgt / np.maximum(Yc, 1e-9))[..., None]
    if mix == 'min':  # both the fit and the order bound must ask for it
        yw = K.wgf_n(x, m); y = np.minimum(y, yw)
    return y


def isov(x, m, rs=4, rb=24, sm=2, mix=None, gain=1., **kw):
    """iso floor AND valley test: the extra only fills valleys of the edited luminance that are wider than 2*rs+1 px
    (narrow excluded gaps are 'explained' by the small closing) and that are bounded by something brighter within rb."""
    from scipy.ndimage import grey_closing
    fl, sup, Yc = iso_floor(x, m, **{k: v for k, v in kw.items() if k != 'sup0'}); sup0 = kw.get('sup0', .03)
    cl = lambda z, r: C.box(grey_closing(z, size=2 * r + 1), sm) if r else z
    top = np.minimum(fl, cl(Yc, rb)); base = np.maximum(Yc, cl(Yc, rs))
    tgt = Yc + gain * C.smooth(sup / sup0) * np.maximum(top - base, 0)
    y = C.apply_current(x, m) * (tgt / np.maximum(Yc, 1e-9))[..., None]
    if mix == 'min': y = np.minimum(y, K.wgf_n(x, m))
    return y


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
