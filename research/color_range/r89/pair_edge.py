"""R91 (lantern DSF6470): band where two eyedropper ranges of nearly opposite hue meet (blue highlight fringe of the sky
vs the cream wall). The defocused mix of the two colours loses chroma, so it falls out of both ranges and gets neither
edit. Test: sequential per-point edits (current) vs one joint refit of the summed edit delta (purity-weighted guided fit
in linear RGB, as R89 wgf): a mix x = aA + (1-a)B gets ~ a D_A + (1-a) D_B because the fit is affine in x."""
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter
from . import common as C, candidates as K


def edit(x, dh=0., sat=1., stops=0.):
    """Generic anchor edit: OKLab hue rotation and chroma scale, then an exposure gain (no shoulder)."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64); t = np.radians(dh); c, s = np.cos(t), np.sin(t)
    a, b = q[..., 1] * sat, q[..., 2] * sat; q = np.stack([q[..., 0], a * c - b * s, a * s + b * c], -1)
    return C.cc.oklab_to_prophoto(q.astype(np.float32)).astype(np.float64) * 2 ** stops


def wgf_D(x, D, r=32, eps=4e-3):
    """wgf (soft, no guard) with the delta D given directly."""
    mu = K.level(x, r)[..., None]; G, P = x / mu, D / mu
    pl = G @ C.YP; lo, hi = C.box(minimum_filter(pl, 4 * r + 1), r), C.box(maximum_filter(pl, 4 * r + 1), r); rg = hi - lo
    fl = 1 - C.smooth((rg - .05) / .1); t = np.clip((pl - lo) / np.maximum(rg, 1e-6), 0, 1)
    w = (1 - fl) * np.abs(2 * t - 1) ** 4 + fl + 1e-3; W = C.box(w, r); bw = lambda z: C.box(w * z, r) / W
    mG = np.stack([bw(G[..., i]) for i in range(3)], -1); V = np.empty(G.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            V[..., i, j] = V[..., j, i] = bw(G[..., i] * G[..., j]) - mG[..., i] * mG[..., j]
    Vi = np.linalg.inv(V + eps * np.eye(3)); out = np.empty(D.shape)
    for k in range(3):
        mp = bw(P[..., k]); cov = np.stack([bw(G[..., i] * P[..., k]) - mG[..., i] * mp for i in range(3)], -1)
        a = np.einsum('...ij,...j->...i', Vi, cov); b = mp - (a * mG).sum(-1)
        out[..., k] = (np.stack([C.box(a[..., i], r) for i in range(3)], -1) * G).sum(-1) + C.box(b, r)
    return out * mu


def sequential(x, ms, ops):
    y = x.copy()
    for m, op in zip(ms, ops): y = y + m[..., None] * (edit(y, **op) - y)
    return y


def joint(x, ms, ops, r=32, keep=True):
    """Summed delta of all anchors (each measured on the input), refit once; inside each range keep the direct delta."""
    Ds = [m[..., None] * (edit(x, **op) - x) for m, op in zip(ms, ops)]; D = sum(Ds); Dp = wgf_D(x, D, r)
    if keep:
        mm = np.clip(sum(ms), 0, 1)[..., None]; Dp = D + (1 - C.smooth((mm - .5) / .4)) * (Dp - D)
    return x + Dp
