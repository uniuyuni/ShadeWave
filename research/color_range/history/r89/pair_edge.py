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


def shade_range(x, px, t, half=3, lw=.25, NC=.025, kL=.45, kC=.45, kH=1., n=9):
    """Python port of simulator engine.js rawRange (shade slider t) + guided filter (common.rng's filter)."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64); x0, y0 = px
    P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3); L0, a0, b0 = np.median(P, 0)
    cd = lambda a, b: np.abs(((a - b + 540) % 360) - 180)
    Cq = np.hypot(q[..., 1], q[..., 2]); H = np.degrees(np.arctan2(q[..., 2], q[..., 1])) % 360
    sL = max(.06, 2.5 * P[:, 0].std()); Cs = np.hypot(a0, b0); hs = np.degrees(np.arctan2(b0, a0)) % 360
    hw = max(8., 2.5 * np.sqrt(np.mean(cd(np.degrees(np.arctan2(P[:, 2], P[:, 1])) % 360, hs) ** 2)))
    sab = max(.012, 2.5 * np.sqrt(np.mean((P[:, 1] - a0) ** 2 + (P[:, 2] - b0) ** 2))); neutral = Cs < NC
    steps = n if t > 0 else 1; best = np.zeros(q.shape[:2])
    for j in range(steps):
        u = 0 if steps == 1 else j / (steps - 1); cf = np.exp(u * np.log(1 - kC * t or 1)); Lj = L0 + u * (L0 * (1 - kL * t) - L0)
        hwj = hw + u * (hw * (1 + kH * t) - hw); zl = (q[..., 0] - Lj) / sL
        if neutral: z2 = (np.hypot(q[..., 1] - a0 * cf, q[..., 2] - b0 * cf) / sab) ** 2 + lw * zl ** 2
        else: z2 = (np.log(np.maximum(Cq, 1e-6) / (Cs * cf)) / np.log(1.7)) ** 2 + (cd(H, hs) / hwj) ** 2 + lw * zl ** 2
        best = np.maximum(best, np.exp(-.5 * z2))
    if not neutral: best = best * C.smooth((Cq - .5 * NC) / (.5 * NC))
    m = best * C.smooth((best - .08) / .17); ref = np.median(m[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1])
    m = np.clip(m / max(ref, 1e-6), 0, 1)
    return np.clip(C.guided_multi(q * np.array([1, 2, 2]), m[..., None], 8, 1e-3)[..., 0], 0, 1)
