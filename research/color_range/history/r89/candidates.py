"""R89 candidates for the mixed (defocused) edge of an eyedropper range under an exposure-type lightness edit.
All take the linear ProPhoto image x, the decided range m and return the edited image.
K1 'dgf'  : guided-filter the additive edit delta m(T(x)-x) with the linear-RGB image as guide (level-normalised).
            For a two-colour mix x = aF + (1-a)B the ideal edit a(T(F)-F) is linear in x, so a locally affine
            fit in linear RGB reproduces it; inside the range D=(g-1)x is itself linear in x.
K2 'lgf'  : same filter on the log2 gain field (dodge-mask style). Expected to overshoot when B is brighter than F.
K3 'matte': soft alpha = guided filter of m (linear guide, larger radius), w=max(m,alpha), extra (w-m)(T(F)-F)
            with the smooth local foreground colour F of the R67 layer.
"""
import numpy as np
from scipy.ndimage import uniform_filter as uf
from . import common as C


def level(x, r):
    """Local level for normalising the linear guide (box mean of Y over a 4r+1 window, floored)."""
    return np.maximum(uf(x @ C.YP, 4 * r + 1, mode='reflect'), 1e-3)


def dgf(x, m, r=16, eps=4e-3):
    Df = C.T(x) - x; mu = level(x, r)[..., None]
    Dp = C.guided_multi(x / mu, m[..., None] * Df / mu, r, eps) * mu
    Dp = np.clip(Dp, np.minimum(0, Df), np.maximum(0, Df))     # never beyond 'no edit' / 'full edit'
    return x + Dp


def lgf(x, m, r=16, eps=4e-3):
    lg = np.log2(np.maximum(C.T(x) @ C.YP, 1e-9) / np.maximum(x @ C.YP, 1e-9)); mu = level(x, r)[..., None]
    lp = np.clip(C.guided_multi(x / mu, (m * lg)[..., None], r, eps)[..., 0], np.minimum(0, lg), np.maximum(0, lg))
    return x * (2 ** lp)[..., None]


def matte(x, m, r=24, eps=4e-3):
    mu = level(x, r)[..., None]
    al = np.clip(C.guided_multi(x / mu, m[..., None], r, eps)[..., 0], 0, 1)
    F, _, _ = C.mixing(x, m)
    return x + m[..., None] * (C.T(x) - x) + np.maximum(al - m, 0)[..., None] * (C.T(F) - F)


def wgf(x, m, r=20, eps=4e-3, guard=True, keep=0, soft=False):
    """K4 (council round 1, theory member 'A'): purity-weighted guided filter of the delta. Only the local colour
    extremes (t near 0 or 1 on the local min-max of the level-normalised luminance) vote in the affine fit, so mixed
    pixels whose m collapsed cannot pull the line down. Guard: y within the local [min,max] of the direct result."""
    from scipy.ndimage import minimum_filter, maximum_filter
    Df = C.T(x) - x; D = m[..., None] * Df; mu = level(x, r)[..., None]; G, P = x / mu, D / mu
    pl = G @ C.YP; lo, hi = minimum_filter(pl, 4 * r + 1), maximum_filter(pl, 4 * r + 1); rg = hi - lo
    if soft:  # square min/max windows and the hard flat switch leave block edges: smooth both
        lo, hi = C.box(lo, r), C.box(hi, r); rg = hi - lo; fl = 1 - C.smooth((rg - .05) / .1)
    else:
        fl = (rg < .1).astype(float)
    t = np.clip((pl - lo) / np.maximum(rg, 1e-6), 0, 1); w = (1 - fl) * np.abs(2 * t - 1) ** 4 + fl + 1e-3
    W = C.box(w, r); bw = lambda z: C.box(w * z, r) / W
    mG = np.stack([bw(G[..., i]) for i in range(3)], -1); V = np.empty(G.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            V[..., i, j] = V[..., j, i] = bw(G[..., i] * G[..., j]) - mG[..., i] * mG[..., j]
    Vi = np.linalg.inv(V + eps * np.eye(3)); Dp = np.empty(D.shape)
    for k in range(3):
        mp = bw(P[..., k]); cov = np.stack([bw(G[..., i] * P[..., k]) - mG[..., i] * mp for i in range(3)], -1)
        a = np.einsum('...ij,...j->...i', Vi, cov); b = mp - (a * mG).sum(-1)
        Dp[..., k] = (np.stack([C.box(a[..., i], r) for i in range(3)], -1) * G[..., :]).sum(-1) + C.box(b, r)
    Dp = np.clip(Dp * mu, np.minimum(0, Df), np.maximum(0, Df))
    if keep:  # pure pixels (local extremes) keep their direct delta; only mixed pixels take the fitted one
        s = ((1 - fl) * np.abs(2 * t - 1) ** keep + fl)[..., None]; Dp = D + (1 - s) * (Dp - D)
    y = x + Dp
    if guard:
        yd = x + D
        y = np.clip(y, np.stack([minimum_filter(yd[..., c], 2 * r + 1) for c in range(3)], -1),
                    np.stack([maximum_filter(yd[..., c], 2 * r + 1) for c in range(3)], -1))
    return y



def wgf_mix(x, m, r=32):
    """R3: wgf32s restricted by two rebuttal findings. (i) never weaker than the direct edit (sign-aware);
    (ii) the extra lift only where x lies on the local in-range -> out-of-range colour line (R67 mixing() a and
    confidence, used here only as a gate, never with a full T(F)-F), so excluded pure gaps (a~0) are not filled."""
    Df = C.T(x) - x; D = m[..., None] * Df; Dp = wgf(x, m, r, soft=True, guard=False) - x
    s = np.sign(Df); Dp = s * np.maximum(s * Dp, s * D)                 # never weaken the direct delta
    _, a, g = C.mixing(x, m)
    q = C.gblur(C.smooth(a / .25) * np.clip(g / np.maximum(C.smooth(a / .06) * C.smooth((1 - m) / .15), 1e-6), 0, 1), 2.5)
    q = np.where(m > .5, 1.0, q)[..., None]                            # inside the range the max() already applies
    return x + D + q * (Dp - D)



def wgf_n(x, m, r=32):
    """R89b: wgf32s, but never weaker than the direct edit (sign-aware). Fixes the in-range stop loss of the additive
    refit (shoulder: bright pixels have a smaller ratio, which an affine fit of the additive delta cannot follow)."""
    Df = C.T(x) - x; D = m[..., None] * Df; Dp = wgf(x, m, r, soft=True, guard=False) - x; s = np.sign(Df)
    return x + s * np.maximum(s * Dp, s * D)


CANDS = {
    'current': lambda x, m: C.apply_current(x, m),
    'endpoints': lambda x, m: C.apply_endpoints(x, m),
    'dgf16': lambda x, m: dgf(x, m, 16),
    'dgf24': lambda x, m: dgf(x, m, 24),
    'lgf16': lambda x, m: lgf(x, m, 16),
    'matte24': lambda x, m: matte(x, m, 24),
    'wgf20': lambda x, m: wgf(x, m, 20),
    'wgf32': lambda x, m: wgf(x, m, 32),
    'wgf20k': lambda x, m: wgf(x, m, 20, keep=2),
    'wgf32k': lambda x, m: wgf(x, m, 32, keep=2),
    'wgf32s': lambda x, m: wgf(x, m, 32, soft=True, guard=False),
    'wgf32sk': lambda x, m: wgf(x, m, 32, keep=2, soft=True, guard=False),
    'wgfmix32': lambda x, m: wgf_mix(x, m, 32),
    'wgf32n': lambda x, m: wgf_n(x, m, 32),
    'isos': lambda x, m: __import__('research.color_range.history.r89.edge_order', fromlist=['isos']).isos(x, m),
}
