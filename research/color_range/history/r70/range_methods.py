"""R70: layer-1 range (membership) candidates, all from OKLab q of the ProPhoto float32 image.

A  spot     : R67 direct membership m (Gaussian in chroma/hue around the eyedropper seed)
B  spot_ml  : R63 AL stabilised membership (what R68 uses)
C  acm_base : ACM P0 fixed colour-name score, category = nearest name hue to the seed
D  acm_adapt: ACM P0 image-distribution adaptation (engine.js runACM, 2048 samples, K<=10)
E  spot_norm: B normalised so the seed core reaches 1, with a log-ratio chroma distance
             (candidate fix for R69: 5% under-edit in pure target, misses on chroma change)
F  spot_full: R70b candidate after the user's judgments. Seed colour read at full resolution
             around the eyedropper pixel (7x7 median), widths from that patch, lightness term,
             near-neutral seeds use plain OKLab distance instead of hue, weak tails cut.
G  spot_full_l: F plus a lightness distance around the seed (user asked to compare both).
Memberships are selection weights, not physical alpha. Research only.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter as gf

from research.color_common import oklab as cc
from research.color_range.history.r68 import layers as L
from selection import coordinates, smooth  # R67 deps (on sys.path via layers)

NAME_HUES = np.array([28, 58, 105, 140, 195, 265, 300, 340], np.float64)  # red..magenta (OKLab deg)


def _hue_deg(q):
    return (np.degrees(np.arctan2(q[..., 2], q[..., 1])) + 360) % 360


def _cdist(a, b):
    return np.abs(((a - b + 540) % 360) - 180)


def acm_base(q, ci):
    C = np.hypot(q[..., 1], q[..., 2]); h = _hue_deg(q); gate = smooth((C - .006) / .04)
    z = np.exp(-.5 * (_cdist(h[..., None], NAME_HUES) / 23) ** 2) * gate[..., None]
    return (z[..., ci] / (z.sum(-1) + .06 + 1 - gate)).astype(np.float32)


def acm_adaptive(q, base):
    """engine.js: farthest-point init, 12 k-means iterations, diagonal Gaussians, .45 base + .55 dist."""
    Q = q.reshape(-1, 3).astype(np.float64); b = base.reshape(-1).astype(np.float64); N = len(Q)
    count = min(2048, N); K = min(10, count)
    S = np.floor((np.arange(count) + .5) * N / count).astype(int)
    wts = np.array([.65 ** 2, 1, 1])
    D = lambda P, c: ((P - c) ** 2 * wts).sum(-1)
    centers = [Q[S[0]].copy()]
    while len(centers) < K:
        d = np.min([D(Q[S], c) for c in centers], 0)
        if d.max() < 1e-12: break
        centers.append(Q[S[int(np.argmax(d))]].copy())  # first max, like the JS strict '>'
    C = np.array(centers)
    for _ in range(12):
        lab_ = np.argmin(np.stack([D(Q[S], c) for c in C], 1), 1)
        C = np.array([Q[S][lab_ == j].mean(0) if (lab_ == j).any() else C[j] for j in range(len(C))])
    lab_ = np.argmin(np.stack([D(Q[S], c) for c in C], 1), 1)
    models = []
    for j in range(len(C)):
        sel = lab_ == j; n = max(1, sel.sum())
        v = np.maximum(((Q[S][sel] - C[j]) ** 2).sum(0) / n, [.000025, .000064, .000064])
        member = b[S][sel].mean() if sel.any() else float(acm_base(C[j][None], 0)[0])
        models.append((C[j], v, member, -.5 * np.log(v.prod())))
    logs = np.stack([ld - .25 * ((Q - c) ** 2 / v).sum(-1) for c, v, _, ld in models], 1)
    w = np.exp(logs - logs.max(1, keepdims=True))
    dist = (w * np.array([m for _, _, m, _ in models])).sum(1) / w.sum(1)
    out = (.45 * b + .55 * dist) * smooth(np.hypot(Q[:, 1], Q[:, 2]) / .012)
    return out.reshape(base.shape).astype(np.float32)


def all_methods(x, name, spot=None):
    r = L.layer1_range(x, name, to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto, spot=spot)
    q = r.q
    # seed anchor: mean OKLab of the strongest direct-membership pixels
    core = r.m >= np.quantile(r.m, .999)
    anchor_h = float(np.degrees(np.arctan2(q[core][:, 2].mean(), q[core][:, 1].mean())) % 360)
    ci = int(np.argmin(_cdist(anchor_h, NAME_HUES)))
    base = acm_base(q, ci)
    out = dict(spot=r.m, spot_ml=r.ml, acm_base=base, acm_adapt=acm_adaptive(q, base), spot_norm=spot_norm(q, r))
    px = spot_pixel(name, q.shape[0], q.shape[1], spot)
    out['spot_full'] = spot_full(q, px)                    # F: colour only
    out['spot_full_l'] = spot_full(q, px, l_weight=.5)     # G: colour + some lightness
    return out, r, ci


def spot_pixel(name, h, w, spot=None):
    """Eyedropper pixel (x, y) at full resolution, matching layer1_range's choice of spot."""
    if spot is not None:
        sx, sy = spot; return int(sx * w / 640), int(sy * w / 640)
    if name == 'yellow':
        return int(271 / 320 * w), int(117 / 214 * h)
    if L.SPOTS.get(name) is None:
        fx, fy = {'red': (.51, .45), 'glass': (.69, .42)}[name]; return int(fx * w), int(fy * h)
    sx, sy = L.SPOTS[name]; return int(sx * w / 640), int(sy * w / 640)


def spot_full(q, px, half=3, neutral_c=.025, l_weight=0.0):
    """Candidate F. All distances are measured from the colour actually under the eyedropper.
    l_weight = 0: colour only (sun and shade of the same thing stay in, the default);
    > 0 adds a lightness distance around the seed's lightness."""
    h, w = q.shape[:2]; x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
    patch = q[max(y0 - half, 0):y0 + half + 1, max(x0 - half, 0):x0 + half + 1].reshape(-1, 3)
    seed = np.median(patch, 0)
    Ls = float(seed[0]); Cs = float(np.hypot(seed[1], seed[2]))
    sL = max(.06, 2.5 * float(patch[:, 0].std()))
    zl = (q[..., 0] - Ls) / sL
    C = np.hypot(q[..., 1], q[..., 2])
    if Cs < neutral_c:
        # near-grey seed: hue is meaningless, use the a/b distance directly
        sab = max(.012, 2.5 * float(np.sqrt(((patch[:, 1:] - seed[1:]) ** 2).sum(1).mean())))
        zab = np.hypot(q[..., 1] - seed[1], q[..., 2] - seed[2]) / sab
        m = np.exp(-.5 * (zab ** 2 + l_weight * zl ** 2))
    else:
        hs_ = float(np.degrees(np.arctan2(seed[2], seed[1])) % 360)
        hp = _hue_deg(patch[None])[0]
        hw = max(8.0, 2.5 * float(np.sqrt(np.mean(_cdist(hp, hs_) ** 2))))
        zc = np.log(np.maximum(C, 1e-6) / Cs) / np.log(1.7)
        zh = _cdist(_hue_deg(q), hs_) / hw
        m = np.exp(-.5 * (zc ** 2 + zh ** 2 + l_weight * zl ** 2)) * smooth((C - .5 * neutral_c) / (.5 * neutral_c))
    m = m * smooth((m - .08) / .17)  # cut the weak tail that spreads over fine low-chroma texture
    ref = float(np.quantile(m[max(y0 - half, 0):y0 + half + 1, max(x0 - half, 0):x0 + half + 1], .5))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)


def spot_norm(q, r: L.Range):
    """Candidate E. Chroma distance as log ratio (a chroma change of x0.6..x1.4 stays inside),
    hue distance unchanged, then scale so the 90th percentile of the seed core is 1."""
    core = r.m > .8
    if not core.any():
        return r.ml
    qc = q[core]; Ca = float(np.median(np.hypot(qc[:, 1], qc[:, 2]))); ha = float(np.median(_hue_deg(qc)))
    hs = max(12.0, float(2 * np.sqrt(np.mean(_cdist(_hue_deg(qc), ha) ** 2))))
    C = np.hypot(q[..., 1], q[..., 2])
    zc = np.log(np.maximum(C, 1e-6) / Ca) / np.log(1.8)          # x1.8 or x1/1.8 = one sigma
    zh = _cdist(_hue_deg(q), ha) / hs
    m = np.exp(-.5 * (zc ** 2 + zh ** 2)) * smooth((C - .005) / .025)
    # same stabilisation idea as AL: light smoothing only where the image is locally flat
    var = np.maximum(gf(np.sum(q * q, -1), 1) - np.sum(gf(q, (1, 1, 0)) ** 2, -1), 0)
    g = 1 - smooth((np.sqrt(var) - .012) / .038)
    m = m + g * (gf(m, 1) - m)
    ref = np.quantile(m[core], .9) if core.sum() > 10 else m.max()
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
