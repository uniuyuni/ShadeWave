"""R69: ground-truth mixtures built from real materials (research only).

Materials (foreground F = target colour, B = other colours) are textured patches cut from the
ProPhoto float32 decodes of the user's RAWs, using the R67 spots to find pure target areas.
A known alpha (shape blurred by a disc PSF) composites them in linear light:
    I  = a F + (1 - a) B                     (+ a2 F2 for three components, + noise)
    I* = I + a [T(F) - F]                     (ground truth for operation T on the target only)
Nothing here is a claim about real optics: it measures whether an estimator works in common cases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve, uniform_filter

from research.color_common import oklab as cc

H, W = 384, 576


def disc(radius):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= radius ** 2 + 1e-9).astype(np.float64)
    return k / k.sum()


def shape(kind, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    if kind == 'edge':          # wavy vertical boundary, target on the right
        return (xx > 300 + 18 * np.sin(yy / 23 + rng.uniform(0, 6))).astype(np.float64)
    if kind == 'thin':          # 2-px target lines on the left, solid target block on the right
        lines = ((xx % 36) < 2) & (xx < 300)
        return (lines | (xx > 380)).astype(np.float64)
    if kind == 'blob':          # disc of target in background
        return ((xx - 420) ** 2 + (yy - 190) ** 2 < 120 ** 2).astype(np.float64)
    raise ValueError(kind)


def patch(x, m, want_high, min_chroma=0.0, size=24):
    """Most (or least) target-like size x size window; texture source."""
    mm = uniform_filter(m, size)
    if not want_high:
        q = cc.prophoto_to_oklab(x)
        chroma = uniform_filter(np.hypot(q[..., 1], q[..., 2]), size)
        mm = np.where(chroma >= min_chroma, mm, np.inf)
        y0, x0 = np.unravel_index(np.argmin(mm), mm.shape)
    else:
        y0, x0 = np.unravel_index(np.argmax(mm), mm.shape)
    h2 = size // 2
    y0 = int(np.clip(y0, h2, x.shape[0] - h2)); x0 = int(np.clip(x0, h2, x.shape[1] - h2))
    return x[y0 - h2:y0 + h2, x0 - h2:x0 + h2].copy()


def tile(p, rng):
    """Mirror-tile a patch to H x W with a random phase (keeps real texture statistics)."""
    t = np.concatenate([p, p[:, ::-1]], 1); t = np.concatenate([t, t[::-1]], 0)
    reps = (H // t.shape[0] + 2, W // t.shape[1] + 2, 1)
    big = np.tile(t, reps)
    oy, ox = rng.integers(0, t.shape[0]), rng.integers(0, t.shape[1])
    return big[oy:oy + H, ox:ox + W].astype(np.float32)


def hue_rotate(x, deg):
    q = cc.prophoto_to_oklab(x); t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
    q = np.stack([q[..., 0], q[..., 1] * c - q[..., 2] * s, q[..., 1] * s + q[..., 2] * c], -1)
    return cc.oklab_to_prophoto(q)


def scale_chroma(x, k):
    q = cc.prophoto_to_oklab(x); q[..., 1:] *= k[..., None] if np.ndim(k) else k
    return cc.oklab_to_prophoto(q)


def set_lightness(x, L):
    q = cc.prophoto_to_oklab(x); q[..., 0] = q[..., 0] - q[..., 0].mean() + L
    return cc.oklab_to_prophoto(q)


@dataclass
class Case:
    name: str
    I: np.ndarray        # observed mixture (ProPhoto linear float32)
    alpha: np.ndarray    # target coverage
    F: np.ndarray        # target material per pixel
    spot: tuple          # eyedropper on the 640-px-wide scale (inside pure target)


CASES = ['edge_psf5', 'edge_psf12', 'thin_psf1.5', 'edge_noise', 'near_colour', 'material_change',
         'three_components', 'white_reaching', 'hdr_x4', 'blob_psf8']


def make(case, mats, seed=0):
    """mats: dict F, B, F2 patches (ProPhoto). Returns Case."""
    rng = np.random.default_rng(seed)
    F = tile(mats['F'], rng); B = tile(mats['B'], rng)
    kind, radius, noise = 'edge', 5, 0.0
    if case == 'edge_psf12': radius = 12
    if case == 'thin_psf1.5': kind, radius = 'thin', 1.5
    if case == 'edge_noise': noise = .003
    if case == 'blob_psf8': kind, radius = 'blob', 8
    if case == 'near_colour': B = hue_rotate(F[:, ::-1].copy(), 25)
    if case == 'material_change':
        k = np.linspace(.6, 1.4, W, dtype=np.float32)[None].repeat(H, 0); F = scale_chroma(F, k)
    if case == 'white_reaching': F = set_lightness(F, .9)
    a = np.clip(convolve(shape(kind, rng), disc(radius), mode='nearest'), 0, 1).astype(np.float32)
    I = a[..., None] * F + (1 - a[..., None]) * B
    if case == 'three_components':
        F2 = tile(mats['F2'], rng)
        yy = np.mgrid[0:H, 0:W][0]
        a2 = np.clip(convolve((yy > 250).astype(np.float64), disc(6), mode='nearest'), 0, 1).astype(np.float32) * (1 - a)
        I = a[..., None] * F + a2[..., None] * F2 + (1 - a - a2)[..., None] * B
    if case == 'hdr_x4':
        I, F = I * 4, F * 4
    if noise:
        I = I + rng.normal(0, noise, I.shape).astype(np.float32)
    spot = ((520 if kind != 'blob' else 420) / W * 640, (190 / H) * (H / W) * 640)
    return Case(case, I.astype(np.float32), a, F.astype(np.float32), spot)


def truth(c: Case, T):
    """I* = I + a [T(F) - F]; T maps ProPhoto -> ProPhoto (target operation)."""
    return c.I + c.alpha[..., None] * (T(c.F) - c.F)


def score(out, c: Case, gt):
    err = out - gt; band = (c.alpha > .02) & (c.alpha < .98); core = c.alpha >= .98; outside = c.alpha <= .02
    edit = np.abs(gt - c.I).mean(-1)
    ref = float(edit[core].mean()) + 1e-12
    gy, gx = np.gradient(err, axis=(0, 1))
    rms = lambda e, s: float(np.sqrt(np.mean(e[s] ** 2))) / ref
    return dict(band=rms(err, band), core=rms(err, core), leak=float(np.abs(out - c.I).mean(-1)[outside].mean()) / ref,
                grad_band=float(np.sqrt(np.mean((gy ** 2 + gx ** 2)[band]))) / ref, ref_edit=ref)


SOURCES = {'yellow': ('_DSF9281.RAF', 'red'), 'red': ('IMGP1299.PEF', 'yellow')}


def materials(raw_dir):
    """F/B/F2 texture patches for each source (same procedure as run_r69.py)."""
    from research.color_range.history.r68 import layers as L, pure as P
    mats = {}
    for src, (f, _) in SOURCES.items():
        x = P.decode_raw(raw_dir / f)
        r = L.layer1_range(x, src, to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto)
        mats[src] = dict(F=patch(x, r.m, True), B=patch(x, r.m, False, min_chroma=.03))
    for src, (_, other) in SOURCES.items():
        mats[src]['F2'] = mats[other]['F']
    return mats
