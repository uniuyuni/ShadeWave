"""R76 exp2: automatic 'unnaturalness' metrics for a range m and a direct edit y = x + m (T(x) - x).

All metrics are measured on the display image (float sRGB 0..1 -> OKLab), higher = less natural.
Coefficients are fixed typical values chosen before looking at results; each metric is one function.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (binary_dilation, gaussian_filter as gf, label, uniform_filter)

EDGE_T = 0.02      # |grad L| per px (OKLab L, sigma 1) above which x has an edge
FLAT_T = 0.005     # below which x is smooth
FAR_DE = 0.15      # OKLab dE from the seed colour counted as "far" (~15 JND-ish units on 0..1 L)
LEAK_M = 0.3       # m above which a far pixel counts as leaked
SMALL_PX = 100     # connected components of m>.5 smaller than this are "scatter"

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def disp_to_oklab(d):
    """display sRGB (uint8 or float 0..1) -> OKLab float32"""
    d = np.asarray(d, np.float32)
    if d.max() > 1.5:
        d = d / 255
    lin = np.where(d <= .04045, d / 12.92, ((d + .055) / 1.055) ** 2.4)
    lms = np.cbrt(lin @ _M1.T)
    return (lms @ _M2.T).astype(np.float32)


def _grad(a, s=1.0):
    g = gf(a, s)
    gy, gx = np.gradient(g)
    return gx, gy


def _gmag_lab(q):
    """colour-gradient magnitude over L,a,b (sigma 1)."""
    t = 0
    for c in range(3):
        gx, gy = _grad(q[..., c]); t = t + gx ** 2 + gy ** 2
    return np.sqrt(t)


def _prep(qx, m):
    gL = np.hypot(*_grad(qx[..., 0]))
    return gL


def halo(qx, qy, m, qT):
    """(a) edge-band deviation: near x-edges, |D - blur(D)| / mean(D) where D=|y-x| (perceptual dE);
    (b) mask steps off the image edges: mean over image of |grad m| * (1-edgeness) * |T-x| dE."""
    D = np.linalg.norm(qy - qx, axis=-1)
    gL = np.hypot(*_grad(qx[..., 0]))
    edge = gL > EDGE_T
    near = binary_dilation(edge, iterations=3) & (gf(m, 2) > .01)
    if near.sum() < 50 or D[near].mean() < 1e-6:
        a = 0.0
    else:
        a = float(np.abs(D - gf(D, 4))[near].mean() / D[near].mean())
    gmx, gmy = _grad(m)
    gm = np.hypot(gmx, gmy)
    dT = np.linalg.norm(qT - qx, axis=-1)
    edgeness = np.clip(gL / EDGE_T, 0, 1)
    b = float((gm * (1 - edgeness) * dT).mean())
    return a, b


def banding(qx, qy, m):
    """new gradient in x-smooth areas: mean of max(|grad y|-|grad x|,0) over smooth pixels inside the affected zone;
    and the same restricted to pixels where |grad m| is large."""
    gx_, gy_ = _gmag_lab(qx), _gmag_lab(qy)
    flat = np.hypot(*_grad(qx[..., 0])) < FLAT_T
    zone = binary_dilation(m > .01, iterations=3) & flat
    pos = np.maximum(gy_ - gx_, 0)
    a = float(pos[zone].mean()) if zone.sum() > 50 else 0.0
    gm = np.hypot(*_grad(m))
    zm = zone & (gm > .01)
    b = float(pos[zm].mean()) if zm.sum() > 50 else 0.0
    return a, b


def _hue(q):
    return np.arctan2(q[..., 2], q[..., 1])


def _hue_grad(q):
    h = _hue(q)
    c, s = gf(np.cos(h), 1), gf(np.sin(h), 1)
    h = np.arctan2(s, c)
    out = []
    for ax in (1, 0):
        d = np.diff(h, axis=ax, prepend=h.take([0], axis=ax) if True else None)
        d = (d + np.pi) % (2 * np.pi) - np.pi
        out.append(d)
    return out[0], out[1]


def inversion(qx, qy):
    """fraction of pixels with a clear x-gradient where the y-gradient points the opposite way.
    (a) lightness, (b) hue angle (chroma>.03 only)."""
    gxx, gxy = _grad(qx[..., 0]); gyx, gyy = _grad(qy[..., 0])
    mag = np.hypot(gxx, gxy)
    sel = mag >= EDGE_T / 2
    a = float(((gxx * gyx + gxy * gyy) < 0)[sel].mean()) if sel.sum() > 50 else 0.0
    hx, hy = _hue_grad(qx), _hue_grad(qy)
    C = np.hypot(qx[..., 1], qx[..., 2]); Cy = np.hypot(qy[..., 1], qy[..., 2])
    magh = np.hypot(*hx)
    selh = (magh >= np.deg2rad(2.0)) & (C > .03) & (Cy > .03)
    b = float(((hx[0] * hy[0] + hx[1] * hy[1]) < 0)[selh].mean()) if selh.sum() > 50 else 0.0
    return a, b


def leak(qx, qy, m, seed):
    """(a) edit amount outside the target: sum(dE_edit over far & m>LEAK_M)/N;
    (b) fraction of the (m>.5) area lying in connected components smaller than SMALL_PX."""
    D = np.linalg.norm(qy - qx, axis=-1)
    far = np.linalg.norm(qx - seed, axis=-1) > FAR_DE
    a = float((D * (far & (m > LEAK_M))).sum() / m.size)
    lab_, n = label(m > .5)
    if n == 0:
        return a, 0.0
    sz = np.bincount(lab_.ravel())[1:]
    b = float(sz[sz < SMALL_PX].sum() / sz.sum())
    return a, b


def steepness(qx, m, seed):
    """95th percentile of |grad m| / |grad d| where d = OKLab dE from the seed colour (mid-m pixels only)."""
    d = gf(np.linalg.norm(qx - seed, axis=-1), 1)
    gm = np.hypot(*_grad(m)); gd = np.hypot(*_grad(d))
    sel = (m > .05) & (m < .95) & (gd > 0.002)
    return float(np.percentile(gm[sel] / gd[sel], 95)) if sel.sum() > 50 else 0.0


def area(m):
    return float((m > .5).mean())


METRICS = ['halo_a', 'halo_b', 'band_a', 'band_m', 'inv_L', 'inv_h', 'leak_a', 'scatter', 'steep']


def all_metrics(qx, qy, qT, m, seed):
    h = halo(qx, qy, m, qT); b = banding(qx, qy, m); i = inversion(qx, qy); l = leak(qx, qy, m, seed)
    return dict(halo_a=h[0], halo_b=h[1], band_a=b[0], band_m=b[1], inv_L=i[0], inv_h=i[1],
                leak_a=l[0], scatter=l[1], steep=steepness(qx, m, seed), area=area(m))
