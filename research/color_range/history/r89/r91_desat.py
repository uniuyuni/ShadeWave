"""R91 (lead, after the council was stopped): two small tries for the blue fringe of the lantern.
(1) desat_low: when an anchor LOWERS saturation, its weight ignores the 'less chroma than the seed' side of the range
    (log-chroma term only for C > seed): a paler pixel of the same hue can only lose colour, never gain it.
(2) transport: the fringe's chromaticity (a/L, b/L) is pulled toward the edited neighbours' chromaticity, local mean weighted
    by m_B (and by the edited result where it is already neutral), only where hue is that of A and A lowers saturation."""
import numpy as np
from . import common as C
from .pair_edge import edit, shade_range


def _lab(y): return C.cc.prophoto_to_oklab(y.astype(np.float32)).astype(np.float64)


def desat_weight(x, px, t, half=3):
    """Range weight for a desaturating anchor: shade_range with the log-chroma term one-sided (only C > seed counts)."""
    q = _lab(x); x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3); a0, b0 = np.median(P, 0)[1:]
    Cs = np.hypot(a0, b0); Cq = np.hypot(q[..., 1], q[..., 2])
    # pixels paler than the seed: evaluate the range as if their chroma were the seed's (direction kept)
    k = np.where(Cq < Cs, Cs / np.maximum(Cq, 1e-6), 1.)[..., None]
    q2 = q.copy(); q2[..., 1:] *= k; x2 = C.cc.oklab_to_prophoto(q2.astype(np.float32)).astype(np.float64)
    m2 = shade_range(x2, px, t)
    lowc = C.smooth((Cq - .004) / .012)            # no hue below C ~.01: leave greys alone
    return np.maximum(shade_range(x, px, t), m2 * lowc)


def desat_low(x, ms, ops, pxs, shades=(.75, .25)):
    y = x.copy()
    for m, op, px, t in zip(ms, ops, pxs, shades):
        if op.get('sat', 1.) < 1:   # chroma part with the one-sided weight, lightness part with the decided range
            w = desat_weight(x, px, t)
            yc = edit(y, sat=op['sat']); y = y + w[..., None] * (yc - y)
            if op.get('stops', 0) or op.get('dh', 0):
                yl = edit(y, dh=op.get('dh', 0.), stops=op.get('stops', 0.)); y = y + m[..., None] * (yl - y)
        else:
            y = y + m[..., None] * (edit(y, **op) - y)
    return y


def near_weight(x, m, px, sigma=12., sup=.3, hwk=1.5, half=3):
    """(2, simplified) same-hue pixels next to the anchor's range: hue membership (width x hwk, no chroma/lightness term)
    times local support of m. Lets a desaturation reach the outer, half-in-range fringe without growing elsewhere."""
    q = _lab(x); x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3)
    hs = np.degrees(np.arctan2(*np.median(P, 0)[[2, 1]])); hp = np.degrees(np.arctan2(P[:, 2], P[:, 1]))
    hw = max(8., 2.5 * np.sqrt(np.mean(((hp - hs + 540) % 360 - 180) ** 2))) * hwk
    dh = (np.degrees(np.arctan2(q[..., 2], q[..., 1])) - hs + 540) % 360 - 180; Cq = np.hypot(q[..., 1], q[..., 2])
    hA = np.exp(-.5 * (dh / hw) ** 2) * C.smooth((Cq - .004) / .012)
    return hA * C.smooth(C.gblur(m, sigma) / sup)


def desat_near(x, ms, ops, pxs, shades=(.75, .25)):
    y = x.copy()
    for m, op, px, t in zip(ms, ops, pxs, shades):
        if op.get('sat', 1.) < 1:
            w = np.maximum(desat_weight(x, px, t), near_weight(x, m, px))
            y = y + w[..., None] * (edit(y, sat=op['sat']) - y)
            if op.get('stops', 0) or op.get('dh', 0): y = y + m[..., None] * (edit(y, dh=op.get('dh', 0.), stops=op.get('stops', 0.)) - y)
        else:
            y = y + m[..., None] * (edit(y, **op) - y)
    return y
