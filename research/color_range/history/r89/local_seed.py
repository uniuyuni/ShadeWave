"""R90 (council, theory member): drift-capped local hue centre for the eyedropper range. Same spot_full form, but the hue
centre follows the local in-range mean hue (smooth field, sigma 24 px), capped at +-15 deg from the seed, with in-range
support required nearby; m never decreases (max with the decided range). Targets same-object pixels whose hue drifts."""
import numpy as np
from . import common as C
from research.color_range.history.r70 import range_methods as RM

def lseed(q, px, m, sigma=24, cap=15., sup0=.15, iters=3, half=3, lw=.25):
    h, w = q.shape[:2]; x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3); seed = np.median(P, 0)
    Cs = np.hypot(seed[1], seed[2]); hs = np.degrees(np.arctan2(seed[2], seed[1])); hue = np.degrees(np.arctan2(q[..., 2], q[..., 1]))
    dh = (hue - hs + 180) % 360 - 180; hw = max(8., 2.5 * np.sqrt(np.mean(((np.degrees(np.arctan2(P[:, 2], P[:, 1])) - hs + 180) % 360 - 180) ** 2)))
    Cq = np.hypot(q[..., 1], q[..., 2]); zc = np.log(np.maximum(Cq, 1e-6) / Cs) / np.log(1.7); zl = (q[..., 0] - seed[0]) / max(.06, 2.5 * P[:, 0].std())
    base = np.exp(-.5 * (zc ** 2 + lw * zl ** 2)) * RM.smooth((Cq - .0125) / .0125); mm = m.copy()
    for _ in range(iters):
        wv = mm ** 2; den = C.gblur(wv, sigma)
        off = np.clip(C.gblur(wv * dh, sigma) / np.maximum(den, 1e-6), -cap, cap) * C.smooth(den / sup0)   # local hue drift
        r = base * np.exp(-.5 * ((dh - off) / hw) ** 2); r = r * RM.smooth((r - .08) / .17)
        m2 = np.clip(C.guided_multi(q * np.array([1, 2, 2]), r[..., None], 8, 1e-3)[..., 0], 0, 1)
        mm = np.maximum(m, m2)
    return mm


def lseed3(q, px, m, sigma=24, cap=15., capL=.25, capC=.6, sup0=.15, iters=4, half=3, lw=.25):
    """R90b: lseed with the local centre drifting in lightness and log-chroma too (not only hue). Targets same-object
    pixels lit differently (yellow leaf: flare-brightened part, L .76 vs seed .56, excluded by the L term)."""
    x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3); seed = np.median(P, 0)
    Cs = np.hypot(seed[1], seed[2]); hs = np.degrees(np.arctan2(seed[2], seed[1])); hue = np.degrees(np.arctan2(q[..., 2], q[..., 1]))
    dh = (hue - hs + 180) % 360 - 180; hw = max(8., 2.5 * np.sqrt(np.mean(((np.degrees(np.arctan2(P[:, 2], P[:, 1])) - hs + 180) % 360 - 180) ** 2)))
    Cq = np.hypot(q[..., 1], q[..., 2]); zc = np.log(np.maximum(Cq, 1e-6) / Cs) / np.log(1.7); sL = max(.06, 2.5 * P[:, 0].std())
    dL = q[..., 0] - seed[0]; gate = RM.smooth((Cq - .0125) / .0125); mm = m.copy()
    for _ in range(iters):
        wv = mm ** 2; den = C.gblur(wv, sigma); s = C.smooth(den / sup0)
        loc = lambda v, c: np.clip(C.gblur(wv * v, sigma) / np.maximum(den, 1e-6), -c, c) * s
        oh, oL, oc = loc(dh, cap), loc(dL, capL), loc(zc, capC)
        r = np.exp(-.5 * ((zc - oc) ** 2 + ((dh - oh) / hw) ** 2 + lw * ((dL - oL) / sL) ** 2)) * gate
        r = r * RM.smooth((r - .08) / .17)
        mm = np.maximum(m, np.clip(C.guided_multi(q * np.array([1, 2, 2]), r[..., None], 8, 1e-3)[..., 0], 0, 1))
    return mm
