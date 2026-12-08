"""R90c (council, theory member): bright-side order preservation along one object's colour line.
Invariant: for same-object pixels, the stops field s as a function of input log2 luminance l may fall no faster than
-kappa per stop (kappa < 1), so l + s keeps a share (1 - kappa) of the input contrast and never inverts:
    s(p) >= s_ref - kappa * max(l(p) - l_ref, 0),   capped by the full edit T (shoulder), applied only as a lift.
Pixels darker than the local in-range mean get no claim (the floor falls by beta stops per stop).
(s_ref, l_ref) = local in-range (m^2-weighted) means. 'Same object' = same chromaticity as the local in-range mean
(OKLab a/L, b/L are invariant to a pure illumination scale), with in-range support nearby. Inside the range = current."""
import numpy as np
from . import common as C


def chroma_gate(q, m, sigma=32, sc=.10, sh=6., sup0=.03, ret=False):
    """Affinity to the local in-range chromaticity (log C/L and hue of the m^2-weighted mean of a/L, b/L)."""
    L = np.maximum(q[..., 0], 1e-3); a, b = q[..., 1] / L, q[..., 2] / L; w = m ** 2; den = C.gblur(w, sigma)
    ar, br = C.gblur(w * a, sigma) / np.maximum(den, 1e-6), C.gblur(w * b, sigma) / np.maximum(den, 1e-6)
    dc = np.log(np.maximum(np.hypot(a, b), 1e-4) / np.maximum(np.hypot(ar, br), 1e-4))
    dh = (np.degrees(np.arctan2(b, a) - np.arctan2(br, ar)) + 180) % 360 - 180
    A = np.exp(-.5 * ((dc / sc) ** 2 + (dh / sh) ** 2)) * C.smooth(den / sup0)
    return (A, dc, dh, den) if ret else A


def olip(x, m, kappa=.85, beta=2., sigma=32, sig=4., gs=2., sc=.10, sh=6., sup0=.03, base=None, ret=False):
    """Slope-limited (order-keeping) lift for same-chromaticity pixels brighter than the local in-range mean."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
    Yi = np.maximum(x @ C.YP, 1e-6); li = np.log2(Yi); yb = C.apply_current(x, m) if base is None else base(x, m)
    sb = np.log2(np.maximum(yb @ C.YP, 1e-6) / Yi); lis, sbs = C.gblur(li, sig), C.gblur(sb, sig)
    w = m ** 2; den = np.maximum(C.gblur(w, sigma), 1e-6)
    lref, sref = C.gblur(w * li, sigma) / den, C.gblur(w * sb, sigma) / den
    sT = C.gblur(np.log2(np.maximum(C.T(x) @ C.YP, 1e-6) / Yi), sig)           # full edit = shoulder cap
    d = lis - lref                                     # bright side: slope -kappa; dark side: no claim (falls by beta)
    fl = np.minimum(sref - kappa * np.maximum(d, 0) - beta * np.maximum(-d, 0), sT)
    A = chroma_gate(q, m, sigma, sc, sh, sup0)
    g = C.gblur(A * np.maximum(fl - sbs, 0), gs)
    y = yb * (2 ** g)[..., None]
    return (y, g, A) if ret else y
