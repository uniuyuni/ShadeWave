"""R90c council, reframe B (other fields): veiling-glare / intrinsic-image reading of ring "2".
Model: a pixel of the picked object = object layer (as lit as the nearby in-range part, luminance F) + an extra light
layer V = Y - F (flare veil, sun patch). The edit belongs to the object layer; the extra light is kept, not multiplied:
    Y_out = sh(F*g + V)          (current rule for the same pixel would be Y*(1 + m(g-1)), full inclusion sh(Y*g))
Order holds by construction (slope 1 in Y above the edited interior), the lift in stops falls as the pixel gets brighter.
Who is "the same object, lit differently": s = illumination-invariant membership (hue + log(C/L) around the seed, no
lightness term; in OKLab a pure intensity change scales L and C alike, so C/L is the invariant; notch C/L .212 = seed .212).
Applied as max with the current result, as a smoothed stops multiplier (texture keeps its ratio). Inside (m ~ 1) = current.
'veil' = this rule alone, 'veil_isos' = on top of isos. kappa variant = gradient-domain "keep kappa of the log contrast"."""
import numpy as np
from . import common as C, edge_order as E
from research.color_range.history.r70 import range_methods as RM


def smat(q, px, half=3):
    """Same-material membership: spot_full form with chroma measured as C/L and no lightness term, same hue width,
    same tail cut and colour-guided filter as the decided range."""
    x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3); seed = np.median(P, 0)
    hs = np.degrees(np.arctan2(seed[2], seed[1])); hue = lambda a: np.degrees(np.arctan2(a[..., 2], a[..., 1]))
    cd = lambda h: (h - hs + 180) % 360 - 180; hw = max(8., 2.5 * np.sqrt(np.mean(cd(hue(P)) ** 2)))
    Cq = np.hypot(q[..., 1], q[..., 2]); sat = Cq / np.maximum(q[..., 0], 1e-3); ss = np.hypot(seed[1], seed[2]) / seed[0]
    zc = np.log(np.maximum(sat, 1e-6) / ss) / np.log(1.7)
    r = np.exp(-.5 * (zc ** 2 + (cd(hue(q)) / hw) ** 2)) * RM.smooth((Cq - .0125) / .0125); r = r * RM.smooth((r - .08) / .17)
    return np.clip(C.guided_multi(q * np.array([1, 2, 2]), r[..., None], 8, 1e-3)[..., 0], 0, 1)


def veil(x, m, px=None, base=None, sigma=16, sup0=.1, gs=2., kappa=None, s_lo=.3, s_hi=.7, ret=False):
    """px: eyedropper (needed for s). base: edited image to start from (default current)."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64); s = smat(q, px)
    Y = np.maximum(x @ C.YP, 1e-6); yc = C.apply_current(x, m) if base is None else base; Yc = np.maximum(yc @ C.YP, 1e-6)
    w = m ** 2; den = C.gblur(w, sigma)
    F = 2 ** (C.gblur(w * np.log2(Y), sigma) / np.maximum(den, 1e-6))        # local object level (geometric, in-range)
    g = 2 ** 1.6; knee = .7; sh = lambda v: np.where(v > knee, knee + (1 - knee) * np.tanh((v - knee) / (1 - knee)), v)
    V = np.maximum(Y - F, 0)
    Yt = sh(F * g + V) if kappa is None else sh(F * g * (np.maximum(Y, F) / F) ** kappa)
    wt = C.smooth((s - s_lo) / (s_hi - s_lo)) * C.smooth(den / sup0) * (Y > F)
    gl = C.gblur(wt * np.maximum(np.log2(Yt / Yc), 0), gs)
    y = yc * (2 ** gl)[..., None]
    return (y, dict(s=s, F=F, gl=gl, wt=wt)) if ret else y


_PX = {}


def _px(x):   # stops_eval/ring2 call fn(x, m) without the key: recover the eyedropper from the cached image shape+sum
    k = (x.shape, float(x[::50, ::50].sum()))
    if not _PX:
        for key in C.RAW:
            z = C.load(key); _PX[(z.shape, float(z[::50, ::50].sum()))] = C.eyedropper(key)
    return _PX[k]


def f_veil(x, m, **kw): return veil(x, m, _px(x), **kw)
def f_veil_isos(x, m, **kw): return veil(x, m, _px(x), base=E.isos(x, m), **kw)


# ---- idea 2 (the one that works): the inversion is a property of the colour map, not of the picture --------------------
def seed_stats(q, px, half=3):
    x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3)
    return float(np.median(P[:, 0])), max(.06, 2.5 * float(P[:, 0].std()))


def ramp(x, m, px=None, base=None, kappa=0., s1=1., lw=.25, n=48, rmin=.08, gs=0., ret=False):
    """Illumination-axis order rule, pointwise in colour (no spatial operator, so it cannot make a halo).
    Along a pure intensity change of one material (hue and C/L fixed) the edit is a 1-D tone curve
    o(Y) = Y + m(L)(T(Y) - Y); it turns down where the lightness term of the range falls faster than Y rises.
    For each pixel brighter than the seed: walk its own darker 'ancestors' Y' = rY (same chromaticity, L' = L r^(1/3),
    Ls <= L' < L), give them the membership they would have (s * lightness term), and do not let the pixel end below
    the brightest edited ancestor (times (Y/Y')^kappa: kappa 0 = flat plateau, >0 keeps that share of the log contrast).
    The lift ends by itself where the input reaches the plateau; pixels at or below the seed lightness never change."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64); Ls, sL = seed_stats(q, px)
    s = np.minimum(smat(q, px) / s1, 1)      # s1 < 1: material membership above s1 counts as full
    Y = np.maximum(x @ C.YP, 1e-6); L = np.maximum(q[..., 0], 1e-3)
    yc = C.apply_current(x, m) if base is None else base; Yc = np.maximum(yc @ C.YP, 1e-6)
    g = 2 ** 1.6; knee = .7; sh = lambda v: np.where(v > knee, knee + (1 - knee) * np.tanh((v - knee) / (1 - knee)), v)
    P = np.zeros_like(Y)
    for r in np.linspace(rmin, 1, n, endpoint=False):
        La = L * r ** (1 / 3); Ya = Y * r
        ma = s * np.exp(-.5 * lw * ((La - Ls) / sL) ** 2)
        P = np.maximum(P, np.where(La >= Ls, (Ya + ma * (sh(Ya * g) - sh(Ya))) * r ** -kappa, 0))
    gl = np.maximum(np.log2(np.maximum(P, 1e-9) / Yc), 0)
    if gs: gl = C.gblur(gl, gs)
    y = yc * (2 ** gl)[..., None]
    return (y, dict(s=s, gl=gl)) if ret else y


def f_ramp(x, m, **kw): return ramp(x, m, _px(x), **kw)
def f_ramp_isos(x, m, **kw): return ramp(x, m, _px(x), base=E.isos(x, m), **kw)
