"""R90c council, reframeA: the lightness term of the range is a tone curve, and a tone curve must be monotone.
Current: stops(L) = log2(1 + mc*wL(L)*(g-1)), wL a Gaussian window on OKLab L (sigma_eff = sL/sqrt(lw) ~ .12 L). A +1.6 stop
lift moves L by ~.3, wider than the window, so out(L) = L + stops(L) is NOT monotone: brighter same-colour pixels are overtaken.
Fix inside the frame: keep the range for colour edits; for the LIGHTNESS edit use the monotone envelope of that tone curve,
    t(p) = max_{L' <= L(p)} [ S(mc(p) * wL(L')) - (1 - kappa) * (lam(L(p)) - lam(L')) ],   lam = 3 log2 L  (log2 Y of same colour)
i.e. "a pixel of this colour membership must not end darker than a darker pixel of the same membership" (slope floor kappa).
mc = the same range without the lightness term (hue, log-chroma; guided filter). Only the bright side changes (for a lift),
small edits are untouched (already monotone), no spatial search. Optional: spatial support (near real in-range pixels)."""
import numpy as np
from . import common as C
from research.color_range.history.r70 import range_methods as RM

G = 2 ** 1.6


def _seed(q, px, half=3):
    x0, y0 = px; P = q[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].reshape(-1, 3)
    return float(np.median(P[:, 0])), max(.06, 2.5 * float(P[:, 0].std()))


def mono_mask(x, m, key=None, px=None, kappa=.3, lw=.25, sig=4., sup_sigma=0, sup0=.05, n=48, ret=False):
    """Lightness-edit mask m_L >= m: monotone envelope of the range's own L tone curve, gated by the L-free colour range."""
    q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
    Ls, sL = _seed(q, px)
    m0 = RM.spot_full(q.astype(np.float32), px, l_weight=0.).astype(np.float64)
    mc = np.clip(C.guided_multi(q * np.array([1, 2, 2]), m0[..., None], 8, 1e-3)[..., 0], 0, 1)
    L = np.maximum(C.gblur(q[..., 0], sig) if sig else q[..., 0], 1e-3)      # low-passed: texture shares one gain
    t = np.zeros_like(L)
    for Lp in np.linspace(max(Ls - sL, .05), 1., n):
        w = np.exp(-.5 * lw * ((Lp - Ls) / sL) ** 2)
        cand = np.log2(1 + mc * w * (G - 1)) - (1 - kappa) * 3 * np.log2(L / Lp)
        t = np.maximum(t, np.where(L >= Lp, cand, 0))
    me = np.clip((2 ** t - 1) / (G - 1), 0, 1)
    if sup_sigma:
        me = me * C.smooth(C.gblur(m * m, sup_sigma) / sup0)
    mL = np.maximum(m, me)
    return (mL, mc, me) if ret else mL


def make(key_of, **kw):
    """fn(x, m) factory; key_of maps id(x)/shape to the eyedropper (evaluators only pass x, m)."""
    def fn(x, m):
        return C.apply_current(x, mono_mask(x, m, px=key_of(x), **kw))
    return fn


_PX = {}


def px_of(x):
    k = x.shape + (round(float(x[::97, ::89].sum()), 3),)
    if not _PX:
        for key in C.RAW:
            z = C.load(key); _PX[z.shape + (round(float(z[::97, ::89].sum()), 3),)] = C.eyedropper(key)
    return _PX[k]


def mono(x, m, **kw): return C.apply_current(x, mono_mask(x, m, px=px_of(x), **kw))


def mono_isos(x, m, **kw):
    """isos (mixed-pixel edge rule, unchanged) computed on the original range, then the monotone lightness mask on top (max of gains)."""
    from .edge_order import isos
    y1 = isos(x, m); y2 = mono(x, m, **kw)
    Y1, Y2 = y1 @ C.YP, y2 @ C.YP
    return np.where((Y2 > Y1)[..., None], y2, y1)


# ---- v2: output-level floor from the seed's own tone curve (the gate is not multiplied into the level) ----
def _sh(v, knee=.7): return np.where(v > knee, knee + (1 - knee) * np.tanh((v - knee) / (1 - knee)), v)


def floor_curve(Ys, Ls, sL, kappa=0., lw=.25, n=400):
    """1-D: for a fully colour-matched pixel of input luminance Y', current output is Y' + wL(L') (T(Y') - Y').
    Monotone envelope with log-log slope floor kappa. Returns (log2 Y grid, log2 floor)."""
    lg = np.linspace(np.log2(Ys) - 3, 0.5, n); Y = 2 ** lg; L = Ls * (Y / Ys) ** (1 / 3)
    w = np.exp(-.5 * lw * ((L - Ls) / sL) ** 2); out = np.log2(Y + w * (_sh(Y * G) - _sh(Y)))
    env = out.copy(); d = lg[1] - lg[0]
    for i in range(1, n): env[i] = max(env[i], env[i - 1] + kappa * d)
    return lg, env


def tone_floor(x, m, px=None, kappa=0., g0=.3, g1=.6, sig=4., gs=2., sup_sigma=0, sup0=.05, ret=False):
    """Lightness edit = current, plus an order-preserving floor for colour-matched (L-free range mc) pixels: a pixel must not
    end darker than the tone curve's running maximum over darker inputs. Applied as a smooth stops field (texture kept)."""
    px = px or px_of(x); q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
    Ls, sL = _seed(q, px); x0, y0 = px; Ys = float(np.median((x @ C.YP)[y0 - 3:y0 + 4, x0 - 3:x0 + 4]))
    m0 = RM.spot_full(q.astype(np.float32), px, l_weight=0.).astype(np.float64)
    mc = np.clip(C.guided_multi(q * np.array([1, 2, 2]), m0[..., None], 8, 1e-3)[..., 0], 0, 1)
    yc = C.apply_current(x, m); li = C.gblur(np.log2(np.maximum(x @ C.YP, 1e-6)), sig); lc = C.gblur(np.log2(np.maximum(yc @ C.YP, 1e-6)), sig)
    lg, env = floor_curve(Ys, Ls, sL, kappa)
    gate = C.smooth((mc - g0) / (g1 - g0))
    if sup_sigma: gate = gate * C.smooth(C.gblur(m * m, sup_sigma) / sup0)
    g = C.gblur(gate * np.maximum(np.interp(li, lg, env) - lc, 0), gs)
    y = yc * (2 ** g)[..., None]
    return (y, g, mc) if ret else y


def tone_floor_isos(x, m, **kw):
    """isos (mixed-pixel edge rule on the original range) and the tone floor; the larger lift wins per pixel."""
    from .edge_order import isos
    _, g1 = isos(x, m, ret=True); _, g2, _ = tone_floor(x, m, ret=True, **kw)
    return C.apply_current(x, m) * (2 ** np.maximum(g1, g2))[..., None]


# ---- v3: extra stops = gate(mc) * [envelope - curve](input luminance): a 1-D LUT, bright side only ----
def tone_extra(x, m, px=None, kappa=0., g0=.3, g1=.6, sig=4., gs=2., sup_sigma=0, sup0=.05, ret=False):
    """stops(p) = S(m) [current]  +  gate(mc(p)) * E(l_in(p)),  E = monotone envelope minus the seed tone curve (>= 0, zero up to
    the curve's peak, then exactly what keeps a fully matched pixel from being overtaken). Independent of the neighbours."""
    px = px or px_of(x); q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
    Ls, sL = _seed(q, px); x0, y0 = px; Ys = float(np.median((x @ C.YP)[y0 - 3:y0 + 4, x0 - 3:x0 + 4]))
    m0 = RM.spot_full(q.astype(np.float32), px, l_weight=0.).astype(np.float64)
    mc = np.clip(C.guided_multi(q * np.array([1, 2, 2]), m0[..., None], 8, 1e-3)[..., 0], 0, 1)
    li = np.log2(np.maximum(x @ C.YP, 1e-6)); li = C.gblur(li, sig) if sig else li
    lg, env = floor_curve(Ys, Ls, sL, kappa); _, out = floor_curve(Ys, Ls, sL, -1e9)
    gate = C.smooth((mc - g0) / (g1 - g0))
    if sup_sigma: gate = gate * C.smooth(C.gblur(m * m, sup_sigma) / sup0)
    g = gate * np.interp(li, lg, env - out); g = C.gblur(g, gs) if gs else g
    y = C.apply_current(x, m) * (2 ** g)[..., None]
    return (y, g, mc) if ret else y


def tone_extra_isos(x, m, **kw):
    from .edge_order import isos
    _, g1 = isos(x, m, ret=True); _, g2, _ = tone_extra(x, m, ret=True, **kw)
    return C.apply_current(x, m) * (2 ** np.maximum(g1, g2))[..., None]
