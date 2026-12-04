"""R74: colour-only streak membership (dichromatic-model direction in the OKLab a/b plane).

Common core streak_membership(): an anisotropic range around the eyedropper seed. The seed's
colours lie on a straight streak in a/b (body colour <-> illuminant colour, Shafer 1985); the
membership is a Gaussian in the PERPENDICULAR offset from that streak, gated along it.
Direction candidates:
  H1 streak_data  : principal axis of the image's a/b pixels around the seed (data-driven)
  H2 streak_illum : line from an estimated scene neutral N through the seed (physics-driven)
No spatial cues. ALL numeric constants below are provisional.
"""
from __future__ import annotations

import numpy as np

from research.color_range.history.r70.range_methods import _hue_deg, spot_full  # noqa: F401
from selection import smooth

NEUTRAL_C = .025       # provisional: same neutral-branch threshold as F
SP_MIN = .008          # provisional: minimum perpendicular width (a/b units)
SP_K = 2.5             # provisional: width = SP_K * RMS perpendicular offset of the seed patch
EDGE_FRAC = .25        # provisional: soft edge beyond t_end = EDGE_FRAC * t_end
T_END_MIN = .01        # provisional: floor for t_end so the soft edge never degenerates
SAT_RATIO = 1.7        # provisional: saturated-side chroma ratio (same as F)
H1_R_MIN, H1_R_FRAC = .03, .5   # provisional: H1 window R = max(.03, .5 Cs)
H1_MAX_PIX = 200_000   # provisional: deterministic subsample cap
H1_ELONG_MIN = 1.5     # provisional: below this H1 uses the radial direction
H2_PCT, H2_CLIP, H2_C, H2_MIN_N = 95, .98, .04, 200  # provisional: neutral estimation


def _seed(q, px, half=3):
    h, w = q.shape[:2]; x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
    sl = (slice(max(y0 - half, 0), y0 + half + 1), slice(max(x0 - half, 0), x0 + half + 1))
    patch = q[sl].reshape(-1, 3)
    return np.median(patch, 0), patch, sl


def streak_membership(q, px, direction_fn, l_weight=0.0):
    """Returns (m float32 HxW, diag dict). direction_fn(q, s, patch) -> (unit d (2,), diag dict)."""
    s, patch, sl = _seed(q, px)
    sab = s[1:].astype(np.float64); Cs = float(np.hypot(*sab))
    diag = dict(Cs=Cs)
    if Cs < NEUTRAL_C:
        diag['fell_back_to_neutral'] = True
        return spot_full(q, px), diag
    diag['fell_back_to_neutral'] = False
    d, dd = direction_fn(q, s, patch); diag.update(dd)
    d = np.asarray(d, np.float64); d /= max(np.linalg.norm(d), 1e-12)
    if d @ sab > 0:
        d = -d            # +d must DEcrease chroma (toward the neutral side)
    t_end = max(float(-(sab @ d)), T_END_MIN)   # closest approach of the line to the a/b origin
    diag.update(angle_deg=float(np.degrees(np.arctan2(d[1], d[0])) % 360), t_end=t_end,
                line_dist_origin=float(abs(sab[0] * d[1] - sab[1] * d[0])))
    pa = patch[:, 1:].astype(np.float64) - sab
    perp_p = pa[:, 0] * d[1] - pa[:, 1] * d[0]
    sp = max(SP_MIN, SP_K * float(np.sqrt(np.mean(perp_p ** 2)))); diag['sp'] = sp
    da = q[..., 1] - sab[0]; db = q[..., 2] - sab[1]
    t = da * d[0] + db * d[1]; p = np.abs(da * d[1] - db * d[0])
    # along gate: neutral side (t>=0) up to t_end with soft edge; saturated side (t<0) log-ratio like F
    g_neu = 1 - smooth((t - t_end) / (EDGE_FRAC * t_end))
    Cl = np.hypot(sab[0] + t * d[0], sab[1] + t * d[1])
    z = np.log(np.maximum(Cl, 1e-6) / Cs) / np.log(SAT_RATIO)
    g_sat = np.exp(-.5 * np.maximum(z, 0) ** 2)
    along = np.where(t >= 0, g_neu, g_sat)
    C = np.hypot(q[..., 1], q[..., 2])
    m = np.exp(-.5 * (p / sp) ** 2) * along * smooth((C - .5 * NEUTRAL_C) / (.5 * NEUTRAL_C))
    if l_weight:
        sL = max(.06, 2.5 * float(patch[:, 0].std())); m = m * np.exp(-.5 * l_weight * ((q[..., 0] - s[0]) / sL) ** 2)
    m = m * smooth((m - .08) / .17)   # weak-tail cut as in F
    ref = float(np.quantile(m[sl], .5))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32), diag


def _radial(s):
    sab = s[1:].astype(np.float64); return sab / max(np.linalg.norm(sab), 1e-12)


def _dir_data(q, s, patch):
    Cs = float(np.hypot(s[1], s[2])); R = max(H1_R_MIN, H1_R_FRAC * Cs)
    ab = q[..., 1:].reshape(-1, 2)
    dist = np.hypot(ab[:, 0] - s[1], ab[:, 1] - s[2]); idx = np.nonzero(dist < R)[0]
    if len(idx) > H1_MAX_PIX:
        idx = idx[:: int(np.ceil(len(idx) / H1_MAX_PIX))]
    w = np.exp(-.5 * (dist[idx] / (R / 2)) ** 2); v = ab[idx].astype(np.float64)
    mu = (w[:, None] * v).sum(0) / w.sum(); v = v - mu
    cov = (w[:, None, None] * (v[:, :, None] * v[:, None, :])).sum(0) / w.sum()
    ev, evec = np.linalg.eigh(cov); el = float(np.sqrt(max(ev[1], 0) / max(ev[0], 1e-14)))
    diag = dict(elongation=el, n_pix=int(len(idx)), R=R)
    if el < H1_ELONG_MIN:
        diag['fell_back_to_radial'] = True; return _radial(s), diag
    diag['fell_back_to_radial'] = False; return evec[:, 1], diag


def _dir_illum(q, s, patch):
    L = q[..., 0]; C = np.hypot(q[..., 1], q[..., 2])
    thr = np.percentile(L, H2_PCT)
    sel = (L >= thr) & (L <= H2_CLIP) & (C < H2_C)
    n = int(sel.sum()); diag = dict(n_neutral=n)
    if n < H2_MIN_N:
        N = np.zeros(2); diag['N_from_origin'] = True
    else:
        N = np.median(q[sel][:, 1:], 0).astype(np.float64); diag['N_from_origin'] = False
    diag['N'] = N.tolist()
    v = s[1:].astype(np.float64) - N
    if np.linalg.norm(v) < 1e-6:
        diag['fell_back_to_radial'] = True; return _radial(s), diag
    diag['fell_back_to_radial'] = False; return v / np.linalg.norm(v), diag


def streak_data(q, px, l_weight=0.0):
    return streak_membership(q, px, _dir_data, l_weight)


def streak_illum(q, px, l_weight=0.0):
    return streak_membership(q, px, _dir_illum, l_weight)
