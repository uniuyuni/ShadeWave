"""R68 pure pipeline: the four layers with no cross-layer shortcuts, in ProPhoto scene-linear float32.

Differences from R67 (layers.r67_candidates):
  * input  : RAW -> ProPhoto linear float32 (no 8-bit, no JPEG), long edge 1024
  * layer 1: same spot selection and stabilised membership ml; operation T from the ACM P0 formulas
             (lightness logit, saturation C*exp(.55u), hue +30deg*u) or R67's strong lightness plus
  * layer 1 has no white_strength widening, layer 3 no white relax, layer 4 is not used before output
  * layer 3: mixed pixels move toward x + alpha (T(F) - F) in linear RGB (no radial inside)
  * layer 4: only at the end: ProPhoto -> linear sRGB, radial, sRGB encode
  * u = 0 for all operations returns x itself
Research only; not used by the application.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter as gf, zoom

from research.color_common import oklab as cc
from research.color_range.history.r68 import layers as L

# ProPhoto D50 -> linear sRGB D65 (Bradford), from the same matrices as color_common.
_SRGB_TO_XYZ65 = np.array([[.4123907992659595, .357584339383878, .1804807884018343],
                           [.2126390058715104, .715168678767756, .0721923153607337],
                           [.01933081871559185, .1191947797946259, .9505321522496607]])
PROPHOTO_TO_SRGB = (np.linalg.inv(_SRGB_TO_XYZ65) @ cc.BRADFORD_D50_TO_D65 @ cc.PROPHOTO_TO_XYZ_D50).astype(np.float32)
SRGB_TO_PROPHOTO = np.linalg.inv(PROPHOTO_TO_SRGB.astype(np.float64)).astype(np.float32)
# Relative luminance of ProPhoto primaries (Y row of ProPhoto->XYZ D50); white sums to 1.
W_PRO = cc.PROPHOTO_TO_XYZ_D50[1].astype(np.float32)


def decode_raw(path, long_edge=1024):
    import rawpy
    with rawpy.imread(str(path)) as r:
        a = r.postprocess(output_bps=16, output_color=rawpy.ColorSpace.ProPhoto, no_auto_bright=True, gamma=(1, 1))
    x = a.astype(np.float32) / 65535
    s = long_edge / max(x.shape[:2])
    return zoom(gf(x, (.5 / s, .5 / s, 0)), (s, s, 1), order=1).astype(np.float32)


# ------------------------------------------------------------------ layer 1 operation T (OKLab)

def op_acm(q, hue=0.0, sat=0.0, light=0.0):
    """ACM P0: L' = L e^u / (1 - L + L e^u) (for 0<L<1), C' = C e^{.55u}, h' = h + 30deg u."""
    Lc = np.clip(q[..., 0], 1e-6, 1 - 1e-6)
    e = np.exp(light)
    L2 = np.where((q[..., 0] > 0) & (q[..., 0] < 1), Lc * e / (1 - Lc + Lc * e), q[..., 0])
    k = np.exp(.55 * sat); t = np.deg2rad(30 * hue); c, s = np.cos(t), np.sin(t)
    a, b = q[..., 1], q[..., 2]
    return np.stack([L2, k * (a * c - b * s), k * (a * s + b * c)], -1).astype(np.float32)


def op_r67(x, q, gain=3.0):
    """R67's strong lightness plus as a displacement: x + gain (rgb(lab + .08 L) - x)."""
    return x + gain * (cc.oklab_to_prophoto(q + np.array([.08, 0, 0], np.float32)) - x)


def target_rgb(x, op):
    q = cc.prophoto_to_oklab(x)
    if op[0] == 'r67':
        return op_r67(x, q, op[1])
    return cc.oklab_to_prophoto(op_acm(q, **op[1]))


def is_noop(op):
    return op[0] == 'acm' and all(v == 0 for v in op[1].values())

# ------------------------------------------------------------------ pipeline


def run(x, name, op, spot=None):
    """Returns dict with the direct (membership-only) and mixed results in ProPhoto, plus layers."""
    if is_noop(op):
        return dict(direct=x, mixed=x, ok=True)
    r = L.layer1_range(x, name, to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto, spot=spot)
    T = target_rgb(x, op)
    d = T - x
    direct = x + r.ml[..., None] * d
    try:
        mx = L.layer2_mixing(x, r)
    except ValueError:
        return dict(direct=direct, mixed=direct, ok=False, range=r)
    TF = target_rgb(mx.F.astype(np.float32), op)
    target = x + mx.alpha[..., None] * (TF - mx.F)
    gate = mx.gate * mx.hg * mx.tg * mx.local
    mixed = direct + gate[..., None] * (target - direct)
    return dict(direct=direct.astype(np.float32), mixed=mixed.astype(np.float32), ok=True, range=r, mixing=mx, gate=gate)


def to_display(v):
    """Layer 4 at the very end: ProPhoto -> linear sRGB -> radial -> 8-bit sRGB (for viewing only)."""
    from experiment import W, render  # R67 deps on sys.path via layers
    s = (v @ PROPHOTO_TO_SRGB.T).astype(np.float32)
    return np.concatenate([render(s[i:i + 96]) for i in range(0, s.shape[0], 96)])
