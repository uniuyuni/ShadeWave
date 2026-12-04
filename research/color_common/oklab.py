"""ProPhoto RGB (linear, D50) <-> OKLab, and the no-op / non-finite contract.

Path: ProPhoto linear D50 -> XYZ D50 -> Bradford -> XYZ D65 -> OKLab (signed cbrt).
Values below 0 or above 1 are kept; nothing is clipped. Arrays are (..., 3) float32.
The 3x3 matrices of the application (cores/color.py) are reused by value so that
research results stay comparable with the current pipeline.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# Same values as cores/color.py ("ProPhoto RGB" rgb_to_xyz, d50_to_d65).
PROPHOTO_TO_XYZ_D50 = np.array([
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
], dtype=np.float64)
BRADFORD_D50_TO_D65 = np.array([
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098],
], dtype=np.float64)
# Ottosson's OKLab, XYZ (D65) based.
OKLAB_M1 = np.array([
    [0.8189330101, 0.3618667424, -0.1288597137],
    [0.0329845436, 0.9293118715, 0.0361456387],
    [0.0482003018, 0.2643662691, 0.6338517070],
], dtype=np.float64)
OKLAB_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float64)

_FWD = OKLAB_M1 @ BRADFORD_D50_TO_D65 @ PROPHOTO_TO_XYZ_D50   # ProPhoto -> LMS
_INV = np.linalg.inv(_FWD)                                     # LMS -> ProPhoto
_M2_INV = np.linalg.inv(OKLAB_M2)
_FWD32, _INV32 = _FWD.astype(np.float32), _INV.astype(np.float32)
_M2_32, _M2_INV32 = OKLAB_M2.astype(np.float32), _M2_INV.astype(np.float32)


def _as_f32(x) -> np.ndarray:
    x = np.asarray(x)
    if x.shape[-1:] != (3,):
        raise ValueError(f"expected (..., 3), got {x.shape}")
    return x.astype(np.float32, copy=False)


def prophoto_to_oklab(x) -> np.ndarray:
    """Scene-linear ProPhoto D50 -> OKLab (L, a, b). Signed cube root, no clipping."""
    lms = _as_f32(x) @ _FWD32.T
    return (np.cbrt(lms) @ _M2_32.T).astype(np.float32, copy=False)


def oklab_to_prophoto(q) -> np.ndarray:
    """Exact algebraic inverse of :func:`prophoto_to_oklab`."""
    lms_ = _as_f32(q) @ _M2_INV32.T
    return ((lms_ * lms_ * lms_) @ _INV32.T).astype(np.float32, copy=False)


def oklab_to_lch(q) -> np.ndarray:
    """(L, a, b) -> (L, C, h) with h in radians [-pi, pi]. h is meaningless when C ~ 0."""
    q = _as_f32(q)
    c = np.hypot(q[..., 1], q[..., 2])
    h = np.arctan2(q[..., 2], q[..., 1])
    return np.stack((q[..., 0], c, h), -1).astype(np.float32, copy=False)


def lch_to_oklab(p) -> np.ndarray:
    p = _as_f32(p)
    return np.stack((p[..., 0], p[..., 1] * np.cos(p[..., 2]), p[..., 1] * np.sin(p[..., 2])),
                    -1).astype(np.float32, copy=False)


def finite_pixels(x) -> np.ndarray:
    """Boolean (...,) mask: True where all three channels are finite."""
    return np.isfinite(np.asarray(x)).all(-1)


def apply_oklab_edit(x, edit: Callable[[np.ndarray], np.ndarray], *, enabled: bool = True,
                     amount: float = 1.0) -> np.ndarray:
    """Run ``edit`` (OKLab -> OKLab) on ProPhoto linear ``x`` under the research contract.

    * disabled or amount == 0: returns ``x`` itself, with no conversion round trip
      (bit-exact no-op, the OFF state of every research effect).
    * Pixels with a non-finite channel bypass the edit and are returned unchanged.
    * ``amount`` blends the edit in OKLab: q + amount * (edit(q) - q).
    * No clipping of the result; output-gamut handling is a separate stage.
    """
    if not enabled or amount == 0:
        return x
    x32 = _as_f32(x)
    ok = finite_pixels(x32)
    q = prophoto_to_oklab(np.where(ok[..., None], x32, 0))
    e = np.asarray(edit(q), dtype=np.float32)
    if e.shape != q.shape:
        raise ValueError("edit must return an array of the same shape")
    y = oklab_to_prophoto(q + np.float32(amount) * (e - q))
    return np.where(ok[..., None], y, x32)
