"""Reference Film Grain implementation (V3: 粒子モデル)。

設計は docs/film-grain-design.md。Poisson 配置の柔らかい円盤の重なり (Boolean モデル) を
セルごとのハッシュ乱数で生成し、EV 空間で乗算する。全て float32 のベクトル演算で、画素のループは持たない。
"""

from __future__ import annotations

import math

import numpy as np


_F32 = np.float32
_U32 = np.uint32

_LUMA = (0.2880402, 0.7118741, 0.0000857)
_MID_GREY = 0.18
_EV_AMP = 0.208
_D_MIN = 0.6
_NMAX = 32
_QUAD_N = 256
_SALT_MONO = 0xA53A9D1B
_SALT_FINE = _SALT_MONO ^ 0x5BD1E995
_EDGE = 0.5
_SALT_LAYER = (0x27D4EB2F, 0x165667B1, 0x9E3779B1)
_LAYER_SCALE = (1.3, 1.2, 1.6)
_LUMA_MAX = 1.0e6
_U_MAX = 0.99999994  # u01 が 1.0 に丸まらないようにする上限 (float32 の 1 未満の最大値)
_ROWS_PER_CHUNK_PIXELS = 1 << 20


def _grain_seed(seed: int, height: int, width: int) -> int:
    seed = int(seed) & 0xFFFFFFFF
    if seed == 0:
        seed = 0x6D2B79F5
    seed ^= (height * 73856093) & 0xFFFFFFFF
    seed ^= (width * 19349663) & 0xFFFFFFFF
    return seed & 0xFFFFFFFF


def _mix(v):
    v = v ^ (v >> _U32(16))
    v = v * _U32(0x7FEB352D)
    v = v ^ (v >> _U32(15))
    v = v * _U32(0x846CA68B)
    v = v ^ (v >> _U32(16))
    return v


def _u01(h):
    u = (h & _U32(0xFFFFFF)).astype(_F32) * _F32(1.0 / 16777216.0) + _F32(0.5 / 16777216.0)
    return np.minimum(u, _F32(_U_MAX))


def _smoothstep01(x):
    t = np.clip(x, _F32(0.0), _F32(1.0))
    return t * t * (_F32(3.0) - _F32(2.0) * t)


def _disk_moments(r: float, w: float):
    """柔らかい円盤 p(d)=clamp((r-d)/w+0.5,0,1) の ∫p, ∫p^2。"""
    if r >= w / 2:
        a1 = math.pi * (r * r + w * w / 12)
        a2 = math.pi * (r - w / 2) ** 2 + 2 * math.pi * w * ((r + w / 2) / 3 - w / 4)
    else:
        b = r + w / 2
        a1 = math.pi * b ** 3 / (3 * w)
        a2 = math.pi * b ** 4 / (6 * w * w)
    return a1, a2


def _field_constants(rbar: float, q: float, alpha: float, w: float):
    """場ごとの定数 (rho, c, k_mu)。ホストで 1 回計算する。"""
    s1 = 0.0
    s2 = 0.0
    for i in range(_QUAD_N):
        r = rbar * math.exp(q * (2.0 * ((i + 0.5) / _QUAD_N) - 1.0))
        a1, a2 = _disk_moments(r, w)
        s1 += a1
        s2 += a2
    a1m = s1 / _QUAD_N
    a2m = s2 / _QUAD_N
    rho = alpha * a2m / a1m
    c = rbar * math.exp(q) + w / 2
    k_mu = c * c / (alpha * a1m)
    return _F32(rho), _F32(c), _F32(k_mu)


def _boolean_field(us, px, py, rbar, q, alpha, w, salt, seed_eff):
    """正規化した粒子場 B (平均 0, 分散 1)。us, px, py は (h, w) の float32。"""
    rho, c, k_mu = _field_constants(rbar, q, alpha, w)
    rbar32, q32, alpha32, w32 = _F32(rbar), _F32(q), _F32(alpha), _F32(w)
    base = _U32((seed_eff ^ salt) & 0xFFFFFFFF)

    mu = -np.log1p(-us) * k_mu
    cx0 = np.floor(px / c).astype(np.int64)
    cy0 = np.floor(py / c).astype(np.int64)
    prod = np.ones(us.shape, dtype=_F32)
    exp_mu = np.exp(-mu)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = cx0 + dx
            cy = cy0 + dy
            hc = _mix(
                base
                ^ (cx.astype(_U32) * _U32(0x8DA6B343))
                ^ (cy.astype(_U32) * _U32(0xD8163841))
            )
            u_cell = _u01(hc)
            # Poisson の逆関数 (U を固定すると mu の増加で n は単調に増える)
            p = exp_mu.copy()
            f = p.copy()
            n = np.zeros(us.shape, dtype=np.int32)
            for k in range(1, _NMAX + 1):
                more = u_cell > f
                if not more.any():
                    break
                n += more
                p = p * (mu / _F32(k))
                f = f + p
            max_n = int(n.max()) if n.size else 0
            gx_base = cx.astype(_F32)
            gy_base = cy.astype(_F32)
            for k in range(max_n):
                hk = _mix(hc ^ _U32(((k + 1) * 0x9E3779B9) & 0xFFFFFFFF))
                h2 = _mix(hk ^ _U32(0x85EBCA6B))
                h3 = _mix(h2 ^ _U32(0xC2B2AE35))
                gx = (gx_base + _u01(hk)) * c
                gy = (gy_base + _u01(h2)) * c
                r = rbar32 * np.exp(q32 * (_F32(2.0) * _u01(h3) - _F32(1.0)))
                d = np.sqrt((px - gx) ** 2 + (py - gy) ** 2)
                cover = np.clip((r - d) / w32 + _F32(0.5), _F32(0.0), _F32(1.0))
                prod = np.where(n > k, prod * (_F32(1.0) - alpha32 * cover), prod)

    g = _F32(1.0) - prod
    omu = _F32(1.0) - us
    sigma = omu * np.sqrt(np.maximum(np.exp(-rho * np.log1p(-us)) - _F32(1.0), _F32(1.0e-12)))
    return (g - us) / sigma


def _grain_chunk(rgb, y0, amount, grain_size, rough, shadow, highlight, color, seed_eff):
    h, wd = rgb.shape[:2]
    safe = np.nan_to_num(rgb, nan=0.0, posinf=_LUMA_MAX, neginf=0.0)
    safe = np.maximum(safe, _F32(0.0))
    y = safe[..., 0] * _F32(_LUMA[0]) + safe[..., 1] * _F32(_LUMA[1]) + safe[..., 2] * _F32(_LUMA[2])
    y = np.clip(y, _F32(1.0e-6), _F32(_LUMA_MAX))
    ev = np.log2(y / _F32(_MID_GREY))

    d = max(float(grain_size), 1.0e-3)
    atten = min(1.0, d / _D_MIN)
    d = max(d, _D_MIN)
    rbar = d / 2
    q = 0.2 + 0.7 * rough
    alpha = 0.45 + 0.40 * rough
    beta = 0.60 + 0.20 * rough
    rs = 0.12 + 0.20 * rough
    rh = 0.06 + 0.12 * rough

    t = _F32(2.0) / (_F32(1.0) + np.exp2(_F32(-0.6) * (ev - _F32(0.5)))) - _F32(1.0)
    us = _F32(0.4) + t * np.where(t < 0, _F32(rs), _F32(rh))
    us = np.clip(us, _F32(1.0e-4), _F32(1.0 - 1.0e-4))
    s = _F32(1.0) + _F32(1.5 * (shadow / 100.0)) * _smoothstep01(-ev / _F32(6.0))
    hf = 0.2 + 0.9 * (highlight / 100.0)
    hh = _F32(1.0) - _F32(1.0 - hf) * _smoothstep01((ev - _F32(0.5)) / _F32(3.5))
    amp = _F32((amount / 100.0) * _EV_AMP * atten) * s * hh

    px = np.broadcast_to((np.arange(wd, dtype=_F32) + _F32(0.5))[np.newaxis, :], (h, wd))
    py = np.broadcast_to((np.arange(y0, y0 + h, dtype=_F32) + _F32(0.5))[:, np.newaxis], (h, wd))

    rbar_fine = max(0.35 * rbar, _D_MIN / 2)
    mono = _F32(math.sqrt(1.0 - beta * beta)) * _boolean_field(
        us, px, py, rbar, q, alpha, _EDGE, _SALT_MONO, seed_eff
    ) + _F32(beta) * _boolean_field(us, px, py, rbar_fine, q, alpha, _EDGE, _SALT_FINE, seed_eff)

    gain_ev = np.empty(rgb.shape, dtype=_F32)
    if color > 0.0:
        cg = color / 100.0
        k = np.clip(_F32(cg) * (_F32(1.0) + _F32(1.5) * _smoothstep01(-ev / _F32(6.0))), _F32(0.0), _F32(1.0))
        mono_w = np.sqrt(_F32(1.0) - k * k) * mono
        for c in range(3):
            rl = _LAYER_SCALE[c] * rbar
            layer = _boolean_field(us, px, py, rl, q, alpha, 0.5 + 0.3 * rl, _SALT_LAYER[c], seed_eff)
            gain_ev[..., c] = amp * (mono_w + k * layer)
    else:
        gain_ev[...] = (amp * mono)[..., np.newaxis]
    return gain_ev


def apply_film_grain(
    image: np.ndarray,
    amount: float = 0.0,
    grain_size: float = 2.0,
    roughness: float = 50.0,
    shadow: float = 60.0,
    highlight: float = 30.0,
    color: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """
    Film grain V3 (粒子モデル)。

    粒は Boolean モデルの粒子場で、EV 空間で乗算する。負値を作らず、黒は黒のまま、
    線形の平均を保ち、HDR(>1) でも粒が消えない。
    """
    amount = float(np.clip(amount, 0.0, 100.0))
    if amount <= 0.0:
        return image if getattr(image, "dtype", None) == np.float32 else np.asarray(image, dtype=np.float32)

    src = np.asarray(image, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] < 3:
        return src

    height, width = src.shape[:2]
    out = src.copy()
    rough = float(np.clip(roughness, 0.0, 100.0)) / 100.0
    shadow = float(np.clip(shadow, 0.0, 100.0))
    highlight = float(np.clip(highlight, 0.0, 100.0))
    color = float(np.clip(color, 0.0, 100.0))
    seed_eff = _grain_seed(seed, height, width)

    rows = max(1, _ROWS_PER_CHUNK_PIXELS // max(1, width))
    for y0 in range(0, height, rows):
        y1 = min(height, y0 + rows)
        rgb = src[y0:y1, :, :3]
        gain_ev = _grain_chunk(rgb, y0, amount, grain_size, rough, shadow, highlight, color, seed_eff)
        out[y0:y1, :, :3] = rgb * np.exp2(gain_ev)
    return out


__all__ = ["apply_film_grain"]
