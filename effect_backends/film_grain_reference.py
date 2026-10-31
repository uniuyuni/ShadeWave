"""Reference Film Grain implementation."""

from __future__ import annotations

import cv2
import numpy as np


def _grain_noise_layer(height: int, width: int, grain_size: float, rng) -> np.ndarray:
    grain_size = max(0.35, float(grain_size))
    if grain_size <= 0.75:
        noise = rng.standard_normal((height, width)).astype(np.float32)
    else:
        small_h = max(2, int(np.ceil(height / grain_size)))
        small_w = max(2, int(np.ceil(width / grain_size)))
        noise = rng.standard_normal((small_h, small_w)).astype(np.float32)
        noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)

    noise -= float(np.mean(noise))
    std = float(np.std(noise))
    if std > 1e-6:
        noise /= std
    return noise.astype(np.float32, copy=False)


def _grain_seed(seed: int, height: int, width: int) -> int:
    seed = int(seed) & 0xFFFFFFFF
    if seed == 0:
        seed = 0x6D2B79F5
    seed ^= (height * 73856093) & 0xFFFFFFFF
    seed ^= (width * 19349663) & 0xFFFFFFFF
    return seed & 0xFFFFFFFF


# 線形輝度 0.18(中間グレー)を ev=0 とする。
_MID_GREY = 0.18
_LUMA_MAX = 1.0e6
# amount=100 のときの中間調での ΔEV の標準偏差。amount=50, size 1.5, color 0 の中間調帯域
# (輝度 0.15-0.25)で、旧実装(線形加算)の輝度の相対標準偏差 0.072 に一致するよう較正。
_GRAIN_EV_AMP = 0.208
_SHADOW_FACTOR = 0.6       # shadow_gain -> 暗部(EV<0)の強調係数
_HIGHLIGHT_FACTOR = 0.8    # highlight_gain -> 明部(EV>0)の強調係数


def _smoothstep01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _grain_amplitude_ev(rgb, amount, shadow_gain, highlight_gain):
    """画素ごとの ΔEV 標準偏差（mono 層は単位分散なのでそのまま振幅になる）。"""
    safe = np.nan_to_num(rgb, nan=0.0, posinf=_LUMA_MAX, neginf=0.0)
    safe = np.maximum(safe, 0.0)
    y = safe[..., 0] * 0.2126 + safe[..., 1] * 0.7152 + safe[..., 2] * 0.0722
    y = np.clip(y, 1.0e-6, _LUMA_MAX).astype(np.float32, copy=False)
    ev = np.log2(y / np.float32(_MID_GREY))
    bell = 0.55 + 0.45 * np.exp(-0.5 * (ev / 3.0) ** 2)
    shadow_w = _smoothstep01(ev / -6.0)
    highlight_w = _smoothstep01(ev / 4.0)
    response = (
        bell
        * (1.0 + _SHADOW_FACTOR * shadow_gain * shadow_w)
        * (1.0 + _HIGHLIGHT_FACTOR * highlight_gain * highlight_w)
    )
    return ((amount / 100.0) * _GRAIN_EV_AMP * response).astype(np.float32, copy=False)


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
    Film grain V2.

    The grain is deterministic, mostly monochrome and multiplicative in log2
    (EV) space: it never goes negative, never lifts blacks, and stays present in
    HDR values above 1.0.
    """
    amount = float(np.clip(amount, 0.0, 100.0))
    if amount <= 0.0:
        return image if getattr(image, "dtype", None) == np.float32 else np.asarray(image, dtype=np.float32)

    src = np.asarray(image, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] < 3:
        return src

    height, width = src.shape[:2]
    out = src.copy()
    rgb = out[..., :3]

    rough = float(np.clip(roughness, 0.0, 100.0)) / 100.0
    shadow_gain = 0.35 + float(np.clip(shadow, 0.0, 100.0)) / 100.0 * 1.35
    highlight_gain = 0.15 + float(np.clip(highlight, 0.0, 100.0)) / 100.0 * 1.10
    color_gain = float(np.clip(color, 0.0, 100.0)) / 100.0
    base_size = max(0.35, float(grain_size))

    rng = np.random.default_rng(_grain_seed(seed, height, width))
    fine = _grain_noise_layer(height, width, base_size * 0.55, rng)
    mid = _grain_noise_layer(height, width, base_size, rng)
    coarse = _grain_noise_layer(height, width, base_size * 2.35, rng)
    mono = (0.25 + 0.55 * rough) * fine + 0.70 * mid + (0.55 * (1.0 - rough)) * coarse
    mono -= float(np.mean(mono))
    mono_std = float(np.std(mono))
    if mono_std > 1e-6:
        mono /= mono_std

    amp = _grain_amplitude_ev(rgb, amount, shadow_gain, highlight_gain)

    # 乗算グレイン: ΔEV = mono * amp を対数空間で足し、2**ΔEV をゲインとして掛ける。
    # 負値を作らず、暗部で信号を持ち上げず、HDR(>1)でも粒状が消えない。
    gain_ev = mono * amp
    if color_gain > 0.0:
        chroma_u = _grain_noise_layer(height, width, base_size * 1.35, rng)
        chroma_v = _grain_noise_layer(height, width, base_size * 1.75, rng)
        chroma = np.empty((height, width, 3), dtype=np.float32)
        chroma[..., 0] = chroma_u * 0.82 + chroma_v * 0.28
        chroma[..., 1] = chroma_u * -0.45 + chroma_v * 0.42
        chroma[..., 2] = chroma_u * -0.37 + chroma_v * -0.70
        gain_ev = gain_ev[..., np.newaxis] + chroma * (amp * color_gain * 0.42)[..., np.newaxis]
    else:
        gain_ev = gain_ev[..., np.newaxis]

    rgb *= np.exp2(gain_ev.astype(np.float32, copy=False))

    return out


__all__ = ["apply_film_grain"]
