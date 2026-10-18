"""Lens Character の Python 側アダプタ。

画素ごとの演算に加え、ブラー・リサイズ・平均集計も Metal で行う（OpenCV の INTER_AREA /
GaussianBlur / INTER_CUBIC と同じ重み表を再現する）。定数・数式・ブラーの処理計画の正本は
cores/lens_character.py に置き、ここでは複製しない（調整箇所を 1 か所に保つ）。

Metal が使えない / 失敗した場合は参照実装へフォールバックする
（PLATYPUS_LENS_CHARACTER_METAL_STRICT=1 のときは例外を投げる）。
"""

from __future__ import annotations

import numpy as np

from cores import lens_character as _ref
from cores.lens_character import (
    DENS_BETA,
    DENS_HIGH,
    DENS_LOW,
    DENS_MID_GREY,
    DENS_SMAX,
    EPS,
    GLARE_ADD_K,
    GLARE_ALPHA,
    GLARE_GLOBAL_WEIGHT,
    GLARE_SIGMAS,
    GLARE_WEIGHTS,
    GLARE_REMOVE_K,
    GLOW_AMOUNT,
    GLOW_SIGMAS,
    GLOW_WEIGHTS,
    LUMA_W,
    REND_GAIN_NEG,
    REND_GAIN_POS,
    REND_SHADOW_FADE,
    REND_SIGMA_FINE,
    REND_SIGMA_MID,
    REND_SOFTCLIP_D,
    PRESETS,
    _blur_plan,
    _f32,
    _gauss_kernel,
    _glare_low_size,
)

from .backend_utils import BackendSelector, BackendStatus, optional_backend


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_lens_character_metal")

_SELECTOR = BackendSelector(
    "lens_character",
    globals(),
    env="PLATYPUS_LENS_CHARACTER_BACKEND",
    metal_strict_env="PLATYPUS_LENS_CHARACTER_METAL_STRICT",
    metal_name="effect_backends._lens_character_metal",
    reference_name="cores.lens_character",
    metal_enabled_values=None,
    metal_disabled_values={"reference", "python", "off", "0", "false", "no"},
    metal_forced_values={"metal", "gpu"},
    available_requires_device=True,
    reference_requested_detail=True,
    fallback_import_detail=False,
)


def native_available() -> bool:
    return _SELECTOR.native_available()


def _backend_preference() -> str:
    return _SELECTOR.preference()


def native_enabled() -> bool:
    return _SELECTOR.metal_ready()


def _metal_device_available() -> bool:
    return _SELECTOR.metal_device_available()


def _metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def _metal_compatible(rgb) -> bool:
    arr = np.asarray(rgb)
    return arr.ndim == 3 and arr.shape[-1] == 3 and arr.shape[0] > 0 and arr.shape[1] > 0


def _try_metal(rgb) -> bool:
    return native_enabled() and _metal_compatible(rgb)


def apply_glare(rgb, glare):
    rgb = _f32(rgb)
    if glare == 0:
        return rgb.copy()
    if _try_metal(rgb):
        try:
            return _apply_glare_metal(rgb, glare)
        except Exception:
            if _metal_strict():
                raise
    return _ref.apply_glare(rgb, glare)


def _apply_glare_metal(rgb, glare):
    h, w = rgb.shape[:2]
    size = _glare_low_size(h, w)
    lw, lh = size if size else (w, h)
    long_low = max(lw, lh)
    kernels = [_gauss_kernel(si * long_low) for si in GLARE_SIGMAS]
    weights = np.array(GLARE_WEIGHTS, np.float32)
    if glare > 0:
        k = float(np.float32(GLARE_REMOVE_K * glare / 100.0))
    else:
        k = float(np.float32(GLARE_ADD_K * abs(glare) / 100.0))
    # 縮小 -> ガウシアン -> bicubic 拡大 -> エネルギー補正 -> 適用 まで GPU で行う
    return _metal_backend.glare(rgb, glare > 0, k, float(GLARE_ALPHA), size is not None, lw, lh,
                                kernels, weights, float(GLARE_GLOBAL_WEIGHT))


def apply_rendering(rgb, rendering):
    rgb = _f32(rgb)
    if rendering == 0:
        return rgb.copy()
    if _try_metal(rgb):
        try:
            return _apply_rendering_metal(rgb, rendering)
        except Exception:
            if _metal_strict():
                raise
    return _ref.apply_rendering(rgb, rendering)


def _blur_plan_args(w, h, sigma_px):
    """cores の _blur_plan を Metal に渡す形 (mode, sw, sh, kernel) にする。"""
    mode, sw, sh, sigma = _blur_plan(w, h, sigma_px)
    kernel = _gauss_kernel(sigma) if mode else np.zeros(1, np.float32)
    return mode, sw, sh, kernel


def _apply_rendering_metal(rgb, rendering):
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    r = rendering / 100.0
    if r > 0:
        gain = np.float32(REND_GAIN_POS * r)
    else:
        gain = np.float32(-REND_GAIN_NEG * abs(r))
    fine = _blur_plan_args(w, h, REND_SIGMA_FINE * long_side)
    mid = _blur_plan_args(w, h, REND_SIGMA_MID * long_side)
    glow_a, glow_plans, glow_weights = 0.0, None, None
    if r < 0:
        glow_a = float(np.float32(GLOW_AMOUNT * abs(r)))
        glow_plans = [_blur_plan_args(w, h, si * long_side) for si in GLOW_SIGMAS]
        glow_weights = [float(np.float32(wi)) for wi in GLOW_WEIGHTS]
    # log2 輝度 -> ブラー(fine / mid) -> 適用 -> グロー(ブラー x2 + 平均補正 + 混合) まで GPU で行う
    out = _metal_backend.rendering(
        rgb, LUMA_W, float(EPS), fine, mid, float(gain), float(np.float32(REND_SOFTCLIP_D)),
        float(REND_SHADOW_FADE[0]), float(REND_SHADOW_FADE[1]), glow_a, glow_plans, glow_weights)
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_density(rgb, density):
    rgb = _f32(rgb)
    if density == 0:
        return rgb.copy()
    if _try_metal(rgb):
        try:
            d_scaled = np.float32(density / 100.0 * DENS_SMAX)
            return _metal_backend.density(
                rgb, LUMA_W, float(d_scaled), float(DENS_SMAX), float(DENS_BETA),
                float(np.float32(DENS_MID_GREY)), float(DENS_LOW[0]), float(DENS_LOW[1]),
                float(DENS_HIGH[0]), float(DENS_HIGH[1]), float(EPS))
        except Exception:
            if _metal_strict():
                raise
    return _ref.apply_density(rgb, density)


def apply_lens_character(rgb, glare, rendering, density):
    """Glare + Rendering + Density（cores.lens_character.apply_lens_character と同じ順序・意味）。"""
    rgb = _f32(rgb)
    if glare == 0 and rendering == 0 and density == 0:
        return rgb.copy()
    out = rgb
    if glare > 0:
        out = apply_glare(out, glare)
        out = apply_rendering(out, rendering)
    else:
        out = apply_rendering(out, rendering)
        out = apply_glare(out, glare)
    out = apply_density(out, density)
    return np.ascontiguousarray(out, dtype=np.float32)


__all__ = [
    "BackendStatus",
    "PRESETS",
    "backend_status",
    "native_available",
    "native_enabled",
    "apply_glare",
    "apply_rendering",
    "apply_density",
    "apply_lens_character",
]
