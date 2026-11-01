"""Painterly (絵画化) の Python 側アダプタ。

定数・式の正本は cores/painterly.py (numba の CPU 実装)。ここではバックエンド選択だけを行う。
    既定      : CPU (numba) 実装。rolling guidance filter だけ Metal が使えれば Metal
    cpu/numba : CPU (numba) 実装、rolling guidance filter は OpenCV
    reference : 高速化前の実装 (effect_backends/painterly_reference.py) をそのまま使う
Metal が無い / 失敗した場合は OpenCV の rollingGuidanceFilter へフォールバックする
(PLATYPUS_PAINTERLY_METAL_STRICT=1 のときは例外を投げる)。環境変数 PLATYPUS_PAINTERLY_BACKEND で切り替える。
"""

from __future__ import annotations

import cv2
import numpy as np

from .backend_utils import BackendSelector, BackendStatus, optional_backend


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_painterly_metal")

_SELECTOR = BackendSelector(
    "painterly",
    globals(),
    env="PLATYPUS_PAINTERLY_BACKEND",
    metal_strict_env="PLATYPUS_PAINTERLY_METAL_STRICT",
    metal_name="effect_backends._painterly_metal",
    reference_name="cores.painterly (numba)",
    metal_enabled_values=None,
    metal_disabled_values={"reference", "python", "numba", "cpu", "off", "0", "false", "no"},
    metal_forced_values={"metal", "gpu"},
    available_requires_device=True,
    reference_requested_detail=True,
    fallback_import_detail=False,
)

_REFERENCE_VALUES = frozenset({"reference", "python", "off", "0", "false", "no"})


def native_available() -> bool:
    return _SELECTOR.native_available()


def native_enabled() -> bool:
    return _SELECTOR.metal_ready()


def _metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def use_reference() -> bool:
    """高速化前の実装をそのまま使う指定か。"""
    return _SELECTOR.preference() in _REFERENCE_VALUES


def rolling_guidance(image, sigma_color, sigma_space, iterations):
    """rolling guidance filter (3 チャンネル float32)。Metal が使えれば Metal、無ければ OpenCV。"""
    arr = np.asarray(image)
    if native_enabled() and arr.dtype == np.float32 and arr.ndim == 3 and arr.shape[-1] == 3:
        try:
            # cv2 の d=-1 と同じ窓の半径 (cvRound(1.5 * σs))
            radius = max(1, int(round(float(sigma_space) * 1.5)))
            if radius <= 64:
                return _metal_backend.rolling_guidance(
                    np.ascontiguousarray(arr), float(sigma_color), float(sigma_space), radius, int(iterations))
        except Exception:
            if _metal_strict():
                raise
    return cv2.ximgproc.rollingGuidanceFilter(image, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space,
                                              numOfIter=iterations)


def render_painterly(rgb, abstraction, brush, roughness, **kwargs):
    """既定の入口。reference 指定なら高速化前の実装、そうでなければ cores.painterly (循環 import 回避のため遅延 import)。"""
    if use_reference():
        from . import painterly_reference
        kwargs.pop('cache', None)
        kwargs.pop('input_key', None)
        return painterly_reference.render_painterly(rgb, abstraction, brush, roughness, **kwargs)
    from cores import painterly
    return painterly.render_painterly(rgb, abstraction, brush, roughness, **kwargs)


__all__ = [
    "BackendStatus",
    "backend_status",
    "native_available",
    "native_enabled",
    "render_painterly",
    "rolling_guidance",
]
