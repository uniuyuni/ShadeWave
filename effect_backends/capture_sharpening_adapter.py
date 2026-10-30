"""Capture Sharpening の Python 側アダプタ。

定数・式の正本は cores/capture_sharpening.py。ここでは Gaussian 重み表の生成と
バックエンド選択だけを行う。Metal が使えない / 失敗した場合は Numba 版へフォールバックする
（PLATYPUS_CAPTURE_SHARPENING_METAL_STRICT=1 のときは例外を投げる）。
"""

from __future__ import annotations

import cv2
import numpy as np

from cores import capture_sharpening as _ref

from .backend_utils import BackendSelector, BackendStatus, optional_backend


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_capture_sharpening_metal")

_SELECTOR = BackendSelector(
    "capture_sharpening",
    globals(),
    env="PLATYPUS_CAPTURE_SHARPENING_BACKEND",
    metal_strict_env="PLATYPUS_CAPTURE_SHARPENING_METAL_STRICT",
    metal_name="effect_backends._capture_sharpening_metal",
    reference_name="cores.capture_sharpening",
    metal_enabled_values=None,
    metal_disabled_values={"reference", "python", "numba", "cpu", "off", "0", "false", "no"},
    metal_forced_values={"metal", "gpu"},
    available_requires_device=True,
    reference_requested_detail=True,
    fallback_import_detail=False,
)


def native_available() -> bool:
    return _SELECTOR.native_available()


def native_enabled() -> bool:
    return _SELECTOR.metal_ready()


def _metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def _metal_compatible(rgb) -> bool:
    return rgb.dtype == np.float32 and rgb.ndim == 3 and rgb.shape[-1] == 3


_KERNELS = {}


def _gauss_kernel(sigma: float) -> np.ndarray:
    # cv2.GaussianBlur(ksize=(0,0)) が float32 で使うサイズと同じ重み表
    k = _KERNELS.get(sigma)
    if k is None:
        ksize = int(round(sigma * 4 * 2 + 1)) | 1
        k = cv2.getGaussianKernel(ksize, sigma, cv2.CV_32F).ravel().astype(np.float32)
        _KERNELS[sigma] = k
    return k


def capture_sharpen(rgb, amount):
    if amount is None or amount <= 0:
        return rgb
    arr = np.asarray(rgb)
    if native_enabled() and _metal_compatible(arr):
        try:
            return _metal_backend.capture_sharpen(
                np.ascontiguousarray(arr, dtype=np.float32),
                np.asarray(_ref.LUMA, dtype=np.float32),
                float(_ref.EPS),
                _gauss_kernel(_ref.SIGMA_FINE),
                _gauss_kernel(_ref.SIGMA_COARSE),
                float(amount / _ref.HALO_LIMIT),
                float(_ref.HALO_LIMIT),
            )
        except Exception:
            if _metal_strict():
                raise
    return _ref.capture_sharpen_numba(rgb, amount)


__all__ = [
    "BackendStatus",
    "backend_status",
    "native_available",
    "native_enabled",
    "capture_sharpen",
]
