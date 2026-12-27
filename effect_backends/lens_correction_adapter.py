"""Python-facing lens correction adapter.

実行は Metal カーネルだけ。使えない環境は呼び出し側 (cores/lens_correction.py) が lensfunpy + cv2 の経路にする。
"""

from __future__ import annotations

import numpy as np

from .backend_utils import BackendSelector, BackendStatus, optional_backend
from .lens_correction_reference import LensPlan


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_lens_correction_metal")

_SELECTOR = BackendSelector(
    "lens_correction",
    globals(),
    env="PLATYPUS_LENS_CORRECTION_BACKEND",
    metal_strict_env="PLATYPUS_LENS_CORRECTION_METAL_STRICT",
    metal_name="effect_backends._lens_correction_metal",
    reference_name="lensfunpy + cv2",
    metal_enabled_values=None,
    metal_disabled_values={"reference", "python", "opencv", "off", "0", "false", "no"},
    metal_forced_values={"metal", "gpu"},
    available_requires_device=True,
    reference_requested_detail=True,
    fallback_import_detail=False,
)


def native_enabled() -> bool:
    return _SELECTOR.metal_ready()


def metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def apply(image: np.ndarray, plan: LensPlan, *, vignetting: bool, subpixel: bool, geometry: bool) -> np.ndarray:
    """補正した float32 の画像を新しい配列で返す。係数が無い補正は指定しても何もしない。"""
    return _metal_backend.apply(
        np.ascontiguousarray(image, dtype=np.float32),
        plan.ns,
        1.0 / plan.scale,
        plan.cx,
        plan.cy,
        plan.vig_r2_scale,
        plan.dist_model,
        plan.dist,
        plan.tca_model,
        plan.tca,
        plan.vig,
        bool(geometry),
        bool(subpixel and plan.tca_model),
        bool(vignetting and plan.has_vig),
    )
