"""Python-facing OPF (Optical Preset Filter) backend adapter.

Metal 実装(effect_backends/_opf_metal)がビルドされていればそちらを、
無ければ opf_reference の numpy/cv2 実装を使う。coating_adapter と同じ形。
"""

from __future__ import annotations

import numpy as np

from .backend_utils import BackendSelector, BackendStatus, optional_backend
from . import opf_reference


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_opf_metal")

_SELECTOR = BackendSelector(
    "opf",
    globals(),
    env="PLATYPUS_OPF_BACKEND",
    metal_strict_env="PLATYPUS_OPF_METAL_STRICT",
    metal_name="effect_backends._opf_metal",
    reference_name="effect_backends.opf_reference",
    metal_disabled_values={"reference", "python", "opencv", "off", "0", "false", "no"},
    metal_forced_values={"metal"},
)


def presets():
    return opf_reference.PRESETS


def theta_control_points():
    return opf_reference.THETA_CONTROL_POINTS


def native_available() -> bool:
    return _SELECTOR.native_available()


def _backend_preference() -> str:
    return _SELECTOR.preference()


def _metal_backend_enabled() -> bool:
    return _SELECTOR.metal_enabled()


def _metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def _metal_device_available() -> bool:
    return _SELECTOR.metal_device_available()


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def diffusion_amount(preset_name: str, diffusion_scale: float = 1.0) -> float:
    return opf_reference.diffusion_amount(preset_name, diffusion_scale)


def apply_preset(
    image: np.ndarray,
    preset_name: str,
    strength: float = 1.0,
    diffusion: float = 1.0,
    highlight_gain: float = 1.0,
    angle_shift: float = 1.0,
    geometry=None,
    resolution_scale: float = 1.0,
) -> np.ndarray:
    """OPF を適用する。

    geometry = (center_x, center_y, radius_scale, focal_35mm) か None。
    None のときは像高変調が無効になり、中心の 3x3 を全面に当てる
    (＝普通のカラーグレード / 3D LUT と等価な退化ケース)。
    """
    if preset_name not in opf_reference.PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")

    if _metal_backend is not None and _metal_backend_enabled() and _metal_device_available():
        try:
            preset = opf_reference.PRESETS[preset_name]
            image32 = np.ascontiguousarray(image, dtype=np.float32)
            matrices = np.ascontiguousarray(
                opf_reference.blend_identity(preset["matrices"], strength), dtype=np.float32
            )
            cx, cy, radius_scale, focal = (
                (0.0, 0.0, 0.0, 0.0) if geometry is None else tuple(float(v) for v in geometry)
            )
            return _metal_backend.apply_opf(
                image32,
                matrices,
                np.ascontiguousarray(opf_reference.THETA_CONTROL_POINTS, dtype=np.float32),
                float(opf_reference.diffusion_amount(preset_name, diffusion)),
                float(highlight_gain),
                float(angle_shift),
                cx, cy, radius_scale, focal,
                float(resolution_scale),
            )
        except Exception:
            if _metal_strict():
                raise

    return opf_reference.apply_preset(
        image,
        preset_name,
        strength=strength,
        diffusion=diffusion,
        highlight_gain=highlight_gain,
        angle_shift=angle_shift,
        geometry=geometry,
        resolution_scale=resolution_scale,
    )


__all__ = [
    "apply_preset",
    "backend_status",
    "diffusion_amount",
    "native_available",
    "presets",
    "theta_control_points",
]
