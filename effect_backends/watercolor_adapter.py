"""Watercolor (水彩画調) の Python 側アダプタ。

定数・式の正本は cores/watercolor.py (numba / OpenCV の CPU 実装)。ここではバックエンド選択だけを行う。
    既定 (auto) : Metal が使えれば、表示段 S1 + S2 (make_view / compose。面を塗る・顔料・手描きの線・小筆の描き足し・紙の色まで)
                  を丸ごと Metal で行う。大きな画 (書き出し) はタイルに分けて描く。S0 (mean shift) と S3 (元の画との混ぜ) は CPU のまま
    cpu         : CPU (numba / OpenCV) 実装だけ (答え合わせ用)
    metal       : Metal (使えなければ CPU)
Metal が無い / 失敗した場合は CPU へフォールバックする (PLATYPUS_WATERCOLOR_METAL_STRICT=1 のときは例外を投げる)。
環境変数 PLATYPUS_WATERCOLOR_BACKEND (auto / metal / cpu) で切り替える。
"""

from __future__ import annotations

from .backend_utils import BackendSelector, BackendStatus, optional_backend


_metal_backend, _METAL_IMPORT_ERROR = optional_backend(__package__, "_watercolor_metal")

_SELECTOR = BackendSelector(
    "watercolor",
    globals(),
    env="PLATYPUS_WATERCOLOR_BACKEND",
    metal_strict_env="PLATYPUS_WATERCOLOR_METAL_STRICT",
    metal_name="effect_backends._watercolor_metal",
    reference_name="cores.watercolor (numba / OpenCV)",
    metal_enabled_values=None,
    metal_disabled_values={"reference", "python", "numba", "cpu", "off", "0", "false", "no"},
    metal_forced_values={"metal", "gpu"},
    available_requires_device=True,
    reference_requested_detail=True,
    fallback_import_detail=False,
)


def metal_ready() -> bool:
    return _SELECTOR.metal_ready()


def metal_strict() -> bool:
    return _SELECTOR.metal_strict()


def metal_module():
    """使える Metal の拡張モジュール。使えない (無い・cpu 指定・デバイス無し) なら None。"""
    return _metal_backend if metal_ready() else None


def backend_status() -> BackendStatus:
    return _SELECTOR.status()
