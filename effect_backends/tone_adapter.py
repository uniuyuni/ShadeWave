"""Python-facing Tone backend adapter.

Tone は ev 空間のリファレンス実装(tone_reference)のみ。ネイティブ実装は廃止した。
backend_status() / native_*() は他アダプタと同じ呼び出し面を保つために残してある。
"""

from __future__ import annotations

from .backend_utils import BackendSelector, BackendStatus
from . import tone_reference
from .tone_reference import estimate_white_point


_SELECTOR = BackendSelector(
    "tone",
    globals(),
    reference_name="effect_backends.tone_reference",
    fallback_import_detail=False,
)


def native_available() -> bool:
    return False


def native_enabled() -> bool:
    return False


def backend_status() -> BackendStatus:
    return _SELECTOR.status()


def adjust_tone(
    img,
    highlights=0,
    shadows=0,
    midtone=0,
    white_level=0,
    black_level=0,
    disp_scale=1.0,
    resolution_scale=1.0,
    white_point=None,
):
    return tone_reference.adjust_tone(
        img,
        highlights,
        shadows,
        midtone,
        white_level,
        black_level,
        disp_scale,
        resolution_scale,
        white_point=white_point,
    )


__all__ = [
    "BackendStatus",
    "backend_status",
    "native_available",
    "native_enabled",
    "adjust_tone",
    "estimate_white_point",
]
