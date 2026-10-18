"""プレビュー表示後段 (out-of-range 表示 / zero-wrap / clip / ヒストグラム用画像) の高速化。

Kivy 非依存。HDR の階調を守るため float32 のまま扱い、量子化はしない。
"""
import dataclasses
import logging
import os

import cv2
import numpy as np

from cores import core

# ドラッグ中 (drag_quality フレーム) のみ使う粗いヒストグラム間引き。
# drag_quality フレームはリリース時に必ずフル解像度で描き直されるため、
# 確定後のヒストグラムは従来 (HISTOGRAM_DECIMATION) と同一になる。
HISTOGRAM_DRAG_DECIMATION = 4


def fast_path_enabled():
    # キルスイッチ。0/false で旧処理(mask 乗算の zero-wrap 2 回 + np.clip、ドラッグ中も同じ間引き)に戻す。
    value = os.getenv("PLATYPUS_DISPLAY_POST_FAST", "1")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def histogram_decimation(base, drag_quality):
    if not fast_path_enabled():
        return base
    return max(base, HISTOGRAM_DRAG_DECIMATION) if drag_quality else base


def _prepare_display_frame_legacy(img, param, *, crop_editing, overexposure, underexposure, hist_decimation):
    """旧処理と同じ手順(キルスイッチ用)。"""
    hist = None
    exclude_count = 0
    d = hist_decimation
    if d is not None:
        hist, exclude_count = core.apply_zero_wrap(img, param, crop_editing=crop_editing)
        if d > 1:
            hist = np.ascontiguousarray(hist[::d, ::d])
            exclude_count = exclude_count // (d * d)
    draw = core.apply_out_of_range_exposure(img, overexposure, underexposure)
    draw, _ = core.apply_zero_wrap(draw, param, crop_editing=crop_editing)
    draw = np.clip(draw, 0, 1)
    return DisplayFrame(draw, hist, exclude_count)


def display_post_timing_enabled():
    return os.getenv("PLATYPUS_DISPLAY_POST_TIMING", "0").strip().lower() in {"1", "true", "yes", "on"}


def clip01(img):
    """np.clip(img, 0, 1) と同じ値の新しい配列を返す。

    float32 / C-contiguous は cv2.threshold の 2 段 (TRUNC で上限 1, TOZERO で下限 0) で
    np.clip より速く処理する（有限値ではビット一致）。
    ただし NaN は np.clip では NaN のままだが、この経路では 0 になる（表示上はむしろ安全）。
    """
    if (
        isinstance(img, np.ndarray)
        and img.dtype == np.float32
        and img.flags['C_CONTIGUOUS']
        and img.ndim in (2, 3)
        and img.size > 0
    ):
        try:
            f = img.reshape(img.shape[0], -1)
            _, out = cv2.threshold(f, 1.0, 1.0, cv2.THRESH_TRUNC)
            cv2.threshold(out, 0.0, 0.0, cv2.THRESH_TOZERO, dst=out)
            return out.reshape(img.shape)
        except Exception:
            logging.debug("clip01 cv2 fast path failed; fallback to np.clip", exc_info=True)
    return np.clip(img, 0, 1)


@dataclasses.dataclass
class DisplayFrame:
    img_draw: np.ndarray        # 表示用 (clip 済み, zero-wrap 済み)
    hist_src: "np.ndarray | None"   # ヒストグラム用 (zero-wrap 済み・未 clip・間引き済み, C-contiguous)
    exclude_count: int


def prepare_display_frame(img, param, *, crop_editing, overexposure, underexposure, hist_decimation):
    """表示用画像とヒストグラム用画像を作る。img は変更しない。"""
    if not fast_path_enabled():
        return _prepare_display_frame_legacy(
            img, param, crop_editing=crop_editing, overexposure=overexposure,
            underexposure=underexposure, hist_decimation=hist_decimation,
        )
    layout = core.zero_wrap_layout(int(img.shape[0]), int(img.shape[1]), param, crop_editing)

    hist = None
    exclude_count = 0
    d = hist_decimation
    if d is not None:
        # zero-wrap はヒストグラム用には未 clip の img に対して行い、間引きは zero-wrap 相当の後
        # （レターボックスのジオメトリ(disp_info 基準)を壊さない）。
        src = img[::d, ::d] if d > 1 else img
        if layout.apply and layout.mask is not None:
            hist = np.ascontiguousarray(src * layout.mask[::d, ::d, np.newaxis])
        elif layout.apply:
            hist = np.array(src, copy=True, order='C')
            core.zero_outside_rect_inplace(hist, layout.rect, step=d)
        else:
            hist = np.ascontiguousarray(src)
        exclude_count = layout.zero_count // (d * d)

    # zero-wrap は out-of-range 表示の後 (パッド画素を青く塗らず黒のままにする)。
    src = core.apply_out_of_range_exposure(img, overexposure, underexposure)
    if layout.apply and layout.mask is not None:
        draw = clip01(src * layout.mask[..., np.newaxis])
    else:
        draw = clip01(src)
        if layout.apply:
            core.zero_outside_rect_inplace(draw, layout.rect)

    return DisplayFrame(draw, hist, exclude_count)
