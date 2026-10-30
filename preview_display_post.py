"""プレビュー表示後段 (out-of-range 表示 / zero-wrap / clip / ヒストグラム用画像) の高速化。

Kivy 非依存。HDR の階調を守るため float32 のまま扱い、量子化はしない。
"""
import dataclasses
import logging
import os

import cv2
import numpy as np

import config
from cores import core, hue_clip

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


def _prepare_display_frame_legacy(img, param, *, crop_editing, overexposure, underexposure, hist_decimation,
                                  display_colourspace="sRGB"):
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
    if hue_preserving_clip_enabled():
        draw = hue_preserving_clip01(draw, display_colourspace)
    else:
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


def hue_preserving_clip_enabled():
    """config の display_hue_preserving_clip (既定 True) を返す。

    config 未初期化 (ヘッドレスのテストなど) のときは従来の clip に揃えるため False。
    """
    try:
        return bool(config.get_config('display_hue_preserving_clip'))
    except Exception:
        return False


_SRGB_RGB_TO_XYZ = np.array([[0.4123907993, 0.3575843394, 0.1804807884],
                             [0.2126390059, 0.7151686788, 0.0721923154],
                             [0.0193308187, 0.1191947798, 0.9505321522]], dtype=np.float64)

# 直近の hue_preserving_clip01 の画素数統計 (診断・テスト用)。cores.hue_clip と同じ dict。
last_stats = hue_clip.last_stats

# 表示色空間ごとの D65 順応済み RGB→XYZ 行列のキャッシュ。
_MATRIX_CACHE = {}


def _display_matrix(colourspace):
    """表示色空間自身の RGB→XYZ を Bradford で D65 に順応させた行列。取得失敗時は sRGB(Rec.709)。"""
    key = str(colourspace)
    m = _MATRIX_CACHE.get(key)
    if m is None:
        try:
            from effect_backends import colour_functions_reference as ref
            cs = ref.RGB_COLOURSPACES[key]
            m = hue_clip.adapt_rgb_to_xyz_to_d65(cs.RGB_to_XYZ_matrix, cs.whitepoint)
        except Exception:
            logging.debug("display matrix lookup failed for %s; use sRGB", key, exc_info=True)
            m = _SRGB_RGB_TO_XYZ
        _MATRIX_CACHE[key] = m
    return m



def hue_preserving_clip01(img, colourspace="sRGB"):
    """色相と輝度を保つ [0,1] クリップ。入力 (表示色空間でエンコード済みの値) は変更せず新しい float32 配列を返す。

    チャンネルごとの clip は 1 を超えたチャンネルだけ頭打ちになり色相がずれる(橙→黄)。
    最大チャンネルが 1 を超える画素だけを、表示色空間の CCTF で線形光に戻し、
    線形光の輝度 Y (その色空間自身の RGB→XYZ の Y 行) と OKLab の色相を保ったまま
    最大チャンネル = 1 になるまで無彩色側へ寄せて再エンコードする。Y >= 1 なら白。
    範囲内の画素は clip01 とビット一致 (NaN は 0)。3ch 以外は clip01 にフォールバックする。
    """
    if not (isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3 and img.size > 0):
        return clip01(img)
    img = np.ascontiguousarray(img)
    out = clip01(img)
    if img.dtype != np.float32:
        return out
    # NaN は max が NaN になり比較が False なので対象外。
    hue_clip.reset_stats()
    flat = img.reshape(-1, 3)
    mask = np.empty(flat.shape[0], dtype=np.uint8)
    hue_clip._over_range_mask_kernel(flat, mask)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    sub = flat[idx]                                # (N, 3) float32
    ok = np.isfinite(sub).all(axis=1)              # inf を含む画素は clip01 の結果 (1) のまま
    if not ok.all():
        idx = idx[ok]
        sub = sub[ok]
        if idx.size == 0:
            return out

    # 表示色空間の CCTF で線形光に戻し、共有コア (cores/hue_clip.py) で寄せてから再エンコードする。
    from effect_backends import colour_functions_adapter as cf
    lin = cf.decode_display_output(np.maximum(sub, 0.0), colourspace).astype(np.float64, copy=False)
    lin = hue_clip.clip_rows(lin, _display_matrix(colourspace))
    enc = cf.encode_display_output(lin, colourspace)
    enc = np.clip(enc, 0.0, 1.0).astype(np.float32, copy=False)

    out.reshape(-1, 3)[idx] = enc
    return out


@dataclasses.dataclass
class DisplayFrame:
    img_draw: np.ndarray        # 表示用 (clip 済み, zero-wrap 済み)
    hist_src: "np.ndarray | None"   # ヒストグラム用 (zero-wrap 済み・未 clip・間引き済み, C-contiguous)
    exclude_count: int


def prepare_display_frame(img, param, *, crop_editing, overexposure, underexposure, hist_decimation,
                          display_colourspace="sRGB"):
    """表示用画像とヒストグラム用画像を作る。img は変更しない。"""
    if not fast_path_enabled():
        return _prepare_display_frame_legacy(
            img, param, crop_editing=crop_editing, overexposure=overexposure,
            underexposure=underexposure, hist_decimation=hist_decimation,
            display_colourspace=display_colourspace,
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
    # out-of-range の警告色 (黒 / 青) は [0,1] 内なので、どちらの clip でも変わらない。
    if hue_preserving_clip_enabled():
        def clip(x):
            return hue_preserving_clip01(x, display_colourspace)
    else:
        clip = clip01
    if layout.apply and layout.mask is not None:
        draw = clip(src * layout.mask[..., np.newaxis])
    else:
        draw = clip(src)
        if layout.apply:
            core.zero_outside_rect_inplace(draw, layout.rect)

    return DisplayFrame(draw, hist, exclude_count)
