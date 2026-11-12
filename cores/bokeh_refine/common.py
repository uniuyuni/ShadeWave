"""段階をまたいで使う小さな画像・数値ユーティリティ。"""
import math

import cv2
import numpy as np

# ProPhoto の輝度係数
LUMA = (0.2880, 0.7119, 0.0001)

# 実画像では縮退した入力（同心円・平坦・全面白飛びなど）が現れる。解析は例外を出さず、その玉ボケだけ諦める
DEGENERATE_ERRORS = (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def luma3(D):
    """(h, w, 3) の輝度。"""
    return D[..., 0] * np.float32(LUMA[0]) + D[..., 1] * np.float32(LUMA[1]) + D[..., 2] * np.float32(LUMA[2])


def log_floor(y, eps):
    """log(Y + eps)。eps は暗部のノイズで log が暴れないように、ノイズ標準偏差の 2 倍程度にする。"""
    return np.log(np.maximum(y, np.float32(0.0)) + np.float32(eps))


def roi_box(cx, cy, half, shape):
    H, W = shape[:2]
    x0 = max(0, int(math.floor(cx)) - half)
    x1 = min(W, int(math.floor(cx)) + half + 1)
    y0 = max(0, int(math.floor(cy)) - half)
    y1 = min(H, int(math.floor(cy)) + half + 1)
    return y0, y1, x0, x1


def clip_mask(rgb, clip_levels, clip_rel):
    """白飛び（飽和レベルの clip_rel 倍以上）の画素。"""
    m = np.zeros(rgb.shape[:2], bool)
    if clip_levels is None:
        return m
    for c, lv in enumerate(clip_levels):
        if lv is not None:
            m |= rgb[..., c] >= clip_rel * lv
    return m


def robust_std(a):
    a = a[np.isfinite(a)]
    if a.size < 10:
        return 0.0
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))
