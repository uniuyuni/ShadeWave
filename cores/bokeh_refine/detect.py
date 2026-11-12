"""段階 A: 玉ボケ候補の検出（縮小画像のオクターブ上の正規化 LoG）と、入力の前処理（輝度・ノイズ・白飛びレベル）。"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from cores import psf_restoration

from .common import LUMA, log_floor


def luma(img):
    y = img[..., 0] * np.float32(LUMA[0])
    y += img[..., 1] * np.float32(LUMA[1])
    y += img[..., 2] * np.float32(LUMA[2])
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def noise_y(img):
    """画像全体の輝度ノイズの標準偏差（平坦部のラプラシアン MAD）。"""
    try:
        sigma, _ = psf_restoration.estimate_noise(img)
        sy = math.sqrt(sum((w * float(sg)) ** 2 for w, sg in zip(LUMA, sigma)))
    except Exception:
        sy = 0.0
    return sy if np.isfinite(sy) else 0.0


def log_eps(noise, cfg):
    """log 輝度のオフセット eps（ノイズ標準偏差の 2 倍。暗部のノイズで log が暴れないように）。"""
    return float(np.clip(2.0 * noise, cfg.detect.l_floor, cfg.detect.eps_max))


def resolve_clip_levels(img, clip_levels, cfg):
    """白飛びレベル（チャンネル別）。指定が無ければヒストグラムから検出する。無ければ None。"""
    if clip_levels is not None:
        return clip_levels
    try:
        clip_levels = psf_restoration.detect_clip_levels(img)
    except Exception:
        clip_levels = None
    if clip_levels is None:
        return None
    # 一様な背景がヒストグラムのスパイクとして誤検出されるのを避ける
    clip_levels = [lv if (lv is not None and lv >= cfg.detect.min_clip_level) else None for lv in clip_levels]
    if all(lv is None for lv in clip_levels):
        return None
    return clip_levels


def detect_candidates(Y, eps, cfg):
    """縮小画像（オクターブ）上の正規化 LoG で玉ボケ候補を検出する。(x, y, r, score) の配列を返す。"""
    r_min = cfg.detect.min_radius
    H, W = Y.shape
    r_max = min(H, W) / 6.0
    rs_down = 3.2 * 2.0 ** (np.arange(5) / 3.0)      # 3.2 ... 8.06 px（オクターブあたり 3 段 + NMS 用の余り）
    cur = Y
    d = 1
    out = []
    while True:
        if min(cur.shape) < 24:
            break
        cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
        d *= 2
        if 3.2 * d > r_max * 1.05:
            break
        if 6.4 * d < r_min:
            continue
        L0 = log_floor(cur, eps)
        stack = _log_scale_stack(L0, rs_down)
        peaks = _scale_space_peaks(stack)
        stack = np.stack(stack)
        js, ys, xs = np.nonzero(peaks)
        for j, yy, xx in zip(js, ys, xs):
            rd = float(rs_down[j])
            rf = rd * d
            if rf < r_min * 0.75 or rf > r_max * 1.3:
                continue
            if _local_contrast(L0, yy, xx, rd) < cfg.detect.min_contrast * 0.9:
                continue
            out.append(((xx + 0.5) * d - 0.5, (yy + 0.5) * d - 0.5, rf, float(stack[j, yy, xx])))
    if not out:
        return np.zeros((0, 4), np.float64)
    arr = np.array(out, np.float64)
    arr = arr[np.argsort(-arr[:, 3])]
    arr = nms_candidates(arr)
    return arr[:cfg.detect.max_candidates]


def _log_scale_stack(L0, rs_down):
    """スケールごとの正規化 LoG 応答 (n_scale, h, w)。"""
    stack = []
    for rd in rs_down:
        sg = rd / math.sqrt(2.0)
        g = cv2.GaussianBlur(L0, (0, 0), sg, borderType=cv2.BORDER_REFLECT)
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)
        stack.append(-(sg * sg) * lap)
    return stack


def _scale_space_peaks(stack):
    """3x3x3 の局所極大（空間は cv2.dilate、スケール方向は隣の段と比較）。(n_scale, h, w) の bool。"""
    k3 = np.ones((3, 3), np.uint8)
    dil = [cv2.dilate(pl, k3) for pl in stack]
    peaks = []
    for j, pl in enumerate(stack):
        m = (pl >= dil[j]) & (pl > 0.08)
        if j > 0:
            m &= pl >= dil[j - 1]
        if j + 1 < len(stack):
            m &= pl >= dil[j + 1]
        m[:2, :] = False
        m[-2:, :] = False
        m[:, :2] = False
        m[:, -2:] = False
        peaks.append(m)
    return np.stack(peaks)


def _local_contrast(L0, yy, xx, rd):
    """局所コントラスト: 内側の中央値 - 外側リングの中央値（log）。窓が小さすぎるときは -inf。"""
    hw = int(math.ceil(1.6 * rd)) + 1
    y0, y1 = max(0, yy - hw), min(L0.shape[0], yy + hw + 1)
    x0, x1 = max(0, xx - hw), min(L0.shape[1], xx + hw + 1)
    win = L0[y0:y1, x0:x1]
    gy, gx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(gx - xx, gy - yy)
    inner = win[dist < 0.8 * rd]
    ring = win[(dist > 1.15 * rd) & (dist < 1.5 * rd)]
    if inner.size < 3 or ring.size < 4:
        return -math.inf
    return float(np.median(inner) - np.median(ring))


def nms_candidates(arr):
    """スコア順に、中心が近く半径も近い候補（オクターブ違いの重複）を落とす。"""
    if len(arr) < 2:
        return arr
    tree = cKDTree(arr[:, :2])
    keep = np.ones(len(arr), bool)
    for i in range(len(arr)):
        if not keep[i]:
            continue
        x, y, r, _ = arr[i]
        for j in tree.query_ball_point((x, y), 0.45 * r):
            if j > i and keep[j] and 0.6 < arr[j, 2] / r < 1.67:
                keep[j] = False
    return arr[keep]
