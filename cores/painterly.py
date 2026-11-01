"""細部を省き、筆跡と明るさの段を付けて写真を絵に見せる (painted look の絵画化)。

処理 (設計書 P-5 / 試作 docs/painterly-prototype.py と同じ構成):
    ① 省略の強さの地図: 光の中心付近の主役は細部を残し (keep)、それ以外は強く、被写体より奥はさらに強く省く (far)
    ② 細部の抽象化: 輪郭を残して面の中の細部を消す (rolling guidance filter を 3 段階の強さで混ぜる)
    ③ 輪郭のかすれ: 強い輪郭のうち、まだらに選んだ所だけ柔らかくする
    ④ 筆の向き: 細かい輪郭 → 大きな形 → ゆらぐ斜め、の 3 段
    ⑤ 筆跡: 向きに沿って引き伸ばしたノイズ (太い筆 + 細い毛筋)
    ⑥ 明るさの段: 境目の柔らかい小さな段にする。境目は筆跡で揺らす
    ⑦ 色ムラ: 筆跡に連動したわずかな色の揺れ
Brush が 0 なら ④〜⑦ は行わず、抽象化だけを返す。

作業は OKLab で行う (LMS は立方根なので HDR 値 >1 もそのまま通る)。どこでも 1.0 では clip しない。
露出不変ではない: 絵の具の段は「見える明るさ」に付くもので、露出を変えれば段の位置が変わるのが自然なため。

大きさはすべて「単位空間」で決める。元画像の長辺を 600 とした座標 (u = x_orig * 600 / orig_long) で、
試作の画像 (長辺 600 前後) と見た目をそろえるため。現在の画像の 1px が単位空間で何単位かは
unit_per_px = 600 * k / orig_long (k は現在の画像の 1px の元画像での長さ。表示倍率の逆数)。

ノイズは元画像の座標に固定する (coord_noise)。座標から決まるハッシュ値の value noise なので、
ズーム・切り出し・解像度が変わっても、同じ元画像の位置には同じ値が来る。
画像ごとの統計 (平均・標準偏差・パーセンタイル) で正規化すると切り出しで値が変わるため、
正規化はどれも画像に依らない定数で行う。

抽象化・筆の向き・筆跡の流れは作業解像度 (長辺 WORK_LONG_SIDE 以下) で計算し、
抽象化の結果は全解像度の L を案内役に guided filter で輪郭を合わせて戻す。段と筆跡の加算は全解像度で行う。

Kivy 非依存。入力は線形 ProPhoto RGB (D50) float32 (H, W, 3)。
"""
import functools
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit, prange

from cores.color_harmony import (oklab_to_prophoto, prophoto_to_oklab,
                                 _RGB_TO_LMS, _LMS_TO_LAB, _LAB_TO_LMS, _LMS_TO_RGB)
from cores.highlight_shoulder import LUMA_PROPHOTO
from threads import lock_numba

UNIT_LONG = 600.0          # 単位空間: 元画像の長辺をこの値とする (試作の画像の大きさ)
WORK_LONG_SIDE = 1200      # 作業解像度の長辺の上限
FOCUS_RADIUS_RATIO = 0.40  # 主役の半径 (短辺比)。明暗法と同じ
DEFAULT_CENTER = (0.5, 0.4)
NO_DEPTH_BLUR_UNITS = 4.0  # keep / far を滑らかにするぼかし σ (単位)

# 抽象化の σs (単位) = UNIT_LONG / 第 1 値 * Abstraction、σc は第 2 値。
# σc は試作の sRGB 0..1 の値 (0.08 / 0.16 / 0.20) の 0.4 倍。OKLab の距離は同じ見た目の差でも大きく出るため、
# 同じ値だと輪郭までぼけた (試作との輪郭の鮮明さ = 隣接画素の差の平均が 0.0084 対 0.0197 だった)。0.4 倍で試作に合う。
RGF_FINE = (160.0, 0.032)
RGF_COARSE = (95.0, 0.064)
RGF_LOOSE = (60.0, 0.080)
RGF_ITERATIONS = 4
RGF_MAX_SIGMA_PX = 6.0     # RGF は σs がこの画素数になる解像度まで縮めて掛ける (広い窓を避けて速くする)
GUIDE_RADIUS_WORK = 4      # 縮めた RGF の結果を作業解像度へ戻すときの guided filter の半径 (画素)
GUIDE_EPS = 0.03 ** 2      # guided filter の eps (L の分散)。細部の分散より大きく、輪郭の分散より小さく

# 輪郭のかすれ
LOST_EDGE_GRAD_REF = 0.14  # 輪郭とみなす勾配の強さ (L / 単位)。試作の「勾配の p95」(試作の 2 枚で 0.11〜0.17) に当たる定数
LOST_EDGE_BLUR = 1.5       # 輪郭の地図のぼかし σ (単位)
LOST_EDGE_SOFT = 2.2       # 柔らかい側の画のぼかし σ (単位)
LOST_EDGE_PATCH_CELL = 2.5 * 9.0
LOST_EDGE_AMOUNT = 0.8

# 筆の向き (σ は単位)
DIR_FINE_PRE, DIR_FINE_TENSOR = 1.5, 6.0
DIR_COARSE_PRE, DIR_COARSE_TENSOR = 8.0, 28.0
DIR_WOBBLE_CELL = 2.5 * 70.0
DIR_DEFAULT_DEG = 45.0
DIR_WOBBLE_DEG = 30.0
# 構造テンソルの勾配の強さ (sqrt(trace)、L / 単位) の 60 パーセンタイルを基準にして「平坦ではない」かを判断する (試作と同じ)。
# ズームで変わらないよう、Effect が全体の画から求めて渡す (estimate_direction_refs)。
DIR_REF_PERCENTILE = 55.0
DIR_REF_MIN = 1.0e-4
STROKE_L_GAIN = 1.0        # 筆跡の明暗 (⑦) への係数
JITTER_GAIN = 1.0          # 段の境目の揺らし (⑥) への係数
UPSCALE_SMALL = True
THIN_CELL = 1.0            # 細い筆 (毛筋) の粒の格子幅 (単位)

_NOISE_STD = float(np.sqrt((2.0 * (9.0 / 5.0 - 2.0 + 4.0 / 7.0) - 1.0 + 1.0) ** 2 / 12.0))
_LUMA = np.asarray(LUMA_PROPHOTO, dtype=np.float32)
_BLUR_WORK_SIGMA = 24.0    # 大きなガウスは、σ がこの値になる解像度まで縮めてから掛ける
_HASH_MASK = np.uint64(0xFFFFFFFF)


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gaussian(img, sigma):
    """大きな σ でも安く掛けられるガウスぼかし。σ が大きいときは縮小してから掛けて戻す。"""
    if sigma <= 0.05:
        return img
    h, w = img.shape[:2]
    g = min(1.0, _BLUR_WORK_SIGMA / sigma)
    if g >= 1.0:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    gw, gh = max(1, int(round(w * g))), max(1, int(round(h * g)))
    small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma * gw / w, sigmaY=sigma * gh / h,
                             borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# 元画像の座標に固定したノイズ
# ---------------------------------------------------------------------------

def _hash01(ix, iy, seed):
    """格子点 (ix, iy) と seed の整数ハッシュ -> [0, 1) の一様乱数 (float64)。"""
    ix = ix.astype(np.int64).astype(np.uint64) & _HASH_MASK
    iy = iy.astype(np.int64).astype(np.uint64) & _HASH_MASK
    with np.errstate(over='ignore'):
        x = (ix * np.uint64(0x8DA6B343)) ^ (iy * np.uint64(0xD8163841))
        x ^= np.uint64((int(seed) * 0xCB1AB31F + 0x9E3779B9) & 0xFFFFFFFF)
        x &= _HASH_MASK
        x ^= x >> np.uint64(16)
        x = (x * np.uint64(0x7FEB352D)) & _HASH_MASK
        x ^= x >> np.uint64(15)
        x = (x * np.uint64(0x846CA68B)) & _HASH_MASK
        x ^= x >> np.uint64(16)
    return x.astype(np.float64) / 4294967296.0


def coord_noise(h, w, ox, oy, k, cell_units, seed, orig_long):
    """元画像の座標に固定した滑らかな value noise (h, w) float32。平均 0・標準偏差 1 (理論値で正規化)。

    現在の画像の画素 (i, j) の元画像座標は (ox + j*kx, oy + i*ky) (k は float か (kx, ky))。
    これを単位空間 (長辺 = 600) へ写し、格子幅 cell_units の格子で補間する。
    格子点の値は (格子 index, seed) のハッシュで決まる一様乱数、補間は smoothstep の双線形。
    """
    kx, ky = (k, k) if np.isscalar(k) else (float(k[0]), float(k[1]))
    to_unit = UNIT_LONG / float(orig_long) / float(cell_units)
    gx = (float(ox) + np.arange(w, dtype=np.float64) * kx) * to_unit
    gy = (float(oy) + np.arange(h, dtype=np.float64) * ky) * to_unit
    ix, iy = np.floor(gx), np.floor(gy)
    sx = _smoothstep(0.0, 1.0, gx - ix).astype(np.float32)
    sy = _smoothstep(0.0, 1.0, gy - iy).astype(np.float32)
    ix = ix.astype(np.int64)
    iy = iy.astype(np.int64)
    x0, y0 = int(ix.min()), int(iy.min())
    nx, ny = int(ix.max()) - x0 + 2, int(iy.max()) - y0 + 2
    lat_y, lat_x = np.mgrid[y0:y0 + ny, x0:x0 + nx]
    lattice = (_hash01(lat_x, lat_y, seed) - 0.5).astype(np.float32)
    ix -= x0
    iy -= y0
    # 縦方向を先に補間してから (小さい配列)、横方向で全画素へ広げる
    rows = lattice[iy] * (1.0 - sy)[:, None] + lattice[iy + 1] * sy[:, None]
    out = rows[:, ix] * (1.0 - sx)[None, :] + rows[:, ix + 1] * sx[None, :]
    return (out / np.float32(_NOISE_STD)).astype(np.float32)


# ---------------------------------------------------------------------------
# 座標
# ---------------------------------------------------------------------------

class _Grid:
    """ある解像度の画像と元画像座標の対応。x_orig = ox + j*kx, y_orig = oy + i*ky。"""

    def __init__(self, h, w, ox, oy, kx, ky, orig_long):
        self.h, self.w = int(h), int(w)
        self.ox, self.oy, self.kx, self.ky = float(ox), float(oy), float(kx), float(ky)
        self.orig_long = float(orig_long)
        # 1 画素が単位空間で何単位か
        self.upp = 0.5 * (self.kx + self.ky) * UNIT_LONG / self.orig_long

    def px(self, units):
        """単位 -> 画素数。"""
        return float(units) / self.upp

    def noise(self, cell_units, seed):
        return coord_noise(self.h, self.w, self.ox, self.oy, (self.kx, self.ky), cell_units, seed, self.orig_long)

    def scaled(self, h, w):
        """同じ範囲を (h, w) の画像で表した対応 (画素中心基準の縮小・拡大)。"""
        sx, sy = w / float(self.w), h / float(self.h)
        return _Grid(h, w, self.ox + self.kx * (0.5 / sx - 0.5), self.oy + self.ky * (0.5 / sy - 0.5),
                     self.kx / sx, self.ky / sy, self.orig_long)


# ---------------------------------------------------------------------------
# ① 省略の強さの地図
# ---------------------------------------------------------------------------

def _keep_and_far(grid, focus_px, scale, depth, d_s, spread):
    """主役の地図 keep (1 = 細部を残す) と、被写体より奥ほど 1 になる far。grid の解像度で返す。

    focus_px = (cx, cy, radius) は元の (現在の全解像度の) 画素。scale は grid の解像度 / 全解像度。
    """
    h, w = grid.h, grid.w
    cx, cy, radius = (float(v) * scale for v in focus_px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - np.float32(cx), yy - np.float32(cy))
    r = max(radius, 1.0e-3)
    focus = 1.0 - np.clip((dist - 0.3 * r) / (0.9 * r), 0.0, 1.0)
    far = np.zeros_like(focus)
    keep = focus
    if depth is not None and d_s is not None and np.isfinite(d_s):
        d = np.asarray(depth, dtype=np.float32)
        if d.ndim == 3:
            d = d[..., 0]
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        # 非有限の深度は被写体扱い (省略しない)
        d = np.where(np.isfinite(d), d, np.float32(d_s))
        spread = max(float(spread) if spread is not None else 1.0e-3, 1.0e-3)
        subj = np.clip((d - (d_s - 3.0 * spread)) / (2.0 * spread), 0.0, 1.0)
        far = np.clip(((d_s - 3.0 * spread) - d) / (6.0 * spread), 0.0, 1.0)
        keep = focus * subj
    sigma = grid.px(NO_DEPTH_BLUR_UNITS)
    return (np.clip(_gaussian(keep.astype(np.float32), sigma), 0.0, 1.0)[..., None],
            np.clip(_gaussian(far.astype(np.float32), sigma), 0.0, 1.0)[..., None])


# ---------------------------------------------------------------------------
# ② 抽象化
# ---------------------------------------------------------------------------

def _guided(guide, src, radius, eps):
    return cv2.ximgproc.guidedFilter(np.ascontiguousarray(guide), np.ascontiguousarray(src), int(radius), float(eps))


def _rolling_guidance(img, sigma_color, sigma_space):
    """Metal が使えれば Metal、無ければ OpenCV の rolling guidance filter (遅延 import で循環を避ける)。"""
    from effect_backends import painterly_adapter
    return painterly_adapter.rolling_guidance(img, sigma_color, sigma_space, RGF_ITERATIONS)


def _rgf(lab, grid, sigma_units, sigma_color):
    """rolling guidance filter。σs が大きいときは縮めて掛け、戻す (戻した輪郭は呼び出し側で合わせる)。"""
    sigma_px = grid.px(sigma_units)
    if sigma_px < 0.3:
        return lab
    h, w = lab.shape[:2]
    f = min(1.0, RGF_MAX_SIGMA_PX / sigma_px)
    if f >= 1.0:
        return _rolling_guidance(lab, sigma_color, sigma_px)
    sw, sh = max(2, int(round(w * f))), max(2, int(round(h * f)))
    small = cv2.resize(lab, (sw, sh), interpolation=cv2.INTER_AREA)
    sigma = sigma_px * 0.5 * (sw / float(w) + sh / float(h))
    small = _rolling_guidance(small, sigma_color, sigma)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _abstract(lab_w, grid_w, keep, far, a):
    """作業解像度の抽象化。fine / coarse / loose を keep, far で混ぜる。"""
    sigma_units = UNIT_LONG * a
    fine = _rgf(lab_w, grid_w, sigma_units / RGF_FINE[0], RGF_FINE[1])
    ab = fine * keep
    rest = 1.0 - keep
    far_max = float(far.max())
    coarse_w = rest * (1.0 - far)
    if float(coarse_w.max()) > 1.0e-3:
        ab = ab + _rgf(lab_w, grid_w, sigma_units / RGF_COARSE[0], RGF_COARSE[1]) * coarse_w
    if far_max > 1.0e-3:
        ab = ab + _rgf(lab_w, grid_w, sigma_units / RGF_LOOSE[0], RGF_LOOSE[1]) * (rest * far)
    return ab.astype(np.float32)


# ---------------------------------------------------------------------------
# ③ 輪郭のかすれ
# ---------------------------------------------------------------------------

def _lost_edges_delta(ab_w, grid_w, amount, seed):
    """強い輪郭のうち、低周波ノイズで選んだ所だけ柔らかい画に置き換えるための差分 (作業解像度)。"""
    L = ab_w[..., 0]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    grad_per_unit = np.hypot(gx, gy) * np.float32(grid_w.upp ** -1)
    e = _gaussian(np.clip(grad_per_unit / LOST_EDGE_GRAD_REF, 0.0, 1.0).astype(np.float32),
                  grid_w.px(LOST_EDGE_BLUR))
    n = grid_w.noise(LOST_EDGE_PATCH_CELL, seed * 8 + 1)
    patch = _smoothstep(0.0, 1.0, (n + 0.2) / 0.8)
    soft = _gaussian(ab_w, grid_w.px(LOST_EDGE_SOFT))
    m = (amount * e * patch)[..., None].astype(np.float32)
    return (soft - ab_w) * m


# ---------------------------------------------------------------------------
# ④ 筆の向き
# ---------------------------------------------------------------------------

def _tensor(L, grid, pre_units, tensor_units):
    """(cos2θ, sin2θ, 勾配の強さ L/単位, コヒーレンス)。θ は勾配の向き。"""
    img = _gaussian(L, grid.px(pre_units))
    scale = np.float32(1.0 / 8.0 / grid.upp)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=float(scale))
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=float(scale))
    sigma = grid.px(tensor_units)
    jxx = _gaussian(gx * gx, sigma)
    jyy = _gaussian(gy * gy, sigma)
    jxy = _gaussian(gx * gy, sigma)
    tr = jxx + jyy
    dd = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    coh = (dd / np.maximum(tr, 1.0e-12)) ** 2
    safe = np.maximum(dd, 1.0e-12)
    return (jxx - jyy) / safe, 2.0 * jxy / safe, np.sqrt(np.maximum(tr, 0.0)), coh


def _weight(mag, coh, mag_ref):
    """平坦かどうかは勾配の強さで判断する (弱い勾配のコヒーレンスはノイズで当てにならない)。"""
    w = np.clip((mag / mag_ref - 0.6) / 0.8, 0.0, 1.0) * np.clip(coh * 3.0, 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _direction_refs(L, grid):
    """細かい / 大きな構造テンソルの勾配の強さの基準 (60 パーセンタイル)。"""
    refs = []
    for pre, ten in ((DIR_FINE_PRE, DIR_FINE_TENSOR), (DIR_COARSE_PRE, DIR_COARSE_TENSOR)):
        mag = _tensor(L, grid, pre, ten)[2]
        refs.append(max(float(np.percentile(mag, DIR_REF_PERCENTILE)), DIR_REF_MIN))
    return tuple(refs)


def _direction_field(L, grid, seed, refs=None, return_weights=False):
    """筆の向きの単位ベクトル (tx, ty)。細かい輪郭 → 大きな形 → ゆらぐ斜め。2θ 表現で混ぜる。

    refs = (細かい, 大きな) の勾配の強さの基準。None なら L から求める。
    """
    c2f, s2f, magf, cohf = _tensor(L, grid, DIR_FINE_PRE, DIR_FINE_TENSOR)
    c2c, s2c, magc, cohc = _tensor(L, grid, DIR_COARSE_PRE, DIR_COARSE_TENSOR)
    if refs is None:
        refs = tuple(max(float(np.percentile(m, DIR_REF_PERCENTILE)), DIR_REF_MIN) for m in (magf, magc))
    wf = _weight(magf, cohf, refs[0])
    wc = _weight(magc, cohc, refs[1]) * 0.9
    wob = grid.noise(DIR_WOBBLE_CELL, seed * 8 + 2)
    d = np.radians(DIR_DEFAULT_DEG + DIR_WOBBLE_DEG * wob) * 2.0 + np.pi
    c2, s2 = np.cos(d), np.sin(d)
    c2, s2 = wc * c2c + (1.0 - wc) * c2, wc * s2c + (1.0 - wc) * s2
    c2, s2 = wf * c2f + (1.0 - wf) * c2, wf * s2f + (1.0 - wf) * s2
    th = 0.5 * np.arctan2(s2, c2) + np.pi / 2.0
    tx, ty = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    if return_weights:
        return tx, ty, wf, wc
    return tx, ty


# ---------------------------------------------------------------------------
# ⑤ 筆跡
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _line_mean_std(cell_units, half_len):
    """座標固定ノイズを直線に沿って (2*half_len+1) 点平均したものの標準偏差 (画像に依らない定数)。

    LIC の正規化に使う。流れが曲がっても、ノイズの統計は直線に沿った平均と同じ。
    """
    n = 2 * half_len + 1
    size = 512
    noise = coord_noise(size, size + n, 0.0, 0.0, 1.0, cell_units, 12345, UNIT_LONG)
    mean = cv2.blur(noise, (n, 1), anchor=(n // 2, 0), borderType=cv2.BORDER_REFLECT)
    return float(mean[:, half_len:size + half_len].std())


@njit(cache=True, inline='always')
def _reflect_index(i, n, n2):
    """BORDER_REFLECT の添字 (端の画素を重ねて折り返す)。n2 = 2 * n。"""
    i = i % n2
    if i >= n:
        i = n2 - 1 - i
    return i


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_lic(tx, ty, noise, lens, step, acc):
    """各画素から流線を両方向に lens の最大値ステップたどり、ノイズ (双線形・BORDER_REFLECT) を筆ごとに積算する。

    向きの場は最近傍 (BORDER_REPLICATE) で読む。cv2.remap 版 (effect_backends/painterly_reference.py) と同じ流れ。
    """
    h, w, nb = noise.shape
    maxlen = 0
    minlen = lens[0]
    for c in range(nb):
        maxlen = max(maxlen, lens[c])
        minlen = min(minlen, lens[c])
    h2, w2 = 2 * h, 2 * w
    for i in prange(h):
        for j in range(w):
            for c in range(nb):
                acc[i, j, c] = noise[i, j, c]
            for sg in range(2):
                sgn = np.float32(1.0) if sg == 0 else np.float32(-1.0)
                px = np.float32(j)
                py = np.float32(i)
                for s in range(maxlen):
                    if s > 0:
                        ix = min(max(int(np.rint(px)), 0), w - 1)
                        iy = min(max(int(np.rint(py)), 0), h - 1)
                        dx = tx[iy, ix]
                        dy = ty[iy, ix]
                    else:
                        dx = tx[i, j]
                        dy = ty[i, j]
                    px += sgn * step * dx
                    py += sgn * step * dy
                    qx = px
                    qy = py
                    if nb > 1 and s < minlen:
                        # cv2.remap は複数チャンネルの双線形で位置を 1/32 画素に丸める (全部の筆が有効な間はこちら)
                        qx = np.rint(px * np.float32(32.0)) * np.float32(0.03125)
                        qy = np.rint(py * np.float32(32.0)) * np.float32(0.03125)
                    x0f = np.floor(qx)
                    y0f = np.floor(qy)
                    fx = qx - x0f
                    fy = qy - y0f
                    x0 = int(x0f)
                    y0 = int(y0f)
                    # BORDER_REFLECT (端の画素を重ねて折り返す)
                    xa = x0
                    xb = x0 + 1
                    ya = y0
                    yb = y0 + 1
                    if xa < 0 or xb >= w:
                        xa = _reflect_index(xa, w, w2)
                        xb = _reflect_index(xb, w, w2)
                    if ya < 0 or yb >= h:
                        ya = _reflect_index(ya, h, h2)
                        yb = _reflect_index(yb, h, h2)
                    w00 = (np.float32(1.0) - fx) * (np.float32(1.0) - fy)
                    w10 = fx * (np.float32(1.0) - fy)
                    w01 = (np.float32(1.0) - fx) * fy
                    w11 = fx * fy
                    for c in range(nb):
                        if s < lens[c]:
                            acc[i, j, c] += (noise[ya, xa, c] * w00 + noise[ya, xb, c] * w10
                                             + noise[yb, xa, c] * w01 + noise[yb, xb, c] * w11)


def _lic(tx, ty, grid, brushes):
    """ノイズを筆の向きに沿って引き伸ばす (line integral convolution の簡易版)。

    brushes: [(cell_units, length_units, seed), ...]。全部の筆が同じ流線を共有するので、
    流線の移動は 1 回で済ませ、筆ごとに積算する。1 ステップ = 1 単位。
    返り値は筆ごとの、画像に依らない定数で正規化した (平均 0・標準偏差 1 程度) 配列のリスト。
    """
    step = np.float32(grid.px(1.0))
    lens = np.asarray([int(length) for _, length, _ in brushes], dtype=np.int64)
    noise = np.ascontiguousarray(np.dstack([grid.noise(cell, seed) for cell, _, seed in brushes]), dtype=np.float32)
    acc = np.empty_like(noise)
    _k_lic(np.ascontiguousarray(tx, dtype=np.float32), np.ascontiguousarray(ty, dtype=np.float32),
           noise, lens, step, acc)
    out = []
    for i, (cell, _, _) in enumerate(brushes):
        n = 2 * int(lens[i]) + 1
        out.append(acc[..., i] / np.float32(n * _line_mean_std(round(cell, 4), int(lens[i]))))
    return out


# ---------------------------------------------------------------------------
# ⑥ 明るさの段
# ---------------------------------------------------------------------------

def _soft_steps(L, step, jitter, softness):
    """明るさを境目の柔らかい段にする。境目は jitter (筆跡) で揺らし、等高線にしない。"""
    x = (L + jitter) / step
    f = np.floor(x)
    kk = _smoothstep(1.0 - softness, 1.0, x - f)
    return (f + kk) * step - jitter


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------

def _to_rgb(lab, rgb_in):
    """OKLab -> 線形 ProPhoto。入力に負値の無い画素で負値が出たら、同じ輝度の灰色へ最小量だけ寄せる。"""
    out = oklab_to_prophoto(lab)
    bad = (out.min(axis=-1) < 0.0) & (rgb_in.min(axis=-1) >= 0.0)
    if bad.any():
        c = out[bad]
        y = (c @ _LUMA)[:, None]
        # 輝度が 0 以下なら黒。そうでなければ、負のチャンネルが 0 になるまで灰色 (y) へ寄せる
        kk = np.max(np.where(c < 0.0, -c / np.maximum(y - c, 1.0e-12), 0.0), axis=-1, keepdims=True)
        fixed = y + (c - y) * (1.0 - kk)
        out[bad] = np.where(y > 0.0, np.maximum(fixed, 0.0), 0.0)
    return out.astype(np.float32, copy=False)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_to_oklab(rgb, m1, m2, out):
    """線形 ProPhoto -> OKLab (cores.color_harmony.prophoto_to_oklab と同じ式、1 回の画素ループ)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            r = rgb[i, j, 0]
            g = rgb[i, j, 1]
            b = rgb[i, j, 2]
            l = np.cbrt(m1[0, 0] * r + m1[0, 1] * g + m1[0, 2] * b)
            m = np.cbrt(m1[1, 0] * r + m1[1, 1] * g + m1[1, 2] * b)
            s = np.cbrt(m1[2, 0] * r + m1[2, 1] * g + m1[2, 2] * b)
            out[i, j, 0] = m2[0, 0] * l + m2[0, 1] * m + m2[0, 2] * s
            out[i, j, 1] = m2[1, 0] * l + m2[1, 1] * m + m2[1, 2] * s
            out[i, j, 2] = m2[2, 0] * l + m2[2, 1] * m + m2[2, 2] * s


def _to_oklab(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    out = np.empty_like(rgb)
    _k_to_oklab(rgb, np.ascontiguousarray(_RGB_TO_LMS), np.ascontiguousarray(_LMS_TO_LAB), out)
    return out


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_compose(rgb_in, ab, stroke, stroke2, m1, m2, luma, use_brush, b, step, softness, jit_gain, kl, kc, out):
    """⑥⑦ 段と筆跡の合成と、OKLab -> 線形 ProPhoto を 1 回の画素ループで行う (_to_rgb と同じ負値の処理)。

    use_brush が False なら合成せず変換だけ (Brush 0)。
    """
    h, w, _ = ab.shape
    for i in prange(h):
        for j in range(w):
            L = ab[i, j, 0]
            A = ab[i, j, 1]
            B = ab[i, j, 2]
            if use_brush:
                sk = stroke[i, j]
                jit = sk * jit_gain
                x = (L + jit) / step
                f = np.floor(x)
                t = min(max((x - f - (np.float32(1.0) - softness)) / softness, np.float32(0.0)), np.float32(1.0))
                kk = t * t * (np.float32(3.0) - np.float32(2.0) * t)
                Lq = (f + kk) * step - jit
                L = L + b * (Lq - L) + kl * sk
                A = A + kc * sk
                B = B + kc * stroke2[i, j]
            l_ = m1[0, 0] * L + m1[0, 1] * A + m1[0, 2] * B
            m_ = m1[1, 0] * L + m1[1, 1] * A + m1[1, 2] * B
            s_ = m1[2, 0] * L + m1[2, 1] * A + m1[2, 2] * B
            l_ = l_ * l_ * l_
            m_ = m_ * m_ * m_
            s_ = s_ * s_ * s_
            r = m2[0, 0] * l_ + m2[0, 1] * m_ + m2[0, 2] * s_
            g = m2[1, 0] * l_ + m2[1, 1] * m_ + m2[1, 2] * s_
            bl = m2[2, 0] * l_ + m2[2, 1] * m_ + m2[2, 2] * s_
            # 入力に負値の無い画素で負値が出たら、同じ輝度の灰色へ最小量だけ寄せる
            if (min(r, g, bl) < 0.0) and (min(rgb_in[i, j, 0], rgb_in[i, j, 1], rgb_in[i, j, 2]) >= 0.0):
                y = luma[0] * r + luma[1] * g + luma[2] * bl
                kmax = np.float32(0.0)
                den = max(y - r, np.float32(1.0e-12))
                if r < 0.0:
                    kmax = max(kmax, -r / den)
                den = max(y - g, np.float32(1.0e-12))
                if g < 0.0:
                    kmax = max(kmax, -g / den)
                den = max(y - bl, np.float32(1.0e-12))
                if bl < 0.0:
                    kmax = max(kmax, -bl / den)
                if y > 0.0:
                    r = max(y + (r - y) * (np.float32(1.0) - kmax), np.float32(0.0))
                    g = max(y + (g - y) * (np.float32(1.0) - kmax), np.float32(0.0))
                    bl = max(y + (bl - y) * (np.float32(1.0) - kmax), np.float32(0.0))
                else:
                    r = np.float32(0.0)
                    g = np.float32(0.0)
                    bl = np.float32(0.0)
            out[i, j, 0] = r
            out[i, j, 1] = g
            out[i, j, 2] = bl


def _compose_rgb(rgb_in, ab, stroke, stroke2, b, r):
    """段と筆跡 (⑥⑦) を足して線形 ProPhoto にする。stroke が None なら変換だけ。"""
    rgb_in = np.ascontiguousarray(rgb_in, dtype=np.float32)
    ab = np.ascontiguousarray(ab, dtype=np.float32)
    out = np.empty_like(ab)
    use_brush = stroke is not None
    step = 0.02 + 0.06 * r
    f32 = np.float32
    if use_brush:
        stroke = np.ascontiguousarray(stroke, dtype=np.float32)
        stroke2 = np.ascontiguousarray(stroke2, dtype=np.float32)
    else:
        stroke = stroke2 = np.zeros((1, 1), dtype=np.float32)
    _k_compose(rgb_in, ab, stroke, stroke2, np.ascontiguousarray(_LAB_TO_LMS), np.ascontiguousarray(_LMS_TO_RGB), _LUMA,
               use_brush, f32(b), f32(step), f32(0.55 - 0.40 * r), f32(JITTER_GAIN * step * (0.4 + 0.5 * r)),
               f32(STROKE_L_GAIN * b * (0.006 + 0.008 * r)), f32(b * (0.0012 + 0.0018 * r)), out)
    return out


def _normalize_coords(rgb, coords):
    """coords の既定 (画像全体が元画像) を埋めて float のタプルにする。"""
    h, w = rgb.shape[:2]
    if coords is None:
        coords = (0.0, 0.0, 1.0, float(max(h, w)))
    return tuple(float(v) for v in coords)


def _normalize_focus(rgb, center, focus_px):
    h, w = rgb.shape[:2]
    if focus_px is None:
        return (center[0] * w, center[1] * h, FOCUS_RADIUS_RATIO * min(h, w))
    return tuple(float(v) for v in focus_px)


def _prepare(rgb, coords):
    """OKLab 化と作業解像度への縮小。(lab, lab_w, grid, grid_w, ws)。Abstraction・Brush・Roughness に依らない。"""
    h, w = rgb.shape[:2]
    ox, oy, k, orig_long = coords
    grid = _Grid(h, w, ox, oy, k, k, orig_long)

    lab = _to_oklab(rgb)

    # 作業解像度
    ws = min(1.0, WORK_LONG_SIDE / float(max(h, w)))
    # 小さい画像 (1 画素が 1 単位より大きい) は、粒が 1 画素より細かくなって折り返すので、1 画素 = 1 単位まで拡大する
    if UPSCALE_SMALL and grid.upp > 1.0:
        ws = grid.upp
    if ws != 1.0:
        ww, wh = max(2, int(round(w * ws))), max(2, int(round(h * ws)))
        grid_w = grid.scaled(wh, ww)
        lab_w = cv2.resize(lab, (ww, wh), interpolation=cv2.INTER_AREA if ws < 1.0 else cv2.INTER_LINEAR)
    else:
        grid_w = grid
        lab_w = lab
    return lab, lab_w, grid, grid_w, ws


def _abstract_image(lab, lab_w, grid_w, ws, a, focus_px, depth, d_s, spread, seed):
    """抽象化 (①②③)。(ab, ab_w) を返す。a == 0 なら抽象化しない (lab, lab_w そのもの)。"""
    h, w = lab.shape[:2]
    ww, wh = lab_w.shape[1], lab_w.shape[0]
    ab_w = lab_w
    ab = lab
    if a > 0.0:
        keep, far = _keep_and_far(grid_w, focus_px, ww / float(w), depth, d_s, spread)
        ab_w = _abstract(lab_w, grid_w, keep, far, a)
        # 縮めて掛けた RGF の輪郭を、作業解像度の L に合わせ直す
        ab_w = _guided(lab_w[..., 0], ab_w, GUIDE_RADIUS_WORK, GUIDE_EPS)
        # ③ 輪郭のかすれ (作業解像度で差分を求め、全解像度へ足す)
        delta_w = _lost_edges_delta(ab_w, grid_w, LOST_EDGE_AMOUNT * a, seed)
        ab_w = ab_w + delta_w
        if ws != 1.0:
            back = cv2.INTER_LINEAR if ws < 1.0 else cv2.INTER_AREA
            up = cv2.resize(ab_w - delta_w, (w, h), interpolation=back)
            ab = _guided(lab[..., 0], up, max(2, int(round(2.0 / ws))), GUIDE_EPS)
            ab += cv2.resize(delta_w, (w, h), interpolation=back)
        else:
            ab = ab_w
    return ab, ab_w


def _abstraction_stage(rgb, a, coords, center, depth, d_s, spread, seed, focus_px):
    """OKLab 化と抽象化 (①②③)。(lab, ab, ab_w, lab_w, grid, grid_w, ws) を返す。lab_w は抽象化の前の作業解像度の画。"""
    coords = _normalize_coords(rgb, coords)
    focus_px = _normalize_focus(rgb, center, focus_px)
    lab, lab_w, grid, grid_w, ws = _prepare(rgb, coords)
    ab, ab_w = _abstract_image(lab, lab_w, grid_w, ws, a, focus_px, depth, d_s, spread, seed)
    return lab, ab, ab_w, lab_w, grid, grid_w, ws


class PainterlyCache:
    """段ごとの中間結果の使い回し (直近 1 組だけ保持する)。Effect が持ち、render_painterly に渡す。

    段 (prep → abstract / direction → stroke) ごとに「入力 + その段が依存するパラメータ」をキーにして、
    キーが変わらない段は前回の結果を使う。Brush の変更は合成だけ、Roughness の変更は筆跡と合成だけが再計算になる。
    キーに入力画像の同一性 (input_key) が入るので、入力が変われば全段が捨てられる。
    """

    STAGES = ('prep', 'abstract', 'direction', 'stroke')

    def __init__(self):
        self._lock = threading.Lock()
        self._store = {}
        self.hits = {}      # 段ごとの使い回し回数 (テスト・計測用)
        self.misses = {}

    def get(self, stage, key):
        with self._lock:
            hit = self._store.get(stage)
            if hit is not None and hit[0] == key:
                self.hits[stage] = self.hits.get(stage, 0) + 1
                return hit[1]
            self.misses[stage] = self.misses.get(stage, 0) + 1
            return None

    def peek(self, stage, key):
        """使い回し回数を数えずに、キーが一致する値があればそれを返す。"""
        with self._lock:
            hit = self._store.get(stage)
            return hit[1] if hit is not None and hit[0] == key else None

    def put(self, stage, key, value):
        with self._lock:
            self._store[stage] = (key, value)

    def clear(self):
        with self._lock:
            self._store.clear()


def _fingerprint(arr):
    """配列の間引いた内容の指紋。input_key の付け忘れ・使い回しへの保険 (厳密な内容比較ではない)。"""
    a = np.asarray(arr)
    if a.ndim < 2:
        return (a.shape, hash(np.ascontiguousarray(a).tobytes()))
    sub = a[::max(1, a.shape[0] // 61), ::max(1, a.shape[1] // 67)]
    return (a.shape, a.dtype.str, hash(np.ascontiguousarray(sub).tobytes()))


def _cached(cache, stage, key, compute):
    """cache が有効で key が一致すればその値、そうでなければ compute() して保存する。"""
    if cache is None or key is None:
        return compute()
    value = cache.get(stage, key)
    if value is None:
        value = compute()
        cache.put(stage, key, value)
    return value


def estimate_direction_refs(rgb, abstraction, coords=None, center=DEFAULT_CENTER, depth=None, d_s=None,
                            spread=None, seed=0, focus_px=None):
    """筆の向きの重みの基準 (fine_ref, coarse_ref) を、与えた画から求める。

    抽象化する前の (作業解像度の) L の構造テンソルの勾配の強さのパーセンタイル。ズーム中は可視領域しか来ないので、
    Effect が全体の画から (安定フレームで) 求めて render_painterly に渡す。
    作業解像度の L は抽象化に依らないので、抽象化は行わない (abstraction ... 等は互換のために受け取るだけ)。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    _, lab_w, _, grid_w, _ = _prepare(rgb, _normalize_coords(rgb, coords))
    return _direction_refs(np.ascontiguousarray(lab_w[..., 0]), grid_w)


def render_painterly(rgb, abstraction, brush, roughness, coords=None, center=DEFAULT_CENTER,
                     depth=None, d_s=None, spread=None, seed=0, focus_px=None, fine_ref=None, coarse_ref=None,
                     cache=None, input_key=None):
    """絵画化。abstraction / brush / roughness は 0..100。

    coords = (ox, oy, k, orig_long): 現在の画像の画素 (i, j) の元画像座標が (ox + j*k, oy + i*k)、
        orig_long は元画像の長辺。None なら画像全体が元画像 (k=1, orig_long=画像の長辺)。
    center: 主役の中心 (現在の画像に対する比率)。focus_px = (cx, cy, 半径) が与えられれば現在の画像の画素で上書きする
        (ズーム・切り出しでも元画像の同じ位置に主役が載るよう、Effect が crop 座標から求めて渡す)。半径比 0.40 固定。
    depth, d_s, spread: 深度 (近=1 / 遠=0、任意の解像度) と被写体の深度・幅 (chiaroscuro.estimate_subject)。
        深度なし (d_s が nan を含む) なら keep = 中心からの距離だけ、far = 0。
    fine_ref, coarse_ref: 筆の向きの重みの基準 (estimate_direction_refs)。None なら現在の画像から求める。
    cache, input_key: PainterlyCache と入力画像の同一性を表すキー (Effect の upstream の hash など)。
        両方が与えられたときだけ段ごとの使い回しをする (input_key が None なら使わない)。
    abstraction == 0 かつ brush == 0 なら入力をそのまま返す。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    a = float(np.clip(abstraction, 0.0, 100.0)) / 100.0
    b = float(np.clip(brush, 0.0, 100.0)) / 100.0
    r = float(np.clip(roughness, 0.0, 100.0)) / 100.0
    if a == 0.0 and b == 0.0:
        return rgb
    h, w = rgb.shape[:2]
    coords = _normalize_coords(rgb, coords)
    focus_px = _normalize_focus(rgb, center, focus_px)
    refs = None if fine_ref is None or coarse_ref is None else (float(fine_ref), float(coarse_ref))
    if cache is None or input_key is None:
        cache, k_in = None, None
    else:
        k_in = (input_key, _fingerprint(rgb), coords)

    lab, lab_w, grid, grid_w, ws = _cached(cache, 'prep', k_in, lambda: _prepare(rgb, coords))
    ww, wh = lab_w.shape[1], lab_w.shape[0]

    def abstract():
        return _abstract_image(lab, lab_w, grid_w, ws, a, focus_px, depth, d_s, spread, seed)[0]
    k_abs = None
    if k_in is not None:
        k_abs = (k_in, a, focus_px, None if depth is None else _fingerprint(depth),
                 d_s if d_s is not None and np.isfinite(d_s) else None, spread, seed)
    k_dir = None if k_in is None else (k_in, refs, seed)

    def strokes():
        # ④⑤ 筆の向きと筆跡 (作業解像度)。毛並みや髪の流れは抽象化で消えるので、筆の向きは抽象化の前の画から決める
        # (画家が毛皮を毛の向きに沿った筆で描くのと同じ)
        tx, ty = _cached(cache, 'direction', k_dir,
                         lambda: _direction_field(np.ascontiguousarray(lab_w[..., 0]), grid_w, seed, refs))
        thick, thin = _lic(tx, ty, grid_w, [(2.5 * (1.6 + 1.6 * r), 14.0 + 10.0 * r, seed * 8 + 3),
                                            (THIN_CELL, 10.0, seed * 8 + 4)])
        stroke_w = ((0.75 * thick + 0.45 * thin) / np.float32(np.hypot(0.75, 0.45))).astype(np.float32)
        # 色ムラ用: 筆跡を元画像座標で 9 単位ずらしたもの
        shift_px = grid_w.px(9.0)
        shift = np.float32([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0]])
        stroke2_w = cv2.warpAffine(stroke_w, shift, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT)
        if ws != 1.0:
            back = cv2.INTER_LINEAR if ws < 1.0 else cv2.INTER_AREA   # 拡大して作業したときは、平均して戻す
            return cv2.resize(stroke_w, (w, h), interpolation=back), cv2.resize(stroke2_w, (w, h), interpolation=back)
        return stroke_w, stroke2_w

    if b == 0.0:
        return _compose_rgb(rgb, _cached(cache, 'abstract', k_abs, abstract), None, None, 0.0, r)

    k_stroke = None if k_dir is None else (k_dir, r)
    if cache is None or (cache.peek('abstract', k_abs) is None and cache.peek('stroke', k_stroke) is None):
        # 抽象化と筆跡は互いに依らないので並行して計算する (OpenCV と Metal はスレッドを解放している)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_cached, cache, 'stroke', k_stroke, strokes)
            ab = _cached(cache, 'abstract', k_abs, abstract)
            stroke, stroke2 = future.result()
    else:
        ab = _cached(cache, 'abstract', k_abs, abstract)
        stroke, stroke2 = _cached(cache, 'stroke', k_stroke, strokes)

    # ⑥⑦ 段と筆跡 (全解像度)
    return _compose_rgb(rgb, ab, stroke, stroke2, b, r)
