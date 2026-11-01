"""【参照実装】高速化前の絵画化 (cores/painterly.py v3.17.0 時点のコードそのまま)。数値の基準とフォールバックに使う。

細部を省き、筆跡と明るさの段を付けて写真を絵に見せる (painted look の絵画化)。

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

import cv2
import numpy as np

from cores.color_harmony import oklab_to_prophoto, prophoto_to_oklab
from cores.highlight_shoulder import LUMA_PROPHOTO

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


def _rgf(lab, grid, sigma_units, sigma_color):
    """rolling guidance filter。σs が大きいときは縮めて掛け、戻す (戻した輪郭は呼び出し側で合わせる)。"""
    sigma_px = grid.px(sigma_units)
    if sigma_px < 0.3:
        return lab
    h, w = lab.shape[:2]
    f = min(1.0, RGF_MAX_SIGMA_PX / sigma_px)
    if f >= 1.0:
        return cv2.ximgproc.rollingGuidanceFilter(lab, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_px,
                                                  numOfIter=RGF_ITERATIONS)
    sw, sh = max(2, int(round(w * f))), max(2, int(round(h * f)))
    small = cv2.resize(lab, (sw, sh), interpolation=cv2.INTER_AREA)
    sigma = sigma_px * 0.5 * (sw / float(w) + sh / float(h))
    small = cv2.ximgproc.rollingGuidanceFilter(small, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma,
                                               numOfIter=RGF_ITERATIONS)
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


def _lic(tx, ty, grid, brushes):
    """ノイズを筆の向きに沿って引き伸ばす (line integral convolution の簡易版)。

    brushes: [(cell_units, length_units, seed), ...]。全部の筆が同じ流線を共有するので、
    流線の移動は 1 回で済ませ、筆ごとに積算する。1 ステップ = 1 単位。
    返り値は筆ごとの、画像に依らない定数で正規化した (平均 0・標準偏差 1 程度) 配列のリスト。
    """
    h, w = tx.shape
    step = np.float32(grid.px(1.0))
    lens = [int(length) for _, length, _ in brushes]
    noise = np.dstack([grid.noise(cell, seed) for cell, _, seed in brushes]).astype(np.float32)
    acc = noise.copy()
    dirs = np.dstack([tx, ty]).astype(np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    for sgn in (1.0, -1.0):
        px, py = xs.copy(), ys.copy()
        d = dirs
        for s in range(max(lens)):
            if s > 0:
                d = cv2.remap(dirs, px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            px += (sgn * step) * d[..., 0]
            py += (sgn * step) * d[..., 1]
            active = [i for i, n in enumerate(lens) if s < n]
            if len(active) == len(lens):
                acc += cv2.remap(noise, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            else:
                for i in active:
                    acc[..., i] += cv2.remap(np.ascontiguousarray(noise[..., i]), px, py, cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REFLECT)
    out = []
    for i, (cell, _, _) in enumerate(brushes):
        n = 2 * lens[i] + 1
        out.append(acc[..., i] / np.float32(n * _line_mean_std(round(cell, 4), lens[i])))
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


def _abstraction_stage(rgb, a, coords, center, depth, d_s, spread, seed, focus_px):
    """OKLab 化と抽象化 (①②③)。(lab, ab, ab_w, lab_w, grid, grid_w, ws) を返す。lab_w は抽象化の前の作業解像度の画。"""
    h, w = rgb.shape[:2]
    if coords is None:
        coords = (0.0, 0.0, 1.0, float(max(h, w)))
    ox, oy, k, orig_long = (float(v) for v in coords)
    grid = _Grid(h, w, ox, oy, k, k, orig_long)
    if focus_px is None:
        focus_px = (center[0] * w, center[1] * h, FOCUS_RADIUS_RATIO * min(h, w))
    else:
        focus_px = tuple(float(v) for v in focus_px)

    lab = prophoto_to_oklab(rgb)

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
        ww, wh = w, h
        grid_w = grid
        lab_w = lab
    scale_w = ww / float(w)

    ab_w = lab_w
    ab = lab
    if a > 0.0:
        keep, far = _keep_and_far(grid_w, focus_px, scale_w, depth, d_s, spread)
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
    return lab, ab, ab_w, lab_w, grid, grid_w, ws


def estimate_direction_refs(rgb, abstraction, coords=None, center=DEFAULT_CENTER, depth=None, d_s=None,
                            spread=None, seed=0, focus_px=None):
    """筆の向きの重みの基準 (fine_ref, coarse_ref) を、与えた画から求める。

    抽象化する前の (作業解像度の) L の構造テンソルの勾配の強さのパーセンタイル。ズーム中は可視領域しか来ないので、
    Effect が全体の画から (安定フレームで) 求めて render_painterly に渡す。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    a = float(np.clip(abstraction, 0.0, 100.0)) / 100.0
    _, _, _, lab_w, _, grid_w, _ = _abstraction_stage(rgb, a, coords, center, depth, d_s, spread, seed, focus_px)
    return _direction_refs(np.ascontiguousarray(lab_w[..., 0]), grid_w)


def render_painterly(rgb, abstraction, brush, roughness, coords=None, center=DEFAULT_CENTER,
                     depth=None, d_s=None, spread=None, seed=0, focus_px=None, fine_ref=None, coarse_ref=None):
    """絵画化。abstraction / brush / roughness は 0..100。

    coords = (ox, oy, k, orig_long): 現在の画像の画素 (i, j) の元画像座標が (ox + j*k, oy + i*k)、
        orig_long は元画像の長辺。None なら画像全体が元画像 (k=1, orig_long=画像の長辺)。
    center: 主役の中心 (現在の画像に対する比率)。focus_px = (cx, cy, 半径) が与えられれば現在の画像の画素で上書きする
        (ズーム・切り出しでも元画像の同じ位置に主役が載るよう、Effect が crop 座標から求めて渡す)。半径比 0.40 固定。
    depth, d_s, spread: 深度 (近=1 / 遠=0、任意の解像度) と被写体の深度・幅 (chiaroscuro.estimate_subject)。
        深度なし (d_s が nan を含む) なら keep = 中心からの距離だけ、far = 0。
    fine_ref, coarse_ref: 筆の向きの重みの基準 (estimate_direction_refs)。None なら現在の画像から求める。
    abstraction == 0 かつ brush == 0 なら入力をそのまま返す。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    a = float(np.clip(abstraction, 0.0, 100.0)) / 100.0
    b = float(np.clip(brush, 0.0, 100.0)) / 100.0
    r = float(np.clip(roughness, 0.0, 100.0)) / 100.0
    if a == 0.0 and b == 0.0:
        return rgb
    h, w = rgb.shape[:2]
    lab, ab, ab_w, lab_w, grid, grid_w, ws = _abstraction_stage(rgb, a, coords, center, depth, d_s, spread, seed, focus_px)
    ww, wh = ab_w.shape[1], ab_w.shape[0]

    if b == 0.0:
        return _to_rgb(ab, rgb)

    # ④⑤ 筆の向きと筆跡 (作業解像度)。毛並みや髪の流れは抽象化で消えるので、筆の向きは抽象化の前の画から決める
    # (画家が毛皮を毛の向きに沿った筆で描くのと同じ)
    refs = None if fine_ref is None or coarse_ref is None else (float(fine_ref), float(coarse_ref))
    tx, ty = _direction_field(np.ascontiguousarray(lab_w[..., 0]), grid_w, seed, refs)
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
        stroke = cv2.resize(stroke_w, (w, h), interpolation=back)
        stroke2 = cv2.resize(stroke2_w, (w, h), interpolation=back)
    else:
        stroke, stroke2 = stroke_w, stroke2_w

    # ⑥⑦ 段と筆跡 (全解像度)
    L = ab[..., 0]
    step = 0.02 + 0.06 * r
    softness = 0.55 - 0.40 * r
    Lq = _soft_steps(L, step, stroke * (JITTER_GAIN * step * (0.4 + 0.5 * r)), softness)
    kc = b * (0.0012 + 0.0018 * r)
    out = np.empty_like(ab)
    out[..., 0] = L + b * (Lq - L) + (STROKE_L_GAIN * b * (0.006 + 0.008 * r)) * stroke
    out[..., 1] = ab[..., 1] + kc * stroke
    out[..., 2] = ab[..., 2] + kc * stroke2
    return _to_rgb(out, rgb)
