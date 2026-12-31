"""デフォーカスマップ (画素ごとのボケ半径) の推定。Kivy 非依存の純関数。

入力は float32 の ProPhoto リニア (crop・幾何変換の前の元画像)。流れ:

  1. 長辺 2048 に縮小したリニア輝度の 4 段ピラミッドで、エッジ上のボケ半径を測る (再ブラー法)
  2. AI 深度があれば、深度とボケ半径の V 字 r(d) を当てはめる (頂点がピント面)
  3. 信頼度つきで画面全体へ広げる (pull-push で穴を埋めてから Fast Global Smoother)

半径は「長辺に対する比」で持つので、プレビューでも書き出しでも同じ場所が同じ値になる。
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

# 結果が変わる変更をしたら上げる (キャッシュキーに入れる)
ALGORITHM_VERSION = 3

# ProPhoto の輝度係数 (cores/bokeh_refine/common.py と同じ)
LUMA = (0.2880, 0.7119, 0.0001)


@dataclass(frozen=True)
class DefocusConfig:
    long_side: int = 2048          # 解析解像度
    levels: int = 5
    level_gain: float = 1.5        # 標本の重み = 信頼度 × 2^(level_gain × 段)
    base_percentile: float = 25.0  # 合焦部のボケとみなす、高信頼の測定値の分位
    pre_sigma: float = 0.6         # 各段で最初に掛けるノイズ抑えのガウス
    reblur: tuple = (1.0, 2.0)     # 再ブラーの σ0 [その段の px]
    psf: str = "disc"              # ボケの形の仮定: "disc" | "gauss" (設計書の σ=r/2 の式と同じ)
    ratio_min: float = 1.15        # これより小さい勾配比はボケが大きすぎて測れない
    level_r_min: float = 1.5       # 2 段目以降で採用する最小の半径。これ未満は 1 つ細かい段で測る
    edge_snr: tuple = (4.0, 8.0)   # Canny のヒステリシス [勾配ノイズの標準偏差の倍数]
    min_edge_px: int = 8
    cons_width: float = 0.25       # σ0 の 2 通りの測定値の対数比の許容幅
    isolated: tuple = (0.1, 0.3)   # 孤立した段差なら無いはずの勾配 / 頂点の勾配。0〜1 の信頼度に写す範囲 (逆向き)
    tail_gap: float = 1.5          # 同じ向きの勾配が消えているかを見る位置 = r + tail_gap [その段の px]
    loose: float = 0.1             # 孤立した段差の条件を満たさない標本に残す信頼度の割合
    crowd: tuple = (0.5, 0.75)     # 周囲のエッジのうちボケているものの割合。鋭い標本の信頼度を落とす範囲
    crowd_sigma: float = 24.0      # その割合を見る広さ [解析 px]
    crowd_r: float = 2.5           # 鋭い / ボケている の境 [解析 px]
    fine: tuple = (1.5, 3.0)       # 2 段細かい段に残る勾配 / その半径のボケなら残るはずの勾配 (逆向き)
    full_step: tuple = (0.4, 0.7)  # 測った段差の高さ / 周囲の明るさの幅。0〜1 の信頼度に写す範囲
    vote_sigma: float = 48.0       # 周囲の測定との多数決の広さ [解析 px]。0 で無効
    vote_width: float = 0.35       # 多数決の値との対数比の許容幅
    vote_floor: float = 0.05
    ball_crowd: tuple = (0.1, 0.2)   # 周囲のボケたエッジの割合。合焦した丸い物を玉ボケと取り違えないための範囲
    ball_neighbors: int = 8        # 半径がそろっているかを比べる近くの玉の数
    ball_alike: tuple = (0.5, 0.8) # そのうち半径が 15% 以内でそろっているものの割合。落ち葉などの丸い模様は半径がばらつく
    ball_vote: float = 0.3         # 多数決での玉の重みの倍率。1 だと、玉のそばの合焦部の縁までボケに引かれる
    ball_firm: tuple = (0.06, 0.1) # 周囲のエッジ 1 つあたりの、鋭い標本の信頼度。超えたら合焦部とみなし、玉も多数決に従わせる
    ball_weight: float = 2.0       # 広げるときの、玉の円の中の重みの倍率。玉は直接の実測なので縁の標本より重くする
    ring_r: float = 0.06           # 淡い玉の輪を探すときの、近くの玉の半径からのずれの許容幅
    ring_cover: tuple = (0.5, 0.65)    # 全周のうち、内側が明るい縁のある割合。0〜1 の信頼度に写す範囲
    ring_clean: tuple = (0.35, 0.5)    # 輪とその中のエッジのうち、輪に乗るものの割合。髪などの細かい模様は低い
    ring_sigma: float = 200.0      # 近くの玉を探す広さ [解析 px]
    strands: tuple = (0.45, 0.6)   # 玉の 1.5 倍の範囲で、鋭い線の向きがそろっている度合い。玉の縁は向きが一周するのでそろわない
    strand_px: float = 20.0        # その範囲の下限 [解析 px]。狭いと、短い線が 1 本あるだけでそろって見える
    strand_conf: float = 0.5       # 向きのそろった線を合焦の標本に足すときの信頼度
    guard: tuple = (0.1, 0.3)      # 合焦した線の証拠の強さ。その線の上ではボケ半径を 0 に近づける
    guard_px: int = 2              # 線の両側で守る幅 [解析 px]
    r_base_max: float = 1.5        # 合焦部にも残るボケの上限 [解析 px]
    fgs_lambda: float = 400.0
    fgs_sigma: float = 0.03        # ガイドの感度 (log 輝度を 0〜1 にした単位)
    fgs_chroma: float = 1.0        # ガイドでの色の差の重み。log2(R/G) と log2(B/G) の 1 段を、この割合の明るさの差とみなす
    fill_weight: float = 0.01      # 穴埋め値を弱いデータ項として入れる重み
    depth_weight: float = 0.1
    depth_inlier_min: float = 0.5
    depth_step_max: float = 0.05   # 当てはめに使う標本の、周囲 6 px での深度の幅の上限


DEFAULT_CONFIG = DefocusConfig()


def radius_px(r_norm, shape):
    """長辺に対する比のマップを、shape (H, W) の画像の大きさと px 単位にする。"""
    return cv2.resize(r_norm, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) * np.float32(max(shape[:2]))


@dataclass(eq=False)
class DefocusMap:
    """解析解像度のマップ。r_norm は ボケ半径 / 元画像の長辺。"""
    r_norm: np.ndarray             # (h, w) float32
    conf: np.ndarray               # (h, w) float32 0〜1
    p_front: np.ndarray            # (h, w) float32 前ボケである確率。深度が使えなければ 0
    focus_depth: float | None      # ピント面の深度。深度が使えなければ None
    samples: np.ndarray            # (N, 6) 実測: x, y [解析 px], r_norm, 信頼度, 段, 玉ボケなら正・合焦した線なら負

    def radius_px(self, shape):
        """shape (H, W) の画像の大きさに合わせた、その px 単位のボケ半径。"""
        return radius_px(self.r_norm, shape)

    def balls_px(self, shape):
        """信用できる玉ボケ (N, 4): x, y, r [shape の画像の px], 信頼度。"""
        b = self.samples[self.samples[:, 5] > 0]
        k = max(shape[:2]) / max(self.r_norm.shape)
        return np.column_stack([(b[:, :2] + 0.5) * k - 0.5, b[:, 2] * max(shape[:2]), b[:, 3]]).astype(np.float32)


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _luma(img):
    img = np.asarray(img, np.float32)
    return img if img.ndim == 2 else img[..., :3] @ np.array(LUMA, np.float32)


def _resize_long(a, long_side):
    s = long_side / max(a.shape[:2])
    if s >= 1.0:
        return a
    size = (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s)))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA)


# ---- エッジ上の測定 -------------------------------------------------------------

@lru_cache(maxsize=16)
def _ratio_table(psf, sigma_pre, sigma0):
    """ボケ半径 r [px] → 段差エッジの中心での勾配比 R = |∇Y| / |∇(G_σ0 * Y)| と、高さ 1 の段差の勾配。

    ガウスなら R² = 1 + σ0²/σ² だが、ディスク PSF では σ0 が r より小さいとき線広がり関数の
    頂点の曲率だけが効き、分散 (r²/4) から求めた式は r を最大 2 倍に見積もる。そこで数値で解く。
    """
    dx = 0.05
    x = np.arange(-60, 60 + dx / 2, dx)
    r = np.concatenate([np.linspace(0, 2, 41), np.geomspace(2.05, 40, 160)])
    # 画素の開口 (幅 1) と中心差分 (幅 2 の箱) は、どちらも線広がり関数への畳み込みになる
    var = sigma_pre ** 2 + 1 / 12

    def peak(rad, extra):
        s = np.sqrt(var + extra)
        if psf == "gauss":
            s, rad = np.sqrt(s * s + rad * rad / 4), 0.0
        k = np.exp(-0.5 * (x / s) ** 2)
        k /= k.sum()
        box = np.clip(1.0 - np.abs(x) + dx / 2, 0, dx) / dx
        k = np.convolve(k, box / box.sum(), "same")
        if rad <= dx:
            return k[len(k) // 2] / dx
        lsf = np.sqrt(np.maximum(1 - (x / rad) ** 2, 0))
        return float((lsf / lsf.sum() * k).sum()) / dx

    top = np.array([peak(v, 0.0) for v in r])
    ratio = top / np.array([peak(v, sigma0 ** 2) for v in r])
    return r, np.minimum.accumulate(ratio), top


def _radius_from_ratio(ratio, cfg, sigma0):
    r, tab, _ = _ratio_table(cfg.psf, cfg.pre_sigma, sigma0)
    return np.interp(ratio, tab[::-1], r[::-1]).astype(np.float32)


def _grad(a):
    k = 1.0 / 32.0
    return (cv2.Scharr(a, cv2.CV_32F, 1, 0, scale=k, borderType=cv2.BORDER_REFLECT_101),
            cv2.Scharr(a, cv2.CV_32F, 0, 1, scale=k, borderType=cv2.BORDER_REFLECT_101))


def _grad_noise_gain(sigma):
    """標準偏差 1 の白色ノイズに、ガウス σ と勾配フィルタを掛けたあとの標準偏差。"""
    d = np.zeros((41, 41), np.float32)
    d[20, 20] = 1
    return float(np.sqrt((_grad(cv2.GaussianBlur(d, (0, 0), sigma))[0] ** 2).sum()))


def noise_sigma(Y, block=16):
    """輝度ごとのノイズの標準偏差の画像。ショットノイズがあるので画面で 1 つの値にはしない。

    ブロックごとのラプラシアンの MAD を、輝度の区間ごとに低い側の分位で取る (模様のあるブロックを避ける)。
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6.0
    lap = np.abs(cv2.filter2D(Y, -1, k, borderType=cv2.BORDER_REFLECT_101))
    h, w = (Y.shape[0] // block) * block, (Y.shape[1] // block) * block
    if h == 0 or w == 0:
        return np.full(Y.shape, 1e-6, np.float32)

    def blocks(a):
        return a[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)

    s, m = 1.4826 * np.median(blocks(lap), 1), blocks(Y).mean(1)
    order = np.argsort(m)
    bins = np.array_split(order, min(8, max(1, len(order) // 20)))
    mx = np.array([np.median(m[b]) for b in bins])
    sx = np.array([np.percentile(s[b], 20) for b in bins])
    return np.maximum(np.interp(Y, mx, sx), 1e-6).astype(np.float32)


def _gauss_noise_gain(sigma):
    k = cv2.getGaussianKernel(41, sigma)
    return float((k * k).sum())


def _local_range(a, x, y, radius):
    """点 (x, y) を中心に、点ごとの半径の窓の中での最大 − 最小。半径は √2 刻みに丸める。"""
    out = np.zeros(len(x), np.float32)
    q = np.round(2 * np.log2(np.maximum(radius, 1.0))).astype(int)
    for v in np.unique(q):
        n = 2 * int(round(2 ** (v / 2))) + 1
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (n, n))
        m = q == v
        out[m] = (cv2.dilate(a, k) - cv2.erode(a, k))[y[m], x[m]]
    return out


def _along(gx, gy, g, x, y, d):
    """法線に沿って ±d 離れた 2 点での、頂点と同じ向きの勾配 / 頂点の勾配。(2, N)。"""
    gp = np.maximum(g[y, x], 1e-12)
    nx, ny = gx[y, x] / gp, gy[y, x] / gp
    h, w = g.shape
    out = []
    for sgn in (-1.0, 1.0):
        fx, fy = np.clip(x + sgn * d * nx, 0, w - 1.001), np.clip(y + sgn * d * ny, 0, h - 1.001)
        ix, iy = fx.astype(int), fy.astype(int)
        ax, ay = fx - ix, fy - iy
        t = 0.0
        for dy, wy in ((0, 1 - ay), (1, ay)):
            for dx, wx in ((0, 1 - ax), (1, ax)):
                t = t + wy * wx * (gx[iy + dy, ix + dx] * nx + gy[iy + dy, ix + dx] * ny)
        out.append(t / gp)
    return np.stack(out)


def _measure_level(Y, noise, level, cfg, fine=None):
    """1 段ぶんの測定。戻り値は (x, y, r, c, e)。座標と半径はその段の px。

    e はエッジとして検出できる強さを超えた勾配の画像。粗い段の fine に (e, 何倍細かいか) で渡す。
    """
    base = cv2.GaussianBlur(Y, (0, 0), cfg.pre_sigma)
    gx, gy = _grad(base)
    g = np.sqrt(gx * gx + gy * gy)
    gn = noise * _grad_noise_gain(cfg.pre_sigma)
    snr = g / gn
    excess = np.maximum(g - cfg.edge_snr[0] * gn, 0)

    unit = snr / np.maximum(g, 1e-12)
    scale = min(20.0, 32000.0 / max(float(snr.max()), 1e-6))
    q = (unit * scale)
    edges = cv2.Canny((gx * q).astype(np.int16), (gy * q).astype(np.int16),
                      cfg.edge_snr[0] * scale, cfg.edge_snr[1] * scale, L2gradient=True)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= cfg.min_edge_px
    keep[0] = False
    y, x = np.nonzero(keep[lab])
    if len(x) == 0:
        return (np.zeros(0, np.float32),) * 4 + (excess, None)

    rs, ratios = [], []
    for s0 in cfg.reblur:
        ax, ay = _grad(cv2.GaussianBlur(base, (0, 0), s0))
        # 元の勾配の向きに射影する (隣のエッジの向きの違う勾配を混ぜない)
        g0 = np.abs(ax[y, x] * gx[y, x] + ay[y, x] * gy[y, x]) / np.maximum(g[y, x], 1e-12)
        ratio = g[y, x] / np.maximum(g0, 1e-12)
        ratios.append(ratio)
        rs.append(_radius_from_ratio(ratio, cfg, s0))
    r = rs[1]

    r_tab, tab, top = _ratio_table(cfg.psf, cfg.pre_sigma, cfg.reblur[1])
    r_hi = float(np.interp(cfg.ratio_min, tab[::-1], r_tab[::-1]))
    c_range = 1.0 - _smoothstep(0.7 * r_hi, r_hi, r)
    if level > 0:
        c_range *= _smoothstep(cfg.level_r_min, 1.5 * cfg.level_r_min, r)
    # 合焦側は比が潰れるので、対数比には 0.5 px の下駄を履かせる
    c_cons = np.exp(-0.5 * (np.log((rs[0] + 0.5) / (rs[1] + 0.5)) / cfg.cons_width) ** 2)
    # 段差エッジなら比は表の上限 (r=0) を超えない。超えるのは細線や模様
    c_step = 1.0 - _smoothstep(1.05, 1.25, ratios[1] / tab[0])

    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 2.0) for a in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)[y, x] / np.maximum((jxx + jyy)[y, x], 1e-20)
    # 半径 r の段差なら、周囲 2.5r の明るさの幅は段差の高さと等しい。大きいボケの傾斜の途中にある
    # 小さな起伏は、r を小さく見積もるわりに周囲の幅が大きいので、ここで落ちる
    height = g[y, x] / np.interp(r, r_tab, top)
    spread = _local_range(base, x, y, 2.5 * r + 2.0) - 4.0 * (noise * _gauss_noise_gain(cfg.pre_sigma))[y, x]
    c_full = _smoothstep(*cfg.full_step, height / np.maximum(spread, 1e-12))
    c = _smoothstep(4.0, 12.0, snr[y, x]) * c_range * c_cons * c_step
    strict = c_full * _smoothstep(0.4, 0.7, coh)
    # 半径 r のディスクでぼけた孤立した段差なら、勾配は ±r の外で消える。細線や点光源のボケの縁 (√ 形の裾)、
    # 折れ目、細かすぎる段から見た大きなボケでは、同じ向きの勾配が片側に残る
    bad = _along(gx, gy, g, x, y, r + cfg.tail_gap).max(0)
    # 逆向きのエッジが近いと (幅が 3r より狭い帯やかたまり)、再ブラー後の勾配が削られて r を小さく見積もる。
    # 合焦部は r が小さいので、見る範囲も狭く、細かい模様の標本は残る
    reach = np.minimum(2.0 * r, 2.5 * cfg.reblur[1])
    for j in (1, 2, 3):
        bad = np.maximum(bad, -_along(gx, gy, g, x, y, reach * j / 3).min(0))
    strict *= 1.0 - _smoothstep(*cfg.isolated, bad)
    # 木の葉のように細かい背景には孤立した段差が無い。偏りはあっても、何も無いよりは近い値として少し残す
    c *= cfg.loose + (1.0 - cfg.loose) * strict
    if fine is not None:
        # 半径 r のボケなら、f 倍細かい段でも勾配は 高さ × top(f r) を超えない。超えるのは、合焦した細かい模様が
        # 粗い段で混ざってぼけて見えているとき (と、ボケの中の折れ目のそば)
        e, f = fine
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3 * f, 3 * f))
        seen = cv2.dilate(e, k)[np.minimum(y * f + f // 2, e.shape[0] - 1), np.minimum(x * f + f // 2, e.shape[1] - 1)]
        c *= 1.0 - _smoothstep(*cfg.fine, seen / (height * np.interp(f * r, r_tab, top)))
    ok = c > 0.02
    return x[ok].astype(np.float32), y[ok].astype(np.float32), r[ok], c[ok].astype(np.float32), excess, (x, y, r)


def _surroundings(samples, edges, shape, cfg):
    """最も細かい段の全エッジを分母にした、周囲の様子 (1/8 の大きさの画像 2 枚)。

    ボケているエッジの割合と、エッジ 1 つあたりの鋭い標本の信頼度。
    ボケた模様は孤立した段差でなくても「鋭くない」ことは分かるので、分母は条件で絞る前の全エッジを使う。
    """
    q = 8
    size = (shape[0] // q + 1, shape[1] // q + 1)

    def density(x, y, w):
        a = np.zeros(size, np.float32)
        np.add.at(a, (np.round(y).astype(int) // q, np.round(x).astype(int) // q), w)
        return cv2.GaussianBlur(a, (0, 0), cfg.crowd_sigma / q)

    x, y, r = edges
    sharp = samples[samples[:, 2] < cfg.crowd_r]
    total = np.maximum(density(x, y, np.float32(1)), 1e-6)
    return (density(x, y, (r > cfg.crowd_r).astype(np.float32)) / total,
            density(sharp[:, 0], sharp[:, 1], sharp[:, 3]) / total)


def _at(ratio, samples):
    x, y = (np.round(samples[:, i]).astype(int) // 8 for i in (0, 1))
    return ratio[np.clip(y, 0, ratio.shape[0] - 1), np.clip(x, 0, ratio.shape[1] - 1)]


def _crowd_check(samples, ratio, cfg):
    """周りのエッジの多くがボケている所では、鋭い標本の信頼度を落とす。

    点光源や細線のボケ (玉ボケの縁) は、ディスクの縁がそのまま写るので単独では合焦したエッジと区別できない。
    """
    sharp = samples[:, 2] < cfg.crowd_r
    samples[sharp, 3] *= 1.0 - _smoothstep(*cfg.crowd, _at(ratio, samples)[sharp])
    return samples


def _on_slope(xy, logr, d2, cfg):
    """奥行きが連続して変わる所の玉のために、半径が平面的に変わるとみたときにそろっている割合を返す。

    平面は 3 点なら必ず通るので、そのぶんを差し引く。
    """
    k = 2 * cfg.ball_neighbors
    out = np.zeros(len(logr), np.float32)
    if len(logr) <= k:
        return out
    near = np.argpartition(d2, k, axis=1)[:, :k + 1]
    for i, n in enumerate(near):
        u = xy[n] - xy[i]
        A = np.column_stack([u / max(float(np.abs(u).max()), 1e-6), np.ones(len(n))])
        w = np.ones(len(n))
        for _ in range(8):                             # 外れ値に引かれない当てはめ (L1)
            fit = np.linalg.lstsq(A * w[:, None], logr[n] * w, rcond=None)[0]
            e = np.abs(logr[n] - A @ fit)
            w = 1.0 / np.sqrt(np.maximum(e, 0.02))
        if e[n == i][0] < 0.15:
            out[i] = max(int((e < 0.15).sum()) - 4, 0) / (k - 3)
    return out


def ball_samples(balls, ratio, firm, cfg):
    """検出した玉ボケ (N, 3): x, y, r [解析 px] を標本にする。信用できない玉は除く。

    点光源の像は PSF そのものなので、玉の半径はボケ半径の最良の実測値になる。ただし検出器は合焦した丸い物も
    拾うため、近くの玉と半径がそろい、周りがボケているものだけを使う。最後の列は _vote で残す信頼度の下限。
    玉の縁の鋭い読みは弱い標本ばかりなので、周囲の鋭い標本が弱ければ、多数決で負けても玉のほうを信じる。
    """
    k = cfg.ball_neighbors
    if len(balls) <= k:
        return np.zeros((0, 6), np.float32)
    balls = np.asarray(balls, np.float32)
    d2 = ((balls[:, None, :2] - balls[None, :, :2]) ** 2).sum(2)
    near = np.argpartition(d2, k, axis=1)[:, :k + 1]       # 自分を含む
    logr = np.log(balls[:, 2])
    alike = ((np.abs(logr[near] - logr[:, None]) < 0.15).sum(1) - 1) / k
    alike = np.maximum(alike, _on_slope(balls[:, :2], logr, d2, cfg))
    c = _smoothstep(*cfg.ball_alike, alike) * _smoothstep(*cfg.ball_crowd, _at(ratio, balls))
    # 多数決での重みは面積で決まるので、玉の直径に合う段にする
    level = np.maximum(np.round(np.log2(2.0 * balls[:, 2])), 0)
    floor = np.maximum(1.0 - _smoothstep(*cfg.ball_firm, _at(firm, balls)), cfg.vote_floor)
    out = np.column_stack([balls, c, level, floor]).astype(np.float32)
    return out[c > 0.02]


def _clear_rims(samples, balls, inner=0.0):
    """玉の中心から inner×半径 より外の、玉より小さい半径を読んだ標本を消す。"""
    samples = samples.copy()
    if len(samples) == 0 or len(balls) == 0:
        return samples
    near = cKDTree(samples[:, :2]).query_ball_point(balls[:, :2], 1.3 * balls[:, 2] + 1.0)
    for (x, y, r, c, *_), i in zip(balls, near):
        i = np.array(i, np.int64)
        d = np.hypot(samples[i, 0] - x, samples[i, 1] - y)
        samples[i[(d >= inner * r) & (d < 1.3 * r) & (samples[i, 2] < 0.7 * r)], 3] *= 1.0 - c
    return samples


def _normals(Y, edges, cfg):
    gx, gy = _grad(cv2.GaussianBlur(Y, (0, 0), cfg.pre_sigma))
    x, y, _ = edges
    g = np.maximum(np.hypot(gx[y, x], gy[y, x]), 1e-12)
    return gx[y, x] / g, gy[y, x] / g


_CENTRES = [(a, b) for a in np.arange(-8, 9) * 0.06 for b in np.arange(-8, 9) * 0.06 if a * a + b * b < 0.25]


def _roughness(Y, balls, enough=0.0):
    """玉の内側の、同心円では説明できない細かい模様の強さ (明るさに対する標準偏差) (N,)。ボケの中には細かい模様は残らない。

    enough を下回ったら、そこで計算をやめる (それより小さいことだけが分かる)。
    """
    r0 = float(np.median([b[2] for b in balls]))
    Y = Y.astype(np.float32)
    low = cv2.GaussianBlur(Y, (0, 0), 0.14 * r0)
    fine = (cv2.GaussianBlur(Y, (0, 0), max(0.04 * r0, 0.5)) - low) / np.maximum(low, 1e-5)
    out = np.zeros(len(balls))
    for i, (x, y, r) in enumerate(np.asarray(balls, np.float64)[:, :3]):
        y0, x0 = max(int(y - r), 0), max(int(x - r), 0)
        part = fine[y0:max(int(y + r) + 2, 0), x0:max(int(x + r) + 2, 0)]
        yy, xx = np.ogrid[y0:y0 + part.shape[0], x0:x0 + part.shape[1]]
        ys, xs = np.nonzero(np.hypot(xx - x, yy - y) < 0.8 * r)
        v, ys, xs = part[ys, xs], ys + y0, xs + x0
        if len(v) <= 8:
            continue
        out[i] = v.std()
        if out[i] > max(0.03, enough):          # 年輪の中心は玉の中心からずれるので、いちばんよく合う中心で差し引く
            for ex, ey in _CENTRES:
                k = np.hypot(xs - x - ex * r, ys - y - ey * r).astype(int)
                n = np.bincount(k)
                left = v - (np.bincount(k, v) / np.maximum(n, 1))[k]
                out[i] = min(out[i], np.sqrt((left * left).sum() / max(len(v) - (n > 0).sum(), 1)))
                if out[i] < enough:
                    break
    return out


def adds_light(Y, balls, rough=0.06):
    """玉として成り立つか (N,)。玉は背景に一様な光を足したものなので、内側のどこも、縁の段差ぶんより暗くはなりえない。

    瞳のように、明るい縁で囲まれていても中に暗い所がある物と、樹皮のように、内側に細かい模様がある物を除く。balls は x, y, r [Y の px]。

    dark / step は理屈では 1 以上。実写の玉 約 2700 個の最小は 0.77、瞳は 0.3〜0.73。
    rough は細かい模様の上限。元の大きさの実写で、樹皮・髪・瞳・服は 0.07 以上、玉の 99% は 0.06 以下。縮めた画像では低めに出る。
    """
    turn = np.arange(48) * (np.pi / 24)
    at_r = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.86, 1.15, 1.2)
    x, y, r = (np.asarray(balls, np.float32)[:, i][:, None] for i in range(3))
    if len(x) == 0:
        return np.zeros(0, bool)
    smooth = _roughness(Y, balls, rough) < rough
    Y = cv2.GaussianBlur(Y.astype(np.float32), (0, 0), 1.0)
    at = [cv2.remap(Y, (x + q * r * np.cos(turn)).astype(np.float32), (y + q * r * np.sin(turn)).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in at_r]
    step = np.median((at[5] + at[6] - at[7] - at[8]) / 2, axis=1)
    dark = np.percentile(np.concatenate(at[:6], 1), 5, axis=1)
    return (dark > 0.8 * step) & smooth


def _faint_rings(edges, balls, shape, cfg):
    """検出器が拾わない淡い玉を、近くの玉と同じ半径の輪として探す。戻り値は ball_samples と同じ形。

    edges は最も細かい段の全エッジ (x, y, r, 法線 x, 法線 y)。鋭いエッジから明るい側へ半径ぶん進んだ点に投票し、
    票の集まった点を中心とみなす。全周にわたって縁があり、輪の中に余計な線が少ないものだけを残す。
    """
    x, y, er, nx, ny = edges
    seeds = balls[(balls[:, 3] > 0.5) & (balls[:, 5] > 0.5)]
    if len(seeds) <= cfg.ball_neighbors:
        return balls[:0]
    balls, known = seeds, balls
    # 近くの玉の半径の平均。なだらかなので 16 px おきの格子で求める
    gy, gx = np.mgrid[:shape[0] // 16 + 1, :shape[1] // 16 + 1].astype(np.float32) * 16 + 8
    d2 = ((gx[..., None] - balls[:, 0]) ** 2 + (gy[..., None] - balls[:, 1]) ** 2) / (2 * cfg.ring_sigma ** 2)
    w = np.exp(d2.min(2, keepdims=True) - d2) * balls[:, 3]
    want = np.exp((w * np.log(balls[:, 2])).sum(2) / np.maximum(w.sum(2), 1e-9))[y // 16, x // 16]
    ok = (d2.min(2) < 2.0)[y // 16, x // 16] & (er < 0.5 * want)
    x, y, nx, ny, want = x[ok], y[ok], nx[ok], ny[ok], want[ok]
    if len(x) == 0:
        return balls[:0]
    votes, rad = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    # 玉は周りより明るいので、縁の勾配は必ず中心を向く
    for k in (1 - cfg.ring_r, 1.0, 1 + cfg.ring_r):
        cx, cy = (np.round(a + k * want * n).astype(int) for a, n in ((x, nx), (y, ny)))
        m = (cx >= 0) & (cy >= 0) & (cx < shape[1]) & (cy < shape[0])
        np.add.at(votes, (cy[m], cx[m]), 1.0 / want[m])
        np.add.at(rad, (cy[m], cx[m]), 1.0)
    votes, rad = cv2.GaussianBlur(votes, (0, 0), 1.5), cv2.GaussianBlur(rad, (0, 0), 1.5)
    r_min = float(want.min())
    peak = cv2.dilate(votes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r_min / 2) + 1,) * 2))
    cy, cx = np.nonzero((votes >= peak) & (votes > 0.05))
    order = np.argsort(-votes[cy, cx])[:4000]
    out, taken = [], known[:, :3].copy()
    cx, cy = cx[order], cy[order]
    guesses = rad[cy, cx] / votes[cy, cx]
    tree = cKDTree(np.column_stack([x, y]))
    edge = np.column_stack([x, y, nx, ny])
    for px, py, guess in zip(cx.astype(float), cy.astype(float), guesses):
        # 下で使うのは、中心から 1.1 r (r は guess の 1 + ring_r + 0.05 倍まで) より近いエッジだけ
        i = np.sort(tree.query_ball_point((px, py), 1.1 * (1.0 + cfg.ring_r + 0.05) * guess + 1.0))
        if len(i) < 8:
            continue
        x, y, nx, ny = edge[i].T
        dx, dy = x - px, y - py
        dist = np.hypot(dx, dy)
        on = np.abs(dist - guess) < (cfg.ring_r + 0.05) * guess
        on[on] = -(dx[on] * nx[on] + dy[on] * ny[on]) / np.maximum(dist[on], 1e-6) > 0.9
        if on.sum() < 8:
            continue
        r = float(np.median(dist[on]))
        on &= np.abs(dist - r) < max(0.06 * r, 1.0)
        turn = np.arctan2(dy[on], dx[on])
        cover = len(np.unique(((turn + np.pi) / (2 * np.pi) * 24).astype(int) % 24)) / 24
        clean = on.sum() / max(int((dist < 1.1 * r).sum()), 1)
        c = float(_smoothstep(*cfg.ring_cover, cover) * _smoothstep(*cfg.ring_clean, clean))
        c *= abs(r / guess - 1.0) < cfg.ring_r + 0.02
        if c > 0.02 and (np.hypot(taken[:, 0] - px, taken[:, 1] - py) > 0.5 * r).all():
            out.append((px, py, r, c, max(round(np.log2(2 * r)), 0), 1.0))
            taken = np.vstack([taken, [px, py, r]])
    return np.array(out, np.float32).reshape(-1, 6)


def _strands(edges, r_ball, shape, cfg):
    """玉の多い背景の前にある、髪や輪郭などの合焦した線を標本にする。最後の列は証拠の強さの負の値。

    玉の縁も合焦した線も単独では同じように鋭いが、玉の大きさの範囲で見ると、玉の縁は向きが一周し、髪や輪郭はそろう。
    """
    x, y, r, nx, ny = edges
    sharp = r < cfg.crowd_r
    x, y, r, nx, ny = x[sharp], y[sharp], r[sharp], nx[sharp], ny[sharp]

    def mean(v):
        a = np.zeros(shape, np.float32)
        a[y, x] = v
        return cv2.GaussianBlur(a, (0, 0), max(1.5 * r_ball, cfg.strand_px))[y, x]

    # 線の両側で勾配は逆を向くので、角度を 2 倍にして同じ向きとみなす
    along = np.hypot(mean(nx * nx - ny * ny), mean(2 * nx * ny)) / np.maximum(mean(1.0), 1e-6)
    e = _smoothstep(*cfg.strands, along)
    out = np.column_stack([x, y, r, cfg.strand_conf * e, np.zeros_like(r), -e]).astype(np.float32)
    return out[e > 0.02]


def measure_edges(Y, cfg=DEFAULT_CONFIG, balls=None):
    """全段の測定をまとめる。(N, 6): x, y, r [Y の px], 信頼度, 段, 玉ボケなら正 (ball_samples)・合焦した線なら負。balls は玉ボケ (N, 3): x, y, r [Y の px]。"""
    noise = noise_sigma(Y)
    out, es, edges0 = [], [], None
    for level in range(cfg.levels):
        f = 1 << level
        h, w = Y.shape[0] // f, Y.shape[1] // f
        if min(h, w) < 32:
            break
        # 端の余りを切り、画素の対応を正確に 1:f にする
        Yl = cv2.resize(Y[:h * f, :w * f], (w, h), interpolation=cv2.INTER_AREA)
        nl = cv2.resize(noise[:h * f, :w * f], (w, h), interpolation=cv2.INTER_AREA) / f
        k = min(level, 2)
        x, y, r, c, e, edges = _measure_level(Yl, nl, level, cfg, (es[level - k], 1 << k) if k else None)
        es.append(e)
        if level == 0:
            edges0 = edges
            normals = _normals(Yl, edges, cfg) if edges is not None else None
        out.append(np.stack([(x + 0.5) * f - 0.5, (y + 0.5) * f - 0.5, r * f, c, np.full_like(x, level), np.zeros_like(x)], 1))
    if not out:
        return np.zeros((0, 6), np.float32)
    samples = np.concatenate(out)
    if edges0 is None:
        return samples
    ratio, firm = _surroundings(samples, edges0, Y.shape, cfg)
    samples = _crowd_check(samples, ratio, cfg)
    if balls is not None and len(balls):
        # 玉自身の縁は鋭く読めるので、縁の輪だけを除いて、周りに合焦部があるかを見直す。円の内側に残る鋭い模様は、
        # 玉ではなく合焦した物である証拠なので、除かない
        rest = _clear_rims(samples, ball_samples(balls, ratio, firm, cfg), 0.75)
        trusted = ball_samples(balls, ratio, _surroundings(rest, edges0, Y.shape, cfg)[1], cfg)
        trusted = trusted[adds_light(Y, trusted, 0.048)]
        rings = _faint_rings((*edges0, *normals), trusted, Y.shape, cfg)
        rings = rings[adds_light(Y, rings, 0.048)]
        # 輪も、縁を除いてなお周りに鋭い標本が残るなら、合焦した模様の偶然の並びとみなす
        rest = _clear_rims(_clear_rims(samples, trusted), rings, 0.75)
        calm = 1.0 - _smoothstep(*cfg.ball_firm, _at(_surroundings(rest, edges0, Y.shape, cfg)[1], rings))
        rings[:, 3] *= calm
        rings[:, 5] = np.maximum(calm, cfg.vote_floor)
        trusted = np.concatenate([trusted, rings[rings[:, 3] > 0.02]])
        samples = _clear_rims(samples, trusted)
        if len(trusted) > cfg.ball_neighbors:
            trusted = np.concatenate([_strands((*edges0, *normals), float(np.median(trusted[:, 2])), Y.shape, cfg), trusted])
        samples = np.concatenate([samples, trusted])
    return samples


def _vote(samples, shape, cfg):
    """周囲の測定の重みつき中央値から外れた標本の信頼度を下げる。

    細い線や点光源のボケは、ディスクの縁がそのまま写るので縁だけ見ると本当に鋭い。
    1 本のエッジだけでは合焦部と区別できないため、周りの段差エッジが示す半径と比べる。
    """
    if cfg.vote_sigma <= 0 or len(samples) == 0:
        return samples
    q = 8
    h, w = shape[0] // q + 2, shape[1] // q + 2
    x, y = ((samples[:, i] / q + 0.5).astype(int) for i in (0, 1))
    is_ball = samples[:, 5] > 0
    v = np.log2(samples[:, 2] + 1.0)                      # 合焦側の比のばらつきを抑える下駄つき
    edges = np.arange(0.0, 8.0, 0.4)
    b = np.clip((v / 0.4).astype(int), 0, len(edges) - 1)
    hist = np.zeros((h, w, len(edges)), np.float32)
    w = sample_weight(samples, cfg) * np.where(is_ball, cfg.ball_vote, 1.0)
    np.add.at(hist, (y, x, b), w)
    for i in range(len(edges)):
        hist[..., i] = cv2.GaussianBlur(hist[..., i], (0, 0), cfg.vote_sigma / q, borderType=cv2.BORDER_CONSTANT)
    cum = np.cumsum(hist, 2)[y, x]
    k = (cum < 0.5 * cum[:, -1:]).sum(1).clip(0, len(edges) - 1)
    i = np.arange(len(k))
    lo = np.where(k > 0, cum[i, np.maximum(k - 1, 0)], 0.0)
    med = edges[k] + 0.4 * (0.5 * cum[:, -1] - lo) / np.maximum(cum[i, k] - lo, 1e-9)
    out = samples.copy()
    agree = np.exp(-0.5 * ((v - med) * np.log(2) / cfg.vote_width) ** 2)
    out[:, 3] *= np.maximum(agree, np.maximum(np.abs(samples[:, 5]), cfg.vote_floor))
    return out


def _remove_base_blur(samples, cfg):
    """合焦部にも残るボケ (AA フィルタ、デモザイク、縮小) を二乗で引く。"""
    r, c = samples[:, 2], samples[:, 3]
    good = c > 0.5
    if good.sum() < 50:
        return samples
    r_base = min(float(np.percentile(r[good], cfg.base_percentile)), cfg.r_base_max)
    out = samples.copy()
    out[:, 2] = np.sqrt(np.maximum(r * r - r_base * r_base, 0))
    return out


# ---- 深度との当てはめ -----------------------------------------------------------

def sample_weight(samples, cfg):
    return samples[:, 3] * np.exp2(cfg.level_gain * samples[:, 4])


def _weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])


def fit_depth(d, r, conf, w, cfg=DEFAULT_CONFIG):
    """r = a |d - d_f| の V 字を当てはめる。成り立たなければ None、成り立てば (a, d_f)。

    薄レンズの錯乱円は逆深度に比例し、Depth Pro の正規化逆深度は真の逆深度のアフィン変換なので V 字になる。
    """
    ok = (d > 0.02) & (d < 0.98) & (conf > 0.3)
    d, r, c = d[ok], r[ok], w[ok]
    if len(d) < 200:
        return None
    # 深度ごとの標本数の偏りで片側の枝だけに合わせないよう、深度の区間ごとに重みをそろえる。
    # ごく少数しか無い区間は持ち上げない
    b = np.minimum((d * 32).astype(int), 31)
    mass = np.bincount(b, c, 32)
    c = c / np.maximum(mass, max(0.05 * mass.max(), 1e-6))[b]
    tol = np.maximum(0.25 * r, 1.0)
    best = None
    for df in np.linspace(0.0, 1.0, 65):
        u = np.abs(d - df)
        far = u > 0.02
        if c[far].sum() <= 0:
            continue
        a = _weighted_median(r[far] / u[far], c[far] * u[far])
        e = np.abs(r - a * u) / tol
        cost = float((c * np.where(e < 1, 0.5 * e * e, e - 0.5)).sum())
        if best is None or cost < best[0]:
            best = (cost, a, df, float((c * (e < 1.5)).sum() / c.sum()))
    if best is None:
        return None
    _, a, df, inlier = best
    # 数の多い合焦部だけを見て「全面合焦」と判断しないよう、標本のある深度の範囲で最大のボケを見る
    seen = (np.nonzero(mass > 0.01 * mass.max())[0] + 0.5) / 32
    if inlier < cfg.depth_inlier_min or a * np.abs(seen - df).max() < 2.0:
        return None
    return a, float(df)


# ---- 画面全体への伝播 -----------------------------------------------------------

def _pull_push(num, den):
    """重みつきの値を粗い段へ集め、重みの無い所を粗い段の値で埋める。

    1 画素の重みは 1 で頭打ちにする。標本は合焦部に桁違いに多いので、数で決めるとボケの広い面まで合焦の値が流れ込む。
    """
    if max(num.shape) <= 2:
        return np.full_like(num, num.sum() / max(float(den.sum()), 1e-12))
    size = ((num.shape[1] + 1) // 2, (num.shape[0] + 1) // 2)
    n, d = (4.0 * cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (num, den))
    k = 1.0 / np.maximum(d, 1.0)
    up = cv2.resize(_pull_push(n * k, d * k), num.shape[::-1], interpolation=cv2.INTER_LINEAR)
    w = np.minimum(den, 1.0)
    return w * num / np.maximum(den, 1e-12) + (1.0 - w) * up


def _guide(Y, depth):
    lo, hi = np.percentile(Y, (1, 99.5))
    lo, hi = max(float(lo), 1e-5), max(float(hi), 2e-5)
    L = np.log(np.clip(Y, lo, hi) / lo) / np.log(max(hi / lo, 1.01))
    g = (L * 255).astype(np.uint8)
    if depth is None:
        return g
    d = (np.clip(depth, 0, 1) * 255).astype(np.uint8)
    return np.dstack([g, d, d])


def _color_guide(rgb, cfg):
    """明るさの近い背景と被写体を色でも分けるガイド。暗部の色はノイズなので、暗いほど無彩色に寄せる。"""
    a = cv2.GaussianBlur(np.maximum(np.nan_to_num(rgb), 0), (0, 0), 1.0)
    a = np.log2(a + 0.02 * max(float(np.percentile(a[..., 1], 99.5)), 1e-5))
    ch = [np.clip(128 + 255 * cfg.fgs_chroma * (a[..., c] - a[..., 1]), 0, 255).astype(np.uint8) for c in (0, 2)]
    return np.dstack([_guide(_luma(rgb), None), *ch])


def _fgs(guide, a, cfg):
    return cv2.ximgproc.fastGlobalSmootherFilter(guide, a.astype(np.float32), cfg.fgs_lambda, cfg.fgs_sigma * 255)


def propagate(samples, Y, depth=None, r_depth=None, cfg=DEFAULT_CONFIG, rgb=None):
    """エッジ上の測定を全画素へ。戻り値は (r [px], 信頼度)。"""
    num, den = np.zeros(Y.shape, np.float32), np.zeros(Y.shape, np.float32)
    if len(samples) == 0:
        return num, den
    is_ball = samples[:, 5] > 0
    # 玉は写っている円そのものを受け持つ (格子の正方形だと、玉のそばの合焦部へはみ出す)
    for x, y, r, c, *_ in samples[is_ball]:
        x0, y0 = max(int(x - r), 0), max(int(y - r), 0)
        box = np.s_[y0:int(y + r) + 1, x0:int(x + r) + 1]
        h, w = num[box].shape
        yy, xx = np.ogrid[y0:y0 + h, x0:x0 + w]
        part = np.float32(cfg.ball_weight * c) * ((xx - x) ** 2 + (yy - y) ** 2 <= r * r)
        num[box] += part * r
        den[box] += part
    edges = samples[~is_ball]
    for level in np.unique(edges[:, 4]).astype(int):
        q = edges[edges[:, 4] == level]
        # 粗い段の標本は、その段の 1 画素ぶんの面積を受け持つ
        f = 1 << int(level)
        n = np.zeros((-(-Y.shape[0] // f), -(-Y.shape[1] // f)), np.float32)
        d = n.copy()
        at = (np.round(q[:, 1]).astype(int) // f, np.round(q[:, 0]).astype(int) // f)
        np.add.at(n, at, q[:, 3] * q[:, 2])
        np.add.at(d, at, q[:, 3])
        for full, part in ((num, n), (den, d)):
            full += np.repeat(np.repeat(part, f, 0), f, 1)[:Y.shape[0], :Y.shape[1]]
    measured = den.copy()
    if r_depth is not None:
        num, den = num + cfg.depth_weight * r_depth, den + cfg.depth_weight
    fill = _pull_push(num, den)
    num, den = num / (1.0 + den), den / (1.0 + den)      # 重みを頭打ちにする (同じ理由)
    guide = _guide(Y, depth) if depth is not None or rgb is None else _color_guide(rgb, cfg)
    r = _fgs(guide, num + cfg.fill_weight * fill, cfg) / np.maximum(_fgs(guide, den + cfg.fill_weight, cfg), 1e-9)
    # 半径を広げるときに、細い髪や輪郭の線まで背景の半径になるのを防ぐ
    line = np.zeros(Y.shape, np.float32)
    s = samples[samples[:, 5] < 0]
    np.maximum.at(line, (np.round(s[:, 1]).astype(int).clip(0, Y.shape[0] - 1),
                         np.round(s[:, 0]).astype(int).clip(0, Y.shape[1] - 1)), -s[:, 5])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.guard_px + 1,) * 2)
    r = r * (1.0 - cv2.GaussianBlur(_smoothstep(*cfg.guard, cv2.dilate(line, k)), (0, 0), 0.7))
    ev = np.maximum(_fgs(guide, measured, cfg), 0)
    return np.maximum(r, 0), ev / (ev + cfg.fill_weight)


# ---- 入口 -----------------------------------------------------------------------

def estimate_defocus(img, depth=None, config=DEFAULT_CONFIG, balls=None):
    """元画像 (H, W, 3) リニアからボケ半径のマップを作る。

    depth  正規化逆深度 (近=1、遠=0) か None
    balls  検出した玉ボケ (N, 3): x, y, 半径 [元画像 px] か None。本体では cores.bokeh_refine の検出結果を渡す
    """
    Y = _resize_long(_luma(img), config.long_side)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    long_side = float(max(Y.shape))
    if balls is not None:
        balls = np.asarray(balls, np.float32).reshape(-1, 3) * (long_side / max(np.shape(img)[:2]))
    samples = _remove_base_blur(_vote(measure_edges(Y, config, balls), Y.shape, config), config)

    r_depth = p_front = focus = None
    if depth is not None and len(samples):
        depth = np.asarray(depth, np.float32)
        depth = cv2.resize(depth[..., 0] if depth.ndim == 3 else depth, Y.shape[::-1], interpolation=cv2.INTER_AREA)
        # Depth Pro の境界は数 px ずれるので、画像の輪郭に合わせる
        depth = cv2.ximgproc.guidedFilter(_guide(Y, None).astype(np.float32) / 255, depth, 8, 1e-3)
        x, y = (np.round(samples[:, i]).astype(int) for i in (0, 1))
        # 深度の段差のそばの標本は、位置ずれのせいでどちら側の深度か決められないので使わない
        k = np.ones((13, 13), np.uint8)
        step = (cv2.dilate(depth, k) - cv2.erode(depth, k))[y, x]
        conf_fit = np.where(step < config.depth_step_max, samples[:, 3], 0)
        fit = fit_depth(depth[y, x], samples[:, 2], conf_fit, sample_weight(samples, config), config)
        if fit is not None:
            a, focus = fit
            r_depth = a * np.abs(depth - focus)
            # 深度の誤差 (0.03 程度) のぶん、ピント面の近くでは前後を断定しない
            p_front = _smoothstep(-0.03, 0.03, depth - focus).astype(np.float32)
    if focus is None:
        depth = None
        p_front = np.zeros(Y.shape, np.float32)

    rgb = _resize_long(np.asarray(img, np.float32)[..., :3], config.long_side) if np.ndim(img) == 3 else None
    r, conf = propagate(samples, Y, depth, r_depth, config, rgb)
    samples = samples.copy()
    samples[:, 2] /= long_side
    return DefocusMap((r / long_side).astype(np.float32), conf.astype(np.float32), p_front, focus, samples)
