"""玉ボケ補正（Bokeh Refine）: 玉ボケの年輪・もやもやの除去と縁の計測。

Kivy 非依存の純関数群。入力は float32 ProPhoto リニア（HDR で 1.0 超あり）。
値のクリップやガンマは一切行わない。設計は docs/bokeh-refine-design.md を参照。

構成:
  analyze()  段階 A-E, G（検出 -> 幾何 -> 滑らかなモデル -> テンプレート -> 信頼度 -> 縁の計測）
  render()   段階 F（差分の描き直し）。玉ボケの支持域の外は入力とビット単位で一致する
  refine_bokeh()  1 件キャッシュ付きの便利関数（強さだけを動かしたときは render だけ再実行）
"""
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares, nnls
from scipy.special import erfc

from cores import psf_restoration

# ProPhoto の輝度係数
_LUMA = (0.2880, 0.7119, 0.0001)

DEBUG_DIR_ENV = "PLATYPUS_BOKEH_REFINE_DEBUG_DIR"

GEOM_TOL1_REL = 0.02          # 円の当てはめの許容誤差（半径に対する割合）。絞り羽根の多角形（9 枚で半径の約 6%）に合わせて広げる余地
GEOM_TOL2_REL = 0.01
MIN_RADIUS = 8.0              # これ未満の玉ボケは対象外 [px]
FULL_CONF_RADIUS = 16.0       # 8 -> 16 px で信頼度を線形に 0 -> 1
MIN_VISIBILITY = 0.6          # 縁の可視率の下限
MIN_CONTRAST = 0.25           # 局所コントラスト（log）の下限
MAX_CANDIDATES = 3000
MAX_REJECTED_RECORDS = 400    # デバッグ表示用に残す、幾何の途中で落ちた候補の上限
OVERLAP_MAX = 0.15            # 支持域の重なりがこれを超える玉ボケは対象外
CLIP_FRAC_MAX = 0.5           # 白飛び率がこれ以上の玉ボケは対象外
MIN_CLIP_LEVEL = 0.3          # これ未満のスパイクは飽和ではない
CLIP_REL = 0.9                # 飽和レベルのこの倍以上を白飛びとみなす
OUTLIER_T = 0.3               # 残差テクスチャの絶対値がこれを超えるセルを外れ値とする
OUTLIER_FRAC_MAX = 0.05       # 外れ値のセルの割合がこれを超える玉ボケは対象外
DETAIL_STD_MAX = 0.15         # 残差テクスチャの std がこれを超えたら本物のディテール
CONC_STD_MAX = 0.10           # テンプレートなしのとき、同心円成分の std の上限
MIN_TEMPLATE_DISCS = 3
L_FLOOR = 1e-4                # log 輝度の下限（暗部ノイズで log が暴れないように）
N_RAYS = 180
GRID = 128                    # テンプレートの正規化グリッド
N_RBIN = 64                   # 同心円成分の半径方向ビン数
N_POLY = 5                    # 半径方向の偶数次多項式 rho^0, 2, ..., 8
EDGE_1090 = 2.0 * 1.2815515655446004   # erf 縁の 10-90% 幅 = 2.563 sigma

# 実写（Pentax K-5 + Tamron 28-75 の JPEG）で未検証 / 色崩れのため保留中の実験機能（docs/bokeh-refine-design.md §9, §10）。
# False のとき、該当の経路は analyze() で一切実行しない（Hough の再探索・クラスタのフィット・Smooth の描き直しデータ・縁の弱い孤立円の受理）。
ENABLE_SMOOTH = False         # Smooth モード（render の smooth_strength も無視する）
ENABLE_CLUSTERS = False       # 重なった玉ボケのクラスタ（Hough での再探索を含む）
ENABLE_WEAK_RIM = False       # 縁の弱い（可視率 WEAK_VIS 以上）孤立した玉ボケの受理

# --- Smooth モード（玉ボケごとの内部の平滑化。テンプレートに依存しない、美的で非物理的な補正）
SMOOTH_SIGMA_N = 1.2          # 残す粒状感の上限スケール。帯域制限 B = ガウシアン(sigma) [px]（センサーノイズ・粒状の 1-2 px は残す）
SMOOTH_BASIS_NANG = 1         # Smooth 用の基準モデルの角度項（1 = 1 次の傾きだけ、7 列）。13 列の K は低次のもやもやを 3 割近く吸収してしまう
SMOOTH_BANDLIMIT_BIG = False
SMOOTH_KNOT_MIN = 6
SMOOTH_KNOT_PX = 3.0          # 基準モデルの半径方向のスプラインの節の間隔 [px]（6-24 個）
SMOOTH_FIT_PIXELS = 2500      # Smooth 用の基準モデルの当てはめに使う画素数の上限（7 パラメータなので十分）
SMOOTH_DETAIL_STD_MAX = 0.35  # Smooth の対象にする残差テクスチャの std の上限（テクスチャ側は 0.15）
SMOOTH_FULL_CONTRAST = 0.6    # log コントラストがこれ以上で信頼度のコントラスト項が 1（MIN_CONTRAST で 0）
SMOOTH_REL_FULL = 0.25        # 中間帯域の残差 rms / 玉ボケの明るさ がこれ以下なら重み 1（合成のもやもやは 8-15%）
SMOOTH_REL_ZERO = 0.45        # これ以上なら 0
SMOOTH_IGNORE_BETA = True     # beta が基準を大きく超える玉ボケ（丸い字形）でも Smooth の対象から外さない（外す根拠は縁の比・ピント構造のゲート）
# 縁の帯: 縁から内側へ max(MIN_BAND, SIG_K x sigma) は触らず、RAMP かけて 0 -> 1。縁の外側は SKIRT_K x sigma まで触らない（クラスタ用）
SMOOTH_RIM_MIN_BAND = 0.5
SMOOTH_RIM_SIG_K = 0.6
SMOOTH_RIM_RAMP = 1.0
SMOOTH_SKIRT_K = 1.5

# ピントの合ったディテール（枝・文字）の保護。帯域は残差の DoG: 細かい帯域 FINE_BAND、中間帯域 MID_BAND_MIN ... r/MID_BAND_DIV
FINE_BAND = (0.7, 1.5)        # sigma [px]
MID_BAND_MIN = 1.5
MID_BAND_DIV = 4.0
# (1) 細かい帯域 / 中間帯域のエネルギー比 q（ノイズ床を引いた後）。ガウス相関のもやもや（合成テストの 8-20% r）では 0.003-0.4、
#     ピントの合った構造は中間帯域と同程度かそれ以上の細かい成分を持つので q ~ 1 以上。0.25 以下は重み 1、0.75 以上は重み 0
GATE_Q_FULL = 0.25
GATE_Q_ZERO = 0.75
# (2) 細かい帯域で |x| > TAIL_K x (ロバストな sigma) の画素（鋭い線）とその周囲 TAIL_DILATE px（B の台 3 sigma）は触らない。
#     保護された面積の割合が PROTECT_FRAC_FULL 以下なら重み 1、PROTECT_FRAC_ZERO 以上なら玉ボケごとスキップ（密な文字・模様）。
#     検出は縁から RIM_FAR_MIN 以上、隠れた縁から HIDDEN_RIM_FAR 以上離れた画素で行う（縁の位置誤差の残差を鋭い構造と誤認しない）
TAIL_K = 4.5
TAIL_DILATE = 3
PROTECT_FRAC_FULL = 0.04
PROTECT_FRAC_ZERO = 0.20
RIM_FAR_MIN = 3.0
HIDDEN_RIM_FAR = 8.0
# (3) 玉ボケの外側の環の構造: 前ボケの内側には背景の構造がそのまま加算されて見え、もやもやと区別できない。
#     環（縁から max(ANN_GAP, ANN_GAP_REL x r) の外側、幅 ANN_WIDTH_REL x r + 4 px）の中間帯域(DoG 1.5-4 px)の局所 rms が、
#     センサーノイズの ANN_K 倍（ノイズのない画像では玉ボケの明るさの ANN_REL）を超える画素の割合が ANN_FRAC_FULL 以下なら重み 1、ANN_FRAC_ZERO 以上なら 0
ANN_GAP = 6.0
ANN_GAP_REL = 0.3
ANN_WIDTH_REL = 0.25
ANN_K = 3.0
ANN_Q = 1.0                   # 細かい帯域 / 中間帯域の局所エネルギー比がこれ以上（ピントの合った細い構造は細かい帯域が中間帯域と同程度以上。実写のボケの縁・葉は 0.3-0.9）
ANN_REL = 0.02                # 細かい帯域の rms が玉ボケの明るさのこの割合を超える（JPEG のシャープネスの縁取りより大きい）
ANN_FRAC_FULL = 0.30
ANN_FRAC_ZERO = 0.60

# --- 重なった玉ボケ（クラスタ）
CLUSTER_MIN_VIS = 0.35        # クラスタの玉ボケの縁の可視率の下限（見えない弧が隣の玉ボケの内側にあるときだけ）
CLUSTER_GAP = 2.0             # 円の間のすき間がこの値 [px] 未満の候補を同じクラスタとみなす（中心距離 < r_i + r_j + 2）
CLUSTER_MAX_MEMBERS = 12      # これより大きい連結成分は従来どおり個別に扱う
CLUSTER_MIN_VALID = 0.08      # クラスタの玉ボケは、t を測れたセルの割合がこれ以上あれば Smooth の対象にする（テクスチャは 0.3 以上）
CLUSTER_BASIS_NANG = 0        # クラスタの玉ボケのモデルの角度項（0 = 半径方向だけ）。重なり部分は隣のモデルとの分離が効かず、傾きまで持つともやもやを吸収しすぎる
CLUSTER_ITERS = 5             # 交互最適化の回数
CLUSTER_DOMINANT = 0.5        # クラスタの玉ボケ k のテクスチャ補正は、k のモデルが合計の 50% を超える領域だけ
PLATEAU_MAX = 0.8             # 低可視率の候補の内部の平坦さ (p90 - p10) / 中央値 の上限（文字・模様の塊を玉ボケとみなさない）
CLUSTER_RIM_RANGE = (0.4, 2.5)  # 低可視率の候補の縁の比の範囲（RIM_RATIO_RANGE と同じ物理的な範囲。クラスタ専用の定数）
NEIGHBOR_EVIDENCE = 0.5       # 環の明るい部分（上位 10%）と暗い部分（下位 25%）の差が、玉ボケのコントラスト（log）のこの割合以上なら隣に光がある
HOUGH_NEIGHBOR_REL = 1.6      # 隣の疑いがあるとき、Hough の探索範囲は玉ボケの半径のこの倍
HOUGH_BLOB_MIN_R = 20.0       # この半径以上の候補が、円に合わない / 円がずっと小さいとき、重なった玉ボケの塊として Hough で個々の円を探す
HOUGH_BLOB_RATIO = 0.75       # 当てはめた円の半径が候補の半径のこの割合未満なら塊
HOUGH_ROI_REL = 1.35          # Hough の探索範囲 = 候補の半径のこの倍
HOUGH_ROI_MAX = 130           # 探索範囲の半幅の上限 [px]
HOUGH_RMAX = 64               # 探す円の半径の上限 [px]
HOUGH_VOTES = 20              # cv2.HoughCircles の param2（投票数）
HOUGH_RMAX_REL = 0.8          # 探す円の半径の上限 = 候補の半径のこの倍（塊は個々の円より大きい）
HOUGH_SEEDS_PER_BAND = 3
HOUGH_MAX_BLOBS = 150
WEAK_VIS = 0.40              # 縁の弱い孤立した玉ボケの縁の可視率の下限
WEAK_NESTED = 0.5            # 縁の弱い円が、縁のはっきりした玉ボケに面積のこの割合以上含まれるなら捨てる
WEAK_CONTRAST = 0.40         # log コントラストの下限
HIDDEN_MARGIN = 1.5           # 見えない弧の点が隣の円の内側とみなす余裕 [px]
HIDDEN_MAX_OVERLAP = 0.80     # 自分の面積のこれを超える割合が隣の円に含まれるなら、その隣は「縁を隠している」とはみなさない

# 解析器のログ用タイミング（最後の analyze の内訳）
last_timings = {}


# ------------------------------------------------------------------ データ構造
@dataclass
class BokehDisc:
    cx: float
    cy: float
    radius: float
    accepted: bool = False
    reasons: list = field(default_factory=list)
    sign: int = 1                  # +1 後ボケ / -1 前ボケ
    beta: float = 0.0
    weight: float = 0.0
    visibility: float = 0.0
    contrast: float = 0.0
    clipped_frac: float = 0.0
    overlap_frac: float = 0.0
    rim_ratio: float = float("nan")
    edge_width: float = float("nan")      # 10-90% 幅 [px]
    corr_template: float = 0.0
    corr_concentric: float = 0.0
    detail_std: float = 0.0
    conc_std: float = 0.0
    cluster_id: int = -1                  # 重なった玉ボケのクラスタ番号（-1 = 孤立）
    vis_eff: float = 0.0                  # 見えない弧のうち隣の玉ボケの内側にあるぶんを足した可視率
    smooth_ok: bool = False               # Smooth モードの対象（テンプレートとは無関係）
    smooth_weight: float = 0.0            # Smooth モードの幾何的な信頼度 x ピントの合ったディテールのゲート
    smooth_gate: float = 1.0
    fine_mid_q: float = float("nan")      # 細かい帯域 / 中間帯域のエネルギー比（ゲートの診断値）
    protect_frac: float = 0.0
    radii: tuple = (0.0, 0.0, 0.0)        # チャンネル別の半径
    tex_shift: float = 0.0                # テクスチャ用半径の縁からのずれ [px]（テンプレートとの位置合わせ）
    sigmas: tuple = (0.0, 0.0, 0.0)       # チャンネル別の縁の幅（erf sigma）
    roi: tuple = None                     # (y0, y1, x0, x1)
    support: np.ndarray = None            # ROI 内の支持域マスク(bool)
    k_smooth: np.ndarray = None           # (3, h, w) 滑らかな玉ボケモデル
    tau: np.ndarray = None                # (3, h, w) 除去するテクスチャ（相対）
    edge_weight: np.ndarray = None        # (h, w) 縁のテーパー x 白飛びフェザー x 重なり除外
    t_grid: np.ndarray = field(default=None, repr=False)
    t_valid: np.ndarray = field(default=None, repr=False)
    conc_profile: np.ndarray = field(default=None, repr=False)
    rres: np.ndarray = field(default=None, repr=False)
    _fit: dict = field(default=None, repr=False)
    _T: np.ndarray = field(default=None, repr=False)     # この玉ボケ自身を除いたテンプレート


@dataclass
class BokehAnalysis:
    shape: tuple
    discs: list = field(default_factory=list)
    template: np.ndarray = None           # (GRID, GRID) 正規化座標のテンプレート T。無ければ None
    template_count: np.ndarray = None
    clip_levels: list = None
    rim_fit: tuple = None                 # 縁の幅の大域フィット (k, c): 幅^2 = (k r)^2 + c^2 [10-90%, px]
    rim_ratio_back: float = float("nan")
    rim_ratio_front: float = float("nan")
    n_candidates: int = 0
    timings: dict = field(default_factory=dict)
    smooth_units: list = field(default_factory=list)     # Smooth モードの描き直し用データ（孤立した玉ボケ 1 個 / クラスタ 1 個）
    n_clusters: int = 0
    cluster_sizes: list = field(default_factory=list)

    @property
    def accepted(self):
        return [d for d in self.discs if d.accepted]

    @property
    def usable(self):
        """テクスチャまたは Smooth モードで補正できる玉ボケ。"""
        return [d for d in self.discs if d.accepted or (d.smooth_ok and d.smooth_weight > 0)]

    @property
    def smooth_active(self):
        return [u for u in self.smooth_units if u.get("active")]

    @property
    def n_clustered(self):
        return sum(1 for d in self.usable if d.cluster_id >= 0)

    @property
    def n_isolated(self):
        return sum(1 for d in self.usable if d.cluster_id < 0)

    @property
    def n_back(self):
        return sum(1 for d in self.usable if d.sign > 0)

    @property
    def n_front(self):
        return sum(1 for d in self.usable if d.sign < 0)

    @property
    def active(self):
        return [d for d in self.discs if d.accepted and d.weight > 0 and d.k_smooth is not None]


# ------------------------------------------------------------------ 基本ユーティリティ
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _luma(img):
    y = img[..., 0] * np.float32(_LUMA[0])
    y += img[..., 1] * np.float32(_LUMA[1])
    y += img[..., 2] * np.float32(_LUMA[2])
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def _log_floor(y, eps=L_FLOOR):
    """log(Y + eps)。eps は暗部のノイズで log が暴れないように、ノイズ標準偏差の 2 倍程度にする。"""
    return np.log(np.maximum(y, np.float32(0.0)) + np.float32(eps))


def _noise_y(img):
    """画像全体の輝度ノイズの標準偏差（平坦部のラプラシアン MAD）。"""
    try:
        sigma, _ = psf_restoration.estimate_noise(img)
        sy = math.sqrt(sum((w * float(sg)) ** 2 for w, sg in zip(_LUMA, sigma)))
    except Exception:
        sy = 0.0
    return sy if np.isfinite(sy) else 0.0


def _noise_eps(img):
    return float(np.clip(2.0 * _noise_y(img), L_FLOOR, 0.02))


def _roi_box(cx, cy, half, shape):
    H, W = shape[:2]
    x0 = max(0, int(math.floor(cx)) - half)
    x1 = min(W, int(math.floor(cx)) + half + 1)
    y0 = max(0, int(math.floor(cy)) - half)
    y1 = min(H, int(math.floor(cy)) + half + 1)
    return y0, y1, x0, x1


# ------------------------------------------------------------------ A. 候補の検出
def _detect_candidates(Y, eps, r_min=MIN_RADIUS, max_candidates=MAX_CANDIDATES):
    """縮小画像（オクターブ）上の正規化 LoG で玉ボケ候補を検出する。(x, y, r, score) の配列を返す。"""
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
        L0 = _log_floor(cur, eps)
        stack = []
        for rd in rs_down:
            sg = rd / math.sqrt(2.0)
            g = cv2.GaussianBlur(L0, (0, 0), sg, borderType=cv2.BORDER_REFLECT)
            lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)
            stack.append(-(sg * sg) * lap)
        # 3x3x3 の局所極大（空間は cv2.dilate、スケール方向は隣の段と比較）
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
        stack = np.stack(stack)
        peaks = np.stack(peaks)
        js, ys, xs = np.nonzero(peaks)
        for j, yy, xx in zip(js, ys, xs):
            rd = float(rs_down[j])
            rf = rd * d
            if rf < r_min * 0.75 or rf > r_max * 1.3:
                continue
            # 局所コントラスト: 内側の中央値 - 外側リングの中央値（log）
            hw = int(math.ceil(1.6 * rd)) + 1
            y0, y1 = max(0, yy - hw), min(L0.shape[0], yy + hw + 1)
            x0, x1 = max(0, xx - hw), min(L0.shape[1], xx + hw + 1)
            win = L0[y0:y1, x0:x1]
            gy, gx = np.mgrid[y0:y1, x0:x1]
            dist = np.hypot(gx - xx, gy - yy)
            inner = win[dist < 0.8 * rd]
            ring = win[(dist > 1.15 * rd) & (dist < 1.5 * rd)]
            if inner.size < 3 or ring.size < 4:
                continue
            if float(np.median(inner) - np.median(ring)) < MIN_CONTRAST * 0.9:
                continue
            out.append(((xx + 0.5) * d - 0.5, (yy + 0.5) * d - 0.5, rf, float(stack[j, yy, xx])))
    if not out:
        return np.zeros((0, 4), np.float64)
    arr = np.array(out, np.float64)
    arr = arr[np.argsort(-arr[:, 3])]
    arr = _nms_candidates(arr)
    return arr[:max_candidates]


def _nms_candidates(arr):
    """スコア順に、中心が近く半径も近い候補（オクターブ違いの重複）を落とす。"""
    if len(arr) < 2:
        return arr
    from scipy.spatial import cKDTree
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


def _hough_seeds(Y, eps, x0, y0, r0):
    """重なった玉ボケの塊として検出された候補（半径 r0）の周辺で、個々の円を Hough 変換で探す。(x, y, r) のリスト（強い順）。
    LoG は重なった玉ボケを 1 つの大きな塊にまとめてしまい、個々の玉ボケの候補が残らないことがある。"""
    H, W = Y.shape
    half = int(min(HOUGH_ROI_REL * r0, HOUGH_ROI_MAX)) + 6
    by0, by1, bx0, bx1 = _roi_box(x0, y0, half, (H, W))
    roi = Y[by0:by1, bx0:bx1]
    if min(roi.shape) < 24:
        return []
    L = _log_floor(cv2.GaussianBlur(roi, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT), eps)
    lo, hi = np.percentile(L, [2, 98])
    if hi - lo < 0.3:
        return []
    g8 = np.clip((L - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    rmax = int(min(HOUGH_RMAX_REL * r0, HOUGH_RMAX))
    g8h = cv2.resize(g8, (g8.shape[1] // 2, g8.shape[0] // 2), interpolation=cv2.INTER_AREA)
    out = []
    lo_r = int(MIN_RADIUS)
    while lo_r < rmax:
        # 半径をオクターブごとに分けて探す（大きい円は投票数が多く、小さい円を押しのけるため）。半径 16 px 以上は半分の解像度で十分
        hi_r = min(2 * lo_r, rmax)
        half_res = lo_r >= 16
        k = 2 if half_res else 1
        res = cv2.HoughCircles(g8h if half_res else g8, cv2.HOUGH_GRADIENT, dp=1, minDist=6 // k, param1=60,
                               param2=HOUGH_VOTES // k, minRadius=lo_r // k, maxRadius=max(hi_r // k, lo_r // k + 2))
        if res is not None:
            out.extend((float(c[0] * k + bx0), float(c[1] * k + by0), float(c[2] * k)) for c in res[0][:HOUGH_SEEDS_PER_BAND])
        lo_r = hi_r
    return out


# ------------------------------------------------------------------ B. 幾何フィット
def _circle_from_3(p):
    """p: (m, 3, 2)。バッチで 3 点を通る円 (ux, uy, R) を返す。"""
    ax, ay = p[:, 0, 0], p[:, 0, 1]
    bx, by = p[:, 1, 0], p[:, 1, 1]
    cx, cy = p[:, 2, 0], p[:, 2, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    R = np.hypot(ax - ux, ay - uy)
    return ux, uy, R, np.abs(d) > 1e-6


def _safe_solve(M, v):
    """小さい正規方程式の解。特異・非有限でも例外を出さず、最小二乗解（最小ノルム）へ戻す。"""
    try:
        c = np.linalg.solve(M, v)
        if np.all(np.isfinite(c)):
            return c
    except np.linalg.LinAlgError:
        pass
    M = np.nan_to_num(M)
    v = np.nan_to_num(v)
    try:
        return np.linalg.lstsq(M, v, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.zeros(M.shape[1], dtype=np.float64)


def _solve_small(A, y, w=None):
    """列数の少ない（3 列程度）最小二乗を正規方程式で解く。"""
    if w is not None:
        Aw = A * w[:, None]
        M = Aw.T @ A
        v = Aw.T @ y
    else:
        M = A.T @ A
        v = A.T @ y
    M = M + (1e-12 * float(np.trace(M)) + 1e-300) * np.eye(M.shape[0])
    return _safe_solve(M, v)


def _kasa(pts):
    """代数的な円フィット（重心まわりで解く）。(cx, cy, R)"""
    mx, my = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    x, y = pts[:, 0] - mx, pts[:, 1] - my
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    a, c, k = _solve_small(A, x * x + y * y)
    return a + mx, c + my, math.sqrt(max(k + a * a + c * c, 1e-12))


def _geom_refine(pts, c0, tol):
    """Kasa の結果を幾何的な最小二乗（Gauss-Newton）で磨く。"""
    cx, cy, R = c0
    for _ in range(4):
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        dist = np.hypot(dx, dy)
        dist = np.maximum(dist, 1e-9)
        res = dist - R
        J = np.stack([-dx / dist, -dy / dist, -np.ones_like(dist)], 1)
        try:
            step = _solve_small(J, -res)
        except np.linalg.LinAlgError:
            break
        cx, cy, R = cx + step[0], cy + step[1], R + step[2]
        if np.abs(step).max() < 1e-4:
            break
    return cx, cy, R


def _ransac_circle(pts, r_hint, tol, rng, c_hint=None, n_iter=120, r_range=(0.5, 1.7)):
    """pts: (n, 2)。戻り値 (cx, cy, R, inlier_mask) または None。"""
    n = len(pts)
    if n < 12:
        return None
    idx = rng.integers(0, n, size=(n_iter, 3))
    tri = pts[idx]
    ux, uy, R, ok = _circle_from_3(tri)
    ok &= np.isfinite(R) & (R > r_range[0] * r_hint) & (R < r_range[1] * r_hint)
    if c_hint is not None:
        ok &= np.hypot(ux - c_hint[0], uy - c_hint[1]) < 0.6 * r_hint
    if not ok.any():
        return None
    ux, uy, R = ux[ok], uy[ok], R[ok]
    res = np.abs(np.hypot(pts[None, :, 0] - ux[:, None], pts[None, :, 1] - uy[:, None]) - R[:, None])
    inl = res < tol
    score = inl.sum(1) - 1e-3 * np.minimum(res, tol).sum(1) / tol
    b = int(np.argmax(score))
    mask = inl[b]
    c = (ux[b], uy[b], R[b])
    for _ in range(3):
        if mask.sum() < 6:
            return None
        c = _kasa(pts[mask])
        c = _geom_refine(pts[mask], c, tol)
        dist = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        mask = np.abs(dist - c[2]) < tol
    if mask.sum() < 6:
        return None
    c = _geom_refine(pts[mask], c, tol)
    dist = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    mask = np.abs(dist - c[2]) < tol
    return c[0], c[1], c[2], mask


def _edge_points(P, cx, cy, r_lo, r_hi, step, sigma_s, drop_w, min_drop=0.15):
    """放射線上で、輝度（リニア）の半径方向勾配が最も負になる点（サブピクセル）。
    線形の勾配なので erf の縁では 50% の位置に一致する（log の勾配は裾の外側へずれる）。
    放射線ごとに内側・外側の代表値で 0-1 に正規化してから探す。
    戻り値: (xs, ys, valid[N_RAYS], re[N_RAYS], gmax[N_RAYS])"""
    h, w = P.shape
    th = (np.arange(N_RAYS) + 0.5) * (2.0 * math.pi / N_RAYS)
    ns = int(math.ceil((r_hi - r_lo) / step)) + 1
    rs = r_lo + step * np.arange(ns)
    mx = (cx + np.cos(th)[:, None] * rs[None, :]).astype(np.float32)
    my = (cy + np.sin(th)[:, None] * rs[None, :]).astype(np.float32)
    inb = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    prof = cv2.remap(P, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = max(2, ns // 5)
    inner = np.median(prof[:, :q], axis=1)
    outer = np.median(prof[:, -q:], axis=1)
    span = inner - outer
    good_span = span > 1e-6 + 0.05 * np.abs(inner)
    n = (prof - outer[:, None]) / np.where(good_span, span, 1.0)[:, None]
    sm = ndi.gaussian_filter1d(n, max(sigma_s / step, 0.5), axis=1, mode="nearest")
    g = np.gradient(sm, step, axis=1)
    lo = 2
    hi = ns - 2
    if hi - lo < 3:
        return None
    k = np.argmin(g[:, lo:hi], axis=1) + lo
    ri = np.arange(N_RAYS)
    g0, gm, gp = g[ri, k], g[ri, k - 1], g[ri, k + 1]
    den = gm - 2 * g0 + gp
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = np.where(den > 1e-12, 0.5 * (gm - gp) / den, 0.0)
    dl = np.clip(dl, -1, 1)
    re = rs[k] + dl * step
    # 端の落差（内側 - 外側、正規化後）が小さい放射線は縁なしとみなす
    off = max(1, int(round(drop_w / step)))
    i_in = np.clip(k - off, 0, ns - 1)
    i_out = np.clip(k + off, 0, ns - 1)
    drop = sm[ri, i_in] - sm[ri, i_out]
    valid = good_span & (drop >= min_drop) & inb[ri, k] & inb[ri, i_out] & (k > lo) & (k < hi - 1)
    xs = cx + np.cos(th) * re
    ys = cy + np.sin(th) * re
    return xs, ys, valid, re, -g0


def _fit_geometry_impl(Y, img, clip_levels, eps, x0, y0, r0, rng):
    """候補 1 個の幾何フィット。戻り値 (geom or None, reason, partial)。partial は円が決まった後に落ちた場合の (cx, cy, R)。"""
    H, W = Y.shape
    half = int(math.ceil(1.75 * r0)) + 4
    by0, by1, bx0, bx1 = _roi_box(x0, y0, half, (H, W))
    roi = Y[by0:by1, bx0:bx1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return None, "roi", None
    Ys = cv2.GaussianBlur(roi, (0, 0), 0.8, borderType=cv2.BORDER_REFLECT)
    L = _log_floor(Ys, eps)
    cx, cy = x0 - bx0, y0 - by0

    # パス 1: 候補の半径の周辺で粗く
    step = max(0.25, 0.85 * r0 / 300.0)
    ep = _edge_points(Ys, cx, cy, 0.6 * r0, 1.45 * r0, step, max(0.8, 0.004 * r0), max(2.0, 0.05 * r0))
    if ep is None:
        return None, "edge", None
    xs, ys, valid, _, gmax = ep
    pts = np.stack([xs, ys], 1)[valid]
    tol1 = max(1.0, GEOM_TOL1_REL * r0)
    c1 = _ransac_circle(pts, r0, tol1, rng, c_hint=(cx, cy))
    if c1 is None:
        return None, "circle", None
    ucx, ucy, R, _ = c1
    if R < 0.5 * MIN_RADIUS:
        return None, "radius", None

    # パス 2: 精密な中心から、半径の周辺を細かく（縁のにじみ sigma ≈ 1/(sqrt(2 pi) g_max) の 3.5 倍を含める）
    gv = gmax[valid]
    sig_e = float(1.0 / (2.5066 * max(float(np.median(gv)), 1e-3))) if gv.size else 1.0
    band = max(3.0, 0.15 * R, 3.5 * sig_e + 1.0)
    step2 = max(0.2, 2 * band / 300.0)
    ep = _edge_points(Ys, ucx, ucy, max(R - band, 1.0), R + band, step2,
                      max(0.7, 0.003 * R), max(2.0, 0.05 * R, 1.0 * sig_e))
    if ep is None:
        return None, "edge", None
    xs, ys, valid, _, _ = ep
    pts = np.stack([xs, ys], 1)
    tol2 = max(0.8, GEOM_TOL2_REL * R)
    c2 = _ransac_circle(pts[valid], R, tol2, rng, c_hint=(ucx, ucy), r_range=(0.8, 1.25))
    if c2 is None:
        return None, "circle", None
    ucx, ucy, R, _ = c2
    partial = (ucx + bx0, ucy + by0, float(R))
    dist = np.hypot(pts[:, 0] - ucx, pts[:, 1] - ucy)
    ray_inl = valid & (np.abs(dist - R) < tol2)
    visibility = float(ray_inl.sum()) / N_RAYS

    if R < MIN_RADIUS:
        return None, "radius", partial
    if visibility < CLUSTER_MIN_VIS:
        return None, "visibility", partial
    low_vis = visibility < MIN_VISIBILITY      # 重なった玉ボケの可能性（見えない弧が隣の玉ボケの内側にあるかは analyze が判定する）

    # 支持域: 円の内側 かつ 中間閾値以上
    h, w = L.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    dd = np.hypot(gx - ucx, gy - ucy)
    inner = L[dd < 0.8 * R]
    ring_m = (dd > 1.15 * R) & (dd < 1.45 * R)
    if low_vis:
        # 縁が見えている角度範囲の外側だけを背景とする（見えない弧の外側は隣の玉ボケの光で明るい）
        thp = np.arctan2(gy - ucy, gx - ucx) % (2 * math.pi)
        sec = ray_inl | np.roll(ray_inl, 1) | np.roll(ray_inl, -1)
        ring_m &= sec[np.minimum((thp / (2 * math.pi) * N_RAYS).astype(np.int32), N_RAYS - 1)]
    ring = L[ring_m]
    if inner.size < 8 or ring.size < 8:
        return None, "context", partial
    Lin, Lout = float(np.median(inner)), float(np.median(ring))
    contrast = Lin - Lout
    Lo_lo, Lo_hi = float(np.percentile(ring, 25)), float(np.percentile(ring, 90))
    if contrast < MIN_CONTRAST:
        # 隣の玉ボケの光で環の一部が明るい（重なった玉ボケ）かもしれない: 背景は環の暗いほう(下位 25%)で測り直す
        Lout = Lo_lo
        contrast = Lin - Lout
    if contrast < MIN_CONTRAST:
        return None, "contrast", partial
    # 環の一部だけが明るい: 隣に別の玉ボケ（重なった玉ボケ）がある疑い。このとき背景は環の暗いほうで見る
    nb = (Lo_hi - Lo_lo) >= NEIGHBOR_EVIDENCE * max(Lin - Lo_lo, MIN_CONTRAST)
    Lmid = 0.5 * (Lin + (Lo_lo if nb else Lout))
    M = (L > Lmid) & (dd < 1.12 * R + 1.5)
    M = ndi.binary_fill_holes(M)
    lab, nl = ndi.label(M)
    ic, jc = int(round(ucy)), int(round(ucx))
    if not (0 <= ic < h and 0 <= jc < w) or lab[ic, jc] == 0:
        return None, "support", partial
    M = lab == lab[ic, jc]
    area = int(M.sum())
    circ = dd < R
    iou = float((M & circ).sum()) / max(float((M | circ).sum()), 1.0)

    # 白飛び率（支持域内）
    clip = _clip_mask(img[by0:by1, bx0:bx1, :3], clip_levels)
    clip_frac = float((clip & M).sum()) / max(area, 1)

    # 内部の平坦さ: 玉ボケの内側は滑らか（縁の比 1.0-1.6、もやもや 数 %-十数 %）。文字・模様の塊は内側が大きくばらつく
    sel_in = dd < 0.8 * R
    iy, ix = np.nonzero(sel_in)
    if iy.size > 600:
        k_ = iy.size // 600 + 1
        iy, ix = iy[::k_], ix[::k_]
    inner_pts = (ix.astype(np.float64) + bx0, iy.astype(np.float64) + by0, Ys[iy, ix].astype(np.float64))

    return {
        "nb": nb, "inner_pts": inner_pts,
        "cx": ucx + bx0, "cy": ucy + by0, "R": float(R),
        "visibility": visibility, "ray_inlier": ray_inl,
        "contrast": contrast, "mask": M, "mask_box": (by0, by1, bx0, bx1),
        "circular": iou >= 0.985, "iou": iou, "clip_frac": clip_frac, "area": area, "low_vis": low_vis,
    }, None, partial


def _clip_mask(rgb, clip_levels):
    m = np.zeros(rgb.shape[:2], bool)
    if clip_levels is None:
        return m
    for c, lv in enumerate(clip_levels):
        if lv is not None:
            m |= rgb[..., c] >= CLIP_REL * lv
    return m


def _circle_overlap_area(r1, r2, d):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = math.acos(np.clip((d * d + r1 * r1 - r2 * r2) / (2 * d * r1), -1, 1))
    a2 = math.acos(np.clip((d * d + r2 * r2 - r1 * r1) / (2 * d * r2), -1, 1))
    return r1 * r1 * (a1 - math.sin(2 * a1) / 2) + r2 * r2 * (a2 - math.sin(2 * a2) / 2)


# ------------------------------------------------------------------ C. 滑らかなモデル
def _radial_cols(rho):
    """半径方向の偶数次多項式の基底（rho^0..rho^8 と同じ空間。x = 2 rho^2 - 1 のルジャンドル多項式で条件を良くする）。"""
    x = 2.0 * rho * rho - 1.0
    x2 = x * x
    return [np.ones_like(rho), x, 0.5 * (3.0 * x2 - 1.0), 0.5 * (5.0 * x2 * x - 3.0 * x),
            0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)]


def _basis(rho, th, nang=3):
    """滑らかな玉ボケモデルの基底。半径方向の偶数次 5 項 + 低次の角度項。
    nang = 3: 角度項 8 個（13 列、テクスチャ用の K）。nang = 1: 1 次の傾きだけ 2 個（7 列、Smooth 用: もやもやを吸収しにくい）。"""
    r2 = rho * rho
    c1, s1 = np.cos(th), np.sin(th)
    cols = _radial_cols(rho)
    if nang >= 1:
        cols = cols + [rho * c1, rho * s1]
    if nang >= 3:
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        cols = cols + [rho * r2 * c1, rho * r2 * s1, r2 * c2, r2 * s2, r2 * r2 * c2, r2 * r2 * s2]
    return np.stack(cols, axis=-1)


def _spline_basis(rho, th, nk, tilt=True):
    """Smooth 用の基準モデルの基底: 半径方向は rho in [0, 1.1] 上の線形 B スプライン nk 個（実写の玉ボケの縁の明るいリング・年輪を表せる）
    + 1 次の傾き 2 個。多項式（偶数次 5 項）はリングの幅が半径の 25% 程度だと表せず、残差の「リング」が Smooth で消されてしまう。"""
    t = np.clip(rho, 0.0, 1.1) / 1.1 * (nk - 1)
    i0 = np.minimum(np.floor(t).astype(np.int64), nk - 2)
    f = t - i0
    cols = np.zeros(rho.shape + (nk,), np.float64)
    r_ = np.arange(rho.size)
    flat0 = cols.reshape(-1, nk)
    flat0[r_, i0.ravel()] = (1.0 - f).ravel()
    flat0[r_, i0.ravel() + 1] = f.ravel()
    if tilt:
        cols = np.concatenate([cols, (rho * np.cos(th))[..., None], (rho * np.sin(th))[..., None]], axis=-1)
    return cols


def _wls_normal(A, y, sw):
    """重み付き最小二乗（列を正規化した正規方程式）。ほぼ階数落ちのときは SVD へ戻す。"""
    Aw = A * sw[:, None]
    yw = y * sw
    sc = np.sqrt((Aw * Aw).mean(axis=0)) + 1e-30
    An = Aw / sc
    M = An.T @ An
    M[np.diag_indices_from(M)] += 1e-10 * float(np.trace(M)) / M.shape[0]
    try:
        c = _safe_solve(M, An.T @ yw) / sc
        if np.all(np.isfinite(c)):
            return c
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(Aw, yw, rcond=None)[0]


def _huber_lstsq(A, y, w0, iters=3):
    """相対誤差で重み付けした Huber IRLS。戻り値 coef。"""
    w = w0.astype(np.float64)
    coef = None
    for _ in range(iters):
        coef = _wls_normal(A, y, np.sqrt(w))
        pred = A @ coef
        scale_ref = max(float(np.median(np.abs(pred))), 1e-9)
        den = np.maximum(np.abs(pred), 0.1 * scale_ref)
        res = (y - pred) / den
        s = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-4
        hub = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(res), 1e-12))
        w = w0 * hub / den ** 2
    return coef


def _plane_fit(xs, ys, vals, cx, cy, R):
    """外側リングの背景平面（ロバスト）。係数 (a, bx, by) を返す。"""
    if vals.size < 12:
        return np.array([float(np.median(vals)) if vals.size else 0.0, 0.0, 0.0])
    if vals.size > 20000:
        s = vals.size // 20000 + 1
        xs, ys, vals = xs[::s], ys[::s], vals[::s]
    u, v = (xs - cx) / R, (ys - cy) / R
    A = np.stack([np.ones_like(u), u, v], 1).astype(np.float64)
    coef = np.array([float(np.median(vals)), 0.0, 0.0])
    y = vals.astype(np.float64)
    for _ in range(4):
        res = y - A @ coef
        s = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-9
        w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(res), 1e-12))
        coef = _solve_small(A, y, w)
    # 平面の傾きは暗い背景では 0 に近いが、外れ値に引かれないよう上限を設ける
    return coef


_EYE5 = np.eye(N_POLY)


def _profile_fit(rr, D, R0, sig0, r_bounds, s_bounds, hmax, coarse=False):
    """角度平均の動径プロファイルに  P(rho) * 0.5 erfc((r - R)/(sigma sqrt2))  を当てはめ、(R, sigma) を返す。
    P は rho の偶数次多項式（rho^0..rho^8）。(R, sigma) 以外は線形なので、変数分離で解く。"""
    hbin = 0.25
    nb = int(math.ceil(hmax / hbin)) + 2
    pos = rr / hbin
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    ok = (i0 >= 0) & (i0 < nb - 1)
    i0, f, Dv = i0[ok], f[ok], D[ok]
    sw_ = np.bincount(i0, 1 - f, nb) + np.bincount(i0 + 1, f, nb)
    sd_ = np.bincount(i0, (1 - f) * Dv, nb) + np.bincount(i0 + 1, f * Dv, nb)
    good = sw_ > 1.0
    if good.sum() < 12:
        return None
    rb = (np.arange(nb) * hbin)[good]
    yb = sd_[good] / sw_[good]
    wb = np.sqrt(sw_[good])
    yw = yb * wb
    sq2 = math.sqrt(2.0)

    def resid(p):
        R, sg = p
        E = 0.5 * erfc((rb - R) / (sg * sq2))
        B = np.stack(_radial_cols(rb / R), 1) * (E * wb)[:, None]
        M = B.T @ B
        M += (1e-10 * np.trace(M) / N_POLY) * _EYE5
        coef = _safe_solve(M, B.T @ yw)
        return B @ coef - yw

    lo = np.array([r_bounds[0], s_bounds[0]])
    hi = np.array([r_bounds[1], s_bounds[1]])
    x0 = np.array([R0, sig0])
    if coarse:
        # (R, sigma) の粗い格子探索から始める（局所解に落ちないように、縁のにじみの大小をまたぐ）
        best = None
        for sg in (0.6, 1.3, 2.6, 5.0):
            if not (lo[1] <= sg <= hi[1]):
                continue
            for k in (-0.3, 0.2, 0.7, 1.2):
                R = R0 - k * sg
                if not (lo[0] <= R <= hi[0]):
                    continue
                c = float((resid((R, sg)) ** 2).sum())
                if best is None or c < best[0]:
                    best = (c, R, sg)
        if best is not None:
            x0 = np.array([best[1], best[2]])
    x = np.clip(x0, lo + 1e-6, hi - 1e-6)
    return tuple(_lm_fit(resid, x, lo, hi))


def _lm_fit(resid, x, lo, hi, iters=8):
    """2 パラメータ用の小さな Levenberg-Marquardt（有限差分ヤコビアン、箱型の制約）。"""
    r = resid(x)
    cost = float(r @ r)
    lam = 1e-3
    steps = np.array([0.02, 0.02])
    for _ in range(iters):
        J = np.empty((r.size, 2))
        for j in range(2):
            h = steps[j] * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] = min(x[j] + h, hi[j]) if x[j] + h <= hi[j] else x[j] - h
            sign = 1.0 if xp[j] > x[j] else -1.0
            J[:, j] = (resid(xp) - r) / (sign * abs(xp[j] - x[j]))
        g = J.T @ r
        H = J.T @ J
        moved = False
        for _try in range(6):
            try:
                dx = -_safe_solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-12)), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = np.clip(x + dx, lo, hi)
            rn = resid(xn)
            cn = float(rn @ rn)
            if cn < cost:
                done = np.abs(xn - x).max() < 4e-3 or (cost - cn) < 1e-7 * max(cost, 1e-30)
                x, r, cost = xn, rn, cn
                lam = max(lam / 5, 1e-9)
                moved = True
                if done:
                    return x
                break
            lam *= 10
        if not moved:
            break
    return x


EDGE_RAMP = 1.0       # 縁（d = 0）から内側へ、補正を 0 -> 1 に立ち上げる幅 [px]


def _edge_taper(d):
    """縁からの距離 d [px] での補正の重み。支持域の外（d <= 0）は 0。"""
    return _smoothstep(d / EDGE_RAMP)


def _edge_fit_channels(rr, D, pm, R, hmax):
    """輝度で (R, sigma) を当てはめてから、チャンネルごとに磨く。戻り値 (radii[3], sigmas[3]) または None。"""
    Dl = D[..., 0] * np.float32(_LUMA[0]) + D[..., 1] * np.float32(_LUMA[1]) + D[..., 2] * np.float32(_LUMA[2])
    fit_l = _profile_fit(rr[pm], Dl[pm], R, 1.0, (R - 0.1 * R - 1.5 - 4.0, R + 0.1 * R + 1.5),
                         (0.25, min(8.0, 0.35 * R)), hmax, coarse=True)
    if fit_l is None:
        return None
    Rl, sl = fit_l
    radii, sigmas = [], []
    for c in range(3):
        fc = _profile_fit(rr[pm], D[..., c][pm], Rl, sl, (Rl - 0.05 * Rl - 1.0, Rl + 0.05 * Rl + 1.0),
                          (0.25, min(8.0, 0.35 * R)), hmax)
        if fc is None:
            fc = (Rl, sl)
        radii.append(fc[0])
        sigmas.append(fc[1])
    return radii, sigmas


def _dog_var(a, b):
    """白色ノイズ（分散 1）を DoG(a, b) に通したときの分散 x 4 pi。"""
    return 1.0 / a ** 2 + 1.0 / b ** 2 - 4.0 / (a * a + b * b)


def _band_var_ratio(s1, s2, s3):
    """白色ノイズを DoG(s1, s2) と DoG(s2, s3) に通したときの分散の係数（s は sigma）。"""
    return _dog_var(s1, s2), _dog_var(s2, s3)


def _luma3(D):
    return D[..., 0] * np.float32(_LUMA[0]) + D[..., 1] * np.float32(_LUMA[1]) + D[..., 2] * np.float32(_LUMA[2])


def _annulus_noise(D, ring):
    """外側リングの細かい帯域(DoG 0.7-1.5)のロバストな標準偏差（センサーノイズの床）。ring: bool マスク。"""
    if int(ring.sum()) < 40:
        return 0.0
    Dl = _luma3(D)
    f = cv2.GaussianBlur(Dl, (0, 0), FINE_BAND[0]) - cv2.GaussianBlur(Dl, (0, 0), FINE_BAND[1])
    return _robust_std(f[ring])


def _annulus_structure(D, dist_out, R, bad, noise_y, lvl):
    """玉ボケの外側の環で、ピントの合った構造（文字・枝・模様）がどれだけあるか。
    中間帯域（DoG 1.5-4 px）の局所エネルギー（rms）がセンサーノイズ（ANN_K 倍）と玉ボケの明るさの ANN_REL を超える画素の割合を返す。
    前ボケの内側には背景の構造がそのまま加算されて見える（もやもやと区別できない）ので、環が構造だらけなら玉ボケは触らない。
    dist_out: 玉ボケの縁からの外向きの距離 [px]（円なら rr - R）。"""
    ring = (dist_out >= max(ANN_GAP, ANN_GAP_REL * R)) & (dist_out <= max(ANN_GAP, ANN_GAP_REL * R) + ANN_WIDTH_REL * R + 4.0) & ~bad
    if int(ring.sum()) < 200:
        return 0.0
    Dl = _luma3(D)
    # 玉ボケ自身の明るさ・縁が帯域フィルタに漏れ込まないよう、玉ボケの外側だけでマスク付きの帯域を取る
    bad_d = cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) if bad.any() else bad     # 隣の玉ボケの縁の裾
    wm = ((dist_out >= ANN_GAP) & ~bad_d).astype(np.float32)
    g07, g15, g4 = _nblur(Dl, wm, FINE_BAND[0]), _nblur(Dl, wm, FINE_BAND[1]), _nblur(Dl, wm, 4.0)
    fine, mid = g07 - g15, g15 - g4
    ef = cv2.GaussianBlur(fine * fine, (0, 0), 3.0)
    em = cv2.GaussianBlur(mid * mid, (0, 0), 3.0)
    nf = noise_y * math.sqrt(max(_dog_var(*FINE_BAND), 0.0) / (4.0 * math.pi))
    thr = max(ANN_K * nf, ANN_REL * lvl)
    # ピントの合った構造は細かい帯域に強いエネルギーを持つ（中間帯域と同程度）。縁のにじみ sigma >= 1 px のボケの縁は、
    # 中間帯域 (1.5-4 px) にあって細かい帯域 (0.7-1.5 px) にはほとんど無い。両方を要求して、ボケの縁・ボケた葉を構造と誤認しない
    sharp = (ef > thr * thr) & (ef > ANN_Q * em)
    return float(sharp[ring].mean())


def _fit_disc_model_impl(img, g, neighbors, clip_levels, noise_y=0.0):
    """玉ボケ 1 個の滑らかなモデル当てはめ（チャンネル別）。dict を返す。失敗時 (None, reason)。"""
    H, W = img.shape[:2]
    cx, cy, R = g["cx"], g["cy"], g["R"]
    half_big = int(math.ceil(1.5 * R)) + 4
    by0, by1, bx0, bx1 = _roi_box(cx, cy, half_big, (H, W))
    I = img[by0:by1, bx0:bx1, :3]
    h, w = I.shape[:2]
    lcx, lcy = cx - bx0, cy - by0
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = gx - np.float32(lcx), gy - np.float32(lcy)
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    clip = _clip_mask(I, clip_levels)
    clip_d = cv2.dilate(clip.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) if clip.any() else clip
    others = np.zeros((h, w), bool)
    for (nx, ny, nR) in neighbors:
        if math.hypot(nx - cx, ny - cy) < nR + 1.5 * R + 4:
            others |= np.hypot(gx - np.float32(nx - bx0), gy - np.float32(ny - by0)) < (nR + 2.0)
    finite = np.isfinite(I).all(axis=2)
    others = others | ~finite
    bad = clip_d | others

    # 背景平面（外側リング 1.15R-1.45R）
    ring = (rr >= 1.15 * R) & (rr <= 1.45 * R) & ~bad
    planes = []
    D = np.empty((h, w, 3), np.float32)
    for c in range(3):
        coef = _plane_fit(gx[ring], gy[ring], I[..., c][ring], lcx, lcy, R)
        bg = coef[0] + coef[1] * (gx - lcx) / R + coef[2] * (gy - lcy) / R
        D[..., c] = np.nan_to_num(I[..., c] - bg.astype(np.float32))
        planes.append(coef)

    # 縁が見えている角度範囲（放射線 1 本ぶん広げる）
    ri = g["ray_inlier"]
    rv = ri | np.roll(ri, 1) | np.roll(ri, -1)
    sec = rv[np.minimum(((th % (2 * math.pi)) / (2 * math.pi) * N_RAYS).astype(np.int32), N_RAYS - 1)]

    # 支持域マスクを ROI へ
    M_big = np.zeros((h, w), bool)
    mby0, mby1, mbx0, mbx1 = g["mask_box"]
    iy0, iy1 = max(by0, mby0), min(by1, mby1)
    ix0, ix1 = max(bx0, mbx0), min(bx1, mbx1)
    if iy1 > iy0 and ix1 > ix0:
        M_big[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0] = g["mask"][iy0 - mby0:iy1 - mby0, ix0 - mbx0:ix1 - mbx0]
    if g["circular"]:
        d_b = np.full((h, w), np.inf, np.float32)
    else:
        d_b = cv2.distanceTransform(M_big.astype(np.uint8), cv2.DIST_L2, 3) - 0.5

    # (R, sigma): 輝度で当てはめ -> チャンネルで磨く
    hmax = min(R + 14.0, 1.45 * R - 1.0)
    pm = (rr <= hmax) & sec & ~bad
    ef = _edge_fit_channels(rr, D, pm, R, hmax)
    if ef is None:
        return None, "profile"
    radii, sigmas = ef

    # タイトな ROI（支持域 + 縁のにじみ）
    tb = int(math.ceil(max(rc + 4.0 * sc for rc, sc in zip(radii, sigmas)))) + 2
    ty0, ty1, tx0, tx1 = _roi_box(lcx, lcy, tb, (h, w))
    sl_ = (slice(ty0, ty1), slice(tx0, tx1))
    Dt = D[sl_]
    rrt, tht = rr[sl_], th[sl_]
    badt = bad[sl_]
    d_bt = d_b[sl_]
    ht, wt = Dt.shape[:2]

    P = np.zeros((3, ht, wt), np.float32)
    K = np.zeros((3, ht, wt), np.float32)
    tmap = np.zeros((3, ht, wt), np.float32)
    vmap = np.zeros((3, ht, wt), bool)
    coefs = []
    band0 = max(1.5, 0.04 * R)
    for c in range(3):
        Rc, sc = radii[c], sigmas[c]
        E = _edge_profile(rrt, Rc, sc)
        lim = max(1.5, 1.8 * sc)
        sel = (rrt <= Rc - 0.5) & ~badt & (d_bt >= lim)
        if sel.sum() < 40:
            return None, "few_pixels"
        idx = np.flatnonzero(sel.ravel())
        if idx.size > FIT_MAX_PIXELS:
            idx = idx[::int(math.ceil(idx.size / FIT_MAX_PIXELS))]
        rho = (rrt.ravel()[idx] / Rc).astype(np.float64)
        A = _basis(rho, tht.ravel()[idx].astype(np.float64)) * E.ravel()[idx][:, None]
        y = Dt[..., c].ravel()[idx].astype(np.float64)
        w0 = E.ravel()[idx].astype(np.float64) ** 2
        coef = _huber_lstsq(A, y, w0)
        coefs.append(coef)
        zone = rrt <= Rc + 4.0 * sc + 1.0
        rho_all = (rrt[zone] / Rc).astype(np.float64)
        Pz = np.maximum(_basis(rho_all, tht[zone].astype(np.float64)) @ coef, 0.0)
        P[c][zone] = Pz
        K[c] = P[c] * E
        d_edge = (Rc - rrt)
        d_edge = np.minimum(d_edge, d_bt) if not g["circular"] else d_edge
        Kref = float(np.median(K[c][sel])) if sel.any() else 0.0
        v = sel & (K[c] > 0.15 * Kref) & (d_edge >= max(1.0, sc)) & (E >= 0.84)
        t = np.zeros((ht, wt), np.float32)
        t[v] = np.clip(Dt[..., c][v] / K[c][v] - 1.0, -0.6, 0.6)
        tmap[c], vmap[c] = t, v

    return {
        "box_img": (by0 + ty0, by0 + ty1, bx0 + tx0, bx0 + tx1),
        "center_box": (lcx - tx0, lcy - ty0),
        "radii": radii, "sigmas": sigmas, "coefs": coefs,
        "K": K, "P": P, "t": tmap, "v": vmap,
        "D": np.ascontiguousarray(Dt.transpose(2, 0, 1)), "rr": rrt, "pm": pm[sl_] & (rrt <= hmax),
        "hmax": hmax, "d_b": d_bt, "circular": g["circular"], "R_geom": R,
        "bad": badt, "others": others[sl_], "band0": band0,
        "clip_box": clip[sl_], "planes": planes,
        "mask_box_arr": M_big[sl_],
        "noise_fine": _annulus_noise(D, ring),
        "ann_frac": _annulus_structure(D, rr - R, R, bad, noise_y,
                                       max(float(np.median(_luma3(D)[rr < 0.5 * R])), 1e-9)),
    }, None


def _edge_profile(rr, Rc, sc):
    """erf の縁  0.5 erfc((r - R) / (sigma sqrt2))。"""
    return (0.5 * erfc((rr - Rc) / (sc * math.sqrt(2.0)))).astype(np.float32)


def _edge_distance(fit):
    """支持域の縁からの内向き距離 [px]（チャンネルの最小値）。"""
    ds = []
    for Rc in fit["radii"]:
        d = Rc - fit["rr"]
        ds.append(d if fit["circular"] else np.minimum(d, fit["d_b"]))
    return np.minimum(np.minimum(ds[0], ds[1]), ds[2]).astype(np.float32)


# ------------------------------------------------------------------ D. テンプレート
_UU = np.linspace(-1.0, 1.0, GRID).astype(np.float32)
_UX, _UY = np.meshgrid(_UU, _UU)
_URHO = np.hypot(_UX, _UY)
_RBIN = np.minimum((_URHO * N_RBIN).astype(np.int32), N_RBIN - 1)
_RBIN_OK = _URHO <= 1.0
# 位置合わせの探索用に、半分の解像度のグリッドも持つ
_UU64 = np.linspace(-1.0, 1.0, GRID // 2).astype(np.float32)
_UX64, _UY64 = np.meshgrid(_UU64, _UU64)
_OK64 = np.hypot(_UX64, _UY64) <= 1.0
_GRIDS = {GRID: (_UX, _UY, _RBIN_OK), GRID // 2: (_UX64, _UY64, _OK64)}


def _build_bin_index(rbin, ok, nbins):
    """半径ビンごとのセル番号の表（パディング -1）。角度方向の中央値をソート 1 回で出すため。"""
    b = np.where(ok, rbin, -1).ravel()
    order = np.argsort(b, kind="stable")
    order = order[b[order] >= 0]
    bs = b[order]
    counts = np.bincount(bs, minlength=nbins)
    starts = np.searchsorted(bs, np.arange(nbins))
    idx = -np.ones((nbins, int(counts.max())), np.int64)
    for i in range(nbins):
        idx[i, :counts[i]] = order[starts[i]:starts[i] + counts[i]]
    return idx


_BIN_IDX = _build_bin_index(_RBIN, _RBIN_OK, N_RBIN)


def _grid_source(tmap, vmap, Rc):
    """グリッド化の前処理（大きい玉ボケは R が 64 px 相当になるまで INTER_AREA で縮小）。"""
    num = (tmap * vmap).astype(np.float32)
    den = vmap.astype(np.float32)
    scale = 1.0
    if Rc > 64.0:
        scale = 64.0 / Rc
        num = cv2.resize(num, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        den = cv2.resize(den, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return num, den, scale


def _to_grid(src, ccx, ccy, Rc, size=GRID):
    """ピクセル座標の t を正規化グリッドへ再サンプリング。有効率 > 0.9 のセルだけ値を持つ。"""
    num, den, scale = src
    ux, uy, okmask = _GRIDS[size]
    sx = ((ccx + Rc * ux + 0.5) * scale - 0.5).astype(np.float32)
    sy = ((ccy + Rc * uy + 0.5) * scale - 0.5).astype(np.float32)
    n = cv2.remap(num, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dn = cv2.remap(den, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = (dn > 0.9) & okmask
    t = np.full((size, size), np.nan, np.float32)
    t[ok] = n[ok] / dn[ok]
    return t


def _grid_from_fit(fit, shift=0.0):
    """3 チャンネルの t をテクスチャ用半径（R_c + shift）でグリッド化して平均する。"""
    ccx, ccy = fit["center_box"]
    num = np.zeros((GRID, GRID), np.float32)
    cnt = np.zeros((GRID, GRID), np.float32)
    for c in range(3):
        tg = _to_grid(fit["gsrc"][c], ccx, ccy, fit["radii"][c] + shift)
        ok = np.isfinite(tg)
        num[ok] += tg[ok]
        cnt[ok] += 1
    return np.where(cnt >= 2, num / np.maximum(cnt, 1), np.nan).astype(np.float32)


def _rot180(a):
    return a[::-1, ::-1]


def _nanmedian_rows(S):
    """ソート済み（NaN は末尾）の行列の行ごとの中央値と有効数。"""
    cnt = np.isfinite(S).sum(axis=-1)
    n = S.shape[-1]
    lo = np.clip((cnt - 1) // 2, 0, n - 1)
    hi = np.clip(cnt // 2, 0, n - 1)
    r = np.arange(S.shape[0])
    med = 0.5 * (S[r, lo] + S[r, hi])
    return np.where(cnt > 0, med, np.nan), cnt


def _radial_profile(tg):
    """角度方向の中央値による同心円成分 R(rho) と、ビンの標準誤差。"""
    idx = _BIN_IDX
    vals = np.where(idx >= 0, tg.ravel()[np.maximum(idx, 0)], np.nan)
    S = np.sort(vals, axis=1)
    med, cnt = _nanmedian_rows(S)
    dev = np.sort(np.abs(vals - med[:, None]), axis=1)
    mad, _ = _nanmedian_rows(dev)
    mad = 1.4826 * np.nan_to_num(mad) + 1e-6
    # グリッドは小さい玉ボケでは画素より細かいので、有効サンプル数は円周 [px] で頭打ち
    n_eff = np.minimum(cnt, np.maximum(3.0, 2.0 * math.pi * (np.arange(N_RBIN) + 0.5) / N_RBIN * 64.0))
    prof = np.where(cnt >= 3, med, np.nan).astype(np.float32)
    se = np.where(cnt >= 3, 1.2533 * mad / np.sqrt(np.maximum(n_eff, 1.0)), np.nan).astype(np.float32)
    return prof, se


def _nanmedian0(A):
    """軸 0 の NaN を無視した中央値（np.nanmedian は遅いのでソートで求める）。"""
    n = A.shape[0]
    flat = A.reshape(n, -1).T
    med, cnt = _nanmedian_rows(np.sort(flat, axis=1))
    return med.reshape(A.shape[1:]).astype(np.float32), cnt.reshape(A.shape[1:])


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return 0.0
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-12 else 0.0


def _robust_std(a):
    a = a[np.isfinite(a)]
    if a.size < 10:
        return 0.0
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))


def _initial_signs(profiles):
    """同心円成分の相関から前後の符号を決める。+1 が多数派になるようにそろえる。"""
    n = len(profiles)
    P = np.nan_to_num(np.array(profiles, np.float64))
    nrm = np.linalg.norm(P, axis=1)
    use = nrm > 1e-4
    s = np.ones(n, np.int32)
    if use.sum() < 2:
        return s
    Pn = P / np.maximum(nrm, 1e-12)[:, None]
    C = Pn @ Pn.T
    j = int(np.argmax((np.abs(C) * use[None, :]).sum(1) * use))
    ref = Pn[j].copy()
    for _ in range(3):
        sc = Pn @ ref
        s = np.where(sc >= 0, 1, -1).astype(np.int32)
        ref = (s[:, None] * Pn * use[:, None]).sum(0)
        nr = np.linalg.norm(ref)
        if nr < 1e-9:
            break
        ref /= nr
    if (s > 0).sum() < (s < 0).sum():
        s = -s
    return s


_NB_FINE = 128
_FINE_CENTERS = (np.arange(_NB_FINE) + 0.5) / _NB_FINE
_B_FINE = np.minimum((_URHO * _NB_FINE).astype(np.int32), _NB_FINE - 1)


def _smooth_nonconcentric(T, sigma):
    """テンプレートの同心円成分（年輪）はそのままにして、残り（もやもや）だけを空間的に平滑化する。
    背景の文字などの高周波ノイズは玉ボケごとに無相関で、平均しても残る。もやもやは滑らかなので平滑化で失うものが少ない。"""
    if sigma <= 0:
        return T
    ok = np.isfinite(T)
    if not ok.any():
        return T
    Tz = np.where(ok, T, 0.0).astype(np.float32)
    b = _B_FINE[ok]
    cnt = np.bincount(b, minlength=_NB_FINE).astype(np.float64)
    prof = np.bincount(b, Tz[ok], _NB_FINE) / np.maximum(cnt, 1.0)
    have = cnt > 0
    conc = np.interp(_URHO, _FINE_CENTERS[have], prof[have]).astype(np.float32)
    res = np.where(ok, Tz - conc, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(res, (0, 0), sigma)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    out = conc + num / np.maximum(den, 1e-3)
    return np.where(ok, out, np.nan).astype(np.float32)


def _fit_to_template(G, T):
    """各玉ボケの符号・ゲイン beta（>=0）・相関を、テンプレート T へ当てはめて求める。"""
    n = len(G)
    signs = np.ones(n, np.int32)
    beta = np.zeros(n)
    corr = np.zeros(n)
    Tp, Tm = T, -_rot180(T)
    for i in range(n):
        cp, cn = _corr(G[i], Tp), _corr(G[i], Tm)
        s = 1 if cp >= cn else -1
        a = G[i] if s > 0 else -_rot180(G[i])
        ok = np.isfinite(a) & np.isfinite(T)
        den = float((T[ok] ** 2).sum())
        beta[i] = max(float((a[ok] * T[ok]).sum()) / den, 0.0) if den > 1e-12 and ok.any() else 0.0
        signs[i] = s
        corr[i] = max(cp, cn)
    return signs, beta, corr


def _build_template(grids, signs, iters=2):
    """大域テンプレート T（後ボケの向き）と、更新後の符号・ゲイン beta・相関を返す。"""
    n = len(grids)
    G = np.stack(grids)                                   # (n, GRID, GRID)
    signs = signs.copy()
    sd = np.array([_robust_std(g) for g in G])
    ref_sd = float(np.median(sd[sd > 0])) if (sd > 0).any() else 1.0
    beta = np.where(sd > 0, sd / ref_sd, 1.0)
    T = None
    for _ in range(iters):
        A = np.where((signs > 0)[:, None, None], G, -G[:, ::-1, ::-1])
        Ab = A / beta[:, None, None]
        T, cnt = _nanmedian0(Ab)
        b2 = (beta ** 2)[:, None, None]
        fin = np.isfinite(Ab)
        Abz = np.where(fin, Ab, 0.0)
        for _h in range(2):                               # Huber 重み付きの平均へ磨く
            res = Abz - np.nan_to_num(T)[None]
            s_pix = 1.4826 * _nanmedian0(np.where(fin, np.abs(res), np.nan))[0] + 1e-3
            wt = np.minimum(1.0, 1.5 * s_pix[None] / np.maximum(np.abs(res), 1e-9)) * b2 * fin
            sw = wt.sum(0)
            T = np.where(sw > 0, (wt * Abz).sum(0) / np.maximum(sw, 1e-12), np.nan).astype(np.float32)
        T = np.where(cnt >= min(2, n), T, np.nan).astype(np.float32)
        T = _smooth_nonconcentric(T, TEMPLATE_SMOOTH)
        signs, beta, corr = _fit_to_template(G, T)
        pos = beta > 0
        med = float(np.median(beta[pos])) if pos.any() else 1.0   # T のスケールを beta の中央値 1 にそろえる
        if med > 1e-9:
            T = (T * med).astype(np.float32)
            beta = beta / med
        beta = np.where(beta > 0, beta, 1e-3)

    # 玉ボケ i を除いたテンプレート（leave-one-out）。最後の Huber 重みを使い、和から i の寄与を引くだけで作る。
    # 玉ボケ自身の背景ディテールがテンプレートに 1/N だけ混ざり、自分自身から引かれるのを防ぐ
    S_num = (wt * Abz).sum(0)
    S_den = sw
    n_fin = fin.sum(0)
    last_med = med if (med > 1e-9) else 1.0

    def loo(k):
        w_k = wt[k]
        den = S_den - w_k
        Tk = np.where(den > 1e-9, (S_num - w_k * Abz[k]) / np.maximum(den, 1e-12), np.nan)
        Tk = np.where((n_fin - fin[k]) >= min(2, n - 1), Tk, np.nan)
        Tk = _smooth_nonconcentric(Tk.astype(np.float32), TEMPLATE_SMOOTH)
        return np.where(np.isfinite(Tk), Tk * last_med, np.nan).astype(np.float32)

    return T, signs, beta, corr, loo


def _flip_majority(T, signs):
    """多数派を +1（後ボケ）に定義し直す:  s T(s u) = (-s) T'(-s u)  を満たす T'(w) = -T(-w)。"""
    if (signs > 0).sum() < (signs < 0).sum():
        return -_rot180(T), -signs
    return T, signs


def _shrink_profile(prof, se):
    """同心円成分の縮小と平滑化。ノイズに埋もれたビンは 0 へ引く。"""
    p = np.nan_to_num(prof)
    s = np.nan_to_num(se, nan=1.0)
    shrink = np.maximum(0.0, 1.0 - (2.0 * s / np.maximum(np.abs(p), 1e-9)) ** 2)
    p = p * shrink
    p = ndi.gaussian_filter1d(p, 1.0, mode="nearest")
    return p.astype(np.float32)


# ------------------------------------------------------------------ 重なった玉ボケ（クラスタ）の同時フィット
def _vis_eff(g, others):
    """縁の可視率 + 見えない弧のうち、隣の円の内側にあるぶん（隣の玉ボケの光で縁が隠れている）。"""
    inl = g["ray_inlier"]
    miss = ~inl
    if not miss.any():
        return float(inl.sum()) / N_RAYS
    th = (np.arange(N_RAYS) + 0.5) * (2.0 * math.pi / N_RAYS)
    px = g["cx"] + np.cos(th) * g["R"]
    py = g["cy"] + np.sin(th) * g["R"]
    expl = np.zeros(N_RAYS, bool)
    for o in others:
        if o is g:
            continue
        dd = math.hypot(o["cx"] - g["cx"], o["cy"] - g["cy"])
        if dd >= g["R"] + o["R"] + CLUSTER_GAP:
            continue
        # 隣の円にほぼ完全に含まれる円は「隠れた」のではなく、大きな玉ボケの中の模様（明るい点・字形）にすぎない
        if _circle_overlap_area(g["R"], o["R"], dd) > HIDDEN_MAX_OVERLAP * math.pi * g["R"] ** 2:
            continue
        expl |= np.hypot(px - o["cx"], py - o["cy"]) < (o["R"] + HIDDEN_MARGIN)
    return float((inl | (miss & expl)).sum()) / N_RAYS


def _plateau(g, geoms):
    """内部の平坦さ (p90 - p10) / 中央値（隣の円の内側は、光が足されているので除く）。玉ボケの内側は滑らか（縁の比 1.0-1.6、もやもや 数 %-十数 %）。
    文字・模様の塊は内側が大きくばらつく。"""
    xs, ys, v = g["inner_pts"]
    keep = np.ones(v.size, bool)
    for o in geoms:
        if o is g or math.hypot(o["cx"] - g["cx"], o["cy"] - g["cy"]) >= g["R"] + o["R"] + CLUSTER_GAP:
            continue
        keep &= np.hypot(xs - o["cx"], ys - o["cy"]) > o["R"] + HIDDEN_MARGIN
    if int(keep.sum()) < 20:
        return 0.0
    p10, p50, p90 = np.percentile(v[keep], [10, 50, 90])
    return float(p90 - p10) / max(float(p50), 1e-6)


def _resolve_low_visibility(geoms):
    """縁の可視率が 0.6 未満の幾何を、見えない弧が隣の円の内側にあるものだけ残す。
    戻り値 (残す幾何, 落とす幾何)。隣が別の低可視率の幾何でもよい（繰り返しで連鎖を解く）。"""
    for g in geoms:
        g["vis_eff"] = g["visibility"]
    solid = [g for g in geoms if not g["low_vis"]]
    pending = [g for g in geoms if g["low_vis"]]
    flat = [g for g in pending if _plateau(g, geoms) <= PLATEAU_MAX]
    nonflat = [g for g in pending if _plateau(g, geoms) > PLATEAU_MAX]
    pending = flat
    kept = list(solid)
    changed = True
    while pending and changed:
        changed = False
        for g in list(pending):
            ve = _vis_eff(g, kept)
            if ve >= MIN_VISIBILITY:
                g["vis_eff"] = ve
                kept.append(g)
                pending = [q for q in pending if q is not g]
                changed = True
    for g in solid:
        g["vis_eff"] = max(g["visibility"], _vis_eff(g, kept))
    # 隣では説明できない低可視率の円でも、実画像の柔らかい玉ボケ（縁がテクスチャのある背景に溶ける）は縁の弧が 4 割程度しか見えない。
    # 縁が WEAK_VIS 以上見えていて、内部が平坦で、コントラストが十分なら（支持域の IoU は、背景が明るいと 0.75 程度で当てにならない）、縁の弱い孤立した玉ボケとして残す
    still = []
    for g in pending:
        if ENABLE_WEAK_RIM and g["visibility"] >= WEAK_VIS and g["contrast"] >= WEAK_CONTRAST and _plateau(g, geoms) <= PLATEAU_MAX:
            # 別の玉ボケの内側にほぼ収まる円は、その玉ボケの中の模様にすぎない
            if any(math.hypot(o["cx"] - g["cx"], o["cy"] - g["cy"]) < g["R"] + o["R"]
                   and _circle_overlap_area(g["R"], o["R"], math.hypot(o["cx"] - g["cx"], o["cy"] - g["cy"])) > WEAK_NESTED * math.pi * g["R"] ** 2
                   for o in solid):
                still.append(g)
                continue
            g["vis_eff"] = g["visibility"]
            g["weak"] = True
            g["low_vis"] = False
            kept.append(g)
        else:
            still.append(g)
    kept_ids = {id(g) for g in kept}
    return [g for g in geoms if id(g) in kept_ids], still + nonflat


def _cluster_components(geoms):
    """円が交わる（中心距離 < r_i + r_j + CLUSTER_GAP）幾何の連結成分。2 個以上のものだけ、インデックスのリストで返す。"""
    n = len(geoms)
    if n < 2:
        return []
    from scipy.spatial import cKDTree
    cxy = np.array([[g["cx"], g["cy"]] for g in geoms])
    Rs = np.array([g["R"] for g in geoms])
    tree = cKDTree(cxy)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j in tree.query_pairs(float(2.0 * Rs.max() + CLUSTER_GAP)):
        if math.hypot(*(cxy[i] - cxy[j])) < Rs[i] + Rs[j] + CLUSTER_GAP:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [sorted(v) for v in groups.values() if len(v) >= 2]


def _rim_ratio_of(fit):
    """fit["coefs"][1]（G チャンネルの動径多項式）から縁の比（0.85-0.95 の平均 / 0-0.3 の平均）。"""
    coef = fit["coefs"][1]
    rho = np.linspace(0.0, 1.0, 101)
    prad = sum(coef[k] * col for k, col in enumerate(_radial_cols(rho)))
    den = float(prad[rho <= 0.3].mean())
    return float(prad[(rho >= 0.85) & (rho <= 0.95)].mean() / den) if abs(den) > 1e-9 else float("nan")


def _fit_cluster_impl(img, gs, ext_geoms, clip_levels, noise_y=0.0):
    """重なった玉ボケ n 個の同時フィット（光は線形空間で足し算）:  D = sum_k a_k K_k  （D = I - 外側の環で決めた背景の平面）。
    K_k は玉ボケごとの滑らかなモデル（半径方向の多項式 + 低次の角度項、縁は erf）。
    (a) 玉ボケ k のモデルを D から他の玉ボケの現在のモデルを引いたものへ当てはめ直す、(b) 非負の最小二乗で振幅 a_k を決める、
    を CLUSTER_ITERS 回繰り返す（Huber IRLS、白飛びした画素は除外）。
    戻り値 (fits, cl, reason, bad_k)。fits は玉ボケごとの `_fit_disc_model` と同じ形式の dict（失敗した玉ボケは None）。
    全体が失敗したときは fits = None で、bad_k は原因の玉ボケの番号。"""
    H, W = img.shape[:2]
    n = len(gs)
    boxes = [_roi_box(g["cx"], g["cy"], int(math.ceil(1.5 * g["R"])) + 4, (H, W)) for g in gs]
    y0 = min(b[0] for b in boxes)
    y1 = max(b[1] for b in boxes)
    x0 = min(b[2] for b in boxes)
    x1 = max(b[3] for b in boxes)
    I = img[y0:y1, x0:x1, :3]
    h, w = I.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    lc = [(g["cx"] - x0, g["cy"] - y0) for g in gs]
    Rs = [g["R"] for g in gs]
    rrs, ths = [], []
    for lx, ly in lc:
        dx, dy = gx - np.float32(lx), gy - np.float32(ly)
        rrs.append(np.hypot(dx, dy))
        ths.append(np.arctan2(dy, dx))
    clip = _clip_mask(I, clip_levels)
    clip_d = cv2.dilate(clip.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) if clip.any() else clip
    finite = np.isfinite(I).all(axis=2)
    ext = np.zeros((h, w), bool)
    for o in ext_geoms:
        if o["cx"] + o["R"] + 2 < x0 or o["cx"] - o["R"] - 2 > x1 or o["cy"] + o["R"] + 2 < y0 or o["cy"] - o["R"] - 2 > y1:
            continue
        ext |= np.hypot(gx - np.float32(o["cx"] - x0), gy - np.float32(o["cy"] - y0)) < (o["R"] + 2.0)
    bad0 = clip_d | ext | ~finite

    # 背景の平面: すべての玉ボケの外側の環（和集合から 2 px 以上離れた画素）
    anyd = np.zeros((h, w), bool)
    for k in range(n):
        anyd |= rrs[k] < Rs[k] + 3.0
    Rref = float(np.mean(Rs))
    dist_u = cv2.distanceTransform((~anyd).astype(np.uint8), cv2.DIST_L2, 3)
    ringsel = (dist_u >= 2.0) & (dist_u <= max(0.35 * Rref, 6.0)) & ~bad0
    ccx, ccy = float(np.mean([c[0] for c in lc])), float(np.mean([c[1] for c in lc]))
    D = np.empty((h, w, 3), np.float32)
    planes = []
    for c in range(3):
        coef = _plane_fit(gx[ringsel], gy[ringsel], I[..., c][ringsel], ccx, ccy, Rref)
        bg = coef[0] + coef[1] * (gx - ccx) / Rref + coef[2] * (gy - ccy) / Rref
        D[..., c] = np.nan_to_num(I[..., c] - bg.astype(np.float32))
        planes.append(coef)

    # 縁 (R, sigma): 縁が見えている弧で、他の玉ボケの円の内側を除いて当てはめる
    bads, radii, sigmas, pms, hmaxs = [], [], [], [], []
    for k in range(n):
        oth = np.zeros((h, w), bool)
        for j in range(n):
            if j != k:
                oth |= rrs[j] < Rs[j] + 2.0
        bad_k = bad0 | oth
        ri = gs[k]["ray_inlier"]
        rv = ri | np.roll(ri, 1) | np.roll(ri, -1)
        sec = rv[np.minimum(((ths[k] % (2 * math.pi)) / (2 * math.pi) * N_RAYS).astype(np.int32), N_RAYS - 1)]
        hmax = min(Rs[k] + 14.0, 1.45 * Rs[k] - 1.0)
        pm = (rrs[k] <= hmax) & sec & ~bad_k
        if int(pm.sum()) < 12:
            return None, None, "profile", k
        ef = _edge_fit_channels(rrs[k], D, pm, Rs[k], hmax)
        if ef is None:
            return None, None, "profile", k
        bads.append(bad_k)
        radii.append(ef[0])
        sigmas.append(ef[1])
        pms.append(pm)
        hmaxs.append(hmax)

    # 交互最適化
    Es = [[_edge_profile(rrs[k], radii[k][c], sigmas[k][c]) for c in range(3)] for k in range(n)]
    M = np.zeros((n, 3, h, w), np.float32)
    Pm = np.zeros((n, 3, h, w), np.float32)
    S = np.zeros((3, h, w), np.float32)
    coefs = [[None] * 3 for _ in range(n)]
    for it in range(CLUSTER_ITERS):
        for k in range(n):
            for c in range(3):
                Rc, sc = radii[k][c], sigmas[k][c]
                E = Es[k][c]
                lim = max(1.5, 1.8 * sc)
                d_edge = Rc - rrs[k]
                if it == 0:
                    target = D[..., c]
                    sel = (rrs[k] <= Rc - 0.5) & ~bads[k] & (d_edge >= lim)
                    w_all = E * E
                else:
                    target = D[..., c] - (S[c] - M[k, c])
                    sel = (rrs[k] <= Rc - 0.5) & ~bad0 & (d_edge >= lim)
                    share = np.clip(M[k, c] / np.maximum(S[c], 1e-12), 0.0, 1.0)
                    w_all = E * E * (0.25 + 0.75 * share)
                if int(sel.sum()) < 40:
                    return None, None, "few_pixels", k
                idx = np.flatnonzero(sel.ravel())
                if idx.size > FIT_MAX_PIXELS:
                    idx = idx[::int(math.ceil(idx.size / FIT_MAX_PIXELS))]
                rho = (rrs[k].ravel()[idx] / Rc).astype(np.float64)
                A = _basis(rho, ths[k].ravel()[idx].astype(np.float64), CLUSTER_BASIS_NANG) * E.ravel()[idx][:, None]
                y = target.ravel()[idx].astype(np.float64)
                coef = _huber_lstsq(A, y, w_all.ravel()[idx].astype(np.float64))
                coefs[k][c] = coef
                zone = rrs[k] <= Rc + 4.0 * sc + 1.0
                Pz = np.maximum(_basis((rrs[k][zone] / Rc).astype(np.float64), ths[k][zone].astype(np.float64),
                                       CLUSTER_BASIS_NANG) @ coef, 0.0)
                Pm[k, c][zone] = Pz
                Mnew = Pm[k, c] * E
                S[c] += Mnew - M[k, c]
                M[k, c] = Mnew
    # 振幅 a_k >= 0（光の加算）
    inner_any = np.zeros((h, w), bool)
    for k in range(n):
        inner_any |= rrs[k] <= (min(radii[k]) - 1.5)
    use = inner_any & ~bad0
    idx = np.flatnonzero(use.ravel())
    amps = np.ones((n, 3))
    if idx.size >= 20 * n:
        if idx.size > 20000:
            idx = idx[::int(math.ceil(idx.size / 20000))]
        for c in range(3):
            A = np.stack([M[k, c].ravel()[idx] for k in range(n)], 1).astype(np.float64)
            a, _ = nnls(A, D[..., c].ravel()[idx].astype(np.float64))
            amps[:, c] = np.clip(a, 0.5, 2.0)
    for k in range(n):
        for c in range(3):
            M[k, c] *= np.float32(amps[k, c])
            Pm[k, c] *= np.float32(amps[k, c])
            coefs[k][c] = coefs[k][c] * amps[k, c]
    S = M.sum(axis=0)
    Dcl = np.ascontiguousarray(D.transpose(2, 0, 1))
    noise_fine = _annulus_noise(D, ringsel)
    lvl_c = max(float(np.median(_luma3(D)[inner_any])) if inner_any.any() else 1e-9, 1e-9)
    ann_frac = _annulus_structure(D, dist_u + 3.0, Rref, bad0, noise_y, lvl_c)

    fits = []
    for k in range(n):
        Rc3, sc3 = radii[k], sigmas[k]
        tb = int(math.ceil(max(rc + 4.0 * sc_ for rc, sc_ in zip(Rc3, sc3)))) + 2
        ty0, ty1, tx0, tx1 = _roi_box(lc[k][0], lc[k][1], tb, (h, w))
        sl = (slice(ty0, ty1), slice(tx0, tx1))
        rrt = rrs[k][sl]
        ht, wt = rrt.shape
        Kt = np.ascontiguousarray(M[k][:, ty0:ty1, tx0:tx1])
        Pt = np.ascontiguousarray(Pm[k][:, ty0:ty1, tx0:tx1])
        St = S[:, ty0:ty1, tx0:tx1]
        Down = np.ascontiguousarray(Dcl[:, ty0:ty1, tx0:tx1] - (St - Kt))             # 玉ボケ k の取り分 = D - (他の玉ボケのモデル)
        dom = (Kt[1] > CLUSTER_DOMINANT * St[1]) & (St[1] > 1e-9)
        badt = bad0[sl]
        finite_t = finite[sl]
        d_b = np.full((ht, wt), np.inf, np.float32)
        band0 = max(1.5, 0.04 * Rs[k])
        tmap = np.zeros((3, ht, wt), np.float32)
        vmap = np.zeros((3, ht, wt), bool)
        ok = True
        for c in range(3):
            Rc, sc = Rc3[c], sc3[c]
            E = Es[k][c][sl]
            lim = max(1.5, 1.8 * sc)
            d_edge = Rc - rrt
            sel = (rrt <= Rc - 0.5) & ~badt & (d_edge >= lim) & dom
            if int(sel.sum()) < 40:
                ok = False
                break
            Kref = float(np.median(Kt[c][sel]))
            v = sel & (Kt[c] > 0.15 * Kref) & (d_edge >= max(1.0, sc)) & (E >= 0.84)
            t = np.zeros((ht, wt), np.float32)
            t[v] = np.clip(Down[c][v] / Kt[c][v] - 1.0, -0.6, 0.6)
            tmap[c], vmap[c] = t, v
        if not ok:
            fits.append(None)
            continue
        others = (((rrt < Rs[k] + 1.0) & ~dom) | ~finite_t | ext[sl])
        fits.append({
            "box_img": (y0 + ty0, y0 + ty1, x0 + tx0, x0 + tx1),
            "center_box": (lc[k][0] - tx0, lc[k][1] - ty0),
            "radii": list(Rc3), "sigmas": list(sc3), "coefs": coefs[k],
            "K": Kt, "P": Pt, "t": tmap, "v": vmap,
            "D": Down, "rr": rrt, "pm": pms[k][sl] & (rrt <= hmaxs[k]),
            "hmax": hmaxs[k], "d_b": d_b, "circular": True, "R_geom": Rs[k],
            "bad": badt, "others": others, "band0": band0,
            "clip_box": clip[sl], "planes": planes,
            "mask_box_arr": rrt < Rs[k],
            "noise_fine": noise_fine, "ann_frac": ann_frac,
        })
    cl = {"roi": (y0, y1, x0, x1), "D": Dcl, "K": np.ascontiguousarray(S),
          "Mg": [np.ascontiguousarray(M[k, 1]) for k in range(n)],
          "rrs": rrs, "lc": lc, "radii": radii, "sigmas": sigmas, "Rs": Rs,
          "invalid": ext | ~finite, "clip": clip, "noise_fine": noise_fine, "ann_frac": ann_frac,
          "amps": amps}
    return fits, cl, None, None


# ------------------------------------------------------------------ S. Smooth モード（玉ボケごとの内部の平滑化）
def _nblur(x, m, s):
    """マスク m（float32, 0-1）で正規化したガウシアン。x: (h, w) または (h, w, c)。"""
    if x.ndim == 3:
        num = cv2.GaussianBlur(x * m[..., None], (0, 0), s)
        den = cv2.GaussianBlur(m, (0, 0), s)[..., None]
    else:
        num = cv2.GaussianBlur(x * m, (0, 0), s)
        den = cv2.GaussianBlur(m, (0, 0), s)
    return (num / np.maximum(den, 1e-3)).astype(np.float32)


def _rim_taper_in(d, sig):
    """縁から内側への距離 d [px] での Smooth の重み。縁の帯 max(SMOOTH_RIM_MIN_BAND, SIG_K x sigma) は触らない（縁の特性を残す）。"""
    b = max(SMOOTH_RIM_MIN_BAND, SMOOTH_RIM_SIG_K * sig)
    ramp = max(SMOOTH_RIM_RAMP, SMOOTH_RIM_SIG_K * sig)
    return _smoothstep((d - b) / ramp)


def _rim_taper_out(d, sig):
    """縁の外側で、縁のにじみ（約 SMOOTH_SKIRT_K sigma）が届かない画素の重み（クラスタで隣の玉ボケの縁の裾を避けるため）。"""
    ramp = max(SMOOTH_RIM_RAMP, SMOOTH_RIM_SIG_K * sig)
    return _smoothstep((-d - SMOOTH_SKIRT_K * sig - 0.3) / ramp)


def _geom_conf(d):
    """Smooth モードの幾何的な信頼度（テンプレートとの相関は使わない）。"""
    f_vis = float(_smoothstep((max(d.visibility, d.vis_eff) - WEAK_VIS) / (MIN_VISIBILITY + 0.1 - WEAK_VIS)))
    f_clip = float(np.clip((CLIP_FRAC_MAX - d.clipped_frac) / 0.35, 0.0, 1.0))
    f_r = float(np.clip((d.radius - MIN_RADIUS) / (FULL_CONF_RADIUS - MIN_RADIUS), 0.0, 1.0))
    f_c = float(_smoothstep((d.contrast - MIN_CONTRAST) / (SMOOTH_FULL_CONTRAST - MIN_CONTRAST)))
    return f_vis * f_clip * f_r * f_c


def _build_smooth_unit_impl(u):
    """Smooth モードの描き直し用データを作る。u: {"roi", "D"(3,h,w), "K"(3,h,w), "members", "invalid", "clip", "noise_fine"}。
    members: [{"disc", "d_in"(h,w), "sigma", "w_geo", "share"(h,w) or None}]。
    戻り値は dict（roi, wmap, base, tex, active, ...）。

    d(x) = -s_smooth * wmap(x) * (B(r_after)(x) - mean),   r_after = D - sum K - s_tex * (テクスチャ補正の取り除き量)
    B はマスク付きのガウシアン(SMOOTH_SIGMA_N)。B は線形なので B(D - K) と B(取り除き量) を別々に保持し、描き直しで合成する。"""
    D = u["D"]
    K = u["K"]
    h, w = D.shape[1:]
    members = u["members"]
    cls = members[0]["disc"].cluster_id >= 0

    # 縁の帯を除いた内部の重み
    if len(members) == 1 and not cls:
        mb = members[0]
        ew = _rim_taper_in(mb["d_in"], mb["sigma"]).astype(np.float32)
    else:
        in_any = np.zeros((h, w), np.float32)
        prod = np.ones((h, w), np.float32)
        for mb in members:
            t_in = _rim_taper_in(mb["d_in"], mb["sigma"]).astype(np.float32)
            t_out = _rim_taper_out(mb["d_in"], mb["sigma"]).astype(np.float32)
            in_any = np.maximum(in_any, t_in)
            prod *= np.maximum(t_in, t_out)
        ew = np.minimum(in_any, prod)
    invalid, clip = u["invalid"], u["clip"]
    ew[invalid] = 0.0
    if clip.any():
        dist = cv2.distanceTransform((~clip).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ew *= _smoothstep((dist - 2.5) / 2.0).astype(np.float32)
    if invalid.any():
        dist_o = cv2.distanceTransform((~invalid).astype(np.uint8), cv2.DIST_L2, 3)
        ew *= _smoothstep((dist_o - 1.0) / 2.0).astype(np.float32)

    # 地合い（モデルの残差）
    Dm = np.nan_to_num(D.transpose(1, 2, 0))
    Km = K.transpose(1, 2, 0)
    resid = (Dm - Km).astype(np.float32)
    rL = _luma3(resid)
    m_valid = (ew > 0.02).astype(np.float32)
    core = cv2.erode(((ew > 0.5)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # ピントの合った構造の検出は、縁の位置誤差の残差（段差 x 位置ずれで大きい）が届かない、縁から離れた画素だけで行う
    d_rim = np.full((h, w), np.inf, np.float32)
    d_hid = np.full((h, w), np.inf, np.float32)
    inside_all = [mb["d_in"] > 0 for mb in members]
    for k_, mb in enumerate(members):
        a_ = np.abs(mb["d_in"])
        d_rim = np.minimum(d_rim, a_)
        if len(members) > 1:
            # 隣の玉ボケの光の内側にある縁(隠れた縁)は、見えている弧より位置の精度が低く、残差が遠くまで届く
            hid = np.zeros((h, w), bool)
            for j_, ins in enumerate(inside_all):
                if j_ != k_:
                    hid |= ins
            d_hid = np.minimum(d_hid, np.where(hid, a_, np.inf))
    sig_e = max(mb["sigma"] for mb in members)
    far_zone = (d_rim > max(RIM_FAR_MIN, 2.0 * sig_e + 1.0)) & (d_hid > HIDDEN_RIM_FAR)
    far = core & far_zone
    if int(far.sum()) >= 30:
        core = far
    info = {"q": float("nan"), "protect_frac": 0.0, "gate": 0.0}
    out = {"roi": u["roi"], "active": False, "info": info}
    wg = np.zeros((h, w), np.float32)
    for mb in members:
        share = mb["share"]
        wg += np.float32(mb["w_geo"]) * (np.float32(1.0) if share is None else share)
    if float(wg.max()) <= 0.0 or int(core.sum()) < 30:
        return out

    # ピントの合ったディテールのゲート
    Rw = [mb["disc"].radius for mb in members if mb["w_geo"] > 0]
    s_big = float(np.clip(np.mean(Rw) / MID_BAND_DIV, MID_BAND_MIN + 1.0, 40.0))
    g07 = _nblur(rL, m_valid, FINE_BAND[0])
    g15 = _nblur(rL, m_valid, FINE_BAND[1])
    gbig = _nblur(rL, m_valid, s_big)
    fine, mid = g07 - g15, g15 - gbig
    nf = float(u["noise_fine"])
    vf, vm = _band_var_ratio(FINE_BAND[0], FINE_BAND[1], s_big)
    nm = nf * math.sqrt(max(vm, 0.0) / max(vf, 1e-12))
    e_f = max(float(np.mean(fine[core] ** 2)) - nf * nf, 0.0)
    e_m = max(float(np.mean(mid[core] ** 2)) - nm * nm, 0.0)
    q = e_f / (e_m + (0.5 * nm) ** 2 + 1e-18)
    gate_q = 1.0 - float(_smoothstep((q - GATE_Q_FULL) / (GATE_Q_ZERO - GATE_Q_FULL)))
    sig_rob = max(_robust_std(fine[core]), nf, 1e-9)
    sig_map = np.full((h, w), sig_rob, np.float32)
    if len(members) > 1:
        # 玉ボケごとにもやもやの細かさが違う（相関長が短い玉ボケは細かい帯域が強い）ので、ロバストな sigma は支配的な玉ボケごとに測る
        for mb in members:
            reg = core & (mb["share"] >= 0.5)
            if int(reg.sum()) >= 200:
                sig_map[mb["share"] >= 0.5] = max(_robust_std(fine[reg]), nf, 1e-9)
    hi = (np.abs(fine) > TAIL_K * sig_map) & (ew > 0.5) & far_zone
    ks = 2 * TAIL_DILATE + 1
    prot = cv2.dilate(hi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))).astype(bool)
    frac = float(prot[core].mean())
    gate_f = 1.0 - float(_smoothstep((frac - PROTECT_FRAC_FULL) / (PROTECT_FRAC_ZERO - PROTECT_FRAC_FULL)))
    af = float(u.get("ann_frac", 0.0))
    gate_a = 1.0 - float(_smoothstep((af - ANN_FRAC_FULL) / (ANN_FRAC_ZERO - ANN_FRAC_FULL)))
    # モデルが大きく外れている（縁が内側のリングに吸われた・形が合わない等の実写の失敗）玉ボケは、中間帯域の残差がもやもやの大きさを
    # 大きく超える。玉ボケの明るさに対する中間帯域の残差の rms が REL_ZERO を超えたら触らない
    lvl_k = max(float(np.median(_luma3(np.ascontiguousarray(K.transpose(1, 2, 0)))[core])), 1e-9)
    rel = math.sqrt(e_m) / lvl_k
    gate_r = 1.0 - float(_smoothstep((rel - SMOOTH_REL_FULL) / (SMOOTH_REL_ZERO - SMOOTH_REL_FULL)))
    gate = gate_q * gate_f * gate_a * gate_r
    info.update(q=q, protect_frac=frac, gate=gate, ann_frac=af, rel=rel)
    if gate <= 0.0:
        return out
    soft = cv2.GaussianBlur(prot.astype(np.float32), (0, 0), 1.0)
    pw = (1.0 - np.minimum(1.0, 2.0 * soft)).astype(np.float32)
    wmap = (wg * np.float32(gate) * ew * pw).astype(np.float32)
    if float(wmap.max()) <= 0.0:
        return out

    # 帯域制限 B（細かい粒状は残す）。保護した画素・無効な画素は B の入力から外す
    m_b = (m_valid * (~prot).astype(np.float32)).astype(np.float32)
    # 取り除くのは中間帯域 (SMOOTH_SIGMA_N ... r/4) だけ。それより大きな構造（背景の勾配・モデルの形の誤差）は触らない。
    # 触ると、重みの境界（縁の帯）に段差ができ、実写ではモデルの誤差が大きいのでかえってボケの内部の構造が増える
    base = _nblur(resid, m_b, SMOOTH_SIGMA_N) - (_nblur(resid, m_b, s_big) if SMOOTH_BANDLIMIT_BIG else 0.0)
    tex = None
    tex_full = u.get("tex_full")
    if tex_full is not None:
        tf_ = np.ascontiguousarray(tex_full.transpose(1, 2, 0))
        tex = _nblur(tf_, m_b, SMOOTH_SIGMA_N) - (_nblur(tf_, m_b, s_big) if SMOOTH_BANDLIMIT_BIG else 0.0)
    out.update(wmap=wmap, base=base, tex=tex, active=True)
    return out


# 実画像では縮退した入力（同心円・平坦・全面白飛びなど）が現れる。解析は例外を出さず、その玉ボケ / クラスタだけ諦める
def _fit_geometry(*a, **k):
    try:
        return _fit_geometry_impl(*a, **k)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        return None, "error", None


def _fit_disc_model(*a, **k):
    try:
        return _fit_disc_model_impl(*a, **k)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        return None, "error"


def _fit_cluster(*a, **k):
    try:
        return _fit_cluster_impl(*a, **k)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        return None, None, "error", 0


def _build_smooth_unit(u):
    try:
        return _build_smooth_unit_impl(u)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        return {"roi": u["roi"], "active": False, "info": {"q": float("nan"), "protect_frac": 0.0, "gate": 0.0}}


# ------------------------------------------------------------------ 解析本体
def _make_disc_from_geom(g):
    d = BokehDisc(cx=g["cx"], cy=g["cy"], radius=g["R"])
    d.visibility = g["visibility"]
    d.vis_eff = g.get("vis_eff", g["visibility"])
    d.contrast = g["contrast"]
    d.clipped_frac = g["clip_frac"]
    return d


def analyze(img, clip_levels=None):
    """画像全体を解析して BokehAnalysis を返す（段階 A-E, G）。"""
    t_all = time.perf_counter()
    timings = {}
    img = np.asarray(img)
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    H, W = img.shape[:2]
    ana = BokehAnalysis(shape=(H, W))
    if img.ndim != 3 or img.shape[2] < 3 or min(H, W) < 48:
        return ana
    if clip_levels is None:
        try:
            clip_levels = psf_restoration.detect_clip_levels(img)
        except Exception:
            clip_levels = None
        if clip_levels is not None:
            # 一様な背景がヒストグラムのスパイクとして誤検出されるのを避ける（飽和は WB 後でも 0.3 を下回らない）
            clip_levels = [lv if (lv is not None and lv >= MIN_CLIP_LEVEL) else None for lv in clip_levels]
            if all(lv is None for lv in clip_levels):
                clip_levels = None
    ana.clip_levels = clip_levels

    t0 = time.perf_counter()
    Y = _luma(img)
    noise_y = _noise_y(img)
    eps = float(np.clip(2.0 * noise_y, L_FLOOR, 0.02))
    cands = _detect_candidates(Y, eps)
    ana.n_candidates = len(cands)
    timings["detect"] = time.perf_counter() - t0

    # B. 幾何
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261018)
    geoms = []
    rejected_discs = []
    blobs = []
    for (x, y, r, _) in cands:
        g, reason, partial = _fit_geometry(Y, img, clip_levels, eps, x, y, r, rng)
        if ENABLE_CLUSTERS and r >= HOUGH_BLOB_MIN_R and (g is None or g["R"] < HOUGH_BLOB_RATIO * r) and len(blobs) < HOUGH_MAX_BLOBS:
            blobs.append((x, y, r))
        if g is None:
            if partial is not None and len(rejected_discs) < MAX_REJECTED_RECORDS:
                rd = BokehDisc(cx=partial[0], cy=partial[1], radius=partial[2])
                rd.reasons.append(reason)
                rejected_discs.append(rd)
            continue
        geoms.append(g)
        if ENABLE_CLUSTERS and g["nb"] and g["R"] >= MIN_RADIUS and len(blobs) < HOUGH_MAX_BLOBS:
            blobs.append((g["cx"], g["cy"], HOUGH_NEIGHBOR_REL * g["R"]))
    # 重なった玉ボケの塊: Hough 変換で個々の円を探し、既に見つかった円と別のものを幾何フィットにかける
    seeds = []
    for (x, y, r) in blobs:
        try:
            hs_ = _hough_seeds(Y, eps, x, y, r)
        except cv2.error:
            hs_ = []
        for (sx, sy, sr) in hs_:
            if any(not g["low_vis"] and math.hypot(sx - g["cx"], sy - g["cy"]) < 0.25 * max(sr, g["R"])
                   and abs(sr - g["R"]) < 0.3 * max(sr, g["R"]) for g in geoms) or any(math.hypot(sx - q[0], sy - q[1]) < 0.25 * max(sr, q[2]) and abs(sr - q[2]) < 0.3 * max(sr, q[2])
                                          for q in seeds):
                continue
            seeds.append((sx, sy, sr))
    for (sx, sy, sr) in seeds:
        g, reason, partial = _fit_geometry(Y, img, clip_levels, eps, sx, sy, sr, rng)
        if g is not None:
            geoms.append(g)
    # 重複の除去（異なるスケールで同じ玉ボケが見つかる）
    geoms.sort(key=lambda g: -g["visibility"] * g["contrast"])
    uniq = []
    for g in geoms:
        dup = False
        for u in uniq:
            m = max(g["R"], u["R"])
            if math.hypot(g["cx"] - u["cx"], g["cy"] - u["cy"]) < 0.3 * m and abs(g["R"] - u["R"]) < 0.3 * m:
                dup = True
                break
        if not dup:
            uniq.append(g)
    geoms = uniq
    # 縁の可視率が 0.6 未満のものは、見えない弧が隣の円の内側にあるときだけ残す（重なった玉ボケ）
    geoms, dropped = _resolve_low_visibility(geoms)
    for g in dropped:
        if len(rejected_discs) < MAX_REJECTED_RECORDS:
            rd = BokehDisc(cx=g["cx"], cy=g["cy"], radius=g["R"])
            rd.reasons.append("visibility")
            rejected_discs.append(rd)
    timings["geometry"] = time.perf_counter() - t0

    discs = []
    for g in geoms:
        discs.append(_make_disc_from_geom(g))
    # 重なり判定
    n = len(geoms)
    overlap_solid = [0.0] * n          # 縁の可視率が十分な幾何どうしだけで数えた重なり（クラスタが成立しないときの従来の判定）
    low = [bool(g["low_vis"]) for g in geoms]
    if n:
        cxy = np.array([[g["cx"], g["cy"]] for g in geoms])
        Rs = np.array([g["R"] for g in geoms])
        from scipy.spatial import cKDTree
        tree = cKDTree(cxy)
        rmax = float(Rs.max())
        for i in range(n):
            area_i = math.pi * Rs[i] ** 2
            ov = ovs = 0.0
            for j in tree.query_ball_point(cxy[i], Rs[i] + rmax):
                if j == i:
                    continue
                dd = math.hypot(*(cxy[i] - cxy[j]))
                a_ = _circle_overlap_area(Rs[i], Rs[j], dd)
                ov += a_
                if not low[j]:
                    ovs += a_
            discs[i].overlap_frac = min(ov / area_i, 1.0)
            overlap_solid[i] = min(ovs / area_i, 1.0)
    # クラスタ: 円が交わる連結成分のうち、孤立した玉ボケの条件（重なり <= 15%、縁の可視率 >= 0.6）を満たさないものを含むもの。
    # それ以外の連結成分（軽く触れているだけ）は従来どおり個別に扱う
    clusters = {}
    for comp in (_cluster_components(geoms) if ENABLE_CLUSTERS else []):
        needs = any(geoms[i]["low_vis"] or discs[i].overlap_frac > OVERLAP_MAX for i in comp)
        if needs and len(comp) <= CLUSTER_MAX_MEMBERS:
            clusters[len(clusters)] = comp
    in_cluster = {}
    for cid, comp in clusters.items():
        for i in comp:
            in_cluster[i] = cid
            discs[i].cluster_id = cid
    for i in range(n):
        if i not in in_cluster:
            if geoms[i]["low_vis"]:
                discs[i].reasons.append("visibility")
            elif discs[i].overlap_frac > OVERLAP_MAX:
                discs[i].reasons.append("overlap")
        if discs[i].clipped_frac >= CLIP_FRAC_MAX:
            discs[i].reasons.append("clipped")
        if discs[i].radius < MIN_RADIUS:
            discs[i].reasons.append("small")
    ana.n_clusters = len(clusters)
    ana.cluster_sizes = [len(c) for c in clusters.values()]
    ana.discs = discs + rejected_discs

    # C. 滑らかなモデル
    t0 = time.perf_counter()
    neigh_all = [(g["cx"], g["cy"], g["R"]) for g in geoms]
    cluster_fits = {}
    cluster_data = {}
    for cid, comp in list(clusters.items()):
        members = list(comp)
        fits_c = None
        while len(members) >= 2:
            ext_geoms = [geoms[j] for j in range(n) if j not in members]
            fits_c, cl, reason_c, bad_k = _fit_cluster(img, [geoms[i] for i in members], ext_geoms, clip_levels, noise_y)
            if fits_c is None:
                # 同時フィットが成り立たない原因の候補（見かけだけの円など）を外して、残りでやり直す
                gone, why = members.pop(bad_k), "cluster_" + str(reason_c)
            else:
                # 低可視率の候補のうち、縁の比が非現実的なもの（文字の塊など）は玉ボケではない。外してやり直す
                sp = [k_ for k_, (i, f_) in enumerate(zip(members, fits_c))
                      if geoms[i]["low_vis"] and (f_ is None or not CLUSTER_RIM_RANGE[0] <= _rim_ratio_of(f_) <= CLUSTER_RIM_RANGE[1])]
                if not sp:
                    break
                gone, why = members.pop(sp[0]), "cluster_rim"
            discs[gone].cluster_id = -1
            discs[gone].reasons.append(why)
            in_cluster.pop(gone, None)
            fits_c = None
        if fits_c is None or len(members) < 2:
            # クラスタが成立しなかった: 残った玉ボケは孤立した玉ボケとして、従来の条件（可視率・重なり）で判定する
            for i in members:
                discs[i].cluster_id = -1
                in_cluster.pop(i, None)
                if geoms[i]["low_vis"]:
                    discs[i].reasons.append("visibility")
                elif overlap_solid[i] > OVERLAP_MAX:
                    discs[i].reasons.append("overlap")
            clusters.pop(cid)
            continue
        clusters[cid] = members
        for i, f_ in zip(members, fits_c):
            cluster_fits[i] = f_
        cluster_data[cid] = {"cl": cl, "discs": [discs[i] for i in members]}
    ana.n_clusters = len(clusters)
    ana.cluster_sizes = [len(c) for c in clusters.values()]

    def post_fit(d, fit, reason):
        if fit is None:
            d.reasons.append(reason)
            return
        d._fit = fit
        d.radii = tuple(fit["radii"])
        d.sigmas = tuple(fit["sigmas"])
        d.roi = fit["box_img"]
        # 縁の計測（輝度でなく G を代表にする）
        coef = fit["coefs"][1]
        rho = np.linspace(0.0, 1.0, 101)
        prad = sum(coef[k] * col for k, col in enumerate(_radial_cols(rho)))
        a = (rho >= 0.85) & (rho <= 0.95)
        b = rho <= 0.3
        den = float(prad[b].mean())
        d.rim_ratio = float(prad[a].mean() / den) if abs(den) > 1e-9 else float("nan")
        d.edge_width = EDGE_1090 * fit["sigmas"][1]
        if not (RIM_RATIO_RANGE[0] <= d.rim_ratio <= RIM_RATIO_RANGE[1]):
            # 縁の比が非現実的（輪の形の物体は中心が暗く、負や巨大な値になる）
            d.reasons.append("rim_implausible")
            return
        # テクスチャのグリッド化（チャンネル平均）
        fit["gsrc"] = [_grid_source(fit["t"][c], fit["v"][c], fit["radii"][c]) for c in range(3)]
        fit["shift"] = 0.0
        tg = _grid_from_fit(fit)
        d.t_grid = tg
        d.detail_std = _robust_std(tg)
        valid_frac = float(np.isfinite(tg).sum()) / float(_RBIN_OK.sum())
        if valid_frac < 0.3:
            d.reasons.append("few_valid")
            # クラスタの玉ボケは、隣に支配された領域は t を測らないので有効なセルが少ない。Smooth は残差全体を使うので、少なくても対象にする
            if d.cluster_id >= 0 and valid_frac >= CLUSTER_MIN_VALID and d.detail_std <= SMOOTH_DETAIL_STD_MAX:
                d.smooth_ok = float(np.nanmean(np.abs(tg) > OUTLIER_T)) <= OUTLIER_FRAC_MAX
            return
        # 一部だけ大きくずれている（検出されなかった隣の玉ボケの重なり、前景の物体など）。
        # 中央値ベースの std には出ないので、外れ値の割合で見る
        contaminated = float(np.nanmean(np.abs(tg) > OUTLIER_T)) > OUTLIER_FRAC_MAX
        if d.detail_std > DETAIL_STD_MAX:
            d.reasons.append("detail")
            d.smooth_ok = (d.detail_std <= SMOOTH_DETAIL_STD_MAX) and not contaminated
            return
        if contaminated:
            d.reasons.append("contaminated")
            return
        d.accepted = True
        d.smooth_ok = True
        d.conc_profile, _ = _radial_profile(tg)

    for i, (d, g) in enumerate(zip(discs, geoms)):
        if d.reasons:
            continue
        if i in in_cluster:
            fit = cluster_fits.get(i)
            reason = "few_pixels"
        else:
            neighbors = [neigh_all[j] for j in range(n) if j != i]
            fit, reason = _fit_disc_model(img, g, neighbors, clip_levels, noise_y)
        post_fit(d, fit, reason)
    # クラスタのどの玉ボケも使えなかった（文字の丸などの見かけの円が重なって見えただけ）: 孤立した玉ボケの条件を満たすものは、
    # 従来どおり個別に判定し直す
    for cid in list(cluster_data.keys()):
        comp = clusters[cid]
        if any(discs[i].smooth_ok for i in comp):
            continue
        for i in comp:
            d = discs[i]
            d.cluster_id = -1
            if geoms[i]["low_vis"] or overlap_solid[i] > OVERLAP_MAX:
                continue
            if any(r_ not in ("small", "clipped") for r_ in d.reasons):
                d.reasons = [r_ for r_ in d.reasons if r_ in ("small", "clipped")]
                d._fit = None
            if d.reasons:
                continue
            neighbors = [neigh_all[j] for j in range(n) if j != i]
            fit, reason = _fit_disc_model(img, geoms[i], neighbors, clip_levels, noise_y)
            post_fit(d, fit, reason)
        cluster_data.pop(cid)
        clusters.pop(cid)
    ana.n_clusters = len(clusters)
    ana.cluster_sizes = [len(c) for c in clusters.values()]
    timings["fit"] = time.perf_counter() - t0

    # D/E. テンプレート・前後・信頼度
    t0 = time.perf_counter()
    try:
        _template_and_weights(ana, img, clip_levels)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        # テンプレートが作れなければ Texture は諦める（Smooth はテンプレートに依存しない）
        ana.template = None
        for d in ana.discs:
            if d.accepted and d.k_smooth is None:
                d.accepted = False
                d.reasons.append("template_error")
    timings["template"] = time.perf_counter() - t0

    # S. Smooth モード（テンプレートに依存しない、玉ボケごと / クラスタごとの内部の平滑化）の描き直し用データ
    t0 = time.perf_counter()
    try:
        if ENABLE_SMOOTH:
            _smooth_stage(ana, cluster_data)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, IndexError, ZeroDivisionError, cv2.error):
        ana.smooth_units = []
    for d in ana.discs:
        d._fit = None
        d._T = None
    timings["smooth"] = time.perf_counter() - t0

    # G. 縁の大域計測
    _global_rim(ana)
    timings["total"] = time.perf_counter() - t_all
    ana.timings = timings
    global last_timings
    last_timings = dict(timings)
    return ana


_REG_ROUNDS = ((1.0, 13),)
FIT_MAX_PIXELS = 6000         # 滑らかなモデルの当てはめに使う画素数の上限（滑らかなので間引いてよい）
TEMPLATE_SMOOTH = 0.8         # もやもや成分の平滑化の sigma [セル]
LEAVE_ONE_OUT = True          # 玉ボケごとに、その玉ボケ自身を除いたテンプレートで補正する（自分の背景ディテールの混入を防ぐ）
BETA_OUTLIER = 2.5            # beta が基準（信頼度 x 半径 x コントラストで重み付けした中央値）のこの倍を超える玉ボケは対象外
RIM_RATIO_RANGE = (0.4, 2.5)  # 縁の比がこの範囲外（輪の形の物体は中心が暗く負や巨大な値になる）の玉ボケは対象外
TEMPLATE_MAX_DISCS = 64       # テンプレートの推定に使う玉ボケの上限（有効セルが多い順）


def _template64(T):
    """探索用の 64x64 テンプレート（NaN 部分は NaN のまま）。"""
    Tz = np.nan_to_num(T).astype(np.float32)
    v = np.isfinite(T).astype(np.float32)
    n = cv2.resize(Tz * v, (GRID // 2, GRID // 2), interpolation=cv2.INTER_AREA)
    d = cv2.resize(v, (GRID // 2, GRID // 2), interpolation=cv2.INTER_AREA)
    out = np.full(n.shape, np.nan, np.float32)
    ok = d > 0.99
    out[ok] = n[ok] / d[ok]
    return out


def _register_shifts(acc, signs, get_T, span_scale, npts):
    """各玉ボケのテクスチャ用半径のずれ(px)を、（その玉ボケ自身を除いた）テンプレートとの相関が最大になるように探索する。"""
    half = GRID // 2
    for i, (d, s) in enumerate(zip(acc, signs)):
        T64 = _template64(get_T(i))
        fit = d._fit
        span = max(1.5, 0.05 * d.radius) * span_scale
        base = fit["shift"]
        cand = base + np.linspace(-span, span, npts)
        ccx, ccy = fit["center_box"]
        sc = np.empty(npts)
        for k, sh in enumerate(cand):
            tg = _to_grid(fit["gsrc"][1], ccx, ccy, fit["radii"][1] + sh, half)
            sc[k] = _corr(tg if s > 0 else -_rot180(tg), T64)
        k = int(np.argmax(sc))
        sh = float(cand[k])
        if 0 < k < npts - 1:
            den = sc[k - 1] - 2 * sc[k] + sc[k + 1]
            if den < -1e-12:
                sh += float(np.clip(0.5 * (sc[k - 1] - sc[k + 1]) / den, -1, 1)) * (cand[1] - cand[0])
        fit["shift"] = sh
        d.t_grid = _grid_from_fit(fit, sh)


def _beta_corr(g, s, Tt):
    """符号 s を固定して、玉ボケのテクスチャ g をテンプレート Tt へ当てはめたゲイン beta（>=0）と相関。"""
    a = g if s > 0 else -_rot180(g)
    ok = np.isfinite(a) & np.isfinite(Tt)
    den = float((Tt[ok] ** 2).sum())
    beta = max(float((a[ok] * Tt[ok]).sum()) / den, 0.0) if den > 1e-12 and ok.any() else 0.0
    return beta, _corr(a, Tt)


def _fit_template(ana, acc):
    """前後の符号・大域テンプレート T・玉ボケごとの beta（leave-one-out）を求める。T が作れなければ None。"""
    prof_list = [_radial_profile(d.t_grid)[0] for d in acc]
    signs = _initial_signs(prof_list)

    T = None
    for d in acc:
        d._T = None
    if len(acc) >= MIN_TEMPLATE_DISCS:
        grids = [d.t_grid for d in acc]
        nvalid = np.array([np.isfinite(g).sum() for g in grids])
        sub = np.argsort(-nvalid, kind="stable")[:TEMPLATE_MAX_DISCS]
        pos_in_sub = {int(a_): k for k, a_ in enumerate(sub)}

        def build():
            Ts, _, _, _, loo = _build_template([grids[i] for i in sub], signs[sub])

            def get_T(i):
                k = pos_in_sub.get(i)
                return Ts if (k is None or not LEAVE_ONE_OUT) else loo(k)       # テンプレートに寄与していない玉ボケは全体のテンプレートでよい
            return Ts, get_T

        T, get_T = build()
        signs, beta, corr = _fit_to_template(grids, T)
        # 同心円の年輪は縁のにじみの形を歪めるので、縁から決めた半径には系統誤差が出る。
        # テンプレートとの一致が最大になるように、各玉ボケのテクスチャ用半径を微調整する
        for span_scale, npts in _REG_ROUNDS:
            _register_shifts(acc, signs, get_T, span_scale, npts)
            grids = [d.t_grid for d in acc]
            T, get_T = build()
            signs, beta, corr = _fit_to_template(grids, T)      # 符号は全体のテンプレートで決める
        # テンプレートの向きは多数派（後ボケ）を +1 に
        flip = bool((signs > 0).sum() < (signs < 0).sum())
        if flip:
            signs = -signs
            T = -_rot180(T)
        pos = beta > 0
        med = float(np.median(beta[pos])) if pos.any() else 1.0
        if med <= 1e-9:
            med = 1.0
        T = (T * med).astype(np.float32)
        ana.template = T
        # 玉ボケごとの beta・相関・テンプレートは、その玉ボケ自身を除いたテンプレート（leave-one-out）で決める
        for i, d in enumerate(acc):
            Ti = get_T(i)
            if flip:
                Ti = -_rot180(Ti)
            Ti = (Ti * med).astype(np.float32)
            b_, c_ = _beta_corr(grids[i], int(signs[i]), Ti)
            d.sign, d.beta, d.corr_template, d._T = int(signs[i]), float(b_), float(c_), Ti
        prof_list = [_radial_profile(g)[0] for g in grids]
        # 同心円成分の相関（基準分布 = 符号を合わせた平均）
        Pn = np.nan_to_num(np.array([s_ * p for s_, p in zip(signs, prof_list)]))
        ref = Pn.mean(0)
        for d, p, s_ in zip(acc, prof_list, signs):
            d.corr_concentric = abs(_corr(np.nan_to_num(s_ * p), ref))
    else:
        for d, s_ in zip(acc, signs):
            d.sign, d.beta = int(s_), 1.0
    return T, prof_list


def _beta_reference(acc):
    ws = np.array([max(_confidence(d, True)[0], 0.0) * d.radius * max(d.contrast, 0.0) for d in acc])
    bs = np.array([d.beta for d in acc])
    return max(_weighted_median(bs, ws), 1e-3)


def _confidence(d, have_template):
    """信頼度 = 縁の可視率 x 白飛びしていない割合 x 半径 x 相関。各要素は [0, 1] に飽和させる。"""
    f_vis = float(_smoothstep((max(d.visibility, d.vis_eff) - MIN_VISIBILITY) / 0.1))
    f_clip = float(np.clip((CLIP_FRAC_MAX - d.clipped_frac) / 0.35, 0.0, 1.0))
    f_r = float(np.clip((d.radius - MIN_RADIUS) / (FULL_CONF_RADIUS - MIN_RADIUS), 0.0, 1.0))
    if have_template:
        c = max(d.corr_template, d.corr_concentric)
        f_corr = float(_smoothstep((c - 0.15) / 0.35))
    else:
        f_corr = 1.0
    return f_vis * f_clip * f_r * f_corr, f_corr


def _weighted_median(values, weights):
    order = np.argsort(values)
    v, w = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.median(v))
    return float(v[int(np.searchsorted(cw, 0.5 * cw[-1]))])


def _template_and_weights(ana, img, clip_levels):
    acc = [d for d in ana.discs if d.accepted]
    if not acc:
        return
    T, prof_list = _fit_template(ana, acc)
    # ゲインの整合性: レンズの模様の濃さは玉ボケの大きさにほとんど依存しない（設計書 1 章）ので、
    # 信頼できる大きな玉ボケの beta の中央値を基準にし、それを大きく超えるものは玉ボケではない丸い物体（文字の丸など）。
    # 外れた玉ボケを除いてテンプレートを作り直す（1 回）
    for attempt in range(2):
        if T is None:
            break
        ref = _beta_reference(acc)
        bad = [d for d in acc if d.beta > BETA_OUTLIER * ref]
        if not bad:
            break
        for d in bad:
            d.accepted = False
            if not SMOOTH_IGNORE_BETA:
                d.smooth_ok = False      # 丸い字形など、玉ボケではない
            d.reasons.append("beta_outlier")
        acc = [d for d in acc if d.accepted]
        if not acc:
            ana.template = None
            return
        if attempt == 0:
            T, prof_list = _fit_template(ana, acc)
    if not acc:
        return
    prof_list = [_radial_profile(d.t_grid)[0] for d in acc]

    # 信頼度 -> 縁の磨き直し -> 描き直し用データ（K, tau, edge_weight）
    for d, prof in zip(acc, prof_list):
        fit = d._fit
        d.tex_shift = float(fit.get('shift', 0.0))
        tg = d.t_grid
        Td = d._T
        if Td is not None:
            # 後ボケ: t = beta T / 前ボケ: t(u) = -beta T(-u)
            pred = d.beta * (Td if d.sign > 0 else -_rot180(Td))
            pred = np.where(np.isfinite(pred), pred, 0.0)
        else:
            pred = np.zeros_like(tg)
        resid = np.where(np.isfinite(tg), tg - pred, np.nan)
        rp, rse = _radial_profile(resid)
        d.rres = _shrink_profile(rp, rse)
        d.conc_std = float(np.sqrt(np.nanmean(np.nan_to_num(prof) ** 2)))
        w, f_corr = _confidence(d, T is not None)
        if T is not None and f_corr <= 0.0:
            # テンプレートにまったく合わない丸い物体（文字の丸など）は玉ボケではない
            d.accepted = False
            d.reasons.append("no_template_match")
            w = 0.0
        if T is None and d.conc_std > CONC_STD_MAX:
            w = 0.0
            d.reasons.append("conc_std")
        d.weight = float(w)
        if w > 0.0:
            # 年輪が縁のにじみの形を歪めているので、年輪を除いたプロファイルで (R, sigma) を求め直す
            _refine_edge(d, fit, Td, f_corr)
        _build_tau(d, fit, Td, clip_levels, img)
        d._T = None            # 大きな中間配列を手放す（_fit は Smooth の段階で使うので analyze の最後で手放す）
    for d in ana.discs:
        d._T = None


def _tau_maps(d, fit, T):
    """除去するテクスチャ tau（チャンネル別、相対）。"""
    ccx, ccy = fit["center_box"]
    ht, wt = fit["rr"].shape
    gy, gx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    tau = np.zeros((3, ht, wt), np.float32)
    centers = (np.arange(N_RBIN) + 0.5) / N_RBIN
    Tz = None if T is None else np.nan_to_num(T).astype(np.float32)
    for c in range(3):
        Rc = fit["radii"][c] + fit.get("shift", 0.0)
        u = (gx - ccx) / Rc
        v = (gy - ccy) / Rc
        rho = np.hypot(u, v)
        acc = np.interp(rho, centers, d.rres).astype(np.float32)
        if Tz is not None:
            # 模様は瞳の内側だけで定義される。縁の外へは縁の値を半径方向に保持する
            hold = np.maximum(rho, 1.0)
            mx = ((d.sign * u / hold + 1.0) * (GRID - 1) / 2.0).astype(np.float32)
            my = ((d.sign * v / hold + 1.0) * (GRID - 1) / 2.0).astype(np.float32)
            tv = cv2.remap(Tz, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            acc = acc + np.float32(d.beta * d.sign) * tv
        tau[c] = acc
    return tau


def _refine_edge(d, fit, T, f):
    """年輪を除いた G のプロファイルで縁 (R, sigma) を求め直し、K と縁の計測値を更新する。"""
    tau = _tau_maps(d, fit, T)
    rr, pm = fit["rr"], fit["pm"]
    Rg, sg = fit["radii"][1], fit["sigmas"][1]
    Dg = fit["D"][1] / (1.0 + np.float32(f) * np.clip(tau[1], -0.5, 0.5))
    R0 = fit["R_geom"]
    res = _profile_fit(rr[pm], Dg[pm], Rg, sg, (Rg - 0.05 * Rg - 1.5, Rg + 0.05 * Rg + 1.5),
                       (0.25, min(8.0, 0.35 * R0)), fit["hmax"])
    if res is None:
        return
    Rn, sn = res
    dR, ratio = Rn - Rg, sn / sg
    coef = fit["coefs"][1]
    new_radii = [rc + dR for rc in fit["radii"]]
    new_sigmas = [sc * ratio for sc in fit["sigmas"]]
    for c in range(3):
        fit["K"][c] = fit["P"][c] * _edge_profile(rr, new_radii[c], new_sigmas[c])
    # テクスチャ用の半径(R_c + shift)は変えない
    fit["shift"] = fit.get("shift", 0.0) - dR
    fit["radii"], fit["sigmas"] = new_radii, new_sigmas
    d.radii, d.sigmas = tuple(new_radii), tuple(new_sigmas)
    # 縁の比: P は旧 R で正規化した rho の関数。新しい R の 0.85-0.95 / 0-0.3 を旧 rho へ読み替える
    rho = np.linspace(0.0, 1.0, 101) * Rn / Rg
    prad = sum(coef[k] * col for k, col in enumerate(_radial_cols(rho)))
    t = np.linspace(0.0, 1.0, 101)
    a = (t >= 0.85) & (t <= 0.95)
    b = t <= 0.3
    den = float(prad[b].mean())
    d.rim_ratio = float(prad[a].mean() / den) if abs(den) > 1e-9 else float("nan")
    d.edge_width = EDGE_1090 * new_sigmas[1]


def _build_tau(d, fit, T, clip_levels, img):
    """除去するテクスチャ tau（チャンネル別）と edge_weight を作る。"""
    tau = _tau_maps(d, fit, T)
    # 縁のテーパー x 白飛びフェザー x 重なり除外
    ew = _edge_taper(_edge_distance(fit)).astype(np.float32)
    clip_box = fit["clip_box"]
    others = fit["others"]
    ew[others] = 0.0                                    # 重なり・非有限
    if clip_box.any():
        dist = cv2.distanceTransform((~clip_box).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ew *= _smoothstep((dist - 2.5) / 2.0).astype(np.float32)
    if others.any():
        dist_o = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
        ew *= _smoothstep((dist_o - 1.0) / 2.0).astype(np.float32)
    d.k_smooth = fit["K"]
    d.tau = tau
    d.edge_weight = ew
    d.support = fit["mask_box_arr"]
    d.roi = fit["box_img"]


def _ridge_solve(A, y, w, lam=1e-6):
    """重み付き最小二乗（わずかなリッジで、画素のないスプライン区間でも特異にならない）。"""
    Aw = A * w[:, None]
    M = Aw.T @ A
    M = M + (lam * float(np.trace(M)) / M.shape[0] + 1e-12) * np.eye(M.shape[0])
    return _safe_solve(M, Aw.T @ y)


def _smooth_reference(fit):
    """孤立した玉ボケの Smooth 用の基準モデル K_s（3, ht, wt）。K（13 列）と同じ画素・縁で、角度項を 1 次の傾きだけにした 7 列の当てはめ。
    13 列の K は低次のもやもやを 3 割近く吸収してしまうため、基準は剛性を高くする。
    （13 列の解から高次の項を捨てるだけでは、他の係数がそれを補う形になっていて、誤差が増える。再フィットが必要）"""
    rr = fit["rr"]
    ht, wt = rr.shape
    ccx, ccy = fit["center_box"]
    gy, gx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    th = np.arctan2(gy - np.float32(ccy), gx - np.float32(ccx))
    Ks = np.zeros((3, ht, wt), np.float32)
    D = fit["D"]
    for c in range(3):
        Rc, sc = fit["radii"][c], fit["sigmas"][c]
        E = _edge_profile(rr, Rc, sc)
        lim = max(1.5, 1.8 * sc)
        d_edge = Rc - rr
        if not fit["circular"]:
            d_edge = np.minimum(d_edge, fit["d_b"])
        sel = (rr <= Rc - 0.5) & ~fit["bad"] & (d_edge >= lim)
        if int(sel.sum()) < 40:
            return None
        idx = np.flatnonzero(sel.ravel())
        if idx.size > SMOOTH_FIT_PIXELS:
            idx = idx[::int(math.ceil(idx.size / SMOOTH_FIT_PIXELS))]
        rho = (rr.ravel()[idx] / Rc).astype(np.float64)
        nk = int(np.clip(round(Rc / SMOOTH_KNOT_PX), SMOOTH_KNOT_MIN, 24))
        A = _spline_basis(rho, th.ravel()[idx].astype(np.float64), nk) * E.ravel()[idx][:, None]
        coef = _ridge_solve(A, D[c].ravel()[idx].astype(np.float64), E.ravel()[idx].astype(np.float64))
        zone = rr <= Rc + 4.0 * sc + 1.0
        Ks[c][zone] = np.maximum(_spline_basis((rr[zone] / Rc).astype(np.float64), th[zone].astype(np.float64), nk) @ coef, 0.0) * E[zone]
    return Ks


def _place_add(dst, src, dst_roi, src_roi):
    """dst（dst_roi の画像座標の配列, (3, h, w)）の src_roi の位置へ src（(3, h', w')）を加算する。"""
    y0, _, x0, _ = dst_roi
    sy0, sy1, sx0, sx1 = src_roi
    dst[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] += src


def _tex_full(d):
    """テクスチャ補正の取り除き量（強さ 1 のとき  -delta）。"""
    if d.accepted and d.weight > 0 and d.k_smooth is not None:
        return (d.k_smooth * d.tau * (d.edge_weight[None] * np.float32(d.weight))).astype(np.float32)
    return None


def _smooth_stage(ana, cluster_data):
    """Smooth モード用: 孤立した玉ボケごと、クラスタごとに描き直し用データ（ana.smooth_units）を作る。"""
    units = []
    for d in ana.discs:
        if not d.smooth_ok or d.cluster_id >= 0 or d._fit is None:
            continue
        fit = d._fit
        w_geo = _geom_conf(d)
        if w_geo <= 0.0:
            continue
        Ks = _smooth_reference(fit)
        if Ks is None:
            continue
        u = {"roi": fit["box_img"], "D": fit["D"], "K": Ks,
             "members": [{"disc": d, "d_in": _edge_distance(fit), "sigma": float(max(d.sigmas)), "w_geo": w_geo, "share": None}],
             "invalid": fit["others"], "clip": fit["clip_box"], "noise_fine": fit["noise_fine"], "ann_frac": fit["ann_frac"],
             "tex_full": _tex_full(d)}
        res = _build_smooth_unit(u)
        d.smooth_gate, d.fine_mid_q, d.protect_frac = res["info"]["gate"], res["info"]["q"], res["info"]["protect_frac"]
        if res["active"]:
            d.smooth_weight = w_geo * d.smooth_gate
            units.append(res)
    for cid, cd in cluster_data.items():
        cl, ds = cd["cl"], cd["discs"]
        roi = cl["roi"]
        h, w = cl["D"].shape[1:]
        tot = np.maximum(sum(cl["Mg"]), 1e-12)
        members, tex = [], None
        for k, d in enumerate(ds):
            ok = d.smooth_ok and d._fit is not None
            w_geo = _geom_conf(d) if ok else 0.0
            radii = d.radii if (ok and d.radii[0] > 0) else cl["radii"][k]
            sigmas = d.sigmas if (ok and d.sigmas[0] > 0) else cl["sigmas"][k]
            d_in = np.minimum(np.minimum(radii[0] - cl["rrs"][k], radii[1] - cl["rrs"][k]), radii[2] - cl["rrs"][k])
            members.append({"disc": d, "d_in": d_in, "sigma": float(max(sigmas)), "w_geo": w_geo,
                            "share": (cl["Mg"][k] / tot).astype(np.float32)})
            tf = _tex_full(d) if ok else None
            if tf is not None:
                if tex is None:
                    tex = np.zeros((3, h, w), np.float32)
                _place_add(tex, tf, roi, d.roi)
        if not any(m["w_geo"] > 0 for m in members):
            continue
        u = {"roi": roi, "D": cl["D"], "K": cl["K"], "members": members, "invalid": cl["invalid"], "clip": cl["clip"],
             "noise_fine": cl["noise_fine"], "ann_frac": cl["ann_frac"], "tex_full": tex}
        res = _build_smooth_unit(u)
        for m in members:
            d = m["disc"]
            d.smooth_gate, d.fine_mid_q, d.protect_frac = res["info"]["gate"], res["info"]["q"], res["info"]["protect_frac"]
            if res["active"] and m["w_geo"] > 0:
                d.smooth_weight = m["w_geo"] * d.smooth_gate
        if res["active"]:
            units.append(res)
    ana.smooth_units = units


def _global_rim(ana):
    acc = [d for d in ana.discs if d.accepted and np.isfinite(d.edge_width)]
    if not acc:
        return
    back = [d.rim_ratio for d in acc if d.sign > 0 and np.isfinite(d.rim_ratio)]
    front = [d.rim_ratio for d in acc if d.sign < 0 and np.isfinite(d.rim_ratio)]
    if back:
        ana.rim_ratio_back = float(np.median(back))
    if front:
        ana.rim_ratio_front = float(np.median(front))
    if len(acc) >= 2:
        r = np.array([d.radius for d in acc])
        w2 = np.array([d.edge_width for d in acc]) ** 2
        A = np.stack([r * r, np.ones_like(r)], 1)
        sol, _ = nnls(A, w2)
        ana.rim_fit = (float(math.sqrt(sol[0])), float(math.sqrt(sol[1])))


# ------------------------------------------------------------------ F. 描き直し
def render(img, analysis, texture_strength=100.0, smooth_strength=0.0):
    """新しい float32 配列 O = I + delta を返す。texture_strength / smooth_strength は 0-100。
    受理された玉ボケの ROI の外は入力とビット単位で一致する。
    Smooth の差分は、テクスチャ補正の後の残差に対して計算する（二重に取り除かない）。smooth_strength = 0 なら Smooth は何もしない。"""
    src = np.asarray(img)
    out = np.array(src, dtype=np.float32, copy=True)
    s = float(np.clip(texture_strength, 0.0, 100.0)) / 100.0
    ss = float(np.clip(smooth_strength, 0.0, 100.0)) / 100.0 if ENABLE_SMOOTH else 0.0
    if (s <= 0.0 and ss <= 0.0) or analysis is None:
        return out
    rois = []
    if s > 0.0:
        for d in analysis.active:
            y0, y1, x0, x1 = d.roi
            if y1 > out.shape[0] or x1 > out.shape[1]:
                continue
            delta = d.k_smooth * d.tau * (d.edge_weight[None] * np.float32(-s * d.weight))
            # ROI の長方形は隣の玉ボケと重なりうる（支持域は重ならない）ので、差分は加算する（上書きすると隣の補正を消す）
            out[y0:y1, x0:x1, :3] += np.nan_to_num(delta.transpose(1, 2, 0))
            rois.append((y0, y1, x0, x1))
    if ss > 0.0:
        for u in analysis.smooth_active:
            y0, y1, x0, x1 = u["roi"]
            if y1 > out.shape[0] or x1 > out.shape[1]:
                continue
            r = u["base"] if (s <= 0.0 or u["tex"] is None) else u["base"] - np.float32(s) * u["tex"]
            W = u["wmap"]
            sw = float(W.sum())
            if sw <= 0.0:
                continue
            # 差分の重み付き平均を引いて、ゼロ平均（玉ボケの光量を保存）にする
            m = (W[..., None] * r).sum(axis=(0, 1), dtype=np.float64) / sw
            delta = (W[..., None] * np.float32(-ss)) * (r - m.astype(np.float32))
            out[y0:y1, x0:x1, :3] += np.nan_to_num(delta)
            rois.append((y0, y1, x0, x1))
    # 正の入力から新たな負値を作らない。差分が 0 の画素は入力のままなので、ビット単位で変わらない
    for (y0, y1, x0, x1) in rois:
        patch = np.asarray(src[y0:y1, x0:x1, :3], dtype=np.float32)
        np.maximum(out[y0:y1, x0:x1, :3], np.minimum(patch, 0.0), out=out[y0:y1, x0:x1, :3])
    return out


# ------------------------------------------------------------------ キャッシュ付きの便利関数
_cache = {"key": None, "analysis": None}


def image_fingerprint(img):
    sub = np.ascontiguousarray(img[::53, ::47])
    h = hashlib.blake2b(sub.tobytes(), digest_size=16).hexdigest()
    return (tuple(img.shape), str(img.dtype), h)


def get_analysis(img, clip_levels=None):
    key = image_fingerprint(img)
    if _cache["key"] == key and _cache["analysis"] is not None:
        return _cache["analysis"], True
    ana = analyze(img, clip_levels)
    _cache["key"], _cache["analysis"] = key, ana
    _maybe_dump_debug(img, ana)
    return ana, False


def clear_cache():
    _cache["key"] = None
    _cache["analysis"] = None


def refine_bokeh(img, texture_strength=100.0, clip_levels=None, return_analysis=False, smooth_strength=0.0):
    """解析（キャッシュ）+ 描き直し。受理された玉ボケが無ければ入力のコピーを返す。"""
    ana, _ = get_analysis(img, clip_levels)
    out = render(img, ana, texture_strength, smooth_strength)
    if return_analysis:
        return out, ana
    return out


def cached_summary():
    """このプロセスのキャッシュにある解析の要約（無ければ空文字）。"""
    return summary_text(_cache["analysis"]) if _cache["analysis"] is not None else ""


def summary_text(analysis):
    if analysis is None:
        return ""
    n = len(analysis.usable)
    if n == 0:
        return "0 discs"

    def fmt(v):
        return "-" if not np.isfinite(v) else f"{v:.2f}"
    rim = f"rim {fmt(analysis.rim_ratio_back)} / {fmt(analysis.rim_ratio_front)}"
    nc = analysis.n_clustered
    if nc > 0:
        return f"{n} discs ({nc} in clusters) back {analysis.n_back} / front {analysis.n_front}, {rim}"
    return f"{n} discs (back {analysis.n_back} / front {analysis.n_front}), {rim}"


# ------------------------------------------------------------------ デバッグ出力
def _maybe_dump_debug(img, ana):
    out_dir = os.environ.get(DEBUG_DIR_ENV)
    if not out_dir:
        return
    try:
        dump_debug(img, ana, out_dir)
    except Exception:
        pass


def dump_debug(img, ana, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    H, W = img.shape[:2]
    scale = min(1.0, 2000.0 / max(H, W))
    small = cv2.resize(np.clip(img[..., :3], 0.0, 1.0), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vis = (np.power(small, 1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
    for d in ana.discs:
        if d.accepted or (d.smooth_ok and d.smooth_weight > 0):
            col = (0, 255, 0) if d.sign > 0 else (255, 0, 255)
            if d.cluster_id >= 0:
                col = (0, 200, 255)
            th = 1 + int(round(3 * min(max(d.weight, d.smooth_weight), 1.0)))
        else:
            col, th = (128, 128, 128), 1
        cv2.circle(vis, (int(round(d.cx * scale)), int(round(d.cy * scale))),
                   max(1, int(round(d.radius * scale))), col, th)
    cv2.imwrite(os.path.join(out_dir, "bokeh_overlay.png"), vis)
    if ana.template is not None:
        T = np.nan_to_num(ana.template)
        m = max(float(np.abs(T).max()), 1e-6)
        timg = ((T / m * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, "bokeh_template.png"), cv2.resize(timg, (512, 512), interpolation=cv2.INTER_NEAREST))
    rows = []
    for d in ana.discs:
        rows.append({
            "cx": d.cx, "cy": d.cy, "radius": d.radius, "accepted": d.accepted, "reasons": d.reasons,
            "sign": d.sign, "beta": d.beta, "weight": d.weight, "visibility": d.visibility,
            "rim_ratio": None if not np.isfinite(d.rim_ratio) else d.rim_ratio,
            "edge_width": None if not np.isfinite(d.edge_width) else d.edge_width,
            "corr_template": d.corr_template, "corr_concentric": d.corr_concentric,
            "detail_std": d.detail_std, "clipped_frac": d.clipped_frac, "overlap_frac": d.overlap_frac,
            "cluster_id": d.cluster_id, "vis_eff": d.vis_eff, "smooth_ok": d.smooth_ok, "smooth_weight": d.smooth_weight,
            "smooth_gate": d.smooth_gate,
            "fine_mid_q": None if not np.isfinite(d.fine_mid_q) else d.fine_mid_q, "protect_frac": d.protect_frac,
        })
    with open(os.path.join(out_dir, "bokeh_discs.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary_text(ana), "n_clusters": ana.n_clusters, "rim_fit": ana.rim_fit, "timings": ana.timings, "discs": rows}, f,
                  ensure_ascii=False, indent=1)
