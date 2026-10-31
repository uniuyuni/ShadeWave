"""色相のばらつきを狭めて画面を一つの色彩世界にまとめる (painted look の色彩統一)。

「彩度を上げる」のではなく、色相の分布を基準色相の近くへ寄せる。4つの操作を持つ。
    Pull    : 基準色相の近くの色相を基準へ引き寄せる (パレットの色数を絞る)
    Outlier : 最寄りの基準からも遠い色相の彩度だけを下げる (主役でない色を濁らせる。30°〜75° で効きが立ち上がる)
    Chroma  : 各色相クラスタの中で相対彩度 C/L を平均へ寄せる (鮮やかさをそろえる。上げる側は元の 1.3 倍まで、
              ほぼ無彩色の画素には色を足さない)
    Glaze   : 無彩色とくすんだ色に基準色の透明層を一枚かける (下地色・ワニス)

色相と彩度の操作は OKLab / OKLCh で行う。LMS は立方根なので HDR 値 (>1) も負値もそのまま通る。
どこでも 1.0 では clip しない。最終的な明るさは元画像の輝度 Y へスカラーで戻す
(OKLab の L を保つだけでは Y がずれるため)。戻した結果に負のチャンネルが出たら、
同じ Y の灰色へ向けて最小量だけ寄せる (色相を保ったまま彩度を落とす)。

Pull の写像:  h' = h - sum_k s * d_k * exp(-(d_k / r)^2)   (d_k = 基準 k との符号付き色相差)
1つの項の微分の最小値は d=0 での 1-s (> 0)、最大値は d=±1.22r での 1+0.45s。写像は単調で、
色相の順序が入れ替わらず、グラデーションに段差 (バンディング) が出ない。上限 PULL_MAX はこのための制約。
r=60° でも円環の継ぎ目 (d=±180° の引き寄せ量 0.9*180*e^-9 ≈ 0.02°) の不連続は無視できる。
基準が複数 (60° 以上離れている) のときの傾きは、継ぎ目を除いて 0.28〜1.78 (レビュー側で数値確認済み)。

どの操作も OKLab の a, b, L が露出 k に対して k^(1/3) で一律にスケールし、色相と C/L が不変なので、
f(k*x) = k*f(x) (露出不変) を満たす。

Kivy 非依存。入力は線形 ProPhoto RGB (D50) float32 (..., 3)。
"""
import colorsys

import cv2
import numpy as np

from cores.highlight_shoulder import LUMA_PROPHOTO

PULL_RADIUS_DEG = 60.0     # 引き寄せの範囲 r (固定)。r=60° なら円環の継ぎ目 (Δ=±180°) の引き寄せ量は 0.9*180*e^-9 ≈ 0.02° で無視できる
PULL_MAX = 0.9             # s の上限。写像の傾きの最小値が 1-s > 0 になり、色相の順序が入れ替わらない
OUTLIER_SCALE = 0.4        # o = 0.4 * unify (外れ色の落とし方を弱める)
OUTLIER_FADE_START_DEG = 30.0  # クラスタの内側 (±30°) の色は彩度を落とさない
OUTLIER_FADE_END_DEG = 75.0    # 60°以上離れた3色のパレットでは、どの色相も最寄りの基準から最大約75°。そこで最大の効きにする
HIST_SMOOTH_DEG = 15.0     # 基準色相推定のヒストグラム平滑化 (ガウスの sigma)
ESTIMATE_MAX_SIDE = 256
MIN_REL_CHROMA = 0.02      # 推定から除く無彩色の閾値 (C/L)
GLAZE_REL_CHROMA_REF = 0.25

# Auto の基準色相は、画面の主な色相を最大 PALETTE_MAX 個まで拾ったパレットにする。
# 大きな空の青だけを基準にすると、他の色 (葉の赤・橙・黄・緑) が全部外れ色になって濁るため。
PALETTE_MAX = 3
PALETTE_MIN_MASS = 0.15    # 基準にする色相クラスタが持つべき、全体の重みに対する割合 (ピーク ±30°)
PALETTE_MIN_SEP_DEG = 60.0  # 基準どうしの最小間隔。60° 以上離れていれば、Unify=100 (r=60°) でも複数の引き寄せを足した写像の傾きが 0.28〜1.78 に収まり単調 (継ぎ目を除く。レビュー側で数値確認済み)
_PALETTE_MASS_RADIUS_DEG = 30.0

# クラスタ内の相対彩度 (C/L) のそろえ。各画素の相対彩度を、所属する色相クラスタの平均へ寄せる。
CHROMA_UNIFY = 0.7         # κ: Unify=100 でクラスタ平均へ寄せる割合 (理論上 0.7 で標準偏差が 0.3 倍になる)
CHROMA_RAISE_MAX = 1.3     # 彩度を上げる側は元の相対彩度の 1.3 倍まで (肌が服の色の鮮やかさに引っ張られて日焼けしたように見えるのを防ぐ)
CHROMA_NEUTRAL_LO = 0.02   # 元の相対彩度がこれ以下の画素 (ほぼ無彩色) には色を足さない
CHROMA_NEUTRAL_HI = 0.10   # これ以上なら彩度を上げる側も全開 (間は smoothstep)
CHROMA_STAT_MIN_RC = 0.03  # クラスタの平均彩度の統計に入れる最小の相対彩度

# 出力段の肩 (highlight_shoulder の既定) の白。これを超える白飛びは基準色相の推定から除く。
_ESTIMATE_Y_MIN = 1.0e-5
_ESTIMATE_Y_MAX = 0.18 * 2.0 ** 4.09
_GLAZE_TINT_L = 0.75
_GLAZE_TINT_C = 0.10
# メモリと速度のため、画素をこの数ずつ処理する。
_CHUNK_PIXELS = 1 << 20

_LUMA = np.asarray(LUMA_PROPHOTO, dtype=np.float32)


def _build_matrices():
    """ProPhoto RGB (D50) 線形 <-> OKLab の行列を作る。"""
    def xy_to_xyz(x, y):
        return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)

    # 原色 (x, y) と白 D50 から RGB -> XYZ(D50)
    prim = np.stack([xy_to_xyz(0.7347, 0.2653),
                     xy_to_xyz(0.1596, 0.8404),
                     xy_to_xyz(0.0366, 0.0001)], axis=1)
    white = xy_to_xyz(0.3457, 0.3585)
    rgb_to_xyz_d50 = prim * np.linalg.solve(prim, white)

    # XYZ(D50) -> XYZ(D65): Bradford
    bradford = np.array([[0.8951, 0.2664, -0.1614],
                         [-0.7502, 1.7135, 0.0367],
                         [0.0389, -0.0685, 1.0296]], dtype=np.float64)
    d50 = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)
    d65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    adapt = np.linalg.inv(bradford) @ np.diag((bradford @ d65) / (bradford @ d50)) @ bradford

    # XYZ(D65) -> OKLab (Björn Ottosson)
    m1 = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                   [0.0329845436, 0.9293118715, 0.0361456387],
                   [0.0482003018, 0.2643662691, 0.6338517070]], dtype=np.float64)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)

    rgb_to_lms = m1 @ adapt @ rgb_to_xyz_d50
    # M1 の係数は D65 白で LMS が (1,1,1) からわずかに (最大 2.5e-4) ずれる。そのまま使うと
    # 灰色 (R=G=B) が OKLab で C ~ 7e-5 の色を持ち、Outlier や Pull で灰色が動いてしまう。
    # 灰色を厳密に無彩色にするため、LMS 各行を RGB 白 (1,1,1) が 1 になるよう規格化する。
    rgb_to_lms = rgb_to_lms / rgb_to_lms.sum(axis=1, keepdims=True)
    return (rgb_to_lms.astype(np.float32), np.linalg.inv(rgb_to_lms).astype(np.float32),
            m2.astype(np.float32), np.linalg.inv(m2).astype(np.float32))


_RGB_TO_LMS, _LMS_TO_RGB, _LMS_TO_LAB, _LAB_TO_LMS = _build_matrices()


def _build_srgb_to_prophoto():
    """線形 sRGB (D65) -> 線形 ProPhoto RGB (D50) の行列。UI の色相を作業空間へ持ってくるために使う。"""
    def xy_to_xyz(x, y):
        return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)

    def rgb_to_xyz(primaries, white_xy):
        prim = np.stack([xy_to_xyz(*xy) for xy in primaries], axis=1)
        return prim * np.linalg.solve(prim, xy_to_xyz(*white_xy))

    srgb_to_xyz_d65 = rgb_to_xyz([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)], (0.3127, 0.3290))
    prophoto_to_xyz_d50 = rgb_to_xyz([(0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)], (0.3457, 0.3585))

    # XYZ(D65) -> XYZ(D50): Bradford
    bradford = np.array([[0.8951, 0.2664, -0.1614],
                         [-0.7502, 1.7135, 0.0367],
                         [0.0389, -0.0685, 1.0296]], dtype=np.float64)
    d50 = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)
    d65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    adapt = np.linalg.inv(bradford) @ np.diag((bradford @ d50) / (bradford @ d65)) @ bradford
    return np.linalg.inv(prophoto_to_xyz_d50) @ adapt @ srgb_to_xyz_d65


_SRGB_TO_PROPHOTO = _build_srgb_to_prophoto()


def _srgb_eotf(v):
    """sRGB のガンマ符号化値 (0..1) -> 線形。"""
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def ui_hue_to_anchor(hue_deg):
    """UI の色相 (一般的な色相環: 赤 0°, 橙 30°, 黄 60°, 緑 120°, 青 240°) -> OKLab の基準色相 (度)。

    Color Grading などの UI と同じ色相環で指定できるようにするための変換。
    OKLab の色相角は赤 ~29°, 橙 ~55-70°, 黄 ~110° と一般的な色相環とずれているので、
    彩度最大の sRGB 色 (HSV の S=V=1) を作業空間へ持ってきて、その OKLab の色相を返す。
    """
    srgb = np.array(colorsys.hsv_to_rgb((float(hue_deg) % 360.0) / 360.0, 1.0, 1.0), dtype=np.float64)
    prophoto = (_SRGB_TO_PROPHOTO @ _srgb_eotf(srgb)).astype(np.float32)
    lab = prophoto_to_oklab(prophoto)
    return float(np.degrees(np.arctan2(lab[2], lab[1])) % 360.0)


def prophoto_to_oklab(rgb):
    """線形 ProPhoto RGB (D50) (..., 3) -> OKLab (..., 3)。HDR 値・負値をそのまま通す。"""
    rgb = np.asarray(rgb, dtype=np.float32)
    lms = rgb @ _RGB_TO_LMS.T
    # 符号付きの立方根 (np.cbrt は負値に対応)
    return np.cbrt(lms) @ _LMS_TO_LAB.T


def oklab_to_prophoto(lab):
    """OKLab (..., 3) -> 線形 ProPhoto RGB (D50) (..., 3)。"""
    lab = np.asarray(lab, dtype=np.float32)
    lms_ = lab @ _LAB_TO_LMS.T
    return (lms_ * lms_ * lms_) @ _LMS_TO_RGB.T


def _luma(rgb):
    return rgb @ _LUMA


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _estimate_samples(rgb, exclude_blown=True):
    """推定用に縮小した画像から (OKLab 色相[度, 0..360), 相対彩度 C/L, 有効マスク) を返す (どれも 1 次元)。

    相対彩度 C/L は露出で変わらないので、露出を変えても推定は変わらない。
    無彩色・暗すぎる画素・出力段の肩の白を超える白飛び (exclude_blown=True のとき)・非有限値は有効マスクから外す。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side > ESTIMATE_MAX_SIDE:
        scale = ESTIMATE_MAX_SIDE / float(long_side)
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)

    with np.errstate(all='ignore'):
        lab = prophoto_to_oklab(rgb).reshape(-1, 3)
        y = _luma(rgb.reshape(-1, 3))
        lightness = lab[:, 0]
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
        rel_chroma = (chroma / np.maximum(lightness, 1.0e-6)).astype(np.float64)
        valid = (np.isfinite(rel_chroma) & np.isfinite(hue)
                 & (rel_chroma >= MIN_REL_CHROMA)
                 & (y > _ESTIMATE_Y_MIN))
        if exclude_blown:
            valid &= (y <= _ESTIMATE_Y_MAX)
    return hue, rel_chroma, valid


def _hue_histogram(rgb):
    """基準色相推定用の 1° ビンの重み付き色相ヒストグラム (360,)。ほぼ無彩色の画像なら None。

    重みは相対彩度 C/L。
    """
    hue, rel_chroma, valid = _estimate_samples(rgb)
    weight = np.where(valid, rel_chroma, 0.0)
    if float(weight.sum()) < 1.0e-6:
        return None

    # ビン中心 (i+0.5) の間へ線形に按分し、浮動小数の丸めで色相がビン境界をまたいでも結果が飛ばないようにする。
    pos = np.where(valid, hue, 0.0) - 0.5
    base = np.floor(pos)
    frac = pos - base
    base = base.astype(np.int64)
    return (np.bincount(base % 360, weights=weight * (1.0 - frac), minlength=360)[:360]
            + np.bincount((base + 1) % 360, weights=weight * frac, minlength=360)[:360])


def _circular_distance(a, b):
    """色相 (度) どうしの円環上の距離 (0..180)。"""
    return np.abs((np.asarray(a, dtype=np.float64) - b + 180.0) % 360.0 - 180.0)


def estimate_palette(rgb):
    """画像の主な色相 (OKLab の度, 0..360) を最大 PALETTE_MAX 個、支配的な順に返す。ほぼ無彩色の画像なら []。

    色相ヒストグラムを円環上でガウス平滑化し、最大から順に候補を取り出す (取り出すたびに周囲
    PALETTE_MIN_SEP_DEG を消す)。候補のクラスタ質量 (±30° の生ヒストグラムの合計。採用済みの基準の方が
    近いビンは除く) が全体の PALETTE_MIN_MASS 以上なら採用する。
    どの候補も質量の条件を満たさない (色が散らばった) 画像でも、最大のピーク1つは返す。
    """
    hist = _hue_histogram(rgb)
    if hist is None:
        return []
    total = float(hist.sum())

    # 円環のガウス平滑化 (wrap 込み)
    radius = int(np.ceil(HIST_SMOOTH_DEG * 4.0))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / HIST_SMOOTH_DEG) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([hist[-radius:], hist, hist[:radius]])
    smooth = np.convolve(padded, kernel, mode='valid')

    def refine(peak):
        # ピークとその両隣の放物線補間で位置を求める (ビン中心は i+0.5)
        y0, y1, y2 = smooth[(peak - 1) % 360], smooth[peak], smooth[(peak + 1) % 360]
        denom = y0 - 2.0 * y1 + y2
        offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if denom < 0.0 else 0.0
        return float((peak + 0.5 + offset) % 360.0)

    centers = np.arange(360) + 0.5
    # 平滑化後の最大から順に1つずつ取り出し、取り出すたびにその周り (PALETTE_MIN_SEP_DEG 以内) を
    # 消して次を探す。σ=15° の平滑化では、隣の大きなピークの肩になった色相クラスタ (赤〜黄など) は
    # 極大にならないので、極大だけを候補にすると見落とす。
    work = smooth.copy()
    palette = []
    for _ in range(PALETTE_MAX * 360):
        peak = int(np.argmax(work))
        if work[peak] <= 0.0:
            break
        is_local_max = (smooth[peak] >= smooth[(peak - 1) % 360]) and (smooth[peak] >= smooth[(peak + 1) % 360])
        anchor = refine(peak) if is_local_max else float(peak + 0.5)

        # クラスタ質量: 候補の ±30° の生ヒストグラムのうち、採用済みの基準の方が近いビンは数えない
        near = _circular_distance(centers, anchor) <= _PALETTE_MASS_RADIUS_DEG
        for a in palette:
            near &= _circular_distance(centers, a) >= _circular_distance(centers, anchor)
        mass = float(hist[near].sum())
        if (mass >= PALETTE_MIN_MASS * total
                and all(float(_circular_distance(anchor, a)) >= PALETTE_MIN_SEP_DEG for a in palette)):
            palette.append(anchor)
            if len(palette) >= PALETTE_MAX:
                break
        # 採用してもしなくても、この周りは消して次の候補へ (低質量の候補が探索を塞がない)
        work[_circular_distance(centers, anchor) < PALETTE_MIN_SEP_DEG] = 0.0

    if not palette:
        # どの候補も質量の条件を満たさない (色が散らばった) 画像でも、最大のピーク1つは返す
        palette.append(refine(int(np.argmax(smooth))))
    return palette


def estimate_anchor_hue(rgb):
    """画像の最も支配的な基準色相 (度, 0..360) を返す。ほぼ無彩色の画像なら None。"""
    palette = estimate_palette(rgb)
    return palette[0] if palette else None


def estimate_cluster_chroma(rgb, anchors_deg):
    """基準ごとの、色相クラスタの平均相対彩度 C/L を返す (基準と同じ数の tuple)。

    重みは基準との色相差 Δk による exp(-(Δk/r)^2) (Pull と同じ範囲)。相対彩度が CHROMA_STAT_MIN_RC 以下の
    画素と、暗すぎる・非有限の画素は入れない。基準色相の推定と違い、白飛びの除外は輝度の絶対値に依存して
    露出で結果が変わってしまうので行わない (f(k*x) = k*f(x) を保つため)。クラスタにほぼ重みがなければ nan
    (その基準は彩度のそろえに寄与しない)。
    """
    hue, rel_chroma, valid = _estimate_samples(rgb, exclude_blown=False)
    use = valid & (rel_chroma > CHROMA_STAT_MIN_RC)
    result = []
    for anchor in np.atleast_1d(anchors_deg):
        d = _signed_hue_diff(hue[use], float(anchor))
        w = np.exp(-(d / PULL_RADIUS_DEG) ** 2)
        total = float(w.sum())
        result.append(float((w * rel_chroma[use]).sum() / total) if total >= 1.0e-6 else float('nan'))
    return tuple(result)


def _signed_hue_diff(h, anchor_deg):
    """h - anchor を -180..180 に収めた符号付きの色相差 (度)。"""
    return np.mod(h - anchor_deg + 180.0, 360.0) - 180.0


def _apply_chunk(rgb, anchors, s, o, glaze_w, log_g, chroma_k=0.0, cluster_chroma=()):
    """rgb (N, 3) float32 に Pull / Outlier / 彩度のそろえ / Glaze を掛ける。"""
    r = PULL_RADIUS_DEG
    with np.errstate(all='ignore'):
        lab = prophoto_to_oklab(rgb)
        lightness = lab[:, 0]
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))

        # Pull: 基準ごとの引き寄せ量を足し合わせる
        pulled = hue.copy()
        d_min = None
        cluster_w = []
        for anchor in anchors:
            d = _signed_hue_diff(hue, anchor)
            w_k = np.exp(-(d / r) ** 2)
            cluster_w.append(w_k)
            pulled -= s * d * w_k
            d_abs = np.abs(d)
            d_min = d_abs if d_min is None else np.minimum(d_min, d_abs)

        # Outlier: 基準から遠い色相の彩度だけを下げる (基準がなければ何もしない)
        if d_min is None:
            chroma2 = chroma
        else:
            chroma2 = chroma * (1.0 - o * _smoothstep(OUTLIER_FADE_START_DEG, OUTLIER_FADE_END_DEG, d_min))

        # 彩度のそろえ: 相対彩度 C/L を、所属する色相クラスタの平均へ寄せる。
        # 下げる側は素直に寄せ、上げる側は無彩色に近い画素には足さず、元の CHROMA_RAISE_MAX 倍までにする。
        targets = [(w_k, t_k) for w_k, t_k in zip(cluster_w, cluster_chroma) if np.isfinite(t_k)]
        if chroma_k > 0.0 and targets:
            weight_sum = sum(w_k for w_k, _ in targets)
            t = sum(w_k * t_k for w_k, t_k in targets) / np.maximum(weight_sum, 1.0e-6)
            k = chroma_k * np.clip(weight_sum, 0.0, 1.0)
            safe_l = np.maximum(lightness, 1.0e-6)
            rc_in = chroma / safe_l
            rc_cur = chroma2 / safe_l
            lowered = rc_cur + k * (t - rc_cur)
            z = _smoothstep(CHROMA_NEUTRAL_LO, CHROMA_NEUTRAL_HI, rc_in)
            raised = np.maximum(np.minimum(rc_cur + k * z * (t - rc_cur), CHROMA_RAISE_MAX * rc_in), rc_cur)
            rc_new = np.where(t < rc_cur, lowered, raised)
            chroma2 = np.where(lightness > 0.0, rc_new * lightness, chroma2).astype(np.float32)

        pulled_rad = np.radians(pulled)
        lab2 = np.stack([lightness, chroma2 * np.cos(pulled_rad), chroma2 * np.sin(pulled_rad)], axis=-1)
        out = oklab_to_prophoto(lab2)

        # Glaze: 輝度で正規化した色ゲインを対数空間で掛ける。もともと彩度の高い画素ほど効きを弱める
        if log_g is not None:
            rel2 = chroma2 / np.maximum(lightness, 1.0e-6)
            w = glaze_w * np.sqrt(np.clip(1.0 - rel2 / GLAZE_REL_CHROMA_REF, 0.0, 1.0))
            out = out * np.exp(w[:, None] * log_g[None, :])

        # 輝度を元の Y へ戻す
        y_in = _luma(rgb)
        y_out = _luma(out)
        valid = (y_in > 1.0e-12) & (y_out > 1.0e-12) & np.isfinite(y_in) & np.isfinite(y_out)
        gain = np.where(valid, y_in / np.where(valid, y_out, 1.0), 1.0).astype(np.float32)
        out = out * gain[:, None]
        valid &= np.isfinite(out).all(axis=-1)

        # 負値の救済: 同じ Y の灰色へ向けて最小量だけ寄せる (入力にもともと負値がある画素は除く)
        min_ch = out.min(axis=-1)
        rescue = valid & (min_ch < 0.0) & (rgb.min(axis=-1) >= 0.0)
        if rescue.any():
            y = y_in[rescue][:, None]
            c = out[rescue]
            k = np.max(np.where(c < 0.0, -c / (y - c), 0.0), axis=-1, keepdims=True)
            out[rescue] = y + (c - y) * (1.0 - k)

        out = np.where(valid[:, None], out, rgb)
    return out.astype(np.float32)


def apply_color_harmony(rgb, anchors_deg, unify, glaze, glaze_anchor_deg=None, cluster_chroma=None):
    """色相を基準 (パレット) へ寄せ、外れ色の彩度を落とし、グレーズ色の透明層をかける。

    unify, glaze は 0..100。anchors_deg は Pull / Outlier の基準 (OKLab の度) で、空でもよい
    (空なら Pull と Outlier は行わず、グレーズだけが効く)。グレーズ色は glaze_anchor_deg で、
    省略時は anchors_deg[0]。cluster_chroma は基準ごとの平均相対彩度 (estimate_cluster_chroma() の結果)
    で、省略時は rgb から求める。何も効かない指定 (glaze==0 で基準なし、または両方 0) なら入力をそのまま返す。
    出力の輝度 Y は入力と一致し、HDR 値 (>1) と入力の負値を保つ。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    unify = float(np.clip(unify, 0.0, 100.0))
    glaze = float(np.clip(glaze, 0.0, 100.0))
    anchors = [float(a) % 360.0 for a in np.atleast_1d(anchors_deg)]
    if glaze_anchor_deg is None and anchors:
        glaze_anchor_deg = anchors[0]
    if glaze_anchor_deg is None:
        glaze = 0.0   # グレーズ色がなければグレーズは効かない
    if glaze == 0.0 and (unify == 0.0 or not anchors):
        return rgb
    u = unify / 100.0
    s = PULL_MAX * u
    o = OUTLIER_SCALE * u

    # 彩度のそろえに使う、クラスタごとの平均相対彩度
    chroma_k = CHROMA_UNIFY * u
    if chroma_k > 0.0 and anchors:
        if cluster_chroma is None:
            cluster_chroma = estimate_cluster_chroma(rgb, anchors)
        cluster_chroma = tuple(float(t) for t in cluster_chroma)
    else:
        cluster_chroma = ()

    # グレーズ色: グレーズ基準の単位色 (彩度は固定値) を輝度で正規化したゲイン
    log_g = None
    glaze_w = glaze / 100.0
    if glaze > 0.0:
        h0 = np.radians(float(glaze_anchor_deg) % 360.0)
        tint_lab = np.array([_GLAZE_TINT_L, _GLAZE_TINT_C * np.cos(h0), _GLAZE_TINT_C * np.sin(h0)],
                            dtype=np.float32)
        tint = np.maximum(oklab_to_prophoto(tint_lab), 1.0e-6)
        tint = tint / float(_luma(tint))
        log_g = np.log(tint).astype(np.float32)

    shape = rgb.shape
    flat = rgb.reshape(-1, 3)
    out = np.empty_like(flat)
    for start in range(0, flat.shape[0], _CHUNK_PIXELS):
        stop = start + _CHUNK_PIXELS
        out[start:stop] = _apply_chunk(flat[start:stop], anchors, s, o, glaze_w, log_g, chroma_k, cluster_chroma)
    return out.reshape(shape)
