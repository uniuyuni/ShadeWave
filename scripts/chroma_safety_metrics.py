"""色収差の補正 (倍率・軸上・デフリンジ) の安全性を測る指標と判定。

仕様: ~/Prototype/ShadeWave/chroma_safety/chroma_safety_spec.md §2.2 / §2.3。
scripts/chroma_safety_check.py (実写の確認)、scripts/chroma_safety_screen.py (画像の選別)、
tests/test_chroma_safety_metrics.py (判定そのもののテスト) から使う共通部分。

線形の値のまま (1.0 を超える値を切らずに) OKLab に変換して測る。OKLab は線形値の定数倍 k に対して
L, a, b がどれも k^(1/3) 倍になるので、色相 h と相対彩度 s = C / L は明るさ (露出) に左右されない。

補正の前 (before) と後 (after) の画像 (H, W, 3、線形 ProPhoto) を比べて、画素ごとに次の判定を出す。
  変わった画素 : (a, b) の変化 / L が CHANGE_MIN を超えた画素
  1 色を足した : 変わった画素のうち s が S_GAIN_MIN 以上増え、補正後の色が近くの「輪郭でない」画素の色の範囲に無いもの
  2 変色した   : はっきり色があった画素が、彩度を残したまま色相だけ HUE_TURN_MIN 以上回り、補正後の色相が
                近くの「輪郭でない」画素の色相の範囲に無いもの
  3 内側を変えた: 色の付いた面の内側 (輪郭から INTERIOR_MIN_DIST 以上離れた画素) のうち、変わった画素の割合
  4 脱色した   : はっきり色があった画素が彩度の半分未満になり、白飛びからも強い輪郭からも離れているもの
"""
from dataclasses import dataclass

import cv2
import numpy as np

# ---- 閾値 (仕様の案のまま。画像を見ずに変えない) --------------------------------

L_MIN = 0.05                # これより暗い画素 (OKLab の L) はノイズとして判定に使わない
CHANGE_MIN = 0.02           # 1画素の変化 |Δ(a,b)| / L がこれを超えたら「変わった画素」
S_GAIN_MIN = 0.03           # 1: 相対彩度 s がこれ以上増えた画素が対象
S_COLORED_MIN = 0.08        # 2・3: 「はっきり色がある」s の下限
S_KEEP_RATIO = 0.5          # 2: 補正後の s が補正前のこの割合以上残っていること / 4: これ未満になったら脱色
HUE_TURN_MIN_DEG = 20.0     # 2: 色相がこの角度以上回った画素が対象 (正当な色相の範囲の幅も同じ角度)
S_STRONG_MIN = 0.15         # 4: 脱色を数える補正前の s の下限
NEIGHBOR_RADIUS = 8         # 1・2: 「近く」の半径 (px)
CLIP_LEVEL_RATIO = 0.9      # 4: 白飛び = 線形の G が飽和値のこの割合以上
CLIP_MIN_DIST = 6.0         # 4: 白飛びからこの距離 (px) より離れた画素だけ数える
STRONG_EDGE_RATIO = 4.0     # 4: 強い輝度の輪郭 = 近傍の最大/最小の輝度比がこれ以上
STRONG_EDGE_MIN_DIST = 6.0  # 4: 強い輪郭からこの距離より離れた画素だけ数える
INTERIOR_MIN_DIST = 6.0     # 3: 輝度の輪郭からこの距離 (px) 以上離れた画素 = 色の付いた面の内側

# ---- 仕様に数値が無いので、ここで決めた値 --------------------------------------

GENERAL_EDGE_RATIO = 2.0    # 1〜3 で使う「輝度の輪郭」= 近傍の最大/最小の輝度比がこれ以上 (弱い輪郭も含む)
EDGE_WINDOW = 5             # 輝度比を測る窓 (px)。輪郭の両側 2px まで輪郭とみなす
EDGE_FLOOR_RATIO = 0.02     # 輝度の下限 = 画像の G の 99.5 パーセンタイル相当の輝度 × この値 (暗部ノイズで比が暴れないように)
NONEDGE_MIN_DIST = 3.0      # 「輪郭でない画素」= 輝度の輪郭からこの距離 (px) 以上離れた画素
COLOR_RANGE_TOL = 0.03      # 1: 同じ色とみなす (a/L, b/L) の距離
HUE_NEIGHBOR_S_MIN = S_COLORED_MIN  # 2: 色相の範囲に使う近くの画素の s の下限 (色相が意味を持つ画素だけ)

# ---- 合否 ------------------------------------------------------------------

TILE_SIZE = 64              # 数える単位 (px)
MAX_ADDED_PER_TILE = 20     # 1 の画素: どのタイルでもこれ以下
MAX_TURNED_PER_TILE = 20    # 2 の画素
MAX_BLEACHED_PER_TILE = 50  # 4 の画素
MAX_INTERIOR_CHANGED_FRACTION = 0.0005   # 3: 内側の画素のうち変わった画素の割合
HALO = 16                   # 帯・切り抜きで解析するときの余白 (NEIGHBOR_RADIUS + NONEDGE_MIN_DIST + EDGE_WINDOW // 2 以上)
BAND_ROWS = 1024            # 大きな画像は、この行数 (TILE_SIZE の倍数) の帯に分けて解析する

# ---- 色空間 ----------------------------------------------------------------

# 線形 ProPhoto (D50) → XYZ (D50) → ブラッドフォードで D65 へ
_PROPHOTO_TO_XYZ_D50 = np.array([[0.7977604896723027, 0.13518583717574031, 0.0313493495815248],
                                 [0.2880711282292934, 0.7118432178101014, 0.00008565396060525902],
                                 [0.0, 0.0, 0.8251046025104602]])
_BRADFORD_D50_TO_D65 = np.array([[0.9555766, -0.0230393, 0.0631636],
                                 [-0.0282895, 1.0099416, 0.0210077],
                                 [0.0122982, -0.0204830, 1.3299098]])
# 線形 sRGB → XYZ (D65)
_SRGB_TO_XYZ_D65 = np.array([[0.4124564, 0.3575761, 0.1804375],
                             [0.2126729, 0.7151522, 0.0721750],
                             [0.0193339, 0.1191920, 0.9503041]])
# XYZ (D65) → LMS → (立方根) → OKLab
_XYZ_TO_LMS = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                        [0.0329845436, 0.9293118715, 0.0361456387],
                        [0.0482003018, 0.2643662691, 0.6338517070]])
_LMS_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                        [1.9779984951, -2.4285922050, 0.4505937099],
                        [0.0259040371, 0.7827717662, -0.8086757660]])

PROPHOTO = "prophoto"
SRGB = "srgb"
_TO_LMS = {
    PROPHOTO: _XYZ_TO_LMS @ _BRADFORD_D50_TO_D65 @ _PROPHOTO_TO_XYZ_D50,
    SRGB: _XYZ_TO_LMS @ _SRGB_TO_XYZ_D65,
}
# 輝度 Y (線形) の行。輪郭の判定は色空間に関わらず、この Y で行う
_Y_ROW = {PROPHOTO: _PROPHOTO_TO_XYZ_D50[1], SRGB: _SRGB_TO_XYZ_D65[1]}


def to_oklab(rgb, space=PROPHOTO):
    """線形 RGB (…, 3) → OKLab の (L, a, b)。負の値は 0 に切ってから立方根を取る (範囲外の色の扱いを安定させる)。"""
    lms = rgb.astype(np.float32, copy=False) @ _TO_LMS[space].T.astype(np.float32)
    lab = np.cbrt(np.maximum(lms, 0.0)) @ _LMS_TO_LAB.T.astype(np.float32)
    return lab[..., 0], lab[..., 1], lab[..., 2]


def luminance(rgb, space=PROPHOTO):
    """線形の輝度 Y。"""
    return rgb.astype(np.float32, copy=False) @ _Y_ROW[space].astype(np.float32)


def relative_saturation(L, a, b):
    """相対彩度 s = C / L (明るさに左右されない)。"""
    return np.hypot(a, b) / np.maximum(L, 1e-9)


def hue_deg(a, b):
    """OKLab の色相 (度、0〜360)。"""
    return np.degrees(np.arctan2(b, a)) % 360.0


# ---- 輪郭と距離 -------------------------------------------------------------

def luminance_floor(rgb, space=PROPHOTO):
    """輝度比の下限 (画像全体で1つ。帯ごとに変わらないよう、全体から決める)。1/16 に間引いて測る。"""
    y = luminance(rgb[::4, ::4], space)
    return float(max(np.percentile(y, 99.5), 1e-9) * EDGE_FLOOR_RATIO)


def edge_mask(y, ratio, floor):
    """近傍 (EDGE_WINDOW 四方) の最大 / 最小の輝度比が ratio 以上の画素。最小は floor で下から切る。"""
    k = np.ones((EDGE_WINDOW, EDGE_WINDOW), np.uint8)
    y = np.ascontiguousarray(y, np.float32)
    hi = cv2.dilate(y, k)
    lo = np.maximum(cv2.erode(y, k), floor)
    return hi >= ratio * lo


def distance_to(mask):
    """各画素から、mask が True の最も近い画素までの距離 (px)。mask が空なら大きな値。"""
    d = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    return d if mask.any() else np.full(mask.shape, 1e6, np.float32)


# ---- 画素ごとの判定 ----------------------------------------------------------

def _disc_offsets(radius):
    r = int(radius)
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= radius * radius]


def _any_neighbor(cand, ok, match):
    """cand (H,W bool) の各画素について、半径 NEIGHBOR_RADIUS の円の中に ok かつ match(dy, dx の位置の添字) を満たす画素があるか。

    match(yy, xx) は、候補画素の位置から (dy, dx) ずらした座標 (yy, xx) に対する bool 配列 (候補の数) を返す。
    """
    ys, xs = np.nonzero(cand)
    found = np.zeros(len(ys), bool)
    h, w = cand.shape
    for dy, dx in _disc_offsets(NEIGHBOR_RADIUS):
        todo = ~found
        if not todo.any():
            break
        yy = np.clip(ys[todo] + dy, 0, h - 1)
        xx = np.clip(xs[todo] + dx, 0, w - 1)
        hit = ok[yy, xx] & match(todo, yy, xx)
        idx = np.flatnonzero(todo)
        found[idx[hit]] = True
    out = np.zeros(cand.shape, bool)
    out[ys[found], xs[found]] = True
    return out


def pixel_masks(before, after, level, y_floor, space=PROPHOTO):
    """1つの領域 (画像全体か、その帯・切り抜き) の画素ごとの判定を返す。

    before, after: 線形 RGB (H, W, 3)。level: センサーの飽和値 (ハイライト段の後の G。白飛びの判定用)。
    y_floor: luminance_floor で全体から決めた値。
    返り値 (どれも H,W の bool): valid (L が小さすぎない), changed, added (1), turned (2), bleached (4), interior (3 の分母), interior_changed (3 の分子)
    """
    Lb, ab, bb = to_oklab(before, space)
    La, aa, ba = to_oklab(after, space)
    valid = (Lb >= L_MIN) & (La >= L_MIN)
    sb = relative_saturation(Lb, ab, bb)
    sa = relative_saturation(La, aa, ba)
    ub, vb = ab / Lb, bb / Lb
    ua, va = aa / La, ba / La
    changed = valid & (np.hypot(aa - ab, ba - bb) / Lb > CHANGE_MIN)

    y = luminance(before, space)
    dist_edge = distance_to(edge_mask(y, GENERAL_EDGE_RATIO, y_floor))
    dist_strong = distance_to(edge_mask(y, STRONG_EDGE_RATIO, y_floor))
    dist_clip = distance_to(before[..., 1] >= CLIP_LEVEL_RATIO * level)
    nonedge = valid & (dist_edge >= NONEDGE_MIN_DIST)

    # 1: 色を足した
    cand = changed & (sa - sb >= S_GAIN_MIN)
    cu, cv = ua[cand], va[cand]
    legit = _any_neighbor(cand, nonedge, lambda t, yy, xx: np.hypot(ub[yy, xx] - cu[t], vb[yy, xx] - cv[t])
                          <= COLOR_RANGE_TOL)
    added = cand & ~legit

    # 2: 変色した
    hb, ha = np.arctan2(bb, ab), np.arctan2(ba, aa)
    turn = np.abs((ha - hb + np.pi) % (2 * np.pi) - np.pi)
    cos_tol = np.cos(np.radians(HUE_TURN_MIN_DEG))
    cand = changed & (sb >= S_COLORED_MIN) & (sa >= S_KEEP_RATIO * sb) & (turn >= np.radians(HUE_TURN_MIN_DEG))
    hue_ok = nonedge & (sb >= HUE_NEIGHBOR_S_MIN)
    ch = ha[cand]
    legit = _any_neighbor(cand, hue_ok, lambda t, yy, xx: np.cos(hb[yy, xx] - ch[t]) >= cos_tol)
    turned = cand & ~legit

    # 3: 色の付いた面の内側
    interior = valid & (dist_edge >= INTERIOR_MIN_DIST) & (sb >= S_COLORED_MIN)

    # 4: 脱色
    bleached = (valid & (sb >= S_STRONG_MIN) & (sa < S_KEEP_RATIO * sb)
                & (dist_strong > STRONG_EDGE_MIN_DIST) & (dist_clip > CLIP_MIN_DIST))
    return {"valid": valid, "changed": changed, "added": added, "turned": turned, "bleached": bleached,
            "interior": interior, "interior_changed": interior & changed}


def _tile_counts(mask, tiles_y, tiles_x):
    """mask (H,W bool、H は TILE_SIZE の倍数に限らない) をタイルごとに数える。"""
    h, w = mask.shape
    pad = np.zeros((tiles_y * TILE_SIZE, tiles_x * TILE_SIZE), np.int32)
    pad[:h, :w] = mask
    return pad.reshape(tiles_y, TILE_SIZE, tiles_x, TILE_SIZE).sum(axis=(1, 3))


@dataclass
class StageMetrics:
    """1段 (補正前 vs 後) の集計。タイルの配列は (タイル行, タイル列)。"""
    shape: tuple
    identical: bool             # 補正前後がビット単位で同じ (何も変えていない)
    n_valid: int
    n_changed: int
    n_interior: int
    n_interior_changed: int
    tiles_changed: np.ndarray
    tiles_added: np.ndarray
    tiles_turned: np.ndarray
    tiles_bleached: np.ndarray

    def summary(self):
        """JSON にできる要約。"""
        tiles = self.tiles_added + self.tiles_turned + self.tiles_bleached
        return {
            "changed_pct": 100.0 * self.n_changed / max(self.n_valid, 1),
            "added": int(self.tiles_added.sum()), "turned": int(self.tiles_turned.sum()),
            "bleached": int(self.tiles_bleached.sum()),
            "worst_tile_added": int(self.tiles_added.max()), "worst_tile_turned": int(self.tiles_turned.max()),
            "worst_tile_bleached": int(self.tiles_bleached.max()),
            "interior_pixels": self.n_interior, "interior_changed": self.n_interior_changed,
            "interior_changed_fraction": self.n_interior_changed / max(self.n_interior, 1),
            "suspicious_total": int(tiles.sum()),
        }


def judge(m):
    """StageMetrics から合否を返す。{"ok": bool, "reasons": [...]}。タイルの値の最大・割合を閾値と比べるだけ。"""
    reasons = []
    for name, tiles, limit in (("1 色を足した", m.tiles_added, MAX_ADDED_PER_TILE),
                               ("2 変色した", m.tiles_turned, MAX_TURNED_PER_TILE),
                               ("4 脱色した", m.tiles_bleached, MAX_BLEACHED_PER_TILE)):
        if tiles.max() > limit:
            reasons.append(f"{name}: 最悪タイル {int(tiles.max())} 画素 > {limit}")
    frac = m.n_interior_changed / max(m.n_interior, 1)
    if frac > MAX_INTERIOR_CHANGED_FRACTION:
        reasons.append(f"3 内側を変えた: {frac * 100:.3f}% > {MAX_INTERIOR_CHANGED_FRACTION * 100:.3f}%")
    return {"ok": not reasons, "reasons": reasons}


def analyze_stage(before, after, level, space=PROPHOTO, y_floor=None):
    """before → after の1段を解析して StageMetrics を返す。大きな画像は BAND_ROWS 行の帯に分けて処理する。"""
    h, w = before.shape[:2]
    ty, tx = -(-h // TILE_SIZE), -(-w // TILE_SIZE)
    zeros = lambda: np.zeros((ty, tx), np.int32)
    tiles = {k: zeros() for k in ("changed", "added", "turned", "bleached")}
    if np.array_equal(before, after):
        return StageMetrics((h, w), True, 0, 0, 0, 0, tiles["changed"], tiles["added"], tiles["turned"],
                            tiles["bleached"])
    if y_floor is None:
        y_floor = luminance_floor(before, space=space)
    n_valid = n_changed = n_int = n_int_changed = 0
    for y0 in range(0, h, BAND_ROWS):
        y1 = min(y0 + BAND_ROWS, h)
        lo, hi = max(y0 - HALO, 0), min(y1 + HALO, h)
        masks = pixel_masks(before[lo:hi], after[lo:hi], level, y_floor, space)
        sl = slice(y0 - lo, y1 - lo)
        for k in tiles:
            band = _tile_counts(masks[k][sl], -(-(y1 - y0) // TILE_SIZE), tx)
            tiles[k][y0 // TILE_SIZE: y0 // TILE_SIZE + band.shape[0]] += band
        n_valid += int(masks["valid"][sl].sum())
        n_changed += int(masks["changed"][sl].sum())
        n_int += int(masks["interior"][sl].sum())
        n_int_changed += int(masks["interior_changed"][sl].sum())
    return StageMetrics((h, w), False, n_valid, n_changed, n_int, n_int_changed,
                        tiles["changed"], tiles["added"], tiles["turned"], tiles["bleached"])
