"""水彩画調 (WatercolorEffect) の処理本体。docs/painted-look-design.md の「W. WatercolorEffect」の実装。

試作 docs/watercolor-prototype.py (表示用 sRGB で書いた参照コード) を、製品の条件 (HDR・元画像座標へのノイズ固定・
ズームと書き出しの一致・速度) で作り直したもの。処理は 4 つの段に分かれる。
    S0 安定段: クロップ全体を基準の大きさ (長辺 1000) に縮小した画から、色の面の形 (mean shift の連結成分のラベル) と
               面の色、遠さ・空、線と細部を「描いてよい領域」、色の取り直しの基準 d を求める。重い処理はここに集める
    S1 表示段: S0 を元画像座標で引き、色を取り直し、③ 縁の揺れ ④ 2 層の重ね塗り ⑤ 顔料 ⑥ 長い線の描き戻しを行う
    S2       : ⑦ 小筆の描き足し (Detail) と、紙の色を掛ける仕上げ
    S3       : 元の画との混ぜ (Amount) と、肩の逆変換
入力は線形 ProPhoto (HDR・負値あり)。最初に出力段の肩を通した表示値 d ([0, 1]) を作り、最後に肩の逆関数で戻すので、
最終出力の紙の白は肩の白になる。水彩は紙の絵なので、肩を通した後の値が紙の白を超えないこと以外では 1.0 で切らない。

大きさは元画像の長辺を 600 とした「単位」で決める (Painterly と同じ)。ノイズは元画像の座標に固定 (painterly.coord_noise)。
線・細部を「描くかどうか」の判定 (しきい値・形態演算の大きさが単位で決まる) は、1 単位 WORK_PX_PER_UNIT 画素 (試作の長辺 1932 に
当たる) を上限とした作業解像度で行い、描く強さの地図だけを今の解像度へ拡大する。面を塗る処理 (③④)・顔料・線と細部の筆跡 (⑥⑦) は
今の解像度で描く (作業解像度で描いて拡大すると、書き出しの 100% で面の縁や筆がぼやけた四角になる)。

Metal が使えるときは、表示段 S1 + S2 (面を塗る・顔料・手描きの線・小筆の描き足し・紙の色まで) を丸ごと GPU で行う
(effect_backends/watercolor_metal.mm。入力 1 回・出力 1 回で、中間結果は GPU に置いたまま。大きな画はタイルに分けて描く)。
この CPU の実装 (numba / OpenCV) は、Metal が無い / PLATYPUS_WATERCOLOR_BACKEND=cpu のときの fallback と、答え合わせ用に残してある。

Kivy 非依存。
"""
import itertools
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit, prange

from cores import painterly
from cores.color_harmony import _SRGB_TO_PROPHOTO
from cores.paper_print import _display_value, _prophoto_to_xyz_d65   # 肩を通した表示値 d と ProPhoto -> XYZ (D65)
from cores import highlight_shoulder
from effect_backends import watercolor_adapter
from threads import lock_numba

UNIT_LONG = painterly.UNIT_LONG
VOTE_STEP_MIN_RATIO = 6.0    # ラベルの 1 画素がこれ以上の出力画素なら、多数決は 1 画素おきに求める
LABEL_SIGMA = 1.2           # S0 のラベルを拡大して引くときの、重みの多数決のガウスの σ (ラベルの画素)。ラベル 1 画素ほどの小さな面は周りに吸われる
BASE_LONG = 1000            # S0 の基準の大きさ (クロップ全体の長辺)
MEANSHIFT_LONG = 960        # mean shift の作業解像度 (長辺)
WORK_PX_PER_UNIT = 1932.0 / UNIT_LONG   # 作業解像度の上限 (1 単位あたりの画素数。試作の長辺 1932)
MEDIAN_PX_PER_UNIT = 6.5    # 面のメディアン (縁の丸め) を掛ける解像度の上限 (1 単位あたりの画素数)。これより細かい分は縮めて掛けて拡大する
SOFT_WORK_SIGMA = 6.0       # 面のゆるいぼかし (滲み・縁の濃さの基準) を、σ がこの値になる解像度まで縮めて掛ける
BRIGHT_GROUND_L = 45.0      # 紙の白で抜く明るい線・点は、元の画の L* がこれ未満 (+ BRIGHT_GROUND_RAMP まで) の暗い所には重ねない
BRIGHT_GROUND_RAMP = 20.0
MAP_UP_SIGMA = 0.7          # 判定の地図を今の解像度へ拡大するとき、輪郭を丸くするガウスの σ (判定の画素)
SEED = 60

# 色の面 (Shapes 0 / 50 / 100 の mean shift の (色, 空間))、遠景用は固定
SHAPES_COLOR = (16.0, 28.0, 40.0)
SHAPES_SPACE = (8.0, 14.0, 20.0)
SHAPES_SCALE = 0.7                   # UI の 70 が以前の 100 (色 40・空間 20)。70〜100 はさらに大きな面
FAR_COLOR, FAR_SPACE = 12.0, 10.0
FAR_ABSTRACTION = 45
PAPER_WHITE_L = 88.0        # 紙の白にする L* のしきい値 (88 を超えると紙の白に向かい、PAPER_WHITE_RAMP 上の L* で完全に紙の白)
PAPER_WHITE_RAMP = 2.0      # 試作は 5。L* 90 以上の領域が紙の白から ΔE 2 以内に収まるよう狭めた
CHROMA = 1.15

# 描いてよい領域 (S0): 線と細部の判定のしきい値、広げる大きさと境のぼかし (単位)
ALLOW_LINE_MIN = 0.15
ALLOW_DETAIL_MIN = 0.25
ALLOW_GROW_UNITS = 3.0
ALLOW_BLUR_UNITS = 1.5

# 顔料。粒と濃淡は、平らな中間灰色 (sRGB 0.46) を長辺 30cm に描いた想定で 40cm の見えやすさが 17 になるよう、
# coord_noise に置き換えた後の値で合わせた (比は試作の 0.6 倍 = 0.072 : 0.03 のまま、0.859 倍。docs/watercolor-calibrate.py)
PIGMENT_RIM = 0.6
PIGMENT_GRAIN = 0.0619
PIGMENT_WASH = 0.0258

PAPER_DISP = (0.975, 0.965, 0.94)    # 明るい面と白抜きの紙の白 (表示値)
TINT_DISP = (0.98, 0.97, 0.945)      # 最後に掛ける紙の色 (表示値)

DETAIL_MAX = 1.5            # Detail 100 に当たる描き足しの量

# 手描きの線 (⑥) の筆圧のむら: 濃さの下限と、細くなる所の係数。試作は 0.75 と 0.75
LINE_PRESSURE_MIN = 0.88
LINE_THIN_GAIN = 0.88


# ---------------------------------------------------------------------------
# 色: 線形 ProPhoto と L*a*b* (D65 白)、sRGB のトーンカーブ
# ---------------------------------------------------------------------------

_CONSTS = {}


def _srgb_eotf_np(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _consts():
    """行列と紙の色 (線形 ProPhoto)。初回に作る。"""
    if not _CONSTS:
        p2x = np.asarray(_prophoto_to_xyz_d65(), np.float64)
        s2p = np.asarray(_SRGB_TO_PROPHOTO, np.float64)
        p2s = np.linalg.inv(s2p)
        white = p2x @ np.ones(3)                       # D65 白 (表示の白)
        paper = s2p @ _srgb_eotf_np(PAPER_DISP)
        # 紙の色を掛ける: sRGB の線形で各チャンネルに掛けるのと同じ (試作の表示値の掛け算と同じ) を ProPhoto の行列にする
        tint = s2p @ np.diag(_srgb_eotf_np(TINT_DISP)) @ p2s
        _CONSTS.update(
            p2x=np.ascontiguousarray(p2x, np.float32), x2p=np.ascontiguousarray(np.linalg.inv(p2x), np.float32),
            p2s=np.ascontiguousarray(p2s, np.float32), s2p=np.ascontiguousarray(s2p, np.float32),
            white=np.ascontiguousarray(white, np.float32),
            paper=np.ascontiguousarray(paper, np.float32),
            tint=np.ascontiguousarray(tint, np.float32),
            cap=np.ascontiguousarray(tint @ np.ones(3), np.float32),
        )
    return _CONSTS


def paper_white():
    """白い入力が出す紙の白 (線形 ProPhoto、肩の逆変換の前)。"""
    c = _consts()
    return (c['tint'] @ c['paper']).astype(np.float32)


def paper_cap():
    """出力が超えない上限 (紙の色を掛けた純白、線形 ProPhoto、肩の逆変換の前)。"""
    return _consts()['cap'].copy()


_LUT_STEPS = 4096


def _tone_lut(f):
    x = np.linspace(0.0, 1.0, _LUT_STEPS + 1)
    return f(x).astype(np.float64)


# sRGB のトーンカーブは 1 画素ごとに累乗が要って、全画素に何度も掛けると遅いので、表を引く (表の間は線形補間。誤差は 1e-4 未満)
_OETF_LUT = _tone_lut(lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055))
_EOTF_LUT = _tone_lut(_srgb_eotf_np)


@njit(cache=True)
def _lut_lookup(lut, x):
    t = x * _LUT_STEPS
    i = int(t)
    if i >= _LUT_STEPS:
        return lut[_LUT_STEPS]
    f = t - i
    return lut[i] * (1.0 - f) + lut[i + 1] * f


@njit(cache=True)
def _oetf(x):
    """線形 -> 符号化値 (0..1 の入力)。範囲外は端の値。"""
    if x <= 0.0:
        return 0.0
    return _lut_lookup(_OETF_LUT, x)


@njit(cache=True)
def _eotf(e):
    """符号化値 -> 線形 (0..1 の入力)。範囲外は端の値。"""
    if e <= 0.0:
        return 0.0
    return _lut_lookup(_EOTF_LUT, e)


@njit(cache=True)
def _lab_f(t):
    if t > 0.008856451679035631:
        return np.cbrt(t)
    return (903.2962962962963 * t + 16.0) / 116.0


@njit(cache=True)
def _lab_f_inv(f):
    f3 = f * f * f
    if f3 > 0.008856451679035631:
        return f3
    return (116.0 * f - 16.0) / 903.2962962962963


@njit(cache=True)
def _smooth01(x):
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def _clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_lab(rgb, m, wn, out):
    """線形 ProPhoto -> L*a*b* (D65 白)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            r = max(rgb[i, j, 0], 0.0)
            g = max(rgb[i, j, 1], 0.0)
            b = max(rgb[i, j, 2], 0.0)
            fx = _lab_f((m[0, 0] * r + m[0, 1] * g + m[0, 2] * b) / wn[0])
            fy = _lab_f((m[1, 0] * r + m[1, 1] * g + m[1, 2] * b) / wn[1])
            fz = _lab_f((m[2, 0] * r + m[2, 1] * g + m[2, 2] * b) / wn[2])
            out[i, j, 0] = 116.0 * fy - 16.0
            out[i, j, 1] = 500.0 * (fx - fy)
            out[i, j, 2] = 200.0 * (fy - fz)


def _lab(rgb):
    c = _consts()
    rgb = np.ascontiguousarray(rgb, np.float32)
    out = np.empty(rgb.shape, np.float32)
    _k_lab(rgb, c['p2x'], c['white'], out)
    return out


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_faces(f, m, minv, wn, chroma, white_l, ramp, paper, out):
    """面の仕上げ: 彩度を chroma 倍し、L* が white_l を超える所を紙の白にする (L*a*b* で行う)。"""
    h, w, _ = f.shape
    for i in prange(h):
        for j in range(w):
            r = max(f[i, j, 0], 0.0)
            g = max(f[i, j, 1], 0.0)
            b = max(f[i, j, 2], 0.0)
            fx = _lab_f((m[0, 0] * r + m[0, 1] * g + m[0, 2] * b) / wn[0])
            fy = _lab_f((m[1, 0] * r + m[1, 1] * g + m[1, 2] * b) / wn[1])
            fz = _lab_f((m[2, 0] * r + m[2, 1] * g + m[2, 2] * b) / wn[2])
            L = 116.0 * fy - 16.0
            a = 500.0 * (fx - fy) * chroma
            bb = 200.0 * (fy - fz) * chroma
            pw = _smooth01((L - white_l) / ramp)
            fy2 = (L + 16.0) / 116.0
            x = wn[0] * _lab_f_inv(fy2 + a / 500.0)
            y = wn[1] * _lab_f_inv(fy2)
            z = wn[2] * _lab_f_inv(fy2 - bb / 200.0)
            for c in range(3):
                v = _clamp01(minv[c, 0] * x + minv[c, 1] * y + minv[c, 2] * z)
                out[i, j, c] = v * (1.0 - pw) + paper[c] * pw


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_chroma(rgb, m, minv, wn, chroma, out):
    """彩度を chroma 倍する (明るさは変えない)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            r = max(rgb[i, j, 0], 0.0)
            g = max(rgb[i, j, 1], 0.0)
            b = max(rgb[i, j, 2], 0.0)
            fx = _lab_f((m[0, 0] * r + m[0, 1] * g + m[0, 2] * b) / wn[0])
            fy = _lab_f((m[1, 0] * r + m[1, 1] * g + m[1, 2] * b) / wn[1])
            fz = _lab_f((m[2, 0] * r + m[2, 1] * g + m[2, 2] * b) / wn[2])
            a = 500.0 * (fx - fy) * chroma
            bb = 200.0 * (fy - fz) * chroma
            x = wn[0] * _lab_f_inv(fy + a / 500.0)
            y = wn[1] * _lab_f_inv(fy)
            z = wn[2] * _lab_f_inv(fy - bb / 200.0)
            for c in range(3):
                out[i, j, c] = _clamp01(minv[c, 0] * x + minv[c, 1] * y + minv[c, 2] * z)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_density_enc(e, dens, out):
    """_k_density_const の、符号化値のままの入出力版 (重ねる層の色を符号化値で持つため)。"""
    h, w, _ = e.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                v = _clamp01(e[i, j, c])
                out[i, j, c] = _clamp01(v * (1.0 - (1.0 - v) * (dens - 1.0)))


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_detail_color(out_enc, src_enc, out):
    """小筆の色 (符号化値): 下の塗りを 1.7 倍の濃さにしたものと、元の色を 1.2 倍の濃さにしたものの半々。"""
    h, w, _ = out_enc.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                v = _clamp01(out_enc[i, j, c])
                u = _clamp01(src_enc[i, j, c])
                out[i, j, c] = 0.5 * _clamp01(v * (1.0 - (1.0 - v) * 0.7)) + 0.5 * _clamp01(u * (1.0 - (1.0 - u) * 0.2))


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_over_base(base, alpha, cpre, out):
    """今の塗り (符号化値) = 顔料まで済んだ絵 base の上に (alpha, 前掛け済みの色 cpre) の線を重ねたもの。"""
    h, w, _ = base.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = _oetf(_clamp01(base[i, j, c])) * (1.0 - alpha[i, j]) + cpre[i, j, c]


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_enc(rgb, out):
    """線形 -> 符号化値 (sRGB のトーンカーブ、チャンネルごと)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = _oetf(_clamp01(rgb[i, j, c]))


def _enc(rgb):
    rgb = np.ascontiguousarray(rgb, np.float32)
    out = np.empty_like(rgb)
    _k_enc(rgb, out)
    return out


def _density_enc(e, dens):
    e = np.ascontiguousarray(e, np.float32)
    out = np.empty_like(e)
    _k_density_enc(e, np.float32(dens), out)
    return out


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_two_layer(t1, t2, out):
    """④ 2 層の重ね塗り: 薄い下塗り t2 の上に、濃い分だけの t1 を上塗りする (符号化値で行う)。"""
    h, w, _ = t1.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                a = _oetf(_clamp01(t1[i, j, c]))
                b = _oetf(_clamp01(t2[i, j, c]))
                lift_a = 1.0 - (1.0 - a) * 0.5
                lift_b = 1.0 - (1.0 - b) * 0.5
                v = lift_b * _clamp01(a / max(lift_a, 1.0e-3))
                out[i, j, c] = _eotf(_clamp01(v))


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_pigment(t, bl, g, wn_noise, sky, m, wn, rim, gran, wash, out):
    """⑤ 顔料: 周りより暗い側の縁を濃く、紙の粒 (暗い色ほど強いが上限あり)、面の中のゆるい濃淡。空では粒と濃淡を抑える。"""
    h, w, _ = t.shape
    for i in prange(h):
        for j in range(w):
            r = max(t[i, j, 0], 0.0)
            gg = max(t[i, j, 1], 0.0)
            b = max(t[i, j, 2], 0.0)
            L = 116.0 * _lab_f((m[1, 0] * r + m[1, 1] * gg + m[1, 2] * b) / wn[1]) - 16.0
            edge_dark = _clamp01((bl[i, j] - L) / 8.0)
            dark = min(1.0 - L / 100.0, 0.45)
            sk = sky[i, j]
            dens = (1.0 + rim * edge_dark + gran * g[i, j] * dark * (1.0 - 0.5 * sk)
                    + wash * (1.0 - 0.7 * sk) * wn_noise[i, j])
            for c in range(3):
                e = _oetf(_clamp01(t[i, j, c]))
                out[i, j, c] = _eotf(_clamp01(e * (1.0 - (1.0 - e) * (dens - 1.0))))


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_finish(base, alpha, cpre, tint, cap, out):
    """base に (alpha, 前掛け済みの色 cpre) の絵を重ね、紙の色を掛けて、紙の白を超えないように止める。
    重ねは符号化値 (試作の表示値) で行う。cpre は符号化値。"""
    h, w, _ = base.shape
    for i in prange(h):
        for j in range(w):
            a = alpha[i, j]
            v0 = _eotf(_clamp01(_oetf(_clamp01(base[i, j, 0])) * (1.0 - a) + cpre[i, j, 0]))
            v1 = _eotf(_clamp01(_oetf(_clamp01(base[i, j, 1])) * (1.0 - a) + cpre[i, j, 1]))
            v2 = _eotf(_clamp01(_oetf(_clamp01(base[i, j, 2])) * (1.0 - a) + cpre[i, j, 2]))
            for c in range(3):
                v = tint[c, 0] * v0 + tint[c, 1] * v1 + tint[c, 2] * v2
                out[i, j, c] = min(max(v, 0.0), cap[c])


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_blur_lost(out, soft, sel, calm):
    """面の縁がところどころ滲んで輪郭を失う: sel (ノイズ) の高い所で、calm でない所ほど soft (ぼかした画) を混ぜる。out を書き換える。"""
    h, w, _ = out.shape
    for i in prange(h):
        for j in range(w):
            t = min(max((sel[i, j] - 0.3) / 0.6, 0.0), 1.0)
            lost = t * t * (3.0 - 2.0 * t) * 0.8 * (1.0 - calm[i, j])
            for c in range(3):
                out[i, j, c] = out[i, j, c] * (1.0 - lost) + soft[i, j, c] * lost


@lock_numba
@njit(parallel=True, cache=True)
def _k_uniform_cells(labels, uni):
    """各ラベルの画素 (y, x) について、周り 4x4 (y-1..y+2, x-1..x+2) のラベルがすべて同じなら、そのラベル。違えば -1。
    _k_vote_labels の窓 (これを含む) の重みの 8 割以上がこの 4x4 に入るので、4x4 が一つの面なら多数決はその面に決まる。"""
    hh, ww = labels.shape
    for y in prange(hh):
        for x in range(ww):
            lab = labels[y, x]
            same = True
            for a in range(4):
                ya = min(max(y - 1 + a, 0), hh - 1)
                for b in range(4):
                    if labels[ya, min(max(x - 1 + b, 0), ww - 1)] != lab:
                        same = False
            uni[y, x] = lab if same else -1


@lock_numba
@njit(parallel=True, cache=True)
def _k_vote_labels(lab_p, uni_p, iy, wy, ix, wx, step, out):
    """ラベルを今の解像度へ引く。各画素 (i, j) の周りの (2*rad)x(2*rad) のラベルの画素に、画素の位置からの距離のガウスの重み
    (行の重み wy[i]・列の重み wx[j] の積。σ はラベルの画素単位) を付け、同じラベルの重みを足して、合計が最大のラベルを選ぶ
    (重みの多数決)。最近傍だと面の境目がラベルの画素の四角になるが、これだと境目がなめらかな等高線になり、ラベル 1 画素ほどの
    小さな面 (細い物の周りの四角い塊) は周りに吸われて丸く整う。色は混ぜないので面の中の細部は戻らない。
    lab_p・uni_p は端を n2 だけ複製した配列。iy・ix は複製した配列での窓の左上の添字。
    step 画素おきに求めて、間は同じ値にする (ラベルの画素が出力の画素より十分大きいとき。段は step 画素以下でぼやけて見えない)。"""
    h, w = out.shape
    n2 = wy.shape[1]
    for ii in prange((h + step - 1) // step):
        i = ii * step
        y0 = iy[i]
        cand = np.empty(n2 * n2, np.int32)
        acc = np.empty(n2 * n2)
        for jj in range((w + step - 1) // step):
            j = jj * step
            x0 = ix[j]
            u = uni_p[y0 + n2 // 2 - 1, x0 + n2 // 2 - 1]
            if u >= 0:                      # 周りが一つの面なら、重みを足すまでもない
                best_label = u
            else:
                n = 0
                for a in range(n2):
                    row = lab_p[y0 + a]
                    for b in range(n2):
                        wt = wy[i, a] * wx[j, b]
                        lab = row[x0 + b]
                        k = 0
                        while k < n and cand[k] != lab:
                            k += 1
                        if k == n:
                            cand[n] = lab
                            acc[n] = wt
                            n += 1
                        else:
                            acc[k] += wt
                best = 0
                for k in range(1, n):
                    if acc[k] > acc[best]:
                        best = k
                best_label = cand[best]
            for di in range(min(step, h - i)):
                for dj in range(min(step, w - j)):
                    out[i + di, j + dj] = best_label


def _vote_weights(pos, rad, sigma, size):
    """画素ごとの位置 pos (ラベルの格子での座標) の、窓の左上 (端を 2*rad だけ複製した配列での添字) と、窓の各ラベルの画素への
    ガウスの重み (n, 2*rad)。端の外は端のラベルの複製なので、窓の位置は [-1, size - 1] に収める。"""
    i0 = np.clip(np.floor(pos).astype(np.int64), -1, size - 1)
    off = np.arange(2 * rad) - rad + 1
    d = i0[:, None] + off[None, :] - pos[:, None]
    return i0 + rad + 1, np.exp(-0.5 * (d / sigma) ** 2)


def upsample_labels(labels, grid_src, grid_dst):
    """grid_src 上のラベルを grid_dst の画素へ重みの多数決で引く (int32)。"""
    rad = max(2, int(math.ceil(2.5 * LABEL_SIGMA)))
    n2 = 2 * rad
    py = (grid_dst.oy + np.arange(grid_dst.h) * grid_dst.ky - grid_src.oy) / grid_src.ky
    px = (grid_dst.ox + np.arange(grid_dst.w) * grid_dst.kx - grid_src.ox) / grid_src.kx
    iy, wy = _vote_weights(py, rad, LABEL_SIGMA, grid_src.h)
    ix, wx = _vote_weights(px, rad, LABEL_SIGMA, grid_src.w)
    labels = np.ascontiguousarray(labels, np.int32)
    uni = np.empty_like(labels)
    _k_uniform_cells(labels, uni)
    pad = ((n2, n2), (n2, n2))
    step = 2 if min(grid_src.kx / grid_dst.kx, grid_src.ky / grid_dst.ky) >= VOTE_STEP_MIN_RATIO else 1
    out = np.empty((grid_dst.h, grid_dst.w), np.int32)
    _k_vote_labels(np.pad(labels, pad, mode='edge'), np.pad(uni, pad, mode='edge'), iy, wy.astype(np.float32),
                   ix, wx.astype(np.float32), step, out)
    return out


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_warp(img, n1x, n2x, n1y, n2y, calm, a1, a2, out):
    """面の縁の揺れ: 大きな揺れ (n1, 振幅 a1) と細かいギザギザ (n2, 振幅 a2) の変位で引き直す。calm の所は揺らさない。"""
    h, w, _ = img.shape
    for i in prange(h):
        for j in range(w):
            k = 1.0 - calm[i, j]
            x = j + (n1x[i, j] * a1 + n2x[i, j] * a2) * k
            y = i + (n1y[i, j] * a1 + n2y[i, j] * a2) * k
            # BORDER_REFLECT (端の画素を含めて折り返す)
            if x < 0.0:
                x = -x - 1.0
            if x > w - 1.0:
                x = 2.0 * w - 1.0 - x
            if y < 0.0:
                y = -y - 1.0
            if y > h - 1.0:
                y = 2.0 * h - 1.0 - y
            x = min(max(x, 0.0), w - 1.0)
            y = min(max(y, 0.0), h - 1.0)
            x0 = int(x)
            y0 = int(y)
            x1 = min(x0 + 1, w - 1)
            y1 = min(y0 + 1, h - 1)
            fx = x - x0
            fy = y - y0
            for c in range(3):
                top = img[y0, x0, c] * (1.0 - fx) + img[y0, x1, c] * fx
                bot = img[y1, x0, c] * (1.0 - fx) + img[y1, x1, c] * fx
                out[i, j, c] = top * (1.0 - fy) + bot * fy


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_enc8(rgb, out):
    """線形 -> sRGB のトーンカーブの符号化 8bit (メディアンの前)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = np.uint8(_oetf(_clamp01(rgb[i, j, c])) * 255.0 + 0.5)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_dec8(u8, out):
    h, w, _ = u8.shape
    for i in prange(h):
        for j in range(w):
            for c in range(3):
                out[i, j, c] = _eotf(u8[i, j, c] / 255.0)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_to_disp(rgb, p2s, out):
    """線形 ProPhoto -> 表示用 sRGB (色域外は切る、ガンマ付き、0..1)。"""
    h, w, _ = rgb.shape
    for i in prange(h):
        for j in range(w):
            r = rgb[i, j, 0]
            g = rgb[i, j, 1]
            b = rgb[i, j, 2]
            for c in range(3):
                out[i, j, c] = _oetf(_clamp01(p2s[c, 0] * r + p2s[c, 1] * g + p2s[c, 2] * b))


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_from_disp(disp, s2p, out):
    """表示用 sRGB (0..1) -> 線形 ProPhoto。"""
    h, w, _ = disp.shape
    for i in prange(h):
        for j in range(w):
            r = _eotf(disp[i, j, 0])
            g = _eotf(disp[i, j, 1])
            b = _eotf(disp[i, j, 2])
            for c in range(3):
                out[i, j, c] = s2p[c, 0] * r + s2p[c, 1] * g + s2p[c, 2] * b


def _to_disp(rgb):
    rgb = np.ascontiguousarray(rgb, np.float32)
    out = np.empty_like(rgb)
    _k_to_disp(rgb, _consts()['p2s'], out)
    return out


def _from_disp(disp):
    disp = np.ascontiguousarray(disp, np.float32)
    out = np.empty_like(disp)
    _k_from_disp(disp, _consts()['s2p'], out)
    return out


# ---------------------------------------------------------------------------
# 格子 (解像度と元画像座標の対応)・ノイズ・サンプリング
# ---------------------------------------------------------------------------

Grid = painterly._Grid      # 画像と元画像座標の対応 (px(units)、noise(cell_units, seed)、scaled(h, w)、upp)


def grid_from_coords(h, w, coords):
    """現在の画像 (h, w) と coords = (ox, oy, k, orig_long) の対応。"""
    ox, oy, k, orig_long = (float(v) for v in coords)
    return Grid(h, w, ox, oy, k, k, orig_long)


def _px_per_unit(grid):
    return 1.0 / grid.upp


def _work_grid(grid):
    """形を作る処理の作業解像度 (1 単位 WORK_PX_PER_UNIT 画素を上限とする)。"""
    s = _px_per_unit(grid)
    if s <= WORK_PX_PER_UNIT * 1.0001:
        return grid
    f = WORK_PX_PER_UNIT / s
    return grid.scaled(max(2, int(round(grid.h * f))), max(2, int(round(grid.w * f))))


def _resize(img, h, w, shrink_area=True):
    if img.shape[0] == h and img.shape[1] == w:
        return img
    shrink = h * w < img.shape[0] * img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if (shrink and shrink_area) else cv2.INTER_LINEAR)


def _up_map(m, h, w, sigma_px):
    """判定の解像度の強さの地図 m を (h, w) へ拡大する。そのまま拡大すると、判定の 1 画素ぶんの四角が軸に沿ったまま並ぶので、
    先に判定の画素 sigma_px 個分のガウスでぼかして (小さい画で掛けるので安い)、輪郭を丸くしてから拡大する。
    拡大しないとき (倍率 1) はぼかさない (細い線・小さな点が薄まるだけ)。倍率 2 以上で sigma_px、その間は比例。"""
    m = np.ascontiguousarray(m, np.float32)
    if m.shape[0] == h and m.shape[1] == w:
        return m
    sigma = sigma_px * min(max(w / float(m.shape[1]) - 1.0, 0.0), 1.0)
    if sigma >= 0.1:
        m = cv2.GaussianBlur(m, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def _warp_map(src, src_grid, dst_grid):
    """src (src_grid の解像度) を dst_grid の画素に線形補間で引く。範囲外は端の値。"""
    ax = dst_grid.kx / src_grid.kx
    ay = dst_grid.ky / src_grid.ky
    bx = (dst_grid.ox - src_grid.ox) / src_grid.kx
    by = (dst_grid.oy - src_grid.oy) / src_grid.ky
    if dst_grid.h == src_grid.h and dst_grid.w == src_grid.w and abs(ax - 1) < 1e-9 and abs(ay - 1) < 1e-9 \
            and abs(bx) < 1e-9 and abs(by) < 1e-9:
        return src
    m = np.float32([[ax, 0.0, bx], [0.0, ay, by]])
    return cv2.warpAffine(np.ascontiguousarray(src), m, (dst_grid.w, dst_grid.h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _nearest_index(src_grid, dst_grid):
    """dst_grid の各行・各列が引く src_grid の行・列 (最近傍)。"""
    cols = np.rint((dst_grid.ox + np.arange(dst_grid.w) * dst_grid.kx - src_grid.ox) / src_grid.kx)
    rows = np.rint((dst_grid.oy + np.arange(dst_grid.h) * dst_grid.ky - src_grid.oy) / src_grid.ky)
    return (np.clip(rows, 0, src_grid.h - 1).astype(np.int32), np.clip(cols, 0, src_grid.w - 1).astype(np.int32))


def _gaussian(img, sigma, work=None):
    """ガウスぼかし。work (σ の上限) を渡すと、σ がそれになる解像度まで縮めて掛けて戻す (ゆるい濃淡のぼかしを今の解像度で掛けると遅い)。"""
    if work is None:
        return painterly._gaussian(img, sigma)
    if sigma <= 0.05:
        return img
    h, w = img.shape[:2]
    g = min(1.0, work / sigma)
    if g >= 1.0:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    gw, gh = max(1, int(round(w * g))), max(1, int(round(h * g)))
    small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma * gw / w, sigmaY=sigma * gh / h, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


_GAUSS_LUT = {}
_GAUSS_RANGE = 2.6          # LUT の範囲 (value noise は ±2.33 を超えない)
_GAUSS_STEPS = 2048


def _gauss_lut():
    if not _GAUSS_LUT:
        from scipy.special import ndtri
        h = 1024
        k = 1.0 / 8.0                                        # 1 格子 = 8 画素 (cell_units=1、orig_long=UNIT_LONG)
        n0 = painterly.coord_noise(h, h, 0.0, 0.0, k, 1.0, 12345, UNIT_LONG).ravel()
        p = np.linspace(0.0005, 0.9995, 1001)
        q = np.maximum.accumulate(np.quantile(n0, p) + np.arange(p.size) * 1e-9)
        x = np.linspace(-_GAUSS_RANGE, _GAUSS_RANGE, _GAUSS_STEPS)
        _GAUSS_LUT['lut'] = np.interp(x, q, ndtri(p)).astype(np.float32)
    return _GAUSS_LUT['lut']


@lock_numba
@njit(parallel=True, cache=True)
def _k_lut(n, lut, rng, out):
    h, w = n.shape
    last = lut.shape[0] - 1
    scale = last / (2.0 * rng)
    for i in prange(h):
        for j in range(w):
            t = (n[i, j] + rng) * scale
            if t <= 0.0:
                out[i, j] = lut[0]
            elif t >= last:
                out[i, j] = lut[last]
            else:
                k = int(t)
                f = t - k
                out[i, j] = lut[k] * (1.0 - f) + lut[k + 1] * f


def _gauss_equiv(n):
    """value noise (標準偏差 1) を、周辺分布が標準正規になるよう単調に写す。しきい値で「選ぶ」ノイズ用。

    試作は画像ごとの乱数のガウスぼかしで、値は正規分布だった。value noise は範囲が狭い (最大 2.3 前後) ので、
    しきい値の位置 (「2 割は省く」「6% は途切れる」など) が同じ面積の割合になるよう分布を合わせる。
    """
    n = np.ascontiguousarray(n, np.float32)
    out = np.empty_like(n)
    _k_lut(n, _gauss_lut(), np.float32(_GAUSS_RANGE), out)
    return out


@lock_numba
@njit(parallel=True, cache=True)
def _k_interp_noise(lattice, ix, iy, sx, sy, inv_std, out):
    h, w = out.shape
    for i in prange(h):
        y0 = iy[i]
        ty = sy[i]
        for j in range(w):
            x0 = ix[j]
            tx = sx[j]
            r0 = lattice[y0, x0] * (np.float32(1.0) - ty) + lattice[y0 + 1, x0] * ty
            r1 = lattice[y0, x0 + 1] * (np.float32(1.0) - ty) + lattice[y0 + 1, x0 + 1] * ty
            out[i, j] = (r0 * (np.float32(1.0) - tx) + r1 * tx) / inv_std


def _coord_noise(grid, cell_units, seed):
    """painterly.coord_noise と同じ値 (元画像の座標に固定した value noise、標準偏差 1) を、画素への補間だけ numba で行って速く作る。"""
    to_unit = UNIT_LONG / float(grid.orig_long) / float(cell_units)
    gx = (grid.ox + np.arange(grid.w, dtype=np.float64) * grid.kx) * to_unit
    gy = (grid.oy + np.arange(grid.h, dtype=np.float64) * grid.ky) * to_unit
    ix, iy = np.floor(gx), np.floor(gy)
    sx = painterly._smoothstep(0.0, 1.0, gx - ix).astype(np.float32)
    sy = painterly._smoothstep(0.0, 1.0, gy - iy).astype(np.float32)
    ix = ix.astype(np.int64)
    iy = iy.astype(np.int64)
    x0, y0 = int(ix.min()), int(iy.min())
    nx, ny = int(ix.max()) - x0 + 2, int(iy.max()) - y0 + 2
    lat_y, lat_x = np.mgrid[y0:y0 + ny, x0:x0 + nx]
    lattice = np.ascontiguousarray((painterly._hash01(lat_x, lat_y, seed) - 0.5).astype(np.float32))
    out = np.empty((grid.h, grid.w), np.float32)
    _k_interp_noise(lattice, (ix - x0).astype(np.int64), (iy - y0).astype(np.int64), sx, sy,
                    np.float32(painterly._NOISE_STD), out)
    return out


class _Memo:
    """画の中身に依らず、格子 (大きさ・元画像座標との対応) と引数だけで決まる配列の使い回し。上流が変わっても格子が同じ間 (プレビューで
    画だけが変わる間) は、ノイズ・手描きの揺らしなどを作り直さない。大きな画 (書き出し) は入れない。返した配列は書き換えない約束。"""
    BUDGET = 1200 * 1024 * 1024         # 全体の上限 (バイト)
    ENTRY_MAX = 128 * 1024 * 1024       # 1 件の上限

    def __init__(self):
        self.items = {}                 # key -> (値, バイト数)。挿入順 = 古い順
        self.total = 0

    @staticmethod
    def _bytes(v):
        if isinstance(v, np.ndarray):
            return v.nbytes
        if isinstance(v, dict):
            return sum(_Memo._bytes(x) for x in v.values())
        return 0

    def get(self, key, make):
        hit = self.items.pop(key, None)
        if hit is not None:
            self.items[key] = hit
            return hit[0]
        v = make()
        n = self._bytes(v)
        if n <= self.ENTRY_MAX:
            self.items[key] = (v, n)
            self.total += n
            while self.total > self.BUDGET and self.items:
                old = next(iter(self.items))
                self.total -= self.items.pop(old)[1]
        return v


_MEMO = _Memo()


def _gkey(grid):
    return (grid.h, grid.w, grid.ox, grid.oy, grid.kx, grid.ky, grid.orig_long)


def _noise(grid, sigma_units, seed, select=False):
    """試作の noise(σ = sigma_units 単位) に当たる、元画像座標に固定したノイズ (標準偏差 1)。格子幅は 2σ。"""
    def make():
        n = _coord_noise(grid, 2.0 * sigma_units, seed)
        return _gauss_equiv(n) if select else n
    return _MEMO.get(('noise', _gkey(grid), sigma_units, seed, select), make)


def _band_noise(grid, sigma_units, seed):
    """模様用: 格子 c と 3c の差で帯域を限ったノイズ (標準偏差 1)。c = 2σ。"""
    def make():
        c = 2.0 * sigma_units
        n = _coord_noise(grid, c, seed) - _coord_noise(grid, 3.0 * c, seed + 5000)
        return (n * np.float32(1.0 / math.sqrt(2.0))).astype(np.float32)
    return _MEMO.get(('band', _gkey(grid), sigma_units, seed), make)


def _odd(x, lo=3):
    return max(lo, int(x) | 1)


# ---------------------------------------------------------------------------
# 線・細部の判定 (試作の line_maps / add_details の判定部分)
# ---------------------------------------------------------------------------

def _long_lines(m, s, length=14.0, angles=24):
    """長くまっすぐな線だけ残す (窓の格子・石畳の目地のような短い線は捨てる)。
    いろいろな向きの細長い構造要素で opening し、その最大を取る。半分の解像度で計算する。"""
    h, w = m.shape
    # 半分の大きさへは 2x2 の最大で縮める (平均だと 1〜2 画素幅の細い線の強さが半分に薄まり、線が描き戻されなくなる)
    h2, w2 = max(1, h // 2), max(1, w // 2)
    sm = np.maximum(np.maximum(m[0:2 * h2:2, 0:2 * w2:2], m[1:2 * h2 + 1:2, 0:2 * w2:2]),
                    np.maximum(m[0:2 * h2:2, 1:2 * w2 + 1:2], m[1:2 * h2 + 1:2, 1:2 * w2 + 1:2]))
    n = max(5, int(length * s / 2) | 1)
    smd = cv2.dilate(sm, np.ones((3, 3), np.uint8))       # 角度のずれで細い線が切れないよう太らせる
    def opened(i):
        th = np.pi * i / angles
        k = np.zeros((n, n), np.uint8)
        c = n // 2
        dx, dy = np.cos(th) * c, np.sin(th) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        return cv2.morphologyEx(smd, cv2.MORPH_OPEN, k)
    best = np.zeros_like(sm)
    for o in _POOL.map(opened, range(angles)):         # OpenCV の形態演算は GIL を離すので、向きごとに並列に掛ける
        best = np.maximum(best, o)
    best = cv2.resize(best, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.minimum(m, cv2.dilate(best, np.ones((3, 3), np.uint8)))


class _Analysis:
    """ある解像度の画 (L*a*b*) の線・細部の判定。強さはどれも 0..1。"""
    __slots__ = ('dl', 'bl', 'straight', 'coh', 'dk', 'br', 'local', 'green')


def _gauss_kernel(sigma):
    """cv2.GaussianBlur (float32、(0, 0)) が使う 1 次元のカーネル。"""
    return cv2.getGaussianKernel(int(round(sigma * 8 + 1)) | 1, sigma, cv2.CV_32F).ravel()


def _offsets(kernel):
    """形態演算の窓 (uint8) の、アンカー (中心) からの (dx, dy) の一覧。"""
    ys, xs = np.nonzero(kernel)
    c = kernel.shape[0] // 2
    return np.stack([xs - c, ys - c], axis=1).astype(np.int32)


def _line_kernels(s, length=14.0, angles=24):
    """_long_lines の向きごとの細長い窓。"""
    n = max(5, int(length * s / 2) | 1)
    out = []
    for i in range(angles):
        th = np.pi * i / angles
        k = np.zeros((n, n), np.uint8)
        c = n // 2
        dx, dy = np.cos(th) * c, np.sin(th) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        out.append(_offsets(k))
    return out


def _analyze_lines(lab, s):
    """lab: (h, w, 3) の L*a*b*、s: 1 単位の画素数。長い線 (dl 暗い / bl 明るい)・まっすぐな縁 (straight)・向きのそろい (coh)。
    Metal が使えるときは GPU で行う (結果は CPU と同じ)。"""
    metal = watercolor_adapter.metal_module()
    if metal is not None:
        try:
            L = np.ascontiguousarray(lab[..., 0], np.float32)
            ell = _offsets(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(3 * s),) * 2))
            dl, bl, straight, coh = metal.analyze_lines(L, _gauss_kernel(2 * s), ell, _line_kernels(s))
            out = _Analysis()
            out.dl, out.bl, out.straight, out.coh = dl, bl, straight, coh
            out.dk = out.br = out.local = out.green = None
            return out
        except Exception:
            if watercolor_adapter.metal_strict():
                raise
    return _analyze_lines_cpu(lab, s)


def _analyze_lines_cpu(lab, s):
    L = np.ascontiguousarray(lab[..., 0])
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx = _gaussian(gx * gx, 2 * s)
    jyy = _gaussian(gy * gy, 2 * s)
    jxy = _gaussian(gx * gy, 2 * s)
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-3)
    strong = np.clip(np.sqrt(tr) / 25.0, 0, 1)
    out = _Analysis()
    out.coh = coh.astype(np.float32)
    out.straight = (np.clip((coh - 0.5) / 0.3, 0, 1) * strong).astype(np.float32)
    out.dk = out.br = out.local = out.green = None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(3 * s),) * 2)
    dark, bright = _POOL.map(lambda op: cv2.morphologyEx(L, op, k), (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT))
    # dark: 周りより暗い細い線 (マスト・索具)、bright: 周りより明るい細い線 (白い手すり)
    cw = np.clip(coh * 1.5, 0, 1)
    out.dl = _long_lines((np.clip((dark - 10) / 14, 0, 1) * cw).astype(np.float32), s)
    out.bl = _long_lines((np.clip((bright - 10) / 14, 0, 1) * cw).astype(np.float32), s)
    # 窓の格子のような点の並びは弱くしか通らない (最大でも 0.5 前後) ので、弱い判定は捨てて、本物の長い線 (1 近い) だけ残す
    out.dl = np.clip((out.dl - 0.5) / 0.3, 0, 1).astype(np.float32)
    out.bl = np.clip((out.bl - 0.5) / 0.3, 0, 1).astype(np.float32)
    return out


def _analyze_details(lab, s, out):
    """細部: 周りより暗い小さな形 (dk、窓・人・小さな影) と明るい小さな形 (br)。明るい地ではしきい値を下げて拾う。out に足す。
    Metal が使えるときは GPU で行う (結果は CPU と同じ)。"""
    metal = watercolor_adapter.metal_module()
    if metal is not None:
        try:
            L = np.ascontiguousarray(lab[..., 0], np.float32)
            A = np.ascontiguousarray(lab[..., 1], np.float32)
            ks = _offsets(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(2 * s),) * 2))
            km = _offsets(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(5 * s),) * 2))
            out.dk, out.br, out.local, out.green = metal.analyze_details(L, A, _gauss_kernel(4 * s), ks, km)
            return out
        except Exception:
            if watercolor_adapter.metal_strict():
                raise
    return _analyze_details_cpu(lab, s, out)


def _analyze_details_cpu(lab, s, out):
    L = np.ascontiguousarray(lab[..., 0])
    ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(2 * s),) * 2)
    km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(5 * s),) * 2)
    local = _gaussian(L, 4 * s)
    t0 = 5.0 - 2.5 * _smooth01_np((local - 60.0) / 25.0)
    bh_s, bh_m, th_s = _POOL.map(lambda a: cv2.morphologyEx(L, a[0], a[1]),
                                    ((cv2.MORPH_BLACKHAT, ks), (cv2.MORPH_BLACKHAT, km), (cv2.MORPH_TOPHAT, ks)))
    dk = np.maximum(np.clip((bh_s - t0) / 10, 0, 1), 0.8 * np.clip((bh_m - 8) / 14, 0, 1))
    br = np.clip((th_s - 8) / 12, 0, 1)
    out.dk = cv2.medianBlur((dk * 255).astype(np.uint8), 3).astype(np.float32) / 255      # 1 画素の粒は捨てる
    out.br = cv2.medianBlur((br * 255).astype(np.uint8), 3).astype(np.float32) / 255
    out.local = local.astype(np.float32)
    out.green = _smooth01_np((-lab[..., 1] - 3.0) / 6.0).astype(np.float32)     # 葉の茂り (緑) では明るい点を抜かない
    return out


def _smooth01_np(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------------------
# 手描きの線
# ---------------------------------------------------------------------------

@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _k_press_zones(press, fat, thin):
    """筆圧のノイズから、太い領域 fat (press が 0.45 から 0.75 で 0 -> 1) と細い領域 thin (-0.45 から -0.75 で 0 -> 1)。"""
    h, w = press.shape
    for i in prange(h):
        for j in range(w):
            p = press[i, j]
            a = min(max((p - 0.45) / 0.3, 0.0), 1.0)
            b = min(max((-0.45 - p) / 0.3, 0.0), 1.0)
            fat[i, j] = a * a * (3.0 - 2.0 * a)
            thin[i, j] = b * b * (3.0 - 2.0 * b)


def _hand_prepare(grid, grid_w, seed, bow=0.9, tremor=0.3, breaks=0.06, press_units=8.0, thin_gain=0.75, widen=False):
    return _MEMO.get(('hand', _gkey(grid), _gkey(grid_w), seed, bow, tremor, breaks, press_units, thin_gain, widen),
                     lambda: _hand_make(grid, grid_w, seed, bow, tremor, breaks, press_units, thin_gain, widen))


def _hand_make(grid, grid_w, seed, bow, tremor, breaks, press_units, thin_gain, widen):
    """手描きの線の揺らし方 (位置の変位・筆圧のむら・途切れ) を grid (描く解像度) で作る。線の形 (alpha) には依らないので使い回せる。
    揺れ・筆圧・途切れは数単位以上のゆるい場なので、判定の解像度 grid_w で作って拡大する (描く解像度の全画素でノイズを引くと遅い)。"""
    h, w = grid.h, grid.w
    s = _px_per_unit(grid)

    def up(a):
        return a if a.shape[:2] == (h, w) else cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    dx = up(_noise(grid_w, 25, seed) * (bow * s) + _noise(grid_w, 6, seed + 2) * (tremor * s))
    dy = up(_noise(grid_w, 25, seed + 1) * (bow * s) + _noise(grid_w, 6, seed + 3) * (tremor * s))
    dx += np.arange(w, dtype=np.float32)[None, :]
    dy += np.arange(h, dtype=np.float32)[:, None]
    press = up(_noise(grid_w, press_units, seed + 4, select=True))
    gap = None
    if breaks > 0:
        gap = up((1 - _smooth01_np((_noise(grid_w, 7, seed + 5, select=True) - (1.9 - 4 * breaks)) / 0.25)).astype(np.float32))
    # 太らせる幅は判定の画素で決まっている (描く解像度では画素の何倍か)
    grow = max(1.0, s / _px_per_unit(grid_w))
    # 太い・細い筆圧の領域は、境目を数画素でなめらかに切り替える (硬い境目だと、描く解像度では線の太さが段で変わって見える)
    fat = np.empty_like(press)
    thin = np.empty_like(press)
    _k_press_zones(np.ascontiguousarray(press, np.float32), fat, thin)
    return dict(mx=dx, my=dy, fat=fat, thin=thin, thin_gain=thin_gain, widen=widen, gap=gap, grow=grow)


def _dilate_round(a, n):
    """半径 n 画素のほぼ円形の膨張。3x3 の正方形と十字を交互に n 回掛ける (大きな正方形で膨張すると、筆の形が四角くなる)。"""
    square = np.ones((3, 3), np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for i in range(n):
        a = cv2.dilate(a, square if i % 2 == 0 else cross)
    return a


def _hand_apply(prep, alpha, color=None):
    """写真の線を手で引いた線にする: 位置を曲がり・震えで揺らし、筆圧のむらで太さを変え、ところどころ途切れさせる。
    alpha が None なら色だけを揺らして (None, 色) を返す。"""
    r = prep['grow']
    a = None
    if alpha is not None:
        alpha = np.ascontiguousarray(alpha, np.float32)
        if prep['widen']:
            # 1 画素幅の細い線を小数画素ずらして引くと、線形補間で 2 画素に割れて半分の濃さになる。判定の 1 画素だけ太らせてから引き、
            # どれだけずれても元の濃さが残るようにする (途切れて点線に見えない)
            alpha = cv2.dilate(alpha, np.ones((2, 2), np.uint8)) if r < 1.5 else _dilate_round(alpha, int(round(r / 2)))
        a = cv2.remap(alpha, prep['mx'], prep['my'], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    c = None if color is None else cv2.remap(np.ascontiguousarray(color, np.float32), prep['mx'], prep['my'],
                                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if a is None:
        return None, c
    fat = _dilate_round(a, max(1, int(round(r))))
    a = a + (fat - a) * prep['fat']
    a = a * (1.0 - prep['thin'] * (1.0 - prep['thin_gain']))
    if prep['gap'] is not None:
        a = a * prep['gap']
    return a.astype(np.float32), c


def _handdraw(alpha, color, grid, grid_w, seed, **kwargs):
    return _hand_apply(_hand_prepare(grid, grid_w, seed, **kwargs), alpha, color)


# ---------------------------------------------------------------------------
# S0 安定段
# ---------------------------------------------------------------------------

class Stable:
    """S0 の結果。基準の大きさ (長辺 1000) の格子 grid0 と、mean shift の格子 grid_m の上のデータ。"""
    _uids = itertools.count()

    def __init__(self):
        self.uid = next(Stable._uids)      # 使い回しの鍵 (id() は解放後に別の物と同じになりうる)
        self.grid0 = None           # 基準の大きさの格子
        self.grid_m = None          # mean shift (ラベル) の格子
        self.d0 = None              # 基準の大きさの d (色の取り直しの基準)
        self.labels = None          # (grid_m) int32、色の面のラベル
        self.colors = None          # (ラベル数, 3) 線形 ProPhoto、面の色
        self.labels_far = None      # 遠景用の細かい面 (深度があるときだけ)
        self.colors_far = None
        self.far = None             # (grid0) 細かい面を使う割合 0..1
        self.sky = None             # (grid0) 空 0..1
        self.allow_line = None      # (grid0) 長い線を描いてよい領域 0..1
        self.allow_detail = None    # (grid0) 細部を描いてよい領域 0..1


def shapes_to_meanshift(shapes):
    """Shapes (0..100) -> mean shift の (色, 空間)。0 -> (16, 8)、35 -> (28, 14)、70 -> (40, 20) の線形補間。
    70 を超えた分は 35→70 の傾きのまま延長する (100 -> 約 (50.29, 25.14))。目盛りを 0.7 倍にして、
    以前の 100 を 70 に置き換えた (70 以下は以前の s/0.7 と同じ結果)。"""
    t = min(max(float(shapes), 0.0), 100.0) / SHAPES_SCALE / 50.0
    i = min(int(t), 1)
    f = t - i
    return (SHAPES_COLOR[i] + (SHAPES_COLOR[i + 1] - SHAPES_COLOR[i]) * f,
            SHAPES_SPACE[i] + (SHAPES_SPACE[i + 1] - SHAPES_SPACE[i]) * f)


def _abstract(d0, grid0, abstraction):
    """① 抽象化 (Painterly の抽象化を画面全体に同じ強さで掛ける)。線形 ProPhoto (負値は 0 に切る)。"""
    from effect_backends import painterly_adapter
    h, w = d0.shape[:2]
    coords = (grid0.ox, grid0.oy, 0.5 * (grid0.kx + grid0.ky), grid0.orig_long)
    ab = painterly_adapter.render_painterly(d0, abstraction, 0, 66, coords=coords,
                                            focus_px=(w / 2.0, h / 2.0, 10.0 * max(h, w)), depth=None)
    return np.maximum(np.asarray(ab, np.float32), 0.0)


def _specks_off(ab, s):
    """抽象化の結果に残る 1 画素の斑点をメディアンに置き換える (試作の specks_off。判定は表示の値で行う)。"""
    disp = _to_disp(ab)
    k = _odd(round(2.5 * s))
    med = cv2.medianBlur((disp * 255).astype(np.uint8), k).astype(np.float32) / 255
    lap = np.abs(disp - _gaussian(disp, 1.2 * s)).max(axis=2, keepdims=True)
    m = _smooth01_np((lap - 0.05) / 0.08)
    return ab * (1 - m) + _from_disp(med) * m


_MS_BANDS = 8
_MS_MARGIN = 48             # 帯の上下に足す行数 (窓の半径 + ピラミッドの 2 段 + 収束の動きに足りる。帯の境目の差は 0.02% の画素)
_POOL = ThreadPoolExecutor(_MS_BANDS)


def _pyr_mean_shift(small, sp, sr):
    """cv2.pyrMeanShiftFiltering (maxLevel=1) を、行の帯に分けて並列に掛ける (OpenCV のものは 1 スレッドで遅い)。
    帯の境目は偶数行にそろえてピラミッドの位置を変えない。小さい画は分けない。"""
    h = small.shape[0]
    if h < 8 * _MS_BANDS * 4:
        return cv2.pyrMeanShiftFiltering(small, sp, sr, maxLevel=1)
    step = -(-h // _MS_BANDS)
    step += step % 2
    out = np.empty_like(small)

    def run(k):
        y0, y1 = k * step, min(h, (k + 1) * step)
        if y0 >= y1:
            return
        a = max(0, y0 - _MS_MARGIN)
        a -= a % 2
        b = min(h, y1 + _MS_MARGIN)
        out[y0:y1] = cv2.pyrMeanShiftFiltering(np.ascontiguousarray(small[a:b]), sp, sr, maxLevel=1)[y0 - a:y1 - a]
    list(_POOL.map(run, range(_MS_BANDS)))
    return out


def _label_faces(ab, grid0, sr, sp):
    """② 色の面: 長辺 960 の 8bit で mean shift し、連結成分のラベルと面の色を返す。

    面の色は mean shift の結果の色 (抽象化した画の細かい濃淡がならされた色、試作と同じ) を線形 ProPhoto にしたものに、
    sRGB の色域の外で切られた分 (抽象化した画との差の平均) を足す。色域内の画では mean shift の色そのものになる。
    """
    from skimage import measure
    h0, w0 = ab.shape[:2]
    sc = MEANSHIFT_LONG / float(max(h0, w0))
    hm, wm = max(2, int(round(h0 * sc))), max(2, int(round(w0 * sc)))
    grid_m = grid0.scaled(hm, wm)
    ab_m = np.ascontiguousarray(_resize(ab, hm, wm))
    small = cv2.resize((_to_disp(ab) * 255 + 0.5).astype(np.uint8), (wm, hm), interpolation=cv2.INTER_AREA)
    flat = _pyr_mean_shift(small, sp, sr)
    packed = (flat[..., 0].astype(np.int32) << 16) | (flat[..., 1].astype(np.int32) << 8) | flat[..., 2].astype(np.int32)
    labels, n = measure.label(packed, connectivity=1, background=-1, return_num=True)
    labels = labels.astype(np.int32)
    face = _from_disp(flat.astype(np.float32) / 255.0)
    gamut_cut = ab_m - _from_disp(_to_disp(ab_m))
    count = np.bincount(labels.ravel(), minlength=n + 1).astype(np.float64)
    colors = np.empty((n + 1, 3), np.float32)
    for c in range(3):
        total = np.bincount(labels.ravel(), weights=(face[..., c] + gamut_cut[..., c]).ravel().astype(np.float64),
                            minlength=n + 1)
        colors[:, c] = total / np.maximum(count, 1.0)
    return labels, np.maximum(colors, 0.0), grid_m


def _far_maps(depth, h, w, s):
    """深度 (近=1 / 遠=0、逆数の正規化) から、遠景の細かい面を使う割合 far と空 sky (どちらも 0..1)。"""
    dd = cv2.resize(np.asarray(depth, np.float32), (w, h), interpolation=cv2.INTER_AREA)
    near, far_ = 0.5, 0.03
    z = np.log(1.0 / np.maximum(cv2.resize(np.asarray(depth, np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 1e-3))
    f = _smooth01_np((z - np.log(1 / near)) / (np.log(1 / far_) - np.log(1 / near)))
    f = _gaussian(f.astype(np.float32), 2 * s)
    fm = f * _smooth01_np((dd - 0.02) / 0.015)
    fm = _gaussian(fm.astype(np.float32), 3 * s)
    sky = _gaussian(_smooth01_np((0.03 - dd) / 0.02).astype(np.float32), 3 * s)
    return fm.astype(np.float32), sky.astype(np.float32)


def _allow_maps(lab0, s0):
    """線と細部を描いてよい領域 (0..1)。基準の大きさで線・細部の判定をし、3 単位広げて 1.5 単位ぼかす。Detail には依らない。"""
    a = _analyze_details(lab0, s0, _analyze_lines(lab0, s0))
    grow = np.ones((_odd(2 * ALLOW_GROW_UNITS * s0 + 1),) * 2, np.uint8)

    def region(m, t):
        r = cv2.dilate((m > t).astype(np.float32), grow)
        return np.clip(_gaussian(r, ALLOW_BLUR_UNITS * s0), 0, 1).astype(np.float32)
    return region(np.maximum(a.dl, a.bl), ALLOW_LINE_MIN), region(np.maximum(a.dk, a.br), ALLOW_DETAIL_MIN)


def build_stable(d, grid, shapes, depth=None):
    """S0: クロップ全体の d (線形 ProPhoto、[0, 1]、grid が対応) から安定段を作る。"""
    h, w = d.shape[:2]
    st = Stable()
    sc = BASE_LONG / float(max(h, w))
    h0, w0 = max(2, int(round(h * sc))), max(2, int(round(w * sc)))
    st.grid0 = grid.scaled(h0, w0)
    s0 = _px_per_unit(st.grid0)
    st.d0 = np.ascontiguousarray(_resize(d, h0, w0), np.float32)
    sr, sp = shapes_to_meanshift(shapes)

    ab = _specks_off(_abstract(st.d0, st.grid0, 100), s0)
    st.labels, st.colors, st.grid_m = _label_faces(ab, st.grid0, sr, sp)
    if depth is not None:
        # 遠景の建物は面 (日の当たる側面 / 影の側面) で塗り分ける: 抽象化を弱め、色の差の小さい面も分ける
        ab_far = _specks_off(_abstract(st.d0, st.grid0, FAR_ABSTRACTION), s0)
        st.labels_far, st.colors_far, _ = _label_faces(ab_far, st.grid0, FAR_COLOR, FAR_SPACE)
        st.far, st.sky = _far_maps(depth, h0, w0, s0)
    st.allow_line, st.allow_detail = _allow_maps(_lab(st.d0), s0)
    return st


# ---------------------------------------------------------------------------
# S1 表示段
# ---------------------------------------------------------------------------

class View:
    """S1 の結果。S2 (Detail) が使う中間データを持つ。"""
    def __init__(self):
        self.grid = None            # 今の画像の格子 (描く解像度)
        self.grid_w = None          # 判定の解像度 (作業解像度) の格子
        self.base = None            # (今の解像度) ⑤ 顔料まで済んだ絵 (線形 ProPhoto、紙の色の前)
        self.alpha = None           # (今の解像度) ⑥ 線の重ね (alpha と前掛け済みの色)
        self.cpre = None
        self.d_w = None             # (判定の解像度) 今の d
        self.lab_w = None
        self.ana = None             # (判定の解像度) 線・細部の判定 (S0 の領域を掛けた後。細部は S2 で初めて使うときに求める)
        self.allow_detail = None    # (判定の解像度) 細部を描いてよい領域
        self.detail_prep = None     # S2 の使い回し (Detail に依らない部分)
        self.sky_w = None           # (判定の解像度)
        self.line_alpha = None      # (今の解像度) ⑥ の描く強さ (確認用)
        self.bright_gate = None     # (今の解像度) 紙の白を重ねてよい所 (元の画が暗い所は 0)
        self.gpu = None             # Metal で S1 まで済ませた View (GPU の上の中間結果)。あれば上の項目は使わない
        self.deferred = None        # 大きな画 (書き出し) は S1 と S2 をタイルに分けて compose でまとめて行う。その引数
        self.fallback = None        # GPU の View を CPU で作り直すための引数


def _retake_colors(colors, labels, grid_m, d0, grid0, d_w, grid_w):
    """色の取り直し: 面の色 + (今の d の面ごとの平均 - S0 の基準 d を今の画素に引いたものの面ごとの平均)。見えている画素だけ。"""
    # ラベルの画素より細かい分は縮めてから平均する (平均は面ごとなので、粗い方の格子で十分)
    f = grid_m.kx / grid_w.kx
    if f > 1.01:
        gh, gw = max(2, int(round(grid_w.h / f))), max(2, int(round(grid_w.w / f)))
        g = grid_w.scaled(gh, gw)
        cur = _resize(d_w, gh, gw)
    else:
        g, cur = grid_w, d_w
    base = _warp_map(d0, grid0, g)
    rows, cols = _nearest_index(grid_m, g)
    lab = labels[rows[:, None], cols[None, :]].ravel()
    n = colors.shape[0]
    count = np.bincount(lab, minlength=n).astype(np.float64)
    diff = (cur - base).reshape(-1, 3).astype(np.float64)
    out = colors.copy()
    for c in range(3):
        out[:, c] += (np.bincount(lab, weights=diff[:, c], minlength=n) / np.maximum(count, 1.0)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def _vote(st, which, labels, grid):
    """S0 のラベルを grid の画素へ引いたもの。ラベルと格子だけで決まるので、画だけが変わる間 (上流の変更) は使い回す。"""
    return _MEMO.get(('vote', st.uid, which, _gkey(grid), LABEL_SIGMA), lambda: upsample_labels(labels, st.grid_m, grid))


def _flat_colors(st, d_w, grid_w, grid):
    """今の解像度 (grid) の、面の色の画 (線形 ProPhoto)。面の形は S0 のラベルから (重みの多数決で滑らかに拡大)、色は今の d で取り直す
    (色の取り直しは面ごとの平均なので、判定の解像度の d_w で足りる)。
    今の色にラベルを寄せることはしない (面の形は S0 で決め、細部は戻さない)。"""
    colors = _retake_colors(st.colors, st.labels, st.grid_m, st.d0, st.grid0, d_w, grid_w)
    flat = colors[_vote(st, 'near', st.labels, grid)]
    if st.labels_far is not None:
        colors2 = _retake_colors(st.colors_far, st.labels_far, st.grid_m, st.d0, st.grid0, d_w, grid_w)
        fm = np.ascontiguousarray(_warp_map(st.far, st.grid0, grid), np.float32)[..., None]
        flat = flat * (1.0 - fm) + colors2[_vote(st, 'far', st.labels_far, grid)] * fm
    return np.ascontiguousarray(flat, np.float32)


def _paint_shapes(flat, calm, grid, seed, white_l=PAPER_WHITE_L, chroma=CHROMA):
    """③ 手で塗った面: 縁の揺れ (長い線とまっすぐな縁の近くは揺らさない)、滲む縁、明るい面は紙の白、彩度。"""
    c = _consts()
    h, w = flat.shape[:2]
    s = _px_per_unit(grid)
    out = np.empty_like(flat)
    _k_warp(flat, _noise(grid, 12, seed), _noise(grid, 1.2, seed + 2), _noise(grid, 12, seed + 1),
            _noise(grid, 1.2, seed + 3), calm, np.float32(0.9 * s), np.float32(0.7 * s), out)
    e8 = np.empty(out.shape, np.uint8)
    _k_enc8(out, e8)
    m = min(1.0, MEDIAN_PX_PER_UNIT / s)
    if m < 0.99:
        # メディアンは縁の丸め (1.5 単位) なので、細かすぎる解像度では縮めて掛けて戻す (全画素に掛けると遅い)
        sm = cv2.resize(e8, (max(2, int(round(w * m))), max(2, int(round(h * m)))), interpolation=cv2.INTER_AREA)
        sm = cv2.medianBlur(sm, _odd(1.5 * s * m))
        e8 = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        e8 = cv2.medianBlur(e8, _odd(1.5 * s))
    _k_dec8(e8, out)
    soft = _gaussian(out, 2.5 * s, SOFT_WORK_SIGMA)
    _k_blur_lost(out, soft, _noise(grid, 10, seed + 7, select=True), calm)
    res = np.empty_like(out)
    _k_faces(np.ascontiguousarray(out), c['p2x'], c['x2p'], c['white'], np.float32(chroma), np.float32(white_l),
             np.float32(PAPER_WHITE_RAMP), c['paper'], res)
    return res


GPU_REGION_LIMIT = 6500000      # これより大きな画 (画素数) は、GPU でもタイルに分けて描く
GPU_TILE = 2048                 # タイルの芯の一辺 (画素)。余白は 1 単位の画素数に比例してつける
_GPU_TILE_FORCE = 0             # 0 以外ならこの大きさのタイルで必ず分ける (継ぎ目の確認用)
_GPU_DEBUG = False              # True なら GPU の中間結果を取り出せるようにする (確認用)


def _grid_tuple(g):
    return (g.h, g.w, g.ox, g.oy, g.kx, g.ky, g.orig_long)


def _gpu_module():
    """S1 + S2 を丸ごと GPU で行う拡張モジュール。Metal が使えない / cpu 指定なら None。"""
    m = watercolor_adapter.metal_module()
    return m if (m is not None and hasattr(m, 'make_view')) else None


def _stable_gpu(m, st):
    """S0 の結果の GPU 側の写し。Stable ごとに 1 回だけ作る (Stable が捨てられれば GPU 側も捨てられる)。"""
    g = getattr(st, 'gpu', None)
    if g is None:
        f32 = lambda a: None if a is None else np.ascontiguousarray(a, np.float32)
        g = m.upload_stable(np.ascontiguousarray(st.labels, np.int32), f32(st.colors),
                            None if st.labels_far is None else np.ascontiguousarray(st.labels_far, np.int32), f32(st.colors_far),
                            f32(st.far), f32(st.sky), f32(st.allow_line), f32(st.allow_detail), f32(st.d0),
                            _grid_tuple(st.grid0), _grid_tuple(st.grid_m), float(UNIT_LONG))
        st.gpu = g
    return g


def _gpu_consts(sw, gran, wash, line_strength):
    """GPU 側へ渡す定数。式の正本はこのファイルなので、値はここから渡す。判定の窓は判定の解像度 sw から作る。"""
    c = _consts()
    ell = lambda r: _offsets(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(r),) * 2))
    return dict(
        unit_long=float(UNIT_LONG), label_sigma=LABEL_SIGMA, vote_step_min_ratio=VOTE_STEP_MIN_RATIO,
        median_px_per_unit=MEDIAN_PX_PER_UNIT, soft_work_sigma=SOFT_WORK_SIGMA, bright_ground_l=BRIGHT_GROUND_L,
        bright_ground_ramp=BRIGHT_GROUND_RAMP, map_up_sigma=MAP_UP_SIGMA, paper_white_l=PAPER_WHITE_L,
        paper_white_ramp=PAPER_WHITE_RAMP, chroma=CHROMA, rim=PIGMENT_RIM, gran=float(gran), wash=float(wash),
        line_pressure_min=LINE_PRESSURE_MIN, line_thin_gain=LINE_THIN_GAIN, line_strength=float(line_strength),
        noise_std=float(painterly._NOISE_STD), detail_max=DETAIL_MAX,
        p2x=c['p2x'].ravel(), x2p=c['x2p'].ravel(), white=c['white'], paper=c['paper'], tint=c['tint'].ravel(), cap=c['cap'],
        paper_enc=_PAPER_ENC(), gauss_lut=_gauss_lut(),
        ker_lines=_gauss_kernel(2 * sw), ell_lines=ell(3 * sw), line_offs=_line_kernels(sw),
        ker_local=_gauss_kernel(4 * sw), ell_small=ell(2 * sw), ell_mid=ell(5 * sw))


def _make_view_gpu(m, st, d, grid, seed, gran, wash, line_strength):
    v = View()
    v.grid = grid
    v.grid_w = gw = _work_grid(grid)
    args = (_stable_gpu(m, st), np.ascontiguousarray(d, np.float32), _grid_tuple(grid), _grid_tuple(gw),
            _gpu_consts(_px_per_unit(gw), gran, wash, line_strength), int(seed))
    v.fallback = (st, d, grid, seed, gran, wash, line_strength)       # GPU で compose できなかったときに CPU で作り直す
    if _GPU_TILE_FORCE or grid.h * grid.w > GPU_REGION_LIMIT:
        v.deferred = args                   # 書き出し: S1 と S2 は compose でタイルごとにまとめて行う
    else:
        v.gpu = m.make_view(*args, debug=_GPU_DEBUG)
    return v


def _compose_gpu(m, v, amount, seed, info):
    want = info is not None
    if v.deferred is not None:
        tile = _GPU_TILE_FORCE or GPU_TILE
        out, line, det = m.render(*v.deferred, amount=float(amount), tile=int(tile), want_maps=want)
    else:
        out, line, det = v.gpu.compose(float(amount), want)
    if want:
        info['line_alpha'] = line
        info['detail_alpha'] = det
        info['grid_w'] = v.grid
    return out


def make_view(st, d, grid, seed=SEED, gran=PIGMENT_GRAIN, wash=PIGMENT_WASH, line_strength=1.0):
    """S1: 今の画像 d (線形 ProPhoto、[0, 1]、grid が対応) を、S0 を引いて描く。
    線・細部の判定は作業解像度 (上限 WORK_PX_PER_UNIT) で行い、描く強さの地図だけを今の解像度へ拡大して、塗りと筆は今の解像度で描く。
    Metal が使えるときは S1 と S2 を丸ごと GPU で行う (CPU の実装は fallback と答え合わせ用)。"""
    m = _gpu_module()
    if m is not None:
        try:
            return _make_view_gpu(m, st, d, grid, seed, gran, wash, line_strength)
        except Exception:
            if watercolor_adapter.metal_strict():
                raise
    return _make_view_cpu(st, d, grid, seed, gran, wash, line_strength)


def _make_view_cpu(st, d, grid, seed=SEED, gran=PIGMENT_GRAIN, wash=PIGMENT_WASH, line_strength=1.0):
    """S1 の CPU の実装 (fallback と答え合わせ用)。"""
    c = _consts()
    h, w = d.shape[:2]
    v = View()
    v.grid = grid
    v.grid_w = gw = _work_grid(grid)
    s = _px_per_unit(grid)
    sw = _px_per_unit(gw)
    d_w = np.ascontiguousarray(_resize(d, gw.h, gw.w), np.float32)
    v.d_w = d_w
    v.lab_w = lab_w = _lab(d_w)

    # 線・細部の判定 (判定の解像度) に S0 の描いてよい領域を掛ける
    ana = _analyze_lines(lab_w, sw)
    allow_l = _warp_map(st.allow_line, st.grid0, gw)
    ana.dl = ana.dl * allow_l * np.float32(line_strength)
    ana.bl = ana.bl * allow_l * np.float32(line_strength)
    v.ana = ana
    v.allow_detail = _warp_map(st.allow_detail, st.grid0, gw)
    v.sky_w = (np.ascontiguousarray(_warp_map(st.sky, st.grid0, gw), np.float32) if st.sky is not None
               else np.zeros((gw.h, gw.w), np.float32))

    # 長い線とまっすぐな縁の所は、面の縁を揺らさない
    lines = np.maximum(ana.dl, ana.bl)
    calm = cv2.dilate(np.maximum(lines, ana.straight), np.ones((_odd(3 * sw, 1),) * 2, np.uint8))
    calm = _resize(_gaussian(np.clip(calm, 0, 1), 1.5 * sw).astype(np.float32), h, w)

    # ③④ 面を塗る: 揺れ方の違う 2 層 (今の解像度)
    flat = _flat_colors(st, d_w, gw, grid)
    t1 = _paint_shapes(flat, calm, grid, seed)
    t2 = _paint_shapes(flat, calm, grid, seed + 100)
    del flat
    t = np.empty_like(t1)
    _k_two_layer(t1, t2, t)
    del t1, t2

    # ⑤ 顔料
    L = np.ascontiguousarray(_lab(t)[..., 0])
    bl = _gaussian(L, 2.0 * s, SOFT_WORK_SIGMA)
    sky = _resize(v.sky_w, h, w)
    g = _band_noise(grid, 0.7, seed + 20) * np.float32(0.6) + _band_noise(grid, 2.0, seed + 21) * np.float32(0.4)
    wn = _band_noise(grid, 30, seed + 22)
    v.base = np.empty_like(t)
    _k_pigment(np.ascontiguousarray(t), np.ascontiguousarray(bl, np.float32), g, wn, np.ascontiguousarray(sky, np.float32),
               c['p2x'], c['white'], np.float32(PIGMENT_RIM), np.float32(gran), np.float32(wash), v.base)

    # ⑥ 長い線を手描きの筆で描き戻す: 暗い線は元の色を少し濃くして、明るい線は紙の白で残す
    # 線の色: 細い線は周りの色と混ざって薄まるので、周りで最も暗い所 (線そのものの色) を取ってから軽くならす
    src = _gaussian(cv2.erode(d_w, np.ones((3, 3), np.uint8)), 0.3 * sw)
    boosted = np.empty_like(src)
    _k_chroma(np.ascontiguousarray(src), c['p2x'], c['x2p'], c['white'], np.float32(CHROMA), boosted)
    line_col = _resize(_density_enc(_enc(boosted), 1.25), h, w)         # 重ねる層の色は符号化値
    # 筆圧のむら。試作 (0.75〜1、細い所はさらに 0.75 倍) だと線の 3 割で濃さが 6 割を切って点線に見えたので、むらを小さくした
    wob = LINE_PRESSURE_MIN + (1 - LINE_PRESSURE_MIN) * _smooth01_np((_up_map(_noise(gw, 6, seed + 30, select=True), h, w, 0) + 1) / 2)
    v.bright_gate = _up_map(_smooth01_np((cv2.GaussianBlur(np.ascontiguousarray(lab_w[..., 0]), (0, 0), 0.4 * sw) - BRIGHT_GROUND_L)
                                         / BRIGHT_GROUND_RAMP).astype(np.float32), h, w, MAP_UP_SIGMA)
    ad = _up_map(np.clip(ana.dl * 1.3, 0, 1), h, w, MAP_UP_SIGMA)
    ab = _up_map(np.clip(ana.bl * 1.3, 0, 1), h, w, MAP_UP_SIGMA)
    # 線が無い (描いてよい領域に長い線の判定が無い) なら、手描きの揺らしは作らない
    if ad.any():
        ad, line_col = _handdraw(ad, line_col, grid, gw, seed + 70, thin_gain=LINE_THIN_GAIN, widen=True)
    if ab.any():
        ab, _ = _handdraw(ab, None, grid, gw, seed + 80, thin_gain=LINE_THIN_GAIN, widen=True)
        ab = ab * v.bright_gate         # 手の揺れで暗い本体 (マストなど) に白い線がはみ出さない
    ad = (ad * wob).astype(np.float32)
    ab = (ab * wob * 0.8).astype(np.float32)
    v.line_alpha = np.maximum(ad, ab)
    v.alpha, v.cpre = _over_layers(None, None, ad, line_col)
    v.alpha, v.cpre = _over_layers(v.alpha, v.cpre, ab, _PAPER_ENC())
    return v


def _PAPER_ENC():
    """紙の白の符号化値 (重ねる層の色)。"""
    return _oetf_np(_consts()['paper'])


def _oetf_np(v):
    v = np.clip(np.asarray(v, np.float64), 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055).astype(np.float32)


@lock_numba
@njit(parallel=True, cache=True)
def _k_over(alpha, cpre, a, color, const_color, first, out_alpha, out_cpre):
    """(alpha, 前掛け済みの色) に、alpha a・色 color の層を重ねる。const_color なら color は 3 要素 (shape (1, 1, 3))。"""
    h, w = a.shape
    for i in prange(h):
        for j in range(w):
            la = a[i, j]
            prev = 0.0 if first else alpha[i, j]
            out_alpha[i, j] = 1.0 - (1.0 - prev) * (1.0 - la)
            for c in range(3):
                col = color[0, 0, c] if const_color else color[i, j, c]
                before = 0.0 if first else cpre[i, j, c] * (1.0 - la)
                out_cpre[i, j, c] = before + col * la


def _over_layers(alpha, cpre, a, color):
    """(alpha, 前掛け済みの色) に、alpha a・色 color (符号化値、画素ごと、または 3 要素) の層を重ねる。"""
    a = np.ascontiguousarray(a, np.float32)
    col = np.ascontiguousarray(color, np.float32)
    const = col.ndim == 1
    if const:
        col = col.reshape(1, 1, 3)
    first = alpha is None
    out_alpha = np.empty(a.shape, np.float32)
    out_cpre = np.empty(a.shape + (3,), np.float32)
    _k_over(a if first else alpha, out_cpre if first else cpre, a, col, const, first, out_alpha, out_cpre)
    return out_alpha, out_cpre


# ---------------------------------------------------------------------------
# S2 小筆の描き足し
# ---------------------------------------------------------------------------

def detail_amount(detail):
    """Detail (0..100) -> 描き足しの量 (0..1.5。67 が試作の 1.0)。"""
    return min(max(float(detail), 0.0), 100.0) / 100.0 * DETAIL_MAX


def _detail_prepare(v, out_enc, seed):
    """⑦ のうち Detail の値に依らない部分 (細部の判定・省く筆・手描きの揺らし・色) を一度だけ作る。
    判定は判定の解像度で行い、描く強さの地図 (dk・br・free・bright_ok) を今の解像度へ拡大して、筆跡は今の解像度で描く。"""
    gw = v.grid_w
    sw = _px_per_unit(gw)
    h, w = v.base.shape[:2]
    ana = v.ana
    if ana.dk is None:
        _analyze_details(v.lab_w, sw, ana)
        ana.dk = ana.dk * v.allow_detail
        ana.br = ana.br * v.allow_detail
    keep = _smooth01_np((_noise(gw, 1.5, seed + 60, select=True) + 0.9) / 0.6)         # 描き手が省く筆 (筆 1 本ずつの大きさ)
    keep = np.maximum(keep, _smooth01_np((ana.coh - 0.55) / 0.2))                        # 細長い線は点線にしない
    free = (keep * (1 - v.sky_w)).astype(np.float32)
    bright_ok = (free * 0.7 * _smooth01_np((55.0 - ana.local) / 15.0) * (1 - ana.green)).astype(np.float32)
    src = _resize(_enc(_gaussian(v.d_w, 0.5 * sw)), h, w)
    col = np.empty_like(src)
    _k_detail_color(out_enc, src, col)
    hand_dk = _hand_prepare(v.grid, gw, seed + 90, bow=0.5, tremor=0.3, breaks=0.0, press_units=2.0, widen=True)
    _, col = _hand_apply(hand_dk, None, col)
    hand_br = _hand_prepare(v.grid, gw, seed + 95, bow=0.5, tremor=0.3, breaks=0.0, press_units=2.0, widen=True)
    up = lambda m: _up_map(m, h, w, MAP_UP_SIGMA)
    return dict(free=up(free), bright_ok=up(bright_ok), col=col, hand_dk=hand_dk, hand_br=hand_br, dk=up(ana.dk), br=up(ana.br))


def detail_layers(v, amount, out_enc, seed=SEED):
    """⑦ 小筆の描き足し: 周りより暗い小さな形を、下の塗りと同じ色味で一段濃くして置く (2 割は省く)。
    暗い地の上の明るい点は紙の白で抜く。空には描かない。(暗い形の alpha, 色 (符号化値), 明るい点の alpha) を今の解像度で返す。
    out_enc は今の塗り (符号化値)。Detail に依らない部分は View に残して、Detail だけの変更では使い回す。"""
    if v.detail_prep is None:
        v.detail_prep = _detail_prepare(v, out_enc, seed)
    prep = v.detail_prep
    th = 0.70 - 0.45 * min(amount, DETAIL_MAX) / DETAIL_MAX
    a_dk = _smooth01_np((prep['dk'] - th) / 0.15) * prep['free']
    a_br = _smooth01_np((prep['br'] - th - 0.1) / 0.15) * prep['bright_ok']
    a_dk, _ = _hand_apply(prep['hand_dk'], a_dk.astype(np.float32))
    a_br, _ = _hand_apply(prep['hand_br'], a_br.astype(np.float32))
    a_br = a_br * v.bright_gate
    a = np.clip(a_dk * min(amount, 1.0), 0, 1).astype(np.float32)
    b = np.clip(a_br * min(amount, 1.0), 0, 1).astype(np.float32)
    return a, prep['col'], b


def compose(v, amount, seed=SEED, info=None):
    """S2: ⑥ の線と ⑦ の描き足しを重ね、紙の色を掛ける。紙の白 (紙の色を掛けた純白) を超えない値を返す (線形 ProPhoto)。

    amount は detail_amount の値 (0 なら描き足さない)。info (dict) を渡すと、描いた強さの地図などを入れる。
    """
    if v.gpu is not None or v.deferred is not None:
        m = _gpu_module()
        if m is not None:
            try:
                return _compose_gpu(m, v, amount, seed, info)
            except Exception:
                if watercolor_adapter.metal_strict():
                    raise
        # GPU で描けなかった (Metal が使えなくなった・失敗した): 同じ入力から CPU で作り直す
        cpu = _make_view_cpu(*v.fallback)
        v.__dict__.update(cpu.__dict__)
        v.gpu = None
        v.deferred = None
    c = _consts()
    h, w = v.base.shape[:2]
    alpha, cpre = v.alpha, v.cpre
    det_alpha = None
    if amount > 0:
        out_enc = np.empty_like(v.base)                                 # 符号化値
        _k_over_base(v.base, alpha, cpre, out_enc)
        a, col, b = detail_layers(v, amount, out_enc, seed)
        alpha, cpre = _over_layers(alpha, cpre, a, col)
        alpha, cpre = _over_layers(alpha, cpre, b, _PAPER_ENC())
        det_alpha = np.maximum(a, b)
    if info is not None:
        info['line_alpha'] = v.line_alpha
        info['detail_alpha'] = det_alpha
        info['grid_w'] = v.grid       # line_alpha / detail_alpha の格子
    out = np.empty_like(v.base)
    _k_finish(v.base, np.ascontiguousarray(alpha, np.float32), np.ascontiguousarray(cpre, np.float32),
              c['tint'], c['cap'], out)
    return out


# ---------------------------------------------------------------------------
# S3 と入口
# ---------------------------------------------------------------------------

def mix(p, rgb, amount, scene_referred):
    """S3: 紙の反射率 p (肩を通した値) を肩の逆関数で線形光に戻し、元の画 rgb と amount (0..100) で混ぜる。"""
    wc = highlight_shoulder.apply_inverse_highlight_shoulder_from_config(p, 'ProPhoto RGB', scene_referred)
    wc = np.ascontiguousarray(wc, np.float32)
    a = min(max(float(amount), 0.0), 100.0) / 100.0
    if a >= 1.0:
        return wc
    rgb = np.asarray(rgb, np.float32)
    return (rgb * np.float32(1.0 - a) + wc * np.float32(a)).astype(np.float32)


def render_watercolor(rgb, shapes, detail, amount, coords, scene_referred=False, depth=None, stable=None,
                      line_strength=1.0, seed=SEED, gran=PIGMENT_GRAIN, wash=PIGMENT_WASH, info=None):
    """水彩画調。rgb は線形 ProPhoto (HDR・負値あり)。shapes / detail / amount は UI の値 (0..100)。

    coords = (ox, oy, k, orig_long): 現在の画像の画素 (i, j) の元画像座標が (ox + j*k, oy + i*k)、orig_long は元画像の長辺。
    stable: S0 (build_stable の結果)。None なら今の画像をクロップ全体として作る。depth: 近=1 / 遠=0 の深度か None。
    amount 0 なら None (何もしない)。
    """
    if float(amount) <= 0.0:
        return None
    rgb = np.ascontiguousarray(rgb, np.float32)
    h, w = rgb.shape[:2]
    grid = grid_from_coords(h, w, coords)
    d = _display_value(rgb, scene_referred)
    if stable is None:
        stable = build_stable(d, grid, shapes, depth)
    v = make_view(stable, d, grid, seed=seed, gran=gran, wash=wash, line_strength=line_strength)
    p = compose(v, detail_amount(detail), seed=seed, info=info)
    return mix(p, rgb, amount, scene_referred)
