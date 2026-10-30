"""Tone エフェクト(ハイライト/シャドウ/白レベル/黒レベル/中間調)のリファレンス実装。

すべての処理を「18% グレーを基準にした EV(露出段数)」の空間で行う。

    x = log2(n / 0.18),  n = 0.5 * Y + 0.5 * max(R, G, B)

各スライダーは x に EV として作用し、最後に RGB へ反映する。値が 1.0 を超える
HDR ハイライトも有効値として扱い、1.0 での特別扱いはしない。

処理の流れ:
    1. 中間調(既存の _apply_midtones を n に適用)
    2. ローカル段: ガイデッドフィルタで得た「ならした明るさ」base に応じて、
       シャドウ/ハイライトを EV で加算する。base でゲインを決めるので、
       領域内の細かい質感(局所コントラスト)は崩れず、領域全体だけが動く。
    3. 白レベル: Lightroom の白色点移動に相当する「P〜W 間の対数傾き変更」。
       W(画像の白点)の 3EV 下を P とし、P〜W の傾きだけを k 倍にする(両端は C1 の膝)。
       W より上は傾き 1 に戻って一定量ずれるだけなので、HDR ハイライトの階調差が保たれ、
       ヘッドルームの大きい HDR/EXR でも圧縮が際限なく進まない。
    4. 黒レベル: 「底上げ(toe)した対数域」での黒点移動。画像から黒点は推定せず、
       固定の支点 BLACK_PIVOT_EV より下の傾きだけを kb 倍にする。
       +で最深部を持ち上げ(真っ黒も少し浮く)、-で最深部を 0 に潰す。
    5. 最終反映は比(色相保存)+ 極暗部のみ無彩色の加算(_kernel_apply 参照)。

白点 W は画像のパーセンタイルから推定する(estimate_white_point)。呼び出し側が
フル画像から求めた値を white_point= で渡せば、ズーム/クロップでも効き方が変わらない。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

from threads import lock_numba

# --- チューニング用定数 -------------------------------------------------------
MID_GREY = 0.18
SHADOW_HIGHLIGHT_RANGE_EV = 3.0     # ±100 の最大段数
SHADOW_BAND_WIDTH_EV = 5.0
HIGHLIGHT_BAND_WIDTH_EV = 5.0
LOCAL_RADIUS_BASE_PX = 96.0          # resolution_scale=1 (4096px 基準) での半径
LOCAL_EPS_EV2 = 0.25                 # ガイデッドフィルタの eps (EV^2)
ANALYSIS_LONG_SIDE = 1024
WHITE_PERCENTILE = 99.5
WHITE_SPAN_EV = 3.0                  # 白レベルが傾きを変える範囲(W の何 EV 下まで)
WHITE_K_RANGE = 0.5                  # k = 1 + 0.5 * white/100
WHITE_KNEE_MAX_EV = 0.5              # 膝の半幅 h の上限
RAMP_E = 0.2                         # _ramp の端の丸め幅

BLACK_PIVOT_EV = -1.5                # 黒レベルが傾きを変え始める支点(EV)
BLACK_KNEE_EV = 0.5                  # 膝の半幅 h
BLACK_TOE = 0.0005                   # 対数域に入る前に足す底上げ(線形値)
BLACK_LIFT_MAX = 0.5                 # +100 で深部の傾きが 1 - 0.5 になる
BLACK_CRUSH_MAX = 0.6                # -100 で深部の傾きが 1 + 0.6 になる

_NORM_FLOOR = 1e-8
_MIN_BAND_WIDTH_EV = 0.25            # これ未満の帯は効かせない(傾きの暴れ防止)
_LN2 = math.log(2.0)


@njit(fastmath=True, inline="always")
def _apply_midtones(val, midtone):
    if midtone == 0:
        return val
    if midtone > 0:
        c = midtone / 100.0 * 16.0
        return math.log(1.0 + val * c) / math.log(1.0 + c)
    c = -midtone / 100.0 * 16.0
    if abs(c) < 1e-6:
        return val
    log1pc = math.log(1.0 + c)
    normal_result = (math.exp(val * log1pc) - 1.0) / c
    derivative_at_1 = (1.0 + c) * log1pc / c
    if val <= 1.0:
        return normal_result
    return 1.0 + derivative_at_1 * (val - 1.0)


@njit(fastmath=True, inline="always")
def _ramp(t):
    """端を丸めた C1 のランプ(0→1)。最大傾き = 1/(1-RAMP_E)。"""
    e = RAMP_E
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    k = 2.0 * e * (1.0 - e)
    if t < e:
        return t * t / k
    if t > 1.0 - e:
        return 1.0 - (1.0 - t) * (1.0 - t) / k
    return (t - 0.5 * e) / (1.0 - e)


@njit(fastmath=True, inline="always")
def _ss_integral_J(u):
    """smoothstep の積分。"""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return u - 0.5
    return u * u * u - 0.5 * u * u * u * u


@njit(fastmath=True, inline="always")
def _knee_integral(x, c, h):
    """[c-h, c+h] で 0→1 に立ち上がる smoothstep の x までの積分。"""
    return 2.0 * h * _ss_integral_J((x - (c - h)) / (2.0 * h))


@njit(fastmath=True, inline="always")
def _local_gain(b, shadow_ev, highlight_ev):
    """base の明るさ b(EV) におけるローカル段のゲイン(EV)。

    shadow_ev / highlight_ev は「スライダー/100 * RANGE」。
    """
    w_sh = 1.0 - _ramp((b + SHADOW_BAND_WIDTH_EV) / SHADOW_BAND_WIDTH_EV)
    w_hi = _ramp(b / HIGHLIGHT_BAND_WIDTH_EV)
    return shadow_ev * w_sh + highlight_ev * w_hi


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_norm_ev(img, midtone):
    """n = 0.5*Y + 0.5*max(RGB) から x0(元)と x1(中間調後)を作る。"""
    h, w, _c = img.shape
    x0 = np.empty((h, w), dtype=np.float32)
    x1 = np.empty((h, w), dtype=np.float32)
    inv_mid = 1.0 / MID_GREY
    for i in prange(h):
        for j in range(w):
            r = img[i, j, 0]
            g = img[i, j, 1]
            b = img[i, j, 2]
            y = 0.2126 * r + 0.7152 * g + 0.0722 * b
            m = max(r, max(g, b))
            n = 0.5 * y + 0.5 * m
            if n < _NORM_FLOOR:
                n = _NORM_FLOOR
            x0[i, j] = math.log2(n * inv_mid)
            n1 = _apply_midtones(n, midtone)
            if n1 < _NORM_FLOOR:
                n1 = _NORM_FLOOR
            x1[i, j] = math.log2(n1 * inv_mid)
    return x0, x1


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_apply(img, x1, base, use_local, shadow_ev, highlight_ev,
                  use_white, white_p, white_w, white_h, white_km1,
                  use_black, black_kb):
    """x1 → x2(ローカル段) → x3(白) → n4(黒) とし、RGB へ反映する。

    最終反映: n0 を元の n、n3 を黒レベル前、n4 を目標の n として
        通常:                        out_c = img_c * (n4 / n0)
        n0 < TAU かつ黒で持ち上げ時: out_c = img_c * (n3 / n0) + (n4 - n3)
    通常は純粋な比の乗算なので色相・彩度の比が保たれる。TAU 未満の極暗部は
    色情報が信頼できないため、黒レベルで持ち上げた分だけを全チャンネルに同じだけ
    (無彩色で)足す。これにより真っ黒(0,0,0)も +黒レベルで持ち上がり、
    -黒レベルでは 0 に潰れる。黒レベル以外の操作では極暗部の色も変わらない。
    """
    h, w, c = img.shape
    res = np.empty_like(img)
    tau = BLACK_TOE
    q = BLACK_PIVOT_EV
    kh = BLACK_KNEE_EV
    for i in prange(h):
        for j in range(w):
            x2 = x1[i, j]
            if use_local:
                x2 += _local_gain(base[i, j], shadow_ev, highlight_ev)
            x3 = x2
            if use_white:
                x3 += white_km1 * (_knee_integral(x2, white_p, white_h)
                                   - _knee_integral(x2, white_w, white_h))
            n3 = MID_GREY * math.exp(x3 * _LN2)
            n4 = n3
            if use_black:
                z = math.log2((n3 + tau) / MID_GREY)
                gb = -(black_kb - 1.0) * 2.0 * kh * _ss_integral_J(((q + kh) - z) / (2.0 * kh))
                n4 = MID_GREY * math.exp((z + gb) * _LN2) - tau
                if n4 < 0.0:
                    n4 = 0.0
            r0 = img[i, j, 0]
            g0 = img[i, j, 1]
            b0 = img[i, j, 2]
            y0 = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0
            n0 = 0.5 * y0 + 0.5 * max(r0, max(g0, b0))
            if n0 < _NORM_FLOOR:
                n0 = _NORM_FLOOR
            # 無彩色の加算は「黒レベルで持ち上げた分」かつ極暗部(n0 < TAU)に限る。
            # それ以外(黒レベル無効・潰し方向・TAU 以上)は純粋な比の乗算で色を保つ。
            r = 0.0
            if n0 < tau and n4 > n3:
                m = n3 / n0
                r = n4 - n3
            else:
                m = n4 / n0
            for k in range(c):
                res[i, j, k] = img[i, j, k] * m + r
    return res


def _fast_guided_base(x, radius):
    """x 自身をガイドにした高速ガイデッドフィルタ(エッジ保存平滑)。"""
    h, w = x.shape
    s = max(1, int(radius) // 8)
    if s > 1:
        small = cv2.resize(x, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
    else:
        small = x
    r_s = max(1, int(round(radius / s)))
    ksize = (2 * r_s + 1, 2 * r_s + 1)

    def box(a):
        return cv2.boxFilter(a, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT_101)

    mean_i = box(small)
    var = np.maximum(box(small * small) - mean_i * mean_i, 0.0)
    a = var / (var + np.float32(LOCAL_EPS_EV2))
    b = mean_i - a * mean_i
    mean_a = box(a)
    mean_b = box(b)
    if small is not x:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (mean_a * x + mean_b).astype(np.float32, copy=False)


def estimate_white_point(img):
    """白点 W(線形値)を画像のパーセンタイルから推定する。

    解析は長辺 ANALYSIS_LONG_SIDE に縮小して行うので、プレビューと
    フル解像度でほぼ同じ値になる。単発のホットピクセルにも引っ張られない。
    """
    src = np.asarray(img, dtype=np.float32)
    h, w = src.shape[:2]
    long_side = max(h, w)
    if long_side > ANALYSIS_LONG_SIDE:
        f = ANALYSIS_LONG_SIDE / long_side
        src = cv2.resize(src, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    src = np.ascontiguousarray(src)
    if src.ndim == 2:
        src = src[..., None]
    if src.shape[-1] >= 3:
        y = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
        n = 0.5 * y + 0.5 * np.max(src[..., :3], axis=-1)
    else:
        n = src[..., 0]
    n = n[np.isfinite(n)]
    white = float(np.percentile(n, WHITE_PERCENTILE)) if n.size else MID_GREY * 2.0 ** 1.5
    white = min(max(white, MID_GREY * 2.0 ** 1.5), MID_GREY * 2.0 ** 8)
    return float(white)


def _anchor_to_ev(value, midtone, shadow_ev, highlight_ev):
    """線形の白点を、画素と同じ大域カーブ(中間調+ローカル段)で写した EV。"""
    n1 = float(_apply_midtones(float(value), midtone))
    x1 = math.log2(max(n1, _NORM_FLOOR) / MID_GREY)
    return x1 + float(_local_gain(x1, shadow_ev, highlight_ev))


def adjust_tone(
    img,
    highlights=0,
    shadows=0,
    midtone=0,
    white_level=0,
    black_level=0,
    disp_scale=1.0,
    resolution_scale=1.0,
    white_point=None,
):
    image32 = np.ascontiguousarray(img, dtype=np.float32)
    highlights = float(highlights)
    shadows = float(shadows)
    midtone = float(midtone)
    white_level = float(white_level)
    black_level = float(black_level)
    if highlights == 0 and shadows == 0 and midtone == 0 and white_level == 0 and black_level == 0:
        return image32.copy()

    _x0, x1 = _kernel_norm_ev(image32, midtone)

    shadow_ev = SHADOW_HIGHLIGHT_RANGE_EV * shadows / 100.0
    highlight_ev = SHADOW_HIGHLIGHT_RANGE_EV * highlights / 100.0
    use_local = shadows != 0 or highlights != 0
    if use_local:
        radius = max(2, int(round(LOCAL_RADIUS_BASE_PX * float(resolution_scale))))
        base = _fast_guided_base(x1, radius)
    else:
        base = np.zeros((1, 1), dtype=np.float32)

    # 白: x2 に対する単調な傾き変更(最小傾き 0.5)。ローカル段(最小傾き 0.25)とは
    # 足し合わせず合成するので、組み合わせても階調が逆転しない。
    use_white = white_level != 0
    white_p = white_w = white_h = white_km1 = 1.0
    if use_white:
        if white_point is None:
            white_point = estimate_white_point(image32)
        white_w = _anchor_to_ev(float(white_point), midtone, shadow_ev, highlight_ev)
        white_p = max(white_w - WHITE_SPAN_EV, 0.5)
        width = white_w - white_p
        if width >= _MIN_BAND_WIDTH_EV:
            white_h = min(WHITE_KNEE_MAX_EV, width / 2.0)
            white_km1 = WHITE_K_RANGE * white_level / 100.0
        else:
            use_white = False

    use_black = black_level != 0
    s = black_level / 100.0
    black_kb = 1.0 - BLACK_LIFT_MAX * s if s > 0 else 1.0 + BLACK_CRUSH_MAX * (-s)

    return _kernel_apply(
        image32, x1, base, use_local, shadow_ev, highlight_ev,
        use_white, white_p, white_w, white_h, white_km1,
        use_black, black_kb,
    )
