"""Tone エフェクト(ハイライト/シャドウ/白レベル/黒レベル/中間調)のリファレンス実装。

すべての処理を「18% グレーを基準にした EV(露出段数)」の空間で行う。

    x = log2(n / 0.18),  n = 0.5 * Y + 0.5 * max(R, G, B)

各スライダーは x に EV として作用し、最後に RGB へ反映する。値が 1.0 を超える
HDR ハイライトも有効値として扱い、1.0 での特別扱いはしない。

処理の流れ:
    1. 中間調: 白点 W で正規化した ν = n/W にべき乗(ν^g)をかける。W 以上は恒等。
       極暗部は線形の toe で傾きを有限にし、黒は黒のまま。
    2. ローカル段: ガイデッドフィルタで得た「ならした明るさ」base に応じて、
       シャドウ/ハイライトを EV で加算する。base でゲインを決めるので、
       領域内の細かい質感(局所コントラスト)は崩れず、領域全体だけが動く。
    3. 白レベル / 4. 黒レベル: Lightroom の実測カーブ(tests/fixtures/
       lr_tone_measurements.npz)に合わせた、W 基準の「ガンマ空間の大域カーブ」。
       ガンマ符号化した u = (n/W)^(1/γ) の上で、それぞれ自分の端(白は W、黒は 0)で
       最も強く、反対の端へなめらかに減衰する。W 以上は白が定数 EV のずれ(HDR の
       階調差を保つ)、黒は恒等。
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
HIGHLIGHT_BAND_WIDTH_EV = 5.5        # ハイライト帯: -1.5EV で立ち上がり +4EV で最大
HIGHLIGHT_BAND_START_EV = 1.5
LOCAL_RADIUS_BASE_PX = 96.0          # resolution_scale=1 (4096px 基準) での半径
LOCAL_EPS_EV2 = 0.25                 # ガイデッドフィルタの eps (EV^2)
ANALYSIS_LONG_SIDE = 1024
WHITE_PERCENTILE = 99.5
RAMP_E = 0.2                         # _ramp の端の丸め幅

# 中間調: ν = n/W に ν^g (g = 2^(-0.5 * midtone/100)) をかける。
MIDTONE_GAMMA_EV = 0.5               # g = 2^(-MIDTONE_GAMMA_EV * s)
MIDTONE_KNEE_EV = 0.5                # W 付近で傾きを 1 に戻す膝の半幅
# 線形 toe を始める ν = 2^-MIDTONE_TOE_EV。深部の移動量(±100 で約 +1.3 / -1.9 EV)を
# 2EV 以内に収めるため、W の 5EV 下とした(10EV 下では ±100 で +2.4 / -3.6 EV に達する)。
MIDTONE_TOE_EV = 5.0
MIDTONE_TOE_R = 3.0                  # toe 補正項の減衰指数

# 白/黒レベルの実測フィット用定数。パラメータは Lightroom の実測
# (tests/fixtures/lr_tone_measurements.npz)に対する最小二乗フィットで、
# 実行時にフィクスチャは読まない。フィット条件は tests/test_tone_lr_match.py の docstring を参照。
# s = スライダー/100。節点の間は単調 PCHIP で補間する(s=0 は恒等)。
# 白: u' = u (1 + k φ(u)^p), φ = 飽和つき u(W 以上は φ(1) で一定=定数 EV のずれ)。
# 黒+: u' = u (1 + c (1-u)^q)。黒-: levels 式 u' = (u-b)/(1-b) + C1 の膝(半幅 w)。
WHITE_GAMMA = 2.2                    # u = (n/W)^(1/γ)
WHITE_SAT_U0 = 0.7                   # 白の効きが飽和し始める u(W の約 2.5EV 下)
WHITE_SAT_Q = 4.0                    # 飽和の鋭さ
WHITE_NODES = (-1.0, -0.5, 0.0, 0.5, 1.0)
WHITE_K = (-0.7050, -0.2943, 0.0, 1.0232, 3.9706)
WHITE_P = (1.8252, 1.4466, 2.0, 2.6987, 2.6015)

BLACK_GAMMA = 1.2                    # 黒レベルの u = (n/W)^(1/γ)
BLACK_LIFT_NODES = (0.0, 0.5, 1.0)
BLACK_LIFT_C = (0.0, 0.2939, 0.6784)
BLACK_LIFT_Q = (10.0, 10.4846, 12.4347)
BLACK_LIFT_FLOOR = 5e-5              # 真っ黒を持ち上げる toe(線形値)
BLACK_CRUSH_NODES = (-1.0, -0.5, 0.0)
BLACK_CRUSH_B = (0.0336, 0.0086, 0.0)    # 黒点 b(u 空間)
BLACK_CRUSH_W = (0.0114, 0.0020, 0.0)   # 膝の半幅 w(u 空間)

BLACK_TOE = 0.0005                   # これ未満の極暗部は色が信頼できない(無彩色加算の境界)

_NORM_FLOOR = 1e-8
_LN2 = math.log(2.0)

# --- EV の 1D ルックアップテーブル(LUT) ----------------------------------------
# 中間調・白・黒は x(EV) だけの点ごとの関数なので、W が決まる呼び出しごとに 1D テーブルへ
# 焼いておき、画素ごとには線形補間だけにする。テーブルは下の厳密なスカラー関数
# (_midtone_curve / _white_curve / _black_*_curve)をそのまま呼んで作る(式の二重管理をしない)。
# 一様 EV グリッド [LUT_X_MIN, LUT_X_MAX]、端の外は端の挙動で延長する。
LUT_X_MIN = -32.0
LUT_X_MAX = 16.0
LUT_SIZE = 8192
_LUT_STEP = (LUT_X_MAX - LUT_X_MIN) / (LUT_SIZE - 1)
_LUT_INV_STEP = 1.0 / _LUT_STEP
# 黒の潰し(-)は出力が 0 に落ちる縁で EV が -inf に発散し線形補間が効かない。
# 縁から上のこの幅(EV)までの画素は、LUT を使わず厳密な式で評価する(0 は厳密に 0)。
CRUSH_EXACT_BAND_EV = 0.15

# False にすると adjust_tone も厳密な画素ごとの式を使う(テスト・比較用)。
_USE_LUT = True

_EMPTY_LUT = np.zeros(2, dtype=np.float32)       # 未使用の LUT 引数(numba の型合わせ用)


def _pchip(xs, ys, x):
    """単調 PCHIP(Fritsch-Carlson)。節点外は端の値で止める。"""
    xs = [float(v) for v in xs]
    ys = [float(v) for v in ys]
    n = len(xs)
    x = min(max(float(x), xs[0]), xs[-1])
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    dl = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    for i in range(1, n - 1):
        if dl[i - 1] * dl[i] > 0:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / dl[i - 1] + w2 / dl[i])

    def edge(h0, h1, d0, d1):
        v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if v * d0 <= 0:
            return 0.0
        if d0 * d1 <= 0 and abs(v) > 3 * abs(d0):
            return 3 * d0
        return v

    if n == 2:
        m[0] = m[1] = dl[0]
    else:
        m[0] = edge(h[0], h[1], dl[0], dl[1])
        m[-1] = edge(h[-1], h[-2], dl[-1], dl[-2])
    i = 0
    while i < n - 2 and x > xs[i + 1]:
        i += 1
    t = (x - xs[i]) / h[i]
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
            + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1])


def _white_params(s):
    """白レベル s(-1..1) の (k, p)。"""
    return _pchip(WHITE_NODES, WHITE_K, s), _pchip(WHITE_NODES, WHITE_P, s)


def _black_lift_params(s):
    """黒レベル s(0..1) の持ち上げ (c, q)。"""
    return _pchip(BLACK_LIFT_NODES, BLACK_LIFT_C, s), _pchip(BLACK_LIFT_NODES, BLACK_LIFT_Q, s)


def _black_crush_params(s):
    """黒レベル s(-1..0) の潰し (b, w)。"""
    return _pchip(BLACK_CRUSH_NODES, BLACK_CRUSH_B, s), _pchip(BLACK_CRUSH_NODES, BLACK_CRUSH_W, s)


def _midtone_params(midtone):
    """中間調 (g, m, nu_t, corr)。toe の係数 m, corr は C1 接続の条件から決める。

    ν >= ν_t:  f = F(ν) - corr (ν_t/ν)^R     (F = 膝つきべき乗, ν_t 付近では ν^g)
    ν <  ν_t:  f = m ν                       (原点を通る線形)
    sRGB のように値と傾きを ν_t でつなぐが、sRGB の定数オフセット(W 以上の HDR まで
    ずらしてしまう)の代わりに、ν^-R で急速に消える補正項を使う。
    """
    g = 2.0 ** (-MIDTONE_GAMMA_EV * midtone / 100.0)
    nu_t = 2.0 ** (-MIDTONE_TOE_EV)
    f_t = nu_t ** g
    corr = (1.0 - g) * f_t / (1.0 + MIDTONE_TOE_R)
    m = (f_t - corr) / nu_t
    return g, m, nu_t, corr


@njit(fastmath=True, inline="always")
def _midtone_curve(n, white, g, m, nu_t, corr):
    """中間調: n を W 基準のべき乗で写す。W の 0.5EV 上(膝の終わり)から恒等。"""
    nu = n / white
    if nu < nu_t:
        return white * m * nu
    ex = math.log2(nu)
    exo = g * ex + (1.0 - g) * _knee_integral(ex, 0.0, MIDTONE_KNEE_EV)
    return white * (math.exp(exo * _LN2) - corr * (nu_t / nu) ** MIDTONE_TOE_R)


@njit(fastmath=True, inline="always")
def _white_curve(n, white, k, p):
    """白レベル: u = (n/W)^(1/γ) の上で u' = u (1 + k φ(u)^p)。W 以上は定数 EV のずれ。"""
    u = (n / white) ** (1.0 / WHITE_GAMMA)
    if u > 1.0:
        u = 1.0
    phi = u / (1.0 + (u / WHITE_SAT_U0) ** WHITE_SAT_Q) ** (1.0 / WHITE_SAT_Q)
    return n * (1.0 + k * phi ** p) ** WHITE_GAMMA


@njit(fastmath=True, inline="always")
def _black_lift_curve(n, white, c, q, floor):
    """黒レベル(+): u' = u (1 + c (1-u)^q)。floor は真っ黒を持ち上げる toe。"""
    u = ((n + floor) / white) ** (1.0 / BLACK_GAMMA)
    if u >= 1.0:
        return n
    return white * (u * (1.0 + c * (1.0 - u) ** q)) ** BLACK_GAMMA - floor


@njit(fastmath=True, inline="always")
def _black_crush_curve(n, white, b, w):
    """黒レベル(-): levels 式の黒点移動 u' = (u - b)/(1 - b)。b 付近は C1 の膝で 0 に落とす。"""
    u = (n / white) ** (1.0 / BLACK_GAMMA)
    if u >= 1.0:
        return n
    x = u - b
    if x <= -w:
        return 0.0
    if x < w:
        x = (x + w) * (x + w) / (4.0 * w)
    return white * (x / (1.0 - b)) ** BLACK_GAMMA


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
    シャドウ → ハイライトの順に直列でかける(ハイライトの帯はシャドウで動いた後の明るさで
    判定する)。2 つの帯は -1.5〜0EV で重なるので、足し合わせると +シャドウ と -ハイライトで
    傾きが負になり得る。直列なら各段の傾き(0.25 / 0.32 以上)の積が正なので順序が逆転しない。
    """
    w_sh = 1.0 - _ramp((b + SHADOW_BAND_WIDTH_EV) / SHADOW_BAND_WIDTH_EV)
    gs = shadow_ev * w_sh
    w_hi = _ramp((b + gs + HIGHLIGHT_BAND_START_EV) / HIGHLIGHT_BAND_WIDTH_EV)
    return gs + highlight_ev * w_hi


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_norm_ev(img, use_mid, white, g, m, nu_t, corr):
    """n = 0.5*Y + 0.5*max(RGB) から x0(元)と x1(中間調後)を作る。"""
    h, w, _c = img.shape
    x0 = np.empty((h, w), dtype=np.float32)
    x1 = np.empty((h, w), dtype=np.float32)
    inv_mid = 1.0 / MID_GREY
    for i in prange(h):
        for j in range(w):
            r = img[i, j, 0]
            g_ = img[i, j, 1]
            b = img[i, j, 2]
            y = 0.2126 * r + 0.7152 * g_ + 0.0722 * b
            mx = max(r, max(g_, b))
            n = 0.5 * y + 0.5 * mx
            if n < _NORM_FLOOR:
                n = _NORM_FLOOR
            x0[i, j] = math.log2(n * inv_mid)
            n1 = n
            if use_mid:
                n1 = _midtone_curve(n, white, g, m, nu_t, corr)
            if n1 < _NORM_FLOOR:
                n1 = _NORM_FLOOR
            x1[i, j] = math.log2(n1 * inv_mid)
    return x0, x1


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_apply(img, x1, base, use_local, shadow_ev, highlight_ev, white2,
                  use_white, white_k, white_p,
                  use_lift, lift_c, lift_q,
                  use_crush, crush_b, crush_w):
    """x1 → x2(ローカル段) → n3(白) → n4(黒) とし、RGB へ反映する。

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
    for i in prange(h):
        for j in range(w):
            x2 = x1[i, j]
            if use_local:
                x2 += _local_gain(base[i, j], shadow_ev, highlight_ev)
            n3 = MID_GREY * math.exp(x2 * _LN2)
            if use_white:
                n3 = _white_curve(n3, white2, white_k, white_p)
            n4 = n3
            if use_lift:
                n4 = _black_lift_curve(n3, white2, lift_c, lift_q, BLACK_LIFT_FLOOR)
            elif use_crush:
                n4 = _black_crush_curve(n3, white2, crush_b, crush_w)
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


@njit(fastmath=True, cache=True)
def _build_mid_lut(white, g, m, nu_t, corr):
    """中間調の EV ずれテーブル: x0 → (x1 - x0)。_kernel_norm_ev と同じ丸め(下限)を含む。"""
    tab = np.empty(LUT_SIZE, dtype=np.float32)
    x_floor = math.log2(_NORM_FLOOR / MID_GREY)
    for i in range(LUT_SIZE):
        x = max(LUT_X_MIN + i * _LUT_STEP, x_floor)    # 画素の x0 は下限より下に来ない
        n = MID_GREY * math.exp(x * _LN2)
        n1 = _midtone_curve(n, white, g, m, nu_t, corr)
        if n1 < _NORM_FLOOR:
            n1 = _NORM_FLOOR
        tab[i] = math.log2(n1 / MID_GREY) - x
    return tab


@njit(fastmath=True, cache=True)
def _build_white_lut(white, k, p):
    """白レベルの EV ずれテーブル: x2 → (x3 - x2)。"""
    tab = np.empty(LUT_SIZE, dtype=np.float32)
    for i in range(LUT_SIZE):
        x = LUT_X_MIN + i * _LUT_STEP
        n = MID_GREY * math.exp(x * _LN2)
        n3 = _white_curve(n, white, k, p)
        tab[i] = math.log2(max(n3, 1e-300) / MID_GREY) - x
    return tab


@njit(fastmath=True, cache=True)
def _build_black_lut(white, use_lift, lift_c, lift_q, crush_b, crush_w):
    """黒レベルの出力 EV テーブル: x3 → x4(ずれではなく出力 EV そのもの)。

    持ち上げは極暗部で出力が定数(床)に落ち着くため、下端の外は端の出力 EV で止め、
    上端の外は定数 EV のずれ(恒等)で延長する。出力が 0 になる点は -200 で埋める
    (潰しの縁は kernel 側が厳密式で処理するので、補間には使われない)。
    """
    tab = np.empty(LUT_SIZE, dtype=np.float32)
    for i in range(LUT_SIZE):
        x = LUT_X_MIN + i * _LUT_STEP
        n = MID_GREY * math.exp(x * _LN2)
        if use_lift:
            n4 = _black_lift_curve(n, white, lift_c, lift_q, BLACK_LIFT_FLOOR)
        else:
            n4 = _black_crush_curve(n, white, crush_b, crush_w)
        if n4 > 0.0:
            tab[i] = math.log2(n4 / MID_GREY)
        else:
            tab[i] = -200.0
    return tab


@njit(fastmath=True, inline="always")
def _lut_interp(tab, x):
    """テーブルの線形補間。グリッド外は端の値(位置を端へクランプ)。分岐なしで書いてある。"""
    t = min(max((x - LUT_X_MIN) * _LUT_INV_STEP, 0.0), LUT_SIZE - 1.0)
    i = min(int(t), LUT_SIZE - 2)
    a = tab[i]
    return a + (t - i) * (tab[i + 1] - a)


@njit(fastmath=True, inline="always")
def _lut_delta(tab, x):
    """EV ずれテーブル。グリッド外は端のずれで止める(定数 EV のずれ)。"""
    return _lut_interp(tab, x)


@njit(fastmath=True, inline="always")
def _lut_black(tab, x):
    """黒テーブル(出力 EV)。下端の外は定数、上端の外は定数 EV のずれ(x に従って進む)。"""
    return _lut_interp(tab, x) + max(x - LUT_X_MAX, 0.0)


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_lut_norm(img, use_mid, mid_tab):
    """LUT 版: n = 0.5*Y + 0.5*max(RGB) → x1(中間調後の EV)。ガイデッドフィルタの入力用。"""
    h, w, _c = img.shape
    x1 = np.empty((h, w), dtype=np.float32)
    inv_mid = 1.0 / MID_GREY
    for i in prange(h):
        for j in range(w):
            r = img[i, j, 0]
            g_ = img[i, j, 1]
            b = img[i, j, 2]
            n = 0.5 * (0.2126 * r + 0.7152 * g_ + 0.0722 * b) + 0.5 * max(r, max(g_, b))
            if n < _NORM_FLOOR:
                n = _NORM_FLOOR
            x = math.log2(n * inv_mid)
            if use_mid:
                x += _lut_delta(mid_tab, x)
            x1[i, j] = x
    return x1


@lock_numba
@njit(parallel=True, fastmath=True, cache=True)
def _kernel_lut_apply(img, x1a, base, use_local, shadow_ev, highlight_ev,
                      use_white, white_tab, use_black, black_tab,
                      use_crush, x_fb, white2, crush_b, crush_w):
    """LUT 版の全工程(_kernel_apply と同じ意味)。x1 は _kernel_lut_norm の結果。

    x1 → x2(ローカル段) → x3(白 LUT) → x4(黒 LUT) を EV のまま進め、最後に exp2 して比を掛ける。
    黒の潰しで縁に近い画素(x3 < x_fb)だけは厳密な式で評価する。
    (norm と apply を 1 パスにまとめると log2 と exp が同じループに入って逆に遅くなるため、分けてある。)
    """
    h, w, c = img.shape
    res = np.empty_like(img)
    tau = BLACK_TOE
    for i in prange(h):
        for j in range(w):
            r0 = img[i, j, 0]
            g0 = img[i, j, 1]
            b0 = img[i, j, 2]
            n0 = 0.5 * (0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0) + 0.5 * max(r0, max(g0, b0))
            if n0 < _NORM_FLOOR:
                n0 = _NORM_FLOOR
            x2 = x1a[i, j]
            if use_local:
                x2 += _local_gain(base[i, j], shadow_ev, highlight_ev)
            x3 = x2
            if use_white:
                x3 += _lut_delta(white_tab, x2)
            if use_black:
                if use_crush and x3 < x_fb:
                    n4 = _black_crush_curve(MID_GREY * math.exp(x3 * _LN2), white2, crush_b, crush_w)
                else:
                    n4 = MID_GREY * math.exp(_lut_black(black_tab, x3) * _LN2)
            else:
                n4 = MID_GREY * math.exp(x3 * _LN2)
            if n4 < 0.0:
                n4 = 0.0
            # 無彩色の加算は「黒レベルで持ち上げた分」かつ極暗部(n0 < TAU)に限る(_kernel_apply と同じ)。
            m = n4 / n0
            r = 0.0
            if use_black and n0 < tau:
                n3 = MID_GREY * math.exp(x3 * _LN2)
                if n4 > n3:
                    m = n3 / n0
                    r = n4 - n3
            for k in range(c):
                res[i, j, k] = img[i, j, k] * m + r
    return res


@njit(cache=True)
def _area_weights(src, dst):
    """cv2.resize(INTER_AREA) の 1 軸ぶんの重み。dst 画素 d は src の [d*scale, (d+1)*scale) の平均。

    OpenCV の一般ケース(縮小率が整数でない場合を含む)と同じく、端の画素は重なった割合で
    重みを付け、重なりが 1e-3 以下の端は捨てる。戻り値は (先頭 src 画素, 重みの配列)。
    """
    scale = src / dst
    k = int(math.ceil(scale)) + 2
    first = np.zeros(dst, dtype=np.int64)
    wts = np.zeros((dst, k), dtype=np.float32)
    for d in range(dst):
        fs1 = d * scale
        fs2 = fs1 + scale
        s1 = int(math.ceil(fs1))
        s2 = int(math.floor(fs2))
        cell = min(scale, src - fs1)
        cnt = 0
        if s1 - fs1 > 1e-3:
            first[d] = s1 - 1
            wts[d, cnt] = (s1 - fs1) / cell
            cnt += 1
        else:
            first[d] = s1
        for t in range(s1, s2):
            if t < src and cnt < k:
                wts[d, cnt] = 1.0 / cell
                cnt += 1
        if fs2 - s2 > 1e-3 and s2 < src and cnt < k:
            wts[d, cnt] = min(min(fs2 - s2, 1.0), cell) / cell
    return first, wts


@njit(parallel=True, fastmath=True, cache=True)
def _area_downsample(x, ws, hs):
    """cv2.resize(x, (ws, hs), INTER_AREA) 相当(float32 の 2D)。cv2 の一般ケースは遅いので自前で並列化。"""
    h, w = x.shape
    fx, wx = _area_weights(w, ws)
    fy, wy = _area_weights(h, hs)
    kx = wx.shape[1]
    ky = wy.shape[1]
    tmp = np.empty((h, ws), dtype=np.float32)
    for i in prange(h):
        for d in range(ws):
            acc = 0.0
            f0 = fx[d]
            for t in range(kx):
                if f0 + t < w:
                    acc += wx[d, t] * x[i, f0 + t]
            tmp[i, d] = acc
    out = np.empty((hs, ws), dtype=np.float32)
    for d in prange(hs):
        f0 = fy[d]
        for j in range(ws):
            acc = 0.0
            for t in range(ky):
                if f0 + t < h:
                    acc += wy[d, t] * tmp[f0 + t, j]
            out[d, j] = acc
    return out


@njit(cache=True)
def _linear_axis(src, dst):
    """cv2.resize(INTER_LINEAR) の 1 軸ぶん: 各 dst 画素の src 位置 i0 と小数部 f(i0+1 は端でクランプ)。"""
    i0 = np.empty(dst, dtype=np.int64)
    fr = np.empty(dst, dtype=np.float32)
    scale = src / dst
    for d in range(dst):
        f = (d + 0.5) * scale - 0.5
        s0 = int(math.floor(f))
        f -= s0
        if s0 < 0:
            f = 0.0
            s0 = 0
        elif s0 >= src - 1:
            f = 0.0
            s0 = src - 1
        i0[d] = s0
        fr[d] = f
    return i0, fr


@njit(parallel=True, fastmath=True, cache=True)
def _guided_upsample_apply(x, ab):
    """ab[..., 0], ab[..., 1](ガイデッドフィルタの a, b の平均、小さい画像)を双線形で x の大きさへ広げ、
    a * x + b を作る。cv2.resize(INTER_LINEAR) 2 回 + 掛け算・足し算の置き換え(中間画像を作らない)。"""
    h, w = x.shape
    hs, ws = ab.shape[:2]
    x0, fx = _linear_axis(ws, w)
    y0, fy = _linear_axis(hs, h)
    out = np.empty((h, w), dtype=np.float32)
    for i in prange(h):
        ya = y0[i]
        yb = min(ya + 1, hs - 1)
        v = fy[i]
        for j in range(w):
            xa = x0[j]
            xb = min(xa + 1, ws - 1)
            u = fx[j]
            a = ((ab[ya, xa, 0] * (1.0 - u) + ab[ya, xb, 0] * u) * (1.0 - v)
                 + (ab[yb, xa, 0] * (1.0 - u) + ab[yb, xb, 0] * u) * v)
            b = ((ab[ya, xa, 1] * (1.0 - u) + ab[ya, xb, 1] * u) * (1.0 - v)
                 + (ab[yb, xa, 1] * (1.0 - u) + ab[yb, xb, 1] * u) * v)
            out[i, j] = a * x[i, j] + b
    return out


def _fast_guided_base(x, radius):
    """x 自身をガイドにした高速ガイデッドフィルタ(エッジ保存平滑)。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    h, w = x.shape
    s = max(1, int(radius) // 8)
    if s > 1:
        small = _area_downsample(x, max(1, w // s), max(1, h // s))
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
        return _guided_upsample_apply(x, np.ascontiguousarray(np.stack((mean_a, mean_b), axis=-1)))
    return (mean_a * x + mean_b).astype(np.float32, copy=False)


@njit(parallel=True, fastmath=False, cache=True)
def _norm_plane(src):
    """n = 0.5*Y + 0.5*max(RGB)(float32 の (h, w))と、有限でない画素の数を返す。"""
    h, w, _c = src.shape
    n = np.empty((h, w), dtype=np.float32)
    bad = np.zeros(h, dtype=np.int64)
    for i in prange(h):
        cnt = 0
        for j in range(w):
            r = src[i, j, 0]
            g = src[i, j, 1]
            b = src[i, j, 2]
            v = np.float32(0.5 * (0.2126 * r + 0.7152 * g + 0.0722 * b) + 0.5 * max(r, max(g, b)))
            if not (np.isfinite(r) and np.isfinite(g) and np.isfinite(b) and np.isfinite(v)):
                v = np.float32(np.nan)      # numpy の np.max と同様、非有限の画素は n も非有限にする
                cnt += 1
            n[i, j] = v
        bad[i] = cnt
    return n, bad.sum()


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
        n, bad = _norm_plane(src)
        if bad:
            n = n[np.isfinite(n)]
    else:
        n = src[..., 0]
        n = n[np.isfinite(n)]
    white = float(np.percentile(n, WHITE_PERCENTILE)) if n.size else MID_GREY * 2.0 ** 1.5
    white = min(max(white, MID_GREY * 2.0 ** 1.5), MID_GREY * 2.0 ** 8)
    return float(white)


def _anchor_to_ev(value, mid_params, shadow_ev, highlight_ev):
    """線形の白点を、画素と同じ大域カーブ(中間調+ローカル段)で写した EV。"""
    if mid_params is None:
        n1 = float(value)
    else:
        white, g, m, nu_t, corr = mid_params
        n1 = float(_midtone_curve(float(value), white, g, m, nu_t, corr))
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
    return _adjust_tone_impl(img, highlights, shadows, midtone, white_level, black_level,
                             resolution_scale, white_point, _USE_LUT)


def _adjust_tone_exact(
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
    """LUT を使わず、画素ごとに厳密な式で評価する(テストで LUT 版と比べるための経路)。"""
    return _adjust_tone_impl(img, highlights, shadows, midtone, white_level, black_level,
                             resolution_scale, white_point, False)


def _adjust_tone_impl(img, highlights, shadows, midtone, white_level, black_level,
                      resolution_scale, white_point, use_lut):
    image32 = np.ascontiguousarray(img, dtype=np.float32)
    highlights = float(highlights)
    shadows = float(shadows)
    midtone = float(midtone)
    white_level = float(white_level)
    black_level = float(black_level)
    if highlights == 0 and shadows == 0 and midtone == 0 and white_level == 0 and black_level == 0:
        return image32.copy()

    # 中間調・白・黒は白点 W 基準。呼び出し側から渡されなければ画像から推定する。
    use_mid = midtone != 0
    use_white = white_level != 0
    use_black = black_level != 0
    if use_mid or use_white or use_black:
        if white_point is None:
            white_point = estimate_white_point(image32)
        white_point = float(white_point)
    else:
        white_point = 1.0

    g, m, nu_t, corr = _midtone_params(midtone)
    shadow_ev = SHADOW_HIGHLIGHT_RANGE_EV * shadows / 100.0
    highlight_ev = SHADOW_HIGHLIGHT_RANGE_EV * highlights / 100.0
    use_local = shadows != 0 or highlights != 0

    if use_lut:
        # 中間調 LUT(x0 → x1 のずれ)。x1 はガイデッドフィルタの入力にもなる。
        mid_tab = _build_mid_lut(white_point, g, m, nu_t, corr) if use_mid else _EMPTY_LUT
        x1 = _kernel_lut_norm(image32, use_mid, mid_tab)
    else:
        _x0, x1 = _kernel_norm_ev(image32, use_mid, white_point, g, m, nu_t, corr)

    if use_local:
        radius = max(2, int(round(LOCAL_RADIUS_BASE_PX * float(resolution_scale))))
        base = _fast_guided_base(x1, radius)
    else:
        base = np.zeros((1, 1), dtype=np.float32)

    # 白/黒が基準にする W は、中間調とローカル段を経た後の位置(画素と同じ大域カーブで写す)。
    white2 = white_point
    if use_white or use_black:
        mid_params = (white_point, g, m, nu_t, corr) if use_mid else None
        white2 = MID_GREY * 2.0 ** _anchor_to_ev(white_point, mid_params, shadow_ev, highlight_ev)

    # 各段は単調な傾き変更なので、合成しても階調は逆転しない(最小傾き 0.25 を単調性テストで確認)。
    white_k = white_p = 0.0
    if use_white:
        white_k, white_p = _white_params(white_level / 100.0)
    s = black_level / 100.0
    use_lift = s > 0
    use_crush = s < 0
    lift_c = lift_q = crush_b = crush_w = 0.0
    if use_lift:
        lift_c, lift_q = _black_lift_params(s)
    elif use_crush:
        crush_b, crush_w = _black_crush_params(s)

    if not use_lut:
        return _kernel_apply(
            image32, x1, base, use_local, shadow_ev, highlight_ev, white2,
            use_white, white_k, white_p,
            use_lift, lift_c, lift_q,
            use_crush, crush_b, crush_w,
        )

    white_tab = _build_white_lut(white2, white_k, white_p) if use_white else _EMPTY_LUT
    black_tab = _EMPTY_LUT
    x_fb = -np.inf
    if use_black:
        black_tab = _build_black_lut(white2, use_lift, lift_c, lift_q, crush_b, crush_w)
        if use_crush and crush_b - crush_w > 0.0:
            # 出力が厳密に 0 になる縁(u = b - w)。この少し上までを厳密式で処理する。
            x_c = math.log2(white2 * (crush_b - crush_w) ** BLACK_GAMMA / MID_GREY)
            x_fb = x_c + CRUSH_EXACT_BAND_EV
    return _kernel_lut_apply(
        image32, x1, base, use_local, shadow_ev, highlight_ev,
        use_white, white_tab, use_black, black_tab,
        use_crush, x_fb, white2, crush_b, crush_w,
    )
