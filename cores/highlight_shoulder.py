"""出力段 (プレビュー表示 / SDR 書き出し) だけに掛ける、Lightroom 風のハイライト肩 (shoulder)。

編集パイプラインと EXR 書き出しは変えない。以前は出力側で単に 1.0 でクリップしていたため、
1.0 を超えた HDR の階調はすべて白べた塗りになっていた。ここでは線形光の輝度 Y に対する
スカラーのゲイン S(Y)/Y を RGB に掛ける (比率保存なので色相・彩度の比は崩れない)。
ゲインは画素ごとに 1 つのスカラー、後段の色変換は線形行列なので、作業空間 (線形 ProPhoto) で
先に掛けても表示/書き出し色空間で後から掛けても結果は同じ。

カーブ S(Y) (knee = k, 肩の「白」= Yw):
    Y <= k              : S = Y                                   (恒等, ビット一致)
    k < Y <= Yw         : S = k + (Y-k) * (1 + t^p)^(-1/p),  t = (Y-k)/a
    Y > Yw              : S = 1 + sl * (Y-Yw)                     (終端傾きの直線延長)
a は S(Yw) = 1 になるよう閉形式で決める。(1+t^p)^(-1/p) は t=0 で 1, 単調減少なので
S は k で C1 (傾き 1)、全域で狭義単調増加、Yw で C1 (直線の傾き sl = 終端傾き > 0)。
Yw を超えても S > 1 のまま増え続けるので、後段の色相保存 clip と過露光警告は
「肩の白をも超えた画素」だけで働く。
既定値 (knee 0.17EV, white 4.09EV, shape 1.2) は Lightroom の既定レンダリング
(tests/fixtures/lr_base_curve.npz) への最小二乗フィット。-7.5〜+3.5EV で最大誤差 約 0.012EV
(-6EV 以上なら 0.008EV 以下)。-8EV より暗い所の Lightroom の持ち上げ (toe) は対象外で、knee 以下は恒等。

Kivy 非依存。入力は線形 RGB float32 (H, W, 3)。値は HDR (>1) を保つ。
"""
import logging
import math

import numpy as np
from numba import njit, prange

import config
from threads import lock_numba

# ProPhoto RGB (D50) の RGB→XYZ の Y 行。作業空間はこの色空間の線形光。
LUMA_PROPHOTO = (0.2880402, 0.7118741, 0.0000857)
_LUMA_BY_SPACE = {'ProPhoto RGB': LUMA_PROPHOTO}

MIDDLE_GREY = 0.18

# フィットした既定値 (knee / white は 0.18 を基準にした EV)。
DEFAULT_KNEE_EV = 0.17
DEFAULT_WHITE_EV = 4.09
DEFAULT_SHAPE = 1.2

# カーブが単調かつ C1 で、S(Yw)=1 を満たし、肩の白より上でも傾きが float32 で潰れない範囲へ丸める。
#  knee: S(Yw)=1 には knee < 1 が必要で、knee が 1 に近いと肩の幅が狭く終端傾きが 0 に潰れる。
#  shape: 大きいほど角が立ち、終端傾きが小さくなる。
#  white: knee の 1EV 上かつ 1 より大きい値以上。終端傾きが SLOPE_MIN を下回るほど大きい値は
#         SLOPE_MIN になる所まで引き下げる (傾きが潰れると肩の白を超えた画素が 1.0 に張り付き、過露光警告も効かない)。
KNEE_EV_RANGE = (-1.0, 1.5)
WHITE_EV_MAX = 6.0
SHAPE_RANGE = (1.05, 3.0)
SLOPE_MIN = 0.01
_WHITE_MIN_ABOVE_ONE = 1.1

# NaN / inf の比較を壊さないよう、nnan / ninf は許可しない。
_FASTMATH = {"contract", "arcp", "reassoc", "nsz"}


def _finite_or(value, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _solve_shoulder(k, p, yw):
    """S(Yw) = 1 となる a と、そのときの終端傾きを閉形式で解く。"""
    # r = (1-k)/(Yw-k), c = (1-r^p)^(1/p), a = (1-k)/c
    r = (1.0 - k) / (yw - k)
    c = (1.0 - r ** p) ** (1.0 / p)
    a = (1.0 - k) / c
    xw = (yw - k) / a
    return a, (1.0 + xw ** p) ** (-1.0 - 1.0 / p)


def shoulder_params(knee_ev=DEFAULT_KNEE_EV, white_ev=DEFAULT_WHITE_EV, shape=DEFAULT_SHAPE):
    """カーブ定数 (k, a, p, yw, slope) を返す。ユーザー値は常に妥当な範囲へ丸める。"""
    knee_ev = min(max(_finite_or(knee_ev, DEFAULT_KNEE_EV), KNEE_EV_RANGE[0]), KNEE_EV_RANGE[1])
    p = min(max(_finite_or(shape, DEFAULT_SHAPE), SHAPE_RANGE[0]), SHAPE_RANGE[1])
    k = MIDDLE_GREY * 2.0 ** knee_ev
    white_ev = min(_finite_or(white_ev, DEFAULT_WHITE_EV), WHITE_EV_MAX)
    yw_min = max(2.0 * k, _WHITE_MIN_ABOVE_ONE)
    yw = max(MIDDLE_GREY * 2.0 ** white_ev, yw_min)
    a, slope = _solve_shoulder(k, p, yw)
    if slope < SLOPE_MIN and yw > yw_min:
        # 終端傾きは Yw について単調減少。SLOPE_MIN を保てる最大の Yw を二分法で探す。
        lo, hi = yw_min, yw
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _solve_shoulder(k, p, mid)[1] >= SLOPE_MIN:
                lo = mid
            else:
                hi = mid
        yw = lo
        a, slope = _solve_shoulder(k, p, yw)
    return k, a, p, yw, slope


# 肩の区間 (knee〜Yw) の補間表 w(Y) = (1 + t^p)^(-1/p) の分割数。画素ごとに pow を 2 回呼ぶと遅いので、
# 呼び出しごとに表を作って線形補間する (w は knee 付近で t^p の形、分割幅 1.5e-3 以下で誤差は 1e-6 以下)。
_LUT_SIZE = 2048


def shoulder_eval(y, params):
    """shoulder_params の戻り値 (k, a, p, yw, slope) から S(Y) を float64 で評価する。"""
    k, a, p, yw, slope = params
    y = np.asarray(y, dtype=np.float64)
    t = np.maximum(y - k, 0.0) / a
    mid = k + (y - k) * (1.0 + t ** p) ** (-1.0 / p)
    return np.where(y <= k, y, np.where(y <= yw, mid, 1.0 + slope * (y - yw)))


def shoulder_inverse(s, params):
    """S の逆関数 S^-1(s) を float64 で返す。定義域は s <= 1 (Y <= Yw の区間)。

    s' = S - k, d = Y - k とすると s' = d (1 + (d/a)^p)^(-1/p) より s'^-p = d^-p + a^-p なので
    d = (s'^-p - a^-p)^(-1/p)。k 以下は恒等。S は狭義単調なので逆関数は一意に決まる。
    """
    k, a, p, yw, slope = params
    s = np.asarray(s, dtype=np.float64)
    above = s > k
    ds = np.where(above, s - k, 1.0)   # k 以下は使わない値を入れて冪乗のオーバーフローを避ける
    inner = np.maximum(ds ** (-p) - a ** (-p), 1e-300)
    y = k + inner ** (-1.0 / p)
    # 数値誤差で S(Yw)=1 を超えないよう肩の白で止める (s <= 1 の範囲のみ使う)
    y = np.minimum(y, yw)
    return np.where(above, y, s)


def shoulder_curve(y, knee_ev=DEFAULT_KNEE_EV, white_ev=DEFAULT_WHITE_EV, shape=DEFAULT_SHAPE):
    """S(Y) を float64 で直接評価する参照実装 (補間表を使わない)。Y は線形光の輝度。"""
    return shoulder_eval(y, shoulder_params(knee_ev, white_ev, shape))


def _build_lut(k, a, p, yw):
    t = np.linspace(0.0, (yw - k) / a, _LUT_SIZE + 1)
    lut = (1.0 + t ** p) ** (-1.0 / p)
    # 補間の添字 +1 が配列の外へ出ないよう、末尾を 1 つ余分に持つ。
    return np.append(lut, lut[-1]).astype(np.float32)


@lock_numba
@njit(parallel=True, fastmath=_FASTMATH, cache=True)
def _shoulder_kernel(flat, out, lut, cr, cg, cb, k, yw, slope, lut_scale):
    # flat/out: (N, 3) float32, lut: float32。画素ごとの分岐はランダムな配置で予測が外れて遅いので、
    # 分岐せず全画素で同じ計算をし、Y <= k (NaN / inf を含む) の画素だけゲインを 1 にする。
    # 1.0 を掛けるので、その画素は入力とビット一致 (NaN は NaN のまま)。float32 のほうが速い。
    f32 = np.float32
    cr = f32(cr)
    cg = f32(cg)
    cb = f32(cb)
    k = f32(k)
    yw = f32(yw)
    slope = f32(slope)
    lut_scale = f32(lut_scale)
    y_limit = f32(3.0e38)
    one = f32(1.0)
    for i in prange(flat.shape[0]):
        r = flat[i, 0]
        g = flat[i, 1]
        b = flat[i, 2]
        y = cr * r + cg * g + cb * b
        # NaN は比較が False になり k へ寄る。inf は yw へ寄る。補間表の添字は常に有限で範囲内。
        yc = y if y > k else k
        ym = yc if yc < yw else yw
        u = (ym - k) * lut_scale
        j = int(u)
        w = lut[j] + (u - f32(j)) * (lut[j + 1] - lut[j])
        s = (one + slope * (yc - yw)) if yc > yw else k + (ym - k) * w
        gain = s / y if (y > k and y < y_limit) else one
        out[i, 0] = r * gain
        out[i, 1] = g * gain
        out[i, 2] = b * gain


def apply_highlight_shoulder(img, knee_ev=DEFAULT_KNEE_EV, white_ev=DEFAULT_WHITE_EV,
                             shape=DEFAULT_SHAPE, luma=LUMA_PROPHOTO):
    """ハイライト肩を掛けた新しい float32 配列を返す (入力は変更しない)。

    luma は入力色空間の線形 RGB→Y の係数。3ch 以外はコピーを返す。
    """
    img = np.asarray(img)
    if img.dtype != np.float32 or not img.flags['C_CONTIGUOUS']:
        img = np.ascontiguousarray(img, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        return img.copy()
    k, a, p, yw, slope = shoulder_params(knee_ev, white_ev, shape)
    lut = _build_lut(k, a, p, yw)
    out = np.empty_like(img)
    _shoulder_kernel(img.reshape(-1, 3), out.reshape(-1, 3), lut,
                     float(luma[0]), float(luma[1]), float(luma[2]),
                     k, yw, slope, _LUT_SIZE / (yw - k))
    return out


def highlight_shoulder_enabled():
    """config の highlight_shoulder (既定 True) を返す。

    config 未初期化 (ヘッドレスのテストなど) のときは従来どおり掛けないため False。
    """
    try:
        return bool(config.get_config('highlight_shoulder'))
    except Exception:
        return False


def _config_value(key, default):
    try:
        return config.get_config(key)
    except Exception:
        return default


def source_is_scene_referred(param):
    """読み込んだソースがシーン基準 (1.0 を超える HDR を持ちうる) かどうか。出力段の肩の対象かの判定。

    imageset が読み込み時に param['scene_referred'] を設定する (RAW フルデコード / 浮動小数点画像 = True、
    JPEG/PNG/8-16bit TIFF など整数画像と RAW の埋め込みプレビュー = False)。表示基準 (白 = 1.0) のソースに
    肩を掛けると白が灰色になる。キーが無い旧い param は rgb_or_raw == 'raw' (RAW のフルデコード) で判断する。
    """
    if not param:
        return False
    flag = param.get('scene_referred')
    if flag is None:
        return param.get('rgb_or_raw') == 'raw'
    return bool(flag)


def apply_highlight_shoulder_from_config(img, colourspace='ProPhoto RGB', scene_referred=False):
    """config が有効でシーン基準のソースなら肩を掛けた新しい配列、そうでなければ img そのものを返す。

    colourspace は img の線形光の色空間 (輝度係数を持つ ProPhoto RGB だけに掛ける。sRGB の埋め込みプレビューは対象外)。
    scene_referred は source_is_scene_referred(param) の結果。
    """
    if not scene_referred or not highlight_shoulder_enabled():
        return img
    luma = _LUMA_BY_SPACE.get(colourspace)
    if luma is None:
        return img
    try:
        return apply_highlight_shoulder(
            img,
            _config_value('highlight_shoulder_knee_ev', DEFAULT_KNEE_EV),
            _config_value('highlight_shoulder_white_ev', DEFAULT_WHITE_EV),
            _config_value('highlight_shoulder_shape', DEFAULT_SHAPE),
            luma,
        )
    except Exception:
        logging.warning("highlight shoulder failed; output without it", exc_info=True)
        return img


def shoulder_params_from_config():
    """config の肩の設定 (無ければ既定値) から shoulder_params を返す。順方向と同じ読み方。"""
    return shoulder_params(
        _config_value('highlight_shoulder_knee_ev', DEFAULT_KNEE_EV),
        _config_value('highlight_shoulder_white_ev', DEFAULT_WHITE_EV),
        _config_value('highlight_shoulder_shape', DEFAULT_SHAPE),
    )


def shoulder_active(scene_referred):
    """出力段で肩が掛かるか (シーン基準のソースで、設定が有効)。"""
    return bool(scene_referred) and highlight_shoulder_enabled()


@lock_numba
@njit(parallel=True, fastmath=_FASTMATH, cache=True)
def _inverse_shoulder_kernel(flat, out, cr, cg, cb, k, a, p, yw):
    # shoulder_inverse と同じ閉形式を画素ごとに解く。Y <= k (NaN を含む) はゲイン 1。
    ap = a ** (-p)
    y_cap = 1.0 - 1.0e-6
    for i in prange(flat.shape[0]):
        r = flat[i, 0]
        g = flat[i, 1]
        b = flat[i, 2]
        y = cr * r + cg * g + cb * b
        gain = 1.0
        if y > k:
            s = y if y < y_cap else y_cap
            inner = (s - k) ** (-p) - ap
            if inner < 1.0e-300:
                inner = 1.0e-300
            yx = k + inner ** (-1.0 / p)
            if yx > yw:
                yx = yw
            gain = yx / y
        out[i, 0] = r * gain
        out[i, 1] = g * gain
        out[i, 2] = b * gain


def apply_inverse_highlight_shoulder_from_config(img, colourspace='ProPhoto RGB', scene_referred=False):
    """肩を通すとちょうど img になる線形光 (肩の逆関数のスカラーゲインを掛けた新しい配列) を返す。

    判定は apply_highlight_shoulder_from_config と同じ (肩が無効・表示基準・輝度係数の無い色空間は img そのもの)。
    img の輝度は 1 未満 (紙の反射率) を想定し、1 - 1e-6 を超える分は 1 - 1e-6 の逆像で止める。
    """
    if not shoulder_active(scene_referred):
        return img
    luma = _LUMA_BY_SPACE.get(colourspace)
    if luma is None:
        return img
    img = np.asarray(img)
    if img.dtype != np.float32 or not img.flags['C_CONTIGUOUS']:
        img = np.ascontiguousarray(img, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        return img.copy()
    k, a, p, yw, _slope = shoulder_params_from_config()
    out = np.empty_like(img)
    _inverse_shoulder_kernel(img.reshape(-1, 3), out.reshape(-1, 3),
                             float(luma[0]), float(luma[1]), float(luma[2]), k, a, p, yw)
    return out
