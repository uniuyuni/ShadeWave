"""トーンカーブ / グレーディング選択カーブの軸を「ユーザーが画面で見ている表示値」にする。

カーブの x(入力)/ y(出力)は表示値 D で置く:
    D(Y) = sRGB_OETF(S(Y))
S は出力段(プレビュー表示 / SDR 書き出し)のハイライト肩 (cores/highlight_shoulder.py) の輝度写像。
肩が掛かるのはシーン基準のソース(RAW など)で肩が有効なときだけで、そのとき線形光 Y が
肩の白 Yw 付近 (既定で約 3.07) までが表示の 0..1 に入る。肩が掛からないとき(表示基準のソース / 肩 OFF)は
S(Y) = min(Y, 1) で、D は sRGB OETF そのもの(3.13.x の知覚軸と同じ)。
こうすると「画面で見える明るさの位置に点を置けば、その画素がその位置に動く」が RAW でも成り立つ。

トーンカーブ f (D→D, not-a-knot 境界の3次スプライン)の合成写像:
    Y <= Yw : out = S^-1( sRGB_EOTF( f(D(Y)) ) )
    Y >  Yw : out = Y * S^-1(EOTF(f(1))) / Yw          (終端ゲインで伸ばす。Yw で連続、HDR を保つ)
    Y <= 0  : out = Y + S^-1(EOTF(f(0)))                (0 で連続)
これを log2(Y) の1次元表(core.AXIS_TABLE_SIZE 点, -24..+16 EV)にして、融合カーネルで引く。
肩 S の逆関数は閉形式で求める(highlight_shoulder.shoulder_inverse)。

グレーディング選択カーブ(PCHIP)は、重み = clip(PCHIP(D(gray)), 0, 1) を同じ表の形で持つ。

Kivy 非依存。
"""
import numpy as np

from cores import core
from cores import highlight_shoulder as hs

# 表の下限ゲインを 0 にしない(log2 を取るため)。出力が 0 になる領域は事実上 0 と同じ
_GAIN_FLOOR = 2.0 ** -60


def axis_from_scene_referred(scene_referred):
    """肩の軸パラメータを返す。肩が掛からない(表示基準 / 肩 OFF)なら None。

    None 以外は hs.shoulder_params の (k, a, p, yw, slope)。config の肩設定を使うので、
    設定変更もこの値の変化として現れる(エフェクトのハッシュに含めること)。
    """
    if not scene_referred or not hs.highlight_shoulder_enabled():
        return None
    return hs.shoulder_params(
        hs._config_value('highlight_shoulder_knee_ev', hs.DEFAULT_KNEE_EV),
        hs._config_value('highlight_shoulder_white_ev', hs.DEFAULT_WHITE_EV),
        hs._config_value('highlight_shoulder_shape', hs.DEFAULT_SHAPE),
    )


def axis_from_param(param, efconfig=None):
    """param(と efconfig)から軸を決める。

    マスクレイヤーの param はソース情報を持たないので、pipeline が efconfig.scene_referred
    (primary_param から)を渡す。無ければ param 自身の scene_referred / rgb_or_raw で判断する。
    """
    flag = getattr(efconfig, 'scene_referred', None) if efconfig is not None else None
    if flag is None:
        flag = hs.source_is_scene_referred(param)
    return axis_from_scene_referred(bool(flag))


def axis_white(axis):
    """表示 1.0 に対応する線形光の輝度 Yw(肩なしは 1.0)。"""
    return 1.0 if axis is None else float(axis[3])


def axis_forward(y, axis):
    """S(Y)(float64)。肩なしは min(Y, 1) ではなく Y のまま(呼び出し側で [0,1] に切る)。"""
    y = np.asarray(y, dtype=np.float64)
    return y if axis is None else hs.shoulder_eval(y, axis)


def axis_inverse(s, axis):
    """S^-1(s)(s は 0..1)。肩なしは恒等。"""
    s = np.asarray(s, dtype=np.float64)
    return s if axis is None else hs.shoulder_inverse(s, axis)


def display_value(y, axis):
    """線形光の輝度 Y → 表示値 D = sRGB_OETF(clip(S(Y), 0, 1))。Y<=0 は 0、Yw 以上は 1。"""
    s = np.clip(axis_forward(y, axis), 0.0, 1.0)
    return core.srgb_oetf(s)


def axis_key(axis):
    """エフェクトのハッシュ用。軸が変われば値も変わる(丸めて浮動小数の揺れを避ける)。"""
    if axis is None:
        return None
    return tuple(round(float(v), 9) for v in axis)


def build_tone_table(point_list, axis):
    """トーンカーブ(not-a-knot スプライン, 表示軸)から core.apply_tone_table 用の表を作る。

    長さ core.AXIS_TABLE_SIZE + 1 の float32。前半が log2(out/Y)、末尾が Y<=下限に足す量 S^-1(EOTF(f(0)))。
    """
    _, y = core.axis_table_grid()
    yw = axis_white(axis)

    f0 = float(core.eval_curve(point_list, 0.0, core.CURVE_INTERP_SPLINE))
    f1 = float(core.eval_curve(point_list, 1.0, core.CURVE_INTERP_SPLINE))
    off = float(axis_inverse(core.srgb_eotf(f0), axis))
    end_gain = float(axis_inverse(core.srgb_eotf(f1), axis)) / yw

    d = display_value(y, axis)
    v = core.eval_curve(point_list, d, core.CURVE_INTERP_SPLINE)
    out = axis_inverse(core.srgb_eotf(v), axis)
    gain = np.where(y <= yw, out / y, end_gain)
    log_gain = np.log2(np.maximum(gain, _GAIN_FLOOR))

    table = np.empty(core.AXIS_TABLE_SIZE + 1, dtype=np.float32)
    table[:-1] = log_gain
    table[-1] = off
    return table


def build_weight_table(point_list, axis):
    """グレーディングの選択重み表: clip(PCHIP(D(gray)), 0, 1) を log2(gray) 上に並べた float32。

    gray が Yw 以上なら x=1、0 以下なら x=0 の値。core.apply_grading_fused が引く。
    """
    _, y = core.axis_table_grid()
    d = display_value(y, axis)
    w = core.eval_curve(point_list, d, core.CURVE_INTERP_PCHIP)
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def sample_weight_table(gray, table):
    """build_weight_table の表を gray(線形光の輝度)で引く(numpy 参照実装・テスト用)。

    gray<=0 は表の先頭、NaN は NaN、下限未満は先頭、上限以上は末尾。
    """
    gray = np.asarray(gray, dtype=np.float64)
    log2y = np.log2(np.maximum(gray, core._AX_YMIN))
    pos = (log2y - core.AXIS_LOG2_MIN) * core._AX_SCALE
    out = np.interp(pos, np.arange(core.AXIS_TABLE_SIZE), np.asarray(table, dtype=np.float64))
    return np.where(np.isnan(gray), np.nan, out).astype(np.float32)
