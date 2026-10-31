"""カーブのコントロールポイントを、保存された版の軸から現在の軸へ移行する。

軸の変遷:
  3.13.0 未満 : x(と tonecurve 系は y)はリニア光。LUT は PCHIP(局所的・単調)
  3.13.x      : sRGB OETF 後の知覚値。白 = 1.0。LUT は PCHIP
  3.14.0 以降 : tonecurve 系は「画面に見える表示値」D(Y)=OETF(S(Y)) 軸の not-a-knot 3次スプライン
                grading 系は D 軸の PCHIP(重みがオーバーシュートしない)
                (S は出力段のハイライト肩。シーン基準のソースで肩が有効なときだけ。cores/curve_axis.py)
  vs 系(LumvsLum / LumvsSat)は 3.13.0 で x だけ知覚軸になり、その後は変えていない。
  Hue/Sat を index にするカーブ(HuevsHue/Lum/Sat, SatvsLum, SatvsSat)は一度も軸を変えていない。

古い版のデータを読むときに、旧処理で描かれた見た目になるよう新エンジンの点列を一度だけ作り直す
(旧カーブとの差が大きい所に点を足す refine)。保存し直せば現バージョンが付くので二重変換にならない。

  tonecurve / tonecurve_red / tonecurve_green / tonecurve_blue : 新エンジンの出力が旧出力に一致するよう再フィット
  grading1 / grading2                                         : 新エンジンの選択重みが旧重みに一致するよう再フィット
  LumvsLum / LumvsSat                                         : 3.13.0 未満のみ (OETF(x), y)(従来の変換)
再フィットの評価には、ソースの scene_referred(肩の有無)と現在の肩の設定を使う。
"""
import re

import numpy as np

import cores.core as core
import cores.curve_axis as curve_axis
import cores.highlight_shoulder as highlight_shoulder

# この版以降に保存したデータは表示軸(現行)。これより古い/版なしは変換対象
CURVE_AXIS_VERSION = "3.14.0"
# この版以降 3.14.0 未満は知覚軸(sRGB OETF, 白=1)の PCHIP。これより古い/版なしはリニア軸
PERCEPTUAL_AXIS_VERSION = "3.13.0"

# 保存データの軸モデル
MODEL_LINEAR = 'linear'
MODEL_PERCEPTUAL = 'perceptual'
MODEL_CURRENT = 'current'

# トーンカーブ(not-a-knot スプラインの表示軸)。x も y も表示値
TONE_KEYS = ('tonecurve', 'tonecurve_red', 'tonecurve_green', 'tonecurve_blue')
# グレーディングの選択カーブ(PCHIP の表示軸)。x が輝度、y は重み
GRADING_KEYS = ('grading1', 'grading2')
# x(輝度)だけが旧リニア光で、3.13.0 で知覚軸になった vs 系カーブ(その後は変更なし)
X_AXIS_KEYS = ('LumvsLum', 'LumvsSat')


def parse_version(version):
    """'3.12.0' のような版文字列を数値タプルにする。解釈できなければ (0,) (=最古扱い)。"""
    if not isinstance(version, str):
        return (0,)
    nums = []
    for part in version.strip().split('.'):
        m = re.match(r'\d+', part)
        if m is None:
            break
        nums.append(int(m.group(0)))
    return tuple(nums) if nums else (0,)


def needs_curve_migration(version):
    """version が CURVE_AXIS_VERSION より古い(または無い)ときだけ True。"""
    return parse_version(version) < parse_version(CURVE_AXIS_VERSION)


def source_model(version):
    """保存された版のカーブの軸モデル(MODEL_LINEAR / MODEL_PERCEPTUAL / MODEL_CURRENT)。"""
    v = parse_version(version)
    if v < parse_version(PERCEPTUAL_AXIS_VERSION):
        return MODEL_LINEAR
    if v < parse_version(CURVE_AXIS_VERSION):
        return MODEL_PERCEPTUAL
    return MODEL_CURRENT


def _oetf(v):
    return float(core.srgb_oetf(np.clip(float(v), 0.0, 1.0)))


# 追加点による近似の打ち切り条件。
#   tonecurve 系: 出力の最大誤差(EV)。floor 以下の暗さは誤差評価の対象外
#   x のみ変換するカーブ: 出力(重み/ゲインのパラメータ値)の最大絶対誤差
_REFINE_TOL_EV = 0.03
_REFINE_TOL_Y = 0.015
_REFINE_MAX_EXTRA = 8
_REFINE_LIN_FLOOR = 2.0 ** -8
_REFINE_GRID = 2049


def _refine_points(orig_points, new_points, convert_y):
    """変換後の点列が、旧カーブ(リニア軸のPCHIP)と同じ形になるよう点を足す。

    各点を (OETF(x), OETF(y)) へ移しただけでは、点の間の形は PCHIP がリニア軸で補間したものと
    食い違う(2点の直線や 3 点の S 字でも最大 0.5EV 以上ずれる)。旧カーブ上の最も外れた位置に
    点を足して、知覚軸で見た目が同じになるまで繰り返す。すでに十分近ければ点は増えない。
    """
    lut_axis = np.linspace(0.0, 1.0, 65536)
    lut_old = np.asarray(core.calc_point_list_to_lut(orig_points), dtype=np.float64)
    grid_u = np.linspace(0.0, 1.0, _REFINE_GRID)
    old_at = np.interp(core.srgb_eotf(grid_u), lut_axis, lut_old)
    if convert_y:
        target = core.srgb_oetf(np.clip(old_at, 0.0, 1.0))
        target_lin = np.clip(old_at, 0.0, 1.0)
    else:
        target = old_at

    points = [list(p) for p in new_points]
    for _ in range(_REFINE_MAX_EXTRA):
        lut_new = np.asarray(core.calc_point_list_to_lut(points), dtype=np.float64)
        new_at = np.interp(grid_u, lut_axis, lut_new)
        if convert_y:
            new_lin = core.srgb_eotf(np.clip(new_at, 0.0, 1.0))
            err = np.abs(np.log2((new_lin + _REFINE_LIN_FLOOR) / (target_lin + _REFINE_LIN_FLOOR)))
            tol = _REFINE_TOL_EV
        else:
            err = np.abs(new_at - target)
            tol = _REFINE_TOL_Y
        worst = int(np.argmax(err))
        if err[worst] <= tol:
            break
        u = float(grid_u[worst])
        if any(abs(p[0] - u) < 1e-4 for p in points):
            break
        points.append([u, float(target[worst])])
    points.sort(key=lambda p: p[0])
    return points


def migrate_point_list(point_list, convert_y, refine=True):
    """点列1本を変換して新しい list[list[float]] を返す。None・空・形式不正はそのまま返す。

    convert_y=True なら (OETF(x), OETF(y))、False なら (OETF(x), y)。
    refine=True なら旧カーブの形に近づくよう点を足す(足りていれば増えない)。
    """
    if point_list is None:
        return None
    try:
        pts = [(float(p[0]), float(p[1])) for p in point_list]
    except (TypeError, ValueError, IndexError):
        return point_list
    if not pts or not all(np.isfinite(v) for p in pts for v in p):
        return point_list
    converted = [[_oetf(x), _oetf(y) if convert_y else y] for x, y in pts]
    if refine and len(converted) >= 2:
        converted = _refine_points(pts, converted, convert_y)
    return converted


# ---- トーン / グレーディング: 旧処理の見た目を新エンジンの点列で再現する ----
_REFINE_MAX_EXTRA_NEW = 16
_REFINE_MIN_SPACING = 2e-3


def _valid_points(point_list):
    """(x, y) の float 組のリストにする。None・空・非有限・形式不正は None。"""
    if point_list is None:
        return None
    try:
        pts = [(float(p[0]), float(p[1])) for p in point_list]
    except (TypeError, ValueError, IndexError):
        return None
    if not pts or not all(np.isfinite(v) for p in pts for v in p):
        return None
    return pts


def _old_curve_fn(pts, model):
    """旧モデルのカーブを Y(線形光, float64 配列)→ 値 に写す関数を返す。

    LINEAR    : LUT(Y) を Y<=1 で引く。Y>1 は終端ゲイン(tone のみ意味がある)
    PERCEPTUAL: LUT(OETF(Y)) を Y<=1 で引く
    戻り値は (lut を引いた値, 終端値) の関数 g(Y) -> v。tone なら呼び出し側で出力に変換する。
    """
    lut = np.asarray(core.calc_point_list_to_lut(pts), dtype=np.float64)
    axis = np.linspace(0.0, 1.0, lut.shape[0])

    def at(y):
        y = np.asarray(y, dtype=np.float64)
        yc = np.clip(y, 0.0, 1.0)
        u = yc if model == MODEL_LINEAR else core.srgb_oetf(yc)
        return np.interp(u, axis, lut)

    return at, float(lut[-1])


def _tone_target(pts, model, axis):
    """トーンカーブの目標: 表示値 D → 新カーブの出力表示値 f*(D)(旧処理の出力を表示値で表したもの)。"""
    at, end = _old_curve_fn(pts, model)

    def old_output(y):
        v = at(y)
        if model == MODEL_PERCEPTUAL:
            v = core.srgb_eotf(v)
            gain = float(core.srgb_eotf(end))
        else:
            gain = end
        return np.where(y > 1.0, y * gain, v)

    def f_star(d):
        d = np.clip(np.asarray(d, dtype=np.float64), 0.0, 1.0)
        y = curve_axis.axis_inverse(core.srgb_eotf(d), axis)
        out = np.clip(curve_axis.axis_forward(old_output(y), axis), 0.0, 1.0)
        return np.clip(core.srgb_oetf(out), 0.0, 1.0)

    return f_star


def _x_to_display(x, model, axis):
    """旧モデルの x(リニア or 知覚)を表示軸 D へ。"""
    x = float(np.clip(x, 0.0, 1.0))
    y = x if model == MODEL_LINEAR else float(core.srgb_eotf(x))
    return float(curve_axis.display_value(np.float64(y), axis))


def _refine_new_points(points, target_fn, error_fn, tol, interpolation, grid_d):
    """点列 points(表示軸)を、新エンジンの曲線が target_fn に近づくまで点を足して直す。

    error_fn(新曲線の値, 目標値) -> 各格子点の誤差。最悪の位置(既存の点から離れた所)に
    目標値で点を足す。足りていればそのまま返す。
    """
    points = [list(p) for p in points]
    target = target_fn(grid_d)
    for _ in range(_REFINE_MAX_EXTRA_NEW):
        cur = core.eval_curve(points, grid_d, interpolation)
        err = error_fn(cur, target)
        xs = np.array([p[0] for p in points])
        err = np.where(np.min(np.abs(grid_d[:, None] - xs[None, :]), axis=1) < _REFINE_MIN_SPACING, 0.0, err)
        worst = int(np.argmax(err))
        if err[worst] <= tol:
            break
        points.append([float(grid_d[worst]), float(target[worst])])
    points.sort(key=lambda p: p[0])
    return points


def migrate_tone_points(point_list, model, axis):
    """旧(リニア軸 / 知覚軸)の PCHIP トーンカーブを、表示軸の not-a-knot スプラインの点列にする。

    新エンジン(curve_axis.build_tone_table)で適用したときの出力が旧処理の出力に近づくよう、
    各点を表示軸へ移し、外れの大きい所に点を足す。axis は curve_axis.axis_from_scene_referred の値。
    """
    pts = _valid_points(point_list)
    if pts is None or model == MODEL_CURRENT:
        return point_list
    f_star = _tone_target(pts, model, axis)
    xs = [_x_to_display(x, model, axis) for x, _ in pts]
    converted = [[d, float(f_star(d))] for d in xs]
    if len(converted) < 2:
        return converted
    grid = np.linspace(0.0, 1.0, _REFINE_GRID)

    def ev_error(cur, target):
        new_lin = curve_axis.axis_inverse(core.srgb_eotf(cur), axis)
        tgt_lin = curve_axis.axis_inverse(core.srgb_eotf(target), axis)
        return np.abs(np.log2((new_lin + _REFINE_LIN_FLOOR) / (tgt_lin + _REFINE_LIN_FLOOR)))

    return _refine_new_points(converted, f_star, ev_error, _REFINE_TOL_EV, core.CURVE_INTERP_SPLINE, grid)


def migrate_grading_points(point_list, model, axis):
    """旧の PCHIP 選択カーブを、表示軸 D(gray) の PCHIP の点列にする(y=重みはそのまま)。"""
    pts = _valid_points(point_list)
    if pts is None or model == MODEL_CURRENT:
        return point_list
    at, _ = _old_curve_fn(pts, model)

    def w_star(d):
        d = np.clip(np.asarray(d, dtype=np.float64), 0.0, 1.0)
        y = curve_axis.axis_inverse(core.srgb_eotf(d), axis)
        return np.clip(at(y), 0.0, 1.0)

    converted = [[_x_to_display(x, model, axis), y] for x, y in pts]
    if len(converted) < 2:
        return converted
    grid = np.linspace(0.0, 1.0, _REFINE_GRID)
    return _refine_new_points(converted, w_star, lambda cur, tgt: np.abs(cur - tgt),
                              _REFINE_TOL_Y, core.CURVE_INTERP_PCHIP, grid)


def migrate_param_dict(param, model=MODEL_LINEAR, scene_referred=None):
    """param(primary_param / Mask2 の effects_param)のカーブ点列を移行した浅いコピーを返す。

    model: 保存された版の軸モデル(source_model)。scene_referred: ソースがシーン基準か
    (None なら param の scene_referred / rgb_or_raw で判断)。入力は変更しない。
    対象キーが無い・None のときは変換しない。
    """
    if not isinstance(param, dict) or model == MODEL_CURRENT:
        return param
    if scene_referred is None:
        scene_referred = highlight_shoulder.source_is_scene_referred(param)
    axis = curve_axis.axis_from_scene_referred(bool(scene_referred))
    out = param
    for key in TONE_KEYS + GRADING_KEYS + X_AXIS_KEYS:
        if param.get(key) is None:
            continue
        if key in X_AXIS_KEYS:
            # vs 系は 3.13.0 で x だけ知覚軸になった。3.13.x のデータは変えない
            if model != MODEL_LINEAR:
                continue
            value = migrate_point_list(param[key], False)
        elif key in TONE_KEYS:
            value = migrate_tone_points(param[key], model, axis)
        else:
            value = migrate_grading_points(param[key], model, axis)
        if out is param:
            out = dict(param)
        out[key] = value
    return out


def _migrate_mask2_tree(mask_list, model, scene_referred):
    """Mask2 ツリー(コンポジットの mask_list を含む)の effects_param を再帰的に変換したコピー。"""
    if not isinstance(mask_list, (list, tuple)):
        return mask_list
    result = []
    for m in mask_list:
        if not isinstance(m, dict):
            result.append(m)
            continue
        m2 = dict(m)
        if isinstance(m.get('effects_param'), dict):
            m2['effects_param'] = migrate_param_dict(m['effects_param'], model, scene_referred)
        children = m.get('mask_list')
        if isinstance(children, (list, tuple)):
            new_children = []
            for item in children:
                # 子は (mask_dict, maskop) の組
                if isinstance(item, (list, tuple)) and len(item) >= 1 and isinstance(item[0], dict):
                    migrated = _migrate_mask2_tree([item[0]], model, scene_referred)[0]
                    new_children.append([migrated, *item[1:]])
                else:
                    new_children.append(item)
            m2['mask_list'] = new_children
        result.append(m2)
    return result


def migrate_serialized(ser, scene_referred=None):
    """params.serialize が作る dict を読むときに呼ぶ。古い版なら変換済みのコピーを返す。

    新しい版(CURVE_AXIS_VERSION 以上)ならそのまま同じ object を返す。入力は変更しないので、
    同じ dict を複数回読んでも二重変換にならない。返す dict には版を付け直す。
    scene_referred: 読み込み先のソースがシーン基準か。None なら primary_param の scene_referred /
    rgb_or_raw で判断する(保存データには通常入っていないので、呼び出し側が分かるなら渡すこと)。
    """
    if not isinstance(ser, dict) or not needs_curve_migration(ser.get('version')):
        return ser
    model = source_model(ser.get('version'))
    pp = ser.get('primary_param')
    if scene_referred is None:
        scene_referred = highlight_shoulder.source_is_scene_referred(pp if isinstance(pp, dict) else {})
    out = dict(ser)
    out['version'] = CURVE_AXIS_VERSION
    if isinstance(pp, dict):
        out['primary_param'] = migrate_param_dict(pp, model, scene_referred)
    if ser.get('mask2') is not None:
        out['mask2'] = _migrate_mask2_tree(ser['mask2'], model, scene_referred)
    return out
