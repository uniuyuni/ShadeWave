"""レンズ補正 (歪曲・倍率色収差・周辺減光) の式の参照実装 (倍精度)。

式は lensfun の公開ドキュメントのモデルの定義による。実行は lens_correction_metal.mm で、
ここは Metal の結果を確かめる基準 (式を変えるときは両方を直す)。

座標の正規化 (PanoTools / Hugin の慣習):
- 歪曲と倍率色収差は、較正に使ったセンサーの短辺の半分が r = 1。
- 周辺減光は、同じセンサーの対角の半分 (隅) が r = 1。
撮影したカメラのセンサーが違うときは、crop factor と縦横比で換算する。

補正後の画素 p から元の画像の画素 q を引く向き:
    u = (p * ns - center) / scale        (scale は歪曲補正の自動拡大)
    d = u * f(|u|)                       歪曲
    c = d * g(|d|)                       倍率色収差 (R と B)
    q = (c + center) / ns
周辺減光は元の画像の画素の明るさを 1 / (1 + k1 r^2 + k2 r^4 + k3 r^6) 倍して、負の値は 0 にする
(lensfun の float の画像と同じ。円周魚眼の隅のように分母が負になる所も 0 になる)。
"""
from dataclasses import dataclass

import numpy as np

# モデルの番号 (lensfun の列挙値と同じ)
DIST_NONE, DIST_POLY3, DIST_POLY5, DIST_PTLENS = 0, 1, 2, 3
TCA_NONE, TCA_LINEAR, TCA_POLY3 = 0, 1, 2


@dataclass(frozen=True)
class LensPlan:
    """1 枚の画像の寸法と撮影条件に対する補正の係数。"""
    width: int
    height: int
    ns: float           # 1 画素の正規化した長さ
    cx: float           # 画像の左上から光軸までの正規化した長さ
    cy: float
    scale: float        # 自動拡大の倍率 (歪曲補正を掛けるときだけ使う)
    vig_r2_scale: float     # 歪曲の r^2 を周辺減光の r^2 にする係数
    dist_model: int = DIST_NONE
    dist: tuple = (0.0, 0.0, 0.0)       # poly3: k1 / poly5: k1 k2 / ptlens: a b c
    tca_model: int = TCA_NONE
    tca: tuple = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)     # linear: kr kb / poly3: vr vb cr cb br bb
    has_vig: bool = False
    vig: tuple = (0.0, 0.0, 0.0)        # k1 k2 k3


def pixel_step(width, height, lens_crop, camera_crop, aspect_ratio):
    """1 画素の正規化した長さ。画素の中心どうしの対角 hypot(W-1, H-1) がカメラの対角に当たる。"""
    diagonal = np.hypot(max(width - 1, 1), max(height - 1, 1))
    return float(2.0 * (lens_crop / camera_crop) * np.hypot(aspect_ratio, 1.0) / diagonal)


def optical_center(width, height, ns, center_x, center_y):
    """光軸の位置。DB の中心のずれは、画像の短辺の半分を 1 とする。"""
    w, h = max(width - 1, 1), max(height - 1, 1)
    half_short = min(w, h) / 2.0
    return (float((w / 2.0 + center_x * half_short) * ns), float((h / 2.0 + center_y * half_short) * ns))


def distortion_factor(plan, r2):
    k = plan.dist
    if plan.dist_model == DIST_POLY3:
        return 1.0 - k[0] + k[0] * r2
    if plan.dist_model == DIST_POLY5:
        return 1.0 + k[0] * r2 + k[1] * r2 * r2
    if plan.dist_model == DIST_PTLENS:
        r = np.sqrt(r2)
        return k[0] * r2 * r + k[1] * r2 + k[2] * r + (1.0 - k[0] - k[1] - k[2])
    return np.ones_like(r2)


def tca_factor(plan, r2, channel):
    """channel 0 = R, 1 = G (基準なので 1), 2 = B。"""
    if plan.tca_model == TCA_NONE or channel == 1:
        return np.ones_like(r2)
    i = 0 if channel == 0 else 1
    t = plan.tca
    if plan.tca_model == TCA_LINEAR:
        return np.full_like(r2, t[i])
    return t[4 + i] * r2 + t[2 + i] * np.sqrt(r2) + t[i]


def source_coords(plan, x, y, *, subpixel=True, geometry=True):
    """補正後の画素 (x, y) が引く元の画像の画素。戻り値は (..., 3, 2) の倍精度。"""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    ux = x * plan.ns - plan.cx
    uy = y * plan.ns - plan.cy
    if geometry:
        ux, uy = ux / plan.scale, uy / plan.scale
        f = distortion_factor(plan, ux * ux + uy * uy)
        ux, uy = ux * f, uy * f
    out = np.empty(x.shape + (3, 2))
    r2 = ux * ux + uy * uy
    for ch in range(3):
        g = tca_factor(plan, r2, ch) if subpixel else 1.0
        out[..., ch, 0] = (ux * g + plan.cx) / plan.ns
        out[..., ch, 1] = (uy * g + plan.cy) / plan.ns
    return out


def vignetting_gain(plan, x, y):
    """元の画像の画素 (x, y) に掛ける周辺減光の補正の倍率 (負にはしない)。"""
    dx = np.asarray(x, np.float64) * plan.ns - plan.cx
    dy = np.asarray(y, np.float64) * plan.ns - plan.cy
    r2 = (dx * dx + dy * dy) * plan.vig_r2_scale
    k = plan.vig
    return np.maximum(1.0 / (1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))), 0.0)
