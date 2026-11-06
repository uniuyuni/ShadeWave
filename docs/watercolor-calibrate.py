"""水彩の紙の粒と面の中の濃淡の強さ (PIGMENT_GRAIN / PIGMENT_WASH) を知覚の目標に合わせ直す。docs/painted-look-design.md の W-10-4。

平らな中間灰色 (sRGB 0.46) を長辺 30cm (長辺 1932 画素) に描いた想定で、試作 docs/paper-print-prototype.py の visibility (40cm) を、
照明の傾きの代わりに最小二乗の平面を除いて測る。粒と濃淡を (比を保って) 掛ける倍率を二分法で探し、40cm の見えやすさを 17 に合わせる。
ノイズの作り方や式を変えたら、これを実行して cores/watercolor.py の PIGMENT_GRAIN / PIGMENT_WASH を書き換える。

使い方 (pixi 環境): pixi run python docs/watercolor-calibrate.py
"""
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cores import highlight_shoulder
from cores import watercolor

_spec = importlib.util.spec_from_file_location('paper_print_prototype', ROOT / 'docs' / 'paper-print-prototype.py')
prototype = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prototype)

LONG_PX = 1932
SHORT_PX = 1288
PRINT_MM = 300.0
GREY_SRGB = 0.46
TARGET = 17.0
LUMA = np.asarray(highlight_shoulder.LUMA_PROPHOTO, np.float64)


def measure(scale, view_mm=400.0, stable=None):
    """粒と濃淡を scale 倍にしたときの、平らな中間灰色の見えやすさ (見え方の境目の何倍か)。"""
    grey = np.float32(((GREY_SRGB + 0.055) / 1.055) ** 2.4)
    d = np.full((SHORT_PX, LONG_PX, 3), grey, np.float32)
    grid = watercolor.grid_from_coords(SHORT_PX, LONG_PX, (0.0, 0.0, 1.0, float(LONG_PX)))
    stable = stable or watercolor.build_stable(d, grid, 50, None)
    view = watercolor.make_view(stable, d, grid, gran=watercolor.PIGMENT_GRAIN * scale, wash=watercolor.PIGMENT_WASH * scale)
    y = watercolor.compose(view, 0.0).astype(np.float64) @ LUMA
    yy, xx = np.mgrid[0:SHORT_PX, 0:LONG_PX]
    design = np.stack([np.ones(y.size), xx.ravel(), yy.ravel()], axis=1)
    coef = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    y = y - (design @ coef).reshape(y.shape) + y.mean()
    return prototype.visibility(y, PRINT_MM / LONG_PX, view_mm=view_mm)


if __name__ == "__main__":
    lo, hi = 0.0, 4.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if measure(mid) < TARGET:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    print(f"倍率 {k:.4f}: PIGMENT_GRAIN = {watercolor.PIGMENT_GRAIN * k:.4f}, PIGMENT_WASH = {watercolor.PIGMENT_WASH * k:.4f} "
          f"(40cm {measure(k):.2f}、1m {measure(k, 1000.0):.2f})")
