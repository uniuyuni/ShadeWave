"""紙の模様の強さ (slope / tooth / mottle) を知覚の目標に合わせ直す。docs/painted-look-design.md の C-4b。

製品の cores/paper_print.render_paper_print で、中間灰色 (反射率 18%) を 0.05mm/画素・800x800 (40mm 四方) で刷り、
照明ムラ (画面全体の傾き) を除いて、試作 docs/paper-print-prototype.py の visibility (40cm) を測る。
Light 0 の目標で tooth と mottle を (比を保って)、Light 70 (旧 Light 100) の目標で slope を二分法で合わせる。
紙の凹凸のタイルや式を変えたら、これを実行して cores/paper_print.py の PAPERS と設計書 C-4 の表を書き換える。

使い方 (pixi 環境):
    pixi run python docs/paper-print-calibrate.py [紙の名前 ...]
"""
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cores import highlight_shoulder
from cores import paper_print

_spec = importlib.util.spec_from_file_location('paper_print_prototype', ROOT / 'docs' / 'paper-print-prototype.py')
prototype = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prototype)

MM_PER_PX = 0.05
SIZE = 800                     # 40mm 四方
PRINT_CM = 30.0
GREY = 0.18
LUMA = np.asarray(highlight_shoulder.LUMA_PROPHOTO, np.float64)

# prototype.VISIBILITY_TARGET のキーは試作の名前。製品の名前に直す
TARGET = {('Black' if name.startswith('Black') else name): v for name, v in prototype.VISIBILITY_TARGET.items()}


def printed_patch(spec, light):
    """中間灰色を Paper Tone 100・埃 0 で刷った 40mm 四方の紙の反射率 (輝度、照明ムラの平面を除く)。"""
    rgb = np.full((SIZE, SIZE, 3), GREY, np.float32)
    orig_long = PRINT_CM * 10.0 / MM_PER_PX          # 元画像 1 画素 = 0.05mm になる長辺
    out = paper_print.render_paper_print(rgb, spec, PRINT_CM, light, 100, 0, (0.0, 0.0, 1.0, orig_long),
                                         (0, 0, SIZE, SIZE), False)
    y = out.astype(np.float64) @ LUMA
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    design = np.stack([np.ones(y.size), xx.ravel(), yy.ravel()], axis=1)
    coef = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    return y - (design @ coef).reshape(y.shape) + y.mean()


def measure_visibility(spec, light, view_mm=400.0):
    """模様の見えやすさ (見え方の境目の何倍か)。light は UI の値 (0 / 70)。"""
    return prototype.visibility(printed_patch(spec, light), MM_PER_PX, view_mm=view_mm)


def _bisect(fn, target, lo, hi, iters=40):
    """fn が単調増加として fn(x) = target の x を二分法で探す。"""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def calibrate(name):
    base = dict(paper_print.PAPERS[name])
    t0, t100 = TARGET[name]
    tooth0, mottle0 = base['tooth'], base['mottle']
    if tooth0 == 0 and mottle0 == 0:
        tooth0 = 0.001                       # 両方 0 の紙は tooth だけで合わせる

    def at_light0(f):
        return measure_visibility(dict(base, tooth=tooth0 * f, mottle=mottle0 * f), 0)

    f = _bisect(at_light0, t0, 0.0, 50.0)
    base.update(tooth=tooth0 * f, mottle=mottle0 * f)

    def at_light100(slope):
        return measure_visibility(dict(base, slope=slope), 70)

    if at_light100(0.0) >= t100:
        base['slope'] = 0.0                  # tooth・mottle だけで目標を超える
    else:
        base['slope'] = _bisect(at_light100, t100, 0.0, 0.2)
    return base


if __name__ == '__main__':
    names = sys.argv[1:] or list(paper_print.PAPERS)
    for name in names:
        cal = calibrate(name)
        t0, t100 = TARGET[name]
        print(f"{name:11s} slope={cal['slope']:.5f} tooth={cal['tooth']:.5f} mottle={cal['mottle']:.5f}"
              f"  Light0 {measure_visibility(cal, 0):.2f} (目標 {t0})  Light70 {measure_visibility(cal, 70):.2f} (目標 {t100})",
              flush=True)
