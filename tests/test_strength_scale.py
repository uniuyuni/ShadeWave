"""水彩 Shapes と紙プリント Light の目盛り変更 (旧 100 = 新 70、70〜100 はさらに強い) のゴールテスト。

新しい目盛りの出力が以前の目盛りの出力と一致すること (旧実装の出力は git HEAD~ 相当の実装から取った値を固定)、
新しい 100 が約束どおりの強さになることを確かめる。
"""
import importlib.util
import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

try:
    from cores import paper_print as pp
    from cores import watercolor as wc
    from effect_backends import watercolor_reference as wc_ref
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

_cal_spec = importlib.util.spec_from_file_location('paper_print_calibrate', ROOT / 'docs' / 'paper-print-calibrate.py')
calibrate = importlib.util.module_from_spec(_cal_spec)
_cal_spec.loader.exec_module(calibrate)


def _old_shapes(s):
    """以前の実装 (0 -> (16, 8)、50 -> (28, 14)、100 -> (40, 20) の折れ線) を値で固定したもの。"""
    t = min(max(float(s), 0.0), 100.0) / 50.0
    i = min(int(t), 1)
    f = t - i
    col = (16.0, 28.0, 40.0)
    spc = (8.0, 14.0, 20.0)
    return (col[i] + (col[i + 1] - col[i]) * f, spc[i] + (spc[i + 1] - spc[i]) * f)


class WatercolorShapesScaleTest(unittest.TestCase):
    def test_up_to_70_equals_the_old_scale(self):
        for fn in (wc.shapes_to_meanshift, wc_ref.shapes_to_meanshift):
            for s in (0, 20, 35, 70):
                got = fn(s)
                want = _old_shapes(s / 0.7)
                self.assertAlmostEqual(got[0], want[0], places=6, msg=(s, got, want))
                self.assertAlmostEqual(got[1], want[1], places=6, msg=(s, got, want))

    def test_anchor_values(self):
        for fn in (wc.shapes_to_meanshift, wc_ref.shapes_to_meanshift):
            self.assertEqual(fn(0), (16.0, 8.0))
            c, sp = fn(35)
            self.assertAlmostEqual(c, 28.0, places=6)
            self.assertAlmostEqual(sp, 14.0, places=6)
            c, sp = fn(70)
            self.assertAlmostEqual(c, 40.0, places=6)
            self.assertAlmostEqual(sp, 20.0, places=6)

    def test_new_100_is_stronger_by_the_same_slope(self):
        for fn in (wc.shapes_to_meanshift, wc_ref.shapes_to_meanshift):
            c, sp = fn(100)
            self.assertAlmostEqual(c, 50.29, delta=0.01)
            self.assertAlmostEqual(sp, 25.14, delta=0.01)

    def test_monotonic_increasing(self):
        for fn in (wc.shapes_to_meanshift, wc_ref.shapes_to_meanshift):
            prev = fn(0)
            for s in range(1, 101):
                cur = fn(s)
                self.assertGreater(cur[0], prev[0], s)
                self.assertGreater(cur[1], prev[1], s)
                prev = cur

    def test_out_of_range_is_clamped(self):
        self.assertEqual(wc.shapes_to_meanshift(-5), wc.shapes_to_meanshift(0))
        self.assertEqual(wc.shapes_to_meanshift(150), wc.shapes_to_meanshift(100))


# 以前の実装 (git HEAD の cores/paper_print.py) の出力。乱数 seed 3 の 96x64 画像、長辺 8cm、Tone 100、Dust 30、
# 表示基準。キーは (紙, 以前の Light)。値は 画素の合計・二乗の合計・[10,20,0]・[40,70,2]
_OLD_PAPER = {
    ('Canvas', 0): (7045.682631426491, 3530.271285315185, 0.30941763520240784, 0.5400601029396057),
    ('Canvas', 50): (6941.1113470532, 3402.1161511246037, 0.30892401933670044, 0.526677668094635),
    ('Canvas', 100): (6836.423866759986, 3277.4443426626744, 0.30798786878585815, 0.5141299366950989),
    ('Matte', 0): (7463.717179650441, 3936.7990546376072, 0.32239827513694763, 0.5870991349220276),
    ('Matte', 50): (7352.958412131295, 3794.3649998928713, 0.3220105767250061, 0.5722898840904236),
    ('Matte', 100): (7242.163825318217, 3655.889349250604, 0.3218267858028412, 0.5571151971817017),
}


def _paper_image():
    rng = np.random.default_rng(3)
    return (rng.random((64, 96, 3)) * 0.9).astype(np.float32)


def _render_paper(img, paper, light, dust=30):
    h, w = img.shape[:2]
    return pp.render_paper_print(img, paper, 8.0, light, 100, dust, (0.0, 0.0, 1.0, float(w)), (0, 0, w, h), False)


class PaperLightScaleTest(unittest.TestCase):
    def test_up_to_70_equals_the_old_scale(self):
        img = _paper_image()
        for (paper, old_light), (s1, s2, p1, p2) in _OLD_PAPER.items():
            new_light = old_light * 0.7
            o = _render_paper(img, paper, new_light).astype(np.float64)
            self.assertAlmostEqual(float(o.sum()) / s1, 1.0, places=9, msg=(paper, new_light))
            self.assertAlmostEqual(float((o ** 2).sum()) / s2, 1.0, places=9, msg=(paper, new_light))
            self.assertAlmostEqual(float(o[10, 20, 0]), p1, places=9, msg=(paper, new_light))
            self.assertAlmostEqual(float(o[40, 70, 2]), p2, places=9, msg=(paper, new_light))

    @staticmethod
    def _grey_std(spec, light):
        return float(calibrate.printed_patch(spec, light).std())

    def test_new_100_shade_is_1_43_times_of_70(self):
        # 実際の紙 (Canvas / Matte / Cotton Rag) の凹凸で、陰影の振幅 (平らな灰色の標準偏差)
        for name in ('Canvas', 'Matte', 'Cotton Rag'):
            spec = dict(pp.PAPERS[name], tooth=0.0, mottle=0.0)
            ratio = self._grey_std(spec, 100) / self._grey_std(spec, 70)
            self.assertAlmostEqual(ratio, 1.0 / 0.7, delta=0.05 * (1.0 / 0.7), msg=(name, ratio))

    @staticmethod
    def _shade_std(spec, light, size=160):
        """平らな灰色に紙の凹凸の陰影だけ載せた標準偏差。照明ムラとフレアは切って (crop を巨大にして勾配をほぼ 0、flare=0)、陰影だけ見る。"""
        rgb = np.full((size, size, 3), 0.18, np.float32)
        orig_long = 30.0 * 10.0 / 0.05
        out = pp.render_paper_print(rgb, spec, 30.0, light, 100, 0, (0.0, 0.0, 1.0, orig_long),
                                    (0, 0, 1e9, 1e9), False, flare=0.0)
        return float((out.astype(np.float64) @ calibrate.LUMA).std())

    def test_new_100_elevation_is_7_degrees(self):
        # 傾きの小さな紙では陰影が cot(仰角) に比例する。70 (仰角 10°) との比から仰角を逆算する
        spec = dict(pp.PAPERS['Canvas'], tooth=0.0, mottle=0.0, slope=0.004)
        ratio = self._shade_std(spec, 100) / self._shade_std(spec, 70)
        el = math.degrees(math.atan(1.0 / (math.tan(math.radians(80.0)) * ratio)))   # cot(10°) = tan(80°)
        self.assertAlmostEqual(el, 7.0, delta=0.1)
        self.assertAlmostEqual(ratio, 1.0 / 0.7, delta=0.01)

    def test_70_to_100_is_monotonic_in_strength(self):
        spec = dict(pp.PAPERS['Canvas'], tooth=0.0, mottle=0.0)
        stds = [self._grey_std(spec, L) for L in (0, 35, 70, 85, 100)]
        self.assertEqual(stds, sorted(stds))
        self.assertGreater(stds[-1], stds[2])

    def test_output_is_finite_and_never_exceeds_the_paper_white(self):
        img = _paper_image()
        white = np.full((64, 96, 3), 1.0, np.float32)
        for paper in pp.PAPERS:
            for L in (70, 85, 100):
                for src in (img, white):
                    out = _render_paper(src, paper, L, dust=100)
                    self.assertTrue(np.isfinite(out).all(), (paper, L))
                    self.assertGreaterEqual(float(out.min()), 0.0, (paper, L))
                    spec = pp.PAPERS[paper]
                    ceiling = (spec['base'] + pp.UNDERBASE_SURFACE) if spec.get('underbase') else spec['W']
                    ceiling = np.max(ceiling) * 1.001 + 1e-4
                    self.assertLessEqual(float(out.max()), float(ceiling), (paper, L))

    def test_default_light_is_still_zero(self):
        import effects
        self.assertEqual(effects.PaperPrintEffect().get_param_dict({})['paper_light'], 0)


if __name__ == '__main__':
    unittest.main()
