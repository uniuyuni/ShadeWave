"""Tone の LUT 経路と厳密な画素ごとの式の一致を見るゴール判定テスト。

effect_backends/tone_reference.py は中間調・白・黒を 1D の EV テーブルで評価する(速度のため)。
ここでは「テーブル版の結果が厳密な式(_adjust_tone_exact)と実用上同じか」だけを見る。
"""
import pathlib
import sys
import unittest

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import tone_reference as tr

SLIDERS = ("highlights", "shadows", "midtone", "white_level", "black_level")
MAX_DEV_EV = 0.002
RES_SCALE = 0.5            # ローカル段のガイデッドフィルタが縮小経路(半径 48px)を通る


def _grey_ramp(lo=-30, hi=14, count=40000, rows=40):
    v = np.exp2(np.linspace(lo, hi, count)).astype(np.float32).reshape(rows, count // rows)
    return np.ascontiguousarray(np.repeat(v[..., None], 3, axis=-1))


def _colour_image(seed=5):
    """幅広い明るさ(極暗部・TAU 未満・真っ黒を含む)のランダムな色画像。"""
    rng = np.random.default_rng(seed)
    img = rng.lognormal(-2.0, 2.5, (120, 160, 3)).astype(np.float32)
    img[:30] *= 1e-4                                          # 暗部(多くが TAU=5e-4 未満)
    img[10:12] = rng.uniform(0, 4e-4, (2, 160, 3))            # TAU 未満で色がばらつく
    img[:5] = 0.0                                             # 真っ黒
    img[20:22, :, :] = rng.uniform(0, 1e-6, (2, 160, 3))
    return np.ascontiguousarray(img)


def _compare(img, white, **sliders):
    exact = tr._adjust_tone_exact(img, white_point=white, resolution_scale=RES_SCALE, **sliders)
    lut = tr.adjust_tone(img, white_point=white, resolution_scale=RES_SCALE, **sliders)
    return exact, lut


def _max_dev_ev(exact, lut):
    both = (exact > 1e-6) & (lut > 1e-6)
    if not both.any():
        return 0.0
    return float(np.abs(np.log2(lut[both] / exact[both])).max())


class _LutVsExact(unittest.TestCase):
    def check(self, img, white, label, **sliders):
        exact, lut = _compare(img, white, **sliders)
        self.assertTrue(np.isfinite(lut).all(), label)
        # 1e-6 を超える出力の EV 差
        self.assertLessEqual(_max_dev_ev(exact, lut), MAX_DEV_EV, label)
        # 厳密に 0 になる画素は LUT でも厳密に 0(逆も同じ)
        np.testing.assert_array_equal(exact == 0, lut == 0, err_msg=label)
        # 1e-4 未満の暗部は RGB の絶対差が 1e-6 以下
        dark = img.max(axis=-1) < 1e-4
        if dark.any():
            self.assertLessEqual(float(np.abs(exact - lut)[dark].max()), 1e-6, label)
        return _max_dev_ev(exact, lut)


class SingleSliderTest(_LutVsExact):
    def test_each_slider_matches_exact(self):
        images = {"ramp": _grey_ramp(), "colour": _colour_image()}
        for white in (0.4, 1.5, 12.0):
            for name in SLIDERS:
                for value in (100, 50, -50, -100):
                    for iname, img in images.items():
                        self.check(img, white, f"{name}={value} W={white} {iname}", **{name: value})

    def test_weak_black_slider(self):
        # 黒を弱く潰す/持ち上げるとき(縁が極端に低い)も一致する
        images = [_grey_ramp(), _colour_image()]
        for value in (-1, -3, -10, -25, 1, 3, 10):
            for img in images:
                self.check(img, 2.0, f"black={value}", black_level=value)


class CombinationTest(_LutVsExact):
    def test_random_combinations(self):
        rng = np.random.default_rng(11)
        images = [_grey_ramp(), _colour_image(), _colour_image(seed=9)]
        for k in range(20):
            sliders = {n: float(rng.integers(-100, 101)) for n in SLIDERS}
            white = float(np.exp2(rng.uniform(-1.5, 4.0)))
            for img in images:
                self.check(img, white, f"combo {k} {sliders} W={white:.3f}", **sliders)

    def test_estimated_white_point_path(self):
        img = _colour_image()
        sliders = dict(highlights=-40, shadows=60, midtone=30, white_level=-20, black_level=-35)
        exact = tr._adjust_tone_exact(img, resolution_scale=RES_SCALE, **sliders)
        lut = tr.adjust_tone(img, resolution_scale=RES_SCALE, **sliders)
        self.assertLessEqual(_max_dev_ev(exact, lut), MAX_DEV_EV)
        np.testing.assert_array_equal(exact == 0, lut == 0)


class ExtensionTest(_LutVsExact):
    """テーブルの外(EV < LUT_X_MIN, EV > LUT_X_MAX)は端の挙動で延長する。それが厳密な式と合う。"""

    def test_above_grid_pipeline(self):
        top = 0.18 * 2.0 ** tr.LUT_X_MAX
        v = (top * np.exp2(np.linspace(0.2, 6, 600))).astype(np.float32).reshape(10, 60)
        img = np.ascontiguousarray(np.repeat(v[..., None], 3, axis=-1))
        for name in SLIDERS:
            for value in (100, 50, -50, -100):
                self.check(img, 1.5, f"above {name}={value}", **{name: value})
        self.check(img, 1.5, "above combo", highlights=30, shadows=-40, midtone=-60,
                   white_level=80, black_level=-70)

    def test_below_grid_lookup(self):
        lo = tr.LUT_X_MIN
        xs = np.linspace(lo - 40.0, lo - 0.01, 200)
        ns = 0.18 * np.exp2(xs)
        w = 1.5
        g, m, nu_t, corr = tr._midtone_params(100)
        mid = tr._build_mid_lut(w, g, m, nu_t, corr)
        k, p = tr._white_params(1.0)
        wht = tr._build_white_lut(w, k, p)
        lc, lq = tr._black_lift_params(0.7)
        lift = tr._build_black_lut(w, True, lc, lq, 0.0, 0.0)
        for i, (x, n) in enumerate(zip(xs, ns)):
            x_floor = np.log2(tr._NORM_FLOOR / tr.MID_GREY)
            # 中間調の画素入力は下限 _NORM_FLOOR で止まるので、その位置を基準にする
            xm = max(x, x_floor)
            want = np.log2(max(tr._midtone_curve(0.18 * 2.0 ** xm, w, g, m, nu_t, corr), tr._NORM_FLOOR) / 0.18) - xm
            self.assertAlmostEqual(float(tr._lut_delta(mid, np.float32(xm))), want, delta=MAX_DEV_EV)
            want = np.log2(tr._white_curve(n, w, k, p) / 0.18) - x
            self.assertAlmostEqual(float(tr._lut_delta(wht, np.float32(x))), want, delta=MAX_DEV_EV)
            want = np.log2(tr._black_lift_curve(n, w, lc, lq, tr.BLACK_LIFT_FLOOR) / 0.18)
            self.assertAlmostEqual(float(tr._lut_black(lift, np.float32(x))), want, delta=MAX_DEV_EV)

    def test_above_grid_lookup(self):
        hi = tr.LUT_X_MAX
        xs = np.linspace(hi + 0.01, hi + 30.0, 100)
        w = 1.5
        g, m, nu_t, corr = tr._midtone_params(-100)
        mid = tr._build_mid_lut(w, g, m, nu_t, corr)
        cb, cw = tr._black_crush_params(-0.5)
        crush = tr._build_black_lut(w, False, 0.0, 0.0, cb, cw)
        for x in xs:
            n = 0.18 * 2.0 ** x
            want = np.log2(tr._midtone_curve(n, w, g, m, nu_t, corr) / 0.18) - x
            self.assertAlmostEqual(float(tr._lut_delta(mid, np.float32(x))), want, delta=MAX_DEV_EV)
            want = np.log2(tr._black_crush_curve(n, w, cb, cw) / 0.18)
            self.assertAlmostEqual(float(tr._lut_black(crush, np.float32(x))), want, delta=MAX_DEV_EV)


class CrushZeroTest(unittest.TestCase):
    def test_deep_blacks_crush_to_exact_zero_and_only_there(self):
        img = _grey_ramp(-24, 2, 26000, 26)
        for value in (-100, -60, -20, -8):
            exact, lut = _compare(img, 1.0, black_level=value)
            self.assertTrue((exact == 0).any(), "潰しで 0 になる画素がある前提")
            np.testing.assert_array_equal(exact == 0, lut == 0)


class HelpersMatchReferenceTest(unittest.TestCase):
    def test_guided_filter_matches_cv2_reference(self):
        rng = np.random.default_rng(1)
        for h, w, radius in [(301, 517, 48), (200, 300, 96), (64, 70, 96), (150, 200, 20), (100, 120, 8)]:
            x = rng.normal(-3, 3, (h, w)).astype(np.float32)
            x[:, w // 2:] += 6
            got = tr._fast_guided_base(x, radius)
            s = max(1, radius // 8)
            small = cv2.resize(x, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA) if s > 1 else x
            r_s = max(1, int(round(radius / s)))
            ks = (2 * r_s + 1, 2 * r_s + 1)
            box = lambda a: cv2.boxFilter(a, -1, ks, normalize=True, borderType=cv2.BORDER_REFLECT_101)
            mi = box(small)
            var = np.maximum(box(small * small) - mi * mi, 0.0)
            a = var / (var + np.float32(tr.LOCAL_EPS_EV2))
            ma, mb = box(a), box(mi - a * mi)
            if s > 1:
                ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR)
                mb = cv2.resize(mb, (w, h), interpolation=cv2.INTER_LINEAR)
            want = (ma * x + mb).astype(np.float32)
            self.assertLessEqual(float(np.abs(got - want).max()), 2e-5, (h, w, radius))

    def test_estimate_white_point_matches_numpy_reference(self):
        rng = np.random.default_rng(3)
        for shape in [(1366, 2048, 3), (300, 400, 4), (50, 60, 3)]:
            img = rng.lognormal(-1.5, 1.3, shape).astype(np.float32)
            img[5, 5, :3] = np.inf
            img[6, 6, 0] = np.nan
            src = img
            if max(shape[:2]) > tr.ANALYSIS_LONG_SIDE:
                f = tr.ANALYSIS_LONG_SIDE / max(shape[:2])
                src = cv2.resize(img, (round(shape[1] * f), round(shape[0] * f)), interpolation=cv2.INTER_AREA)
            y = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
            n = 0.5 * y + 0.5 * np.max(src[..., :3], axis=-1)
            want = float(np.percentile(n[np.isfinite(n)], tr.WHITE_PERCENTILE))
            want = min(max(want, 0.18 * 2.0 ** 1.5), 0.18 * 2.0 ** 8)
            self.assertAlmostEqual(tr.estimate_white_point(img), want, delta=1e-5 * max(1.0, want))


if __name__ == "__main__":
    unittest.main()
