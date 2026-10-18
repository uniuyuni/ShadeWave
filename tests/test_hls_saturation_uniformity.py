"""HLS 彩度プラス調整の「色相ごとの効き方の均一性」をゴール基準で検証する。

最終出力のRGBから OKLab 知覚彩度(chroma / L)を測り、同じスライダー値なら
どの色相でも同じ倍率で増えること、実輝度・色相・gamut が守られることを確認する。
"""
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cores.core as core
import cores.hlsrgb as hlsrgb
from effect_backends import hls_adjust_adapter

COLORS = ("red", "skin", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta")

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _oklab(rgb):
    lms = _M1 @ np.asarray(rgb, dtype=np.float64)
    return _M2 @ np.cbrt(lms)


def perceptual_saturation(rgb):
    lab = _oklab(rgb)
    return float(np.hypot(lab[1], lab[2]) / lab[0])


def oklab_hue_deg(rgb):
    lab = _oklab(rgb)
    return float(np.degrees(np.arctan2(lab[2], lab[1])) % 360.0)


def luminance(rgb):
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def _hue_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _find_pure(center):
    """HLC 色相が center に最も近い、sRGB 色相ヘキサゴン境界上(max=1,min=0)の最大彩度色"""
    n = 20000
    t = np.linspace(0.0, 6.0, n, endpoint=False)
    best = None
    best_d = 1e9
    for x in t:
        seg = int(x)
        f = x - seg
        rgb = [(1, f, 0), (1 - f, 1, 0), (0, 1, f), (0, 1 - f, 1), (f, 0, 1), (1, 0, 1 - f)][seg]
        h = hlsrgb.rgb_to_hlc_gain_single(*[float(v) for v in rgb])[0]
        d = _hue_diff(h, center)
        if d < best_d:
            best_d, best = d, rgb
    return np.array(best, dtype=np.float64)


PURE = {c: _find_pure(core.HLS_COLOR_SETTING[c]['center']) for c in COLORS}


def make_rgb(color, t, k):
    return k * ((1.0 - t) * np.ones(3) + t * PURE[color])


def _adjust_hlc(rgb, color, l, s, fn):
    img = np.tile(np.asarray(rgb, dtype=np.float32), (32, 32, 1))
    hlc = hlsrgb.rgb_to_hlc_gain(img)
    setting = dict(core.HLS_COLOR_SETTING[color])
    setting['adjust'] = [0.0, l / 100.0, s / 100.0]
    return np.asarray(fn(hlc, [setting], 1.0)), hlc


def run(rgb, color, l, s, fn):
    out_hlc, _ = _adjust_hlc(rgb, color, l, s, fn)
    out = hlsrgb.hlc_gain_to_rgb(np.ascontiguousarray(out_hlc, dtype=np.float32))
    return out[16, 16].astype(np.float64)


def _backends():
    b = [("numba", core.adjust_hls_colors)]
    try:
        if hls_adjust_adapter.backend_status().native:
            b.append(("metal", hls_adjust_adapter.adjust_hls_colors))
    except Exception:
        pass
    return b


class HlsSaturationUniformityTest(unittest.TestCase):

    def test_a_uniform_ratio_across_hues(self):
        for name, fn in _backends():
            for t in (0.25, 0.5):
                for k in (0.5, 4.0):
                    for sat in (50, 100):
                        expected = 1.0 + 2.0 * (sat / 100.0) * (1.0 - t)
                        ratios = []
                        for c in COLORS:
                            rgb = make_rgb(c, t, k)
                            out = run(rgb, c, 0, sat, fn)
                            r = perceptual_saturation(out) / perceptual_saturation(rgb)
                            ratios.append(r)
                            self.assertAlmostEqual(r / expected, 1.0, delta=0.02,
                                                   msg=f"{name} {c} t={t} k={k} sat={sat} ratio={r:.4f} exp={expected:.4f}")
                        self.assertLessEqual(max(ratios) / min(ratios), 1.03,
                                             msg=f"{name} t={t} k={k} sat={sat} {ratios}")

    def test_b_luminance_and_hue_preserved(self):
        for name, fn in _backends():
            for c in COLORS:
                for t in (0.25, 0.5):
                    for k in (0.5, 4.0):
                        rgb = make_rgb(c, t, k)
                        out = run(rgb, c, 0, 100, fn)
                        self.assertAlmostEqual(luminance(out) / luminance(rgb), 1.0, delta=1e-3,
                                               msg=f"{name} {c} t={t} k={k}")
                        self.assertLessEqual(_hue_diff(oklab_hue_deg(out), oklab_hue_deg(rgb)), 1.0,
                                             msg=f"{name} {c} t={t} k={k}")

    def test_c_monotonic(self):
        for name, fn in _backends():
            for c in COLORS:
                rgb = make_rgb(c, 0.5, 0.5)
                vals = [perceptual_saturation(run(rgb, c, 0, s, fn)) for s in (0, 25, 50, 100)]
                for a, b in zip(vals, vals[1:]):
                    self.assertGreater(b, a, msg=f"{name} {c} {vals}")

    def test_d_gamut_safety(self):
        for name, fn in _backends():
            for c in COLORS:
                for t in (0.75, 1.0):
                    for k in (0.5, 4.0):
                        rgb = make_rgb(c, t, k)
                        out = run(rgb, c, 0, 100, fn)
                        self.assertTrue(np.all(np.isfinite(out)), msg=f"{name} {c} t={t}")
                        self.assertGreaterEqual(out.min(), -1e-5, msg=f"{name} {c} t={t} k={k} {out}")
                        # 往復変換自体が持つ既存のソフトクリップ損失(純色で最大約4%)は
                        # 彩度0の出力を基準に除き、彩度プラスで彩度が下がらないことを見る
                        base = run(rgb, c, 0, 0, fn)
                        ratio = perceptual_saturation(out) / perceptual_saturation(base)
                        self.assertGreaterEqual(ratio, 0.99, msg=f"{name} {c} t={t} k={k} ratio={ratio}")

    def test_e_gray_stays_gray(self):
        for name, fn in _backends():
            for c in COLORS:
                for k in (0.5, 4.0):
                    out = run(make_rgb(c, 0.0, k), c, 0, 100, fn)
                    self.assertLess(out.max() - out.min(), 1e-5, msg=f"{name} {c} k={k}")

    def test_f_regression_luminance(self):
        for name, fn in _backends():
            for c in COLORS:
                rgb = make_rgb(c, 0.5, 0.5)
                base_ps = perceptual_saturation(rgb)
                for l, ratio in ((100, 4.0), (-100, 0.25)):
                    out = run(rgb, c, l, 0, fn)
                    self.assertAlmostEqual(luminance(out) / luminance(rgb) / ratio, 1.0, delta=1e-4,
                                           msg=f"{name} {c} l={l}")
                    self.assertAlmostEqual(perceptual_saturation(out) / base_ps, 1.0, delta=1e-3,
                                           msg=f"{name} {c} l={l}")

    NEG_CASES = [(t, k, sat) for t in (0.25, 0.5, 1.0) for k in (0.5, 4.0) for sat in (-25, -50, -75)]

    def test_g_negative_uniform_ratio(self):
        for name, fn in _backends():
            for t, k, sat in self.NEG_CASES:
                expected = 1.0 + sat / 100.0
                ratios = []
                for c in COLORS:
                    rgb = make_rgb(c, t, k)
                    out = run(rgb, c, 0, sat, fn)
                    r = perceptual_saturation(out) / perceptual_saturation(rgb)
                    ratios.append(r)
                    self.assertAlmostEqual(r / expected, 1.0, delta=0.02,
                                           msg=f"{name} {c} t={t} k={k} sat={sat} ratio={r:.4f}")
                self.assertLessEqual(max(ratios) / min(ratios), 1.03,
                                     msg=f"{name} t={t} k={k} sat={sat} {ratios}")

    def test_h_negative_luminance_and_hue(self):
        for name, fn in _backends():
            for t, k, sat in self.NEG_CASES:
                for c in COLORS:
                    rgb = make_rgb(c, t, k)
                    out = run(rgb, c, 0, sat, fn)
                    self.assertAlmostEqual(luminance(out) / luminance(rgb), 1.0, delta=1e-3,
                                           msg=f"{name} {c} t={t} k={k} sat={sat}")
                    self.assertLessEqual(_hue_diff(oklab_hue_deg(out), oklab_hue_deg(rgb)), 1.0,
                                         msg=f"{name} {c} t={t} k={k} sat={sat}")

    def test_i_minus_100_is_gray(self):
        for name, fn in _backends():
            for c in COLORS:
                for t in (0.25, 0.5, 1.0):
                    for k in (0.5, 4.0):
                        rgb = make_rgb(c, t, k)
                        out = run(rgb, c, 0, -100, fn)
                        self.assertLess((out.max() - out.min()) / out.max(), 1e-4,
                                        msg=f"{name} {c} t={t} k={k} {out}")
                        self.assertAlmostEqual(luminance(out) / luminance(rgb), 1.0, delta=1e-3,
                                               msg=f"{name} {c} t={t} k={k}")

    def test_j_negative_monotonic(self):
        for name, fn in _backends():
            for c in COLORS:
                for t in (1.0, 0.5):
                    rgb = make_rgb(c, t, 0.5)
                    vals = [perceptual_saturation(run(rgb, c, 0, s, fn)) for s in (0, -25, -50, -75)]
                    vals.append(0.0 if True else None)
                    last = run(rgb, c, 0, -100, fn)
                    vals[-1] = (last.max() - last.min()) / max(last.max(), 1e-12)
                    for a, b in zip(vals, vals[1:]):
                        self.assertGreater(a, b, msg=f"{name} {c} t={t} {vals}")

    def test_k_negative_no_negative_channels(self):
        for name, fn in _backends():
            for t, k, sat in self.NEG_CASES + [(t, k, -100) for t in (0.25, 0.5, 1.0) for k in (0.5, 4.0)]:
                for c in COLORS:
                    out = run(make_rgb(c, t, k), c, 0, sat, fn)
                    self.assertTrue(np.all(np.isfinite(out)), msg=f"{name} {c} t={t} k={k} sat={sat}")
                    self.assertGreaterEqual(out.min(), -1e-5, msg=f"{name} {c} t={t} k={k} sat={sat} {out}")


if __name__ == "__main__":
    unittest.main()
