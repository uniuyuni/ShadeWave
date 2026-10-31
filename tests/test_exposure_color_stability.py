"""露出(明るさ)を変えたときに色が崩れないことのゴール判定テスト。

トーンカーブ・カラーセパレーション・かすみ除去が、リニア値の絶対的な大きさに依存して
効き方を変えていたため、パラメータを重ねた状態で露出だけ変えると色相・彩度が崩れていた。
"""
import io
import contextlib
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from effects import CurvesEffect, EffectConfig
from cores import curve_migration
from effect_backends import color_separation_reference as cs_ref
from effect_backends import dehaze_reference

try:
    from effect_backends import _color_separation_cpu as cs_cpu
except ImportError:  # pragma: no cover
    cs_cpu = None
try:
    from effect_backends import _color_separation_metal as cs_metal
except ImportError:  # pragma: no cover
    cs_metal = None
try:
    from effect_backends import _dehaze_metal as dehaze_metal
except ImportError:  # pragma: no cover
    dehaze_metal = None


# 旧(3.13.0 より前)のリニア軸で置いた S 字を、知覚軸へ移行したもの。
# カーブの軸が知覚軸になったので、リニアで 0.12 -> 0.05 に落とす意図のカーブは移行後の点で表す。
_S_CURVE_LINEAR_AXIS = [[0.03, 0.0], [0.12, 0.05], [0.21, 0.13], [0.5, 0.49], [0.73, 0.72], [1.0, 1.0]]
S_CURVE = curve_migration.migrate_tone_points(_S_CURVE_LINEAR_AXIS, curve_migration.MODEL_LINEAR, None)


def _hue_deg(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b))


def _hue_diff(a, b):
    return np.abs(((_hue_deg(a) - _hue_deg(b) + 180.0) % 360.0) - 180.0)


def _color_ramp():
    # 色相を一周する中〜高彩度の色を、暗部(0.01)から HDR(2.0)まで並べる
    hues = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    base = np.stack([0.55 + 0.4 * np.cos(hues), 0.55 + 0.4 * np.cos(hues - 2.1), 0.55 + 0.4 * np.cos(hues + 2.1)], -1)
    levels = np.geomspace(0.01, 2.0, 16)
    return (levels[:, None, None] * base[None, :, :]).astype(np.float32)


def _run_tonecurve(rgb, preserve_color):
    param = {'tonecurve': S_CURVE, 'tonecurve_preserve_color': preserve_color}
    efconfig = EffectConfig()
    efconfig.disp_info = (0, 0, rgb.shape[1], rgb.shape[0], 1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(CurvesEffect().make_diff(np.asarray(rgb, np.float32), param, efconfig))


class ToneCurvePreserveColorTest(unittest.TestCase):
    def test_preserve_color_keeps_rgb_ratios(self):
        # OK: 色保持モードではカーブで明るさが変わっても RGB の比率(=色相・彩度)が変わらない(HDR含む)
        rgb = _color_ramp()
        out = _run_tonecurve(rgb, True)
        self.assertTrue(np.isfinite(out).all())
        lit = out.max(-1) > 1e-6  # カーブの黒点以下で 0 になった画素は比率が定義できないので除く
        self.assertGreater(int(lit.sum()), rgb.shape[0] * rgb.shape[1] // 2)
        ratio_in = rgb / rgb.max(-1, keepdims=True)
        ratio_out = out / np.maximum(out.max(-1, keepdims=True), 1e-12)
        np.testing.assert_allclose(ratio_out[lit], ratio_in[lit], atol=1e-4)

    def test_preserve_color_hue_is_independent_of_exposure(self):
        # OK: 入力を +1EV しても出力の色相が変わらない
        rgb = _color_ramp()
        out1 = _run_tonecurve(rgb, True)
        out2 = _run_tonecurve(rgb * 2.0, True)
        lit = (out1.max(-1) > 1e-6) & (out2.max(-1) > 1e-6)
        self.assertLess(float(_hue_diff(out2, out1)[lit].max()), 0.05)

    def test_preserve_color_still_applies_the_curve_to_brightness(self):
        # OK: 灰色ではカーブどおりに明るさが変わる(0.12 -> 約0.05)
        gray = np.full((1, 1, 3), 0.12, dtype=np.float32)
        out = _run_tonecurve(gray, True)
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.05, delta=0.003)
        np.testing.assert_allclose(out[0, 0], out[0, 0, 0], atol=1e-6)

    def test_rgb_mode_is_unchanged_per_channel_behavior(self):
        # OK: 色保持オフでは従来どおり各チャンネルに同じカーブを掛ける(色相が動くのは仕様)
        rgb = _color_ramp()
        out = _run_tonecurve(rgb, False)
        self.assertGreater(float(_hue_diff(out, rgb).max()), 5.0)


def _cs_backends():
    backends = [("reference", lambda img, *a: cs_ref.apply_color_separation(img, *a))]
    if cs_cpu is not None:
        backends.append(("cpu", lambda img, *a: cs_cpu.apply_color_separation(np.ascontiguousarray(img), *a)))
    if cs_metal is not None:
        def metal(img, *a):
            try:
                return cs_metal.apply_color_separation(np.ascontiguousarray(img), *a)
            except Exception as e:  # Metal デバイスなし
                raise unittest.SkipTest(f"metal unavailable: {e}")
        backends.append(("metal", metal))
    return backends


def _orange_patch(y):
    c = np.array([1.0, 0.75, 0.55], np.float32)
    c = c / (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * y
    return np.tile(c, (8, 8, 1)).astype(np.float32)


def _rel_chroma(x):
    p = x[4, 4]
    return float((p.max() - p.min()) / p.max())


class ColorSeparationExposureTest(unittest.TestCase):
    # (shadow_clean, threshold, separation, clarity, density, subtractive, opponent)
    STRONG = (0.0, 0.2, 0.97, 0.0, 0.28, 0.0, 0.0)

    def test_saturation_gain_changes_gently_and_monotonically_with_exposure(self):
        # OK: +1EV ごとの彩度ゲインの変化が、最大効果(対数)の 40% 以内に収まり、
        #     明るくなって逆に彩度が落ちることもない(旧実装はリニアの急な坂で 66%・非単調)
        ys = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]
        for name, fn in _cs_backends():
            with self.subTest(backend=name):
                gains = [_rel_chroma(fn(_orange_patch(y), *self.STRONG)) / _rel_chroma(_orange_patch(y)) for y in ys]
                full = np.log(max(gains))
                self.assertGreater(full, 0.0)
                for g0, g1 in zip(gains, gains[1:]):
                    self.assertLessEqual(abs(np.log(g1 / g0)), 0.40 * full)
                    self.assertGreaterEqual(g1, g0 - 1e-4)

    def test_max_strength_gives_clearly_stronger_separation(self):
        # OK: スライダー最大(100)で、中程度の彩度の色の彩度が 1.4 倍以上になる(旧実装の最大は同じ色で約 1.24 倍)
        args = (0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.0)
        for name, fn in _cs_backends():
            with self.subTest(backend=name):
                g = _rel_chroma(fn(_orange_patch(0.4), *args)) / _rel_chroma(_orange_patch(0.4))
                self.assertGreaterEqual(g, 1.4)

    def _vivid_ramp(self):
        # 色相36 x 彩度(HSV 0.3〜0.99) の格子。強く彩度を上げると色域(負のRGB)を超える色を含む
        import colorsys
        sats = np.linspace(0.3, 0.99, 12)
        cells = [np.array(colorsys.hsv_to_rgb(h, s, 1.0)) * 0.4
                 for s in sats for h in np.linspace(0, 1, 36, endpoint=False)]
        img = np.array(cells, np.float32).reshape(12, 36, 3)
        return np.repeat(np.repeat(img, 4, 0), 4, 1)

    def test_strong_separation_stays_in_gamut_without_hue_shift(self):
        # OK: 最大強度でも RGB が負に飛び出さず、色相が変わらない(チャンネル単位クリップで曲げない)
        img = self._vivid_ramp()
        args = (0.0, 0.2, 1.0, 0.0, 0.5, 0.0, 0.0)
        for name, fn in _cs_backends():
            with self.subTest(backend=name):
                out = fn(img, *args)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(float(out.min()), 0.0)
                self.assertLess(float(_hue_diff(out, img).max()), 0.05)

    def test_more_saturated_input_stays_more_saturated(self):
        # OK: 同じ色相なら、入力の彩度が高い色ほど出力の彩度(輝度に対する色差)も下がらない
        #     (旧実装はチャンネル単位クリップで色域際の彩度が逆転していた。極端に鮮やかな色どうしが
        #      浮動小数の精度で同値になるのは許容)
        img = self._vivid_ramp()
        args = (0.0, 0.2, 1.0, 0.0, 0.5, 0.0, 0.0)
        for name, fn in _cs_backends():
            with self.subTest(backend=name):
                out = fn(img, *args)[::4, ::4]
                y = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
                chroma = np.sqrt(((out - y[..., None]) ** 2).sum(-1)) / y
                self.assertGreaterEqual(float(np.diff(chroma, axis=0).min()), -1e-6)

    def test_color_density_gain_does_not_depend_on_brightness(self):
        # OK: マスクが全効きの輝度域では、カラーデンシティの彩度ゲインが明るさによらず同じ
        args = (0.0, 0.2, 0.0, 0.0, 0.5, 0.0, 0.0)
        for name, fn in _cs_backends():
            with self.subTest(backend=name):
                g = [_rel_chroma(fn(_orange_patch(y), *args)) / _rel_chroma(_orange_patch(y)) for y in (0.3, 0.6, 1.2)]
                self.assertGreater(g[0], 1.01)
                np.testing.assert_allclose(g, g[0], rtol=2e-3)

    def test_backends_match_reference(self):
        # OK: CPU/Metal 版が参照実装と一致する(クロマクラリティのぼかし実装差は既存テストと同じ 2e-3 まで許容)
        rng = np.random.default_rng(0)
        img = (rng.random((32, 48, 3)) ** 2 * 1.5).astype(np.float32)
        args = (0.3, 0.2, 0.97, 0.52, 0.28, 0.3, 0.0)
        ref = cs_ref.apply_color_separation(img, *args)
        for name, fn in _cs_backends()[1:]:
            with self.subTest(backend=name):
                np.testing.assert_allclose(fn(img, *args), ref, rtol=2e-3, atol=2e-3)


class DehazeExposureTest(unittest.TestCase):
    def _scene(self, scale=0.2):
        h, w = 48, 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hue = xx / w * 2 * np.pi
        J = np.stack([0.5 + 0.4 * np.cos(hue), 0.5 + 0.4 * np.cos(hue - 2.1), 0.5 + 0.4 * np.cos(hue + 2.1)], -1)
        J = J * (0.15 + 0.85 * yy[..., None] / h)
        t = (0.35 + 0.6 * yy / h)[..., None]
        A = np.array([0.55, 0.58, 0.62], np.float32)
        return ((J * t + A * (1 - t)) * scale).astype(np.float32)

    def test_shadow_protection_scales_exactly_with_exposure(self):
        # OK: 暗部保護は大気光に対する比率で決まるので、入力・結果・大気光を k 倍すると出力もちょうど k 倍
        img = self._scene()
        dehazed = img * 1.3 - 0.02
        A = np.array([0.11, 0.12, 0.13], np.float32)
        base = dehaze_reference._protect_dehaze_shadows(img, dehazed, 0.25, A)
        for k in (0.25, 4.0):
            out = dehaze_reference._protect_dehaze_shadows(img * k, dehazed * k, 0.25, A * k)
            np.testing.assert_allclose(out, base * k, rtol=1e-4, atol=1e-7)

    def test_negative_channels_are_removed_without_hue_shift(self):
        # OK: 負になったチャンネルは輝度・色相を保ったまま 0 に収まる(チャンネル単位クリップでずらさない)
        v = np.array([[[0.20, 0.10, -0.05], [0.05, 0.30, -0.10], [-0.02, -0.01, -0.03]]], np.float32)
        out = dehaze_reference._desaturate_negatives(v)
        self.assertGreaterEqual(float(out.min()), 0.0)
        luma = np.array([0.299, 0.587, 0.114], np.float32)
        np.testing.assert_allclose(out[0, :2] @ luma, v[0, :2] @ luma, rtol=1e-5)
        self.assertLess(float(_hue_diff(out[0, :2], v[0, :2]).max()), 0.01)
        np.testing.assert_array_equal(out[0, 2], 0.0)

    def test_dehaze_hue_is_stable_under_exposure_and_non_negative(self):
        # OK: 暗い画像に強めのかすみ除去をかけても、+1EV で色相がほぼ変わらず負値も出ない
        img = self._scene(0.1)
        with contextlib.redirect_stdout(io.StringIO()):
            a = dehaze_reference.dehaze_image(img, 0.25)
            b = dehaze_reference.dehaze_image(img * 2.0, 0.25) / 2.0
        self.assertGreaterEqual(float(min(a.min(), b.min())), 0.0)
        mask = (a.max(-1) - a.min(-1)) > 0.02 * a.max()
        self.assertLess(float(np.percentile(_hue_diff(b, a)[mask], 99)), 1.0)

    def test_metal_matches_reference(self):
        if dehaze_metal is None:
            self.skipTest("metal dehaze unavailable")
        img = self._scene(0.3)
        with contextlib.redirect_stdout(io.StringIO()):
            ref = dehaze_reference.dehaze_image(img, 0.25)
            try:
                met = dehaze_metal.dehaze_image(np.ascontiguousarray(img), 0.25)
            except Exception as e:
                self.skipTest(f"metal unavailable: {e}")
        np.testing.assert_allclose(met, ref, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
