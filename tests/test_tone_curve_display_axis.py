"""トーンカーブの UI と実処理の一致、および表示軸(出力段の肩 + sRGB)化のゴール判定テスト。

- UI の描画 == エンジン: CurveWidget が描く線は、エンジンが使うのと同じ関数の値(tone: not-a-knot スプライン、
  grading / vs 系: PCHIP)。シャドウ側の点を動かしたときハイライト側の描画が曲がるのに画像は変わらない、
  という以前の食い違いが無いこと
- 点は「画面に見えている明るさ」の位置: RAW(肩あり)でも表示値 d のグレーが f(d) の表示値になる(WYSIWYG)
- 恒等カーブは画像を変えない(HDR 64 まで)。単調なカーブは単調な出力で、肩の白 Yw に段差がない
- 旧版(3.12.0 リニア軸 / 3.13.0 知覚軸)のカーブは新エンジンで旧来の見た目を再現する
- グレーディングの選択重みは clip(PCHIP(d)) (d = グレーの表示値)
"""
import contextlib
import io
import os
import re
import sys
import time
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("KIVY_NO_ARGS", "1")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from cores import core, curve_axis, curve_migration
from cores import highlight_shoulder as hs
from effects import CurvesEffect, EffectConfig, GradingEffect
from _perf import perf

try:
    from widgets.curve import CurveWidget
    from kivy.graphics import Line
    _WIDGET_ERROR = None
except Exception as exc:  # pragma: no cover - Kivy が無い環境
    CurveWidget = None
    _WIDGET_ERROR = exc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SHOULDER_CFG = {
    "highlight_shoulder": True,
    "highlight_shoulder_knee_ev": hs.DEFAULT_KNEE_EV,
    "highlight_shoulder_white_ev": hs.DEFAULT_WHITE_EV,
    "highlight_shoulder_shape": hs.DEFAULT_SHAPE,
}
YW = hs.shoulder_params()[3]   # 肩の白(線形光)。約 3.07


def shoulder_config(**overrides):
    """config.get_config を差し替える(肩 ON の既定値)。指定のないキーは KeyError(未初期化と同じ)。"""
    values = dict(SHOULDER_CFG, **overrides)

    def get_config(key):
        if key in values:
            return values[key]
        raise KeyError(key)
    return mock.patch.object(config, "get_config", side_effect=get_config)


def _efconfig(rgb):
    efconfig = EffectConfig()
    efconfig.disp_info = (0, 0, rgb.shape[1], rgb.shape[0], 1.0)
    return efconfig


def run_curves(rgb, scene_referred=False, efconfig=None, **param):
    """実際の処理経路(CurvesEffect)でカーブを適用する。肩の設定は呼び出し側の shoulder_config で決める。"""
    rgb = np.asarray(rgb, dtype=np.float32)
    param = dict(param, scene_referred=scene_referred)
    with contextlib.redirect_stdout(io.StringIO()):
        out = CurvesEffect().make_diff(rgb, param, efconfig or _efconfig(rgb))
    return rgb if out is None else np.asarray(out)


def display_of(img, scene_referred):
    """出力段: 肩(シーン基準のみ) + sRGB エンコード後の表示値。"""
    out = hs.apply_highlight_shoulder_from_config(np.asarray(img, dtype=np.float32), "ProPhoto RGB", scene_referred)
    return core.srgb_oetf(np.clip(out, 0.0, 1.0))


def grey_for_display(d, scene_referred):
    """出力段を通すと表示値 d になるグレーの線形値(肩なしなら sRGB EOTF、肩ありなら S^-1)。"""
    with shoulder_config():
        axis = curve_axis.axis_from_scene_referred(scene_referred)
    return float(curve_axis.axis_inverse(core.srgb_eotf(np.asarray(d, dtype=np.float64)), axis))


def grey_image(values):
    v = np.asarray(values, dtype=np.float32).reshape(1, -1, 1)
    return np.repeat(v, 3, axis=2)


def f_spline(points, x):
    return core.eval_curve(points, x, "spline")


# ---------------------------------------------------------------------------------------
# 1) UI の描画 == エンジン
TONE_SETS = {
    "example_a_highlight_flat": [(0.0, 0.0), (0.25, 0.15), (0.5, 0.5), (1.0, 1.0)],
    "example_b_shadow_up": [(0.0, 0.0), (0.25, 0.35), (0.5, 0.5), (1.0, 1.0)],
    "shadow_only": [(0.0, 0.0), (0.2, 0.3), (1.0, 1.0)],
    "s_curve": [(0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)],
    "two_points": [(0.0, 0.1), (1.0, 0.9)],
}
GRADING_SETS = {
    "shadows": [(0.0, 1.0), (0.3, 0.2), (0.6, 0.0), (1.0, 0.0)],
    "highlights": [(0.0, 0.0), (0.5, 0.1), (0.8, 1.0), (1.0, 1.0)],
    "line": [(0.0, 1.0), (1.0, 0.0)],
}
VS_SETS = {
    "hue_near_0_and_1": [(0.0, 0.5), (0.02, 0.8), (0.4, 0.3), (0.97, 0.7), (1.0, 0.5)],
    "two_points": [(0.0, 0.5), (1.0, 0.5)],
    "three_points": [(0.0, 0.5), (0.5, 0.9), (1.0, 0.5)],
    "lum_curve": [(0.0, 0.5), (0.2, 0.7), (0.6, 0.35), (1.0, 0.5)],
}
CHECK_X = np.array([0.0, 0.02, 0.1, 0.3, 0.6, 0.75, 0.9, 0.98, 1.0])


@unittest.skipIf(CurveWidget is None, f"Kivy widget not importable: {_WIDGET_ERROR}")
class WidgetDrawingTest(unittest.TestCase):
    W, H = 600.0, 300.0

    def _drawn(self, points, interpolation):
        """CurveWidget が実際に canvas へ描く曲線を、0..1 の (x, y) 折れ線として取り出す。"""
        w = CurveWidget()
        w.interpolation = interpolation
        w.size = (self.W, self.H)
        w.pos = (0, 0)
        w.set_point_list(points)
        lines = [i for i in w.canvas.after.children if isinstance(i, Line)]
        self.assertEqual(len(lines), 1)
        pts = np.asarray(lines[0].points, dtype=np.float64).reshape(-1, 2)
        return pts[:, 0] / self.W, pts[:, 1] / self.H

    def _at(self, drawn, x):
        return np.interp(x, drawn[0], drawn[1])

    def test_tone_curve_drawing_equals_spline_the_engine_uses(self):
        from scipy.interpolate import CubicSpline
        for name, pl in TONE_SETS.items():
            with self.subTest(curve=name):
                drawn = self._drawn(pl, "spline")
                np.testing.assert_allclose(self._at(drawn, CHECK_X), f_spline(pl, CHECK_X), atol=1e-4)
                if len(pl) >= 3:   # 独立した実装(scipy)とも一致
                    ref = np.clip(CubicSpline(*zip(*pl), bc_type="not-a-knot")(CHECK_X), 0, 1)
                    np.testing.assert_allclose(self._at(drawn, CHECK_X), ref, atol=1e-4)

    def test_the_two_reported_examples(self):
        # 報告された食い違い: UI は媒介変数スプライン(x=0.75 で 0.846 / 0.652)を描き、適用されるのは PCHIP(0.778 / 0.716)だった。
        # いま UI もエンジンも同じ関数スプライン(not-a-knot 境界の3次)で、独立した scipy の値と一致する
        from scipy.interpolate import CubicSpline
        for name in ("example_a_highlight_flat", "example_b_shadow_up"):
            pl = TONE_SETS[name]
            ref = float(np.clip(CubicSpline(*zip(*pl), bc_type="not-a-knot")(0.75), 0, 1))
            with self.subTest(curve=name):
                drawn = self._drawn(pl, "spline")
                self.assertAlmostEqual(float(self._at(drawn, 0.75)), ref, delta=1e-4)
                self.assertAlmostEqual(float(f_spline(pl, 0.75)), ref, delta=1e-4)

    def test_drawn_vertices_are_exactly_the_engine_function(self):
        for name, pl in TONE_SETS.items():
            xs, ys = self._drawn(pl, "spline")
            np.testing.assert_allclose(ys, f_spline(pl, xs), atol=1e-4)
        for name, pl in dict(GRADING_SETS, **VS_SETS).items():
            xs, ys = self._drawn(pl, "pchip")
            axis = np.linspace(0, 1, 65536)
            np.testing.assert_allclose(ys, np.clip(np.interp(xs, axis, core.calc_point_list_to_lut(pl)), 0, 1), atol=1e-4)

    def test_tone_curve_drawing_equals_what_the_image_gets(self):
        # 描かれた f(x) == x の表示値のグレーに実際に起きる変化(表示基準のソース)
        for name, pl in TONE_SETS.items():
            drawn = self._drawn(pl, "spline")
            xs = np.array([0.1, 0.3, 0.6, 0.75, 0.9])
            grey = grey_image(core.srgb_eotf(xs))
            for preserve in (True, False):
                with self.subTest(curve=name, preserve=preserve):
                    out = run_curves(grey, tonecurve=pl, tonecurve_preserve_color=preserve)
                    np.testing.assert_allclose(core.srgb_oetf(out[0, :, 1]), self._at(drawn, xs), atol=2e-3)

    def test_grading_drawing_equals_pchip_the_engine_uses(self):
        lut = core.calc_point_list_to_lut
        axis = np.linspace(0, 1, 65536)
        for name, pl in GRADING_SETS.items():
            with self.subTest(curve=name):
                drawn = self._drawn(pl, "pchip")
                ref = np.clip(np.interp(CHECK_X, axis, lut(pl)), 0, 1)
                np.testing.assert_allclose(self._at(drawn, CHECK_X), ref, atol=1e-4)

    def test_vs_curve_drawing_equals_engine_pchip(self):
        # vs 系(エンジン・軸は変更なし)も、描画はエンジンの calc_point_list_to_lut と同じ値
        axis = np.linspace(0, 1, 65536)
        for name, pl in VS_SETS.items():
            with self.subTest(curve=name):
                drawn = self._drawn(pl, "pchip")
                ref = np.clip(np.interp(CHECK_X, axis, core.calc_point_list_to_lut(pl)), 0, 1)
                np.testing.assert_allclose(self._at(drawn, CHECK_X), ref, atol=1e-4)

    def test_default_interpolation_is_the_engine_pchip(self):
        self.assertEqual(CurveWidget().interpolation, "pchip")


class WidgetWiringTest(unittest.TestCase):
    """main.kv が各カーブにエンジンと同じ補間方式を指定していること / 描画が共通関数を呼ぶこと。"""

    EXPECTED = {
        "tonecurve": "spline", "tonecurve_red": "spline", "tonecurve_green": "spline", "tonecurve_blue": "spline",
        "grading1": "pchip", "grading2": "pchip",
        "HuevsHue": "pchip", "HuevsLum": "pchip", "HuevsSat": "pchip",
        "LumvsLum": "pchip", "LumvsSat": "pchip", "SatvsLum": "pchip", "SatvsSat": "pchip",
    }

    def test_main_kv_sets_interpolation_for_every_curve_widget(self):
        kv = open(os.path.join(ROOT, "main.kv"), encoding="utf-8").read()
        found = {}
        for m in re.finditer(r"CurveWidget:\n\s+id: (\w+)\n\s+interpolation: '(\w+)'", kv):
            found[m.group(1)] = m.group(2)
        self.assertEqual(found, self.EXPECTED)
        self.assertEqual(len(re.findall(r"^\s+CurveWidget:\s*$", kv, re.M)), len(self.EXPECTED))

    def test_widget_draw_path_calls_the_engine_function(self):
        src = open(os.path.join(ROOT, "widgets", "curve.py"), encoding="utf-8").read()
        self.assertIn("core.curve_polyline(pts, self.interpolation)", src)
        self.assertNotIn("splprep", src)
        core_src = open(os.path.join(ROOT, "cores", "core.py"), encoding="utf-8").read()
        self.assertIn("eval_curve(point_list, xs, interpolation)", core_src)


class CurveFunctionRulesTest(unittest.TestCase):
    def test_duplicate_x_last_wins_single_point_constant_two_points_line(self):
        x = np.linspace(0, 1, 11)
        dup = f_spline([(0.0, 0.0), (0.5, 0.2), (0.5, 0.8), (1.0, 1.0)], x)
        same = f_spline([(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)], x)
        np.testing.assert_allclose(dup, same, atol=1e-12)
        np.testing.assert_allclose(f_spline([(0.4, 0.3)], x), 0.3)
        np.testing.assert_allclose(f_spline([(0.0, 0.1), (1.0, 0.9)], x), 0.1 + 0.8 * x, atol=1e-12)

    def test_constant_outside_first_and_last_point_and_clipped(self):
        x = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0])
        y = f_spline([(0.2, 0.3), (0.5, 0.9), (0.8, 0.4)], x)
        np.testing.assert_allclose(y[:3], 0.3)
        np.testing.assert_allclose(y[3:], 0.4)
        wild = f_spline([(0.0, 0.0), (0.3, 1.0), (0.6, 0.0), (0.7, 1.0), (1.0, 0.0)], np.linspace(0, 1, 500))
        self.assertGreaterEqual(float(wild.min()), 0.0)
        self.assertLessEqual(float(wild.max()), 1.0)

    def test_non_monotone_curve_is_allowed_and_applied_clipped(self):
        # 非単調(ユーザーの意図)は許し、出力だけを [0,1] に切る
        pl = [(0.0, 0.0), (0.3, 0.9), (0.6, 0.1), (1.0, 1.0)]
        d = np.array([0.15, 0.3, 0.45, 0.6, 0.8])
        out = run_curves(grey_image(core.srgb_eotf(d)), tonecurve=pl, tonecurve_preserve_color=False)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(core.srgb_oetf(out[0, :, 1]), f_spline(pl, d), atol=2e-3)
        self.assertGreater(float(f_spline(pl, 0.3)), float(f_spline(pl, 0.45)))   # 実際に下がる区間がある


# ---------------------------------------------------------------------------------------
# 2) 画像側: ハイライトが描いた通りに動く / WYSIWYG
class HighlightsRespondTest(unittest.TestCase):
    def test_midgrey_with_display_value_075_moves_by_the_drawn_amount(self):
        pl = TONE_SETS["example_a_highlight_flat"]
        grey = grey_image([core.srgb_eotf(0.75)])
        out = run_curves(grey, tonecurve=pl, tonecurve_preserve_color=True)
        got = float(core.srgb_oetf(out[0, 0, 1]))
        drawn = float(f_spline(pl, 0.75))                  # 描かれた値(0.85)
        self.assertAlmostEqual(got, drawn, delta=2e-3)
        self.assertGreater(got - 0.75, 0.03)                # 描かれた方向(上げ)に動く
        self.assertGreaterEqual(got, 0.84)                  # ハイライトが中間・シャドウの編集に十分追従する(自然境界だと 0.79 止まり)
        # シャドウの点だけ動かす(0.25 の点を 0.15 -> 0.35)と、ハイライトの描画も画像も変わる
        # (以前は描画は曲がるのに画像のハイライトは動かなかった)
        pl_b = TONE_SETS["example_b_shadow_up"]
        out_b = run_curves(grey, tonecurve=pl_b, tonecurve_preserve_color=True)
        got_b = float(core.srgb_oetf(out_b[0, 0, 1]))
        self.assertAlmostEqual(got_b, float(f_spline(pl_b, 0.75)), delta=2e-3)
        self.assertLess(got_b, 0.75 - 0.03)                 # 逆方向(下げ)
        self.assertGreater(got - got_b, 0.15)               # 描画の差(0.85 と 0.65 で 0.20)がそのまま画像に出る

    def test_same_on_scene_referred_source_with_shoulder(self):
        pl = TONE_SETS["example_a_highlight_flat"]
        with shoulder_config():
            y = grey_for_display(0.75, True)
            out = run_curves(grey_image([y]), scene_referred=True, tonecurve=pl)
            before = float(display_of(grey_image([y]), True)[0, 0, 1])
            after = float(display_of(out, True)[0, 0, 1])
        self.assertAlmostEqual(before, 0.75, delta=1e-4)
        self.assertAlmostEqual(after, float(f_spline(pl, 0.75)), delta=0.01)


class HighlightFollowsEditTest(unittest.TestCase):
    """(0.25, 0.15) と中間 0.5 を結ぶ編集に対し、表示値 0.75 のハイライトが 0.84 以上まで追従する(描画もエンジンも同じ)。"""

    def test_applied_tone_curve_at_display_075_is_at_least_084_and_drawing_matches(self):
        pl = [(0.0, 0.0), (0.25, 0.15), (0.5, 0.5), (1.0, 1.0)]
        self.assertGreaterEqual(float(f_spline(pl, 0.75)), 0.84)
        # 実際に適用される結果(表示値 0.75 のグレー)
        out = run_curves(grey_image([core.srgb_eotf(0.75)]), tonecurve=pl, tonecurve_preserve_color=False)
        self.assertGreaterEqual(float(core.srgb_oetf(out[0, 0, 1])), 0.84)
        # UI の描画(折れ線)も同じ値
        xs, ys = core.curve_polyline(pl, "spline")
        self.assertGreaterEqual(float(np.interp(0.75, xs, ys)), 0.84)
        np.testing.assert_allclose(ys, f_spline(pl, xs), atol=1e-12)

    def test_three_points_make_a_parabola_and_old_name_natural_is_still_accepted(self):
        pl = [(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)]
        np.testing.assert_allclose(f_spline(pl, np.array([0.25, 0.5, 0.75])), [0.4, 0.7, 0.9], atol=1e-9)
        x = np.linspace(0, 1, 33)
        np.testing.assert_allclose(core.eval_curve(pl, x, "natural"), f_spline(pl, x), atol=1e-12)


class WysiwygTest(unittest.TestCase):
    D = np.linspace(0.02, 0.98, 25)

    def _check(self, scene_referred, pl, preserve):
        grey = grey_image([grey_for_display(d, scene_referred) for d in self.D])
        with shoulder_config():
            out = run_curves(grey, scene_referred=scene_referred, tonecurve=pl, tonecurve_preserve_color=preserve)
            before = display_of(grey, scene_referred)[0, :, 1]
            after = display_of(out, scene_referred)[0, :, 1]
        np.testing.assert_allclose(before, self.D, atol=1e-4)
        np.testing.assert_allclose(after, f_spline(pl, before), atol=0.01)
        return before, after

    def test_neutral_grey_display_value_follows_the_curve(self):
        for scene_referred in (True, False):
            for name, pl in TONE_SETS.items():
                for preserve in (True, False):
                    with self.subTest(scene_referred=scene_referred, curve=name, preserve=preserve):
                        self._check(scene_referred, pl, preserve)

    def test_single_channel_curves_follow_the_curve(self):
        pl = TONE_SETS["s_curve"]
        for scene_referred in (True, False):
            grey = grey_image([grey_for_display(d, scene_referred) for d in self.D])
            with shoulder_config():
                out = run_curves(grey, scene_referred=scene_referred, tonecurve_green=pl)
                after = display_of(out, scene_referred)[0, :, 1]
                before = display_of(grey, scene_referred)[0, :, 1]
            with self.subTest(scene_referred=scene_referred):
                # 出力段の肩は輝度(RGB の混合)にゲインを掛けるので、1チャンネルだけ動かすカーブでは
                # 肩のあるソースの明部で表示値が少し(最大 ~0.02)ずれる。肩なしなら厳密
                np.testing.assert_allclose(after, f_spline(pl, before), atol=0.03 if scene_referred else 0.01)

    def test_shoulder_disabled_in_config_uses_plain_axis(self):
        pl = TONE_SETS["s_curve"]
        with shoulder_config(highlight_shoulder=False):
            grey = grey_image(core.srgb_eotf(self.D))
            out = run_curves(grey, scene_referred=True, tonecurve=pl)
            after = display_of(out, True)[0, :, 1]       # 肩 OFF なので出力段も sRGB エンコードだけ
        np.testing.assert_allclose(after, f_spline(pl, self.D), atol=2e-3)


# ---------------------------------------------------------------------------------------
# 3) 恒等 / 単調 / 連続
def _chart():
    hues = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    base = np.stack([0.55 + 0.4 * np.cos(hues), 0.55 + 0.4 * np.cos(hues - 2.1), 0.55 + 0.4 * np.cos(hues + 2.1)], -1)
    base = np.vstack([base, [[1, 1, 1], [0.5, 0.5, 0.5], [0.9, 0.1, 0.05], [0.05, 0.3, 0.9]]])
    ev = 2.0 ** np.linspace(-6, 6, 25)
    return (ev[:, None, None] * base[None, :, :]).astype(np.float32)


RAMP = np.geomspace(2.0 ** -12, 64.0, 3000).astype(np.float32)


class IdentityAndMonotoneTest(unittest.TestCase):
    IDENTITIES = {"two_points": [(0.0, 0.0), (1.0, 1.0)],
                  "extra_points": [(0.0, 0.0), (0.2, 0.2), (0.55, 0.55), (0.8, 0.8), (1.0, 1.0)]}

    def test_identity_curve_leaves_hdr_image_unchanged(self):
        grey = grey_image(RAMP)
        chart = _chart()
        for scene_referred in (True, False):
            for name, pl in self.IDENTITIES.items():
                for preserve in (True, False):
                    for label, img in (("grey", grey), ("chart", chart)):
                        with self.subTest(scene_referred=scene_referred, curve=name, preserve=preserve, image=label):
                            with shoulder_config():
                                out = run_curves(img, scene_referred=scene_referred, tonecurve=pl,
                                                 tonecurve_preserve_color=preserve)
                            np.testing.assert_allclose(out, img, rtol=1e-5, atol=0)

    def test_identity_single_channel_curves_leave_image_unchanged(self):
        chart = _chart()
        for scene_referred in (True, False):
            for key in ("tonecurve_red", "tonecurve_green", "tonecurve_blue"):
                with self.subTest(scene_referred=scene_referred, channel=key):
                    with shoulder_config():
                        out = run_curves(chart, scene_referred=scene_referred, **{key: self.IDENTITIES["extra_points"]})
                    np.testing.assert_allclose(out, chart, rtol=1e-5, atol=0)

    MONOTONE = {
        "gamma_up": [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)],
        "s_curve": [(0.0, 0.0), (0.3, 0.22), (0.7, 0.78), (1.0, 1.0)],
        "lifted_blacks": [(0.0, 0.1), (0.5, 0.6), (1.0, 0.9)],
        "dim_whites": [(0.0, 0.0), (1.0, 0.7)],
    }

    def test_monotone_curve_gives_monotone_output_without_jump_at_the_white(self):
        for scene_referred in (True, False):
            yw = YW if scene_referred else 1.0
            ramp = np.unique(np.concatenate([RAMP, np.float32([yw * (1 - 1e-4), yw, yw * (1 + 1e-4)])]))
            img = grey_image(ramp)
            for name, pl in self.MONOTONE.items():
                for preserve in (True, False):
                    with self.subTest(scene_referred=scene_referred, curve=name, preserve=preserve):
                        with shoulder_config():
                            out = run_curves(img, scene_referred=scene_referred, tonecurve=pl,
                                             tonecurve_preserve_color=preserve)[0, :, 1]
                        self.assertTrue(np.isfinite(out).all())
                        self.assertTrue((np.diff(out) >= 0).all(), "出力が単調非減少でない")
                        i = int(np.searchsorted(ramp, np.float32(yw)))
                        below, at, above = (float(out[i + k]) for k in (-1, 0, 1))
                        self.assertLess(abs(at - below) / at, 2e-3)
                        self.assertLess(abs(above - at) / at, 2e-3)

    def test_hdr_beyond_the_white_keeps_gradation_with_the_end_gain(self):
        pl = [(0.0, 0.0), (1.0, 0.8)]
        for scene_referred in (True, False):
            yw = YW if scene_referred else 1.0
            with shoulder_config():
                axis = curve_axis.axis_from_scene_referred(scene_referred)
                gain = float(curve_axis.axis_inverse(core.srgb_eotf(0.8), axis)) / yw
                x = np.float32([yw * 1.5, yw * 4, 64.0])
                out = run_curves(grey_image(x), scene_referred=scene_referred, tonecurve=pl, tonecurve_preserve_color=False)
            np.testing.assert_allclose(out[0, :, 0], x * gain, rtol=1e-4)

    def test_black_and_negative_values_are_continuous(self):
        pl = [(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)]
        for scene_referred in (True, False):
            axis = curve_axis.axis_from_scene_referred(scene_referred) if False else None
            with shoulder_config():
                axis = curve_axis.axis_from_scene_referred(scene_referred)
                lift = float(curve_axis.axis_inverse(core.srgb_eotf(0.1), axis))
                x = np.float32([-0.5, -1e-3, 0.0, 1e-9, 1e-7])
                out = run_curves(grey_image(x), scene_referred=scene_referred, tonecurve=pl, tonecurve_preserve_color=False)
            np.testing.assert_allclose(out[0, :, 0], x + lift, atol=1e-5)


class TableAccuracyTest(unittest.TestCase):
    def test_table_matches_direct_float64_mapping(self):
        pl = TONE_SETS["s_curve"]
        rng = np.random.default_rng(1)
        for scene_referred in (True, False):
            with shoulder_config():
                axis = curve_axis.axis_from_scene_referred(scene_referred)
            yw = curve_axis.axis_white(axis)
            y = 2.0 ** rng.uniform(-18, 5, 20000)
            d = curve_axis.display_value(y, axis)
            direct = np.where(y <= yw,
                              curve_axis.axis_inverse(core.srgb_eotf(f_spline(pl, d)), axis),
                              y * float(curve_axis.axis_inverse(core.srgb_eotf(f_spline(pl, 1.0)), axis)) / yw)
            table = curve_axis.build_tone_table(pl, axis)
            got = core.apply_tone_table(y.astype(np.float32), table).astype(np.float64)
            m = direct > 1e-6
            self.assertLess(float(np.max(np.abs(got[m] / direct[m] - 1))), 3e-4)

    def test_shoulder_inverse_is_exact_inverse_of_the_forward_mapping(self):
        p = hs.shoulder_params()
        y = np.geomspace(1e-5, p[3], 400)
        np.testing.assert_allclose(hs.shoulder_inverse(hs.shoulder_eval(y, p), p), y, rtol=1e-9)
        self.assertAlmostEqual(float(hs.shoulder_eval(p[3], p)), 1.0, places=12)
        self.assertAlmostEqual(float(hs.shoulder_inverse(1.0, p)), p[3], places=9)

    @perf
    def test_24mp_tone_curve_is_fast(self):
        with shoulder_config():
            axis = curve_axis.axis_from_scene_referred(True)
        table = curve_axis.build_tone_table(TONE_SETS["s_curve"], axis)
        rgb = (np.random.default_rng(0).random((6000, 4000, 3), dtype=np.float32) ** 3) * 2
        core.apply_luminance_tone_table(rgb[:16, :16], table)   # JIT ウォームアップ
        best = min(self._time(core.apply_luminance_tone_table, rgb, table) for _ in range(3))
        print(f"\n[24MP tone curve, luminance gain, shoulder axis] best of 3: {best * 1000:.0f} ms")
        self.assertLess(best, 0.12)

    @staticmethod
    def _time(fn, *args):
        t = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t


# ---------------------------------------------------------------------------------------
# 4) 軸がソースに依存する(ハッシュ / マスクレイヤー)
class AxisDependsOnSourceTest(unittest.TestCase):
    PL = TONE_SETS["s_curve"]

    def test_same_effect_instance_rebuilds_when_the_source_kind_changes(self):
        rgb = grey_image(np.geomspace(0.01, 8.0, 50))
        effect = CurvesEffect()
        with shoulder_config(), contextlib.redirect_stdout(io.StringIO()):
            a = np.array(effect.make_diff(rgb, {"tonecurve": self.PL, "scene_referred": False}, _efconfig(rgb)))
            b = np.array(effect.make_diff(rgb, {"tonecurve": self.PL, "scene_referred": True}, _efconfig(rgb)))
            c = np.array(effect.make_diff(rgb, {"tonecurve": self.PL, "scene_referred": False}, _efconfig(rgb)))
        self.assertGreater(float(np.max(np.abs(a / b - 1))), 0.02)   # 軸が違えば結果が違う
        np.testing.assert_array_equal(a, c)

    def test_shoulder_config_change_is_reflected(self):
        rgb = grey_image(np.geomspace(0.01, 8.0, 50))
        effect = CurvesEffect()
        param = {"tonecurve": self.PL, "scene_referred": True}
        with contextlib.redirect_stdout(io.StringIO()):
            with shoulder_config():
                a = np.array(effect.make_diff(rgb, param, _efconfig(rgb)))
            with shoulder_config(highlight_shoulder_white_ev=3.0):
                b = np.array(effect.make_diff(rgb, param, _efconfig(rgb)))
        self.assertGreater(float(np.max(np.abs(a / b - 1))), 0.01)

    def test_mask_layer_param_uses_the_source_kind_from_efconfig(self):
        # マスクレイヤーの param は scene_referred を持たない。pipeline が efconfig に入れた値で軸を決める
        rgb = grey_image(np.geomspace(0.01, 8.0, 50))
        with shoulder_config():
            ef = _efconfig(rgb)
            ef.scene_referred = True
            via_ef = run_curves(rgb, efconfig=ef, tonecurve=self.PL)
            direct = run_curves(rgb, scene_referred=True, tonecurve=self.PL)
            plain = run_curves(rgb, tonecurve=self.PL)
        np.testing.assert_array_equal(via_ef, direct)
        self.assertGreater(float(np.max(np.abs(via_ef / plain - 1))), 0.02)

    def test_pipeline_passes_source_kind_to_efconfig(self):
        src = open(os.path.join(ROOT, "pipeline.py"), encoding="utf-8").read()
        self.assertEqual(src.count("efconfig.scene_referred = highlight_shoulder.source_is_scene_referred(primary_param)"), 2)


# ---------------------------------------------------------------------------------------
# 5) グレーディング選択重み
class GradingWeightTest(unittest.TestCase):
    PL = [(0.0, 1.0), (0.3, 0.2), (0.6, 0.0), (1.0, 0.0)]
    WIDE = [(0.0, 0.0), (0.4, 0.8), (0.7, 0.3), (1.0, 1.0)]

    def _weights(self, scene_referred, pl, d_values, efconfig=None):
        eff = GradingEffect("1")
        param = {"switch_color_gradings": True, "grading1": pl, "grading1_hue": 0, "grading1_lum": 100,
                 "grading1_sat": 0, "scene_referred": scene_referred}
        grey = grey_image([grey_for_display(d, scene_referred) if d <= 1 else d for d in d_values])
        with shoulder_config():
            eff.make_diff(grey, param, efconfig or EffectConfig())
            _, log_lum = eff.compute_log_gains(grey)
        return log_lum[0, :, 0] / np.log(2.0)          # lum=100 -> +1EV: 重みそのもの

    def test_weight_at_display_value_d_equals_clip_pchip_of_d(self):
        d = np.array([0.02, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 0.98])
        axis = np.linspace(0, 1, 65536)
        for scene_referred in (True, False):
            for pl in (self.PL, self.WIDE):
                with self.subTest(scene_referred=scene_referred, pl=pl[1]):
                    expected = np.clip(np.interp(d, axis, core.calc_point_list_to_lut(pl)), 0, 1)
                    np.testing.assert_allclose(self._weights(scene_referred, pl, d), expected, atol=5e-4)

    def test_pchip_keeps_weights_inside_0_1_without_overshoot(self):
        d = np.linspace(0.0, 1.0, 101)
        for scene_referred in (True, False):
            w = self._weights(scene_referred, [(0.0, 0.0), (0.1, 1.0), (0.2, 0.0), (1.0, 0.0)], d)
            self.assertGreaterEqual(float(w.min()), -1e-6)
            self.assertLessEqual(float(w.max()), 1.0 + 1e-6)

    def test_hdr_beyond_the_white_uses_curve_end_value(self):
        for scene_referred in (True, False):
            yw = YW if scene_referred else 1.0
            w = self._weights(scene_referred, self.WIDE, [yw * 1.01, yw * 4, 64.0]) if False else None
            eff = GradingEffect("1")
            param = {"switch_color_gradings": True, "grading1": self.WIDE, "grading1_hue": 0, "grading1_lum": 100,
                     "grading1_sat": 0, "scene_referred": scene_referred}
            grey = grey_image([yw * 1.01, yw * 4, 64.0])
            with shoulder_config():
                eff.make_diff(grey, param, EffectConfig())
                _, log_lum = eff.compute_log_gains(grey)
            np.testing.assert_allclose(log_lum[0, :, 0] / np.log(2.0), 1.0, atol=5e-4)   # WIDE の終端 y = 1.0

    def test_efconfig_source_kind_overrides_for_mask_layers(self):
        d = np.array([0.5, 0.9])
        ef = EffectConfig()
        ef.scene_referred = True
        grey = grey_image([grey_for_display(v, True) for v in d])
        eff = GradingEffect("1")
        param = {"switch_color_gradings": True, "grading1": self.PL, "grading1_hue": 0, "grading1_lum": 100, "grading1_sat": 0}
        with shoulder_config():
            eff.make_diff(grey, param, ef)
            _, log_lum = eff.compute_log_gains(grey)
        axis = np.linspace(0, 1, 65536)
        expected = np.clip(np.interp(d, axis, core.calc_point_list_to_lut(self.PL)), 0, 1)
        np.testing.assert_allclose(log_lum[0, :, 0] / np.log(2.0), expected, atol=5e-4)


# ---------------------------------------------------------------------------------------
# 6) 移行
def _old_render(points, model, y):
    """旧処理(3.12.0: リニア軸 / 3.13.x: 知覚軸)の輝度→出力を、旧コードのまま写したもの。"""
    lut = core.calc_point_list_to_lut(points).astype(np.float64)
    axis = np.linspace(0, 1, lut.shape[0])
    y = np.asarray(y, dtype=np.float64)
    yc = np.clip(y, 0, 1)
    if model == curve_migration.MODEL_LINEAR:
        return np.where(y > 1, y * lut[-1], np.interp(yc, axis, lut))
    v = np.interp(core.srgb_oetf(yc), axis, lut)
    return np.where(y > 1, y * float(core.srgb_eotf(lut[-1])), core.srgb_eotf(v))


def _old_tonecurve(rgb, points, model, preserve):
    rgb = np.asarray(rgb, dtype=np.float32)
    if not preserve:
        return np.stack([_old_render(points, model, rgb[..., c]) for c in range(3)], -1).astype(np.float32)
    y = core.cvtColorRGB2Gray(rgb)
    y_out = _old_render(points, model, y).astype(np.float32)
    valid = y > np.float32(1e-6)
    gain = np.where(valid, y_out / np.where(valid, y, np.float32(1.0)), np.float32(1.0)).astype(np.float32)
    out = rgb * gain[..., np.newaxis]
    return np.where(valid[..., np.newaxis], out, y_out[..., np.newaxis]).astype(np.float32)


def _ev_error(new, old, floor=2.0 ** -10):
    new = np.asarray(new, dtype=np.float64).ravel()
    old = np.asarray(old, dtype=np.float64).ravel()
    m = (new > floor) & (old > floor)
    return np.abs(np.log2(new[m] / old[m]))


OLD_CURVES = {
    "s_curve": [(0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)],
    "s_curve_5pts": [(0.03, 0.0), (0.12, 0.05), (0.21, 0.13), (0.5, 0.49), (0.73, 0.72), (1.0, 1.0)],
    "shadow_lift": [(0.0, 0.05), (0.1, 0.25), (1.0, 1.0)],
    "crush": [(0.0, 0.0), (0.05, 0.0), (1.0, 1.0)],
    "highlight_roll": [(0.0, 0.0), (0.18, 0.3), (1.0, 1.0)],
    "darken": [(0.0, 0.0), (0.5, 0.3), (1.0, 0.8)],
}
MIGRATION_STATS = []


def _serialized(version, tone=None, grading=None, vs=None):
    pp = {}
    if tone is not None:
        pp["tonecurve"] = [list(p) for p in tone]
    if grading is not None:
        pp["grading1"] = [list(p) for p in grading]
    if vs is not None:
        pp["LumvsLum"] = [list(p) for p in vs]
        pp["HuevsHue"] = [list(p) for p in vs]
    ser = {"make": "Platypus", "primary_param": pp}
    if version is not None:
        ser["version"] = version
    return ser


class MigrationTest(unittest.TestCase):
    VERSIONS = (("3.12.0", curve_migration.MODEL_LINEAR), ("3.13.0", curve_migration.MODEL_PERCEPTUAL),
                ("3.13.1", curve_migration.MODEL_PERCEPTUAL))

    @classmethod
    def tearDownClass(cls):
        print("\n[tone migration |dEV|  (case: median / p99 / max / points old->new)]")
        for line in MIGRATION_STATS:
            print("  " + line)

    def _check(self, label, errs, n_old, n_new):
        med = float(np.median(errs))
        p99 = float(np.percentile(errs, 99))
        MIGRATION_STATS.append(f"{label}: {med:.4f} / {p99:.4f} / {float(errs.max()):.4f} / {n_old}->{n_new}")
        self.assertLess(med, 0.02, label)
        self.assertLess(p99, 0.15, label)

    def test_old_tone_curves_keep_their_look_on_ramp_and_chart(self):
        grey = grey_image(RAMP)
        chart = _chart()
        for version, model in self.VERSIONS:
            for scene_referred in (True, False):
                for name, old_pl in OLD_CURVES.items():
                    with shoulder_config():
                        ser = curve_migration.migrate_serialized(_serialized(version, tone=old_pl), scene_referred=scene_referred)
                    new_pl = ser["primary_param"]["tonecurve"]
                    self.assertEqual(ser["version"], curve_migration.CURVE_AXIS_VERSION)
                    for preserve in (True, False):
                        for label, img in (("ramp", grey), ("chart", chart)):
                            with self.subTest(version=version, scene_referred=scene_referred, curve=name,
                                              preserve=preserve, image=label):
                                old = _old_tonecurve(img, old_pl, model, preserve)
                                with shoulder_config():
                                    new = run_curves(img, scene_referred=scene_referred, tonecurve=new_pl,
                                                     tonecurve_preserve_color=preserve)
                                self._check(f"{version}/{'scene' if scene_referred else 'display'}/{name}/"
                                            f"{'keep' if preserve else 'rgb'}/{label}",
                                            _ev_error(new, old), len(old_pl), len(new_pl))

    def test_old_single_channel_curve_keeps_its_look(self):
        chart = _chart()
        for version, model in self.VERSIONS:
            for scene_referred in (True, False):
                old_pl = OLD_CURVES["s_curve"]
                ser = _serialized(version)
                ser["primary_param"]["tonecurve_red"] = [list(p) for p in old_pl]
                with shoulder_config():
                    new_pl = curve_migration.migrate_serialized(ser, scene_referred=scene_referred)["primary_param"]["tonecurve_red"]
                    new = run_curves(chart, scene_referred=scene_referred, tonecurve_red=new_pl)
                old = _old_tonecurve(chart, old_pl, model, False)
                with self.subTest(version=version, scene_referred=scene_referred):
                    self._check(f"{version}/{'scene' if scene_referred else 'display'}/red",
                                _ev_error(new[..., 0], old[..., 0]), len(old_pl), len(new_pl))
                    np.testing.assert_array_equal(new[..., 1:], chart[..., 1:])

    def test_old_grading_weights_are_reproduced(self):
        old_curves = {
            "shadows": [(0.0, 1.0), (0.3, 0.2), (1.0, 0.0)],
            "highlights": [(0.0, 0.0), (0.5, 0.1), (1.0, 1.0)],
            "default_line": [(0.0, 1.0), (1.0, 0.0)],
        }
        gray = np.geomspace(2.0 ** -12, 16.0, 3000)
        for version, model in self.VERSIONS:
            for scene_referred in (True, False):
                for name, old_pl in old_curves.items():
                    with shoulder_config():
                        ser = curve_migration.migrate_serialized(_serialized(version, grading=old_pl), scene_referred=scene_referred)
                        axis = curve_axis.axis_from_scene_referred(scene_referred)
                    new_pl = ser["primary_param"]["grading1"]
                    lut = core.calc_point_list_to_lut(old_pl).astype(np.float64)
                    ax = np.linspace(0, 1, lut.shape[0])
                    u = np.clip(gray, 0, 1) if model == curve_migration.MODEL_LINEAR else core.srgb_oetf(np.clip(gray, 0, 1))
                    old_w = np.clip(np.interp(u, ax, lut), 0, 1)
                    new_w = np.clip(curve_axis.sample_weight_table(gray, curve_axis.build_weight_table(new_pl, axis)), 0, 1)
                    with self.subTest(version=version, scene_referred=scene_referred, curve=name):
                        self._check(f"grading/{version}/{'scene' if scene_referred else 'display'}/{name}",
                                    np.abs(new_w - old_w) * GradingEffect.LUM_EV, len(old_pl), len(new_pl))

    def test_current_version_is_untouched_and_loading_twice_converts_once(self):
        tone = [[0.0, 0.0], [0.5, 0.35], [1.0, 1.0]]
        for version in ("3.14.0", "3.14.2", "4.0.0"):
            ser = _serialized(version, tone=tone, grading=tone, vs=[[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])
            self.assertIs(curve_migration.migrate_serialized(ser, scene_referred=True), ser)
        old = _serialized("3.12.0", tone=tone)
        first = curve_migration.migrate_serialized(old, scene_referred=False)
        second = curve_migration.migrate_serialized(old, scene_referred=False)
        self.assertEqual(first, second)
        self.assertEqual(old["primary_param"]["tonecurve"], tone)       # 入力は変更しない
        self.assertEqual(old["version"], "3.12.0")
        self.assertIs(curve_migration.migrate_serialized(first), first)  # 移行済み(版が付いた)は再変換しない

    def test_vs_curves_migrate_only_below_3_13_0(self):
        vs = [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]]
        lin = curve_migration.migrate_serialized(_serialized("3.12.0", vs=vs), scene_referred=True)["primary_param"]
        # 3.13.0 未満: LumvsLum は x だけ知覚軸へ(従来の変換)。Hue 系は触らない
        self.assertTrue(any(abs(px - float(core.srgb_oetf(0.5))) < 2e-4 and abs(py - 0.7) < 2e-4
                            for px, py in lin["LumvsLum"]))
        self.assertEqual(lin["HuevsHue"], vs)
        for version in ("3.13.0", "3.13.1"):
            perc = curve_migration.migrate_serialized(_serialized(version, vs=vs), scene_referred=True)["primary_param"]
            self.assertEqual(perc["LumvsLum"], vs)
            self.assertEqual(perc["HuevsHue"], vs)

    def test_scene_referred_axis_is_used_for_the_fit(self):
        # 肩ありと肩なしでは同じ旧カーブから別の点列になる(表示軸が違うため)
        tone = OLD_CURVES["s_curve"]
        with shoulder_config():
            a = curve_migration.migrate_serialized(_serialized("3.12.0", tone=tone), scene_referred=True)["primary_param"]["tonecurve"]
            b = curve_migration.migrate_serialized(_serialized("3.12.0", tone=tone), scene_referred=False)["primary_param"]["tonecurve"]
        self.assertNotEqual(a, b)
        # param の scene_referred / rgb_or_raw から判断する(引数なし)
        with shoulder_config():
            c = curve_migration.migrate_serialized(
                dict(_serialized("3.12.0", tone=tone), primary_param={"tonecurve": [list(p) for p in tone], "rgb_or_raw": "raw"})
            )["primary_param"]["tonecurve"]
        self.assertEqual(a, c)

    def test_params_deserialize_and_preset_paths_use_the_new_gate(self):
        import params
        class Editor:
            def serialize(self): return None
            def clear_mask(self): pass
            def deserialize(self, ser): pass
        tone = [[0.0, 0.0], [0.5, 0.35], [1.0, 1.0]]
        for version, converted in (("3.12.0", True), ("3.13.0", True), ("3.14.0", False)):
            param = {"crop_rect": (0, 0, 100, 80), "original_img_size": (100, 80), "scene_referred": False}
            with mock.patch.object(config, "get_preview_texture_side", return_value=1024):
                params.deserialize(_serialized(version, tone=tone), param, Editor(), load_heavy=False)
            self.assertEqual(param["tonecurve"] != tone, converted, version)
        import define
        # 現在のアプリ版が曲線軸の変更版より古いと、新しく保存したデータがまた変換されてしまう
        self.assertGreaterEqual(curve_migration.parse_version(define.VERSION),
                                curve_migration.parse_version(curve_migration.CURVE_AXIS_VERSION))


if __name__ == "__main__":
    unittest.main()
