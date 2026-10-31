import colorsys
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from effects import CurvesEffect, EffectConfig, GradingEffect


ALL_RANGE = [[0.0, 1.0], [1.0, 1.0]]          # 全輝度で blend=1
# 暗部ほど blend=1。x は知覚軸(sRGBエンコード後)で、0.2 まで(=リニア約0.033まで)は blend=1 の平らな区間
SHADOWS = [[0.0, 1.0], [0.2, 1.0], [0.6, 0.0], [1.0, 0.0]]
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _grading(numstr, hue=0, lum=50, sat=0, points=None):
    return {
        'grading' + numstr: points,
        'grading' + numstr + '_hue': hue,
        'grading' + numstr + '_lum': lum,
        'grading' + numstr + '_sat': sat,
    }


def _run(rgb, **gradings):
    """実際の処理経路(CurvesEffect -> pipeline.pipeline_curve)で適用した結果を返す。"""
    param = {'switch_color_gradings': True}
    for g in gradings.values():
        param.update(g)
    efconfig = EffectConfig()
    efconfig.disp_info = (0, 0, rgb.shape[1], rgb.shape[0], 1.0)
    out = CurvesEffect().make_diff(np.asarray(rgb, dtype=np.float32), param, efconfig)
    return rgb if out is None else np.asarray(out)


def _hue_deg(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b))


def _skin_ramp():
    # 肌色(オレンジ)の暗部〜明部ランプ。0.005 という深い暗部も含む。
    base = np.array([1.0, 0.6, 0.3], dtype=np.float32)
    levels = np.geomspace(0.005, 0.4, 32).astype(np.float32)
    return (levels[:, None] * base[None, :])[None, :, :]


class ColorGradingGoalTest(unittest.TestCase):
    def test_neutral_settings_change_nothing(self):
        rgb = _skin_ramp()
        out = _run(rgb, g1=_grading("1", hue=180, lum=50, sat=0, points=ALL_RANGE))
        np.testing.assert_array_equal(out, rgb)

    def test_deep_shadows_never_go_negative_or_flip_hue(self):
        # OK: 暗部にシアン系を最大でかけても負値にならず、オレンジが反対色(シアン)まで反転しない。
        #     また blend がほぼ 1 の深い暗部同士では、暗さによって色相が変わらない。
        # (リニア加算版ではここで R が負になり、暗い画素ほど色相が約180°反転していた)
        rgb = _skin_ramp()
        out = _run(rgb, g1=_grading("1", hue=180, lum=50, sat=100, points=SHADOWS))
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(float(out.min()), 0.0)
        hue_in = _hue_deg(rgb)
        hue_out = _hue_deg(out)
        dh = np.abs(((hue_out - hue_in + 180.0) % 360.0) - 180.0)
        self.assertLess(float(dh.max()), 150.0)
        deep = (rgb @ LUMA) < 0.02
        self.assertGreaterEqual(int(deep.sum()), 4)
        spread = np.abs(((hue_out[deep] - hue_out[deep][0] + 180.0) % 360.0) - 180.0)
        self.assertLess(float(spread.max()), 5.0)

    def test_result_scales_exactly_with_exposure(self):
        # OK: 全域 blend=1 なら、入力を k 倍すると出力もちょうど k 倍(色相・彩度が露出で変わらない)。
        rgb = _skin_ramp()
        g = dict(g1=_grading("1", hue=200, lum=65, sat=70, points=ALL_RANGE),
                 g2=_grading("2", hue=40, lum=45, sat=50, points=ALL_RANGE))
        out1 = _run(rgb, **g)
        for k in (0.25, 4.0):
            outk = _run(rgb * np.float32(k), **g)
            np.testing.assert_allclose(outk, out1 * np.float32(k), rtol=1e-4, atol=1e-7)

    def test_color_tints_gray_toward_hue_and_keeps_luminance(self):
        # OK: lum=50 で灰色にかけると輝度はそのまま、指定した色相の方向へ色づく。
        rgb = np.full((1, 4, 3), 0.18, dtype=np.float32)
        for hue in (0, 120, 210):
            out = _run(rgb, g1=_grading("1", hue=hue, lum=50, sat=60, points=ALL_RANGE))
            np.testing.assert_allclose(out @ LUMA, rgb @ LUMA, rtol=1e-4)
            self.assertGreater(float(np.ptp(out[0, 0])), 0.01)
            target = np.array(colorsys.hls_to_rgb(hue / 360.0, 0.5, 0.6), dtype=np.float32)
            dh = abs(((_hue_deg(out[0, 0]) - _hue_deg(target) + 180.0) % 360.0) - 180.0)
            self.assertLess(float(dh), 1.0)

    def test_lum_slider_changes_brightness_without_color(self):
        # OK: sat=0 で lum だけ動かすと色比率はそのまま明るさだけ変わる(lum=100 で +1EV)。
        rgb = _skin_ramp()
        out = _run(rgb, g1=_grading("1", hue=123, lum=100, sat=0, points=ALL_RANGE))
        np.testing.assert_allclose(out, rgb * 2.0, rtol=1e-5)
        out = _run(rgb, g1=_grading("1", hue=123, lum=0, sat=0, points=ALL_RANGE))
        np.testing.assert_allclose(out, rgb * 0.5, rtol=1e-5)

    def test_two_gradings_are_order_independent(self):
        # OK: grading1 と grading2 の設定を入れ替えても結果が一致する。
        rgb = _skin_ramp()
        a = dict(hue=20, lum=60, sat=50, points=SHADOWS)
        b = dict(hue=200, lum=40, sat=80, points=[[0.0, 0.0], [0.5, 0.0], [1.0, 1.0]])
        out_ab = _run(rgb, g1=_grading("1", **a), g2=_grading("2", **b))
        out_ba = _run(rgb, g1=_grading("1", **b), g2=_grading("2", **a))
        np.testing.assert_allclose(out_ab, out_ba, rtol=1e-5, atol=1e-8)

    def test_grading_only_affects_selected_tonal_range(self):
        # OK: シャドウ用カーブ(gray>=0.5 で blend=0)なら明部は変わらない。
        rgb = np.array([[[0.9, 0.7, 0.5]]], dtype=np.float32)
        out = _run(rgb, g1=_grading("1", hue=180, lum=80, sat=100, points=SHADOWS))
        np.testing.assert_allclose(out, rgb, rtol=1e-6)


class GradingEffectParamTest(unittest.TestCase):
    def test_zero_saturation_and_center_lum_produce_no_diff(self):
        effect = GradingEffect("1")
        param = dict(switch_color_gradings=True, **_grading("1", hue=180, lum=50, sat=0))
        self.assertIsNone(effect.make_diff(np.zeros((2, 2, 3), np.float32), param, None))


if __name__ == '__main__':
    unittest.main()
