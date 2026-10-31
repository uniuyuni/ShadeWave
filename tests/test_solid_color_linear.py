"""ベタ塗り(SolidColorEffect)の色が、カラーピッカーの表示色と一致することのゴールテスト。"""
import colorsys
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

import effects
from effects import EffectConfig
from effect_backends import colour_functions_adapter as colour_functions


def _param(h, l, s, opacity):
    return {'switch_solid_color': True, 'solid_color_hue': h, 'solid_color_lum': l,
            'solid_color_sat': s, 'solid_opacity': opacity}


def _fill(base, h, l, s, opacity):
    e = effects.SolidColorEffect()
    return np.asarray(e.make_diff(base, _param(h, l, s, opacity), EffectConfig()), np.float32)


class SolidColorLinearTest(unittest.TestCase):
    def test_full_opacity_matches_picker_colour_on_display(self):
        base = np.full((4, 4, 3), 0.3, np.float32)
        for h, l, s in [(0, 50, 100), (120, 50, 100), (210, 40, 60), (30, 70, 80), (300, 25, 50), (0, 50, 0), (0, 90, 20)]:
            out = _fill(base, h, l, s, 100)
            disp = colour_functions.RGB_to_RGB(
                out, 'ProPhoto RGB', 'sRGB', 'cat16', apply_cctf_encoding=True, apply_gamut_mapping=False)
            expect = np.array(colorsys.hls_to_rgb(h / 360, l / 100, s / 100))
            np.testing.assert_allclose(disp[0, 0], expect, atol=1.0 / 255, err_msg=f"hls={(h, l, s)}")

    def test_mid_grey_is_linear_0214(self):
        out = _fill(np.zeros((2, 2, 3), np.float32), 0, 50, 0, 100)
        np.testing.assert_allclose(out[0, 0], 0.214, atol=2e-3)

    def test_opacity_blend_is_linear_and_scales_hdr_base(self):
        base = np.full((2, 2, 3), 8.0, np.float32)  # HDR
        full = _fill(np.zeros_like(base), 0, 50, 0, 100)[0, 0]
        out = _fill(base, 0, 50, 0, 25)[0, 0]
        np.testing.assert_allclose(out, 8.0 * 0.75 + full * 0.25, rtol=1e-5)

    def test_zero_opacity_is_noop(self):
        e = effects.SolidColorEffect()
        self.assertIsNone(e.make_diff(np.zeros((2, 2, 3), np.float32), _param(0, 50, 0, 0), EffectConfig()))


if __name__ == '__main__':
    unittest.main()
