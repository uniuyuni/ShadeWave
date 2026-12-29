"""RAW の自動露出 (cores.core.highlight_proxy_curve / calc_raw_auto_ev) の単体テスト。"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from types import SimpleNamespace
from unittest.mock import patch

from cores import core, decode_profile


def _aces_ratio(g):
    return min(g * (2.51 * g + 0.03) / (g * (2.43 * g + 0.59) + 0.14) / g, 1.0)


class HighlightProxyCurveTest(unittest.TestCase):
    def test_identity_below_055_and_aces_ratio_above_090(self):
        low = np.array([[[0.0, 0.1, 0.55], [0.3, 0.2, 0.1]]], np.float32)
        np.testing.assert_allclose(core.highlight_proxy_curve(low), low, rtol=0, atol=1e-7)
        high = np.array([[[0.9, 0.45, 0.2], [3.0, 1.5, 0.5]]], np.float32)
        out = core.highlight_proxy_curve(high)
        for i, g in enumerate((0.9, 3.0)):
            np.testing.assert_allclose(out[0, i], high[0, i] * _aces_ratio(g), rtol=1e-5)

    def test_continuous_and_leaves_the_input_untouched(self):
        g = np.linspace(0.0, 2.0, 4001, dtype=np.float32)
        img = np.repeat(g[None, :, None], 3, axis=2)
        before = img.copy()
        out = core.highlight_proxy_curve(img)
        np.testing.assert_array_equal(img, before)
        self.assertLess(np.abs(np.diff(out[0, :, 0])).max(), 2e-3)

    def test_chunked_ev_equals_the_ev_of_a_full_copy(self):
        img = np.random.default_rng(0).random((600, 9, 3), dtype=np.float32) * 2.0   # 256 行を超える
        full = core.highlight_proxy_curve(img)
        expect = core.calc_ev_from_image(core.normalize_image(full))[0]
        # 本体は float32 の平均、分割版は float64 の和なので丸めの分だけ違う
        self.assertAlmostEqual(core.calc_raw_auto_ev(img), expect, places=5)
        # 縦位置 (np.rot90 の view) は走査の向きを入れ替えるが値は同じ
        self.assertAlmostEqual(core.calc_raw_auto_ev(np.rot90(img)), expect, places=5)


class SunGlowTest(unittest.TestCase):
    def test_auto_ev_ignores_the_brightened_sun_and_the_image_keeps_it(self):
        plain = np.random.default_rng(0).random((40, 60, 3), dtype=np.float32)   # decode の向き
        lit = plain.copy()
        lit[5:25, 40:60] += 20.0
        raw = SimpleNamespace(color_matrix_prophoto=None,
                              pre_sun_glow={"origin": (2, 38), "rgb": plain[2:30, 38:60].copy()})
        for crop_rows, crop_cols, turns in ((40, 60, 0), (40, 60, 1), (20, 50, 1)):   # 横位置、縦位置、切り落としあり
            img = np.ascontiguousarray(np.rot90(lit[:crop_rows, :crop_cols], turns))
            kept = img.copy()
            with patch.object(decode_profile, "apply_chroma_stages", lambda raw, x, color_matrix: x):
                with decode_profile.without_sun_glow(raw, np.rot90(img, -turns)):
                    ev = core.calc_raw_auto_ev(img)
            self.assertAlmostEqual(ev, core.calc_raw_auto_ev(plain[:crop_rows, :crop_cols]), places=6)
            np.testing.assert_array_equal(img, kept)

    def test_nothing_happens_without_a_sun(self):
        for raw in (SimpleNamespace(pre_sun_glow=None), SimpleNamespace()):   # 後者は古い libraw_enhanced
            img = np.ones((4, 4, 3), np.float32)
            with decode_profile.without_sun_glow(raw, img):
                np.testing.assert_array_equal(img, 1.0)


if __name__ == "__main__":
    unittest.main()
