"""RAW の自動露出 (cores.core.highlight_proxy_curve / calc_raw_auto_ev) の単体テスト。"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cores import core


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
        lo, hi = float(full.min()), float(full.max())
        expect = np.log2(0.5 / ((full.sum(dtype=np.float64) / full.size - lo) / (hi - lo)))
        self.assertAlmostEqual(core.calc_raw_auto_ev(img), float(expect), places=10)


if __name__ == "__main__":
    unittest.main()
