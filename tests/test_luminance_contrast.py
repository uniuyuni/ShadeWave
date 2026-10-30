"""輝度コントラスト(対数域ピボット)の基本性質。明示ピボット c を渡して結果の性質だけを見る。"""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cores import core


def _grey(values):
    v = np.asarray(values, dtype=np.float32)
    return np.repeat(v[:, None, None], 3, axis=2)


class LuminanceContrastTest(unittest.TestCase):
    def test_positive_contrast_expands_around_pivot(self):
        ramp = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype=np.float32)
        out = core.adjust_luminance_contrast(_grey(ramp), 50, c=0.5)[:, 0, 0]
        self.assertLess(out[2], ramp[2])
        self.assertAlmostEqual(float(out[5]), 0.5, places=5)
        self.assertGreater(out[9], ramp[9])

    def test_pivot_stays_fixed(self):
        img = np.full((4, 4, 3), 0.5, dtype=np.float32)
        for cf in (-100, -50, 50, 100):
            out = core.adjust_luminance_contrast(img, cf, c=0.5)
            np.testing.assert_allclose(out, img, rtol=1e-5, err_msg=cf)

    def test_dark_image_is_expanded_around_its_own_pivot(self):
        ramp = np.linspace(0.02, 0.4, 11, dtype=np.float32)
        out = core.adjust_luminance_contrast(_grey(ramp), 50, c=0.15)[:, 0, 0]
        self.assertLess(out[1], ramp[1])
        self.assertGreater(out[9], ramp[9])

    def test_pivot_defaults_to_image_estimate(self):
        # c を省略した時は画像から推定したピボットを使う(明示指定と同じ結果になる)
        ramp = np.linspace(0.02, 0.4, 64, dtype=np.float32)
        img = _grey(ramp)
        pivot = core.estimate_contrast_pivot(img)
        np.testing.assert_allclose(
            core.adjust_luminance_contrast(img, 50),
            core.adjust_luminance_contrast(img, 50, c=pivot), rtol=1e-6)

    def test_zero_contrast_returns_untouched_copy(self):
        img = _grey([0.0, 0.1, 2.0])
        out = core.adjust_luminance_contrast(img, 0, c=0.18)
        np.testing.assert_array_equal(out, img)
        self.assertIsNot(out, img)

    def test_luminance_contrast_preserves_channel_ratios(self):
        img = np.array([[[0.2, 0.4, 0.8]]], dtype=np.float32)
        for cf in (-100, 50):
            out = core.adjust_luminance_contrast(img, cf, c=0.3)
            self.assertAlmostEqual(float(out[0, 0, 0] / out[0, 0, 1]), 0.5, places=5)
            self.assertAlmostEqual(float(out[0, 0, 2] / out[0, 0, 1]), 2.0, places=5)

    def test_negative_contrast_lifts_dark_color_without_washing_out(self):
        img = np.array([[[0.12, 0.02, 0.02]]], dtype=np.float32)
        out = core.adjust_luminance_contrast(img, -50, c=0.5)
        self.assertGreater(out[0, 0, 0], img[0, 0, 0])
        self.assertGreater(out[0, 0, 1], img[0, 0, 1])
        self.assertGreater(out[0, 0, 0] - out[0, 0, 1], 0.05)

    def test_negative_contrast_protects_deep_black_from_lifting(self):
        img = np.full((1, 1, 3), 0.01, dtype=np.float32)
        out = core.adjust_luminance_contrast(img, -50, c=0.5)
        self.assertLess(float(out[0, 0, 0]), 0.05)

    def test_negative_contrast_keeps_black_point_fixed(self):
        img = np.zeros((1, 1, 3), dtype=np.float32)
        out = core.adjust_luminance_contrast(img, -100, c=0.5)
        np.testing.assert_array_equal(out, img)

    def test_output_is_float32(self):
        img = _grey([0.1, 0.5]).astype(np.float64)
        self.assertEqual(core.adjust_luminance_contrast(img, 40, c=0.18).dtype, np.float32)
        self.assertEqual(core.adjust_luminance_contrast(img, 0, c=0.18).dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
