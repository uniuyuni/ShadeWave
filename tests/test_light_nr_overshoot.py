"""軽量ノイズ除去が HDR の色エッジで入力レンジを超えないことのゴールテスト。"""
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import numpy as np

try:
    import effects
    from effects import EffectConfig, EffectMode
    from radiance_denoise.native import denoise_native  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")


def _run(img, its=100, col=100):
    e = effects.LightNoiseReductionEffect()
    cfg = EffectConfig()
    cfg.mode = EffectMode.EXPORT
    cfg.disp_info = (0, 0, img.shape[1], img.shape[0], 1.0)
    param = {'switch_light_noise_reduction': True,
             'light_noise_reduction': its, 'light_color_noise_reduction': col}
    return e.make_diff(img, param, cfg)


class LightNrOvershootTest(unittest.TestCase):
    def test_no_overshoot_on_hdr_colour_patches(self):
        colours = [(16, 0, 0), (0, 0, 16), (100, 100, 100), (8, 8, 0)]
        img = np.zeros((64, 64 * len(colours), 3), np.float32)
        for i, c in enumerate(colours):
            img[:, i * 64:(i + 1) * 64] = c
        out = _run(img)
        k = np.ones((5, 5), np.uint8)
        hi, lo = cv2.dilate(img, k), cv2.erode(img, k)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(float((out - hi).max()), 1e-4)
        self.assertGreaterEqual(float((out - lo).min()), -1e-4)

    def test_still_denoises(self):
        rng = np.random.default_rng(0)
        img = (0.18 + rng.normal(0, 0.02, (128, 128, 3))).astype(np.float32)
        out = _run(img, 60, 60)
        self.assertLess(float(out.std()), float(img.std()))


if __name__ == '__main__':
    unittest.main()
