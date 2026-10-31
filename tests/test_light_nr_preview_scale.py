"""軽量ノイズ除去: 全体表示プレビューが縮小書き出しに近い見た目になることのゴールテスト。"""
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
    from radiance_denoise.native import denoise_native
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

PARAM = {'switch_light_noise_reduction': True,
         'light_noise_reduction': 60, 'light_color_noise_reduction': 60}


def _run(img, scale, mode):
    e = effects.LightNoiseReductionEffect()
    cfg = EffectConfig()
    cfg.mode = mode
    cfg.disp_info = (0, 0, img.shape[1], img.shape[0], scale)
    return np.asarray(e.make_diff(img, dict(PARAM), cfg), np.float32)


def _noisy_scene(size=512, seed=3):
    """なだらかな階調+テクスチャ+エッジのリニア画像へ Poisson-Gaussian ノイズを載せる。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    base = 0.05 + 0.5 * (0.5 + 0.5 * np.sin(6 * x + 3 * y))
    base = np.where(x > 0.6, base * 3.0, base)
    clean = np.stack([base, base * 0.8, base * 0.6], -1).astype(np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 0.03, clean.shape).astype(np.float32), (0, 0), 2.0)
    clean = np.clip(clean * (1 + tex), 1e-3, None)
    gain = 400.0
    noisy = rng.poisson(clean * gain).astype(np.float32) / gain + rng.normal(0, 0.004, clean.shape)
    return np.clip(noisy, 1e-4, None).astype(np.float32)


def _luma(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def _mean_abs_dlog2(a, b):
    return float(np.mean(np.abs(np.log2(np.maximum(_luma(a), 1e-4)) - np.log2(np.maximum(_luma(b), 1e-4)))))


class LightNrPreviewScaleTest(unittest.TestCase):
    def test_fit_preview_closer_to_downscaled_export_than_linear_scaling(self):
        noisy = _noisy_scene()
        scale = 0.25
        small = cv2.resize(noisy, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        export_small = cv2.resize(_run(noisy, 1.0, EffectMode.EXPORT), None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA)
        preview = _run(small, scale, EffectMode.PREVIEW)
        # 旧実装: 強さを表示倍率に比例させる
        its = PARAM['light_noise_reduction'] * scale
        col = PARAM['light_color_noise_reduction'] * scale
        old = np.asarray(denoise_native(small, its, col), np.float32)
        k = np.ones((5, 5), np.uint8)
        old = np.minimum(np.maximum(old, cv2.erode(small, k)), cv2.dilate(small, k))
        new_err = _mean_abs_dlog2(preview, export_small)
        old_err = _mean_abs_dlog2(old, export_small)
        self.assertLess(new_err, old_err, f"new={new_err:.5f} old={old_err:.5f}")

    def test_export_strength_unchanged(self):
        noisy = _noisy_scene(256)
        out = _run(noisy, 1.0, EffectMode.EXPORT)
        ref = np.asarray(denoise_native(noisy, PARAM['light_noise_reduction'],
                                        PARAM['light_color_noise_reduction']), np.float32)
        k = np.ones((5, 5), np.uint8)
        ref = np.minimum(np.maximum(ref, cv2.erode(noisy, k)), cv2.dilate(noisy, k))
        self.assertLess(float(np.abs(out - ref).max()), 1e-6)


if __name__ == '__main__':
    unittest.main()
