"""アンシャープマスク (HDR 対応・log 輝度ゲイン) のゴールテスト。"""
import os
import pathlib
import sys
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import numpy as np
from _perf import perf

try:
    import effects
    from effects import EffectConfig, EffectMode
    from cores import core
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _checker(lo=0.02, hi=8.0, n=8, size=128):
    yy, xx = np.mgrid[:size, :size]
    m = ((yy // n + xx // n) % 2).astype(np.float32)
    v = lo + (hi - lo) * m
    return np.repeat(v[..., None], 3, 2).astype(np.float32)


def _hp_std(img, s=3.0):
    ly = np.log2(np.maximum(img @ LUMA, 1e-6))
    return float(np.std(ly - cv2.GaussianBlur(ly, (0, 0), s)))


def _tex(h=256, w=256, seed=0):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5) * 2
    return (0.18 * np.exp2(n))[..., None].repeat(3, 2).astype(np.float32) * np.array([1, .9, .8], np.float32)


class UnsharpCoreTest(unittest.TestCase):
    def test_no_new_negatives_on_hdr_edges(self):
        for amount in (0.5, 1.5):
            for sigma in (0.5, 1.5, 3.0):
                for img in (_checker(), _checker(0.0, 100.0)):
                    out = core.unsharp_mask(img, amount, sigma)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertGreaterEqual(float(out.min()), 0.0)

    def test_overshoot_limited_to_half_ev_beyond_neighbourhood(self):
        # 明るい HDR エッジでも、近傍 3x3 の最大輝度の +0.5EV を超えて持ち上げない(大きなハローを出さない)。
        img = _checker(0.02, 100.0)
        out = core.unsharp_mask(img, 1.5, 3.0)
        y_in = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        y_out = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        k = np.ones((3, 3), np.uint8)
        self.assertLessEqual(float((y_out / cv2.dilate(y_in, k)).max()), 2 ** 0.5 * 1.001)
        self.assertGreaterEqual(float((y_out / cv2.erode(y_in, k)).min()), 2 ** -0.5 / 1.001)

    def test_exposure_invariant(self):
        img = _tex()
        a = core.unsharp_mask(img, 1.0, 2.0)
        b = core.unsharp_mask(img * 4, 1.0, 2.0) / 4
        np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-6)

    def test_detail_increases_with_amount(self):
        img = _tex()
        stds = [_hp_std(core.unsharp_mask(img, a, 2.0)) for a in (0.0, 0.5, 1.0, 1.5)]
        self.assertTrue(all(b > a for a, b in zip(stds, stds[1:])), stds)

    def test_hue_unchanged(self):
        img = _tex()
        out = core.unsharp_mask(img, 1.5, 2.0)
        r0 = img[..., 0] / img[..., 1]
        r1 = out[..., 0] / out[..., 1]
        np.testing.assert_allclose(r1, r0, rtol=1e-4)

    @perf
    def test_fast_24mp(self):
        img = np.random.default_rng(0).uniform(0, 4, (4000, 6000, 3)).astype(np.float32)
        core.unsharp_mask(img[:64, :64], 1.0, 1.0)  # warm-up
        t = time.perf_counter()
        core.unsharp_mask(img, 1.0, 2.0)
        self.assertLess(time.perf_counter() - t, 0.3)


class UnsharpEffectTest(unittest.TestCase):
    def _run(self, img, disp_scale):
        e = effects.UnsharpMaskEffect()
        cfg = EffectConfig()
        cfg.mode = EffectMode.EXPORT
        cfg.disp_info = (0, 0, img.shape[1], img.shape[0], disp_scale)
        out = e.make_diff(img, {'switch_unsharp_mask': True, 'unsharp_mask_amount': 80,
                                'unsharp_mask_sigma': 60}, cfg)
        return out

    def test_fit_preview_matches_export(self):
        rng = np.random.default_rng(5)
        n = cv2.GaussianBlur(rng.normal(0, 1, (1024, 1536)).astype(np.float32), (0, 0), 6.0) * 12
        n += cv2.GaussianBlur(rng.normal(0, 1, (1024, 1536)).astype(np.float32), (0, 0), 20.0) * 30
        full = (0.18 * np.exp2(n))[..., None].repeat(3, 2).astype(np.float32)
        small = cv2.resize(full, (384, 256), interpolation=cv2.INTER_AREA)
        exp = self._run(full, 1.0)
        prev = self._run(small, 0.25)
        exp_s = cv2.resize(exp, (384, 256), interpolation=cv2.INTER_AREA)
        dev = np.abs(np.log2(exp_s @ LUMA) - np.log2(prev @ LUMA))
        self.assertLess(float(dev.mean()), 0.05)

    def test_sigma_depends_on_display_scale(self):
        img = _tex()
        a = self._run(img, 1.0)
        b = self._run(img, 0.25)
        self.assertFalse(np.allclose(a, b))


if __name__ == '__main__':
    unittest.main()
