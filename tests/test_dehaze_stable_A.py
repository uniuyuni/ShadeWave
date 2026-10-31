"""Dehaze: atmospheric light A must be injectable so zoomed crops match the full-image result."""
import os
import pathlib
import sys
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import dehaze_adapter, dehaze_reference


def _hazy_hdr(h=256, w=384, seed=11):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    haze = 0.25 + 0.55 * (yy / h)  # denser toward the bottom
    scene = cv2.GaussianBlur(rng.random((h, w, 3), dtype=np.float32), (0, 0), 3.0) * 1.2
    img = scene * (1.0 - haze[..., None]) + haze[..., None] * np.array([0.8, 0.85, 0.95], dtype=np.float32)
    img[20:30, 20:60] *= 4.0  # HDR highlight
    return np.ascontiguousarray(img.astype(np.float32))


def _impls():
    impls = {"reference": dehaze_reference.dehaze_image}
    if dehaze_adapter.backend_status().backend == "effect_backends._dehaze_metal":
        impls["adapter(metal)"] = dehaze_adapter.dehaze_image
    return impls


class DehazeStableAtmosphericLightTest(unittest.TestCase):
    def setUp(self):
        self.full = _hazy_hdr()
        self.y0, self.x0, self.ch, self.cw = 100, 120, 100, 160
        self.crop = np.ascontiguousarray(self.full[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw])
        self.A = dehaze_reference.estimate_atmospheric_light(self.full)

    def test_crop_with_full_image_A_equals_crop_of_full_result(self):
        for name, fn in _impls().items():
            with self.subTest(impl=name):
                full_out = fn(self.full, 0.4, self.A)[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
                crop_out = fn(self.crop, 0.4, self.A)
                # blur sigma is 0.5px (radius ~2): only a thin border depends on the crop.
                inner = (slice(4, -4), slice(4, -4))
                np.testing.assert_allclose(crop_out[inner], full_out[inner], rtol=0, atol=1e-5)

    def test_estimating_A_from_the_crop_gives_a_different_result(self):
        # Sanity check of the problem: A estimated from the visible region is not the full-image A.
        fn = dehaze_reference.dehaze_image
        full_out = fn(self.full, 0.4, self.A)[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
        crop_auto = fn(self.crop, 0.4)
        self.assertGreater(float(np.abs(crop_auto - full_out).mean()), 1e-3)

    def test_A_none_matches_internal_estimate(self):
        for name, fn in _impls().items():
            with self.subTest(impl=name):
                auto = fn(self.full, 0.4)
                none = fn(self.full, 0.4, None)
                np.testing.assert_array_equal(none, auto)
                own_A = dehaze_reference.estimate_atmospheric_light(self.full)
                explicit = fn(self.full, 0.4, own_A)
                np.testing.assert_allclose(explicit, auto, rtol=0, atol=2e-3)

    def test_negative_A_falls_back_to_estimation(self):
        for name, fn in _impls().items():
            with self.subTest(impl=name):
                auto = fn(self.full, 0.4)
                fallback = fn(self.full, 0.4, np.array([-1.0, 0.5, 0.5], dtype=np.float32))
                np.testing.assert_array_equal(fallback, auto)

    def test_estimate_atmospheric_light_is_plain_array_of_three(self):
        A = dehaze_adapter.estimate_atmospheric_light(self.full)
        self.assertEqual(np.asarray(A).shape, (3,))
        self.assertTrue(np.all(np.asarray(A) > 0))

    def test_metal_matches_reference_with_fixed_A(self):
        if "adapter(metal)" not in _impls():
            self.skipTest("Metal dehaze backend unavailable")
        ref = dehaze_reference.dehaze_image(self.full, 0.4, self.A)
        met = dehaze_adapter.dehaze_image(self.full, 0.4, self.A)
        self.assertLess(float(np.abs(ref - met).mean()), 1e-3)
        self.assertLess(float(np.percentile(np.abs(ref - met), 99)), 1e-2)

    def test_effect_uses_cached_A_while_zoomed(self):
        from effects import DehazeEffect
        from effects import EffectMode
        effect = DehazeEffect()
        param = {"switch_precence": True, "dehaze": 60}
        stable = SimpleNamespace(mode=EffectMode.EXPORT, is_zoomed=False, file_path="a.raw", upstream_hash=1)
        zoomed = SimpleNamespace(mode=EffectMode.PREVIEW if hasattr(EffectMode, "PREVIEW") else None,
                                 is_zoomed=True, file_path="a.raw", upstream_hash=1)
        full_out = effect.make_diff(self.full, param, stable)
        effect.reeffect()  # new frame (zoom): diff is dropped, the A estimate cache is kept
        crop_out = effect.make_diff(self.crop, param, zoomed)
        expected = np.asarray(full_out)[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
        inner = (slice(4, -4), slice(4, -4))
        np.testing.assert_allclose(np.asarray(crop_out)[inner], expected[inner], rtol=0, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
