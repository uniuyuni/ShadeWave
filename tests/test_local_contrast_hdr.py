"""Goal tests for HDR-safe, zoom-stable local contrast (clarity / texture / microcontrast)."""
import os
import pathlib
import sys
import unittest

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import local_contrast_adapter, local_contrast_reference

EFFECTS = ("apply_clarity", "apply_texture", "apply_microcontrast")


def _implementations():
    impls = {"reference": local_contrast_reference}
    status = local_contrast_adapter.backend_status()
    if status.backend == "effect_backends._local_contrast_metal":
        impls["adapter(metal)"] = local_contrast_adapter
    return impls


def _ev(a, b):
    return np.abs(np.log2(np.maximum(a, 1e-6)) - np.log2(np.maximum(b, 1e-6)))


def _textured_hdr(h, w, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.2 * np.exp2(5.0 * xx / w) * (1.0 + 0.5 * yy / h)  # 0.2 .. ~9 (HDR, 5 EV across)
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0)
    noise /= noise.std()
    fine = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
    fine /= fine.std()
    lum = base * (1.0 + 0.10 * noise + 0.05 * fine)
    img = np.stack([lum * 1.0, lum * 0.9, lum * 0.7], axis=-1)
    return np.ascontiguousarray(img.astype(np.float32))


class NoNewNegativesTest(unittest.TestCase):
    def _edge_images(self):
        checker = np.zeros((96, 128, 3), dtype=np.float32)
        checker[::2, :, :] = 0.0
        yy, xx = np.mgrid[0:96, 0:128]
        board = (((yy // 8) + (xx // 8)) % 2).astype(np.float32)
        checker[:] = (0.002 + board * 12.0)[..., None]
        edge = np.full((96, 128, 3), 0.01, dtype=np.float32)
        edge[:, 64:] = 20.0
        edge[:, :, 0] *= 1.3
        black = edge.copy()
        black[:20, :20] = 0.0
        return {"checker": checker, "edge": edge, "with_black": black}

    def test_no_negative_pixels_for_non_negative_input(self):
        for impl_name, impl in _implementations().items():
            for img_name, img in self._edge_images().items():
                for fn in EFFECTS:
                    for amount in (-1.0, -0.5, 0.5, 1.0):
                        with self.subTest(impl=impl_name, image=img_name, effect=fn, amount=amount):
                            out = getattr(impl, fn)(img, amount)
                            self.assertTrue(np.all(np.isfinite(out)))
                            self.assertGreaterEqual(float(out.min()), 0.0)


class ExposureInvarianceTest(unittest.TestCase):
    def test_effect_scales_with_exposure(self):
        img = _textured_hdr(128, 192)
        for impl_name, impl in _implementations().items():
            for fn in EFFECTS:
                for amount in (0.6, -0.6):
                    with self.subTest(impl=impl_name, effect=fn, amount=amount):
                        a = getattr(impl, fn)(img, amount)
                        b = getattr(impl, fn)(img * np.float32(4.0), amount) / np.float32(4.0)
                        rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-3)
                        self.assertLess(float(rel.max()), 1e-3)


class ZoomConsistencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = _textured_hdr(2048, 3072)

    def test_crop_with_reference_long_side_matches_full_result(self):
        y0, x0, ch, cw = 700, 1100, 512, 768
        crop = np.ascontiguousarray(self.full[y0:y0 + ch, x0:x0 + cw])
        for impl_name, impl in _implementations().items():
            for fn in EFFECTS:
                with self.subTest(impl=impl_name, effect=fn):
                    amount = 0.7
                    full_out = getattr(impl, fn)(self.full, amount)[y0:y0 + ch, x0:x0 + cw]
                    crop_out = getattr(impl, fn)(crop, amount, 3072.0)
                    d = _ev(crop_out, full_out)
                    self.assertLess(float(d.mean()), 0.01)
                    self.assertLess(float(np.percentile(d, 99)), 0.05)

    def test_without_reference_the_crop_differs_for_texture(self):
        # Sanity check of the problem itself: the old behaviour (radius from the crop) is not zoom stable.
        y0, x0, ch, cw = 700, 1100, 512, 768
        crop = np.ascontiguousarray(self.full[y0:y0 + ch, x0:x0 + cw])
        impl = local_contrast_reference
        full_out = impl.apply_texture(self.full, 0.7)[y0:y0 + ch, x0:x0 + cw]
        naive = impl.apply_texture(crop, 0.7)
        with_ref = impl.apply_texture(crop, 0.7, 3072.0)
        self.assertGreater(float(_ev(naive, full_out).mean()), 5 * float(_ev(with_ref, full_out).mean()))

    def test_downscaled_fit_view_matches_downscaled_full_result(self):
        small = cv2.resize(self.full, (768, 512), interpolation=cv2.INTER_AREA)
        for impl_name, impl in _implementations().items():
            for fn in EFFECTS:
                with self.subTest(impl=impl_name, effect=fn):
                    amount = 0.7
                    full_out = getattr(impl, fn)(self.full, amount)
                    expected = cv2.resize(full_out, (768, 512), interpolation=cv2.INTER_AREA)
                    actual = getattr(impl, fn)(np.ascontiguousarray(small), amount, 768.0)
                    # Compare the effect's gain, not the (resampling-dependent) image content.
                    gain_e = _ev(expected, cv2.resize(self.full, (768, 512), interpolation=cv2.INTER_AREA))
                    gain_a = _ev(actual, small)
                    d = np.abs(gain_e - gain_a)
                    self.assertLess(float(_ev(actual, expected).mean()), 0.02)
                    self.assertLess(float(d.mean()), 0.02)


class MetalParityTest(unittest.TestCase):
    def test_metal_matches_reference_on_hdr_texture(self):
        if "adapter(metal)" not in _implementations():
            self.skipTest("Metal local contrast backend unavailable")
        img = _textured_hdr(256, 384)
        for fn, amount in (("apply_clarity", 0.6), ("apply_texture", 0.6), ("apply_microcontrast", 0.6),
                           ("apply_clarity", -0.5), ("apply_texture", -0.5), ("apply_microcontrast", -0.5)):
            with self.subTest(effect=fn, amount=amount):
                ref = getattr(local_contrast_reference, fn)(img, amount, 1536.0)
                met = getattr(local_contrast_adapter, fn)(img, amount, 1536.0)
                d = _ev(met, ref)
                self.assertLess(float(d.mean()), 0.01)
                self.assertLess(float(np.percentile(d, 99)), 0.05)


if __name__ == "__main__":
    unittest.main()
