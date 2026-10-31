"""Vignette (positive amount) must never pull HDR values down toward 1.0."""
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import vignette_adapter, vignette_reference

DISP_INFO = (0.0, 0.0, 96.0, 64.0, 1.0)
CROP_RECT = (0.0, 0.0, 96.0, 64.0)
OFFSET = (0.0, 0.0)


def _paths():
    """Every implementation of the positive branch: numba reference, native direct, mask path."""
    def reference(img, amount):
        return vignette_reference.apply_vignette(img, amount, 80.0, DISP_INFO, CROP_RECT, OFFSET, 2.0)

    def native(img, amount):
        return vignette_adapter.apply_vignette(img, amount, 80.0, DISP_INFO, CROP_RECT, OFFSET, 2.0)

    def mask_path(img, amount):
        mask = vignette_adapter.create_vignette_mask(img.shape[0], img.shape[1], 80.0, DISP_INFO, CROP_RECT, OFFSET, 2.0)
        return vignette_adapter.apply_vignette_mask(img, mask, amount)

    return {"reference": reference, "native": native, "mask": mask_path}


def _mask(h, w):
    return vignette_adapter.create_vignette_mask(h, w, 80.0, DISP_INFO, CROP_RECT, OFFSET, 2.0)


class PositiveVignetteHdrTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.sdr = rng.random((64, 96, 3), dtype=np.float32)
        self.hdr = (rng.random((64, 96, 3), dtype=np.float32) * 12.0).astype(np.float32)

    def test_positive_vignette_never_lowers_any_pixel(self):
        for name, fn in _paths().items():
            for amount in (10.0, 50.0, 100.0):
                with self.subTest(path=name, amount=amount):
                    out = fn(self.hdr, amount)
                    self.assertGreaterEqual(float((out - self.hdr).min()), -1e-6)

    def test_hdr_pixel_at_corner_stays_put(self):
        img = np.full((64, 96, 3), 8.0, dtype=np.float32)
        mask = _mask(64, 96)
        self.assertGreater(float(mask[0, 0]), 0.99)  # corner is fully vignetted
        for name, fn in _paths().items():
            with self.subTest(path=name):
                out = fn(img, 100.0)
                np.testing.assert_allclose(out[0, 0], 8.0, rtol=1e-6)
                np.testing.assert_allclose(out, 8.0, rtol=1e-6)

    def test_values_up_to_one_match_the_old_formula(self):
        mask = _mask(64, 96)[..., None]
        for amount in (25.0, 100.0):
            expected = self.sdr + (1.0 - self.sdr) * (amount / 100.0) * mask
            for name, fn in _paths().items():
                with self.subTest(path=name, amount=amount):
                    np.testing.assert_allclose(fn(self.sdr, amount), expected, rtol=2e-5, atol=2e-6)

    def test_output_is_monotone_in_input(self):
        ramp = np.linspace(0.0, 10.0, 96, dtype=np.float32)
        img = np.broadcast_to(ramp[None, :, None], (64, 96, 3)).copy()
        for name, fn in _paths().items():
            with self.subTest(path=name):
                out = fn(img, 80.0)
                self.assertTrue(np.all(np.diff(out, axis=1) >= -1e-5))

    def test_negative_vignette_unchanged(self):
        mask = _mask(64, 96)[..., None]
        expected = self.hdr * (1.0 - 0.5 * mask)
        for name, fn in _paths().items():
            with self.subTest(path=name):
                np.testing.assert_allclose(fn(self.hdr, -50.0), expected, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
