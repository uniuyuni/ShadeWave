"""書き出しの量子化 (丸め) と EXR のリサイズ/シャープのゴールテスト。"""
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
    import export
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")


def _hdr_image(seed=0):
    rng = np.random.default_rng(seed)
    img = rng.uniform(0, 1, (96, 128, 3)).astype(np.float32) * 0.5
    img[20:60, 30:90] = 100.0
    img[60:80, 10:40] = (100.0, 0.0, 0.0)
    img[5:15, 100:120] = (0.0, 100.0, 50.0)
    return img


class QuantizeTest(unittest.TestCase):
    def _ramp(self):
        return np.linspace(0, 1, 200001, dtype=np.float32).reshape(-1, 1, 1).repeat(3, 2)

    def test_unbiased_rounding(self):
        ramp = self._ramp()
        for fmt, scale in (('.JPG', 255.0), ('.TIF', 65535.0)):
            q = export._quantize_export_image(ramp, fmt, False)
            err = q.astype(np.float64) - ramp.astype(np.float64) * scale
            self.assertLess(abs(err.mean()), 0.01, fmt)
            self.assertLessEqual(np.abs(err).max(), 0.5 + 1e-2, fmt)  # float32 error
            self.assertEqual(int(q[-1, 0, 0]), int(scale))
            self.assertEqual(int(q[0, 0, 0]), 0)


class ExrHdrTest(unittest.TestCase):
    def test_exr_resize_stays_in_range(self):
        img = _hdr_image()
        for rs in ('50%', '200%'):
            out = export._prepare_output_array(img, '.EXR', rs, 0, False)
            self.assertGreaterEqual(float(out.min()), 0.0, rs)
            self.assertLessEqual(float(out.max()), 100.0 + 1e-3, rs)

    def test_exr_sharpen_stays_in_range(self):
        img = _hdr_image()
        for sh in (1, 2):
            for rs in ('', '50%'):
                out = export._prepare_output_array(img, '.EXR', rs, sh, False)
                self.assertGreaterEqual(float(out.min()), 0.0, (sh, rs))
                self.assertLessEqual(float(out.max()), 100.0 + 1e-3, (sh, rs))

    def test_exr_sharpen_still_sharpens(self):
        rng = np.random.default_rng(1)
        img = cv2.GaussianBlur(rng.uniform(0, 1, (64, 64, 3)).astype(np.float32), (0, 0), 2)
        out = export._prepare_output_array(img, '.EXR', '', 2, False)
        self.assertGreater(float(out.std()), float(img.std()))

    def test_sdr_identical_to_old_formula(self):
        img = _hdr_image()
        img = np.clip(img, 0, 1)
        for fmt in ('.TIF', '.JPG'):
            for rs in ('', '50%', '150%'):
                for sh in (0, 1.5):
                    out = export._prepare_output_array(img, fmt, rs, sh, False)
                    x = img
                    if rs:
                        s = float(rs[:-1]) / 100
                        h, w = x.shape[:2]
                        x = cv2.resize(x, (max(1, round(w * s)), max(1, round(h * s))),
                                       interpolation=cv2.INTER_LANCZOS4)
                    if sh > 0:
                        b = cv2.GaussianBlur(x, (0, 0), sigmaX=sh, sigmaY=sh)
                        x = x + (x - b)
                    x = np.clip(x, 0, 1)
                    ref = (np.round(x * 65535).astype(np.uint16) if fmt == '.TIF'
                           else np.round(x * 255).astype(np.uint8))
                    np.testing.assert_array_equal(out, ref)


if __name__ == '__main__':
    unittest.main()
