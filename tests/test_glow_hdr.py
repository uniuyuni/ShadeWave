"""Glow / Airy Glow / Orton must behave sanely on HDR (>1.0) data (goal-based)."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _hdr_pipeline_helper import run_pipeline
from cores import core

AIRY = {"airy_glow": 50}
GLOW = {"glow_black": 50, "glow_gauss": 50, "glow_opacity": 100}
ORTON = {"orton_intensity": 100}


def _hdr_texture(seed=0, size=96):
    rng = np.random.default_rng(seed)
    img = np.empty((size, size, 3), np.float32)
    img[:, : size // 2] = 0.18
    img[:, size // 2:] = 4.0
    tex = 1.0 + 0.08 * rng.uniform(-1, 1, (size, size, 1)).astype(np.float32)
    return (img * tex).astype(np.float32)


def _sdr_image(seed=1, size=96):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.05, 0.9, size, dtype=np.float32)
    img = np.tile(x[None, :, None], (size, 1, 3))
    img = img * (1.0 + 0.1 * rng.uniform(-1, 1, (size, size, 3)).astype(np.float32))
    return np.clip(img, 0.01, 0.9).astype(np.float32)


def _ev(a, b):
    return np.log2(np.maximum(a, 1e-4)) - np.log2(np.maximum(b, 1e-4))


class GlowHdrTest(unittest.TestCase):
    def test_scale_behaviour(self):
        img = _hdr_texture()
        for name, p in (("airy", AIRY), ("glow", GLOW)):
            r1 = run_pipeline(img, p)
            r4 = run_pipeline(img * 4.0, p) / 4.0
            d = np.mean(np.abs(_ev(r4, r1)))
            self.assertLess(d, 0.3, f"{name}: exposure-scale dependence {d:.3f} EV")

    def test_flat_hdr_does_not_explode(self):
        flat = np.full((64, 64, 3), 100.0, np.float32)
        r = run_pipeline(flat, {"airy_glow": 100})
        self.assertLess(float(r.max()), 3.5 * 100.0)

    def test_extreme_hdr_stays_proportional(self):
        # 白点推定に上限があると、それを超える明るさで screen の 2 乗項が戻って発散する。
        # 明るさが 100 でも 10000 でも、出力/入力の倍率は同じ (≦3.5倍) であること。
        ratios = []
        for v in (100.0, 10000.0):
            flat = np.full((64, 64, 3), v, np.float32)
            ratios.append(float(run_pipeline(flat, {"airy_glow": 100}).max()) / v)
        self.assertLess(max(ratios), 3.5)
        self.assertAlmostEqual(ratios[0], ratios[1], delta=0.05)

    def test_orton_does_not_amplify_flat_hdr(self):
        flat = np.full((64, 64, 3), 100.0, np.float32)
        r = run_pipeline(flat, ORTON)
        self.assertLessEqual(float(r.max()), 100.0 * 1.001)

    def test_no_nan_inf(self):
        for p in (AIRY, GLOW, ORTON):
            for img in (_hdr_texture(), _hdr_texture() * 50.0, _sdr_image()):
                r = run_pipeline(img, p)
                self.assertTrue(np.isfinite(r).all(), p)

    def test_sdr_matches_old_formula(self):
        img = _sdr_image()
        old = lambda base, over, white=1.0: base + over + base * over
        for name, p, tol in (("airy", {"airy_glow": 50}, 0.1), ("glow", GLOW, 0.1)):
            new = run_pipeline(img, p)
            with mock.patch.object(core, "blend_screen", old):
                ref = run_pipeline(img, p)
            d = np.percentile(np.abs(_ev(new, ref)), 99)
            self.assertLess(d, tol, f"{name}: {d:.3f} EV vs old formula")


if __name__ == "__main__":
    unittest.main()
