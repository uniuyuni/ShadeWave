"""RGB -> HLC -> RGB must be an identity when nothing is edited (goal-based)."""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _hdr_pipeline_helper import run_pipeline
from cores import hlsrgb


def _roundtrip(rgb):
    rgb = np.ascontiguousarray(rgb, np.float32).reshape(1, -1, 3)
    hlcg = hlsrgb.rgb_to_hlc_gain(rgb)
    return hlsrgb.hlc_gain_to_rgb_ref(hlcg, hlcg.copy())[0]


class HlcRoundTripTest(unittest.TestCase):
    def test_primaries_secondaries_and_hdr_gains(self):
        base = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1),
                (1, 1, 1), (0.2, 0.6, 0.02)]
        cols = []
        for g in (0.01, 0.5, 1.0, 8.0, 100.0):
            cols += [tuple(np.array(c) * g) for c in base]
        rng = np.random.default_rng(0)
        cols += list(rng.uniform(0.0, 1.0, (500, 3)) * rng.choice([0.1, 1, 10], (500, 1)))
        # random colours with one channel exactly zero
        z = rng.uniform(0.0, 5.0, (200, 3)); z[np.arange(200), rng.integers(0, 3, 200)] = 0
        cols += list(z)
        cols = np.array(cols, np.float32)
        out = _roundtrip(cols)
        tol = 1e-5 * np.maximum(cols.max(axis=1, keepdims=True), 1e-3)
        bad = np.abs(out - cols) > tol
        self.assertFalse(bad.any(), f"worst {np.abs(out-cols).max():.3g} at {cols[bad.any(1)][:3]}")

    def test_unrelated_hls_change_keeps_pure_patches(self):
        patches = [(1, 1, 0), (0, 0, 1), (1, 0, 0), (8, 8, 0), (0.2, 0.6, 0.02)]
        img = np.zeros((32, 32 * len(patches), 3), np.float32)
        for i, c in enumerate(patches):
            img[:, i * 32:(i + 1) * 32] = c
        ref = run_pipeline(img, {})
        out = run_pipeline(img, {"hls_purple_hue": 1})
        for i in range(len(patches)):
            a = out[:, i * 32:(i + 1) * 32]
            b = ref[:, i * 32:(i + 1) * 32]
            tol = 1e-4 * max(float(b.max()), 1.0)
            self.assertLess(float(np.abs(a - b).max()), tol, f"patch {patches[i]}")

    def test_saturation_boost_monotone_nonnegative(self):
        n = 64
        s = np.linspace(0.0, 1.0, n, dtype=np.float32)
        img = np.zeros((8, n, 3), np.float32)
        img[..., 0] = 0.6
        img[..., 1] = (0.6 - 0.5 * s)[None]
        img[..., 2] = (0.6 - 0.5 * s)[None]
        out = run_pipeline(img, {"saturation": 50})[0]
        self.assertTrue((out >= -1e-6).all())
        chroma = out[:, 0] - out[:, 1]
        self.assertTrue((np.diff(chroma) >= -1e-5).all())
        self.assertLess(float(np.abs(np.diff(chroma, 2)).max()), 5e-3)


if __name__ == "__main__":
    unittest.main()
