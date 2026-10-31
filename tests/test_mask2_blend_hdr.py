"""Mask2 blend modes must keep HDR (>1.0) backdrops (goal-based)."""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cores import core

MODES = ["Multiply", "Screen", "Overlay", "Hard Light", "Soft Light", "Darken", "Lighten",
         "Difference", "Exclusion", "Linear Dodge (Add)", "Linear Burn"]
MODES_SMOOTH = ["Multiply", "Screen", "Overlay", "Soft Light"]


def hdr_blend(base, layer, mode):
    """Blend through the real mask2 path with a full-strength mask."""
    base = np.asarray(base, np.float32).reshape(1, -1, 3)
    layer = np.asarray(layer, np.float32).reshape(1, -1, 3)
    msk = np.ones(base.shape[:2], np.float32)
    return core.apply_mask_draw_effects(
        base, msk, layer, {"mask2_blend_mode": mode, "switch_mask2_draw_effects": False})


def _val(base, layer, mode):
    return hdr_blend([base] * 3, [layer] * 3, mode)[0, 0, 0]


class Mask2BlendHdrTest(unittest.TestCase):
    def test_sdr_identical_to_old_clip_path(self):
        g = np.linspace(0, 1, 11, dtype=np.float32)
        b, l = np.meshgrid(g, g)
        base = np.stack([b.ravel()] * 3, -1)
        layer = np.stack([l.ravel()] * 3, -1)
        for m in MODES:
            old = core._blend_mode_composite(np.clip(base, 0, 1), np.clip(layer, 0, 1), m)
            new = hdr_blend(base, layer, m)[0]
            np.testing.assert_allclose(new, old, atol=1e-6, err_msg=m)

    def test_multiply_hdr(self):
        self.assertAlmostEqual(float(_val(4.0, 0.5, "Multiply")), 2.0, places=5)

    def test_bright_base_not_clipped(self):
        for m in ("Screen", "Overlay", "Soft Light"):
            self.assertAlmostEqual(float(_val(4.0, 0.3, m)), 4.0, places=4, msg=m)

    def test_continuity_at_one(self):
        for m in MODES_SMOOTH:
            for layer in (0.2, 0.5, 0.8):
                a, b = _val(1.0, layer, m), _val(1.001, layer, m)
                self.assertLess(abs(float(b - a)), 2e-3, f"{m} layer={layer}")

    def test_hue_preserved_under_multiply(self):
        out = hdr_blend([4.0, 2.0, 1.0], [0.5, 0.5, 0.5], "Multiply")[0, 0]
        np.testing.assert_allclose(out / out[0], [1.0, 0.5, 0.25], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
