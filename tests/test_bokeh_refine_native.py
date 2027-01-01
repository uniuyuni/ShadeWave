"""玉ボケ補正の C++ 版 (cores/bokeh_refine/native.py) が Python 版とビット一致すること。"""
import os
import unittest
from unittest import mock

import cv2
import numpy as np

from cores.bokeh_refine import native, pipeline


def scene():
    """重なりのある輪つきの玉 40 個と、玉を横切る細い線。光の強さをばらつかせ、雑音を足す。"""
    rng = np.random.default_rng(3)
    H, W = 500, 700
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    img = np.full((H, W, 3), (0.06, 0.07, 0.04), np.float32)
    for k in range(40):
        x, y, r = rng.uniform(40, W - 40), rng.uniform(40, H - 40), rng.uniform(17, 30)
        d = np.hypot(xx - x, yy - y)
        disc = (1 + 0.12 * np.cos(d / r * (4 + k % 3) * 2 * np.pi)) / (1 + np.exp(np.minimum((d - r) / 0.7, 50)))
        img += disc[..., None] * np.float32(rng.uniform(0.1, 1.5)) * np.float32([1.0, 0.95, 0.85])
    line = np.zeros((H, W), np.float32)
    for _ in range(6):
        a, b = ((int(rng.integers(0, W)), int(rng.integers(0, H))) for _ in range(2))
        cv2.line(line, a, b, 1.0, 1, cv2.LINE_AA)
    img *= 1 - 0.7 * line[..., None]
    return np.maximum(img + rng.normal(0, 0.0015, img.shape).astype(np.float32), 1e-4).astype(np.float32)


@unittest.skipUnless(native.lib(), "_bokeh_refine_cpu is not built")
class NativeMatchesPython(unittest.TestCase):
    def analyze(self, img, backend):
        with mock.patch.dict(os.environ, {"PLATYPUS_BOKEH_REFINE_BACKEND": backend}):
            return pipeline.analyze(img, keep_stages=True)

    def test_every_stage_is_identical(self):
        img = scene()
        a, b = self.analyze(img, "reference"), self.analyze(img, "")
        self.assertGreater(a.rep["keep"], 5)
        for key in ("discs", "discs_ok", "new", "flat3", "flat8", "veto", "gate1", "keep", "ring_cands", "ring_done", "ring_rej", "pipk"):
            self.assertEqual(a.rep[key], b.rep[key], key)
        np.testing.assert_array_equal(a.rep["f3"], b.rep["f3"])
        np.testing.assert_array_equal(a.rep["v22"], b.rep["v22"])
        np.testing.assert_array_equal(pipeline.render(img, a), pipeline.render(img, b))

    def test_scene_without_balls(self):
        img = np.full((200, 300, 3), 0.1, np.float32)
        np.testing.assert_array_equal(pipeline.render(img, self.analyze(img, "")), img)

    def test_linked_opencv_matches_cv2(self):
        """版が違うと、ぼかしや補間の丸めが Python 版とずれるおそれがある。scripts/build_opencv_static.sh をやり直す。"""
        self.assertEqual(native._module.opencv_version, cv2.__version__)


if __name__ == "__main__":
    unittest.main()
