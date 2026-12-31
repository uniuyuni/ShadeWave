"""Metal の部品が CPU 版と同じ結果になること。ビルドしていない環境では飛ばす。"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from effect_backends import bokeh_character_adapter as adapter, bokeh_character_reference as reference, fine_lines


def scene(h=211, w=317):
    """ノイズ・細い線・白飛びした玉がのった画像と、0〜24 px まで変わるボケ半径。大きさは縮小の倍率で割り切れない。"""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    img = 0.2 + 0.1 * np.sin(xx / 9)[..., None] * np.array([1, 0.8, 0.5]) + rng.normal(0, 0.01, (h, w, 3))
    img[np.hypot(xx - 230, yy - 90) < 15] = 1.4
    img[np.abs(yy - 60 - 0.4 * xx) < 1] *= 0.4
    radius = np.clip((xx - 60) / 8, 0, 24)
    return img.astype(np.float32), radius.astype(np.float32)


@unittest.skipUnless(adapter.native_enabled(), "Metal の部品がない (./build_metal.sh)")
class MetalMatchesReference(unittest.TestCase):
    def setUp(self):
        self.img, self.radius = scene()
        patch = mock.patch.dict(os.environ, PLATYPUS_BOKEH_CHARACTER_METAL_STRICT="1")
        patch.start()
        self.addCleanup(patch.stop)

    def check(self, name, module, *args, **kw):
        a = getattr(module, name)(self.img, self.radius, *args, **kw)
        b = getattr(adapter, name)(self.img, self.radius, *args, **kw)
        self.assertGreater(np.abs(a - self.img).max(), 1e-3)       # 何も変えない処理どうしを比べていないこと
        np.testing.assert_allclose(b, a, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(b[self.radius == 0], a[self.radius == 0])

    def test_effects(self):
        self.check("harden_bokeh", reference, 0.7)
        self.check("attenuate_rings", reference, 1.0)
        self.check("soften_bokeh", reference, 1.0)
        self.check("soften_behind_lines", fine_lines, 1.0)

    def test_soften_options(self):
        ball = reference.ball_mask(self.radius.shape, [(230, 90, 15, 1.0)])
        front = (self.radius > 15).astype(np.float32)
        self.check("soften_bokeh", reference, 0.4, p_front=front, ball=ball, ball_amount=1.0)
        self.check("soften_bokeh", reference, 0.6, scale=0.5, depth=1 - self.radius / 24)

    def test_line_search(self):
        u, step = self.img[..., 1] * 4, np.clip(self.radius, 2, 9)
        a, b = (f(u, step, 1.0, fine_lines.LINES) for f in (fine_lines._search_lines, adapter._search_lines))
        same = np.abs(a[0] - b[0]) < 1e-4       # 調べるかどうかの境目の画素だけは、丸めの差で分かれてよい
        self.assertGreater(same.mean(), 0.9995)
        self.assertLess(max(a[0][~same].max(initial=0), b[0][~same].max(initial=0)), fine_lines.LINES.contrast[0] + 1e-3)
        strong = a[0] > 0.05
        self.assertGreater(strong.sum(), 200)
        for p, q in zip(a[2:], b[2:]):
            np.testing.assert_array_equal(p[strong], q[strong])


class Fallback(unittest.TestCase):
    def test_reference_when_metal_fails(self):
        img, radius = scene()
        want = reference.soften_bokeh(img, radius, 1.0)
        broken = mock.Mock(**{"metal_available.return_value": True, "run.side_effect": RuntimeError("no GPU")})
        with mock.patch.object(adapter, "_metal_backend", broken):
            with mock.patch.dict(os.environ, PLATYPUS_BOKEH_CHARACTER_METAL_STRICT="0"):
                np.testing.assert_array_equal(adapter.soften_bokeh(img, radius, 1.0), want)
            with mock.patch.dict(os.environ, PLATYPUS_BOKEH_CHARACTER_METAL_STRICT="1"), self.assertRaises(RuntimeError):
                adapter.soften_bokeh(img, radius, 1.0)
        with mock.patch.dict(os.environ, PLATYPUS_BOKEH_CHARACTER_BACKEND="reference"):
            self.assertFalse(adapter.native_enabled())


if __name__ == "__main__":
    unittest.main()
