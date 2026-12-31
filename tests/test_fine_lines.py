"""細い線を守って柔らかくする処理の unittest。"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from effect_backends.bokeh_character_reference import soften_bokeh
from effect_backends.fine_lines import line_mask, soften_behind_lines


class FineLineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """左が合焦した被写体、右が玉ボケのある背景。被写体から髪が 1 本、背景の前へ伸びる。マップは髪を背景とみなす。"""
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:240, :360].astype(np.float32)
        back = np.full(yy.shape, 0.1, np.float32)
        cls.balls = [(200, 60, 18), (250, 190, 18), (320, 100, 18)]
        for x, y, r in cls.balls:
            back += 0.3 * np.clip(r + 0.5 - np.hypot(xx - x, yy - y), 0, 1)
        back = cv2.GaussianBlur(back, (0, 0), 1.0)
        cls.hair = np.clip(2.0 - np.abs(yy - 130 - 0.15 * (xx - 100)), 0, 1) * (xx < 230)
        img = back + cls.hair * (0.3 - back)
        img[:, :100] = 0.05
        cls.back = np.dstack([back] * 3)
        cls.img = (np.dstack([img] * 3) + rng.normal(0, 0.001, (*yy.shape, 3))).astype(np.float32)
        cls.radius = np.where(xx < 100, 0, 18).astype(np.float32)
        cls.on = (cls.hair > 0.9) & (xx > 115) & (xx < 200)

    def contrast(self, a):
        """髪と、その 8 px 上下との明るさの差。"""
        Y = a.mean(2)
        return float((Y - (np.roll(Y, 8, 0) + np.roll(Y, -8, 0)) / 2)[self.on].mean())

    def test_keeps_hair_and_softens_balls(self):
        before = self.img.copy()
        plain = soften_bokeh(self.img, self.radius, 1.0)
        out = soften_behind_lines(self.img, self.radius, 1.0, balls=self.balls)
        self.assertLess(self.contrast(plain), 0.5 * self.contrast(self.img))
        self.assertGreater(self.contrast(out), 0.85 * self.contrast(self.img))
        far = np.s_[40:150, 290:350]                     # 髪から離れた玉は、これまでと同じように柔らかくなる
        np.testing.assert_allclose(out[far], plain[far], atol=0.01)
        np.testing.assert_array_equal(self.img, before)
        np.testing.assert_array_equal(out[:, :95], self.img[:, :95])

    def test_ball_rims_are_not_lines(self):
        """髪が無ければ、玉の縁を線とみなさない。"""
        img = self.back.copy()
        img[:, :100] = 0.05
        self.assertLess(float((line_mask(img, self.radius, balls=self.balls)[0][:, 110:] > 0.3).mean()), 0.002)


if __name__ == "__main__":
    unittest.main()
