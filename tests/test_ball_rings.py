"""検出した玉ボケの輪を平らにする処理: ./run.sh -m unittest discover -s tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _bokeh_synth_helper import blur_disc
from effect_backends.ball_rings import flatten_ball_rings


def scene(ring, r=16, size=(300, 420), noise=0.002):
    """重なりのある玉 35 個。戻り値は 画像, 玉。"""
    rng = np.random.default_rng(0)
    a = np.full((*size, 3), (0.09, 0.08, 0.05), np.float32)
    balls = []
    for _ in range(35):
        x, y = (int(v) for v in rng.integers((25, 25), (size[1] - 25, size[0] - 25)))
        v = float(np.exp(rng.uniform(0, 2.5)))
        cv2.circle(a, (x, y), 1, (v, v, 0.8 * v), -1)
        balls.append((x, y, r))
    return blur_disc(a, r, ring) + noise * rng.normal(0, 1, a.shape).astype(np.float32), np.array(balls, np.float32)


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


class BallRingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.ringed, cls.balls), (cls.plain, _) = scene(2.0), scene(0.0)

    def test_overlapping_rings_become_plain(self):
        before = rms(self.ringed - self.plain)
        self.assertLess(rms(flatten_ball_rings(self.ringed, self.balls) - self.plain), 0.45 * before)
        self.assertLess(rms(flatten_ball_rings(self.plain, self.balls) - self.plain), 0.2 * before)

    def test_keeps_light_and_color(self):
        out = flatten_ball_rings(self.ringed, self.balls)
        np.testing.assert_allclose(out.mean((0, 1)), self.ringed.mean((0, 1)), rtol=0.02)
        np.testing.assert_allclose(out[..., 0] / out[..., 1], self.ringed[..., 0] / self.ringed[..., 1], rtol=1e-3)

    def test_keeps_focus(self):
        radius = np.full(self.ringed.shape[:2], 16, np.float32)
        radius[:, 200:] = 1
        out = flatten_ball_rings(self.ringed, self.balls, radius=radius)
        np.testing.assert_array_equal(out[:, 200:], self.ringed[:, 200:])
        self.assertGreater(np.abs(out - self.ringed).max(), 0.01)
        np.testing.assert_array_equal(flatten_ball_rings(self.ringed, self.balls[:0]), self.ringed)
        small = self.balls * np.float32([1, 1, 0.6])       # 輪を解像できない大きさ
        np.testing.assert_array_equal(flatten_ball_rings(self.ringed, small), self.ringed)
        np.testing.assert_array_equal(flatten_ball_rings(self.ringed, self.balls, 0.0), self.ringed)

    def test_finish_in_crowds(self):
        """密集した玉の 1/3 が見つかっていなくても細い年輪 (強さは実写並みの約 4%) が減り、玉の重なりの明暗と、色と粒状感は残る。"""
        rng, r, yy, xx = np.random.default_rng(0), 24, *np.mgrid[:400, :560].astype(np.float32)
        balls = np.column_stack([rng.normal(280, 110, 110).clip(30, 530), rng.normal(200, 75, 110).clip(30, 370),
                                 np.full(110, r)]).astype(np.float32)
        plain, rip = np.full(yy.shape, 0.1, np.float32), np.zeros(yy.shape, np.float32)
        for (x, y, _), v in zip(balls, 0.1 * np.exp(rng.uniform(-1, 1.2, 110))):
            d = np.hypot(xx - x, yy - y)
            plain += v * np.clip(r - d, 0, 1)
            rip += 0.06 * v * np.clip(r - d, 0, 1) * np.cos(d * 2 * np.pi / 7)
        plain = cv2.GaussianBlur(plain, (0, 0), 1)[..., None]
        noise = rng.normal(0, 0.002, (*yy.shape, 3)).astype(np.float32)
        ringed, radius, some = plain + rip[..., None] + noise, np.full(yy.shape, r, np.float32), balls[np.arange(110) % 3 > 0]
        left = lambda a: float(((a - plain).mean(2) * rip).sum() / (rip ** 2).sum())      # 年輪の残り
        alone, done = flatten_ball_rings(ringed, some), flatten_ball_rings(ringed, some, radius=radius)
        self.assertLess(left(done), 0.7 * left(alone))
        clean = [rms(flatten_ball_rings(plain + noise, some, radius=q) - plain) for q in (None, radius)]
        self.assertLess(clean[1], 1.15 * clean[0])
        np.testing.assert_allclose(done[..., 0] / done[..., 1], ringed[..., 0] / ringed[..., 1], rtol=1e-3)
        fine = lambda a: rms(a - a.mean(2, keepdims=True))
        self.assertGreater(fine(done), 0.95 * fine(ringed))

    def test_removes_off_centre_onion_rings(self):
        """年輪の中心が玉の中心から同じ向きにずれていても除く。"""
        r, yy, xx = 40, *np.mgrid[:500, :700].astype(np.float32)
        plain = np.full(yy.shape, 0.1, np.float32)
        rip = np.zeros_like(plain)
        balls = np.float32([(x, y, r) for y in (70, 190, 310, 430) for x in (80, 200, 320, 440, 560)])
        for x, y, _ in balls:
            inside = np.clip(r - np.hypot(xx - x, yy - y), 0, 1)
            plain += 0.3 * inside
            rip += 0.03 * inside * np.cos(np.hypot(xx - x - 0.3 * r, yy - y - 0.15 * r) * 2 * np.pi / 7)
        plain = cv2.GaussianBlur(plain, (0, 0), 1)
        noise = np.random.default_rng(0).normal(0, 0.002, (*plain.shape, 3)).astype(np.float32)
        out = flatten_ball_rings((plain + rip)[..., None] + noise, balls)
        inner = np.any([np.hypot(xx - x, yy - y) < 0.75 * r for x, y, _ in balls], axis=0)
        self.assertLess(rms((out - plain[..., None])[inner]), 0.5 * rms(rip[inner]))


if __name__ == "__main__":
    unittest.main()
