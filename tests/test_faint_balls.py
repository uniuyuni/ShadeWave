"""淡い玉ボケの検出: ./run.sh -m unittest discover -s tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _bokeh_synth_helper import disc_kernel
from cores.defocus_map import adds_light
from cores.faint_balls import find_faint_balls, find_seed_balls

R = 18


def scene(contrast, count=60, size=(900, 1300), seed=0):
    """なだらかな背景に、明るい玉 12 個と淡い玉 count 個。戻り値は 画像, 明るい玉, 淡い玉。"""
    rng = np.random.default_rng(seed)
    h, w = size
    img = 0.15 * np.exp(0.4 * cv2.resize(rng.normal(0, 1, (7, 10)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC))
    k = cv2.GaussianBlur(disc_kernel(R, ring=0.5), (0, 0), 0.8)
    k, m = k / k[R - 3:R + 4, R - 3:R + 4].mean(), k.shape[0] // 2
    at = []
    while len(at) < 12 + count:
        p = rng.integers((m, m), (w - m, h - m))
        if all(np.hypot(*(p - q)) > 1.3 * R for q in at):
            at.append(p)
    for i, (x, y) in enumerate(at):
        img[y - m:y + m + 1, x - m:x + m + 1] += 0.15 * k * (1.0 if i < 12 else contrast)
    img = np.repeat(img[..., None], 3, 2)
    img += rng.normal(0, 0.002, img.shape).astype(np.float32)
    balls = np.column_stack([np.array(at, np.float32), np.full(len(at), R, np.float32)])
    return img, balls[:12], balls[12:]


def matched(found, truth):
    return np.array([(np.hypot(found[:, 0] - x, found[:, 1] - y) < 0.2 * r).any() for x, y, r in truth[:, :3]], bool)


class FaintBallTest(unittest.TestCase):
    def test_finds_faint_balls(self):
        img, seeds, faint = scene(0.1)
        found = find_faint_balls(img, seeds)
        self.assertGreater(matched(found, faint).mean(), 0.85)
        self.assertGreater(matched(faint, found).mean(), 0.9)
        self.assertLess(np.abs(np.median(found[:, 2]) - R), 1.0)

    def test_ignores_smooth_blobs(self):
        """玉と同じ大きさの、なだらかな明るい塊は玉ではない。"""
        img, seeds, _ = scene(0.1, count=0)
        rng = np.random.default_rng(1)
        dots = np.zeros(img.shape[:2], np.float32)
        dots[rng.integers(0, img.shape[0], 150), rng.integers(0, img.shape[1], 150)] = 1
        blobs = cv2.GaussianBlur(dots, (0, 0), 0.5 * R)
        self.assertLess(len(find_faint_balls(img + 0.1 * (blobs / blobs.max())[..., None], seeds)), 5)

    def test_skips_focus_and_needs_seeds(self):
        img, seeds, _ = scene(0.1)
        radius = np.full(img.shape[:2], R, np.float32)
        radius[:, 650:] = 1
        found = find_faint_balls(img, seeds, radius)
        self.assertGreater(len(found), 5)
        self.assertLess(found[:, 0].max(), 655)
        self.assertEqual(find_faint_balls(img, seeds[:4]).shape, (0, 4))

    def test_finds_seeds_on_its_own(self):
        img, bright, faint = scene(0.5)
        found = find_seed_balls(img)
        self.assertGreater(matched(found, np.vstack([bright, faint])).mean(), 0.6)
        self.assertGreater(matched(np.vstack([bright, faint]), found).mean(), 0.95)
        noise = 0.2 + 0.01 * np.random.default_rng(2).normal(0, 1, (900, 1300, 3)).astype(np.float32)
        self.assertEqual(len(find_seed_balls(noise)), 0)

    def test_eye_is_not_a_ball(self):
        """白目と黒目のように、明るい縁の内側に暗い所がある円や、細かい模様のある円は玉ではない。"""
        yy, xx = np.mgrid[:120, :360].astype(np.float32)
        Y = np.full(xx.shape, 0.1, np.float32)
        Y[np.hypot(xx - 60, yy - 60) < R] = 0.35
        Y[np.hypot(xx - 180, yy - 60) < R] = 0.35
        Y[np.hypot(xx - 184, yy - 60) < 0.6 * R] = 0.02
        # 樹皮のような模様 (実写の樹皮の明暗は標準偏差で平均の 0.22) の円は除き、年輪の強い玉は残す
        bark = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, Y.shape).astype(np.float32), (0, 0), 1.2)
        Y[np.hypot(xx - 300, yy - 60) < R] = (0.35 * (1 + 0.2 * bark / bark.std()))[np.hypot(xx - 300, yy - 60) < R]
        onion = np.hypot(xx - 60, yy - 60) < 0.8 * R
        Y[onion] *= 1 + 0.12 * np.cos(np.hypot(xx - 64, yy - 60) * 2 * np.pi / 6)[onion]
        self.assertEqual(adds_light(Y, [(60, 60, R), (180, 60, R), (300, 60, R)]).tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
