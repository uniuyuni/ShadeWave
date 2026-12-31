"""./run.sh -m unittest discover -s tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _bokeh_synth_helper import Layer, blur_disc, fake_depth_pro, render, score
from cores.defocus_map import (DEFAULT_CONFIG, LUMA, DefocusConfig, _strands, ball_samples, estimate_defocus, fit_depth,
                               measure_edges)

SIZE = (640, 960)


class EdgeMeasurementTest(unittest.TestCase):
    def test_isolated_step_radius(self):
        """単独の段差では、ディスク PSF の半径を 10% 以内で測れる。"""
        for r in (2, 5, 10, 16, 24):
            with self.subTest(r=r):
                im = np.full((400, 800, 3), 0.1, np.float32)
                im[:, 400:] = 0.5
                im = cv2.GaussianBlur(blur_disc(im, r), (0, 0), 0.45)
                im += np.random.default_rng(0).normal(0, 0.001, im.shape).astype(np.float32)
                s = measure_edges(im @ np.array(LUMA, np.float32))
                s = s[s[:, 3] > 0.3]
                self.assertGreater(len(s), 20)
                self.assertAlmostEqual(float(np.median(s[:, 2])) / r, 1.0, delta=0.1)


class SceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = render([Layer(10, 0.1), Layer(0, 0.5, "disc"), Layer(8, 0.82, "bottom")], SIZE, seed=5)
        cls.plain = estimate_defocus(cls.scene.image)

    def test_focus_area_and_order(self):
        per, iou = score(self.scene, self.plain)
        self.assertGreater(iou, 0.9)
        self.assertLess(per[0.0][3], 1.5)
        for r in (8.0, 10.0):
            self.assertLess(per[r][2], 0.2)       # 高信頼のエッジ (設計書の合格の目安)
            self.assertLess(per[r][4], 0.25)      # 全面

    def test_depth_gives_focus_plane_and_front_back(self):
        depth = fake_depth_pro(self.scene)
        m = estimate_defocus(self.scene.image, depth)
        self.assertIsNotNone(m.focus_depth)
        self.assertAlmostEqual(m.focus_depth, 0.5, delta=0.1)
        self.assertGreater(score(self.scene, m)[1], 0.9)
        p = cv2.resize(m.p_front, SIZE[::-1])
        inner = self.scene.interior
        self.assertGreater(np.median(p[inner & (self.scene.depth == np.float32(0.82))]), 0.9)
        self.assertLess(np.median(p[inner & (self.scene.depth == np.float32(0.1))]), 0.1)

    def test_radius_does_not_depend_on_image_size(self):
        """解析解像度を超える画像は、元の大きさが違っても同じ r_norm になる。"""
        cfg = DefocusConfig(long_side=960)
        big = cv2.resize(self.scene.image, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        a, b = estimate_defocus(self.scene.image, None, cfg), estimate_defocus(big, None, cfg)
        self.assertEqual(a.r_norm.shape, b.r_norm.shape)
        blurred = self.scene.radius >= 8
        ratio = np.median(b.r_norm[blurred]) / np.median(a.r_norm[blurred])
        self.assertAlmostEqual(float(ratio), 1.0, delta=0.15)


class BokehBallTest(unittest.TestCase):
    def test_ball_rims_are_not_focus(self):
        """木漏れ日の玉ボケの縁は単独では鋭いが、周りがボケているので合焦と読まない。"""
        sc = render([Layer(6, 0.3, texture="foliage"), Layer(0, 0.6, "disc")], SIZE, seed=5)
        self.assertGreater(score(sc, estimate_defocus(sc.image))[1], 0.8)

    def test_measured_balls_fix_radius_but_not_focus(self):
        """玉の直径を渡すと、縁だけでは測れない半径が直る。合焦部の上の玉と、半径のばらつく玉は使わない。"""
        rng = np.random.default_rng(0)
        sc = render([Layer(12, 0.2, texture="foliage"), Layer(0, 0.6, "disc")], SIZE, seed=5)
        blurred, sharp = sc.radius == 12, sc.radius == 0

        def pick(mask, n, radii):
            y, x = np.nonzero(mask)
            i = rng.choice(len(x), n, replace=False)
            return np.column_stack([x[i], y[i], radii])

        # 数は、本体の検出器が同じ場面で見つける密度に合わせる (1536×1024 で約 243 個)
        good = pick(blurred, 95, rng.normal(12, 0.2, 95))
        plain, m = estimate_defocus(sc.image), estimate_defocus(sc.image, balls=good)
        self.assertLess(score(sc, plain)[0][12.0][3], 8)
        self.assertAlmostEqual(score(sc, m)[0][12.0][3] / 12, 1.0, delta=0.25)
        self.assertLess(score(sc, m)[0][0.0][3], 1.5)

        mixed = pick(blurred, 80, np.exp(rng.uniform(np.log(6), np.log(40), 80)))
        for name, balls in {"合焦部の丸い物": pick(sharp, 40, np.full(40, 12.0)), "半径がばらばら": mixed}.items():
            with self.subTest(name):
                got = estimate_defocus(sc.image, balls=balls).samples
                self.assertLess(got[got[:, 5] > 0, 3].sum(), 0.15 * len(balls))

    def test_balls_on_a_slope_are_trusted(self):
        """奥行きが連続して変わり、玉の半径が場所で変わっていても使う。同じ半径の並びをばらばらに入れ替えたら使わない。"""
        rng = np.random.default_rng(1)
        xy = rng.uniform(0, 800, (80, 2))
        r = 6 + xy[:, 1] / 800 * 30
        ratio, firm = np.ones((101, 101), np.float32), np.zeros((101, 101), np.float32)
        for radii, ok in ((r, True), (rng.permutation(r), False)):
            got = ball_samples(np.column_stack([xy, radii]), ratio, firm, DEFAULT_CONFIG)[:, 3].sum() / 80
            self.assertTrue(got > 0.8 if ok else got < 0.15, got)

    def test_strands_are_not_ball_rims(self):
        """向きのそろった線 (髪) は合焦の証拠にし、玉の縁の輪は証拠にしない。"""
        img = np.zeros((300, 700), np.uint8)
        for x in range(20, 280, 9):
            cv2.line(img, (x, 20), (x + 15, 280), 255, 1)
        rng = np.random.default_rng(0)
        for x, y in rng.uniform((430, 30), (670, 270), (45, 2)).astype(int):
            cv2.circle(img, (int(x), int(y)), 10, 255, 1)
        g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
        y, x = np.nonzero(cv2.Canny(g.astype(np.uint8), 30, 60))     # 線の中心は勾配の向きが定まらないので、両側の縁を渡す
        nx, ny = cv2.Sobel(g, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(g, cv2.CV_32F, 0, 1)[y, x]
        n = np.maximum(np.hypot(nx, ny), 1e-6)
        got = _strands((x, y, np.ones(len(x), np.float32), nx / n, ny / n), 10.0, img.shape, DEFAULT_CONFIG)
        hair, rims = got[got[:, 0] < 350], got[got[:, 0] > 350]
        self.assertGreater(-hair[:, 5].sum() / (x < 350).sum(), 0.8)
        self.assertLess(-rims[:, 5].sum() / (x > 350).sum(), 0.15)


class DepthFitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.d = rng.uniform(0.05, 0.95, 4000)
        self.w = np.ones(4000)
        self.noise = np.exp(rng.normal(0, 0.1, 4000))

    def test_recovers_v_shape(self):
        a, df = fit_depth(self.d, 40 * np.abs(self.d - 0.6) * self.noise, self.w, self.w)
        self.assertAlmostEqual(df, 0.6, delta=0.03)
        self.assertAlmostEqual(a / 40, 1.0, delta=0.1)

    def test_small_blurred_area_still_fits(self):
        """標本のほとんどが合焦部でも、少数のボケから V 字を決められる。"""
        d = np.where(np.arange(4000) < 3900, 0.5, 0.85) + np.random.default_rng(2).normal(0, 0.005, 4000)
        fit = fit_depth(d, np.where(np.arange(4000) < 3900, 0.6, 21.0) * self.noise, self.w, self.w)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[1], 0.5, delta=0.03)

    def test_rejects_pan_focus_and_unrelated_depth(self):
        self.assertIsNone(fit_depth(self.d, np.full(4000, 0.5), self.w, self.w))
        r = np.random.default_rng(1).choice([0.5, 3.0, 12.0, 40.0], 4000)
        self.assertIsNone(fit_depth(self.d, r, self.w, self.w))


class DegenerateInputTest(unittest.TestCase):
    def test_no_exception_and_finite(self):
        rng = np.random.default_rng(0)
        nan = rng.uniform(0, 1, (120, 160, 3)).astype(np.float32)
        nan[5:9, 5:9] = np.nan
        cases = {"zero": np.zeros((120, 160, 3), np.float32), "hdr": np.full((120, 160, 3), 50.0, np.float32),
                 "noise": rng.normal(0.2, 0.05, (120, 160, 3)).astype(np.float32), "nan": nan,
                 "tiny": np.zeros((8, 12, 3), np.float32)}
        for name, im in cases.items():
            with self.subTest(name):
                before = im.copy()
                m = estimate_defocus(im, np.zeros(im.shape[:2], np.float32))
                for a in (m.r_norm, m.conf, m.p_front):
                    self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(im, before)
        self.assertLess(float(estimate_defocus(cases["zero"]).conf.max()), 0.01)


if __name__ == "__main__":
    unittest.main()
