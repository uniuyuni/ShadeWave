"""二線ボケの修復 (筋を弱める方式) のテスト。"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from effect_backends.bokeh_lines import auto_min_radius, depth_min_radius, repair_double_lines

R, RIM = 14.0, 4.0


def ring_disc(n, radius, rim, width=0.15):
    """縁の明るい円 (二線ボケの素)。rim は 縁の明るさ / 中央の明るさ (1 で平らな円)。縁は 4 倍の細かさで描いてならす。"""
    at = (np.arange(4 * n) + 0.5) / 4 - n / 2
    d = np.hypot(at[:, None], at[None])
    disc = (d <= radius) * (1.0 + (rim - 1.0) * (d > (1.0 - width) * radius))
    disc = disc.reshape(n, 4, n, 4).mean((1, 3))
    return (disc / disc.sum()).astype(np.float32)


def blur(img, kernel):
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def lines(n=320, seed=0):
    """暗い面に明るい細い線、明るい面に暗い細い線。全面にピントが合っている絵。"""
    rng = np.random.default_rng(seed)
    a = np.full((n, n), 0.12, np.float32)
    a[:, n // 2:] = 0.6
    for _ in range(24):
        p = rng.uniform(0, n, 2)
        q = p + rng.uniform(-1, 1, 2) * rng.uniform(60, 200)
        dark = a[int(np.clip(p[1], 0, n - 1)), int(np.clip(p[0], 0, n - 1))] > 0.3
        cv2.line(a, tuple(p.astype(int)), tuple(q.astype(int)), 0.01 if dark else float(rng.uniform(1.5, 6)), 1, cv2.LINE_AA)
    return np.repeat(a[..., None], 3, 2) * np.float32([1.0, 0.9, 0.7])


def luma(a):
    return a @ np.float32([0.2126, 0.7152, 0.0722])


def streaks(a):
    """筋の強さ: ボケ半径より細かく、粒より粗い明暗。"""
    Y = luma(a)
    return float((cv2.GaussianBlur(Y, (0, 0), 1.0) - cv2.GaussianBlur(Y, (0, 0), 0.3 * R))[40:-40, 40:-40].std())


class RepairDoubleLinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sharp = lines()
        grain = np.random.default_rng(1).normal(0, 0.003, sharp.shape).astype(np.float32)
        cls.seen = blur(sharp, ring_disc(65, R, RIM)) + grain          # 二線ボケのレンズ
        cls.plain = blur(sharp, ring_disc(65, R, 1.0)) + grain         # 縁の明るくないレンズ
        cls.radius = np.full(sharp.shape[:2], R, np.float32)
        cls.out = repair_double_lines(cls.seen, cls.radius)

    def test_streaks_come_down_to_a_lens_without_bright_rims(self):
        self.assertGreater(streaks(self.seen), 1.3 * streaks(self.plain))
        self.assertLess(streaks(self.out), 1.05 * streaks(self.plain))

    def test_shapes_light_and_color_stay(self):
        wide = lambda a: cv2.GaussianBlur(luma(a), (0, 0), R)[40:-40, 40:-40]
        self.assertLess(float(np.abs(wide(self.out) - wide(self.seen)).mean() / wide(self.seen).mean()), 0.002)
        np.testing.assert_allclose(luma(self.out).mean(), luma(self.seen).mean(), rtol=0.002)
        on = luma(self.seen) > 0.05
        np.testing.assert_allclose((self.out[..., 2] / self.out[..., 0])[on], (self.seen[..., 2] / self.seen[..., 0])[on], rtol=1e-4)

    def test_strength(self):
        np.testing.assert_array_equal(repair_double_lines(self.seen, self.radius, 0.0), self.seen)
        part = repair_double_lines(self.seen, self.radius, 0.34)
        self.assertLess(streaks(self.out), streaks(part))
        self.assertLess(streaks(part), streaks(self.seen))

    def test_in_focus_is_identical(self):
        radius = self.radius.copy()
        radius[:, :150] = 0.0                       # 左側はピントが合っている
        out = repair_double_lines(self.seen, radius, min_radius=30.0)
        np.testing.assert_array_equal(out[:, :150], self.seen[:, :150])

    def test_manual_size_helps_when_the_map_is_too_small(self):
        """全面がボケた写真では、半径のマップが小さく出る。手で下限を与えると筋を拾える。"""
        small = np.full_like(self.radius, 8.0)
        self.assertGreater(streaks(repair_double_lines(self.seen, small)), 1.2 * streaks(self.plain))
        self.assertLess(streaks(repair_double_lines(self.seen, small, min_radius=R)), 1.05 * streaks(self.plain))



def blobs(n=600, seed=2):
    """暗い地に、大きな明るい形 (空の抜けのような)。全面にピントが合っている絵。"""
    rng = np.random.default_rng(seed)
    a = np.full((n, n), 0.05, np.float32)
    for _ in range(14):
        cv2.circle(a, tuple(int(v) for v in rng.uniform(0, n, 2)), int(rng.uniform(40, 90)), float(rng.uniform(0.5, 1.0)), -1, cv2.LINE_AA)
    return np.repeat(a[..., None], 3, 2)


class AutoMinRadiusTest(unittest.TestCase):
    """筋の大きさの自動判別。自信があるとき (全面が大きくボケている) だけ値を返す。"""

    @classmethod
    def setUpClass(cls):
        cls.big = blur(blobs(), ring_disc(65, 24.0, RIM))              # 全面が大きくボケた、二線ボケのレンズの写真
        cls.map = np.full(cls.big.shape[:2], 6.0, np.float32)          # マップは小さく出る

    def test_fully_blurred_photo_gets_a_size_near_the_blur(self):
        size, info = auto_min_radius(self.big, self.map)
        self.assertTrue(info["no_focus"] and info["fat"])
        self.assertGreater(size, 12.0)
        self.assertLessEqual(size, 0.04 * 600)

    def test_photo_with_an_in_focus_subject_is_left_to_the_map(self):
        radius = self.map.copy()
        radius[200:400, 200:400] = 0.0
        self.assertEqual(auto_min_radius(self.big, radius)[0], 0.0)

    def test_photo_with_thin_real_detail_is_left_to_the_map(self):
        """少しだけピントを外した、枝の込み入った絵。マップが全面 6 px でも、明るい所が細かく分かれるので決めない。

        細部がまばらで、大きな明暗の面がほとんどを占める絵 (lines() のような) は、この判定をすり抜ける。既知の限界。
        """
        rng = np.random.default_rng(4)
        twigs = np.full((600, 600, 3), 0.6, np.float32)
        for _ in range(160):
            p = rng.uniform(0, 600, 2)
            q = p + rng.uniform(-1, 1, 2) * rng.uniform(80, 300)
            cv2.line(twigs, tuple(p.astype(int)), tuple(q.astype(int)), (0.03, 0.03, 0.03), int(rng.integers(2, 6)), cv2.LINE_AA)
        size, info = auto_min_radius(blur(twigs, ring_disc(65, 4.0, 1.0)), self.map)
        self.assertFalse(info["fat"])
        self.assertEqual(size, 0.0)



class DepthMinRadiusTest(unittest.TestCase):
    """奥行きがあるとき: ピントの合った距離から遠い所だけ、筋の大きさを引き上げる。"""

    def setUp(self):
        n, rng = 400, np.random.default_rng(0)
        self.depth = np.full((n, n), 0.05, np.float32)           # 遠い背景
        self.depth[100:300, 100:300] = 0.8                       # ピントの合った被写体
        self.depth[100:300, 300:360] = 0.7                       # 被写体と同じあたりにある、少しだけボケた枝
        self.radius = np.full((n, n), 7.0, np.float32)           # 背景: 縁の鋭いボケなので小さく測られている
        self.radius[rng.random((n, n)) < 0.1] = 2.0              # 背景にも「鋭い」と測られる画素が混ざる
        self.radius[rng.random((n, n)) < 0.15] = 30.0            # 正しく測れた所もある
        self.radius[100:300, 100:300] = 0.5
        self.radius[100:300, 300:360] = 6.0

    def test_far_background_is_raised_and_near_focus_is_not(self):
        floor, info = depth_min_radius(self.radius, self.depth)
        self.assertAlmostEqual(info["size"], 30.0)
        self.assertTrue((floor[:90] == 30.0).all())
        self.assertTrue((floor[100:300, 100:360] == 0.0).all())          # 被写体も、その近くの枝も、マップのまま

    def test_nothing_without_an_anchor(self):
        blurred = np.full_like(self.radius, 9.0)
        self.assertIsNone(depth_min_radius(blurred, self.depth)[0])      # ピントの合った所が無い
        flat = np.full_like(self.depth, 0.8)
        self.assertIsNone(depth_min_radius(self.radius, flat)[0])        # 全部が同じ距離

    def test_repair_takes_the_map_as_the_floor(self):
        seen = RepairDoubleLinesTest.seen if hasattr(RepairDoubleLinesTest, "seen") else None
        if seen is None:
            RepairDoubleLinesTest.setUpClass()
            seen = RepairDoubleLinesTest.seen
        small = np.full(seen.shape[:2], 8.0, np.float32)
        floor = np.zeros_like(small)
        floor[:, 160:] = R                                       # 右半分だけ遠い
        out = repair_double_lines(seen, small, min_radius=floor)
        base = repair_double_lines(seen, small)
        # 可変ぼかしは画像全体の段で組むので、引き上げていない側もごくわずかに変わる (平均 4e-5)。主に変わるのは引き上げた側
        change = np.abs(out - base).max(2)
        self.assertLess(float(change[:, :100].mean()), 2e-4)
        self.assertGreater(float(change[:, 200:].mean()), 5 * float(change[:, :100].mean()))


if __name__ == "__main__":
    unittest.main()
