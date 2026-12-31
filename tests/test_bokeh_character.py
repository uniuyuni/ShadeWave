import os
import sys
import unittest
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _bokeh_synth_helper import Layer, blur_disc, render
from cores.defocus_map import LUMA
from effect_backends.bokeh_character_reference import SOFTEN, apodized_disc, attenuate_rings, ball_mask, harden_bokeh, soften_bokeh


def width(row):
    """対数輝度の段差の 10〜90% の幅 [px]。"""
    v = np.log2(row)
    a, b = np.interp((0.1, 0.9), (v - v[0]) / (v[-1] - v[0]), np.arange(len(v)))
    return b - a


def step(r):
    s = np.full((160, 400, 3), (0.12, 0.1, 0.05), np.float32)
    s[:, 200:] *= 4
    return blur_disc(s, r), np.full(s.shape[:2], r, np.float32)


class HardenTest(unittest.TestCase):
    def test_edge_gets_steeper_without_halo(self):
        for r in (4, 12, 40):
            with self.subTest(r=r):
                img, rad = step(r)
                w0, w5, w10 = (width(harden_bokeh(img, rad, a)[80, :, 1]) for a in (0, 0.5, 1.0))
                # うにさんの希望で、100% は輪郭の幅を半分以下にする。50% はその中ほど
                self.assertAlmostEqual(w5 / w0, 0.73, delta=0.06)
                self.assertLess(w10, 0.46 * w0)
                out = harden_bokeh(img, rad, 1.0)[80, :, 1]
                self.assertLess(out.max() / img[80, :, 1].max(), 1.03)
                self.assertGreater(out.min() / img[80, :, 1].min(), 0.97)

    def test_focus_is_bit_exact_and_unhaloed(self):
        """ピントの合った被写体は 1 ビットも変わらず、その明るさが隣のボケへにじむこともない。"""
        sc = render([Layer(16, 0.2), Layer(0, 0.6, "disc")], (512, 768), seed=2)
        rad = sc.radius.astype(np.float32)
        focus = rad <= 1
        out = harden_bokeh(sc.image, rad, 1.0)
        np.testing.assert_array_equal(out[focus], sc.image[focus])
        # 被写体だけを 16 倍明るくしても、ボケの側の結果は変わらない。境界の画素は被写体の光を含むので除く
        lit = sc.image.copy()
        lit[focus] *= 16
        away = ~cv2.dilate(focus.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        a, b = out[away], harden_bokeh(lit, rad, 1.0)[away]
        self.assertLess(np.percentile(np.abs(np.log2(np.maximum(a, 1e-3) / np.maximum(b, 1e-3))), 99.9), 0.05)

    def test_keeps_color_noise_and_range(self):
        rng = np.random.default_rng(0)
        img, rad = step(12)
        img[:20] *= 200                          # 1.0 を超える値も落とさない
        out = harden_bokeh(img, rad, 1.0)
        np.testing.assert_allclose(out / out[..., :1], img / img[..., :1], rtol=1e-5)
        self.assertGreater(out.max(), 0.95 * img.max())
        flat = np.full((200, 200, 3), 0.1, np.float32) + rng.normal(0, 0.004, (200, 200, 3)).astype(np.float32)
        out = harden_bokeh(flat, np.full((200, 200), 12, np.float32), 1.0)
        self.assertLess((out @ np.array(LUMA)).std() / (flat @ np.array(LUMA)).std(), 1.03)
        # 真っ黒や負の画素でも壊れない
        flat[:50] = 0
        flat[50:60] = -0.01
        self.assertTrue(np.isfinite(harden_bokeh(flat, np.full((200, 200), 12, np.float32), 1.0)).all())

    def test_preview_matches_export(self):
        sc = render([Layer(24, 0.2), Layer(0, 0.6, "disc")], (768, 1152), seed=2)
        rad = sc.radius.astype(np.float32)
        def half(a):
            return cv2.resize(a, (576, 384), interpolation=cv2.INTER_AREA)
        full = half(harden_bokeh(sc.image, rad, 1.0))
        prev = harden_bokeh(half(sc.image), half(rad), 1.0, scale=0.5)
        effect = np.abs(full - half(sc.image)).mean()
        self.assertGreater(effect, 0)
        self.assertLess(np.abs(full - prev).mean(), 0.25 * effect)

    def test_zero_amount_is_identity(self):
        img, rad = step(12)
        np.testing.assert_array_equal(harden_bokeh(img, rad, 0), img)


def added(r, amount=0.5):
    """soften_bokeh が半径 r のボケに足す円の半径。"""
    return amount * SOFTEN.strength * r * 6 ** 0.5


def psnr(a, b):
    return -10 * np.log10(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))


class RingTest(unittest.TestCase):
    @staticmethod
    def scene(r, ring, size=(240, 360)):
        """点光源と細い線を、縁の明るい円でぼかす。"""
        a = np.full((*size, 3), (0.09, 0.08, 0.05), np.float32)
        for x in (60, 180, 300):
            cv2.circle(a, (x, 60), 2, (12, 12, 10), -1)
        cv2.line(a, (40, 190), (320, 150), (1.5, 1.4, 1.2), 2, cv2.LINE_AA)
        return blur_disc(a, r, ring)

    def test_matches_plain_disc(self):
        """輪つきのボケが、輪のないボケに近づく。輪のないボケはほとんど変わらない。"""
        for r in (12, 24):
            ringed, plain = self.scene(r, 2.0), self.scene(r, 0.0)
            R = np.full(plain.shape[:2], r, np.float32)
            err = lambda a: float(np.sqrt(np.mean((a - plain) ** 2)))
            with self.subTest(r=r):
                half, full = (err(attenuate_rings(ringed, R, a)) for a in (0.5, 1.0))
                self.assertLess(full, half)
                self.assertLess(full, 0.8 * err(ringed))
                self.assertLess(err(attenuate_rings(plain, R, 1.0)), 0.15 * err(ringed))

    def test_keeps_grain(self):
        """隣の画素とつながった粒 (現像した写真の粒) も残る。"""
        flat = np.full((240, 360, 3), 0.2, np.float32)
        grain = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, flat.shape).astype(np.float32), (0, 0), 0.7)
        for r in (10, 16):
            out = attenuate_rings(flat + 0.004 * grain, np.full(flat.shape[:2], r, np.float32), 1.0)
            with self.subTest(r=r):
                self.assertGreater((out - 0.2).std(), 0.8 * (0.004 * grain).std())

    def test_keeps_focus_light_and_color(self):
        img = self.scene(16, 2.0)
        R = np.full(img.shape[:2], 16, np.float32)
        out = attenuate_rings(img, R, 1.0)
        np.testing.assert_allclose(out.mean((0, 1)), img.mean((0, 1)), rtol=0.02)
        np.testing.assert_allclose(out[..., 0] / out[..., 1], img[..., 0] / img[..., 1], rtol=1e-4)
        R[:, 180:] = 1
        np.testing.assert_array_equal(attenuate_rings(img, R, 1.0)[:, 180:], img[:, 180:])

    def test_same_look_in_preview(self):
        img = self.scene(24, 2.0, (480, 720))
        R = np.full(img.shape[:2], 24, np.float32)
        half = lambda a: cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        want, got = half(attenuate_rings(img, R, 1.0)), attenuate_rings(half(img), half(R), 1.0, scale=0.5)
        self.assertLess(np.abs(got - want).mean(), 0.15 * np.abs(want - half(img)).mean())


class BallAmountTest(unittest.TestCase):
    def test_balls_and_rest_are_independent(self):
        """玉だけ、その他だけに効かせると、もう一方はほとんど変わらない。"""
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:240, :360]
        ball = np.hypot(xx - 90, yy - 120) <= 20
        img = 0.1 + 0.05 * cv2.GaussianBlur(rng.normal(0, 1, (240, 360)).astype(np.float32), (0, 0), 6) * 20
        img = np.repeat(np.maximum(img + 0.5 * ball, 0.02)[..., None], 3, 2).astype(np.float32)
        r = np.full(ball.shape, 20, np.float32)
        near, far = np.hypot(xx - 90, yy - 120) < 24, np.hypot(xx - 90, yy - 120) > 60
        for run in (harden_bokeh, soften_bokeh, attenuate_rings):
            for amount, ball_amount, changed, same in ((0.0, 1.0, near, far), (1.0, 0.0, far, ball)):
                w = ball_mask(img.shape, np.array([[90, 120, 20, 1]], np.float32))
                d = np.abs(run(img, r, amount, ball=w, ball_amount=ball_amount) - img).mean(2)
                with self.subTest(run=run.__name__, ball=ball_amount):
                    self.assertGreater(d[changed].mean(), 5 * d[same].mean())
                    np.testing.assert_array_equal(run(img, r, 0.4, ball=w, ball_amount=0.4), run(img, r, 0.4))


class SoftenTest(unittest.TestCase):
    def test_matches_physical_render(self):
        """もとの場面を、追加のボケつきで直接描いた真値と比べる。"""
        for name, tex, r in (("図形", "shapes", 16), ("葉と玉ボケ", "foliage", 12)):
            with self.subTest(name):
                layers = [Layer(r, 0.2, texture=tex), Layer(0, 0.6, "disc")]
                sc = render(layers, (512, 768), seed=1, noise=0)
                true = render([replace(layers[0], extra=added(r)), layers[1]], (512, 768), seed=1, noise=0).image
                out = soften_bokeh(sc.image, sc.radius.astype(np.float32), 0.5, config=replace(SOFTEN, boost=0))
                focus = sc.radius == 0
                np.testing.assert_array_equal(out[focus], sc.image[focus])
                q = sc.interior & ~focus
                self.assertGreater(psnr(out[q], true[q]), 50)
                # ピントの合った物の縁も含めて、処理しないよりは真値に近づく
                self.assertGreater(psnr(out, true), psnr(sc.image, true) + 5)

    def test_depth_keeps_order(self):
        """奥のボケは手前の弱いボケへにじまず、前ボケはピントの合った部分の上へ広がる。"""
        r = np.full((200, 400), 6, np.float32)
        r[:, 200:] = 24
        depth = np.where(r == 6, 0.5, 0.1).astype(np.float32)
        img = np.full((200, 400, 3), 0.02, np.float32)
        img[:, 200:] = 0.8
        near = np.s_[80:120, 180:198]
        leak = [abs(soften_bokeh(img, r, 1.0, depth=d)[near] - 0.02).mean() for d in (None, depth)]
        self.assertGreater(leak[0], 0.05)
        self.assertLess(leak[1], 0.1 * leak[0])

        r[:, :200] = 0
        front = (r > 0).astype(np.float32)
        out = soften_bokeh(img, r, 1.0, p_front=front, config=replace(SOFTEN, boost=0))
        self.assertGreater(out[100, 190, 1], 0.05)
        out_of_reach = int(200 - added(24, 1.0) * SOFTEN.ratio) - 1        # いちばん大きい層の円も届かない所
        self.assertGreater(out_of_reach, 100)
        np.testing.assert_array_equal(out[:, :out_of_reach], img[:, :out_of_reach])

    def test_clipped_light_keeps_brightness_and_flat_area(self):
        """白飛びした玉は boost で明るいまま広がり、一様な面の明るさは変わらない。"""
        img = np.full((300, 300, 3), 0.05, np.float32)
        yy, xx = np.mgrid[:300, :300]
        img[np.hypot(yy - 150, xx - 150) < 10] = 1.0
        rad = np.full((300, 300), 12, np.float32)
        plain, lit = (soften_bokeh(img, rad, 1.0, config=replace(SOFTEN, boost=b)) for b in (0, 4))
        self.assertGreater(lit[150, 150, 1], plain[150, 150, 1])
        self.assertLessEqual(lit.max(), 1.001)
        # 空のような広い白の縁は、明るさの見込みを足さない (足すと縁に色のついた帯が出る)
        wide = np.full((200, 300, 3), 0.05, np.float32)
        wide[:, 150:] = 1.0
        a, b = (soften_bokeh(wide, rad[:200], 1.0, config=replace(SOFTEN, boost=q)) for q in (0, 4))
        np.testing.assert_allclose(a, b, atol=1e-3)
        # 大きいボケ・深度・白飛びが重なっても動く
        big = np.full((300, 300), 40, np.float32)
        both = soften_bokeh(img, big, 1.0, p_front=np.zeros_like(big), depth=np.zeros_like(big))
        self.assertGreater(both[150, 175, 1], 0.055)
        for v in (0.05, 0.9, 1.0, 3.0):
            flat = np.full((64, 64, 3), v, np.float32)
            np.testing.assert_allclose(soften_bokeh(flat, rad[:64, :64], 1.0), flat, rtol=2e-3)

    def test_keeps_grain(self):
        rng = np.random.default_rng(0)
        img = 0.2 + rng.normal(0, 0.01, (300, 300, 3)).astype(np.float32)
        out = soften_bokeh(img, np.full((300, 300), 16, np.float32), 1.0)
        self.assertAlmostEqual(out[50:-50, 50:-50].std() / img.std(), 1.0, delta=0.1)
        img[:40], img[40:50] = 0, -0.01
        self.assertTrue(np.isfinite(soften_bokeh(img, np.full((300, 300), 16, np.float32), 1.0)).all())

    def test_preview_matches_export(self):
        sc = render([Layer(24, 0.2, texture="foliage"), Layer(0, 0.6, "disc")], (768, 1152), seed=2)
        rad = sc.radius.astype(np.float32)

        def half(a):
            return cv2.resize(a, (576, 384), interpolation=cv2.INTER_AREA)
        full = half(soften_bokeh(sc.image, rad, 1.0))
        prev = soften_bokeh(half(sc.image), half(rad), 1.0, scale=0.5)
        effect = np.abs(full - half(sc.image)).mean()
        self.assertLess(np.abs(full - prev).mean(), 0.15 * effect)

    def test_kernel_and_zero_amount(self):
        k = apodized_disc(10)
        x = np.arange(len(k)) - len(k) // 2
        self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
        self.assertAlmostEqual(float((k.sum(0) * x ** 2).sum()) ** 0.5, 10 / 6 ** 0.5, delta=0.1)
        img, rad = step(12)
        np.testing.assert_array_equal(soften_bokeh(img, rad, 0), img)


if __name__ == "__main__":
    unittest.main()
