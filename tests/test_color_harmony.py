"""ColorHarmony (色彩の統一) の合格条件テスト。

実装の写経ではなく、出力がこうなっていれば OK という性質だけを確かめる。
作業空間は線形 ProPhoto RGB (HDR の >1 を含む)。乱数は固定 seed。
"""
import math
import os
import sys
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cores.color_harmony as color_harmony
import effects
from cores.highlight_shoulder import LUMA_PROPHOTO
from widgets import switch_reset_map

LUMA = np.asarray(LUMA_PROPHOTO, dtype=np.float64)


def _luma(rgb):
    return np.asarray(rgb, dtype=np.float64) @ LUMA


def _oklab_to_rgb(lightness, chroma, hue_deg):
    """OKLCh (配列) -> 線形 ProPhoto RGB float32 (..., 3)。"""
    h = np.radians(np.asarray(hue_deg, dtype=np.float64))
    lab = np.stack([np.broadcast_to(lightness, h.shape),
                    np.broadcast_to(chroma, h.shape) * np.cos(h),
                    np.broadcast_to(chroma, h.shape) * np.sin(h)], axis=-1)
    return color_harmony.oklab_to_prophoto(lab.astype(np.float32))


def _lch(rgb):
    """線形 ProPhoto RGB -> (L, C, h[deg]) (float64)。"""
    lab = color_harmony.prophoto_to_oklab(rgb).astype(np.float64)
    return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def _circular_std_deg(hue_deg):
    """色相 (度) の円周標準偏差 (度)。"""
    rad = np.radians(np.asarray(hue_deg, dtype=np.float64).ravel())
    r = math.hypot(np.cos(rad).mean(), np.sin(rad).mean())
    return math.degrees(math.sqrt(-2.0 * math.log(r)))


def _max_rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0e-12)))


def _hue_ramp(chroma, steps=4096):
    hue = np.linspace(0.0, 360.0, steps, endpoint=False)
    return hue, _oklab_to_rgb(0.6, chroma, hue)[None, :, :]


class ColorHarmonyCoreTest(unittest.TestCase):
    def test_gray_scale_is_not_moved(self):
        # R=G=B の灰色 (HDR を含む 0.001〜16) は、Unify を最大にしても動かない。
        ramp = np.geomspace(0.001, 16.0, 512).astype(np.float32)
        gray = np.repeat(ramp[None, :, None], 3, axis=2)
        out = color_harmony.apply_color_harmony(gray, [30.0], 100, 0)
        self.assertLessEqual(_max_rel_err(out, gray), 1.0e-5)

    def test_luma_is_preserved_on_random_hdr(self):
        rng = np.random.RandomState(1234)
        img = rng.uniform(0.0, 16.0, (256, 256, 3)).astype(np.float32)
        out = color_harmony.apply_color_harmony(img, [40.0], 80, 60)
        y_in = _luma(img)
        y_out = _luma(out)
        mask = y_in > 1.0e-3
        rel = np.abs(y_out[mask] - y_in[mask]) / y_in[mask]
        self.assertLessEqual(float(rel.max()), 1.0e-4)

    def test_exposure_invariance(self):
        rng = np.random.RandomState(99)
        img = rng.uniform(0.0, 16.0, (128, 128, 3)).astype(np.float32)
        a = color_harmony.apply_color_harmony(img * 4.0, [40.0], 70, 50)
        b = color_harmony.apply_color_harmony(img, [40.0], 70, 50) * 4.0
        # 値がほぼ 0 の成分は相対誤差が意味を持たないので、画素の最大値を基準にする。
        scale = np.maximum(np.abs(b).max(axis=-1, keepdims=True), 1.0e-6)
        self.assertLessEqual(float(np.max(np.abs(a - b) / scale)), 1.0e-4)

    def test_hue_spread_shrinks(self):
        # 基準 100° の ±40° に一様に散らした色相が、Unify に応じてまとまること。
        # 写像 h' = d - s*d*exp(-(d/45)^2) を一様分布で積分した理論値は
        # Unify=50 (s=0.45) で 0.716 倍、Unify=100 (s=0.9) で 0.445 倍。少し余裕を持たせて判定する。
        rng = np.random.RandomState(7)
        hue = rng.uniform(60.0, 140.0, 4096)
        img = _oklab_to_rgb(0.6, 0.12, hue)[None, :, :]
        std_in = _circular_std_deg(_lch(img)[2])
        for unify, limit in ((50, 0.75), (100, 0.48)):
            with self.subTest(unify=unify):
                out = color_harmony.apply_color_harmony(img, [100.0], unify, 0)
                std_out = _circular_std_deg(_lch(out)[2])
                self.assertLessEqual(std_out, std_in * limit)

    def _check_ramp(self, anchors, step_factor=None):
        hue, img = _hue_ramp(0.1)
        s = color_harmony.PULL_MAX                      # unify=100
        out = color_harmony.apply_color_harmony(img, anchors, 100, 0)
        hue_in = _lch(img)[2][0]
        hue_out = _lch(out)[2][0]
        # 出力色相を入力色相に対して unwrap する (差を -180..180 に収めて積算)
        delta = (hue_out - hue_in + 180.0) % 360.0 - 180.0
        hue_out_unwrapped = hue_in + delta
        diff = np.diff(hue_out_unwrapped)
        step = 360.0 / 4096.0
        # 継ぎ目 (先頭と末尾) を除く隣接差。入力の差分は 360 度の折り返しで負になる所があるので unwrap 済みを使う
        hue_in_unwrapped = np.unwrap(np.radians(hue_in)) * 180.0 / math.pi
        d_in = np.diff(hue_in_unwrapped)
        self.assertTrue(np.all(diff > 0.0), "色相の順序が入れ替わった (逆転した隣接差がある)")
        if step_factor is None:
            # 基準が1つのときの理論上限 (1 + 0.45s) 倍
            limit = d_in * (1.0 + 0.45 * s) * 1.01 + 0.03
        else:
            limit = d_in * step_factor + 0.03
        self.assertTrue(np.all(diff <= limit), "隣接画素の色相差が許容を超えた (段差)")
        self.assertAlmostEqual(float(np.median(d_in)), step, places=2)

    def test_hue_order_and_no_steps_single_anchor(self):
        self._check_ramp([100.0])

    def test_hue_order_and_no_steps_three_anchors_spread(self):
        # 60° 以上離れた3基準 (パレット) でも、順序が保たれ段差が元の 2 倍を超えない
        self._check_ramp([0.0, 60.0, 120.0], step_factor=2.0)

    def test_hue_order_and_no_steps_three_anchors_wide(self):
        self._check_ramp([30.0, 150.0, 270.0], step_factor=2.0)

    def test_outlier_desaturates_far_hue_and_keeps_anchor(self):
        far = _oklab_to_rgb(0.6, 0.12, 210.0)[None, None, :]
        anchor = _oklab_to_rgb(0.6, 0.12, 30.0)[None, None, :]
        far_out = color_harmony.apply_color_harmony(far, [30.0], 100, 0)
        anchor_out = color_harmony.apply_color_harmony(anchor, [30.0], 100, 0)
        c_far_in = _lch(far)[1].item()
        c_far_out = _lch(far_out)[1].item()
        c_anchor_in = _lch(anchor)[1].item()
        c_anchor_out = _lch(anchor_out)[1].item()
        self.assertLessEqual(c_far_out, c_far_in * 0.62)      # 38% 以上下がる (OUTLIER_SCALE=0.4)
        self.assertLessEqual(abs(c_anchor_out - c_anchor_in), c_anchor_in * 0.01)


# 参照用の公開値の行列 (cores の内部行列には頼らない)
_SRGB_TO_XYZ_D65 = np.array([[0.4124564, 0.3575761, 0.1804375],
                             [0.2126729, 0.7151522, 0.0721750],
                             [0.0193339, 0.1191920, 0.9503041]])
_XYZ_D65_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                             [-0.9692660, 1.8760108, 0.0415560],
                             [0.0556434, -0.2040259, 1.0572252]])
_PROPHOTO_TO_XYZ_D50 = np.array([[0.7977604897, 0.1351858372, 0.0313493496],
                                 [0.2880711282, 0.7118432178, 0.0000856540],
                                 [0.0, 0.0, 0.8251046025]])
_XYZ_D50_TO_D65 = np.array([[0.9555766, -0.0230393, 0.0631636],
                            [-0.0282895, 1.0099416, 0.0210077],
                            [0.0122982, -0.0204830, 1.3299098]])
_XYZ_D65_TO_LMS = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                            [0.0329845436, 0.9293118715, 0.0361456387],
                            [0.0482003018, 0.2643662691, 0.6338517070]])
_LMS_TO_OKLAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                          [1.9779984951, -2.4285922050, 0.4505937099],
                          [0.0259040371, 0.7827717662, -0.8086757660]])


class UiHueTest(unittest.TestCase):
    def _oklab_hue_of_linear_srgb(self, rgb):
        xyz = _SRGB_TO_XYZ_D65 @ np.asarray(rgb, dtype=np.float64)
        lab = _LMS_TO_OKLAB @ np.cbrt(_XYZ_D65_TO_LMS @ xyz)
        return math.degrees(math.atan2(lab[2], lab[1])) % 360.0

    def test_ui_hue_is_monotonic_and_covers_full_circle(self):
        anchors = np.array([color_harmony.ui_hue_to_anchor(h) for h in range(360)])
        unwrapped = np.unwrap(np.radians(anchors)) * 180.0 / math.pi
        # OKLab は青 (HSV 色相 231-240°) で色相が僅かに戻る (float64 の独立計算で
        # 264.14 -> 264.06 の逆行を確認済み。float32 の実装値で最大 0.1° 未満)。実用上は無視できるので 0.1° までの逆行は許す。
        # それ以外は単調増加で、色相環が畳まれたり飛んだりしないこと。
        steps = np.diff(unwrapped)
        self.assertGreater(float(steps.min()), -0.1, "UI 色相を回すと OKLab 色相が大きく逆戻りする")
        self.assertEqual(int(np.sum(steps <= 0.0)), int(np.sum(steps[228:242] <= 0.0)),
                         "青の付近以外で OKLab 色相が逆戻りする")
        # 359 -> 360(=0) の継ぎ目を含めて、ちょうど 1 周する
        total = unwrapped[-1] - unwrapped[0] + ((anchors[0] - anchors[-1]) % 360.0)
        self.assertAlmostEqual(total, 360.0, delta=0.5)

    def test_conventional_hues_land_on_matching_colors(self):
        red = self._oklab_hue_of_linear_srgb([1.0, 0.0, 0.0])
        d = (color_harmony.ui_hue_to_anchor(0) - red + 180.0) % 360.0 - 180.0
        self.assertLessEqual(abs(d), 6.0)
        orange = color_harmony.ui_hue_to_anchor(30)
        self.assertTrue(45.0 <= orange <= 75.0, orange)
        yellow = color_harmony.ui_hue_to_anchor(60)
        self.assertTrue(95.0 <= yellow <= 115.0, yellow)

    def test_custom_hue_40_glaze_is_amber_not_pink(self):
        anchor = color_harmony.ui_hue_to_anchor(40)
        gray = np.full((4, 4, 3), 0.18, dtype=np.float32)
        out = color_harmony.apply_color_harmony(gray, [anchor], 0, 100)[0, 0].astype(np.float64)
        r, g, b = _XYZ_D65_TO_SRGB @ (_XYZ_D50_TO_D65 @ (_PROPHOTO_TO_XYZ_D50 @ out))
        self.assertGreater(r, g)
        # ピンク (R > B > G) ではなく、琥珀 (R > G > B) になること
        self.assertGreater(g / b, 1.05)


class NoAnchorTest(unittest.TestCase):
    def test_no_anchors_and_no_glaze_returns_input_unchanged(self):
        rng = np.random.RandomState(21)
        img = rng.uniform(0.0, 4.0, (16, 16, 3)).astype(np.float32)
        out = color_harmony.apply_color_harmony(img, [], 100, 0)
        np.testing.assert_array_equal(out, img)

    def test_glaze_color_can_differ_from_the_unify_anchor(self):
        gray = np.full((4, 4, 3), 0.18, dtype=np.float32)
        out = color_harmony.apply_color_harmony(gray, [262.0], 50, 100, glaze_anchor_deg=70.0)
        _, _, hue = _lch(out)
        self.assertLessEqual(float(color_harmony._circular_distance(hue, 70.0).max()), 10.0)


class AnchorEstimateTest(unittest.TestCase):
    def _two_hue_image(self):
        rng = np.random.RandomState(5)
        hue = np.where(rng.uniform(size=(64, 64)) < 0.7, 200.0, 40.0)
        return _oklab_to_rgb(0.6, 0.12, hue)

    def test_peak_is_the_dominant_hue(self):
        img = self._two_hue_image()
        h0 = color_harmony.estimate_anchor_hue(img)
        self.assertIsNotNone(h0)
        self.assertLessEqual(abs(h0 - 200.0), 3.0)

    def test_estimate_is_exposure_independent(self):
        img = self._two_hue_image()
        h0 = color_harmony.estimate_anchor_hue(img)
        h4 = color_harmony.estimate_anchor_hue(img * 4.0)
        self.assertLessEqual(abs(h4 - h0), 0.01)
        self.assertLessEqual(abs(h4 - 200.0), 3.0)

    def test_gray_image_has_no_anchor(self):
        gray = np.full((32, 32, 3), 0.18, dtype=np.float32)
        self.assertIsNone(color_harmony.estimate_anchor_hue(gray))


def _srgb_oklab_hue(r, g, b):
    """ガンマ符号化 sRGB の色の OKLab 色相 (度)。_XYZ 系の参照行列で独立に求める。"""
    v = np.asarray([r, g, b], dtype=np.float64)
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    lab = _LMS_TO_OKLAB @ np.cbrt(_XYZ_D65_TO_LMS @ (_SRGB_TO_XYZ_D65 @ lin))
    return math.degrees(math.atan2(lab[2], lab[1])) % 360.0


class PaletteTest(unittest.TestCase):
    """青空 50% + 橙 25% + 緑 25% (+ マゼンタの外れ色) の風景。"""
    SKY_HUE = None

    @classmethod
    def setUpClass(cls):
        cls.SKY_HUE = _srgb_oklab_hue(0.35, 0.55, 0.95)
        rng = np.random.RandomState(2024)
        h, w = 100, 100
        n = h * w
        jitter = rng.uniform(-4.0, 4.0, n)
        # 領域ラベル: 0 空 / 1 橙 / 2 緑 / 3 マゼンタ (空の一部を置き換える)
        label = np.zeros(n, dtype=np.int64)
        label[n // 2: n // 2 + n // 4] = 1
        label[n // 2 + n // 4:] = 2
        label[rng.choice(n // 2, int(n * 0.03), replace=False)] = 3
        light = np.array([0.7, 0.65, 0.55, 0.6])[label]
        chroma = np.array([0.10, 0.13, 0.11, 0.12])[label]
        hue = np.array([cls.SKY_HUE, 55.0, 135.0, 340.0])[label] + jitter
        cls.label = label
        cls.hue_in = hue
        cls.img = _oklab_to_rgb(light, chroma, hue).reshape(h, w, 3)

    def _by_label(self, rgb):
        lightness, chroma, hue = _lch(rgb.reshape(-1, 3))
        return chroma, hue

    def test_palette_finds_blue_orange_green_with_blue_first(self):
        palette = color_harmony.estimate_palette(self.img)
        self.assertEqual(len(palette), 3, palette)
        self.assertLessEqual(float(color_harmony._circular_distance(palette[0], self.SKY_HUE)), 6.0)
        for target in (55.0, 135.0):
            self.assertLessEqual(min(float(color_harmony._circular_distance(a, target)) for a in palette[1:]), 6.0,
                                 (target, palette))

    def test_palette_colors_keep_chroma_and_outlier_loses_it(self):
        palette = color_harmony.estimate_palette(self.img)
        out = color_harmony.apply_color_harmony(self.img, palette, 100, 0)
        c_in, _ = self._by_label(self.img)
        c_out, _ = self._by_label(out)
        for label, name in ((0, 'sky'), (1, 'orange'), (2, 'green')):
            m = self.label == label
            self.assertGreaterEqual(float(c_out[m].mean()), 0.97 * float(c_in[m].mean()), name)
        m = self.label == 3
        self.assertLessEqual(float(c_out[m].mean()), 0.70 * float(c_in[m].mean()), 'magenta outlier')

    def test_hue_variance_shrinks_inside_each_palette_cluster(self):
        palette = color_harmony.estimate_palette(self.img)
        out = color_harmony.apply_color_harmony(self.img, palette, 100, 0)
        _, h_in = self._by_label(self.img)
        _, h_out = self._by_label(out)
        for label, name in ((1, 'orange'), (2, 'green')):
            m = self.label == label
            self.assertLessEqual(_circular_std_deg(h_out[m]), 0.6 * _circular_std_deg(h_in[m]), name)

    def test_palette_is_exposure_independent(self):
        base = color_harmony.estimate_palette(self.img)
        bright = color_harmony.estimate_palette(self.img * 4.0)
        self.assertEqual(len(base), len(bright))
        for a, b in zip(base, bright):
            self.assertLessEqual(float(color_harmony._circular_distance(a, b)), 0.01)

    def test_gray_only_image_has_empty_palette(self):
        gray = np.full((32, 32, 3), 0.18, dtype=np.float32)
        self.assertEqual(color_harmony.estimate_palette(gray), [])

    def test_scattered_hues_still_give_one_anchor(self):
        # どの色相も全体の 15% に届かないほど散らばった画像でも、最大のピーク1つは返す
        rng = np.random.RandomState(8)
        img = _oklab_to_rgb(0.6, 0.12, rng.uniform(0.0, 360.0, (64, 64)))
        palette = color_harmony.estimate_palette(img)
        self.assertGreaterEqual(len(palette), 1)

    def test_palette_anchors_are_separated(self):
        palette = color_harmony.estimate_palette(self.img)
        for i in range(len(palette)):
            for j in range(i + 1, len(palette)):
                self.assertGreaterEqual(float(color_harmony._circular_distance(palette[i], palette[j])),
                                        color_harmony.PALETTE_MIN_SEP_DEG)


def _rel_chroma(rgb):
    lightness, chroma, _ = _lch(rgb)
    return chroma / lightness


def _cluster_image(rc, hue_deg=50.0, lightness=0.6):
    """色相 hue_deg、L=lightness で、相対彩度 C/L が rc (1 次元配列) の画素を 1 行に並べた画像。"""
    rc = np.asarray(rc, dtype=np.float64)
    return _oklab_to_rgb(lightness, rc * lightness, np.full(rc.shape, hue_deg))[None, :, :]


class ChromaUnifyTest(unittest.TestCase):
    def test_chroma_spread_shrinks_and_mean_is_kept(self):
        rc = np.linspace(0.08, 0.30, 4096)
        img = _cluster_image(rc)
        out = color_harmony.apply_color_harmony(img, [50.0], 100, 0)
        rc_in = _rel_chroma(img)
        rc_out = _rel_chroma(out)
        self.assertLessEqual(float(rc_out.std()), 0.55 * float(rc_in.std()))
        self.assertLessEqual(abs(float(rc_out.mean()) / float(rc_in.mean()) - 1.0), 0.15)

    def test_raising_chroma_is_capped(self):
        # 大半が鮮やか (rc=0.30) な中の少数 (5%) の低彩度 (rc=0.08, 肌のような色) は、
        # 平均へ引き上げられても元の 1.3 倍までで止まる
        rc = np.full(4000, 0.30)
        rc[:200] = 0.08
        img = _cluster_image(rc)
        out = color_harmony.apply_color_harmony(img, [50.0], 100, 0)
        small = _rel_chroma(out)[0, :200]
        self.assertLessEqual(float(small.max()), 1.3 * 0.08 + 1.0e-3)
        self.assertGreaterEqual(float(small.min()), 0.08 - 1.0e-4)
        self.assertGreater(float(small.mean()), 0.08 + 0.005)   # 実際に引き上げられている

    def test_lowering_chroma_works(self):
        rc = np.concatenate([np.full(2048, 0.30), np.full(2048, 0.08)])
        img = _cluster_image(rc)
        out = color_harmony.apply_color_harmony(img, [50.0], 100, 0)
        vivid = _rel_chroma(out)[0, :2048]
        self.assertLess(float(vivid.max()), 0.30 * 0.8)

    def test_neutrals_are_not_colorized(self):
        rc = np.concatenate([np.full(2048, 0.25), np.full(1024, 0.15)])
        colorful = _cluster_image(rc)
        gray = np.full((1, 1024, 3), 0.18, dtype=np.float32)
        img = np.concatenate([colorful, gray], axis=1)
        out = color_harmony.apply_color_harmony(img, [50.0], 100, 0)
        self.assertLess(float(_rel_chroma(out)[0, -1024:].max()), 0.01)

    def test_cluster_chroma_estimate_is_exposure_independent(self):
        PaletteTest.setUpClass()
        img = PaletteTest.img
        anchors = color_harmony.estimate_palette(img)
        base = color_harmony.estimate_cluster_chroma(img, anchors)
        bright = color_harmony.estimate_cluster_chroma(img * 4.0, anchors)
        self.assertEqual(len(base), len(anchors))
        for a, b in zip(base, bright):
            self.assertLessEqual(abs(a - b), 1.0e-4)

    def test_achromatic_image_gives_nan_cluster_chroma(self):
        gray = np.full((16, 16, 3), 0.18, dtype=np.float32)
        stats = color_harmony.estimate_cluster_chroma(gray, [50.0, 230.0])
        self.assertEqual(len(stats), 2)
        self.assertTrue(all(math.isnan(t) for t in stats))


class MultiColorLandscapeTest(unittest.TestCase):
    """青空 + 赤・橙・黄・緑のブロック。暖色クラスタは平滑化後に緑ピークの肩になる。"""

    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(31)
        size, block = 300, 15
        sky_rows = int(size * 0.4)
        palette = [(0.35, 0.75, 0.15), (0.85, 0.55, 0.2), (0.95, 0.75, 0.1),
                   (0.9, 0.3, 0.1), (0.5, 0.8, 0.2), (0.8, 0.75, 0.1)]
        encoded = np.empty((size, size, 3), dtype=np.float64)
        encoded[:sky_rows] = (0.35, 0.55, 0.95)
        for y in range(sky_rows, size, block):
            for x in range(0, size, block):
                color = np.array(palette[rng.randint(len(palette))]) * rng.uniform(0.6, 1.0)
                encoded[y:y + block, x:x + block] = color
        linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
        cls.img = (linear @ color_harmony._SRGB_TO_PROPHOTO.T).astype(np.float32)
        cls.sky_hue = _srgb_oklab_hue(0.35, 0.55, 0.95)

    def test_palette_has_sky_green_and_warm_anchors(self):
        palette = color_harmony.estimate_palette(self.img)
        self.assertEqual(len(palette), 3, palette)
        self.assertTrue(any(float(color_harmony._circular_distance(a, self.sky_hue)) <= 15.0 for a in palette),
                        ('sky', palette))
        self.assertTrue(any(115.0 <= a <= 150.0 for a in palette), ('green', palette))
        self.assertTrue(any(30.0 <= a <= 100.0 for a in palette), ('warm', palette))

    def test_warm_foliage_keeps_its_chroma_with_auto_palette(self):
        palette = color_harmony.estimate_palette(self.img)
        out = color_harmony.apply_color_harmony(self.img, palette, 100, 0)
        _, c_in, h_in = _lch(self.img)
        _, c_out, _ = _lch(out)
        warm = (h_in >= 20.0) & (h_in <= 100.0)
        self.assertGreater(int(warm.sum()), 1000)
        self.assertGreaterEqual(float(c_out[warm].mean()), 0.90 * float(c_in[warm].mean()))


class GlazeTest(unittest.TestCase):
    def test_glaze_tints_neutral_gray_toward_anchor_and_keeps_luma(self):
        gray_level = 0.18
        gray = np.full((8, 8, 3), gray_level, dtype=np.float32)
        out = color_harmony.apply_color_harmony(gray, [40.0], 0, 100)
        lightness, chroma, hue = _lch(out)
        self.assertLessEqual(float(np.abs(hue - 40.0).max()), 10.0)
        self.assertGreaterEqual(float((chroma / lightness).min()), 0.02)
        # 乗算した後に Y を戻すので、灰色の Y (= gray_level) が保たれる
        self.assertLessEqual(float(np.abs(_luma(out) - gray_level).max()), gray_level * 1.0e-4)

    def test_glaze_leaves_saturated_pixels_hue_alone(self):
        # 相対彩度 C/L が 0.25 以上の画素は、グレーズで色相が 1 度以上動かない
        hue_in = np.linspace(0.0, 360.0, 36, endpoint=False)
        img = _oklab_to_rgb(0.6, 0.20, hue_in)[None, :, :]   # C/L = 0.33
        out = color_harmony.apply_color_harmony(img, [40.0], 0, 100)
        d = (_lch(out)[2] - _lch(img)[2] + 180.0) % 360.0 - 180.0
        self.assertLess(float(np.abs(d).max()), 1.0)


class ColorHarmonyEffectTest(unittest.TestCase):
    def _efconfig(self):
        efconfig = effects.EffectConfig()
        efconfig.disp_info = (0, 0, 16, 16, 1.0)
        return efconfig

    def test_registered_between_clean_highlight_and_look_lut(self):
        lv2_keys = list(effects.create_effects()[2].keys())
        self.assertIn('color_harmony', lv2_keys)
        self.assertGreater(lv2_keys.index('color_harmony'), lv2_keys.index('clean_highlight'))
        self.assertLess(lv2_keys.index('color_harmony'), lv2_keys.index('look_lut'))

    def test_switch_reset_target(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertEqual(targets["switch_color_harmony"], (2, "color_harmony", None))

    def test_noop_when_unify_and_glaze_are_zero(self):
        img = _oklab_to_rgb(0.6, 0.12, np.full((16, 16), 100.0))
        diff = effects.ColorHarmonyEffect().make_diff(
            img, {'harmony_unify': 0, 'harmony_glaze': 0}, self._efconfig())
        self.assertIsNone(diff)

    def test_custom_key_produces_a_result(self):
        rng = np.random.RandomState(3)
        img = _oklab_to_rgb(0.6, 0.12, rng.uniform(0.0, 360.0, (16, 16)))
        diff = effects.ColorHarmonyEffect().make_diff(
            img, {'harmony_key': 'Custom', 'harmony_hue': 100, 'harmony_unify': 50, 'harmony_glaze': 0},
            self._efconfig())
        self.assertIsNotNone(diff)
        self.assertEqual(diff.shape, img.shape)
        self.assertEqual(diff.dtype, np.float32)

    def test_auto_on_gray_image_is_noop(self):
        gray = np.full((16, 16, 3), 0.18, dtype=np.float32)
        diff = effects.ColorHarmonyEffect().make_diff(
            gray, {'harmony_key': 'Auto', 'harmony_unify': 60, 'harmony_glaze': 0}, self._efconfig())
        self.assertIsNone(diff)

    def test_glaze_color_follows_hue_slider_in_auto_on_a_colorful_image(self):
        # Key が Auto でも、グレーズの色は画像の主色 (空の青) ではなく Hue スライダーの色になる
        MultiColorLandscapeTest.setUpClass()
        landscape = MultiColorLandscapeTest.img
        gray_strip = np.full((30, landscape.shape[1], 3), 0.18, dtype=np.float32)
        img = np.concatenate([landscape, gray_strip], axis=0)
        diff = effects.ColorHarmonyEffect().make_diff(
            img, {'harmony_key': 'Auto', 'harmony_hue': 40, 'harmony_unify': 0, 'harmony_glaze': 100},
            self._efconfig())
        self.assertIsNotNone(diff)
        _, chroma, hue = _lch(diff[landscape.shape[0]:])
        target = color_harmony.ui_hue_to_anchor(40)
        self.assertLessEqual(float(color_harmony._circular_distance(hue, target).max()), 10.0)
        self.assertGreater(float(chroma.min()), 0.02)

    def test_auto_on_gray_image_with_glaze_tints_it_with_the_hue_color(self):
        gray = np.full((16, 16, 3), 0.18, dtype=np.float32)
        diff = effects.ColorHarmonyEffect().make_diff(
            gray, {'harmony_key': 'Auto', 'harmony_hue': 40, 'harmony_unify': 50, 'harmony_glaze': 60},
            self._efconfig())
        self.assertIsNotNone(diff)
        _, chroma, hue = _lch(diff)
        target = color_harmony.ui_hue_to_anchor(40)
        self.assertLessEqual(float(color_harmony._circular_distance(hue, target).max()), 10.0)
        self.assertGreater(float(chroma.min()), 0.01)
        self.assertLessEqual(float(np.abs(_luma(diff) - 0.18).max()), 0.18 * 1.0e-4)

    def test_auto_on_gray_image_without_glaze_is_still_noop(self):
        gray = np.full((16, 16, 3), 0.18, dtype=np.float32)
        diff = effects.ColorHarmonyEffect().make_diff(
            gray, {'harmony_key': 'Auto', 'harmony_hue': 40, 'harmony_unify': 50, 'harmony_glaze': 0},
            self._efconfig())
        self.assertIsNone(diff)

    def test_auto_landscape_warm_foliage_keeps_chroma_at_full_unify(self):
        MultiColorLandscapeTest.setUpClass()
        img = MultiColorLandscapeTest.img
        diff = effects.ColorHarmonyEffect().make_diff(
            img, {'harmony_key': 'Auto', 'harmony_unify': 100, 'harmony_glaze': 0}, self._efconfig())
        self.assertIsNotNone(diff)
        _, c_in, h_in = _lch(img)
        _, c_out, _ = _lch(diff)
        warm = (h_in >= 20.0) & (h_in <= 100.0)
        ratio = float(c_out[warm].mean()) / float(c_in[warm].mean())
        self.assertGreaterEqual(ratio, 0.85, ratio)

    def test_legacy_auto_2_colors_behaves_as_auto(self):
        rng = np.random.RandomState(4)
        img = _oklab_to_rgb(0.6, 0.12, rng.uniform(150.0, 250.0, (16, 16)))
        param = {'harmony_unify': 60, 'harmony_glaze': 0}
        legacy = effects.ColorHarmonyEffect().make_diff(
            img, dict(param, harmony_key='Auto 2 Colors'), self._efconfig())
        auto = effects.ColorHarmonyEffect().make_diff(
            img, dict(param, harmony_key='Auto'), self._efconfig())
        self.assertIsNotNone(legacy)
        np.testing.assert_array_equal(legacy, auto)

    def test_auto_anchor_is_stable_when_zoomed(self):
        # ズーム中 (可視領域だけの画像) でも、全体から作った基準色相を使い続ける
        rng = np.random.RandomState(11)
        full = _oklab_to_rgb(0.6, 0.12, np.where(rng.uniform(size=(32, 32)) < 0.8, 200.0, 40.0))
        visible = _oklab_to_rgb(0.6, 0.12, np.full((32, 32), 40.0))
        param = {'harmony_key': 'Auto', 'harmony_unify': 60, 'harmony_glaze': 0}
        effect = effects.ColorHarmonyEffect()
        stable = self._efconfig()
        effect.make_diff(full, dict(param), stable)
        anchor_full = effect._anchor_estimate.value[0]
        zoomed = self._efconfig()
        zoomed.is_zoomed = True
        effect.make_diff(visible, dict(param, harmony_glaze=1), zoomed)
        self.assertLessEqual(abs(effect._anchor_estimate.value[0] - anchor_full), 1.0e-6)
        self.assertLessEqual(abs(anchor_full - 200.0), 3.0)


if __name__ == "__main__":
    unittest.main()
