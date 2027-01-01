"""対数域ピボットのコントラスト(adjust_luminance_contrast)のゴール判定テスト。"""
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import effects
from cores import core
from effect_backends import tone_adapter
from enums import EffectMode

C = 0.18


def _grey(values):
    v = np.asarray(values, dtype=np.float32)
    return np.repeat(v[:, None, None], 3, axis=2)


def _ramp(lo, hi, n):
    return np.exp(np.linspace(math.log(lo), math.log(hi), n)).astype(np.float32)


def _lstar(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, y * 24389 / 27)


def _con(values, cf, c=C):
    return core.adjust_luminance_contrast(_grey(values), cf, c=c)[:, 0, 0]


def _norm(img):
    y = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    return 0.5 * y + 0.5 * img[..., :3].max(axis=-1)


class ContrastLogTest(unittest.TestCase):
    def test_no_crush_to_zero(self):
        ramp = _ramp(1e-4, 0.6, 4096)
        out = _con(ramp, 100)
        self.assertTrue(np.all(out > 0.0))
        self.assertTrue(np.all(np.diff(out) > 0.0))

    def test_no_cliff_when_combined_with_shadow_lift(self):
        def after_tone(y):
            out = tone_adapter.adjust_tone(_grey(y), shadows=100, resolution_scale=0.001)
            return out[:, 0, 0]

        def max_jump(y):
            return float(np.max(np.abs(np.diff(_lstar(y)))))

        def old_clamp(ramp):
            # 旧仕様(線形で伸ばして 0 で止める)の再現
            return np.maximum(0.18 + (ramp - 0.18) * 1.5, 0.0).astype(np.float32)

        ramp = _ramp(1e-4, 0.6, 4096)
        jump_new = max_jump(after_tone(_con(ramp, 100)))
        self.assertLessEqual(jump_new, 1.0)

        # このテストが意味を持つ証拠: 旧仕様は同じ条件で崖を作る。
        # 0 に潰れた領域の縁は連続関数なので、崖の大きさは隣接サンプルの間隔に比例する。
        # 4096 点(間隔 0.2%)では旧仕様でも L* 1.4 程度だが、ノイズのある実写の隣接画素に
        # 相当する粗い 256 点(間隔 3.5%)の ramp なら L* 10 を超える。
        jump_old_dense = max_jump(after_tone(old_clamp(ramp)))
        self.assertGreater(jump_old_dense, 5.0 * jump_new)
        coarse = _ramp(1e-4, 0.6, 256)
        self.assertGreater(max_jump(after_tone(old_clamp(coarse))), 10.0)

    def test_pivot_pixel_is_unchanged(self):
        for c in (0.05, 0.18, 0.5):
            for cf in (-100, -50, 50, 100):
                out = _con([c], cf, c=c)[0]
                self.assertLessEqual(abs(math.log2(out / c)), 1e-4, (c, cf))

    def test_direction(self):
        below = [0.01, 0.05, 0.1]
        above = [0.3, 1.0, 4.0]
        up = _con(below + above, 100)
        np.testing.assert_array_less(up[:3], below)
        np.testing.assert_array_less(above, up[3:])
        dn = _con(below + above, -100)
        np.testing.assert_array_less(below, dn[:3])
        np.testing.assert_array_less(dn[3:], above)

    def test_channel_ratios_preserved(self):
        colors = np.array([[[0.4, 0.2, 0.1]], [[0.003, 0.0004, 0.0001]],
                           [[2.0, 0.5, 0.05]], [[0.02, 0.0, 0.0]]], dtype=np.float32)
        for cf in (-100, 100):
            out = core.adjust_luminance_contrast(colors, cf, c=C)
            gain = out[:, 0, 0] / colors[:, 0, 0]
            for ch in (1, 2):
                nz = colors[:, 0, ch] > 0
                np.testing.assert_allclose(out[nz, 0, ch] / colors[nz, 0, ch], gain[nz], rtol=1e-5)
            # 純色(G=B=0)も 0 のまま
            self.assertEqual(float(out[3, 0, 1]), 0.0)
            self.assertEqual(float(out[3, 0, 2]), 0.0)

    def test_black_stays_exactly_zero(self):
        black = np.zeros((3, 3, 3), dtype=np.float32)
        for cf in (-100, 100):
            np.testing.assert_array_equal(core.adjust_luminance_contrast(black, cf, c=C), black)

    def test_monotonic(self):
        ramp = _ramp(2.0 ** -14, 2.0 ** 5, 4096)
        for cf in (-100, -50, 50, 100):
            out = _con(ramp, cf)
            self.assertTrue(np.all(np.diff(out) > 0.0), cf)

    def test_bounded_hdr(self):
        p8, p9 = C * 2.0 ** 8, C * 2.0 ** 9
        o8, o9 = _con([p8, p9], 100)
        self.assertLessEqual(math.log2(o8 / p8), (1.5 - 1.0) * 2.5 + 0.01)
        d = math.log2(o9 / o8)
        self.assertGreaterEqual(d, 1.0)
        self.assertLessEqual(d, 1.05)

    def test_deep_shadow_at_minus_100_is_lifted_but_still_dark(self):
        out = float(_con([0.01], -100)[0])
        self.assertGreater(out, 0.01)
        self.assertLess(out, 0.05)


def _smooth_image(h, w, seed, lo=0.005, hi=3.0):
    rng = np.random.default_rng(seed)
    n = rng.random((h, w), dtype=np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(h, w) / 24.0)
    n = (n - n.min()) / (n.max() - n.min())
    lum = lo * (hi / lo) ** n
    return (lum[..., None] * np.array([1.0, 0.9, 0.8], dtype=np.float32)).astype(np.float32)


class ContrastPivotEstimateTest(unittest.TestCase):
    def test_robust_to_single_hot_pixel(self):
        base = _smooth_image(256, 256, 3)
        hot = base.copy()
        hot[100, 120] = 1000.0
        a, b = core.estimate_contrast_pivot(base), core.estimate_contrast_pivot(hot)
        self.assertLessEqual(abs(b - a) / a, 1e-3)

    def test_preview_matches_full_resolution(self):
        full = _smooth_image(2048, 3072, 5)
        prev = cv2.resize(full, (768, 512), interpolation=cv2.INTER_AREA)
        a, b = core.estimate_contrast_pivot(full), core.estimate_contrast_pivot(prev)
        self.assertLessEqual(abs(b - a) / a, 0.02)

    def test_clamped_to_range(self):
        lo, hi = 0.18 * 2 ** -1.5, 0.18 * 2 ** 1.5
        black = np.zeros((32, 32, 3), np.float32)
        bright = np.full((32, 32, 3), 500.0, np.float32)
        self.assertAlmostEqual(core.estimate_contrast_pivot(black), lo, places=6)
        self.assertAlmostEqual(core.estimate_contrast_pivot(bright), hi, places=6)
        self.assertIsInstance(core.estimate_contrast_pivot(black), float)


class _Efconfig(effects.EffectConfig):
    def __init__(self, is_zoomed=False, mode=EffectMode.PREVIEW, stable=4321, file_path="a.jpg"):
        super().__init__()
        self.is_zoomed = is_zoomed
        self.mode = mode
        self.stable_upstream_hash = stable
        self.file_path = file_path
        self.disp_info = (0, 0, 64, 64, 1.0)
        self.resolution_scale = 1.0


class ContrastPivotCacheTest(unittest.TestCase):
    PARAM = {"switch_exposure_contrast": True, "contrast": 50}

    @staticmethod
    def _pivot(eff):
        return eff._pivot_estimate.value

    def test_zoomed_frame_reuses_stable_pivot(self):
        full = _smooth_image(64, 64, 11)
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ContrastEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False))
        stable = self._pivot(eff)
        eff.make_diff(zoomed, dict(self.PARAM, contrast=40), _Efconfig(is_zoomed=True))
        self.assertEqual(self._pivot(eff), stable)
        self.assertFalse(eff._pivot_estimate.provisional)

    def test_provisional_pivot_is_replaced_on_stable_frame(self):
        full = _smooth_image(64, 64, 13)
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ContrastEffect()
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True))
        provisional = self._pivot(eff)
        self.assertTrue(eff._pivot_estimate.provisional)
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False))
        self.assertFalse(eff._pivot_estimate.provisional)
        self.assertNotEqual(self._pivot(eff), provisional)
        self.assertEqual(self._pivot(eff), core.estimate_contrast_pivot(full))

    def test_zoomed_upstream_change_keeps_stable_pivot(self):
        # 全体表示で作ったピボットがあれば、ズーム中に上流(=キー)が変わっても
        # 可視領域から作り直さず、全体のピボットを使い続ける。
        full = _smooth_image(64, 64, 41)
        zoomed = full[:16, :16] * 5.0 + 0.2
        self.assertNotEqual(core.estimate_contrast_pivot(zoomed),
                            core.estimate_contrast_pivot(full))
        eff = effects.ContrastEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1))
        stable = self._pivot(eff)
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2))
        self.assertEqual(self._pivot(eff), stable)
        self.assertTrue(eff._pivot_estimate.provisional)

    def test_stable_frame_after_zoomed_upstream_change_recomputes_pivot(self):
        full = _smooth_image(64, 64, 43)
        full2 = full * 0.3
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ContrastEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1))
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2))
        eff.make_diff(full2, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=2))
        self.assertFalse(eff._pivot_estimate.provisional)
        self.assertEqual(self._pivot(eff), core.estimate_contrast_pivot(full2))

    def test_zoomed_frame_of_another_image_does_not_reuse_stable_pivot(self):
        full = _smooth_image(64, 64, 47)
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ContrastEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1, file_path="x.jpg"))
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2, file_path="y.jpg"))
        self.assertEqual(self._pivot(eff), core.estimate_contrast_pivot(zoomed))
        self.assertTrue(eff._pivot_estimate.provisional)

    def test_provisional_estimate_survives_reeffect(self):
        full = _smooth_image(64, 64, 19)
        eff = effects.ContrastEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False))
        stable = self._pivot(eff)
        eff.reeffect()
        self.assertEqual(self._pivot(eff), stable)

    def test_upstream_slider_change_invalidates_key(self):
        eff = effects.ContrastEffect()
        eff.upstream_effects = [effects.ExposureEffect()]
        k = lambda p: effects._make_upstream_estimate_key(_Efconfig(), p, eff.upstream_effects)
        self.assertNotEqual(k({"exposure": 0.0}), k({"exposure": 1.0}))

    def test_registered_with_upstream_effects(self):
        lv = effects.create_effects()
        con = lv[2]["contrast"]
        self.assertIn(lv[2]["exposure"], con.upstream_effects)
        self.assertIn(lv[1][next(iter(lv[1]))], con.upstream_effects)
        self.assertNotIn(con, con.upstream_effects)
        self.assertNotIn(lv[2]["tone"], con.upstream_effects)
        self.assertNotIn(lv[2]["curves"], con.upstream_effects)


class ContrastEffectDispatchTest(unittest.TestCase):
    def test_contrast_slider_is_passed_to_core_without_halving(self):
        image = np.full((6, 8, 3), 0.3, dtype=np.float32)
        efconfig = SimpleNamespace(disp_info=(0, 0, 8, 6, 1.0), resolution_scale=1.0,
                                   mode=EffectMode.PREVIEW, is_zoomed=False,
                                   stable_upstream_hash=1, upstream_hash=1)
        param = {"switch_exposure_contrast": True, "contrast": 100}
        with mock.patch.object(core, "adjust_luminance_contrast", return_value=image) as patched:
            effects.ContrastEffect().make_diff(image, param, efconfig)
        patched.assert_called_once()
        self.assertEqual(patched.call_args.args[1], 100)
        self.assertIsInstance(patched.call_args.kwargs["c"], float)

    def test_zero_contrast_skips_core(self):
        image = np.full((6, 8, 3), 0.3, dtype=np.float32)
        efconfig = SimpleNamespace(disp_info=(0, 0, 8, 6, 1.0), resolution_scale=1.0,
                                   mode=EffectMode.PREVIEW, is_zoomed=False,
                                   stable_upstream_hash=1, upstream_hash=1)
        with mock.patch.object(core, "adjust_luminance_contrast") as patched:
            out = effects.ContrastEffect().make_diff(
                image, {"switch_exposure_contrast": True, "contrast": 0}, efconfig)
        patched.assert_not_called()
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
