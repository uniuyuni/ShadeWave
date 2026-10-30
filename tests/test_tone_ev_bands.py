"""Tone(EV 帯域方式)のゴール判定テスト。実装詳細ではなく結果の性質だけを見る。"""
import itertools
import pathlib
import sys
import unittest

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import effects
from effect_backends import tone_adapter
from enums import EffectMode

tone = tone_adapter.adjust_tone


def _norm(img):
    y = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    return 0.5 * y + 0.5 * img.max(axis=-1)


def _ev(a, b):
    """b/a の EV。"""
    return np.log2(np.maximum(b, 1e-12) / np.maximum(a, 1e-12))


def _grey(v, shape=(64, 64)):
    return np.full((*shape, 3), v, dtype=np.float32)


def _ramp(lo=-12, hi=4, width=1024, rows=8):
    v = (2.0 ** np.linspace(lo, hi, width)).astype(np.float32)
    return np.repeat(np.repeat(v[None, :, None], 3, axis=2), rows, axis=0), v


def _smooth_image(h, w, seed, lo=0.01, hi=2.0):
    rng = np.random.default_rng(seed)
    n = rng.random((h, w), dtype=np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(h, w) / 24.0)
    n = (n - n.min()) / (n.max() - n.min())
    lum = lo * (hi / lo) ** n
    tint = np.array([1.0, 0.9, 0.8], dtype=np.float32)
    return (lum[..., None] * tint).astype(np.float32)


class ToneEvBandsTest(unittest.TestCase):
    def test_mid_grey_is_invariant(self):
        img = _grey(0.18)
        for name in ("highlights", "shadows", "white_level", "black_level"):
            for v in (-100, 100):
                out = tone(img, **{name: v})
                self.assertLessEqual(float(np.max(np.abs(_ev(img, out)))), 0.1, (name, v))

    def test_blacks_never_touch_bright_or_hdr(self):
        img, v = _ramp()
        for lv in (-100, 100):
            o = tone(img, black_level=lv)[0, :, 0]
            hdr = v >= 1.0
            np.testing.assert_allclose(o[hdr], v[hdr], rtol=1e-4)
            bright = v >= 0.09
            self.assertLessEqual(float(np.max(np.abs(_ev(v[bright], o[bright])))), 0.02, lv)

    def test_blacks_are_visible(self):
        img = np.zeros((4, 6, 3), np.float32)
        vals = [0.002, 0.004, 0.007, 0.01, 0.02]
        for i, x in enumerate(vals):
            img[0, i] = x
        up = tone(img, black_level=100)
        dn = tone(img, black_level=-100)
        for i, x in enumerate(vals[:4]):
            self.assertGreaterEqual(float(_ev(x, up[0, i, 0])), 1.0, x)
            if dn[0, i, 0] > 0:
                self.assertGreaterEqual(float(-_ev(x, dn[0, i, 0])), 1.0, x)
        self.assertGreaterEqual(float(_ev(0.02, up[0, 4, 0])), 0.5)
        self.assertGreaterEqual(float(-_ev(0.02, dn[0, 4, 0])), 0.5)

    def test_blacks_minus_crushes_deep_shadows_to_zero(self):
        img = np.zeros((2, 5, 3), np.float32)
        for i, x in enumerate([0.0, 0.0005, 0.001, 0.0015, 0.002]):
            img[0, i] = x
        out = tone(img, black_level=-100)
        self.assertTrue(np.all(out[0] == 0.0), out[0])

    def test_blacks_plus_lifts_true_black_neutrally(self):
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 1] = (0.012, 0.006, 0.003)
        out = tone(img, black_level=100)
        self.assertGreater(float(out[0, 0, 0]), 0.002)
        self.assertTrue(out[0, 0, 0] == out[0, 0, 1] == out[0, 0, 2])
        c = out[0, 1]
        self.assertGreater(float(c[1]), 0.006)
        np.testing.assert_allclose(c[0] / c[1], 2.0, rtol=1e-4)
        np.testing.assert_allclose(c[2] / c[1], 0.5, rtol=1e-4)

    def test_whites_change_top_contrast(self):
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 0] = 1.0
        img[0, 1] = 2.0
        for lv, want in ((-100, 0.5), (100, 1.5)):
            out = tone(img, white_level=lv, white_point=4.0)
            self.assertAlmostEqual(float(_ev(out[0, 0, 0], out[0, 1, 0])), want, delta=0.05, msg=lv)

    def test_whites_shift_but_do_not_compress_above_white_point(self):
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 0] = 8.0
        img[0, 1] = 16.0
        for lv in (-100, 100):
            out = tone(img, white_level=lv, white_point=4.0)
            self.assertAlmostEqual(float(_ev(out[0, 0, 0], out[0, 1, 0])), 1.0, delta=0.02, msg=lv)
            move = float(_ev(8.0, out[0, 0, 0]))
            self.assertAlmostEqual(move, 1.5 if lv > 0 else -1.5, delta=0.1, msg=lv)

    def test_whites_never_touch_mid_or_shadows(self):
        img, v = _ramp()
        for w in (0.18 * 2.0 ** 1.5, 2.0):
            for lv in (-100, 100):
                o = tone(img, white_level=lv, white_point=w)[0, :, 0]
                low = v <= 0.18
                self.assertLessEqual(float(np.max(np.abs(_ev(v[low], o[low])))), 0.01, (w, lv))

    def test_highlights_and_shadows_are_strong(self):
        hi = 0.18 * 2.0 ** 5.5
        sh = 0.18 * 2.0 ** -5.5
        for lv in (-100, 100):
            out = tone(_grey(hi, (512, 512)), highlights=lv, resolution_scale=0.1)
            self.assertGreaterEqual(float(_ev(hi, out[256, 256, 0])) * np.sign(lv), 2.5, lv)
        out = tone(_grey(sh, (512, 512)), shadows=100, resolution_scale=0.1)
        self.assertGreaterEqual(float(_ev(sh, out[256, 256, 0])), 2.5)

    def test_every_slider_combination_keeps_tonal_order(self):
        img, v = _ramp(lo=-12, hi=5, width=4096, rows=32)
        for hl, sh, wh, bl in itertools.product((-100, 0, 100), repeat=4):
            out = tone(img, highlights=hl, shadows=sh, white_level=wh, black_level=bl,
                       resolution_scale=0.1)
            n = _norm(out)[16]
            d = np.diff(n.astype(np.float64))
            # 黒 -100 で 0 に潰れる領域は 0 == 0 なので、比ではなく差で単調非減少を見る。
            self.assertTrue(bool(np.all(d >= -1e-6 * n[1:])), (hl, sh, wh, bl))

    def test_single_hot_pixel_does_not_move_the_rest(self):
        base = _smooth_image(256, 256, 3)
        hot = base.copy()
        hot[100, 120] = 1000.0
        mask = np.ones(base.shape[:2], bool)
        mask[99:102, 119:122] = False
        for wl in (-100, 100):
            a = tone(base, white_level=wl, resolution_scale=0.1)
            b = tone(hot, white_level=wl, resolution_scale=0.1)
            self.assertLessEqual(float(np.max(np.abs(_ev(a, b))[mask])), 0.01, wl)

    def test_preview_matches_full_resolution(self):
        full = _smooth_image(1024, 1536, 5)
        prev = cv2.resize(full, (384, 256), interpolation=cv2.INTER_AREA)
        s = 1536 / 4096
        kw = dict(highlights=60, shadows=60, white_level=60, black_level=60)
        out_full = tone(full, resolution_scale=s, **kw)
        out_prev = tone(prev, resolution_scale=s / 4, **kw)
        down = cv2.resize(out_full, (384, 256), interpolation=cv2.INTER_AREA)
        diff = np.abs(_ev(down, out_prev))
        self.assertLessEqual(float(np.median(diff)), 0.05)
        self.assertLessEqual(float(np.percentile(diff, 99)), 0.15)
        kw = dict(highlights=-60, shadows=-60, white_level=-60, black_level=-60)
        out_full = tone(full, resolution_scale=s, **kw)
        out_prev = tone(prev, resolution_scale=s / 4, **kw)
        down = cv2.resize(out_full, (384, 256), interpolation=cv2.INTER_AREA)
        diff = np.abs(_ev(down, out_prev))
        self.assertLessEqual(float(np.median(diff)), 0.05)
        self.assertLessEqual(float(np.percentile(diff, 99)), 0.15)

    def test_highlights_keep_local_contrast(self):
        img = _grey(0.18, (512, 512))
        yy, xx = np.mgrid[0:256, 0:256]
        checker = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 1.1, 0.9).astype(np.float32)
        region = (0.72 * checker)[..., None] * np.ones(3, np.float32)
        img[128:384, 128:384] = region
        out = tone(img, highlights=-100, resolution_scale=0.1)
        inner = (slice(192, 320), slice(192, 320))
        lin, lout = np.log2(img[inner][..., 0]), np.log2(out[inner][..., 0])
        self.assertGreaterEqual(float(np.mean(lin) - np.mean(lout)), 0.8)
        self.assertGreaterEqual(float(np.ptp(lout)), 0.7 * float(np.ptp(lin)))

    def test_shadows_lift_dark_without_moving_mid(self):
        img = _grey(0.18, (512, 512))
        dark = 0.18 * 2.0 ** -3
        img[:, :128] = dark
        out = tone(img, shadows=100, resolution_scale=0.1)
        self.assertGreaterEqual(float(_ev(dark, out[256, 40, 0])), 1.0)
        self.assertLessEqual(abs(float(_ev(0.18, out[256, 450, 0]))), 0.1)

    def test_color_ratios_are_preserved(self):
        img = np.zeros((32, 32, 3), np.float32)
        img[:] = (0.4, 0.2, 0.1)
        for name in ("highlights", "shadows", "midtone", "white_level", "black_level"):
            for v in (-100, 100):
                out = tone(img, **{name: v})[16, 16]
                np.testing.assert_allclose(out[0] / out[1], 2.0, rtol=1e-4, err_msg=(name, v))
                np.testing.assert_allclose(out[2] / out[1], 0.5, rtol=1e-4, err_msg=(name, v))

    def test_near_black_color_kept_unless_blacks_lift(self):
        # TAU(0.0005) 未満の極暗部でも、黒レベルで持ち上げる時以外は色の比を保つ
        img = np.zeros((32, 32, 3), np.float32)
        img[:] = (0.0004, 0.0002, 0.0001)
        cases = [("highlights", -100), ("highlights", 100), ("shadows", -100), ("shadows", 100),
                 ("midtone", -100), ("midtone", 100), ("white_level", -100), ("white_level", 100),
                 ("black_level", -100)]
        for name, v in cases:
            out = tone(img, **{name: v})[16, 16]
            if out[1] <= 0.0:
                continue
            np.testing.assert_allclose(out[0] / out[1], 2.0, rtol=1e-3, err_msg=(name, v))
            np.testing.assert_allclose(out[2] / out[1], 0.5, rtol=1e-3, err_msg=(name, v))


class _Efconfig(effects.EffectConfig):
    def __init__(self, is_zoomed=False, mode=EffectMode.PREVIEW, stable=4321):
        super().__init__()
        self.is_zoomed = is_zoomed
        self.mode = mode
        self.stable_upstream_hash = stable
        self.disp_info = (0, 0, 64, 64, 1.0)
        self.resolution_scale = 1.0


class ToneWhitePointCacheTest(unittest.TestCase):
    PARAM = {"switch_tone": True, "shadow": 0, "highlight": 0, "midtone": 0, "white": 50, "black": 0}

    def test_zoomed_frame_reuses_stable_white_point(self):
        full = _smooth_image(64, 64, 11)
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ToneEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False))
        stable = eff._white_point
        eff.make_diff(zoomed, dict(self.PARAM, white=40), _Efconfig(is_zoomed=True))
        self.assertEqual(eff._white_point, stable)
        self.assertFalse(eff._white_point_provisional)

    def test_provisional_white_point_are_replaced_on_stable_frame(self):
        full = _smooth_image(64, 64, 13)
        zoomed = full[:16, :16] * 5.0 + 0.2
        eff = effects.ToneEffect()
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True))
        provisional = eff._white_point
        self.assertTrue(eff._white_point_provisional)
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False))
        self.assertFalse(eff._white_point_provisional)
        self.assertNotEqual(eff._white_point, provisional)
        self.assertEqual(eff._white_point, tone_adapter.estimate_white_point(full))

    def test_upstream_slider_change_invalidates_white_point(self):
        full = _smooth_image(64, 64, 17)
        up = effects.ExposureEffect()
        eff = effects.ToneEffect()
        eff.upstream_effects = [up]
        key_a = eff._make_white_point_key(_Efconfig(), {"exposure": 0.0})
        key_b = eff._make_white_point_key(_Efconfig(), {"exposure": 1.0})
        self.assertNotEqual(key_a, key_b)

    def test_registered_with_upstream_effects(self):
        lv = effects.create_effects()
        tone_eff = lv[2]["tone"]
        self.assertIn(lv[2]["exposure"], tone_eff.upstream_effects)
        self.assertNotIn(tone_eff, tone_eff.upstream_effects)
        self.assertNotIn(lv[2]["level"], tone_eff.upstream_effects)


if __name__ == "__main__":
    unittest.main()
