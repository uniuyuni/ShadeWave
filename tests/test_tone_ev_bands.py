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


def _ev_floor(a, b, floor=1e-3):
    """絶対値 floor 未満を floor に揃えた EV(黒潰しの境界で 0 と微小値を比べて発散しない)。"""
    return np.log2(np.maximum(b, floor) / np.maximum(a, floor))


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
    def test_mid_grey_is_invariant_only_for_shadows(self):
        # シャドウは暗部専用なので 18% グレーを動かさない。白/黒/中間調/ハイライトは
        # 設計上 18% グレーも動かす(Lightroom と同じ)ので、動く向きだけを確認する。
        img = _grey(0.18)
        for v in (-100, 100):
            out = tone(img, shadows=v)
            self.assertLessEqual(float(np.max(np.abs(_ev(img, out)))), 0.1, v)
        kw = dict(white_point=2.0)
        moves = {
            ("white_level", 100): +1, ("white_level", -100): -1,
            ("black_level", 100): +1, ("black_level", -100): -1,
            ("midtone", 100): +1, ("midtone", -100): -1,
            ("highlights", 100): +1, ("highlights", -100): -1,
        }
        for (name, v), sign in moves.items():
            out = tone(img, resolution_scale=0.1, **{name: v}, **kw)
            d = float(_ev(0.18, out[32, 32, 0]))
            self.assertGreaterEqual(d * sign, 0.1, (name, v, d))

    def test_blacks_never_touch_white_point_and_above(self):
        img, v = _ramp()
        w = 2.0
        for lv in (-100, 100):
            o = tone(img, black_level=lv, white_point=w)[0, :, 0]
            hdr = v >= w * 2.0 ** 0.5
            np.testing.assert_allclose(o[hdr], v[hdr], rtol=1e-4)
            self.assertLessEqual(float(np.max(np.abs(_ev(v[hdr], o[hdr])))), 0.01, lv)

    def test_blacks_are_visible(self):
        img = np.zeros((4, 6, 3), np.float32)
        vals = [0.002, 0.004, 0.007, 0.01, 0.02]
        for i, x in enumerate(vals):
            img[0, i] = x
        up = tone(img, black_level=100, white_point=2.0)
        dn = tone(img, black_level=-100, white_point=2.0)
        # Lightroom の +100 は深部で約 +0.9EV、EV-3 付近で +0.7EV(穏やかに持ち上げる)
        for i, x in enumerate(vals):
            self.assertGreaterEqual(float(_ev(x, up[0, i, 0])), 0.5, x)
            self.assertLessEqual(float(_ev(x, up[0, i, 0])), 1.3, x)
            # -100 は EV-3 以下(≈0.02 以下)を 0 に潰す
            self.assertTrue(dn[0, i, 0] == 0.0 or float(-_ev(x, dn[0, i, 0])) >= 1.0, x)

    def test_blacks_minus_crushes_deep_shadows_to_zero(self):
        img = np.zeros((2, 5, 3), np.float32)
        for i, x in enumerate([0.0, 0.0005, 0.001, 0.0015, 0.002]):
            img[0, i] = x
        out = tone(img, black_level=-100, white_point=2.0)
        self.assertTrue(np.all(out[0] == 0.0), out[0])

    def test_blacks_plus_lifts_true_black_neutrally(self):
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 1] = (0.012, 0.006, 0.003)
        out = tone(img, black_level=100, white_point=2.0)
        self.assertGreater(float(out[0, 0, 0]), 1e-5)
        self.assertTrue(out[0, 0, 0] == out[0, 0, 1] == out[0, 0, 2])
        c = out[0, 1]
        self.assertGreater(float(c[1]), 0.006)
        np.testing.assert_allclose(c[0] / c[1], 2.0, rtol=1e-4)
        np.testing.assert_allclose(c[2] / c[1], 0.5, rtol=1e-4)

    def test_whites_change_top_contrast(self):
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 0] = 1.0
        img[0, 1] = 2.0
        gaps = {}
        for lv in (-100, -50, 50, 100):
            out = tone(img, white_level=lv, white_point=4.0)
            gaps[lv] = float(_ev(out[0, 0, 0], out[0, 1, 0]))
        self.assertLessEqual(gaps[-100], 0.8)
        self.assertGreaterEqual(gaps[100], 1.4)
        self.assertLess(gaps[-100], gaps[-50])
        self.assertLess(gaps[-50], 1.0)
        self.assertGreater(gaps[50], 1.0)
        self.assertLess(gaps[50], gaps[100])

    def test_whites_shift_but_do_not_compress_above_white_point(self):
        # W 以上は定数 EV のずれ: HDR ハイライトの階調差は保たれる
        img = np.zeros((2, 2, 3), np.float32)
        img[0, 0] = 8.0
        img[0, 1] = 16.0
        for lv in (-100, 100):
            out = tone(img, white_level=lv, white_point=4.0)
            self.assertAlmostEqual(float(_ev(out[0, 0, 0], out[0, 1, 0])), 1.0, delta=0.02, msg=lv)
            move = float(_ev(8.0, out[0, 0, 0]))
            self.assertGreaterEqual(move * np.sign(lv), 0.8, (lv, move))

    def test_whites_barely_touch_deep_shadows(self):
        img, v = _ramp()
        for w in (0.18 * 2.0 ** 1.5, 2.0):
            for lv in (-100, 100):
                o = tone(img, white_level=lv, white_point=w)[0, :, 0]
                low = v <= 0.18 * 2.0 ** -6
                self.assertLessEqual(float(np.max(np.abs(_ev(v[low], o[low])))), 0.05, (w, lv))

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
        for hl, sh, wh, bl, mt in itertools.product((-100, 0, 100), repeat=5):
            out = tone(img, highlights=hl, shadows=sh, white_level=wh, black_level=bl,
                       midtone=mt, resolution_scale=0.1)
            n = _norm(out)[16]
            d = np.diff(n.astype(np.float64))
            # 黒 -100 で 0 に潰れる領域は 0 == 0 なので、比ではなく差で単調非減少を見る。
            self.assertTrue(bool(np.all(d >= -1e-6 * n[1:])), (hl, sh, wh, bl, mt))

    def test_single_hot_pixel_does_not_move_the_rest(self):
        base = _smooth_image(256, 256, 3)
        hot = base.copy()
        hot[100, 120] = 1000.0
        mask = np.ones(base.shape[:2], bool)
        mask[99:102, 119:122] = False
        for name in ("white_level", "black_level", "midtone"):
            for v in (-100, 100):
                a = tone(base, resolution_scale=0.1, **{name: v})
                b = tone(hot, resolution_scale=0.1, **{name: v})
                self.assertLessEqual(float(np.max(np.abs(_ev_floor(a, b))[mask])), 0.01, (name, v))

    def test_preview_matches_full_resolution(self):
        full = _smooth_image(1024, 1536, 5)
        prev = cv2.resize(full, (384, 256), interpolation=cv2.INTER_AREA)
        s = 1536 / 4096
        kw = dict(highlights=60, shadows=60, midtone=60, white_level=60, black_level=60)
        out_full = tone(full, resolution_scale=s, **kw)
        out_prev = tone(prev, resolution_scale=s / 4, **kw)
        down = cv2.resize(out_full, (384, 256), interpolation=cv2.INTER_AREA)
        diff = np.abs(_ev(down, out_prev))
        self.assertLessEqual(float(np.median(diff)), 0.05)
        self.assertLessEqual(float(np.percentile(diff, 99)), 0.15)
        kw = dict(highlights=-60, shadows=-60, midtone=-60, white_level=-60, black_level=-60)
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

    def test_highlights_band_starts_below_mid_grey(self):
        # 帯は -1.5EV で立ち上がり +4EV で最大。+2EV の平坦部は約 2EV 暗くなり、
        # -3EV の平坦部は動かない。
        img = _grey(0.18 * 2.0 ** -3, (512, 512))
        img[128:384, 128:384] = 0.18 * 2.0 ** 2
        out = tone(img, highlights=-100, resolution_scale=0.1)
        self.assertTrue(1.7 <= -float(_ev(0.72, out[256, 256, 0])) <= 2.3,
                        float(_ev(0.72, out[256, 256, 0])))
        self.assertLessEqual(abs(float(_ev(0.18 * 2.0 ** -3, out[20, 20, 0]))), 0.05)

    def test_midtone_black_stays_black_and_hdr_is_untouched(self):
        w = 2.0
        img, v = _ramp()
        for mt in (-100, 100):
            self.assertEqual(float(tone(np.zeros((8, 8, 3), np.float32), midtone=mt,
                                        white_point=w)[4, 4, 0]), 0.0)
            o = tone(img, midtone=mt, white_point=w)[0, :, 0]
            hdr = v >= w * 2.0 ** 0.5
            self.assertLessEqual(float(np.max(np.abs(_ev(v[hdr], o[hdr])))), 0.01, mt)

    def test_midtone_moves_mid_grey_proportionally(self):
        w = 2.0
        d = {}
        for mt in (-100, -50, 50, 100):
            d[mt] = float(_ev(0.18, tone(_grey(0.18), midtone=mt, white_point=w)[32, 32, 0]))
        self.assertGreaterEqual(d[100], 0.8)
        self.assertLessEqual(d[-100], -0.8)
        self.assertTrue(0.4 <= d[50] / d[100] <= 0.6, d)
        self.assertTrue(0.4 <= d[-50] / d[-100] <= 0.6, d)

    def test_midtone_never_reverses_direction(self):
        img, v = _ramp(lo=-14, hi=6, width=2048)
        for w in (0.18 * 2.0 ** 1.5, 2.0, 16.0):
            for mt in (25, 50, 100):
                o = tone(img, midtone=mt, white_point=w)[0, :, 0]
                self.assertGreaterEqual(float(np.min(_ev(v, o))), -1e-6, (w, mt))
            for mt in (-25, -50, -100):
                o = tone(img, midtone=mt, white_point=w)[0, :, 0]
                self.assertLessEqual(float(np.max(_ev(v, o))), 1e-6, (w, mt))

    def test_midtone_deep_shadows_move_a_finite_amount(self):
        # 暗部のゲインは有限(線形の toe)。べき乗のままだと深部ほど際限なく動く。
        x = 0.18 * 2.0 ** -8
        for w in (0.18 * 2.0 ** 1.5, 2.0, 16.0):
            for mt in (-100, 100):
                o = tone(_grey(x), midtone=mt, white_point=w)[32, 32, 0]
                self.assertLessEqual(abs(float(_ev(x, o))), 2.0, (w, mt))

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
    def __init__(self, is_zoomed=False, mode=EffectMode.PREVIEW, stable=4321, file_path="a.jpg"):
        super().__init__()
        self.is_zoomed = is_zoomed
        self.mode = mode
        self.stable_upstream_hash = stable
        self.file_path = file_path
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

    def test_midtone_and_black_also_resolve_white_point(self):
        # 中間調と黒も W 基準なので、白が 0 でも白点を推定する
        full = _smooth_image(64, 64, 19)
        for extra in ({"midtone": 50}, {"black": -50}, {"black": 50}):
            eff = effects.ToneEffect()
            eff.make_diff(full, dict(self.PARAM, white=0, **extra), _Efconfig())
            self.assertEqual(eff._white_point, tone_adapter.estimate_white_point(full), extra)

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

    def test_zoomed_upstream_change_keeps_stable_white_point(self):
        # 全体表示で作った白点があれば、ズーム中に上流(=キー)が変わっても
        # 可視領域から作り直さず、全体の白点を使い続ける。
        full = _smooth_image(64, 64, 41)
        zoomed = full[:16, :16] * 0.2 + 0.05
        self.assertNotEqual(tone_adapter.estimate_white_point(zoomed),
                            tone_adapter.estimate_white_point(full))
        eff = effects.ToneEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1))
        stable = eff._white_point
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2))
        self.assertEqual(eff._white_point, stable)
        self.assertTrue(eff._white_point_provisional)

    def test_stable_frame_after_zoomed_upstream_change_recomputes_white_point(self):
        full = _smooth_image(64, 64, 43)
        full2 = full * 2.5
        zoomed = full[:16, :16] * 0.2 + 0.05
        eff = effects.ToneEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1))
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2))
        eff.make_diff(full2, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=2))
        self.assertFalse(eff._white_point_provisional)
        self.assertEqual(eff._white_point, tone_adapter.estimate_white_point(full2))

    def test_zoomed_frame_of_another_image_does_not_reuse_stable_white_point(self):
        full = _smooth_image(64, 64, 47)
        zoomed = full[:16, :16] * 0.2 + 0.05
        eff = effects.ToneEffect()
        eff.make_diff(full, dict(self.PARAM), _Efconfig(is_zoomed=False, stable=1, file_path="x.jpg"))
        eff.make_diff(zoomed, dict(self.PARAM), _Efconfig(is_zoomed=True, stable=2, file_path="y.jpg"))
        self.assertEqual(eff._white_point, tone_adapter.estimate_white_point(zoomed))
        self.assertTrue(eff._white_point_provisional)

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
        self.assertNotIn(lv[2]["curves"], tone_eff.upstream_effects)


if __name__ == "__main__":
    unittest.main()
