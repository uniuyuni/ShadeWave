"""高速化した処理が従来実装と同じ結果を返し、かつ十分速いことを確認する(ゴール基準)。

対象: Glow の巨大ディスクぼかし / AiryGlow のガウシアン / トーンカーブ(色保持) /
      グレーディング融合 / hlc_gain_to_rgb_ref の遅延 r0。
速度の閾値は実測よりかなり緩く取っている(CI のばらつきで落ちないように)。
"""
import os
import sys
import time
import unittest
from unittest import mock

import cv2
import numpy as np
from numba import njit, prange

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import effects
from cores import core, filters, hlsrgb
from effects import AiryGlowEffect, EffectConfig, GradingEffect, TonecurveEffect
from _perf import perf

BIG_W, BIG_H = 3000, 2000


def _best_time(fn, n=3):
    fn()  # warm-up(JIT コンパイル含む)
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def _ev(a, b):
    return np.log2(np.maximum(a, 1e-4)) - np.log2(np.maximum(b, 1e-4))


def _textured_hdr(w=BIG_W, h=BIG_H, seed=0):
    """複数スケールの滑らかな起伏を持つ HDR 画像(0.01..十数)。"""
    rng = np.random.default_rng(seed)
    lg = np.zeros((h, w, 3), np.float32)
    for s, a in ((300, 0.6), (80, 0.5), (20, 0.3)):
        n = rng.standard_normal((h // 4, w // 4, 3)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), s / 4)
        n /= n.std()
        lg += a * cv2.resize(n, (w, h))
    return np.clip(np.exp(lg - 1.0), 0.0, 64.0).astype(np.float32)


def _random_hdr(w, h, seed=1):
    """0..64 の乱数に 0 と負値を混ぜた HDR 画像。"""
    rng = np.random.default_rng(seed)
    img = (rng.random((h, w, 3)) ** 3 * 64.0).astype(np.float32)
    img[rng.random((h, w)) < 0.05] = 0.0
    neg = rng.random((h, w, 3)) < 0.03
    img[neg] = -rng.random(int(neg.sum())).astype(np.float32) * 0.5
    img[: h // 8, : w // 8] = rng.random((h // 8, w // 8, 3)).astype(np.float32) * 1e-6
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------- 1) Glow
class FastDiscBlurTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = _textured_hdr()

    def test_small_radius_is_identical_to_exact(self):
        for r in (1, 12, 30, 48):
            np.testing.assert_array_equal(
                filters.fast_disc_blur(self.img[:400, :600], r),
                filters.lensblur_filter(self.img[:400, :600], r))

    def test_large_radius_close_to_exact_in_ev(self):
        for r in (200.3, 600.4):
            fast = filters.fast_disc_blur(self.img, r)
            exact = filters.lensblur_filter(self.img, r)
            self.assertEqual(fast.shape, exact.shape)
            p99 = float(np.percentile(np.abs(_ev(fast, exact)), 99))
            self.assertLess(p99, 0.06, f"r={r}: p99 |dEV|={p99:.4f}")

    @perf
    def test_large_radius_is_much_faster(self):
        exact = _best_time(lambda: filters.lensblur_filter(self.img, 600.4), n=1)
        fast = _best_time(lambda: filters.fast_disc_blur(self.img, 600.4))
        self.assertGreaterEqual(exact / fast, 10.0, f"exact {exact:.3f}s fast {fast:.3f}s")

    def test_glow_effect_uses_fast_blur(self):
        # Glow が巨大半径でも実用時間で終わること(従来は 3000x2000 で ~1s/r600)
        called = []
        orig = filters.fast_disc_blur

        def spy(image, radius, *a, **k):
            called.append(radius)
            return orig(image, radius, *a, **k)

        with mock.patch.object(effects.filters, "fast_disc_blur", spy):
            efconfig = EffectConfig()
            efconfig.resolution_scale = 1.0
            efconfig.disp_info = (0, 0, 640, 480, 1.0)
            eff = effects.GlowEffect()
            rgb = _textured_hdr(640, 480)
            diff = eff.make_diff(rgb, {"glow_black": 20, "glow_gauss": 50, "glow_opacity": 80}, efconfig)
        self.assertEqual(len(called), 1)
        self.assertTrue(np.all(np.isfinite(diff)))


# ---------------------------------------------------------------- 2) AiryGlow
class AiryFastBlurTest(unittest.TestCase):
    def test_airy_close_to_exact_gaussian(self):
        rgb = _textured_hdr(1500, 1000, seed=3)
        rgb[300:700, 400:1100] *= 4.0  # 明るい領域を作ってブルームが立つようにする
        exact_blur = lambda im, s: cv2.GaussianBlur(im, (0, 0), s)
        for radius in (40, 100):
            param = {"switch_airy_glow": True, "airy_glow": 60,
                     "airy_glow_radius": radius, "airy_glow_threshold": 50}
            results = []
            for blur in (None, exact_blur):
                efconfig = EffectConfig()
                efconfig.resolution_scale = 1.0
                efconfig.disp_info = (0, 0, 1500, 1000, 1.0)
                eff = AiryGlowEffect()
                if blur is None:
                    out = eff.make_diff(rgb, param, efconfig)
                else:
                    with mock.patch.object(effects.filters, "_fast_isotropic_blur", blur):
                        out = eff.make_diff(rgb, param, efconfig)
                results.append(np.asarray(out))
            p99 = float(np.percentile(np.abs(_ev(results[0], results[1])), 99))
            self.assertLess(p99, 0.03, f"radius={radius}: p99 |dEV|={p99:.4f}")
            # ブルームが実際に効いていること(入力とは違う)
            self.assertGreater(float(np.max(np.abs(_ev(results[0], rgb)))), 0.01)


# ---------------------------------------------------------------- 3) Tone curve
class LuminanceCurveFusedTest(unittest.TestCase):
    CURVES = {
        "identity": [(0.0, 0.0), (1.0, 1.0)],
        "s_curve": [(0.0, 0.0), (0.25, 0.15), (0.75, 0.88), (1.0, 1.0)],
        "lifted_black": [(0.0, 0.1), (0.5, 0.6), (1.0, 0.9)],
    }

    def test_matches_numpy_reference_on_random_hdr(self):
        img = _random_hdr(640, 480)
        for name, pl in self.CURVES.items():
            lut = core.calc_point_list_to_lut(pl)
            ref = TonecurveEffect.apply_luminance_curve_reference(img, lut)
            out = TonecurveEffect.apply_luminance_curve(img, lut)
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.shape, img.shape)
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-7, err_msg=name)

    def test_hdr_gain_and_black_fallback(self):
        lut = core.calc_point_list_to_lut(self.CURVES["lifted_black"])
        img = np.zeros((2, 3, 3), np.float32)
        img[0, 0] = (8.0, 4.0, 2.0)          # HDR: 比率保持
        img[0, 1] = (0.0, 0.0, 0.0)          # 黒: 無彩色に持ち上げ
        out = TonecurveEffect.apply_luminance_curve(img, lut)
        np.testing.assert_allclose(out[0, 0, 0] / out[0, 0, 2], 4.0, rtol=1e-5)
        self.assertGreater(float(out[0, 1, 0]), 0.0)
        self.assertEqual(float(out[0, 1, 0]), float(out[0, 1, 2]))

    @perf
    def test_much_faster_than_reference(self):
        img = _random_hdr(BIG_W, BIG_H)
        lut = core.calc_point_list_to_lut(self.CURVES["s_curve"])
        ref = _best_time(lambda: TonecurveEffect.apply_luminance_curve_reference(img, lut))
        fused = _best_time(lambda: TonecurveEffect.apply_luminance_curve(img, lut))
        self.assertGreaterEqual(ref / fused, 3.0, f"ref {ref:.3f}s fused {fused:.3f}s")


# ---------------------------------------------------------------- 4) Grading
def _make_grading(numstr, hue, lum, sat, points):
    eff = GradingEffect(numstr)
    param = {
        "switch_color_gradings": True,
        "grading" + numstr: points,
        "grading" + numstr + "_hue": hue,
        "grading" + numstr + "_lum": lum,
        "grading" + numstr + "_sat": sat,
    }
    eff.make_diff(None, param, EffectConfig())
    assert eff.diff is not None
    return eff


def _two_step(base, gradings):
    """従来の 2 段経路(各ホイールの compute_log_gains を足し、apply_log_gains)。"""
    log_color = np.float32(0.0)
    log_lum = np.float32(0.0)
    for g in gradings:
        c, l = g.compute_log_gains(base)
        log_color = log_color + c
        log_lum = log_lum + l
    return GradingEffect.apply_log_gains(base, log_color, log_lum)


class GradingFusedTest(unittest.TestCase):
    SHADOWS = [[0.0, 1.0], [0.2, 1.0], [0.6, 0.0], [1.0, 0.0]]
    HILIGHT = [[0.0, 0.0], [0.5, 0.0], [0.8, 1.0], [1.0, 1.0]]

    @classmethod
    def setUpClass(cls):
        cls.g1 = _make_grading("1", 30, 70, 60, cls.SHADOWS)
        cls.g2 = _make_grading("2", 210, 30, 80, cls.HILIGHT)

    def test_one_wheel_matches_two_step(self):
        img = _random_hdr(640, 480, seed=5)
        for g in (self.g1, self.g2):
            np.testing.assert_allclose(
                GradingEffect.apply_fused(img, [g, GradingEffect("x")]),
                _two_step(img, [g]), rtol=1e-5, atol=1e-7)

    def test_both_wheels_match_two_step_and_are_order_independent(self):
        img = _random_hdr(640, 480, seed=6)
        ref = _two_step(img, [self.g1, self.g2])
        a = GradingEffect.apply_fused(img, [self.g1, self.g2])
        b = GradingEffect.apply_fused(img, [self.g2, self.g1])
        np.testing.assert_allclose(a, ref, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-7)
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(a)))

    def test_pipeline_curve_uses_fused_result(self):
        import pipeline
        img = _random_hdr(320, 240, seed=7)
        efs = {"grading1": self.g1, "grading2": self.g2}
        for name in ("tonecurve", "tonecurve_red", "tonecurve_green", "tonecurve_blue"):
            efs[name] = mock.Mock(make_diff=mock.Mock(return_value=None))
        with mock.patch.object(self.g1, "make_diff", return_value=self.g1.diff), \
                mock.patch.object(self.g2, "make_diff", return_value=self.g2.diff):
            out = pipeline.pipeline_curve(img, efs, {}, EffectConfig())
        # 変更: 重み表を log2 で引く融合カーネル(numba)と numpy 参照の log2/補間の 1ulp 差が、
        # 輝度が打ち消し合う画素(y_src≈0 で比が巨大)で 3e-5 まで増幅されるため rtol を 1e-4 にする
        np.testing.assert_allclose(out, _two_step(img, [self.g1, self.g2]), rtol=1e-4, atol=1e-7)

    @perf
    def test_much_faster_than_two_step(self):
        img = _textured_hdr()
        ref = _best_time(lambda: _two_step(img, [self.g1, self.g2]))
        fused = _best_time(lambda: GradingEffect.apply_fused(img, [self.g1, self.g2]))
        self.assertGreaterEqual(ref / fused, 3.0, f"two-step {ref:.3f}s fused {fused:.3f}s")


# ---------------------------------------------------------------- 5) hlc_gain_to_rgb_ref
@njit("f4[:,:,:](f4[:,:,:], f4[:,:,:])", parallel=True, fastmath=True)
def _hlc_gain_to_rgb_ref_eager(hlcg, ref_hlcg):
    """変更前の hlc_gain_to_rgb_ref(r0 を常に計算する版)。ビット一致の基準。"""
    H_img, W = hlcg.shape[0], hlcg.shape[1]
    rgb = np.empty((H_img, W, 3), dtype=np.float32)
    for i in prange(H_img):
        for j in range(W):
            H = hlcg[i, j, 0]
            L = hlcg[i, j, 1]
            C_norm = hlcg[i, j, 2]
            gain = hlcg[i, j, 3]
            Y_norm = L
            C = C_norm * 1.5
            H_rad = H * np.pi / 180.0
            cosH = np.cos(H_rad)
            sinH = np.sin(H_rad)
            C_max = hlsrgb._gamut_c_max_cs(cosH, sinH, L)
            Hr = ref_hlcg[i, j, 0] * np.pi / 180.0
            cr = np.cos(Hr)
            sr = np.sin(Hr)
            Lr = ref_hlcg[i, j, 1]
            Cmr = hlsrgb._gamut_c_max_cs(cr, sr, Lr)
            r0 = 0.0
            if Cmr > 1e-8:
                r0 = (ref_hlcg[i, j, 2] * 1.5) / Cmr
            k = hlsrgb.GAMUT_SOFTCLIP_KNEE
            if r0 > k:
                k = r0 if r0 < 1.0 else 1.0
            if C_max <= 1e-8:
                C = 0.0
            elif C > k * C_max and k < 1.0:
                ratio = C / C_max
                t = (ratio - k) / (1.0 - k)
                ratio = k + (1.0 - k) * (t / (1.0 + t))
                C = ratio * C_max
            elif C > C_max:
                C = C_max
            Cb = C * cosH
            Cr = C * sinH
            g_norm = Y_norm - (hlsrgb.KR / hlsrgb.KG) * Cr - (hlsrgb.KB / hlsrgb.KG) * Cb
            r_norm = Cr + Y_norm
            b_norm = Cb + Y_norm
            rgb[i, j, 0] = r_norm * gain
            rgb[i, j, 1] = g_norm * gain
            rgb[i, j, 2] = b_norm * gain
    return rgb


class HlcGainRefLazyTest(unittest.TestCase):
    def test_identical_to_eager_reference_incl_boosted_chroma(self):
        img = np.abs(_random_hdr(640, 480, seed=8))
        hlc = hlsrgb.rgb_to_hlc_gain(img)
        ref = hlc.copy()
        rng = np.random.default_rng(9)
        # 彩度を持ち上げて膝を超える画素(圧縮が走る)を大量に作る。元も混ぜて r0 分岐を通す。
        boosted = hlc.copy()
        boosted[..., 2] *= rng.uniform(0.5, 3.0, boosted.shape[:2]).astype(np.float32)
        for h in (hlc, boosted):
            h = np.ascontiguousarray(h, dtype=np.float32)
            r = np.ascontiguousarray(ref, dtype=np.float32)
            np.testing.assert_array_equal(
                hlsrgb.hlc_gain_to_rgb_ref(h, r), _hlc_gain_to_rgb_ref_eager(h, r))
        # 参照側(元の色)の彩度が境界上のときも一致する
        r2 = np.ascontiguousarray(boosted, dtype=np.float32)
        np.testing.assert_array_equal(
            hlsrgb.hlc_gain_to_rgb_ref(np.ascontiguousarray(boosted, dtype=np.float32), r2),
            _hlc_gain_to_rgb_ref_eager(np.ascontiguousarray(boosted, dtype=np.float32), r2))

    @perf
    def test_roundtrip_timing_close_to_plain_version(self):
        rng = np.random.default_rng(10)
        img = (rng.random((BIG_H, BIG_W, 3)) * 0.8 + 0.05).astype(np.float32)
        hlc = np.ascontiguousarray(hlsrgb.rgb_to_hlc_gain(img), dtype=np.float32)
        plain = _best_time(lambda: hlsrgb.hlc_gain_to_rgb(hlc))
        lazy = _best_time(lambda: hlsrgb.hlc_gain_to_rgb_ref(hlc, hlc))
        self.assertLess(lazy / plain, 1.4, f"plain {plain:.3f}s ref {lazy:.3f}s")


if __name__ == "__main__":
    unittest.main()
