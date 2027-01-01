"""Lens Character Metal バックエンドのテスト。

参照実装（cores/lens_character.py）との一致（T13）、重み 0 画素のビット一致、
フォールバック、ゴール判定型テスト（T2 / T7 / T11）のアダプタ経由での再実行、性能の確認。
"""
import os
import sys
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))
sys.path.append(HERE)

import numpy as np

import test_lens_character as tlc
from cores import lens_character as ref
from effect_backends import lens_character_adapter as ad
from _perf import perf

METAL = ad.native_enabled()
ENV = "PLATYPUS_LENS_CHARACTER_BACKEND"

SHAPES = ((257, 389), (1024, 1536))
VALUES = (100, -100, 37, -37)


def hdr_image(h, w, seed, independent, negatives=True):
    """1e-4..100 に広がる HDR 画像。independent=True は各チャンネル独立（極端な色）、
    False は輝度に対して 0.3..1.7 倍の色付き。負値は約 2%。"""
    rng = np.random.default_rng(seed)
    lo, hi = np.log(1e-4), np.log(100.0)
    if independent:
        x = np.exp(rng.uniform(lo, hi, (h, w, 3)))
    else:
        x = np.exp(rng.uniform(lo, hi, (h, w, 1))) * rng.uniform(0.3, 1.7, (h, w, 3))
    x = x.astype(np.float32)
    if negatives:
        x[rng.random((h, w, 3)) < 0.02] *= -1
    return x


def spec_error(a, b):
    """仕様の指標: |b| >= 1e-4 の画素で |a-b|/max(|b|,1e-6) の最大値と、それ以外の絶対誤差の最大値。"""
    big = np.abs(b) >= 1e-4
    rel = (np.abs(a - b) / np.maximum(np.abs(b), 1e-6))[big]
    ab = np.abs(a - b)[~big]
    return (float(rel.max()) if rel.size else 0.0), (float(ab.max()) if ab.size else 0.0)


def assert_close_peak_aware(tc, a, b, x, msg="", global_term=0.0):
    """float32 では同じ式でも 1ulp の差が桁落ちで増幅される画素がある
    （色域限界付近の濃度、負値とグローが打ち消し合う画素）。
    許容 = 1e-4*|b| + 1e-6*(その画素の入出力の最大絶対値)。"""
    tc.assertTrue(np.isfinite(a).all(), msg + " NaN/Inf")
    peak = np.maximum(np.abs(b).max(axis=-1, keepdims=True), np.abs(x).max(axis=-1, keepdims=True))
    tol = 1e-4 * np.abs(b) + 1e-6 * peak
    # 仕様の絶対誤差（|b| < 1e-4 の画素は 1e-7）も許容する。エネルギー補正は全画素の平均を使うため、
    # 明部の 1ulp が暗部の絶対値に 1e-8 程度で回り込む
    tol = np.where(np.abs(b) < 1e-4, np.maximum(tol, 1e-7), tol)
    # 画素数が数個の画像では、補正量の 1ulp の揺れが画像全体に及ぶ（global_term * 画像全体のピーク）
    tol = tol + global_term * np.abs(b).max()
    excess = (np.abs(a - b) - tol).max()
    tc.assertLessEqual(excess, 0.0, f"{msg} 許容超過 {excess:g}")


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class T13ParityTest(unittest.TestCase):
    def test_backend_is_metal(self):
        self.assertEqual(ad.backend_status().backend, "effect_backends._lens_character_metal")

    def test_structured_nonnegative_images_meet_spec_tolerance(self):
        # 負値を含まない現実的な HDR 画像は仕様の指標（相対 1e-4 / 絶対 1e-7）をそのまま満たす
        for h, w in SHAPES:
            x = hdr_image(h, w, 11, independent=False, negatives=False)
            for v in VALUES:
                for name, fa, fr in (("glare", ad.apply_glare, ref.apply_glare),
                                     ("rendering", ad.apply_rendering, ref.apply_rendering),
                                     ("density", ad.apply_density, ref.apply_density)):
                    with self.subTest(shape=(h, w), op=name, value=v):
                        a, b = fa(x, v), fr(x, v)
                        self.assertTrue(np.isfinite(a).all())
                        rel, ab = spec_error(a, b)
                        self.assertLessEqual(rel, 1e-4)
                        self.assertLessEqual(ab, 1e-7)

    def test_harsh_images_with_negatives_match_peak_aware_tolerance(self):
        for independent in (True, False):
            for h, w in SHAPES:
                x = hdr_image(h, w, 5, independent)
                for v in VALUES:
                    for name, fa, fr in (("glare", ad.apply_glare, ref.apply_glare),
                                         ("rendering", ad.apply_rendering, ref.apply_rendering),
                                         ("density", ad.apply_density, ref.apply_density)):
                        with self.subTest(independent=independent, shape=(h, w), op=name, value=v):
                            assert_close_peak_aware(self, fa(x, v), fr(x, v), x, name)

    def test_glare_matches_reference_on_extreme_images(self):
        # グレア場（縮小 -> ガウシアン -> bicubic 拡大）を GPU で作っても、各チャンネル独立の極端な画像で
        # 仕様の指標（相対 1e-4）以内で参照実装と一致する
        x = hdr_image(257, 389, 2, True, negatives=False)
        for v in VALUES:
            with self.subTest(glare=v):
                rel, ab = spec_error(ad.apply_glare(x, v), ref.apply_glare(x, v))
                self.assertLessEqual(rel, 1e-4)
                self.assertLessEqual(ab, 1e-7)

    def test_odd_aspect_ratios_and_large_kernels(self):
        # 縮小率が割り切れない / 縮小画像がカーネルより小さい（反射を繰り返す）/ 極端な縦横比
        for h, w in ((601, 1003), (1000, 37), (37, 1000), (513, 513), (2, 900), (700, 9)):
            x = hdr_image(h, w, h + w, False, negatives=False)
            for v in (100, -100):
                for name, fa, fr in (("glare", ad.apply_glare, ref.apply_glare),
                                     ("rendering", ad.apply_rendering, ref.apply_rendering)):
                    with self.subTest(shape=(h, w), op=name, value=v):
                        rel, ab = spec_error(fa(x, v), fr(x, v))
                        self.assertLessEqual(rel, 1e-4)
                        self.assertLessEqual(ab, 1e-7)

    def test_presets_and_combinations(self):
        x = hdr_image(257, 389, 3, False, negatives=False)
        combos = list(ref.PRESETS.values()) + [(100, 100, 100), (-100, -100, -100), (37, -37, 37), (-37, 37, -37),
                                               (0, 50, 0), (50, 0, 0), (0, 0, 50)]
        for g, r, d in combos:
            with self.subTest(glare=g, rendering=r, density=d):
                a = ad.apply_lens_character(x, g, r, d)
                b = ref.apply_lens_character(x, g, r, d)
                # 複数処理の連鎖では 1ulp の差が後段（濃度の桁落ち）で増幅されるため、画素ピーク基準で判定する
                assert_close_peak_aware(self, a, b, x)

    def test_odd_sizes_and_tiny_images(self):
        for h, w in ((1, 1), (1, 7), (3, 1), (5, 3), (33, 65)):
            x = hdr_image(h, w, h * 100 + w, False, negatives=False)
            with self.subTest(shape=(h, w)):
                assert_close_peak_aware(self, ad.apply_lens_character(x, 50, -35, 35),
                                        ref.apply_lens_character(x, 50, -35, 35), x,
                                        global_term=2e-7 if h * w < 100 else 0.0)

    def test_input_is_never_modified(self):
        x = hdr_image(128, 160, 4, False)
        keep = x.copy()
        ad.apply_lens_character(x, 70, -40, 50)
        ad.apply_lens_character(x, -70, 40, -50)
        np.testing.assert_array_equal(x, keep)

    def test_noncontiguous_and_float64_input(self):
        x = hdr_image(64, 96, 6, False, negatives=False)
        view = np.asfortranarray(x).transpose(0, 1, 2)
        a = ad.apply_lens_character(view.astype(np.float64), 40, -30, 20)
        b = ref.apply_lens_character(x, 40, -30, 20)
        self.assertEqual(a.dtype, np.float32)
        assert_close_peak_aware(self, a, b, x)


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class DensityZeroWeightTest(unittest.TestCase):
    def test_zero_weight_pixels_are_bit_identical(self):
        rng = np.random.default_rng(8)
        h, w = 200, 300
        x = np.exp(rng.uniform(np.log(1e-3), np.log(0.9), (h, w, 3))).astype(np.float32)
        x[:50] = rng.uniform(1.0, 80.0, (50, w, 3)).astype(np.float32)           # Y >= 1
        x[50:100] = rng.uniform(1e-6, 2e-4, (50, w, 3)).astype(np.float32)       # 深いシャドウ（重み 0）
        x[100:120] = -np.abs(rng.uniform(0.0, 5.0, (20, w, 3))).astype(np.float32)  # Y <= 0
        x[120, :10] = 0.0
        x[121, :10] = np.array([-3.0, 4.0, 0.0], np.float32)                      # Y が正でも負でも
        x[122, :10] = np.float32(1.0)                                              # Y = 1 ちょうど
        Y = x @ ref.LUMA_W
        zero_w = (Y >= 1.0) | (Y <= 0) | (Y < 0.18 * 2.0 ** -8)
        self.assertGreater(zero_w.sum(), 1000)
        for d in (100, -100, 37, -37):
            with self.subTest(density=d):
                out = ad.apply_density(x, d)
                self.assertTrue(np.array_equal(out[zero_w].view(np.uint32), x[zero_w].view(np.uint32)))
                # 重みのある画素は実際に変化している（無効化されていないこと）
                self.assertTrue((out[~zero_w] != x[~zero_w]).any())


class FallbackTest(unittest.TestCase):
    def _run_all(self, x):
        return [ad.apply_glare(x, 50), ad.apply_glare(x, -50), ad.apply_rendering(x, 60),
                ad.apply_rendering(x, -60), ad.apply_density(x, 60), ad.apply_density(x, -60),
                ad.apply_lens_character(x, 50, 35, 35), ad.apply_lens_character(x, -30, -40, 20)]

    def _refs(self, x):
        return [ref.apply_glare(x, 50), ref.apply_glare(x, -50), ref.apply_rendering(x, 60),
                ref.apply_rendering(x, -60), ref.apply_density(x, 60), ref.apply_density(x, -60),
                ref.apply_lens_character(x, 50, 35, 35), ref.apply_lens_character(x, -30, -40, 20)]

    def test_forced_reference_equals_reference_exactly(self):
        x = hdr_image(128, 160, 9, False)
        with mock.patch.dict(os.environ, {ENV: "reference"}):
            self.assertFalse(ad.native_enabled())
            self.assertEqual(ad.backend_status().backend, "cores.lens_character")
            for a, b in zip(self._run_all(x), self._refs(x)):
                np.testing.assert_array_equal(a, b)

    def test_missing_backend_falls_back_exactly(self):
        x = hdr_image(128, 160, 9, False)
        with mock.patch.object(ad, "_metal_backend", None):
            self.assertFalse(ad.native_enabled())
            for a, b in zip(self._run_all(x), self._refs(x)):
                np.testing.assert_array_equal(a, b)

    def test_metal_error_falls_back_unless_strict(self):
        x = hdr_image(64, 80, 10, False)
        broken = mock.Mock()
        broken.metal_available.return_value = True
        for fn in ("glare", "rendering", "density"):
            getattr(broken, fn).side_effect = RuntimeError("boom")
        with mock.patch.object(ad, "_metal_backend", broken):
            self.assertTrue(ad.native_enabled())
            for a, b in zip(self._run_all(x), self._refs(x)):
                np.testing.assert_array_equal(a, b)
            with mock.patch.dict(os.environ, {"PLATYPUS_LENS_CHARACTER_METAL_STRICT": "1"}):
                with self.assertRaises(RuntimeError):
                    ad.apply_density(x, 50)
                with self.assertRaises(RuntimeError):
                    ad.apply_rendering(x, -50)
                with self.assertRaises(RuntimeError):
                    ad.apply_glare(x, 50)

    def test_effect_uses_adapter_and_matches_it(self):
        import effects
        from enums import EffectMode
        img = tlc.hdr_textured(128, 160)
        eff = effects.LensCharacterEffect()
        out = eff.make_diff(img, tlc.lens_param(40, -30, 20), tlc.make_efconfig(EffectMode.EXPORT))
        np.testing.assert_array_equal(out, ad.apply_lens_character(img, 40, -30, 20))
        assert_close_peak_aware(self, out, ref.apply_lens_character(img, 40, -30, 20), img)


# ゴール判定型テスト（T2 露出同次性 / T7 HDR エッジ / T8 マッハバンド / T9-T10 描写の帯域 / T11 濃度）を、
# アダプタ経由で再実行する。apply_* だけをアダプタに差し替え、定数や内部関数は参照実装のものを使う
class _AdapterProxy:
    def __getattr__(self, name):
        if name in ("apply_glare", "apply_rendering", "apply_density", "apply_lens_character"):
            return getattr(ad, name)
        return getattr(ref, name)


class _AdapterGoal:
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(tlc, "lc", _AdapterProxy())
        patcher.start()
        self.addCleanup(patcher.stop)


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class AdapterT2ExposureHomogeneityTest(_AdapterGoal, tlc.T2ExposureHomogeneityTest):
    pass


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class AdapterT7HdrEdgeTest(_AdapterGoal, tlc.T7HdrEdgeTest):
    pass


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class AdapterT8SmoothnessTest(_AdapterGoal, tlc.T8SmoothnessTest):
    pass


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class AdapterT9T10RenderingBandTest(_AdapterGoal, tlc.T9T10RenderingBandTest):
    pass


@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class AdapterT11DensityTest(_AdapterGoal, tlc.T11DensityTest):
    pass


@perf
@unittest.skipUnless(METAL, "Lens Character Metal backend is unavailable")
class PerformanceTest(unittest.TestCase):
    def test_40mp_timings(self):
        h, w = 5178, 7752
        rng = np.random.default_rng(0)
        x = (np.exp(rng.uniform(np.log(1e-4), np.log(100), (h, w, 1))).astype(np.float32)
             * rng.uniform(0.5, 1.5, (h, w, 3)).astype(np.float32))
        ad.apply_lens_character(x[:256, :256].copy(), 50, 35, 35)  # パイプライン初期化を計測から外す

        def clock(f, *a):
            t = time.perf_counter()
            r = f(*a)
            return time.perf_counter() - t, r

        rows = []
        for name, fa, fr, args in (
                ("glare+50", ad.apply_glare, ref.apply_glare, (50,)),
                ("glare-50", ad.apply_glare, ref.apply_glare, (-50,)),
                ("rendering+35", ad.apply_rendering, ref.apply_rendering, (35,)),
                ("rendering-35", ad.apply_rendering, ref.apply_rendering, (-35,)),
                ("density+35", ad.apply_density, ref.apply_density, (35,)),
                ("lens(50,35,35)", ad.apply_lens_character, ref.apply_lens_character, (50, 35, 35))):
            ta, a = clock(fa, x, *args)
            tr, b = clock(fr, x, *args)
            rows.append((name, tr, ta))
            self.assertTrue(np.isfinite(a).all())
            del a, b
        print("\n40MP (5178x7752) timings [s]  reference / metal-adapter")
        for name, tr, ta in rows:
            print(f"  {name:16s} {tr:7.3f} / {ta:7.3f}")
        self.assertLess(rows[-1][2], 0.4)

    def test_40mp_presets_with_rendering_minus_are_fast(self):
        # Rendering - を含むプリセットも 0.4 s 以下（ブラー・リサイズ・平均を GPU で行う）
        h, w = 5178, 7752
        rng = np.random.default_rng(1)
        x = (np.exp(rng.uniform(np.log(1e-4), np.log(100), (h, w, 1))).astype(np.float32)
             * rng.uniform(0.5, 1.5, (h, w, 3)).astype(np.float32))
        ad.apply_lens_character(x[:256, :256].copy(), 50, 35, 35)
        for name in ("Summilux", "Sonnar", "Vintage", "Zeiss"):
            args = ref.PRESETS[name]
            best = 1e9
            for _ in range(3):
                t = time.perf_counter()
                ad.apply_lens_character(x, *args)
                best = min(best, time.perf_counter() - t)
            print(f"  {name:10s} {args} {best:.3f} s")
            with self.subTest(preset=name):
                self.assertLess(best, 0.4)


if __name__ == "__main__":
    unittest.main()
