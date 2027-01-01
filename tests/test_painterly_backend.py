"""Painterly (絵画化) の高速化の合格条件テスト。

- 参照実装 (effect_backends/painterly_reference.py = 高速化前のコード) と出力が一致する
  (OKLab の各成分で差の 99 パーセンタイル <= 0.002、最大 <= 0.01)。CPU (numba) だけの場合と、Metal が使える環境では Metal も
- 段ごとのキャッシュを使っても、毎回全段を計算した出力と一致する (Brush → Roughness → Abstraction → 入力画像の差し替え)。
  入力が変わったのに古いキャッシュを使わない
- 速度は計測して報告するだけ (失敗にはしない)
"""
import os
import sys
import time
import unittest
from unittest import mock

import cv2
import numpy as np
from skimage import data

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
import cores.painterly as painterly
import effects
from cores.color_harmony import prophoto_to_oklab
from effect_backends import painterly_adapter
from effect_backends import painterly_reference
from enums import EffectMode
from _perf import perf

TOL_P99 = 0.002
TOL_MAX = 0.01

# (Abstraction, Brush, Roughness)
COMBOS = [(100, 100, 66), (50, 80, 30), (100, 0, 66), (0, 100, 66), (70, 40, 100)]


def _to_linear(img01, gain=1.3):
    """sRGB 風の 0..1 の画像 -> 線形 ProPhoto 相当 (HDR の >1 を含む)。"""
    return (np.clip(img01, 0.0, 1.0) ** 2.2 * gain).astype(np.float32)


def _synthetic(w=640, h=427):
    """グラデーション + 円 + 細かいノイズ。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.15 + 0.7 * (xx / w) * 0.6 + 0.25 * (yy / h)
    img = np.stack([base, base * 0.8 + 0.1, base * 0.6 + 0.2], axis=-1)
    for cx, cy, rad, col in [(0.3, 0.4, 0.18, (0.9, 0.2, 0.2)), (0.7, 0.55, 0.15, (0.2, 0.7, 0.9)),
                             (0.5, 0.2, 0.08, (1.0, 0.95, 0.3))]:
        mask = np.hypot(xx - cx * w, yy - cy * h) < rad * w
        img[mask] = col
    rng = np.random.default_rng(3)
    img = img + 0.02 * rng.standard_normal(img.shape).astype(np.float32)
    return _to_linear(img)


def _photo(name, w, h):
    src = data.astronaut() if name == 'astronaut' else data.chelsea()
    return _to_linear(cv2.resize(src.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA))


def _kw(img):
    h, w = img.shape[:2]
    return dict(coords=(0.0, 0.0, 1.0, float(w)), focus_px=(0.5 * w, 0.4 * h, 0.4 * min(w, h)))


def _lab_diff(a, b):
    d = np.abs(prophoto_to_oklab(a).astype(np.float64) - prophoto_to_oklab(b).astype(np.float64))
    return [(float(np.percentile(d[..., c], 99)), float(d[..., c].max())) for c in range(3)]


def _metal_available():
    return painterly_adapter.native_enabled()


class ReferenceMatchTest(unittest.TestCase):
    """高速化後の出力が参照実装の出力と、許容差の範囲で一致する。"""

    IMAGES = {
        'synthetic': _synthetic(),
        'astronaut': _photo('astronaut', 640, 427),
        'chelsea': _photo('chelsea', 600, 400),
    }

    def _check(self, backend):
        env = {} if backend == 'default' else {'PLATYPUS_PAINTERLY_BACKEND': backend}
        worst = 0.0
        for name, img in self.IMAGES.items():
            for a, b, r in COMBOS:
                ref = painterly_reference.render_painterly(img, a, b, r, **_kw(img))
                with mock.patch.dict(os.environ, env):
                    out = painterly.render_painterly(img, a, b, r, **_kw(img))
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.isfinite(out).all())
                for c, (p99, mx) in enumerate(_lab_diff(ref, out)):
                    with self.subTest(backend=backend, image=name, combo=(a, b, r), channel='Lab'[c]):
                        self.assertLessEqual(p99, TOL_P99)
                        self.assertLessEqual(mx, TOL_MAX)
                    worst = max(worst, mx)
        print(f"  [{backend}] 参照実装との最大差 (OKLab): {worst:.5f}")

    def test_cpu_numba_matches_reference(self):
        self._check('cpu')

    def test_default_backend_matches_reference(self):
        if not _metal_available():
            self.skipTest("Metal が使えない環境")
        self._check('default')

    def test_hdr_values_are_kept(self):
        img = _synthetic()
        img[:40, :40] = 3.0     # 明るい HDR の塊
        out = painterly.render_painterly(img, 100, 100, 66, **_kw(img))
        self.assertGreater(float(out[:30, :30].mean()), 1.5)
        ref = painterly_reference.render_painterly(img, 100, 100, 66, **_kw(img))
        self.assertAlmostEqual(float(out.max()), float(ref.max()), delta=0.05 * float(ref.max()))

    def test_negative_input_pixels_handled_like_reference(self):
        """入力に負値がある画素では _to_rgb の補正をしない、が参照と同じ。"""
        img = _synthetic(320, 214)
        img[10:20, 10:20, 0] = -0.02
        ref = painterly_reference.render_painterly(img, 100, 100, 66, **_kw(img))
        out = painterly.render_painterly(img, 100, 100, 66, **_kw(img))
        np.testing.assert_allclose(out, ref, atol=2.0e-3)

    def test_reference_selection_by_env(self):
        img = _synthetic(240, 160)
        with mock.patch.dict(os.environ, {'PLATYPUS_PAINTERLY_BACKEND': 'reference'}):
            out = painterly_adapter.render_painterly(img, 100, 100, 66, **_kw(img))
        ref = painterly_reference.render_painterly(img, 100, 100, 66, **_kw(img))
        np.testing.assert_array_equal(out, ref)

    @unittest.skipUnless(_metal_available(), "Metal が使えない環境")
    def test_metal_rolling_guidance_matches_opencv(self):
        lab = prophoto_to_oklab(_photo('astronaut', 480, 320))
        for sigma_color, sigma_space in [(0.032, 6.0), (0.064, 3.0), (0.08, 1.2)]:
            ref = cv2.ximgproc.rollingGuidanceFilter(lab, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space,
                                                     numOfIter=painterly.RGF_ITERATIONS)
            out = painterly_adapter.rolling_guidance(lab, sigma_color, sigma_space, painterly.RGF_ITERATIONS)
            self.assertLess(float(np.abs(out - ref).max()), 1.0e-4)


class CacheTest(unittest.TestCase):
    """キャッシュあり (段ごとの使い回し) の出力が、毎回全段を計算した出力と一致する。"""

    def setUp(self):
        self.img_a = _photo('astronaut', 480, 320)
        self.img_b = _photo('chelsea', 480, 320)

    def _full(self, img, a, b, r, **kw):
        return painterly.render_painterly(img, a, b, r, **_kw(img), **kw)

    def _assert_same(self, got, expected):
        np.testing.assert_array_equal(got, expected)

    def test_parameter_sequence_matches_uncached(self):
        cache = painterly.PainterlyCache()
        # Brush → Roughness → Abstraction の順に変える。最初は全段計算
        seq = [(100, 100, 66), (100, 60, 66), (100, 30, 66), (100, 30, 40), (100, 30, 90),
               (80, 30, 90), (40, 30, 90), (40, 0, 90), (40, 70, 90), (0, 70, 90)]
        for a, b, r in seq:
            got = self._full(self.img_a, a, b, r, cache=cache, input_key=('A', 1))
            self._assert_same(got, self._full(self.img_a, a, b, r))

    def test_only_changed_stages_are_recomputed(self):
        cache = painterly.PainterlyCache()
        self._full(self.img_a, 100, 100, 66, cache=cache, input_key='A')
        self.assertEqual(sum(cache.hits.values()), 0)
        cache.hits.clear()
        cache.misses.clear()
        self._full(self.img_a, 100, 50, 66, cache=cache, input_key='A')      # Brush だけ
        self.assertEqual(cache.misses, {}, "Brush の変更で段が再計算された")
        self.assertEqual(set(cache.hits), {'prep', 'abstract', 'stroke'})
        cache.hits.clear()
        self._full(self.img_a, 100, 50, 30, cache=cache, input_key='A')      # Roughness
        self.assertEqual(cache.misses, {'stroke': 1})
        self.assertIn('direction', cache.hits)
        self.assertIn('abstract', cache.hits)
        cache.hits.clear()
        cache.misses.clear()
        self._full(self.img_a, 60, 50, 30, cache=cache, input_key='A')       # Abstraction
        self.assertEqual(cache.misses, {'abstract': 1})
        self.assertIn('stroke', cache.hits)

    def test_input_swap_does_not_reuse_stale_cache(self):
        cache = painterly.PainterlyCache()
        first = self._full(self.img_a, 100, 100, 66, cache=cache, input_key='A')
        got = self._full(self.img_b, 100, 100, 66, cache=cache, input_key='B')
        self._assert_same(got, self._full(self.img_b, 100, 100, 66))
        self.assertGreater(float(np.abs(got - first).max()), 0.01)
        # 戻したときも正しい (古い A は捨てられている)
        self._assert_same(self._full(self.img_a, 100, 100, 66, cache=cache, input_key='A'), first)

    def test_same_key_but_different_pixels_is_not_reused(self):
        """input_key の付け忘れ・使い回しがあっても、画の内容が大きく変われば指紋が違うので使わない。"""
        cache = painterly.PainterlyCache()
        self._full(self.img_a, 100, 100, 66, cache=cache, input_key='same')
        got = self._full(self.img_b, 100, 100, 66, cache=cache, input_key='same')
        self._assert_same(got, self._full(self.img_b, 100, 100, 66))

    def test_no_input_key_means_no_caching(self):
        cache = painterly.PainterlyCache()
        self._full(self.img_a, 100, 100, 66, cache=cache)
        self._full(self.img_a, 100, 100, 66, cache=cache)
        self.assertEqual(cache.hits, {})

    def test_coords_focus_depth_changes_invalidate(self):
        cache = painterly.PainterlyCache()
        img = self.img_a
        h, w = img.shape[:2]
        depth = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :].repeat(h, 0)
        cases = [
            dict(coords=(0.0, 0.0, 1.0, float(w)), focus_px=(0.5 * w, 0.4 * h, 0.4 * h)),
            dict(coords=(0.0, 0.0, 1.0, float(w)), focus_px=(0.3 * w, 0.5 * h, 0.4 * h)),      # 主役の位置
            dict(coords=(40.0, 25.0, 1.0, float(w) + 80), focus_px=(0.3 * w, 0.5 * h, 0.4 * h)),  # 座標
            dict(coords=(40.0, 25.0, 1.0, float(w) + 80), focus_px=(0.3 * w, 0.5 * h, 0.4 * h),
                 depth=depth, d_s=0.6, spread=0.1),                                              # 深度あり
            dict(coords=(40.0, 25.0, 1.0, float(w) + 80), focus_px=(0.3 * w, 0.5 * h, 0.4 * h),
                 depth=depth, d_s=0.3, spread=0.1),                                              # 被写体の深度
            dict(coords=(40.0, 25.0, 1.0, float(w) + 80), focus_px=(0.3 * w, 0.5 * h, 0.4 * h),
                 depth=depth, d_s=0.3, spread=0.1, fine_ref=0.01, coarse_ref=0.02),              # 筆の向きの基準
        ]
        for kw in cases:
            got = painterly.render_painterly(img, 100, 100, 66, cache=cache, input_key='A', **kw)
            self._assert_same(got, painterly.render_painterly(img, 100, 100, 66, **kw))

    def test_effect_sequence_matches_uncached_core(self):
        """Effect を通しても、パラメータ変更と入力の差し替えで常に毎回全段計算した結果と一致する。"""
        h, w = self.img_a.shape[:2]
        old = config.get_preview_texture_size()
        config.set_preview_texture_size(w, h)
        try:
            effect = effects.PainterlyEffect()

            def run(img, key, **p):
                param = {'original_img_size': (w, h), 'painterly_abstraction': 100, 'painterly_brush': 100}
                param.update(p)
                efconfig = effects.EffectConfig()
                efconfig.mode = EffectMode.PREVIEW
                efconfig.disp_info = (0, 0, w, h, 1.0)
                efconfig.get_ai_depth_map = None
                efconfig.upstream_hash = key
                return effect.make_diff(img, param, efconfig)

            for img, key, kw, (a, b, r) in [
                (self.img_a, 11, {}, (100, 100, 66)),
                (self.img_a, 11, {'painterly_brush': 50}, (100, 50, 66)),
                (self.img_a, 11, {'painterly_brush': 50, 'painterly_roughness': 20}, (100, 50, 20)),
                (self.img_a, 11, {'painterly_abstraction': 60, 'painterly_brush': 50, 'painterly_roughness': 20},
                 (60, 50, 20)),
                (self.img_b, 22, {'painterly_abstraction': 60, 'painterly_brush': 50, 'painterly_roughness': 20},
                 (60, 50, 20)),
                (self.img_a, 33, {'painterly_abstraction': 60, 'painterly_brush': 50, 'painterly_roughness': 20},
                 (60, 50, 20)),
            ]:
                got = run(img, key, **kw)
                # 筆の向きの基準 (refs) は Effect が全体の画から求めて渡すので、同じ画から求めた値を使って比べる
                fine, coarse = painterly.estimate_direction_refs(img, a, coords=(0.0, 0.0, 1.0, float(w)),
                                                                 focus_px=(0.5 * w, 0.4 * h, 0.4 * min(w, h)))
                exp = painterly.render_painterly(
                    img, a, b, r, coords=(0.0, 0.0, 1.0, float(w)), focus_px=(0.5 * w, 0.4 * h, 0.4 * min(w, h)),
                    fine_ref=fine, coarse_ref=coarse)
                np.testing.assert_allclose(got, exp, rtol=1.0e-5, atol=1.0e-6)
        finally:
            config.set_preview_texture_size(*old)


@perf
class SpeedReport(unittest.TestCase):
    """速度は計測して報告するだけ (失敗にはしない)。目標は 2000x1333 / Abstraction 100 / Brush 100 / Roughness 66 で
    初回 0.5 秒・Brush だけ 0.15 秒・Roughness だけ 0.3 秒・Abstraction 0.4 秒、書き出し 6000x4000 は 3.55 秒より遅くしない。"""

    @staticmethod
    def _image(h, w):
        return _photo('astronaut', w, h)

    def test_report_preview_timings(self):
        img = self._image(1333, 2000)
        kw = _kw(img)
        cache = painterly.PainterlyCache()
        painterly.render_painterly(img, 100, 100, 66, cache=cache, input_key='warmup', **kw)    # JIT・Metal の準備

        def timed(a, b, r, key='k'):
            t = time.perf_counter()
            painterly.render_painterly(img, a, b, r, cache=cache, input_key=key, **kw)
            return time.perf_counter() - t

        rows = []
        first, brush, rough, absr = [], [], [], []
        for i in range(3):
            first.append(timed(100, 100, 66, key=f'k{i}'))
            brush.append(timed(100, 60 + i, 66, key=f'k{i}'))
            rough.append(timed(100, 60 + i, 40 + i, key=f'k{i}'))
            absr.append(timed(90 - i, 60 + i, 40 + i, key=f'k{i}'))
        for label, vals, target in [("初回 (全段)", first, 0.5), ("Brush だけ", brush, 0.15),
                                    ("Roughness だけ", rough, 0.3), ("Abstraction", absr, 0.4)]:
            rows.append(f"  {label}: {min(vals):.3f} s (目標 {target} s)")
        print(f"  [preview 2000x1333, backend: {painterly_adapter.backend_status().backend}]\n" + "\n".join(rows))

    def test_report_export_timing(self):
        img = self._image(4000, 6000)
        kw = _kw(img)
        painterly.render_painterly(self._image(200, 300), 100, 100, 66, **_kw(self._image(200, 300)))
        t = time.perf_counter()
        painterly.render_painterly(img, 100, 100, 66, **kw)
        print(f"  export 6000x4000: {time.perf_counter() - t:.2f} s (高速化前 3.55 s)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
