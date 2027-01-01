"""WatercolorEffect (cores/watercolor.py) の高速化の合格条件テスト。

- 参照実装 (effect_backends/watercolor_reference.py = 高速化前のコード) と出力が一致する
  (OKLab の各成分で差の 99 パーセンタイル <= 0.002、最大 <= 0.01)。面のラベルの数も ±15% 以内
- 使い回し (ノイズ・手描きの揺らし・ラベルの引き直し) を使っても、毎回作り直した出力と一致する
  (Detail → Amount → Shapes → ズーム → 入力画像の差し替え)。入力が変わったのに古いものを使わない
- Metal (線・細部の判定) の出力が CPU と一致する (Metal が無い環境では skip)。PLATYPUS_WATERCOLOR_BACKEND=cpu なら使わない
- Metal の S1 + S2 (面を塗る・顔料・手描きの線・小筆の描き足し・紙の色まで全部) が CPU と一致する
  (scikit-image の画・合成画・HDR・深度あり・判定の解像度を縮める大きさ・ズーム。OKLab L・a・b の差の 99 パーセンタイル <= 0.002、最大 <= 0.01)。
  最大だけは、8bit に丸める所 (メディアンの前) で境の 1 画素が食い違うときに限り、σ = 1 単位でぼかして比べた最大 <= 0.01 に替える
  (食い違う画素の割合が 1e-4 以下であること)。食い違うのは線形値 1e-3 以下の真っ黒に近い画素 (OKLab は暗部で 1 段の差を大きく見せる)
- タイルに分けて描いた結果に継ぎ目が無い (分けない結果・CPU と一致する)
- 速度 (Metal): 長辺 2000 の S1 + S2 が 0.4 秒以内 (ズーム時・上流だけ変化)、S2 だけ 0.15 秒以内、書き出し 6000x4000 が 6.8 秒以内
"""
import os
import sys
import time
import unittest

import cv2
import numpy as np
from skimage import data

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cores.watercolor as wc
from effect_backends import watercolor_adapter
from cores.color_harmony import prophoto_to_oklab, _SRGB_TO_PROPHOTO
from effect_backends import watercolor_reference as ref
from _perf import perf

TOL_P99 = 0.002
TOL_MAX = 0.01
S2P = np.asarray(_SRGB_TO_PROPHOTO, np.float64)


def _natural(name, long):
    img = getattr(data, name)()
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3]
    h, w = img.shape[:2]
    sc = long / max(h, w)
    img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    v = img.astype(np.float64) / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return (lin @ S2P.T).astype(np.float32)


def _coords(img):
    return (0.0, 0.0, 1.0, float(max(img.shape[:2])))


def _oklab_diff(a, b):
    d = np.abs(prophoto_to_oklab(a) - prophoto_to_oklab(b))
    return [(float(np.percentile(d[..., c], 99)), float(d[..., c].max())) for c in range(3)]


class _CpuOnly:
    """with 文の中は PLATYPUS_WATERCOLOR_BACKEND=cpu (線・細部の判定も含めて CPU の実装だけ)。"""

    def __enter__(self):
        self.old = os.environ.get('PLATYPUS_WATERCOLOR_BACKEND')
        os.environ['PLATYPUS_WATERCOLOR_BACKEND'] = 'cpu'

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop('PLATYPUS_WATERCOLOR_BACKEND', None)
        else:
            os.environ['PLATYPUS_WATERCOLOR_BACKEND'] = self.old


def _assert_oklab_match(case, new, old, unit_px, tag):
    """OKLab の L・a・b の差の 99 パーセンタイル <= TOL_P99、最大 <= TOL_MAX。
    最大だけは、8bit に丸める所の境の 1 画素の食い違いなら、σ = 1 単位 (unit_px 画素) でぼかして比べた最大 <= TOL_MAX に替えてよい。"""
    d = np.abs(prophoto_to_oklab(new) - prophoto_to_oklab(old))
    for c in range(3):
        case.assertLessEqual(float(np.percentile(d[..., c], 99)), TOL_P99, (tag, 'p99', c))
    if float(d.max()) <= TOL_MAX:
        return
    frac = float((d.max(-1) > TOL_MAX).mean())
    sig = max(float(unit_px), 0.5)
    blur = np.abs(prophoto_to_oklab(cv2.GaussianBlur(np.ascontiguousarray(new, np.float32), (0, 0), sig))
                  - prophoto_to_oklab(cv2.GaussianBlur(np.ascontiguousarray(old, np.float32), (0, 0), sig)))
    print(f"  [{tag}] 最大 {float(d.max()):.4f} (> {TOL_MAX}): 差が {TOL_MAX} を超える画素の割合 {frac:.1e}、σ = 1 単位でぼかした最大 {float(blur.max()):.5f}")
    case.assertLessEqual(frac, 1e-4, (tag, 'fraction'))
    case.assertLessEqual(float(blur.max()), TOL_MAX, (tag, 'blurred max'))


def _cold(fn, *args, **kw):
    """使い回しを空にして計算する。"""
    wc._MEMO.items.clear()
    wc._MEMO.total = 0
    return fn(*args, **kw)


class ReferenceMatchTest(unittest.TestCase):
    IMAGES = ('astronaut', 'coffee', 'chelsea')

    def test_painting_stages_match_the_reference_pixel_by_pixel(self):
        """S0 (面の形) を同じにして、S1・S2 (塗り・顔料・線・細部・合成) を比べる。画素ごとの決まった計算なので厳しく比べる。"""
        for name in self.IMAGES:
            img = _natural(name, 900)
            grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
            d = wc._display_value(img, False)
            st = wc.build_stable(d, grid, 50, None)
            for detail in (67, 100):
                new = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(detail))
                old = ref.compose(ref.make_view(st, d, grid), ref.detail_amount(detail))
                _assert_oklab_match(self, new, old, wc._px_per_unit(grid), (name, detail))

    def test_whole_output_matches_the_reference(self):
        """S0 の mean shift は行の帯に分けて並列に掛けるので、帯の境目でごくわずかな画素が参照と違う。出力全体を少しぼかして比べる。"""
        for name in self.IMAGES:
            img = _natural(name, 900)
            new = wc.render_watercolor(img, 50, 67, 100, _coords(img))
            old = ref.render_watercolor(img, 50, 67, 100, _coords(img))
            for c, (p99, mx) in enumerate(_oklab_diff(new, old)):
                self.assertLessEqual(p99, TOL_P99, (name, 'p99', c))
            sig = 3.0 * 900 / 600.0
            a = prophoto_to_oklab(cv2.GaussianBlur(new, (0, 0), sig))
            b = prophoto_to_oklab(cv2.GaussianBlur(old, (0, 0), sig))
            de = np.sqrt(((a - b) ** 2).sum(-1)) * 100.0       # OKLab の差 (L を 0..100 に直した ΔE 相当)
            self.assertLessEqual(float(np.percentile(de, 95)), 1.5, name)

    def test_face_count_matches(self):
        for name in self.IMAGES:
            img = _natural(name, 1000)
            grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
            d = wc._display_value(img, False)
            n_new = int(wc.build_stable(d, grid, 50, None).labels.max())
            n_old = int(ref.build_stable(d, grid, 50, None).labels.max())
            self.assertLessEqual(abs(n_new - n_old), 0.15 * n_old, name)


class MemoTest(unittest.TestCase):
    def test_reused_pieces_give_the_same_output_as_computing_everything(self):
        img = _natural('astronaut', 800)
        other = _natural('coffee', 800)
        other = cv2.resize(other, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        zoom = np.ascontiguousarray(img[100:500, 150:650])
        steps = [
            dict(img=img, shapes=35, detail=67, amount=100, coords=_coords(img)),
            dict(img=img, shapes=35, detail=30, amount=100, coords=_coords(img)),            # Detail
            dict(img=img, shapes=35, detail=30, amount=60, coords=_coords(img)),             # Amount
            dict(img=img, shapes=70, detail=30, amount=60, coords=_coords(img)),             # Shapes
            dict(img=zoom, shapes=70, detail=30, amount=60, coords=(150.0, 100.0, 1.0, float(max(img.shape[:2])))),   # ズーム
            dict(img=other, shapes=70, detail=30, amount=60, coords=_coords(img)),           # 入力画像の差し替え (同じ格子)
            dict(img=img, shapes=70, detail=30, amount=60, coords=_coords(img)),             # 元の画像へ戻す
        ]
        for i, s in enumerate(steps):
            warm = wc.render_watercolor(s['img'], s['shapes'], s['detail'], s['amount'], s['coords'])
            cold = _cold(wc.render_watercolor, s['img'], s['shapes'], s['detail'], s['amount'], s['coords'])
            self.assertTrue(np.array_equal(warm, cold), f"step {i}: max diff {float(np.abs(warm - cold).max())}")

    def test_replaced_image_is_not_drawn_with_the_old_faces(self):
        a = _natural('astronaut', 800)
        b = cv2.resize(_natural('coffee', 800), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        wc.render_watercolor(a, 50, 67, 100, _coords(a))
        out = wc.render_watercolor(b, 50, 67, 100, _coords(b))
        expected = ref.render_watercolor(b, 50, 67, 100, _coords(b))
        for c, (p99, mx) in enumerate(_oklab_diff(out, expected)):
            self.assertLessEqual(p99, TOL_P99, c)


class MetalMatchTest(unittest.TestCase):
    """Metal の判定 (_analyze_lines / _analyze_details) を CPU の判定と比べる。整数的な処理 (形態演算・median) は同じ式なので、
    ほぼ完全に一致する (float の和の順序による 1e-4 以下の差と、8bit に切り捨てる所の 1 画素の食い違いだけ)。"""

    def setUp(self):
        if watercolor_adapter.metal_module() is None:
            self.skipTest("Metal backend is not available")

    def test_analysis_matches_cpu(self):
        for name in ('astronaut', 'coffee', 'chelsea'):
            img = _natural(name, 1600)
            lab = wc._lab(wc._display_value(img, False))
            for s in (3.22, 1.6):
                a, b = wc._analyze_lines(lab, s), wc._analyze_lines_cpu(lab, s)
                for k in ('dl', 'bl', 'straight', 'coh'):
                    self.assertLessEqual(float(np.abs(getattr(a, k) - getattr(b, k)).max()), 1e-3, (name, s, k))
                a, b = wc._analyze_details(lab, s, wc._Analysis()), wc._analyze_details_cpu(lab, s, wc._Analysis())
                for k in ('local', 'green'):
                    self.assertLessEqual(float(np.abs(getattr(a, k) - getattr(b, k)).max()), 1e-3, (name, s, k))
                for k in ('dk', 'br'):      # 8bit に切り捨てるので、境の 1 画素だけ 1/255 食い違うことがある
                    diff = np.abs(getattr(a, k) - getattr(b, k))
                    self.assertLessEqual(float((diff > 1e-3).mean()), 1e-4, (name, s, k))
                    self.assertLessEqual(float(diff.max()), 1.0 / 255 + 1e-6, (name, s, k))

    def test_output_matches_the_reference(self):
        for name in ('astronaut', 'coffee', 'chelsea'):
            img = _natural(name, 900)
            grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
            d = wc._display_value(img, False)
            st = wc.build_stable(d, grid, 50, None)
            new = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(67))
            old = ref.compose(ref.make_view(st, d, grid), ref.detail_amount(67))
            _assert_oklab_match(self, new, old, wc._px_per_unit(grid), name)

    def test_cpu_preference_does_not_use_metal(self):
        old = os.environ.get('PLATYPUS_WATERCOLOR_BACKEND')
        os.environ['PLATYPUS_WATERCOLOR_BACKEND'] = 'cpu'
        try:
            self.assertIsNone(watercolor_adapter.metal_module())
        finally:
            if old is None:
                del os.environ['PLATYPUS_WATERCOLOR_BACKEND']
            else:
                os.environ['PLATYPUS_WATERCOLOR_BACKEND'] = old


def _synthetic(long=800):
    """線・点・面・ざらつき・空を含む合成画 (線形 ProPhoto)。細い暗い線 / 明るい線 / 小さな点 / 平らな面 / 傾斜 / 細かい模様。"""
    h, w = int(long * 0.7), long
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = np.zeros((h, w, 3), np.float32)
    v[:] = np.stack([0.55 + 0.25 * yy / h, 0.7 + 0.2 * yy / h, 0.9 - 0.1 * yy / h], -1)          # 空の傾斜
    v[int(h * 0.55):] = np.array([0.35, 0.45, 0.25], np.float32)                                  # 地面
    v[int(h * 0.62):, : w // 3] = np.array([0.55, 0.4, 0.3], np.float32)                          # 別の面
    tex = cv2.GaussianBlur(rng.random((h // 2, w // 2)).astype(np.float32), (0, 0), 1.2)
    v[int(h * 0.7):, w // 3:] *= (0.7 + 0.6 * cv2.resize(tex, (w - w // 3, h - int(h * 0.7)) )[..., None])
    u8 = np.clip(v * 255, 0, 255).astype(np.uint8).copy()
    cv2.line(u8, (w // 5, int(h * 0.1)), (w // 5 + 3, int(h * 0.58)), (20, 20, 20), 2)            # 暗い細い線 (マスト)
    cv2.line(u8, (w // 5 - 60, int(h * 0.3)), (w // 5 + 90, int(h * 0.27)), (30, 30, 30), 1)
    cv2.line(u8, (int(w * 0.6), int(h * 0.15)), (int(w * 0.8), int(h * 0.5)), (250, 250, 250), 1)  # 明るい細い線
    for k in range(40):                                                                           # 小さな点 (窓・鳥)
        cv2.circle(u8, (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))), int(rng.integers(1, 4)),
                   (int(rng.integers(0, 60)),) * 3 if k % 2 else (230, 230, 220), -1)
    cv2.rectangle(u8, (int(w * 0.7), int(h * 0.6)), (int(w * 0.9), int(h * 0.8)), (200, 60, 50), -1)
    f = u8.astype(np.float64) / 255.0
    lin = np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4)
    return (lin @ S2P.T).astype(np.float32)


def _depth_for(img):
    """奥ほど遠い深度 (近 = 1 / 遠 = 0)。一番上は空。"""
    h, w = img.shape[:2]
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    depth = np.clip(0.01 + 0.95 * yy ** 1.5, 0.0, 1.0).astype(np.float32)
    depth[: h // 10] = 0.0
    return depth


def _s1s2_both(rgb, coords=None, shapes=35, detail=67, depth=None, scene_referred=False, stable=None, crop=None):
    """同じ S0 で、Metal の S1 + S2 と CPU の S1 + S2 を作る。返り値は (Metal, CPU, 1 単位の画素数)。"""
    coords = coords or _coords(rgb)
    h, w = rgb.shape[:2]
    grid = wc.grid_from_coords(h, w, coords)
    d = wc._display_value(rgb, scene_referred)
    st = stable
    if st is None:
        with _CpuOnly():
            st = wc.build_stable(d, grid, shapes, depth)
    gpu = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(detail))
    with _CpuOnly():
        cpu = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(detail))
    return gpu, cpu, wc._px_per_unit(grid)


class MetalFullMatchTest(unittest.TestCase):
    """S1 + S2 (面を塗る・顔料・手描きの線・小筆の描き足し・紙の色まで) を丸ごと Metal で行った出力が、CPU の実装と一致する。"""

    def setUp(self):
        m = watercolor_adapter.metal_module()
        if m is None or not hasattr(m, 'make_view'):
            self.skipTest("Metal backend is not available")

    def test_view_is_really_made_on_the_gpu(self):
        img = _natural('astronaut', 600)
        grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
        d = wc._display_value(img, False)
        st = wc.build_stable(d, grid, 50, None)
        v = wc.make_view(st, d, grid)
        self.assertTrue(v.gpu is not None or v.deferred is not None)
        with _CpuOnly():
            self.assertIsNone(wc.make_view(st, d, grid).gpu)

    def test_natural_and_synthetic_images(self):
        cases = [(name, _natural(name, 900)) for name in ('astronaut', 'coffee', 'chelsea', 'camera')] + [('synthetic', _synthetic(900))]
        for name, img in cases:
            for detail in (67, 0, 100):
                gpu, cpu, unit = _s1s2_both(img, detail=detail)
                _assert_oklab_match(self, gpu, cpu, unit, (name, detail))

    def test_hdr_input_above_one(self):
        base = _natural('astronaut', 800)
        hdr = (base * 3.0).astype(np.float32)
        hdr[100:140, 100:300] = 20.0                                      # 1.0 を大きく超える値
        hdr[300:330, 400:420] = 8.0
        self.assertGreater(float(hdr.max()), 1.0)
        for scene in (False, True):
            gpu, cpu, unit = _s1s2_both(hdr, scene_referred=scene)
            _assert_oklab_match(self, gpu, cpu, unit, ('hdr', scene))
            # 出力段の肩を戻した最終出力 (Amount 100) でも、肩の白を超えない値までそろう
            a = wc.render_watercolor(hdr, 50, 67, 100, _coords(hdr), scene_referred=scene)
            with _CpuOnly():
                b = wc.render_watercolor(hdr, 50, 67, 100, _coords(hdr), scene_referred=scene)
            self.assertTrue(np.isfinite(a).all())
            self.assertLessEqual(float(np.abs(a - b).max()), 0.02, ('hdr final', scene))

    def test_with_depth_far_faces_and_sky(self):
        img = _natural('astronaut', 900)
        gpu, cpu, unit = _s1s2_both(img, depth=_depth_for(img))
        _assert_oklab_match(self, gpu, cpu, unit, 'depth')

    def test_preview_size_with_a_reduced_working_resolution(self):
        """長辺 2000 (判定の解像度を縮める大きさ) と、Shapes の両端。"""
        img = _natural('coffee', 2000)
        for shapes in (0, 100):
            gpu, cpu, unit = _s1s2_both(img, shapes=shapes)
            _assert_oklab_match(self, gpu, cpu, unit, ('2000', shapes))

    def test_zoomed_view_of_a_larger_image(self):
        """元画像 3000px の一部を 1:1 で見たとき (ズーム)。S0 は全体から作ったものを使う。"""
        img = _natural('chelsea', 3000)
        h, w = img.shape[:2]
        coords_full = (0.0, 0.0, 1.0, float(w))
        grid = wc.grid_from_coords(h, w, coords_full)
        d = wc._display_value(img, False)
        with _CpuOnly():
            st = wc.build_stable(d, grid, 50, None)
        y0, x0 = h // 4, w // 5
        crop = np.ascontiguousarray(img[y0:y0 + 1000, x0:x0 + 1400])
        gpu, cpu, unit = _s1s2_both(crop, coords=(float(x0), float(y0), 1.0, float(w)), stable=st)
        _assert_oklab_match(self, gpu, cpu, unit, 'zoom')
        # 変わらない入力から毎回同じ出力 (GPU の足し算の順序で揺れない)
        again = wc.compose(wc.make_view(st, wc._display_value(crop, False), wc.grid_from_coords(*crop.shape[:2], (float(x0), float(y0), 1.0, float(w)))),
                           wc.detail_amount(67))
        self.assertTrue(np.array_equal(gpu, again))

    def test_info_maps_have_the_drawn_strengths(self):
        img = _synthetic(700)
        grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
        d = wc._display_value(img, False)
        st = wc.build_stable(d, grid, 50, None)
        ig, ic = {}, {}
        wc.compose(wc.make_view(st, d, grid), wc.detail_amount(100), info=ig)
        with _CpuOnly():
            wc.compose(wc.make_view(st, d, grid), wc.detail_amount(100), info=ic)
        for k in ('line_alpha', 'detail_alpha'):
            self.assertLessEqual(float(np.abs(ig[k] - ic[k]).max()), 0.01, k)
        self.assertGreater(float(ig['line_alpha'].max()), 0.3)
        self.assertGreater(float(ig['detail_alpha'].max()), 0.3)


class MetalTileSeamTest(unittest.TestCase):
    """大きな画 (書き出し) はタイルに分けて描く。ぼかし半径分の余白をつけるので、継ぎ目が出ない。"""

    def setUp(self):
        m = watercolor_adapter.metal_module()
        if m is None or not hasattr(m, 'make_view'):
            self.skipTest("Metal backend is not available")
        self._old = (wc.GPU_REGION_LIMIT, wc._GPU_TILE_FORCE)

    def tearDown(self):
        wc.GPU_REGION_LIMIT, wc._GPU_TILE_FORCE = self._old

    def _check(self, img, tile, tag, with_depth=False):
        grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
        d = wc._display_value(img, False)
        with _CpuOnly():
            st = wc.build_stable(d, grid, 50, _depth_for(img) if with_depth else None)
        wc.GPU_REGION_LIMIT, wc._GPU_TILE_FORCE = 10 ** 9, 0
        whole = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(67))
        wc._GPU_TILE_FORCE = tile
        view = wc.make_view(st, d, grid)
        self.assertIsNotNone(view.deferred, "the tiled path must be used")
        tiled = wc.compose(view, wc.detail_amount(67))
        with _CpuOnly():
            wc._GPU_TILE_FORCE = 0
            cpu = wc.compose(wc.make_view(st, d, grid), wc.detail_amount(67))
        unit = wc._px_per_unit(grid)
        # タイルの継ぎ目: 分けない結果 (Metal) と、画素ごとに同じ値
        self.assertLessEqual(float(np.abs(tiled - whole).max()), 1e-6, (tag, 'tiled vs whole'))
        # 分けない結果 (CPU) とも、通常の一致の条件で一致する
        _assert_oklab_match(self, tiled, cpu, unit, (tag, 'tiled vs cpu'))

    def test_small_tiles(self):
        self._check(_natural('astronaut', 900), 300, 'ppu 1.5')

    def test_tiles_at_a_working_resolution_below_the_image(self):
        self._check(_natural('coffee', 2000), 700, 'ppu 3.3', with_depth=True)

    def test_tiles_with_reduced_median_and_blur(self):
        """1 単位 6.5 画素より細かい書き出し (メディアン・滲みを縮めて掛ける経路) でも継ぎ目が無い。"""
        img = _natural('chelsea', 4200)
        self.assertGreater(4200 / 600.0, wc.MEDIAN_PX_PER_UNIT)
        self._check(img, 1500, 'ppu 7')

    def test_export_tiles_equal_the_preview_path_for_info_maps(self):
        img = _synthetic(1000)
        grid = wc.grid_from_coords(*img.shape[:2], _coords(img))
        d = wc._display_value(img, False)
        st = wc.build_stable(d, grid, 50, None)
        a, b = {}, {}
        wc.GPU_REGION_LIMIT, wc._GPU_TILE_FORCE = 10 ** 9, 0
        wc.compose(wc.make_view(st, d, grid), wc.detail_amount(100), info=a)
        wc._GPU_TILE_FORCE = 256
        wc.compose(wc.make_view(st, d, grid), wc.detail_amount(100), info=b)
        for k in ('line_alpha', 'detail_alpha'):
            self.assertLessEqual(float(np.abs(a[k] - b[k]).max()), 1e-6, k)


@perf
class SpeedReport(unittest.TestCase):
    def test_report_timings(self):
        img = _natural('astronaut', 2000)
        h, w = img.shape[:2]
        grid = wc.grid_from_coords(h, w, _coords(img))
        d = wc._display_value(img, False)
        wc.render_watercolor(img, 50, 67, 100, _coords(img))
        res = {}
        for _ in range(3):
            t = time.perf_counter(); st = wc.build_stable(d, grid, 50, None); res['S0'] = min(res.get('S0', 9), time.perf_counter() - t)
            dd = np.ascontiguousarray(d * 0.97)
            t = time.perf_counter(); v = wc.make_view(st, dd, grid); res['S1'] = min(res.get('S1', 9), time.perf_counter() - t)
            t = time.perf_counter(); wc.compose(v, wc.detail_amount(67)); res['S2first'] = min(res.get('S2first', 9), time.perf_counter() - t)
            t = time.perf_counter(); wc.compose(v, wc.detail_amount(50)); res['S2'] = min(res.get('S2', 9), time.perf_counter() - t)
        print(f"  S0 {res['S0']:.2f} s (目標 1.0)  S1 {res['S1']:.2f} + S2 初回 {res['S2first']:.2f} = {res['S1'] + res['S2first']:.2f} s (目標 0.4)  "
              f"S2 {res['S2']:.2f} s (目標 0.15)")


@perf
class MetalSpeedTest(unittest.TestCase):
    """Metal の速度 (温まった状態の最小値)。長辺 2000x1333、Shapes 50 / Detail 67 / Amount 100。"""

    def setUp(self):
        m = watercolor_adapter.metal_module()
        if m is None or not hasattr(m, 'make_view'):
            self.skipTest("Metal backend is not available")

    @staticmethod
    def _best(fn, n=4):
        best = 9e9
        for _ in range(n):
            t = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t)
        return best

    def test_preview_s1_s2_within_0_4_s_and_s2_within_0_15_s(self):
        img = _natural('astronaut', 2000)
        h, w = img.shape[:2]
        grid = wc.grid_from_coords(h, w, _coords(img))
        d = wc._display_value(img, False)
        st = wc.build_stable(d, grid, 50, None)
        wc.compose(wc.make_view(st, d, grid), wc.detail_amount(67))          # 温める (GPU への転送・pipeline の作成)
        k = [0]

        def upstream_only():                                                  # 上流だけ変化: 同じ格子で画が変わる
            k[0] += 1
            dd = np.ascontiguousarray(d * (0.99 - 0.002 * k[0]))
            wc.compose(wc.make_view(st, dd, grid), wc.detail_amount(67))
        t_up = self._best(upstream_only)

        big = _natural('astronaut', 3000)                                     # ズーム: 元画像 3000px の一部を 1:1 で
        bh, bw = big.shape[:2]
        grid_big = wc.grid_from_coords(bh, bw, (0.0, 0.0, 1.0, float(bw)))
        d_big = wc._display_value(big, False)
        st_big = wc.build_stable(d_big, grid_big, 50, None)
        wc.compose(wc.make_view(st_big, d_big, grid_big), wc.detail_amount(67))
        cr = [0]

        def zoom():
            cr[0] += 1
            x0 = 100 + 37 * cr[0]
            crop = np.ascontiguousarray(d_big[300:300 + 1333, x0:x0 + 2000])
            g = wc.grid_from_coords(1333, 2000, (float(x0), 300.0, 1.0, float(bw)))
            wc.compose(wc.make_view(st_big, crop, g), wc.detail_amount(67))
        t_zoom = self._best(zoom)

        v = wc.make_view(st, d, grid)
        wc.compose(v, wc.detail_amount(67))
        amount = [10]

        def detail_only():
            amount[0] += 7
            wc.compose(v, wc.detail_amount(amount[0] % 100))
        t_s2 = self._best(detail_only)
        print(f"  Metal 長辺 2000: S1+S2 上流だけ変化 {t_up:.3f} s / ズーム {t_zoom:.3f} s (目標 0.4)  S2 だけ {t_s2:.3f} s (目標 0.15)")
        self.assertLessEqual(t_up, 0.4)
        self.assertLessEqual(t_zoom, 0.4)
        self.assertLessEqual(t_s2, 0.15)

    def test_export_6000x4000_within_6_8_s(self):
        base = _natural('coffee', 3000)
        img = cv2.resize(base, (6000, 4000), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        coords = (0.0, 0.0, 1.0, 6000.0)
        wc.render_watercolor(img, 50, 67, 100, coords)
        t = self._best(lambda: wc.render_watercolor(img, 50, 67, 100, coords), n=2)
        print(f"  Metal 書き出し 6000x4000 (S0 から合成まで全部): {t:.2f} s (目標 6.8)")
        self.assertLessEqual(t, 6.8)

    def test_report_export_7728x5152(self):
        base = _natural('coffee', 3000)
        img = cv2.resize(base, (7728, 5152), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        coords = (0.0, 0.0, 1.0, 7728.0)
        out = wc.render_watercolor(img, 50, 67, 100, coords)
        t = self._best(lambda: wc.render_watercolor(img, 50, 67, 100, coords), n=2)
        print(f"  Metal 書き出し 7728x5152: {t:.2f} s")
        self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
