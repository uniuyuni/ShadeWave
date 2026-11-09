"""設計書 docs/chroma-correction-v2-design.md §3 / §5 (段階 c) のゴールテスト。

軸上色収差の除去 (ca_axial_cleanup) とデフリンジ (defringe) に、正規化の固定基準
(reference_level / edge_reference) を渡せるようにした。「こうなっていれば OK」で判定する。

速いテスト (常に実行。合成画像):
  - 基準を渡さない・0 以下なら、今までと同じ出力 (ビット単位)
  - 基準に画像自身の最大値を渡すと、渡さないときとビット単位で同じ出力 (配線の確認。CPU と GPU)
  - 基準を渡すと、離れた場所の明るい画素 1 つが、ほかの場所の結果を変えない。渡さないと変わる
    (CPU はビット単位。GPU の軸上色収差は Metal の箱形フィルタの丸め (1e-5 未満) まで許す)

重いテスト (SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ。実写の RAF が必要):
  - 実写 (_DSF6101) でも、基準に画像自身の最大値・輪郭の最大値を渡すと渡さないときとビット単位で同じ
  - PV1 のデコーダー内蔵の基準 (raw.chroma_reference_level) が、全画像で PV2 の基準と同じ値
  - PV2 の色収差の後処理 (RawImage 経由) が、固定の基準を渡した単体呼び出しと同じ出力を返す
  - 実写でも、離れた場所に明るい画素を 1 つ足しても、ほかの場所の結果が変わらない
  - 夜景 (_DSF5550): 基準を渡したとき、光源のまわりの紫の縁が減る。切り抜きを tests/results/chroma_reference/ に出す
  - PV2 が渡す飽和値の基準が、実際の飽和した領域がハイライト段を通った値に近い
"""
import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _decode_baseline_helper as H
from cores import decode_profile as D

try:
    from libraw_enhanced._core import LibRawWrapper
except ImportError:         # pragma: no cover
    LibRawWrapper = None

RESULTS = ROOT / "tests" / "results" / "chroma_reference"

_AXIAL = dict(radius=D.AXIAL_CA_STAGE.radius, epsilon=D.AXIAL_CA_STAGE.epsilon, strength=D.AXIAL_CA_STAGE.strength)
_DEFRINGE = dict(radius=D.DEFRINGE_STAGE.radius, strength=D.DEFRINGE_STAGE.strength,
                 defringe_green=D.DEFRINGE_STAGE.defringe_green,
                 edge_threshold=D.DEFRINGE_STAGE.edge_threshold,
                 chroma_threshold=D.DEFRINGE_STAGE.chroma_threshold,
                 green_strength=D.DEFRINGE_STAGE.green_strength)

# 「ほかの場所の結果が変わらない」の許容。デフリンジは CPU・GPU ともビット単位 (0)。軸上色収差は、
# 合成画像の CPU はビット単位、GPU は Metal の箱形フィルタの丸め (実測 1.8e-7)、4000 万画素の実写は
# 積分画像の丸め (実測 CPU 1.2e-7、GPU 1.8e-6) まで許す。基準なしで起きる変化 (実測 0.1 以上) とは桁が違う。
_GPU_ROUNDING = 1e-5
# 基準なしだと変わる、の判定 (これより大きく変わる画素が MIN_CHANGED 個以上)
_VISIBLE_CHANGE = 1e-3
_MIN_CHANGED = 100


def _wrapper(gpu):
    w = LibRawWrapper()
    w.set_gpu_acceleration(bool(gpu))
    return w


def _quiet(fn, *args, **kwargs):
    with H.suppress_native_output():
        return fn(*args, **kwargs)


def sobel_max_of_guide(img, reference_level):
    """defringe が輪郭に使う最大値 (cpu_accelerator.cpp の Step 2 と同じ式、float32)。

    輪郭は guide = sqrt(clamp(max(G, 0) / reference_level, 0, 1)) の Sobel の大きさ。
    """
    g = np.sqrt(np.clip(np.maximum(img[..., 1], 0).astype(np.float32) / np.float32(reference_level), 0, 1))
    g = g.astype(np.float32)
    two = np.float32(2)
    gx = (-g[:-2, :-2] + g[:-2, 2:] - two * g[1:-1, :-2] + two * g[1:-1, 2:] - g[2:, :-2] + g[2:, 2:])
    gy = (-g[:-2, :-2] - two * g[:-2, 1:-1] - g[:-2, 2:] + g[2:, :-2] + two * g[2:, 1:-1] + g[2:, 2:])
    return float(np.sqrt(gx * gx + gy * gy).max())


def scene(n=384, level=0.9, seed=0):
    """暗い背景に明るい縦帯と円。縁の外側に紫 (R と B が多い) の縁を付けた合成画像。最大の G は level。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    g = np.full((n, n), 0.02, np.float32)
    g[:, 100:140] = level
    g[(x - 260) ** 2 + (y - 200) ** 2 < 40 ** 2] = level * 0.8
    img = np.stack([g, g, g], -1)
    for x0, x1 in ((96, 100), (140, 144)):
        img[:, x0:x1, 0] += 0.25 * level
        img[:, x0:x1, 2] += 0.35 * level
    r2 = (x - 260) ** 2 + (y - 200) ** 2
    ring = (r2 < 44 ** 2) & (r2 >= 40 ** 2)
    img[ring, 0] += 0.2 * level
    img[ring, 2] += 0.3 * level
    img *= (1 + 0.01 * rng.standard_normal((n, n, 1))).astype(np.float32)
    return np.ascontiguousarray(img, np.float32)


def _changed(a, b, tol=0.0):
    """a と b が tol を超えて違う画素の数。"""
    return int((np.abs(a - b).max(axis=-1) > tol).sum())


@unittest.skipIf(LibRawWrapper is None, "libraw_enhanced が無い")
class ReferenceSyntheticTest(unittest.TestCase):
    def setUp(self):
        self.img = scene()
        self.max_g = float(self.img[..., 1].max())

    def _backends(self):
        return (("cpu", _wrapper(False)), ("gpu", _wrapper(True)))

    def test_基準が0以下なら基準を渡さないときと同じ(self):
        for label, w in self._backends():
            with self.subTest(backend=label):
                base_a = _quiet(w.ca_axial_cleanup, self.img, **_AXIAL)
                base_d = _quiet(w.defringe, base_a, **_DEFRINGE)
                for ref in (0.0, -1.0):
                    got_a = _quiet(w.ca_axial_cleanup, self.img, reference_level=ref, **_AXIAL)
                    got_d = _quiet(w.defringe, base_a, reference_level=ref, edge_reference=ref, **_DEFRINGE)
                    self.assertTrue(np.array_equal(got_a, base_a))
                    self.assertTrue(np.array_equal(got_d, base_d))

    def test_基準に画像自身の最大値を渡すと渡さないときとビット単位で同じ(self):
        """画像の最大の G が 0.75 以上 (scene_highlight_gate が 1) なら、自分自身の最大値を基準として渡しても
        何も変わらない。基準の引数が正しく配線されている証拠。"""
        self.assertGreaterEqual(self.max_g, 0.75)
        for label, w in self._backends():
            with self.subTest(backend=label):
                base_a = _quiet(w.ca_axial_cleanup, self.img, **_AXIAL)
                got_a = _quiet(w.ca_axial_cleanup, self.img, reference_level=self.max_g, **_AXIAL)
                self.assertTrue(np.array_equal(got_a, base_a))
                self.assertGreater(_changed(base_a, self.img), 0, "軸上色収差が何もしない画像では確かめにならない")
                base_d = _quiet(w.defringe, base_a, **_DEFRINGE)
                edge = sobel_max_of_guide(base_a, self.max_g)
                got_d = _quiet(w.defringe, base_a, reference_level=self.max_g, edge_reference=edge, **_DEFRINGE)
                self.assertTrue(np.array_equal(got_d, base_d))
                self.assertGreater(_changed(base_d, base_a), 0, "デフリンジが何もしない画像では確かめにならない")

    def test_基準を渡すと離れた明るい画素1つに左右されない(self):
        far = (slice(150, None), slice(150, None))      # (0,0) から 150px 以上離れた範囲 (フィルタの届く範囲の外)
        bright = self.img.copy()
        bright[0, 0] = 50.0
        for label, w in self._backends():
            tol_axial = 0.0 if label == "cpu" else _GPU_ROUNDING
            with self.subTest(backend=label):
                # 基準あり
                a_ref = _quiet(w.ca_axial_cleanup, self.img, reference_level=1.0, **_AXIAL)
                a_ref_b = _quiet(w.ca_axial_cleanup, bright, reference_level=1.0, **_AXIAL)
                self.assertEqual(_changed(a_ref[far], a_ref_b[far], tol_axial), 0)
                d_ref = _quiet(w.defringe, self.img, reference_level=1.0, edge_reference=1.5, **_DEFRINGE)
                d_ref_b = _quiet(w.defringe, bright, reference_level=1.0, edge_reference=1.5, **_DEFRINGE)
                self.assertEqual(_changed(d_ref[far], d_ref_b[far]), 0)
                # 基準なし (今の方式): 離れた場所まで変わる。問題の再現
                a_def = _quiet(w.ca_axial_cleanup, self.img, **_AXIAL)
                a_def_b = _quiet(w.ca_axial_cleanup, bright, **_AXIAL)
                self.assertGreaterEqual(_changed(a_def[far], a_def_b[far], _VISIBLE_CHANGE), _MIN_CHANGED)
                d_def = _quiet(w.defringe, self.img, **_DEFRINGE)
                d_def_b = _quiet(w.defringe, bright, **_DEFRINGE)
                self.assertGreaterEqual(_changed(d_def[far], d_def_b[far], _VISIBLE_CHANGE), _MIN_CHANGED)


# ---------------------------------------------------------------------------
# 実写 (重い)
# ---------------------------------------------------------------------------
def _ring_around_lights(img, light, inner=2, outer=24):
    """光源 (G > light) のまわり inner〜outer px の輪 (光源そのものは除く)。"""
    from scipy import ndimage as ndi
    core = ndi.binary_opening(img[..., 1] > light, iterations=1)
    return ndi.binary_dilation(core, iterations=outer) & ~ndi.binary_dilation(core, iterations=inner) & ~core


def purple_excess(img, ring):
    """輪の中の紫の縁の量。min(R, B) が G を上回る分 (線形値) の合計と、0.02 を超える画素数。"""
    e = np.maximum(0, np.minimum(img[..., 0], img[..., 2]) - img[..., 1])[ring]
    return float(e.sum()), int((e > 0.02).sum())


def _find_raf(name):
    if not H.DEFAULT_MANIFEST.is_file():
        return None
    for im in H.load_manifest():
        if im["path"].endswith("/" + name):
            path = H.photo_root() / im["path"]
            return path if path.is_file() else None
    return None


def _decode_pv2_after_highlight(path):
    """PV2 のデコード → ハイライト段まで。(信号, 飽和値の基準, しきい値, ハイライトのマスク, ハイライト段の前の信号)。"""
    import libraw_enhanced as lre
    profile = D.get_profile(D.PV2)
    with H.suppress_native_output():
        with lre.imread(str(path)) as raw:
            before = raw.postprocess(**D.postprocess_kwargs(profile, lre))
            mask = raw.highlight_mask
            after = D.apply_highlight_stage(raw, before, mask)
            level = D.sensor_saturation_level_after_highlight_stage(raw)
            threshold = raw.get_threshold()
    return after, level, threshold, mask, before


@unittest.skipUnless(os.environ.get("SHADEWAVE_RUN_DECODE_BASELINE") == "1" and LibRawWrapper is not None,
                     "重いので SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ実行する")
class ReferenceRealImageTest(unittest.TestCase):
    _cache = {}

    @classmethod
    def _signal(cls, name):
        if name not in cls._cache:
            path = _find_raf(name)
            if path is None:
                raise unittest.SkipTest(f"{name} の RAF が無い")
            cls._cache[name] = _decode_pv2_after_highlight(path)
        return cls._cache[name]

    def test_実写でも基準に自身の最大値を渡すとビット単位で同じ(self):
        img, level, _, _, _ = self._signal("_DSF6101.RAF")
        max_g = float(img[..., 1].max())
        self.assertGreaterEqual(max_g, 0.75, "この画像は scene_highlight_gate が 1 のはず")
        for label, gpu in (("gpu", True), ("cpu", False)):
            with self.subTest(backend=label):
                w = _wrapper(gpu)
                base_a = _quiet(w.ca_axial_cleanup, img, **_AXIAL)
                got_a = _quiet(w.ca_axial_cleanup, img, reference_level=max_g, **_AXIAL)
                self.assertTrue(np.array_equal(got_a, base_a))
                base_d = _quiet(w.defringe, base_a, **_DEFRINGE)
                edge = sobel_max_of_guide(base_a, max_g)
                got_d = _quiet(w.defringe, base_a, reference_level=max_g, edge_reference=edge, **_DEFRINGE)
                self.assertTrue(np.array_equal(got_d, base_d))
                self.assertGreater(_changed(base_d, base_a), 1000)

    def test_PV2_の色収差の後処理は固定の基準を渡している(self):
        """ライブラリの高水準 API (RawImage) を通る apply_chroma_stages の出力が、固定の基準
        (飽和値の基準と輪郭の基準) を渡した単体呼び出しとビット単位で同じ。PV1 と同じ呼び出し
        (基準なし) とは違う。"""
        import libraw_enhanced as lre
        path = _find_raf("_DSF6101.RAF")
        if path is None:
            self.skipTest("_DSF6101.RAF が無い")
        with H.suppress_native_output():
            with lre.imread(str(path)) as raw:
                img = raw.postprocess(**D.postprocess_kwargs(D.get_profile(D.PV2), lre))
                img = D.apply_highlight_stage(raw, img, raw.highlight_mask)
                level = D.sensor_saturation_level_after_highlight_stage(raw)
                got = D.apply_chroma_stages(raw, img)
        w = _wrapper(True)
        axial = _quiet(w.ca_axial_cleanup, img, reference_level=level, **_AXIAL)
        expected = _quiet(w.defringe, axial, reference_level=level,
                          edge_reference=D.DEFRINGE_STAGE.edge_reference, **_DEFRINGE)
        self.assertTrue(np.array_equal(got, expected))
        legacy = _quiet(w.defringe, _quiet(w.ca_axial_cleanup, img, **_AXIAL), **_DEFRINGE)
        self.assertGreater(_changed(got, legacy), 1000)

    def test_PV1_のデコーダーが使った基準と_PV2_の基準が全画像で同じ(self):
        """PV1 のデコード (highlight_mode 5、デコーダー内蔵の基準) が使った reference_level
        (raw.chroma_reference_level) が、ShadeWave が PV2 に渡す sensor_saturation_level_after_highlight_stage
        と同じ float になる (テストセット全画像)。PV1 はデコード後の同じ raw で ShadeWave の関数を呼んで比べる
        (threshold は decode の方式によらないので、PV2 のデコードを別にする必要はない)。"""
        import libraw_enhanced as lre
        if not H.DEFAULT_MANIFEST.is_file():
            self.skipTest("画像一覧が無い")
        pv1 = D.postprocess_kwargs(D.get_profile(D.PV1), lre)
        seen = 0
        for im in H.load_manifest():
            path = H.photo_root() / im["path"]
            if not path.is_file():
                continue
            with self.subTest(image=path.name):
                with H.suppress_native_output():
                    with lre.imread(str(path)) as raw:
                        raw.postprocess(**pv1)
                        in_decode = raw.chroma_reference_level
                        shadewave = D.sensor_saturation_level_after_highlight_stage(raw)
                self.assertIsNotNone(in_decode)
                self.assertEqual(np.float32(in_decode), np.float32(shadewave),
                                 f"{in_decode!r} vs {shadewave!r}")
                seen += 1
        self.assertGreater(seen, 0)

    def test_実写でも離れた明るい画素1つに左右されない(self):
        img, level, _, _, _ = self._signal("_DSF6101.RAF")
        h, w_ = img.shape[:2]
        bright = img.copy()
        bright[0, 0] = 50.0
        far = (slice(300, None), slice(300, None))      # 左上の隅から 300px 以上離れた範囲
        edge = D.DEFRINGE_STAGE.edge_reference
        for label, gpu in (("cpu", False), ("gpu", True)):
            # 4000 万画素の積分画像 (SAT) は 1 画素の変化で全体の丸めが動くので、軸上色収差は両方で丸め (1e-5) まで許す
            tol_axial = _GPU_ROUNDING
            with self.subTest(backend=label):
                w = _wrapper(gpu)
                a0 = _quiet(w.ca_axial_cleanup, img, reference_level=level, **_AXIAL)
                a1 = _quiet(w.ca_axial_cleanup, bright, reference_level=level, **_AXIAL)
                self.assertEqual(_changed(a0[far], a1[far], tol_axial), 0)
                d0 = _quiet(w.defringe, img, reference_level=level, edge_reference=edge, **_DEFRINGE)
                d1 = _quiet(w.defringe, bright, reference_level=level, edge_reference=edge, **_DEFRINGE)
                self.assertEqual(_changed(d0[far], d1[far]), 0)
                # 基準なしでは変わる (問題の再現)
                b0 = _quiet(w.defringe, img, **_DEFRINGE)
                b1 = _quiet(w.defringe, bright, **_DEFRINGE)
                self.assertGreater(_changed(b0[far], b1[far], _VISIBLE_CHANGE), 0)

    def test_夜景で基準を渡すと光源のまわりの紫の縁が減る(self):
        """_DSF5550 (花火)。光源のまわりの輪で、紫の縁の量が入力より 25% 以上減る。
        さらに、同じ画像を暗くした版 (画面全体の最大の G が 0.5 で scene_highlight_gate が 0 になる) でも、
        基準ありは基準なしと同じかそれ以上に紫の縁を減らす。切り抜きと数値を tests/results/chroma_reference/ に残す。"""
        img, level, _, _, _ = self._signal("_DSF5550.RAF")
        edge = D.DEFRINGE_STAGE.edge_reference
        w = _wrapper(True)

        def stages(x, ref):
            if ref:
                a = _quiet(w.ca_axial_cleanup, x, reference_level=level, **_AXIAL)
                return a, _quiet(w.defringe, a, reference_level=level, edge_reference=edge, **_DEFRINGE)
            a = _quiet(w.ca_axial_cleanup, x, **_AXIAL)
            return a, _quiet(w.defringe, a, **_DEFRINGE)

        ring = _ring_around_lights(img, 0.5)
        self.assertGreater(int(ring.sum()), 100000)
        before = purple_excess(img, ring)
        a_ref, d_ref = stages(img, True)
        a_def, d_def = stages(img, False)
        after_ref = purple_excess(d_ref, ring)
        after_def = purple_excess(d_def, ring)
        self.assertGreater(_changed(d_ref, a_ref), 10000, "デフリンジが光源のまわりに効いていない")
        self.assertLessEqual(after_ref[0], 0.75 * before[0], f"紫の縁の減りが足りない: {before} -> {after_ref}")

        dim = (img * np.float32(0.5)).astype(np.float32)
        self.assertLess(float(dim[..., 1].max()), 0.55)     # 旧方式では scene_highlight_gate = 0
        ring_dim = _ring_around_lights(dim, 0.25)
        dim_before = purple_excess(dim, ring_dim)
        da_ref, dd_ref = stages(dim, True)
        da_def, dd_def = stages(dim, False)
        dim_ref = purple_excess(dd_ref, ring_dim)
        dim_def = purple_excess(dd_def, ring_dim)
        self.assertLessEqual(dim_ref[0], dim_def[0] * 1.0 + 1e-6, f"暗い版: 基準ありのほうが紫が多い {dim_ref} vs {dim_def}")
        self.assertGreaterEqual(_changed(dd_ref, da_ref), _changed(dd_def, da_def))

        self._save_crops(img, a_ref, d_ref, d_def, ring)
        RESULTS.mkdir(parents=True, exist_ok=True)
        with open(RESULTS / "night_metrics.txt", "w", encoding="utf-8") as f:
            f.write(f"saturation reference (level): {level:.6f}  edge_reference: {edge}\n")
            f.write(f"ring pixels: {int(ring.sum())}\n")
            f.write(f"purple excess (sum, count>0.02) input:           {before}\n")
            f.write(f"purple excess after defringe, default:           {after_def}\n")
            f.write(f"purple excess after defringe, with references:   {after_ref}\n")
            f.write(f"dim x0.5 (max G {float(dim[..., 1].max()):.3f}): input {dim_before}  default {dim_def}  refs {dim_ref}\n")
            f.write(f"dim changed px: default {_changed(dd_def, da_def)}  refs {_changed(dd_ref, da_ref)}\n")

    @staticmethod
    def _save_crops(img, axial, with_ref, default, ring, count=4, half=96, zoom=3):
        """リング内の紫が多い場所を選び、入力 | 基準なし | 基準あり を横に並べた画像を保存する (表示用に 1/2.2 乗)。"""
        from PIL import Image
        from scipy import ndimage as ndi
        excess = np.maximum(0, np.minimum(img[..., 0], img[..., 2]) - img[..., 1]) * ring
        score = ndi.uniform_filter(excess, size=2 * half // 2)
        h, w = excess.shape
        score[:half, :] = score[-half:, :] = 0
        score[:, :half] = score[:, -half:] = 0
        RESULTS.mkdir(parents=True, exist_ok=True)
        for k in range(count):
            y, x = np.unravel_index(int(np.argmax(score)), score.shape)
            score[max(0, y - half): y + half, max(0, x - half): x + half] = 0
            tiles = []
            for im in (axial, default, with_ref):
                c = np.clip(im[y - half: y + half, x - half: x + half], 0, 1) ** (1 / 2.2)
                tiles.append(Image.fromarray((c * 255 + 0.5).astype(np.uint8)).resize((2 * half * zoom,) * 2, Image.NEAREST))
            sheet = Image.new("RGB", (len(tiles) * 2 * half * zoom + 8 * (len(tiles) - 1), 2 * half * zoom), (255, 255, 255))
            for i, t in enumerate(tiles):
                sheet.paste(t, (i * (2 * half * zoom + 8), 0))
            sheet.save(RESULTS / f"night_crop_{k + 1}_y{y}_x{x}.png")

    def test_飽和値の基準が実際の飽和領域のハイライト段通過後の値に近い(self):
        """PV2 が渡す reference_level は、実際に飽和した領域 (ハイライトのマスクが濃く、飽和の平らな部分に
        ある画素) がハイライト段を通った後の G の中央値に対して、0〜15% 高い (飽和値は 1 / threshold が
        おおよその値なので、少し高く出る)。画像の最大値ではない。"""
        for name in ("_DSF6101.RAF", "_DSF6694.RAF"):
            with self.subTest(image=name):
                after, level, threshold, mask, before = self._signal(name)
                g = before[..., 1]
                sel = mask > 0.9
                plateau = np.percentile(g[sel], 99.5)
                clipped = sel & (g >= 0.98 * plateau)
                self.assertGreater(int(clipped.sum()), 1000)
                actual = float(np.median(after[..., 1][clipped]))
                self.assertGreaterEqual(level, actual)
                self.assertLessEqual(level, 1.15 * actual, f"level {level} vs 実際 {actual}")


if __name__ == "__main__":
    unittest.main()
