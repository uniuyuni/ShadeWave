"""設計書 docs/decode-pv2-design.md §3.1 / §5.3 のゴールテスト (libraw_enhanced 側の追加分)。

段階1で libraw_enhanced に足した次の機能が、PV2 の前提どおりに働くことを確かめる。

- 倍率色収差の補正場が、ハイライト方式 3 (PV2) でも 5 (PV1) でも同じになること (同じ信号から推定する)、
  付帯情報 (ハイライトのマスク・位置ずれの場)・カメラ→ProPhoto 行列の取得
- マスク付きマイクロコントラスト

どれも「こうなっていれば OK」という結果で判定する。基準データ (tests/fixtures/local/decode_baseline.json)
を使うので、実写の RAF が必要。デコードを何度もするため、環境変数
SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ走る。
"""
import json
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

# 基準データの画像から使う3枚 (パスの末尾で選ぶ)
_SKY_CLIP = "_DSF6101.RAF"     # 空の白飛び
_BACKLIGHT = "_DSF6694.RAF"    # 逆光
_XPRO2 = "_DSF0053.RAF"        # X-Pro2
_TARGETS = (_SKY_CLIP, _BACKLIGHT, _XPRO2)


def _load_baseline_entries():
    """基準データから対象3枚の (パス, 基準記録) を返す。足りなければ None。"""
    if not H.DEFAULT_BASELINE.is_file():
        return None
    with open(H.DEFAULT_BASELINE, encoding="utf-8") as f:
        baseline = json.load(f)
    found = {}
    for im in baseline["images"]:
        for name in _TARGETS:
            if im["path"].endswith("/" + name):
                found[name] = im
    if set(found) != set(_TARGETS):
        return None
    root = H.photo_root()
    if any(not (root / im["path"]).is_file() for im in found.values()):
        return None
    return found


@unittest.skipUnless(os.environ.get("SHADEWAVE_RUN_DECODE_BASELINE") == "1",
                     "重いので SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ実行する")
class DecodePv2LibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = _load_baseline_entries()
        if cls.entries is None:
            raise unittest.SkipTest("基準データまたは対象の RAF が無い")
        import libraw_enhanced as lre
        cls.lre = lre
        cls.defs = H.variant_definitions()
        cls._cache = {}

    # ---- 補助 -------------------------------------------------------------
    def _path(self, name):
        return H.photo_root() / self.entries[name]["path"]

    def _kwargs(self, variant="pv1", **over):
        kwargs = H._resolve_kwargs(self.defs[variant], self.lre)
        kwargs.update(over)
        return kwargs

    def _decode(self, name, **over):
        """新しく開いて1回デコードし、(出力, 付帯情報の辞書) を返す。"""
        kwargs = self._kwargs(**over)
        with H.suppress_native_output():
            with self.lre.imread(str(self._path(name))) as raw:
                img = raw.postprocess(**kwargs)
                extras = {
                    "lateral_ca_field": raw.lateral_ca_field,
                    "highlight_mask": raw.highlight_mask,
                    "color_matrix_prophoto": raw.color_matrix_prophoto,
                }
                return np.ascontiguousarray(img), extras

    def _pv1(self, name):
        key = ("pv1", name)
        if key not in self._cache:
            self._cache[key] = self._decode(name)
        return self._cache[key]

    def _pv2(self, name):
        """PV1 と同じ引数で、ハイライト再構築まで。"""
        key = ("pv2", name)
        if key not in self._cache:
            self._cache[key] = self._decode(name, highlight_mode=3)
        return self._cache[key]

    # ---- テスト -----------------------------------------------------------
    def test_倍率色収差を切った出力は基準とビット単位で一致する(self):
        """倍率色収差の推定を入れ替えても、それ以外の処理は変わらない。補正を切った2つの変種が基準と一致する。"""
        import hashlib
        for name in _TARGETS:
            for variant in ("pv1_no_lateral", "rebuild_raw_no_lateral"):
                recorded = self.entries[name]["variants"].get(variant)
                if recorded is None:
                    continue    # 古い基準にはまだ無い
                with self.subTest(image=name, variant=variant):
                    with H.suppress_native_output():
                        with self.lre.imread(str(self._path(name))) as raw:
                            img = np.ascontiguousarray(raw.postprocess(**self._kwargs(variant)))
                    self.assertEqual(hashlib.sha256(img.tobytes()).hexdigest(), recorded["sha256"])

    def test_PV2_の位置ずれは_PV1_と同じ(self):
        """PV1 (highlight_mode=5) も PV2 (highlight_mode=3) も、ハイライトのトーンマップの前の同じ信号から推定するので、
        位置ずれの場 (状態と診断値を含む) がビット単位で同じになる。"""
        for name in _TARGETS:
            with self.subTest(image=name):
                _, ex1 = self._pv1(name)
                _, ex2 = self._pv2(name)
                f1, f2 = ex1["lateral_ca_field"], ex2["lateral_ca_field"]
                self.assertIsNotNone(f1)
                self.assertIsNotNone(f2)
                self.assertEqual((f1["map_w"], f1["map_h"]), (f2["map_w"], f2["map_h"]))
                self.assertEqual(f1["clamp_shift"], f2["clamp_shift"])
                self.assertEqual(f1["status"], f2["status"])
                for key in ("dx_r", "dy_r", "dx_b", "dy_b"):
                    self.assertTrue(np.array_equal(f1[key], f2[key]),
                                    f"{key} が PV1 と一致しない "
                                    f"(最大差 {np.abs(f1[key] - f2[key]).max():.3g})")

    def test_PV2_の信号はハイライトが圧縮されていない(self):
        """PV2 の出力の最大値は、圧縮なし (方式3) の最大値に近く、PV1 の最大値より明らかに高い。"""
        for name in _TARGETS:
            with self.subTest(image=name):
                img2, _ = self._pv2(name)
                img1, _ = self._pv1(name)
                variants = self.entries[name]["variants"]
                uncompressed_max = max(variants["rebuild_prophoto"]["stats"]["max"])
                pv1_max = float(img1.max())
                pv2_max = float(img2.max())
                self.assertGreaterEqual(pv2_max, 0.98 * uncompressed_max,
                                        f"PV2 max {pv2_max:.4f} / 圧縮なし max {uncompressed_max:.4f}")
                self.assertGreater(pv2_max, 1.05 * pv1_max,
                                   f"PV2 max {pv2_max:.4f} / PV1 max {pv1_max:.4f}")

    def test_後からかけたハイライト段がデコード中と完全に一致する(self):
        """方式3の出力にトーンマップ→マスク付きマイクロコントラストを後から掛けた結果が、
        方式5のデコード結果とビット単位で一致する (PV2 の前提)。"""
        flags = dict(lateral_ca_correction=False, axial_ca_correction=False,
                     defringe=False, defringe_green=False,
                     output_color=self.lre.ColorSpace.Raw)
        for name in _TARGETS:
            with self.subTest(image=name):
                kwargs_a = self._kwargs(highlight_mode=3, return_highlight_mask=True, **flags)
                with H.suppress_native_output():
                    with self.lre.imread(str(self._path(name))) as raw:
                        a = np.ascontiguousarray(raw.postprocess(**kwargs_a))
                        mask = raw.highlight_mask
                        self.assertIsNotNone(mask)
                        self.assertEqual(mask.shape, a.shape[:2])
                        t = raw.detail_preserving_tonemap(a)
                        b = raw.enhance_micro_contrast(
                            t, threshold=raw.get_threshold() + 0.3, strength=8.0,
                            target_contrast=0.04, mask=mask)
                c, _ = self._decode(name, highlight_mode=5, **flags)
                if not np.array_equal(b, c):
                    diff = np.abs(b.astype(np.float64) - c.astype(np.float64))
                    self.fail(f"一致しない: 最大差 {diff.max():.6g}, "
                              f"異なる画素 {int((diff.max(axis=-1) > 0).sum())} / {c.shape[0] * c.shape[1]}")

    def test_単体の軸上色収差とデフリンジがデコード中の処理とビット単位で一致する(self):
        """軸上色収差・デフリンジを切ってデコードした結果に、単体 API (ca_axial_cleanup → defringe) を
        デコード中と同じ値・同じ固定の基準 (デコーダーが使った reference_level = raw.chroma_reference_level、
        輪郭の基準 = ShadeWave の DefringeStage.edge_reference) で掛けた結果が、両方を入れてデコードした結果と
        完全に一致する。(PV2 は ShadeWave 側でこの2つを掛ける。PV1 と同じ結果になる前提。輪郭の定数が
        C++ と Python で同じことの確認も兼ねる)"""
        from cores import decode_profile as D
        base = dict(highlight_mode=5, output_color=self.lre.ColorSpace.Raw,
                    lateral_ca_correction=True)
        for name in _TARGETS:
            with self.subTest(image=name):
                with H.suppress_native_output():
                    with self.lre.imread(str(self._path(name))) as raw:
                        off = np.ascontiguousarray(raw.postprocess(**self._kwargs(
                            axial_ca_correction=False, defringe=False, defringe_green=False,
                            **base)))
                        self.assertIsNone(raw.chroma_reference_level)
                    with self.lre.imread(str(self._path(name))) as raw:
                        on = np.ascontiguousarray(raw.postprocess(**self._kwargs(
                            axial_ca_correction=True, defringe=True, defringe_green=True, **base)))
                        level = raw.chroma_reference_level
                        self.assertGreater(level, 0.0)
                        step = raw.ca_axial_cleanup(off, radius=6, epsilon=1e-4, strength=0.3,
                                                    reference_level=level)
                        ours = raw.defringe(step, radius=10.0, strength=10.0, defringe_green=True,
                                            edge_threshold=0.1, chroma_threshold=0.15,
                                            green_strength=0.3, reference_level=level,
                                            edge_reference=D.DEFRINGE_STAGE.edge_reference)
                if not np.array_equal(ours, on):
                    diff = np.abs(ours.astype(np.float64) - on.astype(np.float64))
                    self.fail(f"一致しない: 最大差 {diff.max():.6g}, "
                              f"異なる画素 {int((diff.max(axis=-1) > 0).sum())} / {on.shape[0] * on.shape[1]}")

    def test_行列は_ProPhoto_出力と一致する(self):
        """color_matrix_prophoto を Raw 出力に掛けた結果が、ProPhoto 出力と相対 1e-5 以内で一致する。"""
        for name in _TARGETS:
            with self.subTest(image=name):
                raw_img, extras = self._decode(
                    name, highlight_mode=3, output_color=self.lre.ColorSpace.Raw)
                prophoto, _ = self._decode(
                    name, highlight_mode=3, output_color=self.lre.ColorSpace.ProPhotoRGB)
                m = np.asarray(extras["color_matrix_prophoto"], dtype=np.float32)
                self.assertEqual(m.shape, (3, 4))
                est = raw_img.astype(np.float32) @ m[:, :3].T + m[:, 3]
                err = np.abs(est - prophoto) / np.maximum(np.abs(prophoto), 1e-3)
                self.assertLessEqual(float(err.max()), 1e-5,
                                     f"相対誤差の最大 {float(err.max()):.3g}")


if __name__ == "__main__":
    unittest.main()
