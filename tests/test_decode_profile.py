"""設計書 docs/decode-pv2-design.md §3.3 / §4.1 / §5.3 のゴールテスト (段階2)。

速いテスト (常に実行):
  - PV1 の postprocess 引数が、v0.11.13 の基準を作ったときの引数 (凍結コピー) と同じ
  - PV2 は PV1 と決まった 6 つのキーだけが違う
  - 軸上色収差・デフリンジの定数が、libraw_enhanced の postprocess の既定値と同じ
  - 未知の処理 id は例外、設定にキーが無ければ PV1

重いテスト (SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ。実写の RAF と基準データが必要):
  - PV1 の decode 結果が基準の SHA-256 と一致 (デフォルトの絵が変わっていない)
  - PV2 のプロファイル段が、デコーダーの方式3 ProPhoto 出力と一致し、ハイライト段の前は飽和まで残る
"""
import hashlib
import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _decode_baseline_helper as H
import config
from cores import decode_profile as D
from test_decode_pv2_library import _load_baseline_entries, _SKY_CLIP, _BACKLIGHT, _XPRO2


class _FakeLre:
    """enum の解決だけを確かめるための偽 lre。属性は 'クラス名.値名' の文字列を返す。"""
    class _NS:
        def __init__(self, cls):
            self._cls = cls

        def __getattr__(self, name):
            return f"{self._cls}.{name}"

    ColorSpace = _NS("ColorSpace")
    DemosaicAlgorithm = _NS("DemosaicAlgorithm")


class ProfileDefinitionTest(unittest.TestCase):
    def test_pv1_kwargs_equal_the_frozen_baseline_kwargs(self):
        """PV1 = v0.11.13 の基準を作ったときの引数 (preprocess=False)。"""
        got = D.postprocess_kwargs(D.get_profile(D.PV1), _FakeLre)
        base = H._resolve_kwargs(H.variant_definitions()["pv1"], _FakeLre)
        self.assertEqual(got, base)

    def test_pv2_differs_from_pv1_only_in_the_decoder_behaviours_it_changes(self):
        """PV2 がデコーダーの挙動を変えるのは、この6つだけ。倍率色収差の推定は PV1 と同じ信号を使うので指定は要らない。"""
        pv1 = D.postprocess_kwargs(D.get_profile(D.PV1), _FakeLre)
        pv2 = D.postprocess_kwargs(D.get_profile(D.PV2), _FakeLre)
        changed = {k for k in set(pv1) | set(pv2) if pv1.get(k) != pv2.get(k)}
        self.assertEqual(changed, {"output_color", "highlight_mode",
                                   "return_highlight_mask", "axial_ca_correction",
                                   "defringe", "defringe_green"})
        self.assertEqual(pv2["output_color"], "ColorSpace.Raw")
        self.assertEqual(pv2["highlight_mode"], 3)
        self.assertIs(pv2["return_highlight_mask"], True)
        # 倍率色収差は PV1 と同じくデコーダーで掛ける。軸上色収差とデフリンジは掛けない。
        self.assertIs(pv2["lateral_ca_correction"], True)
        self.assertIs(pv2["axial_ca_correction"], False)
        self.assertIs(pv2["defringe"], False)
        self.assertIs(pv2["defringe_green"], False)

    def test_chroma_stage_flag(self):
        self.assertFalse(D.get_profile(D.PV1).chroma_stages)
        self.assertTrue(D.get_profile(D.PV2).chroma_stages)

    def test_chroma_stage_constants_equal_the_decoders_in_decode_values(self):
        """PV2 が ShadeWave 側で掛ける軸上色収差・デフリンジの値は、PV1 がデコード中に使う値と同じ。"""
        import inspect
        import libraw_enhanced as lre
        sig = inspect.signature(lre.RawImage.postprocess).parameters
        a, d = D.AXIAL_CA_STAGE, D.DEFRINGE_STAGE
        self.assertEqual(a.radius, sig["axial_ca_radius"].default)
        self.assertEqual(a.epsilon, sig["axial_ca_epsilon"].default)
        self.assertEqual(a.strength, sig["axial_ca_strength"].default)
        self.assertEqual(d.radius, sig["defringe_radius"].default)
        self.assertEqual(d.strength, sig["defringe_strength"].default)
        self.assertEqual(d.green_strength, sig["defringe_green_strength"].default)
        # defringe_green は PV1 の指定値と同じ (postprocess の既定は False なので既定とは比べない)
        pv1 = D.postprocess_kwargs(D.get_profile(D.PV1), _FakeLre)
        self.assertEqual(d.defringe_green, pv1["defringe_green"])
        # しきい値2つは postprocess の引数に無い。単体 API の既定値 (= C++ の既定値) と同じ
        sa = inspect.signature(lre.RawImage.defringe).parameters
        self.assertEqual(d.edge_threshold, sa["edge_threshold"].default)
        self.assertEqual(d.chroma_threshold, sa["chroma_threshold"].default)

    def test_unknown_process_id_raises(self):
        with self.assertRaises(ValueError):
            D.get_profile("pv9")

    def test_profile_from_config(self):
        old = config._config
        try:
            config._config = {}
            self.assertEqual(D.profile_from_config().id, D.PV1)   # キーが無い → 既定
            config._config = {"decode_process": "pv2"}
            self.assertEqual(D.profile_from_config().id, D.PV2)
            config._config = {"decode_process": "bogus"}
            with self.assertRaises(ValueError):                    # 不正な値は黙って選ばない
                D.profile_from_config()
        finally:
            config._config = old

    def test_profile_stage_is_a_single_unclipped_affine_map(self):
        rng = np.random.default_rng(0)
        img = (rng.random((5, 7, 3), dtype=np.float32) * 3.0 - 0.5).astype(np.float32)  # 負値と HDR を含む
        m = rng.random((3, 4)).astype(np.float32)
        out = D.apply_profile_stage(img, m)
        self.assertEqual(out.dtype, np.float32)
        self.assertLess(out.min(), 0.0)
        self.assertGreater(out.max(), 1.0)
        expect = img.astype(np.float64) @ m[:, :3].astype(np.float64).T + m[:, 3]
        np.testing.assert_allclose(out, expect, rtol=1e-5, atol=1e-6)


@unittest.skipUnless(os.environ.get("SHADEWAVE_RUN_DECODE_BASELINE") == "1",
                     "重いので SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ実行する")
class DecodeRealImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = _load_baseline_entries()
        if cls.entries is None:
            raise unittest.SkipTest("基準データまたは対象の RAF が無い")
        import libraw_enhanced as lre
        cls.lre = lre

    def _path(self, name):
        return H.photo_root() / self.entries[name]["path"]

    def _baseline_sha(self, name, variant):
        return self.entries[name]["variants"][variant]["sha256"]

    def test_pv1_decode_matches_baseline_sha256(self):
        for name in (_SKY_CLIP, _BACKLIGHT, _XPRO2):
            with self.subTest(name), H.suppress_native_output():
                with self.lre.imread(str(self._path(name))) as raw:
                    img = np.ascontiguousarray(D.decode(raw, D.get_profile(D.PV1)))
                self.assertEqual(hashlib.sha256(img.tobytes()).hexdigest(), self._baseline_sha(name, "pv1"))

    def test_pv2_profile_stage_matches_decoder_prophoto_and_signal_is_unclipped(self):
        for name in (_SKY_CLIP, _BACKLIGHT, _XPRO2):
            with self.subTest(name), H.suppress_native_output():
                kw = D.postprocess_kwargs(D.get_profile(D.PV2), self.lre)
                with self.lre.imread(str(self._path(name))) as raw:
                    cam = np.ascontiguousarray(raw.postprocess(**kw))
                    matrix = raw.color_matrix_prophoto
                    ours = D.apply_profile_stage(cam, matrix)
                    # デコーダー自身が方式3 で ProPhoto まで仕上げた出力 (別デコード)。
                    # 色空間以外は PV2 と同じ引数 (倍率色収差の推定元も同じ)。
                    kw3 = D.postprocess_kwargs(D.get_profile(D.PV2), self.lre)
                    kw3["output_color"] = self.lre.ColorSpace.ProPhotoRGB
                with self.lre.imread(str(self._path(name))) as raw3:
                    ref = np.ascontiguousarray(raw3.postprocess(**kw3))
                # §5.3: 行列を ShadeWave 側で掛けた結果 = デコーダーの出力 (float32 の丸め以内)
                scale = np.abs(ref).max()
                np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-5 * scale)
                # 信号はハイライト段の前に圧縮・クリップされていない (センサー飽和まで残る)
                base_max = max(self.entries[name]["variants"]["rebuild_prophoto"]["stats"]["max"])
                self.assertGreaterEqual(float(ours.max()), 0.98 * base_max)


if __name__ == "__main__":
    unittest.main()
