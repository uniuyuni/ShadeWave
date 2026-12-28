"""RAW デコード処理 (cores/decode_profile.py、PV3) のゴールテスト。

速いテスト (常に実行):
  - postprocess の引数が固定値のとおり
  - デフリンジの定数が、libraw_enhanced の postprocess の既定値と同じ
  - ShadeWave 側でハイライト段を掛けず、色収差段の基準は方式3の飽和値
  - 古い libraw_enhanced では止まる
  - 古い config.json (decode_process が残っている) でも起動でき、引数は変わらない
  - プロファイル段はクリップしない行列積1回

重いテスト (SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ。実写の RAF と基準データが必要):
  - プロファイル段が、デコーダーの ProPhoto 出力と一致し、信号は飽和まで残る
  - 単体のデフリンジが、デコード中の処理とビット単位で一致し、基準も同じ
  - V10L のハイライト復元が実際に使われる
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _decode_baseline_helper as H
import config
from cores import decode_profile as D

# 基準データの画像から使う3枚 (パスの末尾で選ぶ)
_SKY_CLIP = "_DSF6101.RAF"     # 空の白飛び
_BACKLIGHT = "_DSF6694.RAF"    # 逆光
_XPRO2 = "_DSF0053.RAF"        # X-Pro2
_TARGETS = (_SKY_CLIP, _BACKLIGHT, _XPRO2)


class _FakeLre:
    """enum の解決だけを確かめるための偽 lre。属性は 'クラス名.値名' の文字列を返す。"""
    class _NS:
        def __init__(self, cls):
            self._cls = cls

        def __getattr__(self, name):
            return f"{self._cls}.{name}"

    ColorSpace = _NS("ColorSpace")
    DemosaicAlgorithm = _NS("DemosaicAlgorithm")


_EXPECTED_KWARGS = {
    "demosaic_algorithm": "DemosaicAlgorithm.AMaZE",
    "output_color": "ColorSpace.Raw",
    "output_bps": 32,
    "use_camera_wb": True,
    "gamma": (1.0, 1.0),
    "half_size": False,
    "highlight_mode": 3,
    "lateral_ca_correction": True,
    "axial_ca_correction": False,
    "defringe": False,
    "defringe_green": False,
    "use_gpu_acceleration": True,
    "preprocess": False,
}


class _FakeRaw:
    """decode が呼ぶものだけを持つ (ハイライト段の処理を呼べば AttributeError で失敗する)。"""
    # 単位行列でない値にして、decode が色の行列を渡し忘れたら分かるようにする
    color_matrix_prophoto = np.array([[2, 0, 0, 0.5], [0, 3, 0, 0], [0, 0, 4, 0]], np.float32)

    def __init__(self):
        self.levels = []
        self.matrices = []

    def postprocess(self, **kwargs):
        return np.ones((2, 2, 3), np.float32)

    def highlight_stage_saturation_level(self, mode):
        return {3: 1.25}.get(mode, -1.0)

    def defringe(self, img, reference_level, color_matrix=None, **kwargs):
        self.levels.append(reference_level)
        self.matrices.append(color_matrix)
        if color_matrix is None:
            return img
        return img @ color_matrix[:, :3].T + color_matrix[:, 3]


class ProfileDefinitionTest(unittest.TestCase):
    def test_postprocess_kwargs_are_frozen(self):
        self.assertEqual(D.postprocess_kwargs(_FakeLre), _EXPECTED_KWARGS)
        self.assertEqual(D.postprocess_kwargs(_FakeLre, preprocess=True), {**_EXPECTED_KWARGS, "preprocess": True})

    def test_chroma_stage_constants_equal_the_decoders_in_decode_values(self):
        """ShadeWave 側で掛けるデフリンジの値は、デコーダーがデコード中に使う値と同じ。"""
        import inspect
        import libraw_enhanced as lre
        sig = inspect.signature(lre.RawImage.postprocess).parameters
        d = D.DEFRINGE_STAGE
        self.assertEqual(d.radius, sig["defringe_radius"].default)
        self.assertEqual(d.strength, sig["defringe_strength"].default)
        self.assertEqual(d.green_strength, sig["defringe_green_strength"].default)
        # 緑の縁も掛ける (postprocess の既定は False なので既定とは比べない)
        self.assertTrue(d.defringe_green)
        # しきい値2つは postprocess の引数に無い。単体 API の既定値 (= C++ の既定値) と同じ
        sa = inspect.signature(lre.RawImage.defringe).parameters
        self.assertEqual(d.edge_threshold, sa["edge_threshold"].default)
        self.assertEqual(d.chroma_threshold, sa["chroma_threshold"].default)

    def test_decode_applies_no_highlight_stage_and_uses_the_mode3_reference(self):
        import libraw_enhanced as lre
        raw = _FakeRaw()
        with patch.object(lre, "__version__", "0.19.0"):
            out = D.decode(raw)
        np.testing.assert_array_equal(out, np.full((2, 2, 3), (2.5, 3.0, 4.0), np.float32))
        self.assertEqual(raw.levels, [1.25])
        self.assertEqual(1, len(raw.matrices))
        np.testing.assert_array_equal(raw.matrices[0], raw.color_matrix_prophoto)

    def test_unrepaired_pixels_keeps_the_area_around_each_repair_inside_the_output(self):
        raw = _FakeRaw()
        self.assertIsNone(D.unrepaired_pixels(SimpleNamespace(unrepaired_patches=None), 100, 100))
        rgb = np.zeros((2, 49, 49, 3), np.float32)
        rgb[0, 24, 24] = 1.0
        # 1 枚目は画像の内側の修復点、2 枚目は出力の範囲 (100, 80) の外の修復点
        raw.unrepaired_patches = {"rgb": rgb, "origins": [[26, 36], [26, 51]], "pixels": [[50, 60], [50, 95]]}
        pixels = D.unrepaired_pixels(raw, 100, 80)
        self.assertEqual(pixels.shape, (25 * 25, 1, 3))
        np.testing.assert_array_equal(pixels[12 * 25 + 12, 0], (2.5, 3.0, 4.0))  # decode と同じ行列を通す
        np.testing.assert_array_equal(rgb[0, 24, 24], 1.0)  # 切り出しは書き換えない
        self.assertEqual(D.unrepaired_pixels(raw, 40, 80).shape, (2 * 25, 1, 3))  # 出力の下端で切る

    def test_old_libraw_enhanced_is_rejected_before_decoding(self):
        import libraw_enhanced as lre
        raw = MagicMock()
        with patch.object(lre, "__version__", "0.18.0"):
            with self.assertRaisesRegex(RuntimeError, "0.19.0"):
                D.decode(raw)
        raw.postprocess.assert_not_called()

    def test_old_config_json_with_decode_process_still_starts(self):
        saved = (config._config, config._main_widget, config._preview_texture_size)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "config.json")
                for value in ("pv1", "pv2"):
                    with open(path, "w") as f:
                        json.dump({"decode_process": value}, f)
                    with patch.object(config.paths, "config_path", return_value=path):
                        config.init_config(MagicMock())
                        config.load_config()
                    self.assertEqual(D.postprocess_kwargs(_FakeLre), _EXPECTED_KWARGS)
        finally:
            config._config, config._main_widget, config._preview_texture_size = saved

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

    def test_profile_stage_inplace_is_bit_identical_across_chunks(self):
        rng = np.random.default_rng(1)
        img = rng.random((600, 41, 3), dtype=np.float32) * 3.0 - 0.5   # 256 行の区切りを超える
        m = rng.random((3, 4)).astype(np.float32)
        expect = np.matmul(img, m[:, :3].T)
        expect += m[:, 3]
        np.testing.assert_array_equal(D.apply_profile_stage(img, m), expect)
        buf = img.copy()
        out = D.apply_profile_stage(buf, m, inplace=True)
        self.assertIs(out, buf)
        np.testing.assert_array_equal(out, expect)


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

    def test_profile_stage_matches_decoder_prophoto_and_signal_is_unclipped(self):
        for name in _TARGETS:
            with self.subTest(name), H.suppress_native_output():
                kw = D.postprocess_kwargs(self.lre)
                with self.lre.imread(str(self._path(name))) as raw:
                    cam = np.ascontiguousarray(raw.postprocess(**kw))
                    ours = D.apply_profile_stage(cam, raw.color_matrix_prophoto)
                # デコーダー自身が ProPhoto まで仕上げた出力 (別デコード)。色空間以外は同じ引数。
                kw["output_color"] = self.lre.ColorSpace.ProPhotoRGB
                with self.lre.imread(str(self._path(name))) as raw3:
                    ref = np.ascontiguousarray(raw3.postprocess(**kw))
                scale = np.abs(ref).max()
                np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-5 * scale)
                # 信号は圧縮・クリップされていない (センサー飽和まで残る)
                base_max = max(self.entries[name]["variants"]["app"]["stats"]["max"])
                self.assertGreaterEqual(float(ours.max()), 0.98 * base_max)

    def test_standalone_chroma_stages_match_the_in_decode_ones(self):
        """デフリンジを切ってデコードした結果に apply_chroma_stages を掛けると、
        デフリンジを入れてデコードした結果とビット単位で一致し、固定の基準もデコーダーが使った値と同じ。"""
        for name in _TARGETS:
            with self.subTest(image=name):
                off_kw = D.postprocess_kwargs(self.lre)
                on_kw = {**off_kw, "defringe": True, "defringe_green": True}
                with H.suppress_native_output():
                    with self.lre.imread(str(self._path(name))) as raw:
                        on = np.ascontiguousarray(raw.postprocess(**on_kw))
                        in_decode = raw.chroma_reference_level
                    with self.lre.imread(str(self._path(name))) as raw:
                        off = np.ascontiguousarray(raw.postprocess(**off_kw))
                        self.assertIsNone(raw.chroma_reference_level)
                        level = D.sensor_saturation_level(raw)
                        ours = D.apply_chroma_stages(raw, off)
                self.assertEqual(np.float32(in_decode), np.float32(level))
                if not np.array_equal(ours, on):
                    diff = np.abs(ours.astype(np.float64) - on.astype(np.float64))
                    self.fail(f"一致しない: 最大差 {diff.max():.6g}, "
                              f"異なる画素 {int((diff.max(axis=-1) > 0).sum())} / {on.shape[0] * on.shape[1]}")

    def test_v10l_highlight_recovery_is_used(self):
        """libraw_enhanced が V10L を使ったことを、C++ の出力で確かめる (黙って旧復元に落ちると見落とす)。"""
        code = ("import sys; sys.path.insert(0, sys.argv[2]); import libraw_enhanced as lre; "
                "from cores import decode_profile as D; "
                "D.decode(lre.imread(sys.argv[1]))")
        env = {k: v for k, v in os.environ.items() if k != "LIBRAW_ENHANCED_V10L"}
        r = subprocess.run([sys.executable, "-c", code, str(self._path(_SKY_CLIP)), str(ROOT)],
                           capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("[v10l] V10L highlight recovery enabled", r.stdout)
        # GPU→CPU の切り替えも "falling back" を出すので、V10L のものだけを見る
        self.assertNotIn("[v10l] falling back", r.stdout)


if __name__ == "__main__":
    unittest.main()
