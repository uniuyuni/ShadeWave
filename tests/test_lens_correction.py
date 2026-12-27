"""レンズ補正の実行エンジン (cores/lens_correction.py と effect_backends の Metal カーネル) のテスト。"""
import dataclasses
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lensfunpy

from cores import core
from cores import lens_correction
from effect_backends import lens_correction_adapter as backend
from effect_backends import lens_correction_reference as reference

W, H = 1201, 801
# 歪曲・倍率色収差・周辺減光の較正がそろっているレンズ
LENS = ("Fujifilm", "X-T5", "Fujifilm", "XF33mmF1.4 R LM WR")


def _modifier(focal=33.0, aperture=1.4, width=W, height=H, check=None):
    db = core._get_lensfun_db()
    cam = db.find_cameras(LENS[0], LENS[1], loose_search=True)[0]
    lens = db.find_lenses(cam, LENS[2], LENS[3])[0]
    mod = lensfunpy.Modifier(lens, cam.crop_factor, width, height)
    mod.initialize(focal, aperture, 100, pixel_format=np.float32)
    plan = lens_correction.build_plan(lensfunpy, lens, cam.crop_factor, width, height, focal, aperture, 100,
                                      check or mod, fisheye=False)
    return mod, plan


def _cubic_sample(img, coords):
    """参照: 倍精度の座標で INTER_CUBIC の重み (A = -0.75、外は 0)。coords は (N, 3, 2)。"""
    def weight(t):
        a = -0.75
        t = np.abs(t)
        return np.where(t <= 1, ((a + 2) * t - (a + 3)) * t * t + 1,
                        np.where(t < 2, ((a * t - 5 * a) * t + 8 * a) * t - 4 * a, 0.0))

    h, w = img.shape[:2]
    out = np.zeros(coords.shape[:2])
    for ch in range(3):
        px, py = coords[:, ch, 0], coords[:, ch, 1]
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        for j in range(-1, 3):
            for i in range(-1, 3):
                x, y = ix + i, iy + j
                inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                value = np.where(inside, img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1), ch], 0.0)
                out[:, ch] += weight(px - x) * weight(py - y) * value
    return out


class LensPlanTest(unittest.TestCase):
    """係数と式 (倍精度) が lensfun と合う。"""

    def test_coords_and_vignetting_match_lensfun(self):
        for aperture in (1.4, 5.6):
            with self.subTest(aperture=aperture):
                mod, plan = _modifier(aperture=aperture)
                self.assertIsNotNone(plan)
                self.assertEqual((True, True), (plan.has_vig, plan.tca_model != 0))
                xs = np.arange(W)
                for row in (0, H // 3, H - 1):
                    ref = mod.apply_subpixel_geometry_distortion(0, row, W, 1)[0]
                    self.assertLessEqual(float(np.abs(reference.source_coords(plan, xs, row) - ref).max()), 0.25)
                gain = np.ones((H, W, 3), np.float32)
                mod.apply_color_modification(gain)
                yy, xx = np.mgrid[0:H, 0:W]
                np.testing.assert_allclose(reference.vignetting_gain(plan, xx, yy), gain[..., 0], rtol=1e-3)

    def test_unexpected_lensfun_version_falls_back_with_one_warning(self):
        with patch.object(lens_correction, "_native", None), \
                patch.object(lensfunpy, "lensfun_version", (0, 3, 99, 0)), \
                self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(_modifier()[1])
            self.assertIsNone(_modifier()[1])
        self.assertEqual(1, len([line for line in logs.output if "想定外" in line]))

    def test_mismatched_coefficients_are_rejected(self):
        # 寸法の違う modifier と照合させる (係数の取り違えと同じ扱いになる)
        other = _modifier(width=W * 2, height=H * 2)[0]
        with self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(_modifier(check=other)[1])
        self.assertIn("結果と合わない", logs.output[0])

    def test_a_lens_missing_from_the_native_db_is_logged_as_such(self):
        lib = lens_correction._load_native(lensfunpy)[0]
        with patch.object(lens_correction, "_native", (lib, [])), self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(_modifier()[1])
        self.assertIn("レンズが無い", logs.output[0])

    def test_a_database_load_error_makes_the_native_library_unavailable(self):
        lib = MagicMock()
        lib.lf_db_load_file.return_value = -2       # -ENOENT
        with patch.object(lens_correction, "_native", None), \
                patch.object(lens_correction.C, "CDLL", return_value=lib), \
                self.assertLogs(level="WARNING") as logs:
            self.assertFalse(lens_correction._load_native(lensfunpy))
        self.assertIn("lfError -2", logs.output[0])

    def test_no_coordinates_from_lensfun_accepts_only_an_identity_plan(self):
        modifier = MagicMock()
        modifier.apply_subpixel_geometry_distortion.return_value = None
        identity = reference.LensPlan(width=W, height=H, ns=0.001, cx=0.6, cy=0.4, scale=1.0, vig_r2_scale=0.3)
        self.assertEqual(0.0, lens_correction._mismatch(identity, modifier, None))
        for change in ({"scale": 1.1}, {"dist_model": reference.DIST_POLY3}, {"tca_model": reference.TCA_LINEAR}):
            with self.subTest(change):
                plan = dataclasses.replace(identity, **change)
                self.assertGreater(lens_correction._mismatch(plan, modifier, None), 1.0)

    def test_capability_matches_lensfun_without_building_full_fields(self):
        mod, plan = _modifier()
        image = np.ones((H, W, 3), np.float32)
        expected = core.get_lensfun_capability(mod, image)
        self.assertEqual((True, True, True), expected)
        self.assertEqual(expected, core.get_lensfun_capability(
            lens_correction.LensCorrection(mod, plan, fisheye=False), image))
        # lensfunpy の経路は 1 画素だけ問い合わせる (引数なしは全画面の座標を作る)
        spy = MagicMock()
        core.get_lensfun_capability(spy, image)
        spy.apply_subpixel_distortion.assert_called_once_with(0, 0, 1, 1)
        spy.apply_geometry_distortion.assert_called_once_with(0, 0, 1, 1)


class LensCorrectionFallbackTest(unittest.TestCase):
    def test_apply_flags_and_backend_arguments(self):
        # 倍率色収差の較正が無いレンズ (Metal は使わない)
        plan = reference.LensPlan(width=8, height=6, ns=0.1, cx=0.4, cy=0.3, scale=1.0, vig_r2_scale=0.3,
                                  has_vig=False)
        engine = lens_correction.LensCorrection(None, plan, fisheye=False)
        img = np.zeros((6, 8, 3), np.float32)
        with patch.object(backend, "apply", return_value="out") as metal:
            # 歪曲と一緒なら Subpixel のフラグは残るが、Metal には掛けないと伝える。周辺減光は無いので False
            self.assertEqual(("out", False, True, True), engine.apply(img, True, True, True))
            metal.assert_called_once_with(img, plan, vignetting=False, subpixel=False, geometry=True)
            metal.reset_mock()
            out, *flags = engine.apply(img, True, True, False)     # どれも掛からない
            self.assertEqual([False, False, False], flags)
            metal.assert_not_called()
        np.testing.assert_array_equal(out, img)
        self.assertFalse(np.shares_memory(out, img))

    def test_a_programming_error_in_the_metal_path_is_not_swallowed(self):
        plan = reference.LensPlan(width=8, height=6, ns=0.1, cx=0.4, cy=0.3, scale=1.0, vig_r2_scale=0.3)
        engine = lens_correction.LensCorrection(MagicMock(), plan, fisheye=False)
        with patch.object(backend, "apply", side_effect=TypeError("bug")), self.assertRaises(TypeError):
            core.modify_lensfun(engine, np.zeros((6, 8, 3), np.float32), False, False, True)
        self.assertFalse(engine.metal_failed)

    def test_a_metal_failure_falls_back_to_lensfunpy_and_is_not_retried(self):
        mod, plan = _modifier()
        engine = lens_correction.LensCorrection(mod, plan, fisheye=False)
        img = np.random.default_rng(3).random((H, W, 3), np.float32)
        expected, *expected_flags = core.modify_lensfun(mod, img, True, True, True)
        with patch.object(backend, "apply", side_effect=RuntimeError("metal")) as metal, \
                patch.object(backend, "metal_strict", return_value=False):
            for _ in range(2):
                out, *flags = core.modify_lensfun(engine, img, True, True, True)
                np.testing.assert_array_equal(out, expected)
                self.assertEqual(expected_flags, flags)
        self.assertEqual(1, metal.call_count)


@unittest.skipUnless(backend.native_enabled(), "Metal のレンズ補正がビルドされていない")
class LensCorrectionMetalTest(unittest.TestCase):
    def _sample_points(self):
        rng = np.random.default_rng(0)
        x = np.concatenate([rng.integers(0, W, 500), [0, W - 1, 0, W - 1]])
        y = np.concatenate([rng.integers(0, H, 500), [0, 0, H - 1, H - 1]])
        return x, y

    def test_coords_match_reference(self):
        """座標の傾斜を入力にするので、値の差がほぼそのまま位置の差 (px)。"""
        _, plan = _modifier()
        x, y = self._sample_points()
        coords = reference.source_coords(plan, x, y)
        for axis in (1, 0):
            ramp = np.arange(W if axis else H, dtype=np.float32)
            img = np.empty((H, W, 3), np.float32)
            img[...] = ramp[None, :, None] if axis else ramp[:, None, None]
            out = backend.apply(img, plan, vignetting=False, subpixel=True, geometry=True)
            diff = np.abs(out[y, x] - _cubic_sample(img, coords))
            # 画像の外 (0) に掛かる画素は、値の差が位置の差にならないので除く
            inside = ((coords >= 2) & (coords <= np.array([W - 3, H - 3]))).all(-1)
            self.assertGreater(inside.mean(), 0.9)
            self.assertLessEqual(float(diff[inside].max()), 0.01)

    def test_vignetting_is_applied_to_the_source_before_resampling(self):
        _, plan = _modifier()
        img = np.random.default_rng(1).random((H, W, 3), np.float32) - 0.05      # 負の画素を含む
        x, y = self._sample_points()
        yy, xx = np.mgrid[0:H, 0:W]
        devignetted = np.maximum(img * reference.vignetting_gain(plan, xx, yy)[..., None], 0).astype(np.float32)
        out = backend.apply(img, plan, vignetting=True, subpixel=True, geometry=True)
        expected = _cubic_sample(devignetted, reference.source_coords(plan, x, y))
        np.testing.assert_allclose(out[y, x], expected, rtol=0, atol=2e-3)
        only_vignetting = backend.apply(img, plan, vignetting=True, subpixel=False, geometry=False)
        np.testing.assert_allclose(only_vignetting, devignetted, rtol=1e-5, atol=1e-6)

    def test_modify_lensfun_uses_the_engine_and_keeps_the_flags(self):
        exif = {"Make": "FUJIFILM", "Model": "X-T5", "LensMake": "FUJIFILM", "LensModel": LENS[3],
                "FocalLength": "33.0 mm", "FNumber": 1.4}
        mod = core.setup_lensfun((W, H), exif)
        self.assertIsInstance(mod, lens_correction.LensCorrection)
        img = np.random.default_rng(2).random((H, W, 3), np.float32)
        original = img.copy()
        out, *flags = core.modify_lensfun(mod, img, True, False, True)
        self.assertEqual([True, False, True], flags)
        self.assertFalse(np.shares_memory(out, img))
        np.testing.assert_array_equal(img, original)
        off, *flags = core.modify_lensfun(mod, img, False, False, False)
        self.assertEqual([False, False, False], flags)
        np.testing.assert_array_equal(off, original)
        # lensfunpy + cv2 の経路と同じ絵 (cv2 は座標を 1/32 px に丸める)
        old = core.modify_lensfun(mod.modifier, img, True, True, True)[0]
        new = core.modify_lensfun(mod, img, True, True, True)[0]
        self.assertLess(float(np.abs(old - new)[8:-8, 8:-8].mean()), 0.01)


if __name__ == "__main__":
    unittest.main()
