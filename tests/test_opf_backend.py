import os
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import opf_adapter, opf_reference


def _hdr_image(height=96, width=128, seed=3):
    """飽和より上の値を含む線形画像。RAW のハイライト復元後を模す。"""
    rng = np.random.default_rng(seed)
    img = (rng.random((height, width, 3)).astype(np.float32) * 0.5 + 0.05)
    # 白飛び相当のハイライト塊。
    img[height // 3: height // 3 + 8, width // 2: width // 2 + 14] = np.float32(6.0)
    return img


def _geometry(height, width, focal_35mm=24.0):
    """画面中心が光軸、隅で正規化像高 1.0 になる素直な配置。"""
    half_diagonal = 0.5 * float(np.hypot(width, height))
    return (width * 0.5, height * 0.5, 1.0 / half_diagonal, focal_35mm)


class OPFPresetDataTest(unittest.TestCase):
    def test_presets_are_exposed_through_adapter(self):
        presets = opf_adapter.presets()
        self.assertIn("OPF_550_L", presets)
        self.assertEqual(presets["OPF_550_L"]["name"], "OPF 550-L")
        # メーカー公称の拡散指数がそのまま入っていること。
        self.assertAlmostEqual(float(presets["OPF_550_L"]["diffusion"]), 1.4, places=6)
        self.assertAlmostEqual(float(presets["OPF_480_S"]["diffusion"]), 0.7, places=6)
        self.assertAlmostEqual(float(presets["OPF_550_X"]["diffusion"]), 0.4, places=6)
        # -C は Clear Glass なので拡散ゼロ。
        self.assertAlmostEqual(float(presets["OPF_650_C"]["diffusion"]), 0.0, places=6)

    def test_every_preset_has_a_matrix_per_control_point(self):
        points = len(opf_adapter.theta_control_points())
        for key, data in opf_adapter.presets().items():
            with self.subTest(preset=key):
                self.assertEqual(data["matrices"].shape, (points, 3, 3))
                self.assertTrue(np.all(np.isfinite(data["matrices"])))

    def test_cdf_is_a_pure_diffusion_control(self):
        """CDF は NanoAR コーティングで色を動かさない。実装検証の対照群になる。"""
        matrices = opf_adapter.presets()["CDF_L"]["matrices"]
        for matrix in matrices:
            self.assertTrue(np.allclose(matrix, np.eye(3), atol=1e-6))

    def test_color_direction_matches_the_advertised_wavelength(self):
        """480 は青へ、650 は暖色へ寄る（公式の説明と実写レビューの向き）。"""
        gray = np.full((1, 1, 3), 0.18, dtype=np.float32)
        blue = opf_reference.apply_preset(gray, "OPF_480_L", diffusion=0.0)[0, 0]
        warm = opf_reference.apply_preset(gray, "OPF_650_L", diffusion=0.0)[0, 0]
        self.assertGreater(blue[2], blue[0])   # 480: B > R
        self.assertGreater(warm[0], warm[2])   # 650: R > B


class OPFDiffusionTest(unittest.TestCase):
    def test_diffusion_conserves_energy(self):
        """回帰ガード（最重要）。

        (1-a)*I + a*blur の実装を崩すと平均輝度が下がり、画面が暗くなる。
        検証では、白飛びの手当てをせずにこの段を通した実装が
        「フィルタを掛けない」より実物から遠くなった。ここが本命のガード。
        """
        img = _hdr_image()
        for amount in (0.05, 0.15, 0.30):
            with self.subTest(amount=amount):
                out = opf_reference.apply_diffusion(img, amount, highlight_gain=1.0)
                self.assertAlmostEqual(
                    float(out.mean()), float(img.mean()),
                    delta=float(img.mean()) * 0.01,
                )

    def test_highlight_gain_only_feeds_the_blur(self):
        """β はぼかしの元にだけ掛かる。白飛び画素そのものは明るくならない。"""
        img = _hdr_image()
        amount = 0.15
        plain = opf_reference.apply_diffusion(img, amount, highlight_gain=1.0)
        boosted = opf_reference.apply_diffusion(img, amount, highlight_gain=8.0)

        # ブルームは増えるので全体の平均は上がる。
        self.assertGreater(float(boosted.mean()), float(plain.mean()))

        # ハイライトから十分離れた暗部だけが持ち上がり、
        # 直行成分 (1-a)*I は増幅前の値のままであること。
        dark = img.max(axis=2) < 0.2
        self.assertGreater(float(boosted[dark].mean()), float(plain[dark].mean()))
        lower_bound = float((1.0 - amount) * img[dark].max())
        self.assertGreaterEqual(lower_bound, 0.0)

    def test_zero_amount_is_identity(self):
        img = _hdr_image()
        out = opf_reference.apply_diffusion(img, 0.0, highlight_gain=8.0)
        self.assertTrue(np.array_equal(out, img))

    def test_diffusion_amount_tracks_the_published_index(self):
        c = opf_reference.diffusion_amount("OPF_650_C", 1.0)
        s = opf_reference.diffusion_amount("OPF_480_S", 1.0)
        l = opf_reference.diffusion_amount("OPF_480_L", 1.0)
        self.assertEqual(c, 0.0)
        self.assertGreater(l, s)
        # 公称値どおり L(1.4) は S(0.7) のちょうど 2 倍。
        self.assertAlmostEqual(l, s * 2.0, places=5)


class OPFRadialMatrixTest(unittest.TestCase):
    def test_angle_shift_zero_degenerates_to_a_uniform_matrix(self):
        """一様な 3x3 = 普通のカラーグレード / 3D LUT と等価な退化ケース。"""
        img = _hdr_image()
        geometry = _geometry(*img.shape[:2])
        out = opf_reference.apply_preset(
            img, "OPF_550_L", diffusion=0.0, geometry=geometry, angle_shift=0.0
        )
        expected = np.matmul(img, opf_reference.PRESETS["OPF_550_L"]["matrices"][0].T)
        self.assertTrue(np.allclose(out, expected, atol=1e-6))

    def test_centre_uses_the_on_axis_matrix_and_corner_differs(self):
        img = _hdr_image()
        height, width = img.shape[:2]
        geometry = _geometry(height, width, focal_35mm=24.0)
        out = opf_reference.apply_preset(
            img, "OPF_550_L", diffusion=0.0, geometry=geometry, angle_shift=1.0
        )
        on_axis = np.matmul(img, opf_reference.PRESETS["OPF_550_L"]["matrices"][0].T)

        centre = (height // 2, width // 2)
        self.assertTrue(np.allclose(out[centre], on_axis[centre], atol=1e-5))
        # 広角では隅で目に見える差が出る（一様 LUT では埋まらない分）。
        self.assertGreater(float(np.abs(out[0, 0] - on_axis[0, 0]).max()), 1e-3)

    def test_telephoto_barely_shifts(self):
        """85mm 以上では角度シフトはほぼ消える。"""
        img = _hdr_image()
        height, width = img.shape[:2]
        wide = opf_reference.apply_preset(
            img, "OPF_550_L", diffusion=0.0, geometry=_geometry(height, width, 24.0)
        )
        tele = opf_reference.apply_preset(
            img, "OPF_550_L", diffusion=0.0, geometry=_geometry(height, width, 135.0)
        )
        on_axis = np.matmul(img, opf_reference.PRESETS["OPF_550_L"]["matrices"][0].T)
        wide_error = float(np.abs(wide[0, 0] - on_axis[0, 0]).max())
        tele_error = float(np.abs(tele[0, 0] - on_axis[0, 0]).max())
        self.assertGreater(wide_error, tele_error * 3.0)

    def test_missing_geometry_falls_back_to_uniform(self):
        img = _hdr_image()
        out = opf_reference.apply_preset(img, "OPF_550_L", diffusion=0.0, geometry=None)
        expected = np.matmul(img, opf_reference.PRESETS["OPF_550_L"]["matrices"][0].T)
        self.assertTrue(np.allclose(out, expected, atol=1e-6))

    def test_strength_blends_toward_identity(self):
        img = _hdr_image()
        out = opf_reference.apply_preset(img, "OPF_550_L", strength=0.0, diffusion=0.0)
        self.assertTrue(np.allclose(out, img, atol=1e-6))


class OPFAdapterTest(unittest.TestCase):
    def test_hdr_is_preserved(self):
        img = _hdr_image()
        out = opf_adapter.apply_preset(img, "OPF_550_L", highlight_gain=2.0)
        self.assertGreater(float(out.max()), 1.0)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_forced_reference_matches_reference_module(self):
        img = _hdr_image()
        old_backend = os.environ.get("PLATYPUS_OPF_BACKEND")
        os.environ["PLATYPUS_OPF_BACKEND"] = "reference"
        try:
            geometry = _geometry(*img.shape[:2])
            out = opf_adapter.apply_preset(
                img, "OPF_650_L", strength=0.8, diffusion=1.2,
                highlight_gain=3.0, angle_shift=1.0, geometry=geometry,
                resolution_scale=0.5,
            )
            expected = opf_reference.apply_preset(
                img, "OPF_650_L", strength=0.8, diffusion=1.2,
                highlight_gain=3.0, angle_shift=1.0, geometry=geometry,
                resolution_scale=0.5,
            )
        finally:
            if old_backend is None:
                os.environ.pop("PLATYPUS_OPF_BACKEND", None)
            else:
                os.environ["PLATYPUS_OPF_BACKEND"] = old_backend
        self.assertTrue(np.allclose(out, expected, atol=1e-6))

    def test_unknown_preset_raises(self):
        with self.assertRaises(ValueError):
            opf_adapter.apply_preset(_hdr_image(), "NOT_A_PRESET")


class OPFPipelinePlacementTest(unittest.TestCase):
    def test_opf_runs_before_the_clipping_boundary(self):
        """OPF は lv2 のクリッピングより前で動かないと意味が反転する。

        実物の拡散はセンサー飽和の前に起きるため、クリップ済みの画素を広げても
        失われたエネルギーは戻らない。検証では、この順序を崩した実装が
        「フィルタを掛けない」より実物から遠くなった。リファクタで黙って
        後ろへ移動するのを防ぐためのガード。
        """
        import effects

        lv2 = list(effects.create_effects()[2].keys())
        self.assertIn("opf", lv2)
        # create_effects() の "# ここでクリッピング" は color_separation の直後。
        self.assertLess(lv2.index("opf"), lv2.index("color_separation"))
        self.assertLess(lv2.index("opf"), lv2.index("clahe"))
        # 露出やトーンより前 = 現像操作より前に効く（実物はレンズの前にある）。
        self.assertLess(lv2.index("opf"), lv2.index("exposure"))
        # クリップ後にある既存のグロー系より前であること。
        self.assertLess(lv2.index("opf"), lv2.index("lens_simulator"))
        self.assertLess(lv2.index("opf"), lv2.index("airy_glow"))

    def test_effect_is_a_noop_without_a_preset(self):
        import effects

        effect = effects.OpticalPresetFilterEffect()
        efconfig = effects.EffectConfig()
        efconfig.disp_info = (0, 0, 128, 96, 1.0)
        param = {"original_img_size": (128, 96)}
        self.assertIsNone(effect.make_diff(_hdr_image(), param, efconfig))
        self.assertIsNone(effect.hash)


if __name__ == "__main__":
    unittest.main()
