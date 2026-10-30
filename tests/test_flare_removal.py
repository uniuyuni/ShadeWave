import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import effects
from cores import flare_removal
from enums import EffectMode
from widgets import switch_reset_map


def _glare_image(base, glare):
    """base(線形RGB) に一様なグレアを足した画像を作る。"""
    return (np.asarray(base, dtype=np.float32) + np.asarray(glare, dtype=np.float32)).astype(np.float32)


class FlareRemovalCoreTest(unittest.TestCase):
    def test_estimate_recovers_per_channel_glare(self):
        rng = np.random.default_rng(7)
        base = rng.random((64, 64, 3), dtype=np.float32) * 0.9
        base[0, 0] = 0.0  # 真っ黒の画素を1つ置いて floor を 0 にしておく
        glare = np.array([0.01, 0.02, 0.05], dtype=np.float32)

        offset, white = flare_removal.estimate_flare(_glare_image(base, glare), percentile=0.1)

        np.testing.assert_allclose(offset, glare, atol=0.02)
        self.assertGreater(white, 0.7)

    def test_removal_restores_original_up_to_a_single_gain(self):
        rng = np.random.default_rng(11)
        base = rng.random((96, 96, 3), dtype=np.float32)
        glare = np.array([0.01, 0.02, 0.05], dtype=np.float32)
        hazed = _glare_image(base, glare)

        offset, white = flare_removal.estimate_flare(hazed, percentile=0.1)
        out = flare_removal.apply_flare_removal(hazed, offset, white, amount=1.0, neutral=1.0)

        # 白点を保つために全体ゲインを掛け戻すので元画像とは明るさが揃わない。
        # スカラーゲイン1つ分を外せば、グレアを足す前の画像へ十分に戻っていること。
        gain = float(np.mean(out)) / float(np.mean(base))
        self.assertLess(
            float(np.mean(np.abs(out / gain - base))),
            float(np.mean(np.abs(hazed - base))) * 0.2,
        )

    def test_removal_equalizes_the_per_channel_black_floor(self):
        rng = np.random.default_rng(41)
        base = rng.random((96, 96, 3), dtype=np.float32)
        glare = np.array([0.01, 0.02, 0.05], dtype=np.float32)
        hazed = _glare_image(base, glare)

        offset, white = flare_removal.estimate_flare(hazed, percentile=0.1)
        out = flare_removal.apply_flare_removal(hazed, offset, white, amount=1.0, neutral=1.0)

        before = np.percentile(hazed.reshape(-1, 3), 0.1, axis=0)
        after = np.percentile(out.reshape(-1, 3), 0.1, axis=0)

        # 黒側のチャンネル差(= 色被り)が消えていること。
        self.assertGreater(float(np.ptp(before)), 0.03)
        self.assertLess(float(np.ptp(after)), 0.005)

    def test_neutral_zero_keeps_luminance_and_removes_only_the_cast(self):
        rng = np.random.default_rng(13)
        base = rng.random((48, 48, 3), dtype=np.float32) * 0.8
        glare = np.array([0.01, 0.01, 0.05], dtype=np.float32)
        hazed = _glare_image(base, glare)

        offset, white = flare_removal.estimate_flare(hazed, percentile=0.1)
        out = flare_removal.apply_flare_removal(hazed, offset, white, amount=1.0, neutral=0.0)

        # 共通成分(=黒締め)は引かないので R/G はほぼ据え置き、B だけが下がる。
        self.assertAlmostEqual(float(np.mean(out[..., 0])), float(np.mean(hazed[..., 0])), delta=0.01)
        self.assertLess(float(np.mean(out[..., 2])), float(np.mean(hazed[..., 2])))

    def test_midtone_neutrality_is_not_broken_by_the_gain(self):
        glare = np.array([0.01, 0.02, 0.05], dtype=np.float32)
        image = np.zeros((48, 48, 3), dtype=np.float32)
        image[16:32] = 0.4   # 無彩色の中間調
        image[32:] = 1.0     # 白
        image += glare

        offset, white = flare_removal.estimate_flare(image, percentile=0.5)
        out = flare_removal.apply_flare_removal(image, offset, white, amount=1.0, neutral=1.0)

        # ゲインを ch ごとに変えると、黒から抜いた色被りが中間調で比例復活する。
        mid = out[16:32].reshape(-1, 3).mean(axis=0)
        self.assertGreater(float(np.ptp(image[16:32].reshape(-1, 3).mean(axis=0))), 0.03)
        self.assertLess(float(np.ptp(mid)), 0.005)

    def test_zero_amount_is_identity_object(self):
        image = np.random.default_rng(3).random((8, 8, 3), dtype=np.float32)
        offset, white = flare_removal.estimate_flare(image)

        self.assertIs(flare_removal.apply_flare_removal(image, offset, white, amount=0.0), image)

    def test_does_not_introduce_negative_values(self):
        image = np.random.default_rng(5).random((32, 32, 3), dtype=np.float32) * 0.5 + 0.05
        offset, white = flare_removal.estimate_flare(image, percentile=1.0)
        out = flare_removal.apply_flare_removal(image, offset, white, amount=1.0, neutral=1.0)

        self.assertGreaterEqual(float(np.min(out)), 0.0)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_pure_black_padding_is_excluded_from_the_estimate(self):
        rng = np.random.default_rng(19)
        image = rng.random((64, 64, 3), dtype=np.float32) * 0.6 + 0.05
        image[..., 2] += 0.05
        image[:, :20] = 0.0  # 回転補正で生じる真っ黒のパディングを模す

        offset, _white = flare_removal.estimate_flare(image, percentile=0.5)

        self.assertGreater(float(offset[2]), 0.0)
        self.assertGreater(float(offset[2]), float(offset[0]))

    def test_white_point_is_preserved(self):
        image = np.full((16, 16, 3), 0.02, dtype=np.float32)
        image[:, 8:] = 1.0

        offset, white = flare_removal.estimate_flare(image, percentile=0.5)
        out = flare_removal.apply_flare_removal(image, offset, white, amount=1.0, neutral=1.0)

        np.testing.assert_allclose(out[:, 8:], 1.0, atol=1.0e-3)


class _Efconfig(effects.EffectConfig):
    def __init__(self, is_zoomed=False, mode=EffectMode.PREVIEW, stable=1234, file_path="a.jpg"):
        super().__init__()
        self.is_zoomed = is_zoomed
        self.mode = mode
        self.stable_upstream_hash = stable
        self.file_path = file_path


class FlareRemovalEffectTest(unittest.TestCase):
    def _param(self, **kwargs):
        param = {
            "switch_flare_removal": True,
            "flare_removal": 100,
            "flare_neutral": 50,
            "flare_range": 0.1,
        }
        param.update(kwargs)
        return param

    def test_registered_before_exposure_in_lv2(self):
        lv2_keys = list(effects.create_effects()[2].keys())

        self.assertIn("flare_removal", lv2_keys)
        self.assertLess(lv2_keys.index("color_temperature"), lv2_keys.index("flare_removal"))
        self.assertLess(lv2_keys.index("flare_removal"), lv2_keys.index("exposure"))

    def test_switch_reset_target_is_registered(self):
        targets = switch_reset_map.build_switch_reset_targets()

        self.assertEqual(targets["switch_flare_removal"], (2, "flare_removal", None))

    def test_zero_amount_is_a_noop(self):
        image = np.random.default_rng(2).random((16, 16, 3), dtype=np.float32)
        effect = effects.FlareRemovalEffect()

        self.assertIsNone(effect.make_diff(image, self._param(flare_removal=0), _Efconfig()))

    def test_switch_off_is_a_noop(self):
        image = np.random.default_rng(2).random((16, 16, 3), dtype=np.float32)
        effect = effects.FlareRemovalEffect()

        self.assertIsNone(
            effect.make_diff(image, self._param(switch_flare_removal=False), _Efconfig())
        )

    def test_zoomed_frame_reuses_the_stable_estimate(self):
        rng = np.random.default_rng(23)
        full = rng.random((64, 64, 3), dtype=np.float32) * 0.8
        full[0, 0] = 0.0
        full += np.array([0.01, 0.02, 0.05], dtype=np.float32)
        # ズーム時に渡されるのは可視領域だけ。しかも明るい部分しか映っていない。
        zoomed = full[:16, :16] + 0.25

        effect = effects.FlareRemovalEffect()
        effect.make_diff(full, self._param(), _Efconfig(is_zoomed=False))
        stable_estimate = effect._estimate

        effect.make_diff(zoomed, self._param(), _Efconfig(is_zoomed=True))

        np.testing.assert_allclose(effect._estimate[0], stable_estimate[0])
        self.assertEqual(effect._estimate[1], stable_estimate[1])

    def test_provisional_zoom_estimate_is_replaced_on_a_stable_frame(self):
        rng = np.random.default_rng(29)
        full = rng.random((64, 64, 3), dtype=np.float32) * 0.8
        full[0, 0] = 0.0
        full += np.array([0.01, 0.02, 0.05], dtype=np.float32)
        zoomed = full[:16, :16] + 0.25

        effect = effects.FlareRemovalEffect()
        # 先にズームフレームだけを描いた場合(暫定推定)。
        effect.make_diff(zoomed, self._param(), _Efconfig(is_zoomed=True))
        provisional = effect._estimate
        self.assertTrue(effect._estimate_provisional)

        # 同じソース(= 同じ stable_upstream_hash)でも、安定フレームでは必ず作り直す。
        effect.make_diff(full, self._param(), _Efconfig(is_zoomed=False))

        self.assertFalse(effect._estimate_provisional)
        self.assertGreater(float(np.max(np.abs(effect._estimate[0] - provisional[0]))), 1.0e-4)

    @staticmethod
    def _images(seed):
        rng = np.random.default_rng(seed)
        full = rng.random((64, 64, 3), dtype=np.float32) * 0.8
        full[0, 0] = 0.0
        full += np.array([0.01, 0.02, 0.05], dtype=np.float32)
        return full, full[:16, :16] + 0.25

    def test_zoomed_upstream_change_keeps_the_stable_estimate(self):
        # 全体表示で作った推定があれば、ズーム中に上流(=キー)が変わっても
        # 可視領域から作り直さず、全体の推定を使い続ける。
        full, zoomed = self._images(41)
        direct_zoomed = flare_removal.estimate_flare(zoomed, percentile=0.1)
        effect = effects.FlareRemovalEffect()
        effect.make_diff(full, self._param(), _Efconfig(is_zoomed=False, stable=1))
        stable_estimate = effect._estimate
        self.assertGreater(float(np.max(np.abs(stable_estimate[0] - direct_zoomed[0]))), 1.0e-4)

        effect.make_diff(zoomed, self._param(), _Efconfig(is_zoomed=True, stable=2))

        np.testing.assert_allclose(effect._estimate[0], stable_estimate[0])
        self.assertEqual(effect._estimate[1], stable_estimate[1])
        self.assertTrue(effect._estimate_provisional)

    def test_stable_frame_after_zoomed_upstream_change_recomputes_the_estimate(self):
        full, zoomed = self._images(43)
        full2 = full * 0.5 + 0.1
        effect = effects.FlareRemovalEffect()
        effect.make_diff(full, self._param(), _Efconfig(is_zoomed=False, stable=1))
        effect.make_diff(zoomed, self._param(), _Efconfig(is_zoomed=True, stable=2))
        effect.make_diff(full2, self._param(), _Efconfig(is_zoomed=False, stable=2))

        self.assertFalse(effect._estimate_provisional)
        direct = flare_removal.estimate_flare(full2, percentile=0.1)
        np.testing.assert_allclose(effect._estimate[0], direct[0])
        self.assertEqual(effect._estimate[1], direct[1])

    def test_zoomed_frame_of_another_image_does_not_reuse_the_stable_estimate(self):
        full, zoomed = self._images(47)
        effect = effects.FlareRemovalEffect()
        effect.make_diff(full, self._param(), _Efconfig(is_zoomed=False, stable=1, file_path="x.jpg"))
        effect.make_diff(zoomed, self._param(), _Efconfig(is_zoomed=True, stable=2, file_path="y.jpg"))

        direct = flare_removal.estimate_flare(zoomed, percentile=0.1)
        np.testing.assert_allclose(effect._estimate[0], direct[0])
        self.assertEqual(effect._estimate[1], direct[1])
        self.assertTrue(effect._estimate_provisional)

    def test_export_frame_counts_as_stable_even_though_is_zoomed_is_true(self):
        image = np.random.default_rng(31).random((32, 32, 3), dtype=np.float32) * 0.8
        effect = effects.FlareRemovalEffect()

        effect.make_diff(image, self._param(), _Efconfig(is_zoomed=True, mode=EffectMode.EXPORT))

        self.assertFalse(effect._estimate_provisional)

    def test_effect_normalizes_percent_sliders_for_core(self):
        image = np.random.default_rng(37).random((32, 32, 3), dtype=np.float32) * 0.8 + 0.03
        effect = effects.FlareRemovalEffect()

        out = effect.make_diff(image, self._param(flare_removal=60, flare_neutral=25), _Efconfig())

        offset, white = flare_removal.estimate_flare(image, percentile=0.1)
        expected = flare_removal.apply_flare_removal(image, offset, white, amount=0.6, neutral=0.25)
        np.testing.assert_allclose(out, expected, rtol=1.0e-6, atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
