import os
import sys
import unittest
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import effects
import params
from cores import psf_restoration as psf
from enums import EffectMode
from widgets import switch_reset_map

XT5_PITCH = 3.04
XT5_EXIF = {"ScaleFactor35efl": 1.5, "FocalPlaneXResolution": 1879,
            "FocalPlaneResolutionUnit": "cm", "Make": "FUJIFILM", "Model": "X-T5"}


def system_mtf(shape, channel, N, pitch=XT5_PITCH, demosaic_sigma=0.35):
    """真の系 MTF = 回折 x 画素開口 sinc x デモザイク ガウス。"""
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    diff = psf.diffraction_mtf(fy, fx, channel, N, pitch)
    pix = np.abs(np.sinc(fx) * np.sinc(fy))
    demo = np.exp(-2.0 * np.pi ** 2 * demosaic_sigma ** 2 * (fx ** 2 + fy ** 2))
    return diff * pix * demo


def blur_channel(ch, channel, N, pitch=XT5_PITCH):
    H = system_mtf(ch.shape, channel, N, pitch)
    return np.fft.irfft2(np.fft.rfft2(ch) * H, s=ch.shape).astype(np.float32)


def blur_rgb(img, N, pitch=XT5_PITCH):
    return np.stack([blur_channel(img[..., c], c, N, pitch) for c in range(3)], axis=-1)


def edge_scene(size=512, lo=0.1, hi=0.5):
    img = np.full((size, size), lo, dtype=np.float32)
    img[:, size // 4: 3 * size // 4] = hi
    return np.repeat(img[..., None], 3, axis=2)


def mtf50(img_ch, x_edge=128, half=32):
    """垂直エッジ x_edge 付近の ESF -> LSF -> |FFT| から MTF50 [cy/px]。"""
    esf = img_ch.mean(axis=0)
    lsf = np.diff(esf)[x_edge - half: x_edge + half]
    lsf = lsf * np.hanning(lsf.size)
    n = 4096
    spec = np.abs(np.fft.rfft(lsf, n))
    spec = spec / spec[0]
    f = np.fft.rfftfreq(n)
    idx = int(np.argmax(spec < 0.5))
    f0, f1, s0, s1 = f[idx - 1], f[idx], spec[idx - 1], spec[idx]
    return float(f0 + (s0 - 0.5) / (s0 - s1) * (f1 - f0))


def edge_width_10_90(img_ch, x_edge=128, half=24):
    esf = img_ch.mean(axis=0)[x_edge - half: x_edge + half].astype(np.float64)
    lo, hi = esf[:4].mean(), esf[-4:].mean()
    norm = (esf - lo) / (hi - lo)
    x = np.arange(norm.size)
    # 単調化してから逆補間
    norm = np.maximum.accumulate(norm)
    x10 = np.interp(0.1, norm, x)
    x90 = np.interp(0.9, norm, x)
    return float(x90 - x10)


def make_efconfig(mode=EffectMode.PREVIEW):
    return SimpleNamespace(
        loading_flag=0, processor=None, upstream_hash=123, image_fidelity=None,
        mode=mode, layer_status=None, upstream_status=None,
    )


def make_param(f_number=16.0, exif=None, rgb_or_raw="raw", size=(7728, 5152), **extra):
    exif = dict(XT5_EXIF if exif is None else exif)
    if f_number is not None:
        exif["FNumber"] = f_number
    param = {"rgb_or_raw": rgb_or_raw, "exif_data": exif, "original_img_size": size,
             "psf_restoration": True}
    param.update(extra)
    return param


class DiffractionRestorationQualityTest(unittest.TestCase):
    def test_t1_edge_sharpness_gain_without_over_sharpening(self):
        scene = edge_scene()
        noise = np.random.default_rng(1).normal(0, 1e-3, scene.shape).astype(np.float32)
        blurred = blur_rgb(scene, 16.0) + noise
        restored = psf.restore_diffraction(blurred, 16.0, XT5_PITCH, 50)
        target = blur_rgb(scene, 16.0 / 2 ** 0.5)

        m_in = mtf50(blurred[..., 1])
        m_out = mtf50(restored[..., 1])
        m_target = mtf50(target[..., 1])
        self.assertGreaterEqual(m_out, 1.2 * m_in, (m_in, m_out, m_target))
        self.assertLessEqual(m_out, 1.05 * m_target, (m_in, m_out, m_target))

    def test_t2_flat_noise_is_not_amplified_and_mean_preserved(self):
        rng = np.random.default_rng(2)
        img = (0.18 + rng.normal(0, 0.003, (256, 256, 3))).astype(np.float32)
        out = psf.restore_diffraction(img, 16.0, XT5_PITCH, 50)
        self.assertLessEqual(out.std(), 2.5 * img.std())
        self.assertAlmostEqual(out.mean() / img.mean(), 1.0, delta=0.001)

    def test_t2b_grain_above_cutoff_is_not_erased(self):
        # 実写 X-T5 F22 で見つかったケース: 遮断周波数より上のノイズ粒まで消してしまい、
        # エッジ量が 0.83 倍(眠い画)になっていた。遮断より上の帯域は素通しであること。
        rng = np.random.default_rng(7)
        img = (0.2 + 0.003 * rng.standard_normal((256, 256, 3))).astype(np.float32)
        out = psf.restore_diffraction(img, 22.0, XT5_PITCH, 50)
        fy = np.fft.fftfreq(256)[:, None]
        fx = np.fft.fftfreq(256)[None, :]
        fr = np.hypot(fx, fy)
        # 最短波長(430nm)でも遮断済みの帯域
        above = fr > XT5_PITCH / (0.43 * 22.0) * 1.05
        for c in range(3):
            p_in = np.abs(np.fft.fft2(img[..., c] - img[..., c].mean()))[above] ** 2
            p_out = np.abs(np.fft.fft2(out[..., c] - out[..., c].mean()))[above] ** 2
            # 線形部分は素通し(実測 1.00)。局所ソフトクランプが持ち上げたノイズの山を抑える分で 7〜13% 落ちる(実測)。
            # 消失(旧実装: 0.006)を NG にするのが目的
            self.assertGreaterEqual(p_out.sum() / p_in.sum(), 0.8)

    def test_t3_hdr_specular_has_no_black_ring_or_added_halo(self):
        size = 256
        scene = np.full((size, size), 0.05, dtype=np.float32)
        yy, xx = np.mgrid[:size, :size]
        dist = np.hypot(yy - size // 2, xx - size // 2)
        scene[dist <= 6] = 40.0
        scene = np.repeat(scene[..., None], 3, axis=2)
        img = np.minimum(blur_rgb(scene, 16.0), 16.0).astype(np.float32)
        out = psf.restore_diffraction(img, 16.0, XT5_PITCH, 50)

        ring = (dist >= 9) & (dist <= 25)
        self.assertGreaterEqual(float(out.min()), 0.0)
        dev_in = np.abs(img[ring] - 0.05).max()
        dev_out = np.abs(out[ring] - 0.05).max()
        self.assertLessEqual(dev_out, 1.1 * dev_in, (dev_in, dev_out))

    def test_t3b_deep_shadow_next_to_bright_edge_is_not_crushed(self):
        # 実写 X-T5 F16 で見つかったケース: ほぼ 0 の暗部(ノイズで一部負値)が明るいエッジ(1.5)の
        # 隣にあると、復元後に入力より深い負値(黒潰れ)が出ていた。
        rng = np.random.default_rng(3)
        size = 256
        scene = np.zeros((size, size, 3), dtype=np.float32)
        scene[:, size // 2 + 20:] = 1.5
        img = blur_rgb(scene, 16.0).astype(np.float32)
        # 読み出しノイズ + ショットノイズ(実写 ISO320 実測: 輝度 0.06 で σ≈0.0014)
        sigma = 0.0014 * np.sqrt(np.maximum(img, 0) / 0.06) + 5e-4
        img += (rng.standard_normal(img.shape) * sigma).astype(np.float32)
        out = psf.restore_diffraction(img, 16.0, XT5_PITCH, 100)

        # 入力に無い負値を作らない(入力が負なら、その最暗値より深くしない)
        self.assertGreaterEqual(float(out.min()), min(float(img.min()), 0.0) - 1e-6)
        # 5x5 近傍がすべて正の画素は、局所最小の 1 段(0.5倍)より暗くならない
        for c in range(3):
            lo = cv2.erode(np.ascontiguousarray(img[..., c]), np.ones((5, 5), np.uint8))
            pos = lo > 0
            self.assertTrue(np.all(out[..., c][pos] >= 0.5 * lo[pos] - 1e-6))
        # 明部側のエッジはシャープになっている(=保護で無効化されていない)
        self.assertLess(edge_width_10_90(out[..., 1], x_edge=size // 2 + 20),
                        edge_width_10_90(img[..., 1], x_edge=size // 2 + 20))

    def test_t3c_clipped_plateau_below_channel_max_gets_no_ringing(self):
        # 実写 X-T5 F16 で見つかったケース: 空がセンサー飽和で 0.8 の平坦部になり、
        # ハイライト再構成で別の場所に 1.4 があるため「最大値基準」の保護が効かず、
        # 葉とのエッジに色付きの多重リングが出ていた。
        rng = np.random.default_rng(5)
        size = 256
        xe = size // 2
        scene = np.full((size, size, 3), 0.03, dtype=np.float32)
        scene[:, xe:] = 3.0                                   # 実際の空(飽和で 0.8 に張り付く)
        scene[10:20, 10:20] = 1.4                             # 再構成ハイライト(チャンネル最大値)
        img = blur_rgb(scene, 16.0).astype(np.float32)
        sigma = 0.0014 * np.sqrt(np.maximum(img, 0) / 0.06) + 5e-4
        img += (rng.standard_normal(img.shape) * sigma).astype(np.float32)
        sat = img[:, :, :] >= 0.8
        img[sat] = 0.8                                        # センサー飽和
        img[10:20, 10:20] = 1.4

        out = psf.restore_diffraction(img, 16.0, XT5_PITCH, 100)

        rows = slice(40, size - 40)
        dark_in = img[rows, xe - 40:xe - 4, :].mean(axis=0)
        dark_out = out[rows, xe - 40:xe - 4, :].mean(axis=0)
        tv_in = np.abs(np.diff(dark_in, axis=0)).sum()
        tv_out = np.abs(np.diff(dark_out, axis=0)).sum()
        # 暗部側に新たな振動(リング)を作らない
        self.assertLessEqual(tv_out, 1.2 * tv_in + 1e-4, (tv_in, tv_out))
        self.assertGreaterEqual(float(out.min()), min(float(img.min()), 0.0) - 1e-6)

    def test_t4_hdr_energy_and_mean_preserved(self):
        rng = np.random.default_rng(4)
        base = cv2.GaussianBlur(rng.random((256, 256, 3)).astype(np.float32), (0, 0), 6)
        base = (base - base.min()) / (base.max() - base.min())
        scene = (20.0 * base ** 3).astype(np.float32)
        img = blur_rgb(scene, 16.0)
        self.assertGreater(float(img.max()), 5.0)
        out = psf.restore_diffraction(img, 16.0, XT5_PITCH, 50)
        self.assertAlmostEqual(out.mean() / img.mean(), 1.0, delta=0.001)
        region = img > 1.0
        self.assertTrue(region.any())
        self.assertAlmostEqual(out[region].sum() / img[region].sum(), 1.0, delta=0.01)

    def test_t12_channel_edge_width_spread_does_not_grow(self):
        scene = edge_scene()
        noise = np.random.default_rng(12).normal(0, 1e-3, scene.shape).astype(np.float32)
        blurred = blur_rgb(scene, 16.0) + noise
        restored = psf.restore_diffraction(blurred, 16.0, XT5_PITCH, 50)
        w_in = [edge_width_10_90(blurred[..., c]) for c in range(3)]
        w_out = [edge_width_10_90(restored[..., c]) for c in range(3)]
        self.assertLessEqual(max(w_out) - min(w_out), max(w_in) - min(w_in) + 1e-6, (w_in, w_out))


class PixelPitchEstimationTest(unittest.TestCase):
    def test_t7_xt5_pitch_from_scale_factor_not_focal_plane_resolution(self):
        pitch = psf.estimate_pixel_pitch_um(dict(XT5_EXIF), (7728, 5152))
        self.assertIsNotNone(pitch)
        self.assertGreaterEqual(pitch, 3.0)
        self.assertLessEqual(pitch, 3.2)

    def test_t7_focal_plane_resolution_alone_is_not_trusted(self):
        exif = {"FocalPlaneXResolution": 1879, "FocalPlaneResolutionUnit": "cm",
                "Make": "NoSuchMaker", "Model": "NoSuchCam"}
        self.assertIsNone(psf.estimate_pixel_pitch_um(exif, (7728, 5152)))


class PSFRestorationEffectTest(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32) * 0.5 + 0.05

    def _diff(self, param, efconfig=None, effect=None):
        effect = effect or effects.PSFRestorationEffect()
        return effect.make_diff(self.img, param, efconfig or make_efconfig())

    def test_t5_missing_f_number_is_noop(self):
        self.assertIsNone(self._diff(make_param(f_number=None)))

    def test_t5_unknown_pitch_is_noop(self):
        exif = {"Make": "NoSuchMaker", "Model": "NoSuchCam"}
        self.assertIsNone(self._diff(make_param(exif=exif)))

    def test_t6_wide_aperture_is_noop_with_reason(self):
        param = make_param(f_number=4.0)
        ok, info = psf.check_applicability(param)
        self.assertFalse(ok)
        self.assertEqual(info["reason"], "aperture too wide")
        self.assertIsNone(self._diff(param))

    def test_t8_old_param_without_key_is_noop_and_defaults_not_persisted(self):
        param = make_param()
        del param["psf_restoration"]
        self.assertIsNone(self._diff(param))

        effect = effects.PSFRestorationEffect()
        saved = {"switch_details": True, "psf_restoration": False,
                 "psf_restoration_strength": 50, "other": 1}
        effect.delete_default_param(saved)
        self.assertEqual(saved, {"other": 1})

    def test_t9_rgb_input_is_noop(self):
        self.assertIsNone(self._diff(make_param(rgb_or_raw="rgb")))

    def test_enabled_raw_produces_restored_image(self):
        out = self._diff(make_param())
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.float32)

    def test_t11_preview_and_export_give_identical_result(self):
        a = self._diff(make_param(), make_efconfig(EffectMode.PREVIEW))
        b = self._diff(make_param(), make_efconfig(EffectMode.EXPORT))
        self.assertIsNotNone(a)
        np.testing.assert_array_equal(a, b)

    def test_info_label_is_filled_when_widget_has_it(self):
        label = SimpleNamespace(text="")
        widget = SimpleNamespace(ids={
            "switch_details": SimpleNamespace(active=True, enabled=True),
            "switch_psf_restoration": SimpleNamespace(active=True),
            "slider_psf_restoration_strength": SimpleNamespace(value=50, set_slider_value=lambda v: None),
            "label_psf_restoration_info": label,
        })
        effects.PSFRestorationEffect()._update_info_label(widget, make_param(f_number=4.0))
        self.assertIn("aperture too wide", label.text)


class PipelineRegistrationTest(unittest.TestCase):
    def test_t10_order_in_lv0(self):
        keys = list(effects.create_effects()[0].keys())
        self.assertLess(keys.index("ai_noise_reduction"), keys.index("psf_restoration"))
        self.assertLess(keys.index("psf_restoration"), keys.index("remove_chromatic_aberration"))
        self.assertLess(keys.index("remove_chromatic_aberration"), keys.index("lens_modifier"))

    def test_t10_details_switch_controls_psf_restoration(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertIn("psf_restoration", targets["switch_details"][1])


if __name__ == "__main__":
    unittest.main()
