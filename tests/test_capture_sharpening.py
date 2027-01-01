import os
import re
import sys
import unittest
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import effects
from cores import capture_sharpening as cs
from enums import ImageFidelity
from widgets import switch_reset_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sharpen(img, slider):
    return cs.capture_sharpen(img, cs.slider_to_amount(slider))


def luma(img):
    return img @ np.array(cs.LUMA, dtype=np.float32)


def textured(size=256, seed=0, color=False):
    rng = np.random.default_rng(seed)
    shape = (size, size, 3) if color else (size, size)
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 1.0)
    n = n / n.std() * 0.05 + 0.2
    n = np.maximum(n, 0.01)
    if not color:
        n = np.repeat(n[..., None], 3, axis=2)
    return n.astype(np.float32)


def band_amp(y, f0, f1):
    spec = np.abs(np.fft.fft2(y - y.mean()))
    fy = np.fft.fftfreq(y.shape[0])[:, None]
    fx = np.fft.fftfreq(y.shape[1])[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    m = (r >= f0) & (r <= f1)
    return float(np.sqrt((spec[m] ** 2).mean()))


class CaptureSharpeningTest(unittest.TestCase):
    def test_amount_zero_is_identity(self):
        img = textured(color=True)
        assert np.array_equal(sharpen(img, 0), img)


    def test_flat_hdr_unchanged(self):
        img = np.full((64, 64, 3), 3.0, dtype=np.float32)
        out = sharpen(img, 100)
        assert np.allclose(out, img, rtol=1e-6, atol=0)


    def test_chroma_preserved(self):
        img = textured(color=True, seed=3)
        out = sharpen(img, 100)
        g = img[..., 1] > 1e-3
        assert np.allclose(out[..., 0][g] / out[..., 1][g], img[..., 0][g] / img[..., 1][g], rtol=1e-4)
        assert np.allclose(out[..., 2][g] / out[..., 1][g], img[..., 2][g] / img[..., 1][g], rtol=1e-4)


    def test_midband_detail_increases_lowband_stable(self):
        img = textured(seed=1)
        y0 = luma(img)
        y55 = luma(sharpen(img, 55))
        y100 = luma(sharpen(img, 100))
        mid0, mid55, mid100 = (band_amp(y, 0.12, 0.30) for y in (y0, y55, y100))
        assert mid55 >= mid0 * 1.15
        assert mid100 > mid55
        assert band_amp(luma(sharpen(img, 0)), 0.12, 0.30) == mid0
        low0, low55 = band_amp(y0, 0.01, 0.04), band_amp(y55, 0.01, 0.04)
        assert abs(low55 / low0 - 1.0) < 0.05


    def test_halo_bounded_on_hdr_step(self):
        img = np.full((64, 64, 3), 0.1, dtype=np.float32)
        img[:, 32:] = 4.0
        out = sharpen(img, 100)
        assert np.isfinite(out).all()
        assert out.max() <= 4.0 * np.exp(0.5) + 1e-4
        assert out.min() >= 0.1 * np.exp(-0.5) - 1e-6
        assert out.min() >= 0


    def test_shadow_noise_not_exploded(self):
        rng = np.random.default_rng(5)
        img = (0.0005 + rng.uniform(-0.0002, 0.0002, (128, 128, 1))).astype(np.float32)
        img = np.repeat(img, 3, axis=2)
        out = sharpen(img, 100)
        assert out.std() / img.std() < 1.3


def make_efconfig(fidelity=None):
    return SimpleNamespace(
        loading_flag=0, processor=None, upstream_hash=123, image_fidelity=fidelity,
        mode=None, layer_status=None, upstream_status=None,
    )


class TestEffectGating(unittest.TestCase):
    def setUp(self):
        self.img = textured(64, color=True, seed=7)

    def run_effect(self, param, efconfig=None):
        e = effects.CaptureSharpeningEffect()
        return e.make_diff(self.img, param, efconfig or make_efconfig())

    def test_raw_default_applies(self):
        out = self.run_effect({'rgb_or_raw': 'raw'})
        assert out is not None and not np.allclose(out, self.img)

    def test_rgb_is_noop(self):
        assert self.run_effect({'rgb_or_raw': 'rgb'}) is None

    def test_switch_off_is_noop(self):
        assert self.run_effect({'rgb_or_raw': 'raw', 'switch_capture_sharpening': False}) is None

    def test_amount_zero_is_noop(self):
        assert self.run_effect({'rgb_or_raw': 'raw', 'capture_sharpening_amount': 0}) is None

    def test_preview_fidelity_is_noop(self):
        assert self.run_effect({'rgb_or_raw': 'raw'}, make_efconfig(ImageFidelity.PREVIEW.value)) is None

    def test_default_amount_is_40(self):
        e = effects.CaptureSharpeningEffect()
        assert e._get_param({}, 'capture_sharpening_amount') == 40


class RegistrationTest(unittest.TestCase):
    def test_registration(self):
        lv0 = list(effects.create_effects()[0])
        assert lv0.index('remove_chromatic_aberration') < lv0.index('capture_sharpening') < lv0.index('lens_modifier')
        assert 'switch_capture_sharpening' in switch_reset_map.BASE_SWITCH_TARGETS
        kv = open(os.path.join(ROOT, 'main.kv'), encoding='utf-8').read()
        pos = lambda s: kv.index(s)
        assert pos('id: slider_vignette_softness') < pos('id: slider_capture_sharpening_amount') < pos('id: switch_lens_modifier')


if __name__ == "__main__":
    unittest.main()
