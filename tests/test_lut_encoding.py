"""LUT の入力/出力エンコーディングと intensity の連続性を、結果で判定するテスト。

作業空間は linear ProPhoto (D50)。値 >1 は HDR として有効。
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import effects
from cores import cubelut
from cores import lut_color
from cores.linear_to_log_lut import LogConverter
from effect_backends.colour_functions_reference import (
    RGB_COLOURSPACES,
    linear_to_sRGB,
    matrix_RGB_to_RGB,
)

LUT_DIR = os.path.expanduser("~/Pictures/LUTs")
CAT = "cat16"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write_cube(path, size, fn, title="synthetic"):
    """fn: (N,3) エンコード値 -> (N,3)。.cube は R が最速。"""
    axis = np.linspace(0.0, 1.0, size, dtype=np.float64)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # 出力順 b,g,r(最速)
    grid = np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1)
    out = np.asarray(fn(grid), dtype=np.float64)
    with open(path, "w") as f:
        f.write(f"TITLE \"{title}\"\nLUT_3D_SIZE {size}\n")
        for row in out:
            f.write(f"{row[0]:.7f} {row[1]:.7f} {row[2]:.7f}\n")


def prophoto_from_709(rgb709):
    m = matrix_RGB_to_RGB("Linear sRGB", "Linear ProPhoto RGB", CAT)
    return (np.asarray(rgb709, dtype=np.float64).reshape(-1, 3) @ m.T).reshape(np.shape(rgb709)).astype(np.float32)


def display_luma(rgb_prophoto):
    """linear ProPhoto -> sRGB 表示の輝度(0..1 にクリップ)。"""
    m = matrix_RGB_to_RGB("Linear ProPhoto RGB", "Linear sRGB", CAT)
    lin = np.clip(rgb_prophoto.reshape(-1, 3) @ m.T, 0.0, 1.0)
    enc = np.asarray(linear_to_sRGB(lin))
    return enc @ np.array([0.2126, 0.7152, 0.0722])


def median_brightness(rgb_prophoto):
    return float(np.median(display_luma(rgb_prophoto)))


def make_test_image(h=48, w=64):
    """BT.709 内の飽和色とグラデーションを含む、全て非負・HDR 含みの画像。"""
    rng = np.random.default_rng(1234)
    base = rng.random((h, w, 3)).astype(np.float32)
    # 暗部〜明部へ分布させる(0.02..1.0)
    img709 = 0.02 + 0.98 * base ** 2
    return prophoto_from_709(img709)


def make_effect(stage, lut_name, lut_path):
    config._config["lut_path"] = lut_path
    return effects.LUTEffect(stage=stage)


def run_effect(stage, lut_dir, lut_name, rgb, **overrides):
    eff = make_effect(stage, lut_name, lut_dir)
    param = {"switch_lut": True, "lut_name": lut_name, "lut_intensity": 100, "lut_to_log": "None"}
    param.update(overrides)
    return eff.make_diff(rgb, param, None)


class LutTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_config = dict(getattr(config, "_config", {}) or {})
        config._config = dict(cls._saved_config)
        config._config.setdefault("cat", CAT)
        config._config["cat"] = CAT
        cls.tmp = tempfile.mkdtemp(prefix="lut_enc_test_")

    @classmethod
    def tearDownClass(cls):
        config._config = cls._saved_config
        shutil.rmtree(cls.tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

class LegacyBehaviourTest(LutTestBase):
    def test_input_none_output_auto_is_identical_to_old_formula(self):
        def odd_lut(x):
            return np.clip(np.stack([
                0.9 * x[:, 0] ** 0.8 + 0.1 * x[:, 1],
                x[:, 1] ** 1.2,
                0.5 * x[:, 2] + 0.3 * x[:, 0],
            ], axis=-1), 0, 1)
        write_cube(os.path.join(self.tmp, "odd.cube"), 17, odd_lut)
        lut = cubelut.read_lut(os.path.join(self.tmp, "odd.cube"))

        rng = np.random.default_rng(1)
        rgb = (rng.random((20, 30, 3)) * 4.0).astype(np.float32)  # HDR 含む

        for intensity in (100, 60, 17):
            out = run_effect("look", self.tmp, "odd.cube", rgb, lut_intensity=intensity)
            t = intensity / 100
            old = rgb * (1 - t) + cubelut.apply_lut(rgb, lut, overrange="preserve") * t
            self.assertLessEqual(float(np.abs(out - old).max()), 1e-6)

    def test_intensity_zero_is_noop(self):
        write_cube(os.path.join(self.tmp, "id17.cube"), 17, lambda x: x)
        rgb = make_test_image()
        self.assertIsNone(run_effect("look", self.tmp, "id17.cube", rgb, lut_intensity=0))


class IdentityEncodingTest(LutTestBase):
    def setUp(self):
        write_cube(os.path.join(self.tmp, "id33.cube"), 33, lambda x: x)

    def _hdr_image(self):
        colours709 = np.array([
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1],
            [1, 1, 1], [0.5, 0.2, 0.1], [0.05, 0.4, 0.9], [0.18, 0.18, 0.18],
            [0.002, 0.003, 0.004],
        ], dtype=np.float32)
        scales = np.array([0.1, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32)
        img709 = colours709[None, :, :] * scales[:, None, None]
        return prophoto_from_709(img709)

    def _assert_close_relative(self, out, ref, rtol=2e-3, atol=1e-5):
        self.assertTrue(np.all(np.isfinite(out)))
        err = np.abs(out - ref)
        bound = atol + rtol * np.abs(ref)
        worst = float((err - bound).max())
        self.assertLessEqual(worst, 0.0, f"max excess over tolerance: {worst}")

    def test_srgb_identity_returns_input_including_hdr(self):
        rgb = self._hdr_image()
        out = run_effect("look", self.tmp, "id33.cube", rgb, lut_to_log="sRGB", lut_output="Auto")
        self._assert_close_relative(out, rgb)

    def test_rec709_identity_returns_input_including_hdr(self):
        rgb = self._hdr_image()
        out = run_effect("look", self.tmp, "id33.cube", rgb, lut_to_log="Rec709", lut_output="Auto")
        self._assert_close_relative(out, rgb)

    def test_srgb_identity_on_random_gamut_interior_image(self):
        rgb = make_test_image()
        out = run_effect("look", self.tmp, "id33.cube", rgb, lut_to_log="sRGB")
        self._assert_close_relative(out, rgb)

    def test_output_choice_changes_result_with_same_effect_instance(self):
        # 同じ effect instance で lut_output を変えたら結果が変わる(param_hash に含まれる)。
        eff = make_effect("look", "id33.cube", self.tmp)
        rgb = make_test_image()
        base = {"switch_lut": True, "lut_name": "id33.cube", "lut_intensity": 100, "lut_to_log": "sRGB"}
        auto = np.array(eff.make_diff(rgb, dict(base, lut_output="Auto"), None))
        lin = np.array(eff.make_diff(rgb, dict(base, lut_output="Linear"), None))
        # sRGB エンコード値を線形として解釈するので、中間調は明るくなる。
        self.assertGreater(median_brightness(lin), median_brightness(auto) + 0.05)


class StageRoutingTest(LutTestBase):
    def test_gamma_inputs_run_in_look_stage_and_logs_in_input_stage(self):
        write_cube(os.path.join(self.tmp, "id17.cube"), 17, lambda x: x)
        rgb = make_test_image(8, 8)
        for fmt, look_active in (("None", True), ("sRGB", True), ("Rec709", True),
                                 ("flog2", False), ("slog3", False), ("logc4", False)):
            look = run_effect("look", self.tmp, "id17.cube", rgb, lut_to_log=fmt)
            inp = run_effect("input", self.tmp, "id17.cube", rgb, lut_to_log=fmt, rgb_or_raw="rgb", auto_exposure=0)
            self.assertEqual(look is not None, look_active, fmt)
            self.assertEqual(inp is not None, not look_active, fmt)


class GamutTest(unittest.TestCase):
    def test_neutral_stays_neutral_in_every_input_gamut(self):
        gray = np.full((1, 1, 3), 0.18, dtype=np.float32)
        for fmt in lut_color.GAMMA_INPUTS + lut_color.LOG_FORMATS:
            out = lut_color.working_to_input_gamut(gray, fmt, CAT)
            self.assertLess(float(out.max() - out.min()), 2e-3, fmt)
            self.assertAlmostEqual(float(out[0, 0, 0]), 0.18, delta=3e-3, msg=fmt)

    def test_extra_gamut_matrices_roundtrip(self):
        rgb = np.array([[[0.3, 0.2, 0.1]]], dtype=np.float32)
        for fmt in ("slog3", "vlog", "logc4", "clog3", "redlog3g10", "flog2", "nlog", "omlog400"):
            there = lut_color.working_to_input_gamut(rgb, fmt, CAT)
            # 出力色域(Rec2020) 以外の往復は行列の逆を直接検証する。
            m_fwd = matrix_RGB_to_RGB("Linear ProPhoto RGB", lut_color.input_gamut(fmt), CAT)
            m_inv = matrix_RGB_to_RGB(lut_color.input_gamut(fmt), "Linear ProPhoto RGB", CAT)
            back = (there.reshape(-1, 3) @ m_inv.T.astype(np.float32)).reshape(rgb.shape)
            np.testing.assert_allclose(back, rgb, atol=2e-5, err_msg=fmt)
            self.assertLess(abs(np.linalg.det(m_fwd)), 10.0)


class IntensityContinuityTest(LutTestBase):
    """旧実装は intensity 0 -> 1% で明るさが跳び、経路が非単調だった。"""

    LEVELS = (0, 1, 25, 50, 75, 100)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # F-Log2 -> Rec.709 γ2.4 を「線形で恒等」になるように作った合成 LUT。
        codes = np.linspace(0.0, 1.0, 4001)
        lin = np.logspace(-5, 1.5, 4001)
        fcodes = LogConverter.linear_to_flog2(lin.astype(np.float32)).astype(np.float64)
        keep = np.concatenate([[True], np.diff(fcodes) > 0])
        m = matrix_RGB_to_RGB("Linear Rec.2020", "Linear sRGB", CAT).astype(np.float64)

        def fn(x):
            lin_rgb = np.interp(x, fcodes[keep], lin[keep])
            lin709 = np.clip(lin_rgb @ m.T, 0.0, None)
            return np.clip(lin709, 0, 1) ** (1 / 2.4)
        write_cube(os.path.join(cls.tmp, "flog2_to_709.cube"), 65, fn)

    def _brightness_curve(self, rgb, lut_dir, lut_name, stage="input", **params):
        out = []
        eff = make_effect(stage, lut_name, lut_dir)
        for level in self.LEVELS:
            param = {"switch_lut": True, "lut_name": lut_name, "lut_intensity": level}
            param.update(params)
            d = eff.make_diff(rgb, param, None)
            out.append(median_brightness(rgb if d is None else d))
        return out

    def _assert_smooth_and_monotone(self, curve, label=""):
        self.assertLess(abs(curve[1] - curve[0]), 0.01, f"{label} jump at 1%: {curve}")
        diffs = np.diff(curve)
        self.assertTrue(
            np.all(diffs >= -0.005) or np.all(diffs <= 0.005),
            f"{label} non-monotone path: {curve}")

    def test_identity_like_log_lut_raw_has_continuous_intensity(self):
        # 正規化値 0.18 付近を中心に、RAW 相当(auto_exposure=-1)で通す。
        rgb = make_test_image() * 0.5
        curve = self._brightness_curve(rgb, self.tmp, "flog2_to_709.cube",
                                       lut_to_log="flog2", rgb_or_raw="raw", auto_exposure=-1)
        self._assert_smooth_and_monotone(curve, "synthetic flog2")
        # 恒等 LUT なので 100% でも元の明るさに近い(許容: LUT 補間誤差)。
        self.assertLess(abs(curve[-1] - curve[0]), 0.02, curve)

    def test_identity_like_log_lut_non_raw_has_continuous_intensity(self):
        rgb = make_test_image() * 0.5
        curve = self._brightness_curve(rgb, self.tmp, "flog2_to_709.cube",
                                       lut_to_log="flog2", rgb_or_raw="rgb", auto_exposure=0)
        self._assert_smooth_and_monotone(curve, "synthetic flog2 (rgb)")

    def test_real_fujifilm_flog2_lut_has_no_brightness_jump(self):
        name = "FLog2_to_PROVIA_65grid_V.1.00.cube"
        if not os.path.exists(os.path.join(LUT_DIR, name)):
            self.skipTest("real LUT not available")
        rgb = load_real_image() if load_real_image() is not None else make_test_image() * 0.5
        curve = self._brightness_curve(rgb, LUT_DIR, name,
                                       lut_to_log="flog2", rgb_or_raw="raw", auto_exposure=-1)
        self.assertLess(abs(curve[1] - curve[0]), 0.01, curve)
        # 見た目の LUT なので 100% は変わってよいが、途中で逆行して大きく振れない。
        steps = np.abs(np.diff(curve))
        self.assertLess(float(steps.max()), 0.06, curve)

    def test_real_srgb_lut_has_no_brightness_jump(self):
        name = "Kodak Gold 200.cube"
        if not os.path.exists(os.path.join(LUT_DIR, name)):
            self.skipTest("real LUT not available")
        rgb = load_real_image() if load_real_image() is not None else make_test_image() * 0.5
        curve = self._brightness_curve(rgb, LUT_DIR, name, stage="look", lut_to_log="sRGB")
        self.assertLess(abs(curve[1] - curve[0]), 0.01, curve)
        self.assertTrue(np.all(np.isfinite(curve)))


_REAL_IMAGE = {}


def load_real_image():
    if "img" in _REAL_IMAGE:
        return _REAL_IMAGE["img"]
    img = None
    path = os.path.expanduser("~/Pictures/IMG_5437.jpg")
    if os.path.exists(path):
        try:
            import cv2
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            bgr = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
            srgb = bgr[..., ::-1].astype(np.float32) / 255.0
            lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            img = prophoto_from_709(lin)
        except Exception:
            img = None
    _REAL_IMAGE["img"] = img
    return img


class RobustnessTest(LutTestBase):
    def test_no_nan_inf_or_negative_for_nonnegative_input(self):
        def odd_lut(x):
            return np.clip(np.stack([x[:, 0] ** 0.9, x[:, 1] * 0.95, x[:, 2] ** 1.1], axis=-1), 0, 1)
        write_cube(os.path.join(self.tmp, "odd17.cube"), 17, odd_lut)

        rng = np.random.default_rng(7)
        rgb = (rng.random((24, 32, 3)) ** 3 * 8.0).astype(np.float32)
        rgb[0, 0] = 0.0
        rgb[0, 1] = [16.0, 0.0, 0.0]
        rgb[0, 2] = [0.0, 0.0, 16.0]
        # ProPhoto 内で BT.709 の外にある色(入力色域変換で負になる)を混ぜる。
        rgb[1, 0] = [0.5, 0.0, 0.0]
        rgb[1, 1] = [0.0, 0.4, 0.0]

        for fmt in lut_color.INPUT_CHOICES:
            stage = "look" if fmt in ("None", "sRGB", "Rec709") else "input"
            for output in lut_color.OUTPUT_CHOICES:
                for level in (1, 50, 100):
                    out = run_effect(stage, self.tmp, "odd17.cube", rgb, lut_to_log=fmt,
                                     lut_output=output, lut_intensity=level,
                                     rgb_or_raw="raw", auto_exposure=-1)
                    self.assertIsNotNone(out, (fmt, output))
                    self.assertTrue(np.all(np.isfinite(out)), (fmt, output, level))
                    self.assertGreaterEqual(float(out.min()), 0.0, (fmt, output, level))


if __name__ == "__main__":
    unittest.main()
