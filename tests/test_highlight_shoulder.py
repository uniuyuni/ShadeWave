"""出力段 (プレビュー表示 / SDR 書き出し) のハイライト肩 (cores/highlight_shoulder.py) のゴールテスト。

Lightroom の既定レンダリングを測った tests/fixtures/lr_base_curve.npz に合っていること、
カーブが滑らかで単調なこと、EXR と設定 OFF が従来と同じこと、書き出しの 1.0 べた塗りが
なくなっていること、過露光警告が肩の白を超えた画素だけで働くこと、速いことを確かめる。
"""
import os
import pathlib
import statistics
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # export は相対パス icc/ を読む

import numpy as np
from _perf import perf

try:
    import config
    import export
    import preview_display_post as pdp
    from cores import highlight_shoulder as hs
    from cores import hue_clip
    from effect_backends import colour_functions_adapter as colour_functions
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

FIXTURE = ROOT / "tests" / "fixtures" / "lr_base_curve.npz"
PROFILE = 'sRGB IEC61966-2.1'
LUMA = np.array([0.2880402, 0.7118741, 0.0000857])   # ProPhoto RGB→XYZ の Y 行

# 既定の肩 (EV は 0.18 基準)
KNEE = 0.18 * 2.0 ** hs.DEFAULT_KNEE_EV
YW = 0.18 * 2.0 ** hs.DEFAULT_WHITE_EV


def _cfg(**values):
    """config.get_config を差し替える。指定のないキーは KeyError (未初期化と同じ)。"""
    def get_config(key):
        if key in values:
            return values[key]
        raise KeyError(key)
    return mock.patch.object(config, 'get_config', side_effect=get_config)


def _grey(values):
    v = np.asarray(values, dtype=np.float32)
    return np.ascontiguousarray(np.repeat(v[None, :, None], 3, axis=2))


def _shoulder_grey(values, **kw):
    return hs.apply_highlight_shoulder(_grey(values), **kw)[0, :, 0].astype(np.float64)


def _luma(img):
    return np.asarray(img, dtype=np.float64) @ LUMA


class LightroomMatchTest(unittest.TestCase):
    def test_matches_lightroom_base_curve(self):
        d = np.load(FIXTURE)
        ev = d['patch_ev']
        out = _shoulder_grey(d['patch_input'])
        err = np.abs(np.log2(out / d['patch_output'].astype(np.float64)))
        # Lightroom は -8EV より暗い所にだけ別の暗部の持ち上げ (toe) を持つ。これは出力段の肩の
        # 対象外 (肩は knee より暗い所を恒等にする) なので、比較範囲は -8〜+3.5EV にする。
        sel = (ev >= -8.0) & (ev <= 3.5)
        print("\n  LR fit: max |log2(ours/LR)| = %.4f EV over EV[-8, +3.5] (patches)" % err[sel].max())
        print("  LR fit: -10..-8.5EV (LR shadow toe, out of scope): %s" % np.round(err[ev < -8.0], 3))
        self.assertLessEqual(err[sel].max(), 0.05)

    def test_matches_lightroom_dense_ramp(self):
        d = np.load(FIXTURE)
        sel = (d['ramp_ev'] >= -8.0)
        out = _shoulder_grey(d['ramp_input'][sel])
        err = np.abs(np.log2(out / d['ramp_output'][sel].astype(np.float64)))
        print("\n  LR fit: max |log2(ours/LR)| = %.4f EV over the dense ramp EV[-8, +3.5]" % err.max())
        self.assertLessEqual(err.max(), 0.05)

    def test_identity_part_is_close_to_lightroom(self):
        # -6〜+0.5EV は Lightroom もほぼ恒等 (0.01EV 以内)
        d = np.load(FIXTURE)
        sel = (d['patch_ev'] >= -6.0) & (d['patch_ev'] <= 0.5)
        out = _shoulder_grey(d['patch_input'][sel])
        err = np.abs(np.log2(out / d['patch_output'][sel].astype(np.float64)))
        self.assertLessEqual(err.max(), 0.01)


class IdentityTest(unittest.TestCase):
    def test_pixels_at_or_below_knee_are_bit_identical(self):
        rng = np.random.default_rng(1)
        img = rng.uniform(-0.5, 2.0, (64, 64, 3)).astype(np.float32)
        img[0, 0] = [np.nan, 0.5, 0.5]
        img[0, 1] = [np.inf, 0.0, 0.0]
        img[0, 2] = [-np.inf, 0.0, 0.0]
        img[0, 3] = [-0.0, 0.0, 0.0]
        img[0, 4] = [-3.0, 0.01, 0.0]
        out = hs.apply_highlight_shoulder(img)
        y = _luma(img)
        below = ~(y > KNEE * 0.999)          # NaN も含む (比較が False)
        self.assertGreater(int(below.sum()), 500)
        a = img[below].view(np.uint32)
        b = out[below].view(np.uint32)
        # NaN は何でもよいが NaN のままであること。それ以外はビット一致。
        nan = np.isnan(img[below])
        np.testing.assert_array_equal(np.isnan(out[below]), nan)
        np.testing.assert_array_equal(a[~nan], b[~nan])
        # knee を超える画素は変わる (比較用に十分上のものだけ)
        above = y > YW * 0.5
        self.assertTrue(np.any(out[above] != img[above]))

    def test_input_is_not_modified_and_output_is_new(self):
        img = _grey(np.linspace(0, 4, 100))
        before = img.copy()
        out = hs.apply_highlight_shoulder(img)
        np.testing.assert_array_equal(img, before)
        self.assertIsNot(out, img)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, img.shape)


class CurvePropertiesTest(unittest.TestCase):
    def _ramp(self):
        return np.linspace(0.0, 64.0, 64001)   # 刻み 0.001

    def test_strictly_increasing(self):
        out = _shoulder_grey(self._ramp())
        self.assertTrue(np.all(np.diff(out) > 0.0))

    def test_c1_at_knee_and_white(self):
        eps = 5e-4
        for centre in (KNEE, YW):
            ys = np.array([centre - eps, centre, centre + eps])
            lo, mid, hi = _shoulder_grey(ys)
            left = (mid - lo) / eps
            right = (hi - mid) / eps
            self.assertGreater(left, 0.0)
            self.assertAlmostEqual(right / left, 1.0, delta=0.02, msg="slope jump at Y=%g" % centre)

    def test_white_is_exactly_one_and_beyond_stays_above_one(self):
        self.assertAlmostEqual(float(_shoulder_grey([YW])[0]), 1.0, delta=1e-5)
        beyond = np.linspace(YW * 1.001, 64.0, 5000)
        self.assertTrue(np.all(_shoulder_grey(beyond) > 1.0))
        below = np.linspace(KNEE, YW * 0.999, 5000)
        self.assertTrue(np.all(_shoulder_grey(below) < 1.0))

    def test_end_slope_is_positive_and_straight_beyond_white(self):
        ys = np.array([YW + 1.0, YW + 2.0, YW + 3.0, YW + 4.0])
        out = _shoulder_grey(ys)
        slopes = np.diff(out)
        self.assertTrue(np.all(slopes > 0.0))
        np.testing.assert_allclose(slopes, slopes[0], rtol=1e-3)

    def test_kernel_matches_direct_float64_curve(self):
        # 補間表を使う高速版が、直接評価した理論カーブから外れていないこと
        ys = np.concatenate([np.linspace(0.0, 64.0, 20001), KNEE + np.logspace(-6, 0, 200)])
        np.testing.assert_allclose(_shoulder_grey(ys), hs.shoulder_curve(ys), rtol=2e-6, atol=1e-7)

    def test_user_values_always_give_a_valid_curve(self):
        rng = np.random.default_rng(7)
        cases = [(-50.0, -50.0, 0.1), (50.0, 50.0, 100.0), (3.0, 0.0, 1.0), (0.0, 20.0, 10.0),
                 (float('nan'), float('inf'), float('nan')), (2.3, 2.4, 4.0), (-1.0, 6.0, 1.05),
                 (None, 'x', [1])]
        for _ in range(120):
            cases.append((rng.uniform(-6, 6), rng.uniform(-2, 12), rng.uniform(0.5, 6.0)))
        ramp = np.linspace(0.0, 64.0, 16001)   # 刻み 0.004
        eps = 2e-3   # float32 の丸め (約 1e-7) が傾き (最小 0.01) の 2% に埋もれない大きさ
        for knee_ev, white_ev, shape in cases:
            k, a, p, yw, slope = hs.shoulder_params(knee_ev, white_ev, shape)
            msg = "knee_ev=%r white_ev=%r shape=%r" % (knee_ev, white_ev, shape)
            self.assertLess(k, 1.0, msg)
            self.assertGreaterEqual(yw, 2.0 * k - 1e-12, msg)        # white は knee の 1EV 以上上
            self.assertGreater(yw, 1.0, msg)
            self.assertGreaterEqual(slope, hs.SLOPE_MIN * (1 - 1e-9), msg)   # 終端傾きが潰れない
            out = _shoulder_grey(ramp, knee_ev=knee_ev, white_ev=white_ev, shape=shape)
            self.assertTrue(np.all(np.diff(out) > 0.0), msg)         # 狭義単調増加
            self.assertAlmostEqual(float(_shoulder_grey([yw], knee_ev=knee_ev, white_ev=white_ev, shape=shape)[0]),
                                   1.0, delta=1e-5, msg=msg)
            self.assertTrue(np.all(_shoulder_grey([yw * 1.01, yw * 2.0, 64.0 + yw],
                                                  knee_ev=knee_ev, white_ev=white_ev, shape=shape) > 1.0), msg)
            for centre in (k, yw):                                    # C1
                lo, mid, hi = _shoulder_grey([centre - eps, centre, centre + eps],
                                             knee_ev=knee_ev, white_ev=white_ev, shape=shape)
                left, right = (mid - lo) / eps, (hi - mid) / eps
                self.assertAlmostEqual(right / left, 1.0, delta=0.02, msg=msg + " at %g" % centre)


class RatioPreservingTest(unittest.TestCase):
    def test_saturated_colour_keeps_channel_ratios(self):
        base = np.array([2.0, 0.3, 0.05], dtype=np.float32)
        scales = np.array([0.05, 0.3, 0.6, 1.0, 2.0, 5.0, 20.0, 100.0], dtype=np.float32)
        img = (base[None, None, :] * scales[None, :, None]).astype(np.float32)
        out = hs.apply_highlight_shoulder(img)
        self.assertTrue(np.all(out[0, 3:, 0] != img[0, 3:, 0]))   # 実際に効いている
        for c in (1, 2):
            np.testing.assert_allclose(out[0, :, c] / out[0, :, 0], img[0, :, c] / img[0, :, 0], rtol=1e-5)

    def test_negative_channels_keep_ratios_too(self):
        img = np.array([[[1.5, 0.2, -0.05], [4.0, 0.1, -0.2]]], dtype=np.float32)
        out = hs.apply_highlight_shoulder(img)
        np.testing.assert_allclose(out[0, :, 2] / out[0, :, 0], img[0, :, 2] / img[0, :, 0], rtol=1e-5)

    def test_output_luminance_follows_the_curve(self):
        px = np.array([[[1.8, 0.4, 0.1], [0.5, 2.0, 0.2], [6.0, 3.0, 0.5], [40.0, 1.0, 1.0]]], dtype=np.float32)
        for space, luma in (('ProPhoto RGB', hs.LUMA_PROPHOTO),):
            with _cfg(highlight_shoulder=True):
                out = hs.apply_highlight_shoulder_from_config(px, space, True)
            y_in = px.astype(np.float64) @ np.array(luma)
            y_out = out.astype(np.float64) @ np.array(luma)
            np.testing.assert_allclose(y_out, hs.shoulder_curve(y_in), rtol=2e-6)


class ConfigTest(unittest.TestCase):
    def _hdr(self):
        rng = np.random.default_rng(3)
        img = (rng.random((40, 50, 3)) ** 2 * 6.0).astype(np.float32)
        img[0, :8, :] = np.linspace(0, 0.18 * 2 ** 3.5, 8, dtype=np.float32)[:, None]
        return img

    def _head_export(self, img, fmt, profile, hue_clip_on=True):
        # 肩を入れる前 (HEAD) の _convert_export_color と同じ手順
        is_exr = (fmt == '.EXR')
        out = export._convert_to_profile_linear(img.copy(), profile, apply_gamut_mapping=not is_exr)
        if not is_exr:
            if hue_clip_on:
                matrix = export._export_profile_rgb_to_xyz_d65(profile)
                out = hue_clip.hue_preserving_clip_linear(out, matrix, inplace=True)
            out = export._encode_profile_transfer(out, profile)
            out = np.clip(out, 0, 1)
        return out

    def test_off_and_uninitialised_export_is_identical_to_head(self):
        img = self._hdr()
        for fmt in ('.JPG', '.TIF', '.PNG'):
            for profile in (PROFILE, 'Display P3'):
                expected = self._head_export(img, fmt, profile)
                with _cfg(export_hue_preserving_clip=True, highlight_shoulder=False):
                    got_off = export._convert_export_color(img.copy(), fmt, profile, scene_referred=True)
                with _cfg(export_hue_preserving_clip=True):      # キー無し = 未初期化と同じ
                    got_missing = export._convert_export_color(img.copy(), fmt, profile, scene_referred=True)
                np.testing.assert_array_equal(got_off, expected)
                np.testing.assert_array_equal(got_missing, expected)
        # config 全体が未初期化 (get_config が例外) でも従来どおり
        with mock.patch.object(config, 'get_config', side_effect=RuntimeError("uninitialised")):
            got = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=True)
        np.testing.assert_array_equal(got, self._head_export(img, '.TIF', PROFILE, hue_clip_on=False))

    def test_on_changes_export_but_not_below_knee(self):
        img = self._hdr()
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=True):
            on = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=True)
        off = self._head_export(img, '.TIF', PROFILE)
        self.assertFalse(np.array_equal(on, off))
        dark = _luma(img) < KNEE * 0.5
        np.testing.assert_allclose(on[dark], off[dark], atol=2e-6)

    def test_off_display_helper_returns_the_input_object(self):
        img = self._hdr()
        with _cfg(highlight_shoulder=False):
            self.assertIs(hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True), img)
        with mock.patch.object(config, 'get_config', side_effect=RuntimeError("uninitialised")):
            self.assertIs(hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True), img)
        # 輝度係数を持たない色空間には掛けない
        with _cfg(highlight_shoulder=True):
            self.assertIs(hs.apply_highlight_shoulder_from_config(img, 'Display P3', True), img)

    def test_display_chain_off_is_identical_to_head(self):
        img = self._hdr()
        param = {'original_img_size': (50, 40)}
        import params
        params.set_disp_info(param, (0, 0, 50, 40, 1.0))

        def chain(shoulder_cfg):
            with _cfg(**shoulder_cfg):
                x = hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
            x = colour_functions.display_color_transform(x, 'ProPhoto RGB', 'sRGB', 'cat16')
            return pdp.prepare_display_frame(x, param, crop_editing=False, overexposure=False, underexposure=False,
                                             hist_decimation=None, display_colourspace='sRGB').img_draw

        head = colour_functions.display_color_transform(img, 'ProPhoto RGB', 'sRGB', 'cat16')
        head = pdp.prepare_display_frame(head, param, crop_editing=False, overexposure=False, underexposure=False,
                                         hist_decimation=None, display_colourspace='sRGB').img_draw
        np.testing.assert_array_equal(chain({'highlight_shoulder': False}), head)
        np.testing.assert_array_equal(chain({}), head)
        self.assertFalse(np.array_equal(chain({'highlight_shoulder': True}), head))

    def test_user_config_values_are_used(self):
        img = _grey([0.5, 1.0, 2.0])
        with _cfg(highlight_shoulder=True, highlight_shoulder_knee_ev=1.0, highlight_shoulder_white_ev=5.0,
                  highlight_shoulder_shape=2.0):
            got = hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
        np.testing.assert_array_equal(got, hs.apply_highlight_shoulder(img, 1.0, 5.0, 2.0))
        with _cfg(highlight_shoulder=True):
            default = hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
        self.assertFalse(np.array_equal(got, default))

    def test_config_defaults_are_registered(self):
        src = (ROOT / "config.py").read_text(encoding="utf-8")
        self.assertIn("'highlight_shoulder': True", src)
        self.assertIn("'highlight_shoulder_knee_ev': %s" % hs.DEFAULT_KNEE_EV, src)
        self.assertIn("'highlight_shoulder_white_ev': %s" % hs.DEFAULT_WHITE_EV, src)
        self.assertIn("'highlight_shoulder_shape': %s" % hs.DEFAULT_SHAPE, src)


class ExrUntouchedTest(unittest.TestCase):
    def test_exr_is_identical_with_shoulder_on_and_off(self):
        rng = np.random.default_rng(5)
        img = (rng.random((30, 40, 3)) ** 2 * 8.0 - 0.1).astype(np.float32)
        for profile in (PROFILE, 'Display P3'):
            with _cfg(export_hue_preserving_clip=True, highlight_shoulder=False):
                off = export._convert_export_color(img.copy(), '.EXR', profile, scene_referred=True)
            with _cfg(export_hue_preserving_clip=True, highlight_shoulder=True):
                on = export._convert_export_color(img.copy(), '.EXR', profile, scene_referred=True)
            np.testing.assert_array_equal(on, off)
            self.assertGreater(float(on.max()), 1.0)    # HDR はそのまま


class ExportEndToEndTest(unittest.TestCase):
    def _export_tif_top(self, shoulder):
        ramp = np.linspace(0.18 * 2.0 ** -2, 0.18 * 2.0 ** 3.5, 4096, dtype=np.float32)
        img = np.ascontiguousarray(np.repeat(np.repeat(ramp[None, :, None], 8, axis=0), 3, axis=2))
        import pyvips
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=shoulder):
            conv = export._convert_export_color(img, '.TIF', PROFILE, scene_referred=True)
            vips = export._prepare_output_vips_image(conv, '.TIF', '', 0.0, False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'ramp.tif')
            vips.write_to_file(path, compression='deflate')
            back = pyvips.Image.new_from_file(path)
            arr = np.ndarray(buffer=back.write_to_memory(), dtype=np.uint16,
                             shape=[back.height, back.width, back.bands])
        return arr

    def test_highlights_are_no_longer_clipped_flat(self):
        arr = self._export_tif_top(True)
        self.assertEqual(arr.dtype, np.uint16)
        print("\n  TIF 16-bit top of ramp (+3.5EV) with shoulder: %d" % arr.max())
        self.assertLess(int(arr.max()), 65535)
        # 階調が潰れていない: ランプ終端付近の値がまだ単調に増えている
        row = arr[0, :, 1].astype(np.int64)
        self.assertGreater(int(row[-1]), int(row[-200]))
        self.assertTrue(np.all(np.diff(row) >= 0))

    def test_without_shoulder_the_top_is_clipped(self):
        arr = self._export_tif_top(False)
        top = int(arr.max())
        self.assertGreaterEqual(top, 65534)            # 1.0 (sRGB 符号化の丸めで 1 LSB 下がることがある)
        self.assertGreater(int((arr[0, :, 1] == top).sum()), 100)   # 終端の広い範囲が同じ値に張り付く


class OverexposureWarningTest(unittest.TestCase):
    def test_only_pixels_beyond_the_shoulder_white_are_flagged(self):
        import params
        flagged = np.array([1.1, 1.5, 3.0, 10.0, 40.0]) * YW
        unflagged = np.array([KNEE * 1.2, 0.5, 1.0, 2.0, 0.9 * YW, 0.98 * YW])
        ys = np.concatenate([unflagged, flagged])
        img = _grey(ys)
        img = np.repeat(img, 4, axis=0)
        h, w = img.shape[:2]
        param = {'original_img_size': (w, h)}
        params.set_disp_info(param, (0, 0, w, h, 1.0))
        with _cfg(highlight_shoulder=True, display_hue_preserving_clip=True):
            x = hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
            x = colour_functions.display_color_transform(x, 'ProPhoto RGB', 'sRGB', 'cat16')
            frame = pdp.prepare_display_frame(x, param, crop_editing=False, overexposure=True, underexposure=False,
                                              hist_decimation=None, display_colourspace='sRGB')
        draw = frame.img_draw[0]
        is_flag = np.all(draw == 0.0, axis=1)          # 警告色は黒
        np.testing.assert_array_equal(is_flag[:len(unflagged)], False)
        np.testing.assert_array_equal(is_flag[len(unflagged):], True)

    def test_without_shoulder_everything_above_one_is_flagged(self):
        # 比較用: 肩が無いと 1.0 付近以上はすべて警告になる (この変更の動機)
        import params
        img = np.repeat(_grey([0.5, 1.2, 2.0]), 4, axis=0)
        h, w = img.shape[:2]
        param = {'original_img_size': (w, h)}
        params.set_disp_info(param, (0, 0, w, h, 1.0))
        x = colour_functions.display_color_transform(img, 'ProPhoto RGB', 'sRGB', 'cat16')
        frame = pdp.prepare_display_frame(x, param, crop_editing=False, overexposure=True, underexposure=False,
                                          hist_decimation=None, display_colourspace='sRGB')
        np.testing.assert_array_equal(np.all(frame.img_draw[0] == 0.0, axis=1), [False, True, True])


class SceneReferredGateTest(unittest.TestCase):
    """シーン基準のソース (RAW フルデコード / 浮動小数点画像) だけに肩を掛ける。

    JPEG などの表示基準 (白 = 1.0) や RAW の埋め込みプレビューに掛けると白が灰色になる。
    """

    @staticmethod
    def _white_patch_pixels():
        # JPEG の白 (線形 1.0) と灰、それより暗い所。RAW でも同じ画素値を使う。
        return np.ascontiguousarray(np.repeat(np.array([1.0, 0.6, 0.3, 0.1], dtype=np.float32)[None, :, None], 3, axis=2))

    def _tif16(self, img, scene_referred):
        import pyvips
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=True):
            conv = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=scene_referred)
            vips = export._prepare_output_vips_image(conv, '.TIF', '', 0.0, False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'w.tif')
            vips.write_to_file(path, compression='deflate')
            back = pyvips.Image.new_from_file(path)
            return np.ndarray(buffer=back.write_to_memory(), dtype=np.uint16,
                              shape=[back.height, back.width, back.bands])

    def test_display_referred_source_keeps_pure_white_in_sdr_export(self):
        img = self._white_patch_pixels()
        arr = self._tif16(img, scene_referred=False)      # JPEG 相当 (config の肩は ON)
        # 白は 65535 のまま (HEAD でも sRGB 符号化の丸めで 1 LSB 下がり 65534 になるので、肩 OFF との一致でも確かめる)。
        self.assertTrue(np.all(arr[0, 0] >= 65534))
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=False):
            off = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=True)
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=True):
            gated = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=False)
        np.testing.assert_array_equal(gated, off)           # 肩 OFF と完全に同じ
        with _cfg(export_hue_preserving_clip=True, highlight_shoulder=False):
            conv = export._convert_export_color(img.copy(), '.TIF', PROFILE, scene_referred=False)
        np.testing.assert_array_equal(np.round(np.clip(conv, 0, 1) * 65535).astype(np.uint16)[0, 0], arr[0, 0])  # export now rounds (was truncation)

    def test_scene_referred_source_with_the_same_pixels_is_shouldered(self):
        img = self._white_patch_pixels()
        arr = self._tif16(img, scene_referred=True)       # RAW 相当
        self.assertLess(int(arr[0, 0, 0]), 60000)           # 白 1.0 は肩で下がる (リニア約 0.70)
        self.assertGreater(int(arr[0, 0, 0]), 50000)
        # 暗い画素 (knee 未満) は変わらない
        plain = self._tif16(img, scene_referred=False)
        self.assertEqual(int(arr[0, 3, 0]), int(plain[0, 3, 0]))

    def test_decision_helper_and_legacy_fallback(self):
        f = hs.source_is_scene_referred
        self.assertTrue(f({'scene_referred': True, 'rgb_or_raw': 'rgb'}))      # 浮動小数点 / EXR
        self.assertFalse(f({'scene_referred': False, 'rgb_or_raw': 'rgb'}))    # JPEG
        self.assertFalse(f({'scene_referred': False, 'rgb_or_raw': 'rgb', 'auto_exposure': -2.0}))  # 埋め込みプレビュー
        # 旧い param (キー無し) は rgb_or_raw で判断する
        self.assertTrue(f({'rgb_or_raw': 'raw', 'auto_exposure': 0.3}))
        self.assertFalse(f({'rgb_or_raw': 'rgb', 'auto_exposure': -2.5}))
        self.assertFalse(f({}))
        self.assertFalse(f(None))
        # 旧い RAW param でも書き出しで肩が掛かる
        img = self._white_patch_pixels()
        legacy = self._tif16(img, scene_referred=f({'rgb_or_raw': 'raw'}))
        self.assertLess(int(legacy[0, 0, 0]), 60000)

    def test_embedded_preview_colourspace_is_never_shouldered(self):
        img = self._white_patch_pixels()
        with _cfg(highlight_shoulder=True):
            self.assertIs(hs.apply_highlight_shoulder_from_config(img, 'sRGB', True), img)
            self.assertIs(hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', False), img)

    def test_scene_referred_is_not_persisted_but_is_kept_as_special(self):
        import params
        self.assertIn('scene_referred', params.SPECIAL_PARAM)
        self.assertEqual(params.delete_special_param({'scene_referred': True}), {})
        tar = {}
        params.copy_special_param(tar, {'scene_referred': True})
        self.assertEqual(tar, {'scene_referred': True})

    def test_callers_decide_from_the_param_they_render_with(self):
        # main.py は __main__ 内でしか使えないので、配線をソースで確かめる。
        export_src = (ROOT / "export.py").read_text(encoding="utf-8")
        self.assertIn("scene_referred=highlight_shoulder.source_is_scene_referred(self.param)", export_src)
        main_src = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("highlight_shoulder.source_is_scene_referred(self.primary_param)", main_src)
        # RAW のフルデコードで primary_param のフラグがプレビュー段 (False) から True に更新される
        self.assertIn("self.primary_param['scene_referred'] = param.get('scene_referred', True)", main_src)


class ImageSetFlagTest(unittest.TestCase):
    """imageset が読み込み時に param['scene_referred'] を正しく設定すること (小さい一時ファイルで)。"""

    def setUp(self):
        try:
            import pyvips
            from imageset import ImageSet
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"deps unavailable: {exc}")
        self.pyvips = pyvips
        self.ImageSet = ImageSet
        self.old_config = config._config
        self.old_size = config._preview_texture_size
        config._config = {"preview_size": 64, "cat": "cat16", "base_resolution_scale": [4096, 4096]}
        config._preview_texture_size = (64, 64)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        config._config = self.old_config
        config._preview_texture_size = self.old_size
        self.tmp.cleanup()

    def _load_rgb(self, name, array):
        path = os.path.join(self.tmp.name, name)
        self.pyvips.Image.new_from_array(array).write_to_file(path)
        param = {}
        self.ImageSet()._load_rgb(None, path, {'ImageSize': '32x24'}, param)
        return param

    def test_integer_sources_are_display_referred(self):
        rng = np.random.default_rng(0)
        a8 = (rng.random((24, 32, 3)) * 255).astype(np.uint8)
        self.assertIs(self._load_rgb('a.jpg', a8)['scene_referred'], False)
        self.assertIs(self._load_rgb('a.png', a8)['scene_referred'], False)
        self.assertIs(self._load_rgb('a8.tif', a8)['scene_referred'], False)
        a16 = (rng.random((24, 32, 3)) * 65535).astype(np.uint16)
        self.assertIs(self._load_rgb('a16.tif', a16)['scene_referred'], False)

    def test_float_tiff_is_scene_referred(self):
        rng = np.random.default_rng(1)
        f32 = (rng.random((24, 32, 3)) * 3.0).astype(np.float32)
        param = self._load_rgb('f.tif', f32)
        self.assertIs(param['scene_referred'], True)
        self.assertEqual(param['rgb_or_raw'], 'rgb')          # 露出補正の対象にはならないまま

    def test_exr_is_scene_referred(self):
        try:
            import OpenEXR  # noqa: F401
        except ImportError:
            self.skipTest("OpenEXR unavailable")
        path = os.path.join(self.tmp.name, 'e.exr')
        export._write_openexr_file(path, np.full((24, 32, 3), 2.0, dtype=np.float32))
        param = {}
        self.ImageSet()._load_exr(None, path, {'ImageSize': '32x24'}, param)
        self.assertIs(param['scene_referred'], True)

    def test_embedded_raw_preview_is_display_referred(self):
        import base64
        import cv2
        ok, jpg = cv2.imencode('.jpg', np.full((24, 32, 3), 200, dtype=np.uint8))
        self.assertTrue(ok)
        exif = {'ImageSize': '32x24', 'PreviewImage': 'base64:' + base64.b64encode(jpg.tobytes()).decode()}
        param = {}
        imgset = self.ImageSet()
        imgset._load_raw_preview(None, os.path.join(self.tmp.name, 'x.dng'), exif, param)
        self.assertEqual(param['rgb_or_raw'], 'rgb')
        self.assertIs(param['scene_referred'], False)
        self.assertEqual(imgset.color_space, 'sRGB')

    def test_raw_full_decode_sets_the_flag_true(self):
        # 実 RAW が無い環境でも確かめられるよう、フルデコードの設定箇所をソースで確かめる
        src = (ROOT / "imageset.py").read_text(encoding="utf-8")
        i = src.index("param['rgb_or_raw'] = 'raw'")
        self.assertIn("param['scene_referred'] = True", src[i:i + 400])


@perf
class PerformanceTest(unittest.TestCase):
    @staticmethod
    def _median_ms(fn, n=7):
        fn()   # ウォームアップ (JIT / スレッド起動)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    def test_3000x2000_takes_at_most_8ms(self):
        rng = np.random.default_rng(0)
        img = (rng.random((2000, 3000, 3)) * 0.4).astype(np.float32)
        frac = float((_luma(img[::8, ::8]) > KNEE).mean())
        self.assertTrue(0.4 < frac < 0.6, frac)    # 約半分が knee を超える (ランダム配置 = 分岐予測が最も外れる)
        ms = self._median_ms(lambda: hs.apply_highlight_shoulder(img))
        print("\n  3000x2000x3, %.0f%% above knee: median of 7 = %.2f ms" % (frac * 100, ms))
        self.assertLessEqual(ms, 8.0)

    def test_preview_sized_display_path_cost(self):
        rng = np.random.default_rng(1)
        img = (rng.random((1333, 2000, 3)) * 0.4).astype(np.float32)
        ms = self._median_ms(lambda: hs.apply_highlight_shoulder(img))
        print("\n  2000x1333 preview: shoulder adds median of 7 = %.2f ms" % ms)
        self.assertLessEqual(ms, 8.0)


if __name__ == '__main__':
    unittest.main()
