"""プレビュー最終段の色相保存 clip (hue_preserving_clip01) のゴールテスト。"""
import pathlib
import sys
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from _perf import perf

try:
    import params
    import preview_display_post as pdp
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def _luma(c):
    return float(np.dot(np.asarray(c, dtype=np.float64), LUMA))


def _srgb_decode(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _rgb_to_xyz_matrix(name):
    from effect_backends import colour_functions_reference as ref
    return np.asarray(ref.RGB_COLOURSPACES[name].RGB_to_XYZ_matrix, dtype=np.float64)


def _oklab_hue_deg(encoded_rgb, colourspace="sRGB"):
    """表示エンコード値 → 線形化 → colourspace の XYZ → OKLab の色相角 (度)。
    sRGB と Display P3 は同じ sRGB CCTF。"""
    lin = _srgb_decode(encoded_rgb)
    xyz = _rgb_to_xyz_matrix(colourspace) @ lin
    m1 = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                   [0.0329845436, 0.9293118715, 0.0361456387],
                   [0.0482003018, 0.2643662691, 0.6338517070]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    lms = np.cbrt(m1 @ xyz)
    lab = m2 @ lms
    return float(np.degrees(np.arctan2(lab[2], lab[1])))


def _linear_Y(encoded_rgb, colourspace="sRGB"):
    return float(_rgb_to_xyz_matrix(colourspace)[1] @ _srgb_decode(encoded_rgb))


def _hue_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _px(*c):
    return np.array([[list(c)]], dtype=np.float32)


class HuePreservingClipTest(unittest.TestCase):
    def test_in_range_bit_identical_to_clip01(self):
        rng = np.random.default_rng(0)
        img = rng.uniform(0.0, 1.0, (64, 96, 3)).astype(np.float32)
        img[0, 0] = 0.0
        img[0, 1] = 1.0
        img[1, 0] = [1.0, 0.5, 0.0]
        np.testing.assert_array_equal(pdp.hue_preserving_clip01(img), pdp.clip01(img))

    COLOURS = [(1.4, 0.7, 0.2), (1.1, 0.7, 0.2), (1.2, 0.9, 0.1)]

    def _check_hue_and_luma(self, colourspace):
        for c in self.COLOURS:
            src = _px(*c)
            out = pdp.hue_preserving_clip01(src, colourspace)[0, 0]
            self.assertEqual(out.dtype, np.float32)
            self.assertAlmostEqual(float(out.max()), 1.0, delta=1e-6)
            self.assertGreaterEqual(float(out.min()), 0.0)
            h_in = _oklab_hue_deg(src[0, 0], colourspace)
            d_new = _hue_diff(_oklab_hue_deg(out, colourspace), h_in)
            self.assertLessEqual(d_new, 1.0, f"{colourspace} {c}: hue diff {d_new:.3f} deg")
            # 線形光の輝度が保たれる (入力 Y < 1 の場合)
            y_in = _linear_Y(src[0, 0], colourspace)
            self.assertLess(y_in, 1.0)
            self.assertAlmostEqual(_linear_Y(out, colourspace) / y_in, 1.0, delta=1e-4)
            # 従来の per-channel clip は色相がずれる (このテストが意味を持つことの確認)
            old = pdp.clip01(src)[0, 0]
            self.assertGreater(_hue_diff(_oklab_hue_deg(old, colourspace), h_in), 2.0, f"{colourspace} {c}")

    def test_over_range_keeps_hue_and_luma_srgb(self):
        self._check_hue_and_luma("sRGB")

    def test_over_range_keeps_hue_and_luma_display_p3(self):
        self._check_hue_and_luma("Display P3")

    def test_luma_ge_one_is_white(self):
        out = pdp.hue_preserving_clip01(_px(3.0, 2.0, 1.5))[0, 0]
        np.testing.assert_array_equal(out, np.array([1, 1, 1], dtype=np.float32))

    def test_negative_and_nan_become_zero(self):
        out = pdp.hue_preserving_clip01(_px(-0.3, np.nan, 0.5))[0, 0]
        np.testing.assert_array_equal(out, np.array([0, 0, 0.5], dtype=np.float32))

    def test_monotonic_brightness(self):
        ks = np.linspace(0.5, 4.0, 400, dtype=np.float32)
        ramp = (ks[:, None] * np.array([1.0, 0.5, 0.2], dtype=np.float32))[None]
        out = pdp.hue_preserving_clip01(ramp)[0]
        y = np.array([_linear_Y(o) for o in out])
        self.assertTrue(np.all(np.diff(y) >= -1e-5))
        self.assertLessEqual(float(out.max()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(out.min()), 0.0)

    def test_in_range_pixels_untouched_inside_mixed_image(self):
        rng = np.random.default_rng(5)
        img = rng.uniform(-0.2, 1.0, (40, 50, 3)).astype(np.float32)
        img[5:10, 5:10] = [1.4, 0.7, 0.2]
        img[20, 20] = [np.inf, 0.5, 0.5]
        img[21, 21] = [np.nan, 0.5, 2.0]
        out = pdp.hue_preserving_clip01(img)
        keep = np.ones(img.shape[:2], bool)
        keep[5:10, 5:10] = False
        keep[20, 20] = keep[21, 21] = False
        np.testing.assert_array_equal(out[keep], pdp.clip01(img)[keep])
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(out.max()), 1.0)

    def test_2d_falls_back_to_clip01(self):
        img = np.array([[-0.5, 0.5, 2.0]], dtype=np.float32)
        np.testing.assert_array_equal(pdp.hue_preserving_clip01(img), pdp.clip01(img))

    def test_input_not_modified(self):
        img = np.full((4, 4, 3), 1.5, dtype=np.float32)
        before = img.copy()
        pdp.hue_preserving_clip01(img)
        np.testing.assert_array_equal(img, before)


class PrepareDisplayFrameSwitchTest(unittest.TestCase):
    def _param(self, size):
        p = {'original_img_size': (size, size)}
        params.set_disp_info(p, (0, 0, size, size, 1.0))
        return p

    def _frame(self, img, enabled, over=False, under=False, D=2):
        with mock.patch.object(pdp.config, 'get_config', return_value=enabled):
            return pdp.prepare_display_frame(
                img, self._param(img.shape[0]), crop_editing=False,
                overexposure=over, underexposure=under, hist_decimation=D)

    def test_in_range_identical_on_off(self):
        rng = np.random.default_rng(1)
        img = rng.uniform(0.0, 1.0, (50, 50, 3)).astype(np.float32)
        a, b = self._frame(img, True), self._frame(img, False)
        np.testing.assert_array_equal(a.img_draw, b.img_draw)
        np.testing.assert_array_equal(a.hist_src, b.hist_src)

    def test_hist_src_unclipped_and_same(self):
        img = np.full((40, 40, 3), [1.4, 0.7, 0.2], dtype=np.float32)
        a, b = self._frame(img, True, D=1), self._frame(img, False, D=1)
        np.testing.assert_array_equal(a.hist_src, b.hist_src)
        np.testing.assert_array_equal(a.hist_src, img)
        self.assertAlmostEqual(float(a.img_draw.max()), 1.0, delta=1e-6)

    def test_over_range_differs_when_on(self):
        img = np.full((40, 40, 3), [1.4, 0.7, 0.2], dtype=np.float32)
        on, off = self._frame(img, True), self._frame(img, False)
        np.testing.assert_array_equal(off.img_draw[0, 0], np.array([1.0, 0.7, 0.2], dtype=np.float32))
        self.assertFalse(np.array_equal(on.img_draw[0, 0], off.img_draw[0, 0]))

    def test_warning_pixels_identical_to_off(self):
        rng = np.random.default_rng(2)
        img = rng.uniform(-0.2, 2.0, (60, 60, 3)).astype(np.float32)
        img[:10, :10] = 1.5            # 全チャンネル >= 1 → 黒の警告
        img[10:20, :10] = 0.0          # 黒つぶれ → 青の警告
        on = self._frame(img, True, over=True, under=True)
        off = self._frame(img, False, over=True, under=True)
        np.testing.assert_array_equal(on.img_draw[:10, :10], np.zeros((10, 10, 3), np.float32))
        np.testing.assert_array_equal(on.img_draw[10:20, :10], off.img_draw[10:20, :10])
        np.testing.assert_array_equal(on.img_draw[10:20, :10, 2], np.ones((10, 10), np.float32))
        # 警告で塗られた画素は on/off で全く同じ
        warn = np.zeros(img.shape[:2], dtype=bool)
        warn[:20, :10] = True
        np.testing.assert_array_equal(on.img_draw[warn], off.img_draw[warn])

    def test_legacy_path_uses_switch(self):
        img = np.full((40, 40, 3), [1.4, 0.7, 0.2], dtype=np.float32)
        with mock.patch.dict('os.environ', {'PLATYPUS_DISPLAY_POST_FAST': '0'}):
            on = self._frame(img, True)
            off = self._frame(img, False)
        np.testing.assert_array_equal(off.img_draw[0, 0], np.array([1.0, 0.7, 0.2], dtype=np.float32))
        self.assertAlmostEqual(float(on.img_draw.max()), 1.0, delta=1e-6)
        self.assertGreater(float(on.img_draw[0, 0, 2]), -1.0)
        self.assertFalse(np.array_equal(on.img_draw[0, 0], off.img_draw[0, 0]))

    def test_unset_config_keeps_legacy_clip(self):
        img = np.full((40, 40, 3), [1.4, 0.7, 0.2], dtype=np.float32)
        with mock.patch.object(pdp.config, 'get_config', side_effect=TypeError):
            f = pdp.prepare_display_frame(img, self._param(40), crop_editing=False,
                                          overexposure=False, underexposure=False, hist_decimation=None)
        np.testing.assert_array_equal(f.img_draw[0, 0], np.array([1.0, 0.7, 0.2], dtype=np.float32))


# --- 実装の basis に依存しない独立な検証用の定数 (標準の行列 / CCTF) ---
_M_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]])
_M_P3 = np.array([[0.4865709, 0.2656677, 0.1982173],
                  [0.2289746, 0.6917385, 0.0792869],
                  [0.0000000, 0.0451134, 1.0439444]])
_M_ADOBE = np.array([[0.5767309, 0.1855540, 0.1881852],
                     [0.2973769, 0.6273491, 0.0752741],
                     [0.0270343, 0.0706872, 0.9911085]])
_M_2020 = np.array([[0.6369580, 0.1446169, 0.1688810],
                    [0.2627002, 0.6779981, 0.0593017],
                    [0.0000000, 0.0280727, 1.0609851]])
_M_PROPHOTO_D50 = np.array([[0.7976749, 0.1351917, 0.0313534],
                            [0.2880402, 0.7118741, 0.0000857],
                            [0.0000000, 0.0000000, 0.8252100]])
_BRADFORD_D50_D65 = np.array([[0.9555766, -0.0230393, 0.0631636],
                              [-0.0282895, 1.0099416, 0.0210077],
                              [0.0122982, -0.0204830, 1.3299098]])
_OK_M1_T = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                     [0.0329845436, 0.9293118715, 0.0361456387],
                     [0.0482003018, 0.2643662691, 0.6338517070]])
_OK_M2_T = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                     [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]])


def _dec_srgb(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _dec_709(v):
    return np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def _dec_2020(v):
    a, b = 1.09929682680944, 0.018053968510807
    return np.where(v < 4.5 * b, v / 4.5, ((v + a - 1) / a) ** (1 / 0.45))


def _dec_adobe(v):
    return v ** (563.0 / 256.0)


def _dec_prophoto(v):
    return np.where(v < 16.0 / 512.0, v / 16.0, v ** 1.8)


# 名前 -> (RGB→XYZ(D65), CCTF の逆)
_SPACES = {
    "sRGB": (_M_SRGB, _dec_srgb),
    "Display P3": (_M_P3, _dec_srgb),
    "Adobe RGB (1998)": (_M_ADOBE, _dec_adobe),
    "ProPhoto RGB": (_BRADFORD_D50_D65 @ _M_PROPHOTO_D50, _dec_prophoto),
    "Rec.2020": (_M_2020, _dec_2020),
    "Rec.709": (_M_SRGB, _dec_709),
}


def _analyse(enc, space):
    """enc: (N,3) 表示エンコード値 → (Y, OKLab(L,a,b), LMS) を独立に計算する。"""
    m, dec = _SPACES[space]
    lin = dec(np.maximum(np.asarray(enc, dtype=np.float64), 0.0))
    xyz = lin @ m.T
    lms = xyz @ _OK_M1_T.T
    lab = np.cbrt(lms) @ _OK_M2_T.T
    return xyz[:, 1], lab, lms


def _hue_deg(lab):
    return np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))


class WrapperRegressionTest(unittest.TestCase):
    """共有コア (cores/hue_clip.py) への分離前の実装で保存した出力と一致すること。"""

    def test_matches_saved_reference(self):
        ref = np.load(ROOT / "tests" / "fixtures" / "hue_clip_display_reference.npz")
        for name in ref.files:
            if not name.startswith("in_"):
                continue
            space = name[3:]
            got = pdp.hue_preserving_clip01(ref[name], space)
            np.testing.assert_allclose(got, ref["out_" + space], rtol=0, atol=1e-7, err_msg=space)


class RandomOverRangeTest(unittest.TestCase):
    """ランダムな超過色で 色相 / 輝度 / 最大チャンネル の目標が守られること (全色空間)。"""

    def test_random_colours_all_spaces(self):
        rng = np.random.default_rng(12345)
        report = []
        for space in _SPACES:
            px = rng.uniform(0.0, 1.6, (20000, 3)).astype(np.float32)
            px = px[px.max(axis=1) > 1.0]
            out = pdp.hue_preserving_clip01(px[None], space)[0]
            stats = dict(pdp.last_stats)
            self.assertLessEqual(float(out.max()), 1.0 + 1e-6)
            self.assertGreaterEqual(float(out.min()), 0.0)

            y_in, lab_in, lms_in = _analyse(px, space)
            y_out, lab_out, lms_out = _analyse(out, space)
            chroma_in = np.hypot(lab_in[:, 1], lab_in[:, 2])
            real = (lms_in >= 0).all(axis=1)
            base = y_in < 0.99

            # 実色
            sel = base & real & (chroma_in > 0.02)
            dh = np.abs((_hue_deg(lab_out[sel]) - _hue_deg(lab_in[sel]) + 180.0) % 360.0 - 180.0)
            dy = np.abs(y_out[sel] / y_in[sel] - 1.0)
            # 最大チャンネル = 1 は、同色相・同 Y の解が立方体内にあるときだけ。外に出る画素は
            # 色相と Y を守ったまま彩度を下げ、立方体の境界 (あるチャンネル = 0) に当たった点になる。
            mx_sel = out[sel].max(axis=1)
            mn_sel = out[sel].min(axis=1)
            on_boundary = (np.abs(mx_sel - 1.0) <= 1e-5) | (mn_sel <= 1e-6)
            n_cube = int((np.abs(mx_sel - 1.0) > 1e-5).sum())
            p99 = float(np.percentile(dh, 99))
            report.append(
                f"{space}: n_real={int(sel.sum())} hue p99={p99:.3f} max={dh.max():.3f}deg "
                f"Y_rel_max={dy.max():.2e} cube-limited(max<1)={n_cube} "
                f"not_on_boundary={int((~on_boundary).sum())} stats={stats}")
            with self.subTest(space=space, kind="real"):
                self.assertLessEqual(p99, 0.5, report[-1])
                self.assertLessEqual(float(dh.max()), 1.5, report[-1])
                self.assertLessEqual(float(dy.max()), 0.005, report[-1])
                self.assertTrue(bool(on_boundary.all()), report[-1])

            # 虚色 (LMS < 0): 出力は実色で Y が保たれ、最大チャンネルは 1 以下 (届かない画素は実色の境界上)
            imag = base & ~real
            if imag.any():
                dyi = np.abs(y_out[imag] / y_in[imag] - 1.0)
                mx = out[imag].max(axis=1)
                below = mx < 1.0 - 1e-5
                msg = (f"{space}: imaginary n={int(imag.sum())} min_LMS_out={lms_out[imag].min():.2e} "
                       f"Y_rel_max={dyi.max():.2e} max<1: {int(below.sum())} px")
                report.append(msg)
                with self.subTest(space=space, kind="imaginary"):
                    self.assertGreaterEqual(float(lms_out[imag].min()), -1e-6, msg)
                    self.assertLessEqual(float(dyi.max()), 0.005, msg)
                    self.assertLessEqual(float(mx.max()), 1.0 + 1e-5, msg)
                    # 最大チャンネル = 1 に届かない画素は、実色の境界 (最小 LMS ≈ 0) か
                    # RGB 立方体の境界 (あるチャンネル = 0) に張り付いていること
                    # (= 色相と Y を守ったままではそれ以上彩度を上げられない)。
                    lim = (lms_out[imag].min(axis=1) <= 1e-3) | (out[imag].min(axis=1) <= 1e-6)
                    self.assertTrue(bool(lim[below].all()), msg)
        print("\n" + "\n".join(report))


@perf
class PerformanceReport(unittest.TestCase):
    def _time(self, img, n=5):
        for _ in range(2):
            pdp.hue_preserving_clip01(img)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            pdp.hue_preserving_clip01(img)
            ts.append((time.perf_counter() - t0) * 1000)
        return min(ts), sorted(ts)[len(ts) // 2]

    def test_timing_report(self):
        rng = np.random.default_rng(3)
        base = rng.uniform(0.0, 1.0, (2000, 3000, 3)).astype(np.float32)
        typical = base.copy()
        sel = rng.random((2000, 3000)) < 0.05
        typical[sel, 0] = rng.uniform(1.0, 1.6, int(sel.sum())).astype(np.float32)
        worst = base.copy()
        worst[..., 0] = rng.uniform(1.0, 1.6, (2000, 3000)).astype(np.float32)
        none = base
        for name, im in (("no over-range", none), ("5% over-range", typical), ("100% over-range", worst)):
            mn, med = self._time(im)
            print(f"\n[hue_preserving_clip01 2000x3000x3 {name}] min={mn:.1f}ms median={med:.1f}ms")


if __name__ == '__main__':
    unittest.main()
