"""SDR 書き出し (EXR 以外) の色相保存 clip のゴールテスト。"""
import os
import pathlib
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # export は相対パス icc/ を読む

import numpy as np
from _perf import perf

try:
    import export
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

KEY = 'export_hue_preserving_clip'


def _cfg(enabled):
    def get_config(key):
        if key == KEY:
            return enabled
        raise KeyError(key)   # cat などは export 側の except で既定値になる
    return mock.patch.object(export.config, 'get_config', side_effect=get_config)


def _convert(img, fmt, profile, enabled):
    with _cfg(enabled):
        return export._convert_export_color(img.copy(), fmt, profile)


# --- 実装に依存しない検証用の定数 ---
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
_BRADFORD_D65_D50 = np.linalg.inv(_BRADFORD_D50_D65)
_OK_M1 = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                   [0.0329845436, 0.9293118715, 0.0361456387],
                   [0.0482003018, 0.2643662691, 0.6338517070]])
_OK_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])


# WideGamut RGB.icc の rXYZ/gXYZ/bXYZ (D50 PCS, s15Fixed16 の値をそのまま写したもの)
_M_WIDEGAMUT_D50 = np.array([[0.71646118, 0.10099792, 0.14674377],
                             [0.25871277, 0.72471619, 0.01657104],
                             [0.00000000, 0.05120850, 0.77369690]])


def _dec_srgb(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _dec_gamma(g):
    return lambda v: np.power(v, g)


def _dec_bt2020_icc(v):
    # ITU-R BT.2020.icc の rTRC (parametric type 4) をそのまま写したもの
    g, a, b, c, d = 2.220001220703125, 0.9099884033203125, 0.0900115966796875, 0.22222900390625, 0.0810699462890625
    return np.where(v >= d, (a * v + b) ** g, c * v)


# プロファイル -> (D65 順応済み RGB→XYZ, transfer の逆)
_PROFILES = {
    'sRGB IEC61966-2.1': (_M_SRGB, _dec_srgb),
    'Display P3': (_M_P3, _dec_srgb),
    'Adobe RGB (1998)': (_M_ADOBE, _dec_gamma(2.19921875)),
    'ProPhoto RGB': (_BRADFORD_D50_D65 @ _M_PROPHOTO_D50, _dec_gamma(1.796875)),
    'ITU-R BT.2020': (_M_2020, _dec_bt2020_icc),
}


def _bradford_to_d65(m):
    """行列 m の白 (m @ [1,1,1]) をちょうど D65 に写す Bradford 順応後の RGB→XYZ。"""
    cone = np.array([[0.8951, 0.2664, -0.1614],
                     [-0.7502, 1.7135, 0.0367],
                     [0.0389, -0.0685, 1.0296]])
    d65 = np.array([0.95047, 1.0, 1.08883])
    src_rgb = cone @ (m @ np.ones(3))
    dst_rgb = cone @ d65
    return np.linalg.inv(cone) @ np.diag(dst_rgb / src_rgb) @ cone @ m


_WIDEGAMUT = (_bradford_to_d65(_M_WIDEGAMUT_D50), _dec_gamma(2.19921875))


def _analyse(lin, m):
    xyz = lin @ m.T
    lms = xyz @ _OK_M1.T
    lab = np.cbrt(lms) @ _OK_M2.T
    return xyz[:, 1], lab, lms


def _hue_deg(lab):
    return np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))


def _random_prophoto(n=20000, seed=77):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 2.5, (1, n, 3)).astype(np.float32)


class ExrUntouchedTest(unittest.TestCase):
    def test_exr_identical_on_off(self):
        img = _random_prophoto(5000)
        img[0, :10] = -0.2
        on = _convert(img, '.EXR', 'sRGB IEC61966-2.1', True)
        off = _convert(img, '.EXR', 'sRGB IEC61966-2.1', False)
        np.testing.assert_array_equal(on, off)
        self.assertGreater(float(on.max()), 1.0)       # > 1 が保たれている

    def test_unset_config_equals_off_and_missing_matrix_falls_back(self):
        img = _random_prophoto(3000)
        off = _convert(img, '.TIF', 'Display P3', False)
        with mock.patch.object(export.config, 'get_config', side_effect=TypeError):
            unset = export._convert_export_color(img.copy(), '.TIF', 'Display P3')
        np.testing.assert_array_equal(unset, off)
        with mock.patch.object(export, '_export_profile_rgb_to_xyz_d65', return_value=None):
            fallback = _convert(img, '.TIF', 'Display P3', True)
        np.testing.assert_array_equal(fallback, off)


class HueGoalTest(unittest.TestCase):
    def _check(self, profile, m, dec, report):
        img = _random_prophoto()
        lin_in = export._convert_to_profile_linear(img, profile).reshape(-1, 3).astype(np.float64)
        on = _convert(img, '.TIF', profile, True).reshape(-1, 3)
        off = _convert(img, '.TIF', profile, False).reshape(-1, 3)
        self.assertTrue(np.all((on >= 0.0) & (on <= 1.0)))

        mx = lin_in.max(axis=1)
        inside = mx <= 1.0
        np.testing.assert_array_equal(on[inside], off[inside])

        y_in, lab_in, lms_in = _analyse(np.maximum(lin_in, 0.0), m)
        y_out, lab_out, _ = _analyse(dec(on.astype(np.float64)), m)
        chroma = np.hypot(lab_in[:, 1], lab_in[:, 2])
        sel = (mx > 1.0) & (y_in < 0.99) & (chroma > 0.02) & (lms_in >= 0).all(axis=1)
        self.assertGreater(int(sel.sum()), 1000)
        dh = np.abs((_hue_deg(lab_out[sel]) - _hue_deg(lab_in[sel]) + 180.0) % 360.0 - 180.0)
        dy = np.abs(y_out[sel] / y_in[sel] - 1.0)
        # 従来の clip がどれだけずれていたか (テストが意味を持つことの確認)
        _, lab_old, _ = _analyse(dec(off.astype(np.float64)), m)
        dh_old = np.abs((_hue_deg(lab_old[sel]) - _hue_deg(lab_in[sel]) + 180.0) % 360.0 - 180.0)
        msg = (f"{profile}: n={int(sel.sum())} hue p99={np.percentile(dh, 99):.3f} max={dh.max():.3f}deg "
               f"Y_rel_max={dy.max():.2e} (old clip hue median={np.median(dh_old):.2f} p99={np.percentile(dh_old, 99):.2f})")
        report.append(msg)
        self.assertLessEqual(float(np.percentile(dh, 99)), 0.5, msg)
        self.assertLessEqual(float(dh.max()), 1.5, msg)
        self.assertLessEqual(float(dy.max()), 0.005, msg)
        self.assertGreater(float(np.median(dh_old)), float(np.median(dh)), msg)

    def test_hue_goal_known_profiles(self):
        report = []
        for profile, (m, dec) in _PROFILES.items():
            with self.subTest(profile=profile):
                self._check(profile, m, dec, report)
        print("\n" + "\n".join(report))

    def test_hue_goal_icc_matrix_path(self):
        names = [n for n in export.get_available_icc_profiles()
                 if export._profile_colourspace_name(n) not in export.colour_functions.RGB_COLOURSPACES]
        if 'WideGamut RGB' not in names:
            self.skipTest(f"no ICC profile outside RGB_COLOURSPACES with a known matrix (got {names})")
        report = []
        m, dec = _WIDEGAMUT
        self._check('WideGamut RGB', m, dec, report)
        print("\n" + "\n".join(report))


@perf
class ExportTimingReport(unittest.TestCase):
    def test_timing_report(self):
        import time
        rng = np.random.default_rng(5)
        img = rng.uniform(0.0, 0.8, (4000, 6000, 3)).astype(np.float32)
        sel = rng.random((4000, 6000)) < 0.10
        img[sel] = rng.uniform(0.9, 2.5, (int(sel.sum()), 3)).astype(np.float32)
        res = {}
        for enabled in (False, True):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                _convert(img, '.TIF', 'sRGB IEC61966-2.1', enabled)
                ts.append((time.perf_counter() - t0) * 1000)
            res[enabled] = min(ts)
        print(f"\n[_convert_export_color 6000x4000 ProPhoto->sRGB, ~10% over-range] "
              f"off={res[False]:.0f}ms on={res[True]:.0f}ms (both include the test-side img.copy())")


if __name__ == '__main__':
    unittest.main()
