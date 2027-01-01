"""トーンカーブ系の x/y 軸が「表示値(sRGBエンコード + 出力段の肩)」であることのゴール判定テスト。
(3.14.0 で肩を含む表示軸に拡張。このファイルの _run_curves は肩なし=表示基準ソースの場合で、
肩ありの軸・UI との一致は test_tone_curve_display_axis.py)

- 恒等カーブは画像を変えない(HDR含む)
- 点 (0.5, 0.6) は「表示値 0.5 のグレーを表示値 0.6 にする」という意味になる
- 単調なカーブは単調な出力になり、1.0 で段差もシャドウで平らな区間もできない
- 旧(リニア軸)カーブを移行した点で、旧処理とほぼ同じ見た目になる
- 保存データは版 3.14.0 未満のときだけ、ちょうど一度だけ変換される
- Grading / LumvsLum / LumvsSat の x(輝度)は表示軸 / 知覚軸で引かれる
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import params
from cores import core, curve_axis, curve_migration, pmck_store
from effects import (CurvesEffect, EffectConfig, GradingEffect, LumvsLumEffect,
                     LumvsSatEffect)
from utils import preset_utils
from _perf import perf


def _eotf(v):
    return float(core.srgb_eotf(v))


def _oetf(x):
    return float(core.srgb_oetf(x))


def _efconfig(rgb):
    efconfig = EffectConfig()
    efconfig.disp_info = (0, 0, rgb.shape[1], rgb.shape[0], 1.0)
    return efconfig


def _run_curves(rgb, **param):
    """実際の処理経路(CurvesEffect)でトーンカーブを適用する。"""
    rgb = np.asarray(rgb, dtype=np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        out = CurvesEffect().make_diff(rgb, param, _efconfig(rgb))
    return rgb if out is None else np.asarray(out)


def _old_tonecurve(rgb, point_list, preserve_color, channel=None):
    """3.13.0 より前の処理(リニア軸のLUTを直接引く)をそのまま写したもの。"""
    lut = core.calc_point_list_to_lut(point_list)
    rgb = np.asarray(rgb, dtype=np.float32)
    if channel is not None:
        out = rgb.copy()
        out[..., channel] = core.apply_lut(rgb[..., channel], lut, overrange="scale")
        return out
    if not preserve_color:
        return core.apply_lut(rgb, lut, overrange="scale")
    y = core.cvtColorRGB2Gray(rgb)
    y_out = np.asarray(core.apply_lut(y, lut, overrange="scale"), dtype=np.float32)
    valid = y > np.float32(1e-6)
    gain = np.where(valid, y_out / np.where(valid, y, np.float32(1.0)), np.float32(1.0)).astype(np.float32)
    out = rgb * gain[..., np.newaxis]
    return np.where(valid[..., np.newaxis], out, y_out[..., np.newaxis]).astype(np.float32)


def _chart():
    """色相を一周する色見本を、暗部〜HDR(最大約64)の露出違いで並べたもの。"""
    hues = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    base = np.stack([0.55 + 0.4 * np.cos(hues),
                     0.55 + 0.4 * np.cos(hues - 2.1),
                     0.55 + 0.4 * np.cos(hues + 2.1)], -1)
    base = np.vstack([base, [[1, 1, 1], [0.5, 0.5, 0.5], [0.9, 0.1, 0.05], [0.05, 0.3, 0.9]]])
    ev = 2.0 ** np.linspace(-6, 6, 25)
    return (ev[:, None, None] * base[None, :, :]).astype(np.float32)


GREY_RAMP = np.geomspace(2.0 ** -12, 16.0, 3000).astype(np.float32)


def _ev_error(new, old, floor=2.0 ** -10):
    """新旧の出力が共に floor より明るい画素での |ΔEV|。"""
    new = np.asarray(new, dtype=np.float64).ravel()
    old = np.asarray(old, dtype=np.float64).ravel()
    m = (new > floor) & (old > floor)
    return np.abs(np.log2(new[m] / old[m]))


IDENTITIES = {
    "two_points": [(0.0, 0.0), (1.0, 1.0)],
    "diagonal_extra_points": [(0.0, 0.0), (0.2, 0.2), (0.55, 0.55), (0.8, 0.8), (1.0, 1.0)],
}


class IdentityCurveTest(unittest.TestCase):
    def test_identity_curve_leaves_hdr_image_unchanged(self):
        # OK: 恒等カーブはどのモードでも画像を変えない(HDR 約64 まで、相対 1e-5 以内)
        chart = _chart()
        grey = np.repeat(GREY_RAMP[None, :, None], 3, axis=2)
        for name, pl in IDENTITIES.items():
            for preserve in (True, False):
                for label, img in (("chart", chart), ("grey", grey)):
                    with self.subTest(curve=name, preserve=preserve, image=label):
                        out = _run_curves(img, tonecurve=pl, tonecurve_preserve_color=preserve)
                        np.testing.assert_allclose(out, img, rtol=1e-5, atol=0)

    def test_identity_curve_per_channel_leaves_image_unchanged(self):
        chart = _chart()
        for name, pl in IDENTITIES.items():
            for key, ch in (("tonecurve_red", 0), ("tonecurve_green", 1), ("tonecurve_blue", 2)):
                with self.subTest(curve=name, channel=key):
                    out = _run_curves(chart, **{key: pl})
                    np.testing.assert_allclose(out, chart, rtol=1e-5, atol=0)


class PerceptualMeaningTest(unittest.TestCase):
    POINTS = [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)]

    def test_point_moves_display_value_half_to_point_six(self):
        # OK: 点 (0.5, 0.6) は、リニア 0.2140(表示値 0.5)のグレーをリニア 0.3185(表示値 0.6)にする
        grey_in = np.full((1, 4, 3), _eotf(0.5), dtype=np.float32)
        expected = _eotf(0.6)
        self.assertAlmostEqual(_eotf(0.5), 0.2140, places=3)
        self.assertAlmostEqual(expected, 0.3185, places=3)
        for preserve in (True, False):
            with self.subTest(preserve=preserve):
                out = _run_curves(grey_in, tonecurve=self.POINTS, tonecurve_preserve_color=preserve)
                np.testing.assert_allclose(out, expected, atol=1e-3)

    def test_point_applies_to_each_single_channel_curve(self):
        grey_in = np.full((1, 4, 3), _eotf(0.5), dtype=np.float32)
        for key, ch in (("tonecurve_red", 0), ("tonecurve_green", 1), ("tonecurve_blue", 2)):
            with self.subTest(channel=key):
                out = _run_curves(grey_in, **{key: self.POINTS})
                np.testing.assert_allclose(out[..., ch], _eotf(0.6), atol=1e-3)
                others = [c for c in range(3) if c != ch]
                np.testing.assert_allclose(out[..., others], _eotf(0.5), atol=1e-5)

    def test_s_curve_placed_by_eye_does_not_darken_midtones(self):
        # OK: 知覚軸で左右対称な S 字(0.25->0.2, 0.75->0.8)は、18%グレー(表示値 0.46)の明るさをほぼ保つ
        s_curve = [(0.0, 0.0), (0.25, 0.2), (0.75, 0.8), (1.0, 1.0)]
        mid = np.full((1, 1, 3), 0.18, dtype=np.float32)
        out = _run_curves(mid, tonecurve=s_curve, tonecurve_preserve_color=True)
        self.assertAlmostEqual(float(np.log2(out[0, 0, 0] / 0.18)), 0.0, delta=0.15)


class ContinuityMonotonicityTest(unittest.TestCase):
    MONOTONE = {
        "gamma_up": [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)],
        "s_curve": [(0.0, 0.0), (0.3, 0.22), (0.7, 0.78), (1.0, 1.0)],
        "lifted_blacks": [(0.0, 0.1), (0.5, 0.6), (1.0, 0.9)],
    }

    def _outputs(self, pl, preserve):
        ramp = np.concatenate([GREY_RAMP, np.float32([1.0 - 1e-4, 1.0, 1.0 + 1e-4])])
        ramp = np.unique(ramp)
        img = np.repeat(ramp[None, :, None], 3, axis=2)
        out = _run_curves(img, tonecurve=pl, tonecurve_preserve_color=preserve)
        return ramp, out[0, :, 1]

    def test_monotone_curve_gives_monotone_output_without_jump_at_one(self):
        for name, pl in self.MONOTONE.items():
            for preserve in (True, False):
                with self.subTest(curve=name, preserve=preserve):
                    ramp, out = self._outputs(pl, preserve)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertTrue((np.diff(out) >= 0).all(), "出力が単調非減少でない")
                    below = float(out[ramp == np.float32(1.0 - 1e-4)][0])
                    at = float(out[ramp == np.float32(1.0)][0])
                    above = float(out[ramp == np.float32(1.0 + 1e-4)][0])
                    self.assertLess(abs(at - below) / at, 1e-3)
                    self.assertLess(abs(above - at) / at, 1e-3)

    def test_strictly_increasing_curve_has_no_plateau_in_shadows(self):
        # OK: 狭義単調増加のカーブなら、1e-5 以上の狭義増加入力で出力も狭義増加(階調が潰れない)
        for name in ("gamma_up", "lifted_blacks"):
            for preserve in (True, False):
                with self.subTest(curve=name, preserve=preserve):
                    ramp, out = self._outputs(self.MONOTONE[name], preserve)
                    sel = ramp > 1e-5
                    self.assertTrue((np.diff(out[sel]) > 0).all())

    def test_hdr_above_one_keeps_gradation_and_scales_with_endpoint(self):
        pl = [(0.0, 0.0), (1.0, 0.8)]
        gain = _eotf(0.8)
        x = np.float32([1.5, 4.0, 16.0, 64.0])
        out = _run_curves(np.repeat(x[None, :, None], 3, axis=2), tonecurve=pl, tonecurve_preserve_color=False)
        np.testing.assert_allclose(out[0, :, 0], x * gain, rtol=1e-5)

    @perf
    def test_24mp_luminance_curve_is_fast(self):
        # 変更: apply_curve_perceptual(LUT) は表示軸の log2 表を引く apply_tone_table に置き換わった
        table = curve_axis.build_tone_table([(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)], None)
        y = (np.random.default_rng(0).random((6000, 4000), dtype=np.float32) ** 3) * 2
        core.apply_tone_table(y[:16, :16], table)  # JIT ウォームアップ
        best = min(self._time(core.apply_tone_table, y, table) for _ in range(3))
        print(f"\n[24MP apply_tone_table] best of 3: {best * 1000:.0f} ms")
        self.assertLess(best, 0.4)

    @staticmethod
    def _time(fn, *args):
        t = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t


# 旧(リニア軸)で置いたカーブ。名前は用途
OLD_CURVES = {
    "s_curve": [(0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)],
    "s_curve_5pts": [(0.03, 0.0), (0.12, 0.05), (0.21, 0.13), (0.5, 0.49), (0.73, 0.72), (1.0, 1.0)],
    "shadow_lift": [(0.0, 0.05), (0.1, 0.25), (1.0, 1.0)],
    "shadow_lift_line": [(0.0, 0.1), (1.0, 1.0)],
    "crush": [(0.0, 0.0), (0.05, 0.0), (1.0, 1.0)],
    "crush_mid": [(0.0, 0.0), (0.02, 0.0), (0.5, 0.45), (1.0, 1.0)],
    "highlight_roll": [(0.0, 0.0), (0.18, 0.3), (1.0, 1.0)],
    "darken": [(0.0, 0.0), (0.5, 0.3), (1.0, 1.0)],
}

MIGRATION_STATS = []


class MigrationEquivalenceTest(unittest.TestCase):
    """旧処理(インラインの旧式)と、移行した点での新処理の見た目が近いこと。"""

    @classmethod
    def tearDownClass(cls):
        print("\n[migration |dEV|  (case: median / p99 / max / points old->new)]")
        for line in MIGRATION_STATS:
            print("  " + line)

    def _check(self, label, errs, n_old, n_new):
        med = float(np.median(errs))
        p99 = float(np.percentile(errs, 99))
        MIGRATION_STATS.append(f"{label}: {med:.4f} / {p99:.4f} / {float(errs.max()):.4f} / {n_old}->{n_new}")
        self.assertLess(med, 0.02, label)
        self.assertLess(p99, 0.15, label)

    def test_master_curve_matches_old_on_ramp_and_chart(self):
        grey = np.repeat(GREY_RAMP[None, :, None], 3, axis=2)
        chart = _chart()
        for name, old_pl in OLD_CURVES.items():
            new_pl = curve_migration.migrate_tone_points(old_pl, curve_migration.MODEL_LINEAR, None)
            for preserve in (True, False):
                for label, img in (("ramp", grey), ("chart", chart)):
                    with self.subTest(curve=name, preserve=preserve, image=label):
                        old = _old_tonecurve(img, old_pl, preserve)
                        new = _run_curves(img, tonecurve=new_pl, tonecurve_preserve_color=preserve)
                        self._check(f"master/{name}/{'keep' if preserve else 'rgb'}/{label}",
                                    _ev_error(new, old), len(old_pl), len(new_pl))

    def test_red_channel_curve_matches_old(self):
        chart = _chart()
        for name in ("s_curve", "shadow_lift", "crush"):
            old_pl = OLD_CURVES[name]
            new_pl = curve_migration.migrate_tone_points(old_pl, curve_migration.MODEL_LINEAR, None)
            with self.subTest(curve=name):
                old = _old_tonecurve(chart, old_pl, False, channel=0)
                new = _run_curves(chart, tonecurve_red=new_pl)
                self._check(f"red/{name}", _ev_error(new[..., 0], old[..., 0]), len(old_pl), len(new_pl))
                np.testing.assert_array_equal(new[..., 1:], chart[..., 1:])

    def test_grading_selection_curve_matches_old(self):
        # 旧: blend = clip(LUT(gray))、新: blend = clip(PCHIP(D(gray)))。重みの差 × LUM_EV(1EV) が最大の明度ずれ
        # 変更: 新しい移行関数 migrate_grading_points と表示軸の重み表(肩なし)で比べる
        old_curves = {
            "shadows": [(0.0, 1.0), (0.3, 0.2), (1.0, 0.0)],
            "highlights": [(0.0, 0.0), (0.5, 0.1), (1.0, 1.0)],
            "default_line": [(0.0, 1.0), (1.0, 0.0)],
        }
        for name, old_pl in old_curves.items():
            new_pl = curve_migration.migrate_grading_points(old_pl, curve_migration.MODEL_LINEAR, None)
            old_lut = core.calc_point_list_to_lut(old_pl)
            table = curve_axis.build_weight_table(new_pl, None)
            gray = GREY_RAMP.reshape(1, -1)
            old_w = np.clip(np.asarray(core.apply_lut(gray, old_lut), dtype=np.float64), 0, 1)
            new_w = np.clip(curve_axis.sample_weight_table(gray, table).astype(np.float64), 0, 1)
            with self.subTest(curve=name):
                self._check(f"grading/{name}", np.abs(new_w - old_w).ravel() * GradingEffect.LUM_EV,
                            len(old_pl), len(new_pl))

    def test_lum_vs_lum_and_lum_vs_sat_curves_match_old(self):
        old_pl = [(0.0, 0.5), (0.2, 0.7), (0.6, 0.35), (1.0, 0.5)]
        new_pl = curve_migration.migrate_point_list(old_pl, False)
        index = GREY_RAMP.reshape(1, -1)
        ones = np.ones_like(index)
        param = {"switch_color_curves": True}

        old_lut = core.calc_point_list_to_lut(old_pl)
        old_gain = np.asarray(core.apply_lut(index, 2.0 ** ((old_lut - 0.5) * 4.0), 1.0), dtype=np.float64)
        eff = LumvsLumEffect()
        new_gain = np.asarray(eff.make_diff([index, ones], dict(param, LumvsLum=new_pl), None), dtype=np.float64)
        self._check("LumvsLum", np.abs(np.log2(new_gain / old_gain)).ravel(), len(old_pl), len(new_pl))

        old_sat = np.asarray(core.apply_lut(index, (old_lut - 0.5) * 2.0 + 1.0, 1.0), dtype=np.float64)
        eff = LumvsSatEffect()
        new_sat = np.asarray(eff.make_diff([index, ones], dict(param, LumvsSat=new_pl), None), dtype=np.float64)
        self._check("LumvsSat(dGain as EV)", np.abs(np.log2(new_sat / old_sat)).ravel(), len(old_pl), len(new_pl))

    def test_endpoint_points_are_converted_exactly(self):
        # 元の点は (OETF(x), OETF(y)) の位置に残る(間に点が足されるだけ。値は旧カーブ上の値なので LUT 量子化程度の差)
        old_pl = OLD_CURVES["s_curve_5pts"]
        new_pl = curve_migration.migrate_tone_points(old_pl, curve_migration.MODEL_LINEAR, None)
        for x, y in old_pl:
            expected = (_oetf(x), _oetf(y))
            self.assertTrue(_has_point(new_pl, *expected), (x, y))

    def test_migrated_point_count_stays_small(self):
        for name, old_pl in OLD_CURVES.items():
            new_pl = curve_migration.migrate_tone_points(old_pl, curve_migration.MODEL_LINEAR, None)
            self.assertLessEqual(len(new_pl), len(old_pl) + 16, name)


class _FakeMaskEditor:
    def __init__(self):
        self.deserialized = None

    def serialize(self):
        return None

    def clear_mask(self):
        pass

    def deserialize(self, ser):
        self.deserialized = ser


OLD_TONE = [[0.0, 0.0], [0.5, 0.35], [1.0, 1.0]]
OLD_GRADE = [[0.0, 1.0], [0.4, 0.3], [1.0, 0.0]]


def _ser(version, mask=True):
    pp = {
        "crop_rect": (0, 0, 100, 80),
        "original_img_size": (100, 80),
        "tonecurve": [list(p) for p in OLD_TONE],
        "tonecurve_red": [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]],
        "tonecurve_green": None,
        "grading1": [list(p) for p in OLD_GRADE],
        "LumvsLum": [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]],
        "LumvsSat": [[0.0, 0.5], [0.5, 0.3], [1.0, 0.5]],
        "HuevsHue": [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]],
        "SatvsLum": [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]],
        "exposure": 0.5,
    }
    ser = {"make": "Platypus", "primary_param": pp}
    if version is not None:
        ser["version"] = version
    if mask:
        ser["mask2"] = [{
            "type": "composit",
            "effects_param": {"tonecurve": [list(p) for p in OLD_TONE],
                              "grading2": [list(p) for p in OLD_GRADE],
                              "SatvsSat": [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]]},
            "mask_list": [[{"type": "circle",
                            "effects_param": {"LumvsLum": [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]],
                                              "tonecurve_blue": [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]]}},
                           "add"]],
        }]
    return ser


def _has_point(pl, x, y, tol=2e-4):
    """点列に (x, y) の近くを通る点があるか(移行は旧カーブ上の値で点を置き直すので LUT 量子化程度の差を許す)。"""
    return any(abs(px - x) < tol and abs(py - y) < tol for px, py in pl)


def _load(ser):
    # 実運用では画像ロード済みの param に上書きマージされるため、画像寸法は先に入れておく
    param = {"crop_rect": (0, 0, 100, 80), "original_img_size": (100, 80)}
    editor = _FakeMaskEditor()
    # 他のテストが config._config を差し替えたままでも disp_info の計算で落ちないよう、プレビューサイズを固定する
    with mock.patch.object(config, "get_preview_texture_side", return_value=1024):
        params.deserialize(ser, param, editor, load_heavy=False)
    return param, editor.deserialized


class VersionGatingTest(unittest.TestCase):
    def test_old_version_is_converted_in_primary_and_mask_layers(self):
        # 変更: ゲートは 3.14.0。リニア軸(3.13.0 未満)の tone は (OETF(x), OETF(y))、grading は (OETF(x), y) の位置を通る
        for version in ("3.12.0", "3.11.6", "3.2.9", "2.0", None, "garbage"):
            with self.subTest(version=version):
                param, ser = _load(_ser(version))
                tone = param["tonecurve"]
                self.assertEqual(tone[0], [0.0, 0.0])
                self.assertTrue(_has_point(tone, _oetf(0.5), _oetf(0.35)))
                # x のみ変換: y は元の値のまま残る点がある
                g = param["grading1"]
                self.assertTrue(_has_point(g, _oetf(0.4), 0.3))
                self.assertIsNone(param["tonecurve_green"])
                # Hue/Sat を index にするカーブは触らない
                self.assertEqual(param["HuevsHue"], [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])
                self.assertEqual(param["SatvsLum"], [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])
                # LumvsLum / LumvsSat は旧リニア軸のときだけ x を知覚軸へ(従来どおり)
                self.assertTrue(_has_point(param["LumvsLum"], _oetf(0.5), 0.7))
                self.assertEqual(param["exposure"], 0.5)
                # マスクレイヤー(コンポジットの子も)
                layer = ser["mask2"][0]
                self.assertNotEqual(layer["effects_param"]["tonecurve"], OLD_TONE)
                self.assertTrue(_has_point(layer["effects_param"]["grading2"], _oetf(0.4), 0.3))
                self.assertEqual(layer["effects_param"]["SatvsSat"], [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])
                child = layer["mask_list"][0][0]["effects_param"]
                self.assertTrue(_has_point(child["LumvsLum"], _oetf(0.5), 0.7))
                self.assertTrue(_has_point(child["tonecurve_blue"], _oetf(0.5), _oetf(0.4)))
                self.assertEqual(layer["mask_list"][0][1], "add")

    def test_current_and_newer_version_is_untouched(self):
        for version in ("3.14.0", "3.14.1", "4.0.0", "3.100.0"):
            with self.subTest(version=version):
                src = _ser(version)
                param, ser = _load(src)
                self.assertEqual(param["tonecurve"], OLD_TONE)
                self.assertEqual(param["grading1"], OLD_GRADE)
                self.assertEqual(ser["mask2"][0]["effects_param"]["tonecurve"], OLD_TONE)
                self.assertEqual(ser["mask2"][0]["mask_list"][0][0]["effects_param"]["LumvsLum"],
                                 [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])

    def test_perceptual_version_converts_tone_and_grading_but_not_vs_curves(self):
        # 3.13.x: 知覚軸 PCHIP → 表示軸(新エンジン)へ。tone は x を同じ(肩なしなら OETF 軸=そのまま)位置に保ち、
        # vs 系(LumvsLum など)は 3.13.0 の形のまま
        for version in ("3.13.0", "3.13.1"):
            with self.subTest(version=version):
                param, ser = _load(_ser(version))
                self.assertTrue(_has_point(param["tonecurve"], 0.5, 0.35))
                self.assertTrue(_has_point(param["grading1"], 0.4, 0.3))
                self.assertEqual(param["LumvsLum"], [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])
                self.assertEqual(param["LumvsSat"], [[0.0, 0.5], [0.5, 0.3], [1.0, 0.5]])
                layer = ser["mask2"][0]
                self.assertEqual(layer["mask_list"][0][0]["effects_param"]["LumvsLum"], [[0.0, 0.5], [0.5, 0.7], [1.0, 0.5]])

    def test_version_comparison_is_numeric_not_lexical(self):
        self.assertTrue(curve_migration.needs_curve_migration("3.9.0"))
        self.assertTrue(curve_migration.needs_curve_migration("3.12.9"))
        self.assertTrue(curve_migration.needs_curve_migration("3.13.9"))
        self.assertFalse(curve_migration.needs_curve_migration("3.100.0"))
        self.assertFalse(curve_migration.needs_curve_migration("3.14.0"))

    def test_loading_same_dict_twice_converts_exactly_once(self):
        src = _ser("3.12.0")
        first, _ = _load(src)
        second, _ = _load(src)
        self.assertEqual(first["tonecurve"], second["tonecurve"])
        self.assertEqual(src["primary_param"]["tonecurve"], OLD_TONE, "読み込み元の dict は変更されない")
        self.assertEqual(src["mask2"][0]["effects_param"]["tonecurve"], OLD_TONE)

    def test_saved_file_carries_current_version_and_reloads_unconverted(self):
        import define
        param = {
            "original_img_size": (100, 80),
            "crop_rect": (0, 0, 100, 80),
            "tonecurve": [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)],
        }
        ser = params.serialize(param, _FakeMaskEditor())
        self.assertEqual(ser["version"], define.VERSION)
        self.assertFalse(curve_migration.needs_curve_migration(ser["version"]))
        loaded, _ = _load(ser)
        self.assertEqual(loaded["tonecurve"], [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]])

    def test_preset_file_is_converted_only_when_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            for version, converted in (("3.12.0", True), ("3.13.0", True), ("3.14.0", False), (None, True)):
                data = {"make": "Platypus", "primary_param": {"tonecurve": OLD_TONE, "grading1": OLD_GRADE,
                                                              "exposure": 0.5}, "mask2": None}
                if version is not None:
                    data["version"] = version
                path = os.path.join(tmp, "p.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                with self.subTest(version=version):
                    pp = preset_utils.load_preset_json(path)
                    self.assertEqual(pp["exposure"], 0.5)
                    if converted:
                        self.assertNotEqual(pp["tonecurve"], OLD_TONE)
                        gx = _oetf(0.4) if version != "3.13.0" else 0.4
                        self.assertTrue(_has_point(pp["grading1"], gx, 0.3))
                    else:
                        self.assertEqual(pp["tonecurve"], OLD_TONE)
                        self.assertEqual(pp["grading1"], OLD_GRADE)

    def test_preset_built_now_roundtrips_without_conversion(self):
        d = preset_utils.build_preset_dict({"tonecurve": [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)]})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            preset_utils.save_preset_json(path, d)
            pp = preset_utils.load_preset_json(path)
        self.assertEqual(pp["tonecurve"], [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]])

    def test_applying_preset_to_old_pmck_does_not_double_convert(self):
        # 古い pmck にプリセット(知覚軸)を混ぜ書きしても、プリセット値は変換されず、
        # 古い pmck 側の他のカーブは一度だけ変換される
        with tempfile.TemporaryDirectory() as tmp:
            image_path = os.path.join(tmp, "a.raf")
            old = pmck_store.empty_pmck()
            old["version"] = "3.12.0"
            old["primary_param"] = {"tonecurve": OLD_TONE, "grading1": OLD_GRADE}
            pmck_store.write_image(image_path, old)
            preset_curve = [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]]
            preset_utils.apply_partial_to_pmck_file(image_path, {"tonecurve": preset_curve})
            data = pmck_store.read_image(image_path)
        self.assertEqual(data["primary_param"]["tonecurve"], preset_curve)
        self.assertFalse(curve_migration.needs_curve_migration(data["version"]))
        self.assertTrue(_has_point(data["primary_param"]["grading1"], _oetf(0.4), 0.3))
        _, _ = _load(data)  # 読み込んでも再変換されない
        param, _ = _load(data)
        self.assertEqual(param["tonecurve"], preset_curve)


class SelectionWeightAxisTest(unittest.TestCase):
    PL = [(0.0, 1.0), (0.5, 0.3), (1.0, 0.0)]

    def test_grading_weight_at_display_value_half_equals_curve_value(self):
        # OK: 表示値 0.5(リニア 0.2140)のグレーでの選択重みは LUT(0.5) = 曲線の x=0.5 の値
        # 変更: GradingEffect.diff の LUT は表示軸の log2(gray) 重み表(curve_axis.build_weight_table)になった
        lut = core.calc_point_list_to_lut(self.PL)
        eff = GradingEffect("1")
        eff.diff = (curve_axis.build_weight_table(self.PL, None), np.ones(3, dtype=np.float32), np.float32(1.0))
        grey = np.full((2, 2, 3), _eotf(0.5), dtype=np.float32)
        _, log_lum = eff.compute_log_gains(grey)
        np.testing.assert_allclose(log_lum, float(lut[32768]), atol=2e-3)
        np.testing.assert_allclose(log_lum, 0.3, atol=2e-3)

    def test_grading_weight_for_hdr_uses_curve_end_value(self):
        lut = core.calc_point_list_to_lut(self.PL)
        eff = GradingEffect("1")
        eff.diff = (curve_axis.build_weight_table(self.PL, None), np.ones(3, dtype=np.float32), np.float32(1.0))
        for v in (1.0, 4.0, 64.0):
            _, log_lum = eff.compute_log_gains(np.full((1, 1, 3), v, dtype=np.float32))
            self.assertAlmostEqual(float(log_lum[0, 0, 0]), float(lut[-1]), places=4)  # 表の線形補間誤差(~2e-5)を許す

    def test_lum_curves_index_is_perceptual(self):
        # OK: 実輝度が表示値 0.5 の画素で、ゲインは曲線の x=0.5 の値から決まる
        index = np.full((1, 3), _eotf(0.5), dtype=np.float32)
        ones = np.ones_like(index)
        param = {"switch_color_curves": True}
        pl = [(0.0, 0.5), (0.5, 0.8), (1.0, 0.5)]
        lum = np.asarray(LumvsLumEffect().make_diff([index, ones], dict(param, LumvsLum=pl), None))
        sat = np.asarray(LumvsSatEffect().make_diff([index, ones], dict(param, LumvsSat=pl), None))
        np.testing.assert_allclose(lum, 2.0 ** ((0.8 - 0.5) * 4.0), rtol=2e-3)
        np.testing.assert_allclose(sat, (0.8 - 0.5) * 2.0 + 1.0, rtol=2e-3)

    def test_lum_curves_hdr_index_uses_end_value(self):
        index = np.float32([[1.0, 8.0]])
        ones = np.ones_like(index)
        pl = [(0.0, 0.5), (0.5, 0.8), (1.0, 0.3)]
        lum = np.asarray(LumvsLumEffect().make_diff([index, ones], {"switch_color_curves": True, "LumvsLum": pl}, None))
        np.testing.assert_allclose(lum, 2.0 ** ((0.3 - 0.5) * 4.0), rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
