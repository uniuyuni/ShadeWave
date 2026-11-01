"""Chiaroscuro (明暗法) と Old Master プリセットの合格条件テスト。

実装の写経ではなく、出力がこうなっていれば OK という性質だけを確かめる。
作業空間は線形 ProPhoto RGB (HDR の >1 を含む)。乱数は固定 seed。
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from cores import curve_migration
import cores.chiaroscuro as chiaroscuro
import define
import effects
import params
from effect_backends import vignette_adapter
from enums import EffectMode
from utils import preset_utils
from widgets import switch_reset_map

W, H = 512, 384
CENTER = (256.0, 192.0)
RADIUS = 150.0
FALLOFF = 2.0

PRESET_PATH = os.path.join(PROJECT_ROOT, "assets", "presets", "Old Master.json")


def _gain(light, falloff=FALLOFF):
    """光マップから実際のゲイン (全画素 1.0 の画像に掛けた結果) を取る。"""
    ones = np.ones(light.shape + (3,), dtype=np.float32)
    return chiaroscuro.apply_chiaroscuro(ones, light, falloff)[..., 0].astype(np.float64)


def _dist_map(height=H, width=W, center=CENTER):
    y, x = np.mgrid[:height, :width].astype(np.float64)
    return np.hypot(x - center[0], y - center[1])


def _portrait_depth():
    """背景 0.2、中心を含む縦長の矩形 (人物相当) 0.9。矩形は中心から上下に 1.2R 以上 (画面端まで) 伸びる。

    半幅は 0.4R: 中心から 1.2R 離れた背景の点でも、被写体から halo の広がり (1.2 × FEATHER_RATIO × R) 以上離れる幅。
    """
    depth = np.full((H, W), 0.2, dtype=np.float32)
    half_w = int(0.4 * RADIUS)
    # 画面の下端まで届く (中心から 1.2R の点が矩形の端にならないように)
    top = int(CENTER[1] - 1.5 * RADIUS)
    bottom = int(CENTER[1] + 1.5 * RADIUS)
    depth[max(top, 0):min(bottom, H), int(CENTER[0]) - half_w:int(CENTER[0]) + half_w] = 0.9
    return depth


def _depth_light(depth, height=H, width=W, center=CENTER, radius=RADIUS):
    """深度ありの光マップ。被写体の深度と幅は全体の深度から estimate_subject() で求める。"""
    ratio_center = (center[0] / width, center[1] / height)
    _, _, d_s, spread = chiaroscuro.estimate_subject(depth, radius / float(min(height, width)), ratio_center)
    return chiaroscuro.build_light_map(height, width, center, radius, depth, d_s, spread)


def _efconfig(depth_getter=None, mode=EffectMode.EXPORT, size=(W, H)):
    efconfig = effects.EffectConfig()
    efconfig.mode = mode
    efconfig.disp_info = (0, 0, size[0], size[1], 1.0)
    efconfig.get_ai_depth_map = depth_getter
    return efconfig


def _depth_getter(depth):
    return lambda space="current", allow_compute=True: depth


class LightMapGoalTest(unittest.TestCase):
    def setUp(self):
        self.light = chiaroscuro.build_light_map(H, W, CENTER, RADIUS)
        self.dist = _dist_map()

    def test_light_map_is_float32_in_unit_range(self):
        self.assertEqual(self.light.shape, (H, W))
        self.assertEqual(self.light.dtype, np.float32)
        self.assertGreaterEqual(float(self.light.min()), 0.0)
        self.assertLessEqual(float(self.light.max()), 1.0)

    def test_center_brightness_is_unchanged(self):
        # 中心から 0.4R 以内の画素は明るさが変わらない
        gain = _gain(self.light)
        inner = self.dist <= chiaroscuro.INNER_RATIO * RADIUS
        self.assertGreater(int(inner.sum()), 1000)
        self.assertLessEqual(float(np.abs(gain[inner] - 1.0).max()), 0.005)

    def test_background_is_dimmed_by_falloff_ev(self):
        # 中心から 1.6R 以上離れた画素のゲインは 2^-falloff
        gain = _gain(self.light)
        far = self.dist >= 1.6 * RADIUS
        self.assertGreater(int(far.sum()), 1000)
        rel = np.abs(gain[far] / 2.0 ** -FALLOFF - 1.0)
        self.assertLessEqual(float(rel.max()), 0.01, float(rel.max()))

    def test_gain_is_monotonic_non_increasing_outward(self):
        gain = _gain(self.light)
        cx, cy = int(CENTER[0]), int(CENTER[1])
        # 中心 -> 右端 (水平)
        horizontal = gain[cy, cx:W]
        self.assertLessEqual(float(np.diff(horizontal).max()), 1.0e-5)
        # 中心 -> 左下隅 (x を 1 画素ずつ、y は丸め。どちらも中心から遠ざかる向きなので距離は単調増加)
        xs = np.arange(cx, -1, -1)
        t = (cx - xs) / float(cx)
        ys = np.round(cy + t * (H - 1 - cy)).astype(int)
        diagonal = gain[ys, xs]
        self.assertLessEqual(float(np.diff(diagonal).max()), 1.0e-5)
        # 端に着いたときは確かに暗くなっている (単調でも平らなだけの map を弾く)
        self.assertLess(float(horizontal[-1]), 0.3)
        self.assertLess(float(diagonal[-1]), 0.3)

    def test_zero_radius_leaves_everything_lit(self):
        light = chiaroscuro.build_light_map(H, W, CENTER, 0.0)
        np.testing.assert_array_equal(light, np.ones((H, W), dtype=np.float32))

    def test_large_image_is_computed_at_reduced_resolution_and_matches(self):
        # 長辺 512 を超える画像でも、同じ構図なら小さい画像の map を拡大したものと一致する
        big = chiaroscuro.build_light_map(H * 4, W * 4, (CENTER[0] * 4, CENTER[1] * 4), RADIUS * 4)
        self.assertEqual(big.shape, (H * 4, W * 4))
        reference = cv2.resize(self.light, (W * 4, H * 4), interpolation=cv2.INTER_LINEAR)
        self.assertLessEqual(float(np.abs(big - reference).max()), 0.01)


class GainPropertyTest(unittest.TestCase):
    def setUp(self):
        self.light = chiaroscuro.build_light_map(96, 128, (64.0, 40.0), 40.0)

    def test_hue_is_preserved(self):
        # 出力/入力の比が全チャンネルで同じ (スカラーゲインだけ)
        rng = np.random.RandomState(1234)
        img = rng.uniform(0.01, 16.0, (96, 128, 3)).astype(np.float32)
        out = chiaroscuro.apply_chiaroscuro(img, self.light, 3.0)
        ratio = out.astype(np.float64) / img.astype(np.float64)
        for c in (1, 2):
            rel = np.abs(ratio[..., c] - ratio[..., 0]) / ratio[..., 0]
            self.assertLessEqual(float(rel.max()), 1.0e-5)
        # 実際に暗くなっている画素がある (何もしない実装を弾く)
        self.assertLess(float(ratio.min()), 0.2)

    def test_exposure_invariance(self):
        rng = np.random.RandomState(7)
        img = rng.uniform(0.0, 16.0, (96, 128, 3)).astype(np.float32)
        a = chiaroscuro.apply_chiaroscuro(img * 4.0, self.light, 2.5).astype(np.float64)
        b = chiaroscuro.apply_chiaroscuro(img, self.light, 2.5).astype(np.float64) * 4.0
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1.0e-12)
        self.assertLessEqual(float(rel[b > 1.0e-6].max()), 1.0e-5)

    def test_hdr_and_negative_values_are_not_clipped(self):
        img = np.zeros((96, 128, 3), dtype=np.float32)
        img[40, 64] = (8.0, 4.0, 2.0)       # 光の中心の HDR 値
        img[0, 0] = (-0.5, 0.25, 12.0)      # 背景の負値と HDR 値
        out = chiaroscuro.apply_chiaroscuro(img, self.light, 2.0)
        np.testing.assert_allclose(out[40, 64], (8.0, 4.0, 2.0), rtol=1.0e-3)
        self.assertLess(float(out[0, 0, 0]), 0.0)
        self.assertGreater(float(out[0, 0, 2]), 1.0)

    def test_zero_falloff_returns_input(self):
        img = np.random.RandomState(3).uniform(0.0, 4.0, (96, 128, 3)).astype(np.float32)
        np.testing.assert_array_equal(chiaroscuro.apply_chiaroscuro(img, self.light, 0.0), img)


class DepthSubjectTest(unittest.TestCase):
    def setUp(self):
        self.depth = _portrait_depth()
        self.light = _depth_light(self.depth)
        self.plain = chiaroscuro.build_light_map(H, W, CENTER, RADIUS)
        self.gain = _gain(self.light)
        self.plain_gain = _gain(self.plain)
        self.cx, self.cy = int(CENTER[0]), int(CENTER[1])
        # 被写体の画素 (深度 0.9) までの距離
        self.subject_dist = cv2.distanceTransform((self.depth < 0.5).astype(np.uint8), cv2.DIST_L2, 5)

    def test_subject_points_are_lit_out_to_the_reach(self):
        # 被写体の 0.8R の点は明るさが変わらない
        near = self.gain[self.cy + int(0.8 * RADIUS), self.cx]
        self.assertGreaterEqual(near, 0.99, near)

    def test_subject_at_1_2r_is_much_brighter_than_background_at_the_same_distance(self):
        r = int(1.2 * RADIUS)
        subject = self.gain[self.cy + r, self.cx]
        # 同じ距離にあって、被写体から halo の広がり以上離れた背景の点
        y, x = self.cy, self.cx + r
        away = self.subject_dist[y, x]
        self.assertGreaterEqual(away, 1.2 * chiaroscuro.FEATHER_RATIO * RADIUS, away)
        background = self.gain[y, x]
        self.assertGreaterEqual(subject, 2.0 * background, (subject, background))

    def test_far_background_is_dimmed_by_the_full_falloff(self):
        # 中心から R 以上、被写体から 2 × FEATHER_RATIO × R 以上離れた背景は 2^-falloff
        y, x = self.cy, W - 7
        self.assertGreaterEqual(_dist_map()[y, x], RADIUS)
        self.assertGreaterEqual(self.subject_dist[y, x], 2.0 * chiaroscuro.FEATHER_RATIO * RADIUS)
        self.assertAlmostEqual(self.gain[y, x] / 2.0 ** -FALLOFF, 1.0, delta=0.02)

    def test_background_is_darker_than_without_depth(self):
        # 被写体ではない背景 (中心から 0.6R の真横) は、深度なしの同じ位置より暗い
        r06 = int(0.6 * RADIUS)
        background = self.gain[self.cy, self.cx + r06]
        plain = self.plain_gain[self.cy, self.cx + r06]
        self.assertLess(background, plain * 0.9, (background, plain))

    def test_non_finite_depth_does_not_darken_or_raise(self):
        depth = self.depth.copy()
        depth[:40, :40] = np.nan
        depth[40:80, :40] = np.inf
        light = _depth_light(depth)
        self.assertTrue(np.isfinite(light).all())
        # 非有限の領域は被写体扱い: 深度なしの focus より暗くならない
        self.assertGreaterEqual(float((light[:80, :40] - self.plain[:80, :40]).min()), -1.0e-6)

    def test_uniform_depth_never_darkens_below_the_plain_spot(self):
        # 被写体と背景の区別が付かないときは、深度なしの光より暗くしない
        flat = np.full((H, W), 0.5, dtype=np.float32)
        light = _depth_light(flat)
        self.assertGreaterEqual(float((light - self.plain).min()), -1.0e-6)

    def test_three_channel_depth_is_accepted(self):
        depth3 = np.repeat(self.depth[..., None], 3, axis=2)
        light = _depth_light(depth3)
        np.testing.assert_allclose(light, self.light, atol=1.0e-6)


class DefaultCenterTest(unittest.TestCase):
    def test_default_center_with_and_without_depth(self):
        depth = np.full((300, 400), 0.2, dtype=np.float32)
        depth[20:90, 280:380] = 0.95    # 右上の手前の小物 (中心を引っ張ってはいけない)
        self.assertEqual(chiaroscuro.estimate_subject(None, 0.45)[:2], (0.5, 0.4))
        self.assertEqual(chiaroscuro.estimate_subject(depth, 0.45)[:2], (0.5, 0.4))

    def test_manual_center_is_returned_as_is(self):
        self.assertEqual(chiaroscuro.estimate_subject(None, 0.45, (0.25, 0.75))[:2], (0.25, 0.75))

    def test_foreground_object_does_not_pull_the_light_from_the_center(self):
        depth = np.full((H, W), 0.2, dtype=np.float32)
        depth[20:120, 340:480] = 0.95
        diff = effects.ChiaroscuroEffect().make_diff(
            np.ones((H, W, 3), np.float32),
            {'original_img_size': (W, H), 'chiaroscuro_falloff': FALLOFF, 'chiaroscuro_radius': 45},
            _efconfig(_depth_getter(depth)))
        self.assertGreaterEqual(float(diff[int(0.4 * H), int(0.5 * W), 0]), 0.99)


class EstimateSubjectTest(unittest.TestCase):
    def test_subject_depth_is_the_median_around_the_center(self):
        depth = _portrait_depth()
        cx, cy, d_s, spread = chiaroscuro.estimate_subject(
            depth, RADIUS / float(min(H, W)), (CENTER[0] / W, CENTER[1] / H))
        self.assertEqual((cx, cy), (CENTER[0] / W, CENTER[1] / H))
        self.assertAlmostEqual(d_s, 0.9, places=3)
        # 幅は深度全体の p5-p95 から (背景 0.2 と被写体 0.9 の差の 8%)
        self.assertAlmostEqual(spread, 0.08 * 0.7, delta=0.005)

    def test_no_depth_gives_no_subject_depth(self):
        cx, cy, d_s, spread = chiaroscuro.estimate_subject(None, 0.45)
        self.assertEqual((cx, cy), (0.5, 0.4))
        self.assertTrue(np.isnan(d_s))
        self.assertGreater(spread, 0.0)

    def test_light_map_without_subject_depth_does_not_judge_the_subject(self):
        # build_light_map は自分では推定しない: d_s が無ければ深度があっても focus だけ
        plain = chiaroscuro.build_light_map(H, W, CENTER, RADIUS)
        with_depth = chiaroscuro.build_light_map(H, W, CENTER, RADIUS, _portrait_depth())
        np.testing.assert_array_equal(plain, with_depth)


class ZoomStableSubjectTest(unittest.TestCase):
    """ズームしても、被写体の深度と中心は全体から作ったものを使い続ける。

    アプリと同じ順序で、ズームしていないプレビューで安定推定を作ってから、ズームする。
    ズーム中の "current" 深度は可視領域だけ (拡大済み) で、背景しか映らないことがある。
    """
    # 人物 (縦長の矩形) は左寄りで、右下を拡大すると背景しか映らない。
    # 画面外の被写体からの染み出し (halo) は可視領域の深度には映らないので、窓の中では 0.02 以下に収まる配置にしてある
    PERSON_CENTER = (130.0, 150.0)

    def setUp(self):
        depth = np.full((H, W), 0.2, dtype=np.float32)
        depth[20:380, 90:170] = 0.9
        self.depth = depth
        self.param = {
            'original_img_size': (W, H), 'chiaroscuro_falloff': FALLOFF, 'chiaroscuro_radius': 40,
            'chiaroscuro_center_x': self.PERSON_CENTER[0] / W, 'chiaroscuro_center_y': self.PERSON_CENTER[1] / H,
        }
        patcher = mock.patch.object(effects.config, 'get_config', side_effect=self._get_config)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _get_config(key, *args, **kwargs):
        return {'preview_width': W, 'preview_height': H}[key]

    def _preview_efconfig(self, disp_info, depth):
        efconfig = effects.EffectConfig()
        efconfig.mode = EffectMode.PREVIEW
        efconfig.disp_info = disp_info
        efconfig.get_ai_depth_map = _depth_getter(depth)
        return efconfig

    def _zoom_window(self, x0, y0, w, h):
        """元画像の (x0, y0, w, h) を、プレビューのテクスチャいっぱいに拡大した状態。"""
        scale = W / float(w)
        disp_info = (float(x0), float(y0), float(w), float(h), scale)
        visible_depth = cv2.resize(self.depth[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR)
        efconfig = self._preview_efconfig(disp_info, visible_depth)
        efconfig.is_zoomed = True
        return efconfig

    def _full_light(self, effect):
        efconfig = self._preview_efconfig((0.0, 0.0, float(W), float(H), 1.0), self.depth)
        effect.make_diff(np.ones((H, W, 3), np.float32), dict(self.param), efconfig)
        return effect._light.copy()

    def test_zoomed_background_corner_matches_the_same_part_of_the_full_frame(self):
        effect = effects.ChiaroscuroEffect()
        full = self._full_light(effect)
        x0, y0, w, h = 256, 192, 256, 192
        # 拡大した範囲に、焦点の効く場所 (focus > 0) が含まれていること (全面 0 同士の一致で通らないように)。
        # 被写体判定が誤れば light = focus になるので、focus が十分大きい範囲を選んでいる
        px = (self.PERSON_CENTER[0], self.PERSON_CENTER[1])
        focus_only = chiaroscuro.build_light_map(H, W, px, 0.40 * min(H, W))
        self.assertGreater(float(focus_only[y0:, x0:].max()), 0.05)
        effect.make_diff(np.ones((H, W, 3), np.float32), dict(self.param), self._zoom_window(x0, y0, w, h))
        zoomed = effect._light
        expected = cv2.resize(full[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR)
        self.assertEqual(zoomed.shape, expected.shape)
        self.assertLessEqual(float(np.abs(zoomed - expected).max()), 0.02)

    def test_without_the_stable_estimate_the_background_would_become_the_subject(self):
        # 比較用: ズームだけで (安定フレームを経ずに) 推定すると、背景だけの深度が被写体になって全体の map とずれる。
        # これが起きていないことが上のテストの意味になる
        full = self._full_light(effects.ChiaroscuroEffect())
        x0, y0, w, h = 256, 192, 256, 192
        effect = effects.ChiaroscuroEffect()
        effect.make_diff(np.ones((H, W, 3), np.float32), dict(self.param), self._zoom_window(x0, y0, w, h))
        expected = cv2.resize(full[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR)
        self.assertGreater(float(np.abs(effect._light - expected).max()), 0.05)

    def test_default_center_and_subject_depth_survive_zoom(self):
        param = {k: v for k, v in self.param.items() if not k.startswith('chiaroscuro_center')}
        effect = effects.ChiaroscuroEffect()
        efconfig = self._preview_efconfig((0.0, 0.0, float(W), float(H), 1.0), self.depth)
        effect.make_diff(np.ones((H, W, 3), np.float32), dict(param), efconfig)
        stable_value = effect._center_estimate.value
        self.assertEqual(stable_value, chiaroscuro.estimate_subject(self.depth, 0.40))
        x0, y0, w, h = 256, 192, 256, 192
        effect.make_diff(np.ones((H, W, 3), np.float32), dict(param), self._zoom_window(x0, y0, w, h))
        # 可視領域だけの深度 (背景のみ) から作り直さず、全体から作った中心と被写体の深度を使い続ける
        self.assertEqual(effect._center_estimate.value, stable_value)
        self.assertTrue(np.isfinite(effect._light).all())

    def test_radius_change_while_zoomed_keeps_working(self):
        effect = effects.ChiaroscuroEffect()
        full = self._full_light(effect)
        x0, y0, w, h = 256, 192, 256, 192
        zoomed = self._zoom_window(x0, y0, w, h)
        diff = effect.make_diff(np.ones((H, W, 3), np.float32), dict(self.param, chiaroscuro_radius=41), zoomed)
        self.assertIsNotNone(diff)
        self.assertTrue(np.isfinite(diff).all())
        self.assertEqual(effect._center_estimate.value[2], effect._center_estimate.stable_value[2])

    def test_center_outside_the_zoomed_image_does_not_crash(self):
        effect = effects.ChiaroscuroEffect()
        self._full_light(effect)
        # 中心 (130, 150) が映らない右端の狭い範囲を拡大 (半径の外なので全面が背景)
        diff = effect.make_diff(np.ones((H, W, 3), np.float32), dict(self.param),
                                self._zoom_window(448, 300, 64, 48))
        self.assertIsNotNone(diff)
        self.assertTrue(np.isfinite(diff).all())
        self.assertAlmostEqual(float(diff[..., 0].mean()), 2.0 ** -FALLOFF, delta=0.01)


class CoordinateConsistencyTest(unittest.TestCase):
    """プレビュー / 書き出し / ズームで、光が画像上の同じ位置に載る。"""
    FW, FH = 2000, 1500
    RATIO = (0.5, 0.4, 0.45)

    def _map(self, size, disp_info, crop_rect, offset=(0.0, 0.0)):
        cx, cy, r = effects._crop_ratio_to_image_px(
            self.RATIO[0], self.RATIO[1], self.RATIO[2], disp_info, crop_rect, offset)
        return chiaroscuro.build_light_map(size[1], size[0], (cx, cy), r)

    def setUp(self):
        full = (0.0, 0.0, float(self.FW), float(self.FH))
        self.crop_rect = full
        self.export = self._map((self.FW, self.FH), (0, 0, self.FW, self.FH, 1.0), full)

    def test_preview_matches_export(self):
        # 書き出しの map を 1/2 に縮小したものと、プレビュー (scale 0.5) の map が一致する
        pw, ph = self.FW // 2, self.FH // 2
        preview = self._map((pw, ph), (0, 0, self.FW, self.FH, 0.5), self.crop_rect)
        reduced = cv2.resize(self.export, (pw, ph), interpolation=cv2.INTER_AREA)
        self.assertLessEqual(float(np.abs(preview - reduced).max()), 0.02)
        # 光が実際に載っている (全面 1 や全面 0 の map で一致しても意味がない)
        self.assertGreater(float(preview.max() - preview.min()), 0.9)

    def test_zoom_matches_the_same_part_of_export(self):
        # crop の右下 1/4 を scale 1.0 で表示した map が、書き出しの map の該当部分と一致する
        zw, zh = self.FW // 2, self.FH // 2
        zoom = self._map((zw, zh), (self.FW / 2.0, self.FH / 2.0, zw, zh, 1.0), self.crop_rect)
        part = self.export[zh:, zw:]
        self.assertEqual(zoom.shape, part.shape)
        self.assertLessEqual(float(np.abs(zoom - part).max()), 0.02)

    def test_cropped_image_matches_the_same_part_of_the_uncropped_export(self):
        # crop 矩形が原画の一部なら、中心と半径は crop に対する比率で決まる
        crop = (400.0, 300.0, 1600.0, 1200.0)
        cw, ch = 1200, 900
        cropped = self._map((cw, ch), (400, 300, cw, ch, 1.0), crop)
        cx, cy, r = effects._crop_ratio_to_image_px(
            self.RATIO[0], self.RATIO[1], self.RATIO[2], (0, 0, self.FW, self.FH, 1.0), crop, (0.0, 0.0))
        # 原画座標での中心は crop の (0.5, 0.4) の位置、半径は crop の短辺の 45%
        self.assertAlmostEqual(cx, 400 + 0.5 * 1200, places=3)
        self.assertAlmostEqual(cy, 300 + 0.4 * 900, places=3)
        self.assertAlmostEqual(r, 0.45 * 900, places=3)
        # 画像上の位置: crop 画像の中で中心が (0.5, 0.4) に来ている (最も明るい点の重心)
        ys, xs = np.nonzero(cropped >= 0.999)
        self.assertAlmostEqual(float(xs.mean()) / cw, 0.5, delta=0.01)
        self.assertAlmostEqual(float(ys.mean()) / ch, 0.4, delta=0.01)

    def test_offset_moves_the_light_with_the_texture_offset(self):
        # プレビューの表示オフセット分、光も同じだけずれる
        a = self._map((600, 400), (0, 0, self.FW, self.FH, 0.2), self.crop_rect, offset=(0.0, 0.0))
        b = self._map((600, 400), (0, 0, self.FW, self.FH, 0.2), self.crop_rect, offset=(20.0, 10.0))
        shifted = np.roll(a, (10, 20), axis=(0, 1))
        inner = (slice(80, 320), slice(100, 500))
        self.assertLessEqual(float(np.abs(b[inner] - shifted[inner]).max()), 0.02)


class ChiaroscuroEffectTest(unittest.TestCase):
    def _param(self, **kw):
        param = {'original_img_size': (W, H), 'chiaroscuro_falloff': FALLOFF, 'chiaroscuro_radius': 45}
        param.update(kw)
        return param

    def _img(self):
        return np.full((H, W, 3), 1.0, dtype=np.float32)

    def test_registered_after_opf_and_before_exposure(self):
        lv2_keys = list(effects.create_effects()[2].keys())
        self.assertIn('chiaroscuro', lv2_keys)
        self.assertGreater(lv2_keys.index('chiaroscuro'), lv2_keys.index('opf'))
        self.assertLess(lv2_keys.index('chiaroscuro'), lv2_keys.index('exposure'))

    def test_switch_reset_target(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertEqual(targets["switch_chiaroscuro"], (2, "chiaroscuro", None))

    def test_has_upstream_effects_like_other_estimating_effects(self):
        effect = effects.create_effects()[2]['chiaroscuro']
        self.assertGreater(len(effect.upstream_effects), 5)
        self.assertNotIn(effect, effect.upstream_effects)

    def test_noop_when_falloff_is_zero(self):
        diff = effects.ChiaroscuroEffect().make_diff(
            self._img(), self._param(chiaroscuro_falloff=0), _efconfig())
        self.assertIsNone(diff)

    def test_noop_when_switch_is_off(self):
        diff = effects.ChiaroscuroEffect().make_diff(
            self._img(), self._param(switch_chiaroscuro=False), _efconfig())
        self.assertIsNone(diff)

    def test_default_param_is_a_noop(self):
        # 既定 (Falloff 0) では何も起こらない
        effect = effects.ChiaroscuroEffect()
        self.assertEqual(effect.get_param_dict({})['chiaroscuro_falloff'], 0)
        self.assertIsNone(effect.make_diff(self._img(), {'original_img_size': (W, H)}, _efconfig()))

    def test_param_keys_are_only_the_ui_ones(self):
        keys = set(effects.ChiaroscuroEffect().get_param_dict({}).keys())
        self.assertEqual(keys, {'switch_chiaroscuro', 'chiaroscuro_falloff', 'chiaroscuro_radius'})

    def test_works_without_a_depth_map(self):
        getters = [
            None,
            lambda space="current", allow_compute=True: None,
            self._raising_getter,
        ]
        reference = None
        for getter in getters:
            diff = effects.ChiaroscuroEffect().make_diff(
                self._img(), self._param(), _efconfig(getter))
            self.assertIsNotNone(diff)
            self.assertEqual(diff.shape, (H, W, 3))
            self.assertTrue(np.isfinite(diff).all())
            if reference is None:
                reference = diff
            np.testing.assert_array_equal(diff, reference)

        # focus だけの結果: 既定の中心 (0.5, 0.4)・半径 crop 短辺の 45% の光マップと一致する
        light = chiaroscuro.build_light_map(H, W, (0.5 * W, 0.4 * H), 0.45 * H)
        expected = chiaroscuro.apply_chiaroscuro(self._img(), light, FALLOFF)
        np.testing.assert_allclose(reference, expected, rtol=1.0e-5)

    @staticmethod
    def _raising_getter(space="current", allow_compute=True):
        raise RuntimeError("depth is not ready")

    def test_background_is_dimmed_and_center_is_kept(self):
        diff = effects.ChiaroscuroEffect().make_diff(self._img(), self._param(), _efconfig())
        cx, cy = int(0.5 * W), int(0.4 * H)
        self.assertAlmostEqual(float(diff[cy, cx, 0]), 1.0, delta=0.005)
        self.assertAlmostEqual(float(diff[H - 1, 0, 0]) / 2.0 ** -FALLOFF, 1.0, delta=0.05)

    def test_hdr_values_are_kept(self):
        img = self._img() * 8.0
        diff = effects.ChiaroscuroEffect().make_diff(img, self._param(), _efconfig())
        cx, cy = int(0.5 * W), int(0.4 * H)
        self.assertAlmostEqual(float(diff[cy, cx, 0]), 8.0, delta=0.05)

    def test_manual_center_in_param_wins_over_the_default(self):
        depth = np.full((H, W), 0.2, dtype=np.float32)
        depth[:100, 300:] = 0.9
        diff = effects.ChiaroscuroEffect().make_diff(
            self._img(), self._param(chiaroscuro_center_x=0.25, chiaroscuro_center_y=0.75),
            _efconfig(_depth_getter(depth)))
        brightest = np.argwhere(diff[..., 0] >= diff[..., 0].max() - 1.0e-4)
        by, bx = brightest.mean(axis=0)
        self.assertAlmostEqual(bx / W, 0.25, delta=0.08)
        self.assertAlmostEqual(by / H, 0.75, delta=0.08)

    def test_changing_the_parameters_changes_the_result(self):
        effect = effects.ChiaroscuroEffect()
        first = effect.make_diff(self._img(), self._param(), _efconfig())
        first = np.array(first)
        second = effect.make_diff(self._img(), self._param(chiaroscuro_falloff=4.0), _efconfig())
        self.assertGreater(float(np.abs(first - second).max()), 0.05)
        third = effect.make_diff(self._img(), self._param(chiaroscuro_falloff=4.0, chiaroscuro_radius=20), _efconfig())
        self.assertGreater(float(np.abs(np.array(second) - third).max()), 0.05)

    def test_effect_is_exposure_invariant(self):
        rng = np.random.RandomState(5)
        img = rng.uniform(0.0, 16.0, (H, W, 3)).astype(np.float32)
        a = effects.ChiaroscuroEffect().make_diff(img * 4.0, self._param(), _efconfig())
        b = effects.ChiaroscuroEffect().make_diff(img, self._param(), _efconfig())
        rel = np.abs(a.astype(np.float64) - 4.0 * b.astype(np.float64)) / np.maximum(4.0 * b, 1.0e-6)
        self.assertLessEqual(float(rel[b > 1.0e-3].max()), 1.0e-5)


class StoredCropRectTest(unittest.TestCase):
    """アプリが保存する形式 (crop_rect は max(original_img_size) で正規化) の param でも光が crop の正しい位置に載る。"""

    def _run(self, crop, image_size):
        iw, ih = image_size
        param = {'original_img_size': (600, 400), 'chiaroscuro_falloff': FALLOFF, 'chiaroscuro_radius': 40}
        params.set_crop_rect(param, crop)
        efconfig = _efconfig(None, size=(iw, ih))
        efconfig.disp_info = (float(crop[0]), float(crop[1]), float(iw), float(ih), 1.0)
        diff = effects.ChiaroscuroEffect().make_diff(np.ones((ih, iw, 3), np.float32), param, efconfig)
        self.assertIsNotNone(diff)
        return diff[..., 0].astype(np.float64)

    def _check(self, gain, iw, ih):
        # crop 比率 (0.5, 0.4) の点は明るさが変わらず、中心から R 以上離れた隅は 2^-falloff
        self.assertGreaterEqual(gain[int(0.4 * ih), int(0.5 * iw)], 0.99)
        radius = 0.40 * min(iw, ih)
        center = (0.5 * iw, 0.4 * ih)
        for x, y in ((0, ih - 1), (iw - 1, ih - 1)):
            self.assertGreaterEqual(np.hypot(x - center[0], y - center[1]), 1.6 * radius)
            self.assertAlmostEqual(gain[y, x] / 2.0 ** -FALLOFF, 1.0, delta=0.01)

    def test_full_frame_crop(self):
        self._check(self._run((0, 0, 600, 400), (600, 400)), 600, 400)

    def test_real_crop(self):
        self._check(self._run((100, 50, 500, 350), (400, 300)), 400, 300)


class OldMasterPresetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preset = preset_utils.load_preset_json(PRESET_PATH)
        with open(PRESET_PATH, encoding="utf-8") as f:
            cls.raw = json.load(f)

    def test_file_has_the_same_shape_as_a_saved_preset(self):
        expected = preset_utils.build_preset_dict({})
        self.assertEqual(set(self.raw.keys()), set(expected.keys()))
        # 古すぎるとカーブ軸の移行 (load_preset_json) が走ってしまうので、移行の基準版より古くないことだけ確かめる
        self.assertGreaterEqual(curve_migration.parse_version(self.raw["version"]),
                                curve_migration.parse_version(curve_migration.CURVE_AXIS_VERSION))
        self.assertEqual(self.raw["preset_version"], preset_utils.PRESET_VERSION)
        self.assertIsNone(self.raw["mask2"])

    def test_every_key_exists_in_some_effect(self):
        # キー名のタイプミスは、読み込んでも何も起こらないだけで気付けない
        known = set()
        for level in effects.create_effects():
            for effect in level.values():
                try:
                    known.update(effect.get_param_dict({}).keys())
                except TypeError:
                    continue
        self.assertGreater(len(known), 100)
        unknown = sorted(k for k in self.preset if k not in known)
        self.assertEqual(unknown, [])

    def test_values_are_what_old_master_needs(self):
        p = self.preset
        self.assertTrue(p['switch_chiaroscuro'])
        self.assertTrue(0 < p['chiaroscuro_falloff'] <= 4)
        self.assertTrue(10 <= p['chiaroscuro_radius'] <= 100)
        self.assertEqual(p['harmony_key'], 'Custom')
        self.assertTrue(0 < p['harmony_unify'] <= 100)
        self.assertTrue(0 < p['harmony_glaze'] <= 100)
        # 青・緑・水色の彩度を落とす
        for key in ('hls_green_sat', 'hls_cyan_sat', 'hls_blue_sat'):
            self.assertLess(p[key], 0, key)
        # 低キー: シャドウは持ち上げない
        self.assertLessEqual(p['shadow'], 0)
        self.assertLess(p['midtone'], 0)
        self.assertLess(p['clarity'], 0)
        self.assertLess(p['texture'], 0)

    def test_vignette_sign_darkens_the_edges(self):
        mask = vignette_adapter.create_vignette_mask(
            200, 300, self.preset['vignette_radius_percent'], (0, 0, 300, 200, 1.0),
            (0, 0, 300, 200), (0, 0), (100 - self.preset['vignette_softness']) / 100.0 * 3.0 + 1.0)
        img = np.full((200, 300, 3), 0.5, dtype=np.float32)
        out = vignette_adapter.apply_vignette_mask(img, mask, self.preset['vignette_intensity'])
        self.assertAlmostEqual(float(out[100, 150, 0]), 0.5, delta=0.01)
        self.assertLess(float(out[0, 0, 0]), 0.5 * 0.8)
        self.assertGreater(float(out[0, 0, 0]), 0.0)

    def test_preset_param_makes_the_effect_work(self):
        param = dict(self.preset, original_img_size=(W, H))
        diff = effects.ChiaroscuroEffect().make_diff(np.ones((H, W, 3), np.float32), param, _efconfig())
        self.assertIsNotNone(diff)
        self.assertLess(float(diff[H - 1, 0, 0]), 0.7)


class InstallBundledPresetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="chiaroscuro_presets_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.dst = os.path.join(self.tmp, "user_presets")

    def test_bundled_old_master_is_copied(self):
        copied = preset_utils.install_bundled_presets(dst_dir=self.dst)
        self.assertIn("Old Master.json", copied)
        installed = os.path.join(self.dst, "Old Master.json")
        self.assertTrue(os.path.isfile(installed))
        self.assertEqual(preset_utils.load_preset_json(installed), preset_utils.load_preset_json(PRESET_PATH))

    def test_existing_file_is_not_overwritten(self):
        preset_utils.install_bundled_presets(dst_dir=self.dst)
        installed = os.path.join(self.dst, "Old Master.json")
        with open(installed, "w", encoding="utf-8") as f:
            f.write('{"edited": "by the user"}')
        copied = preset_utils.install_bundled_presets(dst_dir=self.dst)
        self.assertEqual(copied, [])
        with open(installed, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"edited": "by the user"}')

    def test_only_json_files_are_copied_and_other_presets_are_kept(self):
        src = os.path.join(self.tmp, "bundled")
        os.makedirs(src)
        for name in ("A.json", "B.json", "notes.txt"):
            with open(os.path.join(src, name), "w", encoding="utf-8") as f:
                f.write(name)
        os.makedirs(self.dst)
        with open(os.path.join(self.dst, "A.json"), "w", encoding="utf-8") as f:
            f.write("mine")
        copied = preset_utils.install_bundled_presets(dst_dir=self.dst, src_dir=src)
        self.assertEqual(copied, ["B.json"])
        self.assertEqual(sorted(os.listdir(self.dst)), ["A.json", "B.json"])
        with open(os.path.join(self.dst, "A.json"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "mine")

    def test_missing_source_directory_is_harmless(self):
        copied = preset_utils.install_bundled_presets(
            dst_dir=self.dst, src_dir=os.path.join(self.tmp, "nothing_here"))
        self.assertEqual(copied, [])

    def test_default_source_is_the_assets_directory(self):
        self.assertEqual(
            os.path.realpath(preset_utils.get_bundled_preset_dir()),
            os.path.realpath(os.path.join(PROJECT_ROOT, "assets", "presets")))


if __name__ == "__main__":
    unittest.main()
