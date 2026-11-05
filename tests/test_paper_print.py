"""紙プリント (PaperPrintEffect、cores/paper_print.py) のゴールテスト。

紙の白と黒の濃さが出力段の肩を通したあとで設定どおりに見えること、紙は発光しないこと、階調が単調なこと、
肩の逆関数が往復できること、模様の強さが知覚の目標に合っていること、模様が元画像の座標に固定されること、
決定的であることを、最終的な出力だけで確かめる (設計書 docs/painted-look-design.md の C-12)。
"""
import importlib.util
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

try:
    import config
    import effects
    from cores import highlight_shoulder as hs
    from cores import paper_print as pp
    from enums import EffectMode
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

_cal_spec = importlib.util.spec_from_file_location('paper_print_calibrate', ROOT / 'docs' / 'paper-print-calibrate.py')
calibrate = importlib.util.module_from_spec(_cal_spec)
_cal_spec.loader.exec_module(calibrate)

LUMA = np.asarray(hs.LUMA_PROPHOTO, np.float64)
PROPHOTO_TO_XYZ_D50 = np.array([[0.7977605, 0.1351858, 0.0313493],
                                [0.2880402, 0.7118741, 0.0000857],
                                [0.0, 0.0, 0.8251046]])
D50_WHITE = np.array([0.9642, 1.0, 0.8249])
CLEAR_PAPERS = [name for name, spec in pp.PAPERS.items() if not spec.get('underbase')]


def _cfg(**values):
    """config.get_config を差し替える。指定のないキーは KeyError (未初期化と同じ)。"""
    def get_config(key):
        if key in values:
            return values[key]
        raise KeyError(key)
    return mock.patch.object(config, 'get_config', side_effect=get_config)


SHOULDER_ON = dict(highlight_shoulder=True)


def _flat(spec):
    """凹凸・紙の歯・色むらを 0 にした紙 (紙の色・Dmax・白下地だけ残す)。"""
    return dict(pp.PAPERS[spec] if isinstance(spec, str) else spec, slope=0.0, tooth=0.0, mottle=0.0, bleed=0)


def _paper_white(name):
    """紙の白 (その紙が出せる最大の反射率、線形 ProPhoto)。"""
    spec = pp.PAPERS[name]
    return (spec['base'] + pp.UNDERBASE_SURFACE) if spec.get('underbase') else spec['W']


def _render(rgb, paper, scene_referred=False, print_cm=30.0, light=0, tone=100, dust=0, coords=None, crop_rect=None,
            flare=1.0):
    h, w = rgb.shape[:2]
    if coords is None:
        coords = (0.0, 0.0, 1.0, float(max(h, w)))
    if crop_rect is None:
        crop_rect = (0, 0, w, h)
    return pp.render_paper_print(rgb, paper, print_cm, light, tone, dust, coords, crop_rect, scene_referred, flare=flare)


def _uniform(value, size=24):
    v = np.asarray(value, np.float32)
    return np.ascontiguousarray(np.broadcast_to(v, (size, size, 3)))


def _through_shoulder(img):
    """出力段の肩を通す (config は呼び出し側で SHOULDER_ON にしておく)。"""
    return hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)


def _lab_of(rgb):
    xyz = (PROPHOTO_TO_XYZ_D50 @ np.asarray(rgb, np.float64)) / D50_WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), (903.3 * xyz + 16.0) / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


class ShoulderInverseTest(unittest.TestCase):
    def test_inverse_function_returns_the_input(self):
        params = hs.shoulder_params()
        y = np.linspace(0.0, 0.999, 2000)
        back = hs.shoulder_eval(hs.shoulder_inverse(y, params), params)
        self.assertLess(np.abs(back - y).max(), 1e-5)

    def test_forward_then_inverse_image_round_trip(self):
        rng = np.random.default_rng(3)
        img = (rng.random((64, 64, 3)) ** 2 * 3.0).astype(np.float32)
        with _cfg(**SHOULDER_ON):
            fwd = hs.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
            back = hs.apply_inverse_highlight_shoulder_from_config(fwd, 'ProPhoto RGB', True)
        inside = (fwd.astype(np.float64) @ LUMA) <= 0.999
        self.assertGreater(inside.sum(), 1000)
        self.assertLess(np.abs(back[inside] - img[inside]).max(), 1e-4)

    def test_inverse_is_identity_when_the_forward_shoulder_is_not_applied(self):
        img = np.random.default_rng(4).random((8, 8, 3)).astype(np.float32)
        with _cfg(**SHOULDER_ON):
            self.assertIs(hs.apply_inverse_highlight_shoulder_from_config(img, 'ProPhoto RGB', False), img)
            self.assertIs(hs.apply_inverse_highlight_shoulder_from_config(img, 'sRGB', True), img)
        with _cfg(highlight_shoulder=False):
            self.assertIs(hs.apply_inverse_highlight_shoulder_from_config(img, 'ProPhoto RGB', True), img)

    def test_inverse_kernel_matches_closed_form(self):
        y = np.linspace(0.0, 0.999, 500, dtype=np.float32)
        grey = np.ascontiguousarray(np.repeat(y[None, :, None], 3, axis=2))
        with _cfg(**SHOULDER_ON):
            out = hs.apply_inverse_highlight_shoulder_from_config(grey, 'ProPhoto RGB', True)
        expected = hs.shoulder_inverse(y.astype(np.float64), hs.shoulder_params())
        self.assertLess(np.abs(out[0, :, 1] - expected).max(), 2e-6)


class PaperRangeTest(unittest.TestCase):
    def test_off_returns_none(self):
        self.assertIsNone(_render(_uniform(0.5), 'Off'))

    def test_paper_white_after_output_shoulder(self):
        with _cfg(**SHOULDER_ON):
            for name in pp.PAPERS:
                out = _render(_uniform(10.0), _flat(name), scene_referred=True, flare=0.0)
                shown = _through_shoulder(out)
                self.assertLess(np.abs(shown - _paper_white(name)).max(), 1e-3, name)

    def test_paper_black_after_output_shoulder(self):
        with _cfg(**SHOULDER_ON):
            for name in CLEAR_PAPERS:
                spec = pp.PAPERS[name]
                out = _render(_uniform(0.0), _flat(name), scene_referred=True, flare=0.0)
                shown = _through_shoulder(out)
                self.assertLess(np.abs(shown - spec['W'] * 10.0 ** (-spec['dmax'])).max(), 1e-3, name)

    def test_display_referred_source_white_is_paper_white(self):
        with _cfg(**SHOULDER_ON):
            for name in pp.PAPERS:
                out = _render(_uniform(1.0), _flat(name), scene_referred=False, flare=0.0)
                self.assertLess(np.abs(out - _paper_white(name)).max(), 1e-3, name)

    def test_paper_does_not_emit_light(self):
        rng = np.random.default_rng(5)
        rgb = (np.exp(rng.normal(-1.0, 2.2, (160, 160, 3)))).astype(np.float32)
        rgb = np.minimum(rgb, 64.0)
        rgb[:20, :20] = 64.0
        rgb[20:40, :20] = [64.0, 0.0, 0.0]
        self.assertGreater(float(rgb.max()), 63.0)
        with _cfg(**SHOULDER_ON):
            for scene_referred in (True, False):
                for name in pp.PAPERS:
                    out = _render(rgb, name, scene_referred=scene_referred, light=100, dust=100)
                    self.assertTrue(np.isfinite(out).all(), name)
                    shown = _through_shoulder(out) if scene_referred else out
                    over = (shown - _paper_white(name)).max()
                    self.assertLessEqual(over, 1e-4, f"{name} scene_referred={scene_referred}")

    def test_tone_tracks_gray_ramp_monotonically(self):
        ramp = np.geomspace(0.0001, 16.0, 4096).astype(np.float32)
        img = np.ascontiguousarray(np.broadcast_to(ramp[None, :, None], (8, 4096, 3)))
        with _cfg(**SHOULDER_ON):
            for scene_referred in (True, False):
                for name in pp.PAPERS:
                    out = _render(img, _flat(name), scene_referred=scene_referred)
                    shown = _through_shoulder(out) if scene_referred else out
                    y = shown[4].astype(np.float64) @ LUMA
                    self.assertGreaterEqual(np.diff(y).min(), -1e-5, f"{name} scene_referred={scene_referred}")

    def test_paper_tone_zero_leaves_the_image_as_it_is(self):
        rng = np.random.default_rng(6)
        img = (rng.random((32, 32, 3)) * 0.9 + 0.02).astype(np.float32)
        with _cfg(**SHOULDER_ON):
            for name in pp.PAPERS:
                out = _render(img, _flat(name), scene_referred=False, tone=0, flare=0.0)
                self.assertLess(np.abs(out - img).max(), 1e-4, name)
            # シーン基準でも、肩の往復で値が戻る (HDR を勝手に 1.0 で切らない)
            hdr = (rng.random((32, 32, 3)) * 1.5 + 0.02).astype(np.float32)
            shown = _through_shoulder(hdr)
            expected_inside = ((shown.astype(np.float64) @ LUMA) < 0.99) & (shown.max(axis=2) <= 1.0)   # 色域外は色相保存クリップで変わる
            out = _render(hdr, _flat('Matte'), scene_referred=True, tone=0, flare=0.0)
            self.assertGreater(expected_inside.sum(), 500)
            self.assertLess(np.abs(out - hdr)[expected_inside].max(), 2e-4)

    def test_density_with_texture_matches_dmax(self):
        rgb_black = _uniform(0.0, 400)
        rgb_white = _uniform(1.0, 400)
        for name, spec in pp.PAPERS.items():
            black = _render(rgb_black, name, scene_referred=False)
            white = _render(rgb_white, name, scene_referred=False)
            density = -np.log10((black.astype(np.float64) @ LUMA).mean() / (white.astype(np.float64) @ LUMA).mean())
            self.assertLess(abs(density - spec['dmax']), 0.05, f"{name}: {density:.3f}")

    def test_light_paper_color_does_not_get_brighter_than_paper(self):
        rgb = _uniform(1.0, 400)
        for name in ('Cream', 'Kraft'):
            out = _render(rgb, name, scene_referred=False, light=0)
            mean = out.reshape(-1, 3).astype(np.float64).mean(axis=0)
            white = np.asarray(pp.PAPERS[name]['W'], np.float64)
            self.assertLessEqual(mean @ LUMA, white @ LUMA + 1e-4, name)
            delta_e = np.linalg.norm(_lab_of(mean) - _lab_of(white))
            self.assertLess(delta_e, 1.0, f"{name}: dE {delta_e:.2f}")

    def test_black_paper_has_a_white_underbase(self):
        spec = pp.PAPERS['Black']
        paper_y = ((22.0 + 16.0) / 116.0) ** 3
        flat = _flat('Black')
        black = _render(_uniform(0.0), flat, flare=0.0)
        white = _render(_uniform(1.0), flat, flare=0.0)
        self.assertLess(float(black[0, 0] @ LUMA), paper_y)
        self.assertGreaterEqual(116.0 * float(white[0, 0] @ LUMA) ** (1 / 3) - 16.0, 85.0)
        # 影 (入力 Y < 0.05) は白下地が 3 割未満: 紙の色と白下地の間の 3 割より暗い
        shadow = _render(_uniform(0.04), flat, flare=0.0)
        b = 10.0 ** (-spec['dmax'])
        sub = (shadow[0, 0] - pp.UNDERBASE_SURFACE) / (b + (1.0 - b) * 0.04)
        base_y = float(spec['base'] @ LUMA)
        black_y = float(spec['W'] @ LUMA)
        self.assertLess(float(sub @ LUMA), black_y + 0.3 * (base_y - black_y))


class LightAndPatternTest(unittest.TestCase):
    def test_raking_light_makes_relief_at_least_3x_stronger(self):
        for name in pp.PAPERS:
            flat = _flat(name)
            flat['slope'] = pp.PAPERS[name]['slope']
            std = {}
            for light in (0, 100):
                patch = calibrate.printed_patch(flat, light)
                std[light] = patch.std()
            self.assertGreaterEqual(std[100], 3.0 * std[0], name)
            self.assertGreater(std[100] / patch.mean(), 2e-4, name)

    def test_relief_stays_visible_on_white_paper_under_raking_light(self):
        # 紙の白を超えないクリップで、白い所の凹凸が平らに潰れない
        out = _render(_uniform(1.0, 300), 'Canvas', light=100, print_cm=4.0, coords=(0.0, 0.0, 1.0, 300.0))
        y = out.astype(np.float64) @ LUMA
        self.assertGreater(y.std() / y.mean(), 1e-3)

    def test_pattern_visibility_matches_the_targets(self):
        for name in pp.PAPERS:
            target_front, target_raking = calibrate.TARGET[name]
            for light, target in ((0, target_front), (100, target_raking)):
                v = calibrate.measure_visibility(pp.PAPERS[name], light)
                self.assertLessEqual(abs(v - target) / target, 0.15, f"{name} Light {light}: {v:.2f} (target {target})")

    def test_pattern_disappears_at_two_meters(self):
        for name in ('Matte', 'Canvas'):
            for light in (0, 100):
                v = calibrate.measure_visibility(pp.PAPERS[name], light, view_mm=2000.0)
                self.assertLessEqual(v, 0.3, f"{name} Light {light}: {v:.2f}")


class CoordinateFixationTest(unittest.TestCase):
    @staticmethod
    def _scene(w, h):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = 0.3 + 0.15 * np.sin(xx / 90.0) * np.cos(yy / 70.0)
        return np.ascontiguousarray(np.repeat(base[..., None], 3, axis=2))

    def test_texture_stays_at_the_same_place_when_cropped(self):
        w, h = 800, 600
        img = self._scene(w, h)
        x0, y0, x1, y1 = 200, 150, 600, 450
        for name in ('Watercolor', 'Canvas', 'Cotton Rag'):
            full = _render(img, name, print_cm=4.0, light=100, coords=(0.0, 0.0, 1.0, float(w)), crop_rect=(0, 0, w, h))
            part = _render(np.ascontiguousarray(img[y0:y1, x0:x1]), name, print_cm=4.0, light=100,
                           coords=(float(x0), float(y0), 1.0, float(w)), crop_rect=(0, 0, w, h))
            a = (full / img)[y0 + 20:y1 - 20, x0 + 20:x1 - 20, 1].astype(np.float64)
            b = (part / img[y0:y1, x0:x1])[20:-20, 20:-20, 1].astype(np.float64)
            self.assertGreater(np.corrcoef(a.ravel(), b.ravel())[0, 1], 0.95, name)

    def test_texture_matches_between_zoom_levels(self):
        # 全体 (k=1) と、半分の大きさで処理した同じ範囲 (k=2) の凹凸成分が同じ位置に出る
        w, h = 800, 600
        img = np.full((h, w, 3), 0.18, np.float32)
        full = _render(img, 'Watercolor', print_cm=4.0, light=100, coords=(0.0, 0.0, 1.0, float(w)), crop_rect=(0, 0, w, h))
        small = _render(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), 'Watercolor', print_cm=4.0,
                        light=100, coords=(0.0, 0.0, 2.0, float(w)), crop_rect=(0, 0, w, h))
        ref = cv2.resize(full, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        a = ref[20:-20, 20:-20, 1].astype(np.float64)
        b = small[20:-20, 20:-20, 1].astype(np.float64)
        self.assertGreater(np.corrcoef(a.ravel(), b.ravel())[0, 1], 0.9)

    def test_dust_stays_at_the_same_place_when_cropped(self):
        w, h = 800, 600
        img = np.full((h, w, 3), 0.5, np.float32)
        x0, y0, x1, y1 = 200, 150, 600, 450
        kw = dict(print_cm=8.0, light=0, crop_rect=(0, 0, w, h))
        clean = _render(img, _flat('Matte'), coords=(0.0, 0.0, 1.0, float(w)), **kw)
        dusty = _render(img, _flat('Matte'), dust=100, coords=(0.0, 0.0, 1.0, float(w)), **kw)
        part = _render(np.ascontiguousarray(img[y0:y1, x0:x1]), _flat('Matte'), dust=100,
                       coords=(float(x0), float(y0), 1.0, float(w)), **kw)
        m = 3                                               # 埃の描画は画像の縁で欠ける
        a = (dusty / clean)[y0 + m:y1 - m, x0 + m:x1 - m, 1].astype(np.float64)
        b = (part / clean[y0:y1, x0:x1])[m:-m, m:-m, 1].astype(np.float64)
        self.assertGreater((1.0 - a).sum(), 5.0)           # 埃が実際に載っている
        self.assertGreater(np.corrcoef(a.ravel(), b.ravel())[0, 1], 0.95)
        self.assertLess(np.abs(a - b).max(), 0.05)


class DustSpeckShapeTest(unittest.TestCase):
    @staticmethod
    def _speck(px_mm):
        # 半径 0.04mm の点 1 個を、その画素の大きさで描く (点は画像の中央に 1 個になるよう直接描く)
        mask = np.zeros((41, 41), np.float32)
        r = 0.04 / px_mm
        if r < pp.DUST_GAUSS_MAX_RADIUS_PX:
            pp._add_gauss_speck(mask, 20.3, 19.7, r, 0.8)
        else:
            cv2.circle(mask, (int(20.3 * 16), int(19.7 * 16)), int(r * 16), 0.8, -1, cv2.LINE_AA, 4)
        return mask.astype(np.float64)

    def test_small_speck_is_round_and_keeps_its_amount_across_zoom(self):
        totals = []
        for px_mm in (0.078, 0.039):
            m = self._speck(px_mm)
            total = m.sum()
            yy, xx = np.mgrid[0:41, 0:41].astype(np.float64)
            cx, cy = (m * xx).sum() / total, (m * yy).sum() / total
            ixx = (m * (xx - cx) ** 2).sum() / total
            iyy = (m * (yy - cy) ** 2).sum() / total
            ixy = (m * (xx - cx) * (yy - cy)).sum() / total
            self.assertTrue(0.8 <= ixx / iyy <= 1.25, f"{px_mm}: {ixx / iyy:.2f}")
            # 斜め 45° と -45° 方向の広がり (軸方向の広がりとの比)
            diag = 0.5 * (ixx + iyy) + ixy
            anti = 0.5 * (ixx + iyy) - ixy
            axis = 0.5 * (ixx + iyy)
            self.assertTrue(0.8 <= diag / axis <= 1.25, f"{px_mm}: diag {diag / axis:.2f}")
            self.assertTrue(0.8 <= anti / axis <= 1.25, f"{px_mm}: anti {anti / axis:.2f}")
            totals.append(total * px_mm ** 2)          # 紙の上の面積 × 濃さ
        self.assertLessEqual(abs(totals[0] / totals[1] - 1.0), 0.25)


class DeterminismTest(unittest.TestCase):
    def test_same_input_gives_identical_output_including_dust(self):
        rng = np.random.default_rng(8)
        img = (rng.random((200, 300, 3)) * 2.0).astype(np.float32)
        with _cfg(**SHOULDER_ON):
            for name in ('Canvas', 'Black'):
                a = _render(img, name, scene_referred=True, light=70, dust=80)
                b = _render(img, name, scene_referred=True, light=70, dust=80)
                self.assertTrue(np.array_equal(a, b), name)
                self.assertEqual(a.dtype, np.float32)
                self.assertTrue(a.flags['C_CONTIGUOUS'])
                self.assertEqual(a.shape, img.shape)


class PaperPrintEffectTest(unittest.TestCase):
    @staticmethod
    def _efconfig(w, h, **kw):
        base = dict(mode=EffectMode.EXPORT, disp_info=(0, 0, w, h, 1.0), upstream_hash=1, scene_referred=False,
                    crop_editing=False)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_off_switch_and_crop_editing_make_no_diff(self):
        w, h = 120, 80
        img = np.full((h, w, 3), 0.4, np.float32)
        for param, kw in (({'paper_type': 'Off'}, {}),
                          ({'paper_type': 'Matte', 'switch_paper_print': False}, {}),
                          ({'paper_type': 'Matte'}, {'crop_editing': True})):
            effect = effects.PaperPrintEffect()
            param = dict(param, original_img_size=(w, h))
            self.assertIsNone(effect.make_diff(img, param, self._efconfig(w, h, **kw)))
            self.assertIsNone(effect.hash)
            self.assertIs(effect.apply_diff(img), img)

    def test_default_param_is_a_noop(self):
        w, h = 120, 80
        img = np.full((h, w, 3), 0.4, np.float32)
        effect = effects.PaperPrintEffect()
        self.assertIsNone(effect.make_diff(img, {'original_img_size': (w, h)}, self._efconfig(w, h)))

    def test_prints_and_reuses_result_until_a_setting_changes(self):
        w, h = 160, 100
        img = np.full((h, w, 3), 0.18, np.float32)
        effect = effects.PaperPrintEffect()
        param = {'paper_type': 'Matte', 'original_img_size': (w, h)}
        cfg = self._efconfig(w, h)
        first = effect.make_diff(img, param, cfg)
        self.assertIsNotNone(first)
        self.assertEqual(first.shape, img.shape)
        self.assertIs(effect.make_diff(img, param, cfg), first)
        param['paper_tone'] = 40
        self.assertIsNot(effect.make_diff(img, param, cfg), first)
        # 肩の設定やソースの種類が変わっても作り直す
        second = effect.diff
        with _cfg(highlight_shoulder=True):
            self.assertIsNot(effect.make_diff(img, param, self._efconfig(w, h, scene_referred=True)), second)

    def test_matches_direct_render(self):
        w, h = 160, 100
        img = (np.random.default_rng(9).random((h, w, 3)) * 0.8).astype(np.float32)
        effect = effects.PaperPrintEffect()
        param = {'paper_type': 'Canvas', 'paper_print_size': 20, 'paper_light': 50, 'paper_tone': 80, 'paper_dust': 30,
                 'original_img_size': (w, h)}
        out = effect.make_diff(img, param, self._efconfig(w, h))
        expected = pp.render_paper_print(img, 'Canvas', 20, 50, 80, 30, (0.0, 0.0, 1.0, float(w)), (0, 0, w, h), False)
        self.assertTrue(np.array_equal(out, expected))


if __name__ == '__main__':
    unittest.main()
