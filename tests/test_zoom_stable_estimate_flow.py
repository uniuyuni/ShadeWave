import copy
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
import effects
import pipeline

from test_headless_real_pipeline_flow import MaskEditorStub, install_headless_config

PREVIEW = 384
SIZE = 2048


def make_image():
    """全体は明るいハイライトを含むが、ズーム先(中央左下)は暗い中間調だけの画像。"""
    rng = np.random.default_rng(3)
    img = np.full((SIZE, SIZE, 3), 0.18, np.float32)
    # ズーム先になる左下は暗い中間調
    img[1024:, :1024] = 0.04 + 0.06 * rng.random((1024, 1024, 1), dtype=np.float32)
    # 右上に強いハイライト(全体の白点を押し上げる)
    img[:512, 1536:] = 1.0 + 0.5 * rng.random((512, 512, 1), dtype=np.float32)
    img[512:1024, :1024] = 0.1 + 0.5 * rng.random((512, 1024, 1), dtype=np.float32)
    return np.ascontiguousarray(img)


def make_param(**over):
    p = {
        'original_img_size': (SIZE, SIZE),
        'img_size': (SIZE, SIZE),
        'rgb_or_raw': 'rgb',
        'exif_data': {},
        'color_temperature_reset': 5000,
        'color_tint_reset': 0,
        'white': 62, 'shadow': 21, 'highlight': -26, 'contrast': -100,
    }
    p.update(over)
    return p


class Session:
    """main.py のプレビュー描画に相当する、1 画像分の状態を持つ呼び出し口。"""

    def __init__(self, img, param):
        self.img = img
        self.param = param
        self.effects = effects.create_effects()
        self.crop = None
        self.version = 0

    def render(self, zoomed=False, click=(0, 0), reuse=True):
        self.version += 1
        out, crop = pipeline.process_pipeline(
            self.img, self.crop if reuse else None, zoomed, 1.0, PREVIEW, PREVIEW,
            click[0], click[1], self.effects, self.param, MaskEditorStub(), None,
            self.version, "Ed", loading_flag=-1, is_drag=False)
        self.crop = crop
        return out

    @property
    def white(self):
        return self.effects[2]['tone']._white_point

    @property
    def pivot(self):
        return self.effects[2]['contrast']._pivot_estimate.value


ZOOM_CLICK = (200, 340)  # 暗い領域(画像左下)


class ZoomStableEstimateFlowTest(unittest.TestCase):
    def setUp(self):
        self.old = (config._config, config._preview_texture_size)
        install_headless_config(PREVIEW)
        self.img = make_image()

    def tearDown(self):
        config._config, config._preview_texture_size = self.old

    def session(self, **over):
        return Session(self.img, make_param(**over))

    def test_rerun_while_zoomed_keeps_output_and_whole_image_white_point(self):
        s = self.session()
        s.render()
        fit_white = s.white
        fit_pivot = s.pivot
        self.assertIsNotNone(fit_white)
        z1 = s.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        self.assertEqual(s.white, fit_white)
        # 再レンダー(スライダー操作相当)で明るくなってはいけない
        z2 = s.render(zoomed=True, click=ZOOM_CLICK, reuse=True)
        self.assertEqual(s.white, fit_white)
        self.assertEqual(s.pivot, fit_pivot)
        np.testing.assert_allclose(z2, z1, rtol=0, atol=1e-6)

    def test_pan_while_zoomed_keeps_fit_estimates(self):
        s = self.session()
        s.render()
        fit_white, fit_pivot = s.white, s.pivot
        s.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        s.render(zoomed=True, click=(300, 120), reuse=False)  # パン
        self.assertEqual(s.white, fit_white)
        self.assertEqual(s.pivot, fit_pivot)
        s.render(zoomed=True, click=(300, 120), reuse=True)
        self.assertEqual(s.white, fit_white)
        self.assertEqual(s.pivot, fit_pivot)

    def test_zoomed_tweak_equals_fresh_zoomed_render(self):
        a = self.session()
        a.render()
        a.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        a.param['shadow'] = 22
        out_a = a.render(zoomed=True, click=ZOOM_CLICK, reuse=True)

        b = self.session(shadow=22)
        b.render()
        out_b = b.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        np.testing.assert_allclose(out_a, out_b, rtol=0, atol=1e-6)

    def test_crop_rect_change_in_fit_view_gets_fresh_estimate(self):
        a = self.session()
        a.render()
        # 画像上半分だけにクロップ(明るい領域を含む範囲)
        a.param['crop_rect'] = (0.0, 0.0, 1.0, 0.5)
        a.param.pop('disp_info', None)
        out_a = a.render(reuse=False)
        white_a = a.white

        b = self.session()
        b.param['crop_rect'] = (0.0, 0.0, 1.0, 0.5)
        out_b = b.render()
        self.assertEqual(white_a, b.white)
        np.testing.assert_allclose(out_a, out_b, rtol=0, atol=1e-6)

    def test_upstream_change_while_zoomed_keeps_whole_image_white_point(self):
        # ズーム中に非同期の lv0 エフェクト完了や image_fidelity 切替で
        # stable_upstream_hash が変わっても、可視領域だけから白点を作り直して
        # プレビューが明るくなってはいけない(画素は変えない切替で検証する)。
        s = self.session(image_fidelity='preview')
        s.render()
        fit_white = s.white
        z1 = s.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        self.assertEqual(s.white, fit_white)

        s.param['image_fidelity'] = 'full'  # stable_upstream_hash が変わる(画素は同じ)
        z2 = s.render(zoomed=True, click=ZOOM_CLICK, reuse=True)

        self.assertEqual(s.white, fit_white)
        self.assertAlmostEqual(float(z2.mean()) / float(z1.mean()), 1.0, delta=0.01)

    def test_unzoom_after_upstream_change_recomputes_stable_white_point(self):
        s = self.session(image_fidelity='preview')
        s.render()
        s.render(zoomed=True, click=ZOOM_CLICK, reuse=False)
        s.param['image_fidelity'] = 'full'
        s.render(zoomed=True, click=ZOOM_CLICK, reuse=True)
        self.assertTrue(s.effects[2]['tone']._white_point_provisional)

        # 全体表示へ戻す(ズーム用の disp_info は全体表示では使わない)
        s.param.pop('disp_info', None)
        out_a = s.render(reuse=False)

        # 新しい上流状態で全体表示から始めた場合と同じ結果になる
        b = self.session(image_fidelity='full')
        out_b = b.render()
        self.assertFalse(s.effects[2]['tone']._white_point_provisional)
        self.assertEqual(s.white, b.white)
        self.assertEqual(s.pivot, b.pivot)
        np.testing.assert_allclose(out_a, out_b, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
