"""ボケ質 Effect の接続（本体への組み込み）のテスト。計算そのものは test_bokeh_character.py など。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import effects
from _bokeh_synth_helper import Layer, render
from test_ball_rings import scene
from cores import bokeh_character as bc
from enums import EffectMode, ImageFidelity, PipelineStatus
from widgets import switch_reset_map


def make_efconfig(mode=EffectMode.EXPORT, processor=None, dragging=False, fidelity=ImageFidelity.FULL.value):
    return SimpleNamespace(loading_flag=0, processor=processor, upstream_hash=1, image_fidelity=fidelity, mode=mode,
                           layer_status=PipelineStatus.COMPLETE, upstream_status=PipelineStatus.COMPLETE,
                           slider_dragging=dragging)


class BokehCharacterEffectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = render([Layer(12, 0.2, texture="foliage"), Layer(0, 0.6, "disc")], (480, 720), seed=1)
        cls.img = cls.scene.image.astype(np.float32)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        patch = mock.patch.object(bc, "_CACHE_DIR", Path(tmp.name))
        patch.start()
        cls.addClassCleanup(patch.stop)
        bc.clear_cache()
        cls.analysis = bc.get_analysis(cls.img)

    def make(self, efconfig=None, **param):
        return effects.BokehCharacterEffect().make_diff(self.img, param, efconfig or make_efconfig())

    def test_defaults_do_nothing(self):
        with mock.patch.object(bc, "analyze", side_effect=AssertionError("解析が走った")):
            self.assertIsNone(self.make())
            self.assertIsNone(self.make(bokeh_character=50, switch_details=False))
            self.assertIsNone(self.make(make_efconfig(fidelity=ImageFidelity.PREVIEW.value), bokeh_character=50))

    def test_soft_and_hard_change_only_the_blur(self):
        sharp = (self.scene.radius < 1) & self.scene.interior & (bc.defocus_map.radius_px(self.analysis.r_norm, self.img.shape) < 1)
        blur = (self.scene.radius > 1) & self.scene.interior
        self.assertGreater(sharp.sum(), 1000)
        for v in (100, -100):
            d = np.abs(self.make(bokeh_character=v, bokeh_character_ball=v) - self.img).max(2)
            self.assertEqual(float(np.median(d[sharp])), 0.0)
            self.assertGreater(float(d[blur].mean()), 20 * float(d[sharp].mean()))

    def test_ball_slider_works_only_on_the_balls(self):
        balls = np.array([[120, 120, 30]], np.float32)
        a = bc.Analysis(np.full((48, 72), 30 / 720, np.float32), balls)
        yy, xx = np.mgrid[:480, :720]
        dist = np.hypot(xx - 120, yy - 120)
        change = lambda **kw: np.abs(bc.render(self.img, a, **kw) - self.img).max(2)
        # 硬くするのは玉の中だけ。柔らかくすると玉の光は外へも広がるので、離れた所で変わらないことを見る
        self.assertEqual(float(change(ball=-100)[dist > 36].max()), 0.0)
        self.assertGreater(float(change(ball=-100)[dist < 30].max()), 0.0)
        soft = change(ball=100)
        self.assertLess(float(soft[dist > 130].max()), 1e-3)
        self.assertGreater(float(soft[dist < 30].max()), 0.05)
        # 向きが逆のときは両方が効く
        both = bc.render(self.img, a, other=-100, ball=100)
        self.assertGreater(float(np.abs(both - bc.render(self.img, a, ball=100))[dist > 130].max()), 0.01)
        self.assertGreater(float(np.abs(both - bc.render(self.img, a, other=-100))[dist < 30].max()), 0.05)

    def test_worker_and_export_share_the_analysis_on_disk(self):
        bc.clear_cache()               # 別のプロセスと同じ状態
        with mock.patch.object(bc, "analyze", side_effect=AssertionError("解析し直した")):
            again = bc.get_analysis(self.img)
        np.testing.assert_array_equal(again.r_norm, self.analysis.r_norm)
        np.testing.assert_array_equal(again.balls, self.analysis.balls)

    def test_broken_cache_file_is_computed_again(self):
        path = next(Path(bc._CACHE_DIR).glob("*.npz"))
        good = path.read_bytes()
        path.write_bytes(good[:100])
        bc.clear_cache()
        with mock.patch.object(bc, "analyze", return_value=self.analysis) as analyze, self.assertLogs(level="WARNING"):
            bc.get_analysis(self.img)
        analyze.assert_called_once()

    def test_preview_and_export_are_identical(self):
        a = self.make(make_efconfig(EffectMode.PREVIEW), bokeh_character=60, bokeh_character_ball=-40)
        b = self.make(make_efconfig(EffectMode.EXPORT), bokeh_character=60, bokeh_character_ball=-40)
        np.testing.assert_array_equal(a, b)

    def test_dragging_waits_for_release(self):
        processor = mock.Mock()
        processor.get_result.return_value = None
        eff = effects.BokehCharacterEffect()
        for v in (10, 20, 30):
            c = make_efconfig(EffectMode.PREVIEW, processor, dragging=True)
            self.assertIsNone(eff.make_diff(self.img, {"bokeh_character": v}, c))
            self.assertEqual(c.layer_status, PipelineStatus.PREVIEW)
        processor.submit_task.assert_not_called()
        eff.make_diff(self.img, {"bokeh_character": 30}, make_efconfig(EffectMode.PREVIEW, processor))
        processor.submit_task.assert_called_once()

    def test_refine_waits_for_release(self):
        processor = mock.Mock()
        processor.get_result.return_value = None
        eff, param = effects.BokehRefineEffect(), {"bokeh_refine": True, "bokeh_refine_texture": 40}
        self.assertIsNone(eff.make_diff(self.img, param, make_efconfig(EffectMode.PREVIEW, processor, dragging=True)))
        processor.submit_task.assert_not_called()
        eff.make_diff(self.img, param, make_efconfig(EffectMode.PREVIEW, processor))
        processor.submit_task.assert_called_once()

    def test_refine_removes_rings_of_overlapping_balls_and_shares_the_analysis(self):
        """bokeh_refine だけでは残る輪が減り、続けて柔らかくするときに解析し直さない。"""
        (img, balls), (truth, _) = scene(2.0), scene(0.0)
        analysis = bc.Analysis(np.full((30, 42), 16 / 420, np.float32), balls)
        error = lambda a: float(np.sqrt(np.mean((a - truth) ** 2)))

        bc.clear_cache()
        with mock.patch.object(bc, "analyze", return_value=analysis) as analyze:
            out, _ = bc.remove_rings(img, 100)
            self.assertLess(error(out), 0.6 * error(img))
            self.assertLess(error(out), error(bc.refine_bokeh(img, 100)))
            bc.clear_cache()           # 続きは別のワーカー
            bc.get_analysis(out)
        analyze.assert_called_once()

    def test_order_and_reset(self):
        keys = list(effects.create_effects()[0])
        self.assertLess(keys.index("bokeh_refine"), keys.index("bokeh_character"))
        self.assertLess(keys.index("bokeh_character"), keys.index("capture_sharpening"))
        self.assertIn("bokeh_character", switch_reset_map.build_switch_reset_targets()["switch_details"][1])


if __name__ == "__main__":
    unittest.main()
