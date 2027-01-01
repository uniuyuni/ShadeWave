"""ボケ質 Effect の接続（本体への組み込み）のテスト。計算そのものは test_bokeh_character.py など。"""
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import msgpack
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import effects
import params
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
        return effects.BokehRefineEffect().make_diff(self.img, param, efconfig or make_efconfig())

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
        eff = effects.BokehRefineEffect()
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

    def test_refine_removes_rings_of_overlapping_balls(self):
        """bokeh_refine だけでは残る輪が減る。"""
        (img, balls), (truth, _) = scene(2.0), scene(0.0)
        analysis = bc.Analysis(np.full((30, 42), 16 / 420, np.float32), balls)
        error = lambda a: float(np.sqrt(np.mean((a - truth) ** 2)))

        bc.clear_cache()
        with mock.patch.object(bc, "analyze", return_value=analysis):
            out, _ = bc.remove_rings(img, 100)
        self.assertLess(error(out), 0.6 * error(img))
        self.assertLess(error(out), error(bc.refine_bokeh(img, 100)))

    def test_rings_and_softness_in_one_pass(self):
        """輪を除いてから柔らかくする。柔らかさだけを変えたときは、輪の処理をやり直さない。"""
        img, balls = scene(2.0)
        analysis = bc.Analysis(np.full((30, 42), 16 / 420, np.float32), balls)
        bc.clear_cache()
        with mock.patch.object(bc, "analyze", return_value=analysis):
            run = lambda **param: effects.BokehRefineEffect().make_diff(img, param, make_efconfig())
            rings = run(bokeh_refine=True)
            with mock.patch.object(bc.backend, "flatten_ball_rings", side_effect=AssertionError("輪の処理をやり直した")):
                both = run(bokeh_refine=True, bokeh_character=60, bokeh_character_ball=-30)
                np.testing.assert_array_equal(run(bokeh_refine=True), rings)      # 控えは書き換えられていない
            np.testing.assert_array_equal(both, bc.render(rings, analysis, 60, -30))
            self.assertFalse(np.array_equal(both, run(bokeh_character=60, bokeh_character_ball=-30)))
            self.assertIsNone(run(bokeh_refine=True, bokeh_refine_texture=0))

    # ---- 二線ボケ (Double line / Line size)
    def lines_scene(self):
        """左がピントの合った被写体、右が大きくボケた背景。ボケ半径の解析は、右を小さく (7 px) 測っている。"""
        h, w = self.img.shape[:2]
        side = np.arange(w) >= w // 2
        r = np.broadcast_to(np.where(side, 7.0, 0.5) / max(h, w), (h, w)).astype(np.float32)
        depth = np.broadcast_to(np.where(side, 0.05, 0.8), (h, w)).astype(np.float32)
        return bc.Analysis(r, np.zeros((0, 3), np.float32)), depth, side

    def run_lines(self, analysis, depth, mode=EffectMode.EXPORT, **param):
        c = make_efconfig(mode)
        c.get_ai_depth_map = mock.Mock(return_value=depth)
        bc.clear_cache()
        with mock.patch.object(bc, "get_analysis", return_value=analysis):
            return effects.BokehRefineEffect().make_diff(self.img, {"bokeh_lines": 100, **param}, c), c

    def test_double_line_leaves_focus_alone_and_keeps_the_light(self):
        analysis, _, side = self.lines_scene()
        out, _ = self.run_lines(analysis, None, bokeh_lines_size=50)
        np.testing.assert_array_equal(out[:, ~side][:, :-40], self.img[:, ~side][:, :-40])
        self.assertGreater(float(np.abs(out - self.img)[:, side].mean()), 1e-4)
        self.assertAlmostEqual(float(out.mean() / self.img.mean()), 1.0, delta=0.005)

    def test_double_line_uses_only_an_existing_depth_map(self):
        analysis, depth, _ = self.lines_scene()
        with mock.patch.object(bc.bokeh_lines, "depth_min_radius", wraps=bc.bokeh_lines.depth_min_radius) as used:
            _, c = self.run_lines(analysis, depth)
            c.get_ai_depth_map.assert_called_once_with(space="original", allow_compute=False)
            used.assert_called_once()
            self.run_lines(analysis, None)                            # 深度が無い
            self.run_lines(analysis, depth, bokeh_lines_size=30)      # 手動
            used.assert_called_once()

    def test_double_line_depth_reaches_the_worker(self):
        """ワーカーには取り出し口が渡らない。値で渡した深度で、書き出しと同じ結果になる。"""
        analysis, depth, _ = self.lines_scene()
        param = {"bokeh_lines": 100}
        main = effects.EffectConfig()
        for k, v in vars(make_efconfig(EffectMode.PREVIEW)).items():
            setattr(main, k, v)
        main.get_ai_depth_map = lambda space, allow_compute: depth
        main.processor = mock.Mock()
        main.processor.get_result.return_value = None
        effects.BokehRefineEffect().make_diff(self.img, param, main)
        sent = main.processor.submit_task.call_args[0][3]
        worker = pickle.loads(pickle.dumps(sent))
        self.assertIsNone(worker.get_ai_depth_map)

        with mock.patch.object(bc, "get_analysis", return_value=analysis), \
                mock.patch.object(bc.bokeh_lines, "depth_min_radius", wraps=bc.bokeh_lines.depth_min_radius) as used:
            got = effects.BokehRefineEffect().make_diff(self.img, param, worker)
            used.assert_called_once()
        np.testing.assert_array_equal(got, self.run_lines(analysis, depth)[0])

    def test_double_line_recomputes_when_depth_appears(self):
        _, depth, _ = self.lines_scene()
        processor = mock.Mock()
        processor.get_result.return_value = None
        eff, keys = effects.BokehRefineEffect(), []
        for d in (None, depth, depth):
            c = make_efconfig(EffectMode.PREVIEW, processor)
            c.get_ai_depth_map = lambda space, allow_compute, d=d: d
            eff.make_diff(self.img, {"bokeh_lines": 50}, c)
            keys.append(processor.submit_task.call_args[0][4])
        self.assertNotEqual(keys[0], keys[1])
        self.assertEqual(keys[1], keys[2])

    def test_order_and_reset(self):
        keys = list(effects.create_effects()[0])
        self.assertNotIn("bokeh_character", keys)
        for later in ("psf_restoration", "remove_chromatic_aberration", "capture_sharpening"):
            self.assertLess(keys.index("bokeh_refine"), keys.index(later))
        self.assertIn("bokeh_refine", switch_reset_map.build_switch_reset_targets()["switch_details"][1])


class _NoMasks:
    def serialize(self):
        return None

    def clear_mask(self):
        pass

    def deserialize(self, ser):
        pass


class BokehRefinePmckTest(unittest.TestCase):
    """玉ボケ補正の解析は .pmck に入り、次に開いたプロセスは解析し直さない。"""

    def setUp(self):
        from cores.bokeh_refine import cache
        self.cache = cache
        self.img, balls = scene(2.0)
        analysis = bc.Analysis(np.full((30, 42), 16 / 420, np.float32), balls)
        for target, name, value in ((bc, "analyze", mock.Mock(return_value=analysis)),):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.fresh_process()
        self.param = {"bokeh_refine": True, "image_fidelity": ImageFidelity.FULL.value,
                      "original_img_size": self.img.shape[1::-1], "crop_rect": (0, 0, *self.img.shape[1::-1])}
        self.first = effects.BokehRefineEffect().make_diff(self.img, self.param, make_efconfig())

    def fresh_process(self):
        """一時フォルダもメモリも空の、別のプロセスと同じ状態にする。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target, name in ((bc, "_CACHE_DIR"), (self.cache, "_DISK_DIR")):
            patch = mock.patch.object(target, name, Path(tmp.name))
            patch.start()
            self.addCleanup(patch.stop)
        bc.clear_cache()
        self.cache.cache_put(None, None)

    def opened(self):
        return {"original_img_size": self.img.shape[1::-1], "image_fidelity": ImageFidelity.FULL.value}

    def saved(self, param):
        ser = params.serialize(param, _NoMasks())
        return msgpack.unpackb(msgpack.packb(ser, use_bin_type=True), raw=False)

    def test_reopened_photo_gives_the_same_result_without_analysis(self):
        self.assertIsNotNone(self.first)
        file = self.saved(self.param)
        packed = file["primary_param"][params.BOKEH_REFINE_ANALYSIS_KEY]
        raw = int(np.any(self.first != self.img, axis=-1).sum()) * 12
        self.assertLess(len(packed["values"]["data"]), raw)

        self.fresh_process()
        param = self.opened()
        params.deserialize(file, param, _NoMasks())
        with mock.patch.object(effects.bokeh_refine.pipeline, "analyze", side_effect=AssertionError("解析し直した")):
            again = effects.BokehRefineEffect().make_diff(self.img, param, make_efconfig())
        np.testing.assert_array_equal(again, self.first)
        # 読み込んだものをそのまま保存しても、中身は変わらない
        self.assertEqual(self.saved(param)["primary_param"][params.BOKEH_REFINE_ANALYSIS_KEY], packed)

    def test_preview_stage_keeps_it_and_full_stage_restores_it(self):
        file = self.saved(self.param)
        self.fresh_process()
        param = self.opened()
        params.deserialize(file, param, _NoMasks(), load_heavy=False)
        self.assertNotIn(params.BOKEH_REFINE_ANALYSIS_KEY, param)
        self.assertIn(params.BOKEH_REFINE_ANALYSIS_KEY, param[params.HEAVY_DEFERRED_KEY])
        with mock.patch.object(params.pmck_store, "read_image", return_value=file):
            params.merge_heavy_from_pmck("a.tif", param, _NoMasks())
        self.assertTrue(self.cache.has_entry(param[params.BOKEH_REFINE_ANALYSIS_KEY]["name"]))

    def test_switching_off_or_a_changed_input_drops_the_old_analysis(self):
        old = self.param[params.BOKEH_REFINE_ANALYSIS_KEY]["name"]
        effects.BokehRefineEffect().make_diff(self.img * np.float32(1.1), self.param, make_efconfig())
        self.assertNotEqual(self.param[params.BOKEH_REFINE_ANALYSIS_KEY]["name"], old)
        self.param["bokeh_refine"] = False
        effects.BokehRefineEffect().make_diff(self.img, self.param, make_efconfig())
        self.assertNotIn(params.BOKEH_REFINE_ANALYSIS_KEY, self.param)

    def test_ball_and_blur_analysis_travels_too(self):
        """輪を除くのと柔らかくするのを両方使う写真。開き直しても、ボケの量と玉の位置の解析をやり直さない。"""
        self.param["bokeh_character"] = 60
        both = effects.BokehRefineEffect().make_diff(self.img, self.param, make_efconfig())
        file = self.saved(self.param)

        self.fresh_process()
        bc.analyze.reset_mock()
        param = self.opened()
        params.deserialize(file, param, _NoMasks())
        np.testing.assert_array_equal(effects.BokehRefineEffect().make_diff(self.img, param, make_efconfig()), both)
        bc.analyze.assert_not_called()

        # 輪を除くのだけをやめると、ボケの量と玉の位置の解析は残る
        param["bokeh_refine"] = False
        soft = effects.BokehRefineEffect().make_diff(self.img, param, make_efconfig())
        primary = self.saved(param)["primary_param"]
        self.assertNotIn(params.BOKEH_REFINE_ANALYSIS_KEY, primary)
        self.assertIn(params.BOKEH_CHARACTER_ANALYSIS_KEY, primary)
        self.fresh_process()
        param2 = self.opened()
        params.deserialize(self.saved(param), param2, _NoMasks())
        np.testing.assert_array_equal(effects.BokehRefineEffect().make_diff(self.img, param2, make_efconfig()), soft)
        bc.analyze.assert_not_called()
        # 両方をやめると、どちらも残らない
        param2["bokeh_character"] = 0
        effects.BokehRefineEffect().make_diff(self.img, param2, make_efconfig())
        self.assertNotIn(params.BOKEH_CHARACTER_ANALYSIS_KEY, param2)

    def test_entry_in_the_older_layout_is_computed_again(self):
        file = self.saved(self.param)
        body = file["primary_param"][params.BOKEH_CHARACTER_ANALYSIS_KEY]
        file["primary_param"][params.BOKEH_CHARACTER_ANALYSIS_KEY] = {"refine": body, "soft": {"name": "x.npz", "same_as": "refine"}}
        self.fresh_process()
        param = self.opened()
        with self.assertLogs(level="WARNING"):
            params.deserialize(file, param, _NoMasks())
        self.assertNotIn(params.BOKEH_CHARACTER_ANALYSIS_KEY, param)
        np.testing.assert_array_equal(effects.BokehRefineEffect().make_diff(self.img, param, make_efconfig()), self.first)

    def test_broken_entry_is_computed_again(self):
        file = self.saved(self.param)
        file["primary_param"][params.BOKEH_REFINE_ANALYSIS_KEY]["name"] = "../outside.npz"
        self.fresh_process()
        param = self.opened()
        params.deserialize(file, param, _NoMasks())
        self.assertNotIn(params.BOKEH_REFINE_ANALYSIS_KEY, param)
        np.testing.assert_array_equal(effects.BokehRefineEffect().make_diff(self.img, param, make_efconfig()), self.first)


if __name__ == "__main__":
    unittest.main()
