import msgpack
import numpy as np
import os
import pathlib
import sys
import unittest


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import params


class _EmptyMaskEditor:
    def serialize(self):
        return None

    def clear_mask(self):
        pass


class ParamsMsgpackSafeTest(unittest.TestCase):
    def test_serialize_converts_numpy_scalars_in_mesh_control_points(self):
        param = {
            "original_img_size": (100, 80),
            "crop_rect": (0, 0, 100, 80),
            "control_points": {
                "1,1": (np.float32(0.125), np.float32(-0.25)),
            },
        }

        ser = params.serialize(param, _EmptyMaskEditor())

        msgpack.packb(ser, use_bin_type=True)
        control_point = ser["primary_param"]["control_points"]["1,1"]
        self.assertEqual(control_point, [0.125, -0.25])
        self.assertTrue(all(type(v) is float for v in control_point))

    def test_msgpack_safe_value_converts_numpy_dict_keys_and_arrays(self):
        value = {
            (np.int32(1), np.int32(2)): np.array([np.float32(1.5), np.float32(2.5)]),
        }

        safe = params._msgpack_safe_value(value)

        msgpack.packb(safe, use_bin_type=True)
        self.assertEqual(safe, {"1,2": [1.5, 2.5]})

    def test_ai_noise_heavy_result_marks_deferred_when_not_loaded(self):
        ser = {
            "primary_param": {
                "crop_rect": (0, 0, 2, 2),
                "original_img_size": (2, 2),
                "ai_noise_reduction": True,
                "ai_noise_reduction_result": [[[0.0, 0.0, 0.0]]],
                "ai_noise_reduction_content_key": "key",
                "ai_noise_reduction_source_signature": "source",
                "heavy_saved_at_fidelity": "full",
            },
        }
        param = {}

        params.deserialize(ser, param, _EmptyMaskEditor(), load_heavy=False)

        self.assertTrue(param["_ai_noise_reduction_result_deferred"])
        self.assertNotIn("ai_noise_reduction_result", param)
        self.assertNotIn("ai_noise_reduction_content_key", param)

    def test_settings_of_removed_features_are_dropped(self):
        from utils import preset_utils
        old = {"subpixel_shift": True, "exposure_fusion_debevec": False, "exposure": 0.5,
               "crop_rect": (0, 0, 2, 2), "original_img_size": (2, 2)}
        loaded, pasted = {}, {}

        params.deserialize({"version": "3.25.2", "primary_param": old}, loaded, _EmptyMaskEditor())
        preset_utils.apply_partial_primary_param(pasted, old)

        for param in (loaded, pasted):
            self.assertEqual(0.5, param["exposure"])
            self.assertFalse(set(params.REMOVED_PARAM_KEYS) & set(param))

    def test_ai_noise_keys_without_result_are_not_serialized(self):
        param = {
            "original_img_size": (2, 2),
            "crop_rect": (0, 0, 2, 2),
            "ai_noise_reduction": True,
            "ai_noise_reduction_content_key": "stale-key",
            "ai_noise_reduction_source_signature": "stale-source",
        }

        ser = params.serialize(param, _EmptyMaskEditor())

        primary = ser["primary_param"]
        self.assertNotIn("ai_noise_reduction_content_key", primary)
        self.assertNotIn("ai_noise_reduction_source_signature", primary)


class _MaskEditorNoMasks(_EmptyMaskEditor):
    def get_mask_list(self):
        return []


class PreviewSaveKeepsHeavyTest(unittest.TestCase):
    """フルデコード前の保存で、pmck の重い結果を消さない・消したものをよみがえらせない。"""

    def setUp(self):
        import tempfile
        from cores import pmck_store
        self.store = pmck_store
        self.tmp = tempfile.TemporaryDirectory()
        from utils import utils
        self.img = os.path.join(self.tmp.name, "a.PEF")
        image = utils.convert_image_to_list(np.full((2, 2, 3), 0.5, np.float32))
        self.saved = params._msgpack_safe_value({
            "crop_rect": [0, 0, 2, 2],
            "ai_noise_reduction": True,
            "ai_noise_reduction_result": image,
            "ai_noise_reduction_content_key": "key",
            "ai_noise_reduction_source_signature": "source",
            "color_match_source_image": image,
            "heavy_saved_at_fidelity": "full",
        })
        self.store.write_image(self.img, {"primary_param": dict(self.saved)})

    def tearDown(self):
        self.tmp.cleanup()

    def _load_preview(self):
        param = {"original_img_size": (2, 2), "image_fidelity": "preview", "_source_file_path": self.img}
        params.load_json(self.img, param, _MaskEditorNoMasks(), load_heavy=False)
        return param

    def _saved_primary(self):
        return self.store.read_image(self.img)["primary_param"]

    def test_preview_save_keeps_heavy_results(self):
        param = self._load_preview()
        params.save_json(self.img, param, _MaskEditorNoMasks())
        pp = self._saved_primary()
        for k in ("ai_noise_reduction_result", "ai_noise_reduction_content_key",
                  "ai_noise_reduction_source_signature", "color_match_source_image"):
            self.assertEqual(pp.get(k), self.saved[k], k)
        self.assertEqual(pp.get("heavy_saved_at_fidelity"), "full")

    def test_reset_effect_is_not_revived(self):
        param = self._load_preview()
        # 効果のリセット (main._reset_effect_defaults) と同じ操作
        param["ai_noise_reduction"] = False
        param["ai_noise_reduction_result"] = None
        params.discard_deferred_heavy(param, ("ai_noise_reduction", "ai_noise_reduction_result"))
        params.save_json(self.img, param, _MaskEditorNoMasks())
        pp = self._saved_primary()
        self.assertNotIn("ai_noise_reduction_result", pp)
        self.assertEqual(pp.get("color_match_source_image"), self.saved["color_match_source_image"])
        # フル解像への切り替えでも戻らない
        full = self._load_preview()
        params.discard_deferred_heavy(full, ("ai_noise_reduction_result",))
        params.merge_heavy_from_pmck(self.img, full, None, cached_dict={"primary_param": dict(self.saved)})
        self.assertNotIn("ai_noise_reduction_result", full)
        self.assertNotIn("_ai_noise_reduction_result_deferred", full)

    def test_full_save_writes_only_current_results(self):
        param = self._load_preview()
        param["image_fidelity"] = "full"  # 残った名前があっても、フル解像では今の値だけを書く
        params.save_json(self.img, param, _MaskEditorNoMasks())
        self.assertNotIn("ai_noise_reduction_result", self._saved_primary())

    def test_other_image_pmck_is_not_carried(self):
        param = self._load_preview()
        other = os.path.join(self.tmp.name, "b.PEF")
        params.save_json(other, param, _MaskEditorNoMasks())
        pp = self.store.read_image(other)["primary_param"]
        self.assertNotIn("ai_noise_reduction_result", pp)
        self.assertNotIn("color_match_source_image", pp)

    def test_merge_restores_only_deferred(self):
        param = self._load_preview()
        params.merge_heavy_from_pmck(self.img, param, None, cached_dict={"primary_param": dict(self.saved)})
        self.assertIsInstance(param["ai_noise_reduction_result"], np.ndarray)
        self.assertIsInstance(param["color_match_source_image"], np.ndarray)
        self.assertNotIn(params.HEAVY_DEFERRED_KEY, param)


class _ColorMatchStub:
    def get_param_dict(self, param):
        return {"switch_color_match_active": False, "color_match_source_image": None}

    def set2widget(self, widget, param):
        pass


class _WidgetStub:
    def __init__(self, param):
        self.primary_param = param
        self.primary_effects = None
        self.ids = {"mask_editor2": _MaskEditorNoMasks()}

    def set2widget_all(self, effects, param):
        pass

    def reset_all(self):
        pass


class HeavyDeferredHistoryTest(unittest.TestCase):
    """リセットの取り消しで名前が戻り、やり直しで消える (消した結果をよみがえらせない)。"""

    NAMES = ("ai_noise_reduction_result", "color_match_source_image")

    def _preview_param(self):
        return {"original_img_size": (2, 2), "crop_rect": (0, 0, 2, 2), "image_fidelity": "preview",
                "ai_noise_reduction": True, "switch_color_match_active": True,
                params.HEAVY_DEFERRED_KEY: self.NAMES}

    def test_effect_reset_undo_redo(self):
        import history
        param = self._preview_param()
        fx = [{"color_match": _ColorMatchStub()}]
        op = history.Operation(lv=0, effect_list=["color_match"])
        op.set_backup(fx, param)
        defaults = fx[0]["color_match"].get_param_dict(param)
        param.update(defaults)
        params.discard_deferred_heavy(param, defaults)
        self.assertIsNotNone(op.set_update(fx, param))
        self.assertEqual(param[params.HEAVY_DEFERRED_KEY], ("ai_noise_reduction_result",))
        op.undo(_WidgetStub(param))
        self.assertEqual(param[params.HEAVY_DEFERRED_KEY], self.NAMES)
        op.redo(_WidgetStub(param))
        self.assertEqual(param[params.HEAVY_DEFERRED_KEY], ("ai_noise_reduction_result",))

    def test_unrelated_effect_undo_keeps_current_names(self):
        import history
        param = self._preview_param()
        fx = [{"color_match": _ColorMatchStub()}]
        op = history.Operation(lv=0, effect_list=["color_match"])
        op.set_backup(fx, param)
        param["switch_color_match_active"] = False
        op.set_update(fx, param)
        param[params.HEAVY_DEFERRED_KEY] = None  # フル解像で merge_heavy_from_pmck が外した後
        op.undo(_WidgetStub(param))
        self.assertIsNone(param[params.HEAVY_DEFERRED_KEY])

    def test_reset_all_redo_does_not_revive(self):
        import history
        param = self._preview_param()
        me = _MaskEditorNoMasks()
        op = history.Operation(type="All")
        op.set_backup_all(param, me)
        # main.reset_all と同じ: 特別なキーを残し、重い結果の名前は外す
        kept = {}
        params.copy_special_param(kept, param)
        params.discard_deferred_heavy(kept, params.HEAVY_PRIMARY_PARAM_KEYS)
        param.clear()
        param.update(kept)
        param.update({"original_img_size": (2, 2), "crop_rect": (0, 0, 2, 2), "exposure": 1.0})
        op.set_update_all(param, me, name="Reset")
        widget = _WidgetStub(param)
        op.undo(widget)
        self.assertEqual(tuple(param[params.HEAVY_DEFERRED_KEY]), self.NAMES)
        op.redo(widget)
        self.assertFalse(param.get(params.HEAVY_DEFERRED_KEY))


if __name__ == "__main__":
    unittest.main()
