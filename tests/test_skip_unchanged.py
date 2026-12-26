"""変わっていない段を飛ばしても、画素が変わらないことの回帰テスト。

同じ最終パラメータに対して「開いた直後」「いろいろ編集してから戻した後」「飛ばし無効 (毎回すべて作り直す)」の
プレビューと書き出しがビット一致する。
"""
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
import effects
import pipeline
import test_drag_half_res_flow as h


class Mask:
    def __init__(self, exposure, x0, x1):
        self.effects = effects.create_effects()
        self.effects_param = h.make_param()
        effects.set_composit_mask_noop_defaults(self.effects_param)
        self.effects_param["exposure"] = exposure
        self.mask_id = f"mask{x0}"
        self.mask_list = []
        self.span = [x0, x1]
        self.editor = None

    def is_composit(self):
        return True

    def get_mask_image(self):
        w, hgt = self.editor.texture_size
        weight = np.zeros((hgt, w), np.float32)
        weight[:, int(w * self.span[0]):int(w * self.span[1])] = 0.75
        return weight


class Editor(h.MaskEditorStub):
    def __init__(self, masks):
        super().__init__()
        self.masks = masks
        for mask in masks:
            mask.editor = self

    def get_mask_list(self):
        return self.masks


FINAL = {
    "exposure": -2.0, "contrast": -2, "clarity": 10,
    "vignette_intensity": -30, "grain_amount": 30, "paper_type": "Glossy",
    "lens_ghost_position": "lv2", "lens_ghost_lights": [{"pos": (0.0, 0.0), "params": {"base_radius": 80}}],
}


def final_masks():
    return [Mask(0.4, 0.1, 0.6), Mask(-0.3, 0.4, 0.9)]


class Session:
    def __init__(self, masks, skip=True, **params):
        self.effects = effects.create_effects()
        self.param = h.make_param()
        self.param.update(FINAL, **params)
        self.editor = Editor(masks)
        self.skip = skip
        self.crop = None
        self.img = h.make_image()

    def preview(self, drag_quality=False, **change):
        self.param.update(change)
        if not self.skip:
            effects.reeffect_all(self.effects)
            for mask in self.editor.masks:
                effects.reeffect_all(mask.effects)
        out, self.crop = h.run_pipeline(self.img, self.crop, self.effects, self.param, self.editor, 0, drag_quality)
        return np.array(out, copy=True)

    def export(self):
        # アプリと同じく、書き出しは効果とマスクを作り直して今のパラメータで流す
        masks = []
        for mask in self.editor.masks:
            new = Mask(0.0, *mask.span)
            new.effects_param.update(mask.effects_param)
            masks.append(new)
        out = pipeline.export_pipeline(self.img, effects.create_effects(), dict(self.param), Editor(masks))
        return np.array(out, copy=True)


class SkipUnchangedTest(unittest.TestCase):
    def setUp(self):
        self.old_config = config._config
        self.old_preview_texture_size = config._preview_texture_size
        h.install_headless_config()
        pipeline._drag_half_res_prev_state["primary"] = False

    def tearDown(self):
        config._config = self.old_config
        config._preview_texture_size = self.old_preview_texture_size
        pipeline._drag_half_res_prev_state["primary"] = False

    def assert_same(self, actual, expected, label):
        self.assertEqual(actual.shape, expected.shape, label)
        self.assertTrue(np.array_equal(actual, expected), label)

    def test_preview_and_export_do_not_depend_on_edit_history(self):
        fresh = Session(final_masks())
        expected = fresh.preview()
        expected_export = fresh.export()

        masks = final_masks()
        edited = Session(masks)
        reference = Session(final_masks(), skip=False)

        def step(label, **change):
            out = edited.preview(**change)
            reference.editor.masks = [ref_masks[m.mask_id] for m in edited.editor.masks]
            for ref_mask, mask in zip(reference.editor.masks, edited.editor.masks):
                ref_mask.effects_param.update(mask.effects_param)
                ref_mask.span[:] = mask.span
            self.assert_same(out, reference.preview(**change), label)

        ref_masks = {m.mask_id: m for m in reference.editor.masks}
        step("初回")
        step("変更なし")
        step("粒子", grain_amount=50)
        step("紙", paper_dust=20)
        step("周辺減光を切る", vignette_intensity=0)
        step("周辺減光を戻す", vignette_intensity=-30)
        step("ゴーストを lv1", lens_ghost_position="lv1")
        step("lv1 のまま露出", exposure=-1.5)
        step("lv1 のまま変更なし")
        step("ゴーストを切る", lens_ghost_enabled=False)
        # ゴーストが動いていない間に確かめる
        step("露出 -1 (hash(-1.0) == hash(-2.0))", exposure=-1.0)
        step("露出 -2", exposure=-2.0)
        step("コントラスト -1", contrast=-1)
        step("コントラスト -2", contrast=-2)
        step("切ったまま lv2", lens_ghost_position="lv2")
        step("ゴーストを戻す", lens_ghost_enabled=True)
        step("ドラッグ中", exposure=-1.0, drag_quality=True)
        step("ドラッグ終了", exposure=-2.0)
        masks[0].effects_param["exposure"] = 0.9
        step("下のマスクの露出")
        masks[1].effects_param["exposure"] = 0.2
        step("上のマスクの露出")
        masks[0].span[:] = [0.2, 0.7]
        step("マスクの形")
        edited.editor.masks = [masks[1]]
        step("下のマスクを消す")
        edited.editor.masks = []
        step("最後のマスクを消す")
        edited.editor.masks = [masks[1], masks[0]]
        step("順番を入れ替えて戻す")
        edited.editor.masks = [masks[0], masks[1]]
        masks[0].effects_param["exposure"] = 0.4
        masks[1].effects_param["exposure"] = -0.3
        masks[0].span[:] = [0.1, 0.6]
        step("最終の値へ戻す", paper_dust=0, grain_amount=30)

        self.assert_same(edited.preview(), expected, "編集後のプレビュー")
        self.assert_same(edited.export(), expected_export, "編集後の書き出し")
        unskipped = Session(final_masks(), skip=False)
        self.assert_same(unskipped.preview(), expected, "飛ばし無効のプレビュー")
        self.assert_same(unskipped.export(), expected_export, "飛ばし無効の後の書き出し")

    def test_photo_switch_recomputes(self):
        # アプリは写真ごとに効果を作り直す。仮に使い回しても、前の写真の結果は返さない
        other = h.make_image()[::-1].copy()
        for position in ("lv1", "lv2"):
            fresh = Session(final_masks(), lens_ghost_position=position, _source_file_path="b")
            fresh.img = other
            expected = fresh.preview()

            reused = Session(final_masks(), lens_ghost_position=position, _source_file_path="a")
            first = reused.preview()
            self.assertFalse(np.array_equal(first, expected), position)
            reused.img, reused.crop = other, None
            reused.param["_source_file_path"] = "b"
            self.assert_same(reused.preview(), expected, position)

    def test_unchanged_frame_recomputes_nothing(self):
        for position in ("lv1", "lv2"):
            session = Session(final_masks(), lens_ghost_position=position)
            session.preview()
            stages = list(session.effects) + [s for m in session.editor.masks for s in m.effects]
            before = [e.diff for stage in stages for e in stage.values()]
            session.preview()
            after = [e.diff for stage in stages for e in stage.values()]
            changed = [name for name, a, b in zip(
                [n for stage in stages for n in stage], before, after) if a is not b]
            self.assertEqual(changed, [], position)


if __name__ == "__main__":
    unittest.main()
