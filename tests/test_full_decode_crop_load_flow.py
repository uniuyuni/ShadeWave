import ast
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from enums import LoadStage


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "main.py"


def _load_on_fcs_get_file_node():
    tree = ast.parse(MAIN_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "on_fcs_get_file":
            return node
    raise AssertionError("on_fcs_get_file was not found")


def _iter_for_tuple_names(node):
    for child in ast.walk(node):
        if isinstance(child, ast.For) and isinstance(child.iter, ast.Tuple):
            values = []
            for elt in child.iter.elts:
                if isinstance(elt, ast.Constant):
                    values.append(elt.value)
            yield child, tuple(values)


def _run_load_failure(imgset_on_screen, source_path):
    """main.py を読み込まずに on_fcs_get_file だけを取り出して、読み込み失敗の通知を渡す。"""
    node = _load_on_fcs_get_file_node()
    node.decorator_list = []
    namespace = {"LoadStage": LoadStage, "coerce_load_stage": lambda stage: stage, "logging": MagicMock(),
                 "perf_trace": MagicMock(), "time": MagicMock()}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(MAIN_PATH), "exec"), namespace)
    app = MagicMock()
    app._expected_file_path = "a.raf"
    app.imgset = imgset_on_screen
    app.primary_param = {"_source_file_path": source_path}
    app.loading = app._actively_loading = True
    namespace["on_fcs_get_file"](app, "a.raf", SimpleNamespace(img=None), {}, {}, None, LoadStage.FULL_DECODE)
    return app


class FullDecodeCropLoadFlowTest(unittest.TestCase):
    def test_a_failed_full_load_keeps_the_preview_of_the_same_file(self):
        app = _run_load_failure(SimpleNamespace(img=object()), "a.raf")

        app.empty_image.assert_not_called()
        app.processor.cancel_all.assert_not_called()
        self.assertEqual((False, False), (app.loading, app._actively_loading))

    def test_a_failed_load_without_its_preview_clears_the_screen(self):
        for on_screen, source in ((None, None), (SimpleNamespace(img=object()), "other.raf")):
            with self.subTest(source=source):
                app = _run_load_failure(on_screen, source)

                app.empty_image.assert_called_once()
                app.processor.cancel_all.assert_called_once()
                self.assertEqual((False, False), (app.loading, app._actively_loading))

    def test_full_decode_does_not_overwrite_user_crop_rect(self):
        source = MAIN_PATH.read_text()

        self.assertNotIn("_loaded_pmck_has_crop_rect", source)
        self.assertIn("ユーザー編集値 crop_rect 自体は上書きしない", source)
        self.assertIn("core.convert_rect_to_info", source)
        self.assertIn("params.get_crop_rect(self.primary_param)", source)
        self.assertNotIn("self.primary_param[_k] = param[_k]\n                    self.ids['mask_editor2'].set_primary_param", source)

    def test_full_decode_always_copies_only_size_before_crop_decision(self):
        on_fcs_get_file = _load_on_fcs_get_file_node()
        tuple_loops = [values for _, values in _iter_for_tuple_names(on_fcs_get_file)]

        self.assertIn(("original_img_size", "img_size"), tuple_loops)
        self.assertNotIn(
            ("original_img_size", "img_size", "crop_rect", "disp_info"),
            tuple_loops,
            "FULL_DECODE must not overwrite crop_rect/disp_info outside history.",
        )

    def test_raw_preview_uses_fast_display_so_full_decode_cannot_hide_it(self):
        source = MAIN_PATH.read_text()

        self.assertIn("preview_fast_display = (", source)
        self.assertIn("stage == LoadStage.FIRST_PAINTABLE", source)
        self.assertIn("ImageFidelity.PREVIEW", source)
        self.assertIn("fast_display=preview_fast_display", source)
        self.assertIn("skip_histogram=preview_fast_display", source)


if __name__ == "__main__":
    unittest.main()
