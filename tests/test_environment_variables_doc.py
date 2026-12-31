import pathlib
import unittest


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC_PATH = PROJECT_ROOT / "docs" / "environment-variables.md"


class EnvironmentVariablesDocTest(unittest.TestCase):
    def test_runtime_environment_variables_are_documented(self):
        text = DOC_PATH.read_text(encoding="utf-8")
        required = [
            "PLATYPUS_AI_DISPLAY_INPUT",
            "PLATYPUS_AI_COMPLETED_CACHE_MAX_MB",
            "PLATYPUS_AI_JOB_NICE",
            "PLATYPUS_AI_SIDECAR_MERGE_MAX_PENDING",
            "PLATYPUS_SAM3_BBOX_CLIP",
            "PLATYPUS_SAM3_ROI_INPUT",
            "PLATYPUS_SAM3_ROI_SCALE",
            "PLATYPUS_IMAGE_TRANSFORM_BACKEND",
            "PLATYPUS_CROSS_FILTER_BACKEND",
            "PLATYPUS_COATING_BACKEND",
            "PLATYPUS_LENS_ABERRATION_BACKEND",
            "PLATYPUS_LENS_EFFECT_BACKEND",
            "PLATYPUS_LOW_FREQUENCY_TRANSFER_BACKEND",
            "PLATYPUS_DEBUG_EDGE_REFINE",
            "PLATYPUS_DEBUG_PIPELINE_STATS",
            "PLATYPUS_LOAD_STALL_WARN_SECONDS",
            "PLATYPUS_MEMORY_DEBUG",
            "PLATYPUS_SPLASH_SCREEN",
            "PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES",
            "PLATYPUS_DEBUG_PREVIEW_GATE",
            "PLATYPUS_DRAG_HALF_RES",
            "PLATYPUS_DRAG_HALF_RES_BUDGET_MS",
            "PLATYPUS_BOKEH_REFINE_DEBUG_DIR",
            "PLATYPUS_BOKEH_CHARACTER_BACKEND",
            "PLATYPUS_BOKEH_CHARACTER_METAL_STRICT",
            "NAGI_INPAINT2_MODELS",
            "DASHSCOPE_API_KEY",
        ]
        for name in required:
            with self.subTest(name=name):
                self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()
