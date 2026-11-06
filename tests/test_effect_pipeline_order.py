import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import effects
from widgets import switch_reset_map


class EffectPipelineOrderTest(unittest.TestCase):
    def test_lut_is_split_between_input_and_look_stages(self):
        effect_layers = effects.create_effects()
        lv2_keys = list(effect_layers[2].keys())

        self.assertIn("input_lut", lv2_keys)
        self.assertIn("look_lut", lv2_keys)
        self.assertLess(lv2_keys.index("input_lut"), lv2_keys.index("exposure"))
        self.assertGreater(lv2_keys.index("look_lut"), lv2_keys.index("hls2rgb2"))
        self.assertLess(lv2_keys.index("look_lut"), lv2_keys.index("film_emulation"))

    def test_orton_is_a_finishing_effect_next_to_glow(self):
        effect_layers = effects.create_effects()

        self.assertNotIn("orton", effect_layers[1])
        lv2_keys = list(effect_layers[2].keys())
        self.assertLess(lv2_keys.index("solid_color"), lv2_keys.index("orton"))
        self.assertLess(lv2_keys.index("orton"), lv2_keys.index("glow"))
        self.assertLess(lv2_keys.index("glow"), lv2_keys.index("unsharp_mask"))

    def test_color_harmony_runs_after_clean_highlight_and_before_look_lut(self):
        effect_layers = effects.create_effects()
        lv2_keys = list(effect_layers[2].keys())

        self.assertIn("color_harmony", lv2_keys)
        self.assertGreater(lv2_keys.index("color_harmony"), lv2_keys.index("clean_highlight"))
        self.assertLess(lv2_keys.index("color_harmony"), lv2_keys.index("look_lut"))

    def test_chiaroscuro_runs_after_opf_and_before_exposure(self):
        effect_layers = effects.create_effects()
        lv2_keys = list(effect_layers[2].keys())

        self.assertIn("chiaroscuro", lv2_keys)
        self.assertGreater(lv2_keys.index("chiaroscuro"), lv2_keys.index("opf"))
        self.assertLess(lv2_keys.index("chiaroscuro"), lv2_keys.index("exposure"))

    def test_watercolor_follows_painterly_at_the_end_of_lv2(self):
        effect_layers = effects.create_effects()
        lv2_keys = list(effect_layers[2].keys())

        self.assertNotIn("watercolor", effect_layers[1])
        self.assertLess(lv2_keys.index("painterly"), lv2_keys.index("watercolor"))
        self.assertLess(lv2_keys.index("watercolor"), lv2_keys.index("lens_ghost"))
        self.assertEqual(lv2_keys[-3:], ["painterly", "watercolor", "lens_ghost"])

    def test_paper_print_runs_last_in_the_final_stage(self):
        effect_layers = effects.create_effects()

        self.assertEqual(list(effect_layers[4].keys()), ["vignette", "grain", "paper_print"])

    def test_switch_targets_follow_pipeline_levels(self):
        targets = switch_reset_map.build_switch_reset_targets()

        self.assertEqual(targets["switch_lut"], (2, ["input_lut", "look_lut"], None))
        self.assertEqual(targets["switch_orton_effect"], (2, "orton", None))
        self.assertEqual(targets["switch_color_harmony"], (2, "color_harmony", None))
        self.assertEqual(targets["switch_chiaroscuro"], (2, "chiaroscuro", None))
        self.assertEqual(targets["switch_paper_print"], (4, "paper_print", None))
        self.assertEqual(targets["switch_watercolor"], (2, "watercolor", None))


if __name__ == "__main__":
    unittest.main()
