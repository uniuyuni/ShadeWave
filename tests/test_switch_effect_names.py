import re
import unittest
from pathlib import Path

import effects
from widgets import switch_reset_map

KV = (Path(__file__).resolve().parents[1] / "main.kv").read_text(encoding="utf-8")


class SwitchEffectNamesTest(unittest.TestCase):
    """画面とリセットの一覧に、もう無いエフェクトの名前が残っていると、操作したときに KeyError になる。"""

    @classmethod
    def setUpClass(cls):
        cls.layers = effects.create_effects()

    def test_kv_names_exist(self):
        calls = re.findall(r"root\.(?:begin_history_effect_ctrl|apply_effects_lv|end_history_effect_ctrl)"
                           r"\((\d), (\[[^\]]*\]|'[^']*')", KV)
        self.assertGreater(len(calls), 100)
        for level, names in calls:
            for name in re.findall(r"'([^']+)'", names):
                with self.subTest(level=level, name=name):
                    self.assertIn(name, self.layers[int(level)])

    def test_reset_map_names_exist(self):
        for switch, (level, names, _sub) in switch_reset_map.BASE_SWITCH_TARGETS.items():
            for name in names if isinstance(names, list) else [names]:
                with self.subTest(switch=switch, name=name):
                    self.assertIn(name, self.layers[level])


if __name__ == "__main__":
    unittest.main()
