"""色温度: reset キーが無い param でも落ちず、既定値なら入力をそのまま返すことのゴールテスト。"""
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

import effects
from effects import EffectConfig


class ColorTemperatureMissingResetTest(unittest.TestCase):
    def test_missing_reset_keys_is_noop_at_defaults(self):
        rng = np.random.default_rng(0)
        img = rng.uniform(0.01, 4.0, (8, 8, 3)).astype(np.float32)
        e = effects.ColorTemperatureEffect()
        out = e.make_diff(img, {'switch_white_balance': True}, EffectConfig())
        np.testing.assert_allclose(out, img, rtol=1e-5, atol=1e-5)

    def test_non_default_temperature_changes_image(self):
        img = np.full((4, 4, 3), 0.5, np.float32)
        e = effects.ColorTemperatureEffect()
        out = e.make_diff(img, {'switch_white_balance': True, 'color_temperature': 8000}, EffectConfig())
        self.assertGreater(float(np.abs(out - img).max()), 1e-3)


if __name__ == '__main__':
    unittest.main()
