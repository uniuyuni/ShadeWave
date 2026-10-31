"""オートン効果のぼかし半径が、画素数の違う原画でも画面上で同じ相対サイズになることのゴールテスト。"""
import os
import pathlib
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

import effects
from effects import EffectConfig
from cores import core
import config

PARAM = {'switch_orton_effect': True, 'orton_radius': 30, 'orton_opacity': 75, 'orton_intensity': 50}


def _relative_radius(orig_size, fit_long_side=None):
    """画面(または書き出し)上の画像長辺に対する、実際に使われるぼかし半径の割合。"""
    long_side = max(orig_size)
    shown = fit_long_side or long_side
    disp_scale = shown / long_side
    cfg = EffectConfig()
    cfg.disp_info = (0, 0, int(orig_size[0] * disp_scale), int(orig_size[1] * disp_scale), disp_scale)
    cfg.resolution_scale = core.calc_resolution_scale(orig_size, disp_scale)
    img = np.zeros((4, 4, 3), np.float32)
    with mock.patch.object(effects.filters, 'orton_effect', return_value=img) as m:
        effects.OrtonEffect().make_diff(img, dict(PARAM), cfg)
    return m.call_args[0][1] / shown


class OrtonResolutionScaleTest(unittest.TestCase):
    def setUp(self):
        self._saved = getattr(config, '_config', None)
        config._config = {'base_resolution_scale': [4096, 4096]}

    def tearDown(self):
        config._config = self._saved

    SIZES = {'24MP': (6000, 4000), '61MP': (9504, 6336)}

    def test_relative_radius_same_for_24mp_and_61mp_in_fit_preview(self):
        r = {k: _relative_radius(v, 1200) for k, v in self.SIZES.items()}
        self.assertAlmostEqual(r['24MP'] / r['61MP'], 1.0, delta=0.02)

    def test_relative_radius_same_for_24mp_and_61mp_in_export(self):
        r = {k: _relative_radius(v) for k, v in self.SIZES.items()}
        self.assertAlmostEqual(r['24MP'] / r['61MP'], 1.0, delta=0.02)


if __name__ == '__main__':
    unittest.main()
