"""レンズ補正: EXIF のメーカー名が DB と違う場合の照合と、実効値の表示がユーザー指定を壊さないこと。"""
import unittest
from types import SimpleNamespace

import cores.core as core
import effects
import params


def _widget(switch, color, subpixel, geometry):
    values = {'switch_lens_modifier': switch, 'checkbox_color_modification': color,
              'checkbox_subpixel_distortion': subpixel, 'checkbox_geometry_distortion': geometry}
    return SimpleNamespace(ids={k: SimpleNamespace(active=v) for k, v in values.items()})


class LensfunMakerFallbackTest(unittest.TestCase):
    def test_maker_name_mismatch_falls_back_to_model_name(self):
        exif = {'Make': 'FUJIFILM', 'Model': 'X-T5', 'LensMake': 'Carl Zeiss',
                'LensModel': 'Touit 2.8/50M', 'FocalLength': 50.0, 'FNumber': 5.6}
        self.assertIsNotNone(core.setup_lensfun((600, 400), exif))

    def test_unsupported_lens_display_is_not_saved_as_user_choice(self):
        effect = effects.LensModifierEffect()
        param = {}
        params.set_lensfun_effective_tuple(param, (False, False, False))  # レンズ不明の表示

        effect.set2param(param, _widget(False, False, False, False))      # スイッチだけ操作
        self.assertEqual(params.get_lensfun_user_tuple(param), params.DEFAULT_LENSFUN_USER)
        self.assertEqual(params.get_lensfun_effective_tuple(param), (False, False, False))

        effect.set2param(param, _widget(False, False, True, False))       # Subpixel をユーザーがオン
        self.assertEqual(params.get_lensfun_user_tuple(param), (True, True, True))
