import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import params
from enums import ImageFidelity
from effects import LensModifierEffect


class LensfunDefaultPolicyTest(unittest.TestCase):
    def test_missing_lensfun_user_uses_libraw_tca_friendly_default(self):
        self.assertEqual(params.get_lensfun_user_tuple({}), (True, False, True))

    def test_default_lensfun_user_is_not_persisted(self):
        param = {params.LENSFUN_USER_KEY: (True, False, True)}

        self.assertFalse(params.should_persist_lensfun_in_pmck(param))

        params.collapse_default_lensfun_user(param)
        self.assertNotIn(params.LENSFUN_USER_KEY, param)

    def test_subpixel_enabled_is_persisted(self):
        param = {params.LENSFUN_USER_KEY: (True, True, True)}

        self.assertTrue(params.should_persist_lensfun_in_pmck(param))

        param2 = {params.LENSFUN_USER_KEY: (True, True, True)}
        params._strip_default_lensfun_from_pmck_primary_param(param2)
        self.assertEqual(param2[params.LENSFUN_USER_KEY], (True, True, True))

    def test_lens_modifier_effect_default_matches_param_default(self):
        effect = LensModifierEffect()

        self.assertEqual(
            effect.get_param_dict({})[params.LENSFUN_USER_KEY],
            params.DEFAULT_LENSFUN_USER,
        )

    def test_lens_modifier_switch_uses_head_label_active_state(self):
        effect = LensModifierEffect()
        widget = SimpleNamespace(ids={
            "switch_lens_modifier": SimpleNamespace(active=False, enabled=True),
            "checkbox_color_modification": SimpleNamespace(active=True),
            "checkbox_subpixel_distortion": SimpleNamespace(active=False),
            "checkbox_geometry_distortion": SimpleNamespace(active=True),
        })
        param = {}

        effect.set2param(param, widget)

        self.assertFalse(param["switch_lens_modifier"])

        param["switch_lens_modifier"] = True
        effect.set2widget(widget, param)

        self.assertTrue(widget.ids["switch_lens_modifier"].active)

    def test_lens_modifier_stays_sync_and_does_not_use_async_worker(self):
        effect = LensModifierEffect()
        image = np.ones((2, 2, 3), dtype=np.float32)
        expected = np.zeros_like(image)
        param = {
            "switch_lens_modifier": True,
            "lens_modifier": True,
            "original_img_size": (2, 2),
            "exif_data": {},
        }
        efconfig = SimpleNamespace(
            loading_flag=0,
            processor=object(),
            upstream_hash="u",
        )

        with (
            patch.object(effect, "try_async_execution", side_effect=AssertionError("LensModifier must stay sync")),
            patch("effects.core.setup_lensfun", return_value=object()),
            patch("effects.core.get_lensfun_capability", return_value=(True, False, True)),
            patch("effects.core.modify_lensfun", return_value=(expected, True, False, True)),
        ):
            actual = effect.make_diff(image, param, efconfig)

        self.assertIs(actual, expected)

    def test_subpixel_is_not_applied_twice_when_the_decoder_corrected_lateral_ca(self):
        """デコーダーが倍率色収差を補正した画像には lensfun の TCA を掛けず、チェックはそのまま。"""
        for decoder_corrected in (True, False):
            with self.subTest(decoder_corrected=decoder_corrected):
                effect = LensModifierEffect()
                image = np.ones((2, 2, 3), dtype=np.float32)
                param = {
                    "switch_lens_modifier": True,
                    "lens_modifier": True,
                    "original_img_size": (2, 2),
                    "exif_data": {},
                    "lateral_ca_applied": decoder_corrected,
                    params.LENSFUN_USER_KEY: (True, True, True),
                }
                efconfig = SimpleNamespace(loading_flag=-1, processor=None, upstream_hash="u",
                                           image_fidelity=ImageFidelity.FULL.value)
                applied = not decoder_corrected
                with (
                    patch("effects.core.setup_lensfun", return_value=object()),
                    patch("effects.core.get_lensfun_capability", return_value=(True, True, True)),
                    patch("effects.core.modify_lensfun", return_value=(image, True, applied, True)) as modify,
                ):
                    effect.make_diff(image, param, efconfig)

                self.assertEqual(applied, modify.call_args.args[3])
                self.assertEqual((True, True, True), params.get_lensfun_effective_tuple(param))
        self.assertNotIn("lateral_ca_applied", params.delete_special_param(param))

    def test_nothing_to_apply_after_the_decoder_corrected_lateral_ca_skips_lensfun(self):
        effect = LensModifierEffect()
        param = {
            "switch_lens_modifier": True,
            "lens_modifier": True,
            "lateral_ca_applied": True,
            params.LENSFUN_USER_KEY: (False, True, False),
        }
        efconfig = SimpleNamespace(loading_flag=-1, processor=None, upstream_hash="u",
                                   image_fidelity=ImageFidelity.FULL.value)

        with patch("effects.core.setup_lensfun", side_effect=AssertionError("nothing to apply")):
            self.assertIsNone(effect.make_diff(np.ones((2, 2, 3), dtype=np.float32), param, efconfig))

        self.assertEqual((False, True, False), params.get_lensfun_effective_tuple(param))

    def test_lens_modifier_skips_embedded_preview_fidelity(self):
        effect = LensModifierEffect()
        image = np.ones((2, 2, 3), dtype=np.float32)
        param = {
            "switch_lens_modifier": True,
            "lens_modifier": True,
            "original_img_size": (2, 2),
            "exif_data": {},
        }
        efconfig = SimpleNamespace(
            loading_flag=-1,
            processor=None,
            upstream_hash="u",
            image_fidelity=ImageFidelity.PREVIEW.value,
        )

        with (
            patch("effects.core.setup_lensfun", side_effect=AssertionError("preview must not setup lensfun")),
            patch("effects.core.modify_lensfun", side_effect=AssertionError("preview must not modify lensfun")),
        ):
            actual = effect.make_diff(image, param, efconfig)

        self.assertIsNone(actual)
        self.assertIsNone(effect.diff)
        self.assertIsNone(effect.hash)

    def test_lens_modifier_uses_stable_source_hash_to_avoid_id_only_misses(self):
        effect = LensModifierEffect()
        image = np.ones((2, 2, 3), dtype=np.float32)
        expected = np.zeros_like(image)
        param = {
            "switch_lens_modifier": True,
            "lens_modifier": True,
            "original_img_size": (2, 2),
            "exif_data": {},
        }
        efconfig = SimpleNamespace(
            loading_flag=-1,
            processor=None,
            upstream_hash="id-based-1",
            stable_upstream_hash="same-source",
            image_fidelity=ImageFidelity.FULL.value,
        )

        with (
            patch("effects.core.setup_lensfun", return_value=object()),
            patch("effects.core.get_lensfun_capability", return_value=(True, False, True)),
            patch("effects.core.modify_lensfun", return_value=(expected, True, False, True)) as modify,
        ):
            first = effect.make_diff(image, param, efconfig)

        efconfig.upstream_hash = "id-based-2"
        with patch("effects.core.modify_lensfun", side_effect=AssertionError("stable source cache should hit")):
            second = effect.make_diff(image.copy(), param, efconfig)

        self.assertIs(first, expected)
        self.assertIs(second, expected)
        self.assertEqual(1, modify.call_count)

    def test_a_failed_correction_is_retried(self):
        effect = LensModifierEffect()
        param = {"switch_lens_modifier": True, "lens_modifier": True, "original_img_size": (2, 2), "exif_data": {}}
        efconfig = SimpleNamespace(loading_flag=-1, processor=None, upstream_hash="u",
                                   image_fidelity=ImageFidelity.FULL.value)
        with patch("effects.core.setup_lensfun", return_value=object()), \
                patch("effects.core.get_lensfun_capability", return_value=(True, False, True)), \
                patch("effects.core.modify_lensfun", side_effect=TypeError("bug")) as modify:
            for _ in range(2):
                with self.assertRaises(TypeError):
                    effect.make_diff(np.ones((2, 2, 3), dtype=np.float32), param, efconfig)
        self.assertEqual(2, modify.call_count)

    def test_lens_modifier_off_clears_capability_and_notifies_once(self):
        calls = []
        effect = LensModifierEffect(lens_modifier_callback=lambda: calls.append("callback"))
        param = {
            "switch_lens_modifier": False,
            "lens_modifier": True,
        }
        params.set_lensfun_capability(param, (True, False, True))
        efconfig = SimpleNamespace(loading_flag=0, processor=None)

        self.assertIsNone(effect.make_diff(np.ones((1, 1, 3), dtype=np.float32), param, efconfig))
        self.assertEqual(["callback"], calls)


if __name__ == "__main__":
    unittest.main()
