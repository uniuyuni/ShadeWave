import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import tone_adapter
from effects import ToneEffect
from enums import EffectMode


class ToneBackendTest(unittest.TestCase):
    def test_backend_status_is_reported(self):
        status = tone_adapter.backend_status()

        self.assertEqual(status.effect, "tone")
        self.assertEqual(status.backend, "effect_backends.tone_reference")
        self.assertFalse(status.native)
        self.assertFalse(tone_adapter.native_available())

    def test_tone_effect_dispatches_to_adapter(self):
        image = np.ones((6, 8, 3), dtype=np.float32) * np.float32(0.5)
        expected = np.ones_like(image) * np.float32(0.25)
        effect = ToneEffect()
        param = {
            "switch_tone": True,
            "shadow": 10,
            "highlight": 0,
            "midtone": 0,
            "white": 0,
            "black": 0,
        }
        efconfig = SimpleNamespace(disp_info=(0, 0, 8, 6, 1.0), resolution_scale=1.0,
                                   mode=EffectMode.PREVIEW, is_zoomed=False,
                                   stable_upstream_hash=1, upstream_hash=1)

        with mock.patch.object(tone_adapter, "adjust_tone", return_value=expected) as patched:
            actual = effect.make_diff(image, param, efconfig)

        self.assertIs(actual, expected)
        patched.assert_called_once()

    def test_tone_effect_passes_white_point_for_white_black_and_midtone(self):
        image = np.full((6, 8, 3), 0.5, dtype=np.float32)
        efconfig = SimpleNamespace(disp_info=(0, 0, 8, 6, 1.0), resolution_scale=1.0,
                                   mode=EffectMode.PREVIEW, is_zoomed=False,
                                   stable_upstream_hash=1, upstream_hash=1)
        base = {"switch_tone": True, "shadow": 10, "highlight": 0, "midtone": 0, "white": 0, "black": 0}

        with mock.patch.object(tone_adapter, "adjust_tone", return_value=image) as patched:
            ToneEffect().make_diff(image, dict(base), efconfig)
            self.assertIsNone(patched.call_args.kwargs["white_point"])
            ToneEffect().make_diff(image, dict(base, highlight=20), efconfig)
            self.assertIsNone(patched.call_args.kwargs["white_point"])
            # 白/黒/中間調は白点 W 基準なので、いずれも W を渡す
            for name in ("white", "black", "midtone"):
                ToneEffect().make_diff(image, dict(base, **{name: 20}), efconfig)
                self.assertIsInstance(patched.call_args.kwargs["white_point"], float, name)


if __name__ == "__main__":
    unittest.main()
