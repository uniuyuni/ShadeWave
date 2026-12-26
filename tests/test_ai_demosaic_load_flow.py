"""AI デモザイク経路 (imageset._load_raw_process) を demosaicnet を差し替えて通す。"""
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageset


class _Raw:
    is_xtrans = True
    sensor_metadata = {}
    signal_metadata = {}
    color_matrix_prophoto = np.hstack([np.eye(3) * 2.0, np.zeros((3, 1))]).astype(np.float32)

    def __init__(self):
        self.calls = []
        self._wrapper = types.SimpleNamespace(recover_highlights=self._recover)

    def _recover(self, img):
        self.calls.append((img.dtype, img.flags.c_contiguous))
        return img + 1.0

    def get_threshold(self):
        return 1.0

    def enhance_micro_contrast(self, img, **kwargs):
        return img

    def close(self):
        pass


class AiDemosaicLoadFlowTest(unittest.TestCase):
    def test_recovers_highlights_through_the_wrapper_and_applies_the_camera_matrix(self):
        raw = _Raw()
        mosaic = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        helper = types.SimpleNamespace(
            init_demosaicnet=lambda **kwargs: None,
            inference_demosaicnet_with_log_tonemap=lambda model, img, **kwargs: img.copy(),
            find_xtrans_offset=None,
        )
        obj = imageset.ImageSet()
        profile = types.SimpleNamespace(id="test", highlight_stage=False, profile_stage=True)
        with patch.dict(sys.modules, {"helpers.demosaicnet_helper": helper}), \
             patch.object(imageset.lre, "imread", return_value=raw), \
             patch.object(imageset.config, "get_config", side_effect=lambda key: key == "ai_demosaic"), \
             patch.object(imageset.decode_profile, "profile_from_config", return_value=profile), \
             patch.object(imageset.decode_profile, "decode", return_value=mosaic), \
             patch.object(imageset.sensor_evidence, "collect", return_value={}), \
             patch.object(obj, "_override_exif_size_from_raw_geometry"), \
             patch.object(obj, "_delete_exif_orientation", return_value=(0, 0, 3, 2)), \
             patch.object(obj, "_apply_whitebalance", side_effect=lambda img, *args: img), \
             patch.object(imageset.params, "set_image_param"):
            obj._load_raw_process(None, "/tmp/example.raw", {}, {})
        self.assertEqual(raw.calls, [(np.dtype(np.float32), True)])
        np.testing.assert_allclose(obj.img, (mosaic + 1.0) * 2.0)


if __name__ == "__main__":
    unittest.main()
