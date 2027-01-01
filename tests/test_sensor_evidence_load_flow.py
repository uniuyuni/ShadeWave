import os
import unittest
from unittest.mock import patch

import numpy as np

import imageset
from enums import ImageFidelity


class Raw:
    def __init__(self):
        self.sensor_metadata = {'geometry': {'raw_width': 2, 'raw_height': 2}, 'dng_version': 0}
        self.signal_metadata = {'normalization': 'before'}
        self.closed = False

    def close(self):
        self.closed = True
        self.sensor_metadata.clear()


class SensorEvidenceLoadFlowTest(unittest.TestCase):
    def load(self, raw, collect=None, pixels=None, crop=(3, 2)):
        obj = imageset.ImageSet()
        obj.file_path = '/tmp/example.raw'
        if pixels is None:
            pixels = np.arange(18, dtype=np.float32).reshape(2, 3, 3)

        def decode(r, preprocess, hot_pixels=None):
            if hasattr(r, 'sensor_metadata'):
                r.sensor_metadata['geometry']['raw_width'] = 999
            r.signal_metadata = {'normalization': 'actual', 'white_balance': [1, 2, 3, 4]}
            return pixels.copy()

        def config(key):
            return False

        patches = [patch.object(imageset.lre, 'imread', return_value=raw),
                   patch.object(imageset.config, 'get_config', side_effect=config),
                   patch.object(imageset.decode_profile, 'decode', side_effect=decode),
                   patch.object(obj, '_override_exif_size_from_raw_geometry'),
                   patch.object(obj, '_delete_exif_orientation', return_value=(0, 0, *crop)),
                   patch.object(obj, '_apply_whitebalance', side_effect=lambda img, *args: img),
                   patch.object(imageset.params, 'set_image_param')]
        if collect:
            patches.append(patch.object(imageset.sensor_evidence, 'collect', side_effect=collect))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            self.param = obj._load_raw_process(None, obj.file_path, {}, {})[3]
        width, height = crop
        expected = pixels[:height, :width] if width > height else np.rot90(pixels)[-height:, :width]
        np.testing.assert_array_equal(obj.img, expected)
        self.assertTrue(raw.closed)
        return obj

    def test_capture_predecode_and_roundtrip(self):
        obj = self.load(Raw())
        self.assertEqual(obj.sensor_evidence['native']['geometry']['raw_width'], 2)
        self.assertEqual(obj.sensor_evidence['signal_metadata']['normalization'], 'actual')
        payload = imageset.imageset_to_file(obj)
        restored = imageset.file_to_imageset(*payload)
        # 一時ファイルの名前は残さない (この画像は小さいので通常の配列になる)
        self.assertFalse(os.path.exists(payload[1]))
        self.assertEqual(restored.sensor_evidence, obj.sensor_evidence)
        np.testing.assert_array_equal(restored.img, obj.img)

    def test_portrait_rotation_matches_rot90_then_crop(self):
        pixels = np.random.default_rng(0).random((7, 9, 3), dtype=np.float32)
        obj = self.load(Raw(), pixels=pixels, crop=(4, 6))     # 画像より小さい縦長の切り出し
        self.assertEqual((6, 4, 3), obj.img.shape)
        self.assertTrue(obj.img.flags.c_contiguous)

    def test_lateral_ca_applied_follows_the_decoder_status(self):
        for field, applied in (({'status': 'ok'}, True), ({'status': 'skipped'}, False), (None, False)):
            with self.subTest(field=field):
                raw = Raw()
                raw.lateral_ca_field = field
                self.load(raw)
                self.assertIs(applied, self.param['lateral_ca_applied'])

    def test_missing_native_metadata_does_not_break_decode(self):
        raw = Raw()
        del raw.sensor_metadata
        # close must also work for a decoder without the new attribute
        raw.close = lambda: setattr(raw, 'closed', True)
        obj = self.load(raw, collect=lambda *_: (_ for _ in ()).throw(AttributeError()))
        self.assertEqual(obj.sensor_evidence['state'], 'unavailable')
        self.assertIn('AttributeError', obj.sensor_evidence['reason'])

    def test_legacy_transfer_payloads(self):
        for fields in [('full',), ('full', True), (True, 'preview')]:
            obj = imageset.ImageSet()
            obj.img = np.ones((2, 2, 3), dtype=np.float32)
            payload = imageset.imageset_to_file(obj)
            restored = imageset.file_to_imageset(*payload[:4], *fields)
            self.assertIsNone(restored.sensor_evidence)
            self.assertEqual(restored.fidelity, ImageFidelity.PREVIEW if 'preview' in fields else ImageFidelity.FULL)

    def test_in_process_load_makes_no_transfer_file(self):
        # 書き出し (ImageSet.load) は self.img を直接使う。受け取り手の無い一時ファイルを作らない
        obj = imageset.ImageSet()
        tasks = obj.preload('/tmp/example.raf', {}, {})
        with patch.object(obj, '_load_raw_process') as process, \
             patch.object(imageset, 'imageset_to_file') as to_file:
            obj.load(tasks, '/tmp/example.raf', {}, {})
        process.assert_called_once()
        to_file.assert_not_called()


if __name__ == '__main__':
    unittest.main()
