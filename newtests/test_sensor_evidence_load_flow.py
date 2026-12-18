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


class FakeSharedMemory:
    buffers = {}
    def __init__(self, create=False, size=0, name=None):
        if create:
            name = str(len(self.buffers))
            self.buffers[name] = bytearray(size)
        self.name = name
        self.buf = self.buffers[name]
    def close(self):
        pass
    def unlink(self):
        del self.buffers[self.name]


class SensorEvidenceLoadFlowTest(unittest.TestCase):
    def setUp(self):
        self.shm_patch = patch.object(imageset.shared_memory, 'SharedMemory', FakeSharedMemory)
        self.shm_patch.start()
        self.addCleanup(self.shm_patch.stop)

    def load(self, raw, collect=None):
        obj = imageset.ImageSet()
        obj.file_path = '/tmp/example.raw'
        pixels = np.arange(18, dtype=np.float32).reshape(2, 3, 3)

        def decode(r, profile, preprocess):
            if hasattr(r, 'sensor_metadata'):
                r.sensor_metadata['geometry']['raw_width'] = 999
            r.signal_metadata = {'normalization': 'actual', 'white_balance': [1, 2, 3, 4]}
            return pixels.copy()

        def config(key):
            return False

        patches = [patch.object(imageset.lre, 'imread', return_value=raw),
                   patch.object(imageset.config, 'get_config', side_effect=config),
                   patch.object(imageset.decode_profile, 'profile_from_config', return_value=type('Profile', (), {'id': 'test'})()),
                   patch.object(imageset.decode_profile, 'decode', side_effect=decode),
                   patch.object(obj, '_override_exif_size_from_raw_geometry'),
                   patch.object(obj, '_delete_exif_orientation', return_value=(0, 0, 3, 2)),
                   patch.object(obj, '_apply_whitebalance', side_effect=lambda img, *args: img),
                   patch.object(imageset.params, 'set_image_param')]
        if collect:
            patches.append(patch.object(imageset.sensor_evidence, 'collect', side_effect=collect))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            obj._load_raw_process(None, obj.file_path, {}, {})
        np.testing.assert_array_equal(obj.img, pixels)
        self.assertTrue(raw.closed)
        return obj

    def test_capture_predecode_and_roundtrip(self):
        obj = self.load(Raw())
        self.assertEqual(obj.sensor_evidence['native']['geometry']['raw_width'], 2)
        self.assertEqual(obj.sensor_evidence['signal_metadata']['normalization'], 'actual')
        restored = imageset.shared_memory_to_imageset(*imageset.imageset_to_shared_memory(obj))
        self.assertEqual(restored.sensor_evidence, obj.sensor_evidence)
        np.testing.assert_array_equal(restored.img, obj.img)

    def test_missing_native_metadata_does_not_break_decode(self):
        raw = Raw()
        del raw.sensor_metadata
        # close must also work for a decoder without the new attribute
        raw.close = lambda: setattr(raw, 'closed', True)
        obj = self.load(raw, collect=lambda *_: (_ for _ in ()).throw(AttributeError()))
        self.assertEqual(obj.sensor_evidence['state'], 'unavailable')
        self.assertIn('AttributeError', obj.sensor_evidence['reason'])

    def test_legacy_shared_memory_payloads(self):
        for fields in [('full',), ('full', True), (True, 'preview')]:
            obj = imageset.ImageSet()
            obj.img = np.ones((2, 2, 3), dtype=np.float32)
            payload = imageset.imageset_to_shared_memory(obj)
            restored = imageset.shared_memory_to_imageset(*payload[:4], *fields)
            self.assertIsNone(restored.sensor_evidence)
            self.assertEqual(restored.fidelity, ImageFidelity.PREVIEW if 'preview' in fields else ImageFidelity.FULL)


if __name__ == '__main__':
    unittest.main()
