"""cores/hot_pixel_table: 本体と枠が合う表だけを引く。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cores import core
from cores import hot_pixel_table as T
from libraw_enhanced.hot_pixel_table import frame_of

GEOMETRY = {"raw_width": 100, "raw_height": 80, "raw_origin_pattern": [[0, 1], [3, 2]]}
RAW = SimpleNamespace(sensor_metadata={"geometry": GEOMETRY})
EXIF = {"Model": "X-Pro2", "InternalSerialNumber": "FFDT 01"}


class HotPixelTableTest(unittest.TestCase):
    def test_lookup_uses_only_the_matching_body_and_frame(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {T.DIR_ENV: directory}), \
                patch.object(T, "_notice") as notice:
            self.assertIsNone(T.lookup(EXIF, RAW))
            table = {"model": "X-Pro2", "serial": "FFDT 01", "frame": frame_of(RAW.sensor_metadata),
                     "positions": [{"row": 3, "col": 5}]}
            T.table_path(directory, "X-Pro2", "FFDT 01").write_text(json.dumps(table))
            self.assertEqual(T.lookup(EXIF, RAW).tolist(), [[3, 5]])
            self.assertIsNone(T.lookup({**EXIF, "InternalSerialNumber": "FFDT 02"}, RAW))
            self.assertIsNone(T.lookup({"Model": "X-Pro2"}, RAW))  # シリアルが無い写真は noserial の表だけ
            other = SimpleNamespace(sensor_metadata={"geometry": {**GEOMETRY, "raw_width": 90}})
            self.assertIsNone(T.lookup(EXIF, other))
            self.assertEqual(notice.call_count, 1)  # 表があるのに使えない時だけ知らせる

    def test_broken_table_is_ignored_with_a_notice_and_kept_when_replaced(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {T.DIR_ENV: directory}), \
                patch.object(T, "_notice") as notice:
            path = T.table_path(directory, "X-Pro2", "FFDT 01")
            path.write_text("{")
            self.assertIsNone(T.lookup(EXIF, RAW))
            notice.assert_called_once()
            self.assertIn("unreadable", T.summary())
            table = {"model": "X-Pro2", "serial": "FFDT 01", "frame": frame_of(RAW.sensor_metadata), "positions": []}
            self.assertEqual(T.save_tables(directory, [table]), [path])
            self.assertEqual(path.with_suffix(".json.broken").read_text(), "{")
            self.assertEqual(T.load_tables(directory), ([table], []))
            self.assertIsNone(T.lookup(EXIF, RAW))  # 位置が無い表は使わないのと同じ

    def test_screen_action_reports_cancel_and_failure_without_raising(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory, "a.raf")
            photo.write_bytes(b"not a raw")
            self.assertIn("Cancelled", T.run_action("folder", photo, directory, cancel=lambda: True))
            self.assertIn("skipped", T.run_action("folder", photo, directory))
            self.assertIn("Failed", T.run_action("dark", photo, directory))
            self.assertEqual(T.load_tables(directory), ([], []))

    def test_auto_exposure_range_includes_the_unrepaired_pixels(self):
        img = np.linspace(0.01, 0.5, 48, dtype=np.float32).reshape(4, 4, 3)
        with_spike = img.copy()
        with_spike[1, 1] = (-0.1, 0.02, 0.9)
        extremes = with_spike[1, 1].reshape(1, 1, 3)
        repaired = core.calc_raw_auto_ev(img, extremes)
        lo, hi, _ = core._kernel_highlight_proxy_stats(with_spike)
        total = core._kernel_highlight_proxy_stats(img)[2]  # 平均は直した後の画像
        self.assertAlmostEqual(repaired, float(np.log2(0.5 / ((total / img.size - lo) / (hi - lo)))), places=6)

    def test_camera_key_prefers_the_body_serial_tag(self):
        self.assertEqual(T.camera_key({"Model": "X-T5", "SerialNumber": 123, "InternalSerialNumber": "a"}),
                         ("X-T5", "123", "SerialNumber"))
        self.assertEqual(T.camera_key({"Model": "X-T5"}), ("X-T5", "", "none"))


if __name__ == "__main__":
    unittest.main()
