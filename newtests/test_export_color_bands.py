"""書き出しの色の変換は画素の帯に分けて並列に掛ける。一括で掛けた結果とビット一致すること。"""
import unittest
from unittest.mock import patch

import numpy as np

import export


def convert(img, fmt, profile):
    with patch.object(export, '_export_hue_preserving_clip_enabled', return_value=False):
        return export._convert_export_color(img.copy(), fmt, profile)


class ExportColorBandsTest(unittest.TestCase):
    def test_帯に分けても一括とビット一致する(self):
        # 画素数は端数 (行列の積の余り) が出る値。負値と 1 を超える値を含める
        img = (np.random.default_rng(0).random((211, 317, 3), dtype=np.float32) * 1.8 - 0.3).astype(np.float32)
        profiles = sorted(set(export._ICC_PROFILE_ALIASES) | set(export._ICC_PROFILE_CHROMATICITIES))
        checked = 0
        for profile in profiles:
            for fmt in ('.TIF', '.EXR'):
                try:
                    with patch.object(export, '_BAND_PIXELS', img.size):     # 帯 1 本 = 一括
                        whole = convert(img, fmt, profile)
                except (export.ExportFormatError, OSError):
                    continue    # この環境に ICC ファイルが無いプロファイル
                with self.subTest(profile=profile, fmt=fmt), patch.object(export, '_BAND_PIXELS', 1001):
                    got = convert(img, fmt, profile)
                    self.assertEqual(got.dtype, np.float32)
                    np.testing.assert_array_equal(got.view(np.uint32), whole.view(np.uint32))
                    checked += 1
        self.assertGreaterEqual(checked, 2 * len(export._ICC_PROFILE_ALIASES) - 2)


if __name__ == '__main__':
    unittest.main()
