"""書き出しの色変換がプレビュー表示と一致するゴールテスト (SDR, シーン基準)。"""
import colorsys
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

try:
    import config
    import export
    import params
    import preview_display_post
    from cores import highlight_shoulder
    from effect_backends import colour_functions_adapter as colour_functions
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")


def _chart():
    rows = []
    for ev in np.arange(-6, 4.01, 0.5):
        row = []
        for h in np.linspace(0, 1, 48, endpoint=False):
            row.append(np.array(colorsys.hsv_to_rgb(h, 1.0, 1.0)) * 2.0 ** ev * 0.18)
        rows.append(row)
    img = np.array(rows, dtype=np.float32)
    prim = np.zeros((1, 48, 3), np.float32)
    for i, c in enumerate(np.eye(3)):
        prim[0, i] = c * 2
        prim[0, 3 + i] = c * 16
    # ProPhoto 上の彩度が非常に高い(色域外になる)色
    prim[0, 6] = (1.0, 0.0, 0.0)
    prim[0, 7] = (0.0, 1.0, 0.0)
    prim[0, 8] = (0.0, 0.0, 1.0)
    return np.concatenate([img, prim], axis=0)


class ExportMatchesPreviewTest(unittest.TestCase):
    def setUp(self):
        self._saved = getattr(config, '_config', None)
        config._config = {
            'display_hue_preserving_clip': True, 'export_hue_preserving_clip': True,
            'highlight_shoulder': True, 'highlight_shoulder_knee_ev': 0.17,
            'highlight_shoulder_white_ev': 4.09, 'highlight_shoulder_shape': 1.2,
            'cat': 'cat16',
        }

    def tearDown(self):
        config._config = self._saved

    def _preview(self, img, dst):
        x = highlight_shoulder.apply_highlight_shoulder_from_config(img, 'ProPhoto RGB', True)
        x = colour_functions.display_color_transform(x, 'ProPhoto RGB', dst, 'cat16')
        h, w = img.shape[:2]
        p = {'original_img_size': (w, h)}
        params.set_disp_info(p, (0, 0, w, h, 1.0))
        f = preview_display_post.prepare_display_frame(
            x, p, crop_editing=False, overexposure=False, underexposure=False,
            hist_decimation=None, display_colourspace=dst)
        return f.img_draw

    def test_export_equals_preview(self):
        img = _chart()
        for profile, dst in (('sRGB IEC61966-2.1', 'sRGB'), ('Display P3', 'Display P3')):
            prev = self._preview(img.copy(), dst)
            exp = export._convert_export_color(img.copy(), '.TIF', profile, scene_referred=True)
            self.assertLess(float(np.max(np.abs(prev - exp))), 1e-4, profile)


if __name__ == '__main__':
    unittest.main()
