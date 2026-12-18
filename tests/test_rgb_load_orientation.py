"""RGB 画像読み込み (_load_rgb) が EXIF Orientation を正しく反映することのゴールテスト。

- Orientation 2-8 の JPEG は、読み込み後の画像が PIL の exif_transpose と同じ向き (正立) になる
  (縦位置撮影の 6/8 は縦長になり、目印ブロックの位置も一致する)
- 読み込み後の exif_data には Orientation が残らず、ImageSize は画像配列の実寸 (W, H) と一致する
- すでに回転済みで Orientation タグの無い縦長 JPEG は回転されない
  (exif 辞書側が別の Orientation を主張していても、ファイルの実体に従う)
- タグの無い横長 JPEG は変化しない
- float32 TIFF は向きだけが変わり、HDR 値 (1.0 超) は一切変わらない
- 実ファイル (X-T5 の縦位置 JPEG / Lightroom 書き出し) が縦長で読み込まれる
- 書き出し (ExportFile.write_to_file) は GPU パイプラインと Kivy アプリが必要なため
  単体テストでは扱わない。書き出しは _load_rgb の結果をそのまま使うので、ここでの向きが
  正しければ書き出しも正立になる。
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pyvips
from PIL import Image, ImageOps

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from cores import core
from imageset import ImageSet

H, W = 40, 60
MARK = 12  # 目印ブロックの一辺


def _landscape_array(dtype=np.uint8, bright=255, dark=20):
    arr = np.full((H, W, 3), dark, dtype=dtype)
    arr[:MARK, :MARK, :] = bright
    return arr


def _write(arr, path, orientation=None, **kw):
    im = pyvips.Image.new_from_array(arr, interpretation='srgb' if arr.dtype == np.uint8 else 'scrgb')
    im = im.copy()
    if orientation is not None:
        im.set_type(pyvips.GValue.gint_type, 'orientation', orientation)
    im.write_to_file(path, **kw)


def _file_orientation(path):
    with Image.open(path) as im:
        return im.getexif().get(0x0112)


def _bright_corner(img):
    """最も明るい四隅 (上下左右) を返す。JPEG の劣化を避けるため隅のブロック平均で比べる。"""
    h, w = img.shape[:2]
    k = min(h, w) // 5
    lum = img.astype(np.float64).mean(axis=2) if img.ndim == 3 else img.astype(np.float64)
    c = {
        'tl': lum[:k, :k].mean(), 'tr': lum[:k, -k:].mean(),
        'bl': lum[-k:, :k].mean(), 'br': lum[-k:, -k:].mean(),
    }
    return max(c, key=c.get)


def _load(path, exif=None):
    param = {}
    if exif is None:
        exif = {"ImageSize": f"{W}x{H}"}
    _, imgset, exif_data, param, _ = ImageSet()._load_rgb(None, path, exif, param)
    return imgset.img, exif_data


class RgbLoadOrientationTest(unittest.TestCase):
    def setUp(self):
        self._saved_config = getattr(config, '_config', None)
        self._saved_texture_size = getattr(config, '_preview_texture_size', None)
        config._config = dict(self._saved_config or {})
        config._config.update({'cat': 'cat16', 'preview_size': 384})
        config._preview_texture_size = (384, 384)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        config._config = self._saved_config
        config._preview_texture_size = self._saved_texture_size
        self.tmp.cleanup()

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_all_orientations_are_displayed_upright_like_pil(self):
        for o in range(2, 9):
            with self.subTest(orientation=o):
                path = self._path(f"o{o}.jpg")
                _write(_landscape_array(), path, orientation=o, Q=95)
                self.assertEqual(_file_orientation(path), o, "テスト画像に Orientation タグが入っていない")
                expected = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))

                img, _ = _load(path)

                self.assertEqual(img.shape[:2], expected.shape[:2])
                self.assertEqual(_bright_corner(img), _bright_corner(expected))
                if o in (5, 6, 7, 8):
                    self.assertGreater(img.shape[0], img.shape[1], "縦位置は縦長になるべき")

    def test_exif_has_no_orientation_and_size_matches_pixels(self):
        for o in (3, 6, 8):
            with self.subTest(orientation=o):
                path = self._path(f"e{o}.jpg")
                _write(_landscape_array(), path, orientation=o, Q=95)
                exif = {"ImageSize": f"{W}x{H}", "Orientation": "Rotate 90 CW"}

                img, exif_data = _load(path, exif)

                self.assertNotIn("Orientation", exif_data)
                _, _, w, h = core.get_exif_image_size(exif_data)
                self.assertEqual((w, h), (img.shape[1], img.shape[0]))

    def test_already_upright_portrait_without_tag_is_not_rotated(self):
        portrait = np.full((W, H, 3), 20, dtype=np.uint8)
        portrait[:MARK, :MARK, :] = 255
        path = self._path("portrait.jpg")
        _write(portrait, path, orientation=None, Q=95)
        self.assertIn(_file_orientation(path), (None, 1))  # libvips は既定で 1 (回転なし) を書く
        # exiftool/XMP が食い違った Orientation を主張している状況
        exif = {"ImageSize": f"{H}x{W}", "Orientation": "Rotate 270 CW"}

        img, exif_data = _load(path, exif)

        self.assertEqual(img.shape[:2], (W, H))
        self.assertGreater(img.shape[0], img.shape[1])
        self.assertEqual(_bright_corner(img), 'tl')
        self.assertNotIn("Orientation", exif_data)
        _, _, w, h = core.get_exif_image_size(exif_data)
        self.assertEqual((w, h), (H, W))

    def test_untagged_landscape_is_unchanged(self):
        path = self._path("land.jpg")
        _write(_landscape_array(), path, orientation=None, Q=95)

        img, exif_data = _load(path)

        self.assertEqual(img.shape[:2], (H, W))
        self.assertEqual(_bright_corner(img), 'tl')
        _, _, w, h = core.get_exif_image_size(exif_data)
        self.assertEqual((w, h), (W, H))

    def test_float_tiff_hdr_values_preserved_by_rotation(self):
        arr = _landscape_array(dtype=np.float32, bright=4.0, dark=0.05)
        tagged = self._path("f_tagged.tif")
        plain = self._path("f_plain.tif")
        _write(arr, tagged, orientation=6)
        _write(arr, plain, orientation=None)

        img_t, exif_t = _load(tagged)
        img_p, _ = _load(plain)

        self.assertEqual(img_t.shape[:2], (W, H))
        # Orientation 6 = 時計回りに 90 度で正立
        np.testing.assert_allclose(img_t, np.rot90(img_p, -1), atol=1e-6, rtol=0)
        self.assertGreater(float(img_t.max()), 1.0, "HDR 値が潰れている")
        self.assertEqual(_bright_corner(img_t), 'tr')
        self.assertNotIn("Orientation", exif_t)


from _decode_baseline_helper import photo_root  # noqa: E402

# 写真の根は環境変数 SHADEWAVE_PHOTO_ROOT (既定 ~/Pictures/Photos)
REAL_DIR = str(photo_root() / "X-T5/2026/2026-10-29 Ichinokurasawa")


class RgbLoadOrientationRealFileTest(unittest.TestCase):
    def setUp(self):
        self._saved_config = getattr(config, '_config', None)
        self._saved_texture_size = getattr(config, '_preview_texture_size', None)
        config._config = dict(self._saved_config or {})
        config._config.update({'cat': 'cat16', 'preview_size': 384})
        config._preview_texture_size = (384, 384)

    def tearDown(self):
        config._config = self._saved_config
        config._preview_texture_size = self._saved_texture_size

    def _real(self, name):
        path = os.path.join(REAL_DIR, name)
        if not os.path.exists(path):
            self.skipTest(f"{path} がありません")
        try:
            from utils import exiftool_safe
            exif = exiftool_safe.safe_get_metadata([path])[0]
        except Exception as e:
            self.skipTest(f"exiftool が使えません: {e}")
        return path, exif

    def test_camera_portrait_jpeg_loads_upright(self):
        path, exif = self._real("_DSF6569.JPG")
        img, exif_data = _load(path, exif)
        self.assertEqual((img.shape[1], img.shape[0]), (5152, 7728))
        self.assertNotIn("Orientation", exif_data)
        self.assertEqual(exif_data["ImageSize"], "5152x7728")

    def test_lightroom_export_portrait_loads_unrotated(self):
        path, exif = self._real("_DSF6569-2.jpg")
        img, exif_data = _load(path, exif)
        self.assertEqual((img.shape[1], img.shape[0]), (5152, 7728))
        self.assertEqual(exif_data["ImageSize"], "5152x7728")


if __name__ == "__main__":
    unittest.main()
