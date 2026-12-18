"""RAW 埋め込みプレビューの向き補正（PEF 縦位置でサムネイル/プレビューが横倒しになるバグ）。

OK 条件: 縦位置で撮った RAW の埋め込みプレビューが、
- JPEG 自身に Orientation が無い（PEF/ARW/NEF/DNG）→ RAW 本体の Orientation で縦向きになる
- JPEG 自身に Orientation がある（RAF）→ 自前のタグで 1 回だけ回転し縦向きになる（二重回転しない）
"""
import io
import pathlib
import shutil
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image as PILImage, ImageOps as PILImageOps

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import embedded_preview  # noqa: E402
from _decode_baseline_helper import photo_root  # noqa: E402

# 写真の根は環境変数 SHADEWAVE_PHOTO_ROOT (既定 ~/Pictures/Photos)
PEF_PORTRAIT = photo_root() / "K-70/2026/2026-10-22 Kannai/IMGP1715.PEF"
RAF_PORTRAIT = photo_root() / "X-T5/2026/2026-10-29 Ichinokurasawa/_DSF6809.RAF"


def _landscape_image():
    """横長 (H=40, W=60) で左上だけ赤い画像。"""
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)
    img[:10, :10] = (255, 0, 0)
    return img


def _jpeg_bytes(arr, orientation=None):
    pil = PILImage.fromarray(arr)
    buf = io.BytesIO()
    if orientation is None:
        pil.save(buf, format="JPEG", quality=95)
    else:
        exif = PILImage.Exif()
        exif[0x0112] = orientation
        pil.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


def _red_corner(arr):
    h, w = arr.shape[:2]
    corners = {
        "top_left": arr[2, 2], "top_right": arr[2, w - 3],
        "bottom_left": arr[h - 3, 2], "bottom_right": arr[h - 3, w - 3],
    }
    return [k for k, v in corners.items() if v[0] > 200 and v[2] < 60]


class ApplyExifOrientationTest(unittest.TestCase):
    def test_matches_pil_exif_transpose_for_all_orientations(self):
        rng = np.random.default_rng(0)
        src = rng.integers(0, 256, size=(5, 7, 3), dtype=np.uint8)
        for o in range(1, 9):
            pil = PILImage.fromarray(src)
            exif = pil.getexif()
            exif[0x0112] = o
            pil.info["exif"] = exif.tobytes()
            expected = np.array(PILImageOps.exif_transpose(pil))
            got = embedded_preview.apply_exif_orientation(src, o)
            np.testing.assert_array_equal(got, expected, err_msg=f"orientation={o}")

    def test_accepts_exiftool_string(self):
        src = _landscape_image()
        got = embedded_preview.apply_exif_orientation(src, "Rotate 270 CW")
        self.assertEqual(got.shape[:2], (60, 40))
        self.assertEqual(_red_corner(got), ["bottom_left"])


class DecodeEmbeddedPreviewTest(unittest.TestCase):
    def test_untagged_preview_uses_parent_orientation(self):
        # PEF: JPEG にタグ無し、IFD0 が Rotate 270 CW
        data = _jpeg_bytes(_landscape_image())
        got = embedded_preview.decode_embedded_preview(data, "Rotate 270 CW")
        self.assertEqual(got.shape[:2], (60, 40))
        self.assertEqual(_red_corner(got), ["bottom_left"])

    def test_tagged_preview_is_rotated_once(self):
        # RAF: JPEG 自身が Orientation=8 を持ち、IFD0 も 8
        data = _jpeg_bytes(_landscape_image(), orientation=8)
        got = embedded_preview.decode_embedded_preview(data, 8)
        self.assertEqual(got.shape[:2], (60, 40))
        self.assertEqual(_red_corner(got), ["bottom_left"])

    def test_already_portrait_untagged_preview_is_not_rotated_again(self):
        portrait = np.ascontiguousarray(np.rot90(_landscape_image(), 1))
        data = _jpeg_bytes(portrait)
        got = embedded_preview.decode_embedded_preview(data, 8)
        self.assertEqual(got.shape[:2], (60, 40))
        self.assertEqual(_red_corner(got), ["bottom_left"])

    def test_landscape_raw_keeps_preview(self):
        data = _jpeg_bytes(_landscape_image())
        got = embedded_preview.decode_embedded_preview(data, "Horizontal (normal)")
        self.assertEqual(got.shape[:2], (40, 60))
        self.assertEqual(_red_corner(got), ["top_left"])


def _exiftool_preview(path):
    out = subprocess.run(["exiftool", "-b", "-PreviewImage", str(path)], capture_output=True, check=True)
    orient = subprocess.run(["exiftool", "-n", "-s3", "-IFD0:Orientation", str(path)],
                            capture_output=True, check=True, text=True).stdout.strip()
    return out.stdout, int(orient)


@unittest.skipUnless(shutil.which("exiftool"), "exiftool not found")
class RealRawPreviewTest(unittest.TestCase):
    def _assert_portrait(self, path):
        if not path.exists():
            self.skipTest(f"{path} not found")
        data, orient = _exiftool_preview(path)
        self.assertIn(orient, (5, 6, 7, 8))
        got = embedded_preview.decode_embedded_preview(data, orient)
        self.assertGreater(got.shape[0], got.shape[1], f"{path.name} preview should be portrait")

    def test_pef_portrait_preview(self):
        self._assert_portrait(PEF_PORTRAIT)

    def test_raf_portrait_preview(self):
        self._assert_portrait(RAF_PORTRAIT)


if __name__ == "__main__":
    unittest.main()
