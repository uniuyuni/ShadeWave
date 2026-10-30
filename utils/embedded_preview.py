"""RAW 埋め込みプレビュー（PreviewImage / JpgFromRaw 等）の向き補正。

埋め込み JPEG が自前の EXIF Orientation を持つかはメーカー次第:
- Fuji RAF: JPEG 側に Orientation があり、exif_transpose で正しい向きになる。
- Pentax PEF / Sony ARW / Nikon NEF / DNG 等: JPEG 側に Orientation が無く、
  画素はセンサー向き（横長）のまま。RAW 本体（IFD0）の Orientation を適用する必要がある。
"""
import io

import numpy as np
from PIL import Image as PILImage, ImageOps as PILImageOps

import utils.utils as utils

_EXIF_ORIENTATION_TAG = 0x0112


def apply_exif_orientation(img, orientation):
    """numpy 画像 (H, W[, C]) に EXIF Orientation (1〜8 または英語表記) を適用する。

    PIL.ImageOps.exif_transpose と同じ変換。
    """
    o = utils.normalize_exif_orientation(orientation)
    if o == 2:
        img = img[:, ::-1]
    elif o == 3:
        img = img[::-1, ::-1]
    elif o == 4:
        img = img[::-1, :]
    elif o == 5:
        img = np.swapaxes(img, 0, 1)
    elif o == 6:
        img = np.rot90(img, -1)
    elif o == 7:
        img = np.rot90(img, 2).swapaxes(0, 1)
    elif o == 8:
        img = np.rot90(img, 1)
    return np.ascontiguousarray(img)


def decode_embedded_preview(data, parent_orientation):
    """埋め込みプレビューのバイト列をデコードし、表示向きの RGB uint8 配列を返す。

    プレビュー自身が Orientation (≠1) を持つならそれに従い、持たなければ
    RAW 本体の Orientation (parent_orientation) を適用する。
    """
    with PILImage.open(io.BytesIO(data)) as img:
        own = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        if own not in (None, 1):
            img = PILImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"))
        arr = np.array(img.convert("RGB"))

    parent = utils.normalize_exif_orientation(parent_orientation)
    if parent in (5, 6, 7, 8) and arr.shape[0] > arr.shape[1]:
        # 画素が既に縦長＝カメラ側で回転済みのプレビュー。二重回転を避ける。
        return arr
    return apply_exif_orientation(arr, parent)
