"""RGB 画像読み込み (_load_rgb) が埋め込み ICC の TRC/プライマリでデコードすることのゴールテスト。

- リニア ICC 付き float32 TIFF はリニア値がそのまま (ProPhoto リニアへの色変換のみで) 読み込まれる
- 8bit sRGB JPEG / ProPhoto(γ1.8) 付き 16bit TIFF は従来と完全に同じ結果になる
"""

import os
import struct
import sys
import tempfile
import unittest

import numpy as np
import pyvips

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from effect_backends import colour_functions_adapter as colour_functions
from imageset import ImageSet


# ---------------------------------------------------------------------------
# 最小限の ICC v2 プロファイル生成 (desc/wtpt/rXYZ/gXYZ/bXYZ/rTRC/gTRC/bTRC/cprt)
# ---------------------------------------------------------------------------

D50 = (0.9642, 1.0, 0.8249)


def _s15f16(v):
    return struct.pack('>i', int(round(v * 65536.0)))


def _xyz_tag(xyz):
    return b'XYZ ' + b'\0' * 4 + b''.join(_s15f16(v) for v in xyz)


def _desc_tag(text):
    ascii_bytes = text.encode('ascii') + b'\0'
    return (b'desc' + b'\0' * 4 + struct.pack('>I', len(ascii_bytes)) + ascii_bytes
            + struct.pack('>II', 0, 0) + struct.pack('>HB', 0, 0) + b'\0' * 67)


def _text_tag(text):
    return b'text' + b'\0' * 4 + text.encode('ascii') + b'\0'


def _curv_gamma(gamma):
    return b'curv' + b'\0' * 4 + struct.pack('>I', 1) + struct.pack('>H', int(round(gamma * 256.0))) + b'\0\0'


def _curv_table(values):
    q = np.clip(np.round(np.asarray(values) * 65535.0), 0, 65535).astype('>u2')
    return b'curv' + b'\0' * 4 + struct.pack('>I', len(q)) + q.tobytes()


def _make_icc(description, rgb_to_xyz_d50, trc_tag):
    tags = [
        ('desc', _desc_tag(description)),
        ('cprt', _text_tag('test')),
        ('wtpt', _xyz_tag(D50)),
        ('rXYZ', _xyz_tag(rgb_to_xyz_d50[:, 0])),
        ('gXYZ', _xyz_tag(rgb_to_xyz_d50[:, 1])),
        ('bXYZ', _xyz_tag(rgb_to_xyz_d50[:, 2])),
        ('rTRC', trc_tag),
        ('gTRC', trc_tag),
        ('bTRC', trc_tag),
    ]
    table_size = 4 + 12 * len(tags)
    offset = 128 + table_size
    entries = b''
    body = b''
    for sig, data in tags:
        while (offset + len(body)) % 4:
            body += b'\0'
        entries += sig.encode('ascii') + struct.pack('>II', offset + len(body), len(data))
        body += data
    total = 128 + table_size + len(body)
    header = (struct.pack('>I', total) + b'\0' * 4 + struct.pack('>I', 0x02100000)
              + b'mntr' + b'RGB ' + b'XYZ ' + b'\0' * 12 + b'acsp' + b'\0' * 4
              + struct.pack('>I', 0) + b'\0' * 8 + b'\0' * 8 + struct.pack('>I', 0)
              + b''.join(_s15f16(v) for v in D50) + b'\0' * 4 + b'\0' * 16 + b'\0' * 28)
    assert len(header) == 128
    return header + struct.pack('>I', len(tags)) + entries + body


def _rgb_to_xyz_d50(space):
    # space のリニア RGB -> XYZ(D50)。ProPhoto (白色点 D50) 経由で Bradford 順応させる。
    prophoto = colour_functions.RGB_COLOURSPACES['ProPhoto RGB']
    return prophoto.RGB_to_XYZ_matrix @ colour_functions.matrix_RGB_to_RGB(space, 'ProPhoto RGB', 'Bradford')


def _save(arr, path, icc_bytes, **kwargs):
    arr = np.ascontiguousarray(arr)
    fmt = {np.dtype(np.float32): 'float', np.dtype(np.uint16): 'ushort', np.dtype(np.uint8): 'uchar'}[arr.dtype]
    h, w, b = arr.shape
    img = pyvips.Image.new_from_memory(arr.tobytes(), w, h, b, fmt)
    if icc_bytes is not None:
        img = img.copy()
        img.set_type(pyvips.GValue.blob_type, 'icc-profile-data', icc_bytes)
    img.write_to_file(path, **kwargs)


def _old_behaviour(decoded_uint_or_float, space):
    """修正前の _load_rgb の色変換 (名前から CCTF を決める) を再現した期待値。"""
    x = decoded_uint_or_float
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255
    elif x.dtype == np.uint16:
        x = x.astype(np.float32) / 65535
    out = colour_functions.RGB_to_RGB(x, space, 'ProPhoto RGB', config.get_config('cat'),
                                      apply_cctf_decoding=True, apply_gamut_mapping=False)
    return colour_functions.apply_RGB_gamut_mapping(out).astype(np.float32)


def _load(path, shape):
    param = {}
    exif = {"ImageSize": f"{shape[1]}x{shape[0]}"}
    _, imgset, _, param, _ = ImageSet()._load_rgb(None, path, exif, param)
    return imgset.img, param


class RgbLoadIccTrcTest(unittest.TestCase):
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

    def test_float_tiff_with_linear_srgb_d50_profile_keeps_linear_values(self):
        # リニア sRGB プライマリ / D50 の自作 ICC 付き 32bit float TIFF (HDR 値を含む)
        linear = np.array([
            [[0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]],
            [[4.0, 4.0, 4.0], [0.8, 0.3, 0.1], [0.1, 0.4, 0.7], [2.5, 1.2, 0.6]],
        ], dtype=np.float32)
        icc = _make_icc('Linear sRGB D50 (test)', _rgb_to_xyz_d50('sRGB'), _curv_gamma(1.0))
        path = self._path('linear.tif')
        _save(linear, path, icc)

        img, param = _load(path, linear.shape)

        # ICC では RGB(1,1,1) = PCS 白 (D50) = ProPhoto の白なので、無彩色は無彩色のまま同じ値になる。
        # 参照ライブラリの sRGB->ProPhoto Bradford 行列は白色点の丸めで白が 3e-4 ほどずれるため、白を合わせて使う。
        m = colour_functions.matrix_RGB_to_RGB('sRGB', 'ProPhoto RGB', 'Bradford')
        m = m / m.sum(axis=1, keepdims=True)
        expected = linear.reshape(-1, 3) @ m.T
        expected = expected.reshape(linear.shape)
        scale = np.maximum(np.max(np.abs(expected), axis=-1, keepdims=True), 1e-3)
        rel = np.abs(img - expected) / scale
        self.assertLessEqual(float(rel.max()), 1e-4, f"img={img}\nexpected={expected}")
        # 無彩色はそのまま無彩色・同じ値 (ミドルグレー 0.18 が暗くならない、HDR 4.0 も保持)
        np.testing.assert_allclose(img[0, 1], [0.18] * 3, rtol=1e-4)
        np.testing.assert_allclose(img[1, 0], [4.0] * 3, rtol=1e-4)
        self.assertTrue(param['scene_referred'])

    def test_known_name_with_linear_trc_is_not_gamma_decoded(self):
        # 名前は既知 (ProPhoto RGB) でも TRC がリニアならガンマデコードしない
        linear = np.array([[[0.18, 0.18, 0.18], [0.6, 0.2, 0.05], [3.0, 2.0, 1.0]]], dtype=np.float32)
        icc = _make_icc('ProPhoto RGB', _rgb_to_xyz_d50('ProPhoto RGB'), _curv_gamma(1.0))
        path = self._path('prophoto_linear.tif')
        _save(linear, path, icc)

        img, _ = _load(path, linear.shape)

        np.testing.assert_allclose(img, linear, rtol=1e-5, atol=1e-7)

    def test_8bit_srgb_jpeg_decodes_exactly_as_before(self):
        rng = np.random.default_rng(0)
        src = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        xs = np.linspace(0.0, 1.0, 1024)
        srgb_table = np.where(xs <= 0.04045, xs / 12.92, ((xs + 0.055) / 1.055) ** 2.4)
        icc = _make_icc('sRGB IEC61966-2.1', _rgb_to_xyz_d50('sRGB'), _curv_table(srgb_table))
        path = self._path('srgb.jpg')
        _save(src, path, icc, Q=95)

        decoded = np.array(pyvips.Image.new_from_file(path))
        img, param = _load(path, src.shape)

        np.testing.assert_array_equal(img, _old_behaviour(decoded, 'sRGB'))
        self.assertFalse(param['scene_referred'])

    def test_16bit_tiff_with_prophoto_profile_decodes_exactly_as_before(self):
        rng = np.random.default_rng(1)
        src = rng.integers(0, 65536, size=(8, 8, 3), dtype=np.uint16)
        icc = _make_icc('ProPhoto RGB', _rgb_to_xyz_d50('ProPhoto RGB'), _curv_gamma(1.8))
        path = self._path('prophoto16.tif')
        _save(src, path, icc)

        decoded = np.array(pyvips.Image.new_from_file(path))
        self.assertEqual(decoded.dtype, np.uint16)
        img, param = _load(path, src.shape)

        np.testing.assert_array_equal(img, _old_behaviour(decoded, 'ProPhoto RGB'))
        self.assertFalse(param['scene_referred'])

    def test_no_profile_is_treated_as_srgb_as_before(self):
        rng = np.random.default_rng(2)
        src = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
        path = self._path('noprofile.png')
        _save(src, path, None)

        img, _ = _load(path, src.shape)

        np.testing.assert_array_equal(img, _old_behaviour(src, 'sRGB'))


if __name__ == '__main__':
    unittest.main()
