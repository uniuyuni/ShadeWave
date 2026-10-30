"""埋め込み ICC プロファイルの最小パーサと、読み込み画像のリニア ProPhoto RGB への変換。

RGB 画像 (JPEG/PNG/TIFF/HEIF 等) は埋め込みプロファイルの TRC (rTRC/gTRC/bTRC, グレイは kTRC)
でデコードし、プライマリは名前が既知ならその色空間、未知ならプロファイルの rXYZ/gXYZ/bXYZ
(PCS D50) から求める。既知の名前で TRC が標準 CCTF とほぼ一致する場合は、従来どおり標準
CCTF をそのまま使う (sRGB JPEG 等の結果を一切変えないため)。
"""

import struct

import numpy as np


# 既知プロファイルの TRC を標準 CCTF と同一視する許容誤差 ([0, 1] での最大絶対差)。
# sRGB の 1024 点テーブルや ProPhoto の純ガンマ 1.8 (ROMM のトウ無し) はこの範囲に収まり、
# リニアや gamma 2.2 を sRGB と取り違えるような差 (> 3e-3) は収まらない。
_STANDARD_CCTF_TOLERANCE = 2e-3


def _s15fixed16(data):
    return struct.unpack('>i', data)[0] / 65536.0


def _u8fixed8(data):
    return struct.unpack('>H', data)[0] / 256.0


def parse_tag_table(data):
    """ICC バイト列からタグ署名 -> タグデータの dict を返す。"""
    count = struct.unpack('>I', data[128:132])[0]
    tags = {}
    for i in range(count):
        offset = 132 + i * 12
        signature = data[offset:offset + 4].decode('latin1')
        tag_offset, tag_size = struct.unpack('>II', data[offset + 4:offset + 12])
        tags[signature] = data[tag_offset:tag_offset + tag_size]
    return tags


def _xyz_tag_value(tag):
    if tag is None or tag[:4] != b'XYZ ' or len(tag) < 20:
        return None
    return np.array([_s15fixed16(tag[8 + i * 4:12 + i * 4]) for i in range(3)], dtype=np.float64)


def colorant_matrix(tags):
    """rXYZ/gXYZ/bXYZ から リニア RGB -> XYZ(D50) の 3x3 行列を返す。無ければ None。"""
    columns = [_xyz_tag_value(tags.get(name)) for name in ('rXYZ', 'gXYZ', 'bXYZ')]
    if any(c is None for c in columns):
        return None
    matrix = np.column_stack(columns)
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    return matrix


def _table_decoder(table):
    xs = np.linspace(0.0, 1.0, len(table), dtype=np.float64)
    ys = np.asarray(table, dtype=np.float64)
    slope_lo = (ys[1] - ys[0]) / (xs[1] - xs[0])
    slope_hi = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])

    def decode(x):
        y = np.interp(x, xs, ys)
        # [0, 1] の外 (float 画像の HDR 値・負値) は端の区間の傾きで線形に延長する
        y = np.where(x > 1.0, ys[-1] + (x - 1.0) * slope_hi, y)
        y = np.where(x < 0.0, ys[0] + x * slope_lo, y)
        return y
    return decode


def _gamma_decoder(gamma):
    def decode(x):
        return np.sign(x) * np.power(np.abs(x), gamma)
    return decode


def _para_decoder(function_type, p):
    g = p[0]
    if function_type == 0:
        return _gamma_decoder(g)
    a, b = p[1], p[2]
    if function_type in (1, 2):
        c = p[3] if function_type == 2 else 0.0
        threshold = -b / a

        def decode(x):
            return np.where(x >= threshold, np.power(np.maximum(a * x + b, 0.0), g) + c, c)
        return decode
    if function_type in (3, 4):
        c, d = p[3], p[4]
        e = p[5] if function_type == 4 else 0.0
        f = p[6] if function_type == 4 else 0.0

        def decode(x):
            high = np.power(np.maximum(a * x + b, 0.0), g) + e
            return np.where(x >= d, high, c * x + f)
        return decode
    return None


def curve_decoder(tag):
    """TRC タグ (curv/para) から (decode 関数, リニアか) を返す。解釈できなければ None。"""
    if not tag or len(tag) < 12:
        return None
    tag_type = tag[:4]
    if tag_type == b'curv':
        count = struct.unpack('>I', tag[8:12])[0]
        if count == 0:
            return (lambda x: x), True
        if count == 1:
            gamma = _u8fixed8(tag[12:14])
            if abs(gamma - 1.0) < 1e-6:
                return (lambda x: x), True
            return _gamma_decoder(gamma), False
        raw = tag[12:12 + count * 2]
        if len(raw) < count * 2:
            return None
        table = np.frombuffer(raw, dtype='>u2').astype(np.float64) / 65535.0
        return _table_decoder(table), False

    if tag_type == b'para':
        function_type = struct.unpack('>H', tag[8:10])[0]
        param_counts = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}
        count = param_counts.get(function_type)
        if count is None or len(tag) < 12 + count * 4:
            return None
        p = [_s15fixed16(tag[12 + i * 4:16 + i * 4]) for i in range(count)]
        if function_type == 0 and abs(p[0] - 1.0) < 1e-6:
            return (lambda x: x), True
        decoder = _para_decoder(function_type, p)
        if decoder is None:
            return None
        return decoder, False

    return None


def channel_decoders(tags):
    """R/G/B 各チャンネルの TRC デコーダ。グレイプロファイルは kTRC を 3 チャンネルに使う。"""
    if all(name in tags for name in ('rTRC', 'gTRC', 'bTRC')):
        decoders = [curve_decoder(tags[name]) for name in ('rTRC', 'gTRC', 'bTRC')]
    elif 'kTRC' in tags:
        decoders = [curve_decoder(tags['kTRC'])] * 3
    else:
        return None
    if any(d is None for d in decoders):
        return None
    return decoders


def decode_channels(img, decoders):
    if all(is_linear for _, is_linear in decoders):
        return np.asarray(img, dtype=np.float32)
    x = np.asarray(img, dtype=np.float64)
    out = np.empty_like(x)
    for ch, (decode, _) in enumerate(decoders):
        out[..., ch] = decode(x[..., ch])
    return out.astype(np.float32)


def _matches_standard_cctf(decoders, colour_space, colour_functions):
    ramp = np.linspace(0.0, 1.0, 1025, dtype=np.float64)
    ramp_rgb = np.repeat(ramp[:, None], 3, axis=1)
    standard = colour_functions.RGB_to_RGB(ramp_rgb, colour_space, colour_space, apply_cctf_decoding=True)
    embedded = np.stack([decode(ramp) for decode, _ in decoders], axis=1)
    return float(np.max(np.abs(embedded - standard))) <= _STANDARD_CCTF_TOLERANCE


def _matrix_to_prophoto(matrix_rgb_to_xyz_d50, colour_functions):
    prophoto = colour_functions.RGB_COLOURSPACES['ProPhoto RGB']
    m = prophoto.XYZ_to_RGB_matrix @ matrix_rgb_to_xyz_d50
    # ICC の PCS D50 と ProPhoto 白色点の丸め差で無彩色がずれないよう、RGB(1,1,1) を (1,1,1) に合わせる
    return m / (m @ np.ones(3))[:, None]


def rgb_to_prophoto_linear(img, icc_data, profile_name, known_spaces, cat, colour_functions):
    """読み込んだ RGB 画像 ([0,1] 正規化済み、float 画像は HDR 値可) をリニア ProPhoto RGB へ変換する。

    Args:
        img: (H, W, 3) float32
        icc_data: 埋め込み ICC のバイト列 (無ければ None)
        profile_name: プロファイル説明文 (無ければ 'sRGB')
        known_spaces: プロファイル名 -> colour 色空間名 (core.ICC_PROFILE_TO_COLOR_SPACE)
        cat: 色順応変換名
        colour_functions: effect_backends.colour_functions_adapter
    """
    tags = {}
    if icc_data:
        try:
            tags = parse_tag_table(bytes(icc_data))
        except Exception:
            tags = {}
    decoders = channel_decoders(tags) if tags else None

    known_space = known_spaces.get(profile_name)
    if known_space is not None:
        if decoders is None or _matches_standard_cctf(decoders, known_space, colour_functions):
            return colour_functions.RGB_to_RGB(img, known_space, 'ProPhoto RGB', cat,
                                               apply_cctf_decoding=True, apply_gamut_mapping=False)
        linear = decode_channels(img, decoders)
        return colour_functions.RGB_to_RGB(linear, known_space, 'ProPhoto RGB', cat,
                                           apply_cctf_decoding=False, apply_gamut_mapping=False)

    matrix = colorant_matrix(tags) if tags else None
    if decoders is None and matrix is None:
        # 従来どおり sRGB とみなす
        return colour_functions.RGB_to_RGB(img, 'sRGB', 'ProPhoto RGB', cat,
                                           apply_cctf_decoding=True, apply_gamut_mapping=False)

    if decoders is not None:
        linear = decode_channels(img, decoders)
    else:
        linear = colour_functions.sRGB_to_linear(img).astype(np.float32)

    if matrix is None:
        return colour_functions.RGB_to_RGB(linear, 'sRGB', 'ProPhoto RGB', cat,
                                           apply_cctf_decoding=False, apply_gamut_mapping=False)

    m = _matrix_to_prophoto(matrix, colour_functions).astype(np.float32)
    return np.dot(linear.reshape(-1, 3), m.T).reshape(linear.shape)
