"""LUT の入力/出力エンコーディングと色域の扱い。

作業空間は linear ProPhoto RGB (D50)。値 >1 は HDR として有効。
.cube LUT は「エンコード済み(sRGB / Rec.709 γ2.4 / カメラ Log)の値」を入出力する
ものが大半なので、LUT に渡す前に

    ProPhoto(linear) -> LUT 入力色域(linear) -> エンコード

を行い、LUT 出力を

    デコード -> ProPhoto(linear)

へ戻す。dry/wet のブレンドは呼び出し側が linear ProPhoto 上で行う。
"""

from functools import lru_cache

import numpy as np

from effect_backends.colour_functions_reference import (
    ILLUMINANTS,
    RGB_COLOURSPACES,
    RGBColourspace,
    matrix_RGB_to_RGB,
)

# 入力エンコーディング。
LOG_FORMATS = ('slog3', 'logc4', 'clog3', 'redlog3g10', 'vlog', 'nlog', 'flog2', 'omlog400')
GAMMA_INPUTS = ('sRGB', 'Rec709')
NO_ENCODING = 'None'
INPUT_CHOICES = (NO_ENCODING,) + GAMMA_INPUTS + LOG_FORMATS
OUTPUT_CHOICES = ('Auto', 'Linear', 'sRGB', 'Rec709', 'Rec2020')

_WORKING = RGB_COLOURSPACES['Linear ProPhoto RGB']


def _from_primaries(name, r, g, b):
    """D65 白色点・指定 primaries の線形 RGB 色空間を作る。"""
    primaries = np.array([r[0], r[1], g[0], g[1], b[0], b[1]], dtype=np.float64)
    return RGBColourspace(name, primaries, ILLUMINANTS['D65'], 'D65')


_EXTRA_GAMUTS = {
    'slog3': lambda: _from_primaries('S-Gamut3.Cine', (0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    'vlog': lambda: _from_primaries('V-Gamut', (0.730, 0.280), (0.165, 0.840), (0.100, -0.030)),
    'logc4': lambda: _from_primaries('ARRI Wide Gamut 4', (0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)),
    'clog3': lambda: _from_primaries('Cinema Gamut', (0.740, 0.270), (0.170, 1.140), (0.080, -0.100)),
    'redlog3g10': lambda: _from_primaries('REDWideGamutRGB', (0.780308, 0.304253), (0.121595, 1.493994), (0.095612, -0.084589)),
}

_BUILTIN_GAMUT_NAMES = {
    'sRGB': 'Linear sRGB',
    'Rec709': 'Linear sRGB',
    'flog2': 'Linear Rec.2020',
    'nlog': 'Linear Rec.2020',
    'omlog400': 'Linear Rec.2020',
}


@lru_cache(maxsize=None)
def input_gamut(input_fmt):
    """入力エンコーディングに対応する LUT 入力色域。None なら変換しない。"""
    if input_fmt in _BUILTIN_GAMUT_NAMES:
        return RGB_COLOURSPACES[_BUILTIN_GAMUT_NAMES[input_fmt]]
    if input_fmt in _EXTRA_GAMUTS:
        return _EXTRA_GAMUTS[input_fmt]()
    return None


def resolve_output(input_fmt, output):
    """'Auto' を入力エンコーディングから具体的な出力名へ解決する。"""
    if output not in (None, 'Auto'):
        return output
    if input_fmt == NO_ENCODING:
        return 'Linear'
    if input_fmt == 'sRGB':
        return 'sRGB'
    return 'Rec709'


def output_gamut(output):
    """出力名に対応する LUT 出力色域。Linear は変換しない (None)。"""
    if output in ('sRGB', 'Rec709'):
        return RGB_COLOURSPACES['Linear sRGB']
    if output == 'Rec2020':
        return RGB_COLOURSPACES['Linear Rec.2020']
    return None


def needs_color_handling(input_fmt, output):
    """旧挙動(線形 ProPhoto を直接 LUT へ)で済むか。済まないなら True。"""
    return not (input_fmt == NO_ENCODING and resolve_output(input_fmt, output) == 'Linear')


@lru_cache(maxsize=32)
def _matrix(src_key, dst_key, cat):
    """RGB_to_RGB と同じ matrix_RGB_to_RGB 経由の 3x3 行列 (float32)。"""
    spaces = {
        'working': _WORKING,
    }
    src = spaces.get(src_key) or _lookup(src_key)
    dst = spaces.get(dst_key) or _lookup(dst_key)
    return matrix_RGB_to_RGB(src, dst, cat).astype(np.float32)


def _lookup(key):
    kind, name = key
    if kind == 'in':
        return input_gamut(name)
    return output_gamut(name)


def _apply_matrix(rgb, matrix):
    shape = rgb.shape
    return (rgb.reshape(-1, 3) @ matrix.T).reshape(shape)


def working_to_input_gamut(rgb, input_fmt, cat='cat16'):
    gamut = input_gamut(input_fmt)
    if gamut is None:
        return rgb
    return _apply_matrix(rgb, _matrix('working', ('in', input_fmt), cat))


def output_gamut_to_working(rgb, output, cat='cat16'):
    gamut = output_gamut(output)
    if gamut is None:
        return rgb
    return _apply_matrix(rgb, _matrix(('out', output), 'working', cat))


# ---- 伝達関数 ---------------------------------------------------------------

def _srgb_oetf(x):
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055).astype(np.float32)


def _srgb_eotf(y):
    y = np.clip(y, 0.0, None)
    return np.where(y <= 0.04045, y / 12.92,
                    np.power((np.maximum(y, 0.04045) + 0.055) / 1.055, 2.4)).astype(np.float32)


def _gamma_encode(x):
    return np.power(np.clip(x, 0.0, None), 1.0 / 2.4).astype(np.float32)


def _gamma_decode(y):
    return np.power(np.clip(y, 0.0, None), 2.4).astype(np.float32)


def decode_output(lut_out, output):
    """LUT 出力(エンコード値)を線形へ。Linear はそのまま。"""
    if output == 'sRGB':
        return _srgb_eotf(lut_out)
    if output in ('Rec709', 'Rec2020'):
        return _gamma_decode(lut_out)
    return lut_out


# ---- wet 経路 ---------------------------------------------------------------

def apply_lut_encoded(rgb, lut, input_fmt, output, cat='cat16'):
    """linear ProPhoto の rgb に LUT を適用し、linear ProPhoto の wet 結果を返す。

    rgb は LUT 入力として露出補正済みのもの。ブレンドや露出の戻しは呼び出し側。
    """
    from cores import cubelut
    import cores.linear_to_log_lut as linear_to_log

    rgb = np.asarray(rgb, dtype=np.float32)
    output = resolve_output(input_fmt, output)

    if input_fmt == NO_ENCODING:
        # 旧来どおり線形 ProPhoto をそのまま LUT へ(色域変換なし)。
        applied = cubelut.apply_lut(rgb, lut, overrange="preserve")
        if output == 'Linear':
            return applied  # 旧挙動とビット一致
        wet = decode_output(applied, output)
        wet = output_gamut_to_working(wet, output, cat)
        return np.maximum(wet, 0.0).astype(np.float32)

    x = working_to_input_gamut(rgb, input_fmt, cat)
    x = np.maximum(x, 0.0)

    scale = None
    if input_fmt in GAMMA_INPUTS:
        # HDR(>1) は最大チャンネルで正規化して LUT へ渡し、出力に掛け戻す(色相保持)。
        scale = np.maximum(1.0, x.max(axis=-1, keepdims=True))
        x = x / scale
        encoded = _srgb_oetf(x) if input_fmt == 'sRGB' else _gamma_encode(x)
    else:
        encoded = linear_to_log.process_image(np.ascontiguousarray(x, dtype=np.float32), input_fmt)

    applied = cubelut.apply_lut(encoded, lut, overrange="clip")
    wet = decode_output(applied, output)
    if scale is not None:
        wet = wet * scale
    wet = output_gamut_to_working(wet, output, cat)
    return np.maximum(wet, 0.0).astype(np.float32)
