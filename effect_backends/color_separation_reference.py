"""Reference Color Separation implementation."""

from __future__ import annotations

import cv2
import numpy as np

import cores.hlsrgb as hlsrgb


def gaussian_blur_cv(src, ksize=(3, 3), sigma=0.0):
    if ksize == (0, 0) and sigma == 0.0:
        return src
    return cv2.GaussianBlur(src, ksize, sigma)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1.0e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# 明るさによる効きの切り替えは対数輝度(EV)でゆるやかに行う。リニア値の固定しきい値で
# 急に切り替えると、露出を少し変えただけで効きが大きく変わり、彩度・色が崩れるため。
SHADOW_GATE_SPAN_EV = 4.5
HDR_PROTECT_SPAN_EV = 2.5
# カラーデンシティの彩度上乗せの基準(相対彩度)。18%グレーでの旧基準(絶対彩度 0.10)相当。
DENSITY_RELATIVE_CHROMA = 0.55
# カラーセパレーション最大時の彩度ゲイン(1 + この値)
SEPARATION_MAX_GAIN = 0.70
# 色域の端までの余裕のうち、ここから先は色相を保ったままなめらかに圧縮する
GAMUT_KNEE = 0.85
_KR, _KG, _KB = 0.2126, 0.7152, 0.0722


def _gamut_extent(rgb, lower):
    """輝度からの色差が、各チャンネルの下限(lower)までの余裕をどれだけ使っているか(1 で境界)。"""
    y = (_KR * rgb[..., 0] + _KG * rgb[..., 1] + _KB * rgb[..., 2])[..., None]
    d = rgb - y
    room = y - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        used = np.where(d < 0.0, np.where(room > 0.0, -d / room, 1.0e30), 0.0)
    return y, d, used.max(axis=-1)


def gamut_soft_compress(src, out):
    """処理で増えた彩度を、色相・輝度を保ったまま色域内へなめらかに収める。

    チャンネル単位で下限クリップすると色相がずれ、色どうしが同じ方向へ寄って分離が崩れる。
    入力がもともと使っていた余裕(e_src)か GAMUT_KNEE の大きい方から先だけを tanh で圧縮するので、
    入力で彩度が高い色ほど出力でも高いという順序が保たれる。
    """
    lower = np.minimum(src, 0.0)
    _, _, e_src = _gamut_extent(src, lower)
    y, d, e_out = _gamut_extent(out, lower)
    t = np.maximum(GAMUT_KNEE, np.minimum(e_src, 1.0))
    over = (e_out > t) & (y[..., 0] > 0.0)
    span = np.maximum(1.0 - t, 1.0e-6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e_new = np.where(1.0 - t > 1.0e-6,
                         t + span * np.tanh(np.minimum((e_out - t) / span, 20.0)),
                         1.0)
        # 余裕が無いチャンネルは e_out=1e30 となり k≒0(無彩色)になる(ネイティブ版と同じ表現)
        k = np.where(over, e_new / e_out, 1.0)
    out = y + d * k[..., None]
    return np.maximum(out, lower)


def _log2_luma(y):
    return np.log2(np.maximum(y, 1.0e-8))


def shadow_gate(full_from, y):
    """輝度が full_from 以上で 1、そこから SHADOW_GATE_SPAN_EV 段下へ向けてゆるやかに 0 へ。"""
    top = np.log2(full_from)
    return smoothstep(top - SHADOW_GATE_SPAN_EV, top, _log2_luma(y))


def hdr_protect(start, y):
    """輝度が start までは 1、そこから HDR_PROTECT_SPAN_EV 段上へ向けてゆるやかに 0 へ。"""
    bottom = np.log2(start)
    return 1.0 - smoothstep(bottom, bottom + HDR_PROTECT_SPAN_EV, _log2_luma(y))


def _apply_subtractive_saturation(rgb, amount):
    amount = np.clip(float(amount), -1.0, 1.0)
    if amount == 0.0:
        return rgb

    src = np.asarray(rgb, dtype=np.float32)
    y = (0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]).astype(np.float32, copy=False)
    neutral = y[..., None]
    chroma_vec = src - neutral
    chroma = np.sqrt(np.sum(chroma_vec * chroma_vec, axis=-1))
    relative_chroma = chroma / (np.maximum(y, 0.0) + 1.0e-4)
    chroma_gate = smoothstep(0.025, 0.42, relative_chroma)
    midtone_gate = shadow_gate(0.24, y) * hdr_protect(1.7, y)

    if amount > 0.0:
        vivid_rolloff = 1.0 - 0.45 * smoothstep(0.95, 2.20, relative_chroma)
        sat_gain = 1.0 + amount * 0.55 * chroma_gate * midtone_gate * vivid_rolloff
        density = 1.0 - amount * 0.18 * chroma_gate * midtone_gate
    else:
        soften = -amount
        sat_gain = 1.0 - soften * 0.42 * chroma_gate * midtone_gate
        density = 1.0 + soften * 0.08 * chroma_gate * midtone_gate

    out = neutral + chroma_vec * sat_gain[..., None]
    return (out * density[..., None]).astype(np.float32, copy=False)


def apply_color_separation(
    img_float32,
    shadow_chroma_clean=0.0,
    shadow_threshold=0.2,
    color_separation=0.0,
    chroma_clarity=0.0,
    color_density=0.0,
    subtractive_saturation=0.0,
    opponent_contrast=0.0,
):
    """
    Clean low-luminance chroma and gently separate colors in linear RGB.

    The operation is intentionally conservative:
    - all-zero parameters are an exact identity,
    - vivid colors are protected from shadow chroma cleaning,
    - color separation is reduced on already vivid pixels,
    - newly introduced negative values are limited to the input lower bound.
    """
    shadow_chroma_clean = float(shadow_chroma_clean)
    shadow_threshold = float(shadow_threshold)
    color_separation = float(color_separation)
    chroma_clarity = float(chroma_clarity)
    color_density = float(color_density)
    subtractive_saturation = float(subtractive_saturation)
    opponent_contrast = float(opponent_contrast)
    if (shadow_chroma_clean == 0.0 and color_separation == 0.0
            and chroma_clarity == 0.0 and color_density == 0.0
            and subtractive_saturation == 0.0
            and opponent_contrast == 0.0):
        return img_float32

    src = np.asarray(img_float32, dtype=np.float32)
    ycbcr = hlsrgb.linear_rgb_to_ycbcr(src)
    y, cb, cr = cv2.split(ycbcr)

    chroma = np.sqrt(cb * cb + cr * cr)
    relative_chroma = chroma / (np.maximum(y, 0.0) + 1.0e-4)

    if shadow_chroma_clean > 0.0 and shadow_threshold > 0.0:
        threshold = max(shadow_threshold, 1.0e-4)
        shadow_mask = 1.0 - smoothstep(threshold * 0.35, threshold, y)
        vivid_protect = smoothstep(0.12, 0.45, relative_chroma)
        clean_amount = np.clip(shadow_chroma_clean, 0.0, 1.0) * 0.9
        clean_scale = 1.0 - clean_amount * shadow_mask * (1.0 - vivid_protect)
        cb = cb * clean_scale
        cr = cr * clean_scale

    if chroma_clarity != 0.0:
        chroma = np.sqrt(cb * cb + cr * cr)
        relative_chroma = chroma / (np.maximum(y, 0.0) + 1.0e-4)
        midtone_mask = shadow_gate(0.18, y)
        hdr_protect_w = hdr_protect(1.6, y)
        neutral_gate = smoothstep(0.015, 0.10, relative_chroma)
        vivid_limit = 1.0 - 0.45 * smoothstep(0.80, 1.80, relative_chroma)
        clarity_weight = midtone_mask * hdr_protect_w * neutral_gate * vivid_limit
        clarity_gain = np.clip(chroma_clarity, -1.0, 1.0)
        cb32 = cb.astype(np.float32, copy=False)
        cr32 = cr.astype(np.float32, copy=False)
        cb_local = gaussian_blur_cv(cb32, (0, 0), 1.2)
        cr_local = gaussian_blur_cv(cr32, (0, 0), 1.2)
        cb_base = gaussian_blur_cv(cb32, (0, 0), 7.0)
        cr_base = gaussian_blur_cv(cr32, (0, 0), 7.0)
        cb = cb + (cb_local - cb_base) * clarity_gain * 1.15 * clarity_weight
        cr = cr + (cr_local - cr_base) * clarity_gain * 1.15 * clarity_weight

    if color_separation > 0.0:
        chroma = np.sqrt(cb * cb + cr * cr)
        relative_chroma = chroma / (np.maximum(y, 0.0) + 1.0e-4)
        midtone_mask = shadow_gate(0.22, y)
        hdr_protect_w = hdr_protect(1.6, y)
        vivid_limit = 1.0 - 0.65 * smoothstep(0.30, 0.90, relative_chroma)
        sep_gain = 1.0 + np.clip(color_separation, 0.0, 1.0) * SEPARATION_MAX_GAIN * midtone_mask * hdr_protect_w * vivid_limit
        cb = cb * sep_gain
        cr = cr * sep_gain

    if color_density != 0.0:
        chroma = np.sqrt(cb * cb + cr * cr)
        relative_chroma = chroma / (np.maximum(y, 0.0) + 1.0e-4)
        midtone_mask = shadow_gate(0.24, y) * hdr_protect(1.4, y)
        neutral_gate = smoothstep(0.025, 0.18, relative_chroma)
        density_value = np.clip(color_density, -1.0, 1.0)
        if density_value > 0.0:
            vivid_rolloff = 1.0 - 0.85 * smoothstep(0.45, 1.05, relative_chroma)
            density_amount = density_value * midtone_mask * neutral_gate * vivid_rolloff
            # 相対彩度で上乗せ量を決める(絶対彩度だと暗い画素ほど倍率が大きくなり露出で色が変わる)
            k = DENSITY_RELATIVE_CHROMA
            target_rc = relative_chroma + k * np.tanh(np.minimum(relative_chroma / k, 20.0))
            density_gain = 1.0 + density_amount * ((target_rc / (relative_chroma + 1.0e-6)) - 1.0)
        else:
            vivid_rolloff = 1.0 - 0.35 * smoothstep(0.70, 1.60, relative_chroma)
            density_amount = (-density_value) * midtone_mask * neutral_gate * vivid_rolloff
            density_gain = 1.0 - 0.40 * density_amount
        cb = cb * density_gain
        cr = cr * density_gain

    y = y.astype(np.float32, copy=False)
    cb = cb.astype(np.float32, copy=False)
    cr = cr.astype(np.float32, copy=False)
    out = hlsrgb.linear_ycbcr_to_rgb(cv2.merge((y, cb, cr))).astype(np.float32, copy=False)
    if subtractive_saturation != 0.0:
        out = _apply_subtractive_saturation(out, subtractive_saturation)
    if opponent_contrast > 0.0:
        r, g, b = cv2.split(out)
        y_opp = 0.2126 * r + 0.7152 * g + 0.0722 * b
        rg = r - g
        by = b - 0.5 * (r + g)
        opponent_strength = (np.abs(rg) + np.abs(by)) / (np.maximum(y_opp, 0.0) + 1.0e-4)
        midtone_mask = shadow_gate(0.24, y_opp)
        hdr_protect_w = hdr_protect(1.6, y_opp)
        vivid_rolloff = 1.0 - 0.70 * smoothstep(0.70, 1.80, opponent_strength)
        opponent_gain = 1.0 + np.clip(opponent_contrast, 0.0, 1.0) * 0.26 * midtone_mask * hdr_protect_w * vivid_rolloff
        rg = rg * opponent_gain
        by = by * opponent_gain
        g_new = y_opp - (0.2126 + 0.0722 * 0.5) * rg - 0.0722 * by
        r_new = g_new + rg
        b_new = g_new + 0.5 * rg + by
        out = cv2.merge((
            r_new.astype(np.float32, copy=False),
            g_new.astype(np.float32, copy=False),
            b_new.astype(np.float32, copy=False),
        ))
    return gamut_soft_compress(src, np.asarray(out, dtype=np.float32)).astype(np.float32, copy=False)
