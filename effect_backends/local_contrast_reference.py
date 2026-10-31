import cv2
import numpy as np



# 局所コントラストの空間スケール基準（base_resolution_scale と同じ長辺）。
# 半径/シグマをこの基準で正規化し、入力画像（プレビュー縮小/フル/拡大）の
# 実ピクセル長辺に比例させることで、どのズームでも同じ「相対的な構造」を処理する。
# これにより全体表示でも効果が見え、ズーム間で見た目が一貫する。
_REFERENCE_LONG_SIDE = 4096.0


_LUMA_FLOOR = 1e-4          # これ以下の輝度は対数が不安定なのでゲイン 1（無変更）
_MAX_DELTA_EV = 2.0         # 1 画素あたりの最大変化量（±2EV）
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# 対数輝度(log2)領域のガイドフィルタ eps。(0.5EV)^2 を基準に、中間調(0.18)の
# ±8% テクスチャで旧実装(線形加算)と同等のディテール増幅率になるよう較正した値。
_CLARITY_EPS = 0.25
_MICRO_EPS = (0.25, 0.5)


def _long_side(image, reference_long_side=0.0):
    """半径計算に使う長辺。reference_long_side<=0 なら画像自身の長辺。

    ズーム時の入力は可視領域だけなので、エクスポート時の全体長辺を渡せば
    どのズームでも同じ空間スケールで処理できる。"""
    ref = float(reference_long_side or 0.0)
    if ref > 0.0:
        return ref
    h, w = image.shape[:2]
    return float(max(h, w))


def _radius_scale(image, reference_long_side=0.0):
    return _long_side(image, reference_long_side) / _REFERENCE_LONG_SIDE


def _log_luminance(rgb):
    """(log2 輝度, 有効マスク)。輝度は Rec.709 係数の線形輝度。"""
    y = rgb @ _LUMA_WEIGHTS
    valid = y > np.float32(_LUMA_FLOOR)
    ly = np.log2(np.maximum(y, np.float32(_LUMA_FLOOR))).astype(np.float32, copy=False)
    return ly, valid


def _apply_log_gain(rgb, delta_ev, valid):
    """log2 輝度の変化量をゲインとして RGB に掛ける（負値を作らず色相を保つ）。"""
    delta = np.clip(delta_ev, -_MAX_DELTA_EV, _MAX_DELTA_EV).astype(np.float32, copy=False)
    delta = np.where(valid, delta, np.float32(0.0))
    gain = np.exp2(delta).astype(np.float32, copy=False)
    return (rgb * gain[..., np.newaxis]).astype(np.float32, copy=False)


def _cvt_color_rgb_to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def apply_clarity(rgb_image, clarity_amount, reference_long_side=0.0):
    """
    RGB float32画像に明瞭度を適用する。

    log2 輝度に対するガイドフィルタでベース/ディテールに分け、ディテールの変化量を
    ゲイン(2**ΔL)として RGB に掛ける。露出に依存せず、HDR のエッジでも負値を作らない。

    reference_long_side: 半径計算に使う基準長辺。<=0 なら画像自身の長辺。
    """
    if not isinstance(rgb_image, np.ndarray):
        raise TypeError("rgb_image must be numpy.ndarray")
    if rgb_image.dtype != np.float32:
        raise TypeError("rgb_image must be float32")
    if len(rgb_image.shape) != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image must have shape (H, W, 3)")
    if not isinstance(clarity_amount, (int, float)):
        raise TypeError("clarity_amount must be numeric")
    if clarity_amount == 0:
        return rgb_image.copy()

    ly, valid = _log_luminance(rgb_image)

    # Clarityは比較的広い範囲のローカルコントラストを扱う（基準長辺の2%）
    radius = max(8, int(_long_side(rgb_image, reference_long_side) * 0.02))

    if hasattr(cv2, 'ximgproc') and hasattr(cv2.ximgproc, 'guidedFilter'):
        base_layer = cv2.ximgproc.guidedFilter(guide=ly, src=ly, radius=radius, eps=_CLARITY_EPS, dDepth=-1)
    else:
        base_layer = _guided_filter_optimized(ly, ly, radius, _CLARITY_EPS)

    detail_layer = ly - base_layer
    delta_ev = detail_layer * np.float32(clarity_amount)
    return _apply_log_gain(rgb_image, delta_ev, valid)


def apply_texture(rgb_image, texture_amount, reference_long_side=0.0):
    """
    RGB float32画像にテクスチャ強調を適用する。
    log2 輝度のバンドパス（小ブラー - 大ブラー）をゲインとして RGB に掛ける。

    reference_long_side: 半径計算に使う基準長辺。<=0 なら画像自身の長辺。
    """
    if texture_amount == 0:
        return rgb_image.copy()

    strength = np.float32(texture_amount)
    ly, valid = _log_luminance(rgb_image)

    # シグマを基準長辺に比例させる（基準4096px時に 1.0 / 4.0）。
    rscale = _radius_scale(rgb_image, reference_long_side)
    sigma_small = max(np.float32(0.3), np.float32(1.0 * rscale))
    sigma_large = max(np.float32(0.6), np.float32(4.0 * rscale))
    blur_small = cv2.GaussianBlur(ly, (0, 0), float(sigma_small))
    blur_large = cv2.GaussianBlur(ly, (0, 0), float(sigma_large))

    factor = np.float32(1.5)
    delta_ev = (blur_small - blur_large) * strength * factor
    return _apply_log_gain(rgb_image, delta_ev, valid)


def _guided_filter_optimized(I, p, r, eps):
    """
    Guided Filterの最適化版（OpenCVのboxFilterを利用）
    ximgprocがない場合のフォールバック
    """
    ksize = 2 * r + 1

    mean_I = cv2.boxFilter(I, cv2.CV_32F, (ksize, ksize))
    mean_p = cv2.boxFilter(p, cv2.CV_32F, (ksize, ksize))
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (ksize, ksize))

    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, (ksize, ksize))
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, (ksize, ksize))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (ksize, ksize))

    q = mean_a * I + mean_b
    return q


def apply_microcontrast(image, strength, reference_long_side=0.0):
    """
    DxO PhotoLab風のマイクロコントラスト処理（HDR対応）。

    log2 輝度に対する 2 スケールのガイドフィルタでディテールを抽出し、
    変化量をゲインとして RGB に掛ける。色差は比率として維持される。

    reference_long_side: 半径計算に使う基準長辺。<=0 なら画像自身の長辺。
    """
    if strength == 0:
        return image.copy()

    image_f32 = image.astype(np.float32, copy=False)
    ly, valid = _log_luminance(image_f32)
    delta_ev = _multi_scale_local_contrast(
        ly, strength, _radius_scale(image_f32, reference_long_side)
    )
    return _apply_log_gain(image_f32, delta_ev, valid)


def _multi_scale_local_contrast(log_luminance, strength, radius_scale=1.0):
    """
    多段階局所コントラスト処理。log2 輝度の変化量(ΔL, EV)を返す。
    """
    if abs(strength) < 1e-6:
        return np.zeros_like(log_luminance)

    # 半径を基準長辺に比例させる（基準4096px時に 8 / 20）。
    r1 = max(2, int(round(8 * radius_scale)))
    r2 = max(3, int(round(20 * radius_scale)))
    scales = [
        {'radius': r1, 'eps': _MICRO_EPS[0]},
        {'radius': r2, 'eps': _MICRO_EPS[1]},
    ]

    total_detail = np.zeros_like(log_luminance)
    for scale in scales:
        local_mean = _guided_filter(log_luminance, log_luminance, scale['radius'], scale['eps'])
        total_detail += log_luminance - local_mean
    total_detail /= len(scales)

    strength_factor = np.float32(strength * 1.4)
    return total_detail * strength_factor


def _guided_filter(I, p, r, eps):
    """
    ガイドフィルタ実装

    boxFilter のカーネルは必ず奇数サイズにする。偶数サイズだとアンカーが中心から
    半ピクセルずれるが、最終段の mean_a * I では I が未シフトのため位置がずれ、
    エッジに方向性のバイアス/ハローが生じる。窓サイズは常に奇数にして中心アンカーに揃える。
    """
    # 窓サイズは Metal 実装（半径 r|1 → 窓 2*(r|1)+1）に揃える。
    k = 2 * (int(r) | 1) + 1
    ksize = (k, k)
    I = np.asarray(I, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + np.float32(eps))
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    return mean_a * I + mean_b
