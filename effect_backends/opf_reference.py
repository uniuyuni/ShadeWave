"""OPF (Optical Preset Filter) の参照実装。

TOKYO GRAPHER の OPF は独立した 2 つの機構を 1 枚に重ねたフィルタで、
メーカーのラインナップ自体がその分解を裏づけている
(拡散ゼロの -C モデルと、波長選択の無い CDF が別製品として存在する)。

    機構A  Optical Preset Coating  誘電体多層膜。特定波長の透過率を上げ、
                                   残りを吸収せず反射する。入射角で透過帯が
                                   短波長側へずれるため像高ごとに色が変わる。
    機構B  Diffusion Glass         微拡散ガラス。ハイライトの光をシャドウ側へ
                                   回り込ませ、コントラストを落とす。

    処理順が本質的に重要
    --------------------
    実物の拡散はセンサーが飽和する【前】の放射輝度に対して起きる。したがって
    この効果はパイプラインのクリッピングより前(lv2 の exposure より手前)で
    呼ばれる前提で書かれている。クリップ済みの画像に対してエネルギー保存型の
    ブルームを掛けると、失われたハイライトのエネルギーが戻らないぶん画面が
    暗くなり、「フィルタを掛けない」よりも実物から遠ざかる。

    白飛びしたハイライトの真の明るさだけは撮影後の画像から復元できないため、
    highlight_gain (β) をユーザー可変のパラメータとして受け取る。境界からの
    外挿による自動推定は、空が稜線で切れるような構図で破綻するため採らない。
"""

from __future__ import annotations

import cv2
import numpy as np

from .opf_presets_data import PRESETS, THETA_CONTROL_POINTS


# 35mm 判(36x24mm)の半対角。像高から主光線角を出すのに使う。
HALF_DIAGONAL_35MM = 21.633307652783937

# 拡散 PSF。ベーリンググレアの裾は重い(~1/r^2)ので、log 等間隔のガウス混合で近似する。
# sigma は「原寸ピクセルでの」値で、実行時に resolution_scale を掛ける。
DIFFUSION_SIGMAS = (1.5, 4.5, 13.5, 40.5, 121.5)
DIFFUSION_WEIGHTS = (0.50, 0.16, 0.13, 0.11, 0.10)

# メーカー公称の拡散指数(0 / 0.4 / 0.7 / 1.4)から混合率 a への換算。
# 1.4 (L 相当) が a=0.15 になるよう置いている。実写合わせで調整する余地がある。
A_PER_DIFFUSION_INDEX = 0.15 / 1.4

# ハイライト増幅の立ち上がり。ハード閾値だとバンディングが出るので smoothstep にする。
HIGHLIGHT_RAMP = (0.90, 1.00)

_THETAS = np.asarray(THETA_CONTROL_POINTS, dtype=np.float32)


def presets():
    return PRESETS


# --------------------------------------------------------------------------
# 機構A: 像高別の 3x3
# --------------------------------------------------------------------------
def blend_identity(matrices: np.ndarray, strength: float) -> np.ndarray:
    """strength=0 で単位行列、1 でプリセットそのもの。"""
    amount = float(np.clip(strength, 0.0, 1.0))
    if amount >= 1.0:
        return np.asarray(matrices, dtype=np.float32)
    identity = np.eye(3, dtype=np.float32)[None, ...]
    return ((1.0 - amount) * identity + amount * np.asarray(matrices, dtype=np.float32)).astype(np.float32)


_THETA_CACHE = {}
_THETA_CACHE_LIMIT = 4


def theta_map(height: int, width: int, geometry, angle_shift: float = 1.0):
    """画素ごとの主光線角(度)。一様に扱うべきときは None を返す。

    geometry = (center_x, center_y, radius_scale, focal_35mm)
        center_x/y   : 現在のバッファ座標での光軸位置(クロップを戻した中心)
        radius_scale : バッファ画素距離 -> 正規化像高(隅で 1.0) への係数
        focal_35mm   : 35mm 判換算焦点距離
    """
    if geometry is None:
        return None
    shift = float(angle_shift)
    if shift <= 1.0e-6:
        return None
    center_x, center_y, radius_scale, focal_35mm = (float(v) for v in geometry)
    if focal_35mm <= 1.0e-3 or radius_scale <= 0.0:
        return None

    # 幾何が変わらない限り同じ配列になる。スライダードラッグ中の再計算を避ける。
    key = (height, width, center_x, center_y, radius_scale, focal_35mm, shift)
    cached = _THETA_CACHE.get(key)
    if cached is not None:
        return cached

    xs = (np.arange(width, dtype=np.float32) - np.float32(center_x))
    ys = (np.arange(height, dtype=np.float32) - np.float32(center_y))
    radius = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) * np.float32(radius_scale)
    angle = np.degrees(np.arctan(radius * np.float32(HALF_DIAGONAL_35MM / focal_35mm)))
    angle = (angle * np.float32(shift)).astype(np.float32)

    if len(_THETA_CACHE) >= _THETA_CACHE_LIMIT:
        _THETA_CACHE.clear()
    _THETA_CACHE[key] = angle
    return angle


def apply_radial_matrix(image: np.ndarray, matrices: np.ndarray, angles) -> np.ndarray:
    """制御点の 3x3 を像高方向に線形補間して適用する。

    angles が None なら中心(θ=0)の行列を全面に使う。これは普通のカラーグレードや
    3D LUT と等価な退化ケースで、広角では画面の隅で目に見える差が残る。

    区間ごとに画素を集めて処理すると gather/scatter が支配的になるため、
    差分行列 D_k = M_k - M_(k-1) とハット関数 g_k で書き直してある:

        out = M_0 x + Σ_k g_k(θ) · (D_k x)     g_k = clip((θ-θ_(k-1))/(θ_k-θ_(k-1)), 0, 1)

    こうすると全画素一様の行列適用(cv2.transform)だけで済み、さらに
    「その区間に θ が届いていない」「区間を完全に越えている」場合は
    項ごと畳み込めるので、実際に効く区間は焦点距離次第で 2〜3 個になる。
    """
    matrices = np.asarray(matrices, dtype=np.float32)
    if angles is None:
        return cv2.transform(image, matrices[0])

    theta_min = float(angles.min())
    theta_max = float(angles.max())

    base = matrices[0].astype(np.float32)
    terms = []
    for i in range(len(_THETAS) - 1):
        low = float(_THETAS[i])
        high = float(_THETAS[i + 1])
        delta = matrices[i + 1] - matrices[i]
        if theta_min >= high:
            # この区間は全画素が通過済み。定数項として基底行列へ畳み込む。
            base = base + delta
            continue
        if theta_max <= low:
            # まだ届いていない区間。以降も届かないので打ち切ってよい。
            break
        terms.append((low, high, delta.astype(np.float32)))

    output = cv2.transform(image, base)
    for low, high, delta in terms:
        weight = np.clip((angles - np.float32(low)) / np.float32(high - low), 0.0, 1.0)
        contribution = cv2.transform(image, delta)
        # numpy のブロードキャスト乗算 (contribution *= weight[..., None]) はここでは
        # 2 倍以上遅い。3ch へ複製してから cv2.multiply する方が速い。
        cv2.multiply(contribution, cv2.merge([weight, weight, weight]), dst=contribution)
        cv2.add(output, contribution, dst=output)
    return output


# --------------------------------------------------------------------------
# 機構B: ハイライト増幅 + 多スケール拡散
# --------------------------------------------------------------------------
def highlight_weight(image: np.ndarray) -> np.ndarray:
    """飽和レベル付近で 1 に立ち上がる smoothstep の重み。"""
    low, high = HIGHLIGHT_RAMP
    # image.max(axis=2) はストライドが効いて遅いので、チャンネルごとの maximum にする。
    luminance = np.maximum(np.maximum(image[..., 0], image[..., 1]), image[..., 2])
    ramp = np.clip((luminance - np.float32(low)) / np.float32(max(high - low, 1.0e-4)), 0.0, 1.0)
    return (ramp * ramp * (np.float32(3.0) - np.float32(2.0) * ramp)).astype(np.float32)


def multiscale_blur(image: np.ndarray, resolution_scale: float = 1.0) -> np.ndarray:
    """裾の重い PSF を、縮小画像上のガウスの重み付き和で近似する。

    重みの和が 1 なので平均輝度は保たれる。これが崩れると
    「拡散を掛けたら画面が暗くなる」という壊れ方をするので、テストで守っている。
    """
    height, width = image.shape[:2]
    weights = np.asarray(DIFFUSION_WEIGHTS, dtype=np.float32)
    weights = weights / weights.sum()

    accumulated = np.zeros_like(image)
    for sigma, weight in zip(DIFFUSION_SIGMAS, weights):
        scaled = float(sigma) * float(resolution_scale)
        if scaled < 0.6:
            # ぼかす意味が無いほど小さい成分は素通し(エネルギーは保つ)。
            cv2.scaleAdd(image, float(weight), accumulated, dst=accumulated)
            continue

        factor = max(1, int(scaled / 2.0))
        if factor > 1:
            small = cv2.resize(
                image,
                (max(1, width // factor), max(1, height // factor)),
                interpolation=cv2.INTER_AREA,
            )
            blurred = cv2.GaussianBlur(
                small, (0, 0), sigmaX=scaled / factor, sigmaY=scaled / factor,
                borderType=cv2.BORDER_REFLECT101,
            )
            blurred = cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            blurred = cv2.GaussianBlur(
                image, (0, 0), sigmaX=scaled, sigmaY=scaled,
                borderType=cv2.BORDER_REFLECT101,
            )
        cv2.scaleAdd(blurred, float(weight), accumulated, dst=accumulated)
    return accumulated


def apply_diffusion(
    image: np.ndarray,
    amount: float,
    highlight_gain: float = 1.0,
    resolution_scale: float = 1.0,
) -> np.ndarray:
    """エネルギー保存型の拡散。

    highlight_gain はぼかしの「元」にだけ掛かる。出力の直行成分は増幅前の値を
    使うので、白飛び画素そのものは明るくならず、失われたエネルギーだけが
    ブルームに戻る。ここを間違えると単なる露出オーバーになる。
    """
    mix = float(np.clip(amount, 0.0, 1.0))
    if mix <= 1.0e-4:
        return image

    source = image
    gain = float(highlight_gain)
    if gain > 1.0:
        source = image * (1.0 + (gain - 1.0) * highlight_weight(image)[..., np.newaxis])

    blurred = multiscale_blur(source, resolution_scale=resolution_scale)
    return cv2.addWeighted(image, 1.0 - mix, blurred, mix, 0.0)


def diffusion_amount(preset_name: str, diffusion_scale: float = 1.0) -> float:
    """プリセットの拡散指数とユーザースライダーから混合率 a を出す。"""
    index = float(PRESETS[preset_name]["diffusion"])
    return float(np.clip(index * A_PER_DIFFUSION_INDEX * float(diffusion_scale), 0.0, 1.0))


# --------------------------------------------------------------------------
# 公開 API
# --------------------------------------------------------------------------
def apply_preset(
    image: np.ndarray,
    preset_name: str,
    strength: float = 1.0,
    diffusion: float = 1.0,
    highlight_gain: float = 1.0,
    angle_shift: float = 1.0,
    geometry=None,
    resolution_scale: float = 1.0,
) -> np.ndarray:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")

    result = np.ascontiguousarray(image, dtype=np.float32)
    preset = PRESETS[preset_name]

    matrices = blend_identity(preset["matrices"], strength)
    angles = theta_map(result.shape[0], result.shape[1], geometry, angle_shift)
    result = apply_radial_matrix(result, matrices, angles)

    result = apply_diffusion(
        result,
        diffusion_amount(preset_name, diffusion),
        highlight_gain=highlight_gain,
        resolution_scale=resolution_scale,
    )
    return result.astype(np.float32, copy=False)


__all__ = [
    "PRESETS",
    "THETA_CONTROL_POINTS",
    "apply_diffusion",
    "apply_preset",
    "apply_radial_matrix",
    "blend_identity",
    "diffusion_amount",
    "highlight_weight",
    "multiscale_blur",
    "presets",
    "theta_map",
]
