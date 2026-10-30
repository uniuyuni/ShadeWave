"""RAW 用キャプチャーシャープ（デモザイク直後の中域ディテール補償）。

RAW 現像は Lightroom / カメラ JPG に比べて中域（0.12〜0.30 cycles/px 付近）の
ディテールが不足する。ここでは輝度の log 空間でバンドパス（細かい ガウス − 粗い ガウス）を取り、
その振幅を tanh でソフトクリップしたゲインとして 3ch 全てに乗算する。

- 乗算ゲインなので色比（chroma）は保存され、黒は黒のまま、HDR(>1.0) もクリップしない。
- 半径はセンサー画素単位なので、フル解像度のデコードにのみ適用すること。
"""
import numpy as np
import cv2

LUMA = (0.2880, 0.7119, 0.0001)   # ProPhoto RGB の輝度係数（作業色空間）
EPS = 2.0 ** -9                   # log 化のフロア。暗部ノイズを持ち上げないため
SIGMA_FINE = 0.6
SIGMA_COARSE = 1.4
HALO_LIMIT = 0.5                  # log 単位の振幅上限（tanh ソフトクリップ）
AMOUNT_AT_100 = 2.0               # スライダー 100 = 撮って出し JPG 相当
DEFAULT_SLIDER = 55               # Lightroom 相当(50)より少しだけ強い既定値


def slider_to_amount(value) -> float:
    if value is None:
        return 0.0
    return max(0.0, float(value)) / 100.0 * AMOUNT_AT_100


def capture_sharpen(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount is None or amount <= 0:
        return rgb

    rgb = np.asarray(rgb, dtype=np.float32)
    y = rgb[..., 0] * np.float32(LUMA[0])
    y += rgb[..., 1] * np.float32(LUMA[1])
    y += rgb[..., 2] * np.float32(LUMA[2])
    np.maximum(y, 0.0, out=y)
    y += np.float32(EPS)
    l = np.log(y, out=y)

    fine = cv2.GaussianBlur(l, (0, 0), SIGMA_FINE, borderType=cv2.BORDER_REFLECT)
    coarse = cv2.GaussianBlur(l, (0, 0), SIGMA_COARSE, borderType=cv2.BORDER_REFLECT)
    d = fine
    d -= coarse
    del coarse, l

    d *= np.float32(amount / HALO_LIMIT)
    np.tanh(d, out=d)
    d *= np.float32(HALO_LIMIT)
    np.exp(d, out=d)

    return (rgb * d[..., None]).astype(np.float32, copy=False)
