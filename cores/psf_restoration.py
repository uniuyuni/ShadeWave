"""回折 PSF 復元（回折補正）。

Kivy 非依存の純関数群。入力は float32 ProPhoto リニア（HDR で 1.0 超あり）。
値のクリップやガンマは一切行わない。
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import scipy.fft

# チャンネル別の波長 [nm] と重み（R, G, B）
CHANNEL_WAVELENGTHS = {
    0: ([580, 600, 620, 640], [0.25, 0.35, 0.25, 0.15]),
    1: ([490, 515, 540, 565], [0.15, 0.35, 0.35, 0.15]),
    2: ([430, 450, 470, 490], [0.2, 0.35, 0.3, 0.15]),
}
LAMBDA_REF_UM = 0.54
MAX_STOPS = 2.0
GAIN_CAP = 4.0
DLA_MARGIN = 1.2
FULL_FRAME_DIAG_MM = 43.267

# ProPhoto RGB の輝度係数（近似）
_LUMA = np.array([0.2880, 0.7118, 0.0001], dtype=np.float32)


def _core():
    from cores import core
    return core


def estimate_pixel_pitch_um(exif_data, img_size):
    """EXIF と画像サイズから画素ピッチ [um] を推定。不明なら None。

    FocalPlaneXResolution は機種によって誤った値が入るため使わない。
    """
    try:
        if not exif_data or not img_size:
            return None
        w, h = float(img_size[0]), float(img_size[1])
        if w <= 0 or h <= 0:
            return None
        core = _core()
        crop = core._lensfun_number(exif_data.get('ScaleFactor35efl'), None)
        if crop is None or crop <= 0:
            crop = None
            try:
                make = exif_data.get('Make')
                model = exif_data.get('Model')
                if make and model:
                    cams = core._get_lensfun_db().find_cameras(make, model, loose_search=True)
                    if cams:
                        crop = float(cams[0].crop_factor)
            except Exception:
                crop = None
        if crop is None or not math.isfinite(crop) or crop <= 0:
            return None
        sensor_diag_mm = FULL_FRAME_DIAG_MM / crop
        pitch = sensor_diag_mm * 1000.0 / math.hypot(w, h)
        if not (0.8 <= pitch <= 15.0):
            return None
        return float(pitch)
    except Exception:
        return None


def get_f_number(exif_data):
    try:
        if not exif_data:
            return None
        n = _core()._lensfun_aperture(exif_data)
        if n is None or not math.isfinite(n) or n <= 0:
            return None
        return float(n)
    except Exception:
        return None


def diffraction_dla(pitch_um):
    return 0.82 * pitch_um / LAMBDA_REF_UM


def target_f_number(N, pitch_um, strength):
    stops = min(max(float(strength), 0.0), 100.0) / 100.0 * MAX_STOPS
    nt = N / 2.0 ** (stops / 2.0)
    return max(nt, diffraction_dla(pitch_um))


def check_applicability(param):
    """(ok, info)。info: reason, N, pitch_um, target_N"""
    info = {'reason': 'ok', 'N': None, 'pitch_um': None, 'target_N': None}
    if param.get('rgb_or_raw') != 'raw':
        info['reason'] = 'not raw'
        return False, info
    exif = param.get('exif_data') or {}
    N = get_f_number(exif)
    info['N'] = N
    if N is None:
        info['reason'] = 'no f-number'
        return False, info
    pitch = estimate_pixel_pitch_um(exif, param.get('original_img_size'))
    info['pitch_um'] = pitch
    if pitch is None:
        info['reason'] = 'pitch unknown'
        return False, info
    dla = diffraction_dla(pitch)
    if N < DLA_MARGIN * dla:
        info['reason'] = 'aperture too wide'
        return False, info
    strength = param.get('psf_restoration_strength', 50)
    nt = target_f_number(N, pitch, strength)
    info['target_N'] = nt
    if not (strength > 0):
        info['reason'] = 'strength 0'
        return False, info
    if not (nt < N - 1e-6):
        info['reason'] = 'strength 0' if strength <= 0 else 'aperture too wide'
        return False, info
    return True, info


def _mtf_from_s(s):
    s = np.clip(s, 0.0, 1.0)
    return (2.0 / math.pi) * (np.arccos(s) - s * np.sqrt(1.0 - s * s))


def diffraction_mtf(fy, fx, channel, N, pitch_um):
    """多波長重み付きの円形開口インコヒーレント MTF。fx, fy は cycles/pixel。"""
    fr = np.hypot(np.asarray(fx), np.asarray(fy))
    lams, weights = CHANNEL_WAVELENGTHS[channel]
    out = None
    for lam_nm, w in zip(lams, weights):
        s = fr * (lam_nm * 1e-3) * N / pitch_um
        m = np.where(s < 1.0, _mtf_from_s(s), 0.0) * w
        out = m if out is None else out + m
    return out


def _luma(img):
    return img[..., 0] * _LUMA[0] + img[..., 1] * _LUMA[1] + img[..., 2] * _LUMA[2]


def estimate_noise(img):
    """(sigma_per_channel(3,), mid_level)。中央クロップ上でラプラシアン MAD から推定。"""
    h, w = img.shape[:2]
    ch_, cw_ = min(h, 2048), min(w, 2048)
    y0, x0 = (h - ch_) // 2, (w - cw_) // 2
    crop = np.ascontiguousarray(img[y0:y0 + ch_, x0:x0 + cw_, :3], dtype=np.float32)

    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap = cv2.filter2D(crop, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    y = _luma(crop)
    mask = (y >= 0.02) & (y <= 0.5)
    if int(mask.sum()) < 1000:
        mask = np.ones_like(mask, dtype=bool)
        mid = 0.18
    else:
        mid = float(np.median(y[mask]))
    sigma = np.zeros(3, dtype=np.float64)
    for c in range(3):
        v = lap[..., c][mask].astype(np.float64)
        sigma[c] = 1.4826 * np.median(np.abs(v - np.median(v))) / math.sqrt(20.0)
    return sigma, mid


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _wiener_table(channel, N, Nt, pitch_um, K, n=8192, fmax=0.75):
    """周波数 fr(cy/px) の 1 次元テーブルとして W を作る。W(0)=1 に正規化。"""
    f = np.linspace(0.0, fmax, n, dtype=np.float64)
    zero = np.zeros_like(f)
    hn = diffraction_mtf(zero, f, channel, N, pitch_um)
    ht = diffraction_mtf(zero, f, channel, Nt, pitch_um)
    wf = hn * ht / (hn * hn + K)
    wf = np.minimum(wf, GAIN_CAP)
    wf = wf / wf[0]
    # 持ち上げるだけで減衰はさせない。遮断周波数より上（実体はノイズ粒）を消すと
    # 粒状感が失われて、シャープどころか眠い画になるため素通しにする
    wf = np.maximum(wf, 1.0)
    return f, wf.astype(np.float32)


# fork 後の子プロセスで死んだスレッドを抱えたプールを使わないよう、呼び出しごとに生成する
def _make_pool():
    return ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 2)))


def _reflect_pad(ch, top, bottom, left, right):
    h, w = ch.shape[:2]
    if max(top, bottom) < h and max(left, right) < w:
        return cv2.copyMakeBorder(ch, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    return np.pad(ch, ((top, bottom), (left, right)), mode='reflect')


def detect_clip_levels(img, bin_log2=0.001, min_frac=2e-5, spike_ratio=10.0):
    """チャンネルごとのセンサー飽和レベルを推定。無ければ None。

    飽和画素はホワイトバランス後も同一値に張り付くため、ヒストグラム上部に鋭いスパイクを作る。
    LibRaw のハイライト再構成(highlight_mode=5)でそれより大きい値が別にあるので、
    チャンネル最大値ではなく「上位帯で最も低いスパイク」を飽和レベルとする。
    """
    levels = []
    n_total = img.shape[0] * img.shape[1]
    min_count = max(64, int(min_frac * n_total))
    step = max(1, int(math.sqrt(n_total / 4_000_000)))   # 40MP でも 4MP 程度に間引いて数える
    for c in range(3):
        ch = img[::step, ::step, c].ravel()
        ch = ch[np.isfinite(ch) & (ch > 0)]
        level = None
        if ch.size:
            lo_v = float(np.percentile(ch, 75))
            hi_v = float(ch.max())
            if hi_v > lo_v > 0:
                lg = np.log2(ch[ch >= lo_v])
                nb = int(math.ceil((math.log2(hi_v) - math.log2(lo_v)) / bin_log2)) + 1
                counts, edges = np.histogram(lg, bins=nb, range=(math.log2(lo_v), math.log2(hi_v) + bin_log2))
                scaled_min = min_count / (step * step)
                if counts.size >= 3:
                    # 局所中央値（±25 bin）に対して突出した bin をスパイクとみなす
                    pad = 25
                    padded = np.pad(counts.astype(np.float64), pad, mode='reflect')  # edge だと端の巨大 bin が自身の中央値を押し上げる
                    win = np.lib.stride_tricks.sliding_window_view(padded, 2 * pad + 1)
                    local_med = np.median(win, axis=1)
                    spikes = np.where((counts >= scaled_min) & (counts >= spike_ratio * np.maximum(local_med, 1.0)))[0]
                    for i in spikes:
                        # 飽和はほぼデルタ関数（幅 ~0.1%）。非飽和の平坦部はショットノイズで
                        # 相対 0.3% 以上に広がるので、中心 2 bin に ±5 bin の 6 割以上が集中するものだけ採用
                        c0 = counts[max(i - 1, 0):i + 2]
                        m2 = int(max(c0[:2].sum(), c0[-2:].sum()))
                        m11 = int(counts[max(i - 5, 0):i + 6].sum())
                        if m2 >= 0.6 * m11:
                            level = float(2.0 ** edges[i])
                            break
        levels.append(level)
    return levels


def restore_diffraction(img, N, pitch_um, strength, ai_demosaic=False):
    img = np.ascontiguousarray(img, dtype=np.float32)
    if ai_demosaic:
        strength = strength * 0.5
    Nt = target_f_number(N, pitch_um, strength)
    if Nt >= N:
        return img.copy()

    H, W = img.shape[:2]
    sigma, mid = estimate_noise(img)
    K = np.clip(4.0 * (sigma / max(mid, 1e-4)) ** 2, 1e-4, 5e-2)

    r_psf = 1.22 * 0.64 * N / pitch_um
    pad = max(32, int(math.ceil(4 * r_psf)))
    H2 = scipy.fft.next_fast_len(H + 2 * pad, real=True)
    W2 = scipy.fft.next_fast_len(W + 2 * pad, real=True)
    bottom = H2 - H - pad
    right = W2 - W - pad

    with _make_pool() as pool:
        return _restore_with_pool(pool, img, N, Nt, pitch_um, H, W, sigma, K, pad, H2, W2, bottom, right)


def _restore_with_pool(pool, img, N, Nt, pitch_um, H, W, sigma, K, pad, H2, W2, bottom, right):
    r_psf = 1.22 * 0.64 * N / pitch_um
    fy = scipy.fft.fftfreq(H2).astype(np.float32)[:, None]
    fx = scipy.fft.rfftfreq(W2).astype(np.float32)[None, :]
    fx2 = fx * fx

    out = np.empty_like(img)
    rows_per_chunk = max(1, int(4_000_000 // fx.shape[1]))
    for c in range(3):
        padded = _reflect_pad(np.ascontiguousarray(img[..., c]), pad, bottom, pad, right)
        F = scipy.fft.rfft2(padded, workers=-1)
        del padded
        tf, tw = _wiener_table(c, N, Nt, pitch_um, float(K[c]))
        def _apply(r0, F=F, tf=tf, tw=tw):
            r1 = min(H2, r0 + rows_per_chunk)
            fr = np.sqrt(fy[r0:r1] * fy[r0:r1] + fx2)
            F[r0:r1] *= np.interp(fr, tf, tw).astype(np.float32)

        list(pool.map(_apply, range(0, H2, rows_per_chunk)))
        res = scipy.fft.irfft2(F, s=(H2, W2), workers=-1)
        del F
        out[..., c] = res[pad:pad + H, pad:pad + W]
        del res

    # クリップ領域の保護（センサー飽和と、それを超える再構成ハイライトは PSF モデル外）
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    for c, level in enumerate(detect_clip_levels(img)):
        if level is not None:
            # デモザイクで飽和サイトと混ざる部分飽和帯も含めるため 0.9 倍から保護する
            mask_u8[img[..., c] >= 0.9 * level] = 255
    if mask_u8.any():
        r = max(4, int(math.ceil(3 * r_psf)))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask_u8 = cv2.dilate(mask_u8, kern)
        m = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), r / 3.0)
        m = m[..., None]
        out = out * (1.0 - m) + img * m

    # 局所ソフトクランプ（HDR 値に追従、固定上限なし）と輝度適応ブレンド
    y_in = cv2.GaussianBlur(np.ascontiguousarray(_luma(img)), (0, 0), 2.0)
    sig_y = float(np.dot(sigma, _LUMA))
    alpha = _smoothstep(sig_y, 4.0 * sig_y, y_in)
    del y_in
    k5 = np.ones((5, 5), dtype=np.uint8)

    def _finish(c):
        src = np.ascontiguousarray(img[..., c])
        o = out[..., c]
        lo = cv2.erode(src, k5)
        hi = cv2.dilate(src, k5)
        margin = (hi - lo) * 0.1
        # 下限: 強いエッジの暗部側で潰れないよう、局所最小の 1 段下(0.5倍)までに制限し、
        # 正の入力を新たに負値にしない（入力が既に負の場所は lo のまま）
        lower = np.where(lo > 0, np.maximum(lo - margin, lo * 0.5), lo)
        np.maximum(o, lower, out=o)
        np.minimum(o, hi + margin, out=o)
        o -= src
        o *= alpha
        o += src
        return c

    list(pool.map(_finish, range(3)))

    return np.ascontiguousarray(out, dtype=np.float32)
