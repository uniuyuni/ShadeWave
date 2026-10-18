"""Lens Character（レンズ描写キャラクター）: Glare / Rendering / Density。

入出力は float32 H x W x 3 のシーンリニア ProPhoto RGB（1.0 超・負値あり）。
設計は docs/lens-character-design.md を参照。

階調・精度の方針:
- 積分画像 / boxFilter（float32 の累積和）は使わない。大きなブラーは
  「縮小 -> ガウシアン -> bicubic 拡大」で行う（_smooth_blur）。
- 集計（平均）は float64。
- 拡大は INTER_CUBIC（C1 連続）。bilinear は折れ線になりマッハバンドの原因になる。
- 露出に対して可換になる式（1 次同次 / log 領域）だけで構成する。
"""
import math

import cv2
import numpy as np

# 輝度係数（和 = 1）。ProPhoto の青の寄与がほぼ 0 で Y が潰れるのを避けるため青を 0.1 に引き上げている
LUMA_W = np.array([0.2880, 0.6120, 0.1000], np.float32)
EPS = 2.0 ** -16

# --- Glare ---
GLARE_FIELD_LONG = 512             # グレア場を計算する低解像度の長辺
GLARE_SIGMAS = (0.01, 0.04, 0.15)  # 長辺に対する比
GLARE_WEIGHTS = (0.35, 0.35, 0.20)  # + GLARE_GLOBAL_WEIGHT で合計 1.0
GLARE_GLOBAL_WEIGHT = 0.10
GLARE_REMOVE_K = 0.06
GLARE_ADD_K = 0.12
GLARE_ALPHA = 0.1

# --- Rendering ---
REND_SIGMA_FINE = 0.00025          # 長辺に対する比
REND_SIGMA_MID = 0.003
REND_SOFTCLIP_D = 0.45             # 段。HDR エッジのハロー上限 = REND_GAIN_POS x D = 0.27 段
REND_GAIN_POS = 0.6
REND_GAIN_NEG = 0.25
REND_SHADOW_FADE = (-14.0, -10.0)  # log2 Y。smoothstep で 0 -> 1
GLOW_AMOUNT = 0.15
GLOW_SIGMAS = (0.006, 0.025)       # 長辺に対する比。中帯域(REND_SIGMA_MID)より外側に置き、中帯域を埋め戻さない
GLOW_WEIGHTS = (0.6, 0.4)

# --- Density ---
DENS_SMAX = 0.35
DENS_BETA = 0.25
DENS_MID_GREY = 0.18
DENS_LOW = (-8.0, -5.0)            # log2(Y/0.18): smoothstep で立ち上がる
DENS_HIGH = (1.0, math.log2(1.0 / 0.18))  # smoothstep で下がる。Y = 1.0 ちょうどで 0

# (glare, rendering, density)
PRESETS = {
    'Zeiss': (50, 35, 35),
    'Summilux': (30, -40, 20),
    'Mandler': (0, -30, -30),
    'Sonnar': (20, -60, 20),
    'Vintage': (-50, -50, -30),
}


def _smoothstep(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), 0.0, 1.0).astype(np.float32)
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _f32(img):
    return np.ascontiguousarray(img, dtype=np.float32)


def _channel_means(img):
    """チャンネルごとの平均を float64 で集計する（cv2.mean は double で累積する）。"""
    n = img.shape[-1]
    return np.array(cv2.mean(np.ascontiguousarray(img, dtype=np.float32))[:n], dtype=np.float64)


def _gauss_kernel(sigma):
    """cv2.GaussianBlur(src, (0, 0), sigma) が float32 で使う 1 次元カーネル（ksize = round(8 sigma + 1) | 1）。"""
    ksize = int(round(sigma * 4 * 2 + 1)) | 1
    return cv2.getGaussianKernel(ksize, sigma, cv2.CV_32F).ravel()


def _blur_plan(w, h, sigma_px):
    """_smooth_blur の処理計画 (mode, sw, sh, sigma)。mode 0: 恒等 / 1: 直接ガウシアン /
    2: 縮小(sw x sh) -> sigma のガウシアン -> bicubic 拡大。Metal 側も同じ計画を使う。"""
    if sigma_px < 0.3:
        return 0, w, h, 0.0
    if sigma_px <= 8.0:
        return 1, w, h, sigma_px
    f = max(2, int(sigma_px // 4))
    sw, sh = max(1, int(round(w / f))), max(1, int(round(h / f)))
    # 実際の縮小率で sigma を換算
    return 2, sw, sh, sigma_px * 0.5 * (sw / w + sh / h)


def _smooth_blur(img, sigma_px):
    """大きな sigma でも滑らかで精度の落ちないガウシアン。
    sigma <= 8px は直接、それ以上は縮小 -> ガウシアン -> INTER_CUBIC 拡大。
    累積和は使わない。"""
    h, w = img.shape[:2]
    mode, sw, sh, sigma = _blur_plan(w, h, sigma_px)
    if mode == 0:
        return img.copy()
    if mode == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    # INTER_LINEAR は C0 で折れ線になりマッハバンドを生むので使わない
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(up, dtype=np.float32)


def _glare_low_size(h, w):
    """グレア場を計算する低解像度のサイズ (lw, lh)。長辺が GLARE_FIELD_LONG 以下なら None（縮小しない）。"""
    long_side = max(h, w)
    if long_side <= GLARE_FIELD_LONG:
        return None
    s = GLARE_FIELD_LONG / long_side
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def _glare_field_raw(rgb):
    """グレア場の生値 b と、エネルギー補正量 corr（float32, 3 要素）を返す。
    B = max(b + corr, 0)。補正の加算とクランプは呼び出し側（Metal カーネル）に融合できる。"""
    rgb = _f32(rgb)
    h, w = rgb.shape[:2]
    size = _glare_low_size(h, w)
    low = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size else rgb
    long_low = max(low.shape[:2])
    mean_low = _channel_means(low)

    b_low = np.zeros(low.shape, np.float32)
    for wi, si in zip(GLARE_WEIGHTS, GLARE_SIGMAS):
        b_low += np.float32(wi) * cv2.GaussianBlur(
            low, (0, 0), si * long_low, borderType=cv2.BORDER_REFLECT_101)
    b_low += (GLARE_GLOBAL_WEIGHT * mean_low).astype(np.float32)

    if low is not rgb:
        b = cv2.resize(b_low, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        b = b_low
    b = np.ascontiguousarray(b, dtype=np.float32)

    # エネルギー補正: float64 の平均が入力と一致するよう加算でずらす（加算は呼び出し側）
    corr = (_channel_means(rgb) - _channel_means(b)).astype(np.float32)
    return b, corr


def build_glare_field(rgb):
    """グレア場 B（チャンネルごと、画面全体から来る光の混合ガウシアン + 平均項）。"""
    b, corr = _glare_field_raw(rgb)
    b += corr
    np.maximum(b, 0.0, out=b)
    return b


def _glare_remove_scalar(c, K, alpha=GLARE_ALPHA):
    """c' = ((c-K) + sqrt((c-K)^2 + 4aKc)) / 2 の奇関数拡張。単調・1次同次。
    (c-K) < 0 では共役形で桁落ちを避ける。"""
    c = np.asarray(c, np.float32)
    K = np.asarray(K, np.float32)
    a = np.abs(c)
    d = a - K
    root = np.sqrt(d * d + np.float32(4.0 * alpha) * K * a)
    pos = (d + root) * np.float32(0.5)
    neg_den = np.where(d < 0, root - d, np.float32(1.0))
    neg = np.float32(2.0 * alpha) * K * a / neg_den
    f = np.where(d >= 0, pos, neg)
    return np.sign(c) * f


def apply_glare(rgb, glare):
    rgb = _f32(rgb)
    if glare == 0:
        return rgb.copy()
    B = build_glare_field(rgb)
    if glare > 0:
        K = np.float32(GLARE_REMOVE_K * glare / 100.0) * B
        return np.ascontiguousarray(_glare_remove_scalar(rgb, K), dtype=np.float32)
    k = np.float32(GLARE_ADD_K * abs(glare) / 100.0)
    return np.ascontiguousarray((np.float32(1.0) - k) * rgb + k * B, dtype=np.float32)


def _luma(rgb):
    return (rgb.reshape(-1, 3) @ LUMA_W).reshape(rgb.shape[:2]).astype(np.float32)


def apply_rendering(rgb, rendering):
    rgb = _f32(rgb)
    if rendering == 0:
        return rgb.copy()
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    r = rendering / 100.0

    Y = _luma(rgb)
    L = np.log2(np.maximum(Y, np.float32(EPS))).astype(np.float32)
    g1 = _smooth_blur(L, REND_SIGMA_FINE * long_side)
    g2 = _smooth_blur(L, REND_SIGMA_MID * long_side)
    mid = g1 - g2
    D = np.float32(REND_SOFTCLIP_D)
    mid_c = D * np.tanh(mid / D)
    w_s = _smoothstep(REND_SHADOW_FADE[0], REND_SHADOW_FADE[1], L)

    if r > 0:
        delta = np.float32(REND_GAIN_POS * r) * mid_c * w_s
    else:
        delta = np.float32(-REND_GAIN_NEG * abs(r)) * mid_c * w_s
    # L' - L を直接指数化する（(Y'+eps)/(Y+eps) だと EPS 以下で恒等性が崩れる）
    out = rgb * np.exp2(delta)[..., None]

    if r < 0:
        a = np.float32(GLOW_AMOUNT * abs(r))
        glow = np.zeros_like(out)
        for wi, si in zip(GLOW_WEIGHTS, GLOW_SIGMAS):
            glow += np.float32(wi) * _smooth_blur(out, si * long_side)
        # エネルギー保存: float64 の平均が一致するよう加算補正
        corr = _channel_means(out) - _channel_means(glow)
        glow += corr.astype(np.float32)
        # 補正で非負入力から負値を作らない
        glow = np.where(out >= 0, np.maximum(glow, 0.0), glow).astype(np.float32)
        out = (np.float32(1.0) - a) * out + a * glow
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_density(rgb, density):
    rgb = _f32(rgb)
    if density == 0:
        return rgb.copy()
    h, w = rgb.shape[:2]
    Y = _luma(rgb)
    t = np.log2(np.maximum(Y, np.float32(EPS)) / np.float32(DENS_MID_GREY))
    wt = _smoothstep(DENS_LOW[0], DENS_LOW[1], t) * (np.float32(1.0) - _smoothstep(DENS_HIGH[0], DENS_HIGH[1], t))
    wt = np.where((Y > 0) & (Y < 1.0), wt, np.float32(0.0)).astype(np.float32)

    out = rgb.copy()
    idx = wt > 0
    if not idx.any():
        return out
    px = rgb[idx]                      # (N,3)
    y = Y[idx][:, None]
    q = (px - y) / y                   # 正規化色度
    s = (np.float32(density / 100.0 * DENS_SMAX) * wt[idx])   # (N,)

    if density > 0:
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            lim = np.where(q < 0, -1.0 / q - 1.0, np.inf)
        s_gamut = lim.min(axis=1).astype(np.float32)
        blocked = s_gamut <= 0
        s = np.where(blocked, np.float32(0.0), s)
        soft = (~blocked) & np.isfinite(s_gamut) & (s > 0)
        sg = np.where(soft, s_gamut, np.float32(1.0))
        s = np.where(soft, sg * np.tanh(s / sg), s).astype(np.float32)

    sat = np.minimum(np.float32(1.0), np.sqrt((q * q).sum(axis=1))).astype(np.float32)
    y_new = y[:, 0] * (np.float32(1.0) - np.float32(DENS_BETA) * s * sat)
    res = y_new[:, None] * (np.float32(1.0) + (np.float32(1.0) + s)[:, None] * q)
    out[idx] = res.astype(np.float32)
    return out


def apply_lens_character(rgb, glare, rendering, density):
    """Glare + Rendering + Density。
    glare > 0: グレア除去 -> 描写 / glare < 0: 描写 -> グレア付加（画像ができる順の逆）。"""
    rgb = _f32(rgb)
    if glare == 0 and rendering == 0 and density == 0:
        return rgb.copy()
    out = rgb
    if glare > 0:
        out = apply_glare(out, glare)
        out = apply_rendering(out, rendering)
    else:
        out = apply_rendering(out, rendering)
        out = apply_glare(out, glare)
    out = apply_density(out, density)
    return np.ascontiguousarray(out, dtype=np.float32)
