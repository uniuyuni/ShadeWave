"""絵画化 (PainterlyEffect) の試作コード。docs/painted-look-design.md の「P. 絵画化」の参照用。

製品のコードではない。表示用 sRGB (0..1) と OpenCV の Lab (L* 0..100) で書いてあり、
HDR・元画像座標へのノイズ固定・速度は考えていない。実装では設計書の P-3〜P-8 に従うこと。

使い方 (pixi 環境):
    pixi run python docs/painterly-prototype.py 入力画像 出力画像 [深度.npy]
深度は Depth Pro の正規化 (近=1 / 遠=0)。無ければ光の中心からの距離だけで主役を決める。
"""
import sys

import cv2
import numpy as np

RNG = np.random.default_rng(5)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def rgf(img, sigma_space, sigma_color):
    """細部の抽象化: 小さい構造を消し、大きな輪郭だけ戻す (rolling guidance filter)。"""
    return cv2.ximgproc.rollingGuidanceFilter(img, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space, numOfIter=4)


def keep_and_far(depth, h, w, center=(0.5, 0.4), radius_ratio=0.4):
    """① 主役の地図 keep (1 = 細部を残す) と、被写体より奥ほど 1 になる far。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    R = radius_ratio * min(h, w)
    dist = np.hypot(xx - center[0] * w, yy - center[1] * h)
    focus = 1 - np.clip((dist - 0.3 * R) / (0.9 * R), 0, 1)
    if depth is None:
        return focus, np.zeros_like(focus)
    d = cv2.resize(depth.astype(np.float32), (w, h)) if depth.shape != (h, w) else depth.astype(np.float32)
    inner = dist <= 0.4 * R
    d_s = float(np.median(d[inner])) if inner.any() else float(d[int(center[1] * h), int(center[0] * w)])
    spread = max(0.08 * float(np.percentile(d, 95) - np.percentile(d, 5)), 1e-3)
    subj = np.clip((d - (d_s - 3 * spread)) / (2 * spread), 0, 1)
    far = np.clip(((d_s - 3 * spread) - d) / (6 * spread), 0, 1)
    return focus * subj, far


def lost_edges(img, scale, amount=0.8):
    """③ 強い輪郭のうち、低周波ノイズで選んだ所だけ柔らかくする。"""
    h, w = img.shape[:2]
    L = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0]
    g = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))
    e = cv2.GaussianBlur(np.clip(g / np.percentile(g, 95), 0, 1), (0, 0), 1.5 * scale)
    n = cv2.GaussianBlur(RNG.standard_normal((h, w)).astype(np.float32), (0, 0), 9 * scale)
    patch = smoothstep(0, 1, (n / n.std() + 0.2) / 0.8)
    soft = cv2.GaussianBlur(img, (0, 0), 2.2 * scale)
    m = (amount * e * patch)[..., None]
    return img * (1 - m) + soft * m


def _tensor(img, sigma):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    tr = jxx + jyy
    dd = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    coh = (dd / np.maximum(tr, 1e-6)) ** 2
    return (jxx - jyy) / np.maximum(dd, 1e-6), 2 * jxy / np.maximum(dd, 1e-6), np.sqrt(np.maximum(tr, 0)), coh


def _weight(mag, coh):
    # 平坦かどうかは勾配の強さで判断する (弱い勾配のコヒーレンスはノイズで当てにならない)
    m = np.percentile(mag, 60)
    w = np.clip((mag / np.maximum(m, 1e-6) - 0.6) / 0.8, 0, 1) * np.clip(coh * 3, 0, 1)
    return w * w * (3 - 2 * w)


def direction_field(L, scale, default_deg=45.0, wobble_deg=20.0):
    """④ 筆の向き: 細かい輪郭 → 大きな形 → ゆらぐ斜め。向きは 2θ 表現で混ぜる (180° の曖昧さに強い)。"""
    h, w = L.shape
    c2f, s2f, magf, cohf = _tensor(cv2.GaussianBlur(L, (0, 0), 1.5 * scale), 6.0 * scale)
    c2c, s2c, magc, cohc = _tensor(cv2.GaussianBlur(L, (0, 0), 8.0 * scale), 28.0 * scale)
    wf = _weight(magf, cohf)
    wc = _weight(magc, cohc) * 0.9
    wob = cv2.GaussianBlur(RNG.standard_normal((h, w)).astype(np.float32), (0, 0), 70 * scale)
    d = np.radians(default_deg + wobble_deg * wob / (wob.std() + 1e-6)) * 2 + np.pi
    c2, s2 = np.cos(d), np.sin(d)
    c2, s2 = wc * c2c + (1 - wc) * c2, wc * s2c + (1 - wc) * s2
    c2, s2 = wf * c2f + (1 - wf) * c2, wf * s2f + (1 - wf) * s2
    th = 0.5 * np.arctan2(s2, c2) + np.pi / 2
    return np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)


def lic(tx, ty, grain_sigma, length):
    """⑤ ノイズを筆の向きに沿って引き伸ばす (line integral convolution の簡易版)。"""
    h, w = tx.shape
    n = cv2.GaussianBlur(RNG.standard_normal((h, w)).astype(np.float32), (0, 0), grain_sigma)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    acc, cnt = n.copy(), 1.0
    for sgn in (1, -1):
        px, py = xs.copy(), ys.copy()
        for _ in range(int(length)):
            ix = np.clip(px, 0, w - 1).astype(np.int32)
            iy = np.clip(py, 0, h - 1).astype(np.int32)
            px += sgn * tx[iy, ix]
            py += sgn * ty[iy, ix]
            acc += cv2.remap(n, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            cnt += 1
    s = acc / cnt
    return (s - s.mean()) / (s.std() + 1e-6)


def soft_steps(L, step, jitter, softness):
    """⑥ 明るさを境目の柔らかい段にする。境目は jitter (筆跡) で揺らし、等高線にしない。"""
    x = (L + jitter) / step
    f = np.floor(x)
    k = smoothstep(1 - softness, 1.0, x - f)
    return (f + k) * step - jitter


def painterly(disp, depth=None, abstraction=1.0, brush=1.0, roughness=0.66):
    h, w = disp.shape[:2]
    scale = max(h, w) / 600.0
    a = max(abstraction, 1e-3)
    keep, far = keep_and_far(depth, h, w)
    keep = cv2.GaussianBlur(keep, (0, 0), 4 * scale)[..., None]
    far = cv2.GaussianBlur(far, (0, 0), 4 * scale)[..., None]
    fine = rgf(disp, w / 160 * a, 0.08)
    coarse = rgf(disp, w / 95 * a, 0.16)
    loose = rgf(disp, w / 60 * a, 0.2)
    ab = fine * keep + (coarse * (1 - far) + loose * far) * (1 - keep)
    ab = lost_edges(ab, scale, 0.8 * abstraction)

    lab = cv2.cvtColor(ab, cv2.COLOR_RGB2Lab)
    L = lab[..., 0]
    tx, ty = direction_field(L, scale)
    r = roughness
    sn = 0.75 * lic(tx, ty, (1.6 + 1.6 * r) * scale, (14 + 10 * r) * scale) + 0.45 * lic(tx, ty, 0.7 * scale, 10 * scale)
    sn /= sn.std()
    step = 2.0 + 6.0 * r
    Lq = soft_steps(L, step, sn * step * (0.4 + 0.5 * r), 0.55 - 0.40 * r)
    L2 = L + brush * (Lq - L) + brush * sn * (0.6 + 0.8 * r)
    kc = brush * (0.4 + 0.6 * r)
    out = np.dstack([L2, lab[..., 1] + kc * sn, lab[..., 2] + kc * np.roll(sn, 9, 1)]).astype(np.float32)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_Lab2RGB), 0, 1)


if __name__ == "__main__":
    src = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    depth = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    out = painterly(src, depth)
    cv2.imwrite(sys.argv[2], cv2.cvtColor((out * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
