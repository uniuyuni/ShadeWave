"""共通: 輝度の係数、なめらかな段（smoothstep）、画像全体の雑音モデル。"""
import numpy as np, cv2

LUMA = np.array([0.2880, 0.7119, 0.0001], np.float32)


def Yf(x):
    return LUMA[0] * x[..., 0] + LUMA[1] * x[..., 1] + LUMA[2] * x[..., 2]


def ss(x):
    c = np.clip(x, 0, 1)
    return c * c * (3 - 2 * c)


def noise_model(Yimg, nbins=24, min_px=3000):
    """画像全体の輝度ノイズ sigma(Y) = sqrt(a + b Y)（ショットノイズ + 読み出し）。細かい帯域 |Y - Gauss(Y, 1.5)| の下位 30% から
    明るさの区間ごとに sigma を見積もり（構造が多くても膨らまない）、sigma^2 を Y の一次式で当てはめる。戻り値 (a, b)。"""
    Ys = cv2.GaussianBlur(Yimg, (0, 0), 3.0)[::2, ::2].ravel()
    hf = np.abs(Yimg - cv2.GaussianBlur(Yimg, (0, 0), 1.5))[::2, ::2].ravel()
    edges = np.exp(np.linspace(np.log(3e-3), np.log(max(float(Ys.max()), 0.05)), nbins + 1))
    idx = np.digitize(Ys, edges) - 1
    xs, ys, ws = [], [], []
    for k in range(nbins):
        m = idx == k
        if m.sum() < min_px:
            continue
        sg = float(np.percentile(hf[m], 30)) / 0.385
        xs.append(float(Ys[m].mean())); ys.append(sg * sg); ws.append(float(m.sum()) ** 0.5)
    if len(xs) < 2:
        return (1e-6, 0.0)
    xs, ys, ws = map(np.array, (xs, ys, ws))
    A = np.stack([np.ones_like(xs), xs], 1) * ws[:, None]
    (a, b), *_ = np.linalg.lstsq(A, ys * ws, rcond=None)
    return (max(float(a), 0.0), max(float(b), 0.0))


def clip_mask(img):
    """飽和した画素（チャンネルが最大値の 99.5% 以上）。3 画素以下なら None。"""
    cl = img.reshape(-1, 3).max(0)
    return (img >= cl * 0.995).any(-1) if (img >= cl * 0.995).reshape(-1, 3).sum(0).min() > 3 else None


def ridge_maps(img, sg=2.0, ds=1):
    """明るい尾根の強さ（対数輝度のヘッセ行列の最小固有値、sg² で正規化）と、尾根をまたぐ方向。戻り (s, th, Y)"""
    Y = (img @ LUMA).astype(np.float32)
    if ds > 1: Y = cv2.resize(Y, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA)
    L = np.log(Y + 0.3 * float(np.median(Y)) + 1e-4)
    g = cv2.GaussianBlur(L, (0, 0), sg)
    gxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4; gyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4; gxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
    m = 0.5 * (gxx + gyy); d = np.sqrt(0.25 * (gxx - gyy) ** 2 + gxy ** 2)
    lmin = m - d; s = np.maximum(-lmin, 0) * sg ** 2
    th = 0.5 * np.arctan2(2 * gxy, gxx - gyy) + 0.5 * np.pi        # lmin の固有ベクトル = 尾根をまたぐ方向
    return s, th, Y


def ridge_norm(img, sg=1.5):
    """尾根の強さを局所（σ20）で正規化したもの sn と方向 th（float32）。"""
    s, th, _ = ridge_maps(img, sg, 1)
    loc = cv2.GaussianBlur(s, (0, 0), 20.0) + 0.3 * float(np.median(s)) + 1e-6
    return (s / loc).astype(np.float32), th.astype(np.float32)
