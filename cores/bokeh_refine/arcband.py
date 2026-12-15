"""arcband: 重なりの中を横切る「隣の玉ボケの縁の弧」の、法線方向の高域（細い暗い溝 + 明るい帯の対）だけをならす。
入力は段階 1 の出力（輪型補正の後）。孤立区間は触らない。プロファイルのモデルは使わない（法線 1D プロファイルの高域通過 = プロファイル - 低域通過(σ)）。"""
import math
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d, median_filter
from .util import LUMA
NTH = 720


def r50f(c5, th):
    return c5[0] + c5[1] * np.cos(th) + c5[2] * np.sin(th) + c5[3] * np.cos(2 * th) + c5[4] * np.sin(2 * th)


def _circ(a, fn):
    k = 9
    return fn(np.concatenate([a[-k:], a, a[:k]]))[k:-k]


def arcband(out3, balls, c):
    """c: config.ArcbandConfig（w: 帯の半幅、sg: 高域の尺度、hmax: 弧の位置の微調整幅）。balls: dict(cx, cy, R, c5) のリスト（段階 1 で残した玉ボケ）。戻り float32 の出力。"""
    w, sg, hmax = c.w, c.sg, c.hmax
    H, W = out3.shape[:2]
    if not len(balls): return out3.astype(np.float32).copy()      # 段階 1 の玉ボケが無い画像（0164 など）
    Y3 = (out3 @ LUMA).astype(np.float32)
    cxy = np.array([[b['cx'], b['cy']] for b in balls]); rr = np.array([b['R'] for b in balls])
    tree = cKDTree(cxy)
    th = np.arange(NTH) * (2 * np.pi / NTH); ct, st_ = np.cos(th), np.sin(th)
    ext = w + 10; ts = np.arange(-ext, ext + 0.01, 0.5); nt = len(ts); c0 = nt // 2
    Dsum = np.zeros((H, W), np.float32); Wsum = np.zeros((H, W), np.float32)
    for i, b in enumerate(balls):
        cx, cy, R = b['cx'], b['cy'], b['R']
        if not (cx > R + ext + 3 and cy > R + ext + 3 and cx < W - R - ext - 5 and cy < H - R - ext - 5):
            continue
        oth = [j for j in tree.query_ball_point([cx, cy], R + rr.max() + 4) if j != i and math.hypot(balls[j]['cx'] - cx, balls[j]['cy'] - cy) < 1.0 * (R + rr[j])]
        if not oth:
            continue
        r50 = r50f(b['c5'], th)
        px, py = cx + r50 * ct, cy + r50 * st_
        ind = np.zeros(NTH, bool)
        for j in oth:
            a = balls[j]; ang = np.arctan2(py - a['cy'], px - a['cx']); rA = r50f(a['c5'], ang)
            ind |= np.hypot(px - a['cx'], py - a['cy']) < 0.9 * rA
        if ind.sum() < 16:
            continue
        er = _circ(ind.astype(np.float32), lambda z: -cv2.dilate(-z[None], np.ones((1, 17), np.uint8))[0])      # 8 サンプル(4 度)削って、両端で 0 に落とす
        wth = _circ(er, lambda z: gaussian_filter1d(z, 8.0, mode='nearest'))
        if wth.max() < 0.5:
            continue
        mx = (cx + (r50[:, None] + ts[None, :]) * ct[:, None]).astype(np.float32); my = (cy + (r50[:, None] + ts[None, :]) * st_[:, None]).astype(np.float32)
        prof = cv2.remap(Y3, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hp = prof - gaussian_filter1d(prof, sg / 0.5, axis=1, mode='nearest')
        # 弧の位置の微調整（±hmax px、方位方向に滑らか）: 溝と帯の高域が最大になる位置
        ks = int(round(hmax / 0.5)); E = []
        for dk in range(-ks, ks + 1):
            sl = slice(c0 + dk - 6, c0 + dk + 7); E.append(np.abs(hp[:, sl]).sum(1))
        dl = (np.argmax(np.stack(E), 0) - ks) * 0.5
        dl = _circ(dl.astype(np.float32), lambda z: median_filter(z, 9, mode='nearest')); dl = _circ(dl, lambda z: gaussian_filter1d(z, 6.0, mode='nearest'))
        tt = ts[None, :] - dl[:, None]
        wt = np.where(np.abs(tt) < w, np.cos(0.5 * np.pi * tt / w) ** 2, 0).astype(np.float32)
        Wn = wt * wth[:, None]; C = hp * Wn
        C = C - (C.sum(1) / np.maximum(Wn.sum(1), 1e-6))[:, None] * Wn          # 法線ごとに合計 0（光量を動かさない）
        # 画素へ戻す
        x0, x1 = int(cx - R - ext - 2), int(cx + R + ext + 3); y0, y1 = int(cy - R - ext - 2), int(cy + R + ext + 3)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xx - cx, yy - cy
        ang = np.arctan2(dy, dx) % (2 * np.pi); rp = np.hypot(dx, dy)
        ri = ang * (NTH / (2 * np.pi)); r50p = np.interp(ri, np.arange(NTH + 1), np.append(r50, r50[0]))
        tp = rp - r50p; colx = ((tp - ts[0]) / 0.5).astype(np.float32); rowy = ri.astype(np.float32)
        okm = (tp > ts[0] + 0.5) & (tp < ts[-1] - 0.5)
        cc = cv2.remap(C, colx, rowy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); ww = cv2.remap(Wn, colx, rowy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        cc = cc * okm; ww = ww * okm
        Dsum[y0:y1, x0:x1] += cc; Wsum[y0:y1, x0:x1] += ww
    D = Dsum / np.maximum(1.0, Wsum)
    D = np.clip(D, -0.7 * Y3, 0.7 * Y3)
    out = out3 - (D / np.maximum(Y3, 1e-6))[..., None] * out3                 # その場の色（色比を保つ）で輝度の差を引く
    return out.astype(np.float32)
