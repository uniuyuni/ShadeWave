"""重なった玉ボケ・弱い玉ボケの再検出。輝度の勾配で円の中心に投票し（ハフ変換）、弧の支持率で検証する。
半径は、孤立して検出済みの玉ボケの局所中央値を事前分布にする（近くの玉ボケは半径が似ている）。"""
import math
from types import SimpleNamespace
import numpy as np, cv2
from scipy.spatial import cKDTree
from .util import LUMA, noise_model, clip_mask
from . import evidence


def vet_seeds(Yg, discs, noise):
    """半径の事前分布に使う種: 孤立して検出済みで、内部が平らに明るい（縁/内部 < 1.8）もの。丸い字形・リング（縁だけ明るく内部が暗い）は除く。"""
    H, W = Yg.shape; out = []
    for d in discs:
        if d.reasons or d.overlap_frac >= 0.35 or d.radius < 12:
            continue
        R = d.radius; r = int(1.5 * R) + 2; iy, ix = int(round(d.cy)), int(round(d.cx))
        if iy - r < 0 or ix - r < 0 or iy + r >= H or ix + r >= W:
            continue
        a = Yg[iy - r:iy + r + 1, ix - r:ix + r + 1]
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32); rho = np.hypot(xx - (d.cx - ix), yy - (d.cy - iy)) / R
        bg = float(np.median(a[(rho > 1.3) & (rho < 1.5)])); Lin = float(np.median(a[rho < 0.6])) - bg; Lrim = float(np.median(a[(rho > 0.85) & (rho < 1.0)])) - bg
        if Lin > 10 * noise and Lrim / Lin < 1.8:
            out.append(d)
    return out


def local_radius(discs):
    """検出済み玉ボケの局所半径（近傍 8 個の中央値）を返す関数。"""
    xy = np.array([[d.cx, d.cy] for d in discs]); rr = np.array([d.radius for d in discs]); tree = cKDTree(xy)
    def f(x, y):
        _, i = tree.query([x, y], k=min(8, len(discs)))
        return float(np.median(rr[i]))
    return f


def hough_candidates(img, rlo, rhi, pk_thr, ds=2, sg=1.5, eps_rel=0.3):
    """縮小画像で勾配投票。戻り: 候補 (x, y, r, score) のリスト（原画像座標）。"""
    Y = (img @ LUMA).astype(np.float32)
    Ys = cv2.resize(Y, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA)
    Hs, Ws = Ys.shape
    L = np.log(Ys + eps_rel * float(np.median(Ys)) + 1e-4)
    L = cv2.GaussianBlur(L, (0, 0), sg / ds * 1.0 + 0.5)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.hypot(gx, gy)
    loc = cv2.GaussianBlur(mag, (0, 0), 25.0 / ds) + 0.3 * float(np.median(mag))   # 局所で正規化（暗く弱い玉ボケの縁も拾う）
    mn = mag / loc
    sel = mn > 0.8
    yy, xx = np.nonzero(sel)
    w = np.minimum(mn[sel], 2.5) / 2.5
    ux, uy = gx[sel] / np.maximum(mag[sel], 1e-9), gy[sel] / np.maximum(mag[sel], 1e-9)
    best = np.zeros((Hs, Ws), np.float32); bestr = np.zeros((Hs, Ws), np.float32)
    for r in np.arange(rlo / ds, rhi / ds + 0.01, 0.5):
        cx = np.rint(xx + r * ux).astype(int); cy = np.rint(yy + r * uy).astype(int)
        ok = (cx >= 0) & (cx < Ws) & (cy >= 0) & (cy < Hs)
        acc = np.bincount(cy[ok] * Ws + cx[ok], w[ok], minlength=Hs * Ws).reshape(Hs, Ws).astype(np.float32)
        acc = cv2.GaussianBlur(acc, (0, 0), 1.2) / (2 * math.pi * r) * 6.0
        upd = acc > best
        best = np.where(upd, acc, best); bestr = np.where(upd, r, bestr)
    mx = cv2.dilate(best, np.ones((7, 7), np.uint8))       # 局所最大
    pk = (best >= mx) & (best > pk_thr)
    py, px = np.nonzero(pk)
    return [(px[i] * ds + ds / 2, py[i] * ds + ds / 2, bestr[py[i], px[i]] * ds, float(best[py[i], px[i]])) for i in range(len(px))]


def _arc_steps(Yg, cx, cy, r, nth):
    """各方向で r の近く（±8px）の「内側 - 外側」の段差が最大の位置と高さ。戻り (位置, 高さ, 方位)"""
    th = np.arange(nth) * (2 * np.pi / nth)
    rr = np.arange(r - 8, r + 9, 1.0)
    X = (cx + rr[:, None] * np.cos(th)).astype(np.float32); Yy = (cy + rr[:, None] * np.sin(th)).astype(np.float32)
    P = cv2.remap(Yg, X, Yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = P[:-2] - P[2:]                       # 内側 - 外側（2 画素離れ）
    k = np.argmax(d, 0)
    return rr[1:-1][k], d[k, np.arange(nth)], th


def refine_circle(Yg, cx, cy, r, noise, nth=48):
    """段差の位置に円を当て直す（3 回まで）。戻り (cx, cy, r, 弧の支持率, 支持した段差の高さの中央値)"""
    for it in range(3):
        pos, h, th = _arc_steps(Yg, cx, cy, r, nth)
        good = (np.abs(pos - r) <= 3.5) & (h > 3 * noise)
        if good.sum() < 12:
            break
        px = cx + pos[good] * np.cos(th[good]); py = cy + pos[good] * np.sin(th[good])
        M = np.stack([2 * px, 2 * py, np.ones(len(px))], 1); b = px ** 2 + py ** 2
        c, *_ = np.linalg.lstsq(M, b, rcond=None)
        ncx, ncy = c[0], c[1]; nr = math.sqrt(max(c[2] + ncx ** 2 + ncy ** 2, 1.0))
        if math.hypot(ncx - cx, ncy - cy) > 0.25 * r or abs(nr - r) > 0.25 * r:
            break
        cx, cy, r = ncx, ncy, nr
    pos, h, th = _arc_steps(Yg, cx, cy, r, nth)
    good = (np.abs(pos - r) <= 2.5) & (h > 3 * noise)
    return cx, cy, r, float(good.mean()), float(np.median(h[good])) if good.any() else 0.0


def _iou(d, r1, r2):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return min(r1, r2) ** 2 / max(r1, r2) ** 2
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1)); a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    inter = a1 + a2 - a3
    return inter / (math.pi * (r1 * r1 + r2 * r2) - inter)


def _too_close(cx, cy, r, lst):
    for (ex, ey, er) in lst:
        dd = math.hypot(ex - cx, ey - cy)
        if dd < 0.55 * min(er, r) or (dd < 0.8 * max(er, r) and abs(er - r) < 0.35 * er and _iou(dd, er, r) > 0.5):
            return True
    return False


def _prep(img):
    Y = (img @ LUMA).astype(np.float32)
    Yg = cv2.GaussianBlur(Y, (0, 0), 1.0)
    noise = 1.4826 * float(np.median(np.abs(Yg - cv2.GaussianBlur(Yg, (0, 0), 3)))) + 1e-5
    return Y, Yg, noise


def find_overlapped(img, discs, c):
    """c: config.OverlapConfig。検出漏れ（重なり・弱い）の円。種（平らに明るい孤立玉ボケ）が c.min_seeds 未満の画像（縞・文字など）では、半径の事前分布が持てないので何もしない。"""
    H, W = img.shape[:2]
    _, Yg, noise = _prep(img)
    seeds = vet_seeds(Yg, discs, noise)
    if len(seeds) < c.min_seeds:
        return []
    lr = local_radius(seeds)
    rs = [d.radius for d in seeds]
    rlo, rhi = c.rscale[0] * float(np.percentile(rs, 5)), c.rscale[1] * float(np.percentile(rs, 95))
    cands = hough_candidates(img, rlo, rhi, c.pk_thr)
    cands.sort(key=lambda q: -q[3])
    seed_tree = cKDTree(np.array([[d.cx, d.cy] for d in seeds]))
    pool = []
    for (x, y, r, sc) in cands:
        if not (20 < x < W - 20 and 20 < y < H - 20):
            continue
        if len(seed_tree.query_ball_point([x, y], c.seed_radius)) < 3:
            continue                                     # 近くに確かな玉ボケが無い所は新規に作らない
        rl = lr(x, y)
        bestc = None
        for rt in [r, rl * 0.93, rl * 1.06]:
            if not (c.rscale[0] * rl <= rt <= c.rscale[1] * rl):
                continue
            cx_, cy_, r2_, sup_, hh_ = refine_circle(Yg, x, y, rt, noise)
            if not (c.rscale[0] * rl <= r2_ <= c.rscale[1] * rl):
                continue
            if bestc is None or sup_ > bestc[4] + 0.04 or (abs(sup_ - bestc[4]) <= 0.04 and r2_ > bestc[3]):
                bestc = (0, cx_, cy_, r2_, sup_, hh_)
        if bestc is None or bestc[4] < c.min_support:
            continue
        pool.append((bestc[4], bestc[1], bestc[2], bestc[3], bestc[5], sc))
    pool.sort(key=lambda p: (-p[0], -p[3]))
    acc = [(d.cx, d.cy, d.radius) for d in discs if not d.reasons]
    acct = cKDTree(np.array([[a[0], a[1]] for a in acc]))
    out = []
    for (sup, cx, cy, r2, hh, sc) in pool:
        if _too_close(cx, cy, r2, [acc[j] for j in acct.query_ball_point([cx, cy], 3 * r2)]):
            continue
        if _too_close(cx, cy, r2, [(o.cx, o.cy, o.radius) for o in out if abs(o.cx - cx) < 3 * r2 and abs(o.cy - cy) < 3 * r2]):
            continue
        out.append(SimpleNamespace(cx=cx, cy=cy, radius=r2, reasons=(), overlap_frac=0.0, new=True))
    return out


def detect_weak(img, discs, extra, c, ev):
    """c: config.WeakConfig、ev: config.EvidenceGate（弱い玉ボケの門）。Hough のピーク閾値を下げて拾った候補のうち、追加の門を全部通るもの。"""
    H, W = img.shape[:2]
    Y, Yg, noise = _prep(img)
    seeds = vet_seeds(Yg, discs, noise)
    if len(seeds) < 8:
        return []
    lr = local_radius(seeds); rs = [d.radius for d in seeds]
    rlo, rhi = 0.78 * float(np.percentile(rs, 5)), 1.30 * float(np.percentile(rs, 95))
    existing = [(d.cx, d.cy, d.radius) for d in discs if not d.reasons] + [(d.cx, d.cy, d.radius) for d in extra]
    et = cKDTree(np.array([[e[0], e[1]] for e in existing])); seed_tree = cKDTree(np.array([[d.cx, d.cy] for d in seeds]))
    cands = sorted(hough_candidates(img, rlo, rhi, c.pk_thr), key=lambda q: -q[3])
    pool = []
    for (x, y, r, sc) in cands:
        if not (20 < x < W - 20 and 20 < y < H - 20): continue
        if et.query_ball_point([x, y], 0.6 * r): continue          # 既に検出済み
        if len(seed_tree.query_ball_point([x, y], 800.0)) < 3: continue
        rl = lr(x, y); best = None
        for rt in (r, rl * 0.93, rl * 1.06):
            if not (0.78 * rl <= rt <= 1.30 * rl): continue
            cx_, cy_, r2, sup, hh = refine_circle(Yg, x, y, rt, noise)
            if not (0.78 * rl <= r2 <= 1.30 * rl): continue
            if best is None or sup > best[3] + 0.04 or (abs(sup - best[3]) <= 0.04 and r2 > best[2]): best = (cx_, cy_, r2, sup, hh)
        if best is None: continue
        cx_, cy_, r2, sup, hh = best
        iy, ix = int(cy_), int(cx_); lv = float(np.median(Yg[max(iy - 6, 0):iy + 7, max(ix - 6, 0):ix + 7])); rel = hh / max(lv, 1e-4)
        if sup < c.min_sup or rel < c.min_rel or abs(r2 - rl) > c.rad_tol * rl: continue
        pool.append((sup, cx_, cy_, r2, rel))
    pool.sort(key=lambda p: -p[0]); out = []; acc = list(existing)
    nm = noise_model(Y); clipm = clip_mask(img)
    for (sup, cx, cy, r2, rel) in pool:
        near = [a for a in acc if abs(a[0] - cx) < 3 * r2 and abs(a[1] - cy) < 3 * r2]
        if _too_close(cx, cy, r2, near): continue
        d = SimpleNamespace(cx=cx, cy=cy, radius=r2, reasons=(), overlap_frac=0.0, new=True, weak=True)
        nb = [(a[0], a[1], a[2]) for a in near if a != (cx, cy, r2)]
        if 'skip' in evidence.prep_ball4(img, d, nb, nm, clipm, ev): continue
        out.append(d); acc.append((cx, cy, r2))
    return out
