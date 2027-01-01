"""段階 1 の取り消しと、輪型の門。
veto（旧 flat10）: ピントの合った直線的な構造（勾配方向の一方向性 coh と細かい粗さ）で、玉ボケらしさの証拠も通らないもの（樹皮・髪）。
段階 1 の門（評議会 3、旧 stage1gate）: 誤った玉ボケ（顔・目・マフラー・ピントの合った葉）はほぼすべて Hough の再検出から入り、veto はそれらを調べもしない。
  z  : 検出器自身の弧の支え（48 方位で内側が明るい段差が r±2.5px にある割合）を、周り 0.7R〜4R のランダムな 200 中心（ほかの玉ボケの上の中心を除く）の分布に対する頑健な z にしたもの。
  cz5: 15R 以内・半径 0.6〜2.5R の、ほかの段階 1 の玉ボケで z >= 5 のものの数。前ボケの背景なら同じ大きさの確かな玉ボケが群れている。
  hp : 1.2〜3R の輪（既知の玉ボケの縁の帯を除く）での |G0.7 - G2.5| / G(0.5R) の中央値。ピントの合った細かい模様の量。
  採否: hp <= hp_max かつ（cz5 >= cz_min、または孤立した玉ボケの救済: z >= iso_z かつ hp <= iso_hp かつ半径 >= iso_min_R）。hp を測れないときは cz5 だけ。
案 A の門（評議会 Fable 案、旧 ringgate）: 輪型候補の z（円周上で尾根かつ法線が動径方向の割合を、局所のランダムな 300 中心の空試行に対する z にしたもの）と
  ctx（段階 1 で残した玉ボケのうち半径 0.8〜1.25R のものが 15R 以内に何個あるか）、輪型補正の 1.08R での残差の中央値 c_med で採否。"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from numba import njit
from scipy.spatial import cKDTree
from .util import Yf, noise_model, ridge_norm
from . import evidence


# ---------------------------------------------------------------- veto
def _win(img, cx, cy, R):
    h = int(1.3 * R) + 4; x0, y0 = int(cx) - h, int(cy) - h
    if x0 < 0 or y0 < 0 or x0 + 2 * h > img.shape[1] or y0 + 2 * h > img.shape[0]: return None
    Y = Yf(img[y0:y0 + 2 * h, x0:x0 + 2 * h]).astype(np.float32); yy, xx = np.mgrid[:2 * h, :2 * h]
    return Y, np.hypot(xx - (cx - x0), yy - (cy - y0)) / R


def coherence(img, cx, cy, R, sg=1.2):
    """円内の勾配方向の倍角コヒーレンス: 玉ボケの縁（放射状）は打ち消し合って低く、幹・髪など一方向の構造は高い。"""
    w = _win(img, cx, cy, R)
    if w is None: return np.nan
    Y, d = w; g = cv2.GaussianBlur(Y, (0, 0), sg); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = d < 1.15; mag = np.hypot(gx, gy)[m]; z = (gx + 1j * gy)[m]
    if mag.sum() <= 0: return np.nan
    return float(np.abs((z * z / np.maximum(np.abs(z), 1e-9) ** 2 * mag).sum()) / mag.sum())


def fine_rough(img, cx, cy, R):
    w = _win(img, cx, cy, R)
    if w is None: return np.nan
    Y, d = w; hp = cv2.GaussianBlur(Y, (0, 0), 0.7) - cv2.GaussianBlur(Y, (0, 0), 2.5); m = d < 0.9
    return float(np.sqrt((hp[m] ** 2).mean()) / max(float(np.median(Y[m])), 1e-4))


class _D: pass


def veto_balls(img, balls, c, ev):
    """c: config.VetoConfig、ev: config.EvidenceGate（証拠の値だけ取る緩い門）。戻り: 取り消す玉ボケの添字の集合"""
    if not balls: return set()
    nm = noise_model(Yf(img).astype(np.float32))
    tr = cKDTree(np.array([[b['cx'], b['cy']] for b in balls]))
    def one(i):                                         # 玉ごとに独立（スレッドで並列）
        b = balls[i]
        if not (coherence(img, b['cx'], b['cy'], b['R']) >= c.coh_min): return False
        if not (fine_rough(img, b['cx'], b['cy'], b['R']) >= c.rough_min): return False
        d = _D(); d.cx, d.cy, d.radius = b['cx'], b['cy'], b['R']
        nb = [(balls[j]['cx'], balls[j]['cy'], balls[j]['R']) for j in tr.query_ball_point([b['cx'], b['cy']], 3 * b['R'] + 60) if j != i]
        g = evidence.prep_ball4(img, d, nb, nm, None, ev)
        return 'skip' in g or g['cons'] < c.cons_min or g['srough'] > c.sr_max
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        return {i for i, v in enumerate(ex.map(one, range(len(balls)))) if v}


def revert(out_pre, img, vetoed_balls, scale):
    """取り消した玉ボケの円内（半径 scale·R）を入力に戻す。"""
    o = out_pre.copy(); H, W = img.shape[:2]
    for b in vetoed_balls:
        R = b['R'] * scale; x0, x1 = max(int(b['cx'] - R) - 1, 0), min(int(b['cx'] + R) + 2, W); y0, y1 = max(int(b['cy'] - R) - 1, 0), min(int(b['cy'] + R) + 2, H)
        yy, xx = np.mgrid[y0:y1, x0:x1]; m = np.hypot(xx - b['cx'], yy - b['cy']) < R
        sub = o[y0:y1, x0:x1]; sub[m] = img[y0:y1, x0:x1][m]
    return o


# ---------------------------------------------------------------- 段階 1 の門
_NTH = 48; _TH = np.arange(_NTH) * 2 * np.pi / _NTH; _CA, _SA = np.cos(_TH), np.sin(_TH); _OFF = [(dx, dy) for dx in (-1.5, 0, 1.5) for dy in (-1.5, 0, 1.5)]


def _sup(Yg, X, Y, r, noise):
    rr = np.arange(r - 8, r + 9, 1.0); N = len(X)
    # 半径を最後の軸に並べる（方位, 半径）: argmax が連続した軸の上で済む。各画素の座標の式は同じ
    mx = _sup_map(np.asarray(X, np.float64), rr, _CA); my = _sup_map(np.asarray(Y, np.float64), rr, _SA)
    P = cv2.remap(Yg, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(N, _NTH, len(rr))
    return _sup_core(P, rr, float(r), np.float32(3 * noise))     # numpy では h > 3*noise は float32 どうしの比較（NEP 50）


@njit(cache=True)
def _sup_map(X, rr, C):
    """(X[:, None, None] + rr[None, None, :] * C[None, :, None]).astype(np.float32).reshape(N, 方位 * 半径) と同じ（float64 で計算して float32 へ丸める）"""
    N = X.shape[0]; A = C.shape[0]; M = rr.shape[0]; m = np.empty((N, A * M), np.float32)
    for n in range(N):
        for a in range(A):
            for j in range(M):
                m[n, a * M + j] = np.float32(X[n] + rr[j] * C[a])
    return m


@njit(cache=True)
def _sup_core(P, rr, r, thr):
    """P (N, 方位, 半径) float32。各方位で d = P[j] - P[j+2] の最大（最初の最大、NaN があれば最初の NaN = np.argmax と同じ）の位置と高さを見て、
    |rr[1+k] - r| <= 2.5 かつ d > thr の方位の割合（np.mean と同じく 個数 / 方位数）"""
    N, A, M = P.shape; out = np.empty(N)
    for n in range(N):
        cnt = 0
        for a in range(A):
            best = P[n, a, 0] - P[n, a, 2]; kb = 0
            if not np.isnan(best):
                for j in range(1, M - 2):
                    v = P[n, a, j] - P[n, a, j + 2]
                    if np.isnan(v):
                        best = v; kb = j; break
                    if v > best:
                        best = v; kb = j
            if abs(rr[1 + kb] - r) <= 2.5 and best > thr:
                cnt += 1
        out[n] = cnt / A
    return out


def _best(Yg, X, Y, R, noise):
    o = np.zeros(len(X)); N = len(X)
    Xs = np.concatenate([X + dx for dx, dy in _OFF]); Ys = np.concatenate([Y + dy for dx, dy in _OFF])    # 9 つのずらしを 1 回の remap に（行ごとに独立）
    for r in (R - 1.5, R, R + 1.5):
        s = _sup(Yg, Xs, Ys, r, noise).reshape(len(_OFF), N)
        for j in range(len(_OFF)): o = np.maximum(o, s[j])
    return o


def stage1_features(img, balls, others=()):
    """balls: [{cx,cy,R}]（判定する段階 1 の玉ボケ）、others: 縁の帯を除くための追加の玉ボケ (cx,cy,R)。戻り (z, hp) の配列（測れない所は nan）"""
    H, W = img.shape[:2]; B = np.array([[b['cx'], b['cy'], b['R']] for b in balls]).reshape(-1, 3)
    A = np.vstack([B, np.array(list(others)).reshape(-1, 3)]) if len(others) else B
    z = np.full(len(B), np.nan); hp = np.full(len(B), np.nan)
    def one(i):                                         # 玉ごとに独立（乱数も玉ごとに seed 1）。スレッドで並列、結果は元の順に入れる
        zi = hpi = np.nan; cx, cy, R = B[i]
        h = int(5 * R + 14); ix, iy = int(round(cx)), int(round(cy))
        if not (h < ix < W - h and h < iy < H - h): return zi, hpi
        Y = Yf(np.asarray(img[iy - h:iy + h + 1, ix - h:ix + h + 1]).astype(np.float32)).astype(np.float32); Yg = cv2.GaussianBlur(Y, (0, 0), 1.0)
        noise = 1.4826 * float(np.median(np.abs(Yg - cv2.GaussianBlur(Yg, (0, 0), 3)))) + 1e-5; ox, oy = cx - ix + h, cy - iy + h
        s0 = float(_best(Yg, np.array([ox]), np.array([oy]), R, noise)[0])
        rng = np.random.default_rng(1); a = rng.uniform(0, 2 * np.pi, 200); dd = np.sqrt(rng.uniform((0.7 * R) ** 2, (4 * R) ** 2, 200))
        X = ox + dd * np.cos(a); Yc = oy + dd * np.sin(a); gx, gy = X + ix - h, Yc + iy - h
        near = (np.hypot(B[:, 0][None] - gx[:, None], B[:, 1][None] - gy[:, None]) < 0.35 * B[:, 2][None]).any(1)
        if (~near).sum() > 50:
            v = _best(Yg, X[~near], Yc[~near], R, noise); med = float(np.median(v)); zi = (s0 - med) / (1.4826 * float(np.median(np.abs(v - med))) + 0.02)
        # hp: 1.2〜3R、既知の玉ボケの縁の帯を除く
        yy, xx = np.mgrid[:2 * h + 1, :2 * h + 1]; d = np.hypot(xx - ox, yy - oy) / R; rim = np.zeros(Y.shape, bool)
        n_ = Y.shape[0]
        for nx, ny, nr in A[(np.abs(A[:, 0] - cx) < h + 40) & (np.abs(A[:, 1] - cy) < h + 40)]:
            qx, qy, tw = nx - ix + h, ny - iy + h, max(3.0, 0.18 * nr); e = nr + tw          # 帯は円 (r < nr + tw) の外接矩形の中だけ
            ya, yb, xa, xb = max(int(np.floor(qy - e)), 0), min(int(np.ceil(qy + e)) + 1, n_), max(int(np.floor(qx - e)), 0), min(int(np.ceil(qx + e)) + 1, n_)
            if ya >= yb or xa >= xb: continue
            b_ = (slice(ya, yb), slice(xa, xb))
            rim[b_] |= np.abs(np.hypot(xx[b_] - qx, yy[b_] - qy) - nr) < tw
        m = (d > 1.2) & (d < 3.0) & ~rim
        if m.sum() >= 30:
            Yl = np.maximum(cv2.GaussianBlur(Y, (0, 0), 0.5 * R), 1e-5); hpi = float(np.median(np.abs(cv2.GaussianBlur(Y, (0, 0), 0.7) - cv2.GaussianBlur(Y, (0, 0), 2.5))[m] / Yl[m]))
        return zi, hpi
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for i, (zi, hpi) in enumerate(ex.map(one, range(len(B)))): z[i] = zi; hp[i] = hpi
    return z, hp


def stage1_reject(balls, z, hp, c):
    """c: config.Stage1Gate。戻り: 外す玉ボケの添字の集合"""
    B = np.array([[b['cx'], b['cy'], b['R']] for b in balls]).reshape(-1, 3); zs = np.nan_to_num(z, nan=-99.0) >= c.z_sup; cz = np.zeros(len(B), int)
    for i, (cx, cy, R) in enumerate(B):
        dd = np.hypot(B[:, 0] - cx, B[:, 1] - cy); cz[i] = int(((dd < 15 * R) & (dd > 0.5 * R) & (B[:, 2] > 0.6 * R) & (B[:, 2] < 2.5 * R) & zs).sum())
    iso = (np.nan_to_num(z, nan=-99.0) >= c.iso_z) & (np.nan_to_num(hp, nan=1.0) <= c.iso_hp) & (B[:, 2] >= c.iso_min_R)
    bad = ((cz < c.cz_min) & ~iso) | (np.nan_to_num(hp, nan=0.0) > c.hp_max)
    return {i for i in range(len(B)) if bad[i]}


# ---------------------------------------------------------------- 案 A の門（輪型）
_NT = 72; _ANG = np.arange(_NT) * 2 * np.pi / _NT; _CA72, _SA72 = np.cos(_ANG), np.sin(_ANG)


def _al(sn, th, X0, Y0, r):
    out = np.full(len(X0), -1e9)
    for q in (r - 1.5, r - 0.75, r, r + 0.75, r + 1.5):
        mx = (X0[:, None] + q * _CA72[None]).astype(np.float32); my = (Y0[:, None] + q * _SA72[None]).astype(np.float32)
        v = cv2.remap(sn, mx, my, cv2.INTER_LINEAR); t = cv2.remap(th, mx, my, cv2.INTER_NEAREST)
        out = np.maximum(out, ((v > 0.8) & (np.abs(np.cos(t - _ANG[None])) > 0.9)).mean(1))
    return out


def ring_z(img, cx, cy, R, seed=1):
    """戻り z（画像の端で窓が取れない時は None）"""
    H, W = img.shape[:2]; D = 4.0 * R; h = int(D + R + 40); cx, cy = int(round(cx)), int(round(cy))
    if not (h < cx < W - h and h < cy < H - h): return None
    sn, th = ridge_norm(np.asarray(img[cy - h:cy + h + 1, cx - h:cx + h + 1]).astype(np.float32), 1.5); r = R - 3.0
    off = [(dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2)]
    def best(X, Y):                                     # 9 つのずらしを 1 回の _al に（行ごとに独立）
        N = len(X); q = _al(sn, th, np.concatenate([X + dx for dx, dy in off]), np.concatenate([Y + dy for dx, dy in off]), r).reshape(len(off), N); o = q[0]
        for j in range(1, len(off)): o = np.maximum(o, q[j])
        return o
    c0 = float(best(np.array([float(h)]), np.array([float(h)]))[0])
    rng = np.random.default_rng(seed); a = rng.uniform(0, 2 * np.pi, 300); d = np.sqrt(rng.uniform((0.7 * R) ** 2, D ** 2, 300))
    v = best(h + d * np.cos(a), h + d * np.sin(a)); med = float(np.median(v)); mad = 1.4826 * float(np.median(np.abs(v - med))) + 1e-9
    return (c0 - med) / mad


def ring_z_all(img, cands):
    """{q: ring_z(img, *q)}（候補ごとに独立、スレッドで並列）"""
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        return dict(zip(cands, ex.map(lambda q: ring_z(img, *q), cands)))


def ring_ctx(balls, cx, cy, R):
    B = np.array([[b['cx'], b['cy'], b['R']] for b in balls]).reshape(-1, 3)
    return int(((np.hypot(B[:, 0] - cx, B[:, 1] - cy) < 15 * R) & (B[:, 2] > 0.8 * R) & (B[:, 2] < 1.25 * R)).sum())


def ring_accept(z, c_med, ctx, c):
    """c: config.RingGate"""
    if z is None or c_med is None: return False
    return (z >= c.z_hi and c_med <= c.c_hi) or (ctx >= c.ctx_min and z >= c.z_lo and c_med <= c.c_lo)
