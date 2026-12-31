"""検出した玉ボケの輪 (縁の明るい輪・年輪) を平らにする。重なった玉も一度に解く。Kivy 非依存の純関数。

光は足し算なので、画像の明るさ = なだらかな背景 + 玉ごとの明るさの断面 の和とみなし、すべての玉の断面を最小二乗でまとめて求める。
隣の玉と重なる画素も捨てずに使える。求めた断面のうち、内部のでこぼこだけを平らにし、縁の落ち方と光の量は保つ。
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, lsmr

from cores.defocus_map import _luma, _smoothstep, adds_light
from effect_backends.bokeh_character_reference import RINGS, _by_rows, _in_order, attenuate_rings


@dataclass(frozen=True)
class BallRingConfig:
    min_r: float = 12.0        # これより小さい玉は輪を解像できないので変えない [元画像の px]。本体の ring_min_R と同じ
    knot: float = 1.0          # 断面を表す点の間隔 [px]
    reach: float = 1.25        # 断面を求める範囲 / 半径
    grid: float = 1.5          # 背景を表す格子の間隔 / 半径の中央値
    curve: float = 0.3         # 断面をなめらかにする強さ
    ridge: float = 0.1         # 断面を 0 に近づける強さ。重なって見分けられない成分を抑える
    robust: float = 3.0        # これを超える残差 (標準偏差の倍数) の重みを下げる
    rounds: int = 3
    limit: float = 0.5         # 明るさを変える割合の上限
    onion_band: float = 0.12   # 年輪とみなす細かさの上限 σ / 半径
    onion_min: float = 0.1     # 年輪の輪で説明できる分散の割合。これ未満の玉では年輪を取らない
    check: float = 0.2         # 直す前後の模様の強さを比べる範囲 σ / 半径
    worse: tuple = (0.9, 1.2)  # 模様の強さの比 (後 / 前)。この範囲で補正を 1〜0 に弱める
    crowd: tuple = (0.3, 1.2)  # 玉の重なり数 (ならしたもの)。仕上げの 0〜1 の効きに写す範囲
    finish: int = 2            # 仕上げの回数
    thin: float = 0.12         # 仕上げで弱める輪の太さの半分の上限 / 半径。玉の重なりでできる明暗はこれより太いので残る
    focus_share: float = 0.1   # 玉の円のうち、ピントの合った所がこの割合以上なら偽の玉とみなす
    strand: tuple = (0.5, 0.75)   # 細い線の向きのそろい方。仕上げをやめる範囲
    strand_reach: float = 0.5     # 向きのそろい方を見る範囲 σ / 半径
    blurred: tuple = (0.4, 0.7)   # ボケ半径のマップ / 玉の半径。0〜1 の効きに写す範囲。ピントの合った所は変えない


RINGS_CFG = BallRingConfig()
_WORKERS = 4                   # 同時に計算する数
_TERMS = 3                     # 断面は 全周の平均, cosθ, sinθ の 3 成分 (縁の明るさの片寄り・年輪の中心のずれ)


def _flatten_profile(p, rho):
    """断面 (K, 3) から、平らにしたときの差 (目標 - 断面) を返す。"""
    out = np.zeros_like(p)
    inside = rho < 0.8
    if inside.sum() < 4:
        return out
    level = float(np.average(p[inside, 0], weights=rho[inside] + 1e-3))
    if level <= 0:
        return out
    # 外から見て最初に面の明るさへ届く所までが玉の内部。その外の落ち方は変えない
    above = np.nonzero((p[:, 0] >= level) & (rho < 1.15))[0]
    k = above[-1] + 1 if len(above) else int(inside.sum())
    area = rho[:k] + 1e-3
    level = float(np.average(p[:k, 0], weights=area))          # 光の量を保つ
    out[:k, 0] = level - p[:k, 0]
    out[k:, 0] = np.minimum(level - p[k:, 0], 0)
    for c in (1, 2):           # なだらかな片寄り (口径食など) は残す
        slope = float((area * rho[:k] * p[:k, c]).sum() / (area * rho[:k] ** 2).sum())
        out[:k, c] = slope * rho[:k] - p[:k, c]
    return out


@njit(nogil=True, cache=True)
def _best_centre(v, xs, ys, x, y, r, ox, oy, g, best, width=0.7):
    """(ox, oy) のまわりの格子 g から、_ripple_at の割合がいちばん高い中心のずれ (割合, ex, ey) を探す。best より高いものだけ。"""
    total = (v * v).sum()
    if total <= 0:
        return best
    size = int(4 * r / width) + 8
    n, s = np.zeros(size), np.zeros(size)
    for a in g:
        for b in g:
            ex, ey = ox + a, oy + b
            if np.hypot(ex, ey) >= 0.55:
                continue
            n[:] = 0
            s[:] = 0
            cx, cy = x + ex * r, y + ey * r
            for i in range(len(v)):
                k = int(np.sqrt((xs[i] - cx) ** 2 + (ys[i] - cy) ** 2) / width)
                n[k] += 1
                s[k] += v[i]
            e, bins = 0.0, 0
            for k in range(size):
                if n[k] >= 6:
                    e += s[k] * s[k] / n[k]
                    bins += 1
            e = e / total - bins / len(v)
            if e > best[0]:
                best = (e, ex, ey)
    return best


def _ripple_at(v, xs, ys, cx, cy, width=0.7):
    """点 (cx, cy) を中心とする動径の平均 (画素ごとの値) と、それで説明できる分散の割合 (偶然の分を引く)。"""
    d = np.hypot(xs - cx, ys - cy) / width
    k = d.astype(int)
    n = np.bincount(k)
    mean = np.bincount(k, v) / np.maximum(n, 1)
    mean[n < 6] = 0
    total = float((v * v).sum())
    return mean[k], (float((n * mean * mean).sum()) / total - (n >= 6).sum() / len(v)) if total > 0 else 0.0


def _onion(Y, balls, cfg):
    """年輪だけを画素ごとの割合で返す。年輪の中心は口径食で玉の中心からずれるので、玉ごとに探す。

    ずれは画面の位置でなめらかに変わるとみなし、はっきり見つかった玉から求めた一次式の近くだけを、もう一度探す。
    """
    H, W = Y.shape
    Y, cut = Y.copy(), []
    for x, y, r in balls:
        m = int(r) + 1
        ys, xs = np.mgrid[max(int(y) - m, 0):min(int(y) + m + 2, H), max(int(x) - m, 0):min(int(x) + m + 2, W)]
        rho = np.hypot(xs - x, ys - y) / r
        ok = rho < 0.9
        cut.append((ys[ok], xs[ok], np.clip((0.9 - rho[ok]) / 0.1, 0, 1), np.s_[ys[0, 0]:ys[-1, 0] + 1, xs[0, 0]:xs[0, -1] + 1], ok))

    def fine(i):
        """玉の内側だけで取り出した細かい成分。縁の段差や外の明るさは混ざらない。"""
        _, _, _, box, ok = cut[i]
        m = ok.astype(np.float32)
        a, b = (cv2.GaussianBlur(Y[box] * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-6)
                for s in (0.7, cfg.onion_band * balls[i, 2]))
        return np.clip(a / np.maximum(b, 1e-5) - 1, -0.3, 0.3)[ok]

    def look(i, at, span, step):
        ys, xs = cut[i][:2]
        x, y, r = balls[i]
        v = fine(i)
        best = (-1.0, float(at[0]), float(at[1]))
        while step > 0.25 / r:
            _, ox, oy = best
            best = _best_centre(v, xs, ys, x, y, r, ox, oy, np.arange(-span, span + step / 2, step), best)
            span, step = step, step / 3
        return best

    if len(balls) == 0:
        return np.zeros_like(Y)
    with ThreadPoolExecutor(_WORKERS) as pool:
        first = np.array(list(pool.map(lambda i: look(i, (0.0, 0.0), 0.48, 0.06), range(len(balls)))))
    G = np.column_stack([np.ones(len(balls)), balls[:, 0] / W - 0.5, balls[:, 1] / H - 0.5])
    sure = first[:, 0] > cfg.onion_min
    if sure.sum() < 8:
        return np.zeros_like(Y)
    w = np.where(sure, first[:, 0], 0.0)
    for _ in range(10):
        q = np.sqrt(w)[:, None]
        c = np.linalg.lstsq(G * q, first[:, 1:] * q, rcond=None)[0]
        off = np.hypot(*(first[:, 1:] - G @ c).T)
        w = np.where(sure, first[:, 0], 0.0) / (1 + (off / 0.05) ** 2)
    out = np.zeros_like(Y)
    for _ in range(2):             # 重なった玉どうしで取り合うので、2 回まわす
        for i in np.argsort(-first[:, 0]):
            e, ex, ey = look(i, tuple(G[i] @ c), 0.06, 0.03)
            if e < 0.5 * cfg.onion_min:
                continue
            ys, xs, edge = cut[i][:3]
            x, y, r = balls[i]
            rip = _ripple_at(fine(i), xs, ys, x + ex * r, y + ey * r)[0]
            rip = rip * edge * _smoothstep(0.5 * cfg.onion_min, cfg.onion_min, e)
            Y[ys, xs] *= 1 - rip
            out[ys, xs] = 1 - (1 - out[ys, xs]) * (1 - rip)
    return out


# ---- 連立方程式の係数。行 (画素) ごとに、背景の格子 4 点と、重なる玉ごとの 2 点 × _TERMS を詰めて持つ

@njit(nogil=True, cache=True)
def _count(n, W, x, y, box, lim):
    """玉がかかる画素の数え上げ。"""
    for i in range(box[0], box[1]):
        for j in range(box[2], box[3]):
            if np.hypot(j - x, i - y) < lim:
                n[i * W + j] += 1


@njit(nogil=True, cache=True)
def _place(at, idx, val, W, x, y, box, lim, knot, st, n):
    """玉 1 個の係数を書く。at は画素ごとの次に書く場所。"""
    for i in range(box[0], box[1]):
        for j in range(box[2], box[3]):
            d = np.hypot(j - x, i - y)
            if d >= lim:
                continue
            k = int(d / knot)
            f, u, p = d / knot - k, min(d / 2, 1) / max(d, 1e-6), at[i * W + j]
            for t, v in enumerate((1.0, (j - x) * u, (i - y) * u)):
                idx[p], idx[p + 1] = st + t * n + k, st + t * n + k + 1
                val[p], val[p + 1] = v * (1 - f), v * f
                p += 2
            at[i * W + j] = p


@njit(nogil=True, cache=True)
def _forward(ptr, idx, val, w, v, out, a, b):
    """out = w * (A @ v) の a〜b 行目。"""
    for i in range(a, b):
        s = 0.0
        for p in range(ptr[i], ptr[i + 1]):
            s += val[np.uintp(p)] * v[np.uintp(idx[np.uintp(p)])]      # 符号なしの番号にすると、負の番号の確認が省けて約 1.5 倍速い
        out[i] = w[i] * s


@njit(nogil=True, cache=True)
def _backward(ptr, idx, val, u, size, a, b, square):
    """A.T @ u (square なら A の要素を 2 乗して) のうち、a〜b 行目のぶん。"""
    out = np.zeros(size)
    for i in range(a, b):
        for p in range(ptr[i], ptr[i + 1]):
            q = np.uintp(p)
            out[np.uintp(idx[q])] += (val[q] * val[q] if square else val[q]) * u[i]
    return out


def _fit(Y, balls, cfg):
    """画像 = なだらかな背景 + 全部の玉の断面 を最小二乗で解く。

    戻り値は、(係数の位置, 列, 値)、解、玉ごとの (解の中の始まり, 点の数, 半径)、対象の画素。
    """
    H, W = Y.shape
    g = cfg.grid * float(np.median(balls[:, 2]))
    gw = int(W / g) + 2
    parts, boxes, start = [], [], gw * (int(H / g) + 2)
    count = np.zeros(H * W, np.int32)
    for x, y, r in balls:
        n = int(np.ceil(cfg.reach * r / cfg.knot)) + 1
        m = int(np.ceil(cfg.reach * r)) + 1
        boxes.append((max(int(y) - m, 0), min(int(y) + m + 2, H), max(int(x) - m, 0), min(int(x) + m + 2, W)))
        _count(count, W, x, y, boxes[-1], (n - 1) * cfg.knot)
        parts.append((start, n, r))
        start += n * _TERMS
    where = np.nonzero(count)[0]
    ptr = np.concatenate([[0], np.cumsum(4 + 2 * _TERMS * count[where], dtype=np.int64)])
    idx, val = np.empty(ptr[-1], np.int32), np.empty(ptr[-1], np.float32)
    py, px = np.divmod(where, W)
    ix, iy = (px / g).astype(np.int32), (py / g).astype(np.int32)
    fx, fy = px / g - ix, py / g - iy
    for i, (a, b, v) in enumerate(((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy))):
        idx[ptr[:-1] + i], val[ptr[:-1] + i] = (iy + b) * gw + ix + a, v
    at = np.zeros(H * W, np.int64)
    at[where] = ptr[:-1] + 4
    for (x, y, r), box, (st, n, _) in zip(balls, boxes, parts):
        _place(at, idx, val, W, x, y, box, (n - 1) * cfg.knot, cfg.knot, st, n)
    A = ptr, idx, val
    # なめらかさと、大きさの抑え。画素の重みは 1/明るさ なので、その場の明るさを単位にする
    rr, rc, rv, e = [], [], [], 0
    near = cv2.GaussianBlur(Y, (0, 0), g)
    for (st, n, r), (x, y, _) in zip(parts, balls):
        unit = 1.0 / max(near[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))], 1e-5)
        mass = np.sqrt(2 * np.pi * np.maximum(np.arange(n) * cfg.knot, 1) * cfg.knot)      # その点を支える画素の数
        for t in range(_TERMS):
            c0 = st + t * n
            i = np.arange(1, n - 1)
            for o, w in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                rr.append(e + i - 1); rc.append(c0 + i + o); rv.append(w * cfg.curve * unit * mass[i])
            e += n - 2
            rr.append(e + np.arange(n)); rc.append(c0 + np.arange(n)); rv.append((1 + 2 * (t > 0)) * cfg.ridge * unit * mass)
            e += n
    P = coo_matrix((np.concatenate(rv), (np.concatenate(rr), np.concatenate(rc))), (e, start)).tocsr()
    y = Y.ravel()[where]
    w0 = 1.0 / np.maximum(near.ravel()[where], 1e-5)
    w, sol, m = w0, None, len(where)
    cut = np.linspace(0, m, _WORKERS + 1).astype(int)
    PP = P.copy()
    PP.data **= 2
    fixed = PP.T @ np.ones(e)
    with ThreadPoolExecutor(_WORKERS) as pool:
        def fwd(v, w, out):
            list(pool.map(lambda a, b: _forward(*A, w, v, out, a, b), cut[:-1], cut[1:]))

        def adj(u, square=False):
            return sum(pool.map(lambda a, b: _backward(*A, u, start, a, b, square), cut[:-1], cut[1:]))

        for _ in range(cfg.rounds):
            size = np.sqrt(adj(w * w, True) + fixed)      # 列の大きさをそろえると、反復が 1/5〜1/10 で済む
            size[size == 0] = 1.0

            def matvec(v):
                out, v = np.empty(m + e), v.ravel() / size
                fwd(v, w, out)
                out[m:] = P @ v
                return out

            M = LinearOperator((m + e, start), dtype=np.float64, matvec=matvec,
                               rmatvec=lambda v: (adj(w * v.ravel()[:m]) + P.T @ v.ravel()[m:]) / size)
            sol = lsmr(M, np.concatenate([w * y, np.zeros(e)]), x0=None if sol is None else sol * size,
                       atol=1e-4, btol=1e-4, maxiter=300)[0] / size
            res = np.empty(m)
            fwd(sol, np.ones(m), res)
            res = np.abs(y - res) * w0
            w = w0 * np.minimum(1.0, np.sqrt(cfg.robust * 1.4826 * np.median(res) / np.maximum(res, 1e-12)))
    return A, sol, parts, where


def _in_blur(radius, ball, cfg):
    """玉の円のほとんどが、玉の半径に見合うだけボケているか。"""
    x, y, r = ball
    H, W = radius.shape
    y0, x0 = max(int(y - r), 0), max(int(x - r), 0)
    part = radius[y0:max(int(y + r) + 1, 0), x0:max(int(x + r) + 1, 0)]
    if part.size == 0:
        return False
    yy, xx = np.ogrid[y0:y0 + part.shape[0], x0:x0 + part.shape[1]]
    disc = np.hypot(xx - x, yy - y) <= r
    return bool(disc.any()) and float((part[disc] < cfg.blurred[0] * r).mean()) < cfg.focus_share


def _strands(Y, r, cfg):
    """玉の前にある髪や枝のような、まっすぐな細い線のある所 (0〜1)。玉の縁や年輪は、玉の大きさの範囲で向きが一周する。"""
    fine, low = _in_order(lambda s: cv2.GaussianBlur(Y, (0, 0), s), (0.8, cfg.onion_band * r))
    band = _by_rows(lambda fine, low: (fine / np.maximum(low, 1e-5)).astype(np.float32), fine, low)
    gx, gy = cv2.Scharr(band, cv2.CV_32F, 1, 0), cv2.Scharr(band, cv2.CV_32F, 0, 1)
    a, b, m = _in_order(lambda v: cv2.GaussianBlur(v, (0, 0), cfg.strand_reach * r),
                        _by_rows(lambda gx, gy: (gx * gx - gy * gy, 2 * gx * gy, gx * gx + gy * gy), gx, gy))
    return _by_rows(lambda a, b, m: _smoothstep(*cfg.strand, np.hypot(a, b) / np.maximum(m, 1e-12)), a, b, m)


def _ease(Y, rel, r, cfg):
    """直したあとに細かい模様が増えた所では、増えなくなるまで補正を弱める。"""
    def busy(v):
        low, fine = _in_order(lambda s: cv2.GaussianBlur(v, (0, 0), s), (cfg.onion_band * r, 0.8))
        return cv2.GaussianBlur(_by_rows(lambda low, fine: ((fine - low) / np.maximum(low, 1e-5)) ** 2, low, fine), (0, 0), cfg.check * r)

    def fade(before, now):
        return (1 - _smoothstep(*cfg.worse, now / np.maximum(before, 1e-12))).astype(np.float32)

    before = busy(Y)
    for _ in range(2):
        keep = _by_rows(fade, before, busy(_by_rows(lambda Y, rel: Y * (1 + rel), Y, rel)))
        # 弱める境目が急だと、それ自体が折れ目に見える
        k = 2 * int(cfg.check * r) + 1
        rel = rel * cv2.GaussianBlur(cv2.erode(keep, np.ones((k, k), np.uint8)), (0, 0), cfg.check * r)
    return rel


def _finish(img, balls, radius, scale, cfg, ops):
    """玉が集まる範囲の、残った細い輪を弱める。重なりに埋もれて見つけられない玉や、断面で表せない縁にも効く。"""
    r = float(np.median(balls[:, 2]))
    cover = np.zeros(img.shape[:2], np.float32)
    for x, y, q in balls:
        x0, y0 = max(int(x - 1.1 * q), 0), max(int(y - 1.1 * q), 0)
        box = np.s_[y0:max(int(y + 1.1 * q) + 2, 0), x0:max(int(x + 1.1 * q) + 2, 0)]
        yy, xx = np.ogrid[y0:y0 + cover[box].shape[0], x0:x0 + cover[box].shape[1]]
        cover[box] += np.hypot(xx - x, yy - y) < 1.1 * q
    ball = _smoothstep(*cfg.crowd, cv2.GaussianBlur(cover, (0, 0), 0.5 * r)).astype(np.float32)
    out = img
    for _ in range(cfg.finish):
        out = attenuate_rings(out, radius / scale, 0.0, scale, replace(RINGS, width=cfg.thin), ball=ball, ball_amount=1.0, ops=ops)
    Y = np.nan_to_num(_luma(img)).astype(np.float64)
    rel = _by_rows(lambda Y, new, strands: np.where(Y > 1e-6, np.nan_to_num(new) / np.maximum(Y, 1e-6) - 1, 0.0) * (1 - strands),
                   Y, _luma(out), _strands(Y, r, cfg))
    return _ease(Y, rel, r, cfg)


def flatten_ball_rings(img, balls, amount=1.0, radius=None, scale=1.0, config=RINGS_CFG, ops=None):
    """img: リニア (H, W, 3)。balls: (N, 3 以上) x, y, r [img の px]。入力は変えずに新しい画像を返す。

    radius はボケ半径のマップ [px] (img と同じ大きさ)。渡すと、玉の半径よりはっきりピントの合った所は変えず、
    玉が集まる範囲には残った細い輪の仕上げもかける。
    scale は img の px / 元画像の px (プレビューで 1 未満)。
    """
    cfg = config
    balls = np.asarray(balls, np.float64)[:, :3] if len(balls) else np.zeros((0, 3))
    balls = balls[balls[:, 2] >= cfg.min_r * scale]
    if amount <= 0 or len(balls) == 0:
        return img.copy()
    H, W = img.shape[:2]
    if radius is not None:         # ピントの合った所にある玉や、髪などにかかる玉は偽物とみなす
        balls = balls[[_in_blur(radius, b, cfg) for b in balls]]
    Y = np.nan_to_num(_luma(img)).astype(np.float64)
    balls = balls[adds_light(Y, balls)]
    if len(balls) == 0:
        return img.copy()
    onion = _onion(Y, balls, cfg)
    Y = Y * (1 - onion)
    A, sol, parts, where = _fit(Y, balls, cfg)
    fix = np.zeros(len(sol))
    for st, n, r in parts:
        p = sol[st:st + n * _TERMS].reshape(_TERMS, n).T
        fix[st:st + n * _TERMS] = _flatten_profile(p, np.arange(n) * cfg.knot / r).T.ravel()
    delta, got = np.zeros(H * W), np.empty(len(where))
    _forward(*A, np.ones(len(where)), fix, got, 0, len(where))
    delta[where] = got
    del A, where, got
    smooth = cv2.GaussianBlur(Y, (0, 0), 1.0)
    rel = _by_rows(lambda onion, delta, smooth: np.clip((1 - onion) * (1 + delta / np.maximum(smooth, 1e-4)) - 1, -cfg.limit, cfg.limit),
                   onion, delta.reshape(H, W), smooth)
    rel = _ease(np.nan_to_num(_luma(img)).astype(np.float64), rel, float(np.median(balls[:, 2])), cfg)
    if radius is not None:
        r = float(np.median(balls[:, 2]))

        def sharp(img, rel, radius):
            sure = _smoothstep(*cfg.blurred, radius / r)
            return img * (1.0 + (rel * sure)[..., None]).astype(img.dtype), rel * sure, sure

        mid, rel, sure = _by_rows(sharp, img[..., :3], rel, radius)
        rel = _by_rows(lambda rel, sure, more: (1 + rel) * (1 + sure * more) - 1, rel, sure, _finish(mid, balls, radius, scale, cfg, ops))
    out = img.copy()
    out[..., :3] = _by_rows(lambda img, rel: img * (1.0 + amount * rel[..., None]).astype(img.dtype), img[..., :3], rel)
    return out
