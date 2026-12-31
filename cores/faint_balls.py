"""淡い玉ボケの検出。Kivy 非依存の純関数。

玉ボケの縁では、どの方位でも勾配が中心を向き、しかも細い輪に集まる。強いエッジだけに頼らず、周囲の勾配の大きさで割った弱い勾配も使って、
内向きの成分を円周で平均し、輪の少し内側と外側の値を引く (なだらかな明るい塊は両脇にも同じ勾配があるので消える)。
半径は、先に見つかっている玉 (種) から場所ごとに決める。その場所にありえない半径で同じ探し方をしたときの当たりを偶然の一致とみなし、
偽の玉が決めた割合に収まるしきい値を画像ごとに選ぶ。
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from cores.defocus_map import _luma, adds_light


@dataclass(frozen=True)
class FaintConfig:
    work_r: float = 20.0          # 種の半径の中央値がこの大きさになるまで縮小して探す [px]
    min_seeds: int = 8
    reach: float = 60.0           # 近くの種を探す広さ [種の半径の倍数]
    tol: float = 0.12             # 近くの種の半径からのずれの許容幅
    steps: float = 0.05           # 試す半径の間隔 (比)
    smooth: float = 0.05          # 前処理のガウス σ / 半径
    local: float = 1.5            # 勾配をならす広さ σ / 半径
    side: float = 0.2             # 輪の両脇を見る位置 / 半径。なだらかな塊は両脇にも同じ勾配がある
    fdr: float = 0.05             # 許す偽の玉の割合 (見積もり)
    score_min: float = 0.25
    wrong: tuple = (0.68, 1.45)   # 偶然の一致を数えるときの半径の倍率
    cover: float = 0.65           # 全周のうち、縁が中心を向く方位の割合の下限
    blurred: float = 0.6          # ボケ半径のマップが、近くの玉の半径のこの割合に満たない所は探さない
    apart: float = 0.45           # 玉どうしの中心の最小間隔 / 半径
    seed_r: tuple = (12.0, 96.0)  # 種を自分で探すときの半径の範囲 [px]
    seed_score: float = 0.5
    seed_cover: float = 0.8
    seed_alike: float = 0.6       # 近くの 8 個のうち、半径がそろうものの割合の下限
    max_candidates: int = 20000


FAINT = FaintConfig()
_WORKERS = 4                      # 同時に計算する数
_ANGLES = np.arange(48) * (2 * np.pi / 48)


def _ring_kernels(r, side):
    """円周で「勾配の内向きの成分」を平均する核 (x 成分と y 成分)。"""
    n = int(np.ceil((1 + side) * r + 2))
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    d = np.hypot(x, y)

    def ring(q):
        w = np.maximum(1 - np.abs(d - q) / 1.2, 0)
        return w / w.sum()

    w = (ring(r) - 0.5 * ring((1 - side) * r) - 0.5 * ring((1 + side) * r)) / np.maximum(d, 1e-6)
    return -x * w, -y * w


def _radius_field(seeds, shape, reach):
    """近くの種の半径の、距離で重みをつけた幾何平均 (粗い格子)。種から遠い所は 0。"""
    step = 16
    gy, gx = np.mgrid[:shape[0] // step + 2, :shape[1] // step + 2].astype(np.float32) * step
    num = np.zeros(gx.shape, np.float32)
    den = np.zeros(gx.shape, np.float32)
    for x, y, r in seeds:
        w = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * (reach / 3) ** 2))
        num += w * np.log(r)
        den += w
    f = np.where(den > 0.03, np.exp(num / np.maximum(den, 1e-9)), 0).astype(np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32) / step
    return cv2.remap(f, xx, yy, cv2.INTER_LINEAR)


def _inward(ux, uy, x, y, r, side):
    """候補ごと・方位ごとの、内向きの成分の輪の上と両脇の差 (N, 48)。"""
    if len(x) > 1000:              # 候補は互いに独立なので分担する
        with ThreadPoolExecutor(_WORKERS) as pool:
            return np.concatenate(list(pool.map(lambda i: _inward(ux, uy, x[i], y[i], r[i], side),
                                                (np.s_[a:a + 1000] for a in range(0, len(x), 1000)))))
    c, s = np.cos(_ANGLES).astype(np.float32), np.sin(_ANGLES).astype(np.float32)
    out = 0.0
    for k, w in ((1.0, 1.0), (1 - side, -0.5), (1 + side, -0.5)):
        mx, my = ((a[:, None] + k * r[:, None] * t).astype(np.float32) for a, t in ((x, c), (y, s)))
        # 2 枚を 1 枚にまとめて読むと、OpenCV の内部の計算が変わり、見つかる玉もわずかに変わる
        gx, gy = (cv2.remap(u, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for u in (ux, uy))
        out = out - w * (gx * c + gy * s)
    return out


def _search(ux, uy, want, cfg):
    """候補 (N, 5): x, y, r, 得点 (輪の上と両脇の内向き成分の差), 縁のある方位の割合。

    半分の大きさで候補を探し、もとの大きさで中心と半径を合わせて得点を決め直す。
    """
    small = tuple(want.shape[1::-1][k] // 2 for k in (0, 1))
    hx, hy, w = (cv2.resize(a, small, interpolation=cv2.INTER_AREA) for a in (ux, uy, want))
    w = np.where(cv2.erode(want, np.ones((3, 3), np.uint8))[::2, ::2][:small[1], :small[0]] > 0, w / 2, 0).astype(np.float32)
    if not w.any():
        return np.zeros((0, 5), np.float32)
    lo, hi = float(w[w > 0].min()) * (1 - cfg.tol), float(w.max()) * (1 + cfg.tol)
    best, at = np.zeros(w.shape, np.float32), np.zeros(w.shape, np.float32)
    for r in np.geomspace(lo, hi, max(int(np.ceil(np.log(hi / lo) / cfg.steps)) + 1, 2)):
        use = np.abs(r / np.maximum(w, 1e-6) - 1) < cfg.tol + cfg.steps / 2
        if not use.any():
            continue
        # この半径を試す範囲だけを計算する
        ys, xs = np.nonzero(use.any(1))[0], np.nonzero(use.any(0))[0]
        m = int((1 + cfg.side) * r) + 3
        box = np.s_[max(ys[0] - m, 0):ys[-1] + m + 1, max(xs[0] - m, 0):xs[-1] + m + 1]
        kx, ky = _ring_kernels(r, cfg.side)
        v = cv2.filter2D(hx[box], -1, kx, borderType=cv2.BORDER_CONSTANT) + cv2.filter2D(hy[box], -1, ky, borderType=cv2.BORDER_CONSTANT)
        up = (v > best[box]) & use[box]
        best[box][up], at[box][up] = v[up], r
    k = 2 * int(cfg.apart * lo / 2) + 1
    y, x = np.nonzero((best >= cv2.dilate(best, np.ones((k, k), np.uint8))) & (best > 0.5 * cfg.score_min))
    order = np.argsort(-best[y, x])[:cfg.max_candidates]
    x, y = x[order], y[order]
    if len(x) == 0:
        return np.zeros((0, 5), np.float32)
    x, y, r = 2.0 * x + 0.5, 2.0 * y + 0.5, 2.0 * at[y, x]
    p = _inward(ux, uy, x, y, r, cfg.side)
    s = p.mean(1)
    for d in (1.0, 0.5, 0.25):
        for dx, dy, dr in ((d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)) * 2:
            q = _inward(ux, uy, x + dx, y + dy, r + dr, cfg.side)
            t = q.mean(1)
            up = t > s
            x, y, r, s = np.where(up, x + dx, x), np.where(up, y + dy, y), np.where(up, r + dr, r), np.where(up, t, s)
            p[up] = q[up]
    return np.column_stack([x, y, r, s, (p > 0.2).mean(1)]).astype(np.float32)


def _directions(Y, r0, cfg):
    """周囲の大きさで割った、対数輝度の勾配 (x, y)。r0 は探す玉の半径 [px]。"""
    L = np.log(np.maximum(Y, 0) + 0.05 * float(np.median(Y)) + 1e-4)
    L = cv2.GaussianBlur(L, (0, 0), cfg.smooth * r0)
    gx, gy = cv2.Scharr(L, cv2.CV_32F, 1, 0), cv2.Scharr(L, cv2.CV_32F, 0, 1)
    m2 = gx * gx + gy * gy
    # とても強い縁が周りの弱い縁を消さないよう、頭打ちにしてからならす
    around = cv2.GaussianBlur(np.minimum(m2, 4 * cv2.blur(m2, (int(4 * r0),) * 2)), (0, 0), cfg.local * r0)
    scale = np.sqrt(m2 + around + 1e-12)
    return gx / scale, gy / scale


def find_seed_balls(img, config=FAINT):
    """種が無くても見つかる、はっきりした玉 (N, 4): x, y, r [px], 得点。半径 seed_r の範囲を 1 オクターブずつ探す。

    模様に当たった輪は半径がばらつくので、近くの玉と半径がそろうものだけを残す。
    """
    cfg, found = config, []
    Y0 = np.nan_to_num(_luma(img))
    lo = cfg.seed_r[0]
    while lo < cfg.seed_r[1]:
        f = min(1.0, 14.0 / lo)          # この段の半径が 14〜28 px になる大きさ
        Y = Y0 if f == 1 else cv2.resize(Y0, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        mid = float(np.sqrt(2.0) * lo * f)
        ux, uy = _directions(Y, mid, cfg)
        c = _search(ux, uy, np.full(Y.shape, mid, np.float32), replace(cfg, tol=0.42))
        # 小さい輪ほど、粒状感に偶然そろいやすい
        c = c[(c[:, 3] >= cfg.seed_score * np.maximum(np.sqrt(24 / c[:, 2]), 1)) & (c[:, 4] >= cfg.seed_cover)]
        c[:, :2] = (c[:, :2] + 0.5) / f - 0.5
        c[:, 2] /= f
        found.append(c[:, :4])
        lo *= 2
    c = np.vstack(found)
    c = c[adds_light(Y0, c)]
    # 同じ中心に年輪と縁が両方当たるので、外側の輪を優先する
    keep = np.zeros((0, 4), np.float32)
    for q in c[np.argsort(-c[:, 2] * c[:, 3])]:
        if (np.hypot(keep[:, 0] - q[0], keep[:, 1] - q[1]) > 0.5 * np.maximum(keep[:, 2], q[2])).all():
            keep = np.vstack([keep, q])
    if len(keep) <= cfg.min_seeds:
        return keep[:0]
    near = cKDTree(keep[:, :2]).query(keep[:, :2], cfg.min_seeds + 1)[1][:, 1:]
    alike = (np.abs(np.log(keep[near, 2] / keep[:, 2:3])) < cfg.tol).mean(1)
    out = keep[alike >= cfg.seed_alike]
    return out if len(out) >= cfg.min_seeds else out[:0]


def _threshold(score, nulls, cfg):
    """これ以上の得点なら、偶然の一致の見積もり (誤った半径での当たりの多い方) が fdr 以下になる最小のしきい値。"""
    s = np.sort(score)[::-1]
    false = np.max([len(n) - np.searchsorted(np.sort(n), s, "left") for n in nulls], 0)
    ok = np.nonzero((false + 1) / np.arange(1, len(s) + 1) <= cfg.fdr)[0]
    return max(float(s[ok[-1]]), cfg.score_min) if len(ok) else np.inf


def find_faint_balls(img, seeds, radius=None, config=FAINT):
    """種に無い淡い玉 (M, 4): x, y, r [px], 得点。

    img はリニア (H, W, 3)、seeds は確かな玉 (N, 3 以上) x, y, r [px]。radius はボケ半径のマップ [px] (img と同じ大きさ)。
    渡すと、近くの玉よりはっきりピントの合った所を探さない。髪や葉の模様がしきい値を押し上げるのも防げる。
    """
    cfg, seeds, none = config, np.asarray(seeds, np.float32)[:, :3], np.zeros((0, 4), np.float32)
    if len(seeds) < cfg.min_seeds:
        return none
    f = min(1.0, cfg.work_r / float(np.median(seeds[:, 2])))
    Y = np.nan_to_num(_luma(img))
    if f < 1:
        Y = cv2.resize(Y, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    s = np.column_stack([(seeds[:, :2] + 0.5) * f - 0.5, seeds[:, 2] * f])
    r0 = float(np.median(s[:, 2]))
    ux, uy = _directions(Y, r0, cfg)
    want = _radius_field(s, Y.shape, cfg.reach * r0)
    if radius is not None:
        r = f * cv2.resize(np.asarray(radius, np.float32), Y.shape[::-1], interpolation=cv2.INTER_LINEAR)
        want[r < cfg.blurred * want] = 0
    if not want.any():
        return none
    found = _search(ux, uy, want, cfg)
    if len(found) == 0:
        return none
    tree, nulls = cKDTree(found[:, :2]), []
    for k in cfg.wrong:
        c = _search(ux, uy, want * np.float32(k), cfg)
        # 本物の玉の年輪や二重の縁に当たったものは、偶然の一致に数えない
        near = tree.query_ball_point(c[:, :2], 0.4 * r0)
        real = np.array([any(found[j, 3] > 0.8 * q[3] for j in js) for q, js in zip(c, near)], bool)
        nulls.append(c[~real & (c[:, 4] >= cfg.cover), 3])
    found = found[found[:, 4] >= cfg.cover]
    found = found[found[:, 3] >= _threshold(found[:, 3], nulls, cfg)]
    out, taken = [], s
    for c in found[np.argsort(-found[:, 3])]:
        if (np.hypot(taken[:, 0] - c[0], taken[:, 1] - c[1]) > cfg.apart * c[2]).all():
            out.append(c[:4])
            taken = np.vstack([taken, c[:3]])
    out = np.array(out, np.float32).reshape(-1, 4)
    out[:, :2] = (out[:, :2] + 0.5) / f - 0.5
    out[:, 2] /= f
    return out[adds_light(np.nan_to_num(_luma(img)), out)]
