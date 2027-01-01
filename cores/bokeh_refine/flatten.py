"""段階 1: 玉ボケ内部の「偏心した年輪 + 核（pip）」をモデル化して消し、残りを平らな内部に均す（旧 flat2/flat3/flat7/flat8 と edge_metric）。
  Y_ball = M0 * (1 + Ring(r_e)) + 残差。M0 = 外形 r50(θ)（m<=2）に沿った動径分布 p(s) * (1 + 傾き平面)、Ring = 偏心中心 c_e まわりの動径波（方位角の中央値）。
  c_e = 玉ボケ中心から像高方向の外向きに (k0 h + k1) R の位置（k0, k1 = pipk は画像内の孤立玉ボケから自己校正）を、玉ボケごとに探索して詰める。
  補正 = [ M0 Ring + (M0 - M)（縁の弱め）+ w_prot * Gauss(残差, sg_t) ] * wedge / Gauss(Y, sg_t) を全チャンネル共通の相対量として掛ける（色を保つ）。
重なった玉ボケ（overlap の追加分と、既存で重なり >= 0.35）は加算モデルで扱う（stage1）:
  1. 各玉ボケを、他の玉ボケを塗りつぶして解析（M0_k）  2. 他の玉ボケの M0 を引いた画像で再解析（refine_passes 回）
  3. 年輪を各玉ボケの座標系で抽出し、全メンバーの年輪を引いた残差を、寄与の二乗の割合で各メンバーに分けて補正する
  4. 仕上げの門: 入力に無い円形の縁が見える玉ボケは補正を半分ずつ弱め、直らなければ外す。
add_independent（旧 flat8）: rim / trms で外れた玉ボケと弱い玉ボケだけを、stage1 の出力に対して独立に（NF なし）、緩めた判定（lenient）で補正する。"""
import math, dataclasses
import numpy as np, cv2
from numba import njit
from scipy.spatial import cKDTree
from .util import LUMA, noise_model, clip_mask


# ---------------------------------------------------------------- 外形
def _r50_fit(Yb, other, cx0, cy0, R, L0, nt):
    """角度ごとの 0.5 L0 半径を m<=2 のフーリエで当てはめる。戻り (係数 5, 有効割合, 残差 rms/R) or (None, ..)。"""
    rr = np.arange(0.4 * R, 1.6 * R, 0.5); th = np.arange(nt) * (2 * np.pi / nt)
    X = (cx0 + rr[:, None] * np.cos(th)).astype(np.float32); Yy = (cy0 + rr[:, None] * np.sin(th)).astype(np.float32)
    P_ = cv2.remap(cv2.GaussianBlur(Yb, (0, 0), 1.0), X, Yy, cv2.INTER_LINEAR)
    O = cv2.remap(other.astype(np.float32), X, Yy, cv2.INTER_LINEAR) > 0.01
    below = P_ < 0.5 * L0
    r50 = np.full(nt, np.nan)
    for j in range(nt):
        # 内側から見て、0.55R 以降で初めて 0.5 L0 を下回る位置（内部の暗い年輪では下回らない）
        start = int(np.searchsorted(rr, 0.55 * R))
        b = below[start:, j]
        if not b.any():
            continue
        k = start + int(np.argmax(b))
        if k == 0 or O[:k + 3, j].any():
            continue
        a, bb = P_[k - 1, j], P_[k, j]
        r50[j] = rr[k - 1] + 0.5 * (a - 0.5 * L0) / max(a - bb, 1e-9)
    ok = ~np.isnan(r50)
    if ok.mean() < 0.4:
        return None, float(ok.mean()), 9.0
    B = np.stack([np.ones(nt), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)], 1)
    w = ok.astype(float)
    for _ in range(4):
        c, *_ = np.linalg.lstsq(B * w[:, None], np.where(ok, r50, 0) * w, rcond=None)
        res = np.where(ok, r50 - B @ c, 0)
        sd = 1.4826 * np.median(np.abs(res[ok])) + 0.2
        w = ok / (1 + (res / (2 * sd)) ** 2)
    rms = float(np.sqrt(np.sum(w * res ** 2) / max(w.sum(), 1e-9)) / R)
    return c, float(ok.mean()), rms


def _r50_fit_ridge(Yb, other, cx0, cy0, R, L0, nt, lam=25.0):
    """重なった玉ボケ用の外形: 各方向で「内側 - 外側」の段差が最大の位置を、他の玉ボケに隠れていない所だけ採用し、
    高次の項に L2 罰則を掛けたフーリエ当てはめ（見える弧だけでも不定な方向が暴れない）。"""
    rr = np.arange(0.55 * R, 1.45 * R, 0.5); th = np.arange(nt) * (2 * np.pi / nt)
    X = (cx0 + rr[:, None] * np.cos(th)).astype(np.float32); Yy = (cy0 + rr[:, None] * np.sin(th)).astype(np.float32)
    P_ = cv2.remap(cv2.GaussianBlur(Yb, (0, 0), 1.0), X, Yy, cv2.INTER_LINEAR)
    O = cv2.remap(cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), X, Yy, cv2.INTER_LINEAR) > 0.01
    st = 3                                                   # 1.5 px 離し
    dif = P_[:-2 * st] - P_[2 * st:]                         # 内 - 外（3 px 離れ）
    k = np.argmax(dif, 0); j = np.arange(nt)
    h = dif[k, j]
    kk = k + st                                              # 中央位置
    pos = rr[kk]
    ok = (h > 0.2 * L0) & (h < 1.6 * L0) & (k > 0) & (k < dif.shape[0] - 1)
    for dk in range(-3, 4):                    # 段差の前後が他の玉ボケに隠れていない
        ok &= ~O[np.clip(kk + dk, 0, O.shape[0] - 1), j]
    km = np.clip(k, 1, dif.shape[0] - 2)       # 放物線補間
    y0_, y1_, y2_ = dif[km - 1, j], dif[km, j], dif[km + 1, j]
    den = y0_ - 2 * y1_ + y2_
    off = np.where(np.abs(den) > 1e-12, 0.5 * (y0_ - y2_) / den, 0.0)
    r50 = pos + np.clip(off, -1, 1) * 0.5
    ok &= np.isfinite(r50)
    if ok.mean() < 0.2:
        return None, float(ok.mean()), 9.0
    B = np.stack([np.ones(nt), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)], 1)
    pen = np.diag([0, lam * 0.2, lam * 0.2, lam, lam]) * (nt / 180.0) ** 0.5
    w = ok.astype(float)
    for _ in range(4):
        A = np.vstack([B * w[:, None], pen]); bvec = np.concatenate([np.where(ok, r50, 0) * w, np.zeros(5)])
        c, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        res = np.where(ok, r50 - B @ c, 0)
        sd = 1.4826 * np.median(np.abs(res[ok])) + 0.2
        w = ok / (1 + (res / (2 * sd)) ** 2)
    rms = float(np.sqrt(np.sum(w * res ** 2) / max(w.sum(), 1e-9)) / R)
    return c, float(ok.mean()), rms


# ---------------------------------------------------------------- 偏心中心まわりの動径波
def _ring_score(xv, yv, rv, cxe, cye, binw=0.7):
    r = np.hypot(xv - cxe, yv - cye)
    k = (r / binw).astype(np.int64)
    n = np.bincount(k); sm = np.bincount(k, rv)
    return float(np.sum(np.where(n > 3, sm * sm / np.maximum(n, 1), 0.0)))


def _search_center(xv, yv, rv, cx0, cy0, R, rad, step_frac, pen=0.0, pc=None):
    """(cx0, cy0) まわり ±rad*R の格子で、動径波が説明する分散が最大の中心を探す。戻り (x, y, 説明率)。"""
    tot = float(np.sum(rv * rv)) + 1e-12
    st = step_frac * R; n = int(round(rad / step_frac))
    best = (-1, cx0, cy0)
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            x, y = cx0 + ix * st, cy0 + iy * st
            if math.hypot(ix, iy) > n + 0.5:
                continue
            sc = _ring_score(xv, yv, rv, x, y) / tot
            if pc is not None:
                sc -= pen * ((x - pc[0]) ** 2 + (y - pc[1]) ** 2) / R ** 2
            if sc > best[0]:
                best = (sc, x, y)
    return best[1], best[2], _ring_score(xv, yv, rv, best[1], best[2]) / tot


def _refine_center(xv, yv, rv, x, y, R):
    tot = float(np.sum(rv * rv)) + 1e-12
    for st in (0.8, 0.4, 0.2):
        best = (_ring_score(xv, yv, rv, x, y), x, y)
        for iy in (-1, 0, 1):
            for ix in (-1, 0, 1):
                sc = _ring_score(xv, yv, rv, x + ix * st, y + iy * st)
                if sc > best[0]:
                    best = (sc, x + ix * st, y + iy * st)
        x, y = best[1], best[2]
    return x, y, _ring_score(xv, yv, rv, x, y) / tot


def _ring_profile(r_img, rel, valid, taper, binw=0.5, minc=5, hp=4.0):
    """方位角の中央値で動径波を作り、画素ごとの Ring(r_e) を返す。taper > 0: 他の玉ボケに隠れて範囲が狭い時、端でなめらかに 0 に落とす（円の輪郭を作らない）。"""
    k = (r_img / binw).astype(np.int64)
    kv = k[valid]; vv = rel[valid]
    nb = int(k.max()) + 2
    order = np.argsort(kv, kind='stable'); kv = kv[order]; vv = vv[order]
    cuts = np.searchsorted(kv, np.arange(nb + 1))
    prof = np.full(nb, np.nan)
    for j in range(nb):
        a, b = cuts[j], cuts[j + 1]
        if b - a >= minc:
            prof[j] = np.median(vv[a:b])
    g = ~np.isnan(prof)
    if g.sum() < 4:
        return np.zeros_like(rel)
    cen = (np.arange(nb) + 0.5) * binw
    hi = cen[g][-1]                                 # 有効範囲の外は 0 に落とす（データが無い所は外挿しない）
    pf = np.interp(cen, cen[g], prof[g]).astype(np.float32)
    pf = cv2.GaussianBlur(pf[None], (0, 0), 0.6, borderType=cv2.BORDER_REPLICATE)[0]
    pf = pf - cv2.GaussianBlur(pf[None], (0, 0), hp / binw, borderType=cv2.BORDER_REPLICATE)[0]
    ring = np.interp(r_img, cen, pf)
    fade = np.clip((hi + 1.0 - r_img) / 2.0, 0, 1)
    if taper > 0:
        fade = fade * np.clip((hi - r_img) / taper, 0, 1)
    ring = ring * fade
    return ring.astype(np.float32)


# ---------------------------------------------------------------- 玉ボケ 1 個の解析
def prep_ball(img, d, nbrs, P, nm, field, clipm=None, loose=False, NF=None, own=None, lenient=False):
    """loose: 重なった玉ボケ（外形は段差の位置、弧の支持の門、広域探索なし）。NF: 他の玉ボケのモデル M0 の和（引いてから解析）。
    lenient（旧 flat7、add_independent 用）: 縁が明るい輪型でも、縁の帯が太く外形が柔らかく弧の支持があれば通す（donut）。"""
    H, W = img.shape[:2]
    cx, cy, R = d.cx, d.cy, d.radius
    ext = R + P.bg_gap + P.bg_w + 2
    x0, x1 = int(math.floor(cx - ext)), int(math.ceil(cx + ext) + 1)
    y0, y1 = int(math.floor(cy - ext)), int(math.ceil(cy + ext) + 1)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return dict(skip='edge')
    sub = img[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xs - cx, ys - cy
    dist = np.hypot(dx, dy)
    other = np.zeros(dist.shape, bool)
    clipw = None
    if clipm is not None and clipm[y0:y1, x0:x1].any():
        clipw = cv2.dilate(clipm[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for (nx, ny, nr) in nbrs:
        if math.hypot(nx - cx, ny - cy) < R + nr + P.bg_gap + P.bg_w + 4:
            other |= np.hypot(xs - nx, ys - ny) < nr + 3.0
    ann = (dist > R + P.bg_gap) & (dist < R + P.bg_gap + P.bg_w) & ~other
    if ann.sum() < 40:
        return dict(skip='ann')
    Ysub = (sub @ LUMA).astype(np.float32)
    neg = None
    if NF is not None and not (NF[y0:y1, x0:x1] - (own['M0'] if own is not None else 0)).any():
        NF = None                                          # 周りに他のモデルが無ければ、マスクだけの経路
    if NF is not None:
        # 加算モデル: 他の玉ボケのモデル（M0）を引いてから、この玉ボケを解析する（重なりの中も使える）
        neg = NF[y0:y1, x0:x1].copy()
        if own is not None:
            neg -= own['M0']
        Yeff = Ysub - neg
        bgY = float(np.median(Yeff[ann]))
    else:
        bg = np.array([np.median(sub[..., c][ann]) for c in range(3)], np.float32)
        Yeff = Ysub; bgY = float(bg @ LUMA)
    Yb = Yeff - bgY
    core = (dist < 0.6 * R) & ~other
    if core.sum() < 30 and loose:
        core = (dist < 0.8 * R) & ~other
    if core.sum() < 30 and loose:
        core = (dist < 1.0 * R) & ~other
    if core.sum() < 30:
        return dict(skip='hidden')
    L0 = float(np.median(Yb[core]))
    if L0 <= 1e-5:
        return dict(skip='lvl')
    c5, okf, orms = (_r50_fit_ridge if loose else _r50_fit)(Yb, other, cx - x0, cy - y0, R, L0, P.nt)
    if c5 is None:
        return dict(skip='outline')
    ang = np.arctan2(dy, dx)
    r50 = c5[0] + c5[1] * np.cos(ang) + c5[2] * np.sin(ang) + c5[3] * np.cos(2 * ang) + c5[4] * np.sin(2 * ang)
    if not (P.out_a0[0] < c5[0] / R < P.out_a0[1]) or np.hypot(c5[1], c5[2]) > P.out_m1 * R or np.hypot(c5[3], c5[4]) > P.out_m2 * R or orms > (0.18 if loose else P.out_rms):
        return dict(skip='outline')
    s = dist / np.maximum(r50, 1.0)
    a0 = float(c5[0])
    ds = 0.5 / a0
    nb = int(1.5 / ds) + 1
    sb = (np.arange(nb) + 0.5) * ds
    idx = np.minimum((s / ds).astype(int), nb - 1)
    val = ~other & (s < 1.5)
    order = np.lexsort((Yb[val], idx[val])); iv = idx[val][order]; yv = Yb[val][order]      # ビンごとに昇順に並べて、中央値を添字で取る
    cuts = np.searchsorted(iv, np.arange(nb + 1))
    cnt = cuts[1:] - cuts[:-1]
    lo_i = np.minimum(cuts[:-1] + np.maximum(cnt - 1, 0) // 2, max(len(yv) - 1, 0)); hi_i = np.minimum(cuts[:-1] + cnt // 2, max(len(yv) - 1, 0))
    p = np.where(cnt > 0, 0.5 * (yv[lo_i] + yv[hi_i]), np.nan) if len(yv) else np.full(nb, np.nan)
    good = ~np.isnan(p)
    p = np.interp(sb, sb[good], p[good]).astype(np.float32)
    p = cv2.GaussianBlur(p[None], (0, 0), 1.0 / 0.5, borderType=cv2.BORDER_REPLICATE)[0]
    L = float(np.median(p[sb < 0.6]))
    above = np.nonzero((p >= L) & (sb > 0.5) & (sb < 1.1))[0]
    kc = (above[-1] + 1) if above.size else int(np.argmax((sb > 0.5) & (p < 0.97 * L)))
    s_c = float(sb[min(kc, nb - 1)])
    outer = np.nonzero((sb > s_c) & (p < 0.2 * L))[0]; inner8 = np.nonzero((sb >= s_c) & (p < 0.8 * L))[0]
    edge_w = float((sb[outer[0]] - sb[inner8[0]]) * a0) if outer.size and inner8.size else 0.0
    if edge_w < 1.2:
        return dict(skip='edge_w')
    rimv = float(p[(sb > 0.5) & (sb <= s_c)].max() / L) if ((sb > 0.5) & (sb <= s_c)).any() else 1.0
    donut = rimv > P.rim_max                        # 縁だけ明るく内部が暗い = 丸い字形・リングなどピントの合った構造
    if donut and not lenient:
        return dict(skip='rim')
    if donut:                                       # lenient: 「玉ボケらしさ」で通す（縁の帯の半値幅が太い・外形の落ち方が柔らかい・下で弧の支持）
        pk_ = float(p[(sb > 0.5) & (sb <= s_c)].max()) if ((sb > 0.5) & (sb <= s_c)).any() else L
        rim_w = float(((p > L + 0.5 * (pk_ - L)) & (sb > 0.5) & (sb <= s_c + 0.05)).sum() * ds * a0)
        if not (rim_w >= max(P.rim_w_min, 0.1 * R) and (edge_w >= P.rim_edge_min or (R >= P.rim_big_R and edge_w >= 1.4)) and rimv <= P.rim_max_hi):
            return dict(skip='rim')
    # 傾き平面（rel = Yb / p - 1 の低次）
    msk = (s < 0.8) & ~other
    rel0 = Yb[msk] / np.maximum(np.interp(s[msk], sb, p), 1e-6) - 1
    G = np.stack([dx[msk] / a0, dy[msk] / a0, np.ones(msk.sum(), np.float32)], 1)
    wv = np.ones(len(rel0))
    for _ in range(3):
        ab, *_ = np.linalg.lstsq(G * wv[:, None], rel0 * wv, rcond=None)
        rs = rel0 - G @ ab; sd = 1.4826 * np.median(np.abs(rs)) + 1e-4
        wv = 1 / (1 + (rs / (2 * sd)) ** 2)
    plane = np.clip(P.shade_strength * (ab[0] * dx + ab[1] * dy) / a0, -0.5, 0.5)
    M0 = np.interp(s, sb, p).astype(np.float32) * (1 + plane)
    rel = Yb / np.maximum(M0, 1e-6 * max(L, 1e-6)) - 1
    rel = np.clip(rel, -1.5, 1.5)
    # 年輪探索用の有効画素（外形の内側, 縁から 4% 離す）
    vm = (s < 0.93) & ~other & (M0 > 0.35 * L)
    if neg is not None:
        vm &= M0 > 0.75 * (M0 + np.maximum(neg, 0))             # 自分が支配的な所だけで年輪を探す（他の玉ボケの年輪を拾わない）
    iy_, ix_ = np.nonzero(vm)
    xv = ix_.astype(np.float32); yv = iy_.astype(np.float32)
    rv = cv2.GaussianBlur(rel, (0, 0), 0.8)[vm]
    fx, fy, h = field
    ux, uy = fx / max(h, 1e-6), fy / max(h, 1e-6)
    # 外形の弧の支持: 各方向で外形 r50(θ) をまたぐ段差（内 - 外）が、モデルの縁の高さ E の何割あるか（他の玉ボケのモデルは引いてある）
    nA = 72; thA = np.arange(nA) * (2 * np.pi / nA)
    r50A = c5[0] + c5[1] * np.cos(thA) + c5[2] * np.sin(thA) + c5[3] * np.cos(2 * thA) + c5[4] * np.sin(2 * thA)
    Yg1 = cv2.GaussianBlur(Yb, (0, 0), 1.0)
    smp = lambda rr: cv2.remap(Yg1, (cx - x0 + rr * np.cos(thA)).astype(np.float32)[None], (cy - y0 + rr * np.sin(thA)).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
    Sa = smp(r50A - 2.0) - smp(r50A + 2.0)
    Sa = np.median(np.stack([np.roll(Sa, -1), Sa, np.roll(Sa, 1)]), 0)
    Eh = max(float(np.max(p[(sb > 0.7) & (sb < 1.0)]) - np.mean(p[(sb > 1.15) & (sb < 1.3)])), 1e-6) if ((sb > 1.15) & (sb < 1.3)).any() else L
    Eh = max(Eh, 0.5 * L)
    Aq = np.clip((Sa / Eh - 0.25) / 0.35, 0, 1); Aq = Aq * Aq * (3 - 2 * Aq)
    Aq = cv2.GaussianBlur(np.tile(Aq, 3)[None].astype(np.float32), (0, 0), 2.0)[0][nA:2 * nA]
    arc_frac = float(Aq.mean())
    if loose and arc_frac < P.arc_min:
        return dict(skip='arc')
    if donut and arc_frac < P.rim_arc_min:
        return dict(skip='rim')
    st = dict(arcA=Aq, x0=x0, x1=x1, y0=y0, y1=y1, sub=sub, Ysub=Ysub, Yb=Yb, dx=dx, dy=dy, s=s, other=other, core=core, sb=sb, p=p, L=L, s_c=s_c, a0=a0,
              edge_w=edge_w, c5=c5, M0=M0, plane=plane, rel=rel, vm=vm, xv=xv, yv=yv, rv=rv, h=h, ux=ux, uy=uy,
              ctr=(cx - x0, cy - y0), R=R, clipw=clipw, neg=neg, donut=donut)
    if loose:
        st['wide'] = (0.0, 0.0, 0.0)
    else:                                                   # 広域探索（校正用）: 中心から像高方向を軸に
        wx, wy, ws = _search_center(xv, yv, rv, cx - x0, cy - y0, R, P.wide_r, 0.11)
        st['wide'] = (wx - (cx - x0), wy - (cy - y0), ws)
    return st


def calibrate_k(sts, P):
    """各玉ボケの広域探索の結果（外向き成分 u_out）を像高 h に対して頑健に直線当てはめ。戻り (k0, k1), 採用数, rms。8 個未満なら既定値。"""
    rows = []
    for st in sts:
        wx, wy, sc = st['wide']
        uo = (wx * st['ux'] + wy * st['uy']) / st['R']; ut = (-wx * st['uy'] + wy * st['ux']) / st['R']
        if sc > 0.30 and abs(ut) < 0.2 and uo > 0.03:
            rows.append((st['h'], uo))
    if len(rows) < 8:
        return P.pip_k, len(rows), 9.0
    A = np.array(rows); G = np.stack([A[:, 0], np.ones(len(A))], 1)
    w = np.ones(len(A))
    for _ in range(6):
        c, *_ = np.linalg.lstsq(G * w[:, None], A[:, 1] * w, rcond=None)
        r = A[:, 1] - G @ c; sd = 1.4826 * np.median(np.abs(r)) + 0.01
        w = 1 / (1 + (r / (2 * sd)) ** 2)
    rms = float(np.sqrt(np.sum(w * r ** 2) / w.sum()))
    return (float(c[0]), float(c[1])), len(rows), rms


def _smooth(x):
    c = np.clip(x, 0, 1)
    return c * c * (3 - 2 * c)


def _soft(mask_bad, sg=1.5):
    n_ = (~mask_bad).astype(np.float32)
    return np.clip(cv2.GaussianBlur(cv2.erode(n_, np.ones((3, 3), np.uint8)), (0, 0), sg), 0, 1) ** 2 if mask_bad.any() else n_


def finish_ball(out, st, P, nm, pipk, trust_wide=False, phase=2, RFneg=None, NF2=None, lenient=False):
    """phase=1: 年輪（ring）だけを求めて st['rc'] に残す。phase=2: 補正を out に書き込む。戻り dict（補正の情報）か dict(skip=)"""
    x0, x1, y0, y1 = st['x0'], st['x1'], st['y0'], st['y1']
    sub, Ysub, Yb, dx, dy, s, other, core = st['sub'], st['Ysub'], st['Yb'], st['dx'], st['dy'], st['s'], st['other'], st['core']
    sb, p, L, s_c, a0, M0, R = st['sb'], st['p'], st['L'], st['s_c'], st['a0'], st['M0'], st['R']
    cxl, cyl = st['ctr']
    g = np.clip((sb - P.rim_in[0]) / (P.rim_in[1] - P.rim_in[0]), 0, 1); g = g * g * (3 - 2 * g)
    pt = np.where(sb < s_c, L + (1 - P.rim_strength) * g * (p - L), p).astype(np.float32)
    loose = not st.get('clean', True)
    if loose:
        wf = P.loose_taper
        wgs = lambda x: 1 - _smooth((x - (s_c - wf)) / (wf + P.fade_px / a0))     # 台の端の手前から、なめらかに 0 へ（円形の打ち切りを作らない）
        ptf = L + (1 - P.rim_strength) * g * (p - L)
        pt = (p - (p - ptf) * wgs(sb)).astype(np.float32)
    plane = st['plane']
    M = np.interp(s, sb, pt).astype(np.float32) * (1 + plane)
    if 'rc' in st:
        xe, ye, expl, ring, wpip = st['rc']
    else:
        # --- 偏心中心の探索と動径波
        e = pipk[0] * st['h'] + pipk[1]
        px, py = cxl + e * R * st['ux'], cyl + e * R * st['uy']
        wx, wy, wsc = st['wide']
        if trust_wide and wsc >= P.wide_trust:                      # 広域探索で年輪がはっきり見つかった玉ボケは、その中心を出発点にする（校正が外れたレンズでも崩れない）
            px, py = cxl + wx, cyl + wy
        xe, ye, expl = _search_center(st['xv'], st['yv'], st['rv'], px, py, R, P.search_r, 0.06, P.ring_pen, (px, py))
        xe, ye, expl = _refine_center(st['xv'], st['yv'], st['rv'], xe, ye, R)
        ring = np.zeros_like(Yb)
        if expl >= P.ring_min_expl and R >= P.ring_min_R:
            yy, xx = np.mgrid[0:Yb.shape[0], 0:Yb.shape[1]].astype(np.float32)
            r_e = np.hypot(xx - xe, yy - ye)
            ring = _ring_profile(r_e, st['rel'], st['vm'] & (r_e > P.pip_rad + 1.0), 0.0 if (st['clean'] and st.get('neg') is None) else 6.0)
            ring = ring * np.clip((r_e - 3.0) / 3.0, 0, 1)      # 中心付近の外挿を持ち込まない（暗い点の原因）
        # --- 核の再探索: 年輪を引いた残りの小さな点を、中心を詰めながら小半径の動径波として消す
        wpip = None
        if R >= P.ring_min_R:
            rel2 = np.clip(Yb / np.maximum(M0 * (1 + ring), 1e-6 * L) - 1, -1.5, 1.5)
            yy, xx = np.mgrid[0:Yb.shape[0], 0:Yb.shape[1]].astype(np.float32)
            sm2 = cv2.GaussianBlur(rel2, (0, 0), 1.0)
            zone = (np.hypot(xx - xe, yy - ye) < P.pip_zone * R) & (s < 0.9) & ~other
            if zone.any():
                pk = np.where(zone, sm2, -9); py_, px_ = np.unravel_index(np.argmax(pk), pk.shape)
                nz = 0.75 * math.sqrt(nm[0] + nm[1] * L) / L
                if pk[py_, px_] > P.pip_k_sig * nz + 0.03:
                    best = (-1, px_, py_)
                    for iy in np.arange(-2, 2.01, 0.5):
                        for ix in np.arange(-2, 2.01, 0.5):
                            rr_ = np.hypot(xx - (px_ + ix), yy - (py_ + iy)); m_ = (rr_ < P.pip_rad) & ~other
                            kk = (rr_[m_] / 0.5).astype(int); n = np.bincount(kk); sm_ = np.bincount(kk, rel2[m_])
                            sc = float(np.sum(np.where(n > 2, sm_ * sm_ / np.maximum(n, 1), 0)))
                            if sc > best[0]: best = (sc, px_ + ix, py_ + iy)
                    _, qx, qy = best
                    rr_ = np.hypot(xx - qx, yy - qy)
                    wpip = np.clip((P.pip_rad + 1.5 - rr_) / 1.5, 0, 1).astype(np.float32)
        st['rc'] = (xe, ye, expl, ring, wpip)
    if phase == 1:
        return dict(ring=ring)
    Mr = M0 * (1 + ring)
    Dres = (Yb - Mr).astype(np.float32)
    if RFneg is not None:
        Dres = Dres - RFneg                                    # 他の玉ボケの年輪はその玉ボケの側で消すので、残差に入れない（二重補正を避ける）
    if NF2 is not None:
        Dres = Dres * (M0 * M0 / np.maximum(NF2, 1e-12))       # 残差は各玉ボケの寄与の二乗の割合で分ける（境界でなめらか、合計は 1）
    Ytot = np.maximum(cv2.GaussianBlur(Ysub, (0, 0), P.sg_t), 1e-4)
    # --- ディテール保護: 説明できない細かい構造のみ
    hf = Dres - cv2.GaussianBlur(Dres, (0, 0), P.prot_sigma)
    sig_nm = 0.75 * np.sqrt(nm[0] + nm[1] * Ytot)                      # 画像全体の雑音モデル（構造の多い画像では過大になる）
    hc = hf[core]; sig_loc = 1.4826 * float(np.median(np.abs(hc - np.median(hc))))   # 玉ボケ内部の高域の MAD（構造が疎なら粒状そのもの）
    thr = np.maximum(np.minimum(P.prot_k * np.minimum(sig_nm, sig_loc), P.prot_cap * L), P.prot_frac * L)
    wedge = 1 - np.clip((s - s_c) * a0 / P.fade_px, 0, 1); wedge = wedge * wedge * (3 - 2 * wedge)
    warc = 1.0
    if loose:
        wedge = wgs(s).astype(np.float32)
        # 外形の弧を入力が支持していない方向では、外側に向けて補正を 0 に落とす
        angp = np.arctan2(dy, dx) % (2 * np.pi); nA = len(st['arcA'])
        Ath = np.interp(angp, np.append(np.arange(nA) * (2 * np.pi / nA), 2 * np.pi), np.append(st['arcA'], st['arcA'][0]))
        warc = (1 - (1 - Ath) * _smooth((s - 0.45) / 0.5)).astype(np.float32); wedge = wedge * warc
    prot = (np.abs(hf) > thr) & (s < s_c + P.fade_px / a0)
    if prot.any():
        # 小さな孤立点（暗い点・明るい点）は保護しない。保護すると平らになった内部に穴として残る。ピントの合った像の線・文字は連結して大きい。
        n_, lab, stt, _ = cv2.connectedComponentsWithStats(prot.astype(np.uint8), connectivity=8)
        big = np.zeros(n_, bool); big[1:] = stt[1:, cv2.CC_STAT_AREA] >= P.prot_min_area
        prot = big[lab]
    prot_frac = float(prot[core].mean())
    if prot_frac > P.max_prot_frac:
        return dict(skip='detail')
    k = 2 * P.prot_dilate + 1
    protf = cv2.GaussianBlur(cv2.dilate(prot.astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32), (0, 0), 1.0)
    wprot = 1 - np.clip(protf * 1.5, 0, 1)
    clipb = st['clipw'] if st['clipw'] is not None else np.zeros_like(other)
    nono_m = _soft(clipb, 1.5 if st.get('clean', True) else 4.0)                                  # モデル由来の量: 飽和の近くだけ避ける。重なりの中でも光は加算なので効かせる
    other = other | clipb                                  # 飽和した画素の近くは触らない（チャンネルが張り付いていて色比が保てない）
    nono = _soft(other)                                    # 残差: 他の玉ボケが混ざる所は避ける
    Dres = Dres * (~other)
    if not st.get('clean', True) and st.get('neg') is None and other.any():
        # 重なった玉ボケ（モデルにできなかった隣がある）: 残差の低周波（他の玉ボケの光・かすみ）は隣の玉ボケにも続いているので触らない。粒状・ムラの帯域だけ補正する
        wide = cv2.dilate(other.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
        nono = _soft(wide)
        w_ok = (~wide).astype(np.float32)
        low = cv2.GaussianBlur(Dres * w_ok, (0, 0), P.lp_sigma) / np.maximum(cv2.GaussianBlur(w_ok, (0, 0), P.lp_sigma), 1e-3)
        Dres = (Dres - low) * w_ok
    # --- 補正量
    C_ring = (M0 * ring) * wedge * nono_m                       # 画素単位（平滑化しない）
    C_rim = (M0 - M) * (warc if loose else wedge) * nono_m      # 縁を弱める（決定的な滑らかな量）
    C_res = cv2.GaussianBlur(Dres, (0, 0), P.sg_t) * cv2.GaussianBlur(wedge * wprot * nono, (0, 0), 0.7)
    if wpip is not None:
        wl = wpip * wedge * nono
        C_res = C_res * (1 - wl) + wl * cv2.GaussianBlur(Dres, (0, 0), P.pip_sg)
    C = C_ring + C_rim + C_res
    t = C / Ytot
    t_rms = float(np.sqrt(np.mean(t[core] ** 2)))
    if t_rms > P.trms_max:
        if not lenient:
            return dict(skip='trms')
        t_res = float(np.sqrt(np.mean((C_res / Ytot)[core] ** 2)))          # lenient: 説明されない残り（年輪・核・縁のモデルで説明できない構造）だけで判定する
        if t_res > P.trms_res or t_rms > P.trms_expl:
            return dict(skip='trms')
    f = np.clip(t, -P.fmax, P.fmax)
    if st['donut']:                                             # 内部が暗い輪型の玉ボケ: 縁から引いた光は、その玉ボケの内部へ一様に（相対量で）戻す
        wint = (wedge * nono)
        net = float((f * Ysub).sum()); tot = float((Ysub * wint).sum())
        f = f - net / max(tot, 1e-9) * wint * (s < s_c)
    out[y0:y1, x0:x1] -= f[..., None] * sub
    return dict(f=f.astype(np.float32), box=(y0, y1, x0, x1), c5=st['c5'], ce=(xe - cxl, ye - cyl))


# ---------------------------------------------------------------- 仕上げの門: 入力に無い円形の縁
_RHOS = (1.2, 1.1, 1.05, 1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)


def _new_edge(Yi, Yo, b, nw=8, rel_thr=0.01, ksig=3.0, wS=1.5, wG=2.5, ratio=3.0):
    """モデル外形 r50(θ) の同心円 (rho * r50) 上で、90 度幅の窓（8 窓）ごとに段差 S = Y(r-1.5) - Y(r+1.5)、稜線 G = 2Y(r) - Y(r-2.5) - Y(r+2.5) の窓内中央値を測り、
    出力の値が入力側（外形の位置ずれ・年輪の偏心を許して ±tol px の最大）の ratio 倍を超える分を Yloc（玉ボケ内部の入力の中央値）で割ったものを new とする。
    見える（True）: new > max(1% Yloc, 3 * 窓中央値の雑音)。画像の端で窓が取れない時は None。"""
    H, W = Yi.shape
    cx, cy, R, c5 = b['cx'], b['cy'], b['R'], b['c5']
    tol = max(3.0, math.hypot(*b['ce']) + 1.0)
    ext = int(1.3 * R + 10)
    x0, y0 = int(cx) - ext, int(cy) - ext
    if x0 < 0 or y0 < 0 or x0 + 2 * ext + 1 > W or y0 + 2 * ext + 1 > H:
        return None
    sl = (slice(y0, y0 + 2 * ext + 1), slice(x0, x0 + 2 * ext + 1))
    a = Yi[sl]; o = Yo[sl]
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    inn = np.hypot(xx - (cx - x0), yy - (cy - y0)) < 0.9 * R
    Yloc = max(float(np.median(a[inn])), 1e-5)
    hp = a - cv2.GaussianBlur(a, (0, 0), 1.2)
    sig = 1.4826 * float(np.median(np.abs(hp[inn] - np.median(hp[inn])))) * 1.25
    nth = max(96, int(2 * math.pi * R))
    th = (np.arange(nth) + 0.5) * (2 * np.pi / nth)
    r50 = c5[0] + c5[1] * np.cos(th) + c5[2] * np.sin(th) + c5[3] * np.cos(2 * th) + c5[4] * np.sin(2 * th)
    cen = np.arange(nw) * (2 * np.pi / nw)
    win = [np.nonzero(np.abs(((th - c + np.pi) % (2 * np.pi)) - np.pi) < np.pi / 4)[0] for c in cen]
    n_eff = len(win[0]) / 2.0
    noise_w = ksig * sig * math.sqrt(2) / math.sqrt(max(n_eff, 1)) / Yloc
    # 窓の中央値はまとめて取る（窓の長さごとに (n, 窓数, 長さ) へ並べ、最後の軸で np.median。1 窓ずつと同じ値）
    grp = {}
    for j, w in enumerate(win):
        grp.setdefault(len(w), []).append(j)
    grp = [(js, np.stack([win[j] for j in js])) for js in grp.values()]
    def wmed(X):                                        # X (n, nth) → (n, nw)
        r = np.empty((X.shape[0], nw), X.dtype)
        for js, ix in grp:
            r[:, js] = _med_rows(X, ix) if X.dtype == np.float32 else np.median(X[:, ix], axis=-1)
        return r
    cth, sth = np.cos(th), np.sin(th)
    def meas(A, rcs):                                   # rcs: 半径の並び → 段差・稜線の窓中央値、各 (len(rcs), nw)
        # 半径ごとの 5 本の円（q±wS、q、q±wG）を 1 回の remap に並べる（画素ごとの計算なので 1 本ずつと同じ値）
        rows = [rr for q in rcs for rr in (q - wS, q + wS, q, q - wG, q + wG)]
        P = cv2.remap(A, np.stack([(cx - x0 + rr * cth).astype(np.float32) for rr in rows]), np.stack([(cy - y0 + rr * sth).astype(np.float32) for rr in rows]),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(rcs), 5, -1)
        return wmed(P[:, 0] - P[:, 1]), wmed(2 * P[:, 2] - P[:, 3] - P[:, 4])
    best = 0.0
    for rho in _RHOS:
        rc = rho * r50
        mo = meas(o, [rc])
        mi = meas(a, [rc + d for d in np.linspace(-tol, tol, 2 * int(math.ceil(tol / 1.5)) + 1)])
        for k in (0, 1):
            ref = np.max(np.abs(mi[k]), 0)
            new = np.where(np.abs(mo[k][0]) > ratio * ref, np.maximum(0, np.abs(mo[k][0]) - ref), 0) / Yloc
            j = int(np.argmax(new))
            if new[j] > best:
                best = float(new[j])
    return best > max(rel_thr, noise_w)


@njit(cache=True)
def _med_rows(X, ix):
    """X (n, m) float32、ix (g, L) の添字 → (n, g) の np.median(X[:, ix], axis=-1) と同じ値（並べて真ん中、偶数は float32 の (a + b) / 2、NaN があれば NaN）"""
    n = X.shape[0]; g, L = ix.shape; out = np.empty((n, g), np.float32); buf = np.empty(L, np.float32)
    for i in range(n):
        for j in range(g):
            nan = False
            for l in range(L):
                v = X[i, ix[j, l]]; buf[l] = v
                if np.isnan(v): nan = True
            if nan:
                out[i, j] = np.nan; continue
            buf.sort()
            if L % 2 == 1:
                out[i, j] = buf[L // 2]
            else:
                out[i, j] = (buf[L // 2 - 1] + buf[L // 2]) / np.float32(2.0)
    return out


# ---------------------------------------------------------------- 画像全体
def stage1(img, discs, P, extra=()):
    """discs: 既存の検出（孤立なら flat2 と同じ扱い）。extra: overlap.find_overlapped の追加分。P: config.FlatParams。
    戻り (out, done[(d, info)], skips[(d, 理由)], info(pipk, ncal, crms, trust))。trust: 中心の校正が当てにならない（広域探索を出発点にする）。"""
    H, W = img.shape[:2]; hn = math.hypot(W / 2, H / 2)
    nm = noise_model((img @ LUMA).astype(np.float32))
    out = img.copy()
    clipm = clip_mask(img)
    skips = []
    if not discs:
        return out, [], skips, dict(pipk=P.pip_k, ncal=0, crms=9.0, trust=True)
    alld = list(discs) + list(extra)
    cxy0 = np.array([[d.cx, d.cy] for d in discs]); tree0 = cKDTree(cxy0)
    cxy = np.array([[d.cx, d.cy] for d in alld])
    ids_v = np.array([i for i, d in enumerate(alld) if i >= len(discs) or not d.reasons], np.intp)   # 近傍として使う（理由付きで落ちた検出は、合体した円などで当てにならない）
    tree_v = cKDTree(cxy[ids_v])
    near = lambda p, r: [int(ids_v[k]) for k in tree_v.query_ball_point(p, r)]
    fld = lambda d: ((d.cx - W / 2) / hn, (d.cy - H / 2) / hn)
    models = {}; fail = {}
    NF = np.zeros((H, W), np.float32)
    def put(st, sign):
        NF[st['y0']:st['y1'], st['x0']:st['x1']] += sign * st['M0']
    clean = {}
    for i, d in enumerate(alld):
        isorig = i < len(discs)
        cl_ = isorig and not d.reasons and d.overlap_frac < 0.35
        clean[i] = cl_
        if isorig and d.reasons:                                # 既存の判定で落ちたもの（重なり含む）は、overlap.find_overlapped が改めて拾う
            continue
        if cl_:                                                # 孤立: 近傍も既存の検出だけ
            nb = [(discs[j].cx, discs[j].cy, discs[j].radius) for j in tree0.query_ball_point(cxy0[i], 3 * d.radius + 60) if j != i]
        else:
            nb = [(alld[j].cx, alld[j].cy, alld[j].radius) for j in near(cxy[i], 3 * d.radius + 60) if j != i]
        fx, fy = fld(d)
        st = prep_ball(img, d, nb, P, nm, (fx, fy, math.hypot(fx, fy)), clipm, loose=not cl_)
        if 'skip' in st:
            fail[i] = st['skip']
        else:
            st['clean'] = cl_; models[i] = st; put(st, 1)
    pipk, ncal, crms = calibrate_k([s for i, s in models.items() if s['clean']], P)
    trust = ncal < 30 or crms > 0.15 or not (0.0 < pipk[0] < 1.2 and 0.0 <= pipk[1] < 0.5)
    # 2. 他の玉ボケのモデルを引いて再解析（孤立のものも含める。検出漏れの隣のモデルを引いて推定し直す）
    loose_ids = [i for i in range(len(alld)) if not (i < len(discs) and alld[i].reasons)]
    for it in range(P.refine_passes):
        for i in loose_ids:
            d = alld[i]
            nb = [(alld[j].cx, alld[j].cy, alld[j].radius) for j in near(cxy[i], 3 * d.radius + 60) if j != i and j not in models]
            fx, fy = fld(d); own = models.get(i)
            st = prep_ball(img, d, nb, P, nm, (fx, fy, math.hypot(fx, fy)), clipm, loose=not clean[i], NF=NF, own=own)
            if 'skip' in st and clean[i] and own is not None:
                continue                                       # 孤立の玉ボケは、引き算後に推定できなくても前の結果を残す
            if own is not None:
                put(own, -1); del models[i]
            if 'skip' in st:
                fail[i] = st['skip']
            else:
                fail.pop(i, None); st['clean'] = clean[i]; models[i] = st; put(st, 1)
    # 3. 年輪（各玉ボケの座標系）-> 全メンバーの年輪と寄与で残差を分けて補正
    RF = np.zeros((H, W), np.float32); NF2 = np.zeros((H, W), np.float32)
    for i, st in models.items():
        r1 = finish_ball(out, st, P, nm, pipk, trust_wide=trust, phase=1)
        st['ringM'] = st['M0'] * r1['ring']
        sl_ = (slice(st['y0'], st['y1']), slice(st['x0'], st['x1']))
        RF[sl_] += st['ringM']; NF2[sl_] += st['M0'] ** 2
    done = []
    for i, st in models.items():
        sl_ = (slice(st['y0'], st['y1']), slice(st['x0'], st['x1']))
        if st['clean'] and st.get('neg') is None:
            info = finish_ball(out, st, P, nm, pipk, trust_wide=trust)
        else:
            info = finish_ball(out, st, P, nm, pipk, trust_wide=trust, RFneg=RF[sl_] - st['ringM'], NF2=NF2[sl_])
        if 'skip' in info:
            fail[i] = info['skip']
        else:
            done.append((alld[i], info))
    # 4. 仕上げの門: 入力に無い円形の縁が見える玉ボケは補正を半分ずつ弱め、直らなければ外す
    if done:
        Yi_ = (img @ LUMA).astype(np.float32); Yo_ = (out @ LUMA).astype(np.float32)
        alpha = [1.0] * len(done)
        def _bl(k):
            d_, i_ = done[k]; return dict(cx=d_.cx, cy=d_.cy, R=d_.radius, c5=i_['c5'], ce=i_['ce'])
        todo = list(range(len(done)))
        for it in range(P.gate_iter + 1):
            bad = []
            for k in todo:
                if alpha[k] <= 0: continue
                if _new_edge(Yi_, Yo_, _bl(k)): bad.append(k)
            if it == P.gate_iter or not bad:
                break
            for k in bad:
                a_new = alpha[k] * 0.5 if it < P.gate_iter - 1 else 0.0
                y0_, y1_, x0_, x1_ = done[k][1]['box']
                out[y0_:y1_, x0_:x1_] += ((alpha[k] - a_new) * done[k][1]['f'])[..., None] * img[y0_:y1_, x0_:x1_]
                Yo_[y0_:y1_, x0_:x1_] = out[y0_:y1_, x0_:x1_] @ LUMA
                alpha[k] = a_new
            todo = bad
        skips.extend((done[k][0], 'gate') for k in range(len(done)) if alpha[k] <= 0)
        done = [(d_, i_) for (d_, i_), a_ in zip(done, alpha) if a_ > 0]
    for i, w in fail.items():
        if i not in models or w in ('trms', 'detail'):
            skips.append((alld[i], w))
    return out, done, skips, dict(pipk=pipk, ncal=ncal, crms=crms, trust=trust)


def _edge_amount(Y, base, mask):
    """mask の中の縁の量: 輝度の勾配（その場の明るさ base に対する割合）の二乗平均の平方根。"""
    g = cv2.GaussianBlur(Y, (0, 0), 1.0)
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / base
    return float(np.sqrt((e[mask] ** 2).mean()))


def add_independent(f3, targets, allballs, pipk, trust, P, arc_min_weak):
    """targets の玉ボケだけを、f3（段階 1 の出力）に対して独立に補正する（NF なし・他の補正済み玉ボケに影響しない・新規同士の相互参照もしない）。
    弱い玉ボケ（d.weak）は検出で support / cons / srough を課しているので、弧の門だけ arc_min_weak に緩める。戻り (out8, done[(d, info)])"""
    if not targets or not allballs:
        return f3.copy(), []
    H, W = f3.shape[:2]; hn = math.hypot(W / 2, H / 2)
    nm = noise_model((f3 @ LUMA).astype(np.float32)); clipm = clip_mask(f3)
    tr = cKDTree(np.array([[a.cx, a.cy] for a in allballs]))
    Pw = dataclasses.replace(P, arc_min=arc_min_weak)
    out8 = f3.copy(); done = []
    for d in targets:
        nb = [(allballs[j].cx, allballs[j].cy, allballs[j].radius) for j in tr.query_ball_point([d.cx, d.cy], 3 * d.radius + 60) if allballs[j] is not d]
        fx, fy = (d.cx - W / 2) / hn, (d.cy - H / 2) / hn
        clean = (not getattr(d, 'new', False)) and (not d.reasons) and d.overlap_frac < 0.35
        st = prep_ball(f3, d, nb, Pw if getattr(d, 'weak', False) else P, nm, (fx, fy, math.hypot(fx, fy)), clipm, loose=not clean, lenient=True)
        if 'skip' in st: continue
        st['clean'] = clean
        box = (slice(st['y0'], st['y1']), slice(st['x0'], st['x1'])); before = out8[box].copy()
        info = finish_ball(out8, st, P, nm, pipk, trust_wide=trust, lenient=True)
        if 'skip' in info: continue
        # 検証: 隣の玉にほとんど隠れた玉では、見えている所だけが大きく動いて、三日月やかけらの形の新しい縁ができる。縁が増えたら補正しない
        Yb = (before @ LUMA).astype(np.float32); base = np.maximum(cv2.GaussianBlur(Yb, (0, 0), 3.0), 1e-4)
        yy, xx = np.mgrid[box]; near = np.hypot(xx - d.cx, yy - d.cy) < 1.15 * d.radius
        if _edge_amount((out8[box] @ LUMA).astype(np.float32), base, near) > P.edge_gain_max * _edge_amount(Yb, base, near):
            out8[box] = before; continue
        done.append((d, info))
    return out8, done
