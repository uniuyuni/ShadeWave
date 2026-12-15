"""輪型玉ボケ（内部が背景並みで、縁の尾根と年輪の線だけが見える）の検出と補正。
検出（旧 flat10.ring_detect）: 尾根の Hough（尾根半径 15-24px）＋円周上の尾根の支持＋周囲の粗さ＋髪・幹の除外（細かい粗さ・勾配の一方向性）。
補正（旧 flat16h.ring_correct2、評議会 2 の Opus 案 hpS）: 極座標で各方位の動径プロファイル（傾き平面を除く）を「内部から外へ単調に落ちる」形に
  等張回帰で射影した差の、動径方向の高域（入力の同心高域で上下を抑える）を引く。支え（1.0R から 0.2R 幅）の端で 0。
  偏心した年輪（ball_texture）と核（pip）も引き、円盤内の光量を保存し、引いた後に尾根・谷が減らなければ補正しない。"""
import math
import numpy as np, cv2
from scipy.optimize import isotonic_regression
from scipy.spatial import cKDTree
from .util import Yf, ss, ridge_maps, ridge_norm
from .flatten import _search_center, _refine_center
from . import gates


# ---------------------------------------------------------------- 検出
def _ridge_hough(img, rlo, rhi, pk_thr, ds=2, sg=1.5, cap=2.5, thr_n=0.8, rstep=0.5):
    s, th, Y = ridge_maps(img, sg, ds); Hs, Ws = s.shape
    loc = cv2.GaussianBlur(s, (0, 0), 20.0 / ds) + 0.3 * float(np.median(s)) + 1e-6
    sn = s / loc; sel = sn > thr_n
    yy, xx = np.nonzero(sel); w = np.minimum(sn[sel], cap) / cap
    ux, uy = np.cos(th[sel]), np.sin(th[sel])
    best = np.zeros((Hs, Ws), np.float32); bestr = np.zeros((Hs, Ws), np.float32)
    for r in np.arange(rlo / ds, rhi / ds + 0.01, rstep):
        acc = np.zeros(Hs * Ws, np.float32)
        for sgn in (1, -1):
            cx = np.rint(xx + sgn * r * ux).astype(int); cy = np.rint(yy + sgn * r * uy).astype(int)
            ok = (cx >= 0) & (cx < Ws) & (cy >= 0) & (cy < Hs)
            acc += np.bincount(cy[ok] * Ws + cx[ok], w[ok], minlength=Hs * Ws).astype(np.float32)
        acc = cv2.GaussianBlur(acc.reshape(Hs, Ws), (0, 0), 1.0) / (2 * math.pi * r) * 6.0
        upd = acc > best; best = np.where(upd, acc, best); bestr = np.where(upd, r, bestr)
    mx = cv2.dilate(best, np.ones((7, 7), np.uint8)); pk = (best >= mx) & (best > pk_thr)
    py, px = np.nonzero(pk)
    return [(px[i] * ds + ds / 2, py[i] * ds + ds / 2, bestr[py[i], px[i]] * ds, float(best[py[i], px[i]])) for i in range(len(px))]


def ring_detect(img, balls, c):
    """c: config.RingDetect。balls: 段階 1 で残した玉ボケ（重なる候補は除く）。戻り 候補 [(cx, cy, R)]（R = 尾根半径 + 3）"""
    s_abs, th, _ = ridge_maps(img, 1.5, 1)
    loc = cv2.GaussianBlur(s_abs, (0, 0), 20.0) + 0.3 * float(np.median(s_abs)) + 1e-6
    sn = (s_abs / loc).astype(np.float32)
    cands = _ridge_hough(img, c.rlo, c.rhi, c.pk_min)
    bl = np.array([[b['cx'], b['cy'], b['R']] for b in balls]) if balls else np.zeros((0, 3))
    tr = cKDTree(bl[:, :2]) if len(bl) else None; Ys = Yf(img).astype(np.float32); g = cv2.GaussianBlur(Ys, (0, 0), 1.0) - cv2.GaussianBlur(Ys, (0, 0), 3.0)
    out = []; ang = np.arange(72) * 2 * np.pi / 72
    for (cx, cy, r, pk) in sorted(cands, key=lambda o: -o[3]):
        R = r + 3.0
        if not (R + 8 < cx < img.shape[1] - R - 8 and R + 8 < cy < img.shape[0] - R - 8): continue
        if tr is not None and any(math.hypot(cx - bl[j, 0], cy - bl[j, 1]) < 0.5 * min(R, bl[j, 2]) for j in tr.query_ball_point([cx, cy], R + 40)): continue
        best = 0.0
        for rr in (r - 1.5, r - 0.75, r, r + 0.75, r + 1.5):
            v = cv2.remap(sn, (cx + rr * np.cos(ang)).astype(np.float32)[None], (cy + rr * np.sin(ang)).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]; best = max(best, float((v > 0.8).mean()))
        if best < c.arc_min: continue                          # 円周上の尾根の支持
        ab = 0.0
        for rr in (r - 1.5, r - 0.75, r, r + 0.75, r + 1.5):
            v = cv2.remap(s_abs, (cx + rr * np.cos(ang)).astype(np.float32)[None], (cy + rr * np.sin(ang)).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]; ab = max(ab, float(np.median(v)))
        if ab < c.abs_min: continue                            # 尾根の絶対強度（無地の空・雑音由来）
        h = int(1.6 * R); xa, ya = int(cx) - h, int(cy) - h; gg = g[ya:ya + 2 * h, xa:xa + 2 * h]; Yw = Ys[ya:ya + 2 * h, xa:xa + 2 * h]
        yy, xx = np.mgrid[:gg.shape[0], :gg.shape[1]]; d = np.hypot(xx - (cx - xa), yy - (cy - ya)) / R; m = (d > 1.15) & (d < 1.6)
        sr = float(1.4826 * np.median(np.abs(gg[m])) / max(float(np.median(Yw[d < 0.9])), 1e-4)) if m.sum() > 40 else 0.0
        if sr > c.sr_max: continue                             # 周囲の粗さ
        if gates.fine_rough(img, cx, cy, R) > c.rough_max: continue      # 細かい粗さ（髪・幹）
        if gates.coherence(img, cx, cy, R) > c.coh_max: continue         # 勾配が一方向（髪・幹）
        if any(math.hypot(cx - o[0], cy - o[1]) <= 0.7 * min(R, o[2]) for o in out): continue
        out.append((cx, cy, R))
    return out


# ---------------------------------------------------------------- 偏心した年輪（旧 flat4.ball_texture の採用経路）
def _radial_avg(r, v, valid, binw, minc, mode, trim=0.3):
    k = (r / binw).astype(np.int64)
    kv = k[valid]; vv = v[valid]
    nb = int(k.max()) + 2
    order = np.lexsort((vv, kv)); kv = kv[order]; vv = vv[order]
    cuts = np.searchsorted(kv, np.arange(nb + 1))
    a = cuts[:-1]; b = cuts[1:]; n = b - a
    cs = np.concatenate([[0.0], np.cumsum(vv, dtype=np.float64)])
    if mode == 'median':
        lo = a + (n - 1) // 2; hi = a + n // 2 + 1
    else:
        t = (n * trim).astype(int); lo = a + t; hi = b - t
    nv = len(vv); lo = np.clip(lo, 0, nv); hi = np.clip(hi, 0, nv)
    cnt = np.maximum(hi - lo, 1)
    m = (cs[hi] - cs[lo]) / cnt
    prof = np.where(n >= minc, m, np.nan)
    return prof, (np.arange(nb) + 0.5) * binw


def _ring_field(r_e, v, valid, binw=0.5, hp=4.0):
    """偏心半径ごとの頑健平均（全方位の刈り込み平均）-> 動径高域通過（ゼロ平均）-> 画素ごとの値。"""
    prof, cen = _radial_avg(r_e, v, valid, binw, 8, 'tmean')
    g = ~np.isnan(prof)
    if g.sum() < 4:
        return np.zeros_like(v)
    pf = cv2.GaussianBlur(np.interp(cen, cen[g], prof[g]).astype(np.float32)[None], (0, 0), 0.6, borderType=cv2.BORDER_REPLICATE)[0]
    pf = pf - cv2.GaussianBlur(pf[None], (0, 0), hp / binw, borderType=cv2.BORDER_REPLICATE)[0]
    A = np.interp(r_e, cen, pf).astype(np.float32)
    fade = np.clip((cen[g][-1] + 1.0 - r_e) / 2.0, 0, 1)
    return (A * fade).astype(np.float32)


def _shift_refine(xx, yy, rel, vm, xe, ye, t):
    """中心の微調整: rel(x) ~ a(|x - c|) なので、c の誤差 d は e = rel - a(r_e) を [-a'(r_e) cos, -a'(r_e) sin] に回帰した係数。隣の縁・年輪は Huber 重みで効きを抑える。"""
    for it in range(t.cen_iter):
        dx, dy = xx - xe, yy - ye
        r_e = np.hypot(dx, dy)
        okm = vm & (r_e > t.pip_rad + 1.0)
        prof, cen = _radial_avg(r_e, rel, okm, 0.5, 8, 'tmean')
        g = ~np.isnan(prof)
        if g.sum() < 6:
            break
        pf = cv2.GaussianBlur(np.interp(cen, cen[g], prof[g]).astype(np.float32)[None], (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)[0]
        pf = pf - cv2.GaussianBlur(pf[None], (0, 0), 4.0 / 0.5, borderType=cv2.BORDER_REPLICATE)[0]
        dpf = np.gradient(pf, 0.5)
        a = np.interp(r_e[okm], cen, pf); da = np.interp(r_e[okm], cen, dpf)
        e = rel[okm] - a
        ux, uy = dx[okm] / np.maximum(r_e[okm], 1e-3), dy[okm] / np.maximum(r_e[okm], 1e-3)
        G = np.stack([-da * ux, -da * uy], 1)
        w = np.ones(len(e))
        for _ in range(4):
            A = G * w[:, None]
            c, *_ = np.linalg.lstsq(A.T @ G + 1e-9 * np.eye(2), A.T @ e, rcond=None)
            res = e - G @ c; sd = 1.4826 * np.median(np.abs(res)) + 1e-4
            w = 1 / np.maximum(1, np.abs(res) / (1.5 * sd))
        step = float(np.hypot(*c))
        if step > t.cen_clip:
            c = c * (t.cen_clip / step)
        xe += float(c[0]); ye += float(c[1])
        if step < 0.05:
            break
    return xe, ye


def ball_texture(st, Ycur, t, pipk, trust_wide):
    """輪型玉ボケの偏心した年輪。t: config.TextureConfig。戻り dict(ring（L に対する相対値）, xe, ye) か dict(skip=)"""
    s, L, R = st['s'], st['L'], st['R']
    cxl, cyl = st['ctr']
    Yc = Ycur.astype(np.float32)
    vm = (s < 0.93)
    if vm.sum() < 60:
        return dict(skip='vm')
    # 外形に同心の滑らかな動径分布（縁の盛り上がり・中心の明るさ）を方位の中央値で引く。偏心した年輪とは中心が違うので残る
    nbp = 24
    prof, cenp = _radial_avg(s * nbp, Yc, s < 1.0, 1.0, 8, 'median')
    g = ~np.isnan(prof)
    if g.sum() >= 5:
        pp = np.interp(cenp, cenp[g], prof[g]).astype(np.float32)
        pp = cv2.GaussianBlur(pp[None], (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)[0]
        Yc = Yc - np.interp(s * nbp, cenp, pp).astype(np.float32)
    sg = max(2.5, t.hp2d * R)                                   # 2D 高域通過で隣の玉ボケの台地を除く
    m = vm.astype(np.float32)
    lp = cv2.GaussianBlur(Yc * m, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
    rel = np.clip((Yc - lp) / L, -0.5, 0.5).astype(np.float32)
    vm_est = vm & ~st['other']                                  # 隣の玉ボケの円の中（その年輪・縁が混ざる）を避ける（足りなければ全域）
    if vm_est.sum() < 0.2 * vm.sum() or vm_est.sum() < 80:
        vm_est = vm
    iy_, ix_ = np.nonzero(vm_est)
    xv = ix_.astype(np.float32); yv = iy_.astype(np.float32)
    rv = np.clip(cv2.GaussianBlur(rel, (0, 0), 0.8), -0.25, 0.25)[vm_est]
    e = pipk[0] * st['h'] + pipk[1]
    px, py = cxl + e * R * st['ux'], cyl + e * R * st['uy']
    if trust_wide:                                              # 校正が当てにならない画像: 広域探索の結果を出発点にする
        wx, wy, wsc = _search_center(xv, yv, rv, cxl, cyl, R, t.wide_r, 0.11)
        if wsc >= t.wide_trust:
            px, py = wx, wy
    xe, ye, expl = _search_center(xv, yv, rv, px, py, R, t.search_r, 0.06, t.ring_pen, (px, py))
    xe, ye, expl = _refine_center(xv, yv, rv, xe, ye, R)
    yy, xx = np.mgrid[0:Yc.shape[0], 0:Yc.shape[1]].astype(np.float32)
    ring = np.zeros_like(Yc)
    if expl >= t.min_expl and R >= t.ring_min_R:
        xe, ye = _shift_refine(xx, yy, rel, vm_est, xe, ye, t)
        r_e = np.hypot(xx - xe, yy - ye)
        ring = _ring_field(r_e, rel, vm_est & (r_e > t.pip_rad + 1.0))
        ring = ring * np.clip((r_e - 3.0) / 3.0, 0, 1)
    return dict(ring=ring, xe=xe, ye=ye)


# ---------------------------------------------------------------- 補正
def _profile_fn(Ys, other, nb, bw):
    sb = (np.arange(nb) + 0.5) * bw
    def prof_s(s_):
        idx = np.minimum((s_ / bw).astype(int), nb - 1)
        def prof(mask):
            out = np.full(nb, np.nan); v = Ys[mask]; k = idx[mask]; o = np.lexsort((v, k)); v = v[o]; k = k[o]; cuts = np.searchsorted(k, np.arange(nb + 1)); n = cuts[1:] - cuts[:-1]
            if v.dtype != np.float32 or np.isnan(v).any():
                for j in range(nb):
                    if n[j] >= 8: out[j] = np.median(v[cuts[j]:cuts[j + 1]])
                return out
            # 区間ごとに値は並べ済みなので、中央値は真ん中の 1 つか 2 つの平均（np.median と同じく float32 で (a + b) / 2）
            j = np.nonzero(n >= 8)[0]; lo = cuts[j] + (n[j] - 1) // 2; hi = cuts[j] + n[j] // 2
            out[j] = (v[lo] + v[hi]) / 2
            return out
        p1 = prof(~other & (s_ < 1.4)); p2 = prof(s_ < 1.4); p = np.where(np.isnan(p1), p2, p1); good = ~np.isnan(p)
        if good.sum() < 20: return None
        p = np.interp(sb, sb[good], p[good]).astype(np.float32)
        return cv2.GaussianBlur(p[None], (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)[0]
    return sb, prof_s


def _pip_detect(Yq, vm2, dmin, xe, ye, gx, gy, R, M, nm, zone_k, sig, rel, rmin):
    """核（周囲より小さく明るい／暗い点）を偏心中心・円中心の ±zone_k·R で探し、半径（局所基準との差が最大値の 15% になる所）を測る。
    acc: 振幅 > max(sig·雑音, rel·レベル) かつ半径が rmin 以上 0.3R 以下（半径の生の値も 0.3R 以下）。戻り dict か None。"""
    rmax = 0.3 * R
    dev = cv2.GaussianBlur(Yq, (0, 0), 1.5) - cv2.GaussianBlur(Yq, (0, 0), 4.5)
    yy0, xx0 = np.mgrid[0:Yq.shape[0], 0:Yq.shape[1]].astype(np.float32)
    zone = ((np.hypot(xx0 - xe, yy0 - ye) < zone_k * R) | (np.hypot(xx0 - gx, yy0 - gy) < zone_k * R)) & vm2 & (dmin > 6.0)
    if not zone.any(): return None
    k = np.argmax(np.where(zone, np.abs(dev), 0)); py_, px_ = np.unravel_index(k, dev.shape); sign = 1.0 if dev[py_, px_] >= 0 else -1.0
    rq = np.hypot(xx0 - px_, yy0 - py_); idxp = np.minimum((rq / 0.5).astype(int), 40)
    pf = np.array([np.median(Yq[(idxp == j) & vm2]) if ((idxp == j) & vm2).sum() >= 3 else np.nan for j in range(41)])
    rr = (np.arange(41) + 0.5) * 0.5; ok = ~np.isnan(pf)
    if ok.sum() <= 10: return None
    pf = np.interp(rr, rr[ok], pf[ok]); rpix = 3.0
    for it in range(3):
        base = float(np.median(pf[(rr > rpix + 1.0) & (rr < rpix + 3.5)])); e = sign * (pf - base); pk = float(e[:3].mean())
        below = np.nonzero(e[:-1] < 0.15 * max(pk, 1e-9))[0]; rpix = float(rr[below[0]]) if below.size else 8.0; raw = rpix; rpix = float(np.clip(rpix, 1.5, rmax))
    base = float(np.median(pf[(rr > rpix + 1.0) & (rr < rpix + 3.5)])); e = sign * (pf - base); pk = float(e[:3].mean())
    nz = float(0.75 * math.sqrt(max(nm[0] + nm[1] * max(M, 1e-4), 1e-12)))
    acc = bool(pk > max(sig * nz, rel * abs(M)) and rmin <= rpix <= rmax and not raw > rmax)
    return dict(px=px_, py=py_, sign=sign, rpix=rpix, pf=pf, rr=rr, base=base, rq=rq, acc=acc)


def _hess(Y, sg=2.0):
    g = cv2.GaussianBlur(Y.astype(np.float32), (0, 0), sg); gxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4 * sg ** 2; gyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4 * sg ** 2; gxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4 * sg ** 2
    m = 0.5 * (gxx + gyy); d = np.sqrt(0.25 * (gxx - gyy) ** 2 + gxy ** 2); return np.maximum(-(m - d), 0) + np.maximum(m + d, 0)


def _rv_strength(Y, mask):
    """尾根・谷の強さ（σ=2 ヘッセ、マスク内の上位 20% の平均）。"""
    v = _hess(Y)[mask]
    if v.size < 50: return 0.0
    k = max(int(0.2 * v.size), 5); return float(np.sort(v)[-k:].mean())


def _circ_blur(a, sg):
    pad = int(4 * sg) + 1
    return cv2.GaussianBlur(np.pad(a, pad, mode='wrap')[None], (0, 0), sg)[0][pad:-pad]


def ring_correct(f_in, cx, cy, R, nbrs, pipk, trust, nm, c):
    """c: config.RingCorrect。戻り (box, d（輝度の引き量）, info) か (None, 理由)。info['c_med'] は案 A の門に使う。f_in は変更しない。"""
    H, W = f_in.shape[:2]; ext = 1.5 * R + 8
    x0, x1 = int(math.floor(cx - ext)), int(math.ceil(cx + ext) + 1); y0, y1 = int(math.floor(cy - ext)), int(math.ceil(cy + ext) + 1)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H: return None, 'edge'
    sub = f_in[y0:y1, x0:x1]; Ys = Yf(sub).astype(np.float32); yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    other = np.zeros(Ys.shape, bool); nbm = []
    for (nx, ny, nr) in nbrs:
        if math.hypot(nx - cx, ny - cy) < R + nr + 8:
            other |= np.hypot(xx - nx, yy - ny) < nr + 3.0; nbm.append((nx, ny, nr))
    # 円の中心を ±2px で微調整: 縁の尾根のコントラスト（動径プロファイルの山）が最大になる位置
    bw = 0.03; nb = int(1.4 / bw); sb, prof_s = _profile_fn(Ys, other, nb, bw)
    best = None
    for ddx in (-2, -1, 0, 1, 2):
        for ddy in (-2, -1, 0, 1, 2):
            p_ = prof_s(np.hypot(xx - (cx + ddx), yy - (cy + ddy)) / R)
            if p_ is None: continue
            inn_ = sb < 0.95; M_ = float((p_[inn_] * sb[inn_]).sum() / sb[inn_].sum()); a_ = float(p_[(sb > 0.6) & (sb < 1.0)].max() - M_)
            if best is None or a_ > best[0]: best = (a_, ddx, ddy, p_)
    if best is None: return None, 'profile'
    _, ddx, ddy, p = best; cx += ddx; cy += ddy; s = np.hypot(xx - cx, yy - cy) / R
    # 縁の尾根の半径を方位ごとに追って（m<=2 のフーリエで頑健に当てはめ）、動径プロファイルを尾根に沿わせる
    try:
        sn_b = ridge_norm(sub, 1.5)[0]; rn = R - 3.0; nA = 72; thA = np.arange(nA) * 2 * np.pi / nA; rr_ = np.arange(rn - 4, rn + 4.01, 0.5)
        V = cv2.remap(sn_b, (cx - x0 + rr_[:, None] * np.cos(thA)).astype(np.float32), (cy - y0 + rr_[:, None] * np.sin(thA)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kmax = np.argmax(V, 0); vmax = V[kmax, np.arange(nA)]; rp = rr_[kmax]; ok = vmax > 0.6
        if ok.sum() >= 24:
            B = np.stack([np.ones(nA), np.cos(thA), np.sin(thA), np.cos(2 * thA), np.sin(2 * thA)], 1); w = ok.astype(float)
            for _ in range(4):
                cf, *_ = np.linalg.lstsq(B * w[:, None], np.where(ok, rp, 0) * w, rcond=None); res = np.where(ok, rp - B @ cf, 0); sd = 1.4826 * np.median(np.abs(res[ok])) + 0.3; w = ok / (1 + (res / (2 * sd)) ** 2)
            if abs(cf[0] - rn) < 3.0 and math.hypot(cf[1], cf[2]) < 3.0 and math.hypot(cf[3], cf[4]) < 2.0:
                ang = np.arctan2(yy - cy, xx - cx); rho = cf[0] + cf[1] * np.cos(ang) + cf[2] * np.sin(ang) + cf[3] * np.cos(2 * ang) + cf[4] * np.sin(2 * ang)
                s_w = np.hypot(xx - cx, yy - cy) / np.maximum(rho + 3.0, 1.0); q = prof_s(s_w)
                if q is not None: p, s = q, s_w
    except Exception:
        pass
    inn = sb < 0.95; M = float((p[inn] * sb[inn]).sum() / sb[inn].sum()); amp = float(p[(sb > 0.6) & (sb < 1.0)].max() - M)
    L = max(amp, c.L_floor * abs(M), 1e-4)                                          # 年輪の振幅の基準
    # 極座標で、方位方向に弧の長さ arc_px だけ平滑化してから動径方向の高域を取る: 円でない・片側だけの輪の線も、弧として続くものだけを引ける
    nT = 360; dr = 0.5; nR = int((1.5 * R + 4) / dr); rg = (np.arange(nR) + 0.5) * dr; thg = np.arange(nT) * 2 * math.pi / nT
    mx = (cx - x0 + rg[:, None] * np.cos(thg)[None]).astype(np.float32); my = (cy - y0 + rg[:, None] * np.sin(thg)[None]).astype(np.float32)
    PY = cv2.remap(Ys, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); PO = cv2.remap(other.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.01
    pref = np.interp(rg / R, sb, p).astype(np.float32); PYf = np.where(PO, pref[:, None], PY).astype(np.float32)               # 隣の円の中は平均プロファイルで埋める（そこでは高域 0）
    for j in range(nR):
        PYf[j] = _circ_blur(PYf[j], max(c.arc_px / max(rg[j], 3.0) * nT / (2 * math.pi), 0.8))
    # 縁の線ごと消す: 各方位の動径プロファイル（傾き平面を除く）を「内部レベルから外側へ単調に落ちる」形（等張回帰）に射影し、その差を引く
    s0_ = np.hypot(xx - cx, yy - cy) / R; vv = (s0_ < 0.8) & ~other
    if vv.sum() > 30:
        A_ = np.stack([np.ones(vv.sum()), (xx - cx)[vv], (yy - cy)[vv]], 1); co = np.linalg.lstsq(A_, Ys[vv], rcond=None)[0]
        for _ in range(2):
            rs_ = Ys[vv] - A_ @ co; sd_ = 1.4826 * np.median(np.abs(rs_)) + 1e-9; w_ = 1 / np.maximum(1, np.abs(rs_) / (2 * sd_)); co = np.linalg.lstsq(A_ * w_[:, None], Ys[vv] * w_, rcond=None)[0]
    else: co = np.array([float(np.median(Ys)), 0.0, 0.0])
    planeI = (co[0] + co[1] * (xx - cx) + co[2] * (yy - cy)).astype(np.float32); PL = cv2.remap(planeI, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    resid = PYf - PL; i1 = min(int(c.iso_r1 * R / dr), nR); tgt = resid.copy(); wiso = np.ones(i1)
    for t in range(nT): tgt[:i1, t] = isotonic_regression(resid[:i1, t].astype(np.float64), weights=wiso, increasing=False).x
    tgt = cv2.GaussianBlur(tgt, (0, 0), sigmaX=0.01, sigmaY=c.soft_px / dr, borderType=cv2.BORDER_REPLICATE)
    Dm = (resid - tgt).astype(np.float32)
    Dm[i1:] = 0
    # 補正を「入力の同心高域」E で上下から抑える（評議会 2 の hpS）
    E = (resid - cv2.GaussianBlur(resid.astype(np.float32), (0, 0), sigmaX=0.01, sigmaY=c.hp_sig / dr, borderType=cv2.BORDER_REFLECT)).astype(np.float32)
    Dh = (Dm - cv2.GaussianBlur(Dm, (0, 0), sigmaX=0.01, sigmaY=c.hp_sig / dr, borderType=cv2.BORDER_REFLECT)).astype(np.float32)
    Dm = np.where(E > 0, np.clip(Dh, 0, np.maximum(E, 0)), np.clip(Dh, np.minimum(E, 0), 0)).astype(np.float32)
    wsup = (1 - ss((rg / R - c.sup0) / c.sup_w)).astype(np.float32); Dm = Dm * wsup[:, None]
    Mlev = max(abs(float(np.median(Ys[(s0_ < 0.8) & ~other]))), 1e-4) if ((s0_ < 0.8) & ~other).any() else 1e-2
    # 案 A の門の c_med: 1.08R までの素の等張回帰の端の残差
    i108 = min(int(1.08 * R / dr), nR); c_ = np.array([abs(float(resid[i108 - 1, t]) - isotonic_regression(resid[:i108, t].astype(np.float64), increasing=False).x[-1]) for t in range(nT)]) / Mlev
    c_med = float(np.median(c_))
    # 方位ごとの門: 縁の外側が内部より明るい方位は補正しない（縁の帯 gate_r0 から外だけ）
    a0, a1 = int(0.3 * R / dr), int(0.7 * R / dr); b0, b1 = int(1.02 * R / dr), min(int(1.15 * R / dr), nR)
    qin = resid[a0:a1].mean(0); qout = resid[b0:b1].mean(0); gate = (1 - ss((qout - qin - c.gate_k * Mlev) / (c.gate_w * Mlev))).astype(np.float32)
    gate = _circ_blur(gate, max(c.gate_arc / R * nT / (2 * math.pi), 1.0))
    padA = int(4 * c.d_arc_bins) + 1; Dm = cv2.GaussianBlur(np.pad(Dm, ((0, 0), (padA, padA)), mode='wrap'), (0, 0), sigmaX=c.d_arc_bins, sigmaY=0.01)[:, padA:-padA]
    gmat = 1 - (1 - gate[None, :]) * ss((rg / R - c.gate_r0) / 0.15).astype(np.float32)[:, None]
    HP = Dm * gmat; HP[PO] = 0
    ang_ = np.arctan2(yy - cy, xx - cx) % (2 * math.pi); rr_ = np.hypot(xx - cx, yy - cy)
    mp_x = (ang_ / (2 * math.pi) * nT - 0.5).astype(np.float32); mp_y = (rr_ / dr - 0.5).astype(np.float32)
    HPc = np.concatenate([HP[:, -2:], HP, HP[:, :2]], 1); D1 = cv2.remap(HPc, mp_x + 2, mp_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # 隣の玉ボケとの重なり: 隣の円（半径 + 3px）の内側と、その縁の 4px 外までは補正を 0 にする
    guard = np.ones_like(Ys); dmin = np.full(Ys.shape, 1e3, np.float32)
    for (nx, ny, nr) in nbm:
        dmin = np.minimum(dmin, (np.hypot(xx - nx, yy - ny) - (nr + 3.0)).astype(np.float32))
    if nbm: guard = ss(dmin / 4.0).astype(np.float32)
    Y2 = Ys - D1 * guard
    fx, fy = (cx - W / 2) / math.hypot(W / 2, H / 2), (cy - H / 2) / math.hypot(W / 2, H / 2); h = math.hypot(fx, fy)
    st = dict(s=s, L=L, R=R, ctr=(cx - x0, cy - y0), other=other, h=h, ux=fx / max(h, 1e-6), uy=fy / max(h, 1e-6))
    try:
        r = ball_texture(st, Y2, c.texture, pipk, trust)
    except Exception:
        r = dict(skip='tex')
    # 偏心した年輪: 縁と中心の核を含めない帯で振幅を当て直す（ゲイン）
    w = (1 - ss((s - 0.9) / 0.12)).astype(np.float32); Tring = np.zeros_like(Ys); gain = 1.0
    if 'skip' not in r:
        ring_raw = (L * r['ring']).astype(np.float32)
        vm = (s < c.gain_s1) & (s > 0.25) & ~other & (dmin > 3.0)
        if vm.sum() > 150:
            lpb = cv2.GaussianBlur(Y2 * vm, (0, 0), max(4.0, 0.3 * R)) / np.maximum(cv2.GaussianBlur(vm.astype(np.float32), (0, 0), max(4.0, 0.3 * R)), 1e-3)
            D2 = np.clip((Y2 - lpb), -0.5 * L * 4, 0.5 * L * 4)[vm]; x = ring_raw[vm]; wv = np.ones(len(x))
            for _ in range(4):
                gain = float((wv * x * D2).sum() / max((wv * x * x).sum(), 1e-12)); rs = D2 - gain * x; sd = 1.4826 * np.median(np.abs(rs)) + 1e-9; wv = 1 / np.maximum(1, np.abs(rs) / (1.5 * sd))
            gain = float(np.clip(gain, 0.8, c.gain_max))
        cl_ = c.clip_k * abs(M)
        Tring = np.clip(gain * ring_raw, -cl_, cl_).astype(np.float32) * w * guard
    # 核（pip）: 偏心中心付近 ±0.3R の局所極値（明るい点も暗い点も）を、周囲の環の値でならす（1 個だけ）
    PIP = np.zeros_like(Ys); pip = None; wh = np.ones_like(Ys)
    if 'skip' not in r:
        xe, ye = r['xe'], r['ye']
        if math.hypot(xe - (cx - x0), ye - (cy - y0)) > c.ecc_max * R: xe, ye = cx - x0, cy - y0
        pp = _pip_detect(Y2 - Tring, ~other & (s < c.pip_vm_s), dmin, xe, ye, cx - x0, cy - y0, R, M, nm, 0.3, c.pip_sig, c.pip_rel, c.pip_rmin)
        if pp is not None and pp['acc']:
            rq, rr, pf, base, rpix = pp['rq'], pp['rr'], pp['pf'], pp['base'], pp['rpix']
            wp = (1 - ss((rq - 0.5 * rpix) / (rpix + 1.5 - 0.5 * rpix))).astype(np.float32)
            PIP = PIP + (np.interp(rq, rr, pf - base) * wp).astype(np.float32) * guard * (s < c.pip_apply_s)       # 核の超過分を、周囲の環の値になるまで引く
            wh = ss((rq - c.halo_k * rpix) / (0.4 * rpix)).astype(np.float32)      # 核の周りの明るい縁は核の一部。動径の尾根として二重に引くと、核を埋めた周りに暗い環ができた
            pip = (float(pp['px'] + x0), float(pp['py'] + y0), rpix)
    d = (D1 * guard * wh + Tring) + PIP
    # 光量補償: 円盤(1.1R)内の増減の合計を 0 にする。配り先は支えの端で 0 になる滑らかなドーム
    wc = (1 - ss((s - c.dome_s0) / (c.dome_r - c.dome_s0))).astype(np.float32)
    wc = wc * guard * (~other)      # 隣の玉ボケの中・縁には補償も配らない
    din = (s < 1.1) & ~other
    d = d - float(d[din].sum()) / max(float(wc[din].sum()), 1e-9) * wc
    Yloc = np.maximum(cv2.GaussianBlur(Ys, (0, 0), 3.0), 1e-4); d = np.clip(d, -0.6 * Yloc, 0.6 * Yloc)
    d = d - float(d[din].sum()) / max(float(wc[din].sum()), 1e-9) * wc                       # 切った後にもう一度、円盤内の光量を保存
    # 検証: 引いた後に尾根・谷が減ったか。増えるなら量を落とし（符号・位相の誤りで輪を書き足さない）、どれでも減らなければ補正しない
    vmask = (s < 1.1) & ~other & (dmin > 2.0); S0 = _rv_strength(Ys, vmask); Sv = {}
    for a_ in c.alphas: Sv[a_] = _rv_strength(Ys - a_ * d, vmask)
    best_S = min(Sv.values()); alpha = next((a_ for a_ in c.alphas if Sv[a_] <= best_S * 1.02), c.alphas[-1])
    if Sv[alpha] >= S0 * c.val_min: return None, 'noimp%.2f' % (Sv[alpha] / max(S0, 1e-9))
    d = d * alpha
    core = s < 0.8; t_rms = float(np.sqrt(np.mean((d[core] / Yloc[core]) ** 2)))
    if t_rms > c.trms_max: return None, 'trms%.2f' % t_rms
    return (y0, y1, x0, x1), d.astype(np.float32), dict(c_med=c_med, pip=pip)


def apply_dY(out, box, d, rgb_ref):
    """輝度の引き量 d を、rgb_ref のその場の色（色比を保つ）で out から引く。"""
    y0, y1, x0, x1 = box; sub = rgb_ref[y0:y1, x0:x1]; Y = np.maximum(Yf(sub), 1e-6)
    out[y0:y1, x0:x1] -= (d / Y)[..., None] * sub
