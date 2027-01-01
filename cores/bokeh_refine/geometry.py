"""段階 B: 候補ごとの円の当てはめ（縁の放射線探索 -> RANSAC -> 支持域）、重複の除去、見えない弧の判定、重なり・白飛び率の判定。"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import native
from .circle import circle_overlap_area, ransac_circle
from .common import DEGENERATE_ERRORS, clip_mask, log_floor, roi_box
from .types import BokehDisc, DiscGeometry


def edge_points(P, cx, cy, r_lo, r_hi, step, sigma_s, drop_w, n_rays, min_drop=0.15):
    """放射線上で、輝度（リニア）の半径方向勾配が最も負になる点（サブピクセル）。
    線形の勾配なので erf の縁では 50% の位置に一致する（log の勾配は裾の外側へずれる）。
    放射線ごとに内側・外側の代表値で 0-1 に正規化してから探す。
    戻り値: (xs, ys, valid[n_rays], re[n_rays], gmax[n_rays])"""
    h, w = P.shape
    th = (np.arange(n_rays) + 0.5) * (2.0 * math.pi / n_rays)
    ns = int(math.ceil((r_hi - r_lo) / step)) + 1
    rs = r_lo + step * np.arange(ns)
    mx = (cx + np.cos(th)[:, None] * rs[None, :]).astype(np.float32)
    my = (cy + np.sin(th)[:, None] * rs[None, :]).astype(np.float32)
    inb = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    prof = cv2.remap(P, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = max(2, ns // 5)
    inner = np.median(prof[:, :q], axis=1)
    outer = np.median(prof[:, -q:], axis=1)
    span = inner - outer
    good_span = span > 1e-6 + 0.05 * np.abs(inner)
    n = (prof - outer[:, None]) / np.where(good_span, span, 1.0)[:, None]
    sm = ndi.gaussian_filter1d(n, max(sigma_s / step, 0.5), axis=1, mode="nearest")
    g = np.gradient(sm, step, axis=1)
    lo = 2
    hi = ns - 2
    if hi - lo < 3:
        return None
    k = np.argmin(g[:, lo:hi], axis=1) + lo
    ri = np.arange(n_rays)
    g0, gm, gp = g[ri, k], g[ri, k - 1], g[ri, k + 1]
    den = gm - 2 * g0 + gp
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = np.where(den > 1e-12, 0.5 * (gm - gp) / den, 0.0)
    dl = np.clip(dl, -1, 1)
    re = rs[k] + dl * step
    # 端の落差（内側 - 外側、正規化後）が小さい放射線は縁なしとみなす
    off = max(1, int(round(drop_w / step)))
    i_in = np.clip(k - off, 0, ns - 1)
    i_out = np.clip(k + off, 0, ns - 1)
    drop = sm[ri, i_in] - sm[ri, i_out]
    valid = good_span & (drop >= min_drop) & inb[ri, k] & inb[ri, i_out] & (k > lo) & (k < hi - 1)
    xs = cx + np.cos(th) * re
    ys = cy + np.sin(th) * re
    return xs, ys, valid, re, -g0


def _fit_circle(Ys, cx, cy, r0, rng, cfg):
    """縁の放射線探索 + RANSAC を 2 パス（粗く -> 精密に）で。戻り値 (circle, reason)。
    circle = (ucx, ucy, R, ray_inlier, visibility)。reason は落ちたときの理由で、円が決まった後に落ちるときは partial も付ける（呼び出し側で作る）。"""
    gc = cfg.geometry
    find_edge, find_circle = (native.edge_points, native.ransac_circle) if native.enabled() else (edge_points, ransac_circle)
    # パス 1: 候補の半径の周辺で粗く
    step = max(0.25, 0.85 * r0 / 300.0)
    ep = find_edge(Ys, cx, cy, 0.6 * r0, 1.45 * r0, step, max(0.8, 0.004 * r0), max(2.0, 0.05 * r0), gc.n_rays)
    if ep is None:
        return None, "edge"
    xs, ys, valid, _, gmax = ep
    pts = np.stack([xs, ys], 1)[valid]
    tol1 = max(1.0, gc.tol1_rel * r0)
    c1 = find_circle(pts, r0, tol1, rng, c_hint=(cx, cy))
    if c1 is None:
        return None, "circle"
    ucx, ucy, R, _ = c1
    if R < 0.5 * cfg.detect.min_radius:
        return None, "radius"

    # パス 2: 精密な中心から、半径の周辺を細かく（縁のにじみ sigma ≈ 1/(sqrt(2 pi) g_max) の 3.5 倍を含める）
    gv = gmax[valid]
    sig_e = float(1.0 / (2.5066 * max(float(np.median(gv)), 1e-3))) if gv.size else 1.0
    band = max(3.0, 0.15 * R, 3.5 * sig_e + 1.0)
    step2 = max(0.2, 2 * band / 300.0)
    ep = find_edge(Ys, ucx, ucy, max(R - band, 1.0), R + band, step2,
                   max(0.7, 0.003 * R), max(2.0, 0.05 * R, 1.0 * sig_e), gc.n_rays)
    if ep is None:
        return None, "edge"
    xs, ys, valid, _, _ = ep
    pts = np.stack([xs, ys], 1)
    tol2 = max(0.8, gc.tol2_rel * R)
    c2 = find_circle(pts[valid], R, tol2, rng, c_hint=(ucx, ucy), r_range=(0.8, 1.25))
    if c2 is None:
        return None, "circle"
    ucx, ucy, R, _ = c2
    dist = np.hypot(pts[:, 0] - ucx, pts[:, 1] - ucy)
    ray_inl = valid & (np.abs(dist - R) < tol2)
    visibility = float(ray_inl.sum()) / gc.n_rays
    return (ucx, ucy, R, ray_inl, visibility), None


def _support_region(L, ucx, ucy, R, ray_inl, low_vis, cfg):
    """円の内側 かつ 中間閾値以上の連結領域（支持域）と、コントラスト。戻り値 (info, reason)。"""
    gc = cfg.geometry
    min_contrast = cfg.detect.min_contrast
    h, w = L.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    dd = np.hypot(gx - ucx, gy - ucy)
    inner = L[dd < 0.8 * R]
    ring_m = (dd > 1.15 * R) & (dd < 1.45 * R)
    if low_vis:
        # 縁が見えている角度範囲の外側だけを背景とする（見えない弧の外側は隣の玉ボケの光で明るい）
        thp = np.arctan2(gy - ucy, gx - ucx) % (2 * math.pi)
        sec = ray_inl | np.roll(ray_inl, 1) | np.roll(ray_inl, -1)
        ring_m &= sec[np.minimum((thp / (2 * math.pi) * gc.n_rays).astype(np.int32), gc.n_rays - 1)]
    ring = L[ring_m]
    if inner.size < 8 or ring.size < 8:
        return None, "context"
    Lin, Lout = float(np.median(inner)), float(np.median(ring))
    contrast = Lin - Lout
    Lo_lo, Lo_hi = float(np.percentile(ring, 25)), float(np.percentile(ring, 90))
    if contrast < min_contrast:
        # 隣の玉ボケの光で環の一部が明るい（重なった玉ボケ）かもしれない: 背景は環の暗いほう(下位 25%)で測り直す
        Lout = Lo_lo
        contrast = Lin - Lout
    if contrast < min_contrast:
        return None, "contrast"
    # 環の一部だけが明るい: 隣に別の玉ボケ（重なった玉ボケ）がある疑い。このとき背景は環の暗いほうで見る
    nb = (Lo_hi - Lo_lo) >= gc.neighbor_evidence * max(Lin - Lo_lo, min_contrast)
    Lmid = 0.5 * (Lin + (Lo_lo if nb else Lout))
    M = (L > Lmid) & (dd < 1.12 * R + 1.5)
    M = ndi.binary_fill_holes(M)
    lab, nl = ndi.label(M)
    ic, jc = int(round(ucy)), int(round(ucx))
    if not (0 <= ic < h and 0 <= jc < w) or lab[ic, jc] == 0:
        return None, "support"
    M = lab == lab[ic, jc]
    circ = dd < R
    iou = float((M & circ).sum()) / max(float((M | circ).sum()), 1.0)
    return {"mask": M, "contrast": contrast, "circular": iou >= 0.985, "dd": dd}, None


def _inner_points(Ys, dd, R, bx0, by0):
    """内部の平坦さの判定用の標本: 玉ボケの内側は滑らか（縁の比 1.0-1.6、もやもや 数 %-十数 %）。文字・模様の塊は内側が大きくばらつく。"""
    iy, ix = np.nonzero(dd < 0.8 * R)
    if iy.size > 600:
        k_ = iy.size // 600 + 1
        iy, ix = iy[::k_], ix[::k_]
    return (ix.astype(np.float64) + bx0, iy.astype(np.float64) + by0, Ys[iy, ix].astype(np.float64))


def _fit_geometry_impl(Y, img, clip_levels, eps, x0, y0, r0, rng, cfg):
    """候補 1 個の幾何フィット。戻り値 (geom or None, reason, partial)。partial は円が決まった後に落ちた場合の (cx, cy, R)。"""
    gc = cfg.geometry
    H, W = Y.shape
    half = int(math.ceil(1.75 * r0)) + 4
    by0, by1, bx0, bx1 = roi_box(x0, y0, half, (H, W))
    roi = Y[by0:by1, bx0:bx1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return None, "roi", None
    Ys = cv2.GaussianBlur(roi, (0, 0), 0.8, borderType=cv2.BORDER_REFLECT)
    L = log_floor(Ys, eps)
    cx, cy = x0 - bx0, y0 - by0

    circ, reason = _fit_circle(Ys, cx, cy, r0, rng, cfg)
    if circ is None:
        # 円が決まる前に落ちた（"radius" は粗い円の半径が小さすぎる場合）
        return None, reason, None
    ucx, ucy, R, ray_inl, visibility = circ
    partial = (ucx + bx0, ucy + by0, float(R))
    if R < cfg.detect.min_radius:
        return None, "radius", partial
    if visibility < gc.hidden_min_visibility:
        return None, "visibility", partial
    low_vis = visibility < gc.min_visibility      # 隣の円の内側にある見えない弧かは resolve_low_visibility が判定する

    sup, reason = _support_region(L, ucx, ucy, R, ray_inl, low_vis, cfg)
    if sup is None:
        return None, reason, partial
    M = sup["mask"]
    clip = clip_mask(img[by0:by1, bx0:bx1, :3], clip_levels, cfg.detect.clip_rel)
    clip_frac = float((clip & M).sum()) / max(int(M.sum()), 1)
    return DiscGeometry(
        cx=ucx + bx0, cy=ucy + by0, R=float(R), visibility=visibility, ray_inlier=ray_inl,
        contrast=sup["contrast"], mask=M, mask_box=(by0, by1, bx0, bx1), circular=sup["circular"],
        clip_frac=clip_frac, low_vis=low_vis, inner_pts=_inner_points(Ys, sup["dd"], R, bx0, by0),
    ), None, partial


def fit_geometry(*a, **k):
    try:
        return _fit_geometry_impl(*a, **k)
    except DEGENERATE_ERRORS:
        return None, "error", None


# ------------------------------------------------------------------ 見えない弧（隣の円に隠れた縁）
def vis_eff(g, others, cfg):
    """縁の可視率 + 見えない弧のうち、隣の円の内側にあるぶん（隣の玉ボケの光で縁が隠れている）。"""
    gc = cfg.geometry
    inl = g.ray_inlier
    miss = ~inl
    if not miss.any():
        return float(inl.sum()) / gc.n_rays
    th = (np.arange(gc.n_rays) + 0.5) * (2.0 * math.pi / gc.n_rays)
    px = g.cx + np.cos(th) * g.R
    py = g.cy + np.sin(th) * g.R
    expl = np.zeros(gc.n_rays, bool)
    for o in others:
        if o is g:
            continue
        dd = math.hypot(o.cx - g.cx, o.cy - g.cy)
        if dd >= g.R + o.R + gc.hidden_gap:
            continue
        # 隣の円にほぼ完全に含まれる円は「隠れた」のではなく、大きな玉ボケの中の模様（明るい点・字形）にすぎない
        if circle_overlap_area(g.R, o.R, dd) > gc.hidden_max_overlap * math.pi * g.R ** 2:
            continue
        expl |= np.hypot(px - o.cx, py - o.cy) < (o.R + gc.hidden_margin)
    return float((inl | (miss & expl)).sum()) / gc.n_rays


def plateau(g, geoms, cfg):
    """内部の平坦さ (p90 - p10) / 中央値（隣の円の内側は、光が足されているので除く）。玉ボケの内側は滑らか（縁の比 1.0-1.6、もやもや 数 %-十数 %）。
    文字・模様の塊は内側が大きくばらつく。"""
    gc = cfg.geometry
    xs, ys, v = g.inner_pts
    keep = np.ones(v.size, bool)
    for o in geoms:
        if o is g or math.hypot(o.cx - g.cx, o.cy - g.cy) >= g.R + o.R + gc.hidden_gap:
            continue
        keep &= np.hypot(xs - o.cx, ys - o.cy) > o.R + gc.hidden_margin
    if int(keep.sum()) < 20:
        return 0.0
    p10, p50, p90 = np.percentile(v[keep], [10, 50, 90])
    return float(p90 - p10) / max(float(p50), 1e-6)


def resolve_low_visibility(geoms, cfg):
    """縁の可視率が min_visibility 未満の幾何を、見えない弧が隣の円の内側にあるものだけ残す（重なった玉ボケの片割れ。
    それ自身は補正しないが、隣の玉ボケの重なり判定・縁の可視率の評価に使う）。戻り値 (残す幾何, 落とす幾何)。
    隣が別の低可視率の幾何でもよい（繰り返しで連鎖を解く）。"""
    gc = cfg.geometry
    for g in geoms:
        g.vis_eff = g.visibility
    solid = [g for g in geoms if not g.low_vis]
    pending = [g for g in geoms if g.low_vis]
    plat = {id(g): plateau(g, geoms, cfg) for g in pending}
    flat = [g for g in pending if plat[id(g)] <= gc.plateau_max]
    nonflat = [g for g in pending if plat[id(g)] > gc.plateau_max]
    pending = flat
    kept = list(solid)
    changed = True
    while pending and changed:
        changed = False
        for g in list(pending):
            ve = vis_eff(g, kept, cfg)
            if ve >= gc.min_visibility:
                g.vis_eff = ve
                kept.append(g)
                pending = [q for q in pending if q is not g]
                changed = True
    for g in solid:
        g.vis_eff = max(g.visibility, vis_eff(g, kept, cfg))
    kept_ids = {id(g) for g in kept}
    return [g for g in geoms if id(g) in kept_ids], pending + nonflat


# ------------------------------------------------------------------ 段階 B の本体
def _dedup(geoms):
    """重複の除去（異なるスケールで同じ玉ボケが見つかる）。可視率 x コントラストの大きいものを残す。"""
    geoms = sorted(geoms, key=lambda g: -g.visibility * g.contrast)
    uniq = []
    for g in geoms:
        dup = False
        for u in uniq:
            m = max(g.R, u.R)
            if math.hypot(g.cx - u.cx, g.cy - u.cy) < 0.3 * m and abs(g.R - u.R) < 0.3 * m:
                dup = True
                break
        if not dup:
            uniq.append(g)
    return uniq


def _rejected_disc(cx, cy, R, reason):
    rd = BokehDisc(cx=cx, cy=cy, radius=R)
    rd.reasons.append(reason)
    return rd


def find_geometries(Y, img, clip_levels, eps, cands, cfg):
    """候補すべての幾何フィット。戻り値 (geoms, rejected)。rejected は円が決まった後に落ちた候補の記録（デバッグ表示用）。"""
    gc = cfg.geometry
    rng = np.random.default_rng(gc.rng_seed)
    geoms, rejected = [], []
    for (x, y, r, _) in cands:
        g, reason, partial = fit_geometry(Y, img, clip_levels, eps, x, y, r, rng, cfg)
        if g is None:
            if partial is not None and len(rejected) < gc.max_rejected_records:
                rejected.append(_rejected_disc(partial[0], partial[1], partial[2], reason))
            continue
        geoms.append(g)
    # 縁の可視率が min_visibility 未満のものは、見えない弧が隣の円の内側にあるときだけ残す
    geoms, dropped = resolve_low_visibility(_dedup(geoms), cfg)
    for g in dropped:
        if len(rejected) < gc.max_rejected_records:
            rejected.append(_rejected_disc(g.cx, g.cy, g.R, "visibility"))
    return geoms, rejected


def _overlap_fractions(geoms):
    """幾何ごとの、ほかの円との重なり面積の割合（自分の面積に対して、上限 1）。"""
    n = len(geoms)
    out = [0.0] * n
    if not n:
        return out
    cxy = np.array([[g.cx, g.cy] for g in geoms])
    Rs = np.array([g.R for g in geoms])
    tree = cKDTree(cxy)
    rmax = float(Rs.max())
    for i in range(n):
        area_i = math.pi * Rs[i] ** 2
        ov = 0.0
        for j in tree.query_ball_point(cxy[i], Rs[i] + rmax):
            if j == i:
                continue
            ov += circle_overlap_area(Rs[i], Rs[j], math.hypot(*(cxy[i] - cxy[j])))
        out[i] = min(ov / area_i, 1.0)
    return out


def build_discs(geoms, cfg):
    """幾何から BokehDisc を作り、幾何だけで決まる対象外の理由（visibility / overlap / clipped / small）を付ける。"""
    gc = cfg.geometry
    discs = []
    for g, ov in zip(geoms, _overlap_fractions(geoms)):
        d = BokehDisc(cx=g.cx, cy=g.cy, radius=g.R)
        d.visibility = g.visibility
        d.vis_eff = g.vis_eff
        d.contrast = g.contrast
        d.clipped_frac = g.clip_frac
        d.overlap_frac = ov
        if g.low_vis:
            d.reasons.append("visibility")
        elif d.overlap_frac > gc.overlap_max:
            d.reasons.append("overlap")
        if d.clipped_frac >= gc.clip_frac_max:
            d.reasons.append("clipped")
        if d.radius < cfg.detect.min_radius:
            d.reasons.append("small")
        discs.append(d)
    return discs
