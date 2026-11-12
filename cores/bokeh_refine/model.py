"""段階 C: 玉ボケ 1 個の滑らかなモデル（背景の平面 + 半径方向の偶数次多項式 + 低次の角度項、縁は erf）の当てはめ。

チャンネルごとに縁 (R, sigma) と多項式の係数を求め、モデル K と残差テクスチャ t = D / K - 1 を作る。
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.special import erfc

from .common import DEGENERATE_ERRORS, clip_mask, luma3, roi_box
from .linalg import huber_lstsq, lm_fit, plane_fit, safe_solve

N_POLY = 5                    # 半径方向の偶数次多項式 rho^0, 2, ..., 8（radial_cols の列数）
_EYE5 = np.eye(N_POLY)


def radial_cols(rho):
    """半径方向の偶数次多項式の基底（rho^0..rho^8 と同じ空間。x = 2 rho^2 - 1 のルジャンドル多項式で条件を良くする）。"""
    x = 2.0 * rho * rho - 1.0
    x2 = x * x
    return [np.ones_like(rho), x, 0.5 * (3.0 * x2 - 1.0), 0.5 * (5.0 * x2 * x - 3.0 * x),
            0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)]


def basis(rho, th, nang=3):
    """滑らかな玉ボケモデルの基底。半径方向の偶数次 5 項 + 低次の角度項（nang = 3: 角度項 8 個、計 13 列）。"""
    r2 = rho * rho
    c1, s1 = np.cos(th), np.sin(th)
    cols = radial_cols(rho)
    if nang >= 1:
        cols = cols + [rho * c1, rho * s1]
    if nang >= 3:
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        cols = cols + [rho * r2 * c1, rho * r2 * s1, r2 * c2, r2 * s2, r2 * r2 * c2, r2 * r2 * s2]
    return np.stack(cols, axis=-1)


def edge_profile(rr, Rc, sc):
    """erf の縁  0.5 erfc((r - R) / (sigma sqrt2))。"""
    return (0.5 * erfc((rr - Rc) / (sc * math.sqrt(2.0)))).astype(np.float32)


def edge_distance(fit):
    """支持域の縁からの内向き距離 [px]（チャンネルの最小値）。"""
    ds = []
    for Rc in fit["radii"]:
        d = Rc - fit["rr"]
        ds.append(d if fit["circular"] else np.minimum(d, fit["d_b"]))
    return np.minimum(np.minimum(ds[0], ds[1]), ds[2]).astype(np.float32)


def profile_fit(rr, D, R0, sig0, r_bounds, s_bounds, hmax, coarse=False):
    """角度平均の動径プロファイルに  P(rho) * 0.5 erfc((r - R)/(sigma sqrt2))  を当てはめ、(R, sigma) を返す。
    P は rho の偶数次多項式（rho^0..rho^8）。(R, sigma) 以外は線形なので、変数分離で解く。"""
    hbin = 0.25
    nb = int(math.ceil(hmax / hbin)) + 2
    pos = rr / hbin
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    ok = (i0 >= 0) & (i0 < nb - 1)
    i0, f, Dv = i0[ok], f[ok], D[ok]
    sw_ = np.bincount(i0, 1 - f, nb) + np.bincount(i0 + 1, f, nb)
    sd_ = np.bincount(i0, (1 - f) * Dv, nb) + np.bincount(i0 + 1, f * Dv, nb)
    good = sw_ > 1.0
    if good.sum() < 12:
        return None
    rb = (np.arange(nb) * hbin)[good]
    yb = sd_[good] / sw_[good]
    wb = np.sqrt(sw_[good])
    yw = yb * wb
    sq2 = math.sqrt(2.0)

    def resid(p):
        R, sg = p
        E = 0.5 * erfc((rb - R) / (sg * sq2))
        B = np.stack(radial_cols(rb / R), 1) * (E * wb)[:, None]
        M = B.T @ B
        M += (1e-10 * np.trace(M) / N_POLY) * _EYE5
        coef = safe_solve(M, B.T @ yw)
        return B @ coef - yw

    lo = np.array([r_bounds[0], s_bounds[0]])
    hi = np.array([r_bounds[1], s_bounds[1]])
    x0 = np.array([R0, sig0])
    if coarse:
        # (R, sigma) の粗い格子探索から始める（局所解に落ちないように、縁のにじみの大小をまたぐ）
        best = None
        for sg in (0.6, 1.3, 2.6, 5.0):
            if not (lo[1] <= sg <= hi[1]):
                continue
            for k in (-0.3, 0.2, 0.7, 1.2):
                R = R0 - k * sg
                if not (lo[0] <= R <= hi[0]):
                    continue
                c = float((resid((R, sg)) ** 2).sum())
                if best is None or c < best[0]:
                    best = (c, R, sg)
        if best is not None:
            x0 = np.array([best[1], best[2]])
    x = np.clip(x0, lo + 1e-6, hi - 1e-6)
    return tuple(lm_fit(resid, x, lo, hi))


def edge_fit_channels(rr, D, pm, R, hmax):
    """輝度で (R, sigma) を当てはめてから、チャンネルごとに磨く。戻り値 (radii[3], sigmas[3]) または None。"""
    Dl = luma3(D)
    fit_l = profile_fit(rr[pm], Dl[pm], R, 1.0, (R - 0.1 * R - 1.5 - 4.0, R + 0.1 * R + 1.5),
                        (0.25, min(8.0, 0.35 * R)), hmax, coarse=True)
    if fit_l is None:
        return None
    Rl, sl = fit_l
    radii, sigmas = [], []
    for c in range(3):
        fc = profile_fit(rr[pm], D[..., c][pm], Rl, sl, (Rl - 0.05 * Rl - 1.0, Rl + 0.05 * Rl + 1.0),
                         (0.25, min(8.0, 0.35 * R)), hmax)
        if fc is None:
            fc = (Rl, sl)
        radii.append(fc[0])
        sigmas.append(fc[1])
    return radii, sigmas


@dataclass
class _Frame:
    """玉ボケ周辺（1.5 R + 4 px）の ROI。D = 入力 - 外側リングで決めた背景の平面。"""
    box: tuple                    # (by0, by1, bx0, bx1) 画像座標
    lcx: float                    # ROI 内の中心
    lcy: float
    rr: np.ndarray                # 中心からの距離
    th: np.ndarray                # 中心まわりの角度
    clip: np.ndarray              # 白飛び画素
    others: np.ndarray            # 隣の玉ボケの内側・非有限の画素
    bad: np.ndarray               # 当てはめに使わない画素（白飛びの 1 px 外側まで + others）
    D: np.ndarray                 # (h, w, 3)


def _frame(img, g, neighbors, clip_levels, cfg):
    H, W = img.shape[:2]
    cx, cy, R = g.cx, g.cy, g.R
    half_big = int(math.ceil(1.5 * R)) + 4
    by0, by1, bx0, bx1 = roi_box(cx, cy, half_big, (H, W))
    I = img[by0:by1, bx0:bx1, :3]
    h, w = I.shape[:2]
    lcx, lcy = cx - bx0, cy - by0
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = gx - np.float32(lcx), gy - np.float32(lcy)
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    clip = clip_mask(I, clip_levels, cfg.detect.clip_rel)
    clip_d = cv2.dilate(clip.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) if clip.any() else clip
    others = np.zeros((h, w), bool)
    for (nx, ny, nR) in neighbors:
        if math.hypot(nx - cx, ny - cy) < nR + 1.5 * R + 4:
            others |= np.hypot(gx - np.float32(nx - bx0), gy - np.float32(ny - by0)) < (nR + 2.0)
    finite = np.isfinite(I).all(axis=2)
    others = others | ~finite
    bad = clip_d | others

    # 背景平面（外側リング 1.15R-1.45R）
    ring = (rr >= 1.15 * R) & (rr <= 1.45 * R) & ~bad
    D = np.empty((h, w, 3), np.float32)
    for c in range(3):
        coef = plane_fit(gx[ring], gy[ring], I[..., c][ring], lcx, lcy, R)
        bg = coef[0] + coef[1] * (gx - lcx) / R + coef[2] * (gy - lcy) / R
        D[..., c] = np.nan_to_num(I[..., c] - bg.astype(np.float32))
    return _Frame((by0, by1, bx0, bx1), lcx, lcy, rr, th, clip, others, bad, D)


def _visible_sector(ray_inlier, th, n_rays):
    """縁が見えている角度範囲（放射線 1 本ぶん広げる）の画素。"""
    rv = ray_inlier | np.roll(ray_inlier, 1) | np.roll(ray_inlier, -1)
    return rv[np.minimum(((th % (2 * math.pi)) / (2 * math.pi) * n_rays).astype(np.int32), n_rays - 1)]


def _support_maps(g, fr):
    """支持域マスクを ROI へ貼り、円でない支持域では縁からの距離 d_b を作る（円なら inf）。"""
    h, w = fr.rr.shape
    by0, by1, bx0, bx1 = fr.box
    M_big = np.zeros((h, w), bool)
    mby0, mby1, mbx0, mbx1 = g.mask_box
    iy0, iy1 = max(by0, mby0), min(by1, mby1)
    ix0, ix1 = max(bx0, mbx0), min(bx1, mbx1)
    if iy1 > iy0 and ix1 > ix0:
        M_big[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0] = g.mask[iy0 - mby0:iy1 - mby0, ix0 - mbx0:ix1 - mbx0]
    if g.circular:
        d_b = np.full((h, w), np.inf, np.float32)
    else:
        d_b = cv2.distanceTransform(M_big.astype(np.uint8), cv2.DIST_L2, 3) - 0.5
    return M_big, d_b


def _channel_models(Dt, rrt, tht, badt, d_bt, radii, sigmas, circular, cfg):
    """チャンネルごとの滑らかなモデル K = P E と残差テクスチャ t。戻り値 (P, K, tmap, vmap, coefs) または None（画素不足）。"""
    ht, wt = Dt.shape[:2]
    P = np.zeros((3, ht, wt), np.float32)
    K = np.zeros((3, ht, wt), np.float32)
    tmap = np.zeros((3, ht, wt), np.float32)
    vmap = np.zeros((3, ht, wt), bool)
    coefs = []
    max_pixels = cfg.model.fit_max_pixels
    for c in range(3):
        Rc, sc = radii[c], sigmas[c]
        E = edge_profile(rrt, Rc, sc)
        lim = max(1.5, 1.8 * sc)
        sel = (rrt <= Rc - 0.5) & ~badt & (d_bt >= lim)
        if sel.sum() < 40:
            return None
        idx = np.flatnonzero(sel.ravel())
        if idx.size > max_pixels:
            idx = idx[::int(math.ceil(idx.size / max_pixels))]
        rho = (rrt.ravel()[idx] / Rc).astype(np.float64)
        A = basis(rho, tht.ravel()[idx].astype(np.float64)) * E.ravel()[idx][:, None]
        y = Dt[..., c].ravel()[idx].astype(np.float64)
        w0 = E.ravel()[idx].astype(np.float64) ** 2
        coef = huber_lstsq(A, y, w0)
        coefs.append(coef)
        zone = rrt <= Rc + 4.0 * sc + 1.0
        rho_all = (rrt[zone] / Rc).astype(np.float64)
        Pz = np.maximum(basis(rho_all, tht[zone].astype(np.float64)) @ coef, 0.0)
        P[c][zone] = Pz
        K[c] = P[c] * E
        d_edge = (Rc - rrt)
        d_edge = np.minimum(d_edge, d_bt) if not circular else d_edge
        Kref = float(np.median(K[c][sel])) if sel.any() else 0.0
        v = sel & (K[c] > 0.15 * Kref) & (d_edge >= max(1.0, sc)) & (E >= 0.84)
        t = np.zeros((ht, wt), np.float32)
        t[v] = np.clip(Dt[..., c][v] / K[c][v] - 1.0, -0.6, 0.6)
        tmap[c], vmap[c] = t, v
    return P, K, tmap, vmap, coefs


def _fit_disc_model_impl(img, g, neighbors, clip_levels, cfg):
    """玉ボケ 1 個の滑らかなモデル当てはめ（チャンネル別）。dict を返す。失敗時 (None, reason)。"""
    R = g.R
    fr = _frame(img, g, neighbors, clip_levels, cfg)
    M_big, d_b = _support_maps(g, fr)

    # (R, sigma): 輝度で当てはめ -> チャンネルで磨く
    hmax = min(R + 14.0, 1.45 * R - 1.0)
    pm = (fr.rr <= hmax) & _visible_sector(g.ray_inlier, fr.th, cfg.geometry.n_rays) & ~fr.bad
    ef = edge_fit_channels(fr.rr, fr.D, pm, R, hmax)
    if ef is None:
        return None, "profile"
    radii, sigmas = ef

    # タイトな ROI（支持域 + 縁のにじみ）
    h, w = fr.rr.shape
    by0, _, bx0, _ = fr.box
    tb = int(math.ceil(max(rc + 4.0 * sc for rc, sc in zip(radii, sigmas)))) + 2
    ty0, ty1, tx0, tx1 = roi_box(fr.lcx, fr.lcy, tb, (h, w))
    sl_ = (slice(ty0, ty1), slice(tx0, tx1))
    Dt, rrt = fr.D[sl_], fr.rr[sl_]
    models = _channel_models(Dt, rrt, fr.th[sl_], fr.bad[sl_], d_b[sl_], radii, sigmas, g.circular, cfg)
    if models is None:
        return None, "few_pixels"
    P, K, tmap, vmap, coefs = models
    return {
        "box_img": (by0 + ty0, by0 + ty1, bx0 + tx0, bx0 + tx1),
        "center_box": (fr.lcx - tx0, fr.lcy - ty0),
        "radii": radii, "sigmas": sigmas, "coefs": coefs,
        "K": K, "P": P, "t": tmap, "v": vmap,
        "D": np.ascontiguousarray(Dt.transpose(2, 0, 1)), "rr": rrt, "pm": pm[sl_] & (rrt <= hmax),
        "hmax": hmax, "d_b": d_b[sl_], "circular": g.circular, "R_geom": R,
        "others": fr.others[sl_], "clip_box": fr.clip[sl_], "mask_box_arr": M_big[sl_],
    }, None


def fit_disc_model(img, g, neighbors, clip_levels, cfg):
    try:
        return _fit_disc_model_impl(img, g, neighbors, clip_levels, cfg)
    except DEGENERATE_ERRORS:
        return None, "error"
