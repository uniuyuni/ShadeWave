"""玉ボケらしさの証拠（旧 flat4.prep_ball4）。検出した円 (cx, cy, R) をそのまま外形とし、他の玉ボケは引かない。
レベル L は外形の内外の段差（加算モデルなので隣の台地は打ち消される）を、隣に隠れていない方位の中央値で決める。
弱い玉ボケの追加検出（overlap.detect_weak）の門と、veto（gates.veto_balls）の証拠に使う。"""
import math
import numpy as np, cv2
from .util import LUMA


def prep_ball4(img, d, nbrs, nm, clipm, gate):
    """gate: config.EvidenceGate（arc_min, cons_min, srough_max, rim_max）。戻り dict(L, arc_frac, cons, srough, nkn) か dict(skip=理由)。"""
    H, W = img.shape[:2]
    cx, cy, R = d.cx, d.cy, d.radius
    ext = 1.5 * R + 8
    x0, x1 = int(math.floor(cx - ext)), int(math.ceil(cx + ext) + 1)
    y0, y1 = int(math.floor(cy - ext)), int(math.ceil(cy + ext) + 1)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return dict(skip='edge')
    sub = img[y0:y1, x0:x1]
    Ysub = (sub @ LUMA).astype(np.float32)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    s = np.hypot(xs - cx, ys - cy) / R
    other = np.zeros(s.shape, bool)
    for (nx, ny, nr) in nbrs:
        if math.hypot(nx - cx, ny - cy) < R + nr + 8:
            other |= np.hypot(xs - nx, ys - ny) < nr + 3.0
    clipw = None
    if clipm is not None and clipm[y0:y1, x0:x1].any():
        clipw = cv2.dilate(clipm[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cxl, cyl = cx - x0, cy - y0
    nth = 72; th = np.arange(nth) * (2 * np.pi / nth)
    Yg = cv2.GaussianBlur(Ysub, (0, 0), 1.0)
    def samp(A, rr):
        return cv2.remap(A, (cxl + rr * np.cos(th)).astype(np.float32)[None], (cyl + rr * np.sin(th)).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
    ro = np.array([R + 3, R + 5, R + 7]); ri = np.array([R - 7, R - 5, R - 3])
    # 段差を乱すのは、隣の玉ボケの縁が測定帯 (R-8..R+8) を横切る方位と、飽和した画素のある方位
    oth = other.astype(np.float32)
    ins = np.stack([samp(oth, rr) > 0.5 for rr in list(ro) + list(ri) + [R - 2, R + 2]])
    hid = ins.any(0) & ~ins.all(0)
    if clipw is not None:
        cl_ = clipw.astype(np.float32)
        hid |= np.any([samp(cl_, rr) > 0.01 for rr in list(ro) + list(ri) + [R - 2, R + 2]], 0)
    pin = np.mean([samp(Ysub, r) for r in ri], 0); pout = np.mean([samp(Ysub, r) for r in ro], 0)
    step = pin - pout
    kn = ~hid
    if kn.sum() < 10:
        return dict(skip='hidden')
    L = float(np.median(step[kn]))
    if L <= 1e-5 or L < 8 * 0.75 * math.sqrt(nm[0] + nm[1] * max(L, 0)):
        return dict(skip='lvl')
    Sa = samp(Yg, R - 2.0) - samp(Yg, R + 2.0)
    Aq = np.clip((Sa / L - 0.25) / 0.35, 0, 1); Aq = Aq * Aq * (3 - 2 * Aq)
    arc_frac = float(Aq[kn].mean())
    nz_s = 0.75 * math.sqrt(nm[0] + nm[1] * max(float(np.median(pin[kn])), 0.0))            # 段差の測定雑音（暗い・弱い玉ボケでは雑音でばらつく）
    cons = float(((step[kn] > 0.55 * L - 2 * nz_s) & (step[kn] < 1.8 * L + 2 * nz_s)).mean())
    if gate.arc_min > 0 and arc_frac < gate.arc_min:
        return dict(skip='arc')
    if cons < gate.cons_min:
        return dict(skip='cons')                           # 外形の段差の高さが方位でそろっていない（葉・樹皮など、玉ボケでない円）
    dg = Yg - cv2.GaussianBlur(Ysub, (0, 0), 3.0)
    sa = (s > 1.15) & (s < 1.6) & ~other
    srough = float(1.4826 * np.median(np.abs(dg[sa]))) / L if sa.sum() > 40 else 0.0
    if srough > gate.srough_max:
        return dict(skip='surr')                           # 周りが細かい構造だらけ（玉ボケの滑らかな背景ではない）
    # 縁だけ明るく内部が暗い（丸い字形・リング）の除外: 方位の中央値の動径分布（隠れていない画素のみ）
    nb_ = 20; sbin = np.minimum((s / 1.5 * nb_).astype(int), nb_ - 1)
    val = ~other & (s < 1.5)
    p = np.full(nb_, np.nan)
    for j in range(nb_):
        m_ = val & (sbin == j)
        if m_.sum() >= 8: p[j] = np.median(Ysub[m_])
    sc_ = (np.arange(nb_) + 0.5) * 1.5 / nb_
    bgv = np.nanmedian(p[(sc_ > 1.2) & (sc_ < 1.5)]) if np.isfinite(p[(sc_ > 1.2) & (sc_ < 1.5)]).any() else np.nan
    cor = np.nanmedian(p[sc_ < 0.6]) if np.isfinite(p[sc_ < 0.6]).any() else np.nan
    if np.isfinite(bgv) and np.isfinite(cor) and cor - bgv > 1e-6 and np.isfinite(p[(sc_ > 0.7) & (sc_ < 1.0)]).any():
        if float((np.nanmax(p[(sc_ > 0.7) & (sc_ < 1.0)]) - bgv) / (cor - bgv)) > gate.rim_max:
            return dict(skip='rim')
    return dict(L=L, arc_frac=arc_frac, cons=cons, srough=srough, nkn=int(kn.sum()))
