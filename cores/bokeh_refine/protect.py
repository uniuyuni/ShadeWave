"""筋の保護（評議会 4、2026-12-04、v23b）: 補正済みの出力に後から掛ける。
1. opus 案: 入力の細い直線（髪・小枝）で、玉の輪郭を内から外へ越え、玉の中心のまわりの円に沿わないものを見つけ、
   細い線（2 の線のマスク）としても見つかるもの（3.27.2）だけについて、その中の補正 D = out - img を外側からの正規化畳み込みで埋める（筋は入力のコントラストのまま、下の平坦化は続く）。玉ごとに光量（1.1R）を戻す。
2. fable 案: 細い谷・尾根の線が弧に沿って並ぶ所（髪・小枝・覆われた玉）で、補正の利得を外側からなめらかに補間する。覆われた玉は低域だけ残す。
3. パイプラインが変えていない画素（out == img）は out のまま戻す（fable 案の補間は玉の外の文字の線にも補正を広げていた。T16 で 13221 画素）。"""
import math, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from . import native
from .util import Yf

_KC = {}


def _Y709(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


# ---------------------------------------------------------------- opus 案
def _kern(th, sv, su):
    k_ = (th, sv, su)
    if k_ not in _KC:
        h = int(np.ceil(3 * max(sv, su))); y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32); u = x * np.cos(th) + y * np.sin(th); v = -x * np.sin(th) + y * np.cos(th)
        k = (v ** 2 / sv ** 2 - 1) / sv ** 2 * np.exp(-v ** 2 / (2 * sv ** 2)) * np.exp(-u ** 2 / (2 * su ** 2)); k -= k.mean(); k /= np.sqrt((k ** 2).sum())
        _KC[k_] = k.astype(np.float32)
    return _KC[k_]


def _line_k(th, su):
    k_ = ('l', th, su)
    if k_ not in _KC:
        h = int(np.ceil(2 * su)); y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32); u = x * np.cos(th) + y * np.sin(th); v = -x * np.sin(th) + y * np.cos(th)
        k = np.exp(-u ** 2 / (2 * su ** 2)) * np.exp(-v ** 2 / 0.5); _KC[k_] = (k / k.sum()).astype(np.float32)
    return _KC[k_]


def _line_map(Y, p):
    """対数輝度の線の応答（暗い線・明るい線とも）を、切り出しの応答の中央値を単位にしたもの。戻り (S, 方位の添字)"""
    L = np.log(np.maximum(Y.astype(np.float32), 1e-5)); best = np.full(L.shape, -1.0, np.float32); ang = np.zeros(L.shape, np.int16)
    for i in range(p.nth):
        r = np.abs(cv2.filter2D(L, -1, _kern(np.pi * i / p.nth, p.sv, p.su), borderType=cv2.BORDER_REPLICATE))
        up = r > best; best[up] = r[up]; ang[up] = i
    sc = float(np.median(best[best > 0])) + 1e-9; loc = np.zeros_like(best)
    # その画素自身の同じ方位の短い核の応答: 長い核はとても明るい曲がった縁のまわりにも割線状に反応する
    short = [_kern(np.pi * i / p.nth, p.sv, p.su_loc) for i in range(p.nth)]
    if native.enabled(): loc = np.abs(native.dirconv(L, ang, np.stack(short)))
    else:
        for i in range(p.nth):
            sel = ang == i
            if sel.any(): loc[sel] = np.abs(cv2.filter2D(L, -1, short[i], borderType=cv2.BORDER_REPLICATE))[sel]
    loc /= float(np.median(loc)) + 1e-9
    best = np.where(loc >= p.t_loc, best, 0)
    return best / sc, ang


def _ball_mask(Y, ox, oy, R, p, others, fine=None):
    """fine: 細い線のマスク (fable 案の _strand_mask > 0.5)。渡すと、線の成分のうち、その fine_min 以上が細い線でもあるものだけを筋とする。
    others: 切り出し座標の既知の玉 (x, y, R)。線がそれらの円（r < tan_r R_j）に沿う画素は落とす。"""
    S, ang = _line_map(Y, p)
    yy, xx = np.mgrid[:Y.shape[0], :Y.shape[1]]; rx_, ry_ = xx - ox, yy - oy; rr = np.hypot(rx_, ry_) / R
    th = np.pi * ang / p.nth; rcos = np.abs(np.cos(th) * rx_ + np.sin(th) * ry_) / np.maximum(np.hypot(rx_, ry_), 1e-6)      # 0 = 接線方向（輪）
    tan = rcos < p.rad_cos
    Hc, Wc = tan.shape
    for bx, by, bR in others:                           # 円（r < tan_r R_j）の外接矩形の中だけ計算する（外では条件が偽）
        e = p.tan_r * bR
        ya, yb, xa, xb = max(int(math.floor(by - e)), 0), min(int(math.ceil(by + e)) + 1, Hc), max(int(math.floor(bx - e)), 0), min(int(math.ceil(bx + e)) + 1, Wc)
        if ya >= yb or xa >= xb: continue
        b_ = (slice(ya, yb), slice(xa, xb))
        qx, qy = xx[b_] - bx, yy[b_] - by; qn = np.maximum(np.hypot(qx, qy), 1e-6); tan[b_] |= (qn < e) & (np.abs(np.cos(th[b_]) * qx + np.sin(th[b_]) * qy) / qn < p.rad_cos)
    tv = np.zeros(tan.shape, np.float32); lw = (S > p.t_lo).astype(np.float32); tf = tan.astype(np.float32) * lw      # 線に沿った投票: 輪は全長で接線、筋は 1 点の近くだけ
    along = [_line_k(np.pi * i / p.nth, p.su_v) for i in range(p.nth)]
    if native.enabled(): nu, de = native.dirconv(tf, ang, np.stack(along), lw); tv = nu / np.maximum(de, 1e-3)
    else:
        for i in range(p.nth):
            sel = ang == i
            if sel.any(): tv[sel] = (cv2.filter2D(tf, -1, along[i], borderType=cv2.BORDER_REPLICATE) / np.maximum(cv2.filter2D(lw, -1, along[i], borderType=cv2.BORDER_REPLICATE), 1e-3))[sel]
    nt = tv < p.tan_vote
    hi = (S > p.t_hi) & nt; lo = ((S > p.t_lo) & nt).astype(np.uint8)
    n, lab, stt, _ = cv2.connectedComponentsWithStats(lo, connectivity=8); keep = np.zeros(lo.shape, bool)
    for k in range(1, n):                               # 各成分はその外接矩形の中だけで調べる
        bx_, by_, bw_, bh_ = stt[k, :4]; b_ = (slice(by_, by_ + bh_), slice(bx_, bx_ + bw_))
        cm = lab[b_] == k; rrb = rr[b_]
        if not (cm & hi[b_]).any(): continue
        rin = cm & (rrb < p.r_in); rout = cm & (rrb > p.r_out)
        if not rin.any(): continue
        span = float(np.hypot(bw_ - 1, bh_ - 1)) / R; ext = (rrb[cm].max() - p.r_out) * R
        if not (rout.any() and ext >= p.ext * R and span >= p.minlen): continue
        # 玉の核・縁の弧・隣の玉との境目がつながると、玉を横切る筋に見える。これらはぼけていて、細い線としては見つからない
        if fine is not None and float(fine[b_][cm].mean()) < p.fine_min: continue
        keep[b_] |= cm
    if p.dil: keep = cv2.dilate(keep.astype(np.uint8), np.ones((2 * p.dil + 1,) * 2, np.uint8)) > 0
    return keep


def protect_lines(img, out, balls, p, fine=None):
    """fine: 画像全体の細い線のマスク（_ball_mask）。img, out: (H,W,3)。balls: [{cx,cy,R}]（段階 1 で残した玉＋輪型補正した玉）。"""
    H, W = img.shape[:2]; out2 = np.array(out, dtype=np.float32, copy=True)
    def crop(b):
        cx, cy, R = b['cx'], b['cy'], b['R']; h = int(np.ceil(1.6 * R + 3 * p.su + 8)); ix, iy = int(round(cx)), int(round(cy))
        y0, y1, x0, x1 = max(iy - h, 0), min(iy + h + 1, H), max(ix - h, 0), min(ix + h + 1, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]; inb = np.hypot(xx - cx, yy - cy) < 1.25 * R
        return h, y0, y1, x0, x1, yy, xx, inb
    def mask(b, h, y0, x0, I):
        cx, cy = b['cx'], b['cy']
        oth = [(o['cx'] - x0, o['cy'] - y0, o['R']) for o in balls if abs(o['cx'] - cx) < h + 2 * o['R'] and abs(o['cy'] - cy) < h + 2 * o['R']]
        return _ball_mask(_Y709(I), cx - x0, cy - y0, b['R'], p, oth, None if fine is None else fine[y0:y0 + I.shape[0], x0:x0 + I.shape[1]])
    # 玉ごとのマスクは入力だけで決まるので、補正のある玉（保護前の出力で判定）の分を先に並列で作る。当てはめは従来どおり順に（切り出しが重なるため）
    for i in range(p.nth):                              # 核のキャッシュを先に埋める（スレッドから書かない）
        _kern(np.pi * i / p.nth, p.sv, p.su); _kern(np.pi * i / p.nth, p.sv, p.su_loc); _line_k(np.pi * i / p.nth, p.su_v)
    def pre(j):
        b = balls[j]; h, y0, y1, x0, x1, yy, xx, inb = crop(b)
        if not (np.abs(out2[y0:y1, x0:x1] - np.asarray(img[y0:y1, x0:x1], np.float32)).max(-1)[inb] > 0).any(): return None
        return mask(b, h, y0, x0, np.asarray(img[y0:y1, x0:x1], np.float32))
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        masks = list(ex.map(pre, range(len(balls))))
    for j, b in enumerate(balls):
        cx, cy, R = b['cx'], b['cy'], b['R']; h, y0, y1, x0, x1, yy, xx, inb = crop(b)
        I = np.asarray(img[y0:y1, x0:x1], np.float32); D = out2[y0:y1, x0:x1] - I
        if not (np.abs(D).max(-1)[inb] > 0).any(): continue
        m = masks[j] if masks[j] is not None else mask(b, h, y0, x0, I); masks[j] = None; m &= inb
        if not m.any(): continue
        w = (~m).astype(np.float32); gw = cv2.GaussianBlur(w, (0, 0), p.nc_sig)
        for c in range(3):
            Di = cv2.GaussianBlur(D[..., c] * w, (0, 0), p.nc_sig) / np.maximum(gw, 1e-6); D[..., c] = np.where(m, Di, D[..., c])
        o = I + D
        # この玉の輝度の光量（1.1R）を保護前の値に戻す（なめらかな乗算のドーム。色比を保つ）
        rr = np.hypot(xx - cx, yy - cy) / (1.1 * R); w = np.clip(1 - rr ** 2, 0, None).astype(np.float32); Yo, Yb = _Y709(o), _Y709(out2[y0:y1, x0:x1]); din = rr < 1
        g = float((Yb[din].sum() - Yo[din].sum()) / max((w * Yo)[din].sum(), 1e-12)); o = o * (1 + g * w)[..., None]
        out2[y0:y1, x0:x1] = o
    return out2


# ---------------------------------------------------------------- fable 案
def _hess(Lg, sg):
    g = cv2.GaussianBlur(Lg, (0, 0), sg)
    gxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)/4*sg**2; gyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)/4*sg**2; gxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)/4*sg**2
    m = 0.5*(gxx+gyy); d = np.sqrt(0.25*(gxx-gyy)**2+gxy**2); th = 0.5*np.arctan2(2*gxy, gxx-gyy)   # th: + の固有値の法線
    return m+d, m-d, th


def _line_fields(Y, p):
    """細い暗い線（谷）と明るい線（尾根）の強さ（対数輝度）: 細かい尺度の最大。粗い尺度の方が強い所（ぼけた太い構造）は 0。戻り [(V, 線の向き)]（谷, 尾根）"""
    Lg = np.log(np.maximum(Y, 1e-4)).astype(np.float32); res = []; c1, c2, _ = _hess(Lg, p.sg_c)
    hs = {sg: _hess(Lg, sg) for sg in p.sgs}                  # 谷・尾根で同じ尺度のヘッセを使い回す（同じ入力・同じ計算）
    for pol in (0, 1):
        V = TH = None
        for sg in p.sgs:
            l1, l2, th = hs[sg]
            if pol == 0: v = np.maximum(l1 - 0.5*np.abs(l2), 0); t = th + np.pi/2
            else: v = np.maximum(-l2 - 0.5*np.abs(l1), 0); t = th
            if V is None: V, TH = v, t
            else: s = v > V; V = np.where(s, v, V); TH = np.where(s, t, TH)
        vc = np.maximum(c1 - 0.5*np.abs(c2), 0) if pol == 0 else np.maximum(-c2 - 0.5*np.abs(c1), 0)
        res.append((np.where(V > p.thin*vc, V, 0), TH))
    return res


def _kernel(L, ang, kappa, wk):
    """長さ L・幅 wk・中心での向き ang・曲率 kappa の弧（アンチエイリアス）"""
    h = L//2 + 2; k = np.zeros((2*h+1, 2*h+1), np.float32); s = np.linspace(-L/2, L/2, 4*L)
    x = s; y = 0.5*kappa*s*s; c, sn = math.cos(ang), math.sin(ang)
    X = c*x - sn*y + h; Yc = sn*x + c*y + h
    pts = np.stack([X, Yc], 1).reshape(-1, 1, 2); cv2.polylines(k, [np.round(pts*16).astype(np.int32)], False, 1.0, wk, cv2.LINE_AA, 4)
    return k


def _strand_cov(V, TH, L, kappa0, p):
    """各画素を通る長さ L の弧（曲率 -k0, 0, k0）のうち、向きのそろった線の画素で覆われる割合の最大"""
    B = V > p.t_lo; C = np.zeros(V.shape, np.float32); n = p.nth
    def part(ii):                                       # 方位ごとに独立。スレッドごとに最大をとり、最後に合わせる（最大は順序によらない）
        Cp = np.zeros(V.shape, np.float32)
        for i in ii:
            a = math.pi*i/n; dd = np.abs(((TH - a + np.pi/2) % np.pi) - np.pi/2)
            Bt = (B & (dd < math.radians(p.dth))).astype(np.float32)
            Bd = cv2.dilate(Bt, np.ones((p.wk, p.wk), np.uint8))          # 線を横方向に太らせ、細い弧に沿って平均
            for kq in (-kappa0, 0.0, kappa0):
                thin = _kernel(L, a, kq, 1); norm = float(thin.sum())
                c = cv2.filter2D(Bd, cv2.CV_32F, thin/norm, borderType=cv2.BORDER_CONSTANT)
                Cp = np.maximum(Cp, np.where(Bt > 0, c, 0))
        return Cp
    nw = min(os.cpu_count() or 1, n)
    with ThreadPoolExecutor(nw) as ex:
        for Cp in ex.map(part, [range(t, n, nw) for t in range(nw)]):
            C = np.maximum(C, Cp)
    return C


_Y_MIN = 1e-4      # これ以下（と負）の輝度の画素は利得を 1 にする。検出の log 輝度の下限 l_floor と同じ値。実写 4 枚の輝度の最小は 1.8e-4 以上
_NEED_PAD = 66      # マスクが要る所: 補正のある画素から gp の最大のぼかし（sg_fill 16 の 4σ = 64px）の外まで
_SUP_PAD = 64       # マスクの計算の支え: ヘッセ（σ2.5 の 4σ＋Sobel = 11）＋dilate 1＋弧の核（L ≤ 61 で半幅 32）＋dilate 1＋σ1 の 4σ = 49 に余裕


def _concentric(V, TH, cs, p, pc):
    """年輪の線: 線（V > t_lo）のうち、玉の中心まわりの円に沿うもの。cs は箱の座標の玉 (x, y, R)、pc は config.ProtectLines。
    protect_lines の _ball_mask と同じ判定：向き TH が動径とほぼ直交（|cos| < rad_cos、r < tan_r R）な画素を、線に沿って投票（核 su_v）し、
    その割合が tan_vote 以上で、かつ線の成分がどれかの玉の r_out R の円の中に収まるなら年輪（輪は全長で接線で玉の中に閉じる。
    まっすぐな筋は中心に最も近い 1 点の近くだけ接線、曲がった筋も玉の縁の外へ続く）。戻り bool"""
    H, W = V.shape; lw = (V > p.t_lo).astype(np.float32); tan = np.zeros((H, W), bool); c, s_ = np.cos(TH), np.sin(TH)
    yy, xx = np.mgrid[:H, :W]
    for bx, by, bR in cs:                               # 円（r < tan_r R）の外接矩形の中だけ
        e = pc.tan_r * bR
        ya, yb, xa, xb = max(int(math.floor(by - e)), 0), min(int(math.ceil(by + e)) + 1, H), max(int(math.floor(bx - e)), 0), min(int(math.ceil(bx + e)) + 1, W)
        if ya >= yb or xa >= xb: continue
        b_ = (slice(ya, yb), slice(xa, xb)); qx, qy = xx[b_] - bx, yy[b_] - by; qn = np.maximum(np.hypot(qx, qy), 1e-6)
        tan[b_] |= (qn < e) & (np.abs(c[b_] * qx + s_[b_] * qy) / qn < pc.rad_cos)
    if not tan.any(): return tan
    tf = tan.astype(np.float32) * lw; ang = np.round((TH % np.pi) / (np.pi / pc.nth)).astype(int) % pc.nth; tv = np.zeros((H, W), np.float32)
    for i in range(pc.nth):
        sel = (ang == i) & (lw > 0)
        if sel.any(): k = _line_k(np.pi * i / pc.nth, pc.su_v); tv[sel] = (cv2.filter2D(tf, -1, k, borderType=cv2.BORDER_REPLICATE) / np.maximum(cv2.filter2D(lw, -1, k, borderType=cv2.BORDER_REPLICATE), 1e-3))[sel]
    cand = (lw > 0) & (tv >= pc.tan_vote)
    if not cand.any(): return cand
    # 輪は玉の中に収まる。線の成分が玉の縁の外（r > r_out R、protect_lines と同じ）まで続くなら、玉を横切る筋（曲がった髪など）として残す
    n, lab, stt, _ = cv2.connectedComponentsWithStats(lw.astype(np.uint8), connectivity=8); ring = np.zeros((H, W), bool)
    bxs, bys, rs = np.array(cs, np.float64).T; rs = pc.r_out * rs
    for k in np.unique(lab[cand]):
        bx_, by_, bw_, bh_ = stt[k, :4]
        # 成分が円に収まるなら、外接矩形の 4 辺も中心から半径以内にある。画素ごとに調べる玉をこれで絞る（全部の玉を調べると、成分の数 × 玉の数で遅くなる）
        near = np.flatnonzero((bxs - bx_ <= rs) & (bx_ + bw_ - 1 - bxs <= rs) & (bys - by_ <= rs) & (by_ + bh_ - 1 - bys <= rs))
        if not len(near): continue
        b_ = (slice(by_, by_ + bh_), slice(bx_, bx_ + bw_)); cm = lab[b_] == k; py, px = np.nonzero(cm); px = px + bx_; py = py + by_
        if any(np.hypot(px - bxs[i], py - bys[i]).max() <= rs[i] for i in near): ring[b_] |= cm
    return cand & ring


def _strand_mask(img, balls, p, out=None, pc=None):
    """pc（config.ProtectLines）を渡すと、玉の中心まわりの円に沿う線（年輪）は筋としない（_concentric）。
    out を渡すと、補正のある画素（と各玉の 1.3R の箱）から _NEED_PAD 以内だけを、_SUP_PAD の余白を付けた箱ごとに計算する（ほかは 0）。
    数式としては全画像と同じ値。ただし filter2D は大きな核を DFT で畳み込むため、箱の大きさで丸めが変わる（相対 1e-6 程度を許す、設計で承認）。"""
    Y = Yf(img).astype(np.float32); Rm = float(np.median([b['R'] for b in balls])) if balls else 18.0
    if out is None:
        return _strand_mask_Y(Y, Rm, p, [(b['cx'], b['cy'], b['R']) for b in balls], pc)
    H, W = Y.shape; need = (np.abs(np.asarray(out) - np.asarray(img)).max(-1) > 0)
    for b in balls:
        h = int(1.3*b['R']) + 3; cx, cy = int(round(b['cx'])), int(round(b['cy']))
        need[max(cy-h, 0):cy+h+1, max(cx-h, 0):cx+h+1] = True
    need = cv2.dilate(need.astype(np.uint8), np.ones((2*_NEED_PAD+1,)*2, np.uint8))
    n, lab, stt, _ = cv2.connectedComponentsWithStats(need, connectivity=8); M = np.zeros((H, W), np.float32)
    for k in range(1, n):
        x, y, w, h = stt[k, :4]; y0, y1, x0, x1 = max(y-_SUP_PAD, 0), min(y+h+_SUP_PAD, H), max(x-_SUP_PAD, 0), min(x+w+_SUP_PAD, W)
        cs = [(b['cx'] - x0, b['cy'] - y0, b['R']) for b in balls if x0 - 2 * b['R'] < b['cx'] < x1 + 2 * b['R'] and y0 - 2 * b['R'] < b['cy'] < y1 + 2 * b['R']]
        Mk = _strand_mask_Y(Y[y0:y1, x0:x1], Rm, p, cs, pc); inn = lab[y0:y1, x0:x1] == k
        M[y0:y1, x0:x1][inn] = Mk[inn]
    return M


def _strand_mask_Y(Y, Rm, p, cs=(), pc=None):
    L = int(np.clip(p.Lk*Rm, p.Lmin, p.Lmax)) | 1; kappa0 = p.kap/Rm; M = np.zeros(Y.shape, np.float32)
    for V, TH in _line_fields(Y, p):
        if pc is not None and len(cs): V = np.where(_concentric(V, TH, cs, p, pc), np.float32(0), V)
        C = _strand_cov(V, TH, L, kappa0, p); M = np.maximum(M, (C >= p.cov).astype(np.float32))
    k = 2*p.dil+1; M = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return np.clip(cv2.GaussianBlur(M, (0, 0), p.sg_m)*1.6, 0, 1)


def protect_strands(img, out, balls, p, M):
    """筋のマスクの中で、補正の利得を外側からのなめらかな補間に置き換える。M は _strand_mask の結果。"""
    Yin, Yo = Yf(img), Yf(out); lit = (Yin > _Y_MIN) & (Yo > _Y_MIN)          # 暗い・負の画素は利得 1（割り算が爆発しないように）
    Yi = np.maximum(Yin, 1e-6).astype(np.float32); g = np.where(lit, Yo/Yi, np.float32(1)).astype(np.float32); w = 1 - M
    gp = np.ones_like(g); done = np.zeros(g.shape, bool)
    for sg in p.sg_fill:                                      # マスクの外からの利得のなめらかな補間。マスクが太い所ほど粗く
        ws = cv2.GaussianBlur(w, (0, 0), sg); gs = cv2.GaussianBlur(g*w, (0, 0), sg)/np.maximum(ws, 1e-4); ok = (ws > 0.3) & ~done
        gp[ok] = gs[ok]; done |= ok
    g2 = g*(1-M) + gp*M; Z = np.zeros_like(M)
    Mb = M > 0.5; H_, W_ = M.shape
    for b in balls:                                            # 覆われた玉（筋が円盤の veil_f 以上）: 円盤全体で補正の低域だけ残す
        R = b['R']; h = int(1.3*R) + 3; cx, cy = int(round(b['cx'])), int(round(b['cy']))
        if cx - h < 0 or cy - h < 0 or cx + h + 1 > W_ or cy + h + 1 > H_: continue
        sl = (slice(cy-h, cy+h+1), slice(cx-h, cx+h+1)); yy, xx = np.mgrid[-h:h+1, -h:h+1]; r = np.hypot(xx - (b['cx']-cx), yy - (b['cy']-cy))/R
        f = float(Mb[sl][r < 1.0].mean())
        if f < p.veil_f: continue
        sg = p.veil_sg*R; ws = cv2.GaussianBlur(w[sl], (0, 0), sg); gl = np.where(ws > 0.05, cv2.GaussianBlur((g*w)[sl], (0, 0), sg)/np.maximum(ws, 1e-4), 1.0)
        z = np.clip((1.2 - r)/0.1, 0, 1).astype(np.float32); z = z*z*(3-2*z)
        g2[sl] = g2[sl]*(1-z) + gl*z; Z[sl] = np.maximum(Z[sl], z)
    for b in balls:                                            # 光量: 保護で動いた分を各玉に返す（円盤に一様な利得の加算、筋の芯は除く）
        R = b['R']; h = int(1.3*R) + 3; cx, cy = int(round(b['cx'])), int(round(b['cy']))
        if cx - h < 0 or cy - h < 0 or cx + h + 1 > M.shape[1] or cy + h + 1 > M.shape[0]: continue
        sl = (slice(cy-h, cy+h+1), slice(cx-h, cx+h+1)); yy, xx = np.mgrid[-h:h+1, -h:h+1]; r = np.hypot(xx - (b['cx']-cx), yy - (b['cy']-cy))/R
        m = r < 1.1; dfl = float(((g[sl] - g2[sl])*Yi[sl])[m].sum())
        if abs(dfl) < 1e-3*float(Yi[sl][m].sum()): continue
        z = np.clip((1.05 - r)/0.15, 0, 1).astype(np.float32); z = z*z*(3-2*z)*w[sl]; g2[sl] += dfl/max(float((z*Yi[sl])[m].sum()), 1e-9)*z; Z[sl] = np.maximum(Z[sl], (z > 0))
    M = np.maximum(M, Z)
    out2 = out*np.where(lit, g2/np.maximum(g, 1e-6), np.float32(1))[..., None]
    return np.where((M > 0)[..., None], out2, out).astype(out.dtype)


def protect(img, out, balls, cfg):
    """cfg: config.ProtectConfig。opus 案 → fable 案 → 変えていない画素は戻す。"""
    M = _strand_mask(img, balls, cfg.strands, out, cfg.lines)           # 細い線。両方の案で使う
    o1 = protect_lines(img, out, balls, cfg.lines, M > 0.5); o2 = protect_strands(img, o1, balls, cfg.strands, M)
    return np.where((np.abs(np.asarray(out) - np.asarray(img)).max(-1) > 0)[..., None], o2, out).astype(np.float32)
