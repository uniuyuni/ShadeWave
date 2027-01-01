"""玉ボケ補正の重い計算を C++（effect_backends/bokeh_refine_*.cpp）で行う版。

どの関数も、同じ名前の Python 版と引数・戻り値・値（ビット一致）が同じ。Python 版の計算を変えたら C++ も同じように変え、
tests/test_bokeh_refine_native.py で確かめる。ビルドしていなければ呼び出し元が Python 版を使う（enabled）。
ビルド: scripts/build_opencv_static.sh → pixi run install-effect-backends
"""
import ctypes
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage._filters import _gaussian_kernel1d
from scipy.spatial import cKDTree

from effect_backends.backend_utils import backend_preference, native_backend_enabled
from .flatten import calibrate_k
from .util import LUMA, Yf, clip_mask, noise_model

try:                                    # 名前を文字列で渡す optional_backend だと、配布版を作る PyInstaller が見つけられない
    from effect_backends import _bokeh_refine_cpu as _module
except ImportError:
    _module = None
_lib = None

_vp, _d, _i = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
_f, _dp, _ip, _u8 = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_double, ctypes.c_int, ctypes.c_ubyte))


def lib():
    """C の関数を持つライブラリ。ビルドしていなければ None。"""
    global _lib
    if _lib is None and _module is not None:
        L = ctypes.CDLL(_module.__file__)
        L.br_flat_ctx.restype = _vp; L.br_flat_ctx.argtypes = [_f, _i, _i, _vp, _d, _d, _dp]
        L.br_flat_ctx_free.argtypes = [_vp]
        L.br_flat_prep.argtypes = [_vp, _d, _d, _d, _dp, _i, _i, _i, _f, _vp, _d, _d, _d, ctypes.POINTER(_vp)]
        L.br_flat_free.argtypes = [_vp]
        L.br_flat_get.argtypes = [_vp, _dp]
        L.br_flat_put.argtypes = [_vp, _f, _i, _i]
        L.br_flat_finish.argtypes = [_vp, _vp, _i, _d, _d, _i, _i, _f, _f, _i, _dp, _dp]
        L.br_flat_accum.argtypes = [_vp, _f, _f, _i]
        L.br_flat_new_edge.argtypes = [_f, _f, _i, _i, _d, _d, _d, _dp, _dp]
        L.br_veto_one.argtypes = [_f, _i, _i, _d, _d, _d, _dp, _i, _d, _d, _dp, _dp, _dp]
        L.br_s1_one.argtypes = [_f, _i, _i, _dp, _i, _dp, _i, _i, _dp, _dp, _i, _dp]
        L.br_ring_correct.argtypes = [_f, _i, _i, _d, _d, _d, _dp, _i, _d, _d, _i, _d, _d, _dp, _dp, _ip, _f, _dp]
        L.br_dirconv.argtypes = [_f, _f, _i, _i, ctypes.POINTER(ctypes.c_short), _f, _i, _f, _f]
        L.br_edge_points.argtypes = [_f, _i, _i, _d, _d, _d, _d, _d, _i, _dp, _i, _d, _i, _d, _dp, _dp, _u8, _dp, _dp]
        L.br_ransac.argtypes = [_dp, _i, ctypes.POINTER(ctypes.c_int64), _i, _d, _d, _i, _d, _d, _d, _d, _dp, _u8]
        _lib = L
    return _lib


def enabled():
    """C++ 版で計算するか。PLATYPUS_BOKEH_REFINE_BACKEND=reference で Python 版に戻せる。"""
    return native_backend_enabled(_module, backend_preference("PLATYPUS_BOKEH_REFINE_BACKEND"))


def _fp(a): return None if a is None else a.ctypes.data_as(_f)
def _dpp(a): return a.ctypes.data_as(_dp)


# ---- 段階 1 (flatten)
_SKIP = ('ok', 'edge', 'ann', 'hidden', 'lvl', 'outline', 'edge_w', 'rim', 'arc', 'detail', 'trms')
_FLAT_KEYS = ('bg_gap', 'bg_w', 'nt', 'out_a0_lo', 'out_a0_hi', 'out_m1', 'out_m2', 'out_rms', 'rim_max', 'arc_min', 'shade_strength', 'pip_k0', 'pip_k1',
       'search_r', 'wide_r', 'wide_trust', 'ring_pen', 'ring_min_R', 'ring_min_expl', 'pip_zone', 'pip_rad', 'pip_sg', 'pip_k_sig', 'rim_strength',
       'rim_in0', 'rim_in1', 'sg_t', 'fade_px', 'lp_sigma', 'loose_taper', 'fmax', 'prot_k', 'prot_cap', 'prot_frac', 'prot_sigma', 'prot_dilate',
       'prot_min_area', 'max_prot_frac', 'trms_max', 'gate_iter', 'refine_passes', 'trms_res', 'trms_expl', 'rim_w_min', 'rim_max_hi', 'rim_big_R',
       'rim_edge_min', 'rim_arc_min')


def _flat_params(P):
    v = dict(P.__dict__) if not hasattr(P, '__dataclass_fields__') else {k: getattr(P, k) for k in P.__dataclass_fields__}
    v.update(out_a0_lo=P.out_a0[0], out_a0_hi=P.out_a0[1], pip_k0=P.pip_k[0], pip_k1=P.pip_k[1], rim_in0=P.rim_in[0], rim_in1=P.rim_in[1])
    return np.array([float(v[k]) for k in _FLAT_KEYS], np.float64)


class _St:
    """C++ の玉ボケ 1 個の状態（prep_ball の st）。Python 側は stage1 の並びに要る値だけ持つ。"""
    def __init__(self, h):
        self.h = h; g = np.empty(16); lib().br_flat_get(h, _dpp(g))
        self.x0, self.x1, self.y0, self.y1 = (int(x) for x in g[:4])
        self.d = dict(wide=tuple(g[4:7]), h=g[7], ux=g[8], uy=g[9], R=g[10]); self.c5 = g[11:16].copy()
    def __getitem__(self, k): return self.d[k]
    def __del__(self):
        if self.h: lib().br_flat_free(self.h); self.h = None


def stage1(img, discs, P, extra=(), nthreads=None):
    """flatten.stage1 と同じ戻り値 (out, done[(d, info)], skips[(d, 理由)], info)。"""
    L = lib(); nthreads = nthreads or os.cpu_count()
    img = np.ascontiguousarray(img, np.float32)
    H, W = img.shape[:2]; hn = math.hypot(W / 2, H / 2)
    nm = noise_model((img @ LUMA).astype(np.float32))
    out = img.copy()
    clipm = clip_mask(img); cm = None if clipm is None else np.ascontiguousarray(clipm, np.uint8)
    skips = []
    if not discs:
        return out, [], skips, dict(pipk=P.pip_k, ncal=0, crms=9.0, trust=True)
    Pv = _flat_params(P)
    ctx = L.br_flat_ctx(_fp(img), H, W, None if cm is None else cm.ctypes.data, nm[0], nm[1], _dpp(Pv))
    try:
        alld = list(discs) + list(extra)
        cxy0 = np.array([[d.cx, d.cy] for d in discs]); tree0 = cKDTree(cxy0)
        cxy = np.array([[d.cx, d.cy] for d in alld])
        ids_v = np.array([i for i, d in enumerate(alld) if i >= len(discs) or not d.reasons], np.intp)
        tree_v = cKDTree(cxy[ids_v])
        near = lambda p, r: [int(ids_v[k]) for k in tree_v.query_ball_point(p, r)]
        fld = lambda d: ((d.cx - W / 2) / hn, (d.cy - H / 2) / hn)
        models = {}; fail = {}
        NF = np.zeros((H, W), np.float32)

        def prep(d, nb, loose, NF_=None, own=None):
            fx, fy = fld(d); B = np.ascontiguousarray(nb, np.float64).reshape(-1, 3); h = _vp()
            r = L.br_flat_prep(ctx, float(d.cx), float(d.cy), float(d.radius), _dpp(B), len(B), int(loose), 0, _fp(NF_), own.h if own else None,
                               float(fx), float(fy), float(math.hypot(fx, fy)), ctypes.byref(h))
            return _St(h.value) if r == 0 else _SKIP[r]
        clean = {}; jobs = []
        for i, d in enumerate(alld):
            isorig = i < len(discs)
            cl_ = isorig and not d.reasons and d.overlap_frac < 0.35
            clean[i] = cl_
            if isorig and d.reasons:
                continue
            if cl_:
                nb = [(discs[j].cx, discs[j].cy, discs[j].radius) for j in tree0.query_ball_point(cxy0[i], 3 * d.radius + 60) if j != i]
            else:
                nb = [(alld[j].cx, alld[j].cy, alld[j].radius) for j in near(cxy[i], 3 * d.radius + 60) if j != i]
            jobs.append((i, d, nb, not cl_))
        with ThreadPoolExecutor(nthreads) as ex:                    # 1 回目の解析は玉ごとに独立
            R1 = list(ex.map(lambda j: prep(j[1], j[2], j[3]), jobs))
        for (i, d, nb, lo), st in zip(jobs, R1):
            if isinstance(st, str):
                fail[i] = st
            else:
                st.clean = clean[i]; models[i] = st; L.br_flat_put(st.h, _fp(NF), W, 1)
        pipk, ncal, crms = calibrate_k([s for i, s in models.items() if s.clean], P)
        trust = ncal < 30 or crms > 0.15 or not (0.0 < pipk[0] < 1.2 and 0.0 <= pipk[1] < 0.5)
        # 2. 再解析（NF を順に書き換えるので逐次）
        loose_ids = [i for i in range(len(alld)) if not (i < len(discs) and alld[i].reasons)]
        for it in range(P.refine_passes):
            for i in loose_ids:
                d = alld[i]
                nb = [(alld[j].cx, alld[j].cy, alld[j].radius) for j in near(cxy[i], 3 * d.radius + 60) if j != i and j not in models]
                own = models.get(i)
                st = prep(d, nb, not clean[i], NF, own)
                if isinstance(st, str) and clean[i] and own is not None:
                    continue
                if own is not None:
                    L.br_flat_put(own.h, _fp(NF), W, -1); del models[i]
                if isinstance(st, str):
                    fail[i] = st
                else:
                    fail.pop(i, None); st.clean = clean[i]; models[i] = st; L.br_flat_put(st.h, _fp(NF), W, 1)
        # 3. 年輪（玉ごとに独立）→ RF, NF2 は元の順に足す → 補正量（玉ごとに独立）→ 書き込みは元の順
        RF = np.zeros((H, W), np.float32); NF2 = np.zeros((H, W), np.float32)
        items = list(models.items()); ce = np.zeros(2)
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(lambda it: L.br_flat_finish(ctx, it[1].h, 1, pipk[0], pipk[1], int(trust), int(it[1].clean), None, None, 0, None, _dpp(ce)), items))
        for i, st in items:
            L.br_flat_accum(st.h, _fp(RF), _fp(NF2), W)

        def fin(it):
            i, st = it; f = np.empty((st.y1 - st.y0, st.x1 - st.x0)); c = np.zeros(2)
            r = L.br_flat_finish(ctx, st.h, 2, pipk[0], pipk[1], int(trust), int(st.clean), _fp(RF), _fp(NF2), 0, _dpp(f), _dpp(c))
            return r, f, c
        with ThreadPoolExecutor(nthreads) as ex:
            F2 = list(ex.map(fin, items))
        done = []
        for (i, st), (r, f, c) in zip(items, F2):
            if r:
                fail[i] = _SKIP[r]
            else:
                out[st.y0:st.y1, st.x0:st.x1] -= f[..., None] * img[st.y0:st.y1, st.x0:st.x1]
                done.append((alld[i], dict(f=f.astype(np.float32), box=(st.y0, st.y1, st.x0, st.x1), c5=st.c5, ce=(float(c[0]), float(c[1])))))
        # 4. 仕上げの門（各回の判定は玉ごとに独立）
        if done:
            Yi_ = (img @ LUMA).astype(np.float32); Yo_ = (out @ LUMA).astype(np.float32)
            alpha = [1.0] * len(done)
            def ne(k):
                d_, i_ = done[k]; c5 = np.ascontiguousarray(i_['c5'], np.float64); c = np.array(i_['ce'], np.float64)
                return L.br_flat_new_edge(_fp(Yi_), _fp(Yo_), H, W, float(d_.cx), float(d_.cy), float(d_.radius), _dpp(c5), _dpp(c)) == 1
            todo = list(range(len(done)))
            for it in range(P.gate_iter + 1):
                ks = [k for k in todo if alpha[k] > 0]
                with ThreadPoolExecutor(nthreads) as ex:
                    bad = [k for k, b in zip(ks, ex.map(ne, ks)) if b]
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
        models.clear()
        return out, done, skips, dict(pipk=pipk, ncal=ncal, crms=crms, trust=trust)
    finally:
        L.br_flat_ctx_free(ctx)


# ---- 取り消しと段階 1 の門 (gates)
def veto_balls(img, balls, c, ev):
    """gates.veto_balls と同じ。"""
    if not balls: return set()
    L = lib(); img = np.ascontiguousarray(img, np.float32); H, W = img.shape[:2]
    nm = noise_model(Yf(img).astype(np.float32))
    tr = cKDTree(np.array([[b['cx'], b['cy']] for b in balls]))
    gate = np.array([ev.arc_min, ev.cons_min, ev.srough_max, ev.rim_max], np.float64)
    vc = np.array([c.coh_min, c.rough_min, c.cons_min, c.sr_max], np.float64)
    fp = img.ctypes.data_as(_f)
    def one(i):
        b = balls[i]
        nb = np.ascontiguousarray([(balls[j]['cx'], balls[j]['cy'], balls[j]['R']) for j in tr.query_ball_point([b['cx'], b['cy']], 3 * b['R'] + 60) if j != i], np.float64).reshape(-1, 3)
        v = np.empty(5)
        r = L.br_veto_one(fp, H, W, float(b['cx']), float(b['cy']), float(b['R']), _dpp(nb), len(nb), nm[0], nm[1], _dpp(gate), _dpp(vc), _dpp(v))
        return r == 1
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, range(len(balls))))
    return {i for i, r in enumerate(res) if r}


def stage1_features(img, balls, others=()):
    """gates.stage1_features と同じ戻り (z, hp)。"""
    L = lib(); img = np.ascontiguousarray(img, np.float32); H, W = img.shape[:2]
    B = np.ascontiguousarray(np.array([[b['cx'], b['cy'], b['R']] for b in balls]).reshape(-1, 3), np.float64)
    A = np.ascontiguousarray(np.vstack([B, np.array(list(others)).reshape(-1, 3)]) if len(others) else B, np.float64)
    fp = img.ctypes.data_as(_f)
    def one(i):
        R = B[i, 2]; rng = np.random.default_rng(1)
        a = rng.uniform(0, 2 * np.pi, 200); dd = np.sqrt(rng.uniform((0.7 * R) ** 2, (4 * R) ** 2, 200))
        o = np.empty(2); L.br_s1_one(fp, H, W, _dpp(B), len(B), _dpp(A), len(A), i, _dpp(a), _dpp(dd), len(a), _dpp(o))
        return o
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, range(len(B))))
    z = np.array([o[0] for o in res]) if res else np.zeros(0); hp = np.array([o[1] for o in res]) if res else np.zeros(0)
    return z, hp


# ---- 輪型の補正 (ring)
_RING_KEYS = ('L_floor', 'clip_k', 'trms_max', 'arc_px', 'iso_r1', 'soft_px', 'hp_sig', 'sup0', 'sup_w', 'gate_k', 'gate_w', 'gate_arc', 'gate_r0', 'd_arc_bins',
      'gain_s1', 'gain_max', 'ecc_max', 'pip_sig', 'pip_rel', 'pip_rmin', 'pip_vm_s', 'pip_apply_s', 'halo_k', 'dome_s0', 'dome_r')
_TEXTURE_KEYS = ('hp2d', 'search_r', 'wide_r', 'wide_trust', 'ring_pen', 'min_expl', 'ring_min_R', 'pip_rad', 'cen_iter', 'cen_clip')
_REASON = (None, 'edge', 'profile', 'noimp%.2f', 'trms%.2f')


def ring_correct(f_in, cx, cy, R, nbrs, pipk, trust, nm, c):
    assert f_in.dtype == np.float32 and f_in.flags.c_contiguous
    H, W = f_in.shape[:2]
    P = np.array([float(getattr(c, k)) for k in _RING_KEYS] + [float(a) for a in c.alphas] + [float(c.val_min)], np.float64)
    T = np.array([float(getattr(c.texture, k)) for k in _TEXTURE_KEYS], np.float64)
    nb = np.ascontiguousarray(nbrs, np.float64).reshape(-1, 3)
    n = int(2 * (1.5 * R + 8) + 4) ** 2; d = np.empty(n, np.float32); box = np.zeros(4, np.int32); info = np.zeros(6)
    r = lib().br_ring_correct(_fp(f_in), H, W, float(cx), float(cy), float(R), _dpp(nb), len(nb), float(pipk[0]), float(pipk[1]), int(bool(trust)),
                                float(nm[0]), float(nm[1]), _dpp(P), _dpp(T), box.ctypes.data_as(_ip), _fp(d), _dpp(info))
    if r: return None, _REASON[r] % info[5] if '%' in _REASON[r] else _REASON[r]
    y0, y1, x0, x1 = (int(v) for v in box)
    pip = (float(info[1]), float(info[2]), float(info[3])) if info[4] else None
    return (y0, y1, x0, x1), d[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).copy(), dict(c_med=float(info[0]), pip=pip)


# ---- 検出の円の当てはめ (geometry, circle)
def edge_points(P, cx, cy, r_lo, r_hi, step, sigma_s, drop_w, n_rays, min_drop=0.15):
    """geometry.edge_points と同じ。step が np.float64（強い型）なら勾配の割り算と dl*step は float64（numpy の NEP 50 と同じ）。"""
    P = np.ascontiguousarray(P, np.float32); h, w = P.shape
    sd = max(sigma_s / step, 0.5); wts = np.ascontiguousarray(_gaussian_kernel1d(sd, 0, int(4.0 * float(sd) + 0.5))[::-1])
    strong = isinstance(step, np.floating)
    xs, ys, re, g = (np.empty(n_rays) for _ in range(4)); valid = np.empty(n_rays, np.uint8)
    ok = lib().br_edge_points(_fp(P), h, w, float(cx), float(cy), float(r_lo), float(r_hi), float(step), int(strong), _dpp(wts), len(wts),
                               float(drop_w), int(n_rays), float(min_drop), _dpp(xs), _dpp(ys), valid.ctypes.data_as(_u8), _dpp(re), _dpp(g))
    if not ok: return None
    return xs, ys, valid.astype(bool), re, g.astype(np.float32)


def ransac_circle(pts, r_hint, tol, rng, c_hint=None, n_iter=120, r_range=(0.5, 1.7)):
    """circle.ransac_circle と同じ（同じ乱数を引く）。"""
    n = len(pts)
    if n < 12:
        return None
    idx = np.ascontiguousarray(rng.integers(0, n, size=(n_iter, 3)), np.int64)
    pts = np.ascontiguousarray(pts, np.float64); c = np.empty(3); mask = np.empty(n, np.uint8)
    hx, hy = (float(c_hint[0]), float(c_hint[1])) if c_hint is not None else (0.0, 0.0)
    if not lib().br_ransac(_dpp(pts), n, idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), n_iter, float(r_hint), float(tol), int(c_hint is not None), hx, hy,
                            float(r_range[0]), float(r_range[1]), _dpp(c), mask.ctypes.data_as(_u8)):
        return None
    return np.float64(c[0]), np.float64(c[1]), np.float64(c[2]), mask.astype(bool)


# ---- 筋の保護の方位ごとの畳み込み (protect)
def dirconv(src, ang, K, src2=None):
    """src, src2: (H,W) float32、ang: (H,W) int16（核の添字）、K: (n,ks,ks) float32。戻り (H,W) float32（src2 を渡すと 2 枚の組）。"""
    src = np.ascontiguousarray(src, np.float32); ang = np.ascontiguousarray(ang, np.int16); K = np.ascontiguousarray(K, np.float32)
    H, W = src.shape; dst = np.empty((H, W), np.float32); assert K.shape[1] <= 512
    s2 = None if src2 is None else np.ascontiguousarray(src2, np.float32); d2 = None if src2 is None else np.empty((H, W), np.float32)
    lib().br_dirconv(_fp(src), _fp(s2), H, W, ang.ctypes.data_as(ctypes.POINTER(ctypes.c_short)), _fp(K), K.shape[1], _fp(dst), _fp(d2))
    return dst if src2 is None else (dst, d2)
