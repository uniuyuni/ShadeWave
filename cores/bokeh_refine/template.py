"""段階 D: 模様（年輪・もやもや）のテンプレート。

玉ボケごとの残差テクスチャ t を、玉ボケの半径で正規化したグリッド（GRID x GRID）へ再サンプリングし、
玉ボケどうしで共通の模様（レンズの年輪・もやもや）を取り出す。前ボケは後ボケの模様を 180 度回転して明暗を反転したもの。

テンプレートの作り方は TemplateModel として差し替えられる:
  - TEMPLATE_MODELS に「kind 名 -> クラス」を足し、config.template.kind で選ぶ。
  - 現在の GlobalLooTemplate は、画像全体で 1 枚の頑健なテンプレートを作り、玉ボケごとに自分を除いたもの（leave-one-out）を返す。
    画面内の位置（像高）や回転に応じて変わる局所テンプレートは、新しいクラスを足すだけで入れられる。
"""
import math
from typing import Protocol

import cv2
import numpy as np
from scipy import ndimage as ndi

from .common import robust_std
from .config import BokehConfigError

GRID = 128                    # テンプレートの正規化グリッド（構造定数: 下の表の形を決める）
N_RBIN = 64                   # 同心円成分の半径方向ビン数（構造定数）

_UU = np.linspace(-1.0, 1.0, GRID).astype(np.float32)
_UX, _UY = np.meshgrid(_UU, _UU)
_URHO = np.hypot(_UX, _UY)
_RBIN = np.minimum((_URHO * N_RBIN).astype(np.int32), N_RBIN - 1)
_RBIN_OK = _URHO <= 1.0
# 位置合わせの探索用に、半分の解像度のグリッドも持つ
_UU64 = np.linspace(-1.0, 1.0, GRID // 2).astype(np.float32)
_UX64, _UY64 = np.meshgrid(_UU64, _UU64)
_OK64 = np.hypot(_UX64, _UY64) <= 1.0
_GRIDS = {GRID: (_UX, _UY, _RBIN_OK), GRID // 2: (_UX64, _UY64, _OK64)}
_NB_FINE = 128
_FINE_CENTERS = (np.arange(_NB_FINE) + 0.5) / _NB_FINE
_B_FINE = np.minimum((_URHO * _NB_FINE).astype(np.int32), _NB_FINE - 1)


def _build_bin_index(rbin, ok, nbins):
    """半径ビンごとのセル番号の表（パディング -1）。角度方向の中央値をソート 1 回で出すため。"""
    b = np.where(ok, rbin, -1).ravel()
    order = np.argsort(b, kind="stable")
    order = order[b[order] >= 0]
    bs = b[order]
    counts = np.bincount(bs, minlength=nbins)
    starts = np.searchsorted(bs, np.arange(nbins))
    idx = -np.ones((nbins, int(counts.max())), np.int64)
    for i in range(nbins):
        idx[i, :counts[i]] = order[starts[i]:starts[i] + counts[i]]
    return idx


_BIN_IDX = _build_bin_index(_RBIN, _RBIN_OK, N_RBIN)


def n_grid_cells():
    """グリッドの円の内側のセル数（有効率の分母）。"""
    return int(_RBIN_OK.sum())


# ------------------------------------------------------------------ グリッド化
def grid_source(tmap, vmap, Rc):
    """グリッド化の前処理（大きい玉ボケは R が 64 px 相当になるまで INTER_AREA で縮小）。"""
    num = (tmap * vmap).astype(np.float32)
    den = vmap.astype(np.float32)
    scale = 1.0
    if Rc > 64.0:
        scale = 64.0 / Rc
        num = cv2.resize(num, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        den = cv2.resize(den, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return num, den, scale


def to_grid(src, ccx, ccy, Rc, size=GRID):
    """ピクセル座標の t を正規化グリッドへ再サンプリング。有効率 > 0.9 のセルだけ値を持つ。"""
    num, den, scale = src
    ux, uy, okmask = _GRIDS[size]
    sx = ((ccx + Rc * ux + 0.5) * scale - 0.5).astype(np.float32)
    sy = ((ccy + Rc * uy + 0.5) * scale - 0.5).astype(np.float32)
    n = cv2.remap(num, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dn = cv2.remap(den, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = (dn > 0.9) & okmask
    t = np.full((size, size), np.nan, np.float32)
    t[ok] = n[ok] / dn[ok]
    return t


def grid_from_fit(fit, shift=0.0):
    """3 チャンネルの t をテクスチャ用半径（R_c + shift）でグリッド化して平均する。"""
    ccx, ccy = fit["center_box"]
    num = np.zeros((GRID, GRID), np.float32)
    cnt = np.zeros((GRID, GRID), np.float32)
    for c in range(3):
        tg = to_grid(fit["gsrc"][c], ccx, ccy, fit["radii"][c] + shift)
        ok = np.isfinite(tg)
        num[ok] += tg[ok]
        cnt[ok] += 1
    return np.where(cnt >= 2, num / np.maximum(cnt, 1), np.nan).astype(np.float32)


# ------------------------------------------------------------------ グリッド上の統計
def rot180(a):
    return a[::-1, ::-1]


def _nanmedian_rows(S):
    """ソート済み（NaN は末尾）の行列の行ごとの中央値と有効数。"""
    cnt = np.isfinite(S).sum(axis=-1)
    n = S.shape[-1]
    lo = np.clip((cnt - 1) // 2, 0, n - 1)
    hi = np.clip(cnt // 2, 0, n - 1)
    r = np.arange(S.shape[0])
    med = 0.5 * (S[r, lo] + S[r, hi])
    return np.where(cnt > 0, med, np.nan), cnt


def radial_profile(tg):
    """角度方向の中央値による同心円成分 R(rho) と、ビンの標準誤差。"""
    idx = _BIN_IDX
    vals = np.where(idx >= 0, tg.ravel()[np.maximum(idx, 0)], np.nan)
    S = np.sort(vals, axis=1)
    med, cnt = _nanmedian_rows(S)
    dev = np.sort(np.abs(vals - med[:, None]), axis=1)
    mad, _ = _nanmedian_rows(dev)
    mad = 1.4826 * np.nan_to_num(mad) + 1e-6
    # グリッドは小さい玉ボケでは画素より細かいので、有効サンプル数は円周 [px] で頭打ち
    n_eff = np.minimum(cnt, np.maximum(3.0, 2.0 * math.pi * (np.arange(N_RBIN) + 0.5) / N_RBIN * 64.0))
    prof = np.where(cnt >= 3, med, np.nan).astype(np.float32)
    se = np.where(cnt >= 3, 1.2533 * mad / np.sqrt(np.maximum(n_eff, 1.0)), np.nan).astype(np.float32)
    return prof, se


def _nanmedian0(A):
    """軸 0 の NaN を無視した中央値（np.nanmedian は遅いのでソートで求める）。"""
    n = A.shape[0]
    flat = A.reshape(n, -1).T
    med, cnt = _nanmedian_rows(np.sort(flat, axis=1))
    return med.reshape(A.shape[1:]).astype(np.float32), cnt.reshape(A.shape[1:])


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return 0.0
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-12 else 0.0


def shrink_profile(prof, se):
    """同心円成分の縮小と平滑化。ノイズに埋もれたビンは 0 へ引く。"""
    p = np.nan_to_num(prof)
    s = np.nan_to_num(se, nan=1.0)
    shrink = np.maximum(0.0, 1.0 - (2.0 * s / np.maximum(np.abs(p), 1e-9)) ** 2)
    p = p * shrink
    p = ndi.gaussian_filter1d(p, 1.0, mode="nearest")
    return p.astype(np.float32)


# ------------------------------------------------------------------ 大域テンプレートの作り方
def _initial_signs(profiles):
    """同心円成分の相関から前後の符号を決める。+1 が多数派になるようにそろえる。"""
    n = len(profiles)
    P = np.nan_to_num(np.array(profiles, np.float64))
    nrm = np.linalg.norm(P, axis=1)
    use = nrm > 1e-4
    s = np.ones(n, np.int32)
    if use.sum() < 2:
        return s
    Pn = P / np.maximum(nrm, 1e-12)[:, None]
    C = Pn @ Pn.T
    j = int(np.argmax((np.abs(C) * use[None, :]).sum(1) * use))
    ref = Pn[j].copy()
    for _ in range(3):
        sc = Pn @ ref
        s = np.where(sc >= 0, 1, -1).astype(np.int32)
        ref = (s[:, None] * Pn * use[:, None]).sum(0)
        nr = np.linalg.norm(ref)
        if nr < 1e-9:
            break
        ref /= nr
    if (s > 0).sum() < (s < 0).sum():
        s = -s
    return s


def _blur_nonconcentric(T, sigma):
    """テンプレートの同心円成分（年輪）はそのままにして、残り（もやもや）だけを空間的に平滑化する。
    背景の文字などの高周波ノイズは玉ボケごとに無相関で、平均しても残る。もやもやは滑らかなので平滑化で失うものが少ない。"""
    if sigma <= 0:
        return T
    ok = np.isfinite(T)
    if not ok.any():
        return T
    Tz = np.where(ok, T, 0.0).astype(np.float32)
    b = _B_FINE[ok]
    cnt = np.bincount(b, minlength=_NB_FINE).astype(np.float64)
    prof = np.bincount(b, Tz[ok], _NB_FINE) / np.maximum(cnt, 1.0)
    have = cnt > 0
    conc = np.interp(_URHO, _FINE_CENTERS[have], prof[have]).astype(np.float32)
    res = np.where(ok, Tz - conc, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(res, (0, 0), sigma)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    out = conc + num / np.maximum(den, 1e-3)
    return np.where(ok, out, np.nan).astype(np.float32)


def _beta_corr(g, s, Tt):
    """符号 s を固定して、玉ボケのテクスチャ g をテンプレート Tt へ当てはめたゲイン beta（>=0）と相関。"""
    a = g if s > 0 else -rot180(g)
    ok = np.isfinite(a) & np.isfinite(Tt)
    den = float((Tt[ok] ** 2).sum())
    beta = max(float((a[ok] * Tt[ok]).sum()) / den, 0.0) if den > 1e-12 and ok.any() else 0.0
    return beta, _corr(a, Tt)


def _fit_to_template(G, T):
    """各玉ボケの符号・ゲイン beta（>=0）・相関を、テンプレート T へ当てはめて求める。"""
    n = len(G)
    signs = np.ones(n, np.int32)
    beta = np.zeros(n)
    corr = np.zeros(n)
    Tp, Tm = T, -rot180(T)
    for i in range(n):
        cp, cn = _corr(G[i], Tp), _corr(G[i], Tm)
        s = 1 if cp >= cn else -1
        a = G[i] if s > 0 else -rot180(G[i])
        ok = np.isfinite(a) & np.isfinite(T)
        den = float((T[ok] ** 2).sum())
        beta[i] = max(float((a[ok] * T[ok]).sum()) / den, 0.0) if den > 1e-12 and ok.any() else 0.0
        signs[i] = s
        corr[i] = max(cp, cn)
    return signs, beta, corr


def _build_template(grids, signs, blur_sigma, iters=2):
    """大域テンプレート T（後ボケの向き）と、玉ボケ k を除いたテンプレートを返す関数 loo(k)。"""
    n = len(grids)
    G = np.stack(grids)                                   # (n, GRID, GRID)
    signs = signs.copy()
    sd = np.array([robust_std(g) for g in G])
    ref_sd = float(np.median(sd[sd > 0])) if (sd > 0).any() else 1.0
    beta = np.where(sd > 0, sd / ref_sd, 1.0)
    T = None
    for _ in range(iters):
        A = np.where((signs > 0)[:, None, None], G, -G[:, ::-1, ::-1])
        Ab = A / beta[:, None, None]
        T, cnt = _nanmedian0(Ab)
        b2 = (beta ** 2)[:, None, None]
        fin = np.isfinite(Ab)
        Abz = np.where(fin, Ab, 0.0)
        for _h in range(2):                               # Huber 重み付きの平均へ磨く
            res = Abz - np.nan_to_num(T)[None]
            s_pix = 1.4826 * _nanmedian0(np.where(fin, np.abs(res), np.nan))[0] + 1e-3
            wt = np.minimum(1.0, 1.5 * s_pix[None] / np.maximum(np.abs(res), 1e-9)) * b2 * fin
            sw = wt.sum(0)
            T = np.where(sw > 0, (wt * Abz).sum(0) / np.maximum(sw, 1e-12), np.nan).astype(np.float32)
        T = np.where(cnt >= min(2, n), T, np.nan).astype(np.float32)
        T = _blur_nonconcentric(T, blur_sigma)
        signs, beta, _ = _fit_to_template(G, T)
        pos = beta > 0
        med = float(np.median(beta[pos])) if pos.any() else 1.0   # T のスケールを beta の中央値 1 にそろえる
        if med > 1e-9:
            T = (T * med).astype(np.float32)
            beta = beta / med
        beta = np.where(beta > 0, beta, 1e-3)

    # 玉ボケ i を除いたテンプレート（leave-one-out）。最後の Huber 重みを使い、和から i の寄与を引くだけで作る。
    # 玉ボケ自身の背景ディテールがテンプレートに 1/N だけ混ざり、自分自身から引かれるのを防ぐ
    S_num = (wt * Abz).sum(0)
    S_den = sw
    n_fin = fin.sum(0)
    last_med = med if (med > 1e-9) else 1.0

    def loo(k):
        w_k = wt[k]
        den = S_den - w_k
        Tk = np.where(den > 1e-9, (S_num - w_k * Abz[k]) / np.maximum(den, 1e-12), np.nan)
        Tk = np.where((n_fin - fin[k]) >= min(2, n - 1), Tk, np.nan)
        Tk = _blur_nonconcentric(Tk.astype(np.float32), blur_sigma)
        return np.where(np.isfinite(Tk), Tk * last_med, np.nan).astype(np.float32)

    return T, loo


def _template64(T):
    """探索用の 64x64 テンプレート（NaN 部分は NaN のまま）。"""
    Tz = np.nan_to_num(T).astype(np.float32)
    v = np.isfinite(T).astype(np.float32)
    n = cv2.resize(Tz * v, (GRID // 2, GRID // 2), interpolation=cv2.INTER_AREA)
    d = cv2.resize(v, (GRID // 2, GRID // 2), interpolation=cv2.INTER_AREA)
    out = np.full(n.shape, np.nan, np.float32)
    ok = d > 0.99
    out[ok] = n[ok] / d[ok]
    return out


def _register_shifts(discs, signs, get_T, span_scale, npts):
    """各玉ボケのテクスチャ用半径のずれ(px)を、（その玉ボケ自身を除いた）テンプレートとの相関が最大になるように探索する。"""
    half = GRID // 2
    for i, (d, s) in enumerate(zip(discs, signs)):
        T64 = _template64(get_T(i))
        fit = d.fit
        span = max(1.5, 0.05 * d.radius) * span_scale
        base = fit["shift"]
        cand = base + np.linspace(-span, span, npts)
        ccx, ccy = fit["center_box"]
        sc = np.empty(npts)
        for k, sh in enumerate(cand):
            tg = to_grid(fit["gsrc"][1], ccx, ccy, fit["radii"][1] + sh, half)
            sc[k] = _corr(tg if s > 0 else -rot180(tg), T64)
        k = int(np.argmax(sc))
        sh = float(cand[k])
        if 0 < k < npts - 1:
            den = sc[k - 1] - 2 * sc[k] + sc[k + 1]
            if den < -1e-12:
                sh += float(np.clip(0.5 * (sc[k - 1] - sc[k + 1]) / den, -1, 1)) * (cand[1] - cand[0])
        fit["shift"] = sh
        d.t_grid = grid_from_fit(fit, sh)


# ------------------------------------------------------------------ テンプレートの提供者
class TemplateModel(Protocol):
    """模様のテンプレートの提供者。解析のたびに新しく作られ（make_template_model）、fit で状態を持つ。

    fit(discs): 受理された玉ボケ（t_grid と fit を持つ）から模様を推定する。
        各玉ボケの sign / beta / corr_template / corr_concentric を設定する。位置合わせなどで t_grid・fit["shift"] を更新してよい。
        玉ボケの数が足りないなどでテンプレートを作れないときは template = None のままにする（sign と beta = 1 だけを設定する）。
    template_for(i): discs[i] から引く模様（GRID x GRID、後ボケの向き。前ボケは -rot180 して使う）。作れなければ None。
        自分の背景ディテールの混入を避けるため、discs[i] 自身を除いたものを返すのが望ましい。
    template: 表示・デバッグ用の代表テンプレート。無ければ None。"""
    template: "np.ndarray | None"

    def fit(self, discs) -> None: ...

    def template_for(self, i): ...


class GlobalLooTemplate:
    """画像全体で 1 枚の頑健なテンプレートを作る（符号・ゲインの交互推定 + Huber 平均 + 位置合わせ）。
    template_for(i) は玉ボケ i 自身を除いたテンプレート（leave-one-out。config.template.leave_one_out）。"""

    def __init__(self, cfg):
        self.cfg = cfg                # TemplateConfig
        self.template = None
        self._per_disc = []

    def fit(self, discs):
        cfg = self.cfg
        self.template = None
        self._per_disc = [None] * len(discs)
        signs = _initial_signs([radial_profile(d.t_grid)[0] for d in discs])
        if len(discs) < cfg.min_discs:
            for d, s_ in zip(discs, signs):
                d.sign, d.beta = int(s_), 1.0
            return
        grids = [d.t_grid for d in discs]
        nvalid = np.array([np.isfinite(g).sum() for g in grids])
        sub = np.argsort(-nvalid, kind="stable")[:cfg.max_discs]
        pos_in_sub = {int(a_): k for k, a_ in enumerate(sub)}

        T, get_T = self._build(grids, signs, sub, pos_in_sub)
        signs, beta, corr = _fit_to_template(grids, T)
        # 同心円の年輪は縁のにじみの形を歪めるので、縁から決めた半径には系統誤差が出る。
        # テンプレートとの一致が最大になるように、各玉ボケのテクスチャ用半径を微調整する
        for span_scale, npts in cfg.reg_rounds:
            _register_shifts(discs, signs, get_T, span_scale, npts)
            grids = [d.t_grid for d in discs]
            T, get_T = self._build(grids, signs, sub, pos_in_sub)
            signs, beta, corr = _fit_to_template(grids, T)      # 符号は全体のテンプレートで決める
        # テンプレートの向きは多数派（後ボケ）を +1 に
        flip = bool((signs > 0).sum() < (signs < 0).sum())
        if flip:
            signs = -signs
            T = -rot180(T)
        pos = beta > 0
        med = float(np.median(beta[pos])) if pos.any() else 1.0
        if med <= 1e-9:
            med = 1.0
        self.template = (T * med).astype(np.float32)
        # 玉ボケごとの beta・相関・テンプレートは、その玉ボケ自身を除いたテンプレート（leave-one-out）で決める
        for i, d in enumerate(discs):
            Ti = get_T(i)
            if flip:
                Ti = -rot180(Ti)
            Ti = (Ti * med).astype(np.float32)
            b_, c_ = _beta_corr(grids[i], int(signs[i]), Ti)
            d.sign, d.beta, d.corr_template = int(signs[i]), float(b_), float(c_)
            self._per_disc[i] = Ti
        prof_list = [radial_profile(g)[0] for g in grids]
        # 同心円成分の相関（基準分布 = 符号を合わせた平均）
        Pn = np.nan_to_num(np.array([s_ * p for s_, p in zip(signs, prof_list)]))
        ref = Pn.mean(0)
        for d, p, s_ in zip(discs, prof_list, signs):
            d.corr_concentric = abs(_corr(np.nan_to_num(s_ * p), ref))

    def _build(self, grids, signs, sub, pos_in_sub):
        """テンプレートの推定に使う玉ボケ（有効セルの多い max_discs 個）から T を作り、玉ボケ i 用のテンプレートを返す関数 get_T を返す。"""
        Ts, loo = _build_template([grids[i] for i in sub], signs[sub], self.cfg.blur_sigma)

        def get_T(i):
            k = pos_in_sub.get(i)
            return Ts if (k is None or not self.cfg.leave_one_out) else loo(k)       # テンプレートに寄与していない玉ボケは全体のテンプレートでよい
        return Ts, get_T

    def template_for(self, i):
        return self._per_disc[i]


TEMPLATE_MODELS = {"global_loo": GlobalLooTemplate}


def make_template_model(cfg):
    """config.template.kind のテンプレート提供者を作る。"""
    cls = TEMPLATE_MODELS.get(cfg.kind)
    if cls is None:
        raise BokehConfigError("unknown template kind: %r (available: %s)" % (cfg.kind, ", ".join(sorted(TEMPLATE_MODELS))))
    return cls(cfg)
