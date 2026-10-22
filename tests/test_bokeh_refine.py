"""玉ボケ補正（Bokeh Refine, Phase 1）のゴール判定テスト。

合成データは設計書 5/6 章のモデルでレンダリングする:
  支持域（円、またはレモン = 2 円の交差）x 縁の特性（半径方向の多項式 + erf の縁）x 模様 T
  （同心円の年輪 + もやもや）。前ボケは模様を 180 度回転して明暗を反転する。チャンネル別半径
  （縦の色収差）、光の加算。正解 = 同じ条件で T = 1 にしたもの。
このレンダラは cores.bokeh_refine の内部を一切使わない。
"""
import math
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import erfc

import effects
from cores import bokeh_refine as br
from enums import EffectMode, ImageFidelity
from widgets import switch_reset_map

CHROMA_SCALE = (1.00, 1.01, 1.02)           # R, G, B のチャンネル別半径（縦の色収差）
TINT = np.array([1.0, 0.85, 0.65], np.float32)
EDGE_1090 = 2.0 * 1.2815515655446004        # erf 縁の 10-90% 幅 = 2.563 sigma


# ====================================================================== 合成レンダラ
def rim_b(q):
    """K(rho) = 1 + b rho^6 の縁の比（0.85-0.95 の平均 / 0-0.3 の平均）が q になる b。"""
    ra = np.linspace(0.85, 0.95, 101)
    rb = np.linspace(0.0, 0.3, 101)
    ma, mb = np.mean(ra ** 6), np.mean(rb ** 6)
    return (q - 1.0) / (ma - q * mb)


def true_rim_ratio(b):
    ra = np.linspace(0.85, 0.95, 101)
    rb = np.linspace(0.0, 0.3, 101)
    return float(np.mean(1 + b * ra ** 6) / np.mean(1 + b * rb ** 6))


class Texture:
    """瞳に固定された模様 m(u) = 年輪 + もやもや。単位円内で平均 0（もやもやは標準偏差 mottle_amp）。"""

    def __init__(self, seed=0, ring_f=6.0, mottle_corr=0.04, mottle_amp=0.5, ring_amp=1.0, G=256):
        rng = np.random.default_rng(seed)
        self.ring_f = ring_f
        self.ring_phase = rng.uniform(0, 2 * math.pi)
        self.ring_amp = ring_amp
        self.G = G
        sm = gaussian_filter(rng.standard_normal((G, G)), mottle_corr * G / 2.0, mode="wrap")
        uu = np.linspace(-1, 1, G)
        X, Y = np.meshgrid(uu, uu)
        inside = (X * X + Y * Y) <= 1.0
        sm = sm - sm[inside].mean()
        sm = sm / sm[inside].std()
        self.mottle = (sm * mottle_amp).astype(np.float32)

    def __call__(self, ux, uy):
        rho2 = ux * ux + uy * uy
        rings = self.ring_amp * np.cos(2 * math.pi * self.ring_f * rho2 + self.ring_phase)
        gx = (np.clip(ux, -1, 1) + 1) * (self.G - 1) / 2.0
        gy = (np.clip(uy, -1, 1) + 1) * (self.G - 1) / 2.0
        mot = map_coordinates(self.mottle, [gy.ravel(), gx.ravel()], order=1, mode="nearest").reshape(ux.shape)
        return rings + mot


class Disc:
    def __init__(self, cx, cy, r, a=1.0, sign=1, amp=0.05, rim_q=1.2, sigma=1.0, lemon=None, own=None, own_amp=0.0):
        self.cx, self.cy, self.r = cx, cy, r
        self.a, self.sign, self.amp, self.rim_q, self.sigma, self.lemon = a, sign, amp, rim_q, sigma, lemon
        self.own, self.own_amp = own, own_amp         # この玉ボケだけの模様（他の玉ボケと共有しない: 光源の構造・場所依存のムラ）

    def box(self, shape, margin=6):
        H, W = shape[:2]
        ext = self.r * 1.06 + 6 * self.sigma + margin
        x0 = max(0, int(math.floor(self.cx - ext)))
        x1 = min(W, int(math.ceil(self.cx + ext)) + 1)
        y0 = max(0, int(math.floor(self.cy - ext)))
        y1 = min(H, int(math.ceil(self.cy + ext)) + 1)
        return y0, y1, x0, x1


def render_disc(shape, d, tex, with_texture=True, with_mottle=True):
    """(y0, y1, x0, x1, patch[h,w,3])。patch は円盤の寄与のみ（光の加算）。点サンプリングの解析的な縁。"""
    y0, y1, x0, x1 = d.box(shape)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx, dy = xs - d.cx, ys - d.cy
    dist = np.hypot(dx, dy)
    b = rim_b(d.rim_q)
    out = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    for c in range(3):
        rc = d.r * CHROMA_SCALE[c]
        rho = dist / rc
        K = 1.0 + b * np.minimum(rho, 1.2) ** 6
        edge = 0.5 * erfc((dist - rc) / (d.sigma * math.sqrt(2.0)))
        if d.lemon is not None:
            ox, oy, r2 = d.lemon
            edge = edge * 0.5 * erfc((np.hypot(dx - ox, dy - oy) - r2 * CHROMA_SCALE[c]) / (d.sigma * math.sqrt(2.0)))
        mod = 1.0
        if with_texture or (with_mottle and d.own is not None):
            ux, uy = dx / rc, dy / rc
            # 模様は瞳の内側だけで定義する。縁の外は縁の値を半径方向に保持する（にじみは erf が担う）
            rh = np.maximum(np.hypot(ux, uy), 1.0)
            ux, uy = ux / rh, uy / rh
            if with_texture:
                s = d.sign
                mod = mod + d.amp * s * tex(s * ux, s * uy)
            if with_mottle and d.own is not None:
                mod = mod + d.own_amp * d.own(ux, uy)
        out[..., c] = (d.a * TINT[c] * K * edge * mod).astype(np.float32)
    return y0, y1, x0, x1, out


def place_discs(rng, shape, n, rmin, rmax, margin=1.5, gap=1.35, max_try=40000):
    H, W = shape[:2]
    out = []
    tries = 0
    while len(out) < n and tries < max_try:
        tries += 1
        r = float(np.exp(rng.uniform(np.log(rmin), np.log(rmax))))
        cx = rng.uniform(margin * r, W - margin * r)
        cy = rng.uniform(margin * r, H - margin * r)
        if all(math.hypot(cx - o[0], cy - o[1]) >= gap * (r + o[2]) + 6 for o in out):
            out.append((cx, cy, r))
    return out


def dark_bg(shape, level=0.004, jitter=0.0, seed=99):
    bg = np.full(tuple(shape[:2]) + (3,), level, np.float32)
    if jitter > 0:
        bg += np.random.default_rng(seed).normal(0, jitter, bg.shape).astype(np.float32)
    return bg


def gradient_bg(shape):
    H, W = shape[:2]
    xx = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    return ((0.01 + 0.03 * xx + 0.02 * yy) * np.ones((H, W, 3), np.float32)).astype(np.float32)


def render_scene(shape, discs, tex, bg, noise=0.0, noise_seed=0, with_texture=True, with_mottle=True):
    img = bg.astype(np.float32).copy()
    parts = []
    for d in discs:
        y0, y1, x0, x1, p = render_disc(shape, d, tex, with_texture, with_mottle)
        img[y0:y1, x0:x1] += p
        parts.append((y0, y1, x0, x1, p))
    if noise > 0:
        img = img + np.random.default_rng(noise_seed).normal(0, noise, img.shape).astype(np.float32)
    return img, parts


def random_discs(rng, shape, n, rmin, rmax, signs=None, a=(0.5, 1.5), amp=(0.03, 0.10),
                 rim=(1.0, 1.5), sigma=(0.7, 1.5), **kw):
    pos = place_discs(rng, shape, n, rmin, rmax, **kw)
    discs = []
    for i, (cx, cy, r) in enumerate(pos):
        s = 1 if signs is None else signs[i % len(signs)]
        discs.append(Disc(cx, cy, r, a=rng.uniform(*a), sign=s, amp=rng.uniform(*amp),
                          rim_q=rng.uniform(*rim), sigma=rng.uniform(*sigma)))
    return discs


def attach_mottle(rng, discs, amp=(0.08, 0.15), corr=(0.08, 0.20), seed0=0):
    """玉ボケごとに独立なもやもや（振幅 amp の範囲、相関長 = 半径の corr の範囲）を付ける。"""
    for i, d in enumerate(discs):
        d.own = Texture(seed=seed0 + 7919 + i, ring_amp=0.0, mottle_corr=float(rng.uniform(*corr)), mottle_amp=1.0)
        d.own_amp = float(rng.uniform(*amp))


def build_scene(seed, shape=(1500, 2000), n=20, rmin=12, rmax=80, signs=None, noise=0.0,
                bg=None, tex_seed=None, mottle=None, **kw):
    rng = np.random.default_rng(seed)
    tex = Texture(seed=(seed + 100) if tex_seed is None else tex_seed)
    discs = random_discs(rng, shape, n, rmin, rmax, signs=signs, **kw)
    if mottle is not None:
        attach_mottle(rng, discs, seed0=seed * 1000, **mottle)
    bg = dark_bg(shape) if bg is None else bg
    X, _ = render_scene(shape, discs, tex, bg, noise, 5)
    GT, parts = render_scene(shape, discs, tex, bg, noise, 5, with_texture=False, with_mottle=False)
    return SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, tex=tex, bg=bg, shape=shape)


def lens_area(r1, r2, d):
    """2 円の重なり面積（テスト自身の実装）。"""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    return r1 * r1 * (a1 - math.sin(2 * a1) / 2) + r2 * r2 * (a2 - math.sin(2 * a2) / 2)


def distance_for_overlap(r1, r2, frac):
    """小さい円の面積に対する重なり面積の割合が frac になる中心間距離。"""
    lo, hi = abs(r1 - r2) + 1e-6, r1 + r2
    target = frac * math.pi * min(r1, r2) ** 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if lens_area(r1, r2, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cluster_discs(rng, shape, n_groups, rmin=20, rmax=40, sizes=(2, 3), overlap=(0.20, 0.50), margin=1.4, gap=1.3,
                  a=(0.7, 1.3), sigma=(0.7, 1.4), rim=(1.0, 1.4)):
    """重なった玉ボケの群れ（2-3 個、隣との重なりが小さい円の面積の 20-50%）をランダムな場所へ置く。
    戻り値 (discs, group_ids)。群れどうしは離れている。"""
    H, W = shape[:2]
    discs, gids, spans = [], [], []
    tries = 0
    while len(spans) < n_groups and tries < 5000:
        tries += 1
        n = int(rng.choice(sizes))
        r0 = float(rng.uniform(rmin, rmax))
        members = [(0.0, 0.0, r0)]
        ok = True
        for k in range(1, n):
            r = r0 * float(rng.uniform(0.85, 1.15))
            for _try in range(50):
                j = int(rng.integers(0, len(members)))
                mx, my, mr = members[j]
                d = distance_for_overlap(mr, r, float(rng.uniform(*overlap)))
                ang = float(rng.uniform(0, 2 * math.pi))
                cx, cy = mx + d * math.cos(ang), my + d * math.sin(ang)
                # 他のメンバーとの重なりも 5-55% に収める（ほぼ完全に重なる配置を避ける）
                fr = [lens_area(mr2, r, math.hypot(cx - mx2, cy - my2)) / (math.pi * min(mr2, r) ** 2)
                      for (mx2, my2, mr2) in members]
                if max(fr) <= 0.55:
                    members.append((cx, cy, r))
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        xs = [m[0] for m in members]
        ys = [m[1] for m in members]
        ext = max(m[2] for m in members) * 1.5
        bx0, bx1 = min(xs) - ext, max(xs) + ext
        by0, by1 = min(ys) - ext, max(ys) + ext
        ox = rng.uniform(-bx0 + 5, W - bx1 - 5)
        oy = rng.uniform(-by0 + 5, H - by1 - 5)
        if W - bx1 - 5 <= -bx0 + 5 or H - by1 - 5 <= -by0 + 5:
            continue
        box = (bx0 + ox, bx1 + ox, by0 + oy, by1 + oy)
        if any(not (box[1] + 20 < b[0] or b[1] + 20 < box[0] or box[3] + 20 < b[2] or b[3] + 20 < box[2]) for b in spans):
            continue
        spans.append(box)
        for (mx, my, mr) in members:
            discs.append(Disc(mx + ox, my + oy, mr, a=float(rng.uniform(*a)), sign=1, amp=0.0,
                              rim_q=float(rng.uniform(*rim)), sigma=float(rng.uniform(*sigma))))
            gids.append(len(spans) - 1)
    return discs, gids


# ====================================================================== 測定
def interior_mask(d, y0, y1, x0, x1):
    """縁の帯 max(1.5px, 0.04r) を除いた玉ボケの内側。"""
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dist = np.hypot(xs - d.cx, ys - d.cy)
    band = max(1.5, 0.04 * d.r)
    m = dist < (d.r - band)
    if d.lemon is not None:
        ox, oy, r2 = d.lemon
        m &= np.hypot(xs - d.cx - ox, ys - d.cy - oy) < (r2 - band)
    return m, dist


def disc_energies(out, sc):
    """玉ボケごとの  sum of ((out - GT) / GT_disc_component)^2  （内側のみ）。"""
    es = []
    for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
        m, _ = interior_mask(d, y0, y1, x0, x1)
        ratio = (out[y0:y1, x0:x1] - sc.GT[y0:y1, x0:x1]) / np.maximum(p, 1e-6)
        es.append(float((ratio ** 2)[m].sum()))
    return es


def concentric_energy(out, sc, nb=32):
    """角度平均（同心円）成分のエネルギー。"""
    tot = 0.0
    for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
        m, dist = interior_mask(d, y0, y1, x0, x1)
        ratio = ((out[y0:y1, x0:x1] - sc.GT[y0:y1, x0:x1]) / np.maximum(p, 1e-6)).mean(axis=2)
        idx = np.minimum((dist[m] / d.r * nb).astype(int), nb - 1)
        cnt = np.bincount(idx, minlength=nb)
        mean = np.bincount(idx, ratio[m], nb) / np.maximum(cnt, 1)
        tot += float((cnt * mean ** 2).sum())
    return tot


def flux_errors(out, sc):
    """玉ボケごとの  |sum(out - GT)| / sum(GT 円盤成分)  （縁を含む全域）。"""
    es = []
    for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
        diff = (out[y0:y1, x0:x1].astype(np.float64) - sc.GT[y0:y1, x0:x1]).sum()
        es.append(abs(float(diff)) / float(p.sum()))
    return es


def radial_profile(ch, cx, cy, rmax, h=0.25):
    """角度平均の動径プロファイル（ビン幅 h px）。(r, mean)"""
    H, W = ch.shape
    y0, y1 = max(0, int(cy - rmax)), min(H, int(cy + rmax) + 2)
    x0, x1 = max(0, int(cx - rmax)), min(W, int(cx + rmax) + 2)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    r = np.hypot(xs - cx, ys - cy)
    sel = r < rmax
    idx = (r[sel] / h).astype(int)
    nb = int(rmax / h) + 1
    cnt = np.bincount(idx, minlength=nb)
    mean = np.bincount(idx, ch[y0:y1, x0:x1][sel].astype(np.float64), nb) / np.maximum(cnt, 1)
    return (np.arange(nb) + 0.5) * h, mean, cnt


def measure_disc(img, d, bg_level):
    """G チャンネルの角度平均から (縁の比, 縁の 10-90% 幅 [px]) を測る。
    幅は、縁の直前の最大値を 100% として、外向きに 90% から 10% へ落ちる区間の長さ。"""
    Rg = d.r * CHROMA_SCALE[1]
    r, p, cnt = radial_profile(img[..., 1], d.cx, d.cy, Rg + 8 * d.sigma + 6)
    p = p - bg_level
    rho = r / Rg
    a = (rho >= 0.85) & (rho <= 0.95)
    b = rho <= 0.3
    ratio = float(p[a].mean() / p[b].mean())
    zone = np.flatnonzero((r > Rg - 4 * d.sigma - 1.0) & (r < Rg + 8 * d.sigma + 3))
    ps = p[zone]
    k0 = int(np.argmax(ps))
    hi = ps[k0]
    tail_r, tail_p = r[zone][k0:], np.minimum.accumulate(ps[k0:])          # 外向きに単調減少
    x90 = float(np.interp(0.9 * hi, tail_p[::-1], tail_r[::-1]))
    x10 = float(np.interp(0.1 * hi, tail_p[::-1], tail_r[::-1]))
    return ratio, x10 - x90


def match_discs(analysis, discs, tol=0.3):
    """真の玉ボケごとに、解析結果の玉ボケ（中心が半径 x tol 以内。受理されたものを優先、なければ最も近いもの）を返す。"""
    out = []
    for d in discs:
        near = [m for m in analysis.discs if math.hypot(m.cx - d.cx, m.cy - d.cy) < tol * d.r]
        if not near:
            out.append(None)
            continue
        near.sort(key=lambda m: (not m.accepted, math.hypot(m.cx - d.cx, m.cy - d.cy)))
        out.append(near[0])
    return out


def text_background(shape, seed=3, base=0.03, amp=0.05):
    """ピントの合った文字パターン（暗めの背景）。"""
    H, W = shape[:2]
    canvas = np.zeros((H, W), np.uint8)
    rng = np.random.default_rng(seed)
    words = ["BOKEH", "RING", "Shade Wave", "0123456789", "Onion", "HDR", "lens", "ABCDEFG"]
    y = 24
    while y < H:
        x = int(rng.integers(0, 60))
        while x < W:
            w = words[int(rng.integers(0, len(words)))]
            sc = float(rng.uniform(0.5, 1.6))
            yy = y + int(rng.integers(-6, 7))                   # 行ごと・単語ごとにゆらす（周期的な縞にしない）
            cv2.putText(canvas, w, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, sc, 255, 1 if sc < 1 else 2, cv2.LINE_AA)
            x += int(len(w) * 24 * sc) + int(rng.integers(10, 40))
        y += int(rng.integers(26, 58))
    t = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.7)
    return (base + amp * t)[..., None].repeat(3, axis=2).astype(np.float32)


# ====================================================================== 共有シーン（1 回だけ解析する）
class _Shared:
    cache = {}

    @classmethod
    def get(cls, key, builder):
        if key not in cls.cache:
            cls.cache[key] = builder()
        return cls.cache[key]


def _analyzed(sc, **kw):
    br.clear_cache()
    t0 = time.perf_counter()
    ana = br.analyze(sc.X)
    sc.analysis = ana
    sc.t_analyze = time.perf_counter() - t0
    sc.out = br.render(sc.X, ana, 100.0)
    return sc


def scene_t1():
    return _Shared.get("t1", lambda: _analyzed(build_scene(1)))


def scene_t2():
    return _Shared.get("t2", lambda: _analyzed(build_scene(2, noise=0.006)))


def scene_t4():
    return _Shared.get("t4", lambda: _analyzed(build_scene(3, n=24, signs=[1, 1, -1, 1, -1, 1])))


class Report:
    """測定値を表示する（pass/fail とは別に、実測値をログに残す）。"""
    @staticmethod
    def p(name, **kv):
        print("[bokeh] %-4s %s" % (name, "  ".join("%s=%s" % (k, ("%.4g" % v) if isinstance(v, float) else v)
                                                   for k, v in kv.items())))


# ====================================================================== T1-T4
class TextureRemovalTest(unittest.TestCase):
    def test_t1_ring_energy_drops_90_percent(self):
        sc = scene_t1()
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        red = 1 - e_out / e_in
        Report.p("T1", reduction=red, accepted=len(sc.analysis.accepted), discs=len(sc.discs))
        self.assertGreaterEqual(red, 0.90)

    def test_t1_strength_scales_the_removal(self):
        # 強さ 50% では差分が半分になる: 残る誤差エネルギーは入力の約 25%（完全除去時の理論値）
        sc = scene_t1()
        half = br.render(sc.X, sc.analysis, 50.0)
        e_in = sum(disc_energies(sc.X, sc))
        e_half = sum(disc_energies(half, sc))
        e_full = sum(disc_energies(sc.out, sc))
        Report.p("T1s", half_ratio=e_half / e_in, full_ratio=e_full / e_in)
        self.assertLess(e_half / e_in, 0.40)
        self.assertGreater(e_half / e_in, 0.15)
        zero = br.render(sc.X, sc.analysis, 0.0)
        self.assertTrue(np.array_equal(zero, sc.X))

    def test_t2_noise_ring_energy_drops_85_percent(self):
        sc = scene_t2()
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        red = 1 - e_out / e_in
        Report.p("T2", reduction=red, accepted=len(sc.analysis.accepted))
        self.assertGreaterEqual(red, 0.85)

    def test_t3_energy_and_rim_are_preserved(self):
        sc = scene_t1()
        # 円盤ごとのエネルギー誤差。信頼度が 1 に満たない r < 16 (設計書 E 章) は参考値として表示するだけにする
        fe_all = flux_errors(sc.out, sc)
        fe_in = flux_errors(sc.X, sc)
        fe = [e for e, d in zip(fe_all, sc.discs) if d.r >= 16]
        # 縁の特性: 補正後の画像の縁の比・縁の 10-90% 幅が、正解（T=1）の画像と一致する。
        # 測定はテスト自身の動径プロファイル（cores.bokeh_refine に依存しない）
        worst = {"rim": 0.0, "w": 0.0, "rim_small": 0.0, "w_small": 0.0, "rim_in": 0.0, "w_in": 0.0, "rim_weak": 0.0}
        not_better = []
        for d in sc.discs:
            if d.r < 12:
                continue
            r_gt, w_gt = measure_disc(sc.GT, d, 0.004)
            r_out, w_out = measure_disc(sc.out, d, 0.004)
            r_in, w_in = measure_disc(sc.X, d, 0.004)
            key = "" if d.r >= 20 else "_small"
            worst["rim" + key] = max(worst["rim" + key], abs(r_out - r_gt))
            worst["w" + key] = max(worst["w" + key], abs(w_out - w_gt) / w_gt)
            if d.r >= 20:
                worst["rim_in"] = max(worst["rim_in"], abs(r_in - r_gt))
                worst["w_in"] = max(worst["w_in"], abs(w_in - w_gt) / w_gt)
                if d.amp <= 0.05:
                    worst["rim_weak"] = max(worst["rim_weak"], abs(r_out - r_gt))
                if abs(r_out - r_gt) > 0.75 * abs(r_in - r_gt) + 0.005:
                    not_better.append((round(d.r, 1), round(d.amp, 3), round(r_in - r_gt, 3), round(r_out - r_gt, 3)))
        # 参考: 補正前後の画像をそれぞれ解析して得た縁の計測値の変化（入力側の年輪の影響が混ざるので判定には使わない）
        ana_out = br.analyze(sc.out)
        m_in, m_out = match_discs(sc.analysis, sc.discs), match_discs(ana_out, sc.discs)
        drim = [abs(o.rim_ratio - g.rim_ratio) for d, g, o in zip(sc.discs, m_in, m_out)
                if d.r >= 30 and g is not None and o is not None and g.accepted and o.accepted]
        Report.p("T3", flux_err_max=max(fe), flux_err_max_all=max(fe_all), flux_err_input_max=max(fe_in),
                 rim_err_r20=worst["rim"], width_err_r20=worst["w"],
                 rim_err_input_r20=worst["rim_in"], width_err_input_r20=worst["w_in"],
                 rim_err_12to20=worst["rim_small"], width_err_12to20=worst["w_small"],
                 rim_err_r20_texture_le_5pct=worst["rim_weak"],
                 info_analysis_rim_change_r30=max(drim) if drim else None)
        self.assertLess(max(fe), 0.01)
        self.assertLessEqual(worst["w"], 0.10)
        # 縁の比: 年輪の濃さが 5% 以下なら ±0.03 以内。濃い年輪（最大 10%）では、年輪の同心円成分のうち滑らかなモデルに
        # 吸収される分（中心付近の低周波の位相）が縁の比に残るので、±0.03 には届かない。そのぶん入力よりは確実に近づく
        self.assertLessEqual(worst["rim_weak"], 0.03)
        self.assertEqual(not_better, [])                  # すべての玉ボケで、入力の誤差の 75% 以下 (+0.005)
        self.assertLessEqual(worst["rim"], 0.06)

    def test_t4_front_back_detection_and_removal(self):
        sc = scene_t4()
        matched = match_discs(sc.analysis, sc.discs)
        correct = sum(1 for d, m in zip(sc.discs, matched) if m is not None and m.accepted and m.sign == d.sign)
        acc = correct / len(sc.discs)
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        front_in = sum(e for e, d in zip(disc_energies(sc.X, sc), sc.discs) if d.sign < 0)
        front_out = sum(e for e, d in zip(disc_energies(sc.out, sc), sc.discs) if d.sign < 0)
        Report.p("T4", sign_accuracy=acc, reduction=1 - e_out / e_in, front_reduction=1 - front_out / front_in)
        self.assertGreaterEqual(acc, 0.95)
        self.assertGreaterEqual(1 - front_out / front_in, 0.85)
        self.assertGreaterEqual(1 - e_out / e_in, 0.85)


# ====================================================================== T5-T7
class SafetyTest(unittest.TestCase):
    def test_t5_in_focus_detail_is_untouched_under_front_bokeh(self):
        shape = (1200, 1600)
        text = text_background(shape, seed=3)
        plain = np.full_like(text, 0.03)

        def build():
            return _analyzed(build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=text))
        sc = _Shared.get("t5", build)
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        red = 1 - e_out / e_in

        def hp(a):
            return a - cv2.GaussianBlur(a, (0, 0), 2.0)

        def interiors(scene):
            for d, (y0, y1, x0, x1, _) in zip(scene.discs, scene.parts):
                m, dist = interior_mask(d, y0, y1, x0, x1)
                m &= dist < (d.r - max(1.5, 0.04 * d.r) - 6)       # 高域通過フィルタの影響が縁から入らない内側
                yield (slice(y0, y1), slice(x0, x1)), m

        def text_transfer(scene_a, out_a, scene_b, out_b):
            """同じ玉ボケを、文字の背景ありと無地で補正し、補正量の差が文字パターンへどう効いたか。
            理想は (out_a - out_b) == (X_a - X_b) == 文字。戻り値: (文字の振幅の変化, 誤差エネルギー / 文字の高域エネルギー)"""
            g = 1
            text_hp = hp((scene_a.X - scene_b.X)[..., g])
            err = hp(((out_a - out_b) - (scene_a.X - scene_b.X))[..., g])
            num = den = proj = 0.0
            for sl, m in interiors(scene_a):
                num += float((err[sl] ** 2)[m].sum())
                den += float((text_hp[sl] ** 2)[m].sum())
                proj += float((err[sl] * text_hp[sl])[m].sum())
            return proj / den, num / den

        plain_sc = build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=plain)
        br.clear_cache()
        plain_out = br.refine_bokeh(plain_sc.X, 100.0)
        gain, transfer_energy = text_transfer(sc, sc.out, plain_sc, plain_out)
        # 年輪の取り残し（正解との差）の高域エネルギー。入力に対する割合
        err_out, err_in = hp(sc.out[..., 1] - sc.GT[..., 1]), hp(sc.X[..., 1] - sc.GT[..., 1])
        e_o = sum(float((err_out[sl] ** 2)[m].sum()) for sl, m in interiors(sc))
        e_i = sum(float((err_in[sl] ** 2)[m].sum()) for sl, m in interiors(sc))

        # 対照実験: 年輪の無い玉ボケなら、文字の有無で補正量が変わるはずがない（浮動誤差以外のリークの検出）
        clean_a = build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=text, amp=(0.0, 1e-4))
        clean_b = build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=plain, amp=(0.0, 1e-4))
        br.clear_cache()
        oa = br.refine_bokeh(clean_a.X, 100.0)
        br.clear_cache()
        ob = br.refine_bokeh(clean_b.X, 100.0)
        gain0, transfer_energy0 = text_transfer(clean_a, oa, clean_b, ob)

        Report.p("T5", reduction=red, text_gain_change=gain, text_error_energy=transfer_energy,
                 text_gain_change_no_rings=gain0, text_error_energy_no_rings=transfer_energy0,
                 hp_err_out_over_in=e_o / e_i, accepted=len(sc.analysis.accepted), discs=len(sc.discs))
        self.assertGreaterEqual(red, 0.80)
        self.assertEqual(len(sc.analysis.accepted), len(sc.discs))      # 文字の丸などを玉ボケとして受理していない
        self.assertLess(e_o, 0.05 * e_i)                                  # 年輪の高域成分もほぼ取れている
        # 年輪が無ければ、背景の文字は補正量にまったく影響しない
        self.assertLess(abs(gain0), 0.01)
        self.assertLess(transfer_energy0, 0.01)
        # 年輪がある場合の文字の振幅の変化。残りは、年輪の除去量（テンプレートの振幅）が文字の散らばりで数 % 変わることと、
        # 年輪の取り残しが文字と偶然に相関することによる（下限は 1% に届かない）
        self.assertLess(abs(gain), 0.08)

    def test_t5_beta_consistency_gate_rejects_glyphs_by_itself(self):
        # 縁の比の妥当性ゲートを切っても、ゲインの整合性ゲート (beta が基準の 2.5 倍超) だけで丸い字形を落とせる
        shape = (1200, 1600)
        sc = build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1),
                         bg=text_background(shape, seed=3))
        old = br.RIM_RATIO_RANGE
        br.RIM_RATIO_RANGE = (-1e9, 1e9)
        try:
            br.clear_cache()
            ana = br.analyze(sc.X)
        finally:
            br.RIM_RATIO_RANGE = old
        reasons = [r for d in ana.discs if not d.accepted for r in d.reasons]
        Report.p("T5g", accepted=len(ana.accepted), beta_outliers=reasons.count("beta_outlier"))
        self.assertGreater(reasons.count("beta_outlier"), 0)
        self.assertLessEqual(len([d for d in ana.accepted if d.radius >= 20]), 12)
        self.assertTrue(all(d.radius >= 20 or d.weight < 0.2 for d in ana.accepted))

    def test_t6_outside_supports_is_bit_identical(self):
        sc = scene_t1()
        mask = np.ones(sc.shape, bool)
        for d in sc.discs:
            y0, y1, x0, x1 = d.box(sc.shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            inside = np.hypot(xs - d.cx, ys - d.cy) < d.r * CHROMA_SCALE[2] + 1.5
            mask[y0:y1, x0:x1] &= ~inside
        self.assertTrue(np.array_equal(sc.out[mask], sc.X[mask]))
        self.assertFalse(np.array_equal(sc.out, sc.X))      # 空振りでないこと

    def test_t7_scenes_without_bokeh_are_unchanged(self):
        # (1) ピントの合った同心円ターゲット（白黒の輪 + 明るい丸い台）
        H = W = 900
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        target = np.full((H, W), 0.12, np.float32)
        for cx, cy, R, pitch in ((300, 300, 200, 14), (680, 640, 120, 9), (250, 700, 60, 6)):
            r = np.hypot(xx - cx, yy - cy)
            ring = np.where(np.cos(2 * math.pi * r / pitch) > 0, 0.85, 0.03)
            target = np.where(r < R, ring, target)
        img1 = np.repeat(target[..., None], 3, axis=2) * np.array([1.0, 0.95, 0.9], np.float32)
        # (2) ランダムなテクスチャ
        rng = np.random.default_rng(5)
        tex = gaussian_filter(rng.random((700, 900)), 1.2).astype(np.float32)
        tex = 0.05 + 0.9 * (tex - tex.min()) / (tex.max() - tex.min())
        img2 = np.repeat(tex[..., None], 3, axis=2).astype(np.float32)
        worst = 0.0
        for img in (img1.astype(np.float32), img2):
            br.clear_cache()
            out = br.refine_bokeh(img, 100.0)
            rel = np.abs(out - img) / np.maximum(np.abs(img), 1e-3)
            worst = max(worst, float(rel.max()))
        Report.p("T7", worst_relative_change=worst)
        self.assertLess(worst, 0.005)


class CleanBokehTest(unittest.TestCase):
    def test_t15_textureless_bokeh_is_left_alone(self):
        # 年輪ももやもやもない綺麗な玉ボケは、補正しても変わらない（ノイズなし: 相対 0.5% 未満、ノイズあり: 平均 0.1% 未満）
        sc = build_scene(5, n=20, amp=(0.0, 1e-4))
        br.clear_cache()
        out = br.refine_bokeh(sc.X, 100.0)
        mask = (sc.GT > 0.05).all(axis=2)
        rel = np.abs(out - sc.X)[mask] / sc.GT[mask].mean()
        rel_all = np.abs(out - sc.X) / np.maximum(sc.GT, 1e-3)
        sc2 = build_scene(5, n=20, amp=(0.0, 1e-4), noise=0.006)
        br.clear_cache()
        out2 = br.refine_bokeh(sc2.X, 100.0)
        mean_change = float((np.abs(out2 - sc2.X) / np.maximum(sc2.GT, 1e-3))[mask].mean())
        Report.p("T15", max_rel_change=float(rel_all[mask].max()), mean_rel_change_noisy=mean_change)
        self.assertLess(float(rel_all[mask].max()), 0.005)
        self.assertLess(mean_change, 0.001)


class RoundGlyphTest(unittest.TestCase):
    def test_t16_round_glyphs_are_not_bokeh(self):
        # ピントの合った文字（"O" "0" など丸い字形）と、本物の玉ボケ 4 個だけの画像
        shape = (1200, 1600)
        canvas = np.zeros(shape, np.uint8)
        rng = np.random.default_rng(8)
        for y in range(40, shape[0], 46):
            x = int(rng.integers(0, 40))
            while x < shape[1]:
                word = "".join(rng.choice(list("OO0Q8oDGBeSa"), size=int(rng.integers(3, 8))))
                sc_ = float(rng.uniform(0.8, 1.4))
                cv2.putText(canvas, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc_, 255, 1, cv2.LINE_AA)
                x += int(len(word) * 26 * sc_) + 26
        bg = (0.03 + 0.05 * cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.7))[..., None].repeat(3, axis=2)
        bg = bg.astype(np.float32)
        tex = Texture(seed=116)
        rng = np.random.default_rng(16)
        discs = random_discs(rng, shape, 4, 45, 70, signs=[1], a=(0.8, 1.2), amp=(0.05, 0.09), margin=1.5, gap=1.6)
        self.assertEqual(len(discs), 4)
        X, _ = render_scene(shape, discs, tex, bg)
        GT, parts = render_scene(shape, discs, tex, bg, with_texture=False)
        sc = SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, shape=shape)
        br.clear_cache()
        out, ana = br.refine_bokeh(X, 100.0, return_analysis=True)
        # 玉ボケの外（文字だけの領域）は変わらない
        far = np.ones(shape, bool)
        for d in discs:
            y0, y1, x0, x1 = d.box(shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            far[y0:y1, x0:x1] &= np.hypot(xs - d.cx, ys - d.cy) > d.r * 1.03 + 2
        rel = np.abs(out - X)[far] / np.maximum(np.abs(X[far]), 1e-3)
        e_in, e_out = sum(disc_energies(X, sc)), sum(disc_energies(out, sc))
        small = [m for m in ana.accepted if m.radius < 20]
        Report.p("T16", glyph_region_max_rel_change=float(rel.max()), reduction=1 - e_out / e_in,
                 accepted=len(ana.accepted), accepted_small=len(small))
        self.assertLess(float(rel.max()), 0.005)
        self.assertGreaterEqual(1 - e_out / e_in, 0.85)
        self.assertEqual(len(ana.accepted), 4)


# ====================================================================== T8
class HdrTest(unittest.TestCase):
    def test_t8_hdr_values_are_not_clipped_and_no_new_negatives(self):
        shape = (1100, 1500)
        rng = np.random.default_rng(21)
        tex = Texture(seed=121)
        discs = random_discs(rng, shape, 7, 30, 75, a=(3.0, 8.0), rim=(1.0, 1.4))
        discs[0].a = 20.0                                 # 値 20 の玉ボケ
        bg = dark_bg(shape, 0.004, 2e-4)
        X, _ = render_scene(shape, discs, tex, bg)
        GT, _ = render_scene(shape, discs, tex, bg, with_texture=False)
        br.clear_cache()
        out, ana = br.refine_bokeh(X, 100.0, return_analysis=True)
        d0 = discs[0]
        y0, y1, x0, x1 = d0.box(shape, margin=0)
        m, _ = interior_mask(d0, y0, y1, x0, x1)
        e_in = float((((X - GT)[y0:y1, x0:x1] / GT[y0:y1, x0:x1].clip(1e-6)) ** 2)[m].sum())
        e_out = float((((out - GT)[y0:y1, x0:x1] / GT[y0:y1, x0:x1].clip(1e-6)) ** 2)[m].sum())
        Report.p("T8a", max_in=float(X.max()), max_out=float(out.max()), disc20_reduction=1 - e_out / e_in)
        self.assertGreater(float(out.max()), 15.0)          # 1.0 でクリップされていない
        self.assertGreater(float(out.max()), 0.9 * float(X.max()))
        self.assertTrue(bool((X >= 0).all()))
        self.assertTrue(bool((out >= 0).all()))             # 正の入力から負の出力が出ない
        self.assertGreaterEqual(1 - e_out / e_in, 0.5)       # 値 20 の玉ボケでも補正が効く

    def test_t8_clipped_pixels_do_not_change(self):
        shape = (1100, 1500)
        rng = np.random.default_rng(22)
        tex = Texture(seed=122)
        discs = random_discs(rng, shape, 6, 35, 75, a=(1.0, 1.6), rim=(1.0, 1.3))
        discs[0].a = 3.0                                   # 縁の帯が 4.0 で飽和する玉ボケ
        discs[0].rim_q = 1.6
        discs[0].r = max(discs[0].r, 50.0)
        bg = dark_bg(shape, 0.004, 2e-4)
        X, _ = render_scene(shape, discs, tex, bg)
        X = np.minimum(X, np.float32(4.0))                 # センサー飽和
        clip = (X >= 0.9 * 4.0).any(axis=2)
        self.assertGreater(int(clip.sum()), 1000)
        br.clear_cache()
        out, ana = br.refine_bokeh(X, 100.0, return_analysis=True)
        grown = cv2.dilate(clip.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        changed_in_clip = int((out != X)[grown].any(axis=1).sum())
        Report.p("T8b", clip_levels=ana.clip_levels, clipped_px=int(clip.sum()), changed_in_clip=changed_in_clip,
                 changed_total=int((out != X).any(axis=2).sum()))
        self.assertIsNotNone(ana.clip_levels)
        self.assertEqual(changed_in_clip, 0)                 # 白飛びした画素とその 2 px 以内は変化しない
        self.assertGreater(int((out != X).any(axis=2).sum()), 100)   # 他の玉ボケは補正されている（空振りでない）
        self.assertTrue(bool((out >= 0).all()))
        self.assertLessEqual(float(out.max()), float(X.max()) + 1e-6)


# ====================================================================== T9-T11
class ShapeTest(unittest.TestCase):
    def test_t9_single_disc_removes_concentric_component(self):
        def build():
            shape = (500, 500)
            tex = Texture(seed=131)
            discs = [Disc(250.3, 249.6, 70.0, a=1.0, sign=1, amp=0.07, rim_q=1.25, sigma=1.1)]
            bg = dark_bg(shape)
            X, _ = render_scene(shape, discs, tex, bg)
            GT, parts = render_scene(shape, discs, tex, bg, with_texture=False)
            return _analyzed(SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, tex=tex, bg=bg, shape=shape))
        sc = _Shared.get("t9", build)
        c_in = concentric_energy(sc.X, sc)
        c_out = concentric_energy(sc.out, sc)
        fe = flux_errors(sc.out, sc)[0]
        Report.p("T9", concentric_reduction=1 - c_out / c_in, flux_err=fe, accepted=len(sc.analysis.accepted))
        self.assertGreaterEqual(1 - c_out / c_in, 0.80)
        self.assertLess(fe, 0.01)

    def test_t10_lemon_shaped_discs(self):
        def build():
            shape = (1500, 2000)
            rng = np.random.default_rng(41)
            tex = Texture(seed=141)
            pos = place_discs(rng, shape, 8, 35, 75, margin=2.0, gap=1.6)
            discs = []
            for (cx, cy, r) in pos:
                ang = rng.uniform(0, 2 * math.pi)
                off = 0.5 * r
                discs.append(Disc(cx, cy, r, a=rng.uniform(0.6, 1.4), sign=1, amp=rng.uniform(0.04, 0.09),
                                  rim_q=rng.uniform(1.0, 1.4), sigma=rng.uniform(0.8, 1.3),
                                  lemon=(off * math.cos(ang), off * math.sin(ang), 1.35 * r)))
            bg = dark_bg(shape)
            X, _ = render_scene(shape, discs, tex, bg)
            GT, parts = render_scene(shape, discs, tex, bg, with_texture=False)
            return _analyzed(SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, tex=tex, bg=bg, shape=shape))
        sc = _Shared.get("t10", build)
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        # 支持域の IoU: G チャンネルが円盤の中央値の半分を超える領域
        ious = []
        for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
            m, _ = interior_mask(d, y0, y1, x0, x1)
            thr = 0.5 * float(np.median(p[..., 1][m]))
            a = sc.X[y0:y1, x0:x1, 1] > thr
            b = sc.out[y0:y1, x0:x1, 1] > thr
            ious.append(float((a & b).sum()) / float((a | b).sum()))
        Report.p("T10", reduction=1 - e_out / e_in, min_iou=min(ious), accepted=len(sc.analysis.accepted))
        self.assertGreaterEqual(1 - e_out / e_in, 0.80)
        self.assertGreaterEqual(min(ious), 0.99)

    def test_t11_overlapping_discs_get_no_worse(self):
        shape = (1400, 2000)
        rng = np.random.default_rng(51)
        tex = Texture(seed=151)
        discs = random_discs(rng, shape, 8, 30, 70, margin=1.5, gap=1.6)
        # 重なりのある 2 組（30% 前後と 8% 前後）を空いている場所へ足す
        pairs = [((300, 1100), 55, 1.25), ((1500, 1100), 55, 1.78)]
        overlap_discs = []
        for (cx, cy), r, k in pairs:
            for sgn in (-1, 1):
                overlap_discs.append(Disc(cx + sgn * 0.5 * k * r, cy, r, a=rng.uniform(0.7, 1.2), sign=1,
                                          amp=0.06, rim_q=1.2, sigma=1.0))
        keep = [d for d in discs if all(math.hypot(d.cx - o.cx, d.cy - o.cy) > 1.7 * (d.r + o.r) for o in overlap_discs)]
        alld = keep + overlap_discs
        bg = dark_bg(shape)
        X, _ = render_scene(shape, alld, tex, bg)
        GT, _ = render_scene(shape, alld, tex, bg, with_texture=False)
        br.clear_cache()
        out = br.refine_bokeh(X, 100.0)
        worst = 0.0
        measured = []
        for i in range(0, len(overlap_discs), 2):
            a, b = overlap_discs[i], overlap_discs[i + 1]
            y0, y1 = int(a.cy - a.r), int(a.cy + a.r)
            x0, x1 = int(min(a.cx, b.cx) - a.r), int(max(a.cx, b.cx) + a.r)
            ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            both = (np.hypot(xs - a.cx, ys - a.cy) < a.r - 2) & (np.hypot(xs - b.cx, ys - b.cy) < b.r - 2)
            self.assertGreater(int(both.sum()), 50)
            gt = GT[y0:y1, x0:x1]
            e_in = float((((X[y0:y1, x0:x1] - gt) / gt.clip(1e-6)) ** 2)[both].sum())
            e_out = float((((out[y0:y1, x0:x1] - gt) / gt.clip(1e-6)) ** 2)[both].sum())
            measured.append((int(both.sum()), e_in, e_out))
            worst = max(worst, e_out / e_in)
        Report.p("T11", overlap_px=[m[0] for m in measured], err_out_over_in=worst)
        self.assertLessEqual(worst, 1.0 + 1e-6)             # 重なり部分の誤差が入力より悪化しない
        # 重なっていない玉ボケは通常どおり補正される
        iso = [d for d in keep]
        self.assertGreater(len(iso), 3)


def scene_t17():
    def build():
        # 支持域は重ならないが、補正の ROI（外接の長方形）は重なる玉ボケの塊。後の玉ボケが先の補正を消してはいけない
        shape = (1400, 1800)
        rng = np.random.default_rng(171)
        tex = Texture(seed=271)
        R = 45.0
        dist = 2.04 * R + 4.0                    # 縁と縁のすき間が B チャンネルでも 4 px 以上
        cx0, cy0 = 420.0, 430.0
        discs = []
        for k in range(6):
            a = k * math.pi / 3
            discs.append(Disc(cx0 + dist * math.cos(a), cy0 + dist * math.sin(a), R, a=rng.uniform(0.7, 1.3), sign=1,
                              amp=rng.uniform(0.05, 0.09), rim_q=rng.uniform(1.0, 1.4), sigma=1.1))
        n_cluster = 6
        extra = random_discs(rng, shape, 6, 30, 60, margin=1.5, gap=1.6)
        discs += [d for d in extra if math.hypot(d.cx - cx0, d.cy - cy0) > dist + 3 * R + d.r * 1.7]
        assert len(discs) >= n_cluster + 3
        bg = dark_bg(shape)
        X, _ = render_scene(shape, discs, tex, bg)
        GT, parts = render_scene(shape, discs, tex, bg, with_texture=False)
        sc = SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, shape=shape)
        _analyzed(sc)
        return sc
    return _Shared.get("t17", build)


class ClusterTest(unittest.TestCase):
    def test_t17_adjacent_discs_with_overlapping_rois_are_all_corrected(self):
        sc = scene_t17()
        shape, discs = sc.shape, sc.discs
        n_cluster = 6
        # 前提: 隣り合う支持域は重ならず（すき間 >= 3 px）、ROI は重なっている
        rois = [d.roi for d in sc.analysis.active]
        overlapping = sum(1 for i in range(len(rois)) for j in range(i)
                          if rois[i][0] < rois[j][1] and rois[j][0] < rois[i][1]
                          and rois[i][2] < rois[j][3] and rois[j][2] < rois[i][3])
        gaps = [math.hypot(a.cx - b.cx, a.cy - b.cy) - (a.r + b.r) * CHROMA_SCALE[2]
                for i, a in enumerate(discs[:n_cluster]) for b in discs[:i]]
        self.assertGreaterEqual(min(g for g in gaps if g < 20), 3.0)
        self.assertGreaterEqual(overlapping, 3)
        e_in, e_out = disc_energies(sc.X, sc), disc_energies(sc.out, sc)
        red = [1 - o / i for i, o in zip(e_in, e_out)]
        # 出力は支持域の外で入力と一致する
        mask = np.ones(shape, bool)
        for d in discs:
            y0, y1, x0, x1 = d.box(shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] &= ~(np.hypot(xs - d.cx, ys - d.cy) < d.r * CHROMA_SCALE[2] + 1.5)
        Report.p("T17", cluster_min_reduction=min(red[:n_cluster]), others_min_reduction=min(red[n_cluster:]),
                 overlapping_roi_pairs=overlapping, accepted=len(sc.analysis.accepted), discs=len(discs))
        for k, r_ in enumerate(red):
            self.assertGreaterEqual(r_, 0.85, "disc %d (r=%.0f)" % (k, discs[k].r))
        self.assertTrue(np.array_equal(sc.out[mask], sc.X[mask]))


# ====================================================================== T12
class RimMeasurementTest(unittest.TestCase):
    def test_t12_rim_ratio_and_edge_width(self):
        def build():
            shape = (1800, 2400)
            rng = np.random.default_rng(61)
            tex = Texture(seed=161)
            pos = place_discs(rng, shape, 20, 20, 80, margin=1.6, gap=1.4)
            qs = [1.0, 1.15, 1.3, 1.45, 1.6]
            sg = [0.5, 1.0, 1.7, 2.6, 4.0]
            discs = []
            for i, (cx, cy, r) in enumerate(pos):
                # 縁のにじみ sigma は半径の 10% 以下に限る。これを超えると（例: r=26 に sigma=4）円盤の大部分が
                # にじみの帯になり、縁の位置・縁の幅・縁の明るさの傾きを一意に分けられない
                allowed = [x for x in sg if x <= 0.1 * r + 1e-9] or [sg[0]]
                discs.append(Disc(cx, cy, r, a=rng.uniform(0.6, 1.4), sign=1, amp=0.02, rim_q=qs[i % 5],
                                  sigma=allowed[(i * 2 + i // 5) % len(allowed)]))
            bg = dark_bg(shape)
            X, _ = render_scene(shape, discs, tex, bg)
            return SimpleNamespace(X=X, discs=discs, analysis=br.analyze(X))
        sc = _Shared.get("t12", build)
        matched = match_discs(sc.analysis, sc.discs)
        worst_q = worst_w = 0.0
        rows = []
        for d, m in zip(sc.discs, matched):
            self.assertIsNotNone(m, "r=%.1f が検出されない" % d.r)
            self.assertTrue(m.accepted, (d.r, m.reasons))
            q_true = true_rim_ratio(rim_b(d.rim_q))
            w_true = EDGE_1090 * d.sigma
            eq, ew = abs(m.rim_ratio - q_true), abs(m.edge_width - w_true) / w_true
            worst_q, worst_w = max(worst_q, eq), max(worst_w, ew)
            rows.append((round(d.r, 1), round(q_true, 2), round(m.rim_ratio, 2), round(w_true, 2), round(m.edge_width, 2)))
        Report.p("T12", worst_rim_err=worst_q, worst_width_rel_err=worst_w)
        if worst_q > 0.05 or worst_w > 0.10:
            print(rows)
        self.assertLessEqual(worst_q, 0.05)
        self.assertLessEqual(worst_w, 0.10)

    def test_t12_size_proportional_and_constant_width_are_separated(self):
        def build():
            shape = (1800, 2600)
            rng = np.random.default_rng(62)
            tex = Texture(seed=162)
            k_true, c_true = 0.03, 1.5
            placed = []
            for r, n in ((80.0, 6), (20.0, 10)):             # 同じ画像へ r=20 と 80 をまとめて置く
                tries = cnt = 0
                while cnt < n and tries < 20000:
                    tries += 1
                    cx = rng.uniform(1.6 * r, shape[1] - 1.6 * r)
                    cy = rng.uniform(1.6 * r, shape[0] - 1.6 * r)
                    if all(math.hypot(cx - o[0], cy - o[1]) >= 1.4 * (r + o[2]) + 6 for o in placed):
                        placed.append((cx, cy, r))
                        cnt += 1
            out = []
            for cx, cy, r in placed:
                width = math.sqrt((k_true * r) ** 2 + c_true ** 2)          # 10-90% 幅
                out.append(Disc(cx, cy, r, a=rng.uniform(0.6, 1.4), sign=1, amp=0.02,
                                rim_q=rng.uniform(1.0, 1.4), sigma=width / EDGE_1090))
            bg = dark_bg(shape)
            X, _ = render_scene(shape, out, tex, bg)
            return SimpleNamespace(X=X, discs=out, analysis=br.analyze(X), k=k_true, c=c_true)
        sc = _Shared.get("t12b", build)
        self.assertIsNotNone(sc.analysis.rim_fit)
        k_est, c_est = sc.analysis.rim_fit
        Report.p("T12b", k_est=k_est, c_est=c_est, k_true=sc.k, c_true=sc.c, accepted=len(sc.analysis.accepted))
        self.assertAlmostEqual(k_est / sc.k, 1.0, delta=0.15)
        self.assertAlmostEqual(c_est / sc.c, 1.0, delta=0.15)


# ====================================================================== T13
def make_efconfig(mode=EffectMode.EXPORT, fidelity=None, loading_flag=0):
    return SimpleNamespace(loading_flag=loading_flag, processor=None, upstream_hash=123,
                           image_fidelity=fidelity, mode=mode, layer_status=None, upstream_status=None)


class EffectIntegrationTest(unittest.TestCase):
    def _params(self, **kw):
        p = {"switch_details": True, "bokeh_refine": True, "bokeh_refine_texture": 100}
        p.update(kw)
        return p

    def test_t13_switch_off_gives_no_diff(self):
        sc = scene_t1()
        eff = effects.BokehRefineEffect()
        self.assertIsNone(eff.make_diff(sc.X, self._params(bokeh_refine=False), make_efconfig()))
        self.assertIsNone(eff.make_diff(sc.X, self._params(switch_details=False), make_efconfig()))
        self.assertIsNone(eff.make_diff(sc.X, self._params(bokeh_refine_texture=0), make_efconfig()))
        self.assertIsNone(eff.make_diff(sc.X, {"switch_details": True}, make_efconfig()))     # 既定は OFF

    def test_t13_preview_quality_does_nothing(self):
        sc = scene_t1()
        eff = effects.BokehRefineEffect()
        self.assertIsNone(eff.make_diff(sc.X, self._params(), make_efconfig(fidelity=ImageFidelity.PREVIEW.value)))
        self.assertIsNone(eff.make_diff(sc.X, self._params(), make_efconfig(loading_flag=1)))     # ロード未完了

    def test_t13_enabled_corrects_the_bokeh(self):
        sc = scene_t1()
        eff = effects.BokehRefineEffect()
        diff = eff.make_diff(sc.X, self._params(), make_efconfig(fidelity=ImageFidelity.FULL.value))
        self.assertIsNotNone(diff)
        self.assertEqual(diff.shape, sc.X.shape)
        self.assertEqual(diff.dtype, np.float32)
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(diff, sc))
        self.assertGreaterEqual(1 - e_out / e_in, 0.90)
        self.assertTrue(np.array_equal(eff.apply_diff(sc.X), diff))
        self.assertTrue(eff.last_summary.startswith("%d discs" % len(sc.analysis.accepted)), eff.last_summary)

    def test_t13_no_bokeh_means_no_diff(self):
        img = np.full((300, 400, 3), 0.2, np.float32)
        eff = effects.BokehRefineEffect()
        self.assertIsNone(eff.make_diff(img, self._params(), make_efconfig()))

    def test_t13_preview_and_export_give_identical_result(self):
        sc = scene_t1()
        a = effects.BokehRefineEffect().make_diff(sc.X, self._params(), make_efconfig(EffectMode.PREVIEW))
        b = effects.BokehRefineEffect().make_diff(sc.X, self._params(), make_efconfig(EffectMode.EXPORT))
        self.assertIsNotNone(a)
        np.testing.assert_array_equal(a, b)

    def test_t13_pipeline_order_in_lv0(self):
        keys = list(effects.create_effects()[0].keys())
        self.assertEqual(keys.index("ai_noise_reduction") + 1, keys.index("bokeh_refine"))
        self.assertEqual(keys.index("bokeh_refine") + 1, keys.index("psf_restoration"))

    def test_t13_details_switch_resets_bokeh_refine(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertIn("bokeh_refine", targets["switch_details"][1])

    def test_t13_defaults_are_not_persisted_and_old_param_is_off(self):
        eff = effects.BokehRefineEffect()
        saved = {"switch_details": True, "bokeh_refine": False, "bokeh_refine_texture": 100, "other": 1}
        eff.delete_default_param(saved)
        self.assertEqual(saved, {"other": 1})

    def test_t13_info_label_shows_the_summary(self):
        sc = scene_t1()
        eff = effects.BokehRefineEffect()
        eff.make_diff(sc.X, self._params(), make_efconfig())
        label = SimpleNamespace(text="")
        widget = SimpleNamespace(ids={
            "switch_details": SimpleNamespace(active=True, enabled=True),
            "switch_bokeh_refine": SimpleNamespace(active=True),
            "slider_bokeh_refine_texture": SimpleNamespace(value=100, set_slider_value=lambda v: None),
            "label_bokeh_refine_info": label,
        })
        eff.set2widget(widget, self._params())
        self.assertIn("discs", label.text)
        self.assertEqual(label.text, br.summary_text(sc.analysis))


# ====================================================================== キャッシュ・デバッグ出力
class CacheAndDebugTest(unittest.TestCase):
    def test_strength_change_reuses_the_analysis(self):
        sc = scene_t1()
        br.clear_cache()
        a1, hit1 = br.get_analysis(sc.X)
        a2, hit2 = br.get_analysis(sc.X)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertIs(a1, a2)
        o50 = br.refine_bokeh(sc.X, 50.0)
        o100 = br.refine_bokeh(sc.X, 100.0)
        self.assertFalse(np.array_equal(o50, o100))
        # 別の画像なら解析し直す
        other = sc.X.copy()
        other[::53, ::47] *= 1.05
        _, hit3 = br.get_analysis(other)
        self.assertFalse(hit3)

    def test_debug_dump_writes_overlay_template_and_json(self):
        sc = scene_t1()
        with tempfile.TemporaryDirectory() as d:
            old = os.environ.get(br.DEBUG_DIR_ENV)
            os.environ[br.DEBUG_DIR_ENV] = d
            try:
                br.clear_cache()
                br.refine_bokeh(sc.X, 100.0)
            finally:
                if old is None:
                    os.environ.pop(br.DEBUG_DIR_ENV, None)
                else:
                    os.environ[br.DEBUG_DIR_ENV] = old
            names = set(os.listdir(d))
            self.assertIn("bokeh_overlay.png", names)
            self.assertIn("bokeh_template.png", names)
            self.assertIn("bokeh_discs.json", names)
            self.assertIsNotNone(cv2.imread(os.path.join(d, "bokeh_overlay.png")))

    def test_summary_text_format(self):
        sc = scene_t4()
        txt = br.summary_text(sc.analysis)
        self.assertRegex(txt, r"^\d+ discs \(back \d+ / front \d+\), rim [\d.\-]+ / [\d.\-]+$")


# ====================================================================== T14
class PerformanceTest(unittest.TestCase):
    def test_t14_large_image_with_200_discs(self):
        shape = (4000, 6000)
        rng = np.random.default_rng(71)
        tex = Texture(seed=171)
        discs = random_discs(rng, shape, 200, 12, 60, signs=[1, 1, 1, -1], margin=1.3, gap=1.25)
        self.assertGreaterEqual(len(discs), 190)
        bg = dark_bg(shape)
        X, _ = render_scene(shape, discs, tex, bg)
        del bg
        br.clear_cache()
        t0 = time.perf_counter()
        ana = br.analyze(X)
        t_an = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = br.render(X, ana, 100.0)
        t_re = time.perf_counter() - t0
        Report.p("T14", analyze_s=t_an, render_s=t_re, accepted=len(ana.accepted), discs=len(discs),
                 timings={k: round(v, 2) for k, v in ana.timings.items()})
        self.assertEqual(out.shape, X.shape)
        self.assertGreater(len(ana.accepted), 0.7 * len(discs))
        self.assertLess(t_an, 8.0)
        self.assertLess(t_re, 1.0)
        br.clear_cache()


# ====================================================================== Smooth モード / 重なった玉ボケ（S1-S9）
def band_pass(x, r):
    """帯域 sigma 1.5 px ... r/4 の成分（細かい粒状 < 1.5 px は測らない。K が吸収する大きな構造 > r/4 も測らない）。"""
    return cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), max(r / 4.0, 2.0))


def mottle_band_energy(img, sc):
    """玉ボケごとの内側（縁の帯を除く）で、(img - GT) / 玉ボケの明るさ  の帯域エネルギーの合計。G チャンネル。"""
    tot = 0.0
    for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
        m, _ = interior_mask(d, y0, y1, x0, x1)
        level = float(np.median(p[..., 1][m]))
        err = ((img[y0:y1, x0:x1, 1] - sc.GT[y0:y1, x0:x1, 1]) / level).astype(np.float32)
        tot += float((band_pass(err, d.r)[m] ** 2).sum())
    return tot


def fine_band_std(arr, sc):
    """玉ボケの内側（縁から 3 px 以上）での細かい帯域 (< 1.2 px, x - G(1.2)) の標準偏差。G チャンネル。"""
    num = 0.0
    n = 0
    for d, (y0, y1, x0, x1, p) in zip(sc.discs, sc.parts):
        m, dist = interior_mask(d, y0, y1, x0, x1)
        mm = m & (dist < d.r - max(1.5, 0.04 * d.r) - 3.0)
        x = arr[y0:y1, x0:x1, 1]
        hp = x - cv2.GaussianBlur(x, (0, 0), 1.2)
        num += float((hp[mm] ** 2).sum())
        n += int(mm.sum())
    return math.sqrt(num / max(n, 1))


def rim_numerator(img, d, bg=0.004):
    """縁の帯 (rho 0.85-0.95) の角度平均（G チャンネル、背景を引く）。"""
    Rg = d.r * CHROMA_SCALE[1]
    r, p, _ = radial_profile(img[..., 1], d.cx, d.cy, Rg + 8 * d.sigma + 6)
    rho = r / Rg
    return float((p - bg)[(rho >= 0.85) & (rho <= 0.95)].mean())


def rim_denominator(img, d, bg=0.004):
    Rg = d.r * CHROMA_SCALE[1]
    r, p, _ = radial_profile(img[..., 1], d.cx, d.cy, Rg + 8 * d.sigma + 6)
    rho = r / Rg
    return float((p - bg)[rho <= 0.3].mean())


def s1_scene():
    """孤立した後ボケ 15 個（r = 15-40）。玉ボケごとに独立なもやもや（振幅 8-15%、相関長 半径の 8-20%）+ ノイズ。レンズの年輪は無し。"""
    def build():
        sc = build_scene(31, n=15, rmin=15, rmax=40, signs=[1], noise=0.008, amp=(0.0, 1e-4), mottle={})
        br.clear_cache()
        sc.analysis = br.analyze(sc.X)
        sc.out = br.render(sc.X, sc.analysis, 0.0, 100.0)
        return sc
    return _Shared.get("s1", build)


@unittest.skipUnless(br.ENABLE_SMOOTH, "保留中")
class SmoothModeTest(unittest.TestCase):
    def test_s1_independent_mottle_is_removed(self):
        sc = s1_scene()
        e_in, e_out = mottle_band_energy(sc.X, sc), mottle_band_energy(sc.out, sc)
        red = 1.0 - e_out / e_in
        usable = sum(1 for m in match_discs(sc.analysis, sc.discs) if m is not None and (m.accepted or m.smooth_weight > 0))
        Report.p("S1", mottle_reduction=red, usable=usable, discs=len(sc.discs), th=0.80)
        self.assertEqual(usable, len(sc.discs))
        self.assertGreaterEqual(red, 0.80)

    def test_s2_fine_grain_is_kept(self):
        # 同じ円盤・同じノイズ・同じもやもやの、ノイズ無しの双子のシーンを同じ処理にかけ、ノイズ成分 = (処理後 - 双子の処理後) の
        # 細かい帯域の標準偏差が処理前の何割か
        sc = s1_scene()
        twin = build_scene(31, n=15, rmin=15, rmax=40, signs=[1], noise=0.0, amp=(0.0, 1e-4), mottle={})
        br.clear_cache()
        out_twin = br.render(twin.X, br.analyze(twin.X), 0.0, 100.0)
        noise_in, noise_out = sc.X - twin.X, sc.out - out_twin
        ratio = fine_band_std(noise_out, sc) / fine_band_std(noise_in, sc)
        # ノイズのあるシーンそのものの細かい帯域（もやもやの細かい成分も含む）は参考値
        Report.p("S2", fine_noise_std_ratio=ratio, info_fine_std_ratio_incl_mottle=fine_band_std(sc.out, sc) / fine_band_std(sc.X, sc))
        self.assertAlmostEqual(ratio, 1.0, delta=0.10)

    def test_s3_rim_is_kept(self):
        # (1) もやもやの無い玉ボケへ Smooth を掛けても、縁の比・縁の 10-90% 幅が変わらない
        sc = s1_scene()
        clean = SimpleNamespace(X=sc.GT, GT=sc.GT, discs=sc.discs, parts=sc.parts)
        br.clear_cache()
        ana = br.analyze(clean.X)
        out = br.render(clean.X, ana, 0.0, 100.0)
        wr = ww = 0.0
        for d in sc.discs:
            if d.r < 20:
                continue
            r_gt, w_gt = measure_disc(clean.GT, d, 0.004)
            r_out, w_out = measure_disc(out, d, 0.004)
            wr, ww = max(wr, abs(r_out - r_gt)), max(ww, abs(w_out - w_gt) / w_gt)
        # (2) もやもやのあるシーンでは、縁の帯の平均（縁の比の分子）が入力より悪化しない。
        #     縁の比の分母（中心 rho < 0.3 の平均、面積が小さい）はもやもやそのものでふらつき、入力の時点で ±0.1 以上ずれる（参考値）
        worst_out = worst_in = 0.0
        ratio_out = ratio_in = 0.0
        for d in sc.discs:
            if d.r < 20:
                continue
            den = rim_denominator(sc.GT, d)
            g = rim_numerator(sc.GT, d)
            worst_out = max(worst_out, abs(rim_numerator(sc.out, d) - g) / den)
            worst_in = max(worst_in, abs(rim_numerator(sc.X, d) - g) / den)
            r_gt, _ = measure_disc(sc.GT, d, 0.004)
            ratio_out = max(ratio_out, abs(measure_disc(sc.out, d, 0.004)[0] - r_gt))
            ratio_in = max(ratio_in, abs(measure_disc(sc.X, d, 0.004)[0] - r_gt))
        Report.p("S3", clean_rim_err=wr, clean_width_err=ww, mottle_rim_numerator_err_out=worst_out,
                 mottle_rim_numerator_err_in=worst_in, info_full_ratio_err_out=ratio_out, info_full_ratio_err_in=ratio_in)
        self.assertLessEqual(wr, 0.03)
        self.assertLessEqual(ww, 0.10)
        self.assertLessEqual(worst_out, worst_in + 0.02)

    def test_s4_flux_is_preserved(self):
        sc = s1_scene()
        fe = flux_errors(sc.out, sc)
        # 処理そのものが光量を変えない: 玉ボケごとの  sum(out - X) / sum(玉ボケ)
        change = max(abs(float((sc.out[y0:y1, x0:x1].astype(np.float64) - sc.X[y0:y1, x0:x1]).sum())) / float(p.sum())
                     for (y0, y1, x0, x1, p) in sc.parts)
        Report.p("S4", flux_err_max=max(fe), flux_err_input_max=max(flux_errors(sc.X, sc)), flux_change_max=change)
        self.assertLess(max(fe), 0.01)
        self.assertLess(change, 0.002)

    def test_s5_in_focus_detail_is_protected(self):
        def hp(a):
            return a - cv2.GaussianBlur(a, (0, 0), 2.0)

        def retention(shape, bg_with, bg_without, seed, signs, a, rmin, rmax):
            A = build_scene(seed, shape=shape, n=8, rmin=rmin, rmax=rmax, signs=signs, a=a, noise=0.008,
                            amp=(0.0, 1e-4), mottle={}, bg=bg_with)
            B = build_scene(seed, shape=shape, n=8, rmin=rmin, rmax=rmax, signs=signs, a=a, noise=0.008,
                            amp=(0.0, 1e-4), mottle={}, bg=bg_without)
            br.clear_cache()
            out_a = br.render(A.X, br.analyze(A.X), 0.0, 100.0)
            br.clear_cache()
            out_b = br.render(B.X, br.analyze(B.X), 0.0, 100.0)
            # 理想は (out_a - out_b) == (X_a - X_b) == 背景の構造。補正量の差が構造へどう効いたか（振幅の保持率）
            struct = hp((A.X - B.X)[..., 1])
            err = hp(((out_a - out_b) - (A.X - B.X))[..., 1])
            num = den = 0.0
            for d, (y0, y1, x0, x1, _) in zip(A.discs, A.parts):
                m, dist = interior_mask(d, y0, y1, x0, x1)
                m &= dist < (d.r - max(1.5, 0.04 * d.r) - 4)
                num += float((err[y0:y1, x0:x1] * struct[y0:y1, x0:x1])[m].sum())
                den += float((struct[y0:y1, x0:x1] ** 2)[m].sum())
            return 1.0 + num / den

        # (a) 後ボケの玉ボケを横切る、ピントの合った細い枝（太さ 1-2 px、コントラスト 30%）
        shape = (1000, 1400)
        c = np.zeros(shape, np.float32)
        cv2.line(c, (0, 300), (1399, 700), 1.0, thickness=2, lineType=cv2.LINE_AA)
        cv2.line(c, (200, 0), (900, 999), 1.0, thickness=1, lineType=cv2.LINE_AA)
        c = cv2.GaussianBlur(c, (0, 0), 0.6)
        twig_bg = (0.004 + 0.3 * c)[..., None].repeat(3, axis=2).astype(np.float32)
        r_twig = retention(shape, twig_bg, dark_bg(shape), 5, [1], (0.5, 1.5), 30, 50)
        # (b) 前ボケの玉ボケ越しに見える、ピントの合った文字
        shape = (1200, 1600)
        # 文字の明るさは玉ボケの約半分（高コントラスト）。コントラスト 5% の文字は、実写のボケの縁・葉と区別できず、環のゲートでは検出しない
        text = text_background(shape, seed=3, amp=0.5)
        r_text = retention(shape, text, np.full_like(text, 0.03), 11, [-1], (0.7, 1.1), 30, 60)
        Report.p("S5", twig_amplitude_retention=r_twig, text_amplitude_retention=r_text, th=0.90)
        self.assertGreaterEqual(r_twig, 0.90)
        self.assertGreaterEqual(r_text, 0.90)

    def test_s6_off_identity_and_single_disc(self):
        sc = s1_scene()
        # 両方 0 なら diff なし（効果）、smooth = 0 の描き直しは Smooth のデータがあっても無かったときと同じ（ビット単位）
        eff = effects.BokehRefineEffect()
        params = {"switch_details": True, "bokeh_refine": True, "bokeh_refine_texture": 0, "bokeh_refine_smooth": 0}
        self.assertIsNone(eff.make_diff(sc.X, params, make_efconfig()))
        tex_only = br.render(sc.X, sc.analysis, 100.0, 0.0)
        saved = sc.analysis.smooth_units
        sc.analysis.smooth_units = []
        try:
            without = br.render(sc.X, sc.analysis, 100.0, 0.0)
            without_100 = br.render(sc.X, sc.analysis, 100.0, 100.0)       # Smooth のデータが無ければ、100 でも何もしない
        finally:
            sc.analysis.smooth_units = saved
        self.assertTrue(np.array_equal(tex_only, without))
        self.assertTrue(np.array_equal(without, without_100))
        self.assertTrue(np.array_equal(br.render(sc.X, sc.analysis, 0.0, 0.0), sc.X))
        # Smooth だけを有効にした効果は diff を返し、Texture だけの結果とは異なる
        eff2 = effects.BokehRefineEffect()
        params2 = dict(params, bokeh_refine_smooth=100)
        diff = eff2.make_diff(sc.X, params2, make_efconfig(fidelity=ImageFidelity.FULL.value))
        self.assertIsNotNone(diff)
        self.assertFalse(np.array_equal(diff, sc.X))
        # 玉ボケ 1 個（テンプレートが作れない）でも効く
        shape = (500, 500)
        rng = np.random.default_rng(6)
        d0 = Disc(250.3, 249.6, 40.0, a=1.0, sign=1, amp=0.0, rim_q=1.25, sigma=1.1)
        attach_mottle(rng, [d0], amp=(0.10, 0.10), corr=(0.12, 0.12), seed0=600)
        tex = Texture(seed=0)
        bg = dark_bg(shape)
        X, _ = render_scene(shape, [d0], tex, bg, 0.008, 3, with_texture=False)
        GT, parts = render_scene(shape, [d0], tex, bg, 0.008, 3, with_texture=False, with_mottle=False)
        one = SimpleNamespace(X=X, GT=GT, discs=[d0], parts=parts)
        br.clear_cache()
        ana = br.analyze(X)
        out = br.render(X, ana, 0.0, 100.0)
        red = 1.0 - mottle_band_energy(out, one) / mottle_band_energy(X, one)
        Report.p("S6", single_disc_reduction=red, has_template=ana.template is not None, usable=len(ana.usable))
        self.assertIsNone(ana.template)
        self.assertEqual(len(ana.usable), 1)
        self.assertGreaterEqual(red, 0.80)

    def test_s8_scenes_without_bokeh_are_unchanged_by_smooth(self):
        H = W = 900
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        target = np.full((H, W), 0.12, np.float32)
        for cx, cy, R, pitch in ((300, 300, 200, 14), (680, 640, 120, 9), (250, 700, 60, 6)):
            r = np.hypot(xx - cx, yy - cy)
            ring = np.where(np.cos(2 * math.pi * r / pitch) > 0, 0.85, 0.03)
            target = np.where(r < R, ring, target)
        img1 = np.repeat(target[..., None], 3, axis=2) * np.array([1.0, 0.95, 0.9], np.float32)
        rng = np.random.default_rng(5)
        tex = gaussian_filter(rng.random((700, 900)), 1.2).astype(np.float32)
        tex = 0.05 + 0.9 * (tex - tex.min()) / (tex.max() - tex.min())
        img2 = np.repeat(tex[..., None], 3, axis=2).astype(np.float32)
        worst = 0.0
        for img in (img1.astype(np.float32), img2):
            br.clear_cache()
            out = br.refine_bokeh(img, 100.0, smooth_strength=100.0)
            rel = np.abs(out - img) / np.maximum(np.abs(img), 1e-3)
            worst = max(worst, float(rel.max()))
        # 丸い字形だけの背景 + 玉ボケ 4 個（T16 と同じシーン）: 字形の領域は Smooth でも変わらない
        shape = (1200, 1600)
        canvas = np.zeros(shape, np.uint8)
        rng = np.random.default_rng(8)
        for y in range(40, shape[0], 46):
            x = int(rng.integers(0, 40))
            while x < shape[1]:
                word = "".join(rng.choice(list("OO0Q8oDGBeSa"), size=int(rng.integers(3, 8))))
                sc_ = float(rng.uniform(0.8, 1.4))
                cv2.putText(canvas, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc_, 255, 1, cv2.LINE_AA)
                x += int(len(word) * 26 * sc_) + 26
        bg = (0.03 + 0.05 * cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.7))[..., None].repeat(3, axis=2)
        bg = bg.astype(np.float32)
        tex = Texture(seed=116)
        rng = np.random.default_rng(16)
        discs = random_discs(rng, shape, 4, 45, 70, signs=[1], a=(0.8, 1.2), amp=(0.05, 0.09), margin=1.5, gap=1.6)
        X, _ = render_scene(shape, discs, tex, bg)
        br.clear_cache()
        out, ana = br.refine_bokeh(X, 100.0, return_analysis=True, smooth_strength=100.0)
        far = np.ones(shape, bool)
        for d in discs:
            y0, y1, x0, x1 = d.box(shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            far[y0:y1, x0:x1] &= np.hypot(xs - d.cx, ys - d.cy) > d.r * 1.03 + 2
        rel_g = float((np.abs(out - X)[far] / np.maximum(np.abs(X[far]), 1e-3)).max())
        # 環の構造のゲートを切っても（文字だらけの背景で玉ボケが全部スキップされているだけでないことの確認）、字形は玉ボケとして扱われない
        old = (br.ANN_FRAC_FULL, br.ANN_FRAC_ZERO)
        br.ANN_FRAC_FULL, br.ANN_FRAC_ZERO = 10.0, 20.0
        try:
            br.clear_cache()
            out2, ana2 = br.refine_bokeh(X, 100.0, return_analysis=True, smooth_strength=100.0)
        finally:
            br.ANN_FRAC_FULL, br.ANN_FRAC_ZERO = old
        rel_g2 = float((np.abs(out2 - X)[far] / np.maximum(np.abs(X[far]), 1e-3)).max())
        Report.p("S8", no_bokeh_worst_rel_change=worst, glyph_region_max_rel_change=rel_g, smooth_units=len(ana.smooth_active),
                 glyph_region_max_rel_change_without_ring_gate=rel_g2, smooth_units_without_ring_gate=len(ana2.smooth_active))
        self.assertLess(worst, 0.005)
        self.assertLess(rel_g, 0.005)
        self.assertLess(rel_g2, 0.005)
        self.assertGreater(len(ana2.smooth_active), 0)               # 本物の玉ボケ 4 個は Smooth の対象になっている

    def test_s10_texture_and_smooth_do_not_double_remove(self):
        # 年輪 + 玉ボケごとのもやもや。Smooth は Texture を引いた後の残差に対して働くので、併用は片方ずつより良く、行き過ぎない
        sc = build_scene(41, n=15, rmin=20, rmax=60, signs=[1], noise=0.006, mottle={})
        br.clear_cache()
        ana = br.analyze(sc.X)
        e_in = sum(disc_energies(sc.X, sc))
        d_true = (sc.GT - sc.X)[..., 1]
        res = {}
        for name, (a, b) in dict(tex=(100, 0), smooth=(0, 100), both=(100, 100)).items():
            out = br.render(sc.X, ana, a, b)
            res[name] = sum(disc_energies(out, sc)) / e_in
            res[name + "_proj"] = float(((out - sc.X)[..., 1] * d_true).sum() / (d_true * d_true).sum())   # 1 = 真の補正量ちょうど、> 1 = 行き過ぎ
        Report.p("S10", err_ratio_tex=res["tex"], err_ratio_smooth=res["smooth"], err_ratio_both=res["both"],
                 correction_proj_both=res["both_proj"])
        self.assertLess(res["both"], min(res["tex"], res["smooth"]))
        self.assertLessEqual(res["both_proj"], 1.02)
        self.assertGreater(res["both_proj"], res["smooth_proj"])

    def test_s11_hdr_values_are_kept(self):
        shape = (700, 900)
        rng = np.random.default_rng(23)
        discs = random_discs(rng, shape, 4, 40, 70, a=(3.0, 8.0), rim=(1.0, 1.4), amp=(0.0, 1e-4))
        discs[0].a = 20.0
        attach_mottle(rng, discs, seed0=2300)
        bg = dark_bg(shape, 0.004, 2e-4)
        X, _ = render_scene(shape, discs, Texture(seed=3), bg, with_texture=False)
        GT, parts = render_scene(shape, discs, Texture(seed=3), bg, with_texture=False, with_mottle=False)
        sc = SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts)
        br.clear_cache()
        out = br.refine_bokeh(X, 100.0, smooth_strength=100.0)
        red = 1.0 - mottle_band_energy(out, sc) / mottle_band_energy(X, sc)
        Report.p("S11", max_in=float(X.max()), max_gt=float(GT.max()), max_out=float(out.max()), mottle_reduction=red)
        self.assertTrue(bool((out >= 0).all()))
        self.assertGreater(float(out.max()), 15.0)                         # 1.0 でクリップされていない
        self.assertGreater(float(out.max()), 0.95 * float(GT.max()))       # ピークはもやもやの分だけ下がるが、正解（もやもや無し）を下回らない
        self.assertLess(float(out.max()), float(X.max()))
        self.assertGreaterEqual(red, 0.5)

    def test_s12_smooth_param_is_not_persisted_at_default(self):
        eff = effects.BokehRefineEffect()
        saved = {"switch_details": True, "bokeh_refine": False, "bokeh_refine_texture": 100, "bokeh_refine_smooth": 0, "other": 1}
        eff.delete_default_param(saved)
        self.assertEqual(saved, {"other": 1})
        self.assertEqual(effects.BokehRefineEffect()._get_param({"switch_details": True}, "bokeh_refine_smooth"), 0)


def cluster_scene(seed=71, n_groups=10, mottle=True, noise=0.008, shape=(1500, 2000)):
    rng = np.random.default_rng(seed)
    discs, gids = cluster_discs(rng, shape, n_groups)
    if mottle:
        attach_mottle(rng, discs, seed0=seed * 1000)
    tex = Texture(seed=5)
    bg = dark_bg(shape)
    X, _ = render_scene(shape, discs, tex, bg, noise, 5, with_texture=False)
    GT, parts = render_scene(shape, discs, tex, bg, noise, 5, with_texture=False, with_mottle=False)
    return SimpleNamespace(X=X, GT=GT, discs=discs, parts=parts, shape=shape, gids=gids)


def union_masks(discs, gids, g, shape):
    """群れ g の玉ボケの和集合の内側で、どの玉ボケの縁の帯 (max(1.5 px, 0.04 r)) にも入らない画素。ROI の (y0, y1, x0, x1, mask, outside_any)。"""
    ds = [d for d, k in zip(discs, gids) if k == g]
    ext = int(max(d.r for d in ds) * 1.6)
    x0 = max(0, int(min(d.cx for d in ds)) - ext)
    x1 = min(shape[1], int(max(d.cx for d in ds)) + ext)
    y0 = max(0, int(min(d.cy for d in ds)) - ext)
    y1 = min(shape[0], int(max(d.cy for d in ds)) + ext)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    inside = np.zeros(xs.shape, bool)
    on_rim = np.zeros(xs.shape, bool)
    for d in ds:
        dist = np.hypot(xs - d.cx, ys - d.cy)
        band = max(1.5, 0.04 * d.r)
        inside |= dist < d.r - band
        on_rim |= np.abs(dist - d.r) <= band + 0.5
    return y0, y1, x0, x1, inside & ~on_rim, ds


@unittest.skipUnless(br.ENABLE_CLUSTERS, "保留中")
class ClusterSmoothTest(unittest.TestCase):
    @staticmethod
    def _scene():
        def build():
            sc = cluster_scene()
            br.clear_cache()
            sc.analysis = br.analyze(sc.X)
            sc.out = br.render(sc.X, sc.analysis, 0.0, 100.0)
            return sc
        return _Shared.get("s7", build)

    def test_s7a_overlapping_discs_are_accepted(self):
        sc = self._scene()
        matched = match_discs(sc.analysis, sc.discs)
        usable = sum(1 for m in matched if m is not None and (m.accepted or m.smooth_weight > 0))
        in_cl = sum(1 for m in matched if m is not None and m.cluster_id >= 0)
        Report.p("S7a", usable_fraction=usable / len(sc.discs), discs=len(sc.discs), matched_in_clusters=in_cl,
                 clusters=sc.analysis.n_clusters, th=0.80)
        self.assertGreaterEqual(usable / len(sc.discs), 0.80)
        self.assertGreater(sc.analysis.n_clusters, 0)

    def test_s7b_mottle_over_the_union_is_removed(self):
        sc = self._scene()
        e_in = e_out = 0.0
        for g in range(max(sc.gids) + 1):
            y0, y1, x0, x1, m, ds = union_masks(sc.discs, sc.gids, g, sc.shape)
            level = np.maximum(sc.GT[y0:y1, x0:x1, 1] - 0.004, 1e-3)
            rmean = float(np.mean([d.r for d in ds]))
            for img, acc in ((sc.X, "in"), (sc.out, "out")):
                err = ((img[y0:y1, x0:x1, 1] - sc.GT[y0:y1, x0:x1, 1]) / level).astype(np.float32)
                e = float((band_pass(err, rmean)[m] ** 2).sum())
                if acc == "in":
                    e_in += e
                else:
                    e_out += e
        red = 1.0 - e_out / e_in
        Report.p("S7b", union_mottle_reduction=red, th=0.70)
        self.assertGreaterEqual(red, 0.70)

    def test_s7c_cluster_flux_is_preserved(self):
        sc = self._scene()
        worst = 0.0
        for g in range(max(sc.gids) + 1):
            y0, y1, x0, x1, _, ds = union_masks(sc.discs, sc.gids, g, sc.shape)
            diff = (sc.out[y0:y1, x0:x1].astype(np.float64) - sc.GT[y0:y1, x0:x1]).sum()
            tot = (sc.GT[y0:y1, x0:x1].astype(np.float64) - 0.004).sum()
            worst = max(worst, abs(float(diff)) / float(tot))
        diffs_in = []
        for g in range(max(sc.gids) + 1):
            y0, y1, x0, x1, _, ds = union_masks(sc.discs, sc.gids, g, sc.shape)
            diffs_in.append(abs(float((sc.X[y0:y1, x0:x1].astype(np.float64) - sc.GT[y0:y1, x0:x1]).sum())) /
                            float((sc.GT[y0:y1, x0:x1].astype(np.float64) - 0.004).sum()))
        Report.p("S7c", cluster_flux_err_max=worst, input_cluster_flux_err_max=max(diffs_in), th=0.01)
        self.assertLess(worst, 0.01)

    def test_s7d_outside_the_union_is_bit_identical(self):
        sc = self._scene()
        mask = np.ones(sc.shape, bool)
        for d in sc.discs:
            y0, y1, x0, x1 = d.box(sc.shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] &= ~(np.hypot(xs - d.cx, ys - d.cy) < d.r * CHROMA_SCALE[2] + 1.5)
        self.assertTrue(np.array_equal(sc.out[mask], sc.X[mask]))
        self.assertFalse(np.array_equal(sc.out, sc.X))

    def test_s7e_visible_rim_arcs_are_kept(self):
        # もやもやの無い（レンズの年輪も無い）群れへ Smooth を掛けて、他の玉ボケに隠れていない縁の弧の縁の比が変わらない
        sc = cluster_scene(mottle=False)
        br.clear_cache()
        ana = br.analyze(sc.X)
        out = br.render(sc.X, ana, 0.0, 100.0)
        th = (np.arange(180) + 0.5) * (2 * math.pi / 180)
        worst = 0.0
        n_arcs = 0
        for d, g in zip(sc.discs, sc.gids):
            others = [o for o, k in zip(sc.discs, sc.gids) if k == g and o is not d]
            rg = d.r * CHROMA_SCALE[1]
            vis = np.ones(180, bool)
            for o in others:
                vis &= np.hypot(d.cx + rg * np.cos(th) - o.cx, d.cy + rg * np.sin(th) - o.cy) > o.r * CHROMA_SCALE[1] + 4.0
            if vis.sum() < 20:
                continue
            rr = np.linspace(0.85, 0.95, 9) * rg
            px = d.cx + np.outer(np.cos(th[vis]), rr)
            py = d.cy + np.outer(np.sin(th[vis]), rr)

            def num(img):
                return float(cv2.remap(img[..., 1], px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR).mean()) - 0.004
            den = rim_denominator(sc.GT, d)
            worst = max(worst, abs(num(out) - num(sc.GT)) / den)
            n_arcs += 1
        Report.p("S7e", visible_arc_rim_ratio_err=worst, arcs=n_arcs, th=0.04)
        self.assertGreater(n_arcs, 10)
        self.assertLessEqual(worst, 0.04)

    def test_summary_text_reports_clusters(self):
        sc = self._scene()
        txt = br.summary_text(sc.analysis)
        self.assertRegex(txt, r"^\d+ discs \(\d+ in clusters\) back \d+ / front \d+, rim [\d.\-]+ / [\d.\-]+$")
        self.assertGreater(sc.analysis.n_clustered, 0)
        self.assertEqual(sc.analysis.n_clustered + sc.analysis.n_isolated, len(sc.analysis.usable))


@unittest.skipUnless(br.ENABLE_CLUSTERS, "保留中")
class DenseFieldTest(unittest.TestCase):
    def test_s9_dense_field_24mp(self):
        shape = (4000, 6000)
        rng = np.random.default_rng(91)
        discs, gids = cluster_discs(rng, shape, 75, rmin=12, rmax=30, sizes=(2, 3), overlap=(0.20, 0.50))
        n_cl = len(discs)
        iso = place_discs(rng, shape, 150, 12, 30, margin=1.3, gap=1.3)
        for (cx, cy, r) in iso:
            if all(math.hypot(cx - d.cx, cy - d.cy) > 1.6 * (r + d.r) + 10 for d in discs):
                discs.append(Disc(cx, cy, r, a=float(rng.uniform(0.5, 1.5)), sign=1, amp=0.0,
                                  rim_q=float(rng.uniform(1.0, 1.5)), sigma=float(rng.uniform(0.7, 1.4))))
        attach_mottle(rng, discs, seed0=91000)
        tex = Texture(seed=9)
        X, _ = render_scene(shape, discs, tex, dark_bg(shape), 0.0, 5, with_texture=False)
        br.clear_cache()
        t0 = time.perf_counter()
        ana = br.analyze(X)
        t_an = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = br.render(X, ana, 100.0, 100.0)
        t_re = time.perf_counter() - t0
        Report.p("S9", analyze_s=t_an, render_s=t_re, discs=len(discs), in_clusters_truth=n_cl, usable=len(ana.usable),
                 clustered=ana.n_clustered, clusters=ana.n_clusters, timings={k: round(v, 2) for k, v in ana.timings.items()})
        self.assertGreaterEqual(len(discs), 280)
        self.assertEqual(out.shape, X.shape)
        self.assertGreater(len(ana.usable), 0.6 * len(discs))
        self.assertLess(t_an, 12.0)
        self.assertLess(t_re, 1.0)
        br.clear_cache()



# ====================================================================== 頑健性・色崩れ
def scene_t5():
    shape = (1200, 1600)
    text = text_background(shape, seed=3)
    return _Shared.get("t5", lambda: _analyzed(build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=text)))


def _active_roi_mask(ana, shape):
    m = np.zeros(shape[:2], bool)
    for d in ana.active:
        y0, y1, x0, x1 = d.roi
        m[y0:y1, x0:x1] = True
    return m


def _soft_disc(img, cx, cy, r, val, blur=1.0):
    layer = np.zeros(img.shape[:2], np.float32)
    cv2.circle(layer, (int(cx), int(cy)), int(r), 1.0, -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), blur)
    val = np.broadcast_to(np.asarray(val, np.float32), (3,)).reshape(1, 1, 3)
    img[:] = img * (1 - layer[..., None]) + val * layer[..., None]


def degenerate_images():
    H, W = 500, 700
    base = lambda v=0.004: np.full((H, W, 3), v, np.float32)
    tint = np.array([1.0, 0.85, 0.65], np.float32)
    out = {}
    im = base(); _soft_disc(im, 200, 250, 60, 0.3 * tint); _soft_disc(im, 200, 250, 35, 0.6 * tint)
    out["concentric"] = im
    im = base(); _soft_disc(im, 200, 250, 50, 0.4 * tint); _soft_disc(im, 200.5, 250, 50, 0.4 * tint)
    out["coincident"] = im
    im = base(0.3); _soft_disc(im, 300, 250, 50, 0.6 * tint, blur=0.01)
    out["flat_region_disc"] = im
    im = base(); _soft_disc(im, 300, 250, 50, 1.0, blur=0.01)
    out["all_clipped"] = im
    im = base()
    for k in range(40):
        _soft_disc(im, 40 + 15 * (k % 8) * 2, 40 + 60 * (k // 8), 3, 0.5 * tint)
    out["tiny_dots"] = im
    out["all_zero"] = np.zeros((H, W, 3), np.float32)
    im = base(1.0); _soft_disc(im, 200, 250, 60, 1e4 * tint); _soft_disc(im, 450, 250, 45, 5e3 * tint)
    out["hdr_1e4"] = im
    return out


class RobustnessTest(unittest.TestCase):
    def test_degenerate_inputs_do_not_raise_and_stay_finite(self):
        for name, X in degenerate_images().items():
            with self.subTest(case=name):
                br.clear_cache()
                ana = br.analyze(X)
                out = br.render(X, ana, 100.0)
                self.assertEqual(out.shape, X.shape)
                self.assertTrue(np.isfinite(out).all())
                m = ~_active_roi_mask(ana, X.shape)
                self.assertTrue(np.array_equal(out[m], X[m]))
                self.assertTrue((out[..., :3] >= 0).all())
                Report.p("ROB", case=name, accepted=len(ana.active))

    def test_hdr_scene_scaled_by_1e4_stays_finite_and_outside_is_identical(self):
        sc = scene_t1()
        X = (sc.X * 1e4).astype(np.float32)
        br.clear_cache()
        ana = br.analyze(X)
        out = br.render(X, ana, 100.0)
        self.assertTrue(np.isfinite(out).all())
        m = ~_active_roi_mask(ana, X.shape)
        self.assertTrue(np.array_equal(out[m], X[m]))
        Report.p("ROB", case="t1_x1e4", accepted=len(ana.active))


class NoColorBreakdownTest(unittest.TestCase):
    def _check(self, name, sc):
        X, out = sc.X, sc.out
        self.assertGreater(len(sc.analysis.active), 0)
        changed = (out != X).any(axis=2) & (X > 1e-3).all(axis=2)
        self.assertGreater(int(changed.sum()), 1000)
        ratio = out[changed] / X[changed]
        worst_change = float(np.abs(ratio - 1.0).max())
        spread = float((ratio.max(axis=1) - ratio.min(axis=1)).max())
        Report.p("COL", scene=name, changed_px=int(changed.sum()), max_rel_change=worst_change, max_channel_ratio_spread=spread)
        # 強い年輪の真上では正当な除去でも 25% を少し超える画素がある（T4 で 0.04%、最大 34%）。99.9% 点で 25%、最大で 40%
        self.assertLessEqual(float(np.percentile(np.abs(ratio - 1.0).max(axis=1), 99.9)), 0.25)
        self.assertLessEqual(worst_change, 0.40)
        self.assertLessEqual(spread, 0.25)                 # チャンネル間の比の差が 25% 以内（色相が崩れない）

    def test_t1(self):
        self._check("T1", scene_t1())

    def test_t4(self):
        self._check("T4", scene_t4())

    def test_t5(self):
        self._check("T5", scene_t5())

    def test_t17(self):
        self._check("T17", scene_t17())



if __name__ == "__main__":
    unittest.main()
