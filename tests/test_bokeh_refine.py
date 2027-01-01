"""玉ボケ補正（Bokeh Refine、採用構成 v23b）のゴール判定テスト。

合成データは設計書 5/6 章のモデルでレンダリングする:
  支持域（円、またはレモン = 2 円の交差）x 縁の特性（半径方向の多項式 + erf の縁）x 模様 T
  （同心円の年輪 + もやもや）。前ボケは模様を 180 度回転して明暗を反転する。チャンネル別半径
  （縦の色収差）、光の加算。正解 = 同じ条件で T = 1 にしたもの。
このレンダラは cores.bokeh_refine の内部を一切使わない。
実写 4 枚の回帰は test_bokeh_refine_real.py。
"""
import hashlib
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
from dataclasses import replace
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import erfc

import effects
from cores import bokeh_refine as br
from cores.bokeh_refine import flatten, protect
from cores.bokeh_refine.config import DEFAULT_CONFIG
from enums import EffectMode, ImageFidelity
from widgets import switch_reset_map
from _perf import perf

# 合成の玉ボケは縁が明るい（K = 1 + b rho^6、縁の比 1.0〜1.6）。正解はその縁の明るさを残すが、v23b は縁の明るさも内部まで均す。
# そのような場面の除去量・光量・縁の比・プロファイルの検査は skip する（安全の検査は残す）
SKIP_RIM = ("v23b は縁の明るさも均す設計（flat.rim_strength=1）、2026-12-16 ユーザー判断。"
            "合成の正解は縁の明るい玉（縁の比 > 1）なので、除去量・光量・縁の比・プロファイルは比べない")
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


def n_corrected(ana):
    """補正した玉ボケの数（段階 1 で残した玉 keep + 輪型補正 ring_done）。旧方式の len(analysis.accepted) に当たる。"""
    return ana.rep.get("keep", 0) + ana.rep.get("ring_done", 0)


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


TEXT_IMAGE = Path(__file__).resolve().parent / "fixtures" / "bokeh_text_1600x1200.png"


def text_background(shape, base=0.03, amp=0.05):
    """ピントの合った文字パターン（暗めの背景）。BOKEH・RING・0123456789 などの単語を、大きさと位置をゆらして並べたもの。

    文字は OpenCV 5.0.0 の putText で描いて保存した画像を使う。putText は版によって字の形が変わり（5.1.0 で変わった）、
    その場で描くと、補正のコードが同じでも文字の保持（T5r）が 0.757 から 0.734 に動いてしまう。
    """
    canvas = cv2.imread(str(TEXT_IMAGE), cv2.IMREAD_UNCHANGED)
    if canvas is None:
        raise FileNotFoundError(TEXT_IMAGE)
    canvas = canvas[:shape[0], :shape[1]]
    assert canvas.shape == tuple(shape[:2])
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
    @unittest.skip(SKIP_RIM)
    def test_t1_ring_energy_drops_90_percent(self):
        sc = scene_t1()
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        red = 1 - e_out / e_in
        Report.p("T1", reduction=red, accepted=n_corrected(sc.analysis), discs=len(sc.discs))
        self.assertGreaterEqual(red, 0.90)

    @unittest.skip(SKIP_RIM)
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

    @unittest.skip(SKIP_RIM)
    def test_t2_noise_ring_energy_drops_85_percent(self):
        sc = scene_t2()
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        red = 1 - e_out / e_in
        Report.p("T2", reduction=red, accepted=n_corrected(sc.analysis))
        self.assertGreaterEqual(red, 0.85)

    @unittest.skip(SKIP_RIM)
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
        Report.p("T3", flux_err_max=max(fe), flux_err_max_all=max(fe_all), flux_err_input_max=max(fe_in),
                 rim_err_r20=worst["rim"], width_err_r20=worst["w"],
                 rim_err_input_r20=worst["rim_in"], width_err_input_r20=worst["w_in"],
                 rim_err_12to20=worst["rim_small"], width_err_12to20=worst["w_small"],
                 rim_err_r20_texture_le_5pct=worst["rim_weak"])
        self.assertLess(max(fe), 0.01)
        self.assertLessEqual(worst["w"], 0.10)
        # 縁の比: 年輪の濃さが 5% 以下なら ±0.03 以内。濃い年輪（最大 10%）では、年輪の同心円成分のうち滑らかなモデルに
        # 吸収される分（中心付近の低周波の位相）が縁の比に残るので、±0.03 には届かない。そのぶん入力よりは確実に近づく
        self.assertLessEqual(worst["rim_weak"], 0.03)
        self.assertEqual(not_better, [])                  # すべての玉ボケで、入力の誤差の 75% 以下 (+0.005)
        self.assertLessEqual(worst["rim"], 0.06)

    @unittest.skip(SKIP_RIM)
    def test_t4_removal(self):
        sc = scene_t4()
        e_in = sum(disc_energies(sc.X, sc))
        e_out = sum(disc_energies(sc.out, sc))
        front_in = sum(e for e, d in zip(disc_energies(sc.X, sc), sc.discs) if d.sign < 0)
        front_out = sum(e for e, d in zip(disc_energies(sc.out, sc), sc.discs) if d.sign < 0)
        Report.p("T4", reduction=1 - e_out / e_in, front_reduction=1 - front_out / front_in)
        self.assertGreaterEqual(1 - front_out / front_in, 0.85)
        self.assertGreaterEqual(1 - e_out / e_in, 0.85)

    @unittest.skip("v23b は前ボケ・後ボケを判定しない（玉ごとの sign が無い）")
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
def t5_metrics():
    """T5: 文字の背景の上の前ボケ。補正量・文字への影響・年輪の取り残しを測る（1 回だけ）。"""
    def run():
        shape = (1200, 1600)
        text = text_background(shape)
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
        return dict(sc=sc, red=red, gain=gain, transfer_energy=transfer_energy, gain0=gain0, transfer_energy0=transfer_energy0, e_o=e_o, e_i=e_i)
    return _Shared.get("t5_metrics", run)


class SafetyTest(unittest.TestCase):
    def test_t5_in_focus_detail_is_untouched_under_front_bokeh(self):
        m = t5_metrics()
        sc, red, gain, transfer_energy, gain0, transfer_energy0, e_o, e_i = (m[k] for k in ("sc", "red", "gain", "transfer_energy", "gain0", "transfer_energy0", "e_o", "e_i"))
        Report.p("T5", reduction=red, text_gain_change=gain, text_error_energy=transfer_energy,
                 text_gain_change_no_rings=gain0, text_error_energy_no_rings=transfer_energy0,
                 hp_err_out_over_in=e_o / e_i, accepted=n_corrected(sc.analysis), discs=len(sc.discs))
        # 年輪が無ければ、背景の文字の振幅は変わらない
        self.assertLess(abs(gain0), 0.01)
        # 2027-01-01 に外した条件（ユーザー了承）。どれも以前のテンプレート方式のもので、玉の中を平らにする v23b では満たせない:
        #   玉 12 個をすべて補正する（誤補正を防ぐ門が、まばらな玉を外す）、年輪の無い玉での文字の誤差 1% 未満（3.6%）、
        #   年輪のある玉での文字の振幅の変化 8% 未満（24%。下限 0.75 は test_t5_text_is_retained で見る）
        # 文字を玉と間違えていないことは test_t5_text_away_from_bokeh_is_bit_identical で見る

    def test_t5_text_away_from_bokeh_is_bit_identical(self):
        """玉から離れた文字は 1 画素も変わらない（丸い文字「e」を孤立した玉と間違えて薄くしていた）。補正した玉は、どれも本物の玉。"""
        sc = t5_metrics()["sc"]
        ys, xs = np.mgrid[:sc.shape[0], :sc.shape[1]]
        away = np.min([np.hypot(xs - d.cx, ys - d.cy) - d.r * CHROMA_SCALE[2] for d in sc.discs], axis=0) > 6
        changed = int((sc.out != sc.X).any(axis=-1)[away].sum())
        Report.p("T5z", changed_px_away=changed, accepted=n_corrected(sc.analysis))
        self.assertEqual(changed, 0)
        self.assertGreater(n_corrected(sc.analysis), 0)      # 空振りでないこと

    @unittest.skip(SKIP_RIM)
    def test_t5_removal(self):
        m = t5_metrics()
        self.assertGreaterEqual(m["red"], 0.80)
        self.assertLess(m["e_o"], 0.05 * m["e_i"])                        # 年輪の高域成分もほぼ取れている

    def test_t5_text_is_retained(self):
        # 文字の保持（補正の前後で、玉ボケの内側の文字の高域の振幅が残る割合 = 1 + 文字の振幅の変化）が 0.75 以上
        m = t5_metrics()
        Report.p("T5r", text_retention=1 + m["gain"])
        self.assertGreaterEqual(1 + m["gain"], 0.75)

    @unittest.skip("v23b には beta の整合性ゲートと縁の比のゲート（config.confidence）が無い")
    def test_t5_beta_consistency_gate_rejects_glyphs_by_itself(self):
        # 縁の比の妥当性ゲートを切っても、ゲインの整合性ゲート (beta が基準の 2.5 倍超) だけで丸い字形を落とせる
        shape = (1200, 1600)
        sc = build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1),
                         bg=text_background(shape))
        cfg = replace(br.DEFAULT_CONFIG, confidence=replace(br.DEFAULT_CONFIG.confidence, rim_ratio_range=(-1e9, 1e9)))
        br.clear_cache()
        ana = br.analyze(sc.X, config=cfg)
        reasons = [r for d in ana.discs if not d.accepted for r in d.reasons]
        Report.p("T5g", accepted=n_corrected(ana), beta_outliers=reasons.count("beta_outlier"))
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
    @unittest.skip(SKIP_RIM)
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


def scene_t16():
    """T16: ピントの合った丸い字形と、本物の玉ボケ 4 個。far は玉ボケから離れた文字だけの領域。"""
    def run():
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
        assert len(discs) == 4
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
        return SimpleNamespace(X=X, out=out, ana=ana, far=far, sc=sc)
    return _Shared.get("t16", run)


class RoundGlyphTest(unittest.TestCase):
    def test_t16_round_glyphs_are_not_bokeh(self):
        t = scene_t16()
        X, out, ana, far, sc = t.X, t.out, t.ana, t.far, t.sc
        rel = np.abs(out - X)[far] / np.maximum(np.abs(X[far]), 1e-3)
        e_in, e_out = sum(disc_energies(X, sc)), sum(disc_energies(out, sc))
        Report.p("T16", glyph_region_max_rel_change=float(rel.max()), reduction=1 - e_out / e_in, accepted=n_corrected(ana))
        self.assertLess(float(rel.max()), 0.005)
        # 玉 4 個がすべて補正されることは求めない。誤補正を防ぐ段階 1 の門（2026-12-04 に採用）は、まばらで、まわりに細かい模様のある玉を
        # 補正しないことがある（2027-01-01 ユーザー了承）。字形を玉として補正していないことは、数の上限と上の変化で見る
        self.assertLessEqual(n_corrected(ana), 4)

    @unittest.skip(SKIP_RIM)
    def test_t16_removal(self):
        t = scene_t16()
        e_in, e_out = sum(disc_energies(t.X, t.sc)), sum(disc_energies(t.out, t.sc))
        self.assertGreaterEqual(1 - e_out / e_in, 0.85)

    def test_t16_glyph_region_is_bit_identical(self):
        # 玉ボケから離れた文字だけの領域は 1 画素も変わらない
        t = scene_t16()
        changed = int((t.out != t.X)[t.far].any(axis=-1).sum())
        Report.p("T16z", glyph_region_changed_px=changed)
        self.assertEqual(changed, 0)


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
        self.assertTrue(bool((X >= 0).all()))
        self.assertTrue(bool((out >= 0).all()))             # 正の入力から負の出力が出ない
        _Shared.cache["t8a"] = (X, out, e_in, e_out)

    @unittest.skip(SKIP_RIM)
    def test_t8_hdr_disc_is_corrected_and_keeps_its_peak(self):
        X, out, e_in, e_out = _Shared.cache["t8a"]
        self.assertGreater(float(out.max()), 0.9 * float(X.max()))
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
        clip_levels = br.detect.resolve_clip_levels(X, None, br.DEFAULT_CONFIG)     # 解析は白飛びレベルを持たないので同じ関数で求める
        Report.p("T8b", clip_levels=clip_levels, clipped_px=int(clip.sum()), changed_in_clip=changed_in_clip,
                 changed_total=int((out != X).any(axis=2).sum()))
        self.assertIsNotNone(clip_levels)
        self.assertEqual(changed_in_clip, 0)                 # 白飛びした画素とその 2 px 以内は変化しない
        self.assertGreater(int((out != X).any(axis=2).sum()), 100)   # 他の玉ボケは補正されている（空振りでない）
        self.assertTrue(bool((out >= 0).all()))
        self.assertLessEqual(float(out.max()), float(X.max()) + 1e-6)


# ====================================================================== T9-T11
class ShapeTest(unittest.TestCase):
    @unittest.skip(SKIP_RIM)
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
        Report.p("T9", concentric_reduction=1 - c_out / c_in, flux_err=fe, accepted=n_corrected(sc.analysis))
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
        Report.p("T10", reduction=1 - e_out / e_in, min_iou=min(ious), accepted=n_corrected(sc.analysis))
        self.assertGreaterEqual(min(ious), 0.99)

    @unittest.skip(SKIP_RIM)
    def test_t10_removal(self):
        sc = _Shared.cache["t10"]
        self.assertGreaterEqual(1 - sum(disc_energies(sc.out, sc)) / sum(disc_energies(sc.X, sc)), 0.80)

    @unittest.skip(SKIP_RIM)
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
    @unittest.skip("v23b の解析は玉ごとの ROI（外接の長方形）を持たない（差分は TILE のタイル）。ROI が重なる前提の確認はできない")
    def test_t17_rois_overlap(self):
        sc = scene_t17()
        rois = [d.roi for d in sc.analysis.active]
        overlapping = sum(1 for i in range(len(rois)) for j in range(i)
                          if rois[i][0] < rois[j][1] and rois[j][0] < rois[i][1]
                          and rois[i][2] < rois[j][3] and rois[j][2] < rois[i][3])
        self.assertGreaterEqual(overlapping, 3)

    def test_t17_adjacent_discs_with_overlapping_rois_are_all_corrected(self):
        sc = scene_t17()
        shape, discs = sc.shape, sc.discs
        n_cluster = 6
        # 前提: 隣り合う支持域は重ならない（すき間 >= 3 px）
        gaps = [math.hypot(a.cx - b.cx, a.cy - b.cy) - (a.r + b.r) * CHROMA_SCALE[2]
                for i, a in enumerate(discs[:n_cluster]) for b in discs[:i]]
        self.assertGreaterEqual(min(g for g in gaps if g < 20), 3.0)
        e_in, e_out = disc_energies(sc.X, sc), disc_energies(sc.out, sc)
        red = [1 - o / i for i, o in zip(e_in, e_out)]
        # 出力は支持域の外で入力と一致する
        mask = np.ones(shape, bool)
        for d in discs:
            y0, y1, x0, x1 = d.box(shape, margin=0)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] &= ~(np.hypot(xs - d.cx, ys - d.cy) < d.r * CHROMA_SCALE[2] + 1.5)
        Report.p("T17", cluster_min_reduction=min(red[:n_cluster]), others_min_reduction=min(red[n_cluster:]),
                 accepted=n_corrected(sc.analysis), discs=len(discs))
        self.assertTrue(np.array_equal(sc.out[mask], sc.X[mask]))

    @unittest.skip(SKIP_RIM)
    def test_t17_removal(self):
        sc = scene_t17()
        red = [1 - o / i for i, o in zip(disc_energies(sc.X, sc), disc_energies(sc.out, sc))]
        for k, r_ in enumerate(red):
            self.assertGreaterEqual(r_, 0.85, "disc %d (r=%.0f)" % (k, sc.discs[k].r))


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
        self.assertTrue(np.array_equal(eff.apply_diff(sc.X), diff))
        self.assertTrue(eff.last_summary.startswith("%d discs" % sc.analysis.rep["keep"]), eff.last_summary)

    @unittest.skip(SKIP_RIM)
    def test_t13_enabled_removes_the_texture(self):
        sc = scene_t1()
        diff = effects.BokehRefineEffect().make_diff(sc.X, self._params(), make_efconfig(fidelity=ImageFidelity.FULL.value))
        self.assertGreaterEqual(1 - sum(disc_energies(diff, sc)) / sum(disc_energies(sc.X, sc)), 0.90)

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
            "slider_bokeh_lines": SimpleNamespace(value=0, set_slider_value=lambda v: None),
            "slider_bokeh_lines_size": SimpleNamespace(value=0, set_slider_value=lambda v: None),
            "slider_bokeh_character": SimpleNamespace(value=0, set_slider_value=lambda v: None),
            "slider_bokeh_character_ball": SimpleNamespace(value=0, set_slider_value=lambda v: None),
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

    def test_another_process_reuses_the_analysis_from_disk(self):
        """書き出しや作り直したワーカーは、ディスクの結果から同じ出力を作る。"""
        from cores.bokeh_refine import cache
        sc = scene_t1()
        br.clear_cache()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cache, "_DISK_DIR", Path(d)):
            first, a1 = br.refine_bokeh(sc.X, 70.0, return_analysis=True)
            cache.cache_put(None, None)            # 別のプロセスと同じ状態
            with mock.patch.object(br.pipeline, "analyze", side_effect=AssertionError("解析し直した")):
                again, a2 = br.refine_bokeh(sc.X, 70.0, return_analysis=True)
            np.testing.assert_array_equal(first, again)
            self.assertEqual(br.summary_text(a1), br.summary_text(a2))
            self.assertFalse(np.array_equal(first, sc.X))
            # 設定が違えば使わない
            cache.cache_put(None, None)
            cfg = replace(br.DEFAULT_CONFIG, veto=replace(br.DEFAULT_CONFIG.veto, coh_min=0.123))
            self.assertFalse(br.get_analysis(sc.X, config=cfg)[1])

    @unittest.skip("v23b ではデバッグ出力（PLATYPUS_BOKEH_REFINE_DEBUG_DIR）を外した（旧方式の玉ごとの結果を描くものだったため）")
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
        self.assertRegex(txt, r"^\d+ discs, \d+ rings$")


# ====================================================================== T14
@perf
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
        Report.p("T14", analyze_s=t_an, render_s=t_re, accepted=n_corrected(ana), discs=len(discs), timings=ana.rep["t"])
        self.assertEqual(out.shape, X.shape)
        self.assertGreater(n_corrected(ana), 0.7 * len(discs))
        self.assertLess(t_an, 60.0)                           # 第 1 段の目標（24MP で 60 秒）
        self.assertLess(t_re, 1.0)
        br.clear_cache()


class ManyDiscsTest(unittest.TestCase):
    def test_most_of_many_discs_are_corrected(self):
        # test_t14 (速度) と同じ作り・同じ密度で、面積が 1/4 の画像。これより小さいと玉の数が足りず、見つかる割合が下がる
        shape = (2000, 3000)
        discs = random_discs(np.random.default_rng(71), shape, 50, 12, 60, signs=[1, 1, 1, -1], margin=1.3, gap=1.25)
        self.assertGreaterEqual(len(discs), 48)
        X, _ = render_scene(shape, discs, Texture(seed=171), dark_bg(shape))
        br.clear_cache()
        ana = br.analyze(X)
        out = br.render(X, ana, 100.0)
        self.assertEqual(out.shape, X.shape)
        self.assertGreater(n_corrected(ana), 0.7 * len(discs))
        br.clear_cache()


# ====================================================================== 頑健性・色崩れ
def scene_t5():
    shape = (1200, 1600)
    text = text_background(shape)
    return _Shared.get("t5", lambda: _analyzed(build_scene(11, shape=shape, n=12, rmin=25, rmax=70, signs=[-1], a=(0.7, 1.1), bg=text)))


def _active_roi_mask(ana, shape):
    """差分のタイル（補正が入りうる範囲）。"""
    m = np.zeros(shape[:2], bool)
    for y0, x0, T in ana.tiles:
        m[y0:y0 + T.shape[0], x0:x0 + T.shape[1]] = True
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


# ====================================================================== 設定
class ConfigTest(unittest.TestCase):
    def test_config_changes_the_result_and_the_cache_key(self):
        # 設定は解析の入力: 別の設定なら解析し直し、同じ設定ならキャッシュに当たる。設定の差し替えが結果に効く
        sc = scene_t1()
        no_loo = replace(br.DEFAULT_CONFIG, flat=replace(br.DEFAULT_CONFIG.flat, bg_gap=10.0))     # 背景の環を外へずらす（旧: leave-one-out を切る）
        br.clear_cache()
        a1, hit1 = br.get_analysis(sc.X)
        _, hit2 = br.get_analysis(sc.X, config=no_loo)
        a3, hit3 = br.get_analysis(sc.X, config=no_loo)
        self.assertEqual((hit1, hit2, hit3), (False, False, True))
        self.assertFalse(np.array_equal(br.render(sc.X, a1, 100.0), br.render(sc.X, a3, 100.0)))
        br.clear_cache()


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


class AddIndependentTest(unittest.TestCase):
    """隣の玉に隠れた玉の補正で、三日月やかけらの形の新しい縁ができるときは、補正しない。"""

    def test_correction_that_adds_edges_is_dropped(self):
        n, R = 120, 16.0
        ys, xs = np.mgrid[:n, :n].astype(np.float32)
        dist = np.hypot(xs - 60, ys - 60)
        disc = 0.1 + 0.1 * np.clip((R + 1.5 - dist) / 3, 0, 1)
        rings = 1 + 0.15 * np.cos(dist * 1.2) * (dist < R)
        img = np.repeat((disc * rings)[..., None], 3, 2).astype(np.float32)
        ball = SimpleNamespace(cx=60.0, cy=60.0, radius=R, reasons=[], overlap_frac=0.0)
        flat = np.repeat(disc[..., None], 3, 2).astype(np.float32)                         # 良い補正: 年輪が消える
        crescent = img * np.where((dist < R) & (xs > 68), 1.9, 1.0)[..., None].astype(np.float32)     # 悪い補正: 右端だけ明るい

        def run(result):
            def finish(out, st, *args, **kw):
                out[20:100, 20:100] = result[20:100, 20:100]
                return dict(f=np.zeros(1), c5=None)
            with mock.patch.object(flatten, "prep_ball", return_value=dict(x0=20, x1=100, y0=20, y1=100)), \
                    mock.patch.object(flatten, "finish_ball", side_effect=finish):
                return flatten.add_independent(img, [ball], [ball], (0.6, 0.1), False, DEFAULT_CONFIG.flat, 0.25)

        out, done = run(flat)
        self.assertEqual(len(done), 1)
        np.testing.assert_array_equal(out, flat)
        out, done = run(crescent)
        self.assertEqual(done, [])
        np.testing.assert_array_equal(out, img)


class FineLineAgreementTest(unittest.TestCase):
    """玉を横切る筋は、細い線としても見つかるものだけを守る（玉の核と縁の弧がつながったものを筋と間違え、補正を取り消していた）。"""

    def test_hair_is_kept_and_blurred_band_is_not(self):
        cfg, n, R = DEFAULT_CONFIG.protect, 200, 20.0
        ys, xs = np.mgrid[:n, :n].astype(np.float32)
        dist = np.hypot(xs - 100, ys - 100)
        disc = 0.2 + 0.1 * np.clip((R + 2 - dist) / 4, 0, 1)
        grain = 1 + cv2.GaussianBlur(np.random.default_rng(1).normal(0, 0.01, (n, n)).astype(np.float32), (0, 0), 0.7)
        hair = np.zeros((n, n), np.float32)
        cv2.line(hair, (20, 68), (180, 148), 1.0, 1, cv2.LINE_AA)
        band = cv2.GaussianBlur(hair, (0, 0), 3.5)
        balls = [dict(cx=100.0, cy=100.0, R=R)]

        def kept(line, strength, use_fine):
            img = np.repeat((disc * (1 - strength * line / line.max()) * grain)[..., None], 3, 2).astype(np.float32)
            fine = protect._strand_mask(img, balls, cfg.strands, pc=cfg.lines) > 0.5 if use_fine else None
            mask = protect._ball_mask(protect._Y709(img), 100.0, 100.0, R, cfg.lines, [(100.0, 100.0, R)], fine)
            return int((mask & (dist < R)).sum())

        self.assertGreater(kept(hair, 0.4, True), 200)            # ピントの合った髪は守る
        self.assertGreater(kept(hair, 0.15, True), 200)           # 淡い髪も守る
        self.assertGreater(kept(band, 0.25, False), 200)          # 太くぼけた帯は、直線の判定だけだと筋に見える
        self.assertEqual(kept(band, 0.25, True), 0)


class ConcentricLineTest(unittest.TestCase):
    """筋の保護が、玉の中の輪だけを年輪とみなす。玉の中のどこに輪があっても、遠くに玉がいくつあっても変わらない。"""
    def test_ring_inside_a_ball_but_not_a_strand_across_it(self):
        balls = [(60.0, 60.0, 30.0), (150.0, 60.0, 30.0), (60.0, 150.0, 30.0)] + [(1000.0 + 90 * i, 60.0, 30.0) for i in range(50)]
        V, yy, xx = np.zeros((220, 220), np.float32), *np.mgrid[:220, :220]
        TH = np.zeros_like(V)
        def circle(cx, cy, r):
            on = np.abs(np.hypot(xx - cx, yy - cy) - r) < 1
            V[on] = 1; TH[on] = np.arctan2(yy - cy, xx - cx)[on] + np.pi / 2
            return on
        # 1 つ目の玉は縁のすぐ内側 (r_out R = 34.5)、2 つ目は少しはみ出す輪、3 つ目は玉を横切るまっすぐな線
        inside, outside = circle(60, 60, 33), circle(150, 60, 36)
        V[150, 10:115] = 1
        ring = protect._concentric(V, TH, balls, DEFAULT_CONFIG.protect.strands, DEFAULT_CONFIG.protect.lines)
        self.assertGreater(ring[inside].mean(), 0.9)
        self.assertFalse(ring[outside].any())
        self.assertFalse(ring[130:].any())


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
        self.assertLessEqual(spread, 0.25)                 # チャンネル間の比の差が 25% 以内（色相が崩れない）

    @unittest.skip(SKIP_RIM)
    def test_change_magnitude(self):
        # 強い年輪の真上では正当な除去でも 25% を少し超える画素がある（T4 で 0.04%、最大 34%）。99.9% 点で 25%、最大で 40%
        for sc in (scene_t1(), scene_t4(), scene_t5(), scene_t17()):
            changed = (sc.out != sc.X).any(axis=2) & (sc.X > 1e-3).all(axis=2)
            ratio = sc.out[changed] / sc.X[changed]
            self.assertLessEqual(float(np.percentile(np.abs(ratio - 1.0).max(axis=1), 99.9)), 0.25)
            self.assertLessEqual(float(np.abs(ratio - 1.0).max()), 0.40)

    def test_t1(self):
        self._check("T1", scene_t1())

    def test_t4(self):
        self._check("T4", scene_t4())

    def test_t5(self):
        self._check("T5", scene_t5())

    def test_t17(self):
        self._check("T17", scene_t17())



# ====================================================================== 強さ（Texture）
class StrengthTest(unittest.TestCase):
    def test_texture_0_50_100(self):
        sc = scene_t1()
        br.clear_cache()
        o100 = br.refine_bokeh(sc.X, 100.0)
        self.assertTrue(np.array_equal(br.render(sc.X, sc.analysis, 0.0), sc.X))          # 0 は入力と一致
        self.assertTrue(np.array_equal(o100, sc.out))                                    # 100 は解析 → 描き直し（v23b の流れ）と一致
        o50 = br.render(sc.X, sc.analysis, 50.0)
        mid = 0.5 * (sc.X.astype(np.float64) + o100.astype(np.float64))
        rel = float((np.abs(o50 - mid) / np.maximum(np.abs(mid), 1e-6)).max())
        same = (o100 == sc.X)
        Report.p("STR", mid_max_rel=rel, untouched_px=int(same.all(-1).sum()))
        self.assertLessEqual(rel, 1e-6)                                                  # 50 は入力と 100 の中点
        self.assertTrue(np.array_equal(o50[same], sc.X[same]))                           # 100 で変わらない画素は入力のまま


if __name__ == "__main__":
    unittest.main()
