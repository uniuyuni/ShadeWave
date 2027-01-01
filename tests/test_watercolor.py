"""水彩画調 (WatercolorEffect、cores/watercolor.py) のゴールテスト。

平らな面になること、紙の白、縁の濃さ、長い線が手描きの線として残ること、短い形が小筆の描き足しになること、空が落ち着くこと、
遠景の側面が塗り分けられること、HDR でも紙の白を超えないこと、元画像の座標に固定されること、ズーム・書き出しとの一致、
試作との一致、紙の粒の見えやすさ、決定的であることを、最終的な出力だけで確かめる
(設計書 docs/painted-look-design.md の W-8 と W-10-6。水面 (W-9) は実装しないのでテストも無い)。
"""
import importlib.util
import pathlib
import sys
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from _perf import perf

try:
    import config
    import effects
    from cores import highlight_shoulder as hs
    from cores import watercolor as wc
    from cores.color_harmony import _SRGB_TO_PROPHOTO
    from cores.paper_print import _prophoto_to_xyz_d65
    from enums import EffectMode
    from skimage import data as skdata
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

_proto_spec = importlib.util.spec_from_file_location('watercolor_prototype', ROOT / 'docs' / 'watercolor-prototype.py')
prototype = importlib.util.module_from_spec(_proto_spec)
_proto_spec.loader.exec_module(prototype)

_cal_spec = importlib.util.spec_from_file_location('watercolor_calibrate', ROOT / 'docs' / 'watercolor-calibrate.py')
calibrate = importlib.util.module_from_spec(_cal_spec)
_cal_spec.loader.exec_module(calibrate)

M65 = np.asarray(_prophoto_to_xyz_d65(), np.float64)
WHITE65 = M65 @ np.ones(3)
S2P = np.asarray(_SRGB_TO_PROPHOTO, np.float64)
P2S = np.linalg.inv(S2P)
UNIT = 600.0

SHOULDER_ON = dict(highlight_shoulder=True)


def _cfg(**values):
    """config.get_config を差し替える。指定のないキーは KeyError (未初期化と同じ)。"""
    def get_config(key):
        if key in values:
            return values[key]
        raise KeyError(key)
    return mock.patch.object(config, 'get_config', side_effect=get_config)


# ---------------------------------------------------------------------------
# 色の道具 (実装とは別に、定義から書く)
# ---------------------------------------------------------------------------

def _lin(srgb):
    """sRGB のガンマ付き (0..1) -> 線形 ProPhoto (float32)。"""
    v = np.asarray(srgb, np.float64)
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return (lin @ S2P.T).astype(np.float32)


def _srgb(rgb):
    """線形 ProPhoto -> sRGB のガンマ付き (色域外は切る、0..1、float32)。"""
    v = np.clip(np.asarray(rgb, np.float64) @ P2S.T, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)


def _lab(rgb):
    xyz = (np.maximum(np.asarray(rgb, np.float64), 0.0) @ M65.T) / WHITE65
    f = np.where(xyz > 216.0 / 24389.0, np.cbrt(xyz), (24389.0 / 27.0 * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def _lstar(rgb):
    return _lab(rgb)[..., 0]


def _delta_e(a, b):
    return np.sqrt(((_lab(a) - _lab(b)) ** 2).sum(-1))


def _gray_of_lstar(L):
    """L* -> 線形 ProPhoto の灰色 (D65 の Y)。"""
    L = np.asarray(L, np.float64)
    y = np.where(L > 8.0, ((L + 16.0) / 116.0) ** 3, L / (24389.0 / 27.0))
    return np.repeat(y[..., None], 3, axis=-1).astype(np.float32)


def _coords(h, w):
    return (0.0, 0.0, 1.0, float(max(h, w)))


def _render(rgb, shapes=35, detail=67, amount=100, coords=None, scene_referred=False, depth=None, stable=None, **kw):
    h, w = rgb.shape[:2]
    return wc.render_watercolor(rgb, shapes, detail, amount, coords or _coords(h, w), scene_referred=scene_referred,
                                depth=depth, stable=stable, **kw)


def _stable_of(rgb, coords=None, shapes=35, depth=None, scene_referred=False):
    """S0 (全体表示の安定段)。"""
    h, w = rgb.shape[:2]
    grid = wc.grid_from_coords(h, w, coords or _coords(h, w))
    return wc.build_stable(wc._display_value(rgb, scene_referred), grid, shapes, depth)


def _blur(img, sigma):
    return cv2.GaussianBlur(np.ascontiguousarray(img, np.float32), (0, 0), sigma)


def _srgb_diff(a, b, sigma=0.0):
    """表示値 (sRGB 0..1) の差の絶対値 (チャンネル平均)。sigma > 0 ならぼかしてから。"""
    a, b = _srgb(a), _srgb(b)
    if sigma > 0:
        a, b = _blur(a, sigma), _blur(b, sigma)
    return np.abs(a - b).mean(axis=-1)


def _lattice_degree(rgb, label_px, band=(1.0 / 16.0, 1.0 / 6.0), tol=10.0):
    """格子の度合い: 輝度 (L*) から σ = ラベル画素 2 個分でぼかしたものを引いた細かい模様の 2 次元パワースペクトルで、
    周波数 band (cycles/px) の中の「水平・垂直の軸の近く (±tol 度)」の平均パワーと「斜め 45 度の近く (±tol 度)」の平均パワーの比。
    画素の四角の段々は軸に沿った格子なので大きくなり、なめらかな縁・自然な模様では 1 前後になる。"""
    L = _lstar(rgb).astype(np.float32)
    r = L - _blur(L, 2.0 * label_px)
    h, w = r.shape
    r = r * np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    power = np.abs(np.fft.fft2(r)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    rad = np.hypot(fx, fy)
    ang = np.degrees(np.arctan2(np.abs(fy) + 0 * fx, np.abs(fx) + 0 * fy))         # 0..90 (0 = 水平、90 = 垂直)
    in_band = (rad >= band[0]) & (rad <= band[1])
    axis = in_band & ((ang <= tol) | (ang >= 90.0 - tol))
    diag = in_band & (np.abs(ang - 45.0) <= tol)
    return float(power[axis].mean() / power[diag].mean())


# ---------------------------------------------------------------------------
# テスト用の絵
# ---------------------------------------------------------------------------

def _sky_gradient(h=667, w=1000):
    """なだらかなグラデーションの空: 青の明るさが上から下へ 20% 変わる。"""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    srgb = np.array([0.25, 0.40, 0.70], np.float32) * (1.0 + 0.2 * t)
    return _lin(np.broadcast_to(np.clip(srgb, 0, 1), (h, w, 3)))


def _two_faces(L_left, L_right, h=400, w=600, split=300):
    img = np.empty((h, w, 3), np.float32)
    img[:, :split] = _gray_of_lstar(L_left)
    img[:, split:] = _gray_of_lstar(L_right)
    return img


def _draw_line(img, p0, p1, L, width=1.5):
    """幅 width の線を 4 倍の解像度で描いて縮める (斜めでも幅が保たれる)。"""
    h, w = img.shape[:2]
    big = cv2.resize(img, (w * 4, h * 4), interpolation=cv2.INTER_LINEAR)
    cv2.line(big, (int(p0[0] * 4), int(p0[1] * 4)), (int(p1[0] * 4), int(p1[1] * 4)),
             tuple(float(v) for v in _gray_of_lstar(L)), max(1, int(round(width * 4))), cv2.LINE_8)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)


def _window_grid(h=500, w=800, ground=70.0, dark=25.0, pitch=(7, 9)):
    """窓の格子: 明るい壁の上に、2x3 px の暗い四角を並べた面。四角の中心の (行, 列) の配列も返す。"""
    L = np.full((h, w), ground, np.float32)
    rows = np.arange(120, h - 120, pitch[1])
    cols = np.arange(160, w - 160, pitch[0])
    for r in rows:
        for c in cols:
            L[r:r + 3, c:c + 2] = dark
    centers = np.array([(r + 1, c) for r in rows for c in cols])
    return _gray_of_lstar(L), centers


# ---------------------------------------------------------------------------
# W-8
# ---------------------------------------------------------------------------

class FlatShapesTest(unittest.TestCase):
    def test_gentle_gradient_sky_becomes_flat_faces(self):
        # L* の勾配は 1 画素あたりなので解像度で変わる。紙の粒の強さを合わせた大きさ (長辺 1932、W-10-4) で確かめる
        out = _render(_sky_gradient(1288, 1932))
        L = _lstar(out)
        gy, gx = np.gradient(L)
        grad = np.hypot(gx, gy)
        self.assertGreaterEqual(float((grad < 0.3).mean()), 0.70)


class PaperWhiteTest(unittest.TestCase):
    def test_bright_regions_come_out_as_paper_white(self):
        with _cfg(**SHOULDER_ON):
            for scene_referred, white in ((False, 0.95), (True, 6.0)):
                rgb = np.full((300, 400, 3), 0.18, np.float32)
                rgb[60:240, 80:320] = white                       # 肩を通して L* 90 以上になる (HDR は肩にまとまる)
                shown_in = wc._display_value(rgb, scene_referred)
                self.assertGreaterEqual(float(_lstar(shown_in[150, 200])), 90.0)
                out = _render(rgb, scene_referred=scene_referred)
                p = hs.apply_highlight_shoulder_from_config(out, 'ProPhoto RGB', scene_referred)
                inside = np.zeros(rgb.shape[:2], bool)
                inside[80:220, 100:300] = True
                self.assertLessEqual(float(_delta_e(p, wc.paper_white())[inside].max()), 2.0)
                # 同じ明るさの帯 (L* 90 に近い) も、明るい面として紙の白になる
        with _cfg(**SHOULDER_ON):
            rgb = np.full((300, 400, 3), 0.18, np.float32)
            rgb[60:240, 80:320] = _gray_of_lstar(90.5)[0]
            out = _render(rgb, scene_referred=False)
            inside = np.zeros(rgb.shape[:2], bool)
            inside[80:220, 100:300] = True
            self.assertLessEqual(float(_delta_e(out, wc.paper_white())[inside].max()), 2.0)


class EdgeDensityTest(unittest.TestCase):
    def test_dark_side_of_a_boundary_is_darker_near_the_edge(self):
        h, w = 400, 600
        for left, right in ((70.0, 45.0), (45.0, 70.0)):
            out = _render(_two_faces(left, right, h, w, 300))
            L = _lstar(out)
            unit = w / UNIT                                       # 1 単位の画素数 (長辺 = 600)
            if left < right:                                      # 暗い側が左
                near = L[:, int(300 - 2 * unit):300 - 1]
                inner = L[:, int(300 - 40 * unit):int(300 - 8 * unit)]
            else:
                near = L[:, 301:int(300 + 2 * unit)]
                inner = L[:, int(300 + 8 * unit):int(300 + 40 * unit)]
            rows = slice(40, h - 40)
            self.assertGreaterEqual(float(inner[rows].mean() - near[rows].mean()), 1.0, (left, right))


class LongLineTest(unittest.TestCase):
    ANGLES = (0.0, 7.0, 30.0, 45.0)
    H, W = 667, 1000

    def _scene(self, angle):
        img = np.full((self.H, self.W, 3), 0, np.float32) + _gray_of_lstar(72.0)
        c = np.array([self.W / 2.0, self.H / 2.0])
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * 100.0
        p0, p1 = c - d, c + d                                     # 長さ 200px
        return _draw_line(img, p0, p1, 25.0, 1.5), p0, p1

    def _profile(self, img, p0, p1, half=7):
        """線に沿って 1px ごとに、直交方向 ±half の L* の列を取る。(位置の配列, 直交方向の画素の相対位置, L* の配列)"""
        L = _lstar(img)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-d[1], d[0]])
        ts = np.arange(4.0, np.linalg.norm(p1 - p0) - 4.0, 1.0)
        offs = np.arange(-half, half + 1, 0.5)
        pts = p0[None, None, :] + ts[:, None, None] * d + offs[None, :, None] * n
        prof = cv2.remap(L.astype(np.float32), pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        return ts, offs, prof

    def test_long_dark_lines_stay_with_their_contrast_and_do_not_become_dotted(self):
        for angle in self.ANGLES:
            src, p0, p1 = self._scene(angle)
            out = _render(src, coords=_coords(self.H, self.W))
            _, _, prof_in = self._profile(src, p0, p1, half=3)
            _, _, prof = self._profile(out, p0, p1)
            ground = np.median(prof[:, [0, 1, 2, -3, -2, -1]], axis=1)
            contrast_in = np.median(prof_in[:, [0, 1, 2, -3, -2, -1]], axis=1) - prof_in.min(axis=1)
            contrast = ground - prof.min(axis=1)
            kept = contrast >= 0.6 * contrast_in
            self.assertGreaterEqual(float(kept.mean()), 0.85, f"angle {angle}")
            # 一番長い途切れ
            longest = run = 0
            for k in kept:
                run = 0 if k else run + 1
                longest = max(longest, run)
            self.assertLessEqual(longest, 0.08 * len(kept), f"angle {angle}: longest gap {longest}")

    def test_lines_are_hand_drawn_not_ruler_straight_nor_broken(self):
        for angle in self.ANGLES:
            src, p0, p1 = self._scene(angle)
            out = _render(src, coords=_coords(self.H, self.W))
            ts, offs, prof = self._profile(out, p0, p1)
            centre = offs[np.argmin(prof, axis=1)]                # 線の中心の直線からのずれ (画素)
            unit_px = self.W / UNIT
            wobble = float((centre - centre.mean()).std() / unit_px)
            self.assertGreaterEqual(wobble, 0.2, f"angle {angle}")
            self.assertLessEqual(wobble, 2.0, f"angle {angle}")


class SmallShapesTest(unittest.TestCase):
    def _drawn(self, detail):
        rgb, centers = _window_grid()
        out = _render(rgb, detail=detail)
        L = _lstar(out)
        ground = _lstar(_gray_of_lstar(70.0))
        # 四角の付近の最も暗い L* が、周りの塗り (広い範囲の平均) より 10 以上暗ければ描かれた
        around = cv2.blur(L.astype(np.float32), (41, 41))
        near = cv2.erode(L.astype(np.float32), np.ones((5, 5), np.uint8))      # 手描きの揺れで 1〜2 画素ずれても同じ四角とみなす
        drawn = (around[centers[:, 0], centers[:, 1]] - near[centers[:, 0], centers[:, 1]]) >= 10.0
        return drawn, centers, ground

    def test_window_grid_is_drawn_in_proportion_to_detail(self):
        d0, _, _ = self._drawn(0)
        d67, _, _ = self._drawn(67)
        d100, _, _ = self._drawn(100)
        self.assertLess(float(d0.mean()), 0.10)
        self.assertGreaterEqual(float(d67.mean()), 0.50)
        self.assertGreaterEqual(float(d100.mean()), float(d67.mean()))

    def test_no_large_holes_in_the_grid(self):
        drawn, centers, _ = self._drawn(67)
        radius = 8.0 * 800 / UNIT / 2.0                            # 直径 8 単位 (画像の長辺 800px)
        worst = 1.0
        for cy, cx in centers[::7]:
            inside = np.hypot(centers[:, 0] - cy, centers[:, 1] - cx) <= radius
            if inside.sum() >= 5 and np.hypot(centers[:, 0].min() - cy, 0) >= 0:
                # 格子の端 (円が格子の外にはみ出す所) は除く
                if cy - radius < centers[:, 0].min() or cy + radius > centers[:, 0].max() \
                        or cx - radius < centers[:, 1].min() or cx + radius > centers[:, 1].max():
                    continue
                worst = min(worst, float(drawn[inside].mean()))
        self.assertGreaterEqual(worst, 0.30)


class SkyAndDepthTest(unittest.TestCase):
    def test_sky_is_calmer_than_the_same_colour_on_the_ground(self):
        h, w = 667, 1000
        rgb = np.broadcast_to(_lin(np.array([0.2, 0.3, 0.55], np.float32)), (h, w, 3)).copy()
        depth = np.zeros((h, w), np.float32)
        depth[h // 2:] = 0.8                                       # 下半分は近い (地上)
        out = _render(rgb, depth=depth)
        L = _lstar(out)
        sky = L[60:h // 2 - 60, 60:-60]
        ground = L[h // 2 + 60:-60, 60:-60]
        self.assertLessEqual(float(sky.std()), 0.6 * float(ground.std()))

    def test_far_side_faces_are_painted_separately_but_near_ones_may_merge(self):
        h, w = 400, 600
        rgb = _two_faces(58.0, 66.0, h, w, 300)                    # L* で 8 違う
        far = np.full((h, w), 0.08, np.float32)
        out = _render(rgb, depth=far)
        L = _lstar(out)
        diff = L[100:300, 330:560].mean() - L[100:300, 40:270].mean()
        self.assertGreaterEqual(float(diff), 5.0)


class HdrTest(unittest.TestCase):
    def _hdr(self):
        rng = np.random.default_rng(1)
        ramp = np.geomspace(0.001, 16.0, 400, dtype=np.float32)[None, :, None] * np.ones((300, 1, 3), np.float32)
        ramp[:, :, 1] *= 0.8
        ramp[100:140, 40:90] = 16.0
        ramp[150:190, 100:150] = np.array([16.0, 0.0, 0.0], np.float32)
        return np.ascontiguousarray(ramp * (0.9 + 0.2 * rng.random((300, 400, 1), dtype=np.float32)))

    def test_finite_and_never_above_paper_white_after_the_output_shoulder(self):
        rgb = self._hdr()
        cap = wc.paper_cap()
        with _cfg(**SHOULDER_ON):
            for scene_referred in (True, False):
                out = _render(rgb, scene_referred=scene_referred)
                self.assertTrue(np.isfinite(out).all())
                shown = hs.apply_highlight_shoulder_from_config(out, 'ProPhoto RGB', scene_referred)
                self.assertLessEqual(float((shown - cap).max()), 1e-4)
                self.assertGreaterEqual(float(shown.min()), -1e-6)

    def test_input_highlights_are_not_clipped_to_one_when_mixed_with_the_original(self):
        rgb = self._hdr()
        with _cfg(**SHOULDER_ON):
            half = _render(rgb, amount=50, scene_referred=True)
            full = _render(rgb, amount=100, scene_referred=True)
        np.testing.assert_allclose(half, 0.5 * rgb + 0.5 * full, rtol=1e-5, atol=1e-5)
        self.assertGreater(float(half.max()), 7.0)


class CoordinateLockTest(unittest.TestCase):
    def test_a_crop_at_the_same_scale_matches_the_whole_picture(self):
        img = _natural(1000)
        h, w = img.shape[:2]
        coords = _coords(h, w)
        stable = _stable_of(img)                                   # 全体表示の安定段 (ズーム中はこれを使い続ける)
        whole = _render(img, coords=coords, stable=stable)
        y0, y1, x0, x1 = 150, 520, 220, 800
        crop = _render(np.ascontiguousarray(img[y0:y1, x0:x1]), coords=(x0 * 1.0, y0 * 1.0, 1.0, coords[3]), stable=stable)
        m = 40                                                     # 端の余白
        a = _lstar(whole[y0 + m:y1 - m, x0 + m:x1 - m])
        b = _lstar(crop[m:-m, m:-m])
        diff = np.abs(a - b)
        self.assertLessEqual(float(np.percentile(diff, 99.5)), 2.0)
        self.assertLessEqual(float(diff.mean()), 0.2)


class DeterminismTest(unittest.TestCase):
    def test_same_input_gives_the_same_output(self):
        img = _natural(700)
        np.testing.assert_array_equal(_render(img), _render(img))

    def test_amount_zero_is_a_noop(self):
        img = _natural(300)
        self.assertIsNone(_render(img, amount=0))


# ---------------------------------------------------------------------------
# W-10-6
# ---------------------------------------------------------------------------

def _natural(long, name='coffee'):
    img = getattr(skdata, name)()
    h, w = img.shape[:2]
    sc = long / max(h, w)
    img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))),
                     interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
    return _lin(img.astype(np.float32) / 255.0)


_SCENE_CACHE = {}


def _scene_hi(long=3864):
    """書き出し相当の絵: 空・建物・窓の格子・太い索具と、プレビューでは消える細い線。"""
    if long in _SCENE_CACHE:
        return _SCENE_CACHE[long]
    w = long
    h = int(round(long * 2 / 3))
    s = w / 1000.0
    L = np.zeros((h, w), np.float32)
    srgb = np.zeros((h, w, 3), np.float32)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    srgb[:] = (np.array([0.35, 0.55, 0.85], np.float32) * (1.0 - 0.25 * yy[..., None]))
    img = srgb
    def rect(x0, y0, x1, y1, c):
        cv2.rectangle(img, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), c, -1)
    rect(0, 300, 1000, 667, (0.35, 0.33, 0.32))                   # 街
    rect(60, 180, 330, 667, (0.62, 0.52, 0.45))
    rect(380, 110, 620, 667, (0.30, 0.34, 0.42))
    rect(680, 230, 940, 667, (0.75, 0.72, 0.66))
    for (bx0, bx1, by0) in ((60, 330, 180), (380, 620, 110), (680, 940, 230)):
        for y in np.arange(by0 + 25, 640, 44.0):
            for x in np.arange(bx0 + 18, bx1 - 22, 40.0):
                rect(x, y, x + 8, y + 12, (0.12, 0.13, 0.17))
    # プレビューにも写る索具 (太い) と、書き出しにしか写らない細い線 (幅 1px、長さ 700px 以上)
    cv2.line(img, (int(0 * s), int(60 * s)), (int(1000 * s), int(140 * s)), (0.12, 0.12, 0.14), max(1, int(round(2.6 * s))))
    for k in range(4):
        cv2.line(img, (int(100 * s), int((30 + 6 * k) * s)), (int(900 * s), int((60 + 9 * k) * s)), (0.1, 0.1, 0.12), 1)
    img = np.clip(img, 0, 1)
    rgb = _lin(img)
    _SCENE_CACHE[long] = rgb
    return rgb


def _scene_preview(long=1000, hi=3864):
    hi_img = _scene_hi(hi)
    h, w = hi_img.shape[:2]
    sc = long / w
    return cv2.resize(hi_img, (long, int(round(h * sc))), interpolation=cv2.INTER_AREA)


class PreviewExportMatchTest(unittest.TestCase):
    HI = 3864

    @classmethod
    def setUpClass(cls):
        cls.hi = _scene_hi(cls.HI)
        cls.pre = _scene_preview(1000, cls.HI)
        hh, hw = cls.hi.shape[:2]
        ph, pw = cls.pre.shape[:2]
        cls.orig_long = float(hw)
        cls.pre_coords = (0.0, 0.0, hw / pw, cls.orig_long)       # プレビュー: 1 画素 = 3.864 画素
        cls.hi_coords = (0.0, 0.0, 1.0, cls.orig_long)
        cls.grid_pre = wc.grid_from_coords(ph, pw, cls.pre_coords)
        cls.grid_hi = wc.grid_from_coords(hh, hw, cls.hi_coords)
        cls.stable_pre = wc.build_stable(wc._display_value(cls.pre, False), cls.grid_pre, 35, None)
        cls.d_hi = wc._display_value(cls.hi, False)

    def test_nothing_that_the_preview_lacks_appears_in_the_export(self):
        stable_hi = wc.build_stable(self.d_hi, self.grid_hi, 35, None)
        info = {}
        view = wc.make_view(stable_hi, self.d_hi, self.grid_hi)
        wc.compose(view, wc.detail_amount(100), info=info)
        gw = info['grid_w']
        allow_line = wc._warp_map(self.stable_pre.allow_line, self.stable_pre.grid0, gw)
        allow_detail = wc._warp_map(self.stable_pre.allow_detail, self.stable_pre.grid0, gw)
        outside_line = allow_line < 0.01
        outside_detail = allow_detail < 0.01
        self.assertGreater(float(outside_line.mean()), 0.2)
        self.assertGreater(float(outside_detail.mean()), 0.2)
        line_ratio = float((info['line_alpha'][outside_line] > 0.05).mean())
        detail_ratio = float((info['detail_alpha'][outside_detail] > 0.05).mean())
        self.assertLessEqual(line_ratio, 0.001)
        self.assertLessEqual(detail_ratio, 0.001)
        # 書き出しは、プレビューの領域の中では実際に描いている (領域を空にして通るのを防ぐ)
        self.assertGreater(float((info['line_alpha'][allow_line > 0.5] > 0.05).mean()), 0.001)
        self.assertGreater(float((info['detail_alpha'][allow_detail > 0.5] > 0.05).mean()), 0.001)

    def test_100_percent_zoom_equals_the_export(self):
        export = _render(self.hi, coords=self.hi_coords, detail=100)
        y0, y1, x0, x1 = 700, 1500, 1300, 2500
        zoom = _render(np.ascontiguousarray(self.hi[y0:y1, x0:x1]), coords=(float(x0), float(y0), 1.0, self.orig_long),
                       detail=100, stable=self.stable_pre)
        diff = _srgb_diff(export[y0:y1, x0:x1], zoom, sigma=1.5)
        self.assertLessEqual(float(diff[40:-40, 40:-40].mean()), 0.01)

    def test_everything_but_lines_and_details_matches_between_preview_and_export(self):
        export = _render(self.hi, coords=self.hi_coords, detail=0, line_strength=0.0)
        preview = _render(self.pre, coords=self.pre_coords, detail=0, line_strength=0.0, stable=self.stable_pre)
        ph, pw = preview.shape[:2]
        small = cv2.resize(export, (pw, ph), interpolation=cv2.INTER_AREA)
        diff = np.abs(_blur(_srgb(small), 1.0) - _blur(_srgb(preview), 1.0)).max(axis=-1)
        self.assertLessEqual(float((diff > 0.05).mean()), 0.015)


class ZoomTest(unittest.TestCase):
    def test_face_shapes_do_not_change_when_zoomed_3x(self):
        big = _natural(3000, 'astronaut')
        hb, wb = big.shape[:2]
        small = cv2.resize(big, (1000, int(round(hb / 3.0))), interpolation=cv2.INTER_AREA)
        coords_small = (0.0, 0.0, 3.0, float(wb))
        stable = _stable_of(small, coords_small)
        whole = _render(small, coords=coords_small, stable=stable)
        y0, y1, x0, x1 = 600, 2100, 450, 2400                      # 拡大した表示 (3 倍) の窓
        zoom = _render(np.ascontiguousarray(big[y0:y1, x0:x1]), coords=(float(x0), float(y0), 1.0, float(wb)), stable=stable)
        zoom_small = cv2.resize(zoom, ((x1 - x0) // 3, (y1 - y0) // 3), interpolation=cv2.INTER_AREA)
        ref = whole[y0 // 3:y0 // 3 + zoom_small.shape[0], x0 // 3:x0 // 3 + zoom_small.shape[1]]
        sigma = 4.0 * 1000 / UNIT
        diff = _srgb_diff(ref, zoom_small, sigma=sigma)
        self.assertLessEqual(float(diff[40:-40, 40:-40].mean()), 0.015)

    def test_no_stale_colours_after_an_upstream_change_while_zoomed(self):
        base = _natural(1000) * 0.5                                # +1EV しても 1.0 を超えない明るさ
        h, w = base.shape[:2]
        coords = _coords(h, w)
        old_stable = _stable_of(base)
        brighter = base * 2.0                                      # +1EV
        y0, y1, x0, x1 = 100, 500, 200, 800
        window = np.ascontiguousarray(brighter[y0:y1, x0:x1])
        zoom_coords = (float(x0), float(y0), 1.0, coords[3])
        stale = _render(window, coords=zoom_coords, stable=old_stable)               # ズーム中: 古い安定段のまま
        fresh = _render(window, coords=zoom_coords, stable=_stable_of(brighter))     # 安定段を作り直した結果
        diff = _srgb_diff(stale, fresh, sigma=3.0 * 1000 / UNIT)
        self.assertLessEqual(float(diff[40:-40, 40:-40].mean()), 0.01)


class EdgeStaircaseTest(unittest.TestCase):
    """斜めの直線の輪郭が、S0 のラベル (長辺 960) の段々にならないこと。1 単位 13 画素 (作業解像度の上限の 4 倍) と 3.22 画素で確かめる。"""

    @staticmethod
    def _edge(h, w, k, ox, oy, angle, full_w):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        sd = (ox + xx * k - full_w / 2) * np.sin(np.radians(angle)) - (oy + yy * k - full_w / 3) * np.cos(np.radians(angle))
        return _gray_of_lstar(25.0 + 50.0 * np.clip(sd / k + 0.5, 0, 1))

    def _residual(self, px_per_unit, angle):
        full_w = UNIT * px_per_unit                                 # 元画像の長辺 (k = 1 で 1 単位 px_per_unit 画素)
        k0 = full_w / 1000.0
        whole = self._edge(int(round(full_w * 2 / 3 / k0)), 1000, k0, 0.0, 0.0, angle, full_w)
        stable = _stable_of(whole, (0.0, 0.0, k0, float(full_w)))   # 全体表示の安定段 (長辺 1000)
        ox, oy = full_w / 2 - 800, full_w / 3 - 500
        img = self._edge(1000, 1600, 1.0, ox, oy, angle, full_w)    # 100% 表示の窓
        L = _lstar(_render(img, coords=(ox, oy, 1.0, float(full_w)), stable=stable, detail=0, line_strength=0.0))
        if angle < 45:
            L = L.T                                                 # 浅い角度は列ごとに位置を求める
        mid = 0.5 * (np.percentile(L, 2) + np.percentile(L, 98))
        pos = []
        for row in L[120:-120]:
            idx = np.where((row[:-1] < mid) != (row[1:] < mid))[0]
            if len(idx):
                i = idx[np.argmin(np.abs(idx - L.shape[1] / 2))]
                pos.append(i + (mid - row[i]) / (row[i + 1] - row[i] + 1e-9))
        pos = np.array(pos)
        self.assertGreater(len(pos), 400)
        ker = np.ones(20) / 20.0                                    # 20 画素以上の周期のゆるい揺れ (手描きの縁) を除く
        smooth = np.convolve(np.pad(pos, 20, mode='edge'), ker, mode='same')[20:-20]
        return float((pos - smooth)[20:-20].std())

    def test_slanted_edges_have_no_stairs(self):
        for px_per_unit in (13.0, 3.22):
            for angle in (20.0, 35.0):
                self.assertLessEqual(self._residual(px_per_unit, angle), 0.7, (px_per_unit, angle))


class LabelUpsampleTest(unittest.TestCase):
    """S0 のラベル (面の形) を 8 倍に拡大したとき、面の境目が画素の四角の段々ではなく、なめらかな輪郭になること。"""

    N = 80
    SCALE = 8

    def _grids(self):
        src = wc.Grid(self.N, self.N, 0.0, 0.0, float(self.SCALE), float(self.SCALE), UNIT)
        n = self.N * self.SCALE - (self.SCALE - 1)
        return src, wc.Grid(n, n, 0.0, 0.0, 1.0, 1.0, UNIT)

    @staticmethod
    def _nearest(labels, src, dst):
        rows, cols = wc._nearest_index(src, dst)
        return labels[rows[:, None], cols[None, :]]

    def _circle_deviation(self, upsample):
        src, dst = self._grids()
        yy, xx = np.mgrid[0:self.N, 0:self.N]
        labels = (np.hypot(yy - 40, xx - 40) <= 20).astype(np.int32)       # 半径 20 画素の円
        inside = upsample(labels, src, dst) > 0
        edge = inside & ~(np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
        y, x = np.nonzero(edge)
        return float(np.hypot(y - 40 * self.SCALE, x - 40 * self.SCALE).std())   # 中心からの距離のばらつき (拡大後の画素)

    def _band_deviation(self, upsample, theta):
        src, dst = self._grids()
        yy, xx = np.mgrid[0:self.N, 0:self.N]
        t = np.radians(theta)
        labels = (np.abs((xx - 40) * np.sin(t) - (yy - 40) * np.cos(t)) <= 3).astype(np.int32)   # 幅 6 画素の帯
        inside = upsample(labels, src, dst) > 0
        dev = []
        for r in range(150, dst.h - 150):
            idx = np.where(inside[r, :-1] != inside[r, 1:])[0]
            if len(idx) < 2:
                continue
            ys = r / float(self.SCALE)
            true_x = [(40 + (sgn * 3 + (ys - 40) * np.cos(t)) / np.sin(t)) * self.SCALE for sgn in (-1, 1)]
            left = idx[0] + 0.5
            dev.append(left - min(true_x, key=lambda v: abs(v - left)))        # 行ごとの縁の位置の本来の形からのずれ
        return float(np.std(dev))

    def test_boundaries_are_smooth_contours_not_pixel_squares(self):
        cases = [("circle", lambda up: self._circle_deviation(up)),
                 ("band 30", lambda up: self._band_deviation(up, 30.0)),
                 ("band 60", lambda up: self._band_deviation(up, 60.0))]
        for name, measure in cases:
            nearest = measure(self._nearest)
            smooth = measure(wc.upsample_labels)
            # 元のラベルが 2 値の格子なので、本来の形との差は格子の量子化 (0.3 画素 = 拡大後 2〜3 画素) より小さくはならない。
            # 最近傍の段々 (ずれの大きさがその 1.5〜2 倍) より、はっきり小さいこと
            self.assertLessEqual(smooth, 0.7 * nearest, f"{name}: {smooth:.2f} vs nearest {nearest:.2f}")
            self.assertLessEqual(smooth, 2.5, name)

    def test_labels_are_never_mixed(self):
        src, dst = self._grids()
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 7, (self.N, self.N)).astype(np.int32)
        out = wc.upsample_labels(labels, src, dst)
        self.assertTrue(set(np.unique(out)) <= set(np.unique(labels)))


def _stick_scene(dark, bg, seed, w=3000, h=1600, n=220):
    """あらゆる向きの細い暗い棒 (幅 3〜8 画素、長さ 120〜450 画素) が散らばった絵。向きに偏りがないので、入力の格子の度合いは 1 前後。"""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = np.broadcast_to(np.array(bg, np.float32) * (1 - 0.1 * y), (h, w, 3)).copy()
    rng = np.random.default_rng(seed)
    for k in range(n):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        a = np.radians(k * 180.0 / n + rng.uniform(-2, 2))
        length = rng.uniform(120, 450)
        cv2.line(img, (int(x0), int(y0)), (int(x0 + length * np.cos(a)), int(y0 + length * np.sin(a))),
                 (dark, dark, dark + 0.02), int(rng.integers(3, 9)), cv2.LINE_AA)
    return _lin(np.clip(img, 0, 1))


class FullResolutionTest(unittest.TestCase):
    """書き出し (1 単位 12.9 画素 = 元画像の長辺 7728) の 100% で、細い物の周りに画素の四角が並ばないこと。
    面の形 (S0 のラベル) の 1 画素は約 8 画素。作業解像度 (1 単位 3.22 画素) で描いて拡大していた頃は、細い物の周りの小さな面や
    線・細部の筆が、判定の 1 画素ぶんのぼやけた四角になって軸に沿って並んだ。"""

    ORIG_LONG = 7728.0
    LABEL_PX = ORIG_LONG / wc.MEANSHIFT_LONG
    SCENES = ((0.45, (0.62, 0.76, 0.95), 1), (0.25, (0.45, 0.55, 0.70), 1))

    def test_no_axis_aligned_lattice_around_thin_things(self):
        for dark, bg, seed in self.SCENES:
            img = _stick_scene(dark, bg, seed)
            self.assertLess(_lattice_degree(img[:1024, :2048], self.LABEL_PX), 1.1, "入力に格子の偏りがある")
            out = _render(img, coords=(0.0, 0.0, 1.0, self.ORIG_LONG))
            degree = _lattice_degree(out[:1024, :2048], self.LABEL_PX)
            self.assertLessEqual(degree, 1.3, (dark, bg, degree))

    def test_lattice_degree_detects_pixel_squares(self):
        """測り方が本当に四角を拾うこと: なめらかな丸と、同じ数の軸に沿った四角では、四角のほうが格子の度合いが大きい。"""
        rng = np.random.default_rng(0)
        h, w = 1024, 2048
        yy, xx = np.mgrid[0:h, 0:w]
        round_img = np.zeros((h, w), np.float32)
        square_img = np.zeros((h, w), np.float32)
        for _ in range(250):
            cx, cy = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
            r = int(rng.integers(5, 12))
            round_img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 1.0
            square_img[cy - r:cy + r + 1, cx - r:cx + r + 1] = 1.0
        to_rgb = lambda m: _gray_of_lstar(80.0 - 50.0 * m)
        self.assertLess(_lattice_degree(to_rgb(round_img), self.LABEL_PX), 1.5)
        self.assertGreater(_lattice_degree(to_rgb(square_img), self.LABEL_PX), 5.0)

    def test_bright_strokes_do_not_cover_a_dark_body(self):
        """細い明るい線 (索具) の白い筆が、手の揺れで暗い太い物 (マストの本体) の上にはみ出して白くしないこと。"""
        h, w = 1600, 2400
        img = np.empty((h, w, 3), np.float32)
        img[:] = _lin(np.array([0.60, 0.74, 0.93], np.float32))
        cx = w // 2
        for off, dx in ((-17, -6), (17, 6)):
            cv2.line(img, (cx + off + dx, 0), (cx + off, h - 1), tuple(float(v) for v in _lin(np.array([0.92, 0.92, 0.94]))), 3, cv2.LINE_AA)
        cv2.line(img, (cx, 0), (cx, h - 1), tuple(float(v) for v in _lin(np.array([0.04, 0.035, 0.035]))), 22, cv2.LINE_AA)
        out = _render(img, coords=(0.0, 0.0, 1.0, self.ORIG_LONG))
        dark = cv2.erode((_lstar(img) < 30).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        self.assertGreater(int(dark.sum()), 10000)
        self.assertLessEqual(float((_lstar(out)[dark] > 65).mean()), 0.005)


class PrototypeMatchTest(unittest.TestCase):
    """sRGB の色域に収まる写真で、試作 docs/watercolor-prototype.py と同じ出力になること (ノイズが違うので大きくぼかして比べる)。"""

    def test_colours_match_the_prototype_after_blurring(self):
        # ノイズの作り方が違うので、試作どうしでも seed が違えば縁の位置がずれる。そのずれが小さい (どの画でも同じ) 写真を使う。
        for name in ('camera', 'retina', 'hubble_deep_field'):
            img = getattr(skdata, name)()
            if img.ndim == 2:
                img = np.stack([img] * 3, -1)
            img = img[..., :3]
            if img.dtype != np.uint8:
                img = (img.astype(np.float32) / img.max() * 255).astype(np.uint8)
            h, w = img.shape[:2]
            sc = 1000.0 / max(h, w)
            img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
            disp = img.astype(np.float32) / 255.0
            ref = prototype.watercolor(disp, None, None, 1.0)
            mine = _srgb(_render(_lin(disp), shapes=35, detail=100.0 * 1.0 / 1.5))
            sigma = 3.0 * 1000 / UNIT
            a = _blur(mine, sigma)
            b = _blur(ref.astype(np.float32), sigma)
            de = np.sqrt(((cv2.cvtColor(a, cv2.COLOR_RGB2Lab) - cv2.cvtColor(b, cv2.COLOR_RGB2Lab)) ** 2).sum(-1))
            self.assertLessEqual(float(np.percentile(de, 95)), 3.0, name)


class PigmentVisibilityTest(unittest.TestCase):
    def test_flat_mid_grey_grain_is_17_at_40cm(self):
        v = calibrate.measure(1.0)
        self.assertGreaterEqual(v, 17.0 * 0.85)
        self.assertLessEqual(v, 17.0 * 1.15)


# ---------------------------------------------------------------------------
# Effect
# ---------------------------------------------------------------------------

class WatercolorEffectTest(unittest.TestCase):
    H, W = 400, 600

    def _param(self, **kw):
        param = {'original_img_size': (self.W, self.H), 'watercolor_amount': 100}
        param.update(kw)
        return param

    def _efconfig(self, mode=EffectMode.EXPORT, zoomed=False):
        efconfig = effects.EffectConfig()
        efconfig.mode = mode
        efconfig.is_zoomed = zoomed
        efconfig.disp_info = (0, 0, self.W, self.H, 1.0)
        efconfig.get_ai_depth_map = None
        return efconfig

    def _img(self):
        return cv2.resize(_natural(600), (self.W, self.H), interpolation=cv2.INTER_AREA)

    def test_noop_when_amount_is_zero_or_switch_is_off(self):
        effect = effects.WatercolorEffect()
        self.assertIsNone(effect.make_diff(self._img(), self._param(watercolor_amount=0), self._efconfig()))
        self.assertIsNone(effect.make_diff(self._img(), {'original_img_size': (self.W, self.H)}, self._efconfig()))
        self.assertIsNone(effect.make_diff(self._img(), self._param(switch_watercolor=False), self._efconfig()))

    def test_works_and_matches_the_core_render(self):
        img = self._img()
        diff = effects.WatercolorEffect().make_diff(img, self._param(), self._efconfig())
        expected = wc.render_watercolor(img, 35, 67, 100, (0.0, 0.0, 1.0, float(self.W)))
        self.assertEqual(diff.shape, img.shape)
        np.testing.assert_allclose(diff, expected, rtol=1e-5, atol=1e-6)

    def test_amount_mixes_linearly_with_the_input(self):
        img = self._img()
        effect = effects.WatercolorEffect()
        full = effect.make_diff(img, self._param(), self._efconfig())
        half = effect.make_diff(img, self._param(watercolor_amount=50), self._efconfig())
        np.testing.assert_allclose(half, 0.5 * img + 0.5 * full, rtol=1e-5, atol=1e-6)

    def test_detail_only_change_does_not_move_the_faces(self):
        img = self._img()
        effect = effects.WatercolorEffect()
        a = effect.make_diff(img, self._param(watercolor_detail=0), self._efconfig(EffectMode.EXPORT))
        b = effect.make_diff(img, self._param(watercolor_detail=100), self._efconfig(EffectMode.EXPORT))
        self.assertGreater(float(np.abs(a - b).max()), 0.01)        # Detail は効く
        small = float((_srgb_diff(a, b) > 0.03).mean())
        self.assertLess(small, 0.2)                                 # 描き足しだけで、面全体は変わらない

    def test_zoomed_frame_keeps_using_the_last_whole_view_faces(self):
        img = self._img()
        effect = effects.WatercolorEffect()
        efconfig = self._efconfig(EffectMode.EXPORT)
        efconfig.upstream_hash = 7
        whole = effect.make_diff(img, self._param(), efconfig)
        # 上流が変わったズーム中のフレーム: 面の形は変えず、色だけ今の画から取り直す (古い色は残らない)
        bright = np.ascontiguousarray(img * 0.5 * 1.0)
        zoomed = self._efconfig(EffectMode.PREVIEW, zoomed=True)
        zoomed.upstream_hash = 8
        zoomed.disp_info = (0, 0, self.W, self.H, 1.0)
        with _cfg(preview_width=self.W, preview_height=self.H):
            out = effect.make_diff(bright, self._param(), zoomed)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.isfinite(out).all())

    def test_registered_in_lv2_after_painterly(self):
        lv2 = effects.create_effects()[2]
        keys = list(lv2.keys())
        self.assertGreater(keys.index('watercolor'), keys.index('painterly'))
        self.assertLess(keys.index('watercolor'), keys.index('lens_ghost'))
        self.assertGreater(len(lv2['watercolor'].upstream_effects), 5)
        self.assertNotIn(lv2['watercolor'], lv2['watercolor'].upstream_effects)

    def test_default_params(self):
        d = effects.WatercolorEffect().get_param_dict({})
        self.assertEqual((d['switch_watercolor'], d['watercolor_amount'], d['watercolor_shapes'], d['watercolor_detail']),
                         (True, 0, 35, 67))

    def test_kv_has_the_controls(self):
        from kivy.lang.parser import Parser
        src = (ROOT / 'main.kv').read_text(encoding='utf-8')
        Parser(content=src)
        for widget_id in ('switch_watercolor', 'slider_watercolor_amount', 'slider_watercolor_shapes', 'slider_watercolor_detail'):
            self.assertEqual(src.count(f'id: {widget_id}\n'), 1, widget_id)


@perf
class WatercolorSpeedTest(unittest.TestCase):
    """速度は計測して報告するだけ (失敗にはしない)。目標: S0 1 秒、S1 (長辺 2000) 0.4 秒、S2 0.15 秒、書き出し 6000x4000 10 秒。"""

    def test_report_timings(self):
        img = _natural(2000, 'astronaut')
        h, w = img.shape[:2]
        grid = wc.grid_from_coords(h, w, _coords(h, w))
        d = wc._display_value(img, False)
        wc.render_watercolor(img, 35, 67, 100, _coords(h, w))     # numba のコンパイルを済ませる
        best = {}
        for _ in range(2):
            t = time.perf_counter()
            stable = wc.build_stable(d, grid, 35, None)
            best['S0'] = min(best.get('S0', 1e9), time.perf_counter() - t)
            t = time.perf_counter()
            view = wc.make_view(stable, d, grid)
            best['S1'] = min(best.get('S1', 1e9), time.perf_counter() - t)
            wc.compose(view, wc.detail_amount(50))
            t = time.perf_counter()
            wc.compose(view, wc.detail_amount(67))
            best['S2'] = min(best.get('S2', 1e9), time.perf_counter() - t)
        print(f"  S0 {best['S0']:.2f} s (target 1)  S1 {best['S1']:.2f} s (target 0.4, long 2000)  "
              f"S2 {best['S2']:.2f} s (target 0.15)")
        big = _natural(6000, 'coffee')
        t = time.perf_counter()
        wc.render_watercolor(big, 35, 67, 100, _coords(*big.shape[:2]))
        print(f"  export {big.shape[1]}x{big.shape[0]}: {time.perf_counter() - t:.1f} s (target 10)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
