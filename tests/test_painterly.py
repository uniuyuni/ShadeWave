"""Painterly (絵画化) の合格条件テスト。

実装の写経ではなく、出力がこうなっていれば OK という性質だけを確かめる。
作業空間は線形 ProPhoto RGB (HDR の >1 を含む)。乱数は固定 seed。
明るさの評価は OKLab の L (cores.color_harmony.prophoto_to_oklab) で行う。
"""
import os
import sys
import time
import unittest

import importlib.util

import cv2
import numpy as np
from skimage import data

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cores.chiaroscuro as chiaroscuro
import cores.painterly as painterly
import effects
import cores.color_harmony as color_harmony
from cores.color_harmony import prophoto_to_oklab
from enums import EffectMode
from widgets import switch_reset_map
from _perf import perf

W, H = 512, 384
CX, CY = 0.5 * W, 0.4 * H           # 主役の中心 (既定)
FOCUS = (CX, CY, 0.4 * min(W, H))   # 現在の画像の画素での (中心, 半径)
COORDS = (0.0, 0.0, 1.0, float(W))  # 画像全体が元画像


def _lab_L(rgb):
    return prophoto_to_oklab(np.asarray(rgb, dtype=np.float32))[..., 0].astype(np.float64)


def _gray_from_L(L):
    """OKLab の L が L になる無彩色 (線形 ProPhoto)。"""
    v = np.asarray(L, dtype=np.float32) ** 3
    return np.repeat(v[..., None], 3, axis=-1).astype(np.float32)


def _fine_pattern(h=H, w=W, amp=0.03):
    """細かい模様 (周期 4px 前後の座標固定ノイズ。格子の幅 2px の value noise から 4px より大きな成分を引いたもの)。

    素の value noise は格子が白色で低周波の成分も持つので、そのままでは「細部」ではなく「ゆるいムラ」が混ざる。
    """
    n = painterly.coord_noise(h, w, 0.0, 0.0, 1.0, 2.0 * 600.0 / W, 7, W)
    n = n - cv2.GaussianBlur(n, (0, 0), 4.0)
    return (amp * n / n.std()).astype(np.float64)


def _render(rgb, a, b, r=66, coords=COORDS, focus=FOCUS, **kw):
    return painterly.render_painterly(rgb, a, b, r, coords=coords, focus_px=focus, **kw)


def _corner(arr, size=80):
    """主役から遠い左下の角 (深度なしで keep ≈ 0)。"""
    return arr[arr.shape[0] - size:, :size]


def _band_diff(L, x, y0, y1):
    """段差の両側 10〜20px の平均差。"""
    return float(L[y0:y1, x + 10:x + 20].mean() - L[y0:y1, x - 20:x - 10].mean())


class PainterlyCoreTest(unittest.TestCase):
    def test_fine_detail_disappears_away_from_the_subject(self):
        L = 0.5 + _fine_pattern()
        out = _lab_L(_render(_gray_from_L(L), 100, 0))
        before = float(_corner(L).std())
        after = float(_corner(out).std())
        print(f"  fine detail std: {before:.4f} -> {after:.4f} ({1 - after / before:.1%} removed)")
        self.assertGreaterEqual(1.0 - after / before, 0.80)

    def test_large_edges_survive_inside_and_outside_the_subject(self):
        # 主役から遠い段差 (x=64) と、主役の中の段差 (x=256)
        L = np.full((H, W), 0.3)
        L[:, 64:] = 0.8
        L2 = np.full((H, W), 0.3)
        L2[:, 256:] = 0.8
        for name, img, x, ys in (("outside", L, 64, (300, 380)), ("inside", L2, 256, (150, 230))):
            out = _lab_L(_render(_gray_from_L(img), 100, 0))
            kept = _band_diff(out, x, *ys) / _band_diff(img, x, *ys)
            print(f"  edge contrast kept ({name}): {kept:.1%}")
            self.assertGreaterEqual(kept, 0.90, name)

    def test_the_subject_keeps_more_detail_than_the_background(self):
        L = 0.5 + _fine_pattern()
        depth = np.full((H, W), 0.2, dtype=np.float32)
        yy, xx = np.mgrid[:H, :W]
        depth[np.hypot(xx - CX, yy - CY) < 90] = 0.9
        ratio_center = (CX / W, CY / H)
        _, _, d_s, spread = chiaroscuro.estimate_subject(depth, 0.4, ratio_center)
        out = _lab_L(_render(_gray_from_L(L), 100, 0, depth=depth, d_s=d_s, spread=spread))
        inside = float(out[int(CY) - 30:int(CY) + 30, int(CX) - 30:int(CX) + 30].std())
        outside = float(_corner(out).std())
        print(f"  detail std subject {inside:.4f} / background {outside:.4f} = {inside / outside:.1f}x")
        self.assertGreaterEqual(inside / outside, 2.0)

    def _ramp(self):
        L = np.tile(np.linspace(0.2, 0.8, W, dtype=np.float64), (H, 1))
        return L, _gray_from_L(L)

    def _flat_fraction(self, L, smooth):
        """|dL/dx| < 0.2 * 平均傾き の画素の割合。筆跡の粒 (σ = smooth px) をならしてから傾きを見る。"""
        if smooth > 0:
            L = cv2.GaussianBlur(L.astype(np.float32), (0, 0), smooth)
        dl = np.abs(np.diff(L.astype(np.float64), axis=1))
        mean_slope = 0.6 / (W - 1)
        return float((dl[:, 20:-20] < 0.2 * mean_slope).mean())

    def test_the_stepping_mechanism_makes_flat_plateaus(self):
        """段の仕組み (soft_steps、揺らしなし、r=0.66 の段幅と柔らかさ) だけを見ると、ランプに平らな区間ができる。

        筆跡の揺らし・明暗は意図して段の境目を揺らすので、画素ごとの傾きでは見ない (次のテストで見る)。
        """
        L, _ = self._ramp()
        stepped = painterly._soft_steps(L, 0.06, 0.0, 0.29)
        frac_in = self._flat_fraction(L, 0)
        frac_out = self._flat_fraction(stepped, 0)
        print(f"  flat fraction: ramp {frac_in:.1%} -> stepped {frac_out:.1%}")
        self.assertEqual(frac_in, 0.0)
        self.assertGreaterEqual(frac_out, 0.50)

    def test_the_painted_ramp_visibly_changes_but_keeps_the_tone(self):
        L, rgb = self._ramp()
        for r in (0, 66, 100):
            step = 0.02 + 0.06 * r / 100.0
            out = _lab_L(_render(rgb, 0, 100, r))
            dev = np.abs(out - L)
            med, p99 = float(np.median(dev)), float(np.percentile(dev, 99))
            print(f"  roughness {r}: median |dL| = {med / step:.2f} step, p99 = {p99 / step:.2f} step")
            self.assertGreaterEqual(med, 0.2 * step, r)
            self.assertLessEqual(p99, 1.5 * step, r)

    def test_the_large_tone_flow_is_kept(self):
        L, rgb = self._ramp()
        out = _lab_L(_render(rgb, 0, 100, 66))
        a = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 20).ravel()
        b = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 20).ravel()
        corr = float(np.corrcoef(a, b)[0, 1])
        print(f"  blurred correlation: {corr:.5f}")
        self.assertGreaterEqual(corr, 0.99)

    def test_hdr_values_pass_through_without_clipping_or_negatives(self):
        rng = np.random.default_rng(3)
        base = np.tile(np.geomspace(0.002, 16.0, W, dtype=np.float32), (H, 1))
        color = np.stack([base, base * 0.7, base * 0.4], axis=-1)
        color *= (1.0 + 0.2 * painterly.coord_noise(H, W, 0, 0, 1.0, 20.0, 5, W))[..., None]
        color[:40, :40] = 0.0                                        # 黒
        color[:40, 60:100] = np.array([0.5, 0.0, 0.0], np.float32)  # 彩度の高い暗い赤
        color = np.abs(color).astype(np.float32) + rng.random(color.shape, dtype=np.float32) * 0.001
        self.assertGreaterEqual(float(color.min()), 0.0)
        for a, b in ((100, 100), (0, 100), (100, 0)):
            out = _render(color, a, b, 80)
            self.assertTrue(np.isfinite(out).all(), (a, b))
            self.assertGreaterEqual(float(out.min()), 0.0, (a, b))
            y_in = color @ np.array([0.2880402, 0.7118741, 0.0000857], np.float32)
            y_out = out @ np.array([0.2880402, 0.7118741, 0.0000857], np.float32)
            bright = y_in > 1.5
            self.assertGreater(int(bright.sum()), 1000)
            kept = float((y_out[bright] > 1.0).mean())
            print(f"  HDR (a={a}, b={b}): max {out.max():.2f}, bright pixels kept >1: {kept:.2%}")
            self.assertGreaterEqual(kept, 0.99, (a, b))

    @staticmethod
    def _autocorr_axis_deg(img, radius=12):
        """画像 (y 下向き) の 2D 自己相関の主軸の角度 (0..180、x 軸から y 下向きへ測る)。"""
        f = img - img.mean()
        spec = np.fft.rfft2(f)
        ac = np.fft.fftshift(np.fft.irfft2(spec * np.conj(spec), s=f.shape))
        ac /= ac.max()
        cy, cx = f.shape[0] // 2, f.shape[1] // 2
        dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
        wgt = np.maximum(ac[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1], 0.0)
        cxx, cyy, cxy = (wgt * dx * dx).sum(), (wgt * dy * dy).sum(), (wgt * dx * dy).sum()
        ang = 0.5 * np.degrees(np.arctan2(2.0 * cxy, cxx - cyy))   # 主軸 (x から y 下向きへ)
        return ang % 180.0

    def test_brush_direction_on_a_flat_surface_is_the_default_diagonal(self):
        rgb = _gray_from_L(np.full((H, W), 0.5))
        out = _lab_L(_render(rgb, 0, 100, 66))
        self.assertGreater(float(out.std()), 0.003)   # 筆跡が付いている
        ang = self._autocorr_axis_deg(out)
        print(f"  flat-surface brush axis: {ang:.1f} deg (x axis toward y-down; 45 = top-left to bottom-right)")
        self.assertLessEqual(abs(ang - 45.0), 25.0)

    def test_brush_follows_the_outline_of_a_large_circle(self):
        yy, xx = np.mgrid[:H, :W].astype(np.float64)
        dist = np.hypot(xx - CX, yy - CY)
        L = np.where(dist < 110, 0.8, 0.2)
        rgb = _gray_from_L(L)
        out = _lab_L(_render(rgb, 0, 100, 66)) - L
        out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.0)
        gx = cv2.Sobel(out, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(out, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), 5.0) for v in (gx * gx, gy * gy, gx * gy))
        grad_axis = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)          # 筆跡の勾配の主軸
        stroke_axis = grad_axis + np.pi / 2.0                          # 筆の向き = 勾配に直交
        tangent = np.arctan2(yy - CY, xx - CX) + np.pi / 2.0           # 円の接線
        diff = np.abs(((stroke_axis - tangent + np.pi / 2.0) % np.pi) - np.pi / 2.0)
        band = (dist > 110 - 20) & (dist < 110 - 10)
        med = float(np.degrees(np.median(diff[band])))
        print(f"  median angle from the circle tangent in the inner band: {med:.1f} deg")
        self.assertLessEqual(med, 20.0)


def _srgb_to_prophoto(srgb):
    """表示用 sRGB (0..1) -> 線形 ProPhoto。"""
    return (color_harmony._srgb_eotf(srgb) @ color_harmony._SRGB_TO_PROPHOTO.T).astype(np.float32)


def _prophoto_to_srgb(rgb):
    s = np.clip(np.asarray(rgb, np.float64) @ np.linalg.inv(color_harmony._SRGB_TO_PROPHOTO).T, 0.0, 1.0)
    return np.where(s <= 0.0031308, 12.92 * s, 1.055 * np.power(s, 1.0 / 2.4) - 0.055)


def _photos():
    return (("motorcycle", data.stereo_motorcycle()[0]), ("astronaut", data.astronaut()), ("chelsea", data.chelsea()))


def _lstar(srgb):
    return cv2.cvtColor(np.clip(srgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0]


class PainterlyBrushFeelTest(unittest.TestCase):
    """実写で、筆の向きが同じ斜めに偏らないことと、筆跡の強さが試作と同程度であること。"""

    def test_brush_direction_is_not_stuck_on_the_default_diagonal(self):
        for name, img in _photos():
            rgb = _srgb_to_prophoto(img.astype(np.float32) / 255.0)
            _, _, _, lab_w, _, grid_w, _ = painterly._abstraction_stage(rgb, 1.0, None, (0.5, 0.4), None, None, None, 0, None)
            *_, wf, wc = painterly._direction_field(np.ascontiguousarray(lab_w[..., 0]), grid_w, 0, None, True)
            diagonal = float(((wf <= 0.5) & (wc <= 0.5)).mean())
            print(f"  {name}: default-diagonal share {diagonal:.1%} (fine>0.5 {float((wf > 0.5).mean()):.1%}, "
                  f"coarse>0.5 {float((wc > 0.5).mean()):.1%})")
            self.assertLessEqual(diagonal, 0.65, name)

    def test_flat_surface_strokes_wobble_around_the_diagonal(self):
        out = _lab_L(_render(_gray_from_L(np.full((H, W), 0.5)), 0, 100, 66))
        d = out - out.mean()
        d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.0)
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), 8.0) for v in (gx * gx, gy * gy, gx * gy))
        stroke_axis = np.degrees(0.5 * np.arctan2(2.0 * jxy, jxx - jyy)) + 90.0     # 筆の向き (勾配に直交)
        mean_axis = PainterlyCoreTest._autocorr_axis_deg(out)
        dev = ((stroke_axis - mean_axis + 90.0) % 180.0) - 90.0
        spread = float(dev[20:-20, 20:-20].std())
        print(f"  flat-surface local stroke axis: std {spread:.1f} deg around {mean_axis:.1f} deg")
        self.assertGreaterEqual(spread, 12.0)
        self.assertLessEqual(abs(mean_axis - 45.0), 25.0)

    @staticmethod
    def _stripes(angle_deg=30.0, period_units=4.0, amp=0.03):
        """縞の向き (筆が沿うべき向き) が angle_deg の細かい縞だけの画。x 右、y 下向きで測る。"""
        yy, xx = np.mgrid[:H, :W].astype(np.float64)
        th = np.radians(angle_deg)
        across = -xx * np.sin(th) + yy * np.cos(th)          # 縞に直交する座標 (画素)
        period_px = period_units * W / 600.0
        return 0.5 + amp * np.sqrt(2.0) * np.sin(2.0 * np.pi * across / period_px)

    @staticmethod
    def _stroke_axes_deg(stroke_map, sigma=8.0):
        d = cv2.GaussianBlur((stroke_map - stroke_map.mean()).astype(np.float32), (0, 0), 1.0)
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), sigma) for v in (gx * gx, gy * gy, gx * gy))
        return (np.degrees(0.5 * np.arctan2(2.0 * jxy, jxx - jyy)) + 90.0) % 180.0   # 筆の向き (勾配に直交)

    def test_brush_follows_fine_stripes_that_the_abstraction_removes(self):
        """毛並みのような細かい縞は抽象化で消えるが、筆はその向きに沿う (筆の向きは抽象化の前の画から決める)。"""
        angle = 30.0
        L = self._stripes(angle)
        rgb = _gray_from_L(L)
        abstracted = _lab_L(_render(rgb, 100, 0))
        removed = 1.0 - float(abstracted[40:-40, 40:-40].std()) / float(L[40:-40, 40:-40].std())
        print(f"  stripes removed by Abstraction 100: {removed:.1%}")
        self.assertGreaterEqual(removed, 0.80)
        strokes = _lab_L(_render(rgb, 100, 100)) - abstracted
        axes = self._stroke_axes_deg(strokes)[40:-40, 40:-40]
        dev = np.abs(((axes - angle + 90.0) % 180.0) - 90.0)
        med = float(np.median(dev))
        print(f"  median stroke axis deviation from the {angle:.0f} deg stripes: {med:.1f} deg")
        self.assertLessEqual(med, 20.0)

    def test_brush_texture_is_as_strong_as_the_prototype(self):
        """Brush 100 と 0 の差 (表示用 L*) の標準偏差。試作と同じ乱数列で、抽象化の差が混ざらないように比べる。"""
        spec = importlib.util.spec_from_file_location("painterly_prototype", os.path.join(PROJECT_ROOT, "docs", "painterly-prototype.py"))
        proto = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proto)
        for name, img in _photos():
            srgb = img.astype(np.float32) / 255.0
            proto.RNG = np.random.default_rng(5)
            p1 = proto.painterly(srgb, None, 1.0, 1.0, 0.66)
            proto.RNG = np.random.default_rng(5)
            p0 = proto.painterly(srgb, None, 1.0, 0.0, 0.66)
            ref = float((_lstar(p1) - _lstar(p0)).std())
            rgb = _srgb_to_prophoto(srgb)
            o1 = _prophoto_to_srgb(painterly.render_painterly(rgb, 100, 100, 66))
            o0 = _prophoto_to_srgb(painterly.render_painterly(rgb, 100, 0, 66))
            mine = float((_lstar(o1) - _lstar(o0)).std())
            print(f"  {name}: texture std (L*) prototype {ref:.2f}, implementation {mine:.2f} ({mine / ref:.2f}x)")
            self.assertGreaterEqual(mine, 0.95 * ref, name)
            self.assertLessEqual(mine, 1.3 * ref, name)


def _scene(h, w):
    """円・段差・細かい模様・ランプを持つ合成画像 (L)。(0, 0) 基準の元画像座標で作る。"""
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    L = 0.25 + 0.4 * (xx / w)
    L = np.where(np.hypot(xx - 0.35 * w, yy - 0.5 * h) < 0.22 * w, 0.8, L)
    L = np.where(xx > 0.75 * w, L + 0.15, L)
    L = L + 0.03 * painterly.coord_noise(h, w, 0, 0, 1.0, 4.0 * 600.0 / w, 11, w)
    return L


class PainterlyConsistencyTest(unittest.TestCase):
    W2, H2 = 640, 480

    def _focus(self, w, h):
        return (0.5 * w, 0.4 * h, 0.4 * min(w, h))

    def test_cropping_does_not_change_the_interior(self):
        w, h = self.W2, self.H2
        rgb = _gray_from_L(_scene(h, w))
        # 筆の向きの基準は Effect が全体の画から求めて渡すので、ここでも全体から求めて両方に渡す
        refs = painterly.estimate_direction_refs(rgb, 100, coords=(0.0, 0.0, 1.0, float(w)), focus_px=self._focus(w, h))
        full = _lab_L(painterly.render_painterly(rgb, 100, 100, 66, coords=(0.0, 0.0, 1.0, float(w)),
                                                 focus_px=self._focus(w, h), fine_ref=refs[0], coarse_ref=refs[1]))
        x0, y0 = w // 2, h // 2
        crop = rgb[y0:, x0:]
        fx, fy, fr = self._focus(w, h)
        part = _lab_L(painterly.render_painterly(crop, 100, 100, 66, coords=(float(x0), float(y0), 1.0, float(w)),
                                                 focus_px=(fx - x0, fy - y0, fr), fine_ref=refs[0], coarse_ref=refs[1]))
        m = 40
        diff = np.abs(full[y0:, x0:][m:-m, m:-m] - part[m:-m, m:-m])
        p95 = float(np.percentile(diff, 95))
        print(f"  crop vs full interior, OKLab L diff p95={p95:.4f} max={diff.max():.4f}")
        self.assertLessEqual(p95, 0.02)

    def test_preview_matches_the_downscaled_export(self):
        w, h = self.W2, self.H2
        rgb = _gray_from_L(_scene(h, w))
        # 筆の向きの基準は Effect が全体 (書き出し) の画から求めて渡す
        refs = painterly.estimate_direction_refs(rgb, 100, coords=(0.0, 0.0, 1.0, float(w)), focus_px=self._focus(w, h))
        export = _lab_L(painterly.render_painterly(rgb, 100, 100, 66, coords=(0.0, 0.0, 1.0, float(w)),
                                                   focus_px=self._focus(w, h), fine_ref=refs[0], coarse_ref=refs[1]))
        small = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        preview = _lab_L(painterly.render_painterly(small, 100, 100, 66, coords=(0.0, 0.0, 2.0, float(w)),
                                                    focus_px=self._focus(w // 2, h // 2),
                                                    fine_ref=refs[0], coarse_ref=refs[1]))
        export_small = cv2.resize(export.astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        diff = np.abs(export_small - preview)
        p95 = float(np.percentile(diff, 95))
        print(f"  preview vs downscaled export, OKLab L diff p95={p95:.4f}")
        self.assertLessEqual(p95, 0.03)

    def test_deterministic(self):
        rgb = _gray_from_L(_scene(self.H2, self.W2))
        kw = dict(coords=(0.0, 0.0, 1.0, float(self.W2)), focus_px=self._focus(self.W2, self.H2))
        a = painterly.render_painterly(rgb, 80, 70, 40, **kw)
        b = painterly.render_painterly(rgb, 80, 70, 40, **kw)
        np.testing.assert_array_equal(a, b)

    def test_noop_returns_the_input(self):
        rgb = _gray_from_L(_scene(64, 64))
        np.testing.assert_array_equal(painterly.render_painterly(rgb, 0, 0, 66), rgb)

    def test_coord_noise_depends_only_on_the_original_position(self):
        full = painterly.coord_noise(200, 300, 0.0, 0.0, 1.0, 17.0, 3, 600)
        part = painterly.coord_noise(100, 150, 120.0, 60.0, 1.0, 17.0, 3, 600)
        np.testing.assert_allclose(part, full[60:160, 120:270], atol=1.0e-5)
        zoomed = painterly.coord_noise(200, 300, 0.0, 0.0, 0.5, 17.0, 3, 600)   # 2 倍ズーム
        self.assertAlmostEqual(float(zoomed[0, 0]), float(full[0, 0]), places=5)
        self.assertAlmostEqual(float(zoomed[40, 60]), float(full[20, 30]), places=5)
        big = painterly.coord_noise(600, 800, 0.0, 0.0, 1.0, 17.0, 3, 600)
        self.assertAlmostEqual(float(big.mean()), 0.0, delta=0.15)
        self.assertAlmostEqual(float(big.std()), 1.0, delta=0.1)


class PainterlyEffectTest(unittest.TestCase):
    def _param(self, **kw):
        param = {'original_img_size': (W, H), 'painterly_abstraction': 100, 'painterly_brush': 100}
        param.update(kw)
        return param

    def _efconfig(self):
        efconfig = effects.EffectConfig()
        efconfig.mode = EffectMode.EXPORT
        efconfig.disp_info = (0, 0, W, H, 1.0)
        efconfig.get_ai_depth_map = None
        return efconfig

    def _img(self):
        return _gray_from_L(0.5 + _fine_pattern())

    def test_noop_when_abstraction_and_brush_are_zero(self):
        effect = effects.PainterlyEffect()
        self.assertIsNone(effect.make_diff(self._img(), self._param(painterly_abstraction=0, painterly_brush=0),
                                           self._efconfig()))
        self.assertIsNone(effect.make_diff(self._img(), {'original_img_size': (W, H)}, self._efconfig()))

    def test_noop_when_switch_is_off(self):
        diff = effects.PainterlyEffect().make_diff(self._img(), self._param(switch_painterly=False), self._efconfig())
        self.assertIsNone(diff)

    def test_works_and_matches_the_core_render(self):
        img = self._img()
        diff = effects.PainterlyEffect().make_diff(img, self._param(), self._efconfig())
        self.assertEqual(diff.shape, img.shape)
        expected = painterly.render_painterly(img, 100, 100, 66, coords=COORDS, focus_px=FOCUS)
        np.testing.assert_allclose(diff, expected, rtol=1.0e-5, atol=1.0e-6)

    def test_registered_after_unsharp_mask_and_before_the_last_lens_ghost(self):
        lv2_keys = list(effects.create_effects()[2].keys())
        self.assertIn('painterly', lv2_keys)
        self.assertGreater(lv2_keys.index('painterly'), lv2_keys.index('unsharp_mask'))
        self.assertLess(lv2_keys.index('painterly'), lv2_keys.index('lens_ghost'))
        self.assertEqual(lv2_keys[-1], 'lens_ghost')
        effect = effects.create_effects()[2]['painterly']
        self.assertGreater(len(effect.upstream_effects), 5)
        self.assertNotIn(effect, effect.upstream_effects)

    def test_switch_reset_target(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertEqual(targets["switch_painterly"], (2, "painterly", None))

    def test_default_params(self):
        d = effects.PainterlyEffect().get_param_dict({})
        self.assertEqual((d['painterly_abstraction'], d['painterly_brush'], d['painterly_roughness']), (0, 0, 66))


@perf
class PainterlySpeedTest(unittest.TestCase):
    """速度は計測して報告するだけ (失敗にはしない)。目標: プレビュー 0.3 秒・書き出し 10 秒。"""

    def _time(self, h, w, n=2):
        rng = np.random.default_rng(1)
        L = np.clip(0.5 + 0.1 * cv2.resize(rng.standard_normal((h // 8, w // 8)).astype(np.float32), (w, h)), 0, 1)
        rgb = _gray_from_L(L)
        kw = dict(coords=(0.0, 0.0, 1.0, float(w)), focus_px=(0.5 * w, 0.4 * h, 0.4 * min(w, h)))
        best = 1.0e9
        for _ in range(n):
            t = time.perf_counter()
            painterly.render_painterly(rgb, 100, 100, 66, **kw)
            best = min(best, time.perf_counter() - t)
        return best

    def test_report_timings(self):
        print(f"  preview 2000x1333: {self._time(1333, 2000):.2f} s (target 0.3 s)")
        print(f"  export  6000x4000: {self._time(4000, 6000, 1):.2f} s (target 10 s)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
