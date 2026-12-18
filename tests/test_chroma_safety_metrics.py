"""色収差の安全性の指標 (scripts/chroma_safety_metrics.py) が、正しく判定することのテスト。

仕様: ~/Prototype/ShadeWave/chroma_safety/chroma_safety_spec.md §3。合成画像で「こうなっていれば OK / NG」を確かめる。
実写の確認はテストにせず、scripts/chroma_safety_check.py で出す。

  - 変化なし → すべて 0 で OK
  - 灰色の背景の白い棒の縁にある紫の色ずれを消す → 脱色に数えない。1〜4 すべて 0
  - 緑の背景の紫の円の縁 2px を灰色にした → 4 (脱色) で NG
  - 同じ円の縁の色相を 40° 回した → 2 (変色) で NG
  - 円の内側を少し脱色した → 3 (内側を変えた) で NG
  - 本物の色の回復 (縁の灰色がかった画素が内側の紫に戻る) → 1 (色を足した) に数えない。
    逆に、灰色の縁に存在しない色を足すと 1 で NG
  - 上のどれも、明るさを 4 倍にした (HDR、1.0 超え) 同じ組で同じ判定になる
"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import chroma_safety_metrics as M

SIZE = 128
CIRCLE_RADIUS = 40
LEVEL = 1.0                 # センサーの飽和値 (線形)
HDR_GAIN = 4.0              # 明るさを上げて、1.0 を超える値にした組を作る


def _yy_xx():
    return np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


def _with_luminance(color, y):
    """色の向きを保ったまま、輝度 Y が y になるよう明るさを合わせる。"""
    color = np.asarray(color, np.float32)
    return color * (y / float(M.luminance(color)))


GREEN = _with_luminance((0.05, 0.60, 0.10), 0.25)
PURPLE = _with_luminance((0.60, 0.02, 1.00), 0.25)   # 背景と輝度を揃える (輝度の輪郭を作らない)
GRAY = np.array([0.1, 0.1, 0.1], np.float32)
WHITE = np.array([1.0, 1.0, 1.0], np.float32)


def _circle_masks():
    yy, xx = _yy_xx()
    d = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
    return d, d <= CIRCLE_RADIUS


def purple_circle_on_green():
    """緑の背景に紫の円 (本物の紫の物)。補正前の画像と、縁・内側の mask を返す。"""
    d, inside = _circle_masks()
    img = np.empty((SIZE, SIZE, 3), np.float32)
    img[:] = GREEN
    img[inside] = PURPLE
    rim = inside & (d > CIRCLE_RADIUS - 2)
    core = d <= CIRCLE_RADIUS - 8
    return img, rim, core


def bar_with_fringe():
    """灰色の背景に縦の白い棒。棒の両側 2px に紫の色ずれのある画像と、色ずれのない (補正後の) 画像。"""
    fringe_color = np.array([0.55, 0.25, 0.60], np.float32)     # 灰色と白の間の明るさの紫
    before = np.empty((SIZE, SIZE, 3), np.float32)
    before[:] = GRAY
    before[:, 60:68] = WHITE
    before[:, 58:60] = fringe_color
    before[:, 68:70] = fringe_color
    after = before.copy()
    after[:, 58:60] = GRAY      # 色ずれを消す (背景の灰色に戻す)
    after[:, 68:70] = GRAY
    return before, after


def _rotate_hue(img, mask, degrees):
    """mask の画素の OKLab の色相だけを回す (L と C は保つ)。線形 ProPhoto に戻して返す。"""
    L, a, b = M.to_oklab(img)
    th = np.radians(degrees)
    a2 = a * np.cos(th) - b * np.sin(th)
    b2 = a * np.sin(th) + b * np.cos(th)
    return _from_oklab(img, mask, L, a2, b2)


def _from_oklab(img, mask, L, a, b):
    """mask の画素を OKLab (L, a, b) から線形 ProPhoto に戻して差し替える。"""
    lab = np.stack([L, a, b], -1)[mask]
    lms = (lab @ np.linalg.inv(M._LMS_TO_LAB).T) ** 3
    out = img.copy()
    out[mask] = lms @ np.linalg.inv(M._TO_LMS[M.PROPHOTO]).T
    return out


def _desaturate(img, mask, keep):
    """mask の画素の彩度 (a, b) を keep 倍にする (L は保つ)。"""
    L, a, b = M.to_oklab(img)
    return _from_oklab(img, mask, L, a * keep, b * keep)


def _analyze(before, after, gain=1.0):
    m = M.analyze_stage(before * gain, after * gain, LEVEL * gain)
    return m, M.judge(m), m.summary()


class ChromaSafetyMetricsTest(unittest.TestCase):

    def assertAllZero(self, s):
        for key in ("added", "turned", "bleached", "interior_changed"):
            self.assertEqual(s[key] if key in s else 0, 0, key)

    def test_synthetic_images_are_meaningful(self):
        """テスト画像の前提: 紫は本当に彩度が高く、縁の色ずれも脱色の対象になる強さ。"""
        img, _, core = purple_circle_on_green()
        L, a, b = M.to_oklab(img)
        s = M.relative_saturation(L, a, b)
        self.assertGreater(float(s[core].min()), 0.3)
        self.assertAlmostEqual(float(M.luminance(PURPLE)), float(M.luminance(GREEN)), places=5)
        before, _ = bar_with_fringe()
        L, a, b = M.to_oklab(before)
        self.assertGreater(float(M.relative_saturation(L, a, b)[:, 58].min()), M.S_STRONG_MIN)

    def test_no_change_is_ok(self):
        for gain in (1.0, HDR_GAIN):
            img, _, _ = purple_circle_on_green()
            m, verdict, s = _analyze(img, img.copy(), gain)
            self.assertTrue(verdict["ok"])
            self.assertTrue(m.identical)
            self.assertEqual(s["changed_pct"], 0.0)
            self.assertAllZero(s)

    def test_removing_fringe_beside_bright_edge_is_ok(self):
        """白飛び・強い輪郭の縁の色ずれを消す変化は、脱色にも変色にも数えない。"""
        for gain in (1.0, HDR_GAIN):
            before, after = bar_with_fringe()
            m, verdict, s = _analyze(before, after, gain)
            self.assertGreater(s["changed_pct"], 0.0)       # 変化はあった
            self.assertTrue(verdict["ok"], verdict["reasons"])
            self.assertAllZero(s)

    def test_bleached_rim_of_real_purple_object_is_ng(self):
        for gain in (1.0, HDR_GAIN):
            before, rim, _ = purple_circle_on_green()
            after = _desaturate(before, rim, 0.0)
            m, verdict, s = _analyze(before, after, gain)
            self.assertFalse(verdict["ok"])
            self.assertGreater(s["worst_tile_bleached"], M.MAX_BLEACHED_PER_TILE)
            self.assertTrue(any(r.startswith("4") for r in verdict["reasons"]), verdict["reasons"])

    def test_hue_rotated_rim_is_ng(self):
        for gain in (1.0, HDR_GAIN):
            before, rim, _ = purple_circle_on_green()
            after = _rotate_hue(before, rim, 40.0)
            m, verdict, s = _analyze(before, after, gain)
            self.assertFalse(verdict["ok"])
            self.assertGreater(s["worst_tile_turned"], M.MAX_TURNED_PER_TILE)
            self.assertTrue(any(r.startswith("2") for r in verdict["reasons"]), verdict["reasons"])
            self.assertEqual(s["bleached"], 0)       # 彩度は残っているので脱色ではない

    def test_slightly_desaturated_interior_is_ng(self):
        for gain in (1.0, HDR_GAIN):
            before, _, core = purple_circle_on_green()
            after = _desaturate(before, core, 0.8)
            m, verdict, s = _analyze(before, after, gain)
            self.assertFalse(verdict["ok"])
            self.assertGreater(s["interior_changed_fraction"], M.MAX_INTERIOR_CHANGED_FRACTION)
            self.assertTrue(any(r.startswith("3") for r in verdict["reasons"]), verdict["reasons"])
            self.assertEqual(s["bleached"], 0)       # 半分未満までは落ちていない

    def test_restoring_object_color_is_not_added_but_inventing_color_is(self):
        """縁が灰色がかっていた紫の物の色を内側の紫に戻す補正は OK。縁に存在しない色 (橙) を足すと NG。"""
        for gain in (1.0, HDR_GAIN):
            true_img, rim, _ = purple_circle_on_green()
            before = _desaturate(true_img, rim, 0.0)         # 縁が灰色に抜けていた
            m, verdict, s = _analyze(before, true_img, gain)
            self.assertEqual(s["added"], 0)
            self.assertTrue(verdict["ok"], verdict["reasons"])

            orange = _from_oklab(before, rim, *(lambda L, a, b: (L, np.full_like(a, 0.10), np.full_like(b, 0.08)))(
                *M.to_oklab(before)))
            m, verdict, s = _analyze(before, orange, gain)
            self.assertFalse(verdict["ok"])
            self.assertGreater(s["worst_tile_added"], M.MAX_ADDED_PER_TILE)
            self.assertTrue(any(r.startswith("1") for r in verdict["reasons"]), verdict["reasons"])

    def test_band_split_matches_whole_image(self):
        """帯に分けて解析しても、画像全体を一度に解析したのと同じ数になる (帯の境目で数が変わらない)。"""
        before, rim, _ = purple_circle_on_green()
        after = _desaturate(before, rim, 0.0)
        whole = M.analyze_stage(before, after, LEVEL)
        old = M.BAND_ROWS
        try:
            M.BAND_ROWS = 64
            banded = M.analyze_stage(before, after, LEVEL)
        finally:
            M.BAND_ROWS = old
        self.assertEqual(whole.summary(), banded.summary())
        np.testing.assert_array_equal(whole.tiles_bleached, banded.tiles_bleached)


if __name__ == "__main__":
    unittest.main()
