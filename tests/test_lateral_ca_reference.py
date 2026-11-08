"""倍率色収差の新しい推定 (effect_backends/lateral_ca_reference.py) の合格条件テスト。

設計書 docs/chroma-correction-v2-design.md §5 の合成画像のテスト。
- 色収差の無い画像 (色の付いた物の輪郭・平坦な部分・ノイズ) で、推定したずれが全面で 0.05px 未満 (失敗して 0 を返すのも可)
- 既知の放射方向の色収差 (光学中心のずれ込み、R と B で逆符号) を入れた画像で、推定の誤差が 0.05px 未満
- 効果の小さい (端で ~0.05px の) 色収差は補正せず (skipped)、ずれは厳密に 0
- 模様の無い画像では失敗し、ずれは厳密に 0
- 補正は 1.0 を超える値を保ち (HDR)、G はビット単位で変わらない
- LateralCaField 形式の辞書が、画素ごとのずれと同じ値を返す
"""
import os
import sys
import time
import unittest

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from effect_backends import lateral_ca_reference as lca

H, W = 1500, 2250


def _noise(rng, h, w, sigma):
    n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    return n / n.std()


def make_scene(seed=0, h=H, w=W):
    """模様のあるカメラ RGB のシーン (CA なし)。

    明暗の模様 (細かい・中くらい・大きい) に、チャネルごとに違う色の面を掛ける。
    赤い図形 (緑の背景に)、青いパッチ、マゼンタの花を置く。右下 1/4 は模様の無い平坦な面。ノイズ入り。
    """
    rng = np.random.default_rng(seed)
    lum = np.exp(0.35 * _noise(rng, h, w, 1.6) + 0.35 * _noise(rng, h, w, 5.0) + 0.3 * _noise(rng, h, w, 20.0))
    lum = lum.astype(np.float32) * 0.3

    colour = np.empty((h, w, 3), np.float32)
    colour[:] = (0.25, 0.85, 0.3)                         # 緑の背景
    shapes = np.zeros((h, w, 3), np.float32)               # 図形の色 (alpha を最後のチャネル相当で別に持つ)
    alpha = np.zeros((h, w), np.float32)
    for _ in range(60):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        ax, ay = int(rng.integers(15, 70)), int(rng.integers(15, 70))
        kind = int(rng.integers(0, 3))
        col = [(0.95, 0.12, 0.08), (0.1, 0.15, 0.95), (0.9, 0.1, 0.8)][kind]   # 赤 / 青 / マゼンタ
        pad = 12                                           # ぼかしぶんの余白。図形のまわりの小さな領域だけで処理する
        x0, y0 = max(cx - ax - pad, 0), max(cy - ay - pad, 0)
        x1, y1 = min(cx + ax + pad, w), min(cy + ay + pad, h)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        if kind == 1:
            cv2.rectangle(m, (cx - ax - x0, cy - ay - y0), (cx + ax - x0, cy + ay - y0), 1, -1)
        else:
            cv2.ellipse(m, (cx - x0, cy - y0), (ax, ay), float(rng.integers(0, 180)), 0, 360, 1, -1)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)    # 全チャネル共通の輪郭のなまり
        sl = (slice(y0, y1), slice(x0, x1))
        shapes[sl] = shapes[sl] * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None]
        alpha[sl] = np.maximum(alpha[sl], m)
    colour = colour * (1 - alpha[..., None]) + shapes * alpha[..., None]

    img = lum[..., None] * colour
    flat = np.zeros((h, w), bool)
    flat[h // 2:, w // 2:] = True                           # 右下 1/4 は平坦
    img[flat] = np.array([0.1, 0.12, 0.08], np.float32) * 1.0
    img = cv2.GaussianBlur(img, (0, 0), 0.7)                # レンズ・デモザイクのなまり
    flat_soft = cv2.GaussianBlur(flat.astype(np.float32), (0, 0), 2.0) > 0.99
    img = np.where(flat_soft[..., None], np.array([0.1, 0.12, 0.08], np.float32), img)
    img = img + rng.standard_normal(img.shape).astype(np.float32) * (0.004 + 0.01 * np.sqrt(np.maximum(img, 0)))
    return np.maximum(img, 1e-4).astype(np.float32)


def true_shift(coef, centre, xs, ys, w, h):
    """既知の CA の形 (テスト側の独立した書き方)。s = a1 rn + a3 rn^3 を中心 (w/2 + cx, h/2 + cy) から放射方向に。"""
    hd = np.hypot(w / 2, h / 2)
    px, py = xs - (w / 2 + centre[0]), ys - (h / 2 + centre[1])
    r = np.hypot(px, py)
    rn = r / hd
    s = coef[0] * rn + coef[1] * rn ** 3
    u = np.maximum(r, 1e-9)
    return s * px / u, s * py / u


def add_ca(img, coef_r, coef_b, centre, translate=((0.0, 0.0), (0.0, 0.0))):
    """R・B を既知の CA (+ 平行移動 translate) で動かす。観測の R(q) = 元の R(q - e(q))。e は q での関数なので、推定する d = e の2次の誤差だけ違う (~0.003px)。"""
    h, w = img.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    out = img.copy()
    truth = []
    for ch, coef, t in ((0, coef_r, translate[0]), (2, coef_b, translate[1])):
        ex, ey = true_shift(coef, centre, xs, ys, w, h)
        ex, ey = ex + t[0], ey + t[1]
        out[..., ch] = cv2.remap(img[..., ch], (xs - 0.5 - ex).astype(np.float32), (ys - 0.5 - ey).astype(np.float32),
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        truth += [ex, ey]
    return out, truth


def estimate(img, valid=None):
    t = time.time()
    cells = lca.estimate_cells(img, valid)
    model = lca.fit_model(cells, img.shape[1], img.shape[0])
    return model, cells, time.time() - t


class TestLateralCaReference(unittest.TestCase):
    def test_no_ca_gives_no_false_shift(self):
        """色収差の無い、色の濃い被写体・平坦部・ノイズのある画像で、ずれが全面 0.05px 未満。"""
        for seed in (1, 2):
            img = make_scene(seed)
            model, _, sec = estimate(img)
            dense = lca.dense_shift(model, W, H)
            worst = max(float(np.abs(d).max()) for d in dense)
            print(f"[no CA seed {seed}] status={model.status} cells={model.n_cells} max|shift|={worst:.4f}px ({sec:.1f}s)")
            self.assertLess(worst, 0.05, f"seed {seed}: 色収差が無いのに {worst:.3f}px の補正を作る ({model.status})")
            # 効果が小さいので補正しない (skipped) のが期待。万一 ok でも、上のずれの小ささは守られている
            self.assertTrue(model.status.startswith("skipped") or model.ok, model.status)

    def _check_known(self, name, cr, cb, centre, translate, limit):
        base = make_scene(3)
        img, truth = add_ca(base, cr, cb, centre, translate)
        model, _, sec = estimate(img)
        self.assertTrue(model.ok, f"{name}: {model.status}")
        dense = lca.dense_shift(model, W, H)
        hd = np.hypot(W / 2, H / 2)
        ys, xs = np.mgrid[0:H, 0:W]
        inside = np.hypot(xs + 0.5 - W / 2, ys + 0.5 - H / 2) < 0.95 * hd
        errs = [float(np.abs(est - t)[inside].max()) for est, t in zip(dense, truth)]
        print(f"[known CA: {name}] cells={model.n_cells} edge R/B={model.edge_shift[0]:+.2f}/{model.edge_shift[1]:+.2f} "
              f"t R=({model.shift_r[0]:+.3f},{model.shift_r[1]:+.3f}) B=({model.shift_b[0]:+.3f},{model.shift_b[1]:+.3f}) "
              f"max err (dxr,dyr,dxb,dyb)={', '.join(f'{e:.3f}' for e in errs)} ({sec:.1f}s)")
        self.assertLess(max(errs), limit, f"{name}: 誤差 {max(errs):.3f}px")

    def test_known_ca_is_recovered(self):
        """画像中心まわりの放射方向の CA (R と B で逆符号) + チャネルごとの平行移動: 95% の半径の内側の誤差が 0.05px 未満。"""
        self._check_known("radial + translation", (-0.8, -0.5), (0.5, 0.9), (0.0, 0.0),
                          ((0.15, -0.10), (-0.08, 0.12)), 0.05)
        self._check_known("small radial", (-0.1, -0.3), (0.15, 0.25), (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0)), 0.05)

    def test_off_centre_ca_is_close(self):
        """光学中心が約 2% ずれた CA でも、誤差が 0.1px 未満 (中心を動かさない代わりに、平行移動と局所補正が受け持つ)。"""
        self._check_known("optical centre +2%", (-0.8, -0.5), (0.5, 0.9),
                          (0.02 * 1352 * 0.8, -0.02 * 1352 * 0.6), ((0.0, 0.0), (0.0, 0.0)), 0.1)

    def test_tiny_ca_is_skipped(self):
        """端で ~0.05px の本物の色収差: 補正しても効果が小さいので skipped、ずれは厳密に 0。"""
        img, _ = add_ca(make_scene(7), (0.03, 0.02), (-0.03, -0.02), (0.0, 0.0))
        model, _, _ = estimate(img)
        print(f"[tiny CA] status={model.status}")
        self.assertTrue(model.status.startswith("skipped"), model.status)
        for d in lca.dense_shift(model, W, H):
            self.assertTrue(np.all(d == 0.0))
        self.assertTrue(np.array_equal(lca.apply(img, model), img))

    def test_flat_image_fails_and_gives_zero(self):
        """模様の無い画像: 失敗扱いで、ずれは厳密に 0。"""
        img = np.full((H, W, 3), (0.2, 0.3, 0.25), np.float32)
        model, _, _ = estimate(img)
        self.assertFalse(model.ok)
        self.assertTrue(model.status.startswith("failed"))
        for d in lca.dense_shift(model, W, H):
            self.assertTrue(np.all(d == 0.0))

    def test_apply_keeps_hdr_and_green(self):
        """補正は 1.0 を超える値を保ち、G は 1 ビットも変えない。"""
        base = make_scene(4)
        base[300:340, 500:900] *= 12.0                      # 1.0 を大きく超える明るい帯
        img, _ = add_ca(base, (-0.8, -0.5), (0.5, 0.9), (20.0, -10.0))
        model, _, _ = estimate(img)
        self.assertTrue(model.ok, model.status)
        out = lca.apply(img, model)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.array_equal(out[..., 1], img[..., 1]))
        self.assertGreater(float(out[..., 0].max()), 2.0)
        self.assertGreater(float(out[..., 2].max()), 2.0)
        self.assertFalse(np.array_equal(out[..., 0], img[..., 0]))   # 実際に動かしている

    def test_apply_fixes_the_misalignment(self):
        """CA を入れた画像を補正して測り直すと、外側のずれが入れる前と同じくらいまで小さくなる。"""
        base = make_scene(5)
        img, _ = add_ca(base, (-0.8, -0.5), (0.5, 0.9), (20.0, -10.0))
        model, _, _ = estimate(img)
        before = lca.residual_misalignment(lca.estimate_cells(img), W, H)
        after = lca.residual_misalignment(lca.estimate_cells(lca.apply(img, model)), W, H)
        print(f"[misalignment outer R/B] before {before[0]:.2f}/{before[1]:.2f}  after {after[0]:.2f}/{after[1]:.2f}")
        self.assertGreater(min(before), 0.5)
        self.assertLess(max(after), 0.1)

    def test_lateral_ca_field_matches_dense_shift(self):
        """LateralCaField 形式の辞書の値が、セル中心での画素ごとのずれと一致する。"""
        base = make_scene(6)
        img, _ = add_ca(base, (-0.8, -0.5), (0.5, 0.9), (20.0, -10.0))
        model, _, _ = estimate(img)
        mw, mh = 24, 16
        f = lca.to_lateral_ca_field(model, W, H, mw, mh)
        self.assertEqual(f["dx_r"].shape, (mh, mw))
        self.assertEqual(f["dx_r"].dtype, np.float32)
        dense = lca.dense_shift(model, W, H)
        # セル中心 ((i+0.5) W/mw, (j+0.5) H/mh) に最も近い画素のずれと、1 画素ぶんの傾き程度でしか違わない
        for key, d in zip(("dx_r", "dy_r", "dx_b", "dy_b"), dense):
            for j in (0, mh // 2, mh - 1):
                for i in (0, mw // 2, mw - 1):
                    px, py = int((i + 0.5) * W / mw), int((j + 0.5) * H / mh)
                    self.assertAlmostEqual(float(f[key][j, i]), float(d[py, px]), delta=0.01, msg=f"{key} ({i},{j})")


if __name__ == "__main__":
    unittest.main()
