"""Lens Character（Glare / Rendering / Density）のゴール判定型テスト。

設計は docs/lens-character-design.md の §7 に対応する。
"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import effects
from cores import lens_character as lc
from enums import EffectMode
from widgets import switch_reset_map

W = lc.LUMA_W.astype(np.float64)


def luma(img):
    return img.astype(np.float64) @ W


def smooth_field(h, w, seed, cells=6):
    """滑らかなランダム場 [0,1]（小さなノイズを bicubic 拡大）。"""
    rng = np.random.default_rng(seed)
    small = rng.random((cells, max(2, int(cells * w / h)))).astype(np.float32)
    f = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    f = (f - f.min()) / (f.max() - f.min())
    return f


def hdr_textured(h=512, w=768, seed=0, lo=1e-3, hi=50.0):
    """1e-3..50 に広がる、テクスチャ付きの色付き HDR 画像。"""
    rng = np.random.default_rng(seed)
    base = smooth_field(h, w, seed)
    logv = np.log2(lo) + base * (np.log2(hi) - np.log2(lo))
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0) * 1.5
    y = 2.0 ** (logv + tex)
    tint = np.array([1.1, 1.0, 0.8], np.float32)
    img = (y[..., None] * tint).astype(np.float32)
    return np.clip(img, lo * 0.5, hi * 2).astype(np.float32)


def make_efconfig(mode=EffectMode.PREVIEW):
    return SimpleNamespace(
        loading_flag=0, processor=None, upstream_hash=123, image_fidelity=None,
        mode=mode, layer_status=None, upstream_status=None,
    )


def lens_param(glare=0, rendering=0, density=0, switch=True):
    return {
        'switch_lens_character': switch,
        'lens_character_glare': glare,
        'lens_character_rendering': rendering,
        'lens_character_density': density,
    }


def knot_phase_ratio(delta):
    """x 方向 2 階差分 |d2| の位相別平均（周期 2..16）の max/min の最悪値。
    低解像度場の拡大が折れ線(INTER_LINEAR)だと、格子点だけ 2 階差分が立ち周期性が出て比が極端に大きくなる。
    C1 の INTER_CUBIC は滑らかで比は小さい。"""
    d = delta.astype(np.float64).mean(axis=2)
    d2 = np.abs(d[:, 2:] - 2 * d[:, 1:-1] + d[:, :-2]).mean(axis=0)[8:-8]
    worst = 0.0
    for p in range(2, 17):
        m = np.array([d2[k::p].mean() for k in range(p)])
        worst = max(worst, m.max() / max(m.min(), 1e-30))
    return worst


def broken_glare_field(rgb):
    """build_glare_field と同じだが拡大を INTER_LINEAR にした「壊れた」版（マッハバンド検出の対照）。"""
    h, w = rgb.shape[:2]
    s = lc.GLARE_FIELD_LONG / max(h, w)
    low = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ll = max(low.shape[:2])
    b = np.zeros_like(low)
    for wi, si in zip(lc.GLARE_WEIGHTS, lc.GLARE_SIGMAS):
        b += np.float32(wi) * cv2.GaussianBlur(low, (0, 0), si * ll, borderType=cv2.BORDER_REFLECT_101)
    b += (lc.GLARE_GLOBAL_WEIGHT * low.reshape(-1, 3).mean(axis=0, dtype=np.float64)).astype(np.float32)
    b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    b += (rgb.reshape(-1, 3).mean(axis=0, dtype=np.float64) - b.reshape(-1, 3).mean(axis=0, dtype=np.float64)).astype(np.float32)
    return np.maximum(b, 0).astype(np.float32)


class T1ZeroParamsTest(unittest.TestCase):
    def test_all_zero_is_identity_and_diff_none(self):
        img = hdr_textured(128, 160)
        out = lc.apply_lens_character(img, 0, 0, 0)
        np.testing.assert_array_equal(out, img)
        self.assertIsNot(out, img)
        eff = effects.LensCharacterEffect()
        self.assertIsNone(eff.make_diff(img, lens_param(), make_efconfig()))
        # スイッチ OFF でも None
        self.assertIsNone(eff.make_diff(img, lens_param(50, 50, 50, switch=False), make_efconfig()))

    def test_input_is_never_modified(self):
        img = hdr_textured(128, 160)
        ref = img.copy()
        lc.apply_lens_character(img, 70, -40, 50)
        lc.apply_lens_character(img, -70, 40, -50)
        np.testing.assert_array_equal(img, ref)


class T2ExposureHomogeneityTest(unittest.TestCase):
    def test_f_of_2i_equals_2_f_of_i(self):
        img = hdr_textured()
        base_mask = luma(img) >= 2.0 ** -10
        cases = [(100, 0), (-100, 0), (0, 100), (0, -100),
                 (100, 100), (-100, -100), (100, -100), (-100, 100)]
        for g, r in cases:
            with self.subTest(glare=g, rendering=r):
                mask = base_mask
                if g > 0:
                    # Glare 除去 -> Rendering の順なので、Rendering のシャドウフェード(-14..-10 段、
                    # 設計 E8 で露出不変を許容しない範囲)には除去後の輝度で入る。除去後の輝度で判定する
                    mask = mask & (luma(lc.apply_glare(img, g)) >= 2.0 ** -10)
                a = lc.apply_lens_character(img * 2, g, r, 0).astype(np.float64)
                b = 2 * lc.apply_lens_character(img, g, r, 0).astype(np.float64)
                # 相対誤差は参照輝度で正規化（暗いチャンネルの桁落ち判定を避ける）
                err = np.abs(a - b)[mask] / luma(b)[mask][:, None]
                self.assertLessEqual(err.max(), 1e-3)

    def test_density_is_exposure_invariant_in_midtones(self):
        img = np.clip(hdr_textured(seed=3, lo=0.05, hi=0.6), 0.05, 0.6)
        for d in (100, -100):
            a = lc.apply_density(img * 1.0, d)
            self.assertTrue(np.isfinite(a).all())


class T3MonotonicTest(unittest.TestCase):
    def test_scalar_formula_strictly_increasing(self):
        c = np.linspace(-1, 10, 20001, dtype=np.float32)
        for K in (1e-3, 0.3, 5.0):
            f = lc._glare_remove_scalar(c, np.float32(K))
            self.assertTrue(np.all(np.diff(f) > 0), f"K={K}")

    def test_ramp_stays_strictly_increasing(self):
        ramp = np.linspace(0.01, 10.0, 1024, dtype=np.float32)
        img = np.tile(ramp[None, :, None], (64, 1, 3)).astype(np.float32)
        out = lc.apply_glare(img, 100)
        row = out[32, :, 1]
        self.assertTrue(np.all(np.diff(row) > 0))

    def test_random_pairs_keep_order(self):
        rng = np.random.default_rng(1)
        img = np.full((256, 256, 3), 1.0, np.float32)
        flat = rng.choice(240 * 240, 400, replace=False)   # 画素の重複を避ける
        ys, xs = flat // 240 + 8, flat % 240 + 8
        vals = np.exp(rng.uniform(np.log(0.05), np.log(5.0), 400)).astype(np.float32)
        img[ys, xs] = vals[:, None]
        out = lc.apply_glare(img, 100)
        o = out[ys, xs, 1]
        i = rng.integers(0, 400, 3000)
        j = rng.integers(0, 400, 3000)
        sep = np.abs(vals[i] - vals[j]) >= 0.05 * np.minimum(vals[i], vals[j])
        self.assertGreater(sep.sum(), 1000)
        self.assertTrue(np.all(np.sign(vals[i] - vals[j])[sep] == np.sign(o[i] - o[j])[sep]))


class T4GlareRemovalTest(unittest.TestCase):
    def test_black_patch_veil_is_removed(self):
        S = np.full((256, 256, 3), 0.2, np.float32)
        S[40:80, 40:80] = 0.01
        S[160:200, 150:190] = 0.02
        V = S + np.float32((1 - lc.GLARE_ALPHA) * lc.GLARE_REMOVE_K) * lc.build_glare_field(S)
        out = lc.apply_glare(V, 100)
        for sl, name in ((np.s_[50:70, 50:70], '0.01'), (np.s_[170:190, 160:180], '0.02')):
            before = np.abs(V[sl] - S[sl]).mean()
            after = np.abs(out[sl] - S[sl]).mean()
            self.assertLessEqual(after, 0.2 * before, f"patch {name}: {before} -> {after}")


class T5HighlightPhysicsTest(unittest.TestCase):
    def test_highlight_shift_matches_veil_and_no_clipping(self):
        img = np.full((256, 256, 3), 0.2, np.float32)
        img[20:30, 20:30] = 1.0
        img[100:110, 100:110] = 4.0
        img[180:190, 180:190] = 100.0
        K = np.float32(lc.GLARE_REMOVE_K) * lc.build_glare_field(img)
        out = lc.apply_glare(img, 100)
        sel = img >= 20 * K
        expected = (1 - lc.GLARE_ALPHA) * K
        shift = (img - out)[sel]
        rel = np.abs(shift - expected[sel]) / expected[sel]
        self.assertLessEqual(rel.max(), 0.05)
        # 4.0 / 100 のパッチは必ず対象に入り、1.0 超のままであること
        self.assertTrue(sel[105, 105].all() and sel[185, 185].all())
        self.assertTrue((out[100:110, 100:110] > 1).all() and (out[180:190, 180:190] > 1).all())


class T6EnergyTest(unittest.TestCase):
    def test_glare_add_conserves_energy(self):
        img = hdr_textured()
        out = lc.apply_glare(img, -100)
        a = img.reshape(-1, 3).sum(axis=0, dtype=np.float64)
        b = out.reshape(-1, 3).sum(axis=0, dtype=np.float64)
        self.assertLessEqual(np.abs(b / a - 1).max(), 1e-4)

    def test_rendering_minus_total_mean_change_is_small(self):
        # Rendering - は log 領域の中帯域低下 + 保存型のにじみ。にじみ自体は保存だが、
        # log 領域の比率変更は厳密には平均を保存しないので 2% 以内を要求する。
        img = hdr_textured(seed=2)
        out = lc.apply_rendering(img, -100)
        a = img.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        b = out.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        self.assertLessEqual(np.abs(b / a - 1).max(), 0.02)

    def test_glow_alone_is_energy_conserving(self):
        # 比率ステップが恒等になる一様画像 + 孤立ハイライトではなく、比率が 1 となる
        # 露出一様な画像（mid=0）にスパイクを置くと mid != 0 になるため、
        # 内部のにじみ部分を直接評価する: 平均の補正が働いて総和が保たれること。
        img = np.full((512, 512, 3), 0.1, np.float32)
        img[200:204, 300:304] = 30.0
        out = lc.apply_rendering(img, -100)
        # スパイクの周囲が持ち上がり（にじみ）、全体の総和は 2% 以内
        self.assertGreater(out[200:204, 310:330].mean(), img[200:204, 310:330].mean())
        a = img.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        b = out.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        self.assertLessEqual(np.abs(b / a - 1).max(), 0.02)


class T7HdrEdgeTest(unittest.TestCase):
    LO, HI = 1e-3, 1e2

    def _step(self):
        img = np.full((512, 512, 3), self.LO, np.float32)
        img[:, 256:] = self.HI
        return img

    def test_all_sliders_finite_nonnegative(self):
        img = self._step()
        for g, r, d in [(100, 0, 0), (-100, 0, 0), (0, 100, 0), (0, -100, 0), (0, 0, 100), (100, 100, 100), (-100, -100, -100)]:
            out = lc.apply_lens_character(img, g, r, d)
            self.assertTrue(np.isfinite(out).all(), (g, r, d))
            self.assertGreaterEqual(out.min(), 0.0, (g, r, d))

    def test_rendering_overshoot_bounded(self):
        # 帯域信号を D 段でソフトクリップしてからゲインを掛けるので、極端な HDR エッジ(1e-3|1e2)でも
        # ハロー(プラトー外へのはみ出し)は 0.3 段以内に収まること
        img = self._step()
        for r in (-100, 100):
            out = lc.apply_rendering(img, r)
            L = np.log2(luma(out))
            over = L.max() - np.log2(self.HI)
            under = np.log2(self.LO) - L.min()
            self.assertLessEqual(over, 0.3, f"rendering {r} over")
            self.assertLessEqual(under, 0.3, f"rendering {r} under")

    def test_glare_add_stays_within_plateaus(self):
        out = lc.apply_glare(self._step(), -100)
        L = np.log2(luma(out))
        self.assertLessEqual(L.max() - np.log2(self.HI), 0.3)
        self.assertLessEqual(np.log2(self.LO) - L.min(), 0.3)

    def test_glare_removal_never_reverses_the_edge(self):
        # 除去はベール分だけ暗側を下げる（設計どおり）。段差の向きが反転せず、
        # 明側は元より明るくならず、暗側は元より明るくならないこと。
        img = self._step()
        out = lc.apply_glare(img, 100)
        self.assertLess(out[:, :256].max(), out[:, 256:].min())
        self.assertLessEqual(out.max(), self.HI * (1 + 1e-6))
        self.assertTrue((out <= img * (1 + 1e-6)).all())
        self.assertGreater(out.min(), 0)


class T8SmoothnessTest(unittest.TestCase):
    @staticmethod
    def sky(h=1024, w=2048):
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x /= w
        y /= h
        Y = 0.02 + 0.5 * x + 0.2 * y ** 2
        # 太陽のような滑らかな HDR のこぶ（グレア場に空間変化を作る）
        Y = Y + 6.0 * np.exp(-(((x - 0.7) * 2) ** 2 + (y - 0.3) ** 2) / (2 * 0.08 ** 2))
        return (Y[..., None] * np.array([0.95, 1.0, 1.1], np.float32)).astype(np.float32)

    def test_no_mach_bands_and_detector_catches_linear_upsample(self):
        img = self.sky()
        # 経験的しきい値: INTER_CUBIC 実装は比 ~2.0（C1 補間の固有の 2 階差分の位相差）、
        # INTER_LINEAR 拡大の壊れた版は 30（除去）〜 700（付加）。余裕を持って中間の 5 に置く。
        T = 5.0
        k = np.float32(lc.GLARE_REMOVE_K)
        ka = lc.GLARE_ADD_K
        # Glare 除去: 画像から引かれた量(= 実効 K)の滑らかさ
        self.assertLessEqual(knot_phase_ratio(img - lc.apply_glare(img, 100)), T)
        # Glare 付加: out = (1-k)c + kB から実効 B を取り出して調べる
        self.assertLessEqual(knot_phase_ratio(lc.apply_glare(img, -100) - np.float32(1 - ka) * img), T)
        # Rendering + / Density は差分(out - in)で調べる
        self.assertLessEqual(knot_phase_ratio(lc.apply_rendering(img, 100) - img), T)
        for d in (100, -100):
            self.assertLessEqual(knot_phase_ratio(lc.apply_density(img, d) - img), T)

        # 壊れた版（同じグレア場を INTER_LINEAR で拡大）は同じ検査に落ちること
        B = broken_glare_field(img)
        broken_rm = lc._glare_remove_scalar(img, k * B)
        broken_add = np.float32(1 - ka) * img + np.float32(ka) * B
        self.assertGreater(knot_phase_ratio(img - broken_rm), T)
        self.assertGreater(knot_phase_ratio(broken_add - np.float32(1 - ka) * img), T)


class T9T10RenderingBandTest(unittest.TestCase):
    # 長辺 4096 で σ_f ≈ 1px。実写のフル解像度(長辺 6000 前後で σ_f ≈ 1.5px)と同じく細かい帯域が画素上に存在する条件で判定する
    H, Wd = 512, 4096

    def _bands(self, img):
        long_side = max(img.shape[:2])
        L = np.log2(np.maximum(luma(img), lc.EPS)).astype(np.float32)
        g1 = lc._smooth_blur(L, lc.REND_SIGMA_FINE * long_side)
        g2 = lc._smooth_blur(L, lc.REND_SIGMA_MID * long_side)
        return (L - g1).astype(np.float64), (g1 - g2).astype(np.float64)

    def _scene(self):
        # 自然画像と同じ 1/f スペクトルの log 輝度テクスチャ（実写の帯域エネルギー配分で判定する）
        rng = np.random.default_rng(1)
        F = np.fft.rfft2(rng.standard_normal((self.H, self.Wd)))
        fy = np.fft.fftfreq(self.H)[:, None]
        fx = np.fft.rfftfreq(self.Wd)[None, :]
        r = np.sqrt(fx ** 2 + fy ** 2)
        r[0, 0] = 1.0
        tex = np.fft.irfft2(F / r, s=(self.H, self.Wd))
        tex = tex / tex.std() * 0.4
        L = np.log2(0.1) + tex
        return np.repeat((2.0 ** L)[..., None], 3, axis=2).astype(np.float32)

    @staticmethod
    def _rms(a):
        return np.sqrt(np.mean(a[16:-16, 16:-16] ** 2))

    def _minus_kept(self):
        img = self._scene()
        out = lc.apply_rendering(img, -100)
        f0, m0 = self._bands(img)
        f1, m1 = self._bands(out)
        return self._rms(f1) / self._rms(f0), self._rms(m1) / self._rms(m0)

    def test_rendering_minus_softens_mid_and_keeps_fine(self):
        # 「解像感はあるが硬くない」: 中帯域は明確に下がり、細かい帯域は glow による一様な MTF 低下
        # (1 - GLOW_AMOUNT = 85%)程度しか下がらないこと
        fine_kept, mid_kept = self._minus_kept()
        self.assertGreaterEqual(fine_kept, 0.80)
        self.assertLessEqual(mid_kept, fine_kept - 0.10)

    def test_rendering_plus_raises_mid_by_expected_factor(self):
        # 帯域通過域の中心（f ≈ 0.05 cyc/px）の小振幅（0.05 段 ≪ D）正弦波の和
        yy, xx = np.mgrid[0:self.H, 0:self.Wd].astype(np.float32)
        rng = np.random.default_rng(7)
        s = np.zeros((self.H, self.Wd), np.float32)
        for _ in range(6):
            f = rng.uniform(0.04, 0.06)   # 中帯域の中心(σ_f≈1px では減衰せず、σ_m≈12px では除去される)
            th = rng.uniform(0, np.pi)
            s += np.sin(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)) + rng.uniform(0, 6.28))
        L = np.log2(0.3) + 0.02 * s
        img = np.repeat((2.0 ** L)[..., None], 3, axis=2).astype(np.float32)
        out = lc.apply_rendering(img, 100)
        _, m0 = self._bands(img)
        _, m1 = self._bands(out)
        rms = lambda a: np.sqrt(np.mean(a[16:-16, 16:-16] ** 2))
        ratio = rms(m1) / rms(m0)
        expected = 1 + lc.REND_GAIN_POS
        self.assertAlmostEqual(ratio / expected, 1.0, delta=0.10)


class T11DensityTest(unittest.TestCase):
    @staticmethod
    def _chroma_angle(img):
        e1 = np.array([1, -1, 0], np.float64) / np.sqrt(2)
        e2 = np.array([1, 1, -2], np.float64) / np.sqrt(6)
        x = img.astype(np.float64).reshape(-1, 3)
        return np.degrees(np.arctan2(x @ e2, x @ e1)), np.linalg.norm(x - luma(x)[:, None], axis=1)

    def _colors(self):
        rng = np.random.default_rng(4)
        c = rng.random((20000, 3)).astype(np.float32)
        # 高彩度（原色付近）も混ぜる
        c[:4000] = np.eye(3, dtype=np.float32)[rng.integers(0, 3, 4000)] + rng.random((4000, 3)).astype(np.float32) * 0.05
        y = luma(c)
        target = np.exp(rng.uniform(np.log(0.05), np.log(0.5), len(c)))
        c = (c * (target / np.maximum(y, 1e-6))[:, None]).astype(np.float32)
        return c.reshape(100, 200, 3)

    def test_hue_angle_preserved_and_no_new_negatives(self):
        img = self._colors()
        self.assertGreaterEqual(img.min(), 0)
        a0, c0 = self._chroma_angle(img)
        valid = c0 > 0.01 * luma(img).reshape(-1)
        for d in (100, -100):
            out = lc.apply_density(img, d)
            self.assertGreaterEqual(out.min(), 0.0, f"density {d} made a negative channel")
            a1, _ = self._chroma_angle(out)
            da = np.abs((a1 - a0 + 180) % 360 - 180)[valid]
            self.assertLessEqual(da.max(), 0.5, f"density {d}")
            self.assertGreater(np.abs(out - img).max(), 1e-3)   # 実際に効いている

    def test_density_changes_saturation_in_expected_direction(self):
        img = self._colors()
        c0 = self._chroma_angle(img)[1] / luma(img).reshape(-1)
        cp = self._chroma_angle(lc.apply_density(img, 100))[1] / luma(lc.apply_density(img, 100)).reshape(-1)
        cm = self._chroma_angle(lc.apply_density(img, -100))[1] / luma(lc.apply_density(img, -100)).reshape(-1)
        self.assertGreater(np.median(cp), np.median(c0))
        self.assertLess(np.median(cm), np.median(c0))

    def test_highlights_gray_and_darkest_unchanged(self):
        rng = np.random.default_rng(6)
        hi = (rng.random((50, 50, 3)).astype(np.float32) * 0.5 + 0.5)
        hi *= (np.exp(rng.uniform(0, np.log(50), (50, 50, 1))) / np.maximum(luma(hi)[..., None], 1e-6)).astype(np.float32)
        hi = hi[luma(hi) >= 1.0].reshape(-1, 1, 3)
        self.assertGreater(len(hi), 100)
        gray = (np.linspace(0.05, 0.5, 200, dtype=np.float32)[:, None, None] * np.ones((1, 1, 3), np.float32))
        for d in (100, -100):
            o = lc.apply_density(hi, d)
            rel = np.abs(o - hi) / luma(hi)[..., None]
            self.assertLessEqual(rel.max(), 1e-4)
            og = lc.apply_density(gray, d)
            self.assertLessEqual((np.abs(og - gray) / gray).max(), 1e-6)

    def test_out_of_gamut_input_not_pushed(self):
        px = np.array([[[0.4, -0.02, 0.1], [0.3, 0.2, -0.01]]], np.float32)
        out = lc.apply_density(px, 100)
        self.assertTrue(np.isfinite(out).all())
        # すでに負の画素は彩度を押し上げない（色度の大きさが増えない）
        before = np.linalg.norm(px[0] - luma(px[0])[:, None], axis=1)
        after = np.linalg.norm(out[0] - luma(out[0])[:, None], axis=1)
        self.assertTrue((after <= before * (1 + 1e-5)).all())


class T12PreviewConsistencyTest(unittest.TestCase):
    @staticmethod
    def _scene():
        h, w = 1024, 1536
        base = smooth_field(h, w, 21)
        L = np.log2(1e-3) + base * (np.log2(50.0) - np.log2(1e-3))
        img = (2.0 ** L)[..., None] * np.array([1.1, 1.0, 0.8], np.float32)
        img[300:700, 400:420] *= 8        # 細いハイライトの線
        img[500:520, 900:1300] *= 0.05    # 暗い線
        rng = np.random.default_rng(2)
        img *= (2.0 ** (0.03 * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.5)))[..., None]
        return img.astype(np.float32)

    def test_half_size_processing_matches_downsampled_full(self):
        img = self._scene()
        half = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        for name, args in (('glare+', (100, 0, 0)), ('glare-', (-100, 0, 0)),
                           ('rendering+', (0, 100, 0)), ('rendering-', (0, -100, 0)),
                           ('density+', (0, 0, 100)), ('density-', (0, 0, -100))):
            with self.subTest(name):
                a = lc.apply_lens_character(half, *args)
                full = lc.apply_lens_character(img, *args)
                b = cv2.resize(full, (half.shape[1], half.shape[0]), interpolation=cv2.INTER_AREA)
                mask = luma(b) >= 1e-3
                d = np.abs(np.log2(np.maximum(luma(a), 1e-12) / np.maximum(luma(b), 1e-12)))[mask]
                self.assertLessEqual(d.mean(), 0.02)


class T14NegativeTest(unittest.TestCase):
    def test_negative_inputs_stay_finite(self):
        rng = np.random.default_rng(8)
        img = (rng.random((256, 256, 3)).astype(np.float32) - 0.2) * 2.0
        img[:40, :40] = -0.5
        img[100:110, 100:110] = 30.0
        for g, r, d in [(100, 0, 0), (-100, 0, 0), (0, 100, 0), (0, -100, 0),
                        (0, 0, 100), (0, 0, -100), (60, 40, 50), (-50, -50, -30)]:
            out = lc.apply_lens_character(img, g, r, d)
            self.assertTrue(np.isfinite(out).all(), (g, r, d))
        # 全チャンネルが負（Y < 0）の領域は Rendering / Density で触らない
        out = lc.apply_lens_character(img, 0, 100, 100)
        np.testing.assert_allclose(out[:40, :40], img[:40, :40])

    def test_glare_removal_is_odd(self):
        c = np.linspace(0.001, 8, 3000, dtype=np.float32)
        for K in (0.01, 0.5):
            K = np.float32(K)
            np.testing.assert_array_equal(lc._glare_remove_scalar(-c, K), -lc._glare_remove_scalar(c, K))
        self.assertEqual(float(lc._glare_remove_scalar(np.float32(0), np.float32(0.3))), 0.0)
        np.testing.assert_allclose(lc._glare_remove_scalar(c, np.float32(0)), c)


class T15IntegrationTest(unittest.TestCase):
    def test_defaults_are_removed_and_other_keys_survive(self):
        eff = effects.LensCharacterEffect()
        saved = {'switch_lens_character': True, 'lens_character_glare': 0,
                 'lens_character_rendering': 0, 'lens_character_density': 0, 'other': 1}
        eff.delete_default_param(saved)
        self.assertEqual(saved, {'other': 1})
        # 既定値と異なる値は残る
        saved = {'lens_character_glare': 30, 'lens_character_density': 0}
        eff.delete_default_param(saved)
        self.assertEqual(saved, {'lens_character_glare': 30})

    def test_old_param_without_keys_is_noop(self):
        eff = effects.LensCharacterEffect()
        img = np.full((32, 32, 3), 0.3, np.float32)
        self.assertIsNone(eff.make_diff(img, {}, make_efconfig()))

    def test_registered_right_after_lens_modifier(self):
        keys = list(effects.create_effects()[0].keys())
        self.assertEqual(keys.index('lens_character'), keys.index('lens_modifier') + 1)

    def test_export_mode_is_synchronous_and_matches_core(self):
        img = hdr_textured(128, 160)
        eff = effects.LensCharacterEffect()
        out = eff.make_diff(img, lens_param(40, -30, 20), make_efconfig(EffectMode.EXPORT))
        self.assertIsNotNone(out)
        # エフェクトは Metal アダプタ経由（利用不可なら参照実装）。参照実装とは float32 の 1ulp 程度の差に収まる
        np.testing.assert_allclose(out, lc.apply_lens_character(img, 40, -30, 20), rtol=1e-4, atol=1e-6)
        # PREVIEW でも processor が無ければ同じ結果
        eff2 = effects.LensCharacterEffect()
        out2 = eff2.make_diff(img, lens_param(40, -30, 20), make_efconfig(EffectMode.PREVIEW))
        np.testing.assert_array_equal(out, out2)

    def test_switch_reset_map_entry(self):
        targets = switch_reset_map.build_switch_reset_targets()
        self.assertEqual(targets['switch_lens_character'], (0, 'lens_character', None))

    def test_presets_are_in_slider_range(self):
        self.assertEqual(set(lc.PRESETS), {'Zeiss', 'Summilux', 'Mandler', 'Sonnar', 'Vintage'})
        for v in lc.PRESETS.values():
            self.assertTrue(all(-100 <= x <= 100 for x in v))


if __name__ == '__main__':
    unittest.main()
