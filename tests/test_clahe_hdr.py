"""CLAHE (HDR 対応・輝度のみ・露出中立) のゴールテスト。"""
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import numpy as np

try:
    import effects
    from effects import EffectConfig, EffectMode
except Exception as exc:  # pragma: no cover
    raise unittest.SkipTest(f"deps unavailable: {exc}")

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _luma(x):
    return x @ LUMA


def _run(img, ci, scale=1.0, mode=EffectMode.EXPORT):
    e = effects.CLAHEEffect()
    cfg = EffectConfig()
    cfg.mode = mode
    cfg.disp_info = (0, 0, img.shape[1], img.shape[0], scale)
    param = {'switch_precence': True, 'clahe': ci}
    out = e.make_diff(img.astype(np.float32), param, cfg)
    return img if out is None else out


def _textured(h=256, w=384, seed=0):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.0) * 8
    base = np.where(np.arange(w)[None, :] < w // 2, 0.18, 4.0).astype(np.float32)
    y = base * np.exp2(n)
    col = np.array([1.0, 0.8, 0.6], np.float32)
    return (y[..., None] * col).astype(np.float32)


def _gray_ramp():
    v = np.exp2(np.linspace(-14, 5, 768)).astype(np.float32)
    return np.repeat(v[None, :, None], 768, 0).repeat(3, 2).copy()


def _chart():
    import colorsys
    rows = []
    for ev in np.arange(-6, 4.01, 0.5):
        rows.append([np.array(colorsys.hsv_to_rgb(h, 0.8, 1.0)) * 2.0 ** ev * 0.18
                     for h in np.linspace(0, 1, 64, endpoint=False)])
    return np.array(rows, np.float32).repeat(8, 0).repeat(4, 1)


def _hue(x):
    a = x[..., 0] - 0.5 * (x[..., 1] + x[..., 2])
    b = np.sqrt(3) / 2 * (x[..., 1] - x[..., 2])
    return np.degrees(np.arctan2(b, a))


def _hp_std(img):
    ly = np.log2(np.maximum(_luma(img), 1e-6))
    return float(np.std(ly - cv2.GaussianBlur(ly, (0, 0), 4)))


class ClaheHdrTest(unittest.TestCase):
    def images(self):
        return {'ramp': _gray_ramp(), 'tex': _textured(), 'chart': _chart()}

    def test_exposure_neutral(self):
        for name, img in self.images().items():
            for ci in (5, 30, 100):
                out = _run(img, ci)
                # 全体のメディアン輝度
                ly0 = np.median(np.log2(np.maximum(_luma(img), 1e-6)))
                ly1 = np.median(np.log2(np.maximum(_luma(out), 1e-6)))
                self.assertLess(abs(float(ly1 - ly0)), 0.05, (name, ci))

    def test_hue_preserved_and_finite(self):
        for name, img in self.images().items():
            for ci in (5, 30, 100):
                out = _run(img, ci)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(float(out.min()), float(min(img.min(), 0)) - 1e-6)
                m = (_luma(img) > 0.01) & (np.hypot(img[..., 0] - img[..., 1], img[..., 1] - img[..., 2]) > 1e-3)
                dh = np.abs((_hue(out) - _hue(img) + 180) % 360 - 180)[m]
                if dh.size:
                    self.assertLess(float(np.percentile(dh, 99)), 0.5, (name, ci))

    def test_gray_ramp_monotone(self):
        img = _gray_ramp()
        for ci in (5, 30, 100):
            y = _luma(_run(img, ci))[0]
            self.assertTrue(np.all(np.diff(y) >= -1e-6 * y[1:]), ci)

    def test_local_contrast_increases(self):
        img = _textured()
        out = _run(img, 50)
        self.assertGreater(_hp_std(out), _hp_std(img))

    def test_preview_matches_export(self):
        rng = np.random.default_rng(3)
        n = cv2.GaussianBlur(rng.normal(0, 1, (2048, 3072)).astype(np.float32), (0, 0), 6.0) * 10
        y = 0.18 * np.exp2(n + np.linspace(-1.5, 1.5, 3072, dtype=np.float32)[None, :])
        full = (y[..., None] * np.array([1, 0.9, 0.7], np.float32)).astype(np.float32)
        small = cv2.resize(full, (768, 512), interpolation=cv2.INTER_AREA)
        stats = effects._clahe_luma_stats(full)
        for ci in (30, 100):
            a = _run_with_stats(full, ci, stats)
            b = _run_with_stats(small, ci, stats)
            a_s = cv2.resize(a, (768, 512), interpolation=cv2.INTER_AREA)
            dev = np.abs(np.log2(_luma(a_s)) - np.log2(_luma(b)))
            self.assertLess(float(dev.mean()), 0.1, ci)

    def test_flat_image_unchanged(self):
        img = np.full((64, 64, 3), 0.3, np.float32)
        np.testing.assert_array_equal(_run(img, 50), img)

    def test_stats_stable_while_zoomed(self):
        # ズーム中は可視領域から推定し直さない (全体表示で作った推定を使い続ける)。
        e = effects.CLAHEEffect()
        full = _textured(seed=1)
        cfg = EffectConfig(); cfg.mode = EffectMode.PREVIEW; cfg.file_path = 'a'
        cfg.disp_info = (0, 0, 384, 256, 1.0)
        param = {'switch_precence': True, 'clahe': 50}
        e.make_diff(full, param, cfg)
        v0 = e._stats_estimate.value
        cfg.is_zoomed = True
        e.make_diff(full[:64, :64] * 3, param, cfg)
        self.assertEqual(e._stats_estimate.value, v0)


def _run_with_stats(img, ci, stats):
    e = effects.CLAHEEffect()
    cfg = EffectConfig()
    cfg.mode = EffectMode.EXPORT
    cfg.disp_info = (0, 0, img.shape[1], img.shape[0], 1.0)
    cfg.stable_upstream_hash = 0
    param = {'switch_precence': True, 'clahe': ci}
    key = effects._make_upstream_estimate_key(cfg, param, e.upstream_effects)
    e._stats_estimate.resolve(key, True, lambda: stats, source=None)
    return e.make_diff(img, param, cfg)


if __name__ == '__main__':
    unittest.main()
