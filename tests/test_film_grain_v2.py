import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cores import core
from effect_backends import film_grain_adapter

try:
    from effect_backends import _film_grain_cpu
except Exception:  # pragma: no cover - depends on local build state.
    _film_grain_cpu = None

try:
    from effect_backends import _film_grain_metal
    if not _film_grain_metal.metal_available():
        _film_grain_metal = None
except Exception:  # pragma: no cover - depends on local build state.
    _film_grain_metal = None


class FilmGrainV2Test(unittest.TestCase):
    def test_backend_status_is_reported(self):
        status = film_grain_adapter.backend_status()

        self.assertEqual(status.effect, "film_grain")
        self.assertIn(
            status.backend,
            {
                "effect_backends._film_grain_metal",
                "effect_backends._film_grain_cpu",
                "effect_backends.film_grain_reference",
            },
        )

    def test_metal_backend_matches_cpu_when_available(self):
        if _film_grain_cpu is None or _film_grain_metal is None:
            self.skipTest("film grain cpu/metal backends are not both available")

        image = np.random.default_rng(41).random((48, 56, 3), dtype=np.float32) * 1.4
        for params in (
            {"amount": 50.0},
            {"amount": 80.0, "grain_size": 0.5, "roughness": 90.0, "color": 0.0, "seed": 7},
            {"amount": 30.0, "grain_size": 4.0, "shadow": 90.0, "highlight": 80.0, "color": 60.0, "seed": 123},
        ):
            expected = _film_grain_cpu.apply_film_grain(image, **params)
            actual = _film_grain_metal.apply_film_grain(image, **params)
            np.testing.assert_allclose(actual, expected, rtol=1.0e-4, atol=1.0e-5)

    def test_amount_zero_is_noop(self):
        image = np.full((24, 32, 3), 0.5, dtype=np.float32)

        result = film_grain_adapter.apply_film_grain(image, amount=0)

        np.testing.assert_array_equal(result, image)

    def test_same_seed_is_deterministic(self):
        image = np.linspace(0.1, 0.9, 40 * 48 * 3, dtype=np.float32).reshape(40, 48, 3)

        first = film_grain_adapter.apply_film_grain(
            image,
            amount=50,
            grain_size=2.2,
            roughness=45,
            shadow=60,
            highlight=30,
            color=10,
            seed=123,
        )
        second = film_grain_adapter.apply_film_grain(
            image,
            amount=50,
            grain_size=2.2,
            roughness=45,
            shadow=60,
            highlight=30,
            color=10,
            seed=123,
        )

        np.testing.assert_array_equal(first, second)

    def test_different_seed_changes_grain_pattern(self):
        image = np.full((48, 48, 3), 0.5, dtype=np.float32)

        first = film_grain_adapter.apply_film_grain(image, amount=60, grain_size=1.8, color=0, seed=1)
        second = film_grain_adapter.apply_film_grain(image, amount=60, grain_size=1.8, color=0, seed=2)

        self.assertGreater(float(np.mean(np.abs(first - second))), 1e-4)

    def test_color_zero_adds_monochrome_grain(self):
        # Multiplicative grain: with color=0 every channel gets the same gain.
        image = np.full((32, 36, 3), 0.5, dtype=np.float32)

        result = film_grain_adapter.apply_film_grain(image, amount=70, grain_size=1.6, color=0, seed=42)
        gain = result / image

        np.testing.assert_allclose(gain[..., 0], gain[..., 1], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gain[..., 1], gain[..., 2], rtol=1e-6, atol=1e-6)
        self.assertGreater(float(np.std(gain[..., 0])), 1e-3)

    def test_shadow_and_highlight_controls_affect_their_own_regions(self):
        # Goal: the shadow slider changes grain strength (in EV) in the shadows and leaves the
        # highlights alone; the highlight slider does the opposite.
        row = np.exp2(np.linspace(-9.0, 5.0, 112)).astype(np.float32) * np.float32(0.18)
        image = np.repeat(row[np.newaxis, :, np.newaxis], 96, axis=0)
        image = np.repeat(image, 3, axis=2)

        def region_std(shadow, highlight):
            out = film_grain_adapter.apply_film_grain(
                image, amount=80, grain_size=1.4, roughness=50, shadow=shadow, highlight=highlight, color=0, seed=9
            )
            ev = np.log2(out[..., 0] / image[..., 0])
            return float(np.std(ev[:, :28])), float(np.std(ev[:, -28:]))

        shadow_lo, high_lo = region_std(0, 0)
        shadow_hi, _ = region_std(100, 0)
        _, high_hi = region_std(0, 100)

        self.assertGreater(shadow_hi, shadow_lo * 1.3)
        self.assertGreater(high_hi, high_lo * 1.3)
        _, high_with_shadow = region_std(100, 0)
        shadow_with_high, _ = region_std(0, 100)
        self.assertAlmostEqual(high_with_shadow, high_lo, delta=high_lo * 0.1)
        self.assertAlmostEqual(shadow_with_high, shadow_lo, delta=shadow_lo * 0.1)

    def test_core_no_longer_exposes_film_grain_wrapper(self):
        self.assertFalse(hasattr(core, "apply_film_grain"))

    def test_native_backend_preserves_extra_channels_when_available(self):
        if _film_grain_cpu is None:
            self.skipTest("native film grain backend is not built")

        image = np.full((20, 24, 4), 0.5, dtype=np.float32)
        image[..., 3] = np.linspace(0.0, 1.0, 20 * 24, dtype=np.float32).reshape(20, 24)

        result = _film_grain_cpu.apply_film_grain(
            image,
            amount=65,
            grain_size=2.0,
            roughness=50,
            shadow=60,
            highlight=30,
            color=20,
            seed=11,
        )

        np.testing.assert_array_equal(result[..., 3], image[..., 3])


def _band_image(ev_center, size=(96, 96)):
    rng = np.random.default_rng(1000 + int(ev_center * 10))
    level = 0.18 * 2.0 ** ev_center
    # +-15% spatial variation so the grain is not measured on a perfectly flat patch.
    patch = level * (1.0 + 0.15 * (rng.random((*size, 1), dtype=np.float32) * 2 - 1))
    return np.repeat(patch, 3, axis=2).astype(np.float32)


class FilmGrainLogSpaceGoalTest(unittest.TestCase):
    """The grain must behave like film: multiplicative, present everywhere, never invents energy."""


    def _levels(self):
        # absolute luminance levels 2^-13 .. 2^5 (= 32)
        return [2.0 ** e for e in range(-13, 6)]

    def _grain(self, image, **kw):
        params = dict(amount=50, grain_size=1.5, roughness=50, shadow=60, highlight=30, color=0, seed=5)
        params.update(kw)
        return film_grain_adapter.apply_film_grain(image, **params)

    def test_no_negative_output_for_non_negative_input(self):
        rng = np.random.default_rng(3)
        image = (np.exp2(rng.uniform(-14, 6, (64, 64, 3)))).astype(np.float32)
        image[:8, :8] = 0.0
        for kw in ({}, {"amount": 100, "color": 100, "shadow": 100, "highlight": 100}):
            with self.subTest(**kw):
                out = self._grain(image, **kw)
                self.assertTrue(np.all(np.isfinite(out)))
                self.assertGreaterEqual(float(out.min()), 0.0)
                self.assertTrue(np.all(out[:8, :8] == 0.0))  # black stays black (no lifted blacks)

    def test_mean_is_preserved_in_every_band(self):
        for level in self._levels():
            image = np.full((96, 96, 3), level, dtype=np.float32)
            out = self._grain(image)
            ratio = float(np.mean(np.clip(out, 0.0, None)) / np.mean(image))
            with self.subTest(level=level):
                self.assertAlmostEqual(ratio, 1.0, delta=0.02)

    def test_grain_is_present_and_comparable_in_every_band(self):
        stds = []
        for level in self._levels():
            image = np.full((96, 96, 3), level, dtype=np.float32)
            out = self._grain(image)
            stds.append(float(np.std(out[..., 1] / image[..., 1])))
        self.assertGreater(min(stds), 0.02)
        self.assertLess(max(stds) / min(stds), 3.0)

    def test_grain_is_zero_mean_in_log_space(self):
        for level in (2.0 ** -8, 0.18, 4.0, 32.0):
            image = np.full((128, 128, 3), level, dtype=np.float32)
            out = self._grain(image)
            ev = np.log2(out[..., 1] / image[..., 1])
            with self.subTest(level=level):
                self.assertLess(abs(float(np.mean(ev))), 0.005)

    def test_midtone_relative_std_matches_previous_grain_strength(self):
        # Calibration goal: at amount 50 / size 1.5 / color 0 the midtone (luma 0.15-0.25) relative grain
        # std is the strength the old additive grain had there (0.072).
        rng = np.random.default_rng(0)
        luma = (0.15 + 0.10 * rng.random((256, 256, 1), dtype=np.float32)).astype(np.float32)
        image = np.repeat(luma, 3, axis=2)
        out = self._grain(image, amount=50, grain_size=1.5, color=0)
        rel = float(np.std(out[..., 0] / image[..., 0]))
        self.assertAlmostEqual(rel, 0.072, delta=0.0072)

    def test_hdr_highlights_keep_their_grain(self):
        image = np.full((96, 96, 3), 8.0, dtype=np.float32)
        out = self._grain(image)
        self.assertGreater(float(np.std(out[..., 0] / 8.0)), 0.03)

    def test_colour_grain_is_multiplicative_and_non_negative(self):
        image = np.full((64, 64, 3), 0.01, dtype=np.float32)
        out = self._grain(image, color=100, amount=100)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertAlmostEqual(float(np.mean(out) / 0.01), 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
