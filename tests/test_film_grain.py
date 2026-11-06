import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cores import core
from effect_backends import film_grain_adapter, film_grain_reference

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


class FilmGrainTest(unittest.TestCase):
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

    def _assert_backends_agree(self, actual, expected, image):
        close = np.isclose(actual, expected, rtol=1.0e-3, atol=1.0e-5)
        self.assertGreaterEqual(float(close.mean()), 0.995)
        self.assertLess(float(np.mean(np.abs(actual - expected))), 1.0e-4 * float(np.mean(image)))

    def _agreement_cases(self):
        image = (np.random.default_rng(41).random((64, 72, 3), dtype=np.float32) ** 3 * 40.0).astype(np.float32)
        params = (
            {"amount": 50.0},
            {"amount": 80.0, "grain_size": 0.5, "roughness": 90.0, "color": 0.0, "seed": 7},
            {"amount": 30.0, "grain_size": 4.0, "shadow": 90.0, "highlight": 80.0, "color": 60.0, "seed": 123},
        )
        return image, params

    def test_metal_backend_matches_cpu_when_available(self):
        if _film_grain_cpu is None or _film_grain_metal is None:
            self.skipTest("film grain cpu/metal backends are not both available")

        image, cases = self._agreement_cases()
        for params in cases:
            with self.subTest(**params):
                expected = _film_grain_cpu.apply_film_grain(image, **params)
                actual = _film_grain_metal.apply_film_grain(image, **params)
                self._assert_backends_agree(actual, expected, image)

    def test_reference_matches_cpu_when_available(self):
        if _film_grain_cpu is None:
            self.skipTest("native film grain backend is not built")

        image, cases = self._agreement_cases()
        for params in cases:
            with self.subTest(**params):
                expected = _film_grain_cpu.apply_film_grain(image, **params)
                actual = film_grain_reference.apply_film_grain(image, **params)
                self._assert_backends_agree(actual, expected, image)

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

    def test_native_backends_preserve_extra_channels_when_available(self):
        backends = [b for b in (_film_grain_cpu, _film_grain_metal) if b is not None]
        if not backends:
            self.skipTest("native film grain backend is not built")

        image = np.full((20, 24, 4), 0.5, dtype=np.float32)
        image[..., 3] = np.linspace(0.0, 1.0, 20 * 24, dtype=np.float32).reshape(20, 24)

        for backend in backends:
            with self.subTest(backend=backend.__name__):
                result = backend.apply_film_grain(
                    image, amount=65, grain_size=2.0, roughness=50, shadow=60, highlight=30, color=20, seed=11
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

    def test_grain_is_present_in_every_band_and_follows_film_tonal_response(self):
        # Goal: grain is visible (EV std > 0.02) in every band, and like a print the grain at +3.5 EV
        # (paper shoulder) is clearly weaker than at mid grey: std(+3.5EV) < 0.6 * std(0EV) at defaults.
        stds = []
        for level in self._levels():
            image = np.full((96, 96, 3), level, dtype=np.float32)
            out = self._grain(image)
            stds.append(float(np.std(np.log2(out[..., 1] / image[..., 1]))))
        self.assertGreater(min(stds), 0.02)

        def ev_std(ev):
            image = np.full((128, 128, 3), 0.18 * 2.0 ** ev, dtype=np.float32)
            out = film_grain_adapter.apply_film_grain(image, amount=50, grain_size=1.8, seed=5)
            return float(np.std(np.log2(out[..., 1] / image[..., 1])))

        self.assertLess(ev_std(3.5), 0.6 * ev_std(0.0))

    def test_grain_is_zero_mean_in_log_space(self):
        for level in (2.0 ** -8, 0.18, 4.0, 32.0):
            image = np.full((256, 256, 3), level, dtype=np.float32)
            out = self._grain(image)
            ev = np.log2(out[..., 1] / image[..., 1])
            with self.subTest(level=level):
                self.assertLess(abs(float(np.mean(ev))), 0.01)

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

    def test_colour_grain_at_very_dark_level_is_non_negative_and_mean_preserving(self):
        image = np.full((64, 64, 3), 0.01, dtype=np.float32)
        out = self._grain(image, color=100, amount=100)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertAlmostEqual(float(np.mean(out) / 0.01), 1.0, delta=0.05)


def _flat(ev, size=256):
    return np.full((size, size, 3), 0.18 * 2.0 ** ev, dtype=np.float32)


def _delta_ev(image, channel=1, **kw):
    params = dict(amount=50, grain_size=1.8, roughness=50, shadow=60, highlight=30, color=0, seed=5)
    params.update(kw)
    out = film_grain_adapter.apply_film_grain(image, **params)
    return np.log2(out[..., channel] / image[..., channel]).astype(np.float64)


def _skewness(x):
    x = x - x.mean()
    return float(np.mean(x ** 3) / np.std(x) ** 3)


def _autocorr_h(x, lag):
    x = x - x.mean()
    return float(np.mean(x[:, :-lag] * x[:, lag:]) / np.mean(x * x))


def _autocorr_v(x, lag):
    x = x - x.mean()
    return float(np.mean(x[:-lag, :] * x[lag:, :]) / np.mean(x * x))


class FilmGrainParticleGoalTest(unittest.TestCase):
    """Goals for the particle (Boolean model) grain: polarity, size, preview scaling, isotropy, dye layers."""

    def test_polarity_has_no_black_dots_in_shadows_and_highlights(self):
        # Shadows: sparse bright grains (positive skew). Mid grey: symmetric. Highlights: no dark-dot dominance.
        self.assertGreater(_skewness(_delta_ev(_flat(-6.0), grain_size=1.8)), 0.3)
        self.assertLess(abs(_skewness(_delta_ev(_flat(0.0), grain_size=1.8))), 0.35)
        self.assertGreater(_skewness(_delta_ev(_flat(3.5), grain_size=1.8)), -0.6)

    def test_larger_grain_size_gives_larger_grain(self):
        image = _flat(0.0)
        small = _autocorr_h(_delta_ev(image, grain_size=1.5), 3)
        large = _autocorr_h(_delta_ev(image, grain_size=6.0), 3)
        self.assertGreater(large - small, 0.2)

    def test_preview_downscale_weakens_grain_like_a_downscaled_export(self):
        image = _flat(0.0)
        std_03 = float(np.std(_delta_ev(image, grain_size=0.3)))
        std_06 = float(np.std(_delta_ev(image, grain_size=0.6)))
        self.assertAlmostEqual(std_03 / std_06, 0.5, delta=0.1)

    def test_grain_has_no_lattice_direction(self):
        d = _delta_ev(_flat(0.0), grain_size=3.0)
        for lag in (1, 2, 3, 4):
            with self.subTest(lag=lag):
                self.assertAlmostEqual(_autocorr_h(d, lag), _autocorr_v(d, lag), delta=0.05)

    def test_colour_grain_comes_from_independent_dye_layers(self):
        kw = dict(color=40, amount=70, grain_size=3.0)

        def chroma_std(ev, **extra):
            image = _flat(ev)
            params = dict(kw)
            params.update(extra)
            r = _delta_ev(image, 0, **params)
            g = _delta_ev(image, 1, **params)
            b = _delta_ev(image, 2, **params)
            return float(np.std(r - g)), float(np.std(b - g))

        rg0, bg0 = chroma_std(0.0)
        rg_shadow, _ = chroma_std(-6.0)
        self.assertGreater(rg0, 0.04)
        self.assertGreater(bg0, 0.04)
        self.assertGreater(rg_shadow, 1.6 * rg0)  # colour is stronger in underexposed shadows
        self.assertEqual(chroma_std(0.0, color=0), (0.0, 0.0))

    def test_colour_does_not_change_luminance_grain_strength(self):
        image = _flat(0.0)
        luma = np.array([0.2880402, 0.7118741, 0.0000857])

        def luma_std(color):
            params = dict(amount=70, grain_size=3.0, roughness=50, shadow=60, highlight=30, color=color, seed=5)
            out = film_grain_adapter.apply_film_grain(image, **params)
            return float(np.std(np.log2((out @ luma) / (image @ luma))))

        self.assertAlmostEqual(luma_std(40) / luma_std(0), 1.0, delta=0.25)


if __name__ == "__main__":
    unittest.main()
