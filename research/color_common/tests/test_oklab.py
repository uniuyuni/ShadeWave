import ast
from pathlib import Path

import numpy as np
import pytest

from research.color_common import oklab as ok

ROOT = Path(__file__).resolve().parents[3]


def _app_matrices():
    """Read the matrices from cores/color.py without importing the app."""
    src = (ROOT / "cores" / "color.py").read_text(encoding="utf-8")
    arrays = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "array" and node.args:
            try:
                arrays.append(np.array(ast.literal_eval(node.args[0]), dtype=np.float64))
            except ValueError:
                pass
    return arrays


@pytest.mark.parametrize("name", ["PROPHOTO_TO_XYZ_D50", "BRADFORD_D50_TO_D65"])
def test_matrices_match_application(name):
    m = getattr(ok, name)
    assert any(a.shape == (3, 3) and np.array_equal(a, m) for a in _app_matrices())


def test_white_maps_to_L1_neutral():
    q = ok.prophoto_to_oklab(np.ones(3, np.float32))
    assert abs(q[0] - 1) < 2e-3
    assert np.hypot(q[1], q[2]) < 2e-3


def test_neutral_axis_has_no_chroma():
    g = np.linspace(0, 8, 33, dtype=np.float32)[:, None].repeat(3, 1)
    q = ok.prophoto_to_oklab(g)
    # chroma of neutrals scales with L; bound relative to the white residual
    assert np.all(np.hypot(q[:, 1], q[:, 2]) <= 2e-3 * np.maximum(q[:, 0], 1e-6) + 1e-7)
    assert np.all(np.diff(q[:, 0]) > 0)


def test_round_trip_hdr_and_negative():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 16.0, (4096, 3)).astype(np.float32)
    y = ok.oklab_to_prophoto(ok.prophoto_to_oklab(x))
    assert y.dtype == np.float32
    assert np.max(np.abs(y - x) / np.maximum(np.abs(x).max(-1, keepdims=True), 1e-3)) < 1e-5


def test_round_trip_dark_values():
    x = np.array([[1e-6, 2e-6, 3e-6], [0, 0, 0], [-1e-4, 1e-4, 0]], np.float32)
    assert np.allclose(ok.oklab_to_prophoto(ok.prophoto_to_oklab(x)), x, atol=1e-8)


def test_signed_cbrt_is_odd():
    x = np.array([[0.2, 0.5, 0.1], [3.0, 0.1, 0.0]], np.float32)
    assert np.allclose(ok.prophoto_to_oklab(-x), -ok.prophoto_to_oklab(x), atol=1e-7)


def test_lch_round_trip():
    q = np.array([[0.5, 0.1, -0.05], [0.9, -0.2, 0.3], [0.2, 0, 0]], np.float32)
    assert np.allclose(ok.lch_to_oklab(ok.oklab_to_lch(q)), q, atol=1e-7)


def test_off_and_zero_amount_are_exact_identity():
    x = np.random.default_rng(1).uniform(-1, 4, (8, 8, 3)).astype(np.float32)
    x[0, 0] = np.nan
    boom = lambda q: (_ for _ in ()).throw(AssertionError("edit must not run"))
    assert ok.apply_oklab_edit(x, boom, enabled=False) is x
    assert ok.apply_oklab_edit(x, boom, amount=0) is x


def test_identity_edit_is_near_identity():
    x = np.random.default_rng(2).uniform(0, 2, (16, 16, 3)).astype(np.float32)
    y = ok.apply_oklab_edit(x, lambda q: q)
    # float32 round trip: error bounded relative to the pixel's largest channel
    assert np.max(np.abs(y - x) / x.max(-1, keepdims=True)) < 1e-5


def test_non_finite_pixels_bypass_edit():
    x = np.full((2, 3, 3), 0.25, np.float32)
    x[0, 1] = [np.nan, 0.2, 0.3]
    x[1, 2] = [np.inf, -np.inf, 0.0]
    y = ok.apply_oklab_edit(x, lambda q: q + np.array([0.1, 0, 0], np.float32))
    np.testing.assert_array_equal(y[0, 1], x[0, 1])
    np.testing.assert_array_equal(y[1, 2], x[1, 2])
    assert np.isfinite(y[0, 0]).all() and y[0, 0, 0] > 0.25


def test_amount_blends_linearly_in_oklab():
    x = np.array([[0.3, 0.2, 0.1]], np.float32)
    shift = np.array([0.1, 0.02, -0.01], np.float32)
    half = ok.prophoto_to_oklab(ok.apply_oklab_edit(x, lambda q: q + shift, amount=0.5))
    assert np.allclose(half - ok.prophoto_to_oklab(x), 0.5 * shift, atol=1e-6)


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        ok.prophoto_to_oklab(np.zeros((4, 4)))
