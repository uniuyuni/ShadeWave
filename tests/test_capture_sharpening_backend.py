import os
import sys
from unittest import mock

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest

from cores import capture_sharpening as cs
from effect_backends import capture_sharpening_adapter as adapter

AMOUNTS = (0.5, 1.1, 2.0)
SIZES = ((64, 80), (37, 53))


def hdr_image(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((h, w, 3)).astype(np.float32) * 0.6
    img += cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 3) * 1.5
    img[: h // 4, : w // 4] *= 6.0        # > 1.0 の HDR 領域
    img[h // 2 : h // 2 + 5, :, :] = 0.0  # 完全な黒
    return np.ascontiguousarray(img)


def edge_detail_image(h=40, w=48):
    rng = np.random.default_rng(3)
    img = np.full((h, w, 3), 0.2, dtype=np.float32)
    img[:6] = rng.random((6, w, 3)).astype(np.float32) * 2
    img[-6:] = rng.random((6, w, 3)).astype(np.float32) * 2
    img[:, :6] = rng.random((h, 6, 3)).astype(np.float32) * 2
    img[:, -6:] = rng.random((h, 6, 3)).astype(np.float32) * 2
    return img


def assert_close(actual, ref):
    tol = 1e-5 * float(np.abs(ref).max())
    assert actual.shape == ref.shape and actual.dtype == np.float32
    assert float(np.abs(actual - ref).max()) <= tol


def metal_fn():
    if not adapter.native_enabled():
        pytest.skip("Metal backend unavailable")
    return adapter.capture_sharpen


@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("size", SIZES)
def test_numba_matches_reference(amount, size):
    img = hdr_image(*size)
    assert_close(cs.capture_sharpen_numba(img, amount), cs.capture_sharpen_reference(img, amount))


@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("size", SIZES)
def test_metal_matches_reference(amount, size):
    fn = metal_fn()
    img = hdr_image(*size)
    assert_close(fn(img, amount), cs.capture_sharpen_reference(img, amount))


def test_borders_match_reference():
    img = edge_detail_image()
    ref = cs.capture_sharpen_reference(img, 2.0)
    outs = {"numba": cs.capture_sharpen_numba(img, 2.0)}
    if adapter.native_enabled():
        outs["metal"] = adapter.capture_sharpen(img, 2.0)
    tol = 1e-5 * float(np.abs(ref).max())
    for name, out in outs.items():
        for part in (np.s_[:6], np.s_[-6:], np.s_[:, :6], np.s_[:, -6:]):
            assert float(np.abs(out[part] - ref[part]).max()) <= tol, name


def test_input_not_mutated_and_noncontiguous_ok():
    base = hdr_image(40, 60)
    view = base[:, ::-1]                      # 非連続
    before = view.copy()
    ref = cs.capture_sharpen_reference(view, 1.1)
    assert_close(cs.capture_sharpen_numba(view, 1.1), ref)
    assert_close(cs.capture_sharpen(view, 1.1), ref)
    assert np.array_equal(view, before)


def test_amount_zero_returns_input():
    img = hdr_image(16, 16)
    assert cs.capture_sharpen(img, 0.0) is img
    assert adapter.capture_sharpen(img, 0.0) is img


def test_reference_backend_forced_by_env_gives_same_result():
    img = hdr_image(37, 53)
    with mock.patch.dict(os.environ, {"PLATYPUS_CAPTURE_SHARPENING_BACKEND": "reference"}):
        assert not adapter.native_enabled()
        assert adapter.backend_status().backend == "cores.capture_sharpening"
        out = adapter.capture_sharpen(img, 1.1)
    assert_close(out, cs.capture_sharpen_reference(img, 1.1))


def test_metal_failure_falls_back_unless_strict():
    if not adapter.native_enabled():
        pytest.skip("Metal backend unavailable")
    img = hdr_image(37, 53)
    broken = mock.Mock()
    broken.capture_sharpen.side_effect = RuntimeError("boom")
    with mock.patch.object(adapter, "_metal_backend", broken):
        assert_close(adapter.capture_sharpen(img, 1.1), cs.capture_sharpen_reference(img, 1.1))
        with mock.patch.dict(os.environ, {"PLATYPUS_CAPTURE_SHARPENING_METAL_STRICT": "1"}):
            with pytest.raises(RuntimeError):
                adapter.capture_sharpen(img, 1.1)


@pytest.mark.parametrize("sigma", (cs.SIGMA_FINE, cs.SIGMA_COARSE))
def test_gaussian_kernel_matches_cv2(sigma):
    impulse = np.zeros((1, 101), dtype=np.float32)
    impulse[0, 50] = 1.0
    blurred = cv2.GaussianBlur(impulse, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)[0]
    k = adapter._gauss_kernel(sigma)
    r = len(k) // 2
    assert float(np.abs(blurred[50 - r : 51 + r] - k[::-1]).max()) <= 1e-6
    assert float(np.abs(blurred).sum() - 1.0) < 1e-5 and blurred[50 - r - 1] == 0.0
