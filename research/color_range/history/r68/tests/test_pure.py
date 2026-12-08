import numpy as np

from research.color_common import oklab as cc
from research.color_range.history.r68 import pure as P


def test_prophoto_srgb_matrices_round_trip():
    assert np.allclose(P.PROPHOTO_TO_SRGB @ P.SRGB_TO_PROPHOTO, np.eye(3), atol=1e-6)
    white = P.PROPHOTO_TO_SRGB @ np.ones(3, np.float32)
    assert np.allclose(white, 1, atol=2e-3)
    assert abs(P.W_PRO.sum() - 1) < 1e-6


def test_zero_operation_is_identity_object():
    x = np.random.default_rng(0).uniform(0, 1, (8, 8, 3)).astype(np.float32)
    r = P.run(x, 'IMGP1241', ('acm', dict(hue=0, sat=0, light=0)))
    assert r['direct'] is x and r['mixed'] is x


def test_acm_operation_definitions():
    q = cc.prophoto_to_oklab(np.array([[.3, .2, .1], [.05, .2, .4]], np.float32))
    assert np.allclose(P.op_acm(q), q)
    l = P.op_acm(q, light=.5)
    assert np.all(l[:, 0] > q[:, 0]) and np.allclose(l[:, 1:], q[:, 1:])
    s = P.op_acm(q, sat=1)
    assert np.allclose(np.hypot(s[:, 1], s[:, 2]), np.exp(.55) * np.hypot(q[:, 1], q[:, 2]), rtol=1e-5)
    h = P.op_acm(q, hue=1)
    dh = np.angle(np.exp(1j * (np.arctan2(h[:, 2], h[:, 1]) - np.arctan2(q[:, 2], q[:, 1]))), deg=True)
    assert np.allclose(dh, 30, atol=1e-3)


def test_lightness_keeps_out_of_range_L():
    q = np.array([[1.2, .01, .02], [-.01, 0, 0]], np.float32)
    assert np.allclose(P.op_acm(q, light=1)[:, 0], q[:, 0])
