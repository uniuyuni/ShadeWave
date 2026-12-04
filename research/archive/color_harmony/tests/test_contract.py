"""Research-contract and map-interaction tests for the Color Harmony port."""
import numpy as np
import pytest

from research.common import oklab as cc
from research.archive.color_harmony import engine as h

EST = h.Estimate(g=(0.9, 1.0, 1.15), n=0.3, desc="")


def _img():
    return np.random.default_rng(3).uniform(0, 1, (12, 16, 3)).astype(np.float32)


def test_off_returns_input_object():
    x = _img()
    assert h.render(x, h.State(strength=100, look="warm"), EST, enabled=False) is x


def test_identity_state_is_exact_noop_even_in_sdr_basis():
    x = _img() * 3 - 0.5  # out of SDR range: v8 would clamp, the contract must not
    s = h.State(strength=0, look="neutral")
    assert h.is_identity(s)
    assert h.render(x, s, EST, basis=h.PROPHOTO_SDR) is x
    assert h.render(x, h.State(strength=0, look="warm", lookAmt=0), EST) is x


def test_non_identity_states_are_detected():
    for s in [h.State(strength=1, look="neutral"), h.State(strength=0, look="soft"),
              h.State(strength=0, look="neutral", rot=1), h.State(strength=0, look="neutral", ldx=3),
              h.State(strength=0, look="neutral", cedits={0: dict(a=0, b=0, da=.01, db=0)})]:
        assert not h.is_identity(s)


def test_prophoto_keeps_hdr_and_does_not_clip():
    x = np.array([[[4.0, 3.0, 2.5], [0.02, 0.01, -0.003]]], np.float32)
    s = h.State(strength=0, look="neutral", ldx=10)
    y = h.render(x, s, EST, basis=h.PROPHOTO)
    assert y.dtype == np.float32
    assert y[0, 0].max() > 1.5 and y[0, 1].min() < 0
    # the edit is a pure ab shift of 10*0.0006 for colourful pixels; L unchanged
    qx, qy = cc.prophoto_to_oklab(x), cc.prophoto_to_oklab(y)
    assert np.allclose(qy[..., 0], qx[..., 0], atol=1e-5)
    assert np.allclose(qy[..., 1] - qx[..., 1], 10 * h.STEP, atol=1e-5)


def test_neutral_gain_keeps_greys_grey_in_prophoto():
    g = np.linspace(.05, 4, 20, dtype=np.float32)[:, None].repeat(3, 1)[None]
    y = h.render(g, h.State(strength=100), h.Estimate(g=(1, 1, 1), n=.5), basis=h.PROPHOTO)
    assert np.allclose(y, g, rtol=1e-5)


def test_non_finite_bypass():
    x = _img()
    x[0, 0] = [np.nan, 0, 0]; x[1, 1] = [np.inf, 1, 1]
    y = h.render(x, h.State(strength=100, look="clear"), EST)
    assert np.isnan(y[0, 0, 0]) and np.isinf(y[1, 1, 0])
    assert np.isfinite(np.delete(y.reshape(-1, 3), [0, 17], 0)).all()


def test_analyze_without_grey_candidates():
    x = np.zeros((10, 10, 3), np.float32); x[..., 0] = .8  # saturated red only
    est = h.analyze(x)
    assert est.g == (1, 1, 1) and est.n == 0 and est.desc == "無彩色候補が不足"
    assert h.initial_state(est).strength == 0


# ----------------------------------------------------------------- map interaction


@pytest.fixture
def ctl():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, (60, 80, 3)).astype(np.float32)
    est = h.analyze(x)
    cl = h.make_clusters(x)
    s = h.initial_state(est)
    c = h.MapController(s, est, cl)
    g = h.map_geometry(h.map_points(cl, s, est), 600, 600)
    return c, g


def test_background_drag_moves_globally(ctl):
    c, g = ctl
    far = (g.cx + 5, g.cy + g.R - 40)  # inside the map, away from points?
    assert h.nearest(g, *far, "correct") == -1
    assert c.begin(g, *far, "correct") == "move"
    c.update(far[0] + g.scale * .006, far[1] - g.scale * .003)
    assert c.state.dx == pytest.approx(10) and c.state.dy == pytest.approx(5)
    c.end()
    c.undo()
    assert c.state.dx == 0 and c.state.dy == 0


def test_rim_rotates_only_in_look(ctl):
    c, g = ctl
    rim = (g.cx + g.R - 5, g.cy)
    assert c.begin(g, *rim, "correct") == "move"; c.cancel()
    assert c.begin(g, *rim, "look") == "rotate"
    c.update(g.cx, g.cy - (g.R - 5))  # quarter turn counter-clockwise on screen
    assert c.state.rot == pytest.approx(90)
    c.cancel()
    assert c.state.rot == 0 and not c.history


def test_scale_tool_and_limits(ctl):
    c, g = ctl
    assert c.begin(g, g.cx + 5, g.cy, "look", tool="scale") is None  # r < 15
    c.begin(g, g.cx + 100, g.cy, "look", tool="scale")
    c.update(g.cx + 1000, g.cy)
    assert c.state.chroma == 220
    assert c.begin(g, g.cx + 100, g.cy, "correct", tool="scale") == "move"  # disabled in Correction


def test_point_drag_creates_local_edit(ctl):
    c, g = ctl
    t = g.points[0]["q"][1]
    x, y = g.cx + t[1] * g.scale, g.cy - t[2] * g.scale
    assert c.begin(g, x, y, "correct") == "point"
    c.update(x + g.scale, y)  # +1.0 in a, clamped to .15
    e = c.state.cedits[0]
    assert e["da"] == .15 and e["db"] == 0
    # v8 anchors at the pre-gamut Correction ab; the map shows the post-gamut point
    assert e["a"] == pytest.approx(t[1], abs=1e-4) and e["b"] == pytest.approx(t[2], abs=1e-4)


def test_history_capped_at_40(ctl):
    c, g = ctl
    for _ in range(45):
        c.begin(g, g.cx + 5, g.cy + g.R - 40, "correct"); c.end()
    assert len(c.history) == 40


def test_outside_map_ignored(ctl):
    c, g = ctl
    assert c.begin(g, g.cx + g.R + 30, g.cy, "look") is None and not c.history
