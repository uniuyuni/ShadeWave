"""Numerical parity of the Python port with the Lab v8 HTML (run in Node, unmodified functions)."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from research.archive.color_harmony import engine as h

ROOT = Path(__file__).resolve().parents[4]
V8 = ROOT / "research/archive/chat-archive/color-harmony/prototypes/shadewave_color_harmony_lab_v8.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _image():
    rng = np.random.default_rng(7)
    w, hgt = 64, 40
    img = rng.integers(0, 256, (hgt, w, 3))
    # warm-cast greyish block so analyze() finds neutral candidates and a cast
    grey = rng.integers(70, 200, (hgt // 2, w // 2, 1))
    img[: hgt // 2, : w // 2] = np.clip(grey + np.array([18, 6, -14]) + rng.integers(-4, 5, (hgt // 2, w // 2, 3)), 0, 255)
    img[hgt // 2:, w // 2:] = [[30, 160, 40]]  # saturated green: drives the gamut path
    return img.astype(np.uint8)


CASES = [
    dict(state={}, base=True),
    dict(state={}, base=False),
    dict(state=dict(strength=100), base=True),
    dict(state=dict(strength=35, dx=40, dy=-25), base=True),
    *[dict(state=dict(look=k, lookAmt=100), base=False) for k in h.LOOKS],
    dict(state=dict(look="warm", lookAmt=55, rot=-40, chroma=180, ldx=-120, ldy=90), base=False),
    dict(state=dict(look="contrast", rot=170, chroma=25), base=False),
    dict(state=dict(cedits={0: [.05, -.03], 2: [-.1, .08]}), base=True),
    dict(state=dict(look="clear", cedits={1: [.02, .02]}, ledits={0: [-.08, .04], 3: [.15, -.15]}), base=False),
]


@pytest.fixture(scope="module")
def v8(tmp_path_factory):
    img = _image()
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
    p = tmp_path_factory.mktemp("v8") / "in.json"
    p.write_text(json.dumps(dict(w=img.shape[1], h=img.shape[0], rgba=rgba.ravel().tolist(), cases=CASES)))
    out = subprocess.run(["node", str(Path(__file__).with_name("v8_reference.js")), str(V8), str(p)],
                         check=True, capture_output=True, text=True).stdout
    lut = np.array([(i / 255) / 12.92 if i / 255 <= .04045 else ((i / 255 + .055) / 1.055) ** 2.4
                    for i in range(256)], np.float32)
    return img, lut[img], json.loads(out)


def test_analyze_matches(v8):
    _, lin, ref = v8
    est = h.analyze(lin)
    # summation order differs (NumPy pairwise vs JS sequential): ~1e-9
    assert np.allclose(est.g, ref["est"]["g"], rtol=0, atol=1e-8)
    assert est.n == pytest.approx(ref["est"]["n"], abs=1e-15)
    assert est.desc == ref["est"]["desc"]
    assert est.g != (1, 1, 1), "fixture must exercise a real cast"
    assert h.initial_state(est).strength == ref["init"]["strength"]


def test_clusters_match(v8):
    _, lin, ref = v8
    cl = h.make_clusters(lin)
    assert [c["n"] for c in cl] == [c["n"] for c in ref["clusters"]]
    assert np.allclose([c["v"] for c in cl], [c["v"] for c in ref["clusters"]], atol=1e-12)


@pytest.mark.parametrize("i", range(len(CASES)))
def test_pixels_match(v8, i):
    _, lin, ref = v8
    est = h.analyze(lin)
    case = ref["cases"][i]
    s = h.State(**{k: v for k, v in case["state"].items() if k not in ("cedits", "ledits")})
    s.cedits = {int(k): v for k, v in case["state"]["cedits"].items()}
    s.ledits = {int(k): v for k, v in case["state"]["ledits"].items()}
    got = h.pixel(lin.reshape(-1, 3), h.params(s, est, case["base"]), h.SRGB_V8)
    want = np.array(case["px"]).reshape(-1, 3)
    assert np.max(np.abs(got - want)) < 1e-8
    enc = lambda c: np.round(np.clip(np.where(c <= .0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - .055), 0, 1) * 255)
    assert np.array_equal(enc(np.clip(got, 0, 1)), enc(np.clip(want, 0, 1)))  # v8's 8-bit output
