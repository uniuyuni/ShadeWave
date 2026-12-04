"""Check that layers.r67_candidates reproduces the original run67.py bit for bit.

usage: python check_r67_parity.py <work dir with r56/, r62/, R67/ outputs of run67.py> [names...]
Compares the 8-bit display PNGs that run67.py saved (AM, AP, AS, AT) and its JSON metrics.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import layers as L  # noqa: E402

root = Path(sys.argv[1]); out = root / 'R67'
names = sys.argv[2:] or [p.stem for p in sorted(out.glob('*.json'))]
bad = 0
for name in names:
    x = L.load(root, name)
    cands, ok, r, strength = L.r67_candidates(x, name)
    ref = json.loads((out / f'{name}.json').read_text())
    assert ok == ref['endpoint_success'], name
    diffs = {}
    for tag in ('AM', 'AP', 'AS', 'AT'):
        p = L.to_display(cands[tag])
        want = np.asarray(Image.open(out / f'{name}_{tag}.png').convert('RGB'))
        diffs[tag] = int(np.any(p != want, -1).sum())
    for tag, row in ref['results'].items():
        v = cands[tag]
        diffs[tag + ':mean_edit'] = abs(float(abs(v - x).mean()) - row['mean_edit'])
    worst_px = max(v for k, v in diffs.items() if ':' not in k)
    worst_m = max(v for k, v in diffs.items() if ':' in k)
    bad += worst_px > 0 or worst_m > 1e-9
    print(f'{name:10s} endpoint={ok} differing display pixels={worst_px} max mean_edit diff={worst_m:.2e}', flush=True)
sys.exit(1 if bad else 0)
