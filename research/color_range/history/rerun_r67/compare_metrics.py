"""Compare a rerun of R67 (per-image JSON written by run67.py) with the reported metrics67.json.

usage: python compare_metrics.py <metrics67.json> <rerun_dir>
metrics67.json is private (ShadeWave_ColorCouncil_R67.zip); it is not stored in Git.
"""
import json, sys
from pathlib import Path
ref = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2])
worst = {}
for f in sorted(out.glob('*.json')):
    name = f.stem
    if name not in ref:
        continue
    got, want = json.loads(f.read_text()), ref[name]
    assert got['endpoint_success'] == want['endpoint_success'], name
    for tag, m in want['results'].items():
        for k, v in m.items():
            g = got['results'][tag][k]
            d = abs(g - v) if isinstance(v, int) else abs(g - v) / max(abs(v), 1e-9)
            key = (k, 'pixels' if isinstance(v, int) else 'relative')
            worst[key] = max(worst.get(key, (0,)), (d, name, tag))
for k, v in sorted(worst.items()):
    print(f'{k[0]:>16} max {k[1]} diff {v[0]:.3g}  ({v[1]} {v[2]})')
