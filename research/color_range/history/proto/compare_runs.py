"""Compare two run directories: JSON numeric max relative diff, PNG pixel diffs.
usage: python compare_runs.py <ref dir> <new dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ref, new = Path(sys.argv[1]), Path(sys.argv[2])


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out['missing'].append(f'{path}/{k}')
            else:
                walk(a[k], b[k], f'{path}/{k}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out['missing'].append(f'{path} len {len(a)}!={len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{path}[{i}]', out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = abs(a - b)
        r = d / max(abs(a), abs(b)) if d else 0.0
        out['n'] += 1
        if d:
            out['ndiff'] += 1
        if r > out['maxrel']:
            out['maxrel'], out['where'], out['vals'] = r, path, (a, b)
    elif a != b:
        out['other'].append(f'{path}: {a!r} != {b!r}')


files = sorted({p.name for p in ref.iterdir()} | {p.name for p in new.iterdir()})
for f in files:
    pa, pb = ref / f, new / f
    if not pa.exists() or not pb.exists():
        print(f'{f}: only in {"new" if pb.exists() else "ref"}')
        continue
    if f.endswith('.json'):
        out = dict(n=0, ndiff=0, maxrel=0.0, where='', vals=None, missing=[], other=[])
        walk(json.loads(pa.read_text()), json.loads(pb.read_text()), '', out)
        print(f"{f}: numbers={out['n']} differing={out['ndiff']} max_rel={out['maxrel']:.3e}"
              + (f" at {out['where']} {out['vals']}" if out['ndiff'] else '')
              + (f" missing={out['missing'][:5]}" if out['missing'] else '')
              + (f" other={out['other'][:3]}" if out['other'] else ''))
    elif f.endswith('.png'):
        a = np.asarray(Image.open(pa)).astype(np.int32)
        b = np.asarray(Image.open(pb)).astype(np.int32)
        if a.shape != b.shape:
            print(f'{f}: shape {a.shape} != {b.shape}')
            continue
        d = np.abs(a - b)
        npx = int((d.reshape(d.shape[0], d.shape[1], -1).max(-1) > 0).sum())
        print(f'{f}: max_diff={int(d.max())} differing_pixels={npx} / {a.shape[0] * a.shape[1]}')
    else:
        print(f'{f}: skipped')
