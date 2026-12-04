"""R68 run: pure four-layer ProPhoto pipeline on the 11 RAWs, next to R67 AM.

usage: python run_r68.py <RAW dir> <R67 work dir (with r56/, r62/, ...)> <out dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import layers as L, pure as P  # noqa: E402

RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF',
       'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF', 'yellow': '_DSF9281.RAF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
OPS = {'r67_L+': ('r67', 3.0),
       **{f'{k}{"+" if u > 0 else "-"}': ('acm', {k: u}) for k in ('light', 'sat', 'hue') for u in (.5, -.5)}}


def metrics(v, x, disp, disp0):
    D = v - x; hf = D - gf(D, (1, 1, 0))
    return dict(mean_edit=float(abs(D).mean()), hf=float(np.sqrt(np.mean(hf ** 2))),
                white=int(np.all(disp == 255, -1).sum()),
                white_added=int((np.all(disp == 255, -1) & ~np.all(disp0 == 255, -1)).sum()), display_edit=float(abs(disp.astype(np.int16) - disp0).mean()),
                over_work=int((v > 1).any(-1).sum()), negative_work=int((v < 0).any(-1).sum()))


raw, work, out = map(Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
summary = {}
for name, f in RAW.items():
    t0 = time.monotonic()
    x = P.decode_raw(raw / f)
    noop = P.run(x, name, ('acm', dict(hue=0, sat=0, light=0)))
    assert noop['mixed'] is x and noop['direct'] is x
    disp0 = P.to_display(x).astype(np.int16)
    row = {'noop_identity': True, 'shape': list(x.shape), 'white_original': int(np.all(disp0 == 255, -1).sum())}
    for tag, op in OPS.items():
        res = P.run(x, name, op)
        for kind in ('direct', 'mixed'):
            dsp = P.to_display(res[kind])
            row[f'{tag}/{kind}'] = metrics(res[kind], x, dsp, disp0)
            if tag == 'r67_L+' or kind == 'mixed':
                crop = res['range'].crop if 'range' in res else (0, 0, 320, 240)
                Image.fromarray(dsp).crop(crop).save(out / f'{name}_{tag}_{kind}_crop.png')
        row[f'{tag}/endpoint_success'] = res['ok']
    Image.fromarray(disp0.astype(np.uint8)).crop(res['range'].crop).save(out / f'{name}_original_crop.png')
    # R67 AM on its own (JPEG, sRGB) input for reference
    xr = L.load(work, name); c, ok, r67range, _ = L.r67_candidates(xr, name)
    am = L.to_display(c['AM'])
    row['R67_AM_white'] = int(np.all(am == 255, -1).sum())
    Image.fromarray(am).crop(r67range.crop).save(out / f'{name}_R67_AM_crop.png')
    row['seconds'] = time.monotonic() - t0
    summary[name] = row
    print(name, {k: (v['white_added'], round(v['mean_edit'], 4)) for k, v in row.items() if isinstance(v, dict)}, 'AM white', row['R67_AM_white'], flush=True)
(out / 'r68_metrics.json').write_text(json.dumps(summary, indent=1))
