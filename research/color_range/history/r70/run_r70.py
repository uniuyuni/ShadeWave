"""R70: compare layer-1 range candidates on R69 ground truth and on the 11 real images.

usage: python run_r70.py <RAW dir> <out dir>
Synthetic: IoU(m>.5 vs alpha>.5), core = mean m where alpha>=.98 (1 = full edit),
leak = mean m where alpha<=.02 (0 = none), band_corr = correlation of m with alpha in the mixed band.
Real: one overlay sheet per image for the user to judge the range by eye.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF',
       'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF', 'yellow': '_DSF9281.RAF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
METHODS = ['spot', 'spot_ml', 'acm_base', 'acm_adapt', 'spot_norm', 'spot_full', 'spot_full_l']
LABEL = {'spot': 'A spot m', 'spot_ml': 'B spot ml (R68)', 'acm_base': 'C ACM fixed',
         'acm_adapt': 'D ACM adaptive', 'spot_norm': 'E candidate', 'spot_full': 'F full-res seed', 'spot_full_l': 'G F + lightness'}

raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
# optional 3rd arg: JSON file {image_key: {"fx": .., "fy": ..}} with spots as fractions of width/height
USER_SPOTS = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}

# ---------------- synthetic
mats = S.materials(raw)
rows = []
for src in S.SOURCES:
    for case in S.CASES:
        c = S.make(case, mats[src], seed=1)
        ms, r, ci = RM.all_methods(c.I, 'synthetic', spot=c.spot)
        t = c.alpha; band = (t > .02) & (t < .98)
        for k, m in ms.items():
            inter = ((m > .5) & (t > .5)).sum(); uni = ((m > .5) | (t > .5)).sum()
            rows.append(dict(source=src, case=case, method=k, iou=float(inter / max(uni, 1)),
                             core=float(m[t >= .98].mean()), leak=float(m[t <= .02].mean()),
                             band_corr=float(np.corrcoef(m[band], t[band])[0, 1]) if m[band].std() > 0 else 0.0,
                             category=int(ci)))
(out / 'r70_synthetic.json').write_text(json.dumps(rows, indent=1))
print(f"{'case':18s} " + ' '.join(f'{k:>22s}' for k in METHODS))
for case in S.CASES:
    cells = []
    for k in METHODS:
        g = [r for r in rows if r['case'] == case and r['method'] == k]
        cells.append(f"{np.mean([r['iou'] for r in g]):.2f}/{np.mean([r['core'] for r in g]):.2f}/{np.mean([r['leak'] for r in g]):.3f}")
    print(f'{case:18s} ' + ' '.join(f'{c:>22s}' for c in cells), flush=True)
print('cells: IoU / core coverage / leak (mean of 2 sources)')

# ---------------- real images: overlay sheets
def overlay(disp, m):
    """Selected = original colours, unselected = darkened grey, so the range reads at a glance."""
    d = disp.astype(np.float32); g = d.mean(-1, keepdims=True) * .35
    return np.uint8(np.clip(g + (d - g) * m[..., None], 0, 255))

summary = {}
for name, f in RAW.items():
    x = P.decode_raw(raw / f)
    u = USER_SPOTS.get(name) or USER_SPOTS.get(name.lstrip('_'))
    spot = (u['fx'] * 640, u['fy'] * 640 * x.shape[0] / x.shape[1]) if u else None
    ms, r, ci = RM.all_methods(x, name, spot=spot)
    disp = P.to_display(x)
    tiles = [('original', disp)] + [(LABEL[k], overlay(disp, ms[k])) for k in METHODS]
    h, w = disp.shape[:2]; s = 480 / w
    th, tw = int(h * s), 480
    sheet = Image.new('RGB', (tw * 3, (th + 22) * ((len(tiles) + 2) // 3)), 'white'); dr = ImageDraw.Draw(sheet)
    for i, (lab, im) in enumerate(tiles):
        X, Y = (i % 3) * tw, (i // 3) * (th + 22)
        sheet.paste(Image.fromarray(im).resize((tw, th)), (X, Y + 22)); dr.text((X + 4, Y + 4), lab, fill='black')
    cx0, cy0, cx1, cy1 = r.crop
    sheet.save(out / f'{name}_range.png')
    summary[name] = {k: dict(area_pct=float(100 * (m > .5).mean()), mean=float(m.mean())) for k, m in ms.items()}
    summary[name]['category'] = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta'][ci]
    print(name, summary[name]['category'], {k: round(v['area_pct'], 2) for k, v in summary[name].items() if isinstance(v, dict)}, flush=True)
(out / 'r70_real.json').write_text(json.dumps(summary, indent=1))
