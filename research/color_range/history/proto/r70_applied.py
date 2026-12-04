"""Prototype: apply an actual edit through each R70 range method so edges can be judged on the result.

usage: python r70_applied.py <worktree> <RAW dir> <spots json> <out dir> name [name...]
Edit = ACM P0 operation in OKLab, applied as x + m * (T(x) - x) (the 'direct' mix, no layer-2 mixing).
Per image and per operation: row 1 = full frame, row 2/3 = 3x crops at the two places with the most
partial membership (0.1 < m < 0.9 summed over methods), i.e. where edges are judged.
Research code is not changed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

wt, raw, spots_f, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
names = sys.argv[5:]
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(wt))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

RAW = {'_IMG2338': '_IMG2338.DNG', 'yellow': '_DSF9281.RAF', 'IMGP2139': 'IMGP2139.PEF',
       'IMGP2166': 'IMGP2166.PEF', 'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF',
       'IMGP1322': 'IMGP1322.PEF', 'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
METHODS = ['spot', 'spot_ml', 'acm_base', 'acm_adapt', 'spot_norm', 'spot_full']
LABEL = {'spot': 'A', 'spot_ml': 'B', 'acm_base': 'C ACM fixed', 'acm_adapt': 'D ACM adapt',
         'spot_norm': 'E', 'spot_full': 'F'}
OPS = {'hue+1 (30deg)': dict(hue=1.0), 'sat-1': dict(sat=-1.0), 'light-0.7': dict(light=-0.7)}
USER = json.loads(spots_f.read_text())

for name in names:
    x = P.decode_raw(raw / RAW[name]); h, w = x.shape[:2]
    u = USER.get(name) or USER.get(name.lstrip('_'))
    spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
    ms, r, ci = RM.all_methods(x, name, spot=spot)
    # crop centres: most partial membership, two separated places
    part = sum(((m > .1) & (m < .9)).astype(np.float32) for m in ms.values())
    cw, ch = 170, 114
    dens = uniform_filter(part, (ch, cw))
    cents = []
    for _ in range(2):
        yy, xx = np.unravel_index(np.argmax(dens), dens.shape); cents.append((xx, yy))
        dens[max(0, yy - ch):yy + ch, max(0, xx - cw):xx + cw] = -1
    boxes = [(int(np.clip(cx - cw // 2, 0, w - cw)), int(np.clip(cy - ch // 2, 0, h - ch))) for cx, cy in cents]
    for opname, op in OPS.items():
        T = P.target_rgb(x, ('acm', op))
        tiles = [('original', P.to_display(x))] + [(LABEL[k], P.to_display(x + m[..., None] * (T - x))) for k, m in ms.items()]
        TW = 340; TH = int(h * TW / w); HD = 18; n = len(tiles)
        sheet = Image.new('RGB', (TW * n, 22 + (TH + HD) * 3), 'white'); dr = ImageDraw.Draw(sheet)
        dr.text((4, 4), f'{name}  op={opname}  applied as x + m(T(x)-x)  row1 full, rows 2-3 = 2x crops (yellow boxes)', fill='black')
        for i, (lab, im) in enumerate(tiles):
            X = i * TW
            sheet.paste(Image.fromarray(im).resize((TW, TH), Image.LANCZOS), (X, 22 + HD))
            dr.text((X + 4, 22 + 3), lab, fill='black')
            for j, (bx, by) in enumerate(boxes):
                s = TW / w
                dr.rectangle((X + bx * s, 22 + HD + by * s, X + (bx + cw) * s, 22 + HD + (by + ch) * s), outline='yellow')
                Y = 22 + (TH + HD) * (j + 1)
                sheet.paste(Image.fromarray(im[by:by + ch, bx:bx + cw]).resize((TW, int(ch * TW / cw)), Image.NEAREST), (X, Y + HD))
                dr.text((X + 4, Y + 3), f'{lab} crop {j + 1}', fill='black')
        fn = out / f"{name}_{opname.split()[0].replace('+', 'p').replace('-', 'm')}.png"
        sheet.save(fn); print(fn.name, flush=True)
