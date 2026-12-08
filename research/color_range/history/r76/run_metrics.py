"""R76 exp2: compute naturalness metrics for 11 images x 7 methods (A-G) x 3 edits (h,s,v) and compare with user judgments.
usage: python run_metrics.py <RAW dir> <out dir>
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402
from research.color_range.history.r76 import naturalness as N  # noqa: E402

R70 = Path(__file__).resolve().parents[1] / 'r70'
raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
RAW = {'IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF', 'IMGP1241': 'IMGP1241.PEF',
       'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF', 'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF',
       'yellow': '_DSF9281.RAF', 'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
KEYS = ['spot', 'spot_ml', 'acm_base', 'acm_adapt', 'spot_norm', 'spot_full', 'spot_full_l']
LET = dict(zip(KEYS, 'ABCDEFG'))
EDITS = {'h': dict(hue=1.0), 's': dict(sat=float(np.log(.44) / .55)), 'v': dict(light=1.0)}
USER = json.loads((R70 / 'user_spots.json').read_text())

res, t0 = {}, time.time()
for key, f in RAW.items():
    lname = '_IMG2338' if key == 'IMG2338' else key
    x = P.decode_raw(raw / f); h, w = x.shape[:2]
    u = USER.get(lname) or USER.get(key)
    spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
    ms, r, ci = RM.all_methods(x, lname, spot=spot)
    px = RM.spot_pixel(lname, h, w, spot)
    qx = N.disp_to_oklab(P.to_display(x))
    x0, y0 = min(max(px[0], 0), w - 1), min(max(px[1], 0), h - 1)
    seed = np.median(qx[max(y0 - 3, 0):y0 + 4, max(x0 - 3, 0):x0 + 4].reshape(-1, 3), 0)
    Ts = {e: P.target_rgb(x, ('acm', op)) for e, op in EDITS.items()}
    qT = {e: N.disp_to_oklab(P.to_display(T)) for e, T in Ts.items()}
    res[key] = {}
    for k in KEYS:
        m = ms[k].astype(np.float32); res[key][LET[k]] = {}
        for e in EDITS:
            y = x + m[..., None] * (Ts[e] - x)
            res[key][LET[k]][e] = N.all_metrics(qx, N.disp_to_oklab(P.to_display(y)), qT[e], m, seed)
    print(key, f'{time.time() - t0:.0f}s', flush=True)
(out / 'metrics_raw.json').write_text(json.dumps(res, indent=1))
print(f'metrics done in {time.time() - t0:.0f}s')
