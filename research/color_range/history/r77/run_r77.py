"""R77: WB options seen on corrected images.
(ア / A) range recomputed on the WB-changed image; (イ / I) range computed on the as-shot (camera WB) image and
applied to the WB-changed image. Method F (spot_full, colour only), edit hue +30 deg (ACM P0), x + m (T(x) - x),
no mixing/output layers. Base = R75 stage b (LibRaw camera WB, median luminance -> .18). WB change = Bradford
D50 -> W in ProPhoto linear (r76 wb_consistency), then the same median-.18 exposure match.
usage: python run_r77.py [<out dir>]   (default ResearchData/ShadeWave/runs/r77-wb)
Writes {key}_{warm|cool}_{O|A|I}.jpg (O = WB change only, uncorrected), _{Am|Im}.jpg (8-bit masks), r77_iou.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r76 import wb_consistency as W  # noqa: E402

KEYS = ['yellow', 'IMGP2166', 'IMGP1239', 'IMGP1620']
SHIFTS = {'warm': W.adapt(W.xy_to_XYZ(*W.planck_xy(3500))), 'cool': W.adapt(W.xy_to_XYZ(*W.daylight_xy(8000)))}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else W.D / 'runs/r77-wb'
out.mkdir(parents=True, exist_ok=True)


def expose(x):
    return (x * (.18 / max(float(np.median(x @ W.Y)), 1e-6))).astype(np.float32)


def jpg(name, arr):
    Image.fromarray(arr).save(out / name, quality=90)


def edit(x, m):
    return P.to_display(x + m[..., None] * (P.target_rgb(x, ('acm', dict(hue=1.0))) - x))


rows = {}
for key in KEYS:
    xb = W.stage_image(key, 'b'); h, w = xb.shape[:2]; px = W.eyedropper(key, h, w)
    mI = W.membership(xb, px)['F']
    rows[key] = {}
    for name, M in SHIFTS.items():
        xs = expose((xb @ M.T).astype(np.float32)); mA = W.membership(xs, px)['F']
        jpg(f'{key}_{name}_O.jpg', P.to_display(xs))
        jpg(f'{key}_{name}_A.jpg', edit(xs, mA)); jpg(f'{key}_{name}_I.jpg', edit(xs, mI))
        for t, m in (('Am', mA), ('Im', mI)):
            jpg(f'{key}_{name}_{t}.jpg', np.uint8(np.clip(m * 255 + .5, 0, 255)))
        rows[key][name] = dict(iou=W.iou(mA, mI), area_A=float(100 * (mA > .5).mean()),
                               area_I=float(100 * (mI > .5).mean()))
        print(key, name, {k: round(v, 3) for k, v in rows[key][name].items()}, flush=True)
(out / 'r77_iou.json').write_text(json.dumps(rows, indent=1))
