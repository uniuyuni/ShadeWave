"""R75: does the range judgement depend on where in the pipeline the range is computed?

usage: python run_r75.py <RAW dir> <stage-c npy dir> <out dir> <spots json>
Stages (range AND edit are computed on the stage's own image; all shown with the same display transform):
  a  LibRaw default (daylight WB) linear ProPhoto = r68 pure.decode_raw (where R68-R74 ran)
  b  LibRaw camera WB, then exposure scaled so the median luminance is 0.18 (mid-grey match)
  c  ShadeWave's own pipeline, default params + its WB/auto exposure, captured just before the HLS block
     (capture_shadewave.py, run in the app's pixi env)
Methods: F = spot_full (colour only), G = spot_full l_weight=.5 (+ lightness). Same eyedropper fractions in every stage.
Edits (ACM P0 in OKLab, applied as x + m (T(x) - x)): h = hue +30 deg (u=1), s = chroma x0.44 (u=ln(.44)/.55),
v = lightness u=+1.
Outputs <out>/{key}_{stage}_{F|G}_m.jpg (mask, 8-bit grey), _{h|s|v}.jpg, {key}_{stage}_O.jpg, r75_areas.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf, zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

raw, cdir, out, spots_f = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
RAW = {'yellow': '_DSF9281.RAF', 'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF', 'IMGP1620': 'IMGP1620.PEF',
       'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF', 'IMG2338': '_IMG2338.DNG', 'IMGP1241': 'IMGP1241.PEF',
       'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF', 'IMGP1508': 'IMGP1508.PEF'}
LAYER_NAME = {'IMG2338': '_IMG2338'}  # r68/r70 tables use the leading underscore
USER = json.loads(spots_f.read_text())
EDITS = {'h': dict(hue=1.0), 's': dict(sat=float(np.log(.44) / .55)), 'v': dict(light=1.0)}
Y = np.array([0.2880402, 0.7118741, 0.0000857], np.float32)  # ProPhoto (D50) luminance row


def decode_camwb(path, long_edge=1024):
    import rawpy
    with rawpy.imread(str(path)) as r:
        a = r.postprocess(output_bps=16, output_color=rawpy.ColorSpace.ProPhoto, no_auto_bright=True, gamma=(1, 1),
                          use_camera_wb=True)
    x = a.astype(np.float32) / 65535
    s = long_edge / max(x.shape[:2])
    x = zoom(gf(x, (.5 / s, .5 / s, 0)), (s, s, 1), order=1).astype(np.float32)
    return (x * (.18 / max(float(np.median(x @ Y)), 1e-6))).astype(np.float32)


def stage_image(key, stage):
    f = raw / RAW[key]
    if stage == 'a':
        return P.decode_raw(f)
    if stage == 'b':
        return decode_camwb(f)
    return np.load(cdir / f'{Path(RAW[key]).stem}_c.npy').astype(np.float32)


def eyedropper(key, h, w):
    name = LAYER_NAME.get(key, key)
    u = USER.get(name) or USER.get(key)
    spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
    return RM.spot_pixel(name, h, w, spot)


def jpg(path, arr):
    Image.fromarray(arr).save(path, quality=92)


areas, t0 = {}, time.time()
for key in RAW:
    areas[key] = {}
    for stage in 'abc':
        x = stage_image(key, stage); h, w = x.shape[:2]
        q = RM.cc.prophoto_to_oklab(x); px = eyedropper(key, h, w)
        jpg(out / f'{key}_{stage}_O.jpg', P.to_display(x))
        row = dict(shape=[h, w], seed_px=list(px), median_Y=float(np.median(x @ Y)))
        for meth, lw in (('F', 0.0), ('G', .5)):
            m = RM.spot_full(q, px, l_weight=lw)
            jpg(out / f'{key}_{stage}_{meth}_m.jpg', np.uint8(np.clip(m * 255 + .5, 0, 255)))
            for e, op in EDITS.items():
                T = P.target_rgb(x, ('acm', op))
                jpg(out / f'{key}_{stage}_{meth}_{e}.jpg', P.to_display(x + m[..., None] * (T - x)))
            row[meth] = dict(area_pct=float(100 * (m > .5).mean()), mean=float(m.mean()))
        areas[key][stage] = row
        print(key, stage, f"F {row['F']['area_pct']:.2f}  G {row['G']['area_pct']:.2f}  medY {row['median_Y']:.3f}", flush=True)
(out / 'r75_areas.json').write_text(json.dumps(areas, indent=1))
print(f'done in {time.time() - t0:.0f}s')
