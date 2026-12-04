"""R73a display JPEGs for the chosen variant (long edge 1024, white circle-and-cross at the eyedropper,
dark outline under it so it stays visible on white mask areas).
Images: the N where the chosen mask differs most from the masks the user rejected in round 2
(score = 1 - max IoU vs rejected A-G, recomputed on the same stage-b image; r73a_compare.json).
usage: python research/color_range/history/r73a/make_display.py [<run dir>] [N]
Writes {key}_1_original.jpg, {key}_2_corrected.jpg, {key}_3_mask.jpg, display_list.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r73a import variants as V  # noqa: E402
from research.color_range.history.r76 import wb_consistency as W  # noqa: E402

CHOSEN = 'L0.25_cut'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else W.D / 'runs/r73a'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
J = json.loads((Path(__file__).resolve().parents[1] / 'r70/judgments_round2.json').read_text())['judgments']
cmp_ = json.loads((OUT / 'r73a_compare.json').read_text())

score = {k: 1 - max(d[CHOSEN]['iou'][l] for l in 'ABCDEFG' if l != J[k]) for k, d in cmp_.items()}
keys = sorted(score, key=score.get, reverse=True)[:N]


def mark(arr, px):
    im = Image.fromarray(arr).convert('RGB')
    s = max(im.size) / 1024
    if s != 1:
        im = im.resize((round(im.width / s), round(im.height / s)), Image.LANCZOS)
    x, y = px[0] / s, px[1] / s; r = 14
    d = ImageDraw.Draw(im)
    for col, wd in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=wd)
        d.line([x - 2 * r, y, x + 2 * r, y], fill=col, width=wd); d.line([x, y - 2 * r, x, y + 2 * r], fill=col, width=wd)
    return im


listing = []
for key in keys:
    x = W.stage_image(key, 'b'); h, w = x.shape[:2]; px = W.eyedropper(key, h, w)
    lw, t = V.VARIANTS[CHOSEN]
    m = V.spot_range(cc.prophoto_to_oklab(x), px, lw, t)
    y = x + m[..., None] * (P.target_rgb(x, ('acm', dict(hue=1.0))) - x)
    files = []
    for tag, arr in (('1_original', P.to_display(x)), ('2_corrected', P.to_display(y)),
                     ('3_mask', np.uint8(np.clip(m * 255 + .5, 0, 255)))):
        f = OUT / f'{key}_{tag}.jpg'; mark(arr, px).save(f, quality=92); files.append(str(f))
    listing.append(dict(key=key, judged=J[key], diff_vs_rejected=round(score[key], 3), files=files))
    print(key, round(score[key], 3), flush=True)
(OUT / 'display_list.json').write_text(json.dumps(dict(chosen=CHOSEN, all_scores=score, shown=listing), indent=1))
