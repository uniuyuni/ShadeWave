"""Helper: show IMGP1322 / IMG2338 with the R73b one-point range to choose second points (grid overlay)."""
import sys
from pathlib import Path
import numpy as np
from PIL import ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r78 import common as C  # noqa
from research.color_range.history.r73a import variants as V  # noqa
for key in sys.argv[1:]:
    x = C.image(key); h, w = x.shape[:2]; px = C.W.eyedropper(key, h, w)
    q = C.cc.prophoto_to_oklab(x)
    m = C.smooth_range(V.spot_range(q, px, .25), q)
    disp = C.P.to_display(x)
    mk = np.uint8(np.clip(m * 255, 0, 255))
    both = np.concatenate([disp, np.repeat(mk[..., None], 3, -1)], 1)
    im = C.mark(both, [px]); d = ImageDraw.Draw(im)
    for gx in range(0, 2 * w, 64): d.line([gx, 0, gx, h], fill=(255, 0, 0))
    for gy in range(0, h, 64): d.line([0, gy, 2 * w, gy], fill=(255, 0, 0)); d.text((2, gy + 2), str(gy), fill=(255, 255, 0))
    for gx in range(0, w, 64): d.text((gx + 2, 2), str(gx), fill=(255, 255, 0))
    im.save(C.OUT / f'pick_{key}.jpg', quality=88); print(key, w, h, px)
