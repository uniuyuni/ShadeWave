import numpy as np
from scipy.ndimage import distance_transform_edt
from research.color_range.history.r89 import common as C
import cand
np.set_printoptions(precision=2, linewidth=200, suppress=True)
for key in C.RAW:
    x = C.load(key); m, _ = C.rng(x, C.eyedropper(key)); d = distance_transform_edt(m <= .5)
    fl, sup, Yc = cand.iso_floor(x, m); Yi = x @ C.YP; st = np.log2(np.maximum(fl, Yc) / Yc) * C.smooth(sup / .03)
    o = (m < .05) & (d <= 12)
    if key == 'yellow':
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; o &= (xx > 480) & (xx < 560) & (yy > 540) & (yy < 600)
    b = o & (st > .1); q = [.05, .25, .5, .75, .95]
    print(key, 'frac lifted %.2f' % (b.sum() / o.sum()), 'st', np.quantile(st[b], q))
    print('   sup', np.quantile(sup[b], q), ' Yi', np.quantile(Yi[b], q), ' floor', np.quantile(fl[b], q))
    print('   box m r32', np.quantile(C.box(m, 32)[b], q), ' d', np.quantile(d[b], q))
    # area-size of out region: fraction of m<.05 within r=16
    print('   out_frac16', np.quantile(C.box((m < .05).astype(float), 16)[b], q))
