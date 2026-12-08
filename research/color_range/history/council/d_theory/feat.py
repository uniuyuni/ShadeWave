import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter as gf, maximum_filter, map_coordinates
from research.color_range.history.r89 import common as C, candidates as K
import cand
np.set_printoptions(precision=2, linewidth=200, suppress=True)
def feats(key):
    x = C.load(key); m, _ = C.rng(x, C.eyedropper(key)); Y = x @ C.YP
    d, idx = distance_transform_edt(m <= .5, return_indices=True)
    y = K.wgf_n(x, m); st = np.log2(np.maximum(y @ C.YP, 1e-6) / Y) - np.log2(np.maximum(C.apply_current(x, m) @ C.YP, 1e-6) / Y)
    F, B, mF, a, res, sep, dF, pur = cand.alpha_cap(x, m)
    lY = np.log2(np.maximum(Y, 1e-4)); gy, gx = np.gradient(gf(lY, 1.)); g = np.hypot(gx, gy)
    f = {}
    f['a_pureB'] = a; f['pur6'] = pur
    f['gradmax6'] = maximum_filter(g, 13)                    # stops/px, sharpest edge within 6 px
    f['grad_here'] = g
    f['m_box16'] = C.box(m, 16); f['m_box32'] = C.box(m, 32)
    f['in_frac16'] = C.box((m > .5).astype(float), 16)
    # colour distance to local F (normalised), and its outward ramp slope
    dFc = np.sqrt(((x - F) ** 2).sum(-1)) / np.maximum(F @ C.YP, 1e-3); f['dF'] = dFc
    ds = gf(d, 2); ny, nx = np.gradient(ds); nn = np.hypot(nx, ny) + 1e-9; ny, nx = ny / nn, nx / nn
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]].astype(float); s = gf(dFc, 1.5)
    out6 = map_coordinates(s, [yy + 6 * ny, xx + 6 * nx], order=1, mode='nearest'); in6 = map_coordinates(s, [yy - 6 * ny, xx - 6 * nx], order=1, mode='nearest')
    f['ramp_out'] = (out6 - s) / np.maximum(s, 1e-3)         # colour keeps moving away from F going outward
    f['ramp_sym'] = (out6 - s) / (np.abs(s - in6) + np.abs(out6 - s) + 1e-3)
    # sharpness of the image at the nearest range boundary point
    bg = maximum_filter(g, 7)[idx[0], idx[1]]; f['grad_at_boundary'] = bg
    gm = np.hypot(*np.gradient(gf(m, 1.))); f['mgrad_at_boundary'] = maximum_filter(gm, 7)[idx[0], idx[1]]
    return x, m, d, st, f
res = {}
for key in C.RAW:
    x, m, d, st, f = feats(key); o = (m < .05) & (d <= 12)
    if key == 'yellow':
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; o &= (xx > 480) & (xx < 560) & (yy > 540) & (yy < 600) & (st > .1)
    else: o &= st > .1
    print(key, 'n', o.sum(), 'st mean %.2f' % st[o].mean())
    for k, v in f.items(): print('  %-18s' % k, np.quantile(v[o], [.05, .25, .5, .75, .95]))
