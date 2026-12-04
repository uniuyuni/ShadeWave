"""R76 exp1: is it right that the range changes with white balance? (F = spot_full, G = + lightness .5)
usage: python wb_consistency.py   (paths default to the research data dirs)
WB shift = Bradford adaptation D50 -> W (in ProPhoto linear) applied to the image: the scene lit by W and NOT
corrected. The eyedropper pixel keeps its coordinates (the user re-picks the same thing on the shifted display).
A: synthetic ground truth (r69 cases x 2 sources, seed 1).  B: real images, stages a/b/c.  C: display-encoded input.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter as gf, zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

D = Path('/Users/uniuyuni/ResearchData/ShadeWave')
RAWD, CD, OUT = D / 'inputs', D / 'runs/r75-placement/_c', D / 'runs/r76/exp1'
SPOTS = Path(__file__).resolve().parents[1] / 'r70/user_spots.json'
OUT.mkdir(parents=True, exist_ok=True)
RAW = {'yellow': '_DSF9281.RAF', 'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF', 'IMGP1620': 'IMGP1620.PEF',
       'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF', 'IMG2338': '_IMG2338.DNG', 'IMGP1241': 'IMGP1241.PEF',
       'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF', 'IMGP1508': 'IMGP1508.PEF'}
LAYER_NAME = {'IMG2338': '_IMG2338'}
USER = json.loads(SPOTS.read_text())
Y = np.array([0.2880402, 0.7118741, 0.0000857], np.float32)

# ---------------------------------------------------------------- Bradford WB shifts (ProPhoto linear)
BRAD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
P2X = cc.PROPHOTO_TO_XYZ_D50
D50_XYZ = P2X @ np.ones(3)  # ProPhoto white (1,1,1) = D50


def xy_to_XYZ(x, y): return np.array([x / y, 1, (1 - x - y) / y])
def planck_xy(T):  # Kang et al. 2002, 1667-25000 K
    x = (-.2661239e9 / T**3 - .2343589e6 / T**2 + .8776956e3 / T + .179910) if T <= 4000 else \
        (-3.0258469e9 / T**3 + 2.1070379e6 / T**2 + .2226347e3 / T + .240390)
    y = (-1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - .20219683) if T <= 2222 else \
        (-.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - .16748867) if T <= 4000 else \
        (3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - .37001483)
    return x, y
def daylight_xy(T):  # CIE daylight locus, 4000-25000 K
    x = (-4.6070e9 / T**3 + 2.9678e6 / T**2 + .09911e3 / T + .244063) if T <= 7000 else \
        (-2.0064e9 / T**3 + 1.9018e6 / T**2 + .24748e3 / T + .237040)
    return x, -3 * x**2 + 2.870 * x - .275
def uv_to_xy(u, v): d = 2 * u - 8 * v + 4; return 3 * u / d, 2 * v / d
def xy_to_uv(x, y): d = -2 * x + 12 * y + 3; return 4 * x / d, 6 * y / d


def adapt(W_XYZ):
    """ProPhoto linear matrix: scene lit by white W_XYZ (Y=1), calibrated so D50 grey stays at Y-scale 1."""
    g = (BRAD @ W_XYZ) / (BRAD @ D50_XYZ)
    M = np.linalg.inv(P2X) @ np.linalg.inv(BRAD) @ np.diag(g) @ BRAD @ P2X
    return M.astype(np.float32)


u50, v50 = xy_to_uv(*(D50_XYZ[:2] / D50_XYZ.sum()))
SHIFTS = {'2800K': adapt(xy_to_XYZ(*planck_xy(2800))), '4000K': adapt(xy_to_XYZ(*planck_xy(4000))),
          '6500K': adapt(xy_to_XYZ(*daylight_xy(6500))), '10000K': adapt(xy_to_XYZ(*daylight_xy(10000))),
          'green+.01': adapt(xy_to_XYZ(*uv_to_xy(u50, v50 + .01))), 'magenta-.01': adapt(xy_to_XYZ(*uv_to_xy(u50, v50 - .01)))}
SHIFT_ORDER = list(SHIFTS)


def shift(x, k): return (x @ SHIFTS[k].T).astype(np.float32)
def unshift(x, k): return (x @ np.linalg.inv(SHIFTS[k].astype(np.float64)).T.astype(np.float32)).astype(np.float32)
def grayworld(x):
    m = x.reshape(-1, 3).mean(0); g = (x @ Y).mean() / m
    return (x * g).astype(np.float32)  # keeps mean luminance


def membership(x, px):
    q = cc.prophoto_to_oklab(x)
    return {'F': RM.spot_full(q, px, l_weight=0.0), 'G': RM.spot_full(q, px, l_weight=.5)}


def iou(a, b):
    a, b = a > .5, b > .5; u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ---------------------------------------------------------------- A: synthetic
def exp_A():
    mats = S.materials(RAWD)
    rows = []
    conds = ['none'] + [f'{k}' for k in SHIFT_ORDER]
    for src in S.SOURCES:
        for case in S.CASES:
            c = S.make(case, mats[src], seed=1)
            h, w = c.I.shape[:2]; px = RM.spot_pixel('synthetic', h, w, c.spot)
            truth = c.alpha
            for k in [None] + SHIFT_ORDER:
                imgs = {'none': c.I} if k is None else {'shifted': shift(c.I, k), 'shift+exact': unshift(shift(c.I, k), k),
                                                        'shift+graywld': grayworld(shift(c.I, k))}
                for cond, x in imgs.items():
                    for meth, m in membership(x, px).items():
                        rows.append(dict(src=src, case=case, shift=k or 'none', cond=cond, meth=meth,
                                         iou=iou(m, truth), core=float(m[truth >= .98].mean()),
                                         leak=float(m[truth <= .02].mean())))
    return rows


# ---------------------------------------------------------------- B: real
def decode_camwb(path, long_edge=1024):
    import rawpy
    with rawpy.imread(str(path)) as r:
        a = r.postprocess(output_bps=16, output_color=rawpy.ColorSpace.ProPhoto, no_auto_bright=True, gamma=(1, 1),
                          use_camera_wb=True)
    x = a.astype(np.float32) / 65535
    s = long_edge / max(x.shape[:2])
    x = zoom(gf(x, (.5 / s, .5 / s, 0)), (s, s, 1), order=1).astype(np.float32)
    return (x * (.18 / max(float(np.median(x @ Y)), 1e-6))).astype(np.float32)


def stage_image(key, st):
    f = RAWD / RAW[key]
    if st == 'a': return P.decode_raw(f)
    if st == 'b': return decode_camwb(f)
    return np.load(CD / f'{Path(RAW[key]).stem}_c.npy').astype(np.float32)


def eyedropper(key, h, w):
    name = LAYER_NAME.get(key, key); u = USER.get(name) or USER.get(key)
    return RM.spot_pixel(name, h, w, (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None)


def exp_B():
    rows, shifts = [], []
    for key in RAW:
        M, Q = {}, {}
        for st in 'abc':
            x = stage_image(key, st); h, w = x.shape[:2]; px = eyedropper(key, h, w)
            M[st] = membership(x, px); Q[st] = (cc.prophoto_to_oklab(x), x.shape, px)
            if st == 'c': xc, pxc = x, px
        q = Q['c'][0]; L_, C_ = q[..., 0], np.hypot(q[..., 1], q[..., 2])
        cat = np.where(C_ < .03, 0, np.where(L_ < .3, 1, 2))  # 0 low-chroma, 1 dark (C>=.03), 2 chromatic
        for meth in 'FG':
            r = dict(key=key, meth=meth, shape_match=all(Q[s][1] == Q['c'][1] for s in 'ab'),
                     area={s: float(100 * (M[s][meth] > .5).mean()) for s in 'abc'})
            if r['shape_match']:
                r.update(iou_ab=iou(M['a'][meth], M['b'][meth]), iou_ac=iou(M['a'][meth], M['c'][meth]),
                         iou_bc=iou(M['b'][meth], M['c'][meth]))
                for s in 'ab':
                    ch = np.abs(M[s][meth] - M['c'][meth]) > .3
                    r[f'chg_{s}c_n'] = int(ch.sum())
                    r[f'chg_{s}c_share'] = [float((ch & (cat == i)).sum() / max(ch.sum(), 1)) for i in range(3)]
                    r[f'chg_{s}c_rate'] = [float((ch & (cat == i)).sum() / max((cat == i).sum(), 1)) for i in range(3)]
            r['cat_base'] = [float((cat == i).mean()) for i in range(3)]
            rows.append(r)
        for k in SHIFT_ORDER:
            xs = shift(xc, k)
            for cond, x in {'shifted': xs, 'shift+graywld': grayworld(xs)}.items():
                m = membership(x, pxc)
                for meth in 'FG':
                    shifts.append(dict(key=key, shift=k, cond=cond, meth=meth, iou_vs_c=iou(m[meth], M['c'][meth]),
                                       area_ratio=float((m[meth] > .5).sum() / max((M['c'][meth] > .5).sum(), 1))))
        # C: display-encoded c treated as linear (what happens if to_display output feeds OKLab)
        disp = P.to_display(xc).astype(np.float32) / 255
        md = membership((disp @ P.SRGB_TO_PROPHOTO.T).astype(np.float32), pxc)
        for meth in 'FG':
            shifts.append(dict(key=key, shift='display', cond='display-as-linear', meth=meth,
                               iou_vs_c=iou(md[meth], M['c'][meth]),
                               area_ratio=float((md[meth] > .5).sum() / max((M['c'][meth] > .5).sum(), 1))))
        print(key, flush=True)
    return rows, shifts


if __name__ == '__main__':
    t0 = time.time()
    A = exp_A(); tA = time.time() - t0
    B, Bs = exp_B()
    (OUT / 'A_synthetic.json').write_text(json.dumps(A, indent=1))
    (OUT / 'B_stages.json').write_text(json.dumps(B, indent=1))
    (OUT / 'B_shift.json').write_text(json.dumps(Bs, indent=1))
    print(f'A {tA:.0f}s, total {time.time() - t0:.0f}s')
