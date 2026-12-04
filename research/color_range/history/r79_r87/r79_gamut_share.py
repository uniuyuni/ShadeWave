import sys, types, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, '/home/user/ShadeWave')
src = Path('/home/user/ShadeWave/research/color_range/history/r76/wb_consistency.py').read_text()
src = src.replace("OUT.mkdir(parents=True, exist_ok=True)", "").replace("D = Path('/Users/uniuyuni/ResearchData/ShadeWave')", "D = Path('/mnt/user-data/uploads/ShadeWave')")
mod = types.ModuleType('w'); mod.__file__ = '/home/user/ShadeWave/research/color_range/history/r76/wb_consistency.py'
exec(compile(src[:src.index('def exp_A')] + src[src.index('# ---------------------------------------------------------------- B: real'):src.index('def exp_B')], 'w', 'exec'), mod.__dict__)
from research.color_range.history.r68 import pure as P
from research.color_range.history.r70 import range_methods as RM
from research.color_common import oklab as cc
out = Path(sys.argv[1]); spots = {}
from scipy.ndimage import uniform_filter as uf
R, EPS = int(sys.argv[3]), float(sys.argv[4])
def guided(I, p, r, eps):
    k = 2 * r + 1; mI, mp = uf(I, k), uf(p, k)
    a = (uf(I * p, k) - mI * mp) / (uf(I * I, k) - mI * mI + eps); b = mp - a * mI
    return uf(a, k) * I + uf(b, k)
def guided3(G, p, r, eps):
    k = 2 * r + 1; f = lambda z: uf(z, k)
    mG = np.stack([f(G[..., i]) for i in range(3)], -1); mp = f(p)
    cov = np.stack([f(G[..., i] * p) - mG[..., i] * mp for i in range(3)], -1)
    V = np.empty(G.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            V[..., i, j] = V[..., j, i] = f(G[..., i] * G[..., j]) - mG[..., i] * mG[..., j]
    V += eps * np.eye(3)
    a = np.linalg.solve(V, cov[..., None])[..., 0]; b = mp - (a * mG).sum(-1)
    A = np.stack([f(a[..., i]) for i in range(3)], -1)
    return (A * G).sum(-1) + f(b)
G3 = lambda q, m0: guided3((q * np.array([1, 2, 2])).astype(np.float64), m0.astype(np.float64), R, EPS).clip(0, 1).astype(np.float32)
for key in sys.argv[2].split(','):
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    p99 = float(np.percentile(x @ mod.Y, 99))
    if p99 > 10: x = (x * (1.5 / p99)).astype(np.float32)
    px = mod.eyedropper(key, h, w); q = cc.prophoto_to_oklab(x)
    m = G3(q, RM.spot_full(q, px, l_weight=.25)); inm = m > .5
    xs0 = x @ P.PROPHOTO_TO_SRGB.T
    out0 = ((xs0 < -1e-4) | (xs0 > 1)).any(-1)
    for name, op in {'sat+1.5': dict(sat=1.5), 'sat+1': dict(sat=1.0), 'hue+1': dict(hue=1.0)}.items():
        y = x + m[..., None] * (P.target_rgb(x, ('acm', op)) - x)
        ys = y @ P.PROPHOTO_TO_SRGB.T
        o = ((ys < -1e-4) | (ys > 1)).any(-1) & ~out0
        print(key, name, f'range {100*inm.mean():.1f}%  newly out of sRGB: {100*o.mean():.2f}% of image, {100*o[inm].mean():.1f}% of range; already out before {100*out0[inm].mean():.1f}% of range', flush=True)
