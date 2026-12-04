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
for key in sys.argv[2].split(','):
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    p99 = float(np.percentile(x @ mod.Y, 99))
    if p99 > 10: x = (x * (1.5 / p99)).astype(np.float32)
    print(key, 'p99', round(p99, 2))
    px = mod.eyedropper(key, h, w)
    q = cc.prophoto_to_oklab(x)
    m0 = RM.spot_full(q, px, l_weight=.25); mF = mG = m0
    m = guided3((q * np.array([1, 2, 2])).astype(np.float64), m0.astype(np.float64), R, EPS).clip(0, 1).astype(np.float32)
    sp = float(np.abs(m0 - uf(m0, 5)).mean()); sp2 = float(np.abs(m - uf(m, 5)).mean())
    print(key, 'speckle', round(sp, 4), '->', round(sp2, 4))
    rot = key == 'IMGP1620'
    ims = {'O': P.to_display(x), 'M': (np.clip(m, 0, 1) * 255).astype(np.uint8)}
    for t, op in {'H': dict(hue=1.0), 'S': dict(sat=-1.5), 'V': dict(light=1.0)}.items():
        ims[t] = P.to_display(x + m[..., None] * (P.target_rgb(x, ('acm', op)) - x))
    for t, a in ims.items():
        im = Image.fromarray(a)
        if rot: im = im.rotate(180)
        im.save(out / f'{key}_{t}.jpg', quality=90)
    fx, fy = px[1] / w, px[0] / h
    spots[key] = [round(1 - fx, 4), round(1 - fy, 4)] if rot else [round(fx, 4), round(fy, 4)]
    a = lambda z: 100 * (z > .5).mean()
    print(key, w, h, px, f'area L.25 {a(m):.1f} F {a(mF):.1f} G {a(mG):.1f}', flush=True)
print(json.dumps(spots))
