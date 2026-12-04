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
SECOND = {'IMGP1322': (560, 560), 'IMG2338': (440, 310)}
G3 = lambda q, m0: guided3((q * np.array([1, 2, 2])).astype(np.float64), m0.astype(np.float64), R, EPS).clip(0, 1).astype(np.float32)
def gain_op(x, stops=1.0, knee=.7):
    # exposure-style lightness: constant ratio (keeps highlight differences), soft shoulder above knee
    y = x * 2 ** stops; Yv = np.maximum(y @ mod.Y, 1e-6)
    t = np.where(Yv > knee, knee + (1 - knee) * np.tanh((Yv - knee) / (1 - knee)), Yv)
    return (y * (t / Yv)[..., None]).astype(np.float32)
def lc(img, m):
    Y = np.log2(np.maximum(img @ mod.Y, 1e-5)); from scipy.ndimage import gaussian_filter
    d = Y - gaussian_filter(Y, 6); w = m > .5
    return float(d[w].std())
for key in sys.argv[2].split(','):
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    p99 = float(np.percentile(x @ mod.Y, 99))
    if p99 > 10: x = (x * (1.5 / p99)).astype(np.float32)
    px = mod.eyedropper(key, h, w); q = cc.prophoto_to_oklab(x)
    m1 = RM.spot_full(q, px, l_weight=.25)
    sets = {'1': m1}
    if key in SECOND: sets['2'] = np.maximum(m1, RM.spot_full(q, SECOND[key], l_weight=.25))
    for tag, m0 in sets.items():
        m = G3(q, m0)
        ims = {'O': P.to_display(x), 'M': (m * 255).astype(np.uint8)}
        for t, op in {'H': dict(hue=1.0), 'S': dict(sat=-1.5), 'V': dict(light=1.0)}.items():
            ims[t] = P.to_display(x + m[..., None] * (P.target_rgb(x, ('acm', op)) - x))
        xV = x + m[..., None] * (P.target_rgb(x, ('acm', dict(light=1.0))) - x)
        xG = x + m[..., None] * (gain_op(x, 1.6) - x)
        ims['G'] = P.to_display(xG)
        print(key, tag, 'local contrast (stops) orig', round(lc(x, m), 3), 'logit', round(lc(xV, m), 3), 'gain', round(lc(xG, m), 3),
              'mean lift logit', round(float(np.log2((xV @ mod.Y)[m > .5].mean() / (x @ mod.Y)[m > .5].mean())), 2),
              'gain', round(float(np.log2((xG @ mod.Y)[m > .5].mean() / (x @ mod.Y)[m > .5].mean())), 2))
        for t, a in ims.items(): Image.fromarray(a).save(out / f'{key}_{tag}_{t}.jpg', quality=90)
        print(key, tag, px, f'area {100 * (m > .5).mean():.1f}', flush=True)
