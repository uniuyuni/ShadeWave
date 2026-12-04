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
P.to_display(np.zeros((2, 2, 3), np.float32))  # puts R67 deps on sys.path
from experiment import W
from gamut_reference import N
from output_mapping import perceptual_y, radial
def enc(v):
    v = np.clip(v, 0, 1); return np.uint8(np.rint(np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055) * 255))
def chunk(f, s): return np.concatenate([f(s[i:i + 64]) for i in range(0, s.shape[0], 64)])
MAPS = {'R': lambda s: radial(s, W), 'C': lambda s: np.clip(s, 0, 1), 'P': lambda s: perceptual_y(s, W, N)}
for key in sys.argv[2].split(','):
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    px = mod.eyedropper(key, h, w); q = cc.prophoto_to_oklab(x)
    m = G3(q, RM.spot_full(q, px, l_weight=.25))
    y = x + m[..., None] * (P.target_rgb(x, ('acm', dict(sat=1.0))) - x)
    xs, ys = (x @ P.PROPHOTO_TO_SRGB.T).astype(np.float64), (y @ P.PROPHOTO_TO_SRGB.T).astype(np.float64)
    for t, f in MAPS.items():
        Image.fromarray(enc(chunk(f, xs))).save(out / f'{key}_{t}_O.jpg', quality=90)
        Image.fromarray(enc(chunk(f, ys))).save(out / f'{key}_{t}_E.jpg', quality=90)
    print(key, px, w, h, flush=True)
