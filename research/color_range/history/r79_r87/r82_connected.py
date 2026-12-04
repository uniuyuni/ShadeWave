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
def gain_op(x, stops=1.6, knee=.7):
    y = x * 2 ** stops; Yv = np.maximum(y @ mod.Y, 1e-6)
    t = np.where(Yv > knee, knee + (1 - knee) * np.tanh((Yv - knee) / (1 - knee)), Yv)
    return (y * (t / Yv)[..., None]).astype(np.float32)
SPOTS = {}
def wide_full(q, px, t, half=3):
    # R70 spot_full with a width knob t: lightness weight .25(1-t); hue width x(1+2t); chroma ratio sigma 1.7^(1+t); weak-tail cut eased
    h, w = q.shape[:2]; x0, y0 = px
    patch = q[y0-half:y0+half+1, x0-half:x0+half+1].reshape(-1, 3); seed = np.median(patch, 0)
    Ls, Cs = float(seed[0]), float(np.hypot(seed[1], seed[2]))
    sL = max(.06, 2.5 * float(patch[:, 0].std())); zl = (q[..., 0] - Ls) / sL
    C = np.hypot(q[..., 1], q[..., 2])
    hs_ = float(np.degrees(np.arctan2(seed[2], seed[1])) % 360)
    hp = RM._hue_deg(patch[None])[0]
    hw = max(8.0, 2.5 * float(np.sqrt(np.mean(RM._cdist(hp, hs_) ** 2)))) * (1 + t)
    zc = np.log(np.maximum(C, 1e-6) / Cs) / ((1 + .5 * t) * np.log(1.7))
    zh = RM._cdist(RM._hue_deg(q), hs_) / hw
    m = np.exp(-.5 * (zc ** 2 + zh ** 2 + .25 * (1 - t) * zl ** 2)) * RM.smooth((C - .0125) / .0125)
    c0 = .08 * (1 - .6 * t); m = m * RM.smooth((m - c0) / .17)
    ref = float(np.quantile(m[y0-half:y0+half+1, x0-half:x0+half+1], .5))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
from skimage.graph import MCP_Geometric
from scipy.ndimage import gaussian_filter as gfl
def connected(q, px, m_wide, tau):
    # geodesic cost: squared local colour step (abrupt edges cost a lot, gradual shading little) + tiny base
    qs = np.stack([gfl(q[..., i], 1.0) for i in range(3)], -1)
    gy = np.diff(qs, axis=0, append=qs[-1:]); gx = np.diff(qs, axis=1, append=qs[:, -1:])
    g2 = (gy ** 2).sum(-1) + (gx ** 2).sum(-1)
    cost = g2 / .02 ** 2 + .002
    D, _ = MCP_Geometric(cost).find_costs([(px[1], px[0])])
    return (m_wide * np.exp(-.5 * (D / tau) ** 2)).astype(np.float32), D
for key in sys.argv[2].split(','):
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    p99 = float(np.percentile(x @ mod.Y, 99))
    if p99 > 10: x = (x * (1.5 / p99)).astype(np.float32)
    px = mod.eyedropper(key, h, w); q = cc.prophoto_to_oklab(x)
    base = wide_full(q, px, 0); wide = wide_full(q, px, 1.0)
    Image.fromarray(P.to_display(x)).save(out / f'{key}_O.jpg', quality=90)
    T = {'H': P.target_rgb(x, ('acm', dict(hue=1.0))), 'S': P.target_rgb(x, ('acm', dict(sat=1.0))), 'G': gain_op(x)}
    for i, tau in enumerate([0] + [float(v) for v in sys.argv[5].split(',')]):
        m0 = base if tau == 0 else np.maximum(base, connected(q, px, wide, tau)[0])
        m = G3(q, m0); D = np.zeros(1)
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f'{key}_{i}_M.jpg', quality=90)
        for k, Tx in T.items():
            Image.fromarray(P.to_display(x + m[..., None] * (Tx - x))).save(out / f'{key}_{i}_{k}.jpg', quality=90)
        print(key, tau, f'area {100*(m>.5).mean():.1f}  D pct50/90 {np.percentile(D,50):.1f} {np.percentile(D,90):.1f}', flush=True)
