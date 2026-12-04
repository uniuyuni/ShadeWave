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
R, EPS = 8, 1e-3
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
def wide_full(q, px, t, half=3, nu=None):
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
    z2 = zc ** 2 + zh ** 2 + .25 * (1 - t) * zl ** 2
    m = (np.exp(-.5 * z2) if nu is None else (1 + z2 / (2 * nu)) ** (-nu)) * RM.smooth((C - .0125) / .0125)
    c0 = .08 * (1 - .6 * t); m = m * RM.smooth((m - c0) / .17)
    ref = float(np.quantile(m[y0-half:y0+half+1, x0-half:x0+half+1], .5))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
def gain_op(x, stops=1.6, knee=.7):
    y = x * 2 ** stops; Yv = np.maximum(y @ mod.Y, 1e-6)
    t = np.where(Yv > knee, knee + (1 - knee) * np.tanh((Yv - knee) / (1 - knee)), Yv)
    return (y * (t / Yv)[..., None]).astype(np.float32)
def seed_of(p, half=3):
    patch = q[p[1]-half:p[1]+half+1, p[0]-half:p[0]+half+1].reshape(-1, 3); sd = np.median(patch, 0)
    hs_ = float(np.degrees(np.arctan2(sd[2], sd[1])) % 360); hp = RM._hue_deg(patch[None])[0]
    return dict(L=float(sd[0]), C=float(np.hypot(sd[1], sd[2])), h=hs_, sL=max(.06, 2.5 * float(patch[:, 0].std())),
                hw=max(8.0, 2.5 * float(np.sqrt(np.mean(RM._cdist(hp, hs_) ** 2)))))
def hill(s):
    C = np.hypot(q[..., 1], q[..., 2])
    z2 = (np.log(np.maximum(C, 1e-6) / s['C']) / np.log(1.7)) ** 2 + (RM._cdist(RM._hue_deg(q), s['h']) / s['hw']) ** 2 + .25 * ((q[..., 0] - s['L']) / s['sL']) ** 2
    return np.exp(-.5 * z2) * RM.smooth((C - .0125) / .0125)
def segment(p1, p2, n=9):
    a, b = seed_of(p1), seed_of(p2); dh = ((b['h'] - a['h'] + 180) % 360) - 180
    ms = []
    for u in np.linspace(0, 1, n):
        s = dict(L=a['L'] + u * (b['L'] - a['L']), C=float(np.exp(np.log(a['C']) + u * np.log(b['C'] / a['C']))), h=(a['h'] + u * dh) % 360,
                 sL=a['sL'] + u * (b['sL'] - a['sL']), hw=a['hw'] + u * (b['hw'] - a['hw']))
        ms.append(hill(s))
    m = np.maximum.reduce(ms); m = m * RM.smooth((m - .08) / .17)
    ref = float(np.median(m[p1[1]-3:p1[1]+4, p1[0]-3:p1[0]+4]))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
def segment_seeds(a, b, p1, n=9):
    dh = ((b['h'] - a['h'] + 180) % 360) - 180; ms = []
    for u in np.linspace(0, 1, n):
        s = dict(L=a['L'] + u * (b['L'] - a['L']), C=float(np.exp(np.log(a['C']) + u * np.log(b['C'] / a['C']))), h=(a['h'] + u * dh) % 360,
                 sL=a['sL'] + u * (b['sL'] - a['sL']), hw=a['hw'] + u * (b['hw'] - a['hw']))
        ms.append(hill(s))
    m = np.maximum.reduce(ms); m = m * RM.smooth((m - .08) / .17)
    ref = float(np.median(m[p1[1]-3:p1[1]+4, p1[0]-3:p1[0]+4]))
    return np.clip(m / max(ref, 1e-6), 0, 1).astype(np.float32)
def shade_slider(p1, t, kL=.45, kC=.45, hwk=0.0):
    a = seed_of(p1); b = dict(a); b['L'] = a['L'] * (1 - kL * t); b['C'] = a['C'] * (1 - kC * t); b['hw'] = a['hw'] * (1 + hwk * t)
    return segment_seeds(a, b, p1)
SECOND = {'IMGP2139': (580, 320), 'IMGP1322': (560, 560), 'IMG2338': (440, 310)}
LW = .25
def iou(a, b): a, b = a > .5, b > .5; return (a & b).sum() / max((a | b).sum(), 1)
def gain_op2(x, stops=1.6, knee=.7):
    y = x * 2 ** stops; Yv = np.maximum(y @ mod.Y, 1e-6)
    t = np.where(Yv > knee, knee + (1 - knee) * np.tanh((Yv - knee) / (1 - knee)), Yv)
    return (y * (t / Yv)[..., None]).astype(np.float32)

import json
LABEL = {'yellow':'黄葉 (_DSF9281)','red':'赤 (IMGP1299)','glass':'ガラス (_DSF9353)','IMG2338':'木の実 (_IMG2338)'}
meta = []
for key in mod.RAW:
    x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]
    p99 = float(np.percentile(x @ mod.Y, 99))
    if p99 > 10: x = (x * (1.5 / p99)).astype(np.float32)
    px = mod.eyedropper(key, h, w); q = cc.prophoto_to_oklab(x)
    code = np.clip(np.rint((np.log2(np.maximum(x, 2.0**-20)) + 20) * (65535 / 30)), 0, 65535).astype('<u2')
    code.tofile(out / 'data' / f'{key}.bin')
    meta.append(dict(key=key, label=LABEL.get(key, key), w=int(w), h=int(h), px=[int(px[0]), int(px[1])]))
    # references
    m0 = G3(q, RM.spot_full(q, px, l_weight=.25)); m1 = G3(q, shade_slider(px, 1.0, hwk=1.0))
    np.save(out / 'ref' / f'{key}_m0.npy', m0); np.save(out / 'ref' / f'{key}_m1.npy', m1)
    T = P.target_rgb(x, ('acm', dict(hue=1.0, sat=0.5))); T = gain_op2(T, stops=.8)
    np.save(out / 'ref' / f'{key}_disp.npy', P.to_display(x + m1[..., None] * (T - x)))
    print(key, w, h, px, flush=True)
json.dump(meta, open(out / 'meta.json', 'w'), ensure_ascii=False)
