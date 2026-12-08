"""R74: streak membership (H1 data axis, H2 illuminant axis) vs B, E, F, G.
usage: python run_r74.py <RAW dir> <out dir> <spots json>
Parts: synthetic table, real overlay sheets, applied edits (yellow, _IMG2338), WB dependence.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import convolve, gaussian_filter as gf, uniform_filter, zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import layers as L, pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402
from research.color_range.history.r74 import streak as ST  # noqa: E402

cc = RM.cc
RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF',
       'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF', 'yellow': '_DSF9281.RAF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
METHODS = ['spot_ml', 'spot_norm', 'spot_full', 'spot_full_l', 'H1', 'H2']
LABEL = {'spot_ml': 'B spot ml (R68)', 'spot_norm': 'E candidate', 'spot_full': 'F full-res seed',
         'spot_full_l': 'G F + lightness', 'H1': 'H1 streak data', 'H2': 'H2 streak illum'}
SHORT = {'spot_ml': 'B', 'spot_norm': 'E', 'spot_full': 'F', 'spot_full_l': 'G', 'H1': 'H1', 'H2': 'H2'}

raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
USER = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
TIM = {}


def user_spot(name, h, w):
    u = USER.get(name) or USER.get(name.lstrip('_'))
    return (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None


def methods(x, name, spot):
    """B, E, F, G, H1, H2 masks + diagnostics for H1/H2."""
    r = L.layer1_range(x, name, to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto, spot=spot)
    q = r.q; px = RM.spot_pixel(name, q.shape[0], q.shape[1], spot)
    ms = dict(spot_ml=r.ml, spot_norm=RM.spot_norm(q, r), spot_full=RM.spot_full(q, px),
              spot_full_l=RM.spot_full(q, px, l_weight=.5))
    ms['H1'], d1 = ST.streak_data(q, px); ms['H2'], d2 = ST.streak_illum(q, px)
    return ms, dict(H1=d1, H2=d2), q, px


def metrics(ms, t):
    band = (t > .02) & (t < .98); res = {}
    for k, m in ms.items():
        inter = ((m > .5) & (t > .5)).sum(); uni = ((m > .5) | (t > .5)).sum()
        res[k] = dict(iou=float(inter / max(uni, 1)), core=float(m[t >= .98].mean()), leak=float(m[t <= .02].mean()))
    return res


# ---------------- synthetic tilted streak
def tilted_streak(mats, seed=1):
    rng = np.random.default_rng(seed)
    body = np.median(mats['F'].reshape(-1, 3), 0).astype(np.float64)
    illum = np.array([1.0, .85, .65])              # provisional: warm non-neutral illuminant in ProPhoto linear

    def field(lo, hi):
        f = gf(rng.normal(size=(S.H, S.W)), 10); r = f.ravel().argsort().argsort().reshape(f.shape) / f.size
        return (lo + (hi - lo) * r).astype(np.float32)

    def material(b):
        s, k = field(0, .6)[..., None], field(.3, 1)[..., None]
        return (k * (b * (1 - s) + illum * s) * (1 + rng.normal(0, .01, (S.H, S.W, 1)))).astype(np.float32)
    F = material(body)
    bodyB = S.hue_rotate(body[None, None].astype(np.float32), 25)[0, 0].astype(np.float64)
    B = material(bodyB)
    a = np.clip(convolve(S.shape('edge', rng), S.disc(5), mode='nearest'), 0, 1).astype(np.float32)
    I = a[..., None] * F + (1 - a[..., None]) * B
    return S.Case('tilted_streak', I.astype(np.float32), a, F, (520 / S.W * 640, 190 / S.W * 640))


t0 = time.time()
mats = S.materials(raw)
rows = []
cases = [(case, src) for src in S.SOURCES for case in S.CASES] + [('tilted_streak', src) for src in S.SOURCES]
for case, src in cases:
    c = tilted_streak(mats[src]) if case == 'tilted_streak' else S.make(case, mats[src], seed=1)
    ms, dg, q, px = methods(c.I, 'synthetic', c.spot)
    for k, v in metrics(ms, c.alpha).items():
        rows.append(dict(source=src, case=case, method=k, **v))
    for k in ('H1', 'H2'):
        rows.append(dict(source=src, case=case, method=k + '_diag', **{kk: vv for kk, vv in dg[k].items() if not isinstance(vv, list) or True}))
(out / 'r74_synthetic.json').write_text(json.dumps(rows, indent=1, default=float))
print('=== synthetic: IoU / core / leak (mean of 2 sources) ===')
print(f"{'case':18s} " + ' '.join(f'{SHORT[k]:>16s}' for k in METHODS))
for case in S.CASES + ['tilted_streak']:
    cells = []
    for k in METHODS:
        g = [r for r in rows if r['case'] == case and r['method'] == k]
        cells.append(f"{np.mean([r['iou'] for r in g]):.2f}/{np.mean([r['core'] for r in g]):.2f}/{np.mean([r['leak'] for r in g]):.3f}")
    print(f'{case:18s} ' + ' '.join(f'{c:>16s}' for c in cells), flush=True)
print('tilted_streak diag:', [(r['source'], r['method'], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('source', 'case', 'method')})
                              for r in rows if r['case'] == 'tilted_streak' and r['method'].endswith('_diag')])
TIM['synthetic'] = time.time() - t0; print(f"[time] synthetic {TIM['synthetic']:.1f}s", flush=True)


# ---------------- real overlay sheets
def overlay(disp, m):
    d = disp.astype(np.float32); g = d.mean(-1, keepdims=True) * .35
    return np.uint8(np.clip(g + (d - g) * m[..., None], 0, 255))


def ring(im, px, h, w, s, TW_off=(0, 0), r=6):
    pass


t0 = time.time(); summary = {}; cache = {}
for name, f in RAW.items():
    x = P.decode_raw(raw / f); h, w = x.shape[:2]
    spot = user_spot(name, h, w)
    ms, dg, q, px = methods(x, name, spot)
    if name in ('yellow', '_IMG2338'):
        cache[name] = (x, ms, spot)
    disp = P.to_display(x)
    tiles = [('original', disp)] + [(LABEL[k], overlay(disp, ms[k])) for k in METHODS]
    s = 480 / w; th, tw = int(h * s), 480
    sheet = Image.new('RGB', (tw * 3, (th + 22) * ((len(tiles) + 2) // 3)), 'white'); dr = ImageDraw.Draw(sheet)
    for i, (lab, im) in enumerate(tiles):
        X, Y = (i % 3) * tw, (i // 3) * (th + 22)
        sheet.paste(Image.fromarray(im).resize((tw, th)), (X, Y + 22)); dr.text((X + 4, Y + 4), lab, fill='black')
        cx, cy = X + px[0] * s, Y + 22 + px[1] * s
        dr.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), outline='white', width=3); dr.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), outline='red', width=1)
    sheet.save(out / f'{name}_range.png')
    summary[name] = {k: dict(area_pct=float(100 * (m > .5).mean()), seed_m=float(np.median(m[max(px[1] - 3, 0):px[1] + 4, max(px[0] - 3, 0):px[0] + 4])))
                     for k, m in ms.items()}
    summary[name]['diag'] = dg
    summary[name]['px'] = [int(px[0]), int(px[1])]
    print(name, {SHORT[k]: round(summary[name][k]['area_pct'], 2) for k in METHODS},
          'H1:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg['H1'].items()},
          'H2:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg['H2'].items()}, flush=True)
(out / 'r74_real.json').write_text(json.dumps(summary, indent=1, default=float))
TIM['real'] = time.time() - t0; print(f"[time] real {TIM['real']:.1f}s", flush=True)

# ---------------- applied edits
t0 = time.time(); (out / 'applied').mkdir(exist_ok=True)
OPS = {'hue+1 (30deg)': dict(hue=1.0), 'sat-1': dict(sat=-1.0), 'light-0.7': dict(light=-0.7)}
for name, (x, ms, spot) in cache.items():
    h, w = x.shape[:2]
    part = sum(((m > .1) & (m < .9)).astype(np.float32) for m in ms.values())
    cw, ch = 170, 114; dens = uniform_filter(part, (ch, cw)); cents = []
    for _ in range(2):
        yy, xx = np.unravel_index(np.argmax(dens), dens.shape); cents.append((xx, yy))
        dens[max(0, yy - ch):yy + ch, max(0, xx - cw):xx + cw] = -1
    boxes = [(int(np.clip(cx - cw // 2, 0, w - cw)), int(np.clip(cy - ch // 2, 0, h - ch))) for cx, cy in cents]
    for opname, op in OPS.items():
        T = P.target_rgb(x, ('acm', op))
        tiles = [('original', P.to_display(x))] + [(SHORT[k] + ' ' + LABEL[k].split(' ', 1)[1], P.to_display(x + ms[k][..., None] * (T - x))) for k in METHODS]
        TW = 300; TH = int(h * TW / w); HD = 18; n = len(tiles)
        sheet = Image.new('RGB', (TW * n, 22 + (TH + HD) * 3), 'white'); dr = ImageDraw.Draw(sheet)
        dr.text((4, 4), f'{name}  op={opname}  x + m(T(x)-x)  row1 full, rows 2-3 = crops (yellow boxes)', fill='black')
        for i, (lab, im) in enumerate(tiles):
            X = i * TW
            sheet.paste(Image.fromarray(im).resize((TW, TH), Image.LANCZOS), (X, 22 + HD)); dr.text((X + 4, 25), lab, fill='black')
            for j, (bx, by) in enumerate(boxes):
                s = TW / w
                dr.rectangle((X + bx * s, 22 + HD + by * s, X + (bx + cw) * s, 22 + HD + (by + ch) * s), outline='yellow')
                Y = 22 + (TH + HD) * (j + 1)
                sheet.paste(Image.fromarray(im[by:by + ch, bx:bx + cw]).resize((TW, int(ch * TW / cw)), Image.NEAREST), (X, Y + HD))
                dr.text((X + 4, Y + 3), f'{lab} crop {j + 1}', fill='black')
        fn = out / 'applied' / f"{name}_{opname.split()[0].replace('+', 'p').replace('-', 'm')}.png"
        sheet.save(fn); print(fn.name, flush=True)
TIM['applied'] = time.time() - t0; print(f"[time] applied {TIM['applied']:.1f}s", flush=True)


# ---------------- WB dependence
def decode_wb(path, mode, long_edge=1024):
    """Mirror of pure.decode_raw; only the WB flag differs ('default' = LibRaw daylight)."""
    import rawpy
    kw = dict(use_camera_wb=True) if mode == 'camera' else dict(use_auto_wb=True) if mode == 'auto' else {}
    with rawpy.imread(str(path)) as r:
        a = r.postprocess(output_bps=16, output_color=rawpy.ColorSpace.ProPhoto, no_auto_bright=True, gamma=(1, 1), **kw)
    x = a.astype(np.float32) / 65535
    s = long_edge / max(x.shape[:2])
    return zoom(gf(x, (.5 / s, .5 / s, 0)), (s, s, 1), order=1).astype(np.float32)


t0 = time.time(); wb = {}
print('=== WB dependence ===')
print(f"{'image':9s} {'wb':8s} {'elong':>6s} {'d_orig':>7s} {'seedC':>6s} {'N(a,b)':>16s} {'F%':>7s} {'H1%':>7s} {'H2%':>7s}  H1fb H2fb")
for name in ['IMGP1241', '_IMG2338', 'glass', 'IMGP2166', 'red']:
    for mode in ['default', 'camera', 'auto']:
        x = decode_wb(raw / RAW[name], mode); h, w = x.shape[:2]
        spot = user_spot(name, h, w); q = cc.prophoto_to_oklab(x); px = RM.spot_pixel(name, h, w, spot)
        s, patch, sl = ST._seed(q, px)
        ab = q[..., 1:].reshape(-1, 2).astype(np.float64)
        near = np.linalg.norm(ab - s[1:], axis=1) < .06; v = ab[near] - ab[near].mean(0)
        ev, evec = np.linalg.eigh(v.T @ v / max(len(v), 1)); d = evec[:, 1]; c0 = ab[near].mean(0)
        el = float(np.sqrt(ev[1] / max(ev[0], 1e-12))); dorig = float(abs(-c0[0] * d[1] + c0[1] * d[0]))
        mF = RM.spot_full(q, px); m1, d1 = ST.streak_data(q, px); m2, d2 = ST.streak_illum(q, px)
        a = {k: float(100 * (m > .5).mean()) for k, m in dict(F=mF, H1=m1, H2=m2).items()}
        wb[f'{name}/{mode}'] = dict(elongation=el, dist_axis_origin=dorig, seed_C=float(np.hypot(*s[1:])), N=d2.get('N'),
                                    n_neutral=d2.get('n_neutral'), area_pct=a, H1=d1, H2=d2)
        Nn = d2.get('N'); Ns = f"({Nn[0]:+.3f},{Nn[1]:+.3f})" if Nn else 'neutral-fb'
        print(f"{name:9s} {mode:8s} {el:6.2f} {dorig:7.3f} {np.hypot(*s[1:]):6.3f} {Ns:>16s} {a['F']:7.2f} {a['H1']:7.2f} {a['H2']:7.2f}  "
              f"{d1.get('fell_back_to_radial', d1.get('fell_back_to_neutral'))} {d2.get('fell_back_to_radial', d2.get('fell_back_to_neutral'))}", flush=True)
(out / 'r74_wb.json').write_text(json.dumps(wb, indent=1, default=float))
TIM['wb'] = time.time() - t0; print(f"[time] wb {TIM['wb']:.1f}s")
(out / 'timing.json').write_text(json.dumps(TIM, indent=1))
