"""R72: layer 4 (output constraint) compared with layers 1-3 fixed to the R71 baseline (E / sigma 24 / smooth).

usage: python run_r72.py <RAW dir> <out dir>
Output target: sRGB display (linear sRGB from ProPhoto via Bradford). Variants:
  clip         per-channel clip
  radial       R67 radial, hard (keeps Y and RGB direction)
  radial_soft  radial with soft shoulder k=.8
  pym          perceptual_y: keeps physical Y and OKLab hue, searches feasible chroma (IGC research)
  headroom     layer 4 -> layer 3 signal: per-pixel largest fraction of the edit that stays inside sRGB,
               Gaussian-smoothed (sigma 3) and capped, then radial for any remainder
Metrics on edited pixels (OKLab dE of the intended edit > .002):
  white_added, edit_kept (median dE(out,x)/dE(intended,x); 1 = full edit), hue_err (deg, chroma>.03),
  flatten (median local gradient of out L / intended L; <1 = flattened), changed (pixels needing any mapping).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r68 import layers as L, pure as P  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402
from experiment import W  # noqa: E402  R67 deps
from gamut_reference import N  # noqa: E402
from output_mapping import perceptual_y, radial  # noqa: E402

RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'IMGP1241': 'IMGP1241.PEF', 'IMGP1239': 'IMGP1239.PEF', 'IMGP1322': 'IMGP1322.PEF',
       'IMGP1508': 'IMGP1508.PEF', 'IMGP1620': 'IMGP1620.PEF', 'yellow': '_DSF9281.RAF',
       'red': 'IMGP1299.PEF', 'glass': '_DSF9353.RAF'}
OPS = {'r67_L+': ('r67', 3.0), 'light+1': ('acm', dict(light=1)), 'light+.5': ('acm', dict(light=.5)),
       'sat+1': ('acm', dict(sat=1)), 'sat+.5': ('acm', dict(sat=.5)), 'hue+.5': ('acm', dict(hue=.5)),
       'light-.5': ('acm', dict(light=-.5))}
MAPS = ['clip', 'radial', 'radial_soft', 'pym', 'headroom']


def baseline(x, name, op):
    """Layers 1-3 = R71 baseline: weight E, endpoint sigma 24, smoothed guards. ProPhoto linear out."""
    r = L.layer1_range(x, name, to_lab=cc.prophoto_to_oklab, from_lab=cc.oklab_to_prophoto)
    E = RM.spot_norm(r.q, r)
    T = lambda v: P.target_rgb(v.astype(np.float32), op)
    direct = x + E[..., None] * (T(x) - x)
    try:
        mx = L.layer2_mixing(x, r, 24)
    except ValueError:
        return direct, r
    target = x + mx.alpha[..., None] * (T(mx.F) - mx.F)
    g = gf(mx.gate * mx.hg * mx.tg * mx.local, 3)
    return direct + g[..., None] * (target - direct), r


def to_srgb(v):
    return (v @ P.PROPHOTO_TO_SRGB.T).astype(np.float64)


def headroom(xs, ys):
    """Largest t in [0,1] with xs + t (ys - xs) inside [0,1]^3 (xs clipped first), smoothed."""
    x0 = np.clip(xs, 0, 1); d = ys - x0
    with np.errstate(divide='ignore', invalid='ignore'):
        up = np.where(d > 1e-12, (1 - x0) / d, np.inf); dn = np.where(d < -1e-12, -x0 / d, np.inf)
    t = np.clip(np.minimum(up, dn).min(-1), 0, 1)
    ts = np.minimum(gf(t, 3), 1.0)
    ts = np.minimum(ts, gf(np.minimum(t, ts), 3) + .05)   # do not exceed the local cap by much
    return radial(x0 + ts[..., None] * d, W)


def apply_map(kind, xs, ys):
    if kind == 'clip': return np.clip(ys, 0, 1)
    if kind == 'radial': return radial(ys, W)
    if kind == 'radial_soft': return radial(ys, W, .8)
    if kind == 'pym': return perceptual_y(ys, W, N)
    if kind == 'headroom': return headroom(xs, ys)
    raise ValueError(kind)


def lab_s(v):  # OKLab of linear sRGB
    from gamut_reference import lab
    return lab(v, N)


def metrics(xs, ys, out, bx):
    """bx = the same output mapping applied to the unedited image (what the viewer compares with)."""
    disp_x = np.all(bx >= 1 - 1e-4, -1)
    qx, qy, qo, qb = lab_s(xs), lab_s(ys), lab_s(out), lab_s(bx)
    de_i = np.linalg.norm(qy - qx, axis=-1); de_o = np.linalg.norm(qo - qb, axis=-1)
    # judge only pixels the edit pushed outside sRGB (the unedited pixel was inside)
    oog = ((ys.min(-1) < -1e-6) | (ys.max(-1) > 1 + 1e-6)) & ~((xs.min(-1) < -1e-6) | (xs.max(-1) > 1 + 1e-6))
    ed = (de_i > .002) & oog
    if not ed.any():
        return dict(edited=0, white_added=int((np.all(out >= 1 - 1e-4, -1) & ~disp_x).sum()))
    Ci, Co = np.hypot(qy[..., 1], qy[..., 2]), np.hypot(qo[..., 1], qo[..., 2])
    hs = ed & (Ci > .03) & (Co > .03)
    dh = np.abs(np.angle(np.exp(1j * (np.arctan2(qo[..., 2], qo[..., 1]) - np.arctan2(qy[..., 2], qy[..., 1]))), deg=True))
    gy, gx = np.gradient(qy[..., 0]); go_y, go_x = np.gradient(qo[..., 0])
    gi, go = np.hypot(gy, gx), np.hypot(go_y, go_x)
    fl = ed & (gi > .005)
    disp = np.all(out >= 1 - 1e-4, -1)
    return dict(edited=int(ed.sum()), edited_total=int((de_i > .002).sum()), changed=int((np.abs(out - ys).max(-1) > 1e-4)[ed].sum()),
                white_added=int((disp & ~disp_x).sum()),
                edit_kept=float(np.median(de_o[ed] / de_i[ed])),
                edit_kept_p10=float(np.quantile(de_o[ed] / de_i[ed], .1)),
                hue_err=float(np.mean(dh[hs])) if hs.any() else 0.0,
                hue_err_p95=float(np.quantile(dh[hs], .95)) if hs.any() else 0.0,
                flatten=float(np.median(go[fl] / gi[fl])) if fl.any() else 1.0)


def encode(v):
    v = np.clip(v, 0, 1); return np.uint8(np.rint(np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055) * 255))


raw, outdir = Path(sys.argv[1]), Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
rows = []
for name, f in RAW.items():
    x = P.decode_raw(raw / f); xs = to_srgb(x); bxs = {}
    for opn, op in OPS.items():
        y, r = baseline(x, name, op); ys = to_srgb(y)
        outs = {}
        for k in MAPS:
            outs[k] = apply_map(k, xs, ys)
            if k not in bxs:
                bxs[k] = apply_map(k, xs, xs)
            rows.append(dict(image=name, op=opn, map=k, **metrics(xs, ys, outs[k], bxs[k])))
        if opn in ('r67_L+', 'sat+1', 'hue+.5') and name in ('yellow', 'red', 'glass', 'IMGP1620'):
            cx0, cy0, cx1, cy1 = r.crop
            strip = np.concatenate([encode(radial(xs, W))[cy0:cy1, cx0:cx1]] + [encode(outs[k])[cy0:cy1, cx0:cx1] for k in MAPS], 1)
            Image.fromarray(strip).save(outdir / f'{name}_{opn}_maps.png')
    print(name, flush=True)
(outdir / 'r72_metrics.json').write_text(json.dumps(rows, indent=1))

print('metrics on edited pixels outside sRGB only')
print(f"{'op':9s} {'map':12s} {'oog px':>7s} {'white+':>7s} {'kept':>5s} {'kept10':>6s} {'hue':>5s} {'hue95':>6s} {'flat':>5s}")
for opn in OPS:
    for k in MAPS:
        g = [r for r in rows if r['op'] == opn and r['map'] == k and r['edited'] > 0]
        wa = sum(r['white_added'] for r in rows if r['op'] == opn and r['map'] == k)
        if not g:
            print(f"{opn:9s} {k:12s} {0:7d} {wa:7d}  (nothing outside sRGB)"); continue
        print(f"{opn:9s} {k:12s} {sum(r['edited'] for r in g):7d} {wa:7d} {np.median([r['edit_kept'] for r in g]):5.2f} "
              f"{np.median([r['edit_kept_p10'] for r in g]):6.2f} {np.mean([r['hue_err'] for r in g]):5.2f} "
              f"{np.max([r['hue_err_p95'] for r in g]):6.2f} {np.median([r['flatten'] for r in g]):5.2f}")
