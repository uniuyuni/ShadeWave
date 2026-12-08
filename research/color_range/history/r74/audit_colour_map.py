"""R74 audit: where does each method put its 0.5 line in the image's own colour distribution?

usage: python r74_colour_map.py <worktree> <RAW dir> <spots json> <out png>
Per image: x = hue difference from the eyedropper colour (deg), y = log2 chroma ratio to it.
Grey = pixel count (log). Coloured lines = per-bin mean membership 0.5 of each method.
Pixels with chroma < .01 are left out of the histogram (hue undefined) and counted in the title.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

wt, raw, spots_f, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(wt))
from research.color_range.history.r68 import pure as P  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP1241': 'IMGP1241.PEF', 'IMGP1620': 'IMGP1620.PEF',
       'IMGP2139': 'IMGP2139.PEF', 'IMGP2166': 'IMGP2166.PEF',
       'red': 'IMGP1299.PEF', 'yellow': '_DSF9281.RAF', 'glass': '_DSF9353.RAF',
       'IMGP1239': 'IMGP1239.PEF', 'IMGP1508': 'IMGP1508.PEF', 'IMGP1322': 'IMGP1322.PEF'}
JUDGE = json.loads((wt / 'research/color_range/history/r70/judgments_round2.json').read_text())['judgments']
LET = {'spot': 'A', 'spot_ml': 'B', 'acm_base': 'C', 'acm_adapt': 'D', 'spot_norm': 'E',
       'spot_full': 'F', 'spot_full_l': 'G'}
COL = dict(A='#999999', B='#1f77b4', C='#ff7f0e', D='#d62728', E='#2ca02c', F='#9467bd', G='#e377c2')
USER = json.loads(spots_f.read_text())
HB = np.linspace(-90, 90, 73); CB = np.linspace(-2.5, 2.5, 51)
stats = {}
fig, axs = plt.subplots(3, 4, figsize=(20, 14)); axs = axs.ravel()
for i, (name, f) in enumerate(RAW.items()):
    x = P.decode_raw(raw / f); h, w = x.shape[:2]
    u = USER.get(name) or USER.get(name.lstrip('_'))
    spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
    ms, r, ci = RM.all_methods(x, name, spot=spot)
    q = r.q; px = RM.spot_pixel(name, h, w, spot)
    patch = q[max(px[1] - 3, 0):px[1] + 4, max(px[0] - 3, 0):px[0] + 4].reshape(-1, 3)
    s = np.median(patch, 0); Cs = float(np.hypot(s[1], s[2])); hs = float(np.degrees(np.arctan2(s[2], s[1])) % 360)
    C = np.hypot(q[..., 1], q[..., 2]).ravel(); hh = RM._hue_deg(q).ravel()
    dh = ((hh - hs + 540) % 360) - 180; lc = np.log2(np.maximum(C, 1e-6) / max(Cs, 1e-6))
    ok = C >= .01
    H, _, _ = np.histogram2d(dh[ok], lc[ok], [HB, CB])
    ax = axs[i]
    ax.imshow(np.log1p(H.T), origin='lower', extent=[HB[0], HB[-1], CB[0], CB[-1]], aspect='auto', cmap='Greys')
    st = {}
    for k, m in ms.items():
        L_ = LET[k]; mv = m.ravel()
        S, _, _ = np.histogram2d(dh[ok], lc[ok], [HB, CB], weights=mv[ok])
        M = np.where(H > 3, S / np.maximum(H, 1), np.nan)
        hc, cc_ = (HB[:-1] + HB[1:]) / 2, (CB[:-1] + CB[1:]) / 2
        if np.nanmax(M) > .5:
            ax.contour(hc, cc_, np.nan_to_num(M.T), [.5], colors=[COL[L_]], linewidths=1.6 if L_ in 'EFG' else .9)
        sel = mv > .5
        st[L_] = dict(area=float(100 * sel.mean()), lowC_in=float(100 * (sel & ~ok).sum() / max(sel.sum(), 1)),
                      seed_m=float(np.median(m[max(px[1] - 3, 0):px[1] + 4, max(px[0] - 3, 0):px[0] + 4])))
    stats[name] = dict(seed_C=Cs, seed_h=hs, seed_L=float(s[0]), lowC_pct=float(100 * (~ok).mean()), methods=st)
    ax.axhline(0, color='k', lw=.4); ax.axvline(0, color='k', lw=.4)
    ax.set_title(f"{name}  judged={JUDGE.get(name.lstrip('_'), JUDGE.get(name))}  seed L={s[0]:.2f} C={Cs:.3f} h={hs:.0f}  C<.01: {100 * (~ok).mean():.0f}%", fontsize=9)
    ax.set_xlabel('hue diff (deg)'); ax.set_ylabel('log2 chroma ratio')
ax = axs[-1]; ax.axis('off')
for j, (L_, c) in enumerate(COL.items()):
    ax.plot([0, 1], [j, j], color=c, lw=2); ax.text(1.1, j, L_, va='center')
ax.set_ylim(-1, 8); ax.set_xlim(0, 3)
fig.tight_layout(); fig.savefig(outp, dpi=80)
outp.with_suffix('.json').write_text(json.dumps(stats, indent=1))
print('saved', outp)
