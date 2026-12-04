"""R74 theory check: are the seed's colour clusters straight lines toward a scene neutral (dichromatic model)?
usage: python r74_ab_plane.py <worktree> <RAW dir> <spots json> <out png>
OKLab a/b density per image; red x = eyedropper, black + = OKLab origin, blue o = grey-world mean a/b,
green line = principal axis of pixels within dE<.06 of the seed (weighted), extended both ways."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np
wt, raw, spots_f, outp = map(Path, sys.argv[1:5]); sys.path.insert(0, str(wt))
from research.color_range.history.r68 import pure as P
from research.color_range.history.r70 import range_methods as RM
RAW = {'_IMG2338': '_IMG2338.DNG', 'IMGP1241': 'IMGP1241.PEF', 'IMGP1620': 'IMGP1620.PEF', 'IMGP2139': 'IMGP2139.PEF',
       'IMGP2166': 'IMGP2166.PEF', 'red': 'IMGP1299.PEF', 'yellow': '_DSF9281.RAF', 'glass': '_DSF9353.RAF',
       'IMGP1239': 'IMGP1239.PEF', 'IMGP1508': 'IMGP1508.PEF', 'IMGP1322': 'IMGP1322.PEF'}
USER = json.loads(spots_f.read_text()); res = {}
fig, axs = plt.subplots(3, 4, figsize=(20, 15)); axs = axs.ravel()
for i, (n, f) in enumerate(RAW.items()):
    x = P.decode_raw(raw / f); h, w = x.shape[:2]
    u = USER.get(n) or USER.get(n.lstrip('_')); spot = (u['fx'] * 640, u['fy'] * 640 * h / w) if u else None
    q = RM.cc.prophoto_to_oklab(x); px = RM.spot_pixel(n, h, w, spot)
    s = np.median(q[max(px[1]-3,0):px[1]+4, max(px[0]-3,0):px[0]+4].reshape(-1,3), 0)
    ab = q[..., 1:].reshape(-1, 2); gw = ab.mean(0)
    near = np.linalg.norm(ab - s[1:], axis=1) < .06; v = ab[near] - ab[near].mean(0)
    ev, evec = np.linalg.eigh(v.T @ v / max(len(v), 1)); d = evec[:, 1]; ratio = float(np.sqrt(ev[1] / max(ev[0], 1e-12)))
    # where does the axis pass relative to origin / grey world: perpendicular distance
    c0 = ab[near].mean(0); perp = lambda p: float(abs((p - c0)[0] * d[1] - (p - c0)[1] * d[0]))
    res[n] = dict(seed_ab=s[1:].tolist(), axis_ratio=ratio, dist_axis_origin=perp(np.zeros(2)), dist_axis_greyworld=perp(gw),
                  greyworld=gw.tolist(), seed_C=float(np.hypot(*s[1:])))
    ax = axs[i]; r = max(.12, 1.6 * np.hypot(*s[1:]))
    ax.hist2d(ab[:, 0], ab[:, 1], bins=160, range=[[-r, r], [-r, r]], cmap='Greys', norm=matplotlib.colors.LogNorm())
    t = np.linspace(-r * 2, r * 2, 2); ax.plot(c0[0] + t * d[0], c0[1] + t * d[1], 'g-', lw=1)
    ax.plot(*s[1:], 'rx', ms=12, mew=2); ax.plot(0, 0, 'k+', ms=14, mew=2); ax.plot(*gw, 'bo', mfc='none', ms=10, mew=2)
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_aspect('equal')
    ax.set_title(f"{n} axis elong={ratio:.1f}  axis-origin={perp(np.zeros(2)):.3f}  axis-greyworld={perp(gw):.3f}  seedC={np.hypot(*s[1:]):.3f}", fontsize=8)
axs[-1].axis('off'); fig.tight_layout(); fig.savefig(outp, dpi=70); outp.with_suffix('.json').write_text(json.dumps(res, indent=1))
for n, v in res.items(): print(f"{n:9s} elong={v['axis_ratio']:.1f} d_origin={v['dist_axis_origin']:.3f} d_gw={v['dist_axis_greyworld']:.3f} seedC={v['seed_C']:.3f} gw={np.round(v['greyworld'],3)}")
