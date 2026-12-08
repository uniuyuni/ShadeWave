"""R69: evaluate the R68 pipelines on ground-truth mixtures.

usage: python run_r69.py <RAW dir> <out dir>
Errors are normalised by the mean edit size in the pure target core (1.0 = as large as the edit itself).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_range.history.r68 import layers as L, pure as P  # noqa: E402
from research.color_range.history.r69 import synth as S  # noqa: E402

raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
SOURCES = {'yellow': ('_DSF9281.RAF', 'red'), 'red': ('IMGP1299.PEF', 'yellow')}
OPS = {'light+': dict(light=.5), 'light-': dict(light=-.5), 'sat+': dict(sat=.5), 'hue+': dict(hue=.5)}

mats = {}
for src, (f, _) in SOURCES.items():
    x = P.decode_raw(raw / f)
    r = L.layer1_range(x, src, to_lab=P.cc.prophoto_to_oklab, from_lab=P.cc.oklab_to_prophoto)
    mats[src] = dict(F=S.patch(x, r.m, True), B=S.patch(x, r.m, False, min_chroma=.03))
for src, (_, other) in SOURCES.items():
    mats[src]['F2'] = mats[other]['F']

rows = []
for src in SOURCES:
    for case in S.CASES:
        c = S.make(case, mats[src], seed=1)
        for opn, kw in OPS.items():
            T = lambda v, kw=kw: P.cc.oklab_to_prophoto(P.op_acm(P.cc.prophoto_to_oklab(v), **kw))
            gt = S.truth(c, T)
            res = P.run(c.I, 'synthetic', ('acm', kw), spot=c.spot)
            for method in ('direct', 'mixed'):
                s = S.score(res[method], c, gt)
                rows.append(dict(source=src, case=case, op=opn, method=method, endpoint=res['ok'], **s))
            if opn == 'light+':
                v = lambda z: P.to_display(z)
                strip = np.concatenate([v(c.I), v(gt), v(res['direct']), v(res['mixed'])], 1)
                Image.fromarray(strip).save(out / f'{src}_{case}_light+.png')
        print(src, case, flush=True)
(out / 'r69_metrics.json').write_text(json.dumps(rows, indent=1))

# summary: median over sources and ops
import collections
agg = collections.defaultdict(list)
for r in rows:
    agg[(r['case'], r['method'])].append(r)
print(f"{'case':18s} {'method':7s} band  core  leak  grad  endpoint_ok")
for case in S.CASES:
    for m in ('direct', 'mixed'):
        g = agg[(case, m)]
        med = lambda k: np.median([r[k] for r in g])
        print(f"{case:18s} {m:7s} {med('band'):.3f} {med('core'):.3f} {med('leak'):.3f} {med('grad_band'):.3f} {sum(r['endpoint'] for r in g)}/{len(g)}")
