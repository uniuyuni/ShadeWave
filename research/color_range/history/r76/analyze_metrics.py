"""R76 exp2: compare metrics with round-2 user judgments. usage: python analyze_metrics.py <out dir>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

out = Path(sys.argv[1])
res = json.loads((out / 'metrics_raw.json').read_text())
J = json.loads((Path(__file__).resolve().parents[1] / 'r70' / 'judgments_round2.json').read_text())['judgments']
M = ['halo_a', 'halo_b', 'band_a', 'band_m', 'inv_L', 'inv_h', 'leak_a', 'scatter', 'steep']
L = list('ABCDEFG'); imgs = list(res)
MIN_AREA = 0.0005  # guard fixed in advance: methods with area(m>.5) < 0.05% are 'no range' and ranked last

# value[img][metric][method]: mean over h,s,v
V = {i: {m: np.array([np.mean([res[i][l][e][m] for e in 'hsv']) for l in L]) for m in M} for i in imgs}
A = {i: np.array([res[i][l]['h']['area'] for l in L]) for i in imgs}
def ranks(v, i):
    r = rankdata(v); r[A[i] < MIN_AREA] = len(L) + 1; return r
R = {i: {m: ranks(V[i][m], i) for m in M} for i in imgs}
comp = {i: np.mean([R[i][m] for m in M], 0) for i in imgs}
adopted = [i for i in imgs if J[i] != 'none']; none = [i for i in imgs if J[i] == 'none']

lines = []
P = lines.append
P('== area(m>.5) % per method (A..G)')
for i in imgs: P(f'{i:9s} judge={J[i]:4s} ' + ' '.join(f'{100*a:6.2f}' for a in A[i]))
P('\n== rank (1=most natural) of the adopted method, per metric and composite (7 methods; ties averaged; chance mean=4)')
P(f'{"img":9s} {"judge":5s} ' + ' '.join(f'{m:>8s}' for m in M) + '  comp  compTop')
rk = {m: [] for m in M + ['comp']}
for i in adopted:
    j = L.index(J[i]); row = [R[i][m][j] for m in M]; c = rankdata(comp[i])[j]
    for m, v in zip(M, row): rk[m].append(v)
    rk['comp'].append(c)
    P(f'{i:9s} {J[i]:5s} ' + ' '.join(f'{v:8.1f}' for v in row) + f'  {c:4.1f}  {L[int(np.argmin(comp[i]))]}')
P('mean rank ' + ' '.join(f'{np.mean(rk[m]):8.2f}' for m in M) + f'  {np.mean(rk["comp"]):4.2f}')
P('top1 hits ' + ' '.join(f'{sum(v<=1.0 for v in rk[m]):8d}' for m in M) + f'  {sum(v<=1.0 for v in rk["comp"])}/6')
P('top2 hits ' + ' '.join(f'{sum(v<=2.0 for v in rk[m]):8d}' for m in M) + f'  {sum(v<=2.0 for v in rk["comp"])}/6')

# none vs adopted: best method's value (min over methods with area guard)
def best(i, m): 
    v = V[i][m].copy(); v[A[i] < MIN_AREA] = np.inf; return v.min()
def auc(pos, neg):  # P(pos > neg)
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))
P('\n== best-method value (min over methods), none(5) vs adopted(6); AUC = P(none > adopted)')
P(f'{"metric":8s} {"none mean":>10s} {"adopt mean":>11s} {"AUC":>5s}')
for m in M:
    bn = [best(i, m) for i in none]; ba = [best(i, m) for i in adopted]
    P(f'{m:8s} {np.mean(bn):10.4f} {np.mean(ba):11.4f} {auc(bn, ba):5.2f}')
cb = lambda i: np.min(comp[i])
P(f'composite best rank-mean: none {np.mean([cb(i) for i in none]):.2f} adopted {np.mean([cb(i) for i in adopted]):.2f} AUC {auc([cb(i) for i in none],[cb(i) for i in adopted]):.2f} (rank-based, weak by construction)')
P('per-image best value (each metric) none images: ' + '; '.join(f'{i}' for i in none))

# leave-one-out: choose, on the training adopted images, the predictor (single metric or equal-weight composite) with most top1 hits (tie: lower mean rank), predict held-out
cands = M + ['comp']
def score(i, c): return comp[i] if c == 'comp' else R[i][c]
def pick(i, c):
    s = score(i, c); return int(np.argmin(s))
loo_hit = 0; chosen = []
for h in adopted:
    tr = [i for i in adopted if i != h]
    best_c = max(cands, key=lambda c: (sum(pick(i, c) == L.index(J[i]) for i in tr), -np.mean([rankdata(score(i, c))[L.index(J[i])] for i in tr])))
    chosen.append(best_c); loo_hit += pick(h, best_c) == L.index(J[h])
P(f'\n== leave-one-out (6 adopted images): hits {loo_hit}/6 = {loo_hit/6:.2f} vs chance 1/7 = 0.14; chosen metric per fold: {chosen}')
P('fixed equal-weight composite top1 (no fitting): ' + f'{sum(pick(i,"comp")==L.index(J[i]) for i in adopted)}/6')
# chance by permutation for composite top1/mean rank
rng = np.random.default_rng(0); sims = []
for _ in range(5000):
    sims.append(np.mean([rng.integers(0, 7) == pick(i, 'comp') for i in adopted]))
P(f'chance for composite top1 hits: mean {np.mean(sims)*6:.2f}/6 (=1/7*6)')
P('\n== composite rank per method (A..G) per image; judge in brackets')
for i in imgs: P(f'{i:9s} [{J[i]:4s}] ' + ' '.join(f'{c:5.2f}' for c in comp[i]))
(out / 'analysis.txt').write_text('\n'.join(lines)); print('\n'.join(lines))
