import sys, json
from research.color_range.history.r89.stops_eval import evaluate
import cand
for n in sys.argv[1:]:
    f, _, a = n.partition(':'); kw = eval('dict(%s)' % a)
    print('==', n, flush=True); r = evaluate(lambda x, m: getattr(cand, f)(x, m, **kw), verbose=False)
    for k, v in r.items():
        print(' ', k, 'in %+.3f/%+.3f out %.3f p99 %.3f' % (v['inside_d'], v['inside_p01'], v['out_mean'], v['out_p99']),
              ' '.join('%s dip %.3f over %.3f rmse %.3f' % (p, v[p]['dip'], v[p]['over'], v[p]['rmse']) for p in ('bottom','left','top') if p in v), flush=True)
