"""Print the R89 summary tables (markdown) from runs/r89/results.json."""
import json
from . import common as C
r = json.loads((C.OUT / 'results.json').read_text()); K = list(r['time_s'])
print('| candidate | ' + ' | '.join(f'{p} dip/viol+/rmse' for p in r['profiles']) + ' |'); print('|---' * (1 + len(r['profiles'])) + '|')
for k in K:
    print(f'| {k} | ' + ' | '.join('{dip:.3f} / {viol_excess:+.3f} / {rmse_ideal:.3f}'.format(**r['profiles'][p][k + '_stats']) for p in r['profiles']) + ' |')
print('\n| image | candidate | rim p99 | dark p99 | halo 0-4 | halo 4-12 | halo 12-24 (p99) | halo 24-48 | leak far | time s |'); print('|---' * 10 + '|')
for im, d in r['metrics'].items():
    for k in K:
        v = d[k]; print(f"| {im} | {k} | {v['rim_p99']:.3f} | {v['dark_p99']:.3f} | {v['halo_0_4']:.3f} | {v['halo_4_12']:.3f} | {v['halo_12_24']:.3f} ({v['halo_12_24_p99']:.3f}) | {v['halo_24_48']:.3f} | {v['leak_far']:.4f} | {r['time_s'][k][im]} |")
