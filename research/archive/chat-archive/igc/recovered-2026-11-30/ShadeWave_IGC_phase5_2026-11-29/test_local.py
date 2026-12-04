from local_envelope_v1 import *
from geometry import anchored
import json
from pathlib import Path
O=Path(__file__).parent
old=np.array(json.loads((O/'prior_hue_sweep.json').read_text()));oldrows=json.loads((O/'prior_metrics.json').read_text())['rows'];result={};envs={}
for name,n in SPACES.items():
 e=Envelope(n);envs[name]=e
 result[name]={'changed_nodes':int(e.changed.sum()),'changed_grid_hues':e.h[e.changed].tolist(),'affected_previous_fixture_count':sum(e.at(np.deg2rad(r[1])) is not None for r in oldrows if r[0]==name)};print(name,result[name],flush=True)
e=envs['sRGB'];q=[HueSlice(np.deg2rad(h),N,257) for h in old[:,0]];L=.47;C=.27;d=C*np.expm1(.55)
def metrics(y,hs,L,C):
 x=rgb(np.column_stack((y[:,0],y[:,1]*np.cos(np.deg2rad(hs)),y[:,1]*np.sin(np.deg2rad(hs)))),N);return {'gain':float(np.mean(y[:,1]-C)),'abs_dL':float(np.mean(abs(y[:,0]-L))),'jump':float(np.max(np.linalg.norm(np.diff(y,axis=0),axis=1))),'excursion':float(max(0,-x.min(),x.max()-1))}
y=np.array([apply(s,L,C,d,e) if e.at(s.h) is not None else old[i,3:5] for i,s in enumerate(q)]);base=metrics(old[:,3:5],old[:,0],L,C);m=metrics(y,old[:,0],L,C);result['blue']={'old':base,'new':m};print('blue',result['blue'],flush=True)
np.savez(O/'blue.npz',h=old[:,0],new=y,old=old[:,3:5]);(O/'metrics.json').write_text(json.dumps(result,indent=2))
