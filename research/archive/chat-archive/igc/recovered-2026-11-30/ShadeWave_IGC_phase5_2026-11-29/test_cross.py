from local_envelope import *
from geometry import anchored,realroots
import numpy as np,json
from pathlib import Path
O=Path(__file__).parent;e=Envelope(N);results=[]
for h in [264.21,264.23,264.25,264.26]:
 s=HueSlice(np.deg2rad(h),N,257);p=coeff(s.h,N);m=[t for t in realroots(np.polyder(p[0])) if t>0 and np.polyval(np.polyder(p[0],2),t)>0][0];L=.44;ts=np.linspace(m-.005,m+.005,201);qs=[]
 for t in ts:
  C=t*L;d=C*np.expm1(.55);a=apply(s,L,C,d,e);b=anchored(s,L,C,d);qs.append([t,*a,*b])
 a=np.array(qs);v=np.linalg.norm(np.diff(a[:,1:3],axis=0),axis=1);w=np.linalg.norm(np.diff(a[:,3:5],axis=0),axis=1);i=int(np.argmax(v));results.append({'h':h,'minimum_t':m,'max_jump_new':float(v[i]),'max_jump_old':float(w.max()),'worst_pair':a[i:i+2].tolist()})
print(results);(O/'cross_metrics.json').write_text(json.dumps(results,indent=2))
