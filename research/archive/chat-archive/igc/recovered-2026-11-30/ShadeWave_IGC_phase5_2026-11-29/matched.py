from local_envelope import *
from geometry import anchored
from pathlib import Path
import json,numpy as np
O=Path(__file__).parent;e=Envelope(N);old=np.array(json.loads((O/'prior_hue_sweep.json').read_text()));ss=[HueSlice(np.deg2rad(h),N,257) for h in old[:,0]];L=.47;C=.27;d=C*np.expm1(.55)
y=np.array([apply(s,L,C,d,e) for s in ss]);target=np.mean(y[:,1]-C);lo=0.;hi=1.
for _ in range(10):
 mid=(lo+hi)/2;g=np.mean([anchored(s,L,C,d*mid)[1]-C for s in ss[::4]])
 lo,hi=(mid,hi) if g<np.mean(y[::4,1]-C) else (lo,mid)
scale=(lo+hi)/2;z=np.array([anchored(s,L,C,d*scale) for s in ss]);
def m(a):return {'gain':float(np.mean(a[:,1]-C)),'abs_dL':float(np.mean(abs(a[:,0]-L))),'max_jump':float(np.max(np.linalg.norm(np.diff(a,axis=0),axis=1)))}
r={'v3':m(y),'old_matched':dict(scale=scale,**m(z)),'old':m(old[:,3:5])};print(r);(O/'matched_metrics.json').write_text(json.dumps(r,indent=2));np.savez(O/'matched.npz',h=old[:,0],new=y,matched=z,old=old[:,3:5]);
# additional fidelity comparison heldout
rows=json.loads((O/'heldout.json').read_text());newerr=[];olderr=[];diff=[];gain=[]
for h,L,C,a,b in rows:
 a=np.array(a);b=np.array(b);s=HueSlice(np.deg2rad(h),N,257)
 for u,v,w in zip([0,.25,.5,.75,1],a,b):
  d=C*np.expm1(.55*u);t=rgb(s.q(L,C+d),N)
  if np.all((t>=0)&(t<=1)):
   newerr.append(float(np.linalg.norm(v-[L,C+d])));olderr.append(float(np.linalg.norm(w-[L,C+d])));diff.append(float(newerr[-1]-olderr[-1]))
  if u==1:gain.append([v[1]-C,w[1]-C,abs(v[0]-L),abs(w[0]-L)])
r2={'feasible_count':len(newerr),'feasible_max_old':max(olderr),'feasible_max_new':max(newerr),'max_added_error':max(diff),'feasible_mean_old':float(np.mean(olderr)),'feasible_mean_new':float(np.mean(newerr)),'strong_mean_newC_oldC_newL_oldL':np.mean(gain,axis=0).tolist()};print(r2);(O/'fidelity_metrics.json').write_text(json.dumps(r2,indent=2))
