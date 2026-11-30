from flow import *
from geometry import *
from pathlib import Path
import json,time
O=Path(__file__).parent
old=json.loads(Path('/mnt/data/igc_phase3/metrics.json').read_text());print(old.keys(),flush=True)
# Use prior fixtures and results, no re-execution of old modes.
rows=old['rows'];out={}
for name,n in SPACES.items():
 r=np.array([x[1:] for x in rows if x[0]==name],dtype=object);h=np.deg2rad(r[:,0].astype(float));C=r[:,4].astype(float);d=r[:,5].astype(float)
 # source L determined by previous fixture definitions; cached by hue and L tag
 cache={}
 for hh in np.unique(h):
  p=coeff(hh,n);lc,cc,_=capacity(p,component(p,0));cache[hh]={'dark':lc*.6,'cusp':lc,'bright':lc+(1-lc)*.55}
 L=np.array([cache[hh][tag] for hh,tag in zip(h,r[:,1])]);q=np.column_stack((L,C*np.cos(h),C*np.sin(h)));valid=np.array([x is not None for x in r[:,9]]);high=(r[:,2].astype(float)>=.95)&(r[:,3].astype(float)==1)
 for tau in [.1]:
  y,info=trajectory(q,d,n,tau=tau,ds=.001,stats=True);dc=np.linalg.norm(y[:,1:],axis=1)-C;dl=y[:,0]-L;x=rgb(y,n);t=q.copy();t[:,1:]*=(1+d/np.maximum(C,1e-30))[:,None];fe=np.linalg.norm(y-t,axis=1)[valid];groups=dc.reshape(-1,5);res={'gain':float(np.mean(dc[high]/d[high])),'abs_dL':float(np.mean(abs(dl[high]))),'max_excursion':float(max(0,-x.min(),x.max()-1)),'slider_reversals':int(np.sum(np.any(np.diff(groups,axis=1)<-1e-8,axis=1))),'feasible_error_max':float(fe.max()),'feasible_error_mean':float(fe.mean()),'no_op_exact':bool(np.array_equal(y[d==0],q[d==0])),**info};out[f'{name}_{tau}']=res;print(name,tau,res,flush=True)
(O/'trajectory_metrics.json').write_text(json.dumps(out,indent=2))
