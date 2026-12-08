from secant import *
from geometry import *
from pathlib import Path
import json,time
O=Path(__file__).parent;P=Path('/mnt/data/igc_phase3');old=json.loads((P/'metrics.json').read_text());out={};h=np.arange(264,264.401,.001);q=np.column_stack((np.full(len(h),.47),.27*np.cos(np.deg2rad(h)),.27*np.sin(np.deg2rad(h))));d=.27*np.expm1(.55)
for w in [1,16,256]:
 y=secant(q,d,hue_weight=w);lc=np.column_stack((y[:,0],np.linalg.norm(y[:,1:],axis=1)));hue=np.rad2deg(np.arctan2(y[:,2],y[:,1])-np.arctan2(q[:,2],q[:,1]));print('blue',w,'max LC step',np.max(np.linalg.norm(np.diff(lc,axis=0),axis=1)),'max Lab step',np.max(np.linalg.norm(np.diff(y,axis=0),axis=1)),'gain',np.mean(lc[:,1]-.27),'hue max',max(abs(hue)),flush=True);out[f'blue_{w}']={'lc_step':float(np.max(np.linalg.norm(np.diff(lc,axis=0),axis=1))),'lab_step':float(np.max(np.linalg.norm(np.diff(y,axis=0),axis=1))),'gain':float(np.mean(lc[:,1]-.27)),'hue_max':float(max(abs(hue)))};np.savez(O/f'secant_blue_{w}.npz',h=h,lc=lc,y=y)
for name,n in SPACES.items():
 r=np.array([x[1:] for x in old['rows'] if x[0]==name],dtype=object);h=np.deg2rad(r[:,0].astype(float));C=r[:,4].astype(float);d=r[:,5].astype(float);cache={}
 for hh in np.unique(h):
  p=coeff(hh,n);lc,cc,_=capacity(p,component(p,0));cache[hh]={'dark':lc*.6,'cusp':lc,'bright':lc+(1-lc)*.55}
 L=np.array([cache[hh][tag] for hh,tag in zip(h,r[:,1])]);q=np.column_stack((L,C*np.cos(h),C*np.sin(h)));valid=np.array([x is not None for x in r[:,9]]);high=(r[:,2].astype(float)>=.95)&(r[:,3].astype(float)==1)
 for w in [1,16,256]:
  y=secant(q,d,n,hue_weight=w);dc=np.linalg.norm(y[:,1:],axis=1)-C;dl=y[:,0]-L;x=rgb(y,n);t=q.copy();t[:,1:]*=(1+d/np.maximum(C,1e-30))[:,None];fe=np.linalg.norm(y-t,axis=1)[valid];groups=dc.reshape(-1,5);hue=np.rad2deg(np.arctan2(np.sin(np.arctan2(y[:,2],y[:,1])-h),np.cos(np.arctan2(y[:,2],y[:,1])-h)));res={'gain':float(np.mean(dc[high]/d[high])),'abs_dL':float(np.mean(abs(dl[high]))),'hue_p95':float(np.percentile(abs(hue[high]),95)),'hue_max':float(max(abs(hue))),'max_excursion':float(max(0,-x.min(),x.max()-1)),'slider_reversals':int(np.sum(np.any(np.diff(groups,axis=1)<-1e-8,axis=1))),'C_decrease':int(np.sum(dc<-1e-8)),'C_overshoot':int(np.sum(dc>d+1e-8)),'feasible_error_max':float(fe.max()),'no_op_exact':bool(np.array_equal(y[d==0],q[d==0]))};out[f'{name}_{w}']=res;print(name,w,res,flush=True)
(O/'secant_metrics.json').write_text(json.dumps(out,indent=2))
