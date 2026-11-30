from flow import *
from pathlib import Path
import json
O=Path(__file__).parent
h=np.arange(264,264.401,.001);q=np.column_stack((np.full(len(h),.47),.27*np.cos(np.deg2rad(h)),.27*np.sin(np.deg2rad(h))));d=.27*np.expm1(.55)
old=np.array(json.loads(Path('/mnt/data/igc_phase3/hue_sweep.json').read_text()));target=np.mean(old[:,4]-.27)
def measure(y):
 lc=np.column_stack((y[:,0],np.linalg.norm(y[:,1:],axis=1)));return dict(gain=float(np.mean(lc[:,1]-.27)),max_LC_step=float(np.max(np.linalg.norm(np.diff(lc,axis=0),axis=1))),max_Lab_step=float(np.max(np.linalg.norm(np.diff(y,axis=0),axis=1))),mean_abs_dL=float(np.mean(abs(y[:,0]-.47))),max_excursion=float(max(0,-rgb(y,N).min(),rgb(y,N).max()-1))),lc
lo=0.;hi=1.
for _ in range(12):
 s=(lo+hi)/2;y=trajectory(q,d*s,tau=.1,ds=.001);r,_=measure(y);lo,hi=(s,hi) if r['gain']<target else (lo,s)
s=(lo+hi)/2;out={}
for label,scale,ds in [('full',1.,.001),('matched',s,.001),('matched_halfstep',s,.0005)]:
 y=trajectory(q,d*scale,tau=.1,ds=ds);r,lc=measure(y);r.update(scale=scale,ds=ds);out[label]=r;np.savez(O/f'blue_{label}.npz',h=h,lc=lc,y=y);print(label,r,flush=True)
out['prior']={'gain':float(target),'max_LC_step':float(np.max(np.linalg.norm(np.diff(old[:,3:5],axis=0),axis=1))),'mean_abs_dL':float(np.mean(abs(old[:,3]-.47)))};print('prior',out['prior']);(O/'blue_trajectory_metrics.json').write_text(json.dumps(out,indent=2))
