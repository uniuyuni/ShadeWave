from flow import *
import json,time
from pathlib import Path
from geometry import *
h=np.arange(264,264.401,.001);q=np.column_stack((np.full(len(h),.47),.27*np.cos(np.deg2rad(h)),.27*np.sin(np.deg2rad(h))));d=.27*np.expm1(.55)
old=np.array(json.loads(Path('/mnt/data/igc_phase3/hue_sweep.json').read_text()))
for tau in [.02,.05,.1,.2]:
 t=time.monotonic();y,info=flow(q,d,tau=tau,steps=128,stats=True);lc=np.column_stack((y[:,0],np.linalg.norm(y[:,1:],axis=1)));g=np.linalg.norm(np.diff(lc,axis=0),axis=1);print(tau,'time',time.monotonic()-t,'jump',g.max(),'gain',np.mean(lc[:,1]-.27), 'old gain',np.mean(old[:,4]-.27),'L',lc[:,0].min(),lc[:,0].max(),'rgb',rgb(y,N).min(),rgb(y,N).max(),info,flush=True)
 np.savez(Path(__file__).parent/f'pilot_{tau}.npz',h=h,lc=lc)
