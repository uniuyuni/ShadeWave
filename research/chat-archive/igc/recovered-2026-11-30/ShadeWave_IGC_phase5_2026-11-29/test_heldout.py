from local_envelope import *
from geometry import anchored
import json
from pathlib import Path
O=Path(__file__).parent;e=Envelope(N);rows=[];rev=drops=0;maxexc=maxerr=oldmax=newmax=0.;noop=True
hs=np.arange(264.15,264.301,.005);ss=[HueSlice(np.deg2rad(h),N,257) for h in hs]
for L in [.35,.43,.47,.52,.60]:
 for C in [.16,.23,.27,.29,.31,.34]:
  prev=None
  for h,s in zip(hs,ss):
   x=rgb(s.q(L,C),N)
   if not np.all((x>=-1e-12)&(x<=1+1e-12)):prev=None;continue
   arr=[];orig=[]
   for u in [0,.25,.5,.75,1]:
    d=C*np.expm1(.55*u);a=apply(s,L,C,d,e);b=anchored(s,L,C,d);v=rgb(s.q(*a),N);maxexc=max(maxexc,0,-v.min(),v.max()-1);arr.append(a);orig.append(b)
    if u==0:noop &= a==(L,C)
    t=rgb(s.q(L,C+d),N)
    if np.all((t>=0)&(t<=1)):maxerr=max(maxerr,np.hypot(a[0]-L,a[1]-C-d))
   arr=np.array(arr);orig=np.array(orig);rev+=int(np.any(np.diff(arr[:,1])<-1e-8));drops+=int(np.any(arr[:,1]<C-1e-8))
   if prev is not None:
    newmax=max(newmax,float(np.max(np.linalg.norm(arr-prev[0],axis=1))));oldmax=max(oldmax,float(np.max(np.linalg.norm(orig-prev[1],axis=1))))
   prev=arr,orig;rows.append([float(h),L,C,arr.tolist(),orig.tolist()])
r={'n_inputs':len(rows),'n_evaluations':len(rows)*5,'slider_reversal_groups':rev,'chroma_drop_groups':drops,'max_excursion':maxexc,'no_op_exact':bool(noop),'feasible_max_error':maxerr,'max_jump_old':oldmax,'max_jump_new':newmax};print(r);(O/'heldout_metrics.json').write_text(json.dumps(r,indent=2));(O/'heldout.json').write_text(json.dumps(rows))
