"""Independent linear-light two-color mixtures: evaluate selection weight against known alpha, not semantic labels."""
import json,numpy as np
from selection import *
from mixture import fit3
from gamut_reference import SPACES,lab
from pathlib import Path
P=Path(__file__).parent
pairs=[([.80,.43,.025],[.16,.23,.035]),([.75,.49,.025],[.38,.25,.018]),([.65,.38,.05],[.52,.35,.08]),([.28,.45,.06],[.47,.33,.025])]
rows=[]
for i,(a,b) in enumerate(pairs):
    rng=np.random.default_rng(510+i); H,W=64,200; alpha=np.clip((145-np.arange(W))/90,0,1); x=alpha[None,:,None]*np.array(a)+(1-alpha[None,:,None])*np.array(b); x=np.broadcast_to(x,(H,W,3)).copy(); x+=rng.normal(0,.003,x.shape); x[H//2]=alpha[:,None]*a+(1-alpha[:,None])*b
    q0=lab(x,SPACES['sRGB']);q=np.stack([q0[...,0],np.hypot(q0[...,1],q0[...,2]),np.degrees(np.arctan2(q0[...,2],q0[...,1]))%360],-1); sx,sy=20,H//2;a0,s=seed(q,sx,sy); f=fit(q,a0,s);g,guard,info=fit3(q,sx,sy)
    for name,m in [('base',baseline(q,a0,s)),('axis',adaptive(q,a0,s,f)),('joint',g),('joint_guard',guard)]:
        line=m[sy]; ramp=(alpha>0)&(alpha<1); d=np.diff(line);rows.append(dict(pair=i,method=name,mae=float(np.mean(abs(line[ramp]-alpha[ramp]))),max_slope_ratio=float(max(abs(d))*90),reversals=int(sum(d>1e-5)),target=float(line[20]),background=float(line[-20]),guard=info['guard']))
(P/'boundary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
