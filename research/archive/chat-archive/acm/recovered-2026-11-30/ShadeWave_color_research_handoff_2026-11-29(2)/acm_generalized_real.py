"""SDR diagnostic only; no image export or independent visual judgment."""
import json,sys
from pathlib import Path
import numpy as np
from acm_generalized import apply, lab, smooth
from acm_candidate_test import load
x=load(Path(sys.argv[1]),512); h,w=x.shape[:2]; y,t=np.mgrid[:h,:w].astype(np.float32); y/=h-1; t/=w-1
M=smooth((t-.33)/.065)*smooth((y-.22)/.10); core=(t>.78)&(t<.94)&(y>.45)&(y<.67); q=lab(x); rows=[]
for mode in ['category','projection']:
 for dl,dc,hh in [(1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
    z,info=apply(x,M,'yellow',dl,dc,hh,bounds=(0,1),sigma=6,length=1.5,mode=mode)
    d=lab(z)-q; rows.append(dict(mode=mode,dl=dl,dc=dc,hue=hh,core_dL=float(d[...,0][core].mean()),core_ab_shift=float(np.linalg.norm(d[...,1:][core],axis=-1).mean()),gamut_excursion=float(max(0,-z.min(),z.max()-1)),**{k:v for k,v in info.items() if k!='mode'}))
Path(sys.argv[2]).write_text(json.dumps(rows,indent=2))
