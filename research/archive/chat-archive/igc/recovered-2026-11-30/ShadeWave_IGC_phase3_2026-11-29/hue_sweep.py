"""Dense fixed input L,C sweep across sRGB blue topology transition."""
from geometry import *
import json
from pathlib import Path
out=[]
for h in np.arange(264.,264.401,.001):
 s=HueSlice(np.deg2rad(h),N,257);p=coeff(s.h,N);L,C=.47,.27;d=C*np.expm1(.55);a=anchored(s,L,C,d,False);b=anchored(s,L,C,d,True);out.append([float(h),*a,*b,len(components(p))])
v=np.array(out);g=np.linalg.norm(np.diff(v[:,1:3],axis=0),axis=1);f=np.linalg.norm(np.diff(v[:,3:5],axis=0),axis=1)
for j in [g,f]:
 i=np.argmax(j);print('max step',j[i],v[i:i+2].tolist())
(Path(__file__).parent/'hue_sweep.json').write_text(json.dumps(out,indent=2))
