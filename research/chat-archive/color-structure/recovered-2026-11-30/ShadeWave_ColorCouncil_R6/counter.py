from evidence import *
from scipy.ndimage import gaussian_filter
from pathlib import Path
import json
P=Path(__file__).parent
rows=[]
for i in range(6):
 rng=np.random.default_rng(9330+i);h,w=64,96;y,z=np.indices((h,w));f=np.array([.62,.43,.055]);b=np.array([.13,.29,.08]);a=gaussian_filter((((z-19)**2+(y-32)**2)<15**2).astype(float),2.);k=gaussian_filter((((z-62)**2+(y-32)**2)<12**2).astype(float),1.5);third=(f+b)/2
 x=a[...,None]*f+(1-a[...,None])*((1-k[...,None])*b+k[...,None]*third)+rng.normal(0,.0008,(h,w,3));sp=[(32,19,1),(32,46,0)];roi=k>.999
 for name,s in [('two_spots',sp),('explicit_third_negative',sp+[(32,62,0)])]:
  for local in [False,True]:
   m,u,_=evidence(x,s,local);rows.append(dict(seed=i,method=name,local=local,third_weight=float(m[roi].mean()),third_unknown=float(u[roi].mean()),mae=float(abs(m-a).mean())))
# Positive-only with no negative seeds: fallback is exactly old selector.
x,F,B,a,spots,other=fixture('near',39);p=baseline(lch(x),*seed(lch(x),spots[0][1],spots[0][0]));m,u,_=evidence(x,[spots[0]]);assert np.array_equal(p,m) and np.all(u==1)
for method in ['two_spots','explicit_third_negative']:
 for local in [False,True]:
  r=[z for z in rows if z['method']==method and z['local']==local];print(method,local,{k:float(np.mean([z[k] for z in r])) for k in ['third_weight','third_unknown','mae']})
(P/'counter.json').write_text(json.dumps(rows,indent=2))
