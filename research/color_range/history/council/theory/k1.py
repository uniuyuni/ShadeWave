import numpy as np
from scipy.ndimage import uniform_filter1d as U, gaussian_filter1d as G
def box(v,r): return U(v,2*r+1,mode='nearest')
def wgf(x,D,w,r,eps):
    sw=box(w,r)+1e-9; mx=box(w*x,r)/sw; mD=box(w*D,r)/sw
    a=(box(w*x*D,r)/sw-mx*mD)/(box(w*x*x,r)/sw-mx*mx+eps); b=mD-a*mx
    return a,b
def run(x,D,r,eps,tau=None,it=3):
    w=np.ones_like(x); 
    for i in range(it if tau else 1):
        a,b=wgf(x,D,w,r,eps); out=box(a,r)*x+box(b,r)
        if tau: w=np.where(D<a*x+b-1e-4,tau,1.)   # per-pixel-centred residual approx
    return out
N=400;F,B,g=.20,.50,3.0
for sig in (0.5,6,12):
  for mF in (1.,.5):
    al=G((np.arange(N)<200).astype(float),sig)
    x=al*F+(1-al)*B; m=mF*np.exp(-((1-al)/.25)**2/2); D=m*(g-1)*x
    ideal=al*mF*(g-1)*F
    for name,tau,r in (('K1',None,20),('A',.05,20)):
        o=np.clip(run(x/.3,D/.3,r,4e-3,tau)*.3,0,None)
        i5=np.argmin(abs(al-.5)); 
        y=x+o; lo,hi=sorted((F+mF*(g-1)*F,B))
        print(f"sig{sig} mF{mF} {name}: rho@a.5={(o[i5]-D[i5])/(ideal[i5]-D[i5]+1e-9):.2f} leafdip={np.min((o-D)[:200])/((g-1)*F*mF):.3f} overshoot={max(y.max()-hi,0):.3f} undershoot={max(lo-y.min(),0):.3f} sumratio={o.sum()/D.sum():.3f} maxerr={np.abs(o-ideal).max()/((g-1)*F*mF):.2f}")
