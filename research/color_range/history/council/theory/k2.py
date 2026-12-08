import numpy as np
from scipy.ndimage import uniform_filter1d as U, gaussian_filter1d as G, maximum_filter1d as MX, minimum_filter1d as MN
from k1 import box,wgf
def gf(x,D,w,r,eps):
    a,b=wgf(x,D,w,r,eps); sw=box(w,r)+1e-9
    return box(a,r)*x+box(b,r)
N=600;F,B,g=.20,.50,3.0
rng=np.random.default_rng(0)
for tex in (0,.03):
 for sig in (0.5,6,12,24):
  for mF in (1.,.5):
    M=(np.arange(N)<300).astype(float)
    Bt=B+tex*G(rng.standard_normal(N),1.5)*3; Ft=F+tex*.4*G(rng.standard_normal(N),1.5)*3
    al=G(M,sig); x=G(M*Ft+(1-M)*Bt,sig); m=mF*np.exp(-((1-al)/.25)**2/2); D=m*(g-1)*x
    ideal=G(M*mF*(g-1)*Ft,sig); s=(g-1)*F*mF
    res={}
    for r in (20,40):
        xn=x/.3
        res[f'K1r{r}']=gf(xn,D,np.ones(N),r,4e-3)
        # purity weights: position of guide within local range
        lo,hi=MN(xn,4*r+1),MX(xn,4*r+1); t=(xn-lo)/(hi-lo+1e-3); w=np.abs(2*t-1)**4+1e-3
        w=np.where(hi-lo<.15,1.,w)
        res[f'Pr{r}']=gf(xn,D,w,r,4e-3)
    out=[]
    for k,o in res.items():
        o=np.clip(o,0,None); e=(o-ideal)/s; i5=np.argmin(abs(al-.5)); y=x+o; yi=x+ideal
        out.append(f"{k}: rho={(o[i5]-D[i5])/(ideal[i5]-D[i5]+1e-9):.2f} err[{e.min():+.2f},{e.max():+.2f}]")
    e=(D-ideal)/s
    print(f"tex{tex} sig{sig} mF{mF} direct err[{e.min():+.2f},{e.max():+.2f}] | "+" | ".join(out))
