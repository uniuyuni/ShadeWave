"""Research-only fixed-hue local radial cap regularization; no RAW/ICC integration.
A sampled circular Lipschitz minorant of the neutral-component upper t=C/L cap.
Slope is an experimental numerical bound, not a perceptual JND.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from geometry import coeff,components,capacity,reachable,HueSlice,SPACES,N,rgb

class Envelope:
    def __init__(self,n,step=.01,slope=1.):
        self.n=n;self.step=step;self.slope=slope;self.h=np.arange(round(360/step))*step
        self.raw=np.array([components(coeff(np.deg2rad(h),n))[0][1] for h in self.h]);v=np.tile(self.raw,3);inc=step*slope
        # exact min-plus transform on the sampled circular grid
        for i in range(1,len(v)):v[i]=min(v[i],v[i-1]+inc)
        for i in range(len(v)-2,-1,-1):v[i]=min(v[i],v[i+1]+inc)
        self.cap=v[len(self.h):2*len(self.h)]
        self.changed=self.cap<self.raw-1e-12
    def at(self,h):
        x=(np.rad2deg(h)%360)/self.step;i=int(np.floor(x))%len(self.h);j=(i+1)%len(self.h);f=x-np.floor(x)
        if not(self.changed[i] or self.changed[j]):return components(coeff(h,self.n))[0][1]
        return (1-f)*self.cap[i]+f*self.cap[j]

def apply(s,L,C,d,env,side_guard=False):
    from geometry import anchored
    if d<=0 or C<=1e-12:return L,C
    p=coeff(s.h,s.n);t0=C/L;a,b=reachable(p,t0,C);lim=env.at(s.h)
    if lim is None or b<=max(lim,t0):return anchored(s,L,C,d)
    if side_guard:
        # Upper-side input has no need to cross the local channel minimum
        # on a forward radial move. Diagnostic hard exemption; not C0 proof.
        from geometry import realroots
        mins=[t for v in p for t in realroots(np.polyder(v))
              if 0<t<b and np.polyval(np.polyder(v,2),t)>0]
        if any(t0>=t for t in mins):return anchored(s,L,C,d)
    # Original feasible t0 retained, only upper radial motion limited. Intersect with actual component.
    b=max(a,min(b,max(lim,t0)))
    if b<a+1e-14:return anchored(s,L,C,d) if b<t0-1e-10 else (L,C)
    iv=(a,b);H=max(0,capacity(p,iv)[1]-C)
    F=max(0,min(d,s.fixed(L,C,d)[1]-C,b*L-C));r=max(0,H-F)
    if d<=F+1e-10:return L,C+d
    g=F+(r*(-np.expm1(-(d-F)/r)) if r>1e-12 else 0)
    if g<=1e-12:return L,C
    T=C+g
    def point(t):
        if t<=0:return np.inf,L,C
        v=np.array([np.polyval(w,t) for w in p]);hi=min(v.max()**(-1/3),T/t);lo=C/t
        if hi<lo-1e-10 or min(v)<-2e-10:return np.inf,L,C
        l=np.clip((L+t*T)/(1+t*t),lo,max(lo,hi));return (l-L)**2+(t*l-T)**2,l,t*l
    ts=np.unique(np.r_[np.linspace(a,b,257),np.clip(t0,a,b),capacity(p,iv)[2]])
    v=np.stack([np.polyval(w,ts) for w in p],axis=-1);den=np.maximum(ts,1e-30);lo=C/den;hi=np.minimum(v.max(axis=1)**(-1/3),T/den);l=np.minimum(hi,np.maximum(lo,(L+ts*T)/(1+ts*ts)));c=ts*l
    cost=np.where((lo<=hi+1e-10)&(ts>0)&(v.min(axis=1)>=-2e-10),(l-L)**2+(c-T)**2,np.inf);best=(g*g,L,C)
    for j in np.flatnonzero((cost<=np.r_[np.inf,cost[:-1]])&(cost<=np.r_[cost[1:],np.inf])&np.isfinite(cost)):
        z=point(ts[j]);left=ts[max(j-1,0)];right=ts[min(j+1,len(ts)-1)]
        if right>left:
            w=point(minimize_scalar(lambda t:point(t)[0],bounds=(left,right),method='bounded',options={'xatol':1e-12}).x)
            if w[0]<z[0]:z=w
        if z[0]<best[0]:best=z
    return float(best[1]),float(best[2])
