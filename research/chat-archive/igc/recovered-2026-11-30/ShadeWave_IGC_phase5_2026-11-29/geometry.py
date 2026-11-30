"""Polynomial hue-slice capacity diagnostics; sampled projection still approximate."""
import numpy as np
from gamut_reference import M,N,SPACES,rgb,lab,realroots,intervals,HueSlice,connected_cap

def coeff(h,n):
 k=M@np.array([0,np.cos(h),np.sin(h)])
 return n@np.array([k**3,3*k*k,3*k,np.ones(3)]).T

def components(p):
 cuts=sorted(set([0.]+[r for a in p for r in realroots(a) if r>0]))
 out=[]
 for a,b in zip(cuts,cuts[1:]+[np.inf]):
  m=(a+b)/2 if np.isfinite(b) else a+max(1,a)
  if min(np.polyval(v,m) for v in p)>=0:
   if out and abs(out[-1][1]-a)<1e-10:out[-1]=(out[-1][0],b)
   else:out.append((a,b))
 return out

def capacity(p,iv):
 a,b=iv
 if not np.isfinite(b):raise ValueError('unbounded interval')
 ts=[a,b]
 for v in p:
  ts.extend(t for t in realroots(v[1:]*[1,2,3]) if a<t<b)
 for i in range(3):
  for j in range(i):ts.extend(t for t in realroots(p[i]-p[j]) if a<t<b)
 t=np.array(ts);v=np.stack([np.polyval(v,t) for v in p],axis=1);L=v.max(axis=1)**(-1/3);j=np.argmax(t*L)
 return float(L[j]),float(t[j]*L[j]),float(t[j])

def component(p,t):
 iv=components(p)
 if not iv:raise ValueError('empty slice')
 return min(iv,key=lambda ab:abs(t-np.clip(t,*ab)))

if __name__=='__main__':
 import json
 out={}
 for name,n in SPACES.items():
  split=[];max_t=0.;max_error=0.;worst=None
  for h in np.arange(0,360,.1):
   p=coeff(np.deg2rad(h),n);iv=components(p);max_t=max(max_t,max(b for a,b in iv));caps=[capacity(p,z) for z in iv]
   if len(iv)>1:split.append([float(h),iv,caps])
   if abs(h-round(h))<1e-8:
    s=HueSlice(np.deg2rad(h),n,97);delta=max(c[1] for c in caps)-s.capacity(0,1,0)
    if delta>max_error:max_error=delta;worst=float(h)
  out[name]={'split_count':len(split),'split':split,'max_t':max_t,'sampled_capacity_error_max_97':max_error,'worst_hue':worst}
  print(name,{k:v for k,v in out[name].items() if k!='split'},'first last',split[:1],split[-1:])
 open('/mnt/data/igc_phase3/geometry_metrics.json','w').write(json.dumps(out,indent=2))

def reachable(p,t0,C0):
    """Connected t interval with a feasible L and C>=C0. Root partition.
    Requires C0>0 and a feasible input. Components can meet at a tangent.
    """
    a,b=component(p,t0)
    if C0<=0:return a,b
    r=p*C0**3;r[:,0]-=1
    cuts=sorted(set([a,b]+[t for v in r for t in realroots(v) if a<t<b]))
    iv=[]
    for lo,hi in zip(cuts,cuts[1:]):
        if max(np.polyval(v,(lo+hi)/2) for v in r)<=1e-13:
            if iv and abs(iv[-1][1]-lo)<1e-10:iv[-1]=(iv[-1][0],hi)
            else:iv.append((lo,hi))
    for t in cuts:
        if max(np.polyval(v,t) for v in r)<=1e-13 and not any(lo-1e-10<=t<=hi+1e-10 for lo,hi in iv):iv.append((t,t))
    if not iv:return t0,t0
    return min(iv,key=lambda ab:abs(t0-np.clip(t0,*ab)))

def anchored(s,L,C,d,safe=True):
    """Research reference, not LUT. Exact capacity roots, local grid minimization."""
    if d<=0 or C<=1e-12:return L,C
    from scipy.optimize import minimize_scalar
    p=coeff(s.h,s.n);t0=C/L
    iv=reachable(p,t0,C) if safe else None
    H=max(0,capacity(p,iv)[1]-C) if safe else max(0,max(capacity(p,ab)[1] for ab in components(p))-C)
    # Existing connected fixed-L path cap. Do not jump to a disjoint feasible target.
    F=max(0,min(d,s.fixed(L,C,d)[1]-C));r=max(0,H-F)
    g=F+(r*(-np.expm1(-(d-F)/r)) if d>F and r>1e-12 else 0)
    if d<=F+1e-10:return L,C+d
    if g<=1e-12:return L,C
    if not safe:return s.nearest(L,C,g)
    T=C+g;a,b=iv
    def point(t):
        if t<=0:return np.inf,L,C
        v=np.array([np.polyval(w,t) for w in p]);hi=min(v.max()**(-1/3),T/t);lo=C/t
        if hi<lo-1e-10 or min(v)<-2e-10:return np.inf,L,C
        l=np.clip((L+t*T)/(1+t*t),lo,max(lo,hi));c=t*l
        return (l-L)**2+(c-T)**2,l,c
    # Include exact cusp and input direction; refine minima on sampled intervals.
    ts=np.unique(np.r_[np.linspace(a,b,257),np.clip(t0,a,b),capacity(p,iv)[2]])
    v=np.stack([np.polyval(w,ts) for w in p],axis=-1);den=np.maximum(ts,1e-30);lo=C/den;hi=np.minimum(v.max(axis=1)**(-1/3),T/den);l=np.minimum(hi,np.maximum(lo,(L+ts*T)/(1+ts*ts)));c=ts*l
    cost=np.where((lo<=hi+1e-10)&(ts>0)&(v.min(axis=1)>=-2e-10),(l-L)**2+(c-T)**2,np.inf)
    best=(g*g,L,C)
    for j in np.flatnonzero((cost<=np.r_[np.inf,cost[:-1]])&(cost<=np.r_[cost[1:],np.inf])&np.isfinite(cost)):
        z=point(ts[j]);left=ts[max(j-1,0)];right=ts[min(j+1,len(ts)-1)]
        if right>left:
            w=point(minimize_scalar(lambda t:point(t)[0],bounds=(left,right),method='bounded',options={'xatol':1e-12}).x)
            if w[0]<z[0]:z=w
        if z[0]<best[0]:best=z
    return float(best[1]),float(best[2])
