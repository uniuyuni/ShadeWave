import json,numpy as np
from geometry import *
from pathlib import Path
O=Path(__file__).parent
rows=[];ramps=[];blue=[];matches=[]
for name,n in SPACES.items():
 for h in np.arange(0,360,5):
  s=HueSlice(np.deg2rad(h),n,257);p=coeff(s.h,n);lc,cc,_=capacity(p,component(p,0))
  for tag,L in [('dark',lc*.6),('cusp',lc),('bright',lc+(1-lc)*.55)]:
   Cmax=connected_cap(s.q(L,0),s.e,n,1.)
   for sat in [.7,.95,1.]:
    C=Cmax*sat
    for u in [0,.25,.5,.75,1.]:
     d=C*np.expm1(.55*u);l,c=anchored(s,L,C,d);y=rgb(s.q(l,c),n);feasible=np.all((rgb(s.q(L,C+d),n)>=-2e-10)&(rgb(s.q(L,C+d),n)<=1+2e-10));rows.append([name,float(h),tag,sat,u,C,d,c-C,l-L,max(0,-y.min(),y.max()-1),float(np.hypot(l-L,c-C-d)) if feasible else None])
  # new fixed C lightness ramps: choose C=0.55 cusp and input L range in the connected component
  C=.55*cc;iv=s.l_intervals(C,0,1)
  for a,b in iv:
   if b-a<1e-5:continue
   ls=np.linspace(a+1e-8,b-1e-8,41);d=C*np.expm1(.55*.8);inp=np.column_stack((ls,np.full_like(ls,C)));out=np.array([anchored(s,l,C,d) for l in ls]);gain=np.mean(out[:,1]-C)
   # matched nearest comparator on this ramp, reuse output for new method (different fixture from old C ramps)
   lo=0.;hi=1.
   for _ in range(10):
    z=(lo+hi)/2;test=np.array([s.nearest(l,C,d*z) for l in ls]);gm=np.mean(test[:,1]-C);lo,hi=(z,hi) if gm<gain else (lo,z)
   z=(lo+hi)/2;test=np.array([s.nearest(l,C,d*z) for l in ls]);
   def stats(v):
    r=np.diff(v,axis=0)/np.diff(ls)[:,None];return [float(np.min(r[:,0])),float(np.min(np.linalg.norm(r,axis=1))),float(np.sqrt(np.mean((np.linalg.norm(r,axis=1)-1)**2))),float(np.max(np.linalg.norm(np.diff(r,axis=0),axis=1))),float(np.mean(v[:,1]-C))]
   ramps.append([name,float(h),a,b,z,stats(out),stats(test)])
 print('done',name,flush=True)
# Detailed blue gap: choose points just below first radial boundary at near cusp brightness; scan slider.
n=N
for h in np.arange(264.06,264.251,.005):
 s=HueSlice(np.deg2rad(h),n,2049);p=coeff(s.h,n);ivs=components(p)
 if len(ivs)<2:continue
 lc,cc,t=capacity(p,ivs[0]);C=cc*.999;L=lc;d=C*np.expm1(.55)
 for u in np.linspace(0,1,21):
  dd=C*np.expm1(.55*u);a=anchored(s,L,C,dd,False);b=anchored(s,L,C,dd,True);blue.append([float(h),float(u),L,C,*a,*b,bool(a[1]/a[0]>ivs[0][1]+1e-8),bool(b[1]/b[0]>ivs[0][1]+1e-8)])
out={'rows':rows,'ramps':ramps,'blue':blue};(O/'metrics.json').write_text(json.dumps(out,indent=2));
for name in SPACES:
 r=[x for x in rows if x[0]==name];a=[x for x in r if x[3]>=.95 and x[4]==1];groups={}
 for x in r:groups.setdefault(tuple(x[1:4]),[]).append(x)
 m=sum(any(np.diff([x[7] for x in v])<-1e-8) for v in groups.values());g=[x for x in ramps if x[0]==name];print(name,'n',len(r),'gain',np.mean([x[7]/x[6] for x in a]),'absL',np.mean([abs(x[8]) for x in a]),'max gamut',max(x[9] for x in r),'max feasible err',max(x[10] or 0 for x in r),'slider reversals',m,'ramp count',len(g),'min slope',[min(x[i][0] for x in g) for i in [5,6]],'min norm',[min(x[i][1] for x in g) for i in [5,6]],'mean rms',[np.mean([x[i][2] for x in g]) for i in [5,6]],'max curvature',[max(x[i][3] for x in g) for i in [5,6]],'mean gain',[np.mean([x[i][4] for x in g]) for i in [5,6]])
print('blue',len(blue),sum(x[-2] for x in blue),sum(x[-1] for x in blue));print('max delta',max(blue,key=lambda x:abs(x[5]-x[7])))
