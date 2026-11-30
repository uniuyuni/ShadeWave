import json,numpy as np
from gamut_reference import *
from collections import defaultdict
# deterministic saturated fixtures: hue slice along boundary at L fractions of the hue cusp
rows=[]; grad=[]; mono=[]; neutral=[]; transitions=[]
for space,n in SPACES.items():
  for h in [28,58,105,140,195,265,300,340]:
    s=HueSlice(np.deg2rad(h),n)
    j=np.argmax(s.t*s.lmax);lc=s.lmax[j];cc=s.t[j]*lc
    for tag,L in [('dark',lc*.6),('cusp',lc),('bright',lc+(1-lc)*.55)]:
      # exact first connected cap; cusp sampled approx, intentional
      Cmax=connected_cap(s.q(L,0),s.e,n,1.)
      for sat in [.7,.95,1.]:
        C=Cmax*sat;x=rgb(s.q(L,C),n)
        last=-1; lastn=-1; lasts=-1
        for u in [0,.25,.5,.75,1]:
          d=C*np.expm1(.55*u)
          a,b,hh=s.direction(L,C,d) if u else (L,C,s.h)
          f,g=s.fixed(L,C,d) if u else (L,C)
          p,q=s.enhance(L,C,d)
          if q<last-1e-8:mono.append([space,h,tag,sat,u,last,q])
          last=q
          nl,nc=s.nearest(L,C,d); sl,sc=s.nearest(L,C,d,soft=True)
          if nc<lastn-1e-8:mono.append(['nearest',space,h,tag,sat,u,lastn,nc])
          if sc<lasts-1e-8:mono.append(['nearestsoft',space,h,tag,sat,u,lasts,sc])
          lastn=nc;lasts=sc
          for mode,l,c,ang in [('direction',a,b,hh),('fixed',f,g,s.h),('joint',p,q,s.h),('nearest',nl,nc,s.h),('nearestsoft',sl,sc,s.h)]:
            y=rgb([l,c*np.cos(ang),c*np.sin(ang)],n)
            rows.append([space,h,tag,sat,u,mode,C,d,c-C,l-L,max(0.,-y.min(),y.max()-1),abs(np.arctan2(np.sin(ang-s.h),np.cos(ang-s.h))),float(np.linalg.norm(y-x))])
    # fixed L saturated ramp: test chroma ordering and local response around shoulder
    L=lc+(1-lc)*.35;Cmax=connected_cap(s.q(L,0),s.e,n,1.)
    cs=np.linspace(.6*Cmax,Cmax,21);pts=[];fixedpts=[];nn=[];ss=[]
    for C in cs:
      d=C*np.expm1(.55*.8);pts.append(s.enhance(L,C,d));fixedpts.append(s.fixed(L,C,d));nn.append(s.nearest(L,C,d));ss.append(s.nearest(L,C,d,soft=True))
    pts=np.array(pts);fixedpts=np.array(fixedpts);inc=np.diff(pts,axis=0);fin=np.diff(fixedpts,axis=0)
    grad.append([space,h,float(np.min(inc[:,1])),float(np.min(np.linalg.norm(inc,axis=1)/(cs[1]-cs[0]))),float(np.max(np.linalg.norm(np.diff(inc,axis=0),axis=1)/(cs[1]-cs[0]))),float(np.min(np.linalg.norm(fin,axis=1)/(cs[1]-cs[0]))),*[float(v) for p in (nn,ss) for v in (np.min(np.diff(np.array(p),axis=0)[:,1]),np.min(np.linalg.norm(np.diff(np.array(p),axis=0),axis=1)/(cs[1]-cs[0])),np.max(np.linalg.norm(np.diff(np.array(p),n=2,axis=0),axis=1)/(cs[1]-cs[0])))]] )
  # exact primary and secondary, tests not assumed cusp for all hues
  for x in np.array([[1,0,0],[1,1,0],[0,0,1],[0,1,0],[0,1,1],[1,0,1],[.8,.0,.0],[1,.7,0],[1,.9,.1]]):
    L,a,b=lab(x,n);C=np.hypot(a,b);h=np.arctan2(b,a);s=HueSlice(h,n);d=C*np.expm1(.55)
    p,q=s.enhance(L,C,d);neutral.append([space,x.tolist(),L,C,p-L,q-C,max(0.,-rgb(s.q(p,q),n).min(),rgb(s.q(p,q),n).max()-1)])
# summaries
out={'count':len(rows),'max_excursion':float(max(z[-3] for z in rows)),'max_overshoot':float(max(z[8]-z[7] for z in rows if z[5] in ('nearest','nearestsoft'))),'min_gain':float(min(z[8] for z in rows if z[5] in ('nearest','nearestsoft'))),'no_op_nonzero':sum(z[-1]!=0 for z in rows if z[4]==0),'monotonic_failures':mono,'grad':grad,'corners':neutral,'summary':{}}
for space in SPACES:
 for tag in ('dark','cusp','bright','all'):
  for mode in ('direction','fixed','joint','nearest','nearestsoft'):
   r=np.array([z[6:] for z in rows if z[0]==space and (tag=='all' or z[2]==tag) and z[3]>=.95 and z[4]==1 and z[5]==mode]);
   out['summary'][f'{space}/{tag}/{mode}']={'n':len(r),'gain_fraction':float(np.mean(r[:,2]/r[:,1])),'gain_mean':float(r[:,2].mean()),'abs_dL_mean':float(np.abs(r[:,3]).mean()),'abs_dL_max':float(np.abs(r[:,3]).max()),'stall':float(np.mean(r[:,2]<1e-6)),'max_excursion':float(r[:,4].max()),'max_hue_deg':float(np.degrees(r[:,5].max()))}
with open('metrics.json','w') as f:json.dump(out,f,indent=2)
print('rows',len(rows),'monotonic_failures',len(mono),'max gamut excursion',max(z[-3] for z in rows))
for k,v in out['summary'].items():
 if k.startswith('sRGB') or '/all/' in k:print(k,{a:round(b,6) for a,b in v.items()})
for space in SPACES:
 g=np.array([x[1:] for x in grad if x[0]==space]);print('gradient',space,'reversals',sum(g[:,1]<-1e-8),'minimum chroma step',g[:,1].min(),'min norm ratio',g[:,2].min(),'max second diff ratio',g[:,3].max(),'fixed min norm ratio',g[:,4].min())
print('corners',neutral)
