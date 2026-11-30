"""R6 bounded non-transitive evidence / mixture hypothesis; no inferred physical alpha.
Two signed user seed groups required; unknown is explicit diagnostic, not probability.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from network import fixture,metrics,maps,edit,lab,N,lch,baseline,seed
from selection import smooth

def anchors(x,spots,v):
 h,w=x.shape[:2];return np.unique([np.median(x[max(0,i-2):i+3,max(0,j-2):j+3],axis=(0,1)) for i,j,k in spots if k==v],axis=0)

def evidence(x,spots,local=True):
 q=lch(x);base=np.maximum.reduce([baseline(q,*seed(q,j,i)) for i,j,k in spots if k==1]);P=anchors(x,spots,1);B=anchors(x,spots,0)
 if not len(P) or not len(B):return base,np.ones_like(base),{'pairs':0}
 # Keep pair hypotheses separate; choose highest supported pair, no transitive links.
 z=lab(x,N);best=np.zeros_like(base);tbest=best.copy();negative=best.copy();positive=best.copy();any_support=False
 for f in P:
  for b in B:
   v=f-b;d=np.linalg.norm(v);fl,bl=lab(np.stack([f,b]),N);sep=np.linalg.norm(fl-bl)
   if d<.002 or sep<.002:continue
   any_support=True;s=max(.15*sep,.001)
   pf=np.exp(-.5*np.sum((z-fl)**2,axis=-1)/s**2);pb=np.exp(-.5*np.sum((z-bl)**2,axis=-1)/s**2)
   positive=np.maximum(positive,pf);negative=np.maximum(negative,pb)
   t=np.sum((x-b)*v,axis=-1)/d**2;tc=np.clip(t,0,1);res=np.linalg.norm(x-b-tc[...,None]*v,axis=-1)/d
   c=1-smooth((res-.05)/.15)
   if local:
    fm=pf>.7;bm=pb>.7
    if not fm.any() or not bm.any():continue
    df=distance_transform_edt(~fm);db=distance_transform_edt(~bm);r=.20*min(x.shape[:2]);c*=1-smooth((np.maximum(df,db)-r)/r)
   # known endpoints may occur far apart; only mixed pixels require two-sided local evidence.
   take=c>best;best=np.maximum(best,c);tbest=np.where(take,tc,tbest)
 if not any_support:return base,np.ones_like(base),{'pairs':0}
 # A rejected pair does not imply a negative label. Use conservative old selector there.
 direct=base*(1-negative);direct=direct+(1-direct)*positive*(1-negative)
 m=direct+best*(tbest-direct)
 # explicit seed points, deterministic duplicate handling, conflict rejected
 u={}
 for i,j,k in spots:
  if (i,j) in u and u[i,j]!=k:raise ValueError('conflicting seed')
  u[i,j]=k
 for (i,j),k in u.items():m[i,j]=k
 unknown=(1-best)*(1-np.maximum(positive,negative))
 for i,j in u:unknown[i,j]=0
 return np.clip(m,0,1),np.clip(unknown,0,1),{'pairs':len(P)*len(B),'mean_pair_support':float(best.mean())}
