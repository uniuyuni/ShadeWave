"""Research only: GMM seed proposal + local linear-light component projection."""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_erosion
from mixture import fit3
from selection import seed,baseline,smooth
from gamut_reference import SPACES,lab,rgb
N=SPACES['sRGB']
def lch(x):
 q=lab(x,N);return np.stack([q[...,0],np.linalg.norm(q[...,1:],axis=-1),np.degrees(np.arctan2(q[...,2],q[...,1]))%360],-1)
def blur(x,s):return gaussian_filter(x,(s,s,0))
def propagate(x,mask):
 d,idx=distance_transform_edt(~mask,return_indices=True);return blur(blur(x,2)[idx[0],idx[1]],3),d
def estimate(x,px,py,kmax=4):
 q=lch(x);a,s=seed(q,px,py);base=baseline(q,a,s);g,guard,info,model,z=fit3(q,px,py,kmax,details=True)
 grad=np.sqrt(sum(np.sum(v*v,axis=-1) for v in np.gradient(blur(x,3),axis=(0,1))))
 noise=1.4826*np.median(np.abs(x-blur(x,1)));threshold=max(.0003,5*noise*np.sqrt(6)/(np.sqrt(8*np.pi)*9));flat=grad<=threshold
 Fseed=binary_erosion((g>.9)&flat,iterations=2);Bseed=binary_erosion((g<.02)&flat,iterations=2)
 info.update(noise=float(noise),threshold=float(threshold),Fseeds=int(Fseed.sum()),Bseeds=int(Bseed.sum()))
 if not info['guard'] or min(Fseed.sum(),Bseed.sum())<16:return base,g,base,None,None,np.zeros_like(base),info|{'status':'fallback'}
 F,df=propagate(x,Fseed);B,db=propagate(x,Bseed);v=F-B;den=np.sum(v*v,axis=-1);norm=np.sqrt(den);p=np.clip(np.sum((x-B)*v,axis=-1)/np.maximum(den,1e-12),0,1)
 residual=np.linalg.norm(x-(B+p[...,None]*v),axis=-1);tol=max(.012,6*noise);c=(1-smooth((residual-tol)/tol))*smooth((norm-tol)/tol)
 scale=.20*max(x.shape[:2]);c*=1-smooth((np.maximum(df,db)-scale)/scale)
 info.update(status='project',confidence_mean=float(c.mean()),residual_median=float(np.median(residual)))
 return base,g,base+c*(p-base),F,B,c,info

def edit(x,F,B,c,base,amount):
 q=lab(x,N);t=q.copy();t[...,0]+=amount*base;direct=rgb(t,N)-x
 if F is None:return x+direct
 v=F-B;p=np.clip(np.sum((x-B)*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-12),0,1);fq=lab(F,N);ft=fq.copy();ft[...,0]+=amount;delta=rgb(ft,N)-F
 return x+direct*(1-c[...,None])+c[...,None]*p[...,None]*delta
