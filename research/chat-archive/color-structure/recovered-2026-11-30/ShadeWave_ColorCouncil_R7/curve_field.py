"""Single-anchor lightness edit; order only at fixed OKLab C,h."""
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.interpolate import RegularGridInterpolator, CubicHermiteSpline
from selection import baseline,diff,smooth

def lab_curve(points):
 p=np.asarray(points,float);h=np.diff(p[:,0]);d=np.diff(p[:,1])/h
 if len(p)==2:m=np.repeat(d,2)
 else:
  m=np.r_[d[0]-h[0]*(d[1]-d[0])/(h[0]+h[1]),(h[1:]*d[:-1]+h[:-1]*d[1:])/(h[:-1]+h[1:]),d[-1]+h[-1]*(d[-1]-d[-2])/(h[-1]+h[-2])];m=np.maximum(m,0)
  for i in range(len(d)):
   if m[i]+m[i+1]>3*d[i]:m[i:i+2]*=3*d[i]/(m[i]+m[i+1])
 return CubicHermiteSpline(p[:,0],p[:,1],m)
def target(L,c):return np.where((L>=0)&(L<=1),c(np.clip(L,0,1)),L)
def chroma_weight(q,a,s):return np.exp(-.5*((q[...,1]-a[1])/s[1])**2-.5*(diff(q[...,2],a[2])/s[2])**2)*smooth((q[...,1]-.005)/.025)
def direct(q,a,s,c,mode='base'):
 w=baseline(q,a,s) if mode=='base' else chroma_weight(q,a,s)
 return q[...,0]+w*(target(q[...,0],c)-q[...,0])
class Field:
 def __init__(self,a,s,c,cmax=.45,nL=129,nC=33,nH=72,eps=.02,mode='project'):
  self.a=a;L=np.unique(np.r_[np.linspace(0,1,nL),np.clip(a[0],0,1)]);C=np.unique(np.r_[np.linspace(0,max(cmax,a[1]),nC),a[1]]);h=np.linspace(-180,180,nH+1);i=np.argmin(abs(L-a[0]));LL,CC,HH=np.meshgrid(L,C,h,indexing='ij');q=np.stack([LL,CC,HH+a[2]],-1);raw=direct(q,a,s,c);d=raw-LL
  if mode=='scale':
   min_s=np.min(np.diff(d,axis=0)/np.diff(L)[:,None,None],axis=0);k=np.minimum(1,(1-eps)/np.maximum(-min_s,1e-12));z=LL+d*k[None]
  else:
   z=raw-eps*LL;lo=0.;hi=1-eps;anchor=np.clip(z[i],lo,hi)
   for j in range(len(C)):
    for k in range(len(h)-1):
     v=z[:,j,k];b=anchor[j,k]
     if i>0:v[:i]=np.clip(isotonic_regression(v[:i]).x,lo,b)
     if i<len(L)-1:v[i+1:]=np.clip(isotonic_regression(v[i+1:]).x,b,hi)
     v[i]=b;v[0]=lo;v[-1]=hi
   z+=eps*LL
  z[:,:,-1]=z[:,:,0];self.grid=(L,C,h);self.min_slope=float(np.min(np.diff(z,axis=0)/np.diff(L)[:,None,None]));self.interp=RegularGridInterpolator(self.grid,z,bounds_error=False,fill_value=None)
 def __call__(self,q):
  L=q[...,0];z=np.stack([np.clip(L,0,1),np.clip(q[...,1],self.grid[1][0],self.grid[1][-1]),diff(q[...,2],self.a[2])],-1)
  return np.where((L>=0)&(L<=1),self.interp(z),L)
