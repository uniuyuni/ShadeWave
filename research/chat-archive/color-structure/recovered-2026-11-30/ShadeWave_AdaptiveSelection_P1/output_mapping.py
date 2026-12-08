"""Display rendering research. Signed linear destination RGB, not sensor values."""
import numpy as np
from gamut_reference import XYZ_S,XYZ_P,XYZ_A,SPACES,lab,rgb
MATRICES=dict(zip(SPACES,[XYZ_S,XYZ_P,XYZ_A]))
WEIGHTS={k:m[1]/m[1].sum() for k,m in MATRICES.items()}
def tone(x,w):
    y=x@w
    return x/(1+np.maximum(y,0))[...,None]
def current_export(x):
    y=x@np.array([.2126,.7152,.0722]);out=x.copy()
    for _ in range(10):
        bad=(out<0).any(-1);out[bad]=y[bad,None]+.9*(out[bad]-y[bad,None])
    return np.clip(out,0,1)
def negative(x,w):
    y=x@w;d=x-y[...,None];mn=d.min(-1)
    s=np.minimum(1,np.divide(np.maximum(y,0),-mn,out=np.full_like(y,np.inf),where=mn<0));return np.where((y>0)[...,None],y[...,None]+s[...,None]*d,0.)
def radial(x,w,k=None):
    y=x@w;d=x-y[...,None];lo=np.maximum(y,1e-30);hi=np.maximum(1-y,1e-30)
    r=np.maximum(np.max(-d,axis=-1)/lo,np.max(d,axis=-1)/hi)
    if k is None:g=np.minimum(r,1)
    else:
        z=np.maximum(r-k,0);g=np.where(r<=k,r,k+(1-k)*z/(1-k+z))
    s=np.divide(g,r,out=np.ones_like(r),where=r>0)
    out=y[...,None]+s[...,None]*d
    return np.where(((y>0)&(y<1))[...,None],out,np.where((y>=1)[...,None],1.,0.))
def joint_peak(x,w):
    z=negative(x,w);return z/(1+np.maximum(z.max(-1),0))[...,None]
def run(x,w):
    t=tone(x,w)
    return {'export_proxy':current_export(t),'tone_clip':np.clip(t,0,1),'negative_then_tone_clip':np.clip(tone(negative(x,w),w),0,1),'tone_radial_hard':radial(t,w),'tone_radial_soft':radial(t,w,.8),'joint_peak':joint_peak(x,w)}

def perceptual_y(x,w,n):
    """Preserve physical destination luminance and OKLab hue; search feasible C/L.
    Bisection is a feasible bracket, not globally maximal or connected-component proof.
    """
    shape=x.shape;v=x.reshape(-1,3);y=v@w;q=lab(v,n);L=q[:,0];C=np.linalg.norm(q[:,1:],axis=1);out=radial(v,w);ok=(v.min(-1)>=0)&(v.max(-1)<=1);out[ok]=v[ok]
    ids=np.flatnonzero(~ok&(L>1e-12)&(C>1e-12)&(y>0)&(y<1));a=q[ids];yy=y[ids];e=a[:,1:]/C[ids,None];lo=np.zeros(len(ids));hi=C[ids]/L[ids];
    def eval_(t):
        z=rgb(np.column_stack((np.ones(len(ids)),e*t[:,None])),n);Y=z@w
        z=z*np.divide(yy,Y,out=np.zeros_like(yy),where=Y>0)[:,None];valid=(Y>0)&(z.min(-1)>=0)&(z.max(-1)<=1);return z,valid
    for _ in range(35):
        mid=(lo+hi)*.5;_,valid=eval_(mid);lo=np.where(valid,mid,lo);hi=np.where(valid,hi,mid)
    z,valid=eval_(lo);out[ids[valid]]=z[valid];return out.reshape(shape)
