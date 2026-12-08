"""UI-independent research candidate. RGB input is scene linear; to_srgb maps
its primaries/white to linear sRGB D65 for OKLab, NOT a display rendering.
The optional bounds are in input RGB coordinates, never implied for RAW.
Chromatic projection is a local edit proxy, not a recovered optical matte.
"""
import numpy as np
import cv2
from acm_mixture_candidate import lab, rgb, blur, smooth, solve_field

NAMES=('red','orange','yellow','green','cyan','blue','purple','magenta')
ANGLES=np.array([28,58,105,140,195,265,300,340])

def scores(q):
    c=np.hypot(q[...,1],q[...,2]); h=np.degrees(np.arctan2(q[...,2],q[...,1]))%360
    g=smooth((c-.006)/.04)
    v=np.exp(-.5*((h[...,None]-ANGLES+180)%360-180)**2/23**2)*g[...,None]
    return v/(v.sum(-1,keepdims=True)+.06+1-g[...,None])

def target(q,dl,dc,hue):
    t=q.copy(); t[...,0]+= .075*dl
    c=np.exp(.55*dc); a=hue*np.pi/6; co=np.cos(a)*c; si=np.sin(a)*c
    t[...,1]=co*q[...,1]-si*q[...,2];t[...,2]=si*q[...,1]+co*q[...,2]
    return t

def split(s):
    s=np.sort(np.asarray(s,np.float64)); n=np.arange(1,len(s)); V=np.cumsum(s); N=len(s)
    if N<2 or s[-1]-s[0]<1e-8:return None
    obj=n*(N-n)/N**2*(V[:-1]/n-(V[-1]-V[:-1])/(N-n))**2; obj[s[1:]==s[:-1]]=-np.inf
    j=np.argmax(obj);return (s[j]+s[j+1])/2

def anchors(x,M,qf,ci,stride=4):
    keep=M[::stride,::stride]>.99; xx=x[::stride,::stride][keep]; qq=qf[::stride,::stride][keep]
    if len(xx)<2:return None,'insufficient_mask_samples'
    angle=np.deg2rad(ANGLES[ci]); v=np.array([np.cos(angle),np.sin(angle)]); s=qq[:,1:]@v; c=split(s)
    if c is None:return None,'degenerate_projection'
    F=np.median(xx[s>c],axis=0); f=np.median(qq[s>c],axis=0)
    # Do not assign an endpoint that the current category model itself rejects.
    # This is a conservative consistency gate, not a calibrated confidence test.
    sf=scores(f); mag=np.linalg.norm(f[1:]);
    if mag<1e-8 or sf[ci]<sf.max() or sf[ci]<=0:return None,'endpoint_not_target_category'
    s=qq[:,1:]@(f[1:]/mag); c=split(s)
    if c is None:return None,'degenerate_projection'
    B=np.median(xx[s<=c],axis=0); b=np.median(qq[s<=c],axis=0)
    return (F,B),None

def _upper(x,d,m,bounds):
    u=m.copy()
    if bounds is not None:
        lo,hi=bounds
        for k in range(3):
            dk=d[...,k]; cap=np.divide(hi-x[...,k],dk,out=np.full_like(m,np.inf,dtype=np.float64),where=dk>0)
            cap=np.where(dk<0,np.divide(lo-x[...,k],dk,out=np.full_like(m,np.inf,dtype=np.float64),where=dk<0),cap)
            u=np.minimum(u,np.maximum(0,cap))
    return u

def apply(image,mask,category,dl=0.,dc=0.,hue=0.,*,to_srgb=None,bounds=None,sigma=2.,length=.6,mode='projection',iterations=500):
    x=np.asarray(image,np.float32);m=np.asarray(mask,np.float32)
    A=np.eye(3) if to_srgb is None else np.asarray(to_srgb,np.float64)
    if x.ndim!=3 or x.shape[-1]!=3 or m.shape!=x.shape[:2] or A.shape!=(3,3):raise ValueError('shape')
    if not all(np.all(np.isfinite(v)) for v in (x,m,A,[dl,dc,hue,sigma,length])) or sigma<0 or length<0 or max(abs(dl),abs(dc),abs(hue))>1 or iterations<1:raise ValueError('invalid input')
    if category not in NAMES or mode not in ('projection','category'):raise ValueError('invalid mode/category')
    if bounds is not None and (not np.all(np.isfinite(bounds)) or bounds[0]>=bounds[1] or x.min()<bounds[0] or x.max()>bounds[1]):raise ValueError('input outside declared bounds')
    inv=np.linalg.inv(A); m=np.clip(m,0,1)
    if not (dl or dc or hue) or not np.any(m):return x.copy(),dict(mode='noop',iterations=0)
    ci=NAMES.index(category); q=lab(x@A.T); p=scores(q)[...,ci]; fallback=None
    if mode=='projection':
        xf=blur(x,sigma); qf=lab(xf@A.T); pair,fallback=anchors(xf,m,qf,ci)
        if pair is not None:
            F,B=pair; f=lab(F@A.T); b=lab(B@A.T); v=f[1:]-b[1:]; dd=v@v
            if dd>1e-16:
                p=np.clip((qf[...,1:]-b[1:])@v/dd,0,1); D=(rgb(target(f,dl,dc,hue))@inv.T-F).astype(np.float64)
                # Bound the endpoint transform along its requested direction in bounded output mode.
                if bounds is not None:
                    D=D*float(_upper(F,D,np.array(1.,np.float64),bounds))
                u=_upper(x,D,m,bounds); a,info=solve_field(m*p,u,length,iterations)
                out=(x+a[...,None]*D).astype(np.float32);out[m==0]=x[m==0]
                return out,dict(mode='projection',anchor_distance=float(np.sqrt(dd)),**info)
            fallback='coincident_anchors'
    D=rgb(target(q,dl,dc,hue))@inv.T-x; a=np.minimum(m*p,_upper(x,D,m,bounds));out=(x+a[...,None]*D).astype(np.float32);out[m==0]=x[m==0]
    return out,dict(mode='category',fallback=fallback,iterations=0)
