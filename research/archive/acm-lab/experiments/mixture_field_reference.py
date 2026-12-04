"""ACM mixture-aware reference operator; no GUI, no image or private dataset bundled.
All arguments are in the same linear RGB basis. Caller supplies the category/mixture prior,
endpoint displacement and spatial scale. Optional bounds are for a bounded output space,
not scene-linear RAW. This is a trial operator, not an optical matte estimator.
"""
import numpy as np

def lap(x):
    z=np.zeros_like(x)
    d=x[:,1:]-x[:,:-1];z[:,1:]+=d;z[:,:-1]-=d
    d=x[1:]-x[:-1];z[1:]+=d;z[:-1]-=d
    return z

def solve_field(prior,upper,length,iterations=500,tol=1e-6):
    """Minimize 1/2||a-prior||² + length²/2||grad(a-prior)||², 0<=a<=upper."""
    p=np.asarray(prior,np.float32);u=np.asarray(upper,np.float32)
    lam=float(length)**2
    a=np.minimum(np.maximum(p,0),u);y=a.copy();t=1.;step=1/(1+8*lam)
    for it in range(iterations):
        d=y-p;v=np.clip(y-step*(d+lam*lap(d)),0,u)
        nt=(1+np.sqrt(1+4*t*t))/2
        if np.sum((y-v)*(v-a),dtype=np.float64)>0:
            nt=1.;y=v.copy()
        else:y=v+(t-1)/nt*(v-a)
        a=v;t=nt
        if it%20==19:
            d=a-p;pg=a-np.clip(a-(d+lam*lap(d)),0,u)
            if np.max(np.abs(pg))<tol:break
    d=a-p;pg=a-np.clip(a-(d+lam*lap(d)),0,u)
    return a,{'iterations':it+1,'projected_gradient_max':float(np.max(np.abs(pg)))}

def apply(image,mask,delta,prior,*,length,bounds=None,iterations=500):
    """Reference integration API. delta: constant RGB displacement of a palette endpoint.
    prior: contribution proxy in [0,1], not necessarily physical alpha.
    mask: existing coarse spatial mask. Returns RGB, scalar field, convergence diagnostics.
    """
    x=np.asarray(image,np.float32);m=np.asarray(mask,np.float32)
    D=np.asarray(delta,np.float32);p=np.asarray(prior,np.float32)
    if x.ndim!=3 or x.shape[-1]!=3 or m.shape!=x.shape[:2] or p.shape!=m.shape or D.shape!=(3,):
        raise ValueError('shape mismatch')
    if not all(np.all(np.isfinite(v)) for v in (x,m,D,p)) or not np.isfinite(length) or length<0 or iterations<1:
        raise ValueError('invalid input')
    m=np.clip(m,0,1)
    if not np.any(D):return x.copy(),np.zeros_like(m),{'iterations':0,'projected_gradient_max':0.}
    p=m*np.clip(p,0,1);u=m.copy()
    if bounds is not None:
        lo,hi=bounds
        if not np.isfinite(lo) or not np.isfinite(hi) or lo>=hi or x.min()<lo-1e-6 or x.max()>hi+1e-6:
            raise ValueError('invalid bounds/input outside bounded space')
        for k in range(3):
            if D[k]>0:u=np.minimum(u,np.maximum(0,(hi-x[...,k])/D[k]))
            elif D[k]<0:u=np.minimum(u,np.maximum(0,(lo-x[...,k])/D[k]))
    a,info=solve_field(p,u,length,iterations)
    return x+a[...,None]*D,a,info
