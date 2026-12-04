"""Convex secant-metric box projection for bounded display-referred C+.
Exact chord mapping for source/target, approximate perceptual metric elsewhere.
"""
import numpy as np
from itertools import product
from gamut_reference import M,N,rgb,lab

def secant(q,d,n=N,*,hue_weight=16.):
    q=np.asarray(q,float);d=np.broadcast_to(d,(len(q),));C=np.linalg.norm(q[:,1:],axis=1);e=q[:,1:]/np.maximum(C[:,None],1e-30);t=q.copy();t[:,1:]+=e*d[:,None]
    x=rgb(q,n);r=rgb(t,n);out=t.copy();active=(d>0)&(C>1e-12);bad=active&np.any((r<0)|(r>1),axis=1);out[~active]=q[~active]
    if not bad.any():return out
    z0=q[bad];z1=t[bad];z=r[bad];ee=e[bad];u=z0@M.T;v=z1@M.T;den=u*u+u*v+v*v
    # A maps Lab chord to RGB exactly. Inverse maps RGB to affine Lab proxy.
    B=np.linalg.inv(M)[None,:,:]@(np.linalg.inv(n)[None,:,:]/np.maximum(den[:,:,None],1e-24))
    H=np.zeros_like(B);H[:,0,0]=1;H[:,1,1:]=ee;H[:,2,1:]=np.column_stack((-ee[:,1],ee[:,0]))*np.sqrt(hue_weight)
    W=H@B;G=np.swapaxes(W,1,2)@W
    # positive definite QP; enumerate all 27 statuses (free,lower,upper).
    best=np.full(len(z),np.inf);sol=x[bad].copy()
    for status in product((-1,0,1),repeat=3):
        f=np.flatnonzero(np.array(status)==0);k=np.flatnonzero(np.array(status)!=0);y=z.copy()
        if len(k):y[:,k]=(np.array(status)[k]>0).astype(float)
        if len(f) and len(k):
            g=G[:,f][:,:,f];rhs=np.einsum('nij,nj->ni',G[:,f][:,:,k],z[:,k]-y[:,k]);y[:,f]=z[:,f]+np.linalg.solve(g,rhs[...,None])[...,0]
        good=np.all((y>=-1e-12)&(y<=1+1e-12),axis=1);delta=y-z;cost=np.einsum('ni,nij,nj->n',delta,G,delta);take=good&(cost<best);best[take]=cost[take];sol[take]=y[take]
    out[bad]=lab(sol,n)
    return out
