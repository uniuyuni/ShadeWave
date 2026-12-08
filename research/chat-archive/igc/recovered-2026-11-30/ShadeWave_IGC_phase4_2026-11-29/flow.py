"""Fixed-hue local C+ continuation via control-barrier velocity projection.
Bounded SDR linear matrix RGB only. Not a scene-linear operator.
"""
import numpy as np
from gamut_reference import M,N,rgb,lab

def project_velocity(A,b):
    """Euclidean projection of (0,1) onto 2D halfplanes A v<=b.
    Origin feasible, b>=0. Enumerate active constraints (0,1,2).
    """
    n=len(A);v0=np.broadcast_to([0.,1.],(n,2));out=np.zeros((n,2));cost=np.ones(n)
    def try_(v,valid=True):
        nonlocal out,cost
        e=np.sum((v-v0)**2,axis=1);good=valid&(e<cost)&np.all(np.einsum('nki,ni->nk',A,v)<=b+1e-11,axis=1)
        out[good]=v[good];cost[good]=e[good]
    try_(v0)
    for i in range(A.shape[1]):
        a=A[:,i];den=np.sum(a*a,axis=1);ok=den>1e-24
        z=(a[:,1]-b[:,i])/np.maximum(den,1e-24);try_(v0-z[:,None]*a,ok)
    for i in range(A.shape[1]):
        a=A[:,i]
        for j in range(i):
            c=A[:,j];det=a[:,0]*c[:,1]-a[:,1]*c[:,0];ok=abs(det)>1e-12;den=np.where(ok,det,1.)
            v=np.column_stack(((b[:,i]*c[:,1]-b[:,j]*a[:,1])/den,(a[:,0]*b[:,j]-c[:,0]*b[:,i])/den));try_(v,ok)
    return out

def segment_ok(u,w,n,tol=2e-12):
    # RGB(s)=c3*s^3+c2*s^2+c1*s+c0, s in [0,1]. Test extrema.
    p0=u**3@n.T;p1=(3*u*u*w)@n.T;p2=(3*u*w*w)@n.T;p3=w**3@n.T
    end=p0+p1+p2+p3;good=np.all((end>=-tol)&(end<=1+tol)&(p0>=-tol)&(p0<=1+tol),axis=1)
    a=3*p3;b=2*p2;c=p1;disc=b*b-4*a*c;root=np.sqrt(np.maximum(disc,0));nz=abs(a)>1e-24
    for sign in [-1,1]:
        r=(-b+sign*root)/np.where(nz,2*a,1.);valid=nz&(disc>=0)&(r>0)&(r<1);r=np.clip(r,0,1);val=((p3*r+p2)*r+p1)*r+p0;good&=np.all(~valid|((val>=-tol)&(val<=1+tol)),axis=1)
    r=-c/np.where(abs(b)>1e-24,b,1.);valid=~nz&(abs(b)>1e-24)&(r>0)&(r<1);r=np.clip(r,0,1);val=((p3*r+p2)*r+p1)*r+p0;good&=np.all(~valid|((val>=-tol)&(val<=1+tol)),axis=1)
    return good

def flow(q,d,n=N,*,tau=.005,steps=128,stats=False):
    """Advance at most d along desired chroma direction, with bounded velocity.
    tau in OKLab chroma units; provisional control time, not calibrated JND.
    RGB constraints dx/ds in [-x/tau,(1-x)/tau] and dC/ds>=0.
    Each finite segment checked analytically; backtrack if necessary.
    """
    q=np.asarray(q,dtype=float);d=np.broadcast_to(d,(len(q),));C=np.linalg.norm(q[:,1:],axis=1);e=q[:,1:]/np.maximum(C[:,None],1e-30);k=np.column_stack((np.zeros(len(q)),e))@M.T
    L=q[:,0].copy();C=C.copy();step=d/steps;backtracks=0;stopped=0
    active=(d>0)&(C>1e-12);ids=np.flatnonzero(active)
    for _ in range(steps):
        if not len(ids):break
        l=L[ids];c=C[ids];kk=k[ids];u=l[:,None]+c[:,None]*kk;x=u**3@n.T
        J=np.stack((3*u*u@n.T,(3*u*u*kk)@n.T),axis=-1)
        A=np.concatenate((J,-J,np.broadcast_to([0.,-1.],(len(ids),1,2))),axis=1)
        b=np.concatenate((np.maximum(1-x,0)/tau,np.maximum(x,0)/tau,np.zeros((len(ids),1))),axis=1)
        v=project_velocity(A,b);v[:,1]=np.clip(v[:,1],0,1);delta=v*step[ids,None]
        w=delta[:,0,None]+delta[:,1,None]*kk;good=segment_ok(u,w,n)
        for j in range(16):
            if good.all():break
            backtracks+=int((~good).sum());delta[~good]*=.5;w[~good]*=.5;good[~good]=segment_ok(u[~good],w[~good],n)
        stopped+=int((~good).sum());delta[~good]=0;L[ids]+=delta[:,0];C[ids]+=delta[:,1]
    out=np.column_stack((L,e*C[:,None]));out[~active]=q[~active]
    return (out,dict(backtracks=backtracks,stopped=stopped)) if stats else out

def trajectory(q,d,n=N,*,tau=.1,ds=.001,stats=False):
    """Fixed step independent of requested d; evaluate fractional step on accepted segment.
    Each input follows the same trajectory at any d>=0, hence C monotone by construction
    (up to floating point). tau,ds are experiment parameters, not UI.
    """
    q=np.asarray(q,dtype=float);d=np.broadcast_to(d,(len(q),));C0=np.linalg.norm(q[:,1:],axis=1);e=q[:,1:]/np.maximum(C0[:,None],1e-30);k=np.column_stack((np.zeros(len(q)),e))@M.T
    L=q[:,0].copy();C=C0.copy();active=(d>0)&(C>1e-12);backtracks=0;stopped=0
    for j in range(int(np.ceil(np.max(d)/ds))):
        ids=np.flatnonzero(active&(d>j*ds))
        if not len(ids):break
        l=L[ids];c=C[ids];kk=k[ids];u=l[:,None]+c[:,None]*kk;x=u**3@n.T
        J=np.stack((3*u*u@n.T,(3*u*u*kk)@n.T),axis=-1)
        A=np.concatenate((J,-J,np.broadcast_to([0.,-1.],(len(ids),1,2))),axis=1)
        b=np.concatenate((np.maximum(1-x,0)/tau,np.maximum(x,0)/tau,np.zeros((len(ids),1))),axis=1)
        v=project_velocity(A,b);v[:,1]=np.clip(v[:,1],0,1);delta=v*ds
        w=delta[:,0,None]+delta[:,1,None]*kk;good=segment_ok(u,w,n)
        for _ in range(16):
            if good.all():break
            backtracks+=int((~good).sum());delta[~good]*=.5;w[~good]*=.5;good[~good]=segment_ok(u[~good],w[~good],n)
        stopped+=int((~good).sum());delta[~good]=0
        delta*=np.minimum(1,(d[ids]-j*ds)/ds)[:,None];L[ids]+=delta[:,0];C[ids]+=delta[:,1]
    out=np.column_stack((L,e*C[:,None]));out[~active]=q[~active]
    return (out,dict(backtracks=backtracks,stopped=stopped)) if stats else out
