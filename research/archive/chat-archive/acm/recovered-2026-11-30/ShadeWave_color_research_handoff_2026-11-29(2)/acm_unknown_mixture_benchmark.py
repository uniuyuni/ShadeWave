"""Synthetic test: unknown endpoint estimates, broad seed bands, alpha and edit-field error.
No private image inputs. Closed form matting follows Levin et al. 2008 (local RGB affine model).
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import least_squares
import json

def lin(x): return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def enc(x): return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def solve(L, seeds, v):
    idx=np.flatnonzero(~seeds.ravel()); fixed=np.flatnonzero(seeds.ravel()); ans=v.ravel().copy()
    ans[idx]=spsolve(L[idx][:,idx].tocsc(),-L[idx][:,fixed]@ans[fixed]); return np.clip(ans.reshape(seeds.shape),0,1)
def laplacian(I,epsilon):
    h,w,_=I.shape; ids=np.arange(h*w).reshape(h,w)
    idx=np.lib.stride_tricks.sliding_window_view(ids,(3,3)).reshape(-1,9)
    P=I.reshape(-1,3)[idx]; P=P-P.mean(axis=1,keepdims=True)
    # L_w = Identity - 1/n - P (P^T P + eps I)^-1 P^T
    R=np.eye(9)[None]-1/9-P@np.linalg.solve(P.transpose(0,2,1)@P+epsilon*np.eye(3),P.transpose(0,2,1))
    return sparse.coo_matrix((R.ravel(),(np.repeat(idx,9,axis=1).ravel(),np.tile(idx,(1,9)).ravel())),shape=(h*w,h*w)).tocsr()
def project(I,F,B):
    v=F-B; return np.clip(np.sum((I-B)*v,axis=-1)/max(np.sum(v*v),1e-12),0,1)
def disk_alpha(x,center,radius):
    z=np.clip((x-center)/radius,-1,1)
    return .5+(np.arcsin(z)+z*np.sqrt(np.maximum(0,1-z*z)))/np.pi

def disk_fit(obs,x,left,right):
    # Row-local model of an approximately straight occluding edge convolved with a uniform disk PSF.
    # Fits center/radius from measured RGB, not known synthetic alpha. Valid only for one transition.
    h,w,_=obs.shape; a=np.zeros((h,w)); f=np.zeros((h,3)); b=f.copy()
    for j in range(h):
        f[j]=obs[j,right[j]].mean(0); b[j]=obs[j,left[j]].mean(0); d=f[j]-b[j]
        def residual(p): return (b[j]+disk_alpha(x[j],*p)[:,None]*d-obs[j]).ravel()
        fit=least_squares(residual,[.5,.22],bounds=([.12,.01],[.88,.5]),max_nfev=80)
        a[j]=disk_alpha(x[j],*fit.x)
    return a,f[:,None,:],b[:,None,:]

def run(shape="single"):
    rng=np.random.default_rng(381); h,w=72,128; y,x=np.mgrid[0:h,0:w];x=x/(w-1);y=y/(h-1)
    left=x<=.12; right=x>=.88; seeds=left|right; v=right.astype(float)
    t=np.clip((x-(.30+.08*np.sin(2*np.pi*y)))/(.40+.08*np.cos(2*np.pi*y)),0,1); a=t*t*(3-2*t)
    if shape=='asymmetric': a=a**2
    elif shape=='overlap': a=a*(1-.65*np.exp(-((x-.68-.035*np.sin(2*np.pi*y))/.075)**2))
    elif shape=='mixed_seeds':
        t=np.clip((x+.15)/1.3,0,1); a=t*t*(3-2*t)
    fg=lin(np.array([.72,.64,.18])); gain=.5
    # Common broad anchors, never use true alpha inside unknown band.
    spatial=np.clip((x-.12)/.76,0,1)
    out=[]
    for name,bc in [('blue',[.27,.45,.74]),('gray',[.60,.60,.60]),('ochre',[.70,.58,.25]),('near',[.71,.63,.19])]:
      for texture in ([False,True] if shape=='single' else [True]):
        B=np.broadcast_to(lin(np.array(bc)),(h,w,3)).copy(); F=np.broadcast_to(fg,(h,w,3)).copy()
        if texture:
          B+=.025*np.sin(x[...,None]*95+y[...,None]*31+np.arange(3)); F+=.018*np.sin(y[...,None]*5+np.arange(3))
        B=np.clip(B,0,1);F=np.clip(F,0,1)
        I=a[...,None]*F+(1-a[...,None])*B
        # Quantized JPEG-like input, with explicit noise in textured cases (not JPEG DCT simulation).
        obs=lin(np.round(np.clip(enc(I+(rng.normal(0,.002,I.shape) if texture else 0)),0,1)*255)/255)
        fh=obs[right].mean(0);bh=obs[left].mean(0)
        # Closed-form epsilon corresponds to ridge prior, set once at 9*(0.002)^2; not optimized.
        L=laplacian(obs,9*.002**2)
        pred={'spatial_ramp':spatial,'endpoint_projection':project(obs,fh,bh),'matting':solve(L,seeds,v)}
        ad,fd,bd=disk_fit(obs,x,left,right); pred['row_projection']=np.clip(np.sum((obs-bd)*(fd-bd),axis=-1)/np.maximum(np.sum((fd-bd)**2,axis=-1),1e-12),0,1); pred['disk_psf_fit']=ad
        target=a[...,None]*gain*F; band=~seeds; row={'shape':shape,'background':name,'texture':texture,'separation':float(np.linalg.norm(fh-bh)),'methods':{}}
        for method,p in pred.items():
          p=np.where(seeds,v,p); D=p[...,None]*gain*(fd if method in ['row_projection','disk_psf_fit'] else fh); err=D-target
          # Derivative error against ideal edit, not a preference for blurring.
          gx=np.diff(err,axis=1);gy=np.diff(err,axis=0)
          row['methods'][method]={'alpha_mae':float(np.mean(np.abs(p-a)[band])),'delta_rmse':float(np.sqrt(np.mean(err[band]**2))),'gradient_rmse':float(np.sqrt((np.mean(gx**2)+np.mean(gy**2))/2))}
        # Diagnostic: model residual vs endpoint sample scatter, not calibrated confidence.
        residual=obs-(bd+ad[...,None]*(fd-bd)); sep=np.linalg.norm(fd-bd,axis=-1)
        noise=np.sqrt((np.mean((obs-fd)[right]**2)+np.mean((obs-bd)[left]**2))/2)
        row['diagnostics']={'disk_residual_rmse':float(np.sqrt(np.mean(residual[band]**2))), 'endpoint_scatter_rmse':float(noise),'median_row_separation':float(np.median(sep))}
        out.append(row)
    return out
if __name__=='__main__': print(json.dumps([r for shape in ['single','asymmetric','overlap','mixed_seeds'] for r in run(shape)],indent=2))
