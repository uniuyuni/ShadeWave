"""P3: separate classification and mixing; reuse P2 endpoints, no forced matte."""
import numpy as np
from hybrid import *

def estimate3(x,px,py,kmax=4):
    base,g,w,F,B,c,info=estimate(x,px,py,kmax)
    if F is None:return base,g,w,F,B,c,base,base,c,info
    grad=np.sqrt(sum(np.sum(v*v,axis=-1) for v in np.gradient(blur(x,3),axis=(0,1))))
    flat=grad<=info['threshold']
    fs=binary_erosion((g>.9)&flat,iterations=2);bs=binary_erosion((g<.02)&flat,iterations=2)
    df=distance_transform_edt(~fs);db=distance_transform_edt(~bs)
    # Radius 6 = twice P2 propagation sigma; provisional.
    pure=1-smooth(np.minimum(df,db)/6.)
    direct=base+pure*(g-base)
    confidence=c*(1-pure)
    v=F-B;p=np.clip(np.sum((x-B)*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-12),0,1)
    w3=(1-confidence)*direct+confidence*p
    wj=(1-c)*g+c*p
    info.update(pure_mean=float(pure.mean()),p3_mean=float(w3.mean()),joint_fallback_mean=float(wj.mean()))
    return base,g,w,F,B,c,direct,w3,confidence,info

def distribution_protection(x,px,py,kmax,base,g,F,B,c,info):
    """Use component core evidence, not just distance to a spatial seed.
    Core radius is Mahalanobis 1 to 3; experimental, not a calibrated probability.
    """
    if F is None:return base,c,base
    _,_,_,model,z=fit3(lch(x),px,py,kmax,details=True)
    flat=z.reshape(-1,3); purity=np.empty(len(flat)); inv=np.linalg.inv(model.covariances_)
    for start in range(0,len(flat),100000):
        zz=flat[start:start+100000]; post=model.predict_proba(zz)
        d=zz[:,None,:]-model.means_[None,:,:]
        r=np.sqrt(np.maximum(np.einsum('nki,kij,nkj->nk',d,inv,d),0))
        # Posterior is not mixing fraction; use only as evidence of a component core.
        purity[start:start+len(zz)]=np.sum(post*(1-smooth((r-1)/2)),axis=1)
    pure=purity.reshape(g.shape)
    direct=base+pure*(g-base);confidence=c*(1-pure)
    v=F-B;p=np.clip(np.sum((x-B)*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-12),0,1)
    w=(1-confidence)*direct+confidence*p
    return direct,confidence,w
