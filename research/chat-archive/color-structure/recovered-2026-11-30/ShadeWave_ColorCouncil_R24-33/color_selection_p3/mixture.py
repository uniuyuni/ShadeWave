"""Full covariance GMM: experimental color memberships, not semantic masks."""
import numpy as np
from sklearn.mixture import GaussianMixture
from selection import smooth,baseline,seed

def fit3(q,x,y,kmax=4,details=False):
    a,s=seed(q,x,y); h=np.deg2rad(q[...,2]); z=np.stack([q[...,0]/.1,q[...,1]*np.cos(h)/.06,q[...,1]*np.sin(h)/.06],-1); H,W=q.shape[:2]
    rng=np.random.default_rng(151); sample=z.reshape(-1,3)[rng.choice(H*W,min(3600,H*W),replace=False)]
    models=[GaussianMixture(k,covariance_type='full',reg_covar=.005,n_init=1,max_iter=80,random_state=27).fit(sample) for k in range(1,kmax+1)]
    model=min(models,key=lambda g:g.bic(sample)); patch=z[max(0,y-6):y+7,max(0,x-6):x+7].reshape(-1,3)
    p=model.predict_proba(patch).mean(0); click=model.predict_proba(z[y,x][None])[0]; i=int(np.argmax(.6*p+.4*click)); mu=model.means_[i]; cov=model.covariances_[i]; inv=np.linalg.inv(cov)
    overlaps=[]
    for j in range(model.n_components):
        if j==i:continue
        c2=model.covariances_[j]; avg=(cov+c2)/2; d=mu-model.means_[j]
        dist=.125*d@np.linalg.solve(avg,d)+.5*(np.linalg.slogdet(avg)[1]-.5*(np.linalg.slogdet(cov)[1]+np.linalg.slogdet(c2)[1])); overlaps.append(float(np.exp(-dist)))
    overlap=max(overlaps,default=1.); confidence=min(p[i],click[i]); use=bool(model.n_components>1 and confidence>=.65 and overlap<=.55 and model.converged_)
    flat=z.reshape(-1,3); out=np.empty(len(flat))
    for start in range(0,len(flat),100000):
        zz=flat[start:start+100000]; d=zz-mu; r=np.sqrt(np.maximum(np.einsum('ni,ij,nj->n',d,inv,d),0)); out[start:start+len(zz)]=model.predict_proba(zz)[:,i]*(1-smooth((r-2.5)/1.5))
    raw=out.reshape(H,W)*smooth((q[...,1]-.005)/.025)
    result=(raw,raw if use else baseline(q,a,s),dict(k=model.n_components,component=i,patch=float(p[i]),click=float(click[i]),overlap=overlap,guard=use,converged=bool(model.converged_)))
    return (*result,model,z) if details else result
