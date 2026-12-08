import numpy as np, json,time
from scipy.ndimage import median_filter
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from council import *

def palette(x,method,K=4):
    z=median_filter(x,size=(3,3,1)).reshape(-1,3); flat=x.reshape(-1,3)
    if method=='density':
        q=lab(z,N); km=KMeans(n_clusters=K,n_init=3,random_state=0).fit(q); idx=np.argmin(cdist(km.cluster_centers_,lab(flat,N)),axis=1)
    else:
        idx=[int(np.argmax(np.linalg.norm(z-z.mean(0),axis=1)))];
        while len(idx)<K:
            p=z[idx]; w=simplex(z.reshape(1,-1,3),p).reshape(-1,len(p)); err=np.linalg.norm(z-w@p,axis=1); j=int(np.argmax(err));
            if err[j]<.006: break
            idx.append(j)
        idx=np.argmin(cdist(z[idx],flat),axis=1)
    idx=np.unique(idx); return flat[idx],idx

def assign(x,p,spots):
    keys={}
    for y,z,value in spots:
        k=(int(y),int(z));
        if k in keys and keys[k]!=value:raise ValueError('conflicting spot labels')
        keys[k]=value
    spots=[(y,z,v) for (y,z),v in sorted(keys.items())]
    d=cdist(lab(np.array([x[y,z] for y,z,v in spots]),N),lab(p,N)); active=np.zeros(len(p),bool)
    for k,(_,_,v) in enumerate(spots):
        if v: active[d[k].argmin()]=True
    for k,(_,_,v) in enumerate(spots):
        if not v:active[d[k].argmin()]=False
    return active

def methods(x,spots,kind,K=4):
    q=lch(x); m=union([baseline(q,*seed(q,z,y)) for y,z,v in spots if v]);
    yield 'direct',delta(x,kind=='material')*m[...,None],None
    for mode in ['geometry','density']:
        p,ix=palette(x,mode,K); active=assign(x,p,spots); ds=delta(p,kind=='material')*active[:,None];labels=np.full(x.shape[:2],-1); labels.flat[ix]=np.arange(len(p));
        w=simplex(x,p); info={'palette':p.tolist(),'active':active.tolist(),'reconstruction_rmse':float(np.sqrt(np.mean((w@p-x)**2)))}
        yield mode+'_H1',w@ds,info
        yield mode+'_H2',affine_field(x,labels,p,ds),info

def run():
    rows=[]; rng=np.random.default_rng(28106)
    for kind in ['three','four','four_group','five_ambiguous','material','signed_hdr']:
        for i in range(8,16):
            x,t,l,coords,active,p,a=fixture(kind,i)
            spots=[]
            for k in active:
                inds=np.argwhere(a[...,k]>.70); y,z=inds[rng.integers(len(inds))]; spots.append((y,z,True))
            for name,d,info in methods(x,spots,kind):
                non=a[...,active].sum(-1)<1e-8
                rows.append(dict(kind=kind,seed=i,method=name,spots=[list(map(int,s)) for s in spots],**metrics(x,d,t),background=float(np.sqrt(np.mean(d[non]**2))) if non.any() else None,info=info))
            if i==8:
                p,ix=palette(x,'geometry');assert np.array_equal(assign(x,p,spots),assign(x,p,spots+spots[::-1]));assert np.array_equal(assign(x,p,spots),assign(x,p,spots[::-1]))
    (P/'auto_metrics.json').write_text(json.dumps(rows,indent=2))
    for kind in dict.fromkeys(r['kind'] for r in rows):
        for method in dict.fromkeys(r['method'] for r in rows):
            v=[r for r in rows if r['kind']==kind and r['method']==method];print(kind,method,round(np.mean([r['rmse'] for r in v]),6),round(np.mean([r['gradient_rmse'] for r in v]),6),flush=True)
if __name__=='__main__':run()
