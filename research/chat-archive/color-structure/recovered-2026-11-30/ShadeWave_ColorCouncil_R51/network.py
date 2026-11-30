import numpy as np, json,time
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags,eye
from scipy.sparse.linalg import spsolve,cg
from numpy.lib.stride_tricks import sliding_window_view
from audit import scene,lab,N,lch,baseline,seed,edit
from pathlib import Path
P=Path(__file__).parent

def local_matrix(x):
 h,w=x.shape[:2];win=sliding_window_view(np.arange(h*w).reshape(h,w),(3,3)).reshape(-1,9);z=x.reshape(-1,3)[win].copy();z-=z.mean(1,keepdims=True)
 block=np.eye(9)-1/9-z@np.linalg.solve(z.transpose(0,2,1)@z+1e-6*np.eye(3),z.transpose(0,2,1))
 L=coo_matrix((block.ravel(),(np.repeat(win,9,axis=1).ravel(),np.tile(win,(1,9)).ravel())),shape=(h*w,h*w)).tocsr();return L/np.median(L.diagonal())

def remote_matrix(x,k=12):
 f=lab(x,N).reshape(-1,3);n=len(f);d,j=cKDTree(f).query(f,k=k+1);d,j=d[:,1:],j[:,1:];i=np.repeat(np.arange(n),k);j=j.ravel();d=d.ravel()
 v=np.exp(-.5*(d/.025)**2);W=coo_matrix((v,(i,j)),shape=(n,n)).tocsr();W=(W+W.T)/2;W.setdiag(0);W.eliminate_zeros();deg=np.asarray(W.sum(1)).ravel();return (diags(deg)-W)/max(np.median(deg),1e-9)

def solve(L,shape,spots,prior=None,strength=None):
 n=np.prod(shape);ids=np.array([y*shape[1]+x for y,x,v in spots]);v=np.array([v for y,x,v in spots]);u=np.unique(ids);assert all(len(set(v[ids==i]))==1 for i in u);v=np.array([v[ids==i][0] for i in u]);ids=u
 m=np.zeros(n);m[ids]=v;free=np.ones(n,bool);free[ids]=False
 A=L[free][:,free]+eye(free.sum())*1e-8;b=-L[free][:,ids]@v
 if prior is not None:
  d=strength.ravel()[free];A=A+diags(d);b=b+d*prior.ravel()[free]
 if n<=1000:m[free]=spsolve(A,b)
 else:
  m[free],info=cg(A,b,M=diags(1/np.maximum(A.diagonal(),1e-12)),rtol=1e-7,maxiter=3000)
  if info:raise RuntimeError(f'cg {info}')
 return np.clip(m.reshape(shape),0,1)

def maps(x,spots):
 q=lch(x);p=np.maximum.reduce([baseline(q,*seed(q,j,i)) for i,j,v in spots if v==1]);n=np.maximum.reduce([baseline(q,*seed(q,j,i)) for i,j,v in spots if v==0]);f=lab(x,N);P=np.array([f[i,j] for i,j,v in spots if v==1]);B=np.array([f[i,j] for i,j,v in spots if v==0]);dp=np.min(np.linalg.norm(f[...,None,:]-P,axis=-1),axis=-1);dn=np.min(np.linalg.norm(f[...,None,:]-B,axis=-1),axis=-1)
 sep=min(np.linalg.norm(P[:,None]-B[None,:],axis=-1).min(),.1);s=max(sep*.15,.001);a=np.exp(-.5*(dp/s)**2);b=np.exp(-.5*(dn/s)**2);c=a+b;prior=a/np.maximum(c,1e-12)
 return p,p/(p+n+1e-12),prior,c

def methods(x,spots):
 p,r,pr,c=maps(x,spots);L=local_matrix(x);R=remote_matrix(x);sh=x.shape[:2]
 return {'Gaussian+':p,'Gaussian+-':r,'local':solve(L,sh,spots),'nonlocal':solve(R,sh,spots),'dual':solve(L+R,sh,spots),'dual_seed':solve(L+R,sh,spots,pr,c),'local_seed':solve(L,sh,spots,pr,c)}

def fixture(kind,i):
 if kind in ['flat','textured','near']:
  _,x,F,B,a=scene(kind,i);return x,F,B,a,[(22,5,1),(22,66,0)],None
 rng=np.random.default_rng(9120+i);yy,xx=np.indices((44,72));a=gaussian_filter((((xx-13)**2+(yy-22)**2<9**2)|((xx-58)**2+(yy-22)**2<9**2)).astype(float),1.6);F=np.broadcast_to(np.array([.62,.43,.055]),(*a.shape,3)).copy();B=np.broadcast_to(np.array([.13,.29,.08]),F.shape).copy();other=(xx>40)&(a>.999)
 if kind=='third':
  t=gaussian_filter((((xx-36)**2+(yy-12)**2<7**2)).astype(float),1.3);B=(1-t[...,None])*B+t[...,None]*np.array([.08,.13,.60]);other=t>.99
 x=a[...,None]*F+(1-a[...,None])*B+rng.normal(0,.0008,F.shape)
 if kind=='local_intent':a=a.copy();a[xx>36]=0
 return x,F,B,a,[(22,13,1),(22,36,0)],other

def metrics(x,F,a,m,other):
 row=dict(mae=float(np.mean(abs(m-a))),background=float(m[a<.001].mean()),foreground=float(m[a>.999].mean()),grad=float(np.sqrt((np.mean(np.diff(m-a,axis=0)**2)+np.mean(np.diff(m-a,axis=1)**2))/2)))
 if other is not None:row['other']=float(m[other].mean())
 for mode in ['L+','C+','hue','extreme']:
  t=a[...,None]*edit(F,mode);d=m[...,None]*edit(x,mode);row[mode]=float(np.sqrt(np.mean((d-t)**2)))
 return row

def main():
 rows=[]
 for kind in ['flat','textured','near','islands','third','local_intent']:
  for i in range(24,28):
   x,F,B,a,spots,other=fixture(kind,i);now=time.perf_counter();mm=methods(x,spots);secs=time.perf_counter()-now
   for name,m in mm.items():rows.append(dict(kind=kind,seed=i,method=name,seconds_all=secs,**metrics(x,F,a,m,other)))
   if i==24:
    L=local_matrix(x)+remote_matrix(x);u=solve(L,x.shape[:2],spots);v=solve(L,x.shape[:2],spots[::-1]+[spots[0]]);assert np.array_equal(u,v)
   (P/'metrics.json').write_text(json.dumps(rows,indent=2))
  for name in mm:
   r=[z for z in rows if z['kind']==kind and z['method']==name];print(kind,name,*[f'{np.mean([z[k] for z in r]):.6f}' for k in ['mae','background','foreground','grad']+(['other'] if other is not None else [])],flush=True)
 (P/'metrics.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
