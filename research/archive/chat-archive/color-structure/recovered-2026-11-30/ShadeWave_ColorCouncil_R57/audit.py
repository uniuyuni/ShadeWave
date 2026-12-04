import numpy as np,json,time
from scipy.special import ndtr
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull,Delaunay
from council import lab,rgb,N,lch,metrics,field,simplex,fixture,delta
from selection import seed,baseline
from auto import palette,assign
from pathlib import Path
P=Path(__file__).parent

def edit(x,mode):
 q=lab(x,N);t=q.copy()
 if mode=='L+':t[...,0]+=.08
 if mode=='C+':t[...,1:]*=1.5
 if mode=='hue':t[...,1:]=q[...,1:]@np.array([[np.cos(.45),np.sin(.45)],[-np.sin(.45),np.cos(.45)]])
 if mode=='extreme':t[...,0]=q[...,0]**3
 return rgb(t,N)-x

def scene(kind,i):
 rng=np.random.default_rng(50211+i);h,w=44,72;v,u=np.indices((h,w),dtype=float);v/=h-1;u/=w-1
 F=np.array([.62,.43,.055])+rng.normal(0,.008,3);B=np.array([.13,.29,.08])+rng.normal(0,.008,3)
 a=ndtr((.48+.12*np.sin(2*np.pi*v)-u)/.07);a=np.where(a<.001,0,np.where(a>.999,1,a))
 if kind=='textured':
  F=F*(.83+.32*v+.06*np.sin(24*u))[...,None];B=B*(1+.15*np.cos(21*v+3*u))[...,None]
 if kind=='near':B=np.array([.52,.39,.06])+rng.normal(0,.004,3)
 if kind=='material':
  F=F*(.20+1.1*u)[...,None];B=F.copy();a=np.ones((h,w))
 F=np.broadcast_to(F,(h,w,3));B=np.broadcast_to(B,(h,w,3));x=a[...,None]*F+(1-a[...,None])*B
 return x,x+rng.normal(0,.0008,x.shape),F,B,a

def walker(x,coords,vals):
 h,w=x.shape[:2];ix=np.arange(h*w).reshape(h,w);q=lab(x,N)
 a=np.r_[ix[:,:-1].ravel(),ix[:-1,:].ravel()];b=np.r_[ix[:,1:].ravel(),ix[1:,:].ravel()];f=q.reshape(-1,3)
 d=np.sum((f[a]-f[b])**2,axis=1);s=np.sqrt(np.mean(d));weight=np.exp(-d/max(2*s*s,1e-12))+1e-8
 W=coo_matrix((np.r_[weight,weight],(np.r_[a,b],np.r_[b,a])),shape=(h*w,h*w)).tocsr();L=diags(np.asarray(W.sum(1)).ravel())-W
 out=np.zeros(h*w);ids=np.array([ix[y,z] for y,z in coords]);out[ids]=vals;free=np.ones(h*w,bool);free[ids]=False
 out[free]=spsolve(L[free][:,free],-L[free][:,ids]@out[ids]);return out.reshape(h,w)

def local(x,coords,vals):
 labels=np.full(x.shape[:2],-1)
 for k,(y,z) in enumerate(coords):labels[y,z]=k
 return np.clip(field(x,labels,np.repeat(np.array(vals)[:,None],3,axis=1))[...,0],0,1)

def geometry5(x,p):
 # Independent simplified two-stage RGBXY core with supplied palette; not star triangulation.
 h,w=x.shape[:2];yy,xx=np.indices((h,w));X=np.column_stack((x.reshape(-1,3),yy.ravel()/h,xx.ravel()/w));ids=ConvexHull(X).vertices;V=X[ids];tri=Delaunay(V);k=tri.find_simplex(X,tol=1e-8)
 if (k<0).any():raise RuntimeError('outside simplex')
 A=tri.transform[k,:5];b=tri.transform[k,5];u=np.einsum('nij,nj->ni',A,X-b);u=np.column_stack((u,1-u.sum(1)))
 if not np.isfinite(u).all() or u.min() < -1e-6:raise RuntimeError('bad barycentric coordinates')
 w0=simplex(x.reshape(-1,3)[ids].reshape(1,-1,3),p).reshape(-1,len(p));W=np.einsum('ni,nik->nk',u,w0[tri.simplices[k]])
 return W.reshape(h,w,-1),len(ids)

def run():
 oracle=[];select=[];geom=[]
 for kind in ['flat','textured','near','material']:
  for i in range(6):
   x,z,F,B,a=scene(kind,i);sp=(22,5);neg=(22,66);q=lch(z);m=baseline(q,*seed(q,sp[1],sp[0]))
   if kind!='material':
    masks={'Gaussian+':m,'random_walk':walker(z,[sp,neg],[1,0]),'local_affine':local(z,[sp,neg],[1,0])}
    for method,mask in masks.items():select.append(dict(kind=kind,seed=i,method=method,mae=float(np.mean(abs(mask-a))),background=float(mask[a==0].mean()),foreground=float(mask[a==1].mean())))
   for mode in ['L+','C+','hue','extreme']:
    t=a[...,None]*edit(F,mode);ds={'estimated_direct':m[...,None]*edit(z,mode),'oracle_mask_direct':a[...,None]*edit(z,mode),'oracle_components':a[...,None]*edit(F,mode)}
    for method,d in ds.items():oracle.append(dict(kind=kind,seed=i,mode=mode,method=method,**metrics(z,d,t)))
 for kind in ['three','four','five_ambiguous','material']:
  for i in [17,19,21]:
   x,t,_,coords,active,_,a=fixture(kind,i);p,ix=palette(x,'geometry');spots=[(*coords[k],True) for k in active];d=delta(p,kind=='material')*assign(x,p,spots)[:,None]
   w=simplex(x,p);now=time.perf_counter()
   try:w5,n=geometry5(x,p)
   except Exception as e:geom.append(dict(kind=kind,seed=i,method='RGBXY_failure',error=str(e)));continue
   secs=time.perf_counter()-now
   for method,W in [('RGB_only',w),('RGBXY_core',w5)]:geom.append(dict(kind=kind,seed=i,method=method,vertices=n,seconds_5d=secs,reconstruction=float(np.sqrt(np.mean((W@p-x)**2))),**metrics(x,W@d,t)))
   assert np.array_equal(x+ w5@np.zeros_like(d),x);assert np.max(abs(w5.sum(-1)-1))<1e-8
 (P/'metrics.json').write_text(json.dumps(dict(oracle=oracle,selection=select,geometry=geom),indent=2))
 for title,rows,cols,val in [('oracle',oracle,['kind','mode','method'],'rmse'),('selection',select,['kind','method'],'mae'),('geometry',geom,['kind','method'],'rmse')]:
  print(title)
  for k in dict.fromkeys(tuple(r[c] for c in cols) for r in rows):
   rr=[r for r in rows if tuple(r[c] for c in cols)==k];print(*k,round(np.mean([r[val] for r in rr]),7) if val in rr[0] else rr[0],flush=True)
if __name__=='__main__':run()
