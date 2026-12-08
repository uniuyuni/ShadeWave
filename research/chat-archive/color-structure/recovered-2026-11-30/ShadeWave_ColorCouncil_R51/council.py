import numpy as np, json, time, itertools
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from numpy.lib.stride_tricks import sliding_window_view
from gamut_reference import lab,rgb,N
from selection import baseline,seed,union
from pathlib import Path
P=Path(__file__).parent

def lch(x):
 q=lab(x,N);return np.stack([q[...,0],np.hypot(q[...,1],q[...,2]),np.degrees(np.arctan2(q[...,2],q[...,1]))%360],-1)

def delta(x,curve=False):
 q=lab(x,N);t=q.copy();t[...,0]+=.06 if not curve else .12*np.exp(-((q[...,0]-.65)/.12)**2);return rgb(t,N)-x

def simplex(x,p):
 # For each active face solve affine least squares with sum(w)=1; choose
 # lowest reconstruction residual, then minimum Euclidean coefficient norm.
 # Not the RGBXY algorithm. Full palette enumeration feasible only for small K.
 X=x.reshape(-1,3);K=len(p);best=np.full(len(X),np.inf);norm=best.copy();W=np.zeros((len(X),K))
 for k in range(1,K+1):
  for ids in itertools.combinations(range(K),k):
   a=p[list(ids)];center=a.mean(0);z=np.ones((len(X),k))/k+(X-center)@np.linalg.pinv(a-center)
   err=np.sum((X-z@a)**2,axis=1);n=np.sum(z*z,axis=1);ok=(z.min(1)>=-1e-9)&((err<best-1e-12)|((abs(err-best)<=1e-12)&(n<norm)))
   best[ok]=err[ok];norm[ok]=n[ok];W[ok]=0;W[np.ix_(ok,list(ids))]=z[ok]
 return W.reshape(*x.shape[:2],K)

def field(x,labels,d,eps=1e-6):
 # Local affine edit displacement, matting-Laplacian style, not optical alpha.
 h,w=x.shape[:2];ix=np.arange(h*w).reshape(h,w);win=sliding_window_view(ix,(3,3)).reshape(-1,9)
 z=x.reshape(-1,3)[win];z-=z.mean(1,keepdims=True)
 cov=z.transpose(0,2,1)@z+eps*np.eye(3)
 block=np.eye(9)-1/9-z@np.linalg.solve(cov,z.transpose(0,2,1))
 L=coo_matrix((block.ravel(),(np.repeat(win,9,axis=1).ravel(),np.tile(win,(1,9)).ravel())),shape=(h*w,h*w)).tocsr()
 a=labels.ravel();known=a>=0;free=~known;out=np.zeros((h*w,3));out[known]=d[a[known]]
 if free.any():out[free]=spsolve(L[free][:,free]+1e-9*__import__('scipy').sparse.eye(free.sum()),-L[free][:,known]@out[known])
 return out.reshape(h,w,3)

def affine_field(x,labels,p,d):
 # Explicit global affine trend plus local affine residual. Rank cutoff is a
 # provisional noise regularizer; not a published method or final algorithm.
 center=p.mean(0);mean=d.mean(0)
 A=np.linalg.lstsq(p-center,d-mean,rcond=.01)[0]
 trend=(x-center)@A+mean
 residual=d-((p-center)@A+mean)
 return trend+field(x,labels,residual)

def fixture(kind,i):
 r=np.random.default_rng(6123+i);h,w=48,80;yy,xx=np.indices((h,w));u=xx/(w-1);v=yy/(h-1)
 p=np.array([[.69,.40,.045],[.10,.33,.055],[.13,.16,.55],[.68,.12,.17]])+r.normal(0,.012,(4,3));
 if kind=='three':
  p=p[:3];a=np.stack([(1-u)*(1-v),u*(1-v),v],-1);active=[0]
 elif kind in ['four','four_group','signed_hdr']:
  a=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],-1);active=[0,3] if kind=='four_group' else [0]
  if kind=='signed_hdr':p=p*2.3-.19
 elif kind=='five_ambiguous':
  p=np.vstack([p,p.mean(0)]);ul=np.clip(u/.44,0,1);a4=np.stack([(1-ul)*(1-v),ul*(1-v),(1-ul)*v,ul*v],-1)
  # right is fifth material; left bilinear blend has exact same color at center.
  # smooth seam transitions to material 5, not a hard artificial edge.
  t=np.clip((u-.50)/.18,0,1);a=np.concatenate([a4*(1-t[...,None]),t[...,None]],-1);active=[4]
 elif kind=='material':
  p=np.array([[.12,.08,.025],[.82,.52,.16]]);a=np.stack([1-u,u],-1);active=[0,1]
 else:raise ValueError(kind)
 # pure support at corners; sharpen near endpoints without creating discontinuity
 if kind!='five_ambiguous':
  a=np.maximum(a-.04,0);a/=a.sum(-1,keepdims=True)
 else:
  # second and fourth component remain accessible before right transition.
  pass
 x=a@p;truth=a@np.array([delta(c,kind=='material') if k in active else np.zeros(3) for k,c in enumerate(p)])
 if kind=='material':truth=delta(x,True)
 # ideal noiseless observation first; measurement noise on odd fixtures.
 if i%2:x=x+r.normal(0,.001,x.shape)
 labels=np.full((h,w),-1);coords=[]
 for k in range(len(p)):
  # Explicit ground-truth-guided seed locations, NOT automatic extraction.
  iy,ix=np.unravel_index(np.argmax(a[...,k]),(h,w));labels[iy,ix]=k;coords.append((iy,ix))
 # exact central RGB ambiguity diagnostic separate from image.
 return x,truth,labels,coords,active,p,a

def metrics(x,d,t):
 return dict(rmse=float(np.sqrt(np.mean((d-t)**2))),gradient_rmse=float(np.sqrt((np.mean((np.diff(d-t,axis=0))**2)+np.mean((np.diff(d-t,axis=1))**2))/2)),max_abs=float(np.max(abs(d-t))))

def run():
 rows=[]
 for kind in ['three','four','four_group','five_ambiguous','material','signed_hdr']:
  for i in range(8):
   x,t,labels,coords,active,p,a=fixture(kind,i);pal=np.array([x[y,z] for y,z in coords]);ds=np.array([delta(c,kind=='material') if k in active else np.zeros(3) for k,c in enumerate(pal)])
   def direct():
    q=lch(x);m=union([baseline(q,*seed(q,coords[k][1],coords[k][0])) for k in active]);return delta(x,kind=='material')*m[...,None]
   for name,f in [('direct',direct),('H1_simplex',lambda:simplex(x,pal)@ds),('H2_local_field',lambda:field(x,labels,ds)),('H2_affine_residual',lambda:affine_field(x,labels,pal,ds))]:
    now=time.perf_counter();d=f();seconds=time.perf_counter()-now;row=dict(kind=kind,seed=i,method=name,seconds=seconds,**metrics(x,d,t)); non=a[...,active].sum(-1)<1e-8; row["pure_background_rmse"]=float(np.sqrt(np.mean(d[non]**2))) if non.any() else None;rows.append(row)
   if kind=='material':
    labels2=labels.copy();y,z=x.shape[0]//2,x.shape[1]//2;labels2[y,z]=len(pal);pal2=np.vstack([pal,x[y,z]]);ds2=np.vstack([ds,delta(x[y,z],True)])
    # identical extra positive constraint for both methods
    for name,f in [('H1_extra',lambda:simplex(x,pal2)@ds2),('H2_extra',lambda:field(x,labels2,ds2)),('H2_affine_extra',lambda:affine_field(x,labels2,pal2,ds2))]:
     now=time.perf_counter();d=f();rows.append(dict(kind=kind,seed=i,method=name,seconds=time.perf_counter()-now,**metrics(x,d,t)))
   if kind=='four_group' and i==0:
    w=simplex(x,pal);assert np.max(abs(w.sum(-1)-1))<1e-9;assert np.min(w)>-1e-9;assert np.array_equal(x+ w@np.zeros_like(ds),x);assert np.array_equal(x+field(x,labels,np.zeros_like(ds)),x)
 # impossible pair: observation p4 identical to mixture of first four; opposite intended displacement
 _,_,_,_,_,p,_=fixture('five_ambiguous',0);D=delta(p[4]);X=p.mean(0) # equal up to roundoff
 ambiguity={'input_difference':float(np.max(abs(p[:4].mean(0)-p[4]))),'desired_displacement_rmse_difference':float(np.sqrt(np.mean(D**2))),'minimax_rmse_lower_bound':float(np.sqrt(np.mean(D**2))/2)}
 result={'rows':rows,'ambiguity':ambiguity};(P/'metrics.json').write_text(json.dumps(result,indent=2))
 for kind in dict.fromkeys(z['kind'] for z in rows):
  for method in dict.fromkeys(z['method'] for z in rows if z['kind']==kind):
   v=[z for z in rows if z['kind']==kind and z['method']==method];print(kind,method, {k:round(float(np.mean([z[k] for z in v])),7) for k in ['rmse','gradient_rmse','seconds']},flush=True)
 print(ambiguity)
if __name__=='__main__':run()
