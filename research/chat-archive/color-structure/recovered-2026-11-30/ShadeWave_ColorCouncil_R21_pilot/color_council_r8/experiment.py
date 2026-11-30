"""R8 classical CPU comparison: density-state overlap and color-density metric.
One positive click, no physical quantum/gravity model; fixed experimental coefficients."""
import numpy as np,json,time
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from PIL import Image
from pathlib import Path
from network import fixture,metrics,lch,lab,N,edit
from selection import seed,baseline,coordinates,smooth,diff
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent

def state(z):
 f=np.concatenate([np.ones((*z.shape[:-1],1)),z*np.sqrt(np.exp(.5)-1)],axis=-1);return f/np.linalg.norm(f,axis=-1,keepdims=True)
def selectors(x,spot):
 q=lch(x);i,j=spot;a,s=seed(q,j,i);z=coordinates(q,a,s);Z=z.reshape(-1,3);patch=q[max(0,i-6):i+7,max(0,j-6):j+7].reshape(-1,3);patch=patch[(patch[:,1]>=.008)&(abs(diff(patch[:,2],a[2]))<=40)];V=coordinates(patch,a,s) if len(patch) else np.zeros((1,3));gate=smooth((q[...,1]-.005)/.025).ravel();out={};times={}
 def add(name,m,t):
  out[name]=np.clip(m,0,1).reshape(q.shape[:2]);times[name]=time.perf_counter()-t;assert np.isfinite(out[name]).all()
 t=time.perf_counter();add('base',baseline(q,a,s).ravel(),t)
 t=time.perf_counter();U=state(V);rho=U.T@U/len(U);psi=state(Z);den=rho[0,0];assert abs(np.trace(rho)-1)<1e-12 and np.linalg.eigvalsh(rho).min()>-1e-12;quantum=np.einsum('ni,ij,nj->n',psi,rho,psi)/den;add('density_state',quantum*gate,t)
 t=time.perf_counter();cl=np.empty(len(Z))
 for k in range(0,len(Z),4096):cl[k:k+4096]=np.mean((psi[k:k+4096]@U.T)**2,axis=1)/den
 eq=float(np.max(abs(cl-quantum)));assert eq<1e-12;add('same_kernel',cl*gate,t)
 t=time.perf_counter();r0=np.mean(np.exp(-.5*np.sum(V*V,axis=1)));r=np.empty(len(Z))
 for k in range(0,len(Z),4096):r[k:k+4096]=np.mean(np.exp(-.5*np.sum((Z[k:k+4096,None,:]-V[None,:,:])**2,axis=-1)),axis=1)/r0
 add('patch_rbf',r*gate,t)
 t=time.perf_counter();inv=np.linalg.inv(np.eye(3)+V.T@V/len(V));add('local_metric',np.exp(-.5*np.einsum('ni,ij,nj->n',Z,inv,Z))*gate,t)
 # Conformal density metric: integrate along radial path, not shortest geodesic.
 t=time.perf_counter();step=max(1,int(np.ceil(np.sqrt(len(Z)/4000))));sample=z[::step,::step].reshape(-1,3);tree=cKDTree(sample);k=min(16,len(sample));ref=max(float(tree.query(np.zeros(3),k=k)[0][-1]),.03);weight=np.zeros(len(Z))
 for f in (np.arange(8)+.5)/8:weight+=np.clip(tree.query(f*Z,k=[k])[0][:,0]/ref,.5,2)/8
 r=np.linalg.norm(Z,axis=1)*weight;add('density_metric',np.exp(-.5*r*r)*gate,t)
 return out,times,eq

def main():
 rows=[];eq=0
 for kind in ['flat','textured','near','islands','third','local_intent']:
  for i in range(40,46):
   x,F,B,a,spots,other=fixture(kind,i);mm,tt,e=selectors(x,spots[0][:2]);eq=max(eq,e)
   for name,m in mm.items():rows.append(dict(kind=kind,seed=i,method=name,seconds=tt[name],**metrics(x,F,a,m,other)))
  for name in mm:
   r=[v for v in rows if v['kind']==kind and v['method']==name];print(kind,name,*[round(float(np.mean([v[k] for v in r])),6) for k in ['mae','background','foreground','grad','seconds']],flush=True)
 print('equivalence',eq,flush=True)
 real=[]
 def png(v,path):Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(P/path)
 for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
  im=Image.open(P.parent/'color_council_r6'/f'{tag}_original.png').convert('RGB');s=np.asarray(im)/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));q=lab(x,N);mm,tt,e=selectors(x,spot);png(s,f'{tag}_original.png');D=edit(x,mode);core=np.s_[max(0,spot[0]-3):spot[0]+4,max(0,spot[1]-3):spot[1]+4]
  def render(m,amt,roi):return perceptual_y(x[roi]+amt*m[roi][...,None]*D[roi],WEIGHTS['sRGB'],N)
  def strength(m,amt):return float(np.mean(np.linalg.norm(lab(render(m,amt,core),N)-q[core],axis=-1)))
  target=strength(mm['base'],1)
  for name,m in mm.items():
   if name=='same_kernel':continue
   match=strength(m,3)>=target;amt=brentq(lambda v:strength(m,v)-target,0,3) if match else 3;out=render(m,amt,np.s_[:,:]);d=lab(out,N)-q;hf=d-gaussian_filter(d,(1,1,0));green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)]
   row=dict(tag=tag,method=name,amount=amt,matched=bool(match),core=float(np.mean(np.linalg.norm(d[core],axis=-1))),selected=float((m>.5).mean()),mean=float(m.mean()),hf=float(np.sqrt(np.mean(hf**2))),green_dL=float(d[green][...,0].mean()),seconds=tt[name]);real.append(row);print(row,flush=True);png(m,f'{tag}_{name}_mask.png');png(np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055),f'{tag}_{name}_edit.png')
 (P/'metrics.json').write_text(json.dumps(dict(synthetic=rows,real=real,exact_equivalence_max=eq),indent=2))
if __name__=='__main__':main()
