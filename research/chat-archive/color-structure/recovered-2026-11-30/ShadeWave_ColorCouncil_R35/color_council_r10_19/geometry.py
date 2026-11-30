"""R16–19: single-positive-spot geometry, context gate, stability and real diagnostics."""
import numpy as np,json,time
from scipy.ndimage import uniform_filter,gaussian_filter,zoom
from scipy.optimize import brentq
from pathlib import Path
from PIL import Image
from network import fixture,metrics,lch,lab,N,edit
from selection import seed,baseline,coordinates,smooth
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent
I=np.eye(3)
def cov(z):
 mu=uniform_filter(z,(7,7,1),mode='reflect');m=uniform_filter(z[...,None]*z[...,None,:],(7,7,1,1),mode='reflect')-mu[...,None]*mu[...,None,:];return (m+m.swapaxes(-1,-2))/2

def selections(x,spot):
 q=lch(x);i,j=spot;a,s=seed(q,j,i);z=coordinates(q,a,s);gate=smooth((q[...,1]-.005)/.025);out={'base':baseline(q,a,s)};C=cov(z);ev,U=np.linalg.eigh(C);ev=np.clip(ev,0,2);C=(U*ev[...,None,:])@U.swapaxes(-1,-2);A=I+2*C;A0=A[i,j];M=(A+A0)/2
 def mahal(M):return np.einsum('...i,...i->...',z,np.linalg.solve(M,z[...,None])[...,0])
 out['anchor_aniso']=np.exp(-.5*mahal(A0))*gate
 # Paciorek-Schervish form with Gaussian base: true PSD for fixed feature location matrices. Here patch-derived matrices treated as part of observed feature.
 d0=np.linalg.slogdet(A0)[1];d=np.linalg.slogdet(A)[1];dm=np.linalg.slogdet(M)[1];out['nonstationary']=np.exp(.25*(d+d0)-.5*dm-.5*mahal(M))*gate
 # Context orientation from local RGB derivatives in normalized anchor-relative LCh coordinates, no transitive propagation.
 zz=gaussian_filter(z,(.7,.7,0));dy,dx=np.gradient(zz,axis=(0,1));G=uniform_filter(dx[...,None]*dx[...,None,:]+dy[...,None]*dy[...,None,:],(7,7,1,1),mode='reflect');v,V=np.linalg.eigh(G);u=V[...,-1];coh=(v[...,-1]-v[...,-2])/np.maximum(v.sum(-1),1e-10);amp=v.sum(-1);rel=smooth((amp-.0005)/.004)*smooth((coh-.3)/.5);sim=np.einsum('...i,i->...',u,u[i,j])**2;g=1-rel*rel[i,j]*(1-sim)*.85
 out['context_guard']=out['base']*g;out['nonstat_guard']=out['nonstationary']*g
 for k,m in out.items():out[k]=np.clip(m,0,1);assert np.isfinite(m).all()
 return out

def crossing(i):
 r=np.random.default_rng(512+i);h,w=44,72;yy,xx=np.indices((h,w));t=(xx-36)/36;A=r.uniform(.16,.45,3);u=np.array([.12,.06,-.04]);v=np.array([-.04,.10,.11]);rot=r.uniform(.7,1.3,3);u*=rot;v*=rot;F=A+t[...,None]*u;B=A+t[...,None]*v;alpha=(yy<22).astype(float);x=alpha[...,None]*F+(1-alpha[...,None])*B+r.normal(0,.0005,F.shape);return x,F,B,alpha,[(10,36,1),(32,36,0)],(yy>=22)&(abs(t)<.25)

def main():
 rows=[];kinds=['flat','textured','near','islands','third','local_intent','crossing'];methods=None
 for k in kinds:
  for i in range(60,68):
   x,F,B,a,spots,other=(crossing(i) if k=='crossing' else fixture(k,i));t=time.perf_counter();m=selections(x,spots[0][:2]);elapsed=time.perf_counter()-t;methods=list(m)
   for n,z in m.items():rows.append(dict(kind=k,seed=i,method=n,seconds_all=elapsed,**metrics(x,F,a,z,other)))
  print(k,{n:round(float(np.mean([r['mae'] for r in rows if r['kind']==k and r['method']==n])),6) for n in methods},flush=True)
 # R18 background extension, noise, factor-two bilinear resampling; compare original common interior, preserve clicked point on doubled pixel grid.
 stability=[]
 for k in kinds[:6]+['crossing']:
  for i in range(70,74):
   x,F,B,a,spots,other=(crossing(i) if k=='crossing' else fixture(k,i));p=spots[0][:2];base=selections(x,p);h,w=x.shape[:2];crop=np.s_[8:-8,8:-8];r=np.random.default_rng(i);ext=np.concatenate([x,np.tile(x[:,-8:],(1,8,1))],axis=1);noisy=x+r.normal(0,.002,x.shape);large=zoom(x,(2,2,1),order=1,grid_mode=True,mode='nearest');variants={'extend':{n:m[:,:w] for n,m in selections(ext,p).items()},'noise':selections(noisy,p),'2x':{n:m.reshape(h,2,w,2).mean((1,3)) for n,m in selections(large,(2*p[0],2*p[1])).items()}}
   for test,vals in variants.items():
    for n,m in vals.items():stability.append(dict(kind=k,seed=i,test=test,method=n,delta=float(np.mean(abs(m[crop]-base[n][crop])))))
 print('stability',{t:{n:round(float(np.mean([r['delta'] for r in stability if r['test']==t and r['method']==n])),6) for n in methods} for t in ['extend','noise','2x']},flush=True)
 # R19: all selectors and equal-mass Gaussian control; core strength matched post-gamut mapping.
 real=[]
 def png(v,path):Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(P/path)
 for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
  im=Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB');s=np.asarray(im)/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));q=lab(x,N);t=time.perf_counter();mm=selections(x,spot);sec=time.perf_counter()-t;D=edit(x,mode);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];lc=lch(x);anchor,scale=seed(lc,spot[1],spot[0]);target_mass=mm['nonstat_guard'].mean();f=lambda k:baseline(lc,anchor,scale*k).mean()-target_mass
  if f(.05)*f(10)<0:mm['equal_mass']=baseline(lc,anchor,scale*brentq(f,.05,10))
  def render(m,amt,roi):return perceptual_y(x[roi]+amt*m[roi][...,None]*D[roi],WEIGHTS['sRGB'],N)
  def strength(m,amt):return float(np.mean(np.linalg.norm(lab(render(m,amt,core),N)-q[core],axis=-1)))
  target=strength(mm['base'],1);png(s,f'{tag}_original.png')
  for n,m in mm.items():
   match=strength(m,3)>=target;amt=brentq(lambda a:strength(m,a)-target,0,3) if match else 3;out=render(m,amt,np.s_[:,:]);d=lab(out,N)-q;hf=d-gaussian_filter(d,(1,1,0));row=dict(tag=tag,method=n,matched=bool(match),amount=amt,core=float(np.mean(np.linalg.norm(d[core],axis=-1))),mean=float(m.mean()),selected=float((m>.5).mean()),hf=float(np.sqrt(np.mean(hf**2))),green_dL=float(d[green][...,0].mean()),seconds_all=sec);real.append(row);print(row,flush=True);png(m,f'{tag}_{n}_mask.png');png(np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055),f'{tag}_{n}_edit.png')
 (P/'geometry.json').write_text(json.dumps(dict(synthetic=rows,stability=stability,real=real),indent=2))
if __name__=='__main__':main()
