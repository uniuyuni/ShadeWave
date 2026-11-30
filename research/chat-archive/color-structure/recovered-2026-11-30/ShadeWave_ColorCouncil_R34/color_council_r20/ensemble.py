import numpy as np,json,time
from pathlib import Path
from scipy.ndimage import gaussian_filter as gf,map_coordinates,uniform_filter as uf
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,brier_score_loss
from PIL import Image
from optics import dataset,stats
from network import fixture,lch,lab,N,edit
from selection import seed,baseline,smooth
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent
def blur(x,s):return gf(x,(s,s,0))
def norm(x):return np.sqrt(np.sum(x*x,axis=-1))
def features(x):
 f=stats(x);a=blur(x,.7);dy,dx=np.gradient(a,axis=(0,1));q=np.stack([dx,dy],-1)[8:-8,8:-8].reshape(-1,3,2);_,U=np.linalg.eigh(np.einsum('nci,ncj->ij',q,q));d=U[:,-1];g=norm(dx*d[0]+dy*d[1]);z=[]
 for s in [1.,2.,4.]:
  by,bx=np.gradient(blur(a,s),axis=(0,1));g2=norm(bx*d[0]+by*d[1]);R=np.sqrt(np.mean(g[13:20,13:20]**2))/(np.sqrt(np.mean(g2[13:20,13:20]**2))+1e-7);z.extend([np.log(np.clip(R,.01,100)),np.log1p(min(25,s/np.sqrt(max(R*R-1,.01))))])
 c=[];res=norm(x-blur(x,1.2));
 def sample(a,t,o):
  y=16+t*d[1]+o*d[0];xx=16+t*d[0]-o*d[1];return np.stack([map_coordinates(a[...,i],[y,xx],order=1,mode='nearest') for i in range(3)],-1) if a.ndim==3 else map_coordinates(a,[y,xx],order=1,mode='nearest')
 for s in [4,8,12]:
  o=np.arange(-5,6);t=np.full_like(o,s);A=sample(a,-t,o);B=sample(a,t,o);M=sample(a,t*0,o);D=B-A;p=np.sum((M-A)*D,axis=-1)/(np.sum(D*D,-1)+1e-9);e=norm(M-A-p[:,None]*D)/(norm(D)+1e-6);r1=sample(res,-t,o);r2=sample(res,t,o);c.extend([e.mean(),p.std(),norm(D).mean(),norm(D).std(),abs(r1.mean()-r2.mean())/(r1.mean()+r2.mean()+1e-6)])
 return np.nan_to_num(np.r_[f,z,c]).clip(-100,100)
def extract(a):return np.array([features(x) for x in a])
cols=[np.arange(4),np.r_[12:15,19:25],np.r_[8:12,25:40],np.arange(15,19)];names=['color','reblur','context','texture']
def model():return make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=1000,class_weight='balanced'))
def meta(p,f):
 q=f[:,[0,1,2,3,19,25,27,29]];return np.c_[p,q,(p[:,:,None]*q[:,None,:]).reshape(len(p),-1)]
def probs(f,ms,stack,adaptive,allm):
 p=np.stack([m.predict_proba(f[:,c])[:,1] for m,c in zip(ms,cols)],-1);return {**dict(zip(names,p.T)),'vote':(p>=.5).mean(1),'mean':p.mean(1),'stack':stack.predict_proba(p)[:,1],'adaptive':adaptive.predict_proba(meta(p,f))[:,1],'all_features':allm.predict_proba(f)[:,1]}
def score(p,y):return {'ba':float(balanced_accuracy_score(y,p>=.5)),'auc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p))}
def run():
 t=time.perf_counter();a,y=dataset(2020,80);b,z=dataset(3020,60);c,w=dataset(4020,80);A,B,C=map(extract,[a,b,c]);ms=[model().fit(A[:,q],y) for q in cols];pv=np.stack([m.predict_proba(B[:,q])[:,1] for m,q in zip(ms,cols)],-1);stack=model().fit(pv,z);adaptive=model().fit(meta(pv,B),z);allm=model().fit(A,y);test=probs(C,ms,stack,adaptive,allm);results={'sizes':[len(y),len(z),len(w)],'test':{n:score(p,w) for n,p in test.items()}};e=np.stack([(test[n]>=.5)!=w for n in names],-1);results['error_correlation']=np.corrcoef(e.T).tolist();results['all_wrong']=float(e.all(1).mean());assert all(np.array_equal(p[::8],p[7::8]) for p in test.values());print('classification',results,flush=True)
 rng=np.random.default_rng(5020);Y,X=np.mgrid[-16:17,-16:17];imgs=[];ys=[]
 for i in range(80):
  A0=rng.uniform(.1,.7,3);B0=rng.uniform(.1,.7,3);r=rng.uniform(8,14);th=rng.uniform(0,6.28);d=np.hypot(X-r*np.cos(th),Y-r*np.sin(th))-r;s=rng.uniform(1.3,4.);p=ndtr(d/s);t0=.5+.5*np.tanh(d/(s*2));tex=1+.1*np.sin(X*.7+Y*.6);noise=rng.normal(0,.002,(33,33,3));imgs.extend([(A0+(B0-A0)*p[...,None])+noise,(A0+(B0-A0)*t0[...,None])*tex[...,None]+noise]);ys.extend([1,0])
 pp=probs(extract(imgs),ms,stack,adaptive,allm);results['shift']={n:score(p,np.array(ys)) for n,p in pp.items()};print('shift',results['shift'],flush=True);(P/'results.json').write_text(json.dumps(results,indent=2))
 def maps(x,spot):
  h,w=x.shape[:2];pad=np.pad(x,((16,16),(16,16),(0,0)),mode='reflect');yi=np.unique(np.r_[np.arange(0,h,6),h-1]);xi=np.unique(np.r_[np.arange(0,w,6),w-1]);f=extract([pad[i:i+33,j:j+33] for i in yi for j in xi]);p=probs(f,ms,stack,adaptive,allm)['adaptive'].reshape(len(yi),len(xi));Y,X=np.indices((h,w));prob=RegularGridInterpolator((yi,xi),p)((Y,X));a=blur(x,.7);dy,dx=np.gradient(a,axis=(0,1));xx=uf(np.sum(dx*dx,-1),7);yy=uf(np.sum(dy*dy,-1),7);xy=uf(np.sum(dx*dy,-1),7);theta=.5*np.arctan2(2*xy,xx-yy);u=np.cos(theta);v=np.sin(theta);q=lch(x);anchor,s=seed(q,spot[1],spot[0]);base=baseline(q,anchor,s);best=np.zeros((h,w));left=x.copy();right=x.copy();alpha=np.zeros((h,w))
  for dist in [3,7,12]:
   def samp(sign):return np.stack([map_coordinates(a[...,i],[Y+sign*dist*v,X+sign*dist*u],order=1,mode='nearest') for i in range(3)],-1)
   L,R=samp(-1),samp(1);D=R-L;p=np.clip(np.sum((x-L)*D,-1)/(np.sum(D*D,-1)+1e-10),0,1);err=norm(x-L-p[...,None]*D)/(norm(D)+1e-6);g=np.exp(-.5*(err/.12)**2)*smooth((norm(D)-.02)/.06)*smooth(4*p*(1-p));m=g>best;best=np.maximum(best,g);left=np.where(m[...,None],L,left);right=np.where(m[...,None],R,right);alpha=np.where(m,p,alpha)
  wA=baseline(lch(left),anchor,s);wB=baseline(lch(right),anchor,s);mix=(1-alpha)*wA+alpha*wB;return base,mix,left,right,alpha,wA,wB,best,prob
 def changes(x,mode,base,L,R,p,wA,wB):return base[...,None]*edit(x,mode),(1-p[...,None])*wA[...,None]*edit(L,mode)+p[...,None]*wB[...,None]*edit(R,mode)
 rows=[]
 for kind in ['flat','textured','near','islands','third']:
  for i in range(80,84):
   x,F,B,a,spots,other=fixture(kind,i);base,mix,L,R,p,wA,wB,g,prob=maps(x,spots[0][:2]);
   for n,gate in [('base',g*0),('projection',g),('ensemble',g*prob)]:
    mm=base+gate*(mix-base);row={'kind':kind,'method':n,'mae':float(np.mean(abs(mm-a))),'bg':float(mm[a<.001].mean())}
    for mode in ['L+','C+','hue','extreme']:
     d,c=changes(x,mode,base,L,R,p,wA,wB);delta=d+gate[...,None]*(c-d);row[mode]=float(np.sqrt(np.mean((delta-a[...,None]*edit(F,mode))**2)))
    rows.append(row)
  print(kind,{n:{m:round(float(np.mean([r[m] for r in rows if r['kind']==kind and r['method']==n])),6) for m in ['mae','L+','hue']} for n in ['base','projection','ensemble']},flush=True)
 results['synthetic']=rows
 def png(a,p):Image.fromarray(np.uint8(np.round(np.clip(a,0,1)*255))).save(P/p)
 real=[]
 for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
  sr=np.asarray(Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB'))/255.;x=np.where(sr<=.04045,sr/12.92,((sr+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));base,mix,L,R,p,wA,wB,g,prob=maps(x,spot);d,c=changes(x,mode,base,L,R,p,wA,wB);q=lab(x,N);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];png(sr,f'{tag}_original.png');png(prob,f'{tag}_prob.png');png(g*prob,f'{tag}_gate.png')
  def render(D,k,roi):return perceptual_y(x[roi]+k*D[roi],WEIGHTS['sRGB'],N)
  def strength(D,k):return float(norm(lab(render(D,k,core),N)-q[core]).mean())
  target=strength(d,1)
  for n,gate in [('base',g*0),('projection',g),('ensemble',g*prob)]:
   D=d+gate[...,None]*(c-d);match=strength(D,3)>=target;k=brentq(lambda k:strength(D,k)-target,0,3) if match else 3;out=render(D,k,np.s_[:,:]);dd=lab(out,N)-q;hf=dd-blur(dd,1);row={'tag':tag,'method':n,'match':match,'core':strength(D,k),'green_dL':float(dd[green][...,0].mean()),'hf':float(np.sqrt(np.mean(hf**2))),'amount':k};real.append(row);print(row,flush=True);png(np.where(out<=.0031308,12.92*out,1.055*np.maximum(out,0)**(1/2.4)-.055),f'{tag}_{n}_edit.png')
 results['real']=real;results['elapsed']=time.perf_counter()-t;(P/'results.json').write_text(json.dumps(results,indent=2));print('elapsed',results['elapsed'],flush=True)
if __name__=='__main__':run()
