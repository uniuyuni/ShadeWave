import numpy as np,json
from pathlib import Path
from scipy.ndimage import gaussian_filter,map_coordinates,convolve
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
P=Path(__file__).parent
N=33;Y,X=np.mgrid[-16:17,-16:17];kinds=['gauss','disk','texture_mix','same_chroma','shade','pigment','texture_pure','identical']
def disk(t):
 t=np.clip(t,-1,1);return .5+(np.arcsin(t)+t*np.sqrt(1-t*t))/np.pi
def dataset(seed,n):
 r=np.random.default_rng(seed);data=[]
 for i in range(n):
  A=r.uniform(.08,.65,3);B=r.uniform(.08,.65,3);theta=r.uniform(0,np.pi);u=X*np.cos(theta)+Y*np.sin(theta);v=-X*np.sin(theta)+Y*np.cos(theta);s=r.uniform(1.1,4.5);u=u+r.uniform(-2,2)+r.uniform(-.025,.025)*v*v;a=ndtr(u/s);b=disk(u/(2*s));noise=r.normal(0,r.uniform(.0004,.004),(N,N,3));mix=A+(B-A)*a[...,None]+noise
  f=1+r.uniform(.025,.16)*np.sin(v*r.uniform(.35,1.5)+r.uniform(0,6));g=1+r.uniform(.025,.16)*np.sin(v*r.uniform(.35,1.5)+r.uniform(0,6));t=np.clip(.5+u/r.uniform(12,35),0,1);t=t*t*(3-2*t)
  data.extend([mix,A+(B-A)*b[...,None]+noise,(1-a[...,None])*A*f[...,None]+a[...,None]*B*g[...,None]+noise,A*(.65+.65*a[...,None])+noise,A*(.65+.65*(.5+.5*np.sin(u/r.uniform(6,14))))[...,None]+noise,A+(B-A)*t[...,None]+noise,(A+(B-A)*t[...,None])*f[...,None]+noise,mix.copy()])
 return np.array(data),np.tile([1,1,1,1,0,0,0,0],n)
def stats(a):
 dy,dx=np.gradient(gaussian_filter(a,(.6,.6,0)),axis=(0,1));q=np.stack([dx,dy],-1)[6:-6,6:-6].reshape(-1,3,2);e=np.linalg.eigvalsh(np.einsum('nci,ndi->cd',q,q));v,U=np.linalg.eigh(np.einsum('nci,ncj->ij',q,q));d=U[:,-1];coh=(v[1]-v[0])/max(v.sum(),1e-12);rank=e[-1]/max(e.sum(),1e-12)
 ch=a/np.maximum(a.sum(-1,keepdims=True),1e-8);cd=np.std(ch[6:-6,6:-6],axis=(0,1)).sum();amp=np.sqrt(v.sum()/len(q))
 def profile(d):
  t=np.linspace(-12,12,49);off=np.arange(-3,4);yy=16+t[:,None]*d[1]+off[None,:]*d[0];xx=16+t[:,None]*d[0]-off[None,:]*d[1];p=np.stack([map_coordinates(a[...,k],[yy,xx],order=1,mode='nearest').mean(1) for k in range(3)],-1);z=p[-5:].mean(0)-p[:5].mean(0);z/=max(np.linalg.norm(z),1e-8);y=(p-p.mean(0))@z;g=np.diff(y);en=np.sum((p-p.mean(0))**2);return [1-np.sum(y*y)/max(en,1e-12),1-abs(g.sum())/max(abs(g).sum(),1e-12),np.linalg.norm(p[-5:].mean(0)-p[:5].mean(0)),max(abs(g))/max(abs(g).sum(),1e-12)]
 ms=[]
 for s in [1,2,4]:
  g=np.gradient(gaussian_filter(a,(s,s,0)),axis=(0,1));ms.append(np.sqrt(sum(np.sum(t[6:-6,6:-6]**2) for t in g))/max(np.sqrt(np.sum(q*q)),1e-8))
 side=X*d[0]+Y*d[1];res=a-gaussian_filter(a,(1.2,1.2,0));T=[]
 for m in [side<-6,side>6]:
  w=res[m];ev=np.linalg.eigvalsh(w.T@w/max(len(w),1));T.extend([np.sqrt(ev.sum()),ev[-1]/max(ev.sum(),1e-12)])
 return np.array([rank,coh,cd,amp,*profile(np.array([1,0])),*profile(d),*ms,*T])
def cfa(a,phase):
 idx=np.array([[0,1],[1,2]])[(Y+16+phase[0])%2,(X+16+phase[1])%2];k=np.array([[1,2,1],[2,4,2],[1,2,1]])/4;out=[]
 for c in range(3):
  m=idx==c;out.append(convolve(a[...,c]*m,k,mode='mirror')/np.maximum(convolve(m.astype(float),k,mode='mirror'),1e-8))
 return np.stack(out,-1)
def evaluate(train,yt,test,y,cols):
 m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000));m.fit(train[:,cols],yt);p=m.predict_proba(test[:,cols])[:,1];z=p>=.5;assert np.array_equal(p[::8],p[7::8]);return {'auc':float(roc_auc_score(y,p)),'balanced_acc':float(balanced_accuracy_score(y,z)),'pass':{k:float(z[i::8].mean()) for i,k in enumerate(kinds)}}
def main():
 tr,yt=dataset(1010,80);te,y=dataset(2010,80);ft=np.array([stats(a) for a in tr]);fe=np.array([stats(a) for a in te]);res={}
 specs={'R10_derivatives':list(range(4)),'R11_fixed':list(range(8)),'R11_oriented':list(range(4))+list(range(8,12)),'R12_multiscale':list(range(4))+list(range(8,15)),'R13_texture':list(range(4))+list(range(8,19))}
 for name,cols in specs.items():res[name]=evaluate(ft,yt,fe,y,cols);print(name,res[name],flush=True)
 cols=specs['R13_texture'];fc=np.array([stats(cfa(a,(0,0))) for a in te]);res['R14_RGB_train_CFA_test']=evaluate(ft,yt,fc,y,cols);ftc=np.array([stats(cfa(a,(0,0))) for a in tr]);fc2=np.array([stats(cfa(a,(1,1))) for a in te]);res['R14_CFA_train_other_phase']=evaluate(ftc,yt,fc2,y,cols);print('R14',res['R14_RGB_train_CFA_test'],res['R14_CFA_train_other_phase'],flush=True)
 rng=np.random.default_rng(1515);n=2000;s=rng.uniform(2,8,n);g=rng.uniform(.25,.85,n)*s;k=.4;truth=np.r_[np.zeros(n),g];s=np.tile(s,2);r=np.sqrt(s*s-truth*truth)
 for err in [0,.05,.15,.30]:
  ka=k*(1+rng.uniform(-err,err,2*n));w1=s+rng.normal(0,.08,2*n);w2=np.sqrt(truth**2+(ka*r)**2)+rng.normal(0,.08,2*n);est=np.sqrt(np.maximum(0,(w2*w2-k*k*w1*w1)/(1-k*k)));z=est/w1>.18;res[f'R15_cal_error_{err}']={'sharp_correct':float((~z[:n]).mean()),'intrinsic_correct':float(z[n:].mean()),'width_rmse':float(np.sqrt(np.mean((est-truth)**2)))}
 print('R15',{k:v for k,v in res.items() if k.startswith('R15')},flush=True);(P/'optics.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
