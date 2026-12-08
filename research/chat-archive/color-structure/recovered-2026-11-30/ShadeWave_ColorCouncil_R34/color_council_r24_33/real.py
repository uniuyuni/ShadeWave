from pathlib import Path
exec((Path(__file__).resolve().parent/'common.py').read_text())
import joblib
em,rm,D,mu,sd,temp,sig=joblib.load(P/'models.joblib');R=json.loads((P/'results.json').read_text())
# R28 independent R20 classifiers
A,y=en.dataset(2020,80);A=en.extract(A);ms=[en.model().fit(A[:,q],y) for q in en.cols]
def probability(x):
 h,w=x.shape[:2];pad=np.pad(x,((16,16),(16,16),(0,0)),mode='reflect');yi=np.unique(np.r_[np.arange(0,h,8),h-1]);xi=np.unique(np.r_[np.arange(0,w,8),w-1]);ff=en.extract([pad[i:i+33,j:j+33] for i in yi for j in xi]);ps=np.stack([m.predict_proba(ff[:,q])[:,1] for m,q in zip(ms,en.cols)],-1);p=ps.mean(1).reshape(len(yi),len(xi));Y,X=np.indices((h,w));return RegularGridInterpolator((yi,xi),p)((Y,X))
SOURCES=['coffee','chelsea','astronaut','rocket','immunohistochemistry','hubble_deep_field']
def srgb(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

rows=[]
for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
 s=np.asarray(Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB'))/255.;x=srgb(s);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));t=time.time();r=prepare(record(x,x,np.zeros((h,w)),spot,tag,0));mm,g,guard=masks(r);p=probability(x);w=mm['region_route'];d=w[...,None]*edit(x,mode);c=old.component(x,w,mode);e=d+p[...,None]*(c-d);q=lab(x,N);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*x.shape[1]):int(.49*x.shape[1])]
 variants={'base':mm['base'][...,None]*edit(x,mode),'palette':mm['palette'][...,None]*edit(x,mode),'r22_guard':mm['r22_guard'][...,None]*edit(x,mode),'region_direct':d,'region_component':c,'region_classifier':e,'region_postguard':e*guard[...,None]}
 def render(D,k,roi):return perceptual_y(x[roi]+k*D[roi],WEIGHTS['sRGB'],N)
 def strength(D,k):return float(old.norm(lab(render(D,k,core),N)-q[core]).mean())
 target=strength(variants['base'],1)
 for n,D1 in variants.items():
  matched=strength(D1,3)>=target;k=brentq(lambda k:strength(D1,k)-target,0,3) if matched else 3;out=render(D1,k,np.s_[:,:]);dd=lab(out,N)-q;hf=dd-gf(dd,(1,1,0));row=dict(tag=tag,method=n,matched=bool(matched),amount=k,core=strength(D1,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf));rows.append(row);im=np.where(out<=.0031308,12.92*out,1.055*np.maximum(out,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(im,0,1)*255))).save(P/f'{tag}_{n}.png')
 log('R33',tag,'seconds',time.time()-t,rows[-7:]);R['R33']=rows;save()
R['elapsed_second']=time.time()-start;save();log('complete',R['elapsed_second'])
