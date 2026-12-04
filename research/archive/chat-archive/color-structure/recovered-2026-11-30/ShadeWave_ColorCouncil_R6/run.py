from evidence import *
from pathlib import Path
from PIL import Image
from output_mapping import perceptual_y,WEIGHTS
from scipy.ndimage import gaussian_filter
import json,time
P=Path(__file__).parent
rows=[]
for kind in ['flat','textured','near','islands','third','local_intent']:
 for i in range(28,34):
  x,F,B,a,spots,other=fixture(kind,i);p,r,_,_=maps(x,spots)
  for name,fn in [('base',lambda:(p,np.ones_like(p),{})),('ratio',lambda:(r,np.ones_like(r),{})),('projection',lambda:evidence(x,spots,False)),('bounded',lambda:evidence(x,spots,True))]:
   now=time.perf_counter();m,u,info=fn();row=dict(kind=kind,seed=i,method=name,seconds=time.perf_counter()-now,unknown=float(u.mean()),**metrics(x,F,a,m,other),**info);rows.append(row)
  a1,u1,_=evidence(x,spots);a2,u2,_=evidence(x,spots[::-1]+[spots[0]]);assert np.array_equal(a1,a2) and np.array_equal(u1,u2);assert np.isfinite(a1).all()
 for name in ['base','ratio','projection','bounded']:
  r=[z for z in rows if z['kind']==kind and z['method']==name];print(kind,name,*[round(np.mean([z[k] for z in r]),6) for k in ['mae','background','foreground','grad','unknown','L+','C+','hue','extreme']],flush=True)
# Same observations, different intents: smooth material variation vs true mixture.
amb=[]
for i in range(6):
 rng=np.random.default_rng(9050+i);h,w=44,72;y,t=np.indices((h,w),float);t=t/(w-1);f=np.array([.62,.43,.055]);b=np.array([.13,.29,.08]);x=(1-t[...,None])*f+t[...,None]*b+rng.normal(0,.0008,(h,w,3));spots=[(22,2,1),(22,69,0)]
 m,u,_=evidence(x,spots);amb.append(dict(mix_mae=float(abs(m-(1-t)).mean()),narrow_mae=float(abs(m-(t<.2)).mean()),unknown=float(u.mean())))
print('ambiguity',amb,flush=True)
# real comparisons with same files/points as R5, explicitly not independent; repeat at 160px
real=[]
def png(v,path):Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(path)
for tag,sp,neg,mode in [('yellow',(58,135),(67,68),'L+'),('red',(48,81),(69,46),'hue'),('glass',(45,110),(76,60),'L+')]:
 s=np.array(Image.open(P.parent/'color_council_r5'/f'{tag}_original.png'))/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);spots=[(*sp,1),(*neg,0)];p,r,_,_=maps(x,spots);png(s,P/f'{tag}_original.png')
 for name,fn in [('base',lambda:(p,np.ones_like(p),{})),('projection',lambda:evidence(x,spots,False)),('bounded',lambda:evidence(x,spots,True))]:
  m,u,info=fn();out=perceptual_y(x+m[...,None]*edit(x,mode),WEIGHTS['sRGB'],N);q=lab(out,N)-lab(x,N);out=np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055)
  for v,suffix in [(m,'mask'),(u,'unknown'),(out,'edit')]:png(v,P/f'{tag}_{name}_{suffix}.png')
  row=dict(tag=tag,method=name,selected=float((m>.5).mean()),mean=float(m.mean()),unknown=float(u.mean()),spot_delta=float(np.linalg.norm(q[sp])),negative_delta=float(np.linalg.norm(q[neg])),**info);real.append(row);print(row,flush=True)
(P/'metrics.json').write_text(json.dumps(dict(synthetic=rows,ambiguity=amb,real=real),indent=2))
