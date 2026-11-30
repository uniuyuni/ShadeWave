from experiment import *
from selection import coordinates,seed,smooth
# Equal mean selection mass Gaussian control (not a fit to ground truth).
rows=[]
for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
 im=Image.open(P.parent/'color_council_r6'/f'{tag}_original.png').convert('RGB');s=np.asarray(im)/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));q=lch(x);a,sc=seed(q,spot[1],spot[0]);r2=np.sum(coordinates(q,a,sc)**2,axis=-1);gate=smooth((q[...,1]-.005)/.025);mm,_,_=selectors(x,spot);target=mm['density_metric'].mean();sigma=brentq(lambda v:np.mean(gate*np.exp(-.5*r2/v**2))-target,.01,20);mm['equal_mass_gaussian']=gate*np.exp(-.5*r2/sigma**2);D=edit(x,mode);labx=lab(x,N);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)]
 def render(m,amt,roi):return perceptual_y(x[roi]+amt*m[roi][...,None]*D[roi],WEIGHTS['sRGB'],N)
 def strength(m,amt):return float(np.mean(np.linalg.norm(lab(render(m,amt,core),N)-labx[core],axis=-1)))
 goal=strength(mm['base'],1)
 for name in ['base','density_metric','equal_mass_gaussian']:
  m=mm[name];amt=brentq(lambda v:strength(m,v)-goal,0,3);out=render(m,amt,np.s_[:,:]);d=lab(out,N)-labx;hf=d-gaussian_filter(d,(1,1,0));row=dict(tag=tag,method=name,mean=float(m.mean()),green_dL=float(d[green][...,0].mean()),hf=float(np.sqrt(np.mean(hf**2))),amount=amt,sigma=sigma if name=='equal_mass_gaussian' else None,core=float(np.mean(np.linalg.norm(d[core],axis=-1))));rows.append(row);print(row,flush=True)
  if name=='equal_mass_gaussian':
   Image.fromarray(np.uint8(np.round(np.clip(m,0,1)*255))).save(P/f'{tag}_{name}_mask.png');s2=np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(s2,0,1)*255))).save(P/f'{tag}_{name}_edit.png')
# Frequency/area perturbation on exact common pixels: append repeated far-right background.
pert=[]
for kind in ['flat','textured','near']:
 for i in range(40,46):
  x,F,B,a,spots,_=fixture(kind,i);spot=spots[0][:2];mm,_,_=selectors(x,spot);xx=np.concatenate([x,np.tile(x[:,-12:],(1,8,1))],axis=1);m2,_,_=selectors(xx,spot)
  for name in ['base','density_metric','density_state']:
   pert.append(dict(kind=kind,seed=i,method=name,change=float(np.mean(abs(mm[name]-m2[name][:,:x.shape[1]])))))
for name in ['base','density_metric','density_state']:
 print('area perturb',name,np.mean([r['change'] for r in pert if r['method']==name]),max(r['change'] for r in pert if r['method']==name))
(P/'control.json').write_text(json.dumps(dict(equal_mass=rows,area_perturbation=pert),indent=2))
