from auto import *
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from output_mapping import perceptual_y,WEIGHTS
import sys
# Controlled follow-up: preserve observed user samples as exact spatial constraints in H2,
# without assuming they are pure. Negative sample supplied at same RGB on another region.
rows=[]
for i in range(8,16):
 x,t,l,coords,active,p,a=fixture('five_ambiguous',i)
 y,z=x.shape[0]//2,x.shape[1]//2; pos=(y,x.shape[1]-5); neg=(y,int(.44*(x.shape[1]-1)/2));
 pp,ix=palette(x,'geometry'); act=assign(x,pp,[(*pos,True)]);ds=delta(pp)*act[:,None]; labels=np.full(x.shape[:2],-1);labels.flat[ix]=np.arange(len(pp));
 for name,pts in [('positive',[(*pos,True)]),('pos_neg',[(*pos,True),(*neg,False)])]:
  ll=labels.copy(); dd=ds.copy(); pal=pp.copy()
  for yy,zz,v in pts:
   ll[yy,zz]=len(pal);pal=np.vstack([pal,x[yy,zz]]);dd=np.vstack([dd,delta(x[yy,zz]) if v else np.zeros(3)])
  d=affine_field(x,ll,pal,dd); rows.append(dict(seed=i,method=name,**metrics(x,d,t)))
# real photo low resolution diagnostic, exact same source for all methods
im=Image.open(sys.argv[1]).convert('RGB'); im=im.resize((240,160),Image.Resampling.LANCZOS);u=np.array(im)/255.; x=np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4);q=lab(x,N);H,W=x.shape[:2];spots=[(int(.55*H),int(.85*W),True)];core=np.s_[int(.45*H):int(.67*H),int(.78*W):int(.94*W)]; green=np.s_[int(.48*H):int(.54*H),int(.43*W):int(.49*W)]; roi=np.s_[int(.40*H):int(.90*H),int(.47*W):int(.78*W)]; im.save(P/'real_original.png');real={}
def render(d,s):return perceptual_y(x+s*d,WEIGHTS['sRGB'],N)
for name,d,info in methods(x,spots,'four'):
 def dl(s):return float((lab(render(d,s),N)[core][...,0]-q[core][...,0]).mean())
 if name=='direct':target=dl(1)
 # avoid calibrating with huge or negative extrapolation
 cap=dl(2); s=brentq(lambda s:dl(s)-target,0,2) if cap>=target>0 else 1.
 v=render(d,s); D=lab(v,N)-q; hf=D[roi]-gaussian_filter(D[roi],(1,1,0)); e=np.where(v<=.0031308,12.92*v,1.055*np.maximum(v,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(e,0,1)*255))).save(P/f'real_{name}.png');real[name]={'scale':s,'matched':abs(dl(s)-target)<1e-6,'core_dL':dl(s),'green_dL':float(D[green][...,0].mean()),'boundary_HF_L':float(np.sqrt(np.mean(hf[...,0]**2))),'raw_displacement_max':float(abs(d).max()),'palette':info}
(P/'followup.json').write_text(json.dumps({'synthetic':rows,'real':real},indent=2));print('ambiguous',[(m,np.mean([r['rmse'] for r in rows if r['method']==m])) for m in ['positive','pos_neg']]);print(json.dumps(real,indent=2))
