import numpy as np,json,sys
from pathlib import Path
from PIL import Image
from scipy.optimize import brentq
from hybrid import *
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent
u=np.asarray(Image.open(sys.argv[1]).convert('RGB'));x=u/255.;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);H,W=x.shape[:2];q=lab(x,N);core=np.s_[int(.45*H):int(.67*H),int(.78*W):int(.94*W)];Image.fromarray(u).save(P/'original.png');real={}
for name,px,py in [('yellow',int(.85*W),int(.55*H)),('orange',int(.155*W),int(.22*H))]:
 base,g,w,F,B,c,info=estimate(x,px,py,8);print(name,info,flush=True);real[name]={'info':info,'methods':{}}
 for mname,m in [('base',base),('joint',g),('hybrid',w),('confidence',c)]:
  Image.fromarray(np.uint8(np.round(np.clip(m,0,1)*255))).save(P/f'{name}_{mname}_mask.png');real[name]['methods'][mname]={'core':float(m[core].mean()),'mean':float(m.mean()),'gt05':float((m>.5).mean())}
 if name=='yellow':
  def render(method,amt,sl):
   if method=='hybrid':v=edit(x[sl],F[sl] if F is not None else None,B[sl] if B is not None else None,c[sl],base[sl],amt)
   else:
    t=q[sl].copy();t[...,0]+=amt*(base if method=='base' else g)[sl];v=rgb(t,N)
   return perceptual_y(v,WEIGHTS['sRGB'],N)
  def core_delta(v):return float((lab(v,N)[...,0]-q[core][...,0]).mean())
  target=core_delta(render('base',.12,core))
  for method in ['base','joint','hybrid']:
   amt=.12 if method=='base' else brentq(lambda a:core_delta(render(method,a,core))-target,0,.5,xtol=1e-5);v=render(method,amt,np.s_[:,:]);d=lab(v,N)-q;roi=np.s_[int(.40*H):int(.90*H),int(.47*W):int(.78*W)];dd=d[roi];hf=dd-gaussian_filter(dd,(2,2,0));real[name]['methods'][method].update(amount=amt,core_dL=core_delta(v[core]),boundary_dL=float(dd[...,0].mean()),boundary_HF_L=float(np.sqrt(np.mean(hf[...,0]**2))),boundary_HF_ab=float(np.sqrt(np.mean(np.sum(hf[...,1:]**2,axis=-1)))),green_dL=float(d[int(.48*H):int(.54*H),int(.43*W):int(.49*W),0].mean()));e=np.where(v<=.0031308,12.92*v,1.055*np.maximum(v,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(e,0,1)*255))).save(P/f'{name}_{method}_edit.png')
 print(real[name],flush=True)
(P/'real.json').write_text(json.dumps(real,indent=2))
