from evidence import *
from pathlib import Path
from PIL import Image
from scipy.optimize import brentq
from scipy.ndimage import gaussian_filter
from output_mapping import perceptual_y,WEIGHTS
import json
P=Path(__file__).parent
im=Image.open(P.parent/'color_selection_p2'/'original.png').convert('RGB');im.thumbnail((480,480),Image.Resampling.LANCZOS);s=np.asarray(im)/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];q=lab(x,N);spots=[(round(.55*(h-1)),round(.85*(w-1)),1),(round(.63*(h-1)),round(.43*(w-1)),0)];base=maps(x,spots)[0];m,u,_=evidence(x,spots,True);core=np.s_[int(.45*h):int(.67*h),int(.78*w):int(.94*w)];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];boundary=np.s_[int(.40*h):int(.90*h),int(.47*w):int(.78*w)]
def render(mask,a,roi):
 xx=x[roi];t=q[roi].copy();t[...,0]+=a;from council import rgb
 return perceptual_y(xx+mask[roi][...,None]*(rgb(t,N)-xx),WEIGHTS['sRGB'],N)
def dcore(mask,a):return float((lab(render(mask,a,core),N)-q[core])[...,0].mean())
def png(v,name):Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(P/name)
png(s,'yellow480_original.png');target=dcore(base,.08);rows=[]
for name,mask in [('base',base),('bounded',m)]:
 amt=.08 if name=='base' else brentq(lambda a:dcore(mask,a)-target,0,.3);out=render(mask,amt,np.s_[:,:]);d=lab(out,N)-q;dd=d[boundary];hf=dd-gaussian_filter(dd,(2,2,0));row=dict(method=name,amount=amt,core_dL=float(d[core][...,0].mean()),green_dL=float(d[green][...,0].mean()),green_weight=float(mask[green].mean()),hf_L=float(np.sqrt(np.mean(hf[...,0]**2))),hf_ab=float(np.sqrt(np.mean(np.sum(hf[...,1:]**2,-1)))),selected=float((mask>.5).mean()));rows.append(row);print(row);png(mask,f'yellow480_{name}_mask.png');png(np.where(out<=.0031308,12.92*out,1.055*np.maximum(out,0)**(1/2.4)-.055),f'yellow480_{name}_edit.png')
png(u,'yellow480_unknown.png');(P/'real_yellow.json').write_text(json.dumps(rows,indent=2))
