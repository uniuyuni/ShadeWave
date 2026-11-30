from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
exec(Path(__file__).resolve().with_name('base.py').read_text().split('for name,r in')[0])
Y=x@W; g4=np.hypot(*np.gradient(gaussian_filter(Y,4))); g24=np.hypot(*np.gradient(gaussian_filter(Y,24))); radius=gaussian_filter(np.clip(72/np.maximum(g4/(g24+1e-5),1)**1.5,5,72),4)
orig=mask.copy(); orig_t=t.copy(); orig_white=white.copy(); unit=np.empty_like(x)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h));unit[sl]=3*edit(x[sl],'L+')
# Guide selection using linear RGB local affine regression (luminance guided), not mask smoothing.
def guide(sigma,eps):
 mu=lambda a:gaussian_filter(a,sigma);my=mu(Y);var=np.maximum(mu(Y*Y)-my*my,0); p=np.empty_like(x)
 for j in range(3):
  c=x[...,j];mc=mu(c);a=(mu(c*Y)-mc*my)/(var+eps);p[...,j]=mu(a)*Y+mu(mc-a*my)
 return np.clip(p,0,1)
# Adaptive residual retention: preserve coherent RGB changes, suppress incoherent residuals.
def adaptive_guide(sigma):
 p=guide(sigma,.0001); mu=lambda v:gaussian_filter(v,sigma)
 residual=x-p; power=mu(np.sum(residual**2,axis=-1)); coherent=np.sum(np.stack([mu(residual[...,j]) for j in range(3)],-1)**2,axis=-1)
 # local RGB structure tensor of residual gradients: directional coherence
 from scipy.ndimage import sobel
 gx=sobel(x,axis=1)/8; gy=sobel(x,axis=0)/8
 A=mu(np.sum(gx*gx,axis=-1)); B=mu(np.sum(gy*gy,axis=-1)); C=mu(np.sum(gx*gy,axis=-1)); coherence=np.sqrt((A-B)**2+4*C*C)/(A+B+1e-8)
 k=smooth((coherence-.25)/.55); k=np.maximum(k,smooth(coherent/(power+1e-8)))
 return p+k[...,None]*residual
rows={}
for name,sigma in [('H_control',0),('O_coherent2',2),('P_coherent5',5)]:
 if sigma:
  p=adaptive_guide(sigma);m=np.empty_like(orig)
  for i in range(0,h,96):
   sl=slice(i,min(i+96,h));q=lch(p[sl]);z=coordinates(q,aa,s);m[sl]=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((q[...,1]-.005)/.025)
 else:m=orig
 t=x+m[...,None]*unit;t[orig_white]=orig_t[orig_white];y=t@W;white=y>=1;dist=distance_transform_edt(~white);P=np.minimum(y,1);mu=lambda v:gaussian_filter(v,12);mY=mu(Y);mP=mu(P);slope=np.maximum(0,(mu(Y*P)-mY*mP)/(mu(Y*Y)-mY*mY+.0004));pred=mu(slope)*Y+mu(mP-slope*mY);near=(1-smooth(np.clip(dist/np.maximum(radius,1),0,1)))*smooth(np.clip(m/.35,0,1));extra=(.65*np.maximum(1-y,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white)
 result=np.empty((h,w,3),np.uint8)
 for i in range(0,h,96):
  sl=slice(i,min(i+96,h));o=radial(t[sl]+extra[sl,...,None],W);v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055);result[sl]=np.uint8(np.rint(np.clip(v,0,1)*255))
 if not sigma:baseline=result.copy()
 img=Image.fromarray(result);img.save(out/(name+'.png'));img.crop(crop).save(out/(name+'_crop.png'));Image.fromarray(np.uint8(np.clip(m,0,1)*255)).save(out/(name+'_mask.png'))
 rows[name]=dict(mask_hf=float(np.mean(abs(m-gaussian_filter(m,1)))),mask_mean=float(m.mean()),mean_change=float(np.mean(abs(m-orig))),white_count=int(np.all(result==255,axis=-1).sum()),original_white_changed=int(np.any(result[orig_white]!=baseline[orig_white],axis=-1).sum()))
 print(name,rows[name],flush=True)
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
