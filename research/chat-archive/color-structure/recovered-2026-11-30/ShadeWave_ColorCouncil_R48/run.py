# Reuse R46 exact input and edit. Local original edge scale and normalized smoothing of deficit.
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
exec(Path(__file__).resolve().with_name('base.py').read_text().split('for name,r in')[0])
out=Path(__file__).resolve().parent; Y=x@W
# Estimate transition width from ratio of local contrast at 4 and 24px; not a PSF estimator.
g4=np.hypot(*np.gradient(gaussian_filter(Y,4))); g24=np.hypot(*np.gradient(gaussian_filter(Y,24)))
ratio=g4/(g24+1e-5); radius=gaussian_filter(np.clip(72/(np.maximum(ratio,1)**1.5),5,72),4)
# Signed residual of the rendered luminance relative to a broad local linear mapping of original luminance.
# Fit local affine relation with guided-filter statistics, then blend only near existing white edges.
P=np.minimum(y,1); S=12
mu=lambda v: gaussian_filter(v,S)
mY=mu(Y); mP=mu(P); slope=np.maximum(0,(mu(Y*P)-mY*mP)/(mu(Y*Y)-mY*mY+0.0004)); intercept=mP-slope*mY
pred=mu(slope)*Y+mu(intercept)
near=(1-smooth(np.clip(dist/np.maximum(radius,1),0,1)))*smooth(np.clip(mask/.35,0,1))
rows={}; base=None
for name,extra in [('A_base',np.zeros_like(y)),('E_fixed24',np.maximum(1-y,0)*(1-smooth(np.clip(dist/24,0,1)))*smooth(np.clip(mask/.35,0,1))*(~white)),('F_adaptive',np.maximum(1-y,0)*near*(~white)),('G_signed',np.clip(pred-P,-.15,.15)*near*(~white)),('H_hybrid',(.65*np.maximum(1-y,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white))]:
 result=np.empty((h,w,3),np.uint8)
 for i in range(0,h,96):
  sl=slice(i,min(i+96,h));o=radial(t[sl]+extra[sl,...,None],W);v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055);result[sl]=np.uint8(np.rint(np.clip(v,0,1)*255))
 if base is None:base=result.copy()
 img=Image.fromarray(result);img.save(out/(name+'.png'));img.crop(crop).save(out/(name+'_crop.png'))
 vis=np.zeros((h,w,3),np.uint8);vis[...,0]=np.uint8(np.clip(-extra/.15,0,1)*255);vis[...,1]=np.uint8(np.clip(extra/.15,0,1)*255);Image.fromarray(vis).save(out/(name+'_delta.png'))
 rows[name]={'white_count':int(np.all(result==255,axis=-1).sum()),'white_changed':int(np.any(result[white]!=base[white],axis=-1).sum()),'negative_pixels':int((extra<-.001).sum()),'positive_pixels':int((extra>.001).sum()),'mean_extra':float(extra[roi].mean())}
Image.fromarray(np.uint8(radius/72*255)).save(out/'radius.png');(out/'metrics.json').write_text(json.dumps(rows,indent=2));print(rows)
