from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
exec(Path(__file__).resolve().with_name('base.py').read_text().split('for name,r in')[0])
Y=x@W; g4=np.hypot(*np.gradient(gaussian_filter(Y,4))); g24=np.hypot(*np.gradient(gaussian_filter(Y,24))); ratio=g4/(g24+1e-5); radius=gaussian_filter(np.clip(72/np.maximum(ratio,1)**1.5,5,72),4)
# Broad coherent transitions, not flat regions; radius proxy from R47.
gate=smooth((radius-12)/30)*smooth(g4/.002)*smooth((mask-.015)/.12)*smooth((.995-mask)/.12)
original_mask=mask.copy(); original_t=t.copy(); original_white=white.copy(); d=original_t-x
# Recompute edit from original RGB, not from quantized mask or output.
unit=np.empty_like(x)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h));unit[sl]=3*edit(x[sl],'L+')
rows={};out=Path(__file__).parent
for name,sigma,amount in [('H_base',0,0),('K_positive8',8,.65),('L_positive16',16,.65)]:
 m=original_mask if sigma==0 else original_mask+amount*gate*np.maximum(gaussian_filter(original_mask,sigma)-original_mask,0)
 t=x+m[...,None]*unit; t[original_white]=original_t[original_white]; y=t@W; white=y>=1;dist=distance_transform_edt(~white);P=np.minimum(y,1);mu=lambda v:gaussian_filter(v,12);mY=mu(Y);mP=mu(P);slope=np.maximum(0,(mu(Y*P)-mY*mP)/(mu(Y*Y)-mY*mY+.0004));pred=mu(slope)*Y+mu(mP-slope*mY);near=(1-smooth(np.clip(dist/np.maximum(radius,1),0,1)))*smooth(np.clip(m/.35,0,1));extra=(.65*np.maximum(1-y,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white)
 result=np.empty((h,w,3),np.uint8)
 for i in range(0,h,96):
  sl=slice(i,min(i+96,h));o=radial(t[sl]+extra[sl,...,None],W);v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055);result[sl]=np.uint8(np.rint(np.clip(v,0,1)*255))
 if sigma==0: baseline=result.copy()
 img=Image.fromarray(result);img.save(out/(name+'.png'));img.crop(crop).save(out/(name+'_crop.png'));Image.fromarray(np.uint8(np.clip(m,0,1)*255)).save(out/(name+'_mask.png'))
 rows[name]=dict(min_mask_delta=float(np.min(m-original_mask)),mean_mask_change=float(np.mean(abs(m-original_mask))),max_mask_change=float(np.max(abs(m-original_mask))),white_count=int(np.all(result==255,axis=-1).sum()),changed_pixels=int(np.any(result!=baseline,axis=-1).sum()),original_white_changed=int(np.any(result[original_white]!=baseline[original_white],axis=-1).sum()))
 print(name,rows[name],flush=True)
Image.fromarray(np.uint8(gate*255)).save(out/'gate.png');(out/'metrics.json').write_text(json.dumps(rows,indent=2))
