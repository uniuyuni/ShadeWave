import sys,io,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/r37_work/color_council_r20')
import numpy as np
from PIL import Image,ImageCms
from skimage.transform import resize
from selection import seed,coordinates,smooth
from network import lch
from audit import edit,N
from output_mapping import radial,lab,WEIGHTS
out=Path('/mnt/data/r45'); im=Image.open('/mnt/data/_DSF9281(1).jpg'); im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB'); v=np.asarray(im,dtype=np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2]; low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True); a,s=seed(lch(low),271,117);aa,_=seed(lch(low),265,143); W=WEIGHTS['sRGB']; names=['A_hard','B_shoulder','C_early']; outputs={n:np.empty((h,w,3),np.uint8) for n in names}; maps={n:np.empty((h,w),np.float32) for n in names}; mask=np.empty((h,w),np.float32); raw_y=np.empty((h,w),np.float32); L=np.empty((h,w),np.float32)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h)); p=x[sl]; q=lch(p);z=coordinates(q,aa,s); m=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((q[...,1]-.005)/.025);d=3*m[...,None]*edit(p,'L+'); y=p@W;dy=d@W; head=np.maximum(1-y,0); raw_y[sl]=y+dy;mask[sl]=m;L[sl]=q[...,0]
 for n,k in zip(names,[None,.65,0.]):
  if k is None: t=p+d
  else:
   # C1 shoulder, exact below knee, asymptote at original luminance headroom
   r=np.divide(dy,head,out=np.zeros_like(dy),where=head>1e-12); zt=np.maximum(r-k,0); rr=np.where(r<=k,r,k+(1-k)*zt/(1-k+zt)); gain=np.divide(rr,r,out=np.ones_like(r),where=r>0);gain=np.where((head<=1e-12)&(dy>0),0,gain);t=p+gain[...,None]*d
  o=radial(t,W);maps[n][sl]=lab(o,N)[...,0]-q[...,0];v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055); outputs[n][sl]=np.uint8(np.rint(np.clip(v,0,1)*255))
core=np.s_[round(.55*(h-1))-40:round(.55*(h-1))+41,round(.85*(w-1))-40:round(.85*(w-1))+41]; crop=(900,100,1700,700); roi=np.s_[100:700,900:1700]; rows={}
for n in names:
 im2=Image.fromarray(outputs[n]);im2.save(out/(n+'.png'));im2.crop(crop).save(out/(n+'_crop.png'));Image.fromarray(np.uint8(np.clip(maps[n]/.26,0,1)*255)).save(out/(n+'_dL.png'));rows[n]={'core_dL':float(maps[n][core].mean()),'white_crop':int(np.all(outputs[n][roi]==255,axis=-1).sum()),'white_full':int(np.all(outputs[n]==255,axis=-1).sum())}
Image.fromarray(np.uint8(np.rint(mask*255))).save(out/'mask.png');im.crop(crop).save(out/'original_crop.png');rows['original_white_crop']=int(np.all(np.asarray(im)[roi]==255,axis=-1).sum());rows['requested_Y_ge_1_crop']=int((raw_y[roi]>=1).sum());(out/'metrics.json').write_text(json.dumps(rows,indent=2));print(rows)
