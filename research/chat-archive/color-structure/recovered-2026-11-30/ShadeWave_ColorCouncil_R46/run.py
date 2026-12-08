import sys,io,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/r37_work/color_council_r20')
import numpy as np
from PIL import Image,ImageCms
from scipy.ndimage import distance_transform_edt
from skimage.transform import resize
from selection import seed,coordinates,smooth
from network import lch
from audit import edit,N
from output_mapping import radial,lab,WEIGHTS
out=Path('/mnt/data/r46'); im=Image.open('/mnt/data/_DSF9281(1).jpg'); im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB'); v=np.asarray(im,dtype=np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2]; low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True); a,s=seed(lch(low),271,117);aa,_=seed(lch(low),265,143); W=WEIGHTS['sRGB']; t=np.empty_like(x); mask=np.empty((h,w),np.float32); hue=np.empty_like(mask)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h));p=x[sl];q=lch(p);z=coordinates(q,aa,s);m=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((q[...,1]-.005)/.025);mask[sl]=m;t[sl]=p+3*m[...,None]*edit(p,'L+');hue[sl]=q[...,2]
y=t@W;white=y>=1;dist=distance_transform_edt(~white); crop=(900,100,1700,700);roi=np.s_[100:700,900:1700];rows={};base=None
for name,r in [('A_base',0),('D_expand8',8),('E_expand24',24)]:
 # Only lift the non-white side, with compact smooth support and no modification of the existing white side.
 a=np.zeros_like(y) if r==0 else 1-smooth(np.clip(dist/r,0,1)); a=np.where(white,0,a); a*=smooth(np.clip(mask/.35,0,1));extra=np.maximum(1-y,0)*a; result=np.empty((h,w,3),np.uint8)
 for i in range(0,h,96):
  sl=slice(i,min(i+96,h));o=radial(t[sl]+extra[sl,...,None],W);v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055);result[sl]=np.uint8(np.rint(np.clip(v,0,1)*255))
 if base is None:base=result.copy()
 img=Image.fromarray(result);img.save(out/(name+'.png'));img.crop(crop).save(out/(name+'_crop.png'));Image.fromarray(np.uint8(np.clip(extra/.3,0,1)*255)).save(out/(name+'_extra.png'));rows[name]={'changed_pixels':int(np.any(result!=base,axis=-1).sum()),'existing_white_changed':int(np.any(result[white]!=base[white],axis=-1).sum()),'added_Y_mean_near':float(extra[(dist>0)&(dist<=8)].mean()),'white_count':int(np.all(result==255,axis=-1).sum())}
(out/'metrics.json').write_text(json.dumps(rows,indent=2));print(rows)
