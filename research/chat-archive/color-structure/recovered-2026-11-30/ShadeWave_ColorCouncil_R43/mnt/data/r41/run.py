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
out=Path('/mnt/data/r41');im=Image.open('/mnt/data/_DSF9281(1).jpg');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB');v=np.asarray(im,dtype=np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2];low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True);a,s=seed(lch(low),271,117);q=lch(x);z=coordinates(q,a,s);L=q[...,0];base=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((q[...,1]-.005)/.025);d=edit(x,'L+');core=np.s_[round(.55*(h-1))-40:round(.55*(h-1))+41,round(.85*(w-1))-40:round(.85*(w-1))+41];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];rows={};im.save(out/'original.png');im.crop((900,100,1700,700)).save(out/'original_crop.png')
for name,k in [('A',1.),('B',0.),('C',1-smooth((L-a[0])/.15))]:
 m=base*np.exp(-.5*k*z[...,0]**2);p=radial(x+3*m[...,None]*d,WEIGHTS['sRGB']);v=np.where(p<=.0031308,12.92*p,1.055*np.maximum(p,0)**(1/2.4)-.055);im=Image.fromarray(np.uint8(np.rint(np.clip(v,0,1)*255)));im.save(out/f'{name}.png');im.crop((900,100,1700,700)).save(out/f'{name}_crop.png');Image.fromarray(np.uint8(np.rint(m*255))).save(out/f'{name}_mask.png');dl=lab(p,N)[...,0]-L;rows[name]={'core_weight':float(m[core].mean()),'core_dL':float(dl[core].mean()),'green_dL':float(dl[green].mean()),'mean_weight':float(m.mean())};print(name,rows[name],flush=True)
(out/'metrics.json').write_text(json.dumps({'anchor':a.tolist(),'scale':s.tolist(),'results':rows},indent=2))
