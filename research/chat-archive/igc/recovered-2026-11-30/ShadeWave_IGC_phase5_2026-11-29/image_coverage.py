from pathlib import Path
from PIL import Image,ImageCms
from io import BytesIO
from gamut_reference import lab,N
import numpy as np,json
out={}
for p in [Path('/mnt/data/IMGP1299.JPG'),Path('/mnt/data/_DSF9281(1).jpg'),Path('/mnt/data/_DSF9353(1).JPG')]:
 im=Image.open(p);icc=im.info.get('icc_profile');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB') if icc else im.convert('RGB');x=np.asarray(im,dtype=float)/255.;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);q=lab(x,N);c=np.linalg.norm(q[...,1:],axis=-1);h=np.rad2deg(np.arctan2(q[...,2],q[...,1]))%360;t=c/np.maximum(q[...,0],1e-30);near=(h>=264.05)&(h<=264.27);s=near&(c>=.10);risk=s&(t>=.55);out[p.name]={'pixels':int(c.size),'hue_band_pixels':int(near.sum()),'C_ge_0.10':int(s.sum()),'also_t_ge_0.55':int(risk.sum())}
print(out);Path('image_coverage.json').write_text(json.dumps(out,indent=2))
