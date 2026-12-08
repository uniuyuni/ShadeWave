import sys,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/r57')
import run as r
import numpy as np
from PIL import Image
from skimage.transform import resize
out=Path(__file__).parent; name='IMGP2139';x=np.load('/mnt/data/r56/'+name+'.npy');h,w=x.shape[:2];low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True);aa,s=r.seed(r.lch(low),round(367/640*320),round(261/640*w/h*214));m=np.empty((h,w),np.float32);d=np.empty_like(x)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h));p=x[sl];l=r.lch(p);z=r.coordinates(l,aa,s);m[sl]=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*r.smooth((l[...,1]-.005)/.025);d[sl]=r.edit(p,'L+')
rois={'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]}; render=lambda v:np.concatenate([r.render(v[i:i+96]) for i in range(0,len(v),96)])
xp=render(x);crop=json.loads(Path('/mnt/data/r57',name+'.json').read_text())['crop'];rows={}
for tag,weight in [('A',m),('AF_square',m*m),('AG_core',m*r.smooth(m/.65))]:
 p=render(x+3*weight[...,None]*d);im=Image.fromarray(p);im.save(out/f'{name}_{tag}.png',icc_profile=r.icc);im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=r.icc);rows[tag]={}
 for n,(x0,y0,x1,y1) in rois.items():
  sl=np.s_[round(y0*w/640):round(y1*w/640),round(x0*w/640):round(x1*w/640)];rows[tag][n]={'mask_mean':float(weight[sl].mean()),'mean_abs_rgb':float(abs(p[sl].astype(float)-xp[sl]).mean())}
 if tag=='A': rows[tag]['baseline_mismatch']=int(np.any(p!=np.array(Image.open('/mnt/data/r56/'+name+'_A.png').convert('RGB')),axis=-1).sum())
(out/'direct.json').write_text(json.dumps(rows,indent=2));print(rows)
