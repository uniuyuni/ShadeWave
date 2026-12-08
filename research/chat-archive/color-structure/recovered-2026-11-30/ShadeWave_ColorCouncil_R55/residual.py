from experiment import endpoints,render
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt
from PIL import Image
import numpy as np, json
from pathlib import Path
from selection import smooth
out=Path(__file__).parent
exec((out/'base.py').read_text().split('for name,r in')[0])
# Existing H is display-referred; work in linear RGB decoded from its output.
him=Image.open('/mnt/data/r52/H_hybrid.png').convert('RGB'); hv=np.asarray(him,dtype=np.float32)/255; H=np.where(hv<=.04045,hv/12.92,((hv+.055)/1.055)**2.4)
# Search close to the mask fringe; retain core and background seeds.
core=mask>.8; d=distance_transform_edt(~core); fringe=smooth((.85-mask)/.35)*smooth(mask/.04)
rows={}
for name,sigma,width in [('S_local',24,64),('T_wide',48,128)]:
 F,a,g=endpoints(x,mask,sigma)
 # target: white foreground mixed with original background, using residual-preserving delta
 target=x+a[...,None]*(1-F)
 # only positive missing component relative to H, not repeated full edit
 residual=target-H
 gate=g*fringe*(1-smooth(d/width)); gate*=~np.all(hv==1,axis=-1)
 # preserve chromatic direction of residual, reject cases needing net darkening
 gate*=smooth(np.maximum(residual@W,0)/.03)
 result=H+gate[...,None]*residual
 pix=render(result); img=Image.fromarray(pix);img.save(out/(name+'.png'));img.crop(crop).save(out/(name+'_crop.png'))
 for suffix,arr in [('search',gate),('alpha',a)]:
  img=Image.fromarray(np.uint8(np.clip(arr,0,1)*255));img.save(out/(name+'_'+suffix+'.png'));img.crop(crop).save(out/(name+'_'+suffix+'_crop.png'))
 rows[name]={'mean_gate':float(gate.mean()),'pixels_gate_above_0.1':int((gate>.1).sum()),'white_changed':int(np.any(pix[np.all(hv==1,axis=-1)]!=255,axis=-1).sum()),'mean_abs_change':float(np.mean(abs(result-H)))}
 print(name,rows[name],flush=True)
(out/'metrics_residual.json').write_text(json.dumps(rows,indent=2));him.crop(crop).save(out/'H_crop.png')
