from experiment import endpoints,render
from scipy.ndimage import distance_transform_edt
from PIL import Image
import numpy as np,json
from pathlib import Path
from selection import smooth,diff
out=Path(__file__).parent
exec((out/'base.py').read_text().split('for name,r in')[0])
def decode(p):
 v=np.asarray(Image.open(p).convert('RGB'),dtype=np.float32)/255
 return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
T=decode('/mnt/data/r53/T_wide.png'); tp=np.asarray(Image.open('/mnt/data/r53/T_wide.png').convert('RGB')); F,a,g=endpoints(x,mask,48)
target=x+a[...,None]*(1-F); residual=target-T; d=distance_transform_edt(~(mask>.8)); hd=abs(diff(hue,aa[2])); far=smooth((hd-20)/35); white=np.all(tp==255,axis=-1); gate0=g*far*(1-smooth(d/128))*smooth((.55-mask)/.4)*~white*smooth(np.maximum(residual@W,0)/.03)
rows={}
for name,floor,strength in [('U_strict',.16,.8),('V_wide',.04,1.)]:
 gate=gate0*smooth((a-floor)/.2)*strength
 result=T+gate[...,None]*residual; pix=render(result);pix[gate==0]=tp[gate==0]; im=Image.fromarray(pix);im.save(out/(name+'.png'));im.crop(crop).save(out/(name+'_crop.png')); m=Image.fromarray(np.uint8(np.clip(gate,0,1)*255));m.save(out/(name+'_gate.png'));m.crop(crop).save(out/(name+'_gate_crop.png'))
 rows[name]={'gate_gt_0.1':int((gate>.1).sum()),'changed':int(np.any(pix!=tp,axis=-1).sum()),'white_changed':int(np.any(pix[white]!=255,axis=-1).sum()),'changed_near_hue':int(np.any(pix[hd<=20]!=tp[hd<=20],axis=-1).sum()),'mean_gate':float(gate.mean())};print(name,rows[name],flush=True)
Image.fromarray(tp).crop(crop).save(out/'T_crop.png');(out/'metrics.json').write_text(json.dumps(rows,indent=2))
