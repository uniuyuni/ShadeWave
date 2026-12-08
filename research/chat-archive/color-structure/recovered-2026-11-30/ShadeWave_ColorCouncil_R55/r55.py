from experiment import endpoints,render
from scipy.ndimage import distance_transform_edt
from PIL import Image
import numpy as np,json
from pathlib import Path
from selection import smooth,diff
out=Path(__file__).parent
exec((out/'base.py').read_text().split('for name,r in')[0])
tp=np.asarray(Image.open('/mnt/data/r53/T_wide.png').convert('RGB'));v=tp.astype(np.float32)/255;T=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
F,a,g=endpoints(x,mask,48); residual=x+a[...,None]*(1-F)-T; d=distance_transform_edt(~(mask>.8)); hd=abs(diff(hue,aa[2])); white=np.all(tp==255,axis=-1)
# retain near-hue successes, compare product versus relaxed aggregation; no physical guarantee
far=smooth((hd-20)/35); spatial=1-smooth(d/128); low=smooth((.55-mask)/.4); positive=smooth(np.maximum(residual@W,0)/.03); alpha=smooth((a-.04)/.2)
valid=far*~white*positive
rows={}
for name,gate in [('V_repro',valid*g*spatial*low*alpha),('W_relax',valid*np.minimum.reduce([g,spatial,low,alpha])),('X_relax',valid*np.minimum.reduce([np.sqrt(g),spatial,low,alpha]))]:
 pix=render(T+gate[...,None]*residual);pix[gate==0]=tp[gate==0];im=Image.fromarray(pix);im.save(out/(name+'.png'));im.crop(crop).save(out/(name+'_crop.png'));m=Image.fromarray(np.uint8(np.clip(gate,0,1)*255));m.crop(crop).save(out/(name+'_gate.png'))
 diff8=np.abs(pix.astype(np.int16)-tp.astype(np.int16)).max(-1); rows[name]={'gate_gt_0.1':int((gate>.1).sum()),'changed':int((diff8>0).sum()),'delta_gt_10':int((diff8>10).sum()),'crop_delta_gt_10':int((diff8[roi]>10).sum()),'white_changed':int((diff8[white]>0).sum()),'near_changed':int((diff8[hd<=20]>0).sum())};print(name,rows[name],flush=True)
Image.fromarray(tp).crop(crop).save(out/'T_crop.png');(out/'metrics55.json').write_text(json.dumps(rows,indent=2))
