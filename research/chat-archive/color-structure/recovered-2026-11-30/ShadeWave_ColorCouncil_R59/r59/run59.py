import sys,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/r57')
import run as r
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter as gf, grey_closing
from PIL import Image
out=Path(__file__).parent
name=sys.argv[1]
origsolve=r.solve

def solve(x,m,F,a,g,H,mode,k,width):
    y,q=origsolve(x,m,F,a,g,H,mode,k,width)
    # Closed low-membership islands inside the selected region, not all dark pixels.
    core=m>.35
    holes=binary_fill_holes(core)&~core
    holegate=1-gf(holes.astype(np.float32),1.5)
    L=r.lab(x,r.N)[...,0]
    dark=np.maximum(grey_closing(L,size=(15,15))-L,0)
    texturegate=1-r.smooth((dark-.015)/.065)
    if k==3:
        def render(v):return np.concatenate([r.render(v[i:i+96]) for i in range(0,len(v),96)])
        hp=render(H); yp=render(y)
        crop=json.loads(Path('/mnt/data/r57',name+'.json').read_text())['crop']
        rows={}
        for tag,gate in [('Y',np.ones_like(q)),('Z_holes',holegate),('AA_texture',texturegate),('AB_both',holegate*texturegate)]:
            v=H+(y-H)*gate[...,None];p=render(v); diff=np.max(abs(p.astype(np.int16)-hp.astype(np.int16)),axis=-1)
            Image.fromarray(p).save(out/f'{name}_{tag}.png',icc_profile=r.icc)
            Image.fromarray(p).crop(tuple(crop)).save(out/f'{name}_{tag}_crop.png',icc_profile=r.icc)
            rows[tag]={'gt10':int((diff>10).sum()),'changed':int((diff>0).sum())}
            if name=='IMGP2166':
                cx,cy=crop[:2]; rows[tag]['spot_rgb']=p[cy+237:cy+242,cx+298:cx+303].mean((0,1)).tolist()
        for tag,v in [('holes',holes),('texture',1-texturegate)]:Image.fromarray(np.uint8(v*255)).save(out/f'{name}_{tag}.png')
        rows['hole_pixels']=int(holes.sum()); rows['H_mismatch']=int(np.any(hp!=np.asarray(Image.open('/mnt/data/r57/'+name+'_H.png').convert('RGB')),axis=-1).sum()); rows['Y_mismatch']=int(np.any(yp!=np.asarray(Image.open('/mnt/data/r57/'+name+'_Y.png').convert('RGB')),axis=-1).sum())
        (out/f'{name}_comparison.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
    return H+(y-H)*(holegate*texturegate)[...,None],q
r.solve=solve;r.out=out
r.real(name,{'_IMG2338':(316,194),'IMGP2139':(367,261),'IMGP2166':(353,200)}[name])
