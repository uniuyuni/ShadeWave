import sys,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/r57')
import run as r
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter as gf, grey_closing, distance_transform_edt
from PIL import Image
out=Path(__file__).parent; name=sys.argv[1]; origsolve=r.solve
# ROI in 640px preview coordinates; diagnostics only, not used for correction.
rois={'IMGP2139':{'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]},'IMGP2166':{},'_IMG2338':{}}[name]
def solve(x,m,F,a,g,H,mode,k,width):
 y,q=origsolve(x,m,F,a,g,H,mode,k,width)
 core=m>.35; holes=binary_fill_holes(core)&~core; hg=1-gf(holes.astype(np.float32),1.5)
 L=r.lab(x,r.N)[...,0]; dark=np.maximum(grey_closing(L,size=(15,15))-L,0); tg=1-r.smooth((dark-.015)/.065)
 ab=hg*tg
 # Core proximity and actual local foreground/background evidence, not hue-specific exclusion.
 dist=distance_transform_edt(~(m>.8)); near=1-r.smooth(dist/32)
 f=gf(r.smooth((m-.72)/.23),12); b=gf(r.smooth((.18-m)/.15),12)
 local=r.smooth(f/.15)*r.smooth(b/.15)
 if k==3:
  render=lambda v:np.concatenate([r.render(v[i:i+96]) for i in range(0,len(v),96)])
  hp=render(H); xp=render(x); crop=json.loads(Path('/mnt/data/r57',name+'.json').read_text())['crop']; rows={}
  for tag,gate in [('AB',ab),('AC_near',ab*near),('AD_local',ab*local),('AE_both',ab*near*local)]:
   p=render(H+(y-H)*gate[...,None]); diff=np.max(abs(p.astype(np.int16)-hp.astype(np.int16)),axis=-1)
   im=Image.fromarray(p); im.save(out/f'{name}_{tag}.png',icc_profile=r.icc); im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=r.icc)
   rows[tag]={'gt10':int((diff>10).sum()),'roi':{}}
   for n,(x0,y0,x1,y1) in rois.items():
    sl=np.s_[round(y0*x.shape[1]/640):round(y1*x.shape[1]/640),round(x0*x.shape[1]/640):round(x1*x.shape[1]/640)]
    rows[tag]['roi'][n]={'mask_mean':float(m[sl].mean()),'H_original_mean_abs_rgb':float(abs(hp[sl].astype(float)-xp[sl]).mean()),'additional_mean_abs_rgb':float(abs(p[sl].astype(float)-hp[sl]).mean())}
   if name=='IMGP2166':
    cx,cy=crop[:2]; rows[tag]['spot_rgb']=p[cy+237:cy+242,cx+298:cx+303].mean((0,1)).tolist()
  for tag,v in [('near',near),('local',local)]:Image.fromarray(np.uint8(v*255)).save(out/f'{name}_{tag}.png')
  (out/f'{name}_comparison.json').write_text(json.dumps(rows,indent=2)); print(rows,flush=True)
 return H+(y-H)*(ab*near*local)[...,None],q
r.solve=solve;r.out=out;r.real(name,{'_IMG2338':(316,194),'IMGP2139':(367,261),'IMGP2166':(353,200)}[name])
