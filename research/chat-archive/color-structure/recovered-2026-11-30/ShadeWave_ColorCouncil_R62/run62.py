import sys,json,io
from pathlib import Path
sys.path.insert(0,'/mnt/data/r57')
import run as r
import numpy as np
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt,binary_fill_holes,grey_closing
from PIL import Image,ImageCms
from skimage.transform import resize
out=Path(__file__).parent; name=sys.argv[1]; old=name=='yellow'
if old:
 im=Image.open('/mnt/data/_DSF9281(1).jpg');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB');v=np.asarray(im,np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
else:x=np.load('/mnt/data/r62/'+name+'.npy')
h,w=x.shape[:2];low=r.lch(resize(x,(214,320,3),anti_aliasing=True,preserve_range=True))
if old:_,s=r.seed(low,271,117);aa,_=r.seed(low,265,143)
else:
 sx,sy={'IMGP1241':(350,90),'IMGP1239':(220,332),'IMGP1322':(340,245),'IMGP1508':(220,180),'IMGP1620':(333,238)}[name];aa,s=r.seed(low,round(sx/640*320),round(sy/640*w/h*214))
m=np.empty((h,w),np.float32);d=np.empty_like(x)
for i in range(0,h,96):
 sl=slice(i,min(i+96,h));p=x[sl];l=r.lch(p);z=r.coordinates(l,aa,s);m[sl]=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*r.smooth((l[...,1]-.005)/.025);d[sl]=r.edit(p,'L+')
Y=x@r.W;g4=np.hypot(*np.gradient(gf(Y,4)));g24=np.hypot(*np.gradient(gf(Y,24)));radius=gf(np.clip(72/(np.maximum(g4/(g24+1e-5),1)**1.5),5,72),4)
def base(weight):
 t=x+3*weight[...,None]*d;y=t@r.W;white=y>=1
 if not white.any():return t
 dist=distance_transform_edt(~white);P=np.minimum(y,1);mu=lambda v:gf(v,12);mY=mu(Y);mP=mu(P);slope=np.maximum(0,(mu(Y*P)-mY*mP)/(mu(Y*Y)-mY*mY+.0004));pred=mu(slope)*Y+mu(mP-slope*mY);near=(1-r.smooth(dist/np.maximum(radius,1)))*r.smooth(weight/.35);extra=(.65*np.maximum(1-y,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white);return t+extra[...,None]
render=lambda v:np.concatenate([r.render(v[i:i+96]) for i in range(0,h,96)])

try:F,a,g=r.endpoints(x,m,48)
except ValueError:F=x;a=m;g=np.zeros_like(m)
dist=distance_transform_edt(~(m>.8));q=g*r.smooth((.85-m)/.35)*r.smooth(m/.04)*(1-r.smooth(dist/128));core=m>.35;hg=1-gf((binary_fill_holes(core)&~core).astype(np.float32),1.5);L=r.lab(x,r.N)[...,0];tg=1-r.smooth((np.maximum(grey_closing(L,size=(15,15))-L,0)-.015)/.065);near=1-r.smooth(dist/32);f=gf(r.smooth((m-.72)/.23),12);b=gf(r.smooth((.18-m)/.15),12);local=r.smooth(f/.15)*r.smooth(b/.15);ag=m*r.smooth(m/.65)
H=base(m);G=base(ag);D=a[...,None]*r.displacement(F,'L+',3);xp=render(x);gp=render(G);crop=(900,100,1700,700) if old else (max(0,min(w-640,round(sx*w/640)-320)),max(0,min(h-480,round(sy*w/640)-240)),max(0,min(w-640,round(sx*w/640)-320))+640,max(0,min(h-480,round(sy*w/640)-240))+480);rows={};rois={'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]} if name=='IMGP2139' else {}
for tag,gate in [('H',None),('AG',0),('AH_local',q*hg*tg*local),('AI_near',q*hg*tg*near*local),('AJ_broad',q*hg*tg*near)]:
 v=H if gate is None else G if isinstance(gate,int) else G+gate[...,None]*(D-(G-x));p=render(v);im=Image.fromarray(p);im.save(out/f'{name}_{tag}.png',icc_profile=r.icc);im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=r.icc);diff=np.max(abs(p.astype(np.int16)-gp.astype(np.int16)),axis=-1);row={'vs_AG_gt10':int((diff>10).sum()),'white':int(np.all(p==255,axis=-1).sum()),'roi':{}}
 for n,(x0,y0,x1,y1) in rois.items():
  sl=np.s_[round(y0*w/640):round(y1*w/640),round(x0*w/640):round(x1*w/640)];row['roi'][n]=float(abs(p[sl].astype(float)-xp[sl]).mean())
 if name=='IMGP2166':cx,cy=crop[:2];row['spot_rgb']=p[cy+237:cy+242,cx+298:cx+303].mean((0,1)).tolist()
 if old:
  ref=np.asarray(Image.open('/mnt/data/r53/T_wide.png').convert('RGB'));row['vs_T_crop_mae']=float(abs(p[crop[1]:crop[3],crop[0]:crop[2]].astype(float)-ref[crop[1]:crop[3],crop[0]:crop[2]]).mean())
 rows[tag]=row
 if tag=='AH_local': Image.fromarray(np.uint8(np.clip(m,0,1)*255)).save(out/f'{name}_mask.png')
print(name,rows,flush=True);(out/f'{name}.json').write_text(json.dumps(rows,indent=2))
