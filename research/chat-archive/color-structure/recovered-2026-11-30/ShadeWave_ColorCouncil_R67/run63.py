import sys,io,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageCms
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt,binary_fill_holes,grey_closing
from skimage.transform import resize
out=Path(__file__).parent; root=out.parent;sys.path.insert(0,str(out/'deps'))
from gamut_reference import lab,rgb,N
from selection import seed,coordinates,smooth
from experiment import endpoints,render,W
cv2.setNumThreads(1)
files={**{n:(root/'r56'/f'{n}.jpg',s) for n,s in {'_IMG2338':(316,194),'IMGP2139':(367,261),'IMGP2166':(353,200)}.items()},**{n:(root/'r62'/f'{n}.jpg',s) for n,s in {'IMGP1241':(350,90),'IMGP1239':(220,332),'IMGP1322':(340,245),'IMGP1508':(220,180),'IMGP1620':(333,238)}.items()},'yellow':(root/'_DSF9281(1).jpg',None),'red':(root/'IMGP1299.JPG',None),'glass':(root/'_DSF9353(1).JPG',None)}
icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
def lch(q):return np.stack((q[...,0],np.hypot(q[...,1],q[...,2]),np.degrees(np.arctan2(q[...,2],q[...,1]))%360),-1)
def run(name):
 path,spot=files[name];im=Image.open(path);im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB') if im.info.get('icc_profile') else im.convert('RGB');v=np.asarray(im,np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32);h,w=x.shape[:2]
 low=lch(lab(resize(x,(214,320,3),anti_aliasing=True,preserve_range=True),N));
 if name=='yellow':_,s=seed(low,271,117);a,_=seed(low,265,143);crop=(900,100,1700,700)
 else:
  if spot is None: fx,fy={'red':(.51,.45),'glass':(.69,.42)}[name];spot=(fx*640,fy*h/w*640)
  sx,sy=spot;a,s=seed(low,round(sx/640*320),round(sy/640*w/h*214));cx=int(np.clip(sx*w/640-320,0,w-640));cy=int(np.clip(sy*w/640-240,0,h-480));crop=(cx,cy,cx+640,cy+480)
 if not np.isfinite(s).all():s=np.array([.06,.035,12])
 q=lab(x,N).astype(np.float32);d=(rgb(q+np.array([.08,0,0],np.float32),N)-x).astype(np.float32)
 def mask(z):
  p=lch(z);c=coordinates(p,a,s);return (np.exp(-.5*(c[...,1]**2+c[...,2]**2))*smooth((p[...,1]-.005)/.025)).astype(np.float32)
 m=mask(q);guide=cv2.bilateralFilter(q,9,.035,2.5);ms=mask(guide)
 y=(x@W).astype(np.float32);g4=np.hypot(*np.gradient(gf(y,4)));g24=np.hypot(*np.gradient(gf(y,24)));radius=gf(np.clip(72/(np.maximum(g4/(g24+1e-5),1)**1.5),5,72),4)
 def base(weight):
  t=x+3*weight[...,None]*d;yy=(t@W).astype(np.float32);white=yy>=1
  if not white.any():return t
  dist=distance_transform_edt(~white);P=np.minimum(yy,1);mu=lambda v:gf(v,12);mY=mu(y);mP=mu(P);slope=np.maximum(0,(mu(y*P)-mY*mP)/(mu(y*y)-mY*mY+.0004));pred=mu(slope)*y+mu(mP-slope*mY);near=(1-smooth(dist/np.maximum(radius,1)))*smooth(weight/.35);extra=(.65*np.maximum(1-yy,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white);return (t+extra[...,None]).astype(np.float32)
 def integrate(mm):
  G=base(mm*smooth(mm/.65));dist=distance_transform_edt(~(mm>.8))
  try:F,alpha,g=endpoints(x,mm,48)
  except ValueError:return G,False
  gate=g*smooth((.85-mm)/.35)*smooth(mm/.04)*(1-smooth(dist/128));core=mm>.35;hg=1-gf((binary_fill_holes(core)&~core).astype(np.float32),1.5);L=q[...,0];tg=1-smooth((np.maximum(grey_closing(L,size=(15,15))-L,0)-.015)/.065);f=gf(smooth((mm-.72)/.23),12);b=gf(smooth((.18-mm)/.15),12);local=smooth(f/.15)*smooth(b/.15);D=alpha[...,None]*3*(rgb(lab(F,N)+np.array([.08,0,0]),N)-F);return (G+(gate*hg*tg*local)[...,None]*(D-(G-x))).astype(np.float32),True
 ah,ok=integrate(m);ak,ok2=integrate(ms)
 # AL: source-guided correction field, not the original image. Continuous gate from local source variance.
 var=np.maximum(gf(np.sum(q*q,axis=-1),2)-np.sum(gf(q,(2,2,0))**2,axis=-1),0);g=1-smooth((np.sqrt(var)-.012)/.038)
 D=ak-x;num=D.copy();den=np.ones((h,w),np.float32)
 for r0 in [1,2,4]:
  for dy,dx in [(0,r0),(0,-r0),(r0,0),(-r0,0),(r0,r0),(-r0,r0),(r0,-r0),(-r0,-r0)]:
   p=np.roll(guide,(dy,dx),(0,1));wt=np.exp(-np.sum((p-guide)**2,axis=-1)/(2*.025**2)-(dx*dx+dy*dy)/(2*3**2)).astype(np.float32)
   if dy>0:wt[:dy]=0
   elif dy<0:wt[dy:]=0
   if dx>0:wt[:,:dx]=0
   elif dx<0:wt[:,dx:]=0
   num+=wt[...,None]*np.roll(D,(dy,dx),(0,1));den+=wt
 al=ak+g[...,None]*(num/den[...,None]-D)
 def r(v):return np.concatenate([render(v[i:i+96]) for i in range(0,h,96)])
 px=r(x);results={};ref=r(ah)
 for tag,v in [('AH_replay',ah),('AK',ak),('AL',al)]:
  p=r(v);im=Image.fromarray(p);im.save(out/f'{name}_{tag}.png',icc_profile=icc);im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=icc)
  delta=v-x;hf=delta-gf(delta,(2,2,0));row={'correction_hf':float(np.sqrt(np.mean(hf**2))),'mean_edit':float(abs(v-x).mean()),'vs_AH_mae8':float(abs(p.astype(np.int16)-ref.astype(np.int16)).mean()),'white':int(np.all(p==255,-1).sum())}
  if name=='IMGP1241':
   sl=np.s_[int(.03*h):int(.30*h),int(.28*w):int(.75*w)];z=p[sl].astype(np.float32)/255;row['sky_hf_display']=float(np.sqrt(np.mean((z-gf(z,(2,2,0)))**2)));row['sky_correction_hf']=float(np.sqrt(np.mean(hf[sl]**2)))
  if name=='IMGP2139':
   for n,(x0,y0,x1,y1) in {'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]}.items():
    sl=np.s_[round(y0*w/640):round(y1*w/640),round(x0*w/640):round(x1*w/640)];row[n]=float(abs(p[sl].astype(np.int16)-px[sl].astype(np.int16)).mean())
  if name=='yellow':
   t=np.asarray(Image.open(root/'r53/T_wide.png').convert('RGB'));sl=np.s_[crop[1]:crop[3],crop[0]:crop[2]];row['vs_T_crop']=float(abs(p[sl].astype(np.int16)-t[sl].astype(np.int16)).mean())
  results[tag]=row
 Image.fromarray(px).crop(crop).save(out/f'{name}_original_crop.png',icc_profile=icc)
 (out/f'{name}.json').write_text(json.dumps({'shape':[h,w],'spot':spot,'anchor':a.tolist(),'scale':s.tolist(),'endpoint_success':[ok,ok2],'crop':crop,'results':results},indent=2));print(name,results,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:] or files:run(n)
