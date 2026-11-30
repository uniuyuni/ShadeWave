import json,sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageCms
from acm_mixture_candidate import *

def load(path,width):
 im=Image.open(path);icc=im.info.get('icc_profile');
 if icc:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(__import__('io').BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB')
 else:im=im.convert('RGB')
 x=lin(np.asarray(im,np.float32)/255);return cv2.resize(x,(width,round(x.shape[0]*width/x.shape[1])),interpolation=cv2.INTER_AREA)
def real(path,width=1024):
 x=load(path,width);h,w=x.shape[:2];yy,xx=np.mgrid[:h,:w].astype(np.float32);xx/=w-1;yy/=h-1
 # Same broad mask and core as P0/P1; not a precise matte or automatically recovered layers.
 M=smooth((xx-.33)/.065)*smooth((yy-.22)/.10);core=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67);boundary=((yy>.46)&(yy<.84)&(np.abs(xx-(.55-.30*(yy-.46)))<.065))|((xx>.50)&(xx<.64)&(yy>.77)&(yy<.91));F=np.median(x[core],axis=0);q=lab(x);C=np.hypot(q[...,1],q[...,2]);score=yellow_score(x);s=width/1024
 # Existing color selection on low-pass linear observation; scale selected as P1 comparison, not optical PSF estimate.
 prior=np.clip(yellow_score(blur(x,12*s))/max(float(yellow_score(F)),1e-6),0,1).astype(np.float32)
 # direct baseline, fixed-L chroma compression
 def base(d):
  a=q.copy();a[...,0]+=d;lo=np.zeros((h,w));hi=np.ones((h,w));
  for _ in range(19):
   v=(lo+hi)/2;t=a.copy();t[...,1:]*=v[...,None];z=rgb(t);ok=np.all((z>=0)&(z<=1),-1);lo=np.where(ok,v,lo);hi=np.where(ok,hi,v)
  a[...,1:]*=lo[...,None];return np.where((M>0)[...,None],rgb(a),x)
 rows=[];renders={}
 def measure(z,mode,target,info):
  dq=lab(z)-q;hp=dq-blur(dq,3*s);return dict(mode=mode,target=target,core_L=float(dq[...,0][core].mean()),boundary_L=float(dq[...,0][boundary].mean()),L_HF=float(np.sqrt(np.mean(hp[...,0][boundary]**2))),ab_HF=float(np.sqrt(np.mean(hp[...,1:][boundary]**2))),core_C_loss=float((C-np.hypot((q+dq)[...,1],(q+dq)[...,2]))[core].mean()),boundary_C_loss=float((C-np.hypot((q+dq)[...,1],(q+dq)[...,2]))[boundary].mean()),gamut_max=float(max(0,-z.min(),z.max()-1)),outside_mask_max=float(np.max(np.abs(z[M==0]-x[M==0]))),**info)
 for target in [.025,.05,.075]:
  D=endpoint_edit(F,target);z,a,info=apply(x,M,F,D,prior,length=3*s,iterations=500);r=measure(z,'mixture_constrained',target,info);rows.append(r)
  field=score*M*q[...,0]*(1-q[...,0]);field*=r['core_L']/field[core].mean();z0=base(field);rows.append(measure(z0,'fixed_L_core_matched',target,{}));
  if target==.075:renders={'baseline':z0,'candidate':z,'original':x}
 return rows,renders

def synthetic():
 from scipy.special import ndtr
 rng=np.random.default_rng(732);h,w=80,128;y,x=np.mgrid[:h,:w];F=lin(np.array([.72,.64,.18]));D=endpoint_edit(F,.075);rows=[]
 for name,B0 in [('blue',[.27,.45,.74]),('ochre',[.70,.58,.25]),('near',[.71,.63,.19])]:
  for shape in ['curved','multiple']:
   a=ndtr((x-64-13*np.sin(y/19))/9)
   if shape=='multiple':a*=1-.65*np.exp(-((x-95)/8)**2)
   B=lin(np.array(B0))+ .02*np.sin(x[...,None]*.8+y[...,None]*.7+np.arange(3));I=a[...,None]*F+(1-a[...,None])*B;obs=np.clip(I+rng.normal(0,.002,I.shape),0,1).astype(np.float32);M=np.ones((h,w),np.float32);target=a[...,None]*D
   # nominal endpoint estimates from broad seed bands; foreground true for the oracle only
   fh=obs[:,-12:].mean((0,1));bh=obs[:,:12].mean((0,1));dh=endpoint_edit(fh,.075);v=fh-bh;proj=np.clip(np.sum((obs-bh)*v,-1)/max(np.dot(v,v),1e-9),0,1);sigma=3
   # compare plain category, smoothed category, estimated projection, known-alpha oracle
   p0=np.clip(yellow_score(obs)/max(float(yellow_score(fh)),1e-6),0,1)
   for mode,p,df in [('category',p0,dh),('smoothed_category',blur(p0,sigma),dh),('projection',blur(proj,sigma),dh),('oracle',a,D)]:
    z,_,info=apply(obs,M,fh,df,p,length=3,iterations=500);err=z-obs-target;rows.append(dict(background=name,shape=shape,mode=mode,rmse=float(np.sqrt(np.mean(err**2))),gradient_rmse=float(np.sqrt((np.mean(np.diff(err,axis=0)**2)+np.mean(np.diff(err,axis=1)**2))/2)),gamut_max=float(max(0,-z.min(),z.max()-1)),**info))
 # invariants including extended signed input and exact no-op
 I=np.array([[[-.1,.5,1.4]]],np.float32);m=np.ones((1,1),np.float32);o,_,_=apply(I,m,F,np.zeros(3),bounds=None);assert np.array_equal(I,o)
 o,_,_=apply(I,m,F,D,prior=m,bounds=None);assert o[0,0,2]>1
 return rows
if __name__=='__main__':
 p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True);rows,renders=real(p);r512,_=real(p,512);syn=synthetic();(out/'metrics.json').write_text(json.dumps({'real1024':rows,'real512':r512,'synthetic':syn},indent=2));icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
 for k,v in renders.items():Image.fromarray(np.round(np.clip(enc(v),0,1)*255).astype(np.uint8)).save(out/(k+'.jpg'),quality=95,subsampling=0,icc_profile=icc)
 print(json.dumps({'real1024':rows,'synthetic':syn},indent=2))
