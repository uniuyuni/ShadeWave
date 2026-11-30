"""Private JPEG benchmark P1: joint brightness/chroma displacement. Requires P0 script alongside."""
import sys,json
import numpy as np,cv2
from PIL import Image,ImageCms
from io import BytesIO
from acm_mixed_real_benchmark import lab,rgb,blur,smooth,rms

def main(path,width=1024):
 im=Image.open(path);p=ImageCms.ImageCmsProfile(BytesIO(im.info['icc_profile']));assert 'sRGB' in ImageCms.getProfileDescription(p)
 x=np.asarray(im.convert('RGB'),np.float32)/255;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);x=cv2.resize(x,(width,round(x.shape[0]*width/x.shape[1])),interpolation=cv2.INTER_AREA);q=lab(x);L,a,b=q.transpose(2,0,1);C=np.hypot(a,b);unit=q[:,:,1:]/np.maximum(C[:,:,None],1e-8);hue=np.degrees(np.arctan2(b,a))%360
 gate=smooth((C-.006)/.04);v=np.stack([np.exp(-.5*((hue-c+180)%360-180)**2/23**2)*gate for c in [28,58,105,140,195,265,300,340]],axis=-1);base=v[:,:,2]/(v.sum(2)+.06+1-gate)
 yy,xx=np.mgrid[0:L.shape[0],0:L.shape[1]].astype(np.float32);xx/=L.shape[1]-1;yy/=L.shape[0]-1
 local=smooth((xx-.33)/.065)*smooth((yy-.22)/.10);core=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67);boundary=((yy>.46)&(yy<.84)&(np.abs(xx-(.55-.30*(yy-.46)))<.065))|((xx>.50)&(xx<.64)&(yy>.77)&(yy<.91))
 scale=width/1024; field=blur(base*L*(1-L),12*scale)*local;field/=field[core].mean()
 def valid(z):return np.all((z>=-2e-7)&(z<=1+2e-7),axis=2)
 def make(l,c):return np.concatenate((l[:,:,None],unit*c[:,:,None]),2)
 def cap(l):
  lo=np.zeros_like(L);hi=np.full_like(L,.5)
  for _ in range(16):
   m=(lo+hi)/2;ok=valid(rgb(make(l,m)));lo=np.where(ok,m,lo);hi=np.where(ok,hi,m)
  return lo
 def max_l(c):
  # For this positive brightness edit, seek upper feasible point starting from original L.
  lo=L.copy();hi=np.ones_like(L)
  for _ in range(16):
   m=(lo+hi)/2;ok=valid(rgb(make(m,c)));lo=np.where(ok,m,lo);hi=np.where(ok,hi,m)
  return lo
 def smin(a,b,k):return np.maximum(0,np.minimum(a,b)-np.maximum(k-np.abs(a-b),0)**2/(4*max(k,1e-8)))
 def envelope(z,r):
  n=max(1,round(r*scale));return np.maximum(z,blur(cv2.dilate(z,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1))),max(.5,n/2)))
 rows=[]; outs={}
 for target in [.025,.05,.075]:
  d=field*target; l=np.minimum(L+d,1);required=np.maximum(0,C-cap(l));required=np.where(d>1e-7,required,0)
  for mode in ['fixed-L','spread-8','spread-16','joint-25','joint-50','joint-75','fixed-L-matched','rgb-shoulder']:
   if mode=='fixed-L': out=make(l,np.maximum(C-required,0))
   elif mode=='fixed-L-matched':
    # Diagnostic only: match both core and boundary mean L of preceding joint-75.
    # ROI-dependent adjustment must not be used as an automatic production method.
    want=rows[-1]['boundary_L']; weight=blur(boundary.astype(np.float32),20*scale);lo=0.;hi=1.
    for _ in range(18):
     t=(lo+hi)/2;dd=d*(1-t*weight);dd*=target/dd[core].mean()
     if dd[boundary].mean()>want:lo=t
     else:hi=t
    dd=d*(1-(lo+hi)/2*weight);dd*=target/dd[core].mean();ll=np.minimum(L+dd,1);out=make(ll,np.minimum(C,cap(ll)))
   elif mode.startswith('spread'):out=make(l,np.maximum(C-envelope(required,int(mode.split('-')[1])),0))
   elif mode.startswith('joint'):
    frac=int(mode.split('-')[1])/100
    # Allocate some gamut correction to L rather than C. Spread the correction field, not image pixels.
    c=np.maximum(C-envelope(required*(1-frac),8),0)
    room=np.maximum(max_l(c)-L,0); loss=np.maximum(d-room,0); loss=envelope(loss,8)
    # Preserve core mean edit by iterating only where necessary; measured target may fall short.
    dl=np.maximum(d-loss,0);out=make(L+dl,c)
    # Safety correction for numerical/non-star-shaped boundary cases, measured separately.
    c2=np.minimum(c,cap(L+dl));out=make(L+dl,c2)
   else:
    # Smooth, bounded per-channel shoulder in linear RGB; same requested OKLab brightness field.
    desired=rgb(make(l,C));dr=np.maximum(desired-x,0);head=np.maximum(1-x,0)
    # Soft saturation has zero derivative at the upper bound, but may suppress brightness.
    def render(g):return lab(x+head*(-np.expm1(-g*dr/np.maximum(head,1e-8))))
    lo=0.;hi=16.
    for _ in range(15):
     mid=(lo+hi)/2;o=render(mid)
     if (o[:,:,0]-L)[core].mean()<target:lo=mid
     else:hi=mid
    out=render((lo+hi)/2)
   # Restore exact untouched pixels. No final RGB clipping in measurement.
   out=np.where((local>0)[:,:,None],out,q);z=rgb(out);delta=out-q;hp=delta-blur(delta,3*scale);closs=C-np.hypot(out[:,:,1],out[:,:,2]);
   rows.append(dict(target=target,mode=mode,core_L=float(delta[:,:,0][core].mean()),boundary_L=float(delta[:,:,0][boundary].mean()),L_HF=rms(hp[:,:,0][boundary]),ab_HF=rms(hp[:,:,1:][boundary]),core_C_loss=float(closs[core].mean()),boundary_C_loss=float(closs[boundary].mean()),gamut_violation_pct=float(100*np.mean(np.any((z< -2e-6)|(z>1+2e-6),axis=2))),max_violation=float(max(0,-z.min(),z.max()-1))))
 return {'width':width,'rows':rows}
if __name__=='__main__':print(json.dumps(main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1024),indent=2))
