"""Private JPEG benchmark. No photos embedded. Run: python acm_mixed_real_benchmark.py path.jpg"""
import sys,json,hashlib
import numpy as np, cv2
from PIL import Image, ImageCms
from io import BytesIO
from pathlib import Path

def smooth(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def blur(v,s):return cv2.GaussianBlur(v,(0,0),s,borderType=cv2.BORDER_REFLECT101)
def lab(rgb):
 m=np.array([[.4122214708,.5363325363,.0514459929],[.2119034982,.6806995451,.1073969566],[.0883024619,.2817188376,.6299787005]],np.float32)
 n=np.array([[.2104542553,.793617785,-.0040720468],[1.9779984951,-2.428592205,.4505937099],[.0259040371,.7827717662,-.808675766]],np.float32)
 return np.cbrt(rgb@m.T)@n.T
def rgb(q):
 m=np.array([[1,.3963377774,.2158037573],[1,-.1055613458,-.0638541728],[1,-.0894841775,-1.291485548]],np.float32)
 n=np.array([[4.0767416621,-3.3077115913,.2309699292],[-1.2684380046,2.6097574011,-.3413193965],[-.0041960863,-.7034186147,1.707614701]],np.float32)
 return ((q@m.T)**3)@n.T
def rms(x):return float(np.sqrt(np.mean(x*x)))
def main(path):
 im=Image.open(path);p=ImageCms.ImageCmsProfile(BytesIO(im.info['icc_profile']));assert 'sRGB' in ImageCms.getProfileDescription(p), 'Only embedded sRGB supported here'
 x=np.asarray(im.convert('RGB'),np.float32)/255; x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);x=cv2.resize(x,(1024,round(x.shape[0]*1024/x.shape[1])),interpolation=cv2.INTER_AREA);q=lab(x);L,a,b=q.transpose(2,0,1);C=np.hypot(a,b);hue=np.degrees(np.arctan2(b,a))%360
 gate=smooth((C-.006)/.04);v=np.stack([np.exp(-.5*((hue-c+180)%360-180)**2/23**2)*gate for c in [28,58,105,140,195,265,300,340]],axis=-1);base=v[:,:,2]/(v.sum(2)+.06+1-gate)
 # Approximate manually chosen broad region; not a ground truth foreground matte.
 yy,xx=np.mgrid[0:L.shape[0],0:L.shape[1]].astype(np.float32);xx/=L.shape[1]-1;yy/=L.shape[0]-1
 local=smooth((xx-.33)/.065)*smooth((yy-.22)/.10)
 core=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67)
 # Left soft boundary of leaf, selected by visual location, independent of method.
 boundary=(yy>.46)&(yy<.84)&(np.abs(xx-(.55-.30*(yy-.46)))<.065)
 # secondary region: lower boundary over gravel
 lower=(xx>.50)&(xx<.64)&(yy>.77)&(yy<.91)
 boundary|=lower
 # generic HLS hue mask, identical 15/25deg gates to lab; brightness edit kept same for fair isolated comparison
 s=np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055); hsv=cv2.cvtColor(s.astype(np.float32),cv2.COLOR_RGB2HLS);H,HL,S=hsv.transpose(2,0,1)
 hls=(1-smooth((np.abs((H-60+180)%360-180)-15)/25))*smooth(S/.15)
 def render(delta,spread=0,knee=0):
  target=q.copy();target[:,:,0]+=delta
  # Same fixed-L chroma compression for all modes. SDR test only.
  raw=rgb(target);bad=np.any((raw< -1e-6)|(raw>1+1e-6),axis=2)
  idx=np.where(bad); t=target[idx].copy();t[:,0]=np.clip(t[:,0],0,1);lo=np.zeros(len(t),np.float32);hi=np.ones_like(lo)
  for _ in range(14):
   mid=(lo+hi)/2;z=t.copy();z[:,1:]*=mid[:,None];r=rgb(z);ok=np.all((r>=-1e-7)&(r<=1+1e-7),axis=1);lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
  if knee:
   # Smooth max of zero and the required chroma reduction; width vanishes with edit.
   idx2=np.where(delta>1e-7); z=target[idx2].copy(); z[:,0]=np.clip(z[:,0],0,1); c=np.hypot(z[:,1],z[:,2]); unit=z[:,1:]/np.maximum(c[:,None],1e-9); low=np.zeros_like(c);high=np.full_like(c,.6)
   for _ in range(15):
    mid=(low+high)/2; zz=z.copy();zz[:,1:]=unit*mid[:,None];rr=rgb(zz);ok=np.all((rr>=-1e-7)&(rr<=1+1e-7),axis=1);low=np.where(ok,mid,low);high=np.where(ok,high,mid)
   gap=c-low; k=np.minimum(knee,delta[idx2]*.5);red=np.maximum(gap,0)+np.maximum(k-np.abs(gap),0)**2/(4*np.maximum(k,1e-9));z[:,1:]=unit*np.maximum(c-red,0)[:,None];target[idx2]=z
  elif spread:
   reduction=np.zeros_like(L);reduction[idx]=1-lo;env=blur(cv2.dilate(reduction,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*spread+1,2*spread+1))),spread/2);reduction=np.maximum(reduction,env);target[:,:,1:]*=(1-reduction[:,:,None]);target[:,:,0]=np.clip(target[:,:,0],0,1)
  else:
   t[:,1:]*=lo[:,None];target[idx]=t
  return target,bad
 rows=[]
 for target in [.025,.05,.075]:
  for name,mask,sigma in [('HLS-mask',hls,0),('OKLab-base',base,0),('delta-s4',base,4),('delta-s12',base,12),('delta-s24',base,24),('delta-s12-spread',base,12),('headroom-s12',base,12),('delta-s12-knee',base,12)]:
   # First order brightness edit field, normalized to same core delta.
   field=mask*L*(1-L)
   if sigma:field=blur(field,sigma)
   field=field*local;delta=field*(target/field[core].mean());
   if name=='headroom-s12':
    # Convex interpolation toward linear white. No per-pixel gamut clipping.
    w=field/field[core].mean();lo=0.;hi=1.
    for _ in range(18):
     mid=(lo+hi)/2;t=np.clip(w*mid,0,1);z=lab(x[core]+t[core,None]*(1-x[core]));
     if (z[:,0]-L[core]).mean()<target:lo=mid
     else:hi=mid
    t=np.clip(w*((lo+hi)/2),0,1);out=lab(x+t[:,:,None]*(1-x));bad=np.zeros_like(L,dtype=bool)
   else:out,bad=render(delta,spread=8 if name=='delta-s12-spread' else 0,knee=.025 if name=='delta-s12-knee' else 0)
   d=out-q;hp=d-blur(d,3);lp=blur(d,3);lap=cv2.Laplacian(lp,cv2.CV_32F)
   rows.append(dict(target=target,mode=name,core_L=float(d[:,:,0][core].mean()),boundary_HF=rms(hp[boundary]),boundary_L_HF=rms(hp[:,:,0][boundary]),boundary_chroma_HF=rms(hp[:,:,1:][boundary]),boundary_curvature=rms(lap[boundary]),core_chroma_loss=float((C-np.hypot(out[:,:,1],out[:,:,2]))[core].mean()),boundary_chroma_loss=float((C-np.hypot(out[:,:,1],out[:,:,2]))[boundary].mean()),boundary_mean_L=float(d[:,:,0][boundary].mean()),boundary_gamut=float(bad[boundary].mean()),core_gamut=float(bad[core].mean())))
 return dict(file=Path(path).name,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),size=list(L.shape[::-1]),profile='embedded sRGB',core_pixels=int(core.sum()),boundary_pixels=int(boundary.sum()),rows=rows)
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
