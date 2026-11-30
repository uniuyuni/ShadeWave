"""Color Harmony §8–9 P0: one-sided chromatic separation, JPEG SDR only.
No semantic segmentation, no spatial reconstruction, no change to target color.
"""
import sys,json,io
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageCms
from gamut_reference import lab,rgb,N

def smooth(t):
    t=np.clip(t,0,1);return t*t*(3-2*t)
def enc(x):return np.round(np.clip(np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055),0,1)*255).astype(np.uint8)
def decode(x):
    x=x.astype(np.float64)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def edit(x,strength=1.):
    q=lab(x,N);L,a,b=q.transpose(2,0,1);C=np.hypot(a,b);h=np.arctan2(b,a);H,W=L.shape;yy,xx=np.mgrid[:H,:W];xx=xx/(W-1);yy=yy/(H-1)
    core=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67)
    anchor=np.median(q[core],axis=0);hy=np.arctan2(anchor[2],anchor[1]);rel=(h-hy+np.pi)%(2*np.pi)-np.pi
    # Existing green evaluation rectangles, not a recovered semantic mask.
    green=np.zeros_like(core)
    for l,r,t,bt in [(.37,.44,.64,.72),(.39,.46,.54,.61),(.40,.46,.61,.66),(.43,.49,.48,.54),(.36,.43,.48,.54),(.08,.22,.64,.75)]:green|=(xx>l)&(xx<r)&(yy>t)&(yy<bt)
    # Sample only the green-side neighbors, and exclude near neutral/high chroma.
    samples=green&(rel>np.deg2rad(3))&(rel<np.deg2rad(65))&(C>.025)&(C<.12)
    g=q[samples];mu=np.median(g,axis=0);cov=np.cov(g.T)+np.diag([.025,.008,.008])**2
    dif=q-mu;d2=np.einsum('...i,ij,...j->...',dif,np.linalg.inv(cov),dif)
    affinity=np.exp(-.5*d2/2.25)
    # A fixed target and one-sided hue separation (no correction if same hue or other side).
    gate=smooth(rel/np.deg2rad(8))*smooth((np.deg2rad(85)-rel)/np.deg2rad(20))
    protect=smooth((C-.012)/.02)*smooth((.135-C)/.025)
    target=(xx>.36)&(yy>.28)&(C>.135)&(abs(rel)<np.deg2rad(15))
    dist=cv2.distanceTransform((~target).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    context=np.exp(-.5*(dist/(.19*W))**2)
    w=affinity*gate*protect*context;w[core]=0
    theta=np.deg2rad(30)*strength*w
    flat=q.reshape(-1,3);sel=np.flatnonzero(theta.ravel()>1e-8);qq=flat[sel];t=theta.ravel()[sel];out=x.copy().reshape(-1,3)
    def rotation(s):
        th=s*t;co=np.cos(th);si=np.sin(th);return np.column_stack([qq[:,0],co*qq[:,1]-si*qq[:,2],si*qq[:,1]+co*qq[:,2]])
    def valid(z):return np.all((z>=-1e-12)&(z<=1+1e-12),axis=1)
    # Conservative sampled connected rotation: first failed interval, then bisection.
    # Finite sampling, not a continuous mathematical guarantee.
    lo=np.zeros(len(sel));hi=np.ones(len(sel));live=np.ones(len(sel),bool)
    for s in np.linspace(.125,1,8):
        ok=valid(rgb(rotation(s),N));bad=live&~ok;hi[bad]=s;live&=ok;lo[live]=s
    for _ in range(18):
        mid=(lo+hi)/2;ok=valid(rgb(rotation(mid),N));lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    out[sel]=rgb(rotation(lo),N);out=out.reshape(x.shape);r=lab(out,N)
    ang=np.degrees(np.arctan2(np.sin(np.arctan2(r[...,2],r[...,1])-h),np.cos(np.arctan2(r[...,2],r[...,1])-h)))
    delta=r-q;gdist0=np.linalg.norm(q[samples,1:]-anchor[1:],axis=-1);gdist1=np.linalg.norm(r[samples,1:]-anchor[1:],axis=-1)
    metrics={'size':[W,H],'strength':strength,'target_anchor':anchor.tolist(),'green_anchor':mu.tolist(),'green_samples':int(samples.sum()),'active_pixels':int((w>.01).sum()),'strong_pixels':int((w>.2).sum()),'mean_green_hue_shift_deg':float(ang[samples].mean()),'max_hue_shift_deg':float(ang.max()),'mean_green_ab_distance_before':float(gdist0.mean()),'mean_green_ab_distance_after':float(gdist1.mean()),'target_max_rgb_delta':float(np.max(abs(out[core]-x[core]))),'max_abs_L_delta':float(abs(delta[...,0]).max()),'max_abs_C_delta':float(abs(np.hypot(r[...,1],r[...,2])-C).max()),'gamut_excursion':float(max(0,-out.min(),out.max()-1)),'limited_count':int((lo<.99999).sum()),'changed_pixels_8bit':int(np.any(enc(out)!=enc(x),axis=-1).sum())}
    return out,w,metrics
if __name__=='__main__':
    p=Path(sys.argv[1]);o=Path(sys.argv[2]);o.mkdir(exist_ok=True);im=Image.open(p);profile=im.info.get('icc_profile');srgb=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'));im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(profile)),srgb,outputMode='RGB') if profile else im.convert('RGB');x=decode(np.asarray(im));y,w,m=edit(x);icc=srgb.tobytes();
    for name,z in [('A_original',x),('B_separation',y)]:
        out=Image.fromarray(enc(z));out.save(o/(name+'.png'),icc_profile=icc);W,H=out.size;out.crop((int(.08*W),int(.40*H),int(.70*W),int(.88*H))).save(o/(name+'_crop.png'),icc_profile=icc)
    (o/'metrics.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))
