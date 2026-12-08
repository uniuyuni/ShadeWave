from acm_candidate_test import *
from scipy.ndimage import gaussian_filter
import io
x=load('/mnt/data/_DSF9281.jpg',1024);h,w=x.shape[:2];y,t=np.mgrid[:h,:w].astype(np.float32);y/=h-1;t/=w-1
M=smooth((t-.33)/.065)*smooth((y-.22)/.10);core=(t>.78)&(t<.94)&(y>.45)&(y<.67);boundary=((y>.46)&(y<.84)&(np.abs(t-(.55-.30*(y-.46)))<.065))|((t>.50)&(t<.64)&(y>.77)&(y<.91));g1=(t>.37)&(t<.44)&(y>.64)&(y<.72);g2=(t>.39)&(t<.46)&(y>.54)&(y<.61);F=np.median(x[core],axis=0);B=np.median(x[g1|g2],axis=0);D=endpoint_edit(F,.075);q=lab(x);C=np.hypot(q[...,1],q[...,2]);xf=blur(x,12);Q=lab(xf);f=lab(F);b=lab(B)
# same blur and local mask; RGB projection follows the two-layer model with nominal B from an investigator-selected patch.
v=F-B;proj=np.clip(np.sum((xf-B)*v,axis=-1)/np.dot(v,v),0,1)
# perceptual chromatic projection, deliberately ignores brightness but not a physical alpha.
v2=f[1:]-b[1:];proj_ab=np.clip(np.sum((Q[...,1:]-b[1:])*v2,axis=-1)/np.dot(v2,v2),0,1)
old=np.clip(yellow_score(xf)/float(yellow_score(F)),0,1)
# constrain the nominal linear mixture estimate to category support, not pure semantic mask; candidate comparator.
priors={'previous':old,'linear_projection':proj,'chroma_projection':proj_ab,'linear_x_category':proj*old}
rows=[];icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes();out=Path('/mnt/data/acm_leakage');out.mkdir(exist_ok=True)
for k,p in priors.items():
 p=np.clip(p/max(float(np.mean(p[core])),1e-6),0,1).astype(np.float32) if k!='previous' else p.astype(np.float32)
 z,a,info=apply(x,M,F,D,p,length=3,iterations=500);dq=lab(z)-q;hp=dq-blur(dq,3);r=dict(mode=k,core_L=float(dq[...,0][core].mean()),green1_L=float(dq[...,0][g1].mean()),green2_L=float(dq[...,0][g2].mean()),green1_weight=float(a[g1].mean()),green2_weight=float(a[g2].mean()),boundary_L=float(dq[...,0][boundary].mean()),L_HF=float(np.sqrt(np.mean(hp[...,0][boundary]**2))),ab_HF=float(np.sqrt(np.mean(hp[...,1:][boundary]**2))),**info);rows.append(r);print(r,flush=True)
 Image.fromarray(np.round(np.clip(enc(z),0,1)*255).astype(np.uint8)).save(out/(k+'.jpg'),quality=95,subsampling=0,icc_profile=icc)
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
