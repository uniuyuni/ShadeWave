"""Research only: automatic chromatic anchors, not physical alpha recovery."""
from acm_candidate_test import *
from scipy.optimize import brentq

def split(s):
    s=np.sort(s.astype(np.float64));n=np.arange(1,len(s));v=np.cumsum(s);N=len(s);V=v[-1];score=(n*(N-n)/N**2)*(v[:-1]/n-(V-v[:-1])/(N-n))**2;score[s[1:]==s[:-1]]=-np.inf
    if not np.isfinite(score).any():raise ValueError('indistinguishable anchors')
    j=np.argmax(score);return (s[j]+s[j+1])/2

def auto_anchors(x,M,scale,F=None):
    xf=blur(x,12*scale);q=lab(xf);theta=np.deg2rad(105);v=np.array([np.cos(theta),np.sin(theta)]) if F is None else lab(F)[1:];v/=np.linalg.norm(v);keep=M[::4,::4]>.99;xx=xf[::4,::4][keep];qq=q[::4,::4][keep];ss=qq[:,1:]@v;cut=split(ss)
    if F is None:F=np.median(xx[ss>cut],axis=0)
    f=lab(F);v=f[1:]/np.linalg.norm(f[1:]);ss=qq[:,1:]@v;cut=split(ss);B=np.median(xx[ss<=cut],axis=0);b=lab(B);v=f[1:]-b[1:];raw=(q[...,1:]-b[1:])@v/max(np.dot(v,v),1e-12);floor=float(np.quantile((qq[ss<=cut,1:]-b[1:])@v/max(np.dot(v,v),1e-12),.95));return F,B,np.clip(raw,0,1),np.clip((raw-floor)/max(1-floor,1e-6),0,1),dict(cut=float(cut),floor=floor,anchor_distance=float(np.linalg.norm(v)),background_count=int((ss<=cut).sum()),foreground_count=int((ss>cut).sum()))

def real_auto(path,out,width=1024):
    x=load(path,width);h,w=x.shape[:2];y,t=np.mgrid[:h,:w].astype(np.float32);y/=h-1;t/=w-1;s=width/1024
    M=smooth((t-.33)/.065)*smooth((y-.22)/.10);core=(t>.78)&(t<.94)&(y>.45)&(y<.67);boundary=((y>.46)&(y<.84)&(np.abs(t-(.55-.30*(y-.46)))<.065))|((t>.50)&(t<.64)&(y>.77)&(y<.91));regions={'g1':(.37,.44,.64,.72),'g2':(.39,.46,.54,.61),'g3':(.40,.46,.61,.66),'g4':(.43,.49,.48,.54),'g5':(.36,.43,.48,.54)};rois={k:(t>a)&(t<b)&(y>c)&(y<d) for k,(a,b,c,d) in regions.items()}
    F=np.median(x[core],axis=0);B=np.median(x[rois['g1']|rois['g2']],axis=0);xf=blur(x,12*s);Q=lab(xf);f=lab(F);b=lab(B);v=f[1:]-b[1:];manual=np.clip((Q[...,1:]-b[1:])@v/np.dot(v,v),0,1);old=np.clip(yellow_score(xf)/float(yellow_score(F)),0,1)
    Fa,Ba,pa,ga,info=auto_anchors(x,M,s,F=F);Fb,Bb,pb,gb,info2=auto_anchors(x,M,s);q=lab(x)
    print('anchors',info,info2,'F',F,'auto F',Fb,'B',Ba,'auto B',Bb,flush=True)
    modes=[('previous',F,old),('manual_background',F,manual),('auto_background',Fa,pa),('auto_background_guard',Fa,ga),('auto_both',Fb,pb),('auto_both_guard',Fb,gb)]
    rows=[];out.mkdir(exist_ok=True);icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    for name,f,p in modes:
        target=.071968
        def render(k):
            z,a,inf=apply(x,M,f,endpoint_edit(f,k),p.astype(np.float32),length=3*s,iterations=500);dq=lab(z)-q;return z,a,inf,dq
        def err(k):return float(render(k)[3][...,0][core].mean()-target)
        k=brentq(err,0,.16,xtol=2e-5);z,a,inf,dq=render(k);hp=dq-blur(dq,3*s)
        r=dict(mode=name,endpoint_dL=k,core_L=float(dq[...,0][core].mean()),boundary_L=float(dq[...,0][boundary].mean()),L_HF=float(np.sqrt(np.mean(hp[...,0][boundary]**2))),ab_HF=float(np.sqrt(np.mean(hp[...,1:][boundary]**2))),**{key:float(dq[...,0][roi].mean()) for key,roi in rois.items()},gamut_max=float(max(0,-z.min(),z.max()-1)),**inf)
        rows.append(r);print(r,flush=True)
        Image.fromarray(np.round(np.clip(enc(z),0,1)*255).astype(np.uint8)).save(out/(name+'.jpg'),quality=95,subsampling=0,icc_profile=icc)
    (out/'metrics.json').write_text(json.dumps(dict(anchors=info,automatic_both=info2,results=rows),indent=2))
if __name__=='__main__':real_auto(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1024)
