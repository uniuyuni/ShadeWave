"""Research-only bounded SDR C+ benchmark; requires restored ACM and IGC modules on PYTHONPATH."""
import sys,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms,ImageDraw
from acm_candidate_test import load
from acm_generalized import scores,smooth
from gamut_reference import lab,rgb,M,N,HueSlice
OUT=Path(__file__).parent

def ok(x):return np.all((x>=-2e-10)&(x<=1+2e-10),axis=-1)
def project(q,d,mode):
    L=q[:,0];C=np.linalg.norm(q[:,1:],axis=1);e=q[:,1:]/np.maximum(C[:,None],1e-30);T=C+d
    def at(c,l=L):return np.column_stack((l,e*c[:,None]))
    target=at(T);feasible=ok(rgb(target,N));out=target.copy();bad=~feasible
    if not bad.any() and mode not in ('soft','anchored'):return out
    if mode=='fixed':
        a=C.copy();b=T.copy()
        for _ in range(24):
            mid=(a+b)/2;v=ok(rgb(at(mid),N));a=np.where(v,mid,a);b=np.where(v,b,mid)
        return np.where(feasible[:,None],target,at(a))
    # Search fixed hue L,C via t=C/L; connected nonnegative ray through input.
    k=np.column_stack((np.zeros(len(L)),e))@M.T;t0=C/np.maximum(L,1e-30)
    def v(t):return (1+t[...,None]*k.reshape((len(k),)+(1,)*(t.ndim-1)+(3,)))**3@N.T
    a=t0.copy();b=np.full_like(a,4.)
    for _ in range(29):
        m=(a+b)/2;good=v(m).min(-1)>=-1e-11;a=np.where(good,m,a);b=np.where(good,b,m)
    ts=np.sort(np.column_stack((a[:,None]*np.linspace(0,1,97),t0)),axis=1)
    def cap(t):
        x=v(t);return np.where(x.min(-1)>=-2e-10,np.maximum(x.max(-1),1e-30)**(-1/3),0.)
    lim=cap(ts)
    if mode in ('soft','anchored'):
        H=np.maximum(np.max(ts*lim,axis=1)-C,0)
        if mode=='soft':
            s=np.maximum(H,1e-30);d=np.where(H>1e-12,np.where(d<=s/2,d,s-s/2*np.exp(np.minimum(0,-2*(d-s/2)/s))),0.)
        else:
            f=np.maximum(0,np.linalg.norm(project(q,d,'fixed')[:,1:],axis=1)-C);r=np.maximum(H-f,0);s=np.maximum(r,1e-30);extra=np.maximum(d-f,0);d=np.where(extra<=0,d,f+r*(-np.expm1(-extra/s)))
        T=C+d
    def point(t,lim=None):
        if lim is None:lim=cap(t)
        dim=(len(L),)+(1,)*(t.ndim-1);l=L.reshape(dim);c=C.reshape(dim);tar=T.reshape(dim);den=np.maximum(t,1e-30);low=c/den;high=np.minimum(lim,tar/den);z=np.minimum(high,np.maximum(low,(l+t*tar)/(1+t*t)));ch=t*z;cost=np.where((low<=high+1e-12)&(t>0),(z-l)**2+(ch-tar)**2,np.inf);return cost,z,ch
    cost,z,ch=point(ts,lim);i=cost.argmin(1);r=np.arange(len(L));best=cost[r,i];bl=z[r,i];bc=ch[r,i];a=ts[r,np.maximum(i-1,0)];b=ts[r,np.minimum(i+1,ts.shape[1]-1)]
    for _ in range(23):
        p=a+(b-a)/3;s=b-(b-a)/3;left=point(p)[0]<=point(s)[0];a=np.where(left,a,p);b=np.where(left,s,b)
    f,z,ch=point((a+b)/2);good=f<best;bl=np.where(good,z,bl);bc=np.where(good,ch,bc);best=np.minimum(best,f);good=(best<d*d)&(bc>=C-2e-10)&(bc<=T+2e-10);bl=np.where(good,bl,L);bc=np.where(good,bc,C);wanted=at(T);out=np.where(ok(rgb(wanted,N))[:,None],wanted,at(bc,bl));return np.where(ok(rgb(out,N))[:,None],out,q)

def render(x):
    enc=np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055);return Image.fromarray(np.round(np.clip(enc,0,1)*255).astype('uint8'))

def run(path,name,width=512):
    x=load(Path(path),width).astype(float);q=lab(x,N);C=np.linalg.norm(q[...,1:],axis=-1);h,w=C.shape;yy,xx=np.mgrid[:h,:w].astype(float);yy/=h-1;xx/=w-1;sc=scores(q)
    if name=='yellow':mask=smooth((xx-.33)/.065)*smooth((yy-.22)/.10);p=sc[...,2]*mask;roi=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67)
    elif name=='red':mask=np.ones_like(C);p=sc[...,0];roi=(C>.18)&(p>.4)
    else:mask=np.ones_like(C);p=sc[...,1];roi=(p>.35)&(C>.025)
    d=C*np.expm1(.55*p);sel=(d>1e-8)&(C>1e-8);a=q[sel];b=d[sel];orig=x[sel];t=q.copy();t[...,1:]*=np.exp(.55*p)[...,None];valid=ok(rgb(t,N));high=roi&~valid;res={};renders={'original':x};refs=[]
    for mode in ['direction','fixed','nearest','soft']:
        start=time.monotonic();y=x.copy()
        if mode=='direction':
            v=rgb(t[sel],N)-orig
            with np.errstate(divide='ignore',invalid='ignore'):cap=np.min(np.where(v>0,(1-orig)/v,np.where(v<0,-orig/v,np.inf)),axis=1)
            y[sel]=orig+np.clip(cap,0,1)[:,None]*v
        else:
            y[sel]=np.concatenate([rgb(project(a[j:j+2048],b[j:j+2048],mode),N) for j in range(0,len(a),2048)])
        r=lab(y,N);c=np.linalg.norm(r[...,1:],axis=-1);dl=r[...,0]-q[...,0];dc=c-C;dh=np.degrees(np.arctan2(np.sin(np.arctan2(r[...,2],r[...,1])-np.arctan2(q[...,2],q[...,1])),np.cos(np.arctan2(r[...,2],r[...,1])-np.arctan2(q[...,2],q[...,1]))));ratio=[]
        for axis in (0,1):
            adj=(roi[:-1]&roi[1:]) if axis==0 else (roi[:,:-1]&roi[:,1:]);g0=np.linalg.norm(np.diff(q,axis=axis),axis=-1);g1=np.linalg.norm(np.diff(r,axis=axis),axis=-1);pick=adj&(g0>.001);ratio.extend((g1[pick]/g0[pick]).tolist())
        res[mode]={'roi_gain':float(np.mean(dc[roi]/d[roi])),'oog_gain':float(np.mean(dc[high]/d[high])) if high.any() else None,'roi_dC':float(dc[roi].mean()),'abs_dL':float(abs(dl[roi]).mean()),'signed_dL':float(dl[roi].mean()),'p95_dL':float(np.percentile(abs(dl[roi]),95)),'stall':float(np.mean(dc[roi]<1e-6)),'hue_p95_deg':float(np.percentile(abs(dh[roi]),95)),'grad_ratio_p05':float(np.percentile(ratio,5)),'grad_ratio_median':float(np.median(ratio)),'feasible_target_error_max':float(np.max(np.linalg.norm((r-t)[valid&sel],axis=-1))),'gamut_excursion':float(max(0,-y.min(),y.max()-1)),'outside_mask_max':float(np.max(abs(y[mask==0]-x[mask==0]))) if (mask==0).any() else None,'seconds':time.monotonic()-start}
        if mode=='nearest':
            ids=np.flatnonzero(high);ids=np.random.default_rng(94).choice(ids,min(64,len(ids)),replace=False)
            for j in ids:
                l,aa,bb=q.reshape(-1,3)[j];cc=np.hypot(aa,bb);hh=np.arctan2(bb,aa);ll,ccc=HueSlice(hh,N).nearest(l,cc,d.ravel()[j]);refs.append(float(np.linalg.norm(r.reshape(-1,3)[j]-[ll,ccc*np.cos(hh),ccc*np.sin(hh)])))
        renders[mode]=y;print(name,mode,res[mode],flush=True)
    canvas=Image.new('RGB',(2*w,3*(h+28)),(22,22,22));draw=ImageDraw.Draw(canvas)
    for i,(k,v) in enumerate(renders.items()):
        l=i%2*w;top=i//2*(h+28);draw.text((l+8,top+8),k,fill='white');canvas.paste(render(v),(l,top+28))
    canvas.save(OUT/f'{name}_comparison.jpg',quality=96,subsampling=0,icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
    return {'roi_n':int(roi.sum()),'roi_oog':float(np.mean(~valid[roi])),'reference_max':max(refs,default=None),'reference_median':float(np.median(refs)) if refs else None,'results':res}
if __name__=='__main__':
    out={}
    for p,n in zip(sys.argv[1:],['red','yellow','glass']):out[n]=run(p,n);(OUT/'real_metrics.json').write_text(json.dumps(out,indent=2))
