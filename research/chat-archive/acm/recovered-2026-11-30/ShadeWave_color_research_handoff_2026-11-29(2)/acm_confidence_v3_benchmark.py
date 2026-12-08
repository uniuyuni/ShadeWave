"""Research confidence heuristic for chromatic anchors; not calibrated optical alpha."""
from acm_auto_endpoint_test import *
from scipy.special import ndtr

def confidence(x,M,s,F,B):
    def chrom(x):
        q=lab(x);return q[...,1:]/np.maximum(q[...,:1],1e-6)
    f,b=chrom(F),chrom(B); d=f-b; sep=float(np.linalg.norm(d))
    if sep<1e-12:return 0.,dict(separation=sep,sigma=0.)
    v=d/sep; raw=chrom(x)@v; low=chrom(blur(x,12*s))@v
    r=(low-chrom(blur(x,24*s))@v)[M>.99]; sigma=float(np.median(abs(r-np.median(r)))/.67448975)
    c=sep**2/(sep**2+12*sigma**2+1e-12)
    return c,dict(separation=sep,sigma=sigma)

def synthetic():
    h,w=128,192;y,t=np.mgrid[:h,:w];F=lin(np.array([.72,.64,.18]));D=endpoint_edit(F,.075);M=np.ones((h,w),np.float32);rows=[];s=w/1024
    for i,(name,b0) in enumerate([('blue',[.27,.45,.74]),('green',[.30,.48,.22]),('ochre',[.70,.58,.25]),('near',[.71,.63,.19]),('same',[.72,.64,.18])]):
      for shape in ['curved','multiple']:
       for noise in [.001,.006]:
        rng=np.random.default_rng(1000+i*10+(shape=='multiple')*2+(noise>.001));a=ndtr((t-96-12*np.sin(y/19))/10)
        if shape=='multiple':a*=1-.65*np.exp(-((t-145)/8)**2)
        B=lin(np.array(b0))+.015*np.sin(t[...,None]*.8+y[...,None]*.7+np.arange(3));I=a[...,None]*F+(1-a[...,None])*B;x=np.clip(I+rng.normal(0,noise,I.shape),0,1).astype(np.float32)
        f,b,p,g,info=auto_anchors(x,M,s);dd=endpoint_edit(f,.075);c,diag=confidence(x,M,s,f,b)
        base=np.clip(yellow_score(x)/max(float(yellow_score(f)),1e-6),0,1);target=a[...,None]*D
        row=dict(bg=name,shape=shape,noise=noise,confidence=c,**diag)
        for mode,prior in [('category',base),('auto',p),('blend',c*p+(1-c)*base)]:
          z,_,_=apply(x,M,f,dd,prior,length=3*s,iterations=500);err=z-x-target;row[mode]=dict(rmse=float(np.sqrt(np.mean(err**2))),gradient_rmse=float(np.sqrt((np.mean(np.diff(err,axis=0)**2)+np.mean(np.diff(err,axis=1)**2))/2)))
        rows.append(row)
    return rows

def real(path,width):
    x=load(path,width);h,w=x.shape[:2];y,t=np.mgrid[:h,:w].astype(np.float32);y/=h-1;t/=w-1;s=width/1024;M=smooth((t-.33)/.065)*smooth((y-.22)/.10)
    core=(t>.78)&(t<.94)&(y>.45)&(y<.67);boundary=((y>.46)&(y<.84)&(np.abs(t-(.55-.30*(y-.46)))<.065))|((t>.50)&(t<.64)&(y>.77)&(y<.91));regions=[(.37,.44,.64,.72),(.39,.46,.54,.61),(.40,.46,.61,.66),(.43,.49,.48,.54),(.36,.43,.48,.54)];rois=[(t>a)&(t<b)&(y>c)&(y<d) for a,b,c,d in regions]
    f,b,p,g,_=auto_anchors(x,M,s);c,diag=confidence(x,M,s,f,b);q=lab(x);base=np.clip(yellow_score(x)/max(float(yellow_score(f)),1e-6),0,1);rows=[]
    for mode,prior in [('category',base),('auto',p),('blend',c*p+(1-c)*base)]:
      def render(k):return apply(x,M,f,endpoint_edit(f,k),prior,length=3*s,iterations=500)[0]
      k=brentq(lambda k:float((lab(render(k))-q)[...,0][core].mean()-.071968),0,.16,xtol=2e-5);z=render(k);dq=lab(z)-q;hp=dq-blur(dq,3*s);rows.append(dict(mode=mode,core=float(dq[...,0][core].mean()),boundary=float(dq[...,0][boundary].mean()),leakage=float(np.mean([dq[...,0][r].mean() for r in rois])),L_HF=float(np.sqrt(np.mean(hp[...,0][boundary]**2))),ab_HF=float(np.sqrt(np.mean(hp[...,1:][boundary]**2)))))
    return dict(width=width,confidence=c,**diag,results=rows)
if __name__=='__main__':
    r=dict(synthetic=synthetic(),real=[real(Path(__file__).with_name('_DSF9281.jpg'),512)]);Path(__file__).with_name('acm_confidence_v3_results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
