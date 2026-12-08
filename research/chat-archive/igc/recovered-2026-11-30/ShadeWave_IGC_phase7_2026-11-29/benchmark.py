import numpy as np,json,sys
from pathlib import Path
from output_mapping import *
from raw_blocks import probe
O=Path(__file__).parent

def metrics(t,z,w,n,mask):
    a=lab(t,n);b=lab(z,n);c=np.linalg.norm(a[...,1:],axis=-1);d=np.linalg.norm(b[...,1:],axis=-1)
    h=np.degrees(np.arctan2(a[...,1]*b[...,2]-a[...,2]*b[...,1],np.sum(a[...,1:]*b[...,1:],axis=-1)))
    sat=mask&(c>.03)&(d>.001);oog=mask&((t.min(-1)<0)|(t.max(-1)>1));valid=mask&~oog
    diff=np.linalg.norm(a-b,axis=-1);err=abs((z-t)@w)
    def avg(v,m):return float(v[m].mean()) if m.any() else None
    def quant(v,m,p):return float(np.percentile(v[m],p)) if m.any() else None
    ratios=[]
    if t.ndim==3:
        for axis in [0,1]:
            m=(oog[:-1]&oog[1:]) if axis==0 else (oog[:,:-1]&oog[:,1:]);ga=np.linalg.norm(np.diff(a,axis=axis),axis=-1);gb=np.linalg.norm(np.diff(b,axis=axis),axis=-1);pick=m&(ga>.001);ratios.extend((gb[pick]/ga[pick]).tolist())
    return dict(y_mae=avg(err,mask),oog_y_mae=avg(err,oog),hue_p95=quant(abs(h),sat,95),oog_C_ratio=avg(d/np.maximum(c,1e-30),oog),valid_Lab_mean=avg(diff,valid),valid_Lab_max=float(diff[valid].max()) if valid.any() else None,gamut_max=float(max(0,-z.min(),z.max()-1)),grad_p05=float(np.percentile(ratios,5)) if ratios else None,grad_p50=float(np.median(ratios)) if ratios else None)
def evaluate(x,clean):
    out={}
    for space,n in SPACES.items():
        v=x@np.linalg.solve(MATRICES[space],XYZ_S).T;w=WEIGHTS[space];out[space]={}
        for ev in [0,2]:
            q=v*2**ev;y=q@w;mask=clean&(y>0);t=tone(q,w);z=run(q,w);z['perceptual_Y']=perceptual_y(t,w,n);out[space][str(ev)]={'count':int(mask.sum()),'oog':float(np.mean(((t.min(-1)<0)|(t.max(-1)>1))[mask])),'commute_error':float(np.max(abs(tone(negative(q,w),w)-negative(t,w)))),'methods':{k:metrics(t,r,w,n,mask) for k,r in z.items()}}
    return out
rng=np.random.default_rng(7);x=rng.uniform(-.35,2,(20000,3));x=x[x@WEIGHTS['sRGB']>0]
out={'synthetic':evaluate(x,np.ones(len(x),bool))}
for p in sys.argv[1:]:
    x,clean=probe(p);name=Path(p).stem;out[name]=evaluate(x,clean);print(name,flush=True)
(O/'metrics.json').write_text(json.dumps(out,indent=2))
w=WEIGHTS['sRGB'];y=.4;d=np.array([1.,-.2,0.]);d-=d@w;d/=max((-d/y).max(),(d/(1-y)).max());r=np.linspace(0,3,301);x=y+r[:,None]*d
ramp={}
for k in [None,.8]:
 z=radial(x,w,k);dist=np.linalg.norm(np.diff(lab(z,SPACES['sRGB']),axis=0),axis=-1);ramp[str(k)]={'min_above_boundary':float(dist[100:].min()),'median_above_boundary':float(np.median(dist[100:])),'max_Y_error':float(abs(z@w-y).max())}
(O/'ramp.json').write_text(json.dumps(ramp,indent=2));print(ramp)
