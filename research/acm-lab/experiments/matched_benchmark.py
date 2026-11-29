"""Matched achieved mean C, and fixed-L-feasible-preserving shoulder. Same red ROI."""
from real_benchmark import *
import cv2
x=load(Path(sys.argv[1]),512).astype(float);q=lab(x,N);C=np.linalg.norm(q[...,1:],axis=-1);p=scores(q)[...,0];d=C*np.expm1(.55*p);roi=(C>.18)&(p>.4);sel=(d>1e-8)&(C>1e-8);a=q[sel];b=d[sel];ar=q[roi];br=d[roi]
def chunks(a,b,mode):return np.concatenate([project(a[j:j+2048],b[j:j+2048],mode) for j in range(0,len(a),2048)])
def gain(a,b,mode):return float(np.mean(np.linalg.norm(chunks(a,b,mode)[:,1:],axis=1)-np.linalg.norm(a[:,1:],axis=1)))
base=json.loads((OUT/'real_metrics.json').read_text())['red']['results'];target=base['soft']['roi_dC'];lo=0.;hi=1.
# Deterministic calibration subset, then verify full ROI; avoid rerunning entire image each iteration.
ix=np.random.default_rng(901).choice(len(ar),8192,replace=False);tar=gain(ar[ix],br[ix],'soft')
for _ in range(12):
    mid=(lo+hi)/2;g=gain(ar[ix],br[ix]*mid,'nearest');lo,hi=(mid,hi) if g<tar else (lo,mid)
scale=(lo+hi)/2
out={};renders={'original':x}
for name,mode,s in [('nearest_matched','nearest',scale),('anchored','anchored',1.)]:
    z=q.copy();z[sel]=chunks(a,b*s,mode);y=x.copy();y[sel]=rgb(z[sel],N);dc=np.linalg.norm(z[...,1:],axis=-1)-C;dl=z[...,0]-q[...,0];ratio=[];rg=[]
    for axis in (0,1):
        adj=(roi[:-1]&roi[1:]) if axis==0 else (roi[:,:-1]&roi[:,1:]);g0=np.linalg.norm(np.diff(q,axis=axis),axis=-1);g1=np.linalg.norm(np.diff(z,axis=axis),axis=-1);pick=adj&(g0>.001);ratio.extend((g1[pick]/g0[pick]).tolist());rg.extend((g1[pick]-g0[pick]).tolist())
    want=q.copy();want[...,1:]*=(1+d/np.maximum(C,1e-30))[...,None];v=ok(rgb(want,N))&sel
    out[name]={'scale':s,'roi_dC':float(dc[roi].mean()),'roi_gain_original_request':float(np.mean(dc[roi]/d[roi])),'abs_dL':float(np.mean(abs(dl[roi]))),'grad_ratio_p05':float(np.percentile(ratio,5)),'grad_ratio_median':float(np.median(ratio)),'grad_error_rms':float(np.sqrt(np.mean(np.square(rg)))),'gamut_excursion':float(max(0,-y.min(),y.max()-1)),'feasible_target_error_max':float(np.max(np.linalg.norm((z-want)[v],axis=-1)))};renders[name]=y;print(name,out[name],flush=True)
# baseline same gradient RMS definition
for name in ('nearest','soft'):
    z=q.copy();z[sel]=chunks(a,b,name);rg=[]
    for axis in (0,1):
        adj=(roi[:-1]&roi[1:]) if axis==0 else (roi[:,:-1]&roi[:,1:]);g0=np.linalg.norm(np.diff(q,axis=axis),axis=-1);g1=np.linalg.norm(np.diff(z,axis=axis),axis=-1);pick=adj&(g0>.001);rg.extend((g1[pick]-g0[pick]).tolist())
    out[name]={'grad_error_rms':float(np.sqrt(np.mean(np.square(rg))))};y=x.copy();y[sel]=rgb(z[sel],N);renders[name]=y
(OUT/'matched_metrics.json').write_text(json.dumps(out,indent=2));h,w=C.shape;canvas=Image.new('RGB',(2*w,3*(h+28)),(22,22,22));draw=ImageDraw.Draw(canvas)
for i,(k,v) in enumerate(renders.items()):
    l=i%2*w;top=i//2*(h+28);draw.text((l+8,top+8),k,fill='white');canvas.paste(render(v),(l,top+28))
canvas.save(OUT/'red_matched_comparison.jpg',quality=96,subsampling=0,icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
