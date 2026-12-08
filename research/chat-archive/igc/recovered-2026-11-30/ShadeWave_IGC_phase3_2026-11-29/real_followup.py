"""Generalize original anchored shoulder to yellow/glass, not the new root solver."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms,ImageDraw
from real_benchmark import load,lab,rgb,N,scores,smooth,project,ok,render
OUT=Path(__file__).parent

def run(path,name):
 x=load(Path(path),512).astype(float);q=lab(x,N);C=np.linalg.norm(q[...,1:],axis=-1);h,w=C.shape;yy,xx=np.mgrid[:h,:w].astype(float);yy/=h-1;xx/=w-1;sc=scores(q)
 if name=='yellow':mask=smooth((xx-.33)/.065)*smooth((yy-.22)/.10);p=sc[...,2]*mask;roi=(xx>.78)&(xx<.94)&(yy>.45)&(yy<.67)
 else:mask=np.ones_like(C);p=sc[...,1];roi=(p>.35)&(C>.025)
 d=C*np.expm1(.55*p);sel=(d>1e-8)&(C>1e-8);a=q[sel];b=d[sel];want=q.copy();want[...,1:]*=np.exp(.55*p)[...,None];valid=ok(rgb(want,N))&sel
 z=q.copy();z[sel]=np.concatenate([project(a[j:j+2048],b[j:j+2048],'anchored') for j in range(0,len(a),2048)]);y=x.copy();y[sel]=rgb(z[sel],N);dc=np.linalg.norm(z[...,1:],axis=-1)-C;dl=z[...,0]-q[...,0];ratio=[];rg=[]
 for axis in (0,1):
  adj=(roi[:-1]&roi[1:]) if axis==0 else (roi[:,:-1]&roi[:,1:]);g0=np.linalg.norm(np.diff(q,axis=axis),axis=-1);g1=np.linalg.norm(np.diff(z,axis=axis),axis=-1);pick=adj&(g0>.001);ratio.extend((g1[pick]/g0[pick]).tolist());rg.extend((g1[pick]-g0[pick]).tolist())
 out=dict(gain=float(np.mean(dc[roi]/d[roi])),mean_dC=float(dc[roi].mean()),mean_abs_dL=float(abs(dl[roi]).mean()),grad_p05=float(np.percentile(ratio,5)),grad_rms=float(np.sqrt(np.mean(np.square(rg)))),feasible_error=float(np.max(np.linalg.norm((z-want)[valid],axis=-1))),gamut_excursion=float(max(0,-y.min(),y.max()-1)),outside_mask_max=float(np.max(abs(y[mask==0]-x[mask==0]))) if (mask==0).any() else None)
 canvas=Image.new('RGB',(2*w,h+28),(22,22,22));draw=ImageDraw.Draw(canvas)
 for i,(k,v) in enumerate([('original',x),('anchored',y)]):draw.text((i*w+8,8),k,fill='white');canvas.paste(render(v),(i*w,28))
 canvas.save(OUT/f'{name}_anchored.jpg',quality=96,subsampling=0,icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes());return out
if __name__=='__main__':
 out={n:run(p,n) for n,p in zip(['yellow','glass'],sys.argv[1:])};(OUT/'real_followup.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
