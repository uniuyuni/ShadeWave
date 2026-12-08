import numpy as np,time,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
from gamut_reference import lab,rgb,N
from output_mapping import perceptual_y,WEIGHTS
from selection import baseline,seed,fit,adaptive,diff,smooth
from curve_field import lab_curve,direct,Field,chroma_weight
P=Path(__file__).parent
curves={'up':[[0,0],[.48,.76],[1,1]],'down':[[0,0],[.72,.10],[1,1]],'mild':[[0,0],[.5,.6],[1,1]],'identity':[[0,0],[1,1]]}
def lch(q):return np.stack([q[...,0],np.hypot(q[...,1],q[...,2]),np.degrees(np.arctan2(q[...,2],q[...,1]))%360],-1)
def enc(x):return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def lin(s):return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def png(v,name):Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(P/name)
def analyze(y,L,valid,ref):
 d=np.diff(y,axis=0)/np.diff(L,axis=0);v=valid[:-1]&valid[1:];return dict(inversions=int((d< -1e-8).sum()),valid_inversions=int(((d< -1e-8)&v).sum()),pairs=d.size,valid_pairs=int(v.sum()),min_slope=float(d.min()),intent_rmse=float(np.sqrt(np.mean((y-ref)**2))))
rows=[];t=time.perf_counter();rng=np.random.default_rng(7117)
for i in range(16):
 a=np.array([rng.uniform(.25,.85),rng.uniform(.045,.18),rng.uniform(0,360)]);s=np.array([rng.uniform(.06,.22),rng.uniform(.035,.12),rng.uniform(12,35)])
 L=np.linspace(0,1,501)[:,None];C=rng.uniform(.015,.23,48)[None];h=a[2]+rng.uniform(-95,95,48)[None];q=np.stack(np.broadcast_arrays(L,C,h),-1);z=np.stack([q[...,0],q[...,1]*np.cos(np.deg2rad(q[...,2])),q[...,1]*np.sin(np.deg2rad(q[...,2]))],-1);v=rgb(z,N);valid=(v.min(-1)>=0)&(v.max(-1)<=1)
 for name in ['up','down','mild']:
  c=lab_curve(curves[name]);ref=direct(q,a,s,c)
  for method in ['base','chroma_only','scale','project']:
   start=time.perf_counter()
   if method=='base':y=ref;spot=direct(a,a,s,c)
   elif method=='chroma_only':y=direct(q,a,s,c,method);spot=direct(a,a,s,c,method)
   else:
    field=Field(a,s,c,mode=method);y=field(q);spot=field(a);assert field.min_slope>=.02-1e-9
   low=baseline(q,a,s)<.05
   rows.append(dict(seed=i,curve=name,method=method,**analyze(y,L,valid,ref),anchor_error=float(abs(spot-direct(a,a,s,c))),low_weight_delta=float(np.mean(abs(y[low]-q[...,0][low]))),seconds=time.perf_counter()-start))
 print('trial',i,flush=True)
sel=[]
for i in range(24):
 r=np.random.default_rng(11991+i);H,W=72,120;yy,xx=np.indices((H,W));L=.22+.66*yy/(H-1);C=.05+.13*xx/(W-1);h=np.where(xx<W//2,95.,125.)+r.normal(0,1.5,(H,W));q=np.stack([L,C,h],-1);sp=(41,38);a,s=seed(q,sp[1],sp[0]);broad=np.exp(-.5*(diff(q[...,2],a[2])/12)**2)*smooth((q[...,1]-.005)/.025);narrow=broad*np.exp(-.5*((q[...,0]-a[0])/.08)**2-.5*((q[...,1]-a[1])/.045)**2)
 for name,m in [('base',baseline(q,a,s)),('chroma_only',chroma_weight(q,a,s)),('hue_only',np.exp(-.5*(diff(q[...,2],a[2])/s[2])**2)*smooth((q[...,1]-.005)/.025)),('axis_guard',adaptive(q,a,s,fit(q,a,s),True))]:
  for intent,gt in [('broad',broad),('narrow',narrow)]:sel.append(dict(seed=i,method=name,intent=intent,mae=float(abs(m-gt).mean())))
(P/'synthetic.json').write_text(json.dumps(dict(curves=rows,selection=sel),indent=2))
for name in ['up','down','mild']:
 for method in ['base','chroma_only','scale','project']:
  z=[r for r in rows if r['curve']==name and r['method']==method];print(name,method,'inversions',sum(r['inversions'] for r in z),'valid',sum(r['valid_inversions'] for r in z),'of',sum(r['valid_pairs'] for r in z),'min',min(r['min_slope'] for r in z),'anchor_err',np.mean([r['anchor_error'] for r in z]),'low',np.mean([r['low_weight_delta'] for r in z]),'intent',np.mean([r['intent_rmse'] for r in z]),'seconds',np.mean([r['seconds'] for r in z]))
for method in ['base','chroma_only','hue_only','axis_guard']:
 print('selection',method,[(i,np.mean([r['mae'] for r in sel if r['method']==method and r['intent']==i])) for i in ['broad','narrow']])
real=[]
for tag,source,sp in [('yellow',P.parent/'color_selection_p2'/'original.png',(.55,.85)),('red',P.parent/'color_council_r4'/'red_original.png',(48/106,81/159)),('glass',P.parent/'color_council_r4'/'glass_original.png',(45/106,110/159))]:
 im=Image.open(source).convert('RGB');im.thumbnail((480,480),Image.Resampling.LANCZOS);s0=np.asarray(im)/255.;x=lin(s0);ql=lab(x,N);q=lch(ql);h,w=q.shape[:2];y0,x0=round(sp[0]*(h-1)),round(sp[1]*(w-1));a,s=seed(q,x0,y0);png(s0,f'{tag}_original.png')
 for cname in ['up','down']:
  c=lab_curve(curves[cname]);ref=direct(q,a,s,c)
  for method in ['base','chroma_only','scale','project']:
   if method=='base':out=ref
   elif method=='chroma_only':out=direct(q,a,s,c,method)
   else:out=Field(a,s,c,cmax=max(.45,float(q[...,1].max())),mode=method)(q)
   z=ql.copy();z[...,0]=out;linear=rgb(z,N);display=perceptual_y(linear,WEIGHTS['sRGB'],N);d=lab(display,N)-ql;dL=out-ql[...,0];hf=d[...,0]-gaussian_filter(d[...,0],2);low=baseline(q,a,s)<.05
   row=dict(tag=tag,curve=cname,method=method,anchor_requested=float(ref[y0,x0]-q[y0,x0,0]),anchor_working=float(dL[y0,x0]),anchor_output=float(d[y0,x0,0]),low_delta=float(abs(dL[low]).mean()),hf=float(np.sqrt(np.mean(hf**2))),intent_rmse=float(np.sqrt(np.mean((out-ref)**2))),out_of_gamut=float(((linear.min(-1)<0)|(linear.max(-1)>1)).mean()))
   if tag=='yellow':
    roi=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];row['green_abs_dL']=float(np.mean(abs(d[roi][...,0])));core=np.s_[int(.45*h):int(.67*h),int(.78*w):int(.94*w)];row['core_dL']=float(np.mean(d[core][...,0]))
   real.append(row);png(enc(display),f'{tag}_{cname}_{method}.png')
 print('real',tag,flush=True)
A=np.array([.65,.13,359.]);S=np.array([.09,.04,15.]);f=Field(A,S,lab_curve(curves['identity']));test=np.array([[-.1,.1,359],[1.3,.1,359],[.7,.12,0],[.7,.12,360]]);assert np.array_equal(f(test)[:2],test[:2,0]);assert np.allclose(f(test),test[:,0],atol=1e-14);assert f(test)[2]==f(test)[3]
(P/'metrics.json').write_text(json.dumps(dict(curves=rows,selection=sel,real=real,total_seconds=time.perf_counter()-t),indent=2))
for r in real:print(r)
