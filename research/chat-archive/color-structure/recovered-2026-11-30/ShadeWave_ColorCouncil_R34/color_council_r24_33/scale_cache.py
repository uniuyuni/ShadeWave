from pathlib import Path
exec((Path(__file__).resolve().parent/'common.py').read_text())
import joblib, hashlib
from scipy.ndimage import map_coordinates
from skimage.transform import resize
from auto import palette, simplex, assign
em,rm,D,mu,sd,temp,sig=joblib.load(P/'models.joblib')

def area2(x):
 h,w=x.shape[:2];return x.reshape(h//2,2,w//2,2,*x.shape[2:]).mean((1,3))
def res(x,shape):
 return resize(x,(*shape,*x.shape[2:]),order=1,mode='edge',anti_aliasing=False,preserve_range=True)
def calc(x,spot):
 r=prepare(record(x,x,np.zeros(x.shape[:2]),spot,'cache',0));mm,_,guard=masks(r);return mm,guard

def guided(x,lo,m,sigma=.025):
 # joint bilateral upsampling with pixel center alignment, bounded convex weights
 h,w=x.shape[:2];lh,lw=lo.shape[:2];Y,X=np.indices((h,w));Y=(Y+.5)*lh/h-.5;X=(X+.5)*lw/w-.5;iy=np.floor(Y).astype(int);ix=np.floor(X).astype(int)
 q=lab(x,N);p=lab(lo,N);z=np.zeros((h,w));sw=np.zeros_like(z)
 for dy in [-1,0,1,2]:
  for dx in [-1,0,1,2]:
   y=np.clip(iy+dy,0,lh-1);j=np.clip(ix+dx,0,lw-1);d=np.sum((q-p[y,j])**2,-1);k=np.exp(-.5*((Y-y)**2+(X-j)**2+d/sigma**2));z+=k*m[y,j];sw+=k
 return np.where(sw>1e-12,z/np.maximum(sw,1e-12),res(m,(h,w)))
def transferred(x,lo,spot):
 p,_=palette(lo,'geometry');active=assign(x,p,[(*spot,1)]);return simplex(x,p)[...,active].sum(-1)
def source(k,i):
 rng=np.random.default_rng(34000+i);h,w=88,144;y,j=np.indices((h,w));F=rng.uniform(.18,.75,3);B=rng.uniform(.08,.6,3);u=j-72+6*np.sin(y/11)
 if k=='fine':
  # Thin stripe with true native detail; sampled spot on stripe center.
  width=1 if i%2==0 else 3;a=gf((abs(u)<width/2).astype(float),.35);sp=tuple(np.unravel_index(a.argmax(),a.shape))
 elif k=='ring':
  rr=np.hypot(j-72,y-44);a=gf(((rr<29)&(rr>18)).astype(float),1.9);sp=tuple(np.unravel_index(a.argmax(),a.shape))
 elif k=='near':
  B=F+rng.uniform(-.025,.025,3);a=gf((u<0).astype(float),2);sp=(44,30)
 elif k=='texture':
  a=gf((u<0).astype(float),2);F=F*(.85+.12*np.sin(j*.9)+.10*np.cos(y*.7))[...,None];B=B*(.85+.12*np.sin(y*.8+j*.2))[...,None];sp=(44,30)
 elif k=='pure':
  a=np.ones((h,w));F=F*(.45+.9*j/w)[...,None];B=F;sp=(44,30)
 else:a=gf((u<0).astype(float),2);sp=(44,30)
 F=np.broadcast_to(F,(h,w,3)).copy();B=np.broadcast_to(B,F.shape).copy();x=a[...,None]*F+(1-a[...,None])*B+rng.normal(0,.0008,F.shape);return x,F,a,sp

def variants(x,sp,lo):
 h,w=x.shape[:2];lh,lw=lo.shape[:2];ls=tuple(min(t-1,int((s+.5)*t/n)) for s,t,n in zip(sp,(lh,lw),(h,w)));mm,g=calc(lo,ls);native,_=calc(x,sp);m=mm['region_route'];up=res(m,(h,w));b=res(mm['base'],(h,w));nb=native['base'];p=transferred(x,lo,sp);j=guided(x,lo,m);out=dict(base=nb,native=native['region_route'],native_palette=native['palette'],fixed_bilinear=up,fixed_guided=j,fixed_palette=p,fixed_residual=np.clip(up+nb-b,0,1));return out,mm,ls

def main():
 rows=[];t=time.time()
 for k in ['flat','near','texture','ring','pure','fine']:
  for i in range(3):
   x,F,a,sp=source(k,i);lo=area2(x);vv,mm,ls=variants(x,sp,lo);r={'kind':k,'seed':i,'spot':list(map(int,sp)),'low_spot':list(map(int,ls)),'mae':{n:mae(m,a) for n,m in vv.items()},'core':{n:float(m[sp]) for n,m in vv.items()},'bg':{n:float(m[a<.01].mean()) if (a<.01).any() else None for n,m in vv.items()},'rgb':{},'preview_mask_difference':{},'preview_render_difference':{}};d=edit(x,'L+');dl=edit(lo,'L+')
   for n,m in vv.items():
    r['rgb'][n]=rms(m[...,None]*d-a[...,None]*edit(F,'L+'));r['preview_mask_difference'][n]=mae(area2(m),mm['region_route']);r['preview_render_difference'][n]=rms(area2(x+m[...,None]*d)-(lo+area2(m)[...,None]*dl))
   # Cached full-resolution mask read twice; preview is area average of authoritative mask.
   cached=vv['fixed_guided'].copy();assert np.array_equal(cached,vv['fixed_guided']);r['cached_preview_exact']=bool(np.array_equal(area2(cached),area2(vv['fixed_guided'])))
   rows.append(r);log(k,i,r['mae'])
   (P/'scale_results.json').write_text(json.dumps({'rows':rows},indent=2,allow_nan=False))
 result={'rows':rows,'elapsed':time.time()-t,'mean':{n:float(np.mean([r['mae'][n] for r in rows])) for n in rows[0]['mae']},'by_kind':{k:{n:float(np.mean([r['mae'][n] for r in rows if r['kind']==k])) for n in rows[0]['mae']} for k in sorted({r['kind'] for r in rows})},'preview_mask_difference':{n:float(np.mean([r['preview_mask_difference'][n] for r in rows])) for n in rows[0]['mae']},'preview_render_difference':{n:float(np.mean([r['preview_render_difference'][n] for r in rows])) for n in rows[0]['mae']}}
 (P/'scale_results.json').write_text(json.dumps(result,indent=2,allow_nan=False));log('summary',result['mean'],result['by_kind'],result['elapsed'])
if __name__=='__main__':main()
