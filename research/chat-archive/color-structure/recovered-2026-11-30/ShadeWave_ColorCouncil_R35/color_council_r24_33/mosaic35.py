from scale_cache import *
from render_plan import load,png
from skimage.segmentation import slic
OUT=Path('/mnt/data/color_council_r35');OUT.mkdir(exist_ok=True)
def box(x,r):
 return uf(x,(2*r+1,2*r+1)+((1,)*(x.ndim-2)),mode='reflect')
def guided_rgb(x,m,r=5,eps=1e-5):
 u=box(x,r);v=box(m,r);cov=np.stack([box(x[...,i]*x[...,j],r)-u[...,i]*u[...,j] for i in range(3) for j in range(3)],-1).reshape(*m.shape,3,3)
 cross=box(x*m[...,None],r)-u*v[...,None];a=np.linalg.solve(cov+eps*np.eye(3),cross[...,None])[...,0];b=v-(a*u).sum(-1)
 return np.clip((box(a,r)*x).sum(-1)+box(b,r),0,1)
def reduce(x,b,off=0):
 h,w=x.shape[:2];z=np.pad(x,((off,(-h-off)%b),(off,(-w-off)%b),(0,0)),mode='edge');H,W=z.shape[:2];return z.reshape(H//b,b,W//b,b,3).mean((1,3))
def spread(m,b,shape,off=0):
 return np.repeat(np.repeat(m,b,0),b,1)[off:off+shape[0],off:off+shape[1]]
def group(x,sp,b,off=0):
 h,w=x.shape[:2];lo=reduce(x,b,off);ls=tuple((s+off)//b for s in sp);mm,g=calc(lo,ls);return spread(mm['region_route'],b,(h,w),off),spread(mm['base'],b,(h,w),off),lo

def slic_map(x,sp,b):
 q=lab(x,N);labels=slic(q,n_segments=max(4,round(x.shape[0]*x.shape[1]/b**2)),compactness=.15,convert2lab=False,start_label=0,enforce_connectivity=True,channel_axis=-1);_,labels=np.unique(labels,return_inverse=True);labels=labels.reshape(x.shape[:2]);n=labels.max()+1;count=np.bincount(labels.ravel());means=np.stack([np.bincount(labels.ravel(),weights=x[...,i].ravel())/count for i in range(3)],-1);mosaic=means[labels];p,_=palette(mosaic,'geometry');active=assign(x,p,[(*sp,1)]);a=simplex(means.reshape(1,-1,3),p)[0][:,active].sum(-1);return mosaic,a[labels],simplex(x,p)[...,active].sum(-1),int(n)
def evaluate(x,sp,shift=True):
 t=time.perf_counter();native,guard=calc(x,sp);time_native=time.perf_counter()-t;nb=native['base'];t=time.perf_counter();lo=area2(x);ls=(sp[0]//2,sp[1]//2);mm,g=calc(lo,ls);up=res(mm['region_route'],x.shape[:2]);r34=np.clip(up+nb-res(mm['base'],x.shape[:2]),0,1);t2=time.perf_counter()-t;out=dict(base=nb,native=native['region_route'],native_palette=native['palette'],r34=r34);info={'native_seconds':time_native,'r34_low_seconds':t2};maps={};pyr=[]
 for b in [4,8]:
  t=time.perf_counter();p,base,lo=group(x,sp,b);out[f'grid{b}']=p;out[f'grid{b}_guided']=guided_rgb(x,p,r=b);out[f'grid{b}_residual']=np.clip(out[f'grid{b}_guided']+nb-guided_rgb(x,base,r=b),0,1);pyr.append(out[f'grid{b}_residual']);maps[f'grid{b}']=spread(lo,b,x.shape[:2]);info[f'grid{b}_seconds']=time.perf_counter()-t
  if shift:
   pp,bb,_=group(x,sp,b,b//2);shifted=np.clip(guided_rgb(x,pp,r=b)+nb-guided_rgb(x,bb,r=b),0,1);out[f'grid{b}_shiftaverage']=(out[f'grid{b}_residual']+shifted)*.5;info[f'grid{b}_phase_mae']=mae(out[f'grid{b}_residual'],shifted)
 t=time.perf_counter();mosaic,p,transfer,n=slic_map(x,sp,8);maps['slic']=mosaic;out.update(slic_raw=p,slic_guided=guided_rgb(x,p,r=6),slic_transfer=transfer);info.update(slic_seconds=time.perf_counter()-t,slic_regions=n);out['pyramid']=(r34+pyr[0]+pyr[1])/3;out['pyramid_slic']=(out['pyramid']+transfer)*.5
 delta=abs(pyr[0]-pyr[1]);gate=old.smooth(delta/.25);out['pyramid_disagreement']=(1-gate)*out['pyramid']+gate*r34
 return out,info,maps,guard

def main():
 rows=[]
 for kind in ['flat','near','texture','ring','pure','fine']:
  for i in range(4,8):
   x,F,a,sp=source(kind,i);out,info,_,_=evaluate(x,sp);r={'kind':kind,'seed':i,'mae':{k:mae(v,a) for k,v in out.items()},'bg':{k:float(v[a<.01].mean()) if (a<.01).any() else None for k,v in out.items()},'core':{k:float(v[sp]) for k,v in out.items()},'info':info};rows.append(r);log(kind,i,r['mae']);(OUT/'results.json').write_text(json.dumps({'rows':rows},indent=2,allow_nan=False))
 result={'rows':rows,'mean':{n:float(np.mean([r['mae'][n] for r in rows])) for n in rows[0]['mae']},'by_kind':{k:{n:float(np.mean([r['mae'][n] for r in rows if r['kind']==k])) for n in rows[0]['mae']} for k in sorted({r['kind'] for r in rows})},'mean_info':{n:float(np.mean([r['info'][n] for r in rows])) for n in rows[0]['info']}};(OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False));log('summary',result['mean'],result['by_kind'],result['mean_info'])
if __name__=='__main__':main()
