import sys,json,time
from pathlib import Path
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'color_council_r22'))
import fusion as f
import numpy as np
from scipy.ndimage import gaussian_filter as gf,uniform_filter as uf,map_coordinates
from scipy.spatial.distance import cdist
from scipy.optimize import brentq
from sklearn.ensemble import ExtraTreesRegressor
from PIL import Image
from network import lab,N,edit
from output_mapping import perceptual_y,WEIGHTS

def desc(r):return np.quantile(r['f'].reshape(-1,r['f'].shape[-1]),[.1,.5,.9],axis=0).ravel()
def norm(v):return np.linalg.norm(v,axis=-1)
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def component(x,w,mode):
 a=gf(x,(.7,.7,0));dy,dx=np.gradient(a,axis=(0,1));xx=uf(np.sum(dx*dx,-1),7);yy=uf(np.sum(dy*dy,-1),7);xy=uf(np.sum(dx*dy,-1),7);theta=.5*np.arctan2(2*xy,xx-yy);u=np.cos(theta);v=np.sin(theta);Y,X=np.indices(w.shape);d=w[...,None]*edit(x,mode);corr=np.zeros_like(d);sw=np.zeros_like(w);gmax=np.zeros_like(w)
 for dist in [3,7,12]:
  def sample(arr,sign):
   coords=[Y+sign*dist*v,X+sign*dist*u]
   return np.stack([map_coordinates(arr[...,i],coords,order=1,mode='nearest') for i in range(3)],-1) if arr.ndim==3 else map_coordinates(arr,coords,order=1,mode='nearest')
  L,R=sample(a,-1),sample(a,1);wl,wr=sample(w,-1),sample(w,1);D=R-L;p=np.clip(np.sum((x-L)*D,-1)/(np.sum(D*D,-1)+1e-10),0,1);err=norm(x-L-p[...,None]*D)/(norm(D)+1e-6)
  g=np.exp(-.5*(err/.12)**2)*smooth((norm(D)-.02)/.06)*smooth(4*p*(1-p))*smooth(abs(wl-wr)/.6)
  c=(1-p[...,None])*wl[...,None]*edit(L,mode)+p[...,None]*wr[...,None]*edit(R,mode)
  corr+=g[...,None]*(c-d);sw+=g;gmax=np.maximum(gmax,g)
 return d+gmax[...,None]*corr/np.maximum(sw[...,None],1e-9)

def challenge(k,i):
 rng=np.random.default_rng(7329+i);h,w=44,72;y,x=np.indices((h,w),dtype=float);F=rng.uniform(.12,.75,3);B=rng.uniform(.08,.65,3);ang=rng.uniform(0,np.pi);u=(x-36)*np.cos(ang)+(y-22)*np.sin(ang);v=-(x-36)*np.sin(ang)+(y-22)*np.cos(ang)
 if k=='stripe':a=gf((abs(u-4*np.sin(v/5))<5).astype(float),rng.uniform(.8,3.4));
 elif k=='three':
  sigma=rng.uniform(1,3);a=gf(((u<1)&(v>-9)).astype(float),sigma);b=gf(((u>=1)&(v>-9)).astype(float),sigma);c=np.maximum(1-a-b,0);assert np.min(1-a-b)>-1e-10;B=(B*b[...,None]+rng.uniform(.08,.65,3)*c[...,None])/np.maximum((b+c)[...,None],1e-12)
 elif k=='pure_gradient':
  a=np.ones((h,w));F=F+(B-F)*smooth((u+12)/24)[...,None];B=F
 elif k=='thin_near':
  B=F+rng.uniform(-.018,.018,3);a=gf((abs(u)<2).astype(float),rng.uniform(.6,1.7))
 F=np.broadcast_to(F,(h,w,3)).copy();B=np.broadcast_to(B,F.shape).copy();obs=a[...,None]*F+(1-a[...,None])*B+rng.normal(0,.0015,F.shape);spot=np.unravel_index(np.argmax(a),a.shape) if k!='pure_gradient' else (22,25);m,_=f.p.methods(obs,[(*spot,1)]);return dict(k=k,i=i,x=obs,F=F,a=a,m=m,w=np.stack(list(m.values()),-1),f=f.features(obs,m,spot))

def main():
 t=time.time();kinds=['flat','textured','near','islands','third','crossing','material'];nov=['novel_ring','novel_near','novel_texture','novel_material'];sets={}
 for name,ks,seeds in [('train',kinds,range(120,125)),('val',kinds,range(145,147)),('shift_val',nov,range(145,148)),('test',kinds,range(150,154)),('shift',nov,range(150,155)),('intent',['local_intent'],range(150,154))]:
  sets[name]=[f.build(k,i) for k in ks for i in seeds];print(name,len(sets[name]),flush=True)
 sets['challenge']=[challenge(k,i) for k in ['stripe','three','pure_gradient','thin_near'] for i in range(160,165)];print('challenge',len(sets['challenge']),flush=True)
 names=list(sets['train'][0]['m']);X=np.concatenate([r['f'].reshape(-1,r['f'].shape[-1])[::5] for r in sets['train']]);E=np.concatenate([abs(r['w']-r['a'][...,None]).reshape(-1,len(names))[::5] for r in sets['train']]);model=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=25,max_depth=12,n_jobs=3,random_state=22).fit(X,E)
 D=np.array([desc(r) for r in sets['train']]);mu=D.mean(0);sd=np.maximum(D.std(0),.01);D=(D-mu)/sd
 def prepare(r):
  w=r['w'];v=r['f'];e=model.predict(v.reshape(-1,v.shape[-1])).reshape(w.shape);u=np.exp(-(e-e.min(-1,keepdims=True))/.015);u/=u.sum(-1,keepdims=True);r['adapt']=np.sum(w*gf(u,(1,1,0)),axis=-1);r['distance']=float(cdist(((desc(r)-mu)/sd)[None],D).min()/np.sqrt(D.shape[1]));return r
 for name in sets:
  if name!='train':sets[name]=[prepare(r) for r in sets[name]]
 val=sets['val']+sets['shift_val'];candidates=[]
 def route(r,lo,hi):return float(smooth((r['distance']-lo)/(hi-lo)))
 for lo in [.15,.3,.45,.6,.8,1.0]:
  for hi in [lo+.15,lo+.4,lo+.8]:
   for fallback in ['R3_geometry','base']:
    loss=np.mean([abs((1-route(r,lo,hi))*r['adapt']+route(r,lo,hi)*r['m'][fallback]-r['a']).mean() for r in val]);candidates.append((float(loss),lo,hi,fallback))
 best=min(candidates);_,lo,hi,fb=best;print('calibration',best,flush=True)
 def choices(r):
  m=r['m'];a=r['adapt'];g=route(r,lo,hi);z=(1-g)*a+g*m[fb];guard=1-(1-m['P0_axis'])*(1-m['R8_density_metric']);return {'base':m['base'],'palette':m['R3_geometry'],'adaptive':a,'routed':z,'routed_guard':z*guard,'r22_guard':a*guard}
 result={'calibration':candidates,'chosen':best,'counts':{k:len(v) for k,v in sets.items()},'groups':{},'real':[]}
 for group in ['val','shift_val','test','shift','intent','challenge']:
  rows=[]
  for r in sets[group]:
   row={'kind':r['k'],'seed':r['i'],'distance':r['distance'],'fallback_weight':route(r,lo,hi),'mae':{},'rmse':{}};x,F,a=r['x'],r['F'],r['a']
   for n,w in choices(r).items():
    row['mae'][n]=float(abs(w-a).mean());row['rmse'][n]={}
    for mode in ['L+','C+','hue','extreme']:
     target=a[...,None]*edit(F,mode);d=w[...,None]*edit(x,mode);row['rmse'][n][mode]=float(np.sqrt(np.mean((d-target)**2)))
     if n in ['base','routed','routed_guard']:
      c=component(x,w,mode);row['rmse'].setdefault(n+'_component',{})[mode]=float(np.sqrt(np.mean((c-target)**2)))
     if n=='routed':
      guard=1-(1-r['m']['P0_axis'])*(1-r['m']['R8_density_metric']);row['rmse'].setdefault('component_postguard',{})[mode]=float(np.sqrt(np.mean((c*guard[...,None]-target)**2)))
   rows.append(row)
  agg={n:float(np.mean([r['mae'][n] for r in rows])) for n in rows[0]['mae']};rgb={n:{m:float(np.mean([r['rmse'][n][m] for r in rows])) for m in rows[0]['rmse'][n]} for n in rows[0]['rmse']};by={k:{n:float(np.mean([r['mae'][n] for r in rows if r['kind']==k])) for n in agg} for k in set(r['kind'] for r in rows)};result['groups'][group]={'rows':rows,'mae':agg,'rgb_rmse':rgb,'by_kind':by};print(group,agg,flush=True)
 (P/'results.json').write_text(json.dumps(result,indent=2))
 for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
  s=np.asarray(Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB'))/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));q=lab(x,N);m,_=f.p.methods(x,[(*spot,1)]);r=prepare({'m':m,'w':np.stack(list(m.values()),-1),'f':f.features(x,m,spot)});core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];d=edit(x,mode);mm=choices(r)
  def render(D,k,roi):return perceptual_y(x[roi]+k*D[roi],WEIGHTS['sRGB'],N)
  def strength(D,k):return float(norm(lab(render(D,k,core),N)-q[core]).mean())
  target=strength(mm['base'][...,None]*d,1)
  for n,z in mm.items():
   variants=[(n,z[...,None]*d)]
   if n in ['base','routed','routed_guard']:variants.append((n+'_component',component(x,z,mode)))
   if n=='routed':variants.append(('component_postguard',variants[-1][1]*(1-(1-m['P0_axis'])*(1-m['R8_density_metric']))[...,None]))
   for nn,D1 in variants:
    match=strength(D1,3)>=target;k=brentq(lambda k:strength(D1,k)-target,0,3) if match else 3;out=render(D1,k,np.s_[:,:]);dd=lab(out,N)-q;hf=dd-gf(dd,(1,1,0));row=dict(tag=tag,method=nn,matched=bool(match),amount=k,core=strength(D1,k),distance=r['distance'],fallback_weight=route(r,lo,hi),green_dL=float(dd[green][...,0].mean()),hf=float(np.sqrt(np.mean(hf**2))),mask_mean=float(z.mean()));result['real'].append(row);print(row,flush=True);im=np.where(out<=.0031308,12.92*out,1.055*np.maximum(out,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(im,0,1)*255))).save(P/f'{tag}_{nn}_edit.png')
 result['elapsed']=time.time()-t;(P/'results.json').write_text(json.dumps(result,indent=2));print('done',result['elapsed'],flush=True)
if __name__=='__main__':main()
