import sys,json,time
from pathlib import Path
P=Path(__file__).parent;sys.path.insert(0,str(P.parent/'color_council_r21'))
import pilot as p
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter
from sklearn.ensemble import ExtraTreesRegressor
from network import lab,N,edit
from scipy.optimize import brentq
from output_mapping import perceptual_y,WEIGHTS
from PIL import Image

def features(x,m,spot):
 q=lab(x,N);i,j=spot;z=q-q[i,j];dy,dx=np.gradient(gaussian_filter(q,(.7,.7,0)),axis=(0,1));g=np.sqrt(np.sum(dx*dx+dy*dy,axis=-1));v=np.sqrt(np.maximum(uniform_filter(q*q,(7,7,1))-uniform_filter(q,(7,7,1))**2,0));w=np.stack(list(m.values()),-1)
 return np.concatenate([w,q,z,g[...,None],v,w.mean(-1)[...,None],w.std(-1)[...,None],uniform_filter(w,(5,5,1))],-1).astype('float32')
def novel(k,i):
 r=np.random.default_rng(i+5291);h,w=44,72;y,x=np.indices((h,w),dtype=float);X=(x-35)/25;Y=(y-22)/18;ang=r.uniform(0,np.pi);u=X*np.cos(ang)+Y*np.sin(ang);v=-X*np.sin(ang)+Y*np.cos(ang);F=r.uniform(.12,.76,3);B=r.uniform(.08,.65,3)
 if k=='novel_near':B=F+r.uniform(-.035,.035,3)
 if k=='novel_ring':a=gaussian_filter(((u*u+v*v<.85)&(u*u+v*v>.19)).astype(float),r.uniform(.7,2.5))
 elif k=='novel_texture':
  a=gaussian_filter((u+.17*np.sin(v*7)<0).astype(float),r.uniform(.8,3));F=F*(.8+.15*np.sin(x*.4)+.18*y/h)[...,None];B=B*(.85+.2*np.cos(y*.3+x*.12))[...,None]
 elif k=='novel_material':a=np.ones((h,w));F=F*(.35+1.15*x/w)[...,None];B=F
 else:a=gaussian_filter((u*u+v*v<.65).astype(float),r.uniform(.8,3.5))
 F=np.broadcast_to(F,(h,w,3)).copy();B=np.broadcast_to(B,F.shape).copy();obs=a[...,None]*F+(1-a[...,None])*B+r.normal(0,.0008,F.shape);ps=np.unravel_index(np.argmax(a),a.shape) if k!='novel_material' else (22,25);return obs,F,B,a,[(*ps,1)]
def build(k,i):
 if k.startswith('novel'):x,F,B,a,sp=novel(k,i)
 elif k=='crossing':x,F,B,a,sp,_=p.crossing(i)
 elif k=='material':_,x,F,B,a=p.scene(k,i);sp=[(22,25,1)]
 else:x,F,B,a,sp,_=p.fixture(k,i)
 m,_=p.methods(x,sp[:1]);return dict(k=k,i=i,x=x,F=F,a=a,m=m,w=np.stack(list(m.values()),-1),f=features(x,m,sp[0][:2]))
def predict(r,model,direct,t):
 w=r['w'];f=r['f'];e=model.predict(f.reshape(-1,f.shape[-1])).reshape(w.shape);u=np.exp(-(e-e.min(-1,keepdims=True))/t);u/=u.sum(-1,keepdims=True);us=gaussian_filter(u,(1,1,0));d=direct.predict(f.reshape(-1,f.shape[-1])).reshape(w.shape[:2]);a=(w*us).sum(-1);g=1-(1-r['m']['P0_axis'])*(1-r['m']['R8_density_metric']);return {**r['m'],'mean':w.mean(-1),'adaptive':(w*u).sum(-1),'adaptive_smooth':a,'direct_regression':d,'guard_union':a*g,'guard_base':np.minimum(a,r['m']['base'])},u

def main():
 start=time.time();kinds=['flat','textured','near','islands','third','crossing','material'];nov=['novel_ring','novel_near','novel_texture','novel_material'];sets={};fails=[]
 for name,ks,seeds in [('train',kinds,range(120,125)),('val',kinds,range(125,127)),('test',kinds,range(128,132)),('novel',nov,range(132,137)),('intent',['local_intent'],range(128,132))]:
  rows=[]
  for k in ks:
   for i in seeds:
    try:rows.append(build(k,i))
    except Exception as ex:fails.append([name,k,i,repr(ex)])
  sets[name]=rows;print(name,len(rows),fails,flush=True)
 names=list(sets['train'][0]['m']);X=np.concatenate([r['f'].reshape(-1,r['f'].shape[-1])[::5] for r in sets['train']]);E=np.concatenate([abs(r['w']-r['a'][...,None]).reshape(-1,len(names))[::5] for r in sets['train']]);Y=np.concatenate([r['a'].ravel()[::5] for r in sets['train']]);kw=dict(n_estimators=24,min_samples_leaf=25,max_depth=12,n_jobs=3,random_state=22);mod=ExtraTreesRegressor(**kw).fit(X,E);direct=ExtraTreesRegressor(**kw).fit(X,Y);best=names[E.mean(0).argmin()];print('train best',best,flush=True)
 val={};temps=[.015,.04,.08,.16];
 for t in temps:val[str(t)]=float(np.mean([np.mean(abs(predict(r,mod,direct,t)[0]['adaptive_smooth']-r['a'])) for r in sets['val']]))
 t=min(temps,key=lambda t:val[str(t)]);print('validation',val,'chosen',t,flush=True);result={'failures':fails,'names':names,'counts':{k:len(v) for k,v in sets.items()},'temperature':t,'validation':val,'train_best':best,'groups':{}}
 for name in ['test','novel','intent']:
  rows=[];errs=[];use=[]
  for r in sets[name]:
   mm,u=predict(r,mod,direct,t);errs.append((r['w']-r['a'][...,None]).reshape(-1,len(names)));use.append(u.mean((0,1)));row={'kind':r['k'],'seed':r['i'],'mae':{},'rgb_rmse':{}}
   for n,m in mm.items():
    row['mae'][n]=float(abs(m-r['a']).mean());row['rgb_rmse'][n]={mode:float(np.sqrt(np.mean((m[...,None]*edit(r['x'],mode)-r['a'][...,None]*edit(r['F'],mode))**2))) for mode in ['L+','C+','hue','extreme']}
   rows.append(row)
  B=np.concatenate(errs);agg={n:float(np.mean([r['mae'][n] for r in rows])) for n in rows[0]['mae']};by={k:{n:float(np.mean([r['mae'][n] for r in rows if r['kind']==k])) for n in agg} for k in set(r['kind'] for r in rows)};result['groups'][name]={'rows':rows,'mae':agg,'by_kind':by,'mean_usage':dict(zip(names,np.mean(use,axis=0).tolist())),'pixel_error_corr':np.corrcoef(B.T).tolist(),'oracle_pixel':float(abs(B).min(-1).mean())};print(name,agg,flush=True)
 (P/'results.json').write_text(json.dumps(result,indent=2))
 real=[]
 for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
  s=np.asarray(Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB'))/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));q=lab(x,N);m,_=p.methods(x,[(*spot,1)]);r={'m':m,'w':np.stack(list(m.values()),-1),'f':features(x,m,spot)};mm,u=predict(r,mod,direct,t);D=edit(x,mode);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)]
  def render(m,a,roi):return perceptual_y(x[roi]+a*m[roi][...,None]*D[roi],WEIGHTS['sRGB'],N)
  def strength(m,a):return float(np.mean(np.linalg.norm(lab(render(m,a,core),N)-q[core],axis=-1)))
  target=strength(mm['base'],1)
  for n in ['base',best,'P0_axis','P1_GMM','R8_density_metric','adaptive_smooth','direct_regression','guard_union','guard_base']:
   z=mm[n];match=strength(z,3)>=target;a=brentq(lambda a:strength(z,a)-target,0,3) if match else 3;out=render(z,a,np.s_[:,:]);d=lab(out,N)-q;hf=d-gaussian_filter(d,(1,1,0));row=dict(tag=tag,method=n,matched=bool(match),amount=a,core=strength(z,a),mask_mean=float(z.mean()),hf=float(np.sqrt(np.mean(hf**2))),green_dL=float(d[green][...,0].mean()));real.append(row);print(row,flush=True)
   if n in ['base','adaptive_smooth',best,'R8_density_metric','guard_union','guard_base']:
    for suff,img in [('edit',np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055)),('mask',z)]:Image.fromarray(np.uint8(np.round(np.clip(img,0,1)*255))).save(P/f'{tag}_{n}_{suff}.png')
 result['real']=real;result['elapsed']=time.time()-start;(P/'results.json').write_text(json.dumps(result,indent=2));print('done',result['elapsed'],flush=True)
if __name__=='__main__':main()
