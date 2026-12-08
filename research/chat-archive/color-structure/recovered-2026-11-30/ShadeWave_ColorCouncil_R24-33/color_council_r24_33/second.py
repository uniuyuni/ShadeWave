from pathlib import Path
exec((Path(__file__).resolve().parent/'common.py').read_text())
import joblib
em,rm,D,mu,sd,temp,sig=joblib.load(P/'models.joblib');R=json.loads((P/'results.json').read_text())
# R27 signed controls
rows=[];fails=[]
for k in ['flat','near','textured','islands','third','local_intent']:
 for i in range(200,204):
  x,F,B,a,spots,_=fixture(k,i)
  try:
   m,s=f.p.methods(x,spots);v={n:mae(w,a) for n,w in s.items() if w is not None};fails.extend([[k,i,n] for n,w in s.items() if w is None]);v['signed_mean']=mae(np.mean([w for n,w in s.items() if n!='signed_base' and w is not None],axis=0),a)
   if s['R4_local'] is not None:
    from evidence import evidence
    b,unknown,_=evidence(x,spots);v['evidence_local']=mae((1-unknown)*b+unknown*s['R4_local'],a)
   rows.append(dict(kind=k,seed=i,mae=v))
  except Exception as e:fails.append([k,i,repr(e)])
keys=sorted(set(k for r in rows for k in r['mae']));R['R27']={'rows':rows,'failures':fails,'mae':{k:float(np.mean([r['mae'][k] for r in rows if k in r['mae']])) for k in keys},'counts':{k:sum(k in r['mae'] for r in rows) for k in keys}};log('R27',R['R27']['mae'],fails);save()
# R28 independent R20 classifiers
A,y=en.dataset(2020,80);A=en.extract(A);ms=[en.model().fit(A[:,q],y) for q in en.cols]
def probability(x):
 h,w=x.shape[:2];pad=np.pad(x,((16,16),(16,16),(0,0)),mode='reflect');yi=np.unique(np.r_[np.arange(0,h,8),h-1]);xi=np.unique(np.r_[np.arange(0,w,8),w-1]);ff=en.extract([pad[i:i+33,j:j+33] for i in yi for j in xi]);ps=np.stack([m.predict_proba(ff[:,q])[:,1] for m,q in zip(ms,en.cols)],-1);p=ps.mean(1).reshape(len(yi),len(xi));Y,X=np.indices((h,w));return RegularGridInterpolator((yi,xi),p)((Y,X))
SOURCES=['coffee','chelsea','astronaut','rocket','immunohistochemistry','hubble_deep_field']
def srgb(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
textures={n:srgb(getattr(data,n)().astype(float)/255) for n in SOURCES}
def natural(i,kind):
 rng=np.random.default_rng(54001+i);h,w=44,72;y,x=np.indices((h,w));n=SOURCES[i%len(SOURCES)];n2=SOURCES[(i+3)%len(SOURCES)]
 def crop(n):
  z=textures[n];hh=int(rng.integers(70,120));ww=int(hh*w/h);j=int(rng.integers(0,z.shape[0]-hh+1));k=int(rng.integers(0,z.shape[1]-ww+1));return resize(z[j:j+hh,k:k+ww],(h,w,3),anti_aliasing=True,preserve_range=True)
 F=crop(n);B=crop(n2);u=x-36+4*np.sin(y/6);v=y-22
 if kind=='natural_pure':a=np.ones((h,w));obs=F.copy();spot=(22,25)
 else:
  hard=((u*u+v*v<18**2)&(u*u+v*v>8**2)) if kind=='natural_ring' else (u<0);a=gf(hard.astype(float),float(rng.uniform(1,3)));obs=a[...,None]*F+(1-a[...,None])*B;spot=tuple(np.unravel_index(np.argmax(a),a.shape))
 obs+=rng.normal(0,.0008,obs.shape);return record(obs,F,a,spot,kind,i)
sets={};errors=[]
for group,ks,ss in [('test',K,range(182,184)),('shift',V,range(183,185)),('challenge',C,range(193,195)),('natural',['natural_edge','natural_ring','natural_pure'],range(210,214))]:
 sets[group]=[]
 for k in ks:
  for i in ss:
   try:sets[group].append(prepare(natural(i,k) if group=='natural' else build(k,i)))
   except Exception as e:errors.append([group,k,i,repr(e)])
 log('component fixtures',group,len(sets[group]),errors)
# R28–31 classifier evidence and actual displacement tests. Patch scores are not calibrated probabilities.
rows=[];pr=[]
for group in sets:
 for r in sets[group]:
  x,F,a=r['x'],r['F'],r['a'];mm,g,guard=masks(r);p=probability(x);w=mm['region_route'];row=dict(group=group,kind=r['k'],seed=r['i'],mae={k:mae(v,a) for k,v in mm.items()},rgb={},prob_mean=float(p.mean()));mix=(a>.05)&(a<.95);pure=(a>.999)
  pr.append(dict(group=group,kind=r['k'],mix=float(p[mix].mean()) if mix.any() else None,pure=float(p[pure].mean()) if pure.any() else None))
  for mode in MODES:
   target=a[...,None]*edit(F,mode);d=w[...,None]*edit(x,mode);c=old.component(x,w,mode);e=d+p[...,None]*(c-d)
   variants={'base':mm['base'][...,None]*edit(x,mode),'palette':mm['palette'][...,None]*edit(x,mode),'global_component':old.component(x,mm['global_route'],mode),'region_direct':d,'region_component':c,'region_classifier':e,'region_postguard':e*guard[...,None],'r22_guard':mm['r22_guard'][...,None]*edit(x,mode)}
   for n,v in variants.items():row['rgb'].setdefault(n,{})[mode]=rms(v-target)
  rows.append(row)
 log('R31',group,len([r for r in rows if r['group']==group]))
R['R28_31']={'rows':rows,'failures':errors,'probability':pr,'mae':agg(rows,'mae'),'rgb':{group:{n:{m:float(np.mean([r['rgb'][n][m] for r in rows if r['group']==group])) for m in MODES} for n in rows[0]['rgb']} for group in sets if sets[group]}};save()
# R32 interpolation stability
rows=[]
for r in sets['test'][::2]:
 try:
  mm,g,_=masks(r);x=r['x'];sp=r['spot'];big=zoom(x,(2,2,1),order=1);F=zoom(r['F'],(2,2,1),order=1);a=zoom(r['a'],(2,2),order=1);spot=tuple(round(z*(s-1)/(t-1)) for z,s,t in zip(sp,big.shape[:2],x.shape[:2]));b=prepare(record(big,F,a,spot,r['k'],r['i']));bm,_,_=masks(b);row={'kind':r['k'],'change':{n:mae(resize(bm[n],x.shape[:2],preserve_range=True,anti_aliasing=True),mm[n]) for n in ['base','palette','global_route','region_route']}};rows.append(row);log('R32',row)
 except Exception as e:log('R32 failure',r['k'],repr(e))
R['R32']={'rows':rows,'mean':{n:float(np.mean([r['change'][n] for r in rows])) for n in rows[0]['change']}};save()
# R33 actual photos: regression only, intensity matching
rows=[]
for tag,sp,mode in [('yellow',(.55,.85),'L+'),('red',(.45,.51),'hue'),('glass',(.42,.69),'L+')]:
 s=np.asarray(Image.open(P.parent/'color_council_r8'/f'{tag}_original.png').convert('RGB'))/255.;x=srgb(s);h,w=x.shape[:2];spot=(round(sp[0]*(h-1)),round(sp[1]*(w-1)));t=time.time();r=prepare(record(x,x,np.zeros((h,w)),spot,tag,0));mm,g,guard=masks(r);p=probability(x);w=mm['region_route'];d=w[...,None]*edit(x,mode);c=old.component(x,w,mode);e=d+p[...,None]*(c-d);q=lab(x,N);core=np.s_[spot[0]-3:spot[0]+4,spot[1]-3:spot[1]+4];green=np.s_[int(.48*h):int(.54*h),int(.43*x.shape[1]):int(.49*x.shape[1])]
 variants={'base':mm['base'][...,None]*edit(x,mode),'palette':mm['palette'][...,None]*edit(x,mode),'r22_guard':mm['r22_guard'][...,None]*edit(x,mode),'region_direct':d,'region_component':c,'region_classifier':e,'region_postguard':e*guard[...,None]}
 def render(D,k,roi):return perceptual_y(x[roi]+k*D[roi],WEIGHTS['sRGB'],N)
 def strength(D,k):return float(old.norm(lab(render(D,k,core),N)-q[core]).mean())
 target=strength(variants['base'],1)
 for n,D1 in variants.items():
  matched=strength(D1,3)>=target;k=brentq(lambda k:strength(D1,k)-target,0,3) if matched else 3;out=render(D1,k,np.s_[:,:]);dd=lab(out,N)-q;hf=dd-gf(dd,(1,1,0));row=dict(tag=tag,method=n,matched=bool(matched),amount=k,core=strength(D1,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf));rows.append(row);im=np.where(out<=.0031308,12.92*out,1.055*np.maximum(out,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(im,0,1)*255))).save(P/f'{tag}_{n}.png')
 log('R33',tag,'seconds',time.time()-t,rows[-7:]);R['R33']=rows;save()
R['elapsed_second']=time.time()-start;save();log('complete',R['elapsed_second'])
