import sys,time,json
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'color_council_r23'))
import run as old
f=old.f
import numpy as np
from scipy.ndimage import gaussian_filter as gf,uniform_filter as uf,zoom
from scipy.spatial.distance import cdist
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import ExtraTreesRegressor
from PIL import Image
from network import lab,N,edit,fixture
from output_mapping import perceptual_y,WEIGHTS
import ensemble as en
from skimage import data
from skimage.transform import resize
R={};start=time.time();MODES=['L+','C+','hue','extreme'];K=['flat','textured','near','islands','third','crossing','material'];V=['novel_ring','novel_near','novel_texture','novel_material'];C=['stripe','three','pure_gradient','thin_near']
def save(): (P/'results.json').write_text(json.dumps(R,indent=2,allow_nan=False))
def log(*a):print(*a,flush=True)
def mae(w,a):return float(np.mean(abs(w-a)))
def rms(x):return float(np.sqrt(np.mean(x*x)))
def model(seed=22):return ExtraTreesRegressor(n_estimators=24,max_depth=12,min_samples_leaf=25,n_jobs=3,random_state=seed)
def record(x,F,a,spot,k,i):
 m,_=f.p.methods(x,[(*spot,1)]);return dict(k=k,i=i,x=x,F=F,a=a,spot=spot,m=m,w=np.stack(list(m.values()),-1),f=f.features(x,m,spot))
def build(k,i):
 if k in C:r=old.challenge(k,i);sp=np.unravel_index(np.argmax(r['a']),r['a'].shape) if k!='pure_gradient' else (22,25)
 else:
  r=f.build(k,i);sp=(22,25) if k in ['material','novel_material'] else (np.unravel_index(np.argmax(r['a']),r['a'].shape) if k.startswith('novel') else (f.p.crossing(i)[4][0][:2] if k=='crossing' else f.p.fixture(k,i)[4][0][:2]))
 r['spot']=sp;return r
def prepare(r):
 w=r['w'];v=r['f'];e=em.predict(v.reshape(-1,v.shape[-1])).reshape(w.shape);u=np.exp(-(e-e.min(-1,keepdims=True))/.015);u/=u.sum(-1,keepdims=True);r['adapt']=np.sum(w*gf(u,(1,1,0)),axis=-1);r['dist']=float(cdist(((old.desc(r)-mu)/sd)[None],D).min()/np.sqrt(D.shape[1]));t=old.smooth((r['dist']-1)/.8);r['global']=(1-t)*r['adapt']+t*r['m']['R3_geometry'];return r
def regionf(r):
 a=r['adapt'];b=r['m']['R3_geometry'];z=np.concatenate([r['f'],a[...,None],b[...,None],abs(a-b)[...,None]],-1);return np.concatenate([z,uf(z,(9,9,1)),np.sqrt(np.maximum(uf(z*z,(9,9,1))-uf(z,(9,9,1))**2,0)),np.full((*a.shape,1),r['dist'])],-1).astype('float32')
def pred(r):
 ff=regionf(r);return rm.predict(ff.reshape(-1,ff.shape[-1])).reshape(r['a'].shape)
def masks(r):
 a=r['adapt'];b=r['m']['R3_geometry'];g=old.smooth(.5+pred(r)/(2*temp));gs=gf(g,sig);zz=(1-gs)*a+gs*b;guard=1-(1-r['m']['P0_axis'])*(1-r['m']['R8_density_metric']);return dict(base=r['m']['base'],palette=b,adaptive=a,global_route=r['global'],local_route=(1-g)*a+g*b,region_route=zz,region_guard=zz*guard,r22_guard=a*guard),gs,guard
def agg(rows,key):
 out={}
 for group in sorted(set(r['group'] for r in rows)):
  x=[r for r in rows if r['group']==group];out[group]={k:float(np.mean([r[key][k] for r in x])) for k in x[0][key]}
 return out
# Shared old seed implementation had an empty-chroma-patch NaN. Preserve existing outputs when valid, floor fallback only when empty.
import selection
old_seed=selection.seed
seed_fallbacks=[]
def safe_seed(q,x,y):
 a=q[y,x].copy();v=q[max(0,y-6):y+7,max(0,x-6):x+7].reshape(-1,3);v=v[(v[:,1]>=.008)&(abs(selection.diff(v[:,2],a[2]))<=40)]
 if len(v)==0:
  seed_fallbacks.append([int(x),int(y)]);return a,np.array([.06,.035,12.])
 return old_seed(q,x,y)
for mod in list(sys.modules.values()):
 if getattr(mod,'__dict__',{}).get('seed') is old_seed:mod.seed=safe_seed
sets={};failures=[]
for name,ks,ss in [('train',K,range(120,125)),('route_train',K,range(170,173)),('route_shift',V,range(170,174)),('val',K,range(174,176)),('val_shift',V,range(174,176)),('test',K,range(180,184)),('shift',V,range(180,185)),('challenge',C,range(190,195))]:
 sets[name]=[]
 for k in ks:
  for i in ss:
   try:sets[name].append(build(k,i))
   except Exception as e:failures.append([name,k,i,repr(e)]);log('failure',failures[-1])
 log('build',name,len(sets[name]))
X=np.concatenate([r['f'].reshape(-1,r['f'].shape[-1])[::5] for r in sets['train']]);E=np.concatenate([abs(r['w']-r['a'][...,None]).reshape(-1,r['w'].shape[-1])[::5] for r in sets['train']]);em=model().fit(X,E);D=np.array([old.desc(r) for r in sets['train']]);mu=D.mean(0);sd=np.maximum(D.std(0),.01);D=(D-mu)/sd
for n in sets:
 if n!='train':sets[n]=[prepare(r) for r in sets[n]]
rt=sets['route_train']+sets['route_shift'];X=np.concatenate([regionf(r).reshape(-1,regionf(r).shape[-1])[::4] for r in rt]);Y=np.concatenate([(abs(r['adapt']-r['a'])-abs(r['m']['R3_geometry']-r['a'])).ravel()[::4] for r in rt]);rm=model(25).fit(X,Y)
val=sets['val']+sets['val_shift'];pp=[pred(r) for r in val];choices=[]
for t in [.02,.05,.1,.2]:
 for s in [0,1,3,6]:
  loss=[]
  for r,p in zip(val,pp):
   g=gf(old.smooth(.5+p/(2*t)),s);loss.append(mae((1-g)*r['adapt']+g*r['m']['R3_geometry'],r['a']))
  choices.append([float(np.mean(loss)),t,s])
_,temp,sig=min(choices);R['calibration']={'n':len(val),'route_train':len(rt),'choices':choices,'chosen':[temp,sig]};log('calibration',min(choices));save()
rows=[]
for group in ['test','shift','challenge']:
 for r in sets[group]:
  mm,g,guard=masks(r);rows.append(dict(group=group,kind=r['k'],seed=r['i'],mae={k:mae(v,r['a']) for k,v in mm.items()},palette_use=float(g.mean())))
R['build_failures']=failures;R['seed_fallback_calls']=seed_fallbacks;R['R24_26']={'rows':rows,'mae':agg(rows,'mae')};log('R24-26',R['R24_26']['mae']);save()
# Save only fitted models, not all image arrays (original full-state save timed out).
import joblib
joblib.dump((em,rm,D,mu,sd,temp,sig),P/'models.joblib',compress=0)
