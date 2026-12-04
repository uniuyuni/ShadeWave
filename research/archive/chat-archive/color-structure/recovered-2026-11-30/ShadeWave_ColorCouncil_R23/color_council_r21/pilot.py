import sys,json,itertools,pathlib,time
import numpy as np
from scipy.optimize import minimize
P=pathlib.Path(__file__).parent
for d in ['color_selection_p3','color_council_r6','color_council_r8','color_council_r10_19','color_council_r20']:sys.path.insert(0,str(P.parent/d))
from network import fixture,local_matrix,remote_matrix,solve,maps,lch
from audit import scene
from geometry import crossing,selections
from experiment import selectors
from selection import seed,baseline,fit,adaptive
from protected import estimate3,distribution_protection
from evidence import evidence
from auto import palette,assign,simplex

def methods(x,spots):
 i,j,_=spots[0];q=lch(x);a,s=seed(q,j,i);base=baseline(q,a,s);f=fit(q,a,s);out={'base':base,'P0_axis':adaptive(q,a,s,f),'P0_guard':adaptive(q,a,s,f,True)}
 b,g,w,F,B,c,direct,w3,conf,info=estimate3(x,j,i);out.update(P1_GMM=g,P2_projection=w,P3_spatial=w3)
 out['P3_distribution']=distribution_protection(x,j,i,4,b,g,F,B,c,info)[2]
 for k in ['geometry','density']:
  p,_=palette(x,k);active=assign(x,p,[spots[0]]);out['R3_'+k]=simplex(x,p)[...,active].sum(-1)
 z,_,_=selectors(x,(i,j));out.update({f'R8_{k}':z[k] for k in ['patch_rbf','local_metric','density_metric','density_state']})
 out.update({f'R16_{k}':v for k,v in selections(x,(i,j)).items() if k!='base'})
 for k,v in out.items():assert np.isfinite(v).all(),k
 signed={}
 if len(spots)>1:
  _,r,pr,c=maps(x,spots);L=local_matrix(x);R=remote_matrix(x);signed={'signed_ratio':r,'R6_bounded':evidence(x,spots)[0],'R6_global':evidence(x,spots,False)[0]}
  for k,M in [('R4_local',L),('R5_dual',L+R)]:
   try:signed[k]=solve(M,x.shape[:2],spots)
   except RuntimeError:signed[k]=None
  signed['signed_base']=base
 return out,signed

def combine(rows,group):
 usable=[r for r in rows if group in r and all(v is not None for v in r[group].values())];names=list(usable[0][group]);train=[r for r in usable if r['seed']<102];test=[r for r in usable if r['seed']>=102]
 def stack(rs):return np.concatenate([np.stack([r[group][k].ravel()-r['a'].ravel() for k in names],axis=1) for r in rs])
 A=stack(train);B=stack(test);loss=lambda a:np.mean(np.abs(a),axis=0);err=loss(A);pairs=list(itertools.combinations(range(len(names)),2));pair=min(pairs,key=lambda ij:np.mean(abs(A[:,ij].mean(1))));
 def obj(w):return np.mean(np.sqrt((A@w)**2+1e-8))
 opt=minimize(obj,np.ones(len(names))/len(names),method='SLSQP',bounds=[(0,1)]*len(names),constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],options={'maxiter':100,'ftol':1e-9});w=opt.x
 E=np.array([[np.mean(abs(r[group][k]-r['a'])) for k in names] for r in test]);weights={'mean':np.ones(len(names))/len(names),'pair':np.eye(len(names))[list(pair)].mean(0),'fit':w,'train_best':np.eye(len(names))[err.argmin()]}
 out={'names':names,'ntrain':len(train),'ntest':len(test),'train_mae':dict(zip(names,err.tolist())),'test_mae':dict(zip(names,loss(B).tolist())),'test_by_kind':{},'fit_success':bool(opt.success),'weights':{k:dict(zip(names,v.tolist())) for k,v in weights.items()},'test_blends':{k:float(np.mean(abs(B@v))) for k,v in weights.items()},'image_mae_corr':np.corrcoef(E.T).tolist(),'pixel_error_corr':np.corrcoef(B.T).tolist(),'oracle_best_per_image':float(E.min(1).mean()),'oracle_best_per_pixel':float(np.abs(B).min(1).mean())}
 for kind in sorted(set(r['kind'] for r in test)):
  C=stack([r for r in test if r['kind']==kind]);out['test_by_kind'][kind]=dict(zip(names,loss(C).tolist()))|{k:float(np.mean(abs(C@v))) for k,v in weights.items()}
 return out

def main():
 rows=[];fails=[];start=time.time()
 for i in range(100,104):
  for k in ['flat','textured','near','islands','third','local_intent','crossing','material']:
   if k=='crossing':x,F,B,a,spots,_=crossing(i)
   elif k=='material':_,x,F,B,a=scene(k,i);spots=[(22,25,1)]
   else:x,F,B,a,spots,_=fixture(k,i)
   try:
    m,s=methods(x,spots);r={'kind':k,'seed':i,'a':a,'positive':m};
    if s:r['signed']=s
    rows.append(r); print(i,k,'ok',flush=True)
   except Exception as e:fails.append([i,k,repr(e)]);print(i,k,repr(e),flush=True)
 out={'positive':combine(rows,'positive'),'signed':combine(rows,'signed'),'failures':fails,'signed_solver_failures':[[r['seed'],r['kind'],k] for r in rows for k,v in r.get('signed',{}).items() if v is None],'elapsed':time.time()-start};(P/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:{j:v[j] for j in ['ntrain','ntest','test_mae','test_blends','oracle_best_per_image']} for k,v in out.items() if k in ['positive','signed']},indent=2),flush=True)
if __name__=='__main__':main()
