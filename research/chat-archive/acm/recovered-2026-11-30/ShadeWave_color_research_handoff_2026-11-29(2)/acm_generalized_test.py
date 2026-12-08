import numpy as np,json
from scipy.special import ndtr
from acm_generalized import *
from acm_generalized import _upper
from acm_mixture_candidate import lin
# Moderate chroma endpoints in OKLab; convert to interior linear RGB, check explicitly.
y,x=np.mgrid[:72,:120];a=ndtr((x-60-8*np.sin(y/13))/7);M=np.ones(a.shape,np.float32);rng=np.random.default_rng(17)
rows=[]
for cat,theta in zip(NAMES,ANGLES):
    v=np.deg2rad(theta); F=rgb(np.array([.63,.085*np.cos(v),.085*np.sin(v)]));
    for bg in ['opponent','near','same']:
        t=v+{'opponent':np.pi,'near':.08,'same':0}[bg]; B=rgb(np.array([.61 if bg!='same' else .63,.085*np.cos(t),.085*np.sin(t)]))
        I=a[...,None]*F+(1-a[...,None])*B; obs=(I+rng.normal(0,.0008,I.shape)).astype(np.float32)
        assert obs.min()>0 and obs.max()<1
        for edit,params in [('L+',(.8,0,0)),('L-',(-.8,0,0)),('C+', (0,.8,0)),('C-',(0,-.8,0)),('h+', (0,0,.8)),('h-',(0,0,-.8))]:
            ideal=rgb(target(lab(F),*params)); truth=a[...,None]*(ideal-F)
            for mode in ['category','category_normalized','projection']:
                if mode=='category_normalized':
                    q=lab(obs); ci=NAMES.index(cat); p=np.clip(scores(q)[...,ci]/max(float(scores(lab(F))[ci]),1e-9),0,1); d=rgb(target(q,*params))-obs; z=obs+np.minimum(p,_upper(obs,d,M,(0,1)))[...,None]*d; info={'mode':mode}
                else: z,info=apply(obs,M,cat,*params,bounds=(0,1),mode=mode)
                e=z-obs-truth;rows.append(dict(cat=cat,bg=bg,edit=edit,mode=mode,used=info['mode'],fallback=info.get('fallback'),rmse=float(np.sqrt(np.mean(e*e))),gradient_rmse=float(np.sqrt((np.mean(np.diff(e,axis=0)**2)+np.mean(np.diff(e,axis=1)**2))/2)),gamut=float(max(0,-z.min(),z.max()-1))))
# exact no-op, zero mask, extended signed float, alternate linear basis covariance
I=np.array([[[-.04,.4,1.4],[.2,.4,.5]]],np.float32);m=np.ones(I.shape[:2],np.float32)
assert np.array_equal(apply(I,m,'blue')[0],I);assert np.array_equal(apply(I,m*0,'blue',dl=.5)[0],I)
z,_=apply(I,m,'blue',dl=.5,mode='category');assert np.isfinite(z).all() and z.max()>1 and z.min()<0
# ProPhoto D50 -> XYZ D50 -> Bradford D65 -> linear sRGB; rounded standard matrices
A=np.array([[3.2404542,-1.5371385,-.4985314],[-.969266,1.8760108,.041556],[.0556434,-.2040259,1.0572252]])@np.array([[.9555766,-.0230393,.0631636],[-.0282895,1.0099416,.0210077],[.0122982,-.020483,1.3299098]])@np.array([[.7976749,.1351917,.0313534],[.2880402,.7118741,.0000857],[0,0,.8252100]])
F=rgb(np.array([.63,-.07,.05]));B=rgb(np.array([.61,.04,-.06]));I=(a[...,None]*F+(1-a[...,None])*B).astype(np.float32);P=(I@np.linalg.inv(A).T).astype(np.float32)
errs={}
for mode in ['category','projection']:
    z,info=apply(I,M,'green',dl=.5,dc=.3,hue=.2,mode=mode);p,inf=apply(P,M,'green',dl=.5,dc=.3,hue=.2,mode=mode,to_srgb=A);errs[mode]=float(np.max(np.abs(z-p@A.T)))
assert max(errs.values())<.001
flat=np.broadcast_to(F,(24,32,3)).astype(np.float32).copy();_,info=apply(flat,np.ones(flat.shape[:2]),'green',dl=.5);assert info['mode']=='category'
res={'rows':rows,'checks':{'exact_noop':True,'zero_mask':True,'signed_extended':True,'basis_max_error':errs,'uniform_fallback':info}}
open('acm_generalized_results.json','w').write(json.dumps(res,indent=2));
for bg in ['opponent','near','same']:
 for mode in ['category','category_normalized','projection']:
    r=[v for v in rows if v['bg']==bg and v['mode']==mode];print(bg,mode,len(r),np.mean([v['rmse'] for v in r]),np.mean([v['gradient_rmse'] for v in r]),sum(v['used']=='projection' for v in r),max(v['gamut'] for v in r))
print('checks',res['checks'])
for cat in NAMES:
 r=[v for v in rows if v['cat']==cat and v['bg']=='opponent'];print(cat,[(mode,round(np.mean([v['rmse'] for v in r if v['mode']==mode]),6)) for mode in ['category','category_normalized','projection']])
