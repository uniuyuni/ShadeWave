from council import *
# 1. H1 duplicate samples: same edit, duplicate a palette vertex; test on
# an overcomplete palette where weights are ambiguous. Known exact anchors.
rows=[]
for i in range(8):
 x,t,l,c,active,p,a=fixture('five_ambiguous',i)
 ds=np.array([delta(z) if k in active else np.zeros(3) for k,z in enumerate(p)])
 d1=simplex(x,p)@ds
 d2=simplex(x,np.vstack([p,p[4]]))@np.vstack([ds,ds[4]])
 rows.append(float(np.sqrt(np.mean((d1-d2)**2))))
# 2. If entire single material selected, per-pixel nonlinear transform is exact
# by definition. This is oracle intent, not automatic selection.
material=[]
for i in range(8):
 x,t,*_=fixture('material',i);material.append(metrics(x,delta(x,True),t)['rmse'])
# 3. Affine identity under true mixtures; random signed/extended anchors.
rng=np.random.default_rng(73923);errors=[]
for i in range(100):
 p=rng.uniform(-.3,2,(4,3));w=rng.dirichlet(np.ones(4),size=200);A=rng.normal(0,.2,(3,3));b=rng.normal(0,.1,3)
 errors.append(float(np.max(abs((w@p)@A+b-w@(p@A+b)))))
# 4. Inspect finite/range of unconstrained output for every candidate.
x,t,l,c,active,p,a=fixture('signed_hdr',0);ds=np.array([delta(z) if k in active else np.zeros(3) for k,z in enumerate(p)])
outputs={'input':x,'H1':x+simplex(x,p)@ds,'H2':x+affine_field(x,l,p,ds)}
summary={'duplicate_h1_displacement_rmse_mean':float(np.mean(rows)),'duplicate_h1_rmse_each':rows,'material_oracle_rmse_mean':float(np.mean(material)),'affine_mixture_max_abs_error':max(errors),'affine_cases':100,'extended_range':{k:[float(v.min()),float(v.max()),bool(np.isfinite(v).all())] for k,v in outputs.items()}}
(P/'controls.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
