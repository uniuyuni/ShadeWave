from acm_confidence_v3_benchmark import *
h,w=128,192;y,t=np.mgrid[:h,:w];F=lin(np.array([.72,.64,.18]));M=np.ones((h,w),np.float32);s=w/1024
rows=[]
for name,field in [('flat',np.zeros((h,w))),('illumination',.12*np.sin(t/35)),('slow_chroma',.04*np.tanh((t-96)/24)),('slow_chroma_sine',.04*np.sin(t/32+y/25))]:
 rng=np.random.default_rng(42)
 x=np.broadcast_to(F,(h,w,3)).copy()
 if name=='illumination':x*=1+field[...,None]
 else:x+=field[...,None]*np.array([1,-.5,.1])
 x=np.clip(x+rng.normal(0,.001,x.shape),0,1).astype(np.float32)
 f,b,p,g,info=auto_anchors(x,M,s);c,d=confidence(x,M,s,f,b)
 rows.append(dict(scene=name,confidence=c,**d,prior_p05=float(np.quantile(p,.05)),prior_p95=float(np.quantile(p,.95))))
print(json.dumps(rows,indent=2));Path(__file__).with_name('acm_confidence_v3_counterexamples.json').write_text(json.dumps(rows,indent=2))
