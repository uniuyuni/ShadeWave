import numpy as np,json
from pathlib import Path
from curve_field import Field,lab_curve,direct,chroma_weight
from selection import baseline,seed,diff,smooth,fit,adaptive
from gamut_reference import rgb,N
P=Path(__file__).parent
# Independent intent fixtures: broad label from simulated hue groups, narrow continuous target from independent random widths.
rows=[]
for i in range(32):
 r=np.random.default_rng(81723+i);H,W=64,112;yy,xx=np.indices((H,W));ang=r.uniform(0,360);gap=r.uniform(18,65);L=.24+.61*yy/(H-1);C=.035+.125*xx/(W-1);h=ang+np.where(xx<W//2,0,gap)+r.normal(0,r.uniform(1,4),(H,W));q=np.stack([L,C,h%360],-1);sp=(int(r.integers(17,47)),int(r.integers(17,42)));a,s=seed(q,sp[1],sp[0]);broad=(xx<W//2).astype(float);narrow=broad*np.exp(-.5*((L-a[0])/r.uniform(.065,.12))**2-.5*((C-a[1])/r.uniform(.025,.055))**2-.5*(diff(h,a[2])/r.uniform(9,18))**2)
 for name,m in [('base',baseline(q,a,s)),('chroma_only',chroma_weight(q,a,s)),('hue_only',np.exp(-.5*(diff(q[...,2],a[2])/s[2])**2)*smooth((q[...,1]-.005)/.025)),('axis_guard',adaptive(q,a,s,fit(q,a,s),True))]:
  for intent,gt in [('broad',broad),('narrow',narrow)]:rows.append(dict(seed=i,method=name,intent=intent,mae=float(abs(m-gt).mean())))
for name in ['base','chroma_only','hue_only','axis_guard']:
 print(name,[(i,float(np.mean([r['mae'] for r in rows if r['method']==name and r['intent']==i]))) for i in ['broad','narrow']])
a=np.array([.72,.05,95.]);s=np.array([.06,.035,12.]);c=lab_curve([[0,0],[.72,.1],[1,1]]);q=np.array([[.4,.05,95.],[.72,.05,95.]]);raw=direct(q,a,s,c);sc=Field(a,s,c,mode='scale');p=Field(a,s,c,mode='project');z=np.column_stack((q[:,0],q[:,1]*np.cos(np.deg2rad(q[:,2])),q[:,1]*np.sin(np.deg2rad(q[:,2]))));x=rgb(z,N);out=dict(input=q[:,0].tolist(),input_rgb=x.tolist(),raw=raw.tolist(),scale=sc(q).tolist(),project=p(q).tolist(),weights=baseline(q,a,s).tolist(),unavoidable_delta=float(q[0,0]-(raw[1]-.02*(q[1,0]-q[0,0]))));print(out)
(P/'counter.json').write_text(json.dumps(dict(selection=rows,impossibility=out),indent=2))
# Actual curve comparison plot, no illustrative fabricated data
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
L=np.linspace(0,1,1001);Q=np.column_stack((L,np.full_like(L,.05),np.full_like(L,95.)));fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained');ax.plot(L,L,':',label='Identity');ax.plot(L,direct(Q,a,s,c),label='Weighted curve (current)');ax.plot(L,sc(Q),label='Scale guard');ax.plot(L,p(Q),label='Anchored monotone guard');ax.scatter(q[:,0],raw,s=30,zorder=4);ax.set(xlabel='Input OKLab L',ylabel='Output OKLab L',xlim=(0,1),ylim=(0,1),title='Extreme lightness curve: fixed C=0.05, h=95°');ax.grid(alpha=.18);ax.legend(fontsize=9);fig.savefig(P/'curve_counterexample.png',dpi=150)
