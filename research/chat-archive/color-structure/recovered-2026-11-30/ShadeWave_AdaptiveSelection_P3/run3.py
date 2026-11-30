import numpy as np,json,sys
from pathlib import Path
from PIL import Image
from scipy.special import ndtr
from scipy.optimize import brentq
from protected import *
from selection import adaptive,fit
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent
pairs=[([.80,.43,.025],[.16,.23,.035]),([.75,.49,.025],[.38,.25,.018]),([.65,.38,.05],[.52,.35,.08]),([.28,.45,.06],[.47,.33,.025])];rows=[]
def record(i,tag,x,alpha,px,py):
 base,g,w,F,B,c,direct,w3,c3,info=estimate3(x,px,py);q=lch(x);a,s=seed(q,px,py);axis=adaptive(q,a,s,fit(q,a,s))
 # Known foreground displacement is valid only for the two-component fixtures.
 if tag!='single_material':
  f=np.asarray(pairs[i%4][0]);fq=lab(f,N);ft=fq.copy();ft[0]+=.06;ideal=alpha[...,None]*(rgb(ft,N)-f)
 else:ideal=None
 wj=base if F is None else (1-c)*g+c*np.clip(np.sum((x-B)*(F-B),axis=-1)/np.maximum(np.sum((F-B)**2,axis=-1),1e-12),0,1)
 d4,c4,w4=distribution_protection(x,px,py,4,base,g,F,B,c,info)
 for name,m in [('protected',w3),('joint_fallback',wj),('distribution',w4)]:
  if ideal is not None:
   if name=='protected':v=edit(x,F,B,c3,direct,.06)
   elif name=='distribution':v=edit(x,F,B,c4,d4,.06)
   elif name=='joint_fallback':v=edit(x,F,B,c,g if F is not None else base,.06)
   else:
    l=lab(x,N);l[...,0]+=.06*m;v=rgb(l,N)
   rmse=float(np.sqrt(np.mean((v-x-ideal)**2)))
  else:rmse=None
  line=m[py];truth=alpha[py];ramp=(truth>0)&(truth<1);dr=np.diff(truth);rows.append(dict(pair=i,tag=tag,method=name,displacement_rmse=rmse,mae=float(np.mean(abs(m-alpha))),ramp_mae=float(np.mean(abs(line[ramp]-truth[ramp]))) if np.any(ramp) else None,max_slope_ratio=float(max(abs(np.diff(line)))/max(abs(dr))) if max(abs(dr))>0 else None,target=float(m[alpha>=.999].mean()) if np.any(alpha>=.999) else None,background=float(m[alpha<=.001].mean()) if np.any(alpha<=.001) else None,info=info if name=='protected' else None))
for i,(a,b) in enumerate(pairs):
 rng=np.random.default_rng(510+i);H,W=64,200;alpha=np.clip((145-np.arange(W))/90,0,1);x=alpha[None,:,None]*np.array(a)+(1-alpha[None,:,None])*np.array(b);x=np.broadcast_to(x,(H,W,3)).copy();x+=rng.normal(0,.003,x.shape);x[H//2]=alpha[:,None]*a+(1-alpha[:,None])*b;record(i,'previous',x,np.broadcast_to(alpha,(H,W)),20,H//2)
for i in range(16):
 rng=np.random.default_rng(8100+i);H,W=96,180;yy,xx=np.indices((H,W));a,b=np.array(pairs[i%4]);alpha=ndtr((90+14*np.sin(yy/22)-xx)/(8 if i<8 else 18));tex=.012 if i%2 else 0;bg=b+tex*np.sin(xx[...,None]/9+yy[...,None]/15)*np.array([.7,1,.3]);x=alpha[...,None]*a+(1-alpha[...,None])*bg+rng.normal(0,.0015 if i<8 else .004,(H,W,3));record(i,'independent',x,alpha,20,H//2)
for i in range(4):
 rng=np.random.default_rng(9100+i);H,W=96,180;yy,xx=np.indices((H,W));x=np.broadcast_to([.65,.38,.05],(H,W,3)).copy();
 if i==1:x*= (.8+.4*xx/W)[...,None]
 if i==2:x+=(xx/W-.5)[...,None]*np.array([.10,-.04,.01])
 if i==3:x+=np.tanh((xx-90)/18)[...,None]*np.array([.07,-.03,.008])
 x+=rng.normal(0,.001,(H,W,3));record(i,'single_material',x,np.ones((H,W)),20,H//2)
(P/'synthetic.json').write_text(json.dumps(rows,indent=2))
for tag in ['previous','independent','single_material']:
 for name in ['protected','joint_fallback','distribution']:
  r=[z for z in rows if z['tag']==tag and z['method']==name];print(tag,name,{k:float(np.mean([z[k] for z in r if z[k]!=None])) for k in ['mae','ramp_mae','max_slope_ratio','target','background','displacement_rmse'] if any(z[k]!=None for z in r)},flush=True)
  if name=='protected':print([z['info']['status'] for z in r],flush=True)
