import json,time
import numpy as np
from network import *
from output_mapping import perceptual_y,WEIGHTS
from PIL import Image

def screened(x,spots):
 p,r,pr,c=maps(x,spots);L=local_matrix(x);R=remote_matrix(x)
 # Screen unsupported graph modes with ordinary color selector. Weight relative
 # to median graph diagonal; fixed before this comparison, not tuned.
 return solve(L+R,x.shape[:2],spots,p,.1*np.ones_like(p))
rows=[]
for kind in ['flat','textured','near','islands','third','local_intent']:
 for i in range(24,28):
  x,F,B,a,spots,other=fixture(kind,i);m=screened(x,spots);rows.append(dict(kind=kind,seed=i,**metrics(x,F,a,m,other)))
 print(kind,np.mean([z['mae'] for z in rows if z['kind']==kind]),flush=True)
real=[]
for tag,sp,neg,mode in [('yellow',(58,135),(67,68),'L+'),('red',(48,81),(69,46),'hue'),('glass',(45,110),(76,60),'L+')]:
 s=np.array(Image.open(P/f'{tag}_original.png'))/255.;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);m=screened(x,[(*sp,1),(*neg,0)]);out=perceptual_y(x+m[...,None]*edit(x,mode),WEIGHTS['sRGB'],N);out=np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055)
 for v,suffix in [(m,'mask'),(out,'edit')]:Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(P/f'{tag}_screened_{suffix}.png')
 real.append(dict(tag=tag,selected=float((m>.5).mean()),mean=float(m.mean()),spot_value=float(m[sp]),neg_value=float(m[neg])));print(real[-1],flush=True)
(P/'screened.json').write_text(json.dumps(dict(rows=rows,real=real),indent=2))
