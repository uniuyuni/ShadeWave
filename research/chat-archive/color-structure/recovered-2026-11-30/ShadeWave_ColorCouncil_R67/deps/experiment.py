from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter as gf, distance_transform_edt
from PIL import Image
import json,sys
from audit import edit,scene
from output_mapping import radial,WEIGHTS
from selection import seed,coordinates,smooth
from network import lch
W=WEIGHTS['sRGB']; out=Path(__file__).parent

def endpoints(x,m,sigma):
    # Pure-color proxies, not verified physical layers. Normalized local averages with nearest-seed fallback.
    fields=[]; distances=[]
    for weight in [smooth((m-.72)/.23),smooth((.18-m)/.15)]:
        good=weight>.5
        if not good.any(): raise ValueError('no endpoint seeds')
        dist,idx=distance_transform_edt(~good,return_indices=True)
        den=gf(weight,sigma); fallback=x[tuple(idx)]; fallback=gf(fallback,(sigma/3,sigma/3,0))
        p=np.stack([gf(x[...,j]*weight,sigma) for j in range(3)],-1)
        fields.append((p+.002*fallback)/(den[...,None]+.002));distances.append(dist)
    F,B=fields; d=F-B; a=np.clip(np.sum((x-B)*d,axis=-1)/(np.sum(d*d,axis=-1)+1e-8),0,1)
    residual=np.linalg.norm(x-B-a[...,None]*d,axis=-1); separation=np.linalg.norm(d,axis=-1)
    conf=np.exp(-.5*(residual/(.035+.15*separation))**2)*smooth(separation/.12)*np.exp(-.5*(np.maximum(*distances)/(3*sigma))**2)
    # Retain direct edit in pure cores, and outside locally supported mixing paths.
    gate=conf*smooth((1-m)/.15)*smooth(a/.06)
    return F,a,gate

def delta(x,m,mode,sigma):
    F,a,g=endpoints(x,m,sigma); direct=m[...,None]*edit(x,mode); comp=a[...,None]*edit(F,mode)
    return direct+g[...,None]*(comp-direct),a,g

def render(x):
    o=radial(x,W); v=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,0)**(1/2.4)-.055);return np.uint8(np.rint(np.clip(v,0,1)*255))

def save(name,t,crop=None):
    im=Image.fromarray(render(t));im.save(out/(name+'.png')); 
    if crop:im.crop(crop).save(out/(name+'_crop.png'))

def synthetic():
    rows={}
    for kind in ['flat','textured','near','material']:
        for i in range(6):
            x,z,F,B,a=scene(kind,i); q=lch(z); aa,s=seed(q,5,22); zz=coordinates(q,aa,s);m=np.exp(-.5*(zz[...,1]**2+zz[...,2]**2))*smooth((q[...,1]-.005)/.025)
            for mode in ['L+','C+','hue','extreme']:
                truth=a[...,None]*edit(F,mode); direct=m[...,None]*edit(z,mode); oracle=a[...,None]*edit(z,mode)
                try: est,_,_=delta(z,m,mode,7)
                except ValueError: est=direct
                for name,d in [('direct',direct),('oracle_alpha',oracle),('estimated',est),('oracle_components',truth)]:
                    rows.setdefault((kind,mode,name),[]).append(float(np.mean(abs(d-truth))))
    return {'/'.join(k):float(np.mean(v)) for k,v in rows.items()}
if __name__=='__main__':
    syn=synthetic(); (out/'synthetic.json').write_text(json.dumps(syn,indent=2));print('synthetic done',flush=True)
    exec((out/'base.py').read_text().split('for name,r in')[0])
    # Base script supplies exact R47 selection and image. H image is a separate previous result.
    rows={}
    for name,sigma in [('Q_components24',24),('R_components64',64)]:
        d,a,g=delta(x,mask,'L+',sigma); result=x+3*d;save(name,result,crop)
        Image.fromarray(np.uint8(a*255)).save(out/(name+'_alpha.png'));Image.fromarray(np.uint8(g*255)).save(out/(name+'_gate.png'))
        rows[name]={'mean_gate':float(g.mean()),'white_count':int(np.all(render(result)==255,axis=-1).sum()),'mean_alpha':float(a.mean())};print(name,rows[name],flush=True)
    save('A_direct',t,crop);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
