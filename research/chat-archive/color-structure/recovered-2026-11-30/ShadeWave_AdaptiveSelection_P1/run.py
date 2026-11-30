import numpy as np,json,sys
from pathlib import Path
from PIL import Image
from selection import *
from mixture import fit3
from fixtures import synth,met
from gamut_reference import SPACES,lab,rgb
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent

def joint(case,rng):
    H,W=80,120; cut=24 if case==2 else 60; t=np.indices((H,W))[1]<cut
    q=np.empty((H,W,3)); z=rng.normal(size=t.sum()); z2=rng.normal(size=(~t).sum())
    cfg=[(.62,.13,85,.62,.13,100,.075,.022,5,[.012,.005,1.6]),(.64,.13,85,.64,.08,85,.08,.023,0,[.013,.005,2]),(.65,.14,85,.65,.14,108,.05,.012,3,[.025,.007,3]),(.65,.13,85,.65,.13,85,.06,.02,5,[.02,.006,3])][case]
    L,C,h,L2,C2,h2,dL,dC,dh,noise=cfg
    a=np.column_stack([L+dL*z,C+dC*z,h+dh*z]); b=np.column_stack([L2+dL*z2,C2+dC*z2,h2+dh*z2]);q[t]=a+rng.normal(size=a.shape)*noise;q[~t]=b+rng.normal(size=b.shape)*noise;q[...,0]=np.clip(q[...,0],.01,.99);q[...,1]=np.maximum(q[...,1],.008);q[...,2]%=360
    x=cut//2;y=40; patch=q[y-4:y+5,x-4:x+5,0]; ix=np.argsort(patch.ravel())[int(.85*(patch.size-1))]; dy,dx=np.unravel_index(ix,patch.shape);return q,t,x-4+dx,y-4+dy
rows=[]
for case in range(10):
    for i in range(24):
        rng=np.random.default_rng(23000+case*100+i)
        if case<6:q=synth(case,rng);t=np.indices(q.shape[:2])[1]<80;x,y=40,50
        else:q,t,x,y=joint(case-6,rng)
        a,s=seed(q,x,y); f=fit(q,a,s); g,guard,info=fit3(q,x,y)
        for name,m in [('base',baseline(q,a,s)),('axis',adaptive(q,a,s,f)),('axis_guard',adaptive(q,a,s,f,True)),('joint',g),('joint_guard',guard)]:rows.append(dict(case=case,seed=i,method=name,**met(m,t),**({'info':info} if name=='joint_guard' else {})))
    print('case',case,flush=True)
summary={}
for c in range(10):
    summary[c]={name:{k:float(np.mean([r[k] for r in rows if r['case']==c and r['method']==name])) for k in ['target','leak','soft_iou','mae']} for name in ['base','axis','axis_guard','joint','joint_guard']}
    summary[c]['guard_used']=sum(r['info']['guard'] for r in rows if r['case']==c and r['method']=='joint_guard'); print(c,summary[c],flush=True)
(P/'synthetic.json').write_text(json.dumps({'summary':summary,'rows':rows},indent=2))
im=Image.open(sys.argv[1]).convert('RGB');im.thumbnail((1440,1440));u=np.asarray(im); x=u/255.;lin=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4); n=SPACES['sRGB'];q0=lab(lin,n);q=np.stack([q0[...,0],np.hypot(q0[...,1],q0[...,2]),np.degrees(np.arctan2(q0[...,2],q0[...,1]))%360],-1);H,W=q.shape[:2]; real={}
Image.fromarray(u).save(P/'original.png')
for name,fx,fy in [('yellow',.85,.55),('orange',.155,.22)]:
    px,py=int(fx*W),int(fy*H);a,s=seed(q,px,py);f=fit(q,a,s);g,guard,info=fit3(q,px,py,8);real[name]={'pixel':[px,py],'info':info,'methods':{}}
    for method,m in [('base',baseline(q,a,s)),('axis',adaptive(q,a,s,f)),('joint',g),('joint_guard',guard)]:
        real[name]['methods'][method]={'mean':float(m.mean()),'gt05':float((m>.5).mean()),'core':float(m[int(.45*H):int(.67*H),int(.78*W):int(.94*W)].mean()),'click':float(m[py,px])}
        Image.fromarray(np.uint8(np.round(m*255))).save(P/f'{name}_{method}_mask.png')
        if name=='yellow':
            l=q[...,0]+.12*m;v=rgb(np.stack([l,q0[...,1],q0[...,2]],-1),n);v=perceptual_y(v,WEIGHTS['sRGB'],n);v=np.clip(v,0,1);e=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055);out=np.uint8(np.round(e*255));out[m==0]=u[m==0];Image.fromarray(out).save(P/f'{name}_{method}_edit.png')
    print(name,real[name],flush=True)
(P/'metrics.json').write_text(json.dumps({'summary':summary,'rows':rows,'real':real},indent=2))
