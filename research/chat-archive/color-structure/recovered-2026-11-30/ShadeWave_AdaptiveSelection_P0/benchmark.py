import numpy as np,json,sys
from pathlib import Path
from PIL import Image
from selection import *
from gamut_reference import M,N,SPACES,lab,rgb
from output_mapping import perceptual_y,WEIGHTS
P=Path(__file__).parent
# Known synthetic component labels, independent RNG seeds; no spatial features used by estimator.
def synth(case,rng):
    # target mean L,C,h; broad/narrow target; competing color with close h or L/C.
    configs=[([.65,.13,85],[.07,.016,5],[.65,.13,111],[.07,.016,5]),([.58,.14,85],[.035,.018,5],[.78,.14,85],[.035,.018,5]),([.65,.17,85],[.045,.012,5],[.65,.07,85],[.045,.012,5]),([.65,.13,85],[.13,.027,9],[.65,.10,130],[.08,.02,8]),([.65,.13,85],[.06,.02,7],[.65,.13,96],[.06,.02,7]),([.65,.13,358],[.07,.016,5],[.65,.13,24],[.07,.016,5])]
    a,sa,b,sb=configs[case]; q=np.empty((100,160,3));q[:,:80]=rng.normal(a,sa,(100,80,3));q[:,80:]=rng.normal(b,sb,(100,80,3));q[...,0]=np.clip(q[...,0],.01,.99);q[...,1]=np.maximum(q[...,1],.008);q[...,2]%=360
    # deliberately representative center spot, but local variance still from real sampled neighborhood
    q[50,40]=a;return q

def met(m,t):
    return dict(target=float(m[t].mean()),leak=float(m[~t].mean()),soft_iou=float(m[t].sum()/(t.sum()+m[~t].sum())),mae=float(np.abs(m-t).mean()))
rows=[]
for case in range(6):
    for i in range(40):
        q=synth(case,np.random.default_rng(8000+case*100+i));a,s=seed(q,40,50);f=fit(q,a,s); t=np.indices(q.shape[:2])[1]<80
        for name,m in [('base',baseline(q,a,s)),('adaptive',adaptive(q,a,s,f)),('guard',adaptive(q,a,s,f,True))]:rows.append(dict(case=case,seed=i,method=name,**met(m,t)))
summary={}
for case in range(6):
    summary[case]={name:{k:float(np.mean([r[k] for r in rows if r['case']==case and r['method']==name])) for k in ['target','leak','soft_iou','mae']} for name in ['base','adaptive','guard']}
print(json.dumps(summary,indent=2))
# Real image, same prior yellow ROI center and previous green ROI-like point; exact pixel coords reported.
im=Image.open(sys.argv[1]).convert('RGB');im.thumbnail((1440,1440));u=np.asarray(im); x=u/255.;lin=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4); n=SPACES['sRGB'];q0=lab(lin,n);q=np.stack([q0[...,0],np.hypot(q0[...,1],q0[...,2]),np.degrees(np.arctan2(q0[...,2],q0[...,1]))%360],-1);H,W=q.shape[:2]; real={};masks=[]
for name,fx,fy in [('yellow',.85,.55),('orange',.155,.22)]:
    px,py=int(fx*W),int(fy*H);a,s=seed(q,px,py);f=fit(q,a,s);ms=[baseline(q,a,s),adaptive(q,a,s,f),adaptive(q,a,s,f,True)];masks.append(ms[1]);real[name]={'pixel':[px,py],'LCh':a.tolist(),'scale':s.tolist(),'profiles':f,'methods':{}}
    for method,m in zip(['base','adaptive','guard'],ms):
        real[name]['methods'][method]={'mean':float(m.mean()),'gt05':float((m>.5).mean()),'core':float(m[int(.45*H):int(.67*H),int(.78*W):int(.94*W)].mean())}
        Image.fromarray(np.uint8(np.round(m*255))).save(P/f'{name}_{method}_mask.png')
        if name=='yellow':
            # same lightness request, no change to other processing, use previous PYM candidate
            l=q[...,0]+.12*m; v=rgb(np.stack([l,q0[...,1],q0[...,2]],-1),n);v=perceptual_y(v,WEIGHTS['sRGB'],n);v=np.clip(v,0,1);e=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055);out=np.uint8(np.round(e*255));out[m==0]=u[m==0];Image.fromarray(out).save(P/f'yellow_{method}_edit.jpg',quality=95)
    print(name,real[name])
Image.fromarray(u).save(P/'original.jpg',quality=95)
m=union(masks);assert np.array_equal(union([masks[0],masks[0]]),masks[0]);assert np.array_equal(union(masks[::-1]),m)
Image.fromarray(np.uint8(np.round(m*255))).save(P/'union_mask.png')
(P/'metrics.json').write_text(json.dumps({'synthetic':summary,'rows':rows,'real':real,'union_mean':float(m.mean())},indent=2))
