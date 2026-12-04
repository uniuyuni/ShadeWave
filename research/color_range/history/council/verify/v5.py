import sys, json, numpy as np
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C
from research.color_range.history.r89.candidates import CANDS
from research.color_range.history.r89.run import metrics, profile, prof_stats, ideal_profile, PROFILES
from PIL import Image
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/verify/'
def amix(x,m,r=32):
    pl=np.log2(np.maximum(x@C.YP,1e-6)); wf,wb=m**4,(1-m)**8
    pF=C.box(wf*pl,r)/(C.box(wf,r)+1e-6); pB=C.box(wb*pl,r)/(C.box(wb,r)+1e-6)
    d=pF-pB; a=np.clip((pl-pB)/np.where(np.abs(d)<.05,np.inf,d),0,1)   # no ramp -> a=0 -> direct
    return a
def lmix(base,p=.5):
    def f(x,m):
        D=m[...,None]*(C.T(x)-x); y=base(x,m); a=amix(x,m); s=np.clip(4*a*(1-a),0,1)**p
        return x+D+s[...,None]*(y-x-D)
    return f
cands={'current':CANDS['current'],'wgf32s':CANDS['wgf32s'],'wgf32s_a':lmix(CANDS['wgf32s']),'wgf32s_a1':lmix(CANDS['wgf32s'],1.)}
for key in ['yellow','IMGP1322','IMGP2139','glass']:
    x=C.load(key); m,_=C.rng(x,C.eyedropper(key)); Lin=C.L_of(x)
    outs={k:f(x,m) for k,f in cands.items()}; L={k:C.L_of(v) for k,v in outs.items()}
    for k in list(outs)[1:]:
        r=metrics(Lin,L['current'],L[k],m); dn=L[k]-L['current']
        print(f"{key:9s}{k:10s} halo04 {r['halo_0_4']:.3f} p99 {r['halo_0_4_p99']:.3f} halo412 {r['halo_4_12']:.3f} rim99 {r['rim_p99']:.3f} dark99 {r['dark_p99']:.3f} inR {dn[m>.5].mean():+.3f} inRp01 {np.quantile(dn[m>.5],.01):+.3f}")
    if key=='yellow':
        for pn,p in PROFILES.items():
            vin=profile(Lin,p); idl=ideal_profile(x,m,p)
            for k in outs:
                v=profile(L[k],p); st=prof_stats(v,vin)
                print(f"  {pn:6s}{k:10s} over {st['over']:.3f} dip {st['dip']:.3f} viol_ex {st['viol_excess']:+.3f} rmse {np.sqrt(np.mean((v-idl)**2)):.3f}")
            cx,cy,cw,ch=p['crop']; ims=[Image.fromarray(C.display(outs[k])[cy:cy+ch,cx:cx+cw]).resize((cw*2,ch*2),Image.LANCZOS) for k in ['current','wgf32s','wgf32s_a']]
            Wd=Image.new('RGB',(cw*6+10,ch*2),'white'); [Wd.paste(im,(i*(cw*2+5),0)) for i,im in enumerate(ims)]; Wd.save(O+f'y_{pn}_a.png')
    else:
        yy,xx={'IMGP1322':(432,521),'IMGP2139':(268,645),'glass':(475,694)}[key]; y0,x0=yy-30,xx-30
        ims=[Image.fromarray(C.display(v)[y0:y0+60,x0:x0+60]).resize((180,180),Image.NEAREST) for v in [x,outs['current'],outs['wgf32s'],outs['wgf32s_a']]]
        Wd=Image.new('RGB',(185*4,180),'white'); [Wd.paste(im,(i*185,0)) for i,im in enumerate(ims)]; Wd.save(O+f'h_{key}_a.png')
