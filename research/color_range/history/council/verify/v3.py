import sys, json, numpy as np
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C
from research.color_range.history.r89.candidates import CANDS
from research.color_range.history.r89.run import metrics, profile, prof_stats, ideal_profile, PROFILES
from scipy.ndimage import gaussian_filter as gf, maximum_filter as mxf, minimum_filter as mnf
from PIL import Image
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/verify/'
def width(x, n=33):
    L=C.L_of(x); g=np.hypot(*np.gradient(gf(L,1.0)))
    return C.box((mxf(L,n)-mnf(L,n))/np.maximum(mxf(g,n),1e-4),16)
def gated(base, lo=4, hi=12):
    def f(x,m):
        D=m[...,None]*(C.T(x)-x); y=base(x,m); s=C.smooth((width(x)-lo)/(hi-lo))[...,None]
        return x+D+s*(y-x-D)
    return f
cands={'current':CANDS['current'],'wgf32s':CANDS['wgf32s'],'wgf32sk':CANDS['wgf32sk'],'wgf32s_g':gated(CANDS['wgf32s']),'wgf32sk_g':gated(CANDS['wgf32sk'])}
res={}
for key in ['yellow','IMGP1322','IMGP2139','glass']:
    x=C.load(key); m,_=C.rng(x,C.eyedropper(key)); Lin=C.L_of(x); W=width(x)
    e=(m>.4)&(m<.6); print(key,'edge width est at m~.5: p10/50/90',np.round(np.quantile(W[e],[.1,.5,.9]),1))
    outs={k:f(x,m) for k,f in cands.items()}; L={k:C.L_of(v) for k,v in outs.items()}
    for k in outs:
        r=metrics(Lin,L['current'],L[k],m); dn=L[k]-L['current']
        r['inrange_mean']=float(dn[m>.5].mean()); r['inrange_p01']=float(np.quantile(dn[m>.5],.01))
        res.setdefault(key,{})[k]=r
        print(f"{key:9s}{k:10s} halo04 {r['halo_0_4']:.3f} p99 {r['halo_0_4_p99']:.3f} halo412 {r['halo_4_12']:.3f} rim99 {r['rim_p99']:.3f} dark99 {r['dark_p99']:.3f} lift<.3 {r['lift_m<.3']:.3f} inR {r['inrange_mean']:+.3f} inRp01 {r['inrange_p01']:+.3f}")
    if key=='yellow':
        for pn,p in PROFILES.items():
            vin=profile(Lin,p); idl=ideal_profile(x,m,p)
            for k in outs:
                v=profile(L[k],p); st=prof_stats(v,vin); st['rmse']=float(np.sqrt(np.mean((v-idl)**2)))
                res['yellow'][k]['prof_'+pn]=st
                print(f"  {pn:6s}{k:10s} over {st['over']:.3f} dip {st['dip']:.3f} viol_ex {st['viol_excess']:+.3f} rmse {st['rmse']:.3f}")
        for pn,p in PROFILES.items():
            cx,cy,cw,ch=p['crop']; ims=[Image.fromarray(C.display(v)[cy:cy+ch,cx:cx+cw]).resize((cw*2,ch*2),Image.LANCZOS) for v in [outs['current'],outs['wgf32s'],outs['wgf32sk'],outs['wgf32s_g']]]
            Wd=Image.new('RGB',(cw*8+15,ch*2),'white'); [Wd.paste(im,(i*(cw*2+5),0)) for i,im in enumerate(ims)]; Wd.save(O+f'y_{pn}_s.png')
    else:
        pts={'IMGP1322':(432,521),'IMGP2139':(268,645),'glass':(475,694)}[key]; yy,xx=pts; y0,x0=yy-30,xx-30
        ims=[Image.fromarray(C.display(v)[y0:y0+60,x0:x0+60]).resize((180,180),Image.NEAREST) for v in [x,outs['current'],outs['wgf32s'],outs['wgf32sk'],outs['wgf32s_g']]]
        Wd=Image.new('RGB',(185*5,180),'white'); [Wd.paste(im,(i*185,0)) for i,im in enumerate(ims)]; Wd.save(O+f'h_{key}_s.png')
json.dump(res,open(O+'v3_results.json','w'),indent=1)
