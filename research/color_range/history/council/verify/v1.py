import sys, numpy as np, json
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C
from research.color_range.history.r89.candidates import CANDS
from scipy.ndimage import distance_transform_edt, gaussian_filter as gf, maximum_filter, minimum_filter
from PIL import Image
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/verify/'
for key in ['IMGP1322','IMGP2139','glass']:
    x=C.load(key); m,_=C.rng(x,C.eyedropper(key)); Lin=C.L_of(x)
    outs={k:CANDS[k](x,m) for k in ['current','wgf20','wgf32','wgf20k','wgf32k']}
    L={k:C.L_of(v) for k,v in outs.items()}
    np.savez_compressed(O+f'{key}.npz',m=m,**{k:v.astype(np.float32) for k,v in outs.items()})
    dist=distance_transform_edt(m<=.5)
    # local edge sharpness: gradient magnitude of Lin
    gy,gx=np.gradient(gf(Lin,.7)); gm=np.hypot(gx,gy)
    for lo,hi in [(0,4),(4,12)]:
        s=(m<.05)&(dist>lo)&(dist<=hi)
        for k in ['wgf20','wgf32','wgf20k']:
            dn=(L[k]-L['current'])[s]
            # where Lin of halo px relative to local outside max (12px ring) : is pixel brighter/darker than inside?
            print(key,lo,hi,k,'mean %.3f p99 %.3f frac>.02 %.3f'%(dn.mean(),np.quantile(dn,.99),(dn>.02).mean()))
        dn=L['wgf32']-L['current']; dn[~s]=-9; i=np.argsort(dn.ravel())[::-1][:3]
        for j in i:
            yy,xx=np.unravel_index(j,m.shape); print('  worst',yy,xx,'dn %.3f m %.3f dist %.1f Lin %.3f'%(dn[yy,xx],m[yy,xx],dist[yy,xx],Lin[yy,xx]))
    # summary: is halo concentrated at dist 0-2 (antialias) or spread?
    for d0,d1 in [(0,1.5),(1.5,3),(3,4),(4,8),(8,12)]:
        s=(m<.05)&(dist>d0)&(dist<=d1)
        print(key,'dist',d0,d1,'n',s.sum(),'wgf32 %.3f wgf20 %.3f wgf20k %.3f'%tuple((L[k]-L['current'])[s].mean() for k in ['wgf32','wgf20','wgf20k']))
