import numpy as np
from PIL import Image
from research.color_range.history.r89 import common as C, edge_order as E
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/verify/'
Z=np.load(O+'base.npz'); x=Z['x']; m=Z['m']; Li=Z['L_before']
yy,xx=np.indices(m.shape)
ring=(m>.05)&(m<.3)&(Li>.55)&(Li<.6)&(xx>=480)&(xx<=900)&(yy>=150)&(yy<=330)
inner=(m>.9); print('ring n',ring.sum())
Yi=np.maximum(x@C.YP,1e-6); yc=Z['y_current']
def rep(name,y):
    L=C.L_of(y); st=np.log2(np.maximum(y@C.YP,1e-6)/Yi); sc=np.log2(np.maximum(yc@C.YP,1e-6)/Yi)
    bg=(m<.05)&(Li>.7)
    print('%-14s ring mean %.3f p10 %.3f p90 %.3f | inside dstops %.3f | bg(m<.05&Lin>.7) dL mean %.3f p99 %.3f'%(
      name,L[ring].mean(),np.quantile(L[ring],.1),np.quantile(L[ring],.9),(st-sc)[inner].mean(),
      (L-Z['L_current'])[bg].mean(),np.quantile((L-Z['L_current'])[bg],.99)))
    return y
ys={'current':yc,'isos':Z['y_isos'],'isos_d1':Z['y_isos_d1']}
for k,v in ys.items(): rep(k,v)
V={'d-.3_nomix':dict(delta=-.3,mix=None),'d0_rb48_mp1':dict(delta=0,mix=None,rb=48,mpow=1),'d0_sig8_sup.02':dict(delta=0,mix=None,sig=8,sup0=.02)}
for k,kw in V.items(): ys[k]=rep(k,E.isos(x,m,**kw))
# second anchor
from research.color_range.history.r70 import range_methods as RM
q=C.prophoto_to_oklab=None
from research.color_common import oklab as cc
qq=cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
ri=np.argwhere(ring); 
for px in [(700,214),(760,205)]:
    print('anchor',px,'m',m[px[1],px[0]].round(3),'Lin',Li[px[1],px[0]].round(3))
    m0=RM.spot_full(qq.astype(np.float32),px,l_weight=.25).astype(np.float64)
    mb=np.clip(C.guided_multi(qq*np.array([1,2,2]),m0[...,None],8,1e-3)[...,0],0,1)
    m2=np.maximum(m,mb); bg=(m<.05)&(Li>.7)
    print('  m2>.5 frac in bg proxy %.4f (n=%d); m2>.5 & m<.05 total px %d; ring m2 mean %.2f'%((m2[bg]>.5).mean(),bg.sum(),((m2>.5)&(m<.05)).sum(),m2[ring].mean()))
    ys['anchor%d_%d'%px]=rep('anchor%d_%d'%px,C.apply_current(x,m2)); np.save(O+'m2_%d_%d.npy'%px,m2)
    Image.fromarray((np.concatenate([m,m2],1)*255).astype(np.uint8)).save(O+'m_vs_m2_%d_%d.png'%px)
np.savez(O+'variants.npz',**{k:v for k,v in ys.items()})
