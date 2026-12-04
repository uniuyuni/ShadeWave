import numpy as np, sys
from PIL import Image
from research.color_range.history.r89 import common as C, edge_order as E, run as R
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/theory'); import ltc
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/theory/'
x=C.load('yellow'); m,q=C.rng(x,C.eyedropper('yellow'))
yc=C.apply_current(x,m); yi=E.isos(x,m); yl=ltc.ltc(x,m)
np.savez(O+'base.npz',m=m,q=q,yc=yc,yi=yi)
sl=(slice(160,460),slice(470,870))
Image.fromarray(np.concatenate([C.display(v)[sl] for v in (yc,yi,yl)],1)).save(O+'crop_cur_isos_ltc.png')
Image.fromarray((np.clip(m[sl],0,1)*255).astype(np.uint8)).save(O+'crop_m.png')
h=np.degrees(np.arctan2(q[...,2],q[...,1]))
ring=(m>.05)&(m<.3)&(q[...,0]>.55)&(q[...,0]<.6); ring[:150]=0; ring[330:]=0; ring[:,:480]=0; ring[:,900:]=0
print('ring n',ring.sum(),[round(float(C.L_of(v)[ring].mean()),3) for v in (yc,yi,yl)])
for nm,(a,b) in {'top':((745,365),(590,225)),'ring':((720,280),(680,170))}.items():
    p={'a':a,'b':b}; print(nm)
    for lab,v in [('m',m),('Lin',q[...,0]),('hue',h),('Lcur',C.L_of(yc)),('Lisos',C.L_of(yi)),('Lltc',C.L_of(yl))]:
        pr=R.profile(v,p); print(' %6s'%lab,' '.join('%.2f'%u if lab!='hue' else '%4.0f'%u for u in pr[::8]))
