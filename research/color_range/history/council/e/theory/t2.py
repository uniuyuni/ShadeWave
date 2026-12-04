import numpy as np, sys
from PIL import Image
from research.color_range.history.r89 import common as C, edge_order as E, run as R, stops_eval as SE
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/theory/'; sys.path.insert(0,O); import lseed
def mk(**kw):
    def fn(x,m):
        key=[k for k in C.RAW if C.load(k).shape==x.shape and np.array_equal(C.load(k)[0,0],x[0,0])][0]
        q=C.prophoto_q(x) if hasattr(C,'prophoto_q') else C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
        m2=lseed.lseed(q,C.eyedropper(key),m,**kw); fn.last=(key,m2); return C.apply_current(x,m2)
    return fn
x=C.load('yellow'); px=C.eyedropper('yellow'); m,q=C.rng(x,px)
ring=(m>.05)&(m<.3)&(q[...,0]>.55)&(q[...,0]<.6); ring[:150]=0; ring[330:]=0; ring[:,:480]=0; ring[:,900:]=0
yc=C.apply_current(x,m); yi=E.isos(x,m); sl=(slice(160,460),slice(470,870))
for nm,kw in [('c15',dict()),('c10',dict(cap=10.)),('c20s16',dict(cap=20.,sigma=16))]:
    fn=mk(**kw); y=fn(x,m); m2=fn.last[1]
    print(nm,'ring L',round(float(C.L_of(y)[ring].mean()),3),'ring m',round(float(m2[ring].mean()),2),'area m>.5',int((m>.5).sum()),int((m2>.5).sum()))
    for pn,(a,b) in {'top':((745,365),(590,225)),'ring':((720,280),(680,170))}.items():
        print('  ',pn,' '.join('%.2f'%u for u in R.profile(C.L_of(y),{'a':a,'b':b})[::8]))
    Image.fromarray(np.concatenate([C.display(v)[sl] for v in (yc,yi,y)],1)).save(O+f'crop_cur_isos_lseed_{nm}.png')
    Image.fromarray((np.concatenate([m,m2],1)*255).astype(np.uint8)).save(O+f'm_before_after_{nm}.png')
    if nm=='c15': SE.evaluate(fn)
print('ref current'); SE.evaluate(lambda x,m:C.apply_current(x,m))
