import numpy as np, time
from research.color_range.history.r89 import common as C, edge_order as E
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/verify/'
x=C.load('yellow'); m,_=C.rng(x,C.eyedropper('yellow'))
outs={'current':C.apply_current(x,m)}
t=time.time(); outs['isos']=E.isos(x,m); outs['isos_d1']=E.isos(x,m,delta=.1,mix=None); print(time.time()-t)
L={k:C.L_of(v) for k,v in outs.items()}; L['before']=C.L_of(x)
np.savez(O+'base.npz', m=m, **{'L_'+k:v for k,v in L.items()}, **{'y_'+k:v for k,v in outs.items()}, x=x)
print(x.shape, C.eyedropper('yellow'))
