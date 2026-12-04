import numpy as np, sys
from scipy.ndimage import minimum_filter, maximum_filter, distance_transform_edt
from research.color_range.history.r89 import common as C, candidates as K
def fields(x,m,r=32):
    Df=C.T(x)-x; D=m[...,None]*Df; mu=K.level(x,r)[...,None]; pl=(x/mu)@C.YP
    lo,hi=minimum_filter(pl,4*r+1),maximum_filter(pl,4*r+1); lo,hi=C.box(lo,r),C.box(hi,r); rg=hi-lo
    t=np.clip((pl-lo)/np.maximum(rg,1e-6),0,1)
    Dp=K.wgf(x,m,r,soft=True,guard=False)-x
    return Df,D,Dp,t,rg
for key,(px,py) in [('IMGP1322',(432,521)),('glass',(694,475)),('yellow',(520,570))]:
    x=C.load(key); m,_=C.rng(x,C.eyedropper(key)); Df,D,Dp,t,rg=fields(x,m)
    Y=x@C.YP; E=np.maximum(Dp-D,0)@C.YP
    print(key); np.set_printoptions(precision=2,linewidth=250,suppress=True)
    sl=(slice(py-12,py+13,3),slice(px-24,px+25,3)) if key!='yellow' else (slice(py-80,py+45,6),slice(px,px+1))
    for n,a in [('m',m),('Y',Y),('t',t),('E/DfY',E/(Df@C.YP)),('stops',np.log2((Y+E+D@C.YP)/Y))]:
        print(n); print(a[sl].T if key=='yellow' else a[sl])
    d=distance_transform_edt(m<=.5); o=(m<.05)&(d<=12)
    st=np.log2(1+E/Y)
    print('out: t hist of bleed-weighted', np.histogram(t[o],bins=5,range=(0,1),weights=st[o])[0]/st[o].sum(), 'pix', np.histogram(t[o],bins=5,range=(0,1))[0]/o.sum())
