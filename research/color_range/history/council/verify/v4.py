import sys, numpy as np
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C
from research.color_range.history.r89.run import profile, PROFILES
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as gf
for key in ['yellow','IMGP1322','IMGP2139','glass']:
    x=C.load(key); m,_=C.rng(x,C.eyedropper(key)); L=C.L_of(x)
    Wm=edt(m<.8)+edt(m>.2)   # m-ramp width
    # luminance ramp width along guide on oklab L, gradient at sigma 2 (suppresses sparkle)
    g=np.hypot(*np.gradient(gf(L,2.5)))
    e=(m>.4)&(m<.6)
    print(key,'m-ramp width p10/50/90',np.round(np.quantile(Wm[e],[.1,.5,.9]),1),' |gradL| s2.5 p50 at edge %.4f'%np.median(g[e]))
    if key=='yellow':
        for pn,p in PROFILES.items(): print(' ',pn,'Wm on profile',np.round(profile(Wm,p)[::8],0)); print('   m',np.round(profile(m,p)[::8],2)); print('   L',np.round(profile(L,p)[::8],2))
