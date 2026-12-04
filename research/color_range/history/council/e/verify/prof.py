import numpy as np
from research.color_range.history.r89 import run as R
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/verify/'
Z=np.load(O+'base.npz')
lines={'top_x700':([700,150],[700,340]),'top_x800':([800,150],[800,340]),'top_x900':([900,150],[900,340]),'top_x990':([990,150],[990,340]),
 'ul_diag':([520,250],[680,330]),'ul_diag2':([560,200],[700,300])}
for n,(a,b) in lines.items():
    p={'a':a,'b':b}; print(n)
    V={k:R.profile(Z[k] if k=='m' else Z['L_'+k],p) for k in ['m','before','current','isos','isos_d1']}
    for i in range(0,len(V['m']),8): print('  t=%3d '%i+' '.join('%s %.3f'%(k[:4],V[k][i]) for k in V))
