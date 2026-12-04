import sys, numpy as np
sys.path.insert(0,'/Users/uniuyuni/ResearchData/ShadeWave/worktree')
from research.color_range.history.r89 import common as C
from scipy.ndimage import distance_transform_edt, gaussian_filter as gf, map_coordinates
from PIL import Image
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/verify/'
pts={'IMGP1322':[(432,521),(443,822)],'IMGP2139':[(364,600),(268,645)],'glass':[(475,694),(133,688)]}
for key,pl in pts.items():
    x=C.load(key); d=np.load(O+key+'.npz'); m=d['m']; Lin=C.L_of(x)
    L={k:C.L_of(d[k].astype(np.float64)) for k in ['current','wgf20','wgf32','wgf20k']}
    gm=gf(m,2); gy,gx=np.gradient(gm)
    for (yy,xx) in pl:
        # find nearest m>.5 pixel and take line from it outward
        dist,ind=distance_transform_edt(m<=.5,return_indices=True)
        cy,cx=ind[0][yy,xx],ind[1][yy,xx]; v=np.array([yy-cy,xx-cx],float); v/=np.linalg.norm(v)+1e-9
        t=np.arange(-10,21); Y=cy+t*v[0]; X=cx+t*v[1]
        s=lambda A: map_coordinates(A,[Y,X],order=1)
        print(key,(yy,xx),'edge at',(cy,cx),'dir',np.round(v,2))
        print(' t   ',' '.join('%5d'%u for u in t[::2]))
        print(' m   ',' '.join('%5.2f'%u for u in s(m)[::2]))
        print(' Lin ',' '.join('%5.2f'%u for u in s(Lin)[::2]))
        for k in L: print(' %-6s'%k[:6],' '.join('%5.2f'%u for u in (s(L[k])-s(Lin))[::2]))
        img={k:C.display(d[k].astype(np.float64)) for k in ['current','wgf20','wgf32','wgf20k']}; img['before']=C.display(x)
        y0,x0=max(0,yy-30),max(0,xx-30); row=[Image.fromarray(img[k][y0:y0+60,x0:x0+60]).resize((180,180),Image.NEAREST) for k in ['before','current','wgf20','wgf32','wgf20k']]
        mm=Image.fromarray((np.clip(m[y0:y0+60,x0:x0+60],0,1)*255).astype(np.uint8)).convert('RGB').resize((180,180),Image.NEAREST)
        W=Image.new('RGB',(180*6+25,180),'white')
        for i,r in enumerate(row+[mm]): W.paste(r,(i*185,0))
        W.save(O+f'crop_{key}_{yy}_{xx}.png')
