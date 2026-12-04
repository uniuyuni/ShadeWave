import numpy as np
from PIL import Image
from research.color_range.history.r89 import common as C
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/verify/'
Z=np.load(O+'base.npz'); m=Z['m']; Li=Z['L_before']; V=np.load(O+'variants.npz')
m2=np.load(O+'m2_700_214.npy'); e=(m2>.5)&(m<.05); ys,xs=np.nonzero(e)
print('extra m2 px: x %d-%d y %d-%d; Lin mean %.2f'%(xs.min(),xs.max(),ys.min(),ys.max(),Li[e].mean()))
for (a,b) in [(0,200),(200,400),(400,684)]:
  s=e[a:b]; print(' rows',a,b,s.sum(), 'cols p5/p95', np.percentile(np.nonzero(s)[1],[5,95]) if s.sum() else '')
yy,xx=np.indices(m.shape); band=(m>.9)&(xx>=600)&(yy<=330)&(yy>=150)
for k in ['current','isos','isos_d1','d-.3_nomix','anchor700_214']:
    L=C.L_of(V[k]); print(k,'interior(m>.9,x>=600,y150-330) L %.3f'%L[band].mean())
def crop(keys,box,f):
    x0,y0,x1,y1=box; ims=[C.display(V[k])[y0:y1,x0:x1] for k in keys]
    sep=np.full((y1-y0,4,3),255,np.uint8); row=[]
    for i in ims: row+= [i,sep]
    Image.fromarray(np.concatenate(row[:-1],1)).save(O+f)
K=['current','isos','d-.3_nomix','anchor700_214']
crop(K,(600,150,1024,340),'crop_top_1to1_cur_isos_dm3_anchor.png')
crop(K,(470,160,870,460),'crop_hump_1to1_cur_isos_dm3_anchor.png')
Image.fromarray((np.concatenate([m,m2],1)[100:480]*255).astype(np.uint8)).save(O+'m_vs_m2_rows100_480.png')
