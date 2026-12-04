import numpy as np
from scipy.ndimage import gaussian_filter as gf, shift, label
from PIL import Image
O='/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/council/e/verify/'
Z=np.load(O+'base.npz'); m=Z['m']
def valley(L, sig=4):
    Ls=gf(L,sig); best=np.zeros_like(L); arg=np.zeros(L.shape,int)
    for di,(dy,dx) in enumerate([(0,1),(1,0),(1,1),(1,-1)]):
        for s in (10,20,30,40):
            k=s/np.hypot(dy,dx)
            a=shift(Ls,(k*dy,k*dx),order=1,mode='nearest'); b=shift(Ls,(-k*dy,-k*dx),order=1,mode='nearest')
            v=np.minimum(a,b)-Ls
            upd=v>best; best=np.where(upd,v,best); arg=np.where(upd,di*10+s,arg)
    return best,arg
vin,_=valley(Z['L_before'])
res={}
for k in ['current','isos','isos_d1']:
    v,arg=valley(Z['L_'+k]); ex=np.maximum(v-np.maximum(vin,0),0); res[k]=ex
    np.save(O+f'valley_{k}.npy',ex)
    sub=ex[150:684,420:1024]
    print(k,'p99',np.quantile(sub,.99).round(4),'max',sub.max().round(4))
    lab,n=label(ex>.02); 
    comps=[]
    for i in range(1,n+1):
        ys,xs=np.nonzero(lab==i)
        if len(ys)<40: continue
        comps.append((len(ys),xs.min(),xs.max(),ys.min(),ys.max(),ex[ys,xs].max(),m[ys,xs].mean(),m[ys,xs].min(),m[ys,xs].max()))
    for c in sorted(comps,reverse=True)[:10]: print('  n=%d x%d-%d y%d-%d depth%.3f m mean%.2f [%.2f,%.2f]'%c)
im=np.concatenate([np.clip(res[k][150:684,420:1024]/.06,0,1) for k in res],1)
Image.fromarray((im*255).astype(np.uint8)).save(O+'valley_excess_cur_isos_isosd1.png')
