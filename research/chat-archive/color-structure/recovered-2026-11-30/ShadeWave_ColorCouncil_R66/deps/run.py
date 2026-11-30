import sys,json,os
from pathlib import Path
sys.path.insert(0,'/mnt/data/r53')
import numpy as np
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt
from PIL import Image,ImageCms
from skimage.transform import resize
from experiment import endpoints,render,W
from selection import seed,coordinates,smooth
from network import lch
from audit import edit,scene,N
from gamut_reference import lab,rgb
out=Path(__file__).parent; icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
def displacement(x,mode,amount):
 if amount==0:return np.zeros_like(x)
 if mode in ('L+','L-'): return (amount if mode=='L+' else -amount)*edit(x,'L+')
 q=lab(x,N);t=q.copy()
 if mode=='C+':t[...,1:]*=1+.5*amount
 if mode=='C-':t[...,1:]*=max(0,1-.5*amount)
 if mode in ('h+','h-'):
  a=.45*amount*(1 if mode=='h+' else -1); t[...,1:]=q[...,1:]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
 return rgb(t,N)-x

def solve(x,m,F,a,g,H,mode,k,width):
 d=distance_transform_edt(~(m>.8));q=g*smooth((.85-m)/.35)*smooth(m/.04)*(1-smooth(d/width))
 D=a[...,None]*displacement(F,mode,k); r=D-(H-x)
 # Signed interpolation: no fixed white target or positive-luminance-only gate.
 return H+q[...,None]*r,q

def synthetic():
 rows=[]
 for kind in ['flat','textured','near','material']:
  for i in range(30,36):
   _,x,F0,B,a0=scene(kind,i); p=lch(x);aa,s=seed(p,5,22);z=coordinates(p,aa,s);m=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((p[...,1]-.005)/.025)
   try:F,a,g=endpoints(x,m,7)
   except ValueError:F=x;a=m;g=np.zeros_like(m)
   for mode in ['L+','L-','C+','C-','h+','h-']:
    D=m[...,None]*displacement(x,mode,1);H=x+D;new,q=solve(x,m,F,a,g,H,mode,1,20);truth=x+a0[...,None]*displacement(F0,mode,1)
    assert np.array_equal(solve(x,m,F,a,g,x,mode,0,20)[0],x)
    rows.append(dict(kind=kind,mode=mode,direct=float(abs(H-truth).mean()),new=float(abs(new-truth).mean())))
 (out/'synthetic.json').write_text(json.dumps(rows,indent=2)); print('synthetic', {k:[float(np.mean([r[c] for r in rows if r['kind']==k])) for c in ['direct','new']] for k in ['flat','textured','near','material']},flush=True)

def real(name,spot):
 src=Path('/mnt/data/r56');x=np.load(src/(name+'.npy'));h,w=x.shape[:2];low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True);aa,s=seed(lch(low),round(spot[0]/640*320),round(spot[1]/640*w/h*214));m=np.empty((h,w),np.float32);d=np.empty_like(x)
 for i in range(0,h,96):
  sl=slice(i,min(i+96,h));p=x[sl];z=coordinates(lch(p),aa,s);m[sl]=np.exp(-.5*(z[...,1]**2+z[...,2]**2))*smooth((lch(p)[...,1]-.005)/.025);d[sl]=m[sl,...,None]*edit(p,'L+')
 Y=x@W;g4=np.hypot(*np.gradient(gf(Y,4)));g24=np.hypot(*np.gradient(gf(Y,24)));radius=gf(np.clip(72/(np.maximum(g4/(g24+1e-5),1)**1.5),5,72),4)
 t=x+3*d;y=t@W;white=y>=1;dist=distance_transform_edt(~white);P=np.minimum(y,1);mu=lambda v:gf(v,12);mY=mu(Y);mP=mu(P);slope=np.maximum(0,(mu(Y*P)-mY*mP)/(mu(Y*Y)-mY*mY+.0004));pred=mu(slope)*Y+mu(mP-slope*mY);near=(1-smooth(dist/np.maximum(radius,1)))*smooth(m/.35);extra=(.65*np.maximum(1-y,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white) if white.any() else np.zeros_like(y);H=t+extra[...,None]
 def render_chunks(v):return np.concatenate([render(v[i:i+96]) for i in range(0,h,96)])
 def save(suffix,pix):Image.fromarray(pix).save(out/(name+'_'+suffix+'.png'),icc_profile=icc)
 hp=render_chunks(H);old=np.asarray(Image.open(src/(name+'_H.png')).convert('RGB'));print(name,'H mismatch',np.count_nonzero(np.any(hp!=old,axis=-1)),flush=True)
 F,a,g=endpoints(x,m,48);new,q=solve(x,m,F,a,g,H,'L+',3,128);p=render_chunks(new);save('H',hp);save('Y',p);save('gate',np.uint8(np.clip(q,0,1)*255));oldT=np.asarray(Image.open(src/(name+'_T.png')).convert('RGB'))
 moderate=x+d;newmod,_=solve(x,m,F,a,g,moderate,'L+',1,128);save('moderate',render_chunks(newmod));save('moderate_base',render_chunks(moderate))
 # Same strongest changed-area crop chosen by local mean absolute RGB difference, not subjective selection.
 diff=np.max(abs(p.astype(np.int16)-hp.astype(np.int16)),axis=-1);yy,xx=np.unravel_index(np.argmax(gf(diff.astype(np.float32),40)),diff.shape);left=int(np.clip(xx-320,0,w-640));top=int(np.clip(yy-240,0,h-480));crop=(left,top,left+640,top+480)
 for n,im in [('H',hp),('Y',p),('T',oldT)]:Image.fromarray(im).crop(crop).save(out/(name+'_'+n+'_crop.png'),icc_profile=icc)
 row=dict(H_mismatch=int(np.any(hp!=old,axis=-1).sum()),H_white=int(np.all(hp==255,axis=-1).sum()),T_white=int(np.all(oldT==255,axis=-1).sum()),Y_white=int(np.all(p==255,axis=-1).sum()),T_gt10=int((np.max(abs(oldT.astype(np.int16)-hp.astype(np.int16)),axis=-1)>10).sum()),Y_gt10=int((diff>10).sum()),gate_gt01=int((q>.1).sum()),crop=crop,mean_delta=float(abs(new-H).mean()))
 (out/(name+'.json')).write_text(json.dumps(row,indent=2));print(name,row,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='syn':synthetic()
 else:real(sys.argv[1],{'_IMG2338':(316,194),'IMGP2139':(367,261),'IMGP2166':(353,200)}[sys.argv[1]])
