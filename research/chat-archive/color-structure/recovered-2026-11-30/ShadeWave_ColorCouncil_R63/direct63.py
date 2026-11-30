from run63 import *
from PIL import ImageDraw
# Compare direct selection stage only, full resolution, output mapping unchanged.
# AK uses bilateral color analysis; AL adds regularization of correction strength (not image pixels).
def test(name):
 path,spot=files[name];im=Image.open(path);im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB') if im.info.get('icc_profile') else im.convert('RGB');im.thumbnail((2048,2048));v=np.asarray(im,np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32);h,w=x.shape[:2]
 low=lch(lab(resize(x,(214,320,3),anti_aliasing=True,preserve_range=True),N));
 if name=='yellow':_,s=seed(low,271,117);a,_=seed(low,265,143);crop=(900,100,1700,700)
 else:
  if spot is None: fx,fy={'red':(.51,.45),'glass':(.69,.42)}[name];spot=(fx*640,fy*h/w*640)
  sx,sy=spot;a,s=seed(low,round(sx/640*320),round(sy/640*w/h*214));cx=int(np.clip(sx*w/640-320,0,max(w-640,0)));cy=int(np.clip(sy*w/640-240,0,max(h-480,0)));crop=(cx,cy,min(cx+640,w),min(cy+480,h))
 if not np.isfinite(s).all():s=np.array([.06,.035,12])
 q=lab(x,N).astype(np.float32);d=(rgb(q+np.array([.08,0,0],np.float32),N)-x).astype(np.float32)
 def mask(z):
  p=lch(z);c=coordinates(p,a,s);m=(np.exp(-.5*(c[...,1]**2+c[...,2]**2))*smooth((p[...,1]-.005)/.025)).astype(np.float32);return m*smooth(m/.65)
 m=mask(q);guide=cv2.bilateralFilter(q,9,.035,2.5);ms=mask(guide)
 # Guided local averaging on analysis weights. A smooth gate from source color variation suppresses changes at highly textured structures.
 var=np.maximum(gf(np.sum(q*q,axis=-1),2)-np.sum(gf(q,(2,2,0))**2,axis=-1),0);g=1-smooth((np.sqrt(var)-.012)/.038)
 num=ms.copy();den=np.ones_like(ms)
 for r0 in [1,2,4]:
  for dy,dx in [(0,r0),(0,-r0),(r0,0),(-r0,0),(r0,r0),(-r0,r0),(r0,-r0),(-r0,-r0)]:
   p=np.roll(guide,(dy,dx),(0,1));wt=np.exp(-np.sum((p-guide)**2,axis=-1)/(2*.025**2)-(dx*dx+dy*dy)/(2*3**2)).astype(np.float32)
   if dy>0:wt[:dy]=0
   elif dy<0:wt[dy:]=0
   if dx>0:wt[:,:dx]=0
   elif dx<0:wt[:,dx:]=0
   num+=wt*np.roll(ms,(dy,dx),(0,1));den+=wt
 ml=ms+g*(num/den-ms)
 def r(v):return np.concatenate([render(v[i:i+96]) for i in range(0,h,96)])
 px=r(x);results={};ref=r(x+3*m[...,None]*d)
 for tag,weight in [('AG_replay',m),('AK',ms),('AL',ml)]:
  delta=3*weight[...,None]*d;v=x+delta;p=r(v);im=Image.fromarray(p);im.save(out/f'{name}_{tag}.png',icc_profile=icc);im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=icc)
  hf=delta-gf(delta,(2,2,0));row={'correction_hf':float(np.sqrt(np.mean(hf**2))),'mean_edit':float(abs(delta).mean()),'vs_AG_mae8':float(abs(p.astype(np.int16)-ref.astype(np.int16)).mean()),'white':int(np.all(p==255,-1).sum())}
  if name=='IMGP1241':
   sl=np.s_[int(.03*h):int(.30*h),int(.28*w):int(.75*w)];z=p[sl].astype(np.float32)/255;row['sky_hf_display']=float(np.sqrt(np.mean((z-gf(z,(2,2,0)))**2)));row['sky_correction_hf']=float(np.sqrt(np.mean(hf[sl]**2)))
  if name=='IMGP2139':
   for n,(x0,y0,x1,y1) in {'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]}.items():
    sl=np.s_[round(y0*w/640):round(y1*w/640),round(x0*w/640):round(x1*w/640)];row[n]=float(abs(p[sl].astype(np.int16)-px[sl].astype(np.int16)).mean())
  results[tag]=row
 Image.fromarray(px).crop(crop).save(out/f'{name}_original_crop.png',icc_profile=icc)
 (out/f'{name}_direct.json').write_text(json.dumps({'shape':[h,w],'spot':spot,'anchor':a.tolist(),'scale':s.tolist(),'crop':crop,'results':results},indent=2));print(name,results,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:] or files:test(n)
