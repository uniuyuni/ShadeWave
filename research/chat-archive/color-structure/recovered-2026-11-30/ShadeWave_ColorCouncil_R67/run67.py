from run63 import *
from output_mapping import radial
import time

def run(name):
 start=time.monotonic();path,spot=files[name];im=Image.open(path);im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB') if im.info.get('icc_profile') else im.convert('RGB');im.thumbnail((1024,1024));v=np.asarray(im,np.float32)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32);h,w=x.shape[:2]
 low=lch(lab(resize(x,(214,320,3),anti_aliasing=True,preserve_range=True),N))
 if name=='yellow':_,s=seed(low,271,117);a,_=seed(low,265,143);crop=(450,50,850,350)
 else:
  if spot is None: fx,fy={'red':(.51,.45),'glass':(.69,.42)}[name];spot=(fx*640,fy*h/w*640)
  sx,sy=spot;a,s=seed(low,round(sx/640*320),round(sy/640*w/h*214));cx=int(np.clip(sx*w/640-160,0,max(w-320,0)));cy=int(np.clip(sy*w/640-120,0,max(h-240,0)));crop=(cx,cy,min(cx+320,w),min(cy+240,h))
 if not np.isfinite(s).all():s=np.array([.06,.035,12])
 q=lab(x,N).astype(np.float32);d=(rgb(q+np.array([.08,0,0],np.float32),N)-x).astype(np.float32)
 def mask(z):
  p=lch(z);c=coordinates(p,a,s);return (np.exp(-.5*(c[...,1]**2+c[...,2]**2))*smooth((p[...,1]-.005)/.025)).astype(np.float32)
 m=mask(q);guide=cv2.bilateralFilter(q,5,.035,1.25);ms=mask(guide);ag=ms*smooth(ms/.65);var=np.maximum(gf(np.sum(q*q,axis=-1),1)-np.sum(gf(q,(1,1,0))**2,axis=-1),0);g=1-smooth((np.sqrt(var)-.012)/.038)
 num=ag.copy();den=np.ones_like(ag)
 for rr in [1,2]:
  for dy,dx in [(0,rr),(0,-rr),(rr,0),(-rr,0),(rr,rr),(-rr,rr),(rr,-rr),(-rr,-rr)]:
   p=np.roll(guide,(dy,dx),(0,1));wt=np.exp(-np.sum((p-guide)**2,axis=-1)/(2*.025**2)-(dx*dx+dy*dy)/(2*1.5**2)).astype(np.float32)
   if dy>0:wt[:dy]=0
   elif dy<0:wt[dy:]=0
   if dx>0:wt[:,:dx]=0
   elif dx<0:wt[:,dx:]=0
   num+=wt*np.roll(ag,(dy,dx),(0,1));den+=wt
 ml=ag+g*(num/den-ag)
 y=(x@W).astype(np.float32);fullY=((x+3*d)@W).astype(np.float32);core=m>.8
 # Local bright selected endpoint support. Scale radii to half-resolution. No image-dependent parameter selection.
 bright=gf(smooth((fullY-.90)/.25)*smooth((m-.72)/.23),12);support=gf(smooth((m-.72)/.23),12);strength=(bright/(support+.001))*smooth(support/.10)
 g4=np.hypot(*np.gradient(gf(y,2)));g24=np.hypot(*np.gradient(gf(y,12)));radius=gf(np.clip(36/(np.maximum(g4/(g24+1e-5),1)**1.5),2.5,36),2)
 def base(weight):
  t=x+3*weight[...,None]*d;yy=(t@W).astype(np.float32);white=yy>=1
  if not white.any():return t
  dist=distance_transform_edt(~white);P=np.minimum(yy,1);mu=lambda v:gf(v,6);mY=mu(y);mP=mu(P);slope=np.maximum(0,(mu(y*P)-mY*mP)/(mu(y*y)-mY*mY+.0004));pred=mu(slope)*y+mu(mP-slope*mY);near=(1-smooth(dist/np.maximum(radius,1)))*smooth(weight/.35);extra=(.65*np.maximum(1-yy,0)*near+.75*np.clip(pred-P,-.15,.15)*near)*(~white);return (t+extra[...,None]).astype(np.float32)
 R=ml+strength*(ms-ml); H=base(ml); G=base(R); S=x+3*R[...,None]*d; ok=True
 def rad(v):return np.concatenate([radial(v[i:i+96],W).astype(np.float32) for i in range(0,h,96)])
 try:
  F,alpha,gate=endpoints(x,m,24);dist=distance_transform_edt(~core);gate*=smooth((.85-m)/.35)*smooth(m/.04)*(1-smooth(dist/64));c=m>.35;hg=1-gf((binary_fill_holes(c)&~c).astype(np.float32),.75);L=q[...,0];tg=1-smooth((np.maximum(grey_closing(L,size=(7,7))-L,0)-.015)/.065);f=gf(smooth((m-.72)/.23),6);b=gf(smooth((.18-m)/.15),6);local=smooth(f/.15)*smooth(b/.15)
  Fe=F+3*(rgb(lab(F,N)+np.array([.08,0,0]),N)-F);Ft=rad(Fe);target=x+alpha[...,None]*(Ft-F);sat=smooth(((Fe@W)-.90)/.25)
  def combine(B,relax):
   Hb=rad(B);res=target-Hb;gate2=gate*hg*tg*(local+(1-local)*sat*relax);gate2*=~((Hb>=1).all(-1));return Hb+gate2[...,None]*res
  AH=combine(H,0);AM=combine(G,1); AP=combine(H,1); AQ=combine(S,1); AR=combine(x+3*ml[...,None]*d,1)
  evidence=gate*hg*tg*local
  supportmix=gf(evidence,3)
  AS=combine(base(ml+strength*supportmix*(ms-ml)),1)
  AT=combine(base(ml+strength*smooth(supportmix/.25)*(ms-ml)),1)
  gate2=gate*hg*tg*(local+(1-local)*sat);gate2*=~((rad(G)>=1).all(-1))
  rawtarget=x+alpha[...,None]*(Fe-F)
  AN=G+gate2[...,None]*(rawtarget-G)
  AO=G+gate2[...,None]*(target-rad(G))
  GR=rad(G)
 except ValueError: AH=H;AM=G;AN=G;AO=G;GR=G;AP=H;AQ=S;AR=x+3*ml[...,None]*d;ok=False;AS=AP;AT=AP
 def r(v):return np.concatenate([render(v[i:i+96]) for i in range(0,h,96)])
 px=r(x);rows={};tref=None
 if name=='yellow':tref=np.asarray(Image.open(root/'r53/T_wide.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
 for tag,V in [('AL',x+3*ml[...,None]*d),('H_boundary',H),('S_relax',S),('G_work',G),('AM',AM),('AP',AP),('AQ',AQ),('AR',AR),('AS',AS),('AT',AT)]:
  p=r(V);im=Image.fromarray(p);im.save(out/f'{name}_{tag}.png',icc_profile=icc) if tag in ('AM','AP','AS','AT') else None;im.crop(crop).save(out/f'{name}_{tag}_crop.png',icc_profile=icc) if tag in ('AM','AP','AS','AT') else None;D=V-x;hf=D-gf(D,(1,1,0));row={'hf':float(np.sqrt(np.mean(hf**2))),'mean_edit':float(abs(D).mean()),'white':int(np.all(p==255,-1).sum()),'display_edit':float(abs(p.astype(np.int16)-px.astype(np.int16)).mean()),'negative_work':int((V<0).any(-1).sum()),'over_work':int((V>1).any(-1).sum())}
  if name=='IMGP1241':
   sl=np.s_[int(.03*h):int(.30*h),int(.28*w):int(.75*w)];z=p[sl].astype(np.float32)/255;row['sky_hf_display']=float(np.sqrt(np.mean((z-gf(z,(1,1,0)))**2)))
  if name=='IMGP2139':
   for n,(x0,y0,x1,y1) in {'wood_right':[525,265,610,340],'wood_center':[185,165,240,220],'pink':[365,225,395,265]}.items():
    sl=np.s_[round(y0*w/640):round(y1*w/640),round(x0*w/640):round(x1*w/640)];row[n]=float(abs(p[sl].astype(np.int16)-px[sl].astype(np.int16)).mean())
  if tref is not None:
   sl=np.s_[crop[1]:crop[3],crop[0]:crop[2]];row['vs_T_crop']=float(abs(p[sl].astype(np.int16)-tref[sl].astype(np.int16)).mean())
  rows[tag]=row
 (out/f'{name}.json').write_text(json.dumps({'endpoint_success':ok,'mean_restore_weight':float(strength.mean()),'results':rows,'seconds':time.monotonic()-start},indent=2));print(name,rows,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:] or files:run(n)
