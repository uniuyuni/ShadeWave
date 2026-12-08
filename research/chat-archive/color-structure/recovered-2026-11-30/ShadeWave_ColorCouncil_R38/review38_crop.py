from layers37 import *
from PIL import ImageCms
import io,inspect,selection
from network import lch
OUT=Path('/mnt/data/r38');OUT.mkdir(exist_ok=True)
# Preserve R37 analysis at its tested scale; restore map against full original pixels and render full source.
src=inspect.getsource(old.component).replace('def component(', 'def component_full(').replace('(.7,.7,0)','(4.5,4.5,0)').replace(',-1),7)',',-1),45)').replace('for dist in [3,7,12]','for dist in [19,45,77]')
exec(src,old.__dict__)
def tile(fn,x,*arr,halo=110):
 h,w=x.shape[:2];out=None
 for y in range(0,h,384):
  for j in range(0,w,384):
   Y=min(y+384,h);J=min(j+384,w);a=max(0,y-halo);b=max(0,j-halo);c=min(h,Y+halo);d=min(w,J+halo);sl=np.s_[a:c,b:d];v=fn(x[sl],*[z[sl] for z in arr]);
   if out is None:out=np.empty((h,w,*v.shape[2:]),dtype=np.float64)
   out[y:Y,j:J]=v[y-a:Y-a,j-b:J-b]
 return out
def restore(x,m):return tile(lambda a,b:guided_rgb(a,b,r=25),x,res(m,x.shape[:2]),halo=52)
def save(x,tag,name,spot):
 p=OUT/f'{tag}_{name}.png';png(x,p);im=Image.open(p);w,h=im.size;y,j=spot;left=max(0,min(w-800,j-400));top=max(0,min(h-600,y-300));im.crop((left,top,left+800,top+600)).save(OUT/f'{tag}_{name}_crop.png');print(p,im.size,flush=True)
from output_mapping import radial, rgb
im=Image.open('/mnt/data/_DSF9281(1).jpg');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB');v=np.asarray(im,dtype=float)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2];sp=(round(.55*(h-1)),round(.85*(w-1)));low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True);ls=(117,271);m,_,_,_=analyze(low,ls);_,g=calc(area2(low),(ls[0]//2,ls[1]//2));G=restore(x,g);mask=restore(x,m['graph_adaptive']);a,b=selection.seed(lch(low),ls[1],ls[0]);base=tile(lambda z:selection.baseline(lch(z),a,b),x);q=lab(x,N);d=tile(lambda z:edit(z,'L+'),x,halo=0);core=np.s_[sp[0]-40:sp[0]+41,sp[1]-40:sp[1]+41];W=WEIGHTS['sRGB'];L=q[...,0];C=np.linalg.norm(q[...,1:],axis=-1);smooth=old.smooth
# Near-neutral bright pixels only receive support from spatially nearby selected yellow. No negative hue rotation.
support=gf(mask*G,18);hi=smooth((L-.70)/.20)*smooth((.15-C)/.12)*support;newmask=1-(1-mask*G)*(1-hi);newmask=np.clip(newmask,0,1)
# For diagnosis use a common strong target, same output map. Render with exact PYM in tiles.
amount=1.65;target=float((lab(perceptual_y(x[core]+amount*base[core][...,None]*d[core],W,N),N)-q[core])[...,0].mean());print('target',target,flush=True)
# Output strength matching; all variants same target mean dL in selected core.
rows={};roi=(slice(int(.15*h),int(.55*h)),slice(int(.48*w),int(.85*w)));green=(slice(int(.48*h),int(.54*h)),slice(int(.43*w),int(.49*w)))
# Region is a diagnostic proxy, not user's precise fringe annotation.
for name,disp in [('C',mask[...,None]*G[...,None]*d),('D',newmask[...,None]*d)]:
 def strength(k):return float((lab(perceptual_y(x[core]+k*disp[core],W,N),N)-q[core])[...,0].mean())
 k=brentq(lambda k:strength(k)-target,0,6) if strength(6)>=target else 6
 pre=x+k*disp;sl=np.s_[100:700,900:1700];out=perceptual_y(pre[sl],W,N);png(out,OUT/f'{name}_crop.png');qq=lab(out,N);delta=qq-q[sl];pp=lab(pre[sl],N);qr=q[sl];sel=(qr[...,0]>.70)&(qr[...,0]<.96)&(np.linalg.norm(qr[...,1:],axis=-1)<.17)&(qr[...,2]>.015);da=delta[...,1];pred=pp[...,1]-qr[...,1];rows[name]={'amount':k,'core_dL':strength(k),'negative_da_pre':float(np.maximum(-pred[sel],0).mean()),'negative_da_post':float(np.maximum(-da[sel],0).mean()),'proxy_pixels':int(sel.sum())};print(name,rows[name],flush=True);(OUT/'crop_metrics.json').write_text(json.dumps(rows,indent=2));del pre,out,qq,delta

# Alternative output: preserve OKLab a,b, and limit L to feasible range, without rotating hue or adding chroma.
lo=L.copy();upper=L+0.3;
for _ in range(16):
 mid=(lo+upper)*.5;t=q.copy();t[...,0]=mid;z=rgb(t,N);ok=(z.min(-1)>=-1e-9)&(z.max(-1)<=1+1e-9);lo=np.where(ok,mid,lo);upper=np.where(ok,upper,mid)
cap=np.maximum(lo-L,0);req=.08*newmask;
def limited(k):
 r=k*req;return np.divide(cap*r,cap+r,out=np.zeros_like(r),where=cap+r>0)
k=brentq(lambda k:float(limited(k)[core].mean())-target,0,100) if float(limited(100)[core].mean())>=target else 100
t=q.copy();t[...,0]+=limited(k);out=rgb(t,N);png(out,OUT/'E.png');Image.open(OUT/'E.png').crop((900,100,1700,700)).save(OUT/'E_crop.png');print('E',k,float(limited(k)[core].mean()),float(cap[core].mean()),flush=True)
(OUT/'E_metrics.json').write_text(json.dumps(dict(amount=k,core_dL=float(limited(k)[core].mean()),max_core_dL=float(cap[core].mean()))))
