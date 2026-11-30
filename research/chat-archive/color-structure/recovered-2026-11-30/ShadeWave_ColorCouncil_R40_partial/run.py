from layers37 import *
from PIL import ImageCms
import io,inspect,selection
from network import lch
OUT=Path('/mnt/data/r40');OUT.mkdir(exist_ok=True)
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
from output_mapping import radial
im=Image.open('/mnt/data/_DSF9281(1).jpg');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB');v=np.asarray(im,dtype=float)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2];sp=(round(.55*(h-1)),round(.85*(w-1)));low=resize(x,(214,320,3),anti_aliasing=True,preserve_range=True);ls=(117,271);m,_,_,_=analyze(low,ls);_,g=calc(area2(low),(ls[0]//2,ls[1]//2));G=restore(x,g);mask=restore(x,m['graph_adaptive']);a,b=selection.seed(lch(low),ls[1],ls[0]);base=tile(lambda z:selection.baseline(lch(z),a,b),x);q=lab(x,N);d=tile(lambda z:edit(z,'L+'),x,halo=0);comp=tile(lambda z,t:old.component_full(z,t,'L+'),x,mask,halo=150);core=np.s_[sp[0]-40:sp[0]+41,sp[1]-40:sp[1]+41];W=WEIGHTS['sRGB'];L=q[...,0];C=np.linalg.norm(q[...,1:],axis=-1);smooth=old.smooth

sl=np.s_[100:700,900:1700]
amount=3.0
rows={}
for name,disp,weight in [('A',base[...,None]*d,base),('B',mask[...,None]*d,mask),('C',comp,mask),('D',comp*G[...,None],mask*G),('E',np.clip(mask/max(float(mask[core].mean()),1e-6),0,1)[...,None]*d,np.clip(mask/max(float(mask[core].mean()),1e-6),0,1))]:
 Image.fromarray(np.uint8(np.rint(np.clip(weight,0,1)*255))).save(OUT/f'{name}_mask.png')
 pre=x+amount*disp
 # exact previous output mapping, applied only to out-of-gamut pixels
 out=pre.copy();bad=(pre.min(-1)<0)|(pre.max(-1)>1);out[bad]=perceptual_y(pre[bad],W,N)
 png(out,OUT/f'{name}.png');Image.open(OUT/f'{name}.png').crop((900,100,1700,700)).save(OUT/f'{name}_crop.png')
 delta=lab(out,N)-q;dl=delta[...,0];Image.fromarray(np.uint8(np.clip(dl/.20,0,1)*255)).save(OUT/f'{name}_actual.png')
 rows[name]={'core_dL':float(dl[core].mean()),'mean_weight':float(weight.mean()),'core_weight':float(weight[core].mean()),'green_dL':float(dl[int(.48*h):int(.54*h),int(.43*w):int(.49*w)].mean()),'out_of_gamut':float(bad.mean())};(OUT/'metrics.json').write_text(json.dumps(rows,indent=2));print(name,rows[name],flush=True)
 del pre,out,delta,dl
