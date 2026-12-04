from layers37 import *
from PIL import ImageCms
import io
from output_mapping import radial
OUT=Path('/mnt/data/r40'); im=Image.open('/mnt/data/_DSF9281(1).jpg');im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB');v=np.asarray(im,dtype=np.float64)/255;x=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);h,w=x.shape[:2];sp=(round(.55*(h-1)),round(.85*(w-1)));core=np.s_[sp[0]-40:sp[0]+41,sp[1]-40:sp[1]+41];W=WEIGHTS['sRGB'];q=lab(x,N);d=edit(x,'L+');p=Path('/mnt/data/r39_masks');a=np.asarray(Image.open(p/'A_selection.png'),dtype=float)/255;b=np.asarray(Image.open(p/'B_search.png'),dtype=float)/255;g=np.asarray(Image.open(p/'B_protection.png'),dtype=float)/255
rows={}
for name,m in [('A',a),('B',b),('D',b*g),('E',np.clip(b/b[core].mean(),0,1))]:
 pre=x+3*m[...,None]*d;out=radial(pre,W);png(out,OUT/f'{name}_radial.png');Image.open(OUT/f'{name}_radial.png').crop((900,100,1700,700)).save(OUT/f'{name}_radial_crop.png');dl=lab(out,N)[...,0]-q[...,0];Image.fromarray(np.uint8(np.rint(np.clip(m,0,1)*255))).save(OUT/f'{name}_radial_mask.png');Image.fromarray(np.uint8(np.clip(dl/.20,0,1)*255)).save(OUT/f'{name}_radial_actual.png');rows[name]={'core_dL':float(dl[core].mean()),'mean_weight':float(m.mean()),'core_weight':float(m[core].mean()),'green_dL':float(dl[int(.48*h):int(.54*h),int(.43*w):int(.49*w)].mean())};print(name,rows[name],flush=True)
(OUT/'radial_metrics.json').write_text(json.dumps(rows,indent=2))
