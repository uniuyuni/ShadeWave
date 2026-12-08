from structure36 import *
import csv

def main():
 rows=[]
 for tag,path,s,mode in [('yellow','_DSF9281(1).jpg',(.55,.85),'L+'),('red','IMGP1299.JPG',(.45,.51),'hue'),('glass','_DSF9353(1).JPG',(.42,.69),'L+')]:
  x=load(Path('/mnt/data')/path);h,w=x.shape[:2];sp=(round(s[0]*(h-1)),round(s[1]*(w-1)));native,_=calc(x,sp);lo=area2(x);_,lowguard=calc(lo,(sp[0]//2,sp[1]//2));G=guided(x,lo,lowguard);d=edit(x,mode);q=lab(x,N);core=np.s_[sp[0]-6:sp[0]+7,sp[1]-6:sp[1]+7];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];m,z=evaluate36(x,sp);ds={'base':native['base'][...,None]*d};ds.update({k:v[...,None]*d for k,v in m.items()});ds['two_component_guard']=old.component(x,m['two_transfer'],mode)*G[...,None];ds['mean_component_guard']=old.component(x,m['mean_transfer'],mode)*G[...,None];
  png(x,OUT/f'{tag}_original.png');png(z['mean'],OUT/f'{tag}_mosaic.png');png(z['components'],OUT/f'{tag}_components.png');png(np.where(find_boundaries(z['labels'],mode='inner')[...,None],.85,z['mean']),OUT/f'{tag}_boundaries.png')
  for k,v in m.items():Image.fromarray(np.uint8(np.round(np.clip(v,0,1)*255))).save(OUT/f'{tag}_{k}_mask.png')
  def strength(z,k):return float(old.norm(lab(perceptual_y(x[core]+k*z[core],WEIGHTS['sRGB'],N),N)-q[core]).mean())
  target=strength(ds['base'],1)
  for name,v in ds.items():
   match=strength(v,3)>=target;k=brentq(lambda k:strength(v,k)-target,0,3) if match else 3;out=perceptual_y(x+k*v,WEIGHTS['sRGB'],N);dd=lab(out,N)-q;hf=dd-gf(dd,(2,2,0));rows.append(dict(tag=tag,method=name,matched=bool(match),amount=k,core=strength(v,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf)));png(out,OUT/f'{tag}_{name}_edit.png')
  log(tag,rows[-8:]);(OUT/'real.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
