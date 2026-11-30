from mosaic35 import *
from render_plan import load,png

def grid_transfer(x,sp,b):
 lo=reduce(x,b);mosaic=spread(lo,b,x.shape[:2]);p,_=palette(mosaic,'geometry');active=assign(x,p,[(*sp,1)]);return simplex(x,p)[...,active].sum(-1)
def main():
 checks=[]
 for kind in ['flat','near','texture','ring','pure','fine']:
  for i in range(4,8):
   x,F,a,sp=source(kind,i);checks.append(dict(kind=kind,seed=i,mae4=mae(grid_transfer(x,sp,4),a),mae8=mae(grid_transfer(x,sp,8),a)))
 (OUT/'grid_control.json').write_text(json.dumps(checks,indent=2));log('grid palette control',np.mean([r['mae4'] for r in checks]),np.mean([r['mae8'] for r in checks]));rows=[]
 for tag,path,s,mode in [('yellow','_DSF9281(1).jpg',(.55,.85),'L+'),('red','IMGP1299.JPG',(.45,.51),'hue'),('glass','_DSF9353(1).JPG',(.42,.69),'L+')]:
  x=load(Path('/mnt/data')/path);h,w=x.shape[:2];sp=(round(s[0]*(h-1)),round(s[1]*(w-1)));v,info,maps,guard=evaluate(x,sp);lo=area2(x);_,lowguard=calc(lo,(sp[0]//2,sp[1]//2));G=guided(x,lo,lowguard);d=edit(x,mode);q=lab(x,N);core=np.s_[sp[0]-6:sp[0]+7,sp[1]-6:sp[1]+7];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];ds={n:v[n][...,None]*d for n in ['base','r34','grid4','grid4_guided','grid4_residual','grid8_residual','slic_transfer','pyramid_disagreement']};ds['grid4_component_guard']=old.component(x,v['grid4_residual'],mode)*G[...,None];ds['r34_component_guard']=old.component(x,v['r34'],mode)*G[...,None];ds['slic_component_guard']=old.component(x,v['slic_transfer'],mode)*G[...,None];ds['pyramid_component_guard']=old.component(x,v['pyramid_disagreement'],mode)*G[...,None]
  def strength(z,k):return float(old.norm(lab(perceptual_y(x[core]+k*z[core],WEIGHTS['sRGB'],N),N)-q[core]).mean())
  target=strength(ds['base'],1)
  png(x,OUT/f'{tag}_original.png')
  for name,z in maps.items():png(z,OUT/f'{tag}_{name}_mosaic.png')
  for name in ['grid4','grid4_guided','grid4_residual','grid8_residual','slic_raw','slic_transfer','pyramid_disagreement']:
   Image.fromarray(np.uint8(np.round(np.clip(v[name],0,1)*255))).save(OUT/f'{tag}_{name}_mask.png')
  for name,z in ds.items():
   match=strength(z,3)>=target;k=brentq(lambda k:strength(z,k)-target,0,3) if match else 3;out=perceptual_y(x+k*z,WEIGHTS['sRGB'],N);dd=lab(out,N)-q;hf=dd-gf(dd,(2,2,0));r=dict(tag=tag,method=name,matched=bool(match),amount=k,core=strength(z,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf));rows.append(r);png(out,OUT/f'{tag}_{name}_edit.png')
  log(tag,rows[-12:]);(OUT/'real.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
