import numpy as np,json,io
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageCms
from audit import P,scene,walker,local,edit,lab,N,lch,baseline,seed
from output_mapping import perceptual_y,WEIGHTS

def masks(z,sp,neg):
 q=lch(z);p=baseline(q,*seed(q,sp[1],sp[0]));n=baseline(q,*seed(q,neg[1],neg[0]));r=p/(p+n+1e-12)
 return {'Gaussian+':p,'Gaussian+-':r,'random_walk':walker(z,[sp,neg],[1,0]),'local_affine':local(z,[sp,neg],[1,0])}

def scores(a,m):return dict(mae=float(abs(a-m).mean()),foreground=float(m[a>.999].mean()),background=float(m[a<.001].mean()))
rows=[]
for kind in ['flat','textured','near','islands']:
 for i in range(6):
  if kind=='islands':
   rng=np.random.default_rng(800+i);yy,xx=np.indices((44,72));a=gaussian_filter((((xx-13)**2+(yy-22)**2<9**2)|((xx-58)**2+(yy-22)**2<9**2)).astype(float),1.6);F=np.array([.62,.43,.055]);B=np.array([.13,.29,.08]);z=a[...,None]*F+(1-a[...,None])*B+rng.normal(0,.0008,(*a.shape,3));sp=(22,13);neg=(22,36)
  else:_,z,_,_,a=scene(kind,i);sp=(22,5);neg=(22,66)
  for name,m in masks(z,sp,neg).items():
   row=dict(kind=kind,seed=i,method=name,**scores(a,m));
   if kind=='islands':row['other_island']=float(m[(a>.999)&(xx>40)].mean())
   rows.append(row)
real=[]
for file,tag,sp,neg in [('IMGP1299.JPG','red',(.51,.45),(.29,.65)),('_DSF9353(1).JPG','glass',(.69,.42),(.38,.72))]:
 im=Image.open('/mnt/data/'+file);icc=im.info.get('icc_profile');im=im.convert('RGB')
 if icc:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB')
 im.thumbnail((240,240),Image.Resampling.LANCZOS);im.save(P/f'{tag}_original.png');s=np.asarray(im)/255.;z=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);h,w=z.shape[:2];sp=(round(sp[1]*(h-1)),round(sp[0]*(w-1)));neg=(round(neg[1]*(h-1)),round(neg[0]*(w-1)))
 for name,m in masks(z,sp,neg).items():
  tag2=name.replace('+','p').replace('-','n');Image.fromarray(np.round(m*255).clip(0,255).astype('uint8')).save(P/f'{tag}_{tag2}_mask.png');d=edit(z,'hue') if tag=='red' else edit(z,'L+');out=perceptual_y(z+m[...,None]*d,WEIGHTS['sRGB'],N);sout=np.where(out<=.0031308,out*12.92,1.055*np.maximum(out,0)**(1/2.4)-.055);Image.fromarray(np.round(sout*255).clip(0,255).astype('uint8')).save(P/f'{tag}_{tag2}_edit.png');real.append(dict(tag=tag,method=name,shape=[h,w],spot=sp,negative=neg,spot_rgb=s[sp].tolist(),negative_rgb=s[neg].tolist(),mean=float(m.mean()),selected=float((m>.5).mean()),spot_value=float(m[sp]),negative_value=float(m[neg]),ICC=bool(icc)))
(P/'follow.json').write_text(json.dumps(dict(rows=rows,real=real),indent=2))
for kind in ['flat','textured','near','islands']:
 for name in ['Gaussian+','Gaussian+-','random_walk','local_affine']:
  r=[s for s in rows if s['kind']==kind and s['method']==name];print(kind,name,*[round(np.mean([s[k] for s in r]),6) for k in ['mae','foreground','background']],round(np.mean([s['other_island'] for s in r]),6) if kind=='islands' else '')
for r in real:print(r)
