import numpy as np,io,json,time
from PIL import Image,ImageCms
from network import local_matrix,remote_matrix,solve,maps,edit,lab,N,P
from output_mapping import perceptual_y,WEIGHTS

def srgb(x):return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def lin(s):return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def png(z,name):Image.fromarray(np.uint8(np.round(np.clip(z,0,1)*255))).save(P/name)
rows=[]
for file,tag,sp,neg,mode in [('_DSF9281(1).jpg','yellow',(.85,.55),(.43,.63),'L+'),('IMGP1299.JPG','red',(.51,.45),(.29,.65),'hue'),('_DSF9353(1).JPG','glass',(.69,.42),(.38,.72),'L+')]:
 im=Image.open('/mnt/data/'+file);icc=im.info.get('icc_profile');im=im.convert('RGB')
 if icc:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB')
 im.thumbnail((160,160),Image.Resampling.LANCZOS);s=np.array(im)/255.;x=lin(s);h,w=x.shape[:2];sp=(round(sp[1]*(h-1)),round(sp[0]*(w-1)));neg=(round(neg[1]*(h-1)),round(neg[0]*(w-1)));spots=[(*sp,1),(*neg,0)];sh=x.shape[:2];png(s,f'{tag}_original.png');p,r,pr,c=maps(x,spots);L=local_matrix(x);R=remote_matrix(x)
 for name,fn in [('base',lambda:p),('local',lambda:solve(L,sh,spots)),('dual',lambda:solve(L+R,sh,spots)),('local_seed',lambda:solve(L,sh,spots,pr,c))]:
  now=time.perf_counter()
  try:m=fn()
  except RuntimeError as e:print(tag,name,e,flush=True);rows.append(dict(tag=tag,method=name,error=str(e)));continue
  secs=time.perf_counter()-now;png(m,f'{tag}_{name}_mask.png');d=edit(x,mode);out=perceptual_y(x+m[...,None]*d,WEIGHTS['sRGB'],N);png(srgb(out),f'{tag}_{name}_edit.png');q=lab(out,N)-lab(x,N);row=dict(tag=tag,method=name,seconds=secs,selected=float((m>.5).mean()),mean=float(m.mean()),spot_value=float(m[sp]),neg_value=float(m[neg]),spot_delta=float(np.linalg.norm(q[sp])),negative_delta=float(np.linalg.norm(q[neg])),shape=[h,w],spot=sp,neg=neg,ICC=bool(icc));rows.append(row);print(row,flush=True)
 (P/'real.json').write_text(json.dumps(rows,indent=2))
