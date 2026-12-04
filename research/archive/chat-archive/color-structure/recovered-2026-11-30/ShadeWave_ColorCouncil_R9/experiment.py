import numpy as np, json, time
from pathlib import Path
from scipy.special import ndtr
from PIL import Image
P=Path(__file__).parent
x=np.linspace(-1,1,65)
# preregistered templates: Gaussian PSF edge profile, disk PSF edge profile
q=np.array([ndtr((x-c)/s) for c in np.linspace(-.18,.18,13) for s in np.geomspace(.045,.43,22)])
def disk(z):
 z=np.clip(z,-1,1);return .5+(np.arcsin(z)+z*np.sqrt(1-z*z))/np.pi
qd=np.array([disk((x-c)/s) for c in np.linspace(-.18,.18,13) for s in np.geomspace(.08,.85,22)])
Q=np.r_[q,qd]; Q=Q-Q.mean(1,keepdims=True); Q/=np.linalg.norm(Q,axis=1,keepdims=True)
def features(a):
 # RGB line fit, chromaticity of end plateaus, edge shape explained variance
 a=np.asarray(a); l=a[...,:8,:].mean(-2); r=a[...,-8:,:].mean(-2); d=r-l
 amp=np.linalg.norm(d,axis=-1); u=d/np.maximum(amp[...,None],1e-8)
 y=a-a.mean(-2,keepdims=True); proj=np.einsum('...nc,...c->...n',y,u)
 energy=np.sum(y*y,axis=(-2,-1)); pe=np.sum(proj*proj,axis=-1)
 line=1-pe/np.maximum(energy,1e-12)
 shape=1-np.max(np.maximum(proj@Q.T,0)**2,axis=-1)/np.maximum(pe,1e-12)
 chrom=np.linalg.norm(l/np.maximum(l.sum(-1,keepdims=True),1e-8)-r/np.maximum(r.sum(-1,keepdims=True),1e-8),axis=-1)
 # fixed thresholds, no fitting to test data. scores are diagnostics, not calibrated probabilities.
 ok=(amp>.025)&(line<.035)&(chrom>.025)
 return ok,ok&(shape<.025),line,shape,chrom,amp

def generate(seed,n=120):
 rng=np.random.default_rng(seed); out={k:[] for k in ['gauss_mix','disk_mix','textured_mix','same_chroma_mix','pure_shading','pure_linear_pigment','pure_smooth_pigment','pure_identical_gauss','pure_identical_disk']}
 for i in range(n):
  A=rng.uniform(.08,.65,3); B=rng.uniform(.08,.65,3); c=rng.uniform(-.12,.12); s=rng.uniform(.07,.34)
  a=ndtr((x-c)/s); b=disk((x-c)/(s*2)); noise=rng.normal(0,rng.uniform(.0003,.004),(65,3))
  mix=A+(B-A)*a[:,None]+noise; dm=A+(B-A)*b[:,None]+noise
  out['gauss_mix'].append(mix);out['pure_identical_gauss'].append(mix.copy());out['disk_mix'].append(dm);out['pure_identical_disk'].append(dm.copy())
  fa=1+rng.uniform(.015,.10)*np.sin(x*rng.uniform(12,28)+rng.uniform(0,6));fb=1+rng.uniform(.015,.10)*np.sin(x*rng.uniform(12,28)+rng.uniform(0,6))
  out['textured_mix'].append((1-a[:,None])*A*fa[:,None]+a[:,None]*B*fb[:,None]+noise)
  out['same_chroma_mix'].append(A*(.65+.65*a[:,None])+noise)
  out['pure_shading'].append(A*(.65+.65*(.5+.5*np.sin(x*rng.uniform(.7,2)+c))[:,None])+noise)
  # independent one-material pigment changes, can be smooth rather than step blur
  v=np.clip((x-c)/(rng.uniform(.4,1.0)*2)+.5,0,1)
  out['pure_linear_pigment'].append(A+(B-A)*v[:,None]+noise)
  t=np.clip((x-c)/rng.uniform(.45,1.2)*.5+.5,0,1); t=t*t*(3-2*t)
  out['pure_smooth_pigment'].append(A+(B-A)*t[:,None]+noise)
 return {k:np.array(v) for k,v in out.items()}

def real_map(path):
 a=np.asarray(Image.open(path).convert('RGB'),dtype=float)/255; a=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
 h,w=a.shape[:2]; ys=np.arange(16,h-16,2);xs=np.arange(16,w-16,2); yy,xx=np.meshgrid(ys,xs,indexing='ij'); m=np.zeros(yy.shape,bool); b=m.copy(); count=0
 # horizontal/vertical strips with bilinear interpolation from 33 samples to 65
 from scipy.ndimage import map_coordinates
 for dy,dx in [(0,1),(1,0)]:
  off=x*16; Y=yy[...,None]+off*dy; X=xx[...,None]+off*dx
  p=np.stack([map_coordinates(a[...,k],[Y,X],order=1,mode='nearest') for k in range(3)],-1)
  z=features(p); b|=z[0];m|=z[1]
 # center only, no dense extrapolation
 out=np.zeros((h,w,3),dtype=np.uint8); out[yy,xx]=np.where(m[...,None],np.array([245,180,50]),np.where(b[...,None],np.array([100,160,235]),np.array([30,30,30])))
 # display blocks only in measured region
 from scipy.ndimage import maximum_filter
 out=maximum_filter(out,size=(2,2,1)); orig=np.asarray(Image.open(path).convert('RGB')); overlay=orig.copy(); valid=np.any(out>0,axis=-1); marked=(out[...,0]>40)|(out[...,1]>40);overlay[marked]=(.42*orig[marked]+.58*out[marked]).astype(np.uint8)
 Image.fromarray(overlay).save(P/(path.stem.replace('_original','')+'_edge_evidence.png'))
 return {'sample_centers':int(m.size),'line_chroma_rate':float(b.mean()),'shape_rate':float(m.mean())}
if __name__=='__main__':
 t=time.perf_counter(); data=generate(20261129); stats={}
 for k,a in data.items():
  b,m,l,s,c,amp=features(a);stats[k]={'n':len(a),'line_chroma_pass':float(b.mean()),'edge_pass':float(m.mean()),'median_line_residual':float(np.median(l)),'median_shape_residual':float(np.median(s))}
 assert np.array_equal(data['gauss_mix'],data['pure_identical_gauss']);assert np.array_equal(data['disk_mix'],data['pure_identical_disk'])
 # paired images exactly equal even at 8-bit RGB, with identical noise
 def encode(a):return np.rint(np.clip(np.where(a<=.0031308,12.92*a,1.055*np.maximum(a,0)**(1/2.4)-.055),0,1)*255).astype(np.uint8)
 a=encode(data['gauss_mix'][0]); im=np.repeat(a[None,:,:],100,axis=0); im=np.repeat(im,5,axis=1)
 Image.fromarray(im).save(P/'identical_observation.png')
 real={k:real_map(P.parent/'color_council_r8'/f'{k}_original.png') for k in ['yellow','red','glass']}
 r={'synthetic':stats,'paired_max_difference':0.,'real_diagnostics':real,'seconds':time.perf_counter()-t,'thresholds':{'amp':.025,'line':.035,'chrom':.025,'shape':.025}}
 (P/'metrics.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
