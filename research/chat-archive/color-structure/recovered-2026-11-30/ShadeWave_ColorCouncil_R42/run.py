exec(open('/mnt/data/r41/run.py').read().split('for name,k in')[0].replace("out=Path('/mnt/data/r41')","out=Path('/mnt/data/r42')"))
from scipy.optimize import minimize
# fit response on reduced image, evaluate post-gamut luminance gradients with fixed membership
ql=lch(low); zl=coordinates(ql,a,s); ll=ql[...,0]; ml=np.exp(-.5*(zl[...,1]**2+zl[...,2]**2))*smooth((ql[...,1]-.005)/.025); dl=edit(low,'L+'); knots=np.array([0,.2,.4,.6,a[0],.9,1.]); corel=np.s_[111:124,265:278]
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

def response(l,t):return PchipInterpolator(knots,t)(np.clip(l,0,1))
def evalcurve(t):
 p=radial(low+3*(ml*response(ll,t))[...,None]*dl,WEIGHTS['sRGB']); o=lab(p,N)[...,0]; return o
ref=evalcurve(np.ones(7)); target=np.mean((ref-ll)[corel]);
def score(t):
 o=evalcurve(t); loss=0
 for sig in [0,1,3]:
  u=gaussian_filter(ll,sig);v=gaussian_filter(o,sig)
  for axis in [0,1]:
   g=np.diff(u,axis=axis); j=np.diff(v,axis=axis); loss+=np.mean((j-g)**2)+3*np.mean(np.maximum(-j*np.sign(g),0)**2)
 return loss+ .05*(np.mean((o-ll)[corel])-target)**2 + .0001*np.mean(np.diff(t,2)**2)
init=np.array([.15,.35,.65,.9,1.,.5,.05]); res=minimize(score,init,method='L-BFGS-B',bounds=[(0,1.5)]*4+[(1,1)]+[(0,1.5)]*2,options={'maxiter':35,'ftol':1e-10});t=res.x;print('curve',t,'score',score(t),score(np.ones(7)),flush=True)
# D: both sides relaxed; E: chromaticity support near neutral guided by neighborhood, F: B with fitted response
from scipy.ndimage import gaussian_filter
k=1-smooth(abs(L-a[0])/.15); mD=base*np.exp(-.5*k*z[...,0]**2)
# low chroma continuation only where adjacent chromatic evidence supports it; no physical identity claim
num=gaussian_filter(base.astype(np.float32),18); den=gaussian_filter(smooth((q[...,1]-.005)/.025).astype(np.float32),18); support=np.divide(num,den,out=np.zeros_like(num),where=den>.05); mE=mD+(1-mD)*np.clip(support,0,1)*(1-smooth(q[...,1]/.10))*smooth(den/.35)
rows={}
for name,m,r in [('D',mD,np.ones_like(L)),('E',mE,np.ones_like(L)),('F',base,response(L,t))]:
 p=radial(x+3*(m*r)[...,None]*d,WEIGHTS['sRGB']);v=np.where(p<=.0031308,12.92*p,1.055*np.maximum(p,0)**(1/2.4)-.055); img=Image.fromarray(np.uint8(np.rint(np.clip(v,0,1)*255)));img.save(out/f'{name}.png');img.crop((900,100,1700,700)).save(out/f'{name}_crop.png');Image.fromarray(np.uint8(np.rint(np.clip(m,0,1)*255))).save(out/f'{name}_mask.png');Image.fromarray(np.uint8(np.rint(np.clip(m*r,0,1)*255))).save(out/f'{name}_response.png');delta=lab(p,N)[...,0]-L;rows[name]={'core_dL':float(delta[core].mean()),'green_dL':float(delta[green].mean()),'mean_weight':float(m.mean())};print(name,rows[name],flush=True)
(out/'metrics.json').write_text(json.dumps(dict(knots=knots.tolist(),response=t.tolist(),score_uniform=score(np.ones(7)),score_fit=score(t),optimizer_success=bool(res.success),results=rows),indent=2))
