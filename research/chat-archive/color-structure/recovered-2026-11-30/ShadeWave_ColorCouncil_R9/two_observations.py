from experiment import *
from scipy.ndimage import gaussian_filter1d
# At capture 1, a sharp step blurred by s and a smooth pigment gradient
# of intrinsic width g, blurred by p=sqrt(s^2-g^2), have identical observations.
# At capture 2, assume both optical blur widths are scaled by known factor k.
# Intrinsic pigment profile is unchanged. This is an illustrative controlled model.
k=.4
width=np.geomspace(.012,.55,200); centers=np.linspace(-.13,.13,35)
T=np.array([ndtr((x-c)/s) for c in centers for s in width]);T-=T.mean(1,keepdims=True);T/=np.linalg.norm(T,axis=1,keepdims=True)
W=np.tile(width,len(centers))
def fit(a):
 y=a-a.mean(1,keepdims=True);d=a[:,-8:].mean(1)-a[:,:8].mean(1);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9);p=np.einsum('bnc,bc->bn',y,d);return W[np.argmax(p@T.T,axis=1)]
rng=np.random.default_rng(20261130);n=240; A=rng.uniform(.08,.65,(n,3));B=rng.uniform(.08,.65,(n,3));s=rng.uniform(.08,.32,n);c=rng.uniform(-.10,.10,n);noise=rng.uniform(.0005,.006,(n,1,1));e1=rng.normal(size=(n,65,3))*noise;e2=rng.normal(size=(n,65,3))*noise
def obs(w,e):return A[:,None,:]+(B-A)[:,None,:]*ndtr((x[None,:]-c[:,None])/w[:,None])[:,:,None]+e
first=obs(s,e1);w1=fit(first);true=obs(k*s,e2);w2=fit(true)
# practical tolerance in normalized width units
est=lambda w:np.sqrt(np.maximum((w*w-k*k*w1*w1)/(1-k*k),0))
threshold=.025
r={'n_per_case':n,'known_optical_scale':k,'threshold_intrinsic_width':threshold,'sharp_mix_pass':float((est(w2)<threshold).mean()),'pure_cases':{}}
for lo,hi in [(.05,.15),(.25,.45),(.55,.85)]:
 g=s*rng.uniform(lo,hi,n);p=np.sqrt(s*s-g*g);w_second=np.sqrt(g*g+(k*p)**2);second=obs(w_second,e2);wfit=fit(second);v=est(wfit)
 r['pure_cases'][str((lo,hi))]={'reject_as_not_sharp_mix':float((v>=threshold).mean()),'median_true_intrinsic_width':float(np.median(g)),'median_estimated_intrinsic_width':float(np.median(v)),'median_abs_error':float(np.median(abs(v-g)))}
# Digital blurring of identical observed arrays cannot distinguish them.
a=gaussian_filter1d(first,2,axis=1);b=gaussian_filter1d(first.copy(),2,axis=1);assert np.array_equal(a,b);r['digital_reblur_max_diff']=float(np.max(abs(a-b)))
(P/'two_observations.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
