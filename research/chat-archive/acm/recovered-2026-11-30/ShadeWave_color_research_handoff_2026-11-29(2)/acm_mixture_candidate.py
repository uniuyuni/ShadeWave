"""ACM mixture-aware local brightness prototype, scene-linear RGB, no GUI.
Given a coarse feathered mask and a representative endpoint, solve a convex
box-constrained scalar displacement problem. Not a physical alpha recovery.
Output bounds optional; in scene-linear RAW pass bounds=None.
"""
import numpy as np
import cv2

def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def lab(x):
    m=np.array([[.4122214708,.5363325363,.0514459929],[.2119034982,.6806995451,.1073969566],[.0883024619,.2817188376,.6299787005]],np.float64)
    n=np.array([[.2104542553,.793617785,-.0040720468],[1.9779984951,-2.428592205,.4505937099],[.0259040371,.7827717662,-.808675766]],np.float64)
    return np.cbrt(x@m.T)@n.T
def rgb(q):
    m=np.array([[1,.3963377774,.2158037573],[1,-.1055613458,-.0638541728],[1,-.0894841775,-1.291485548]],np.float64)
    n=np.array([[4.0767416621,-3.3077115913,.2309699292],[-1.2684380046,2.6097574011,-.3413193965],[-.0041960863,-.7034186147,1.707614701]],np.float64)
    return ((q@m.T)**3)@n.T
def yellow_score(x):
    q=lab(x);a,b=q[...,1],q[...,2];c=np.hypot(a,b);h=np.degrees(np.arctan2(b,a))%360;g=smooth((c-.006)/.04)
    v=np.stack([np.exp(-.5*((h-t+180)%360-180)**2/23**2)*g for t in [28,58,105,140,195,265,300,340]],-1)
    return v[...,2]/(v.sum(-1)+.06+1-g)
def blur(x,s):return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT101) if s>0 else x.copy()
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def enc(x):return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def lap(x):
    # graph Laplacian with Neumann boundary
    z=np.zeros_like(x);d=x[:,1:]-x[:,:-1];z[:,1:]+=d;z[:,:-1]-=d;d=x[1:]-x[:-1];z[1:]+=d;z[:-1]-=d;return z

def solve_field(prior,upper,length,iterations=500,tol=1e-6):
    """min 1/2||a-prior||² + length²/2||∇(a-prior)||², 0<=a<=upper.
    Gradient prior preserves requested transition; constraint-induced deviations smooth.
    Strong convexity + projected accelerated gradient, restart if objective increases.
    """
    p=np.asarray(prior,np.float32);u=np.asarray(upper,np.float32);lam=float(length)**2
    a=np.minimum(np.maximum(p,0),u);y=a.copy();t=1.;step=1/(1+8*lam)
    for it in range(iterations):
        d=y-p;v=np.clip(y-step*(d+lam*lap(d)),0,u)
        # adaptive restart (gradient scheme)
        nt=(1+np.sqrt(1+4*t*t))/2
        if np.sum((y-v)*(v-a),dtype=np.float64)>0:nt=1.;y=v.copy()
        else:y=v+(t-1)/nt*(v-a)
        a=v;t=nt
        if it%20==19:
            d=a-p;pg=a-np.clip(a-(d+lam*lap(d)),0,u)
            if np.max(np.abs(pg))<tol:break
    d=a-p;pg=a-np.clip(a-(d+lam*lap(d)),0,u)
    return a,{'iterations':it+1,'projected_gradient_max':float(np.max(np.abs(pg)))}

def apply(image,mask,endpoint,delta,prior=None,length=3.,bounds=(0.,1.),iterations=500):
    """image/endpoint/delta in SAME linear RGB basis. Prior is [0,1] contribution proxy.
    mask is an existing coarse local mask, not optical opacity. For general RAW supply
    a color selector in the working basis, plus endpoint transform; do not use sRGB scores.
    """
    x=np.asarray(image,np.float32);m=np.clip(np.asarray(mask,np.float32),0,1);F=np.asarray(endpoint,np.float32);D=np.asarray(delta,np.float32)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(D)) or not np.all(np.isfinite(m)):raise ValueError('nonfinite')
    if not np.any(D):return x.copy(),np.zeros_like(m),{'iterations':0,'projected_gradient_max':0.}
    if prior is None:prior=yellow_score(x)/max(float(yellow_score(F)),1e-6)
    p=m*np.clip(prior,0,1);u=m.copy()
    if bounds is not None:
        lo,hi=bounds
        if x.min()<lo-1e-6 or x.max()>hi+1e-6:raise ValueError('input outside declared output bounds')
        for k in range(3):
            if D[k]>0:u=np.minimum(u,np.maximum(0,(hi-x[...,k])/D[k]))
            elif D[k]<0:u=np.minimum(u,np.maximum(0,(lo-x[...,k])/D[k]))
    a,info=solve_field(p,u,length,iterations)
    return x+a[...,None]*D,a,info

def endpoint_edit(F,dL):
    """SDR reference only: endpoint hue constant, maximize chroma at requested L."""
    q=lab(np.asarray(F,np.float64));t=q.copy();t[0]=np.clip(q[0]+dL,0,1)
    if dL==0:return np.zeros(3)
    if np.all((rgb(t)>=0)&(rgb(t)<=1)):return rgb(t)-F
    lo=0.;hi=1.
    for _ in range(30):
        a=(lo+hi)/2;p=t.copy();p[1:]*=a
        if np.all((rgb(p)>=0)&(rgb(p)<=1)):lo=a
        else:hi=a
    t[1:]*=lo;return rgb(t)-F
