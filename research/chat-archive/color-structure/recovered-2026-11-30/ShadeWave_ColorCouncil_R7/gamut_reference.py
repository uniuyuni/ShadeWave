"""Display-referred C+ research only. No ICC conversion, RAW clamp, or production integration."""
import numpy as np
M=np.array([[1,.3963377774,.2158037573],[1,-.1055613458,-.0638541728],[1,-.0894841775,-1.291485548]])
N=np.array([[4.0767416621,-3.3077115913,.2309699292],[-1.2684380046,2.6097574011,-.3413193965],[-.0041960863,-.7034186147,1.707614701]])
# exact inverses of these rounded matrices, for consistent tests
XYZ_S=np.array([[.4123907992659595,.357584339383878,.1804807884018343],[.2126390058715104,.715168678767756,.0721923153607337],[.01933081871559185,.1191947797946259,.9505321522496607]])
XYZ_P=np.array([[.4865709486482162,.265667693169093,.1982172852343625],[.2289745640697488,.6917385218365064,.079286914093745],[0,.0451133818589026,1.043944368900976]])
XYZ_A=np.array([[.5766690429101305,.1855582379065463,.1882286462349947],[.297344975250536,.6273635662554661,.0752914584939979],[.0270313613864123,.0706888525358272,.9913375368376388]])
SPACES={'sRGB':N,'P3':np.linalg.solve(XYZ_P,XYZ_S)@N,'AdobeRGB':np.linalg.solve(XYZ_A,XYZ_S)@N}

def rgb(q,n):return (np.asarray(q)@M.T)**3@n.T
def lab(x,n):return np.cbrt(np.asarray(x)@np.linalg.inv(n).T)@np.linalg.inv(M).T

def realroots(p):
    return [r.real for r in np.roots(np.trim_zeros(np.asarray(p),'f')) if abs(r.imag)<1e-8]

def intervals(p,lo,hi):
    # p[channel] descending coefficients for RGB as functions of scalar variable.
    if hi<lo:return []
    cuts=[lo,hi]
    for a in p:
        for b in (0.,1.):
            z=a.copy();z[-1]-=b
            cuts.extend(r for r in realroots(z) if lo<r<hi)
    cuts=sorted(set(cuts));out=[]
    def ok(v):
        x=np.array([np.polyval(a,v) for a in p]);return np.all(x>=-2e-10) and np.all(x<=1+2e-10)
    for a,b in zip(cuts,cuts[1:]):
        if ok((a+b)/2):
            if out and abs(out[-1][1]-a)<1e-10:out[-1]=(out[-1][0],b)
            else:out.append((a,b))
    for a in cuts:
        if ok(a) and not any(x-1e-10<=a<=y+1e-10 for x,y in out):out.append((a,a))
    return sorted(out)

def ray_poly(q,d,n):
    u=M@q;v=M@d
    return n@np.array([v**3,3*u*v*v,3*u*u*v,u**3]).T

def connected_cap(q,d,n,limit):
    iv=intervals(ray_poly(q,d,n),0,limit)
    return max((b for a,b in iv if a<1e-9),default=0.)

class HueSlice:
    def __init__(self,h,n,grid=2049):
        self.h=h;self.n=n;self.e=np.array([0,np.cos(h),np.sin(h)]);self.k=M@self.e
        # RGB/L^3 as cubic in t=C/L. Include exact lower-bound roots,
        # and sample between them. t<=4 is a conservative domain for these 3 gamuts;
        # verify all positive intervals terminate before 4, separately.
        p=n@np.array([self.k**3,3*self.k**2,3*self.k,np.ones(3)]).T
        cuts=sorted(set([0.,4.]+[r for a in p for r in realroots(a) if 0<r<4]))
        ts=[]
        for a,b in zip(cuts,cuts[1:]):
            if np.min([np.polyval(v,(a+b)/2) for v in p])>=0:ts.extend(np.linspace(a,b,grid))
        self.t=np.array(ts);v=(1+self.t[:,None]*self.k)**3@n.T
        self.lmax=np.maximum(v.max(axis=1),1e-30)**(-1/3)
        self.lmax[np.min(v,axis=1)<-2e-10]=0
    def q(self,L,C):return np.array([L,C*np.cos(self.h),C*np.sin(self.h)])
    def capacity(self,lo,hi,C0):
        L=np.minimum(hi,self.lmax);valid=L>=lo-1e-12
        return max(C0,float(np.max(np.where(valid,L*self.t,0))))
    def l_intervals(self,C,lo,hi):
        k=C*self.k;p=self.n@np.array([np.ones(3),3*k,3*k*k,k**3]).T
        return intervals(p,lo,hi)
    def fixed(self,L,C,d):
        return L,C+connected_cap(self.q(L,C),self.e,self.n,d)
    def direction(self,L,C,d):
        x=rgb(self.q(L,C),self.n);v=rgb(self.q(L,C+d),self.n)-x
        cap=np.min(np.where(v>0,(1-x)/np.maximum(v,1e-100),np.where(v<0,-x/np.minimum(v,-1e-100),np.inf)))
        q=lab(x+np.clip(cap,0,1)*v,self.n);return q[0],np.linalg.norm(q[1:]),np.arctan2(q[2],q[1])
    def enhance(self,L,C,d,soft=True):
        # Equal OKLab-unit maximum lightness allowance (not calibrated preference).
        # Bounded display input only. The sampled capacity is conservative, not exact.
        if d<=0 or C<1e-12:return L,C
        lo=max(0,L-d);hi=min(1,L+d);H=self.capacity(lo,hi,C)-C
        if H<=1e-10:return L,C
        if soft:
            # C1 shoulder, joins identity at half the available gain; asymptotes to H.
            g=d if d<=H/2 else H-H/2*np.exp(-2*(d-H/2)/H)
        else:g=min(d,H)
        # numerical safety: interior of attainable chroma range by 1e-10
        g=max(0,min(g,H-1e-10))
        # For disjoint hue slices, this is not necessarily connected to the input.
        # Reference solver checks endpoint existence only. No production use.
        iv=self.l_intervals(C+g,lo,hi)
        if not iv:return L,C
        a,b=min(iv,key=lambda p:abs(np.clip(L,*p)-L));z=np.clip(L,a,b)
        if soft:
            # C1 smooth clamp, inside feasible interval. Width is provisional.
            w=min(g/4,(b-a)/2)
            if w>1e-12:
                if a-w<L<a+w:z=a+(L-a+w)**2/(4*w)
                elif b-w<L<b+w:z=b-(b-L+w)**2/(4*w)
        return float(z),C+g
    def nearest(self,L,C,d,soft=False):
        """Equal OKLab squared cost; grid + local refinement, no global proof."""
        if d<=0 or C<1e-12:return L,C
        from scipy.optimize import minimize_scalar
        H=self.capacity(0,1,C)-C
        if H<=1e-10:return L,C
        if soft:
            # soften only chroma request near full hue-slice capacity
            g=d if d<=H/2 else H-H/2*np.exp(-2*(d-H/2)/H)
        else:g=d
        T=C+g
        # C cannot fall below input; L in [C/t, Lmax(t)].
        with np.errstate(divide='ignore',invalid='ignore'):
            low=C/self.t;z=np.minimum(np.minimum(self.lmax,T/self.t),np.maximum(low,(L+self.t*T)/(1+self.t**2)))
        cost=(z-L)**2+(z*self.t-T)**2;cost[low>self.lmax+1e-12]=np.inf
        j=int(np.argmin(cost));best=(min(float(cost[j]),g*g),L,C)
        if cost[j]<g*g:best=(float(cost[j]),float(z[j]),float(z[j]*self.t[j]))
        def point(t):
            if t<=0:return np.inf,L,C
            v=(1+t*self.k)**3@self.n.T
            if np.min(v)<-2e-10:return np.inf,L,C
            top=min(float(v.max()**(-1/3)),T/t);bottom=C/t
            if top<bottom-1e-12:return np.inf,L,C
            l=float(np.clip((L+t*T)/(1+t*t),bottom,top));c=l*t
            return (l-L)**2+(c-T)**2,l,c
        if np.isfinite(cost[j]):
            a,b=self.t[max(0,j-1)],self.t[min(len(self.t)-1,j+1)]
            if b>a:
                opt=minimize_scalar(lambda t:point(t)[0],bounds=(a,b),method='bounded',options={'xatol':1e-13})
                p=point(opt.x)
                if p[0]<best[0]:best=p
        # include the original direction, including disconnected blue components
        p=point(C/L)
        if p[0]<best[0]:best=p
        # If request itself is valid, avoid numerical optimization error.
        x=rgb(self.q(L,T),self.n)
        if np.all(x>=0) and np.all(x<=1):return L,T
        return best[1],best[2]
