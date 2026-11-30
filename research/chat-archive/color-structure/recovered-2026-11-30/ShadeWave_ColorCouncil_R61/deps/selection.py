"""Spot-color range research, not a calibrated probability or object mask.
LCh in OKLab, fixed source. Histogram KDE axis probes conditioned on other axes.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

def smooth(t):
    t=np.clip(t,0,1); return t*t*(3-2*t)
def diff(h,a):return (h-a+180)%360-180
def coordinates(q,anchor,scale):
    z=(q-anchor)/scale
    z[...,2]=diff(q[...,2],anchor[2])/scale[2]
    return z

def seed(q,x,y):
    a=q[y,x].copy(); v=q[max(0,y-6):y+7,max(0,x-6):x+7].reshape(-1,3)
    v=v[(v[:,1]>=.008)&(abs(diff(v[:,2],a[2]))<=40)]
    d=v-a; d[:,2]=diff(v[:,2],a[2]); s=np.clip(2*np.sqrt(np.mean(d*d,axis=0)),[.06,.035,12],[.22,.12,35])
    return a,s

def baseline(q,a,s):
    z=coordinates(q,a,s);return np.exp(-.5*np.sum(z*z,axis=-1))*smooth((q[...,1]-.005)/.025)

def fit(q,a,s):
    # Deterministic stratified image grid; max ~80k for usual aspect ratios.
    step=max(1,int(np.ceil(np.sqrt(q.shape[0]*q.shape[1]/80000))))
    z=coordinates(q[::step,::step].reshape(-1,3),a,s)
    centers=np.arange(-4,4.001,.05); edges=np.r_[centers-.025,centers[-1]+.025]
    profiles=[]
    for i in range(3):
        others=np.delete(z,i,axis=1); w=np.exp(-.5*np.sum(others*others,axis=1))
        hist=gaussian_filter1d(np.histogram(z[:,i],edges,weights=w)[0],4,mode='constant')
        # Anchor-associated peak, not the dominant color of the entire photo.
        peaks=find_peaks(hist)[0]; close=peaks[abs(centers[peaks])<=.8]
        p=close[np.argmin(abs(centers[close]))] if len(close) else np.argmin(abs(centers))
        bounds=[]
        for sign in [-1,1]:
            k=np.arange(p,len(hist) if sign==1 else -1,sign); d=hist[k]; xs=centers[k]*sign
            minima=find_peaks(-d)[0]; maxima=find_peaks(d)[0]; valley=None
            for m in minima:
                if xs[m]<.35 or xs[m]>2.8:continue
                nextp=maxima[maxima>m]
                if len(nextp):
                    peak=d[nextp[0]]
                    if peak>.06*d[0] and d[m]<.60*min(peak,d[0]):valley=float(xs[m]);break
            if valley is not None:
                # taper centered on density valley; never exclude the picked point.
                outer=max(.4,valley+.2); inner=max(.05,valley-.35); reason='valley'
            else:
                # no reliable competitor: conservative local Gaussian reference,
                # expand only where supported by a broad contiguous density mode.
                tails=np.where((d<.12*d[0])&(xs>.65))[0]; tail=float(xs[tails[0]]) if len(tails) else 2.5
                outer=float(np.clip(tail,1.3,2.6));inner=min(.65,outer*.4);reason='tail'
            bounds.append((inner,outer,reason))
        profiles.append(bounds)
    return profiles

def adaptive(q,a,s,profiles,guard=False):
    z=coordinates(q,a,s);m=np.ones(z.shape[:-1]);
    for i,(neg,pos) in enumerate(profiles):
        x=z[...,i];inn=np.where(x<0,neg[0],pos[0]);out=np.where(x<0,neg[1],pos[1]);m*=1-smooth((abs(x)-inn)/(out-inn))
    m=m*smooth((q[...,1]-.005)/.025)
    # No detectable separating valley: do not claim extra support.
    if guard and not any(v[2]=="valley" for pair in profiles for v in pair):return baseline(q,a,s)
    return m

def union(masks):
    return np.maximum.reduce(masks) # exact idempotence; C0, not generally C1
