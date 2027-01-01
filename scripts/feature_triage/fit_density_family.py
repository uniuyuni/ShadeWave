import sys, glob, os
sys.path.insert(0, '.')
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure_saturation_family.py')).read().split("tools = {")[0]
exec(src)
files = sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-08-04 Minatomirai/_DSF52*.JPG")))[:3] + \
        sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-02-21 Ochiai Miu Select/*.jpg")))[:2]
ims = [load(f) for f in files]
def fit(target_fn, cand_fn, grid):
    best=None
    T=[np.asarray(target_fn(im),np.float32) for im in ims]
    for s in grid:
        num=den=0.0
        for im,t in zip(ims,T):
            c = np.asarray(cand_fn(im,s),np.float32)
            num += float(((t-c)**2).sum()); den += float(((t-im)**2).sum())
        r = (num/den)**0.5
        if best is None or r<best[1]: best=(round(float(s),2),round(r,3))
    return best
g = np.linspace(0.05,1.0,20)
print("LensChar Density +100 by SubSat s:", fit(lambda im: lch.apply_density(im,100), lambda im,s: csr.apply_color_separation(im, subtractive_saturation=s), g))
print("LensChar Density +100 by Density s:", fit(lambda im: lch.apply_density(im,100), lambda im,s: csr.apply_color_separation(im, color_density=s), g))
print("SubSat +100 by LensChar Density s:", fit(lambda im: csr.apply_color_separation(im, subtractive_saturation=1.0), lambda im,s: lch.apply_density(im,s*100), g))
print("Density +100 by Separation s:", fit(lambda im: csr.apply_color_separation(im, color_density=1.0), lambda im,s: csr.apply_color_separation(im, color_separation=s), g))
