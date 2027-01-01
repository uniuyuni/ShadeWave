import sys, glob, os
sys.path.insert(0, '.'); 
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure_saturation_family.py')).read().split("tools = {")[0]
exec(src)
files = sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-08-04 Minatomirai/_DSF52*.JPG")))[:3] + \
        sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-02-21 Ochiai Miu Select/*.jpg")))[:2]
ims = [load(f) for f in files]
def fit(target_fn, cand_fn, grid):
    best=None
    for s in grid:
        num=den=0.0
        for im in ims:
            t = np.asarray(target_fn(im),np.float32); c = np.asarray(cand_fn(im,s),np.float32)
            num += float(((t-c)**2).sum()); den += float(((t-im)**2).sum())
        r = (num/den)**0.5
        if best is None or r<best[1]: best=(s,r)
    return best
g = np.linspace(0.05,1.0,20)
print("Opponent 100 reproduced by Separation s:", fit(lambda im: csr.apply_color_separation(im, opponent_contrast=1.0), lambda im,s: csr.apply_color_separation(im, color_separation=s), g))
print("SubSat +100 reproduced by Density s:", fit(lambda im: csr.apply_color_separation(im, subtractive_saturation=1.0), lambda im,s: csr.apply_color_separation(im, color_density=s), g))
print("Density +100 reproduced by Saturation slider:", fit(lambda im: csr.apply_color_separation(im, color_density=1.0), lambda im,s: sat_slider(im, s*100), g))
print("Separation 100 reproduced by Saturation slider:", fit(lambda im: csr.apply_color_separation(im, color_separation=1.0), lambda im,s: sat_slider(im, s*100), g))
print("LensChar Density +100 reproduced by Saturation slider:", fit(lambda im: lch.apply_density(im,100), lambda im,s: sat_slider(im, s*100), g))
print("Vibrance +50 reproduced by Saturation slider:", fit(lambda im: sat_slider(im,0,50), lambda im,s: sat_slider(im, s*100), g))
