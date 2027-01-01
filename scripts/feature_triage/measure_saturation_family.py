import sys, glob, os
sys.path.insert(0, '.')
import numpy as np, cv2
from effect_backends import color_separation_reference as csr
from cores import lens_character as lch, hlsrgb, core

M = np.array([[0.5293,0.3300,0.1407],[0.0982,0.8735,0.0283],[0.0169,0.1177,0.8655]],np.float32)
def load(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255
    h,w = im.shape[:2]; f = 1024/max(h,w)
    im = cv2.resize(im,(round(w*f),round(h*f)),interpolation=cv2.INTER_AREA)
    lin = np.where(im<=0.04045, im/12.92, ((im+0.055)/1.055)**2.4).astype(np.float32)
    return np.ascontiguousarray(lin @ M.T)
Yw = np.array([0.2126,0.7152,0.0722],np.float32)
def rc(img):
    y = img@Yw; d = img-y[...,None]
    return np.sqrt((d*d).sum(-1))/(np.maximum(y,0)+1e-4), y
def sat_slider(img, sat, vib=0):
    h = hlsrgb.rgb_to_hlc_gain(np.ascontiguousarray(img)); h0=h.copy()
    h[...,2] = core.calc_saturation(h[...,2], sat, vib)
    return hlsrgb.hlc_gain_to_rgb_ref(np.ascontiguousarray(h,dtype=np.float32), np.ascontiguousarray(h0,dtype=np.float32))
tools = {
 "Saturation +40": lambda im: sat_slider(im, 40),
 "Vibrance +50": lambda im: sat_slider(im, 0, 50),
 "Separation 100": lambda im: csr.apply_color_separation(im, color_separation=1.0),
 "Color Density +100": lambda im: csr.apply_color_separation(im, color_density=1.0),
 "Subtractive Sat +100": lambda im: csr.apply_color_separation(im, subtractive_saturation=1.0),
 "Opponent Contrast 100": lambda im: csr.apply_color_separation(im, opponent_contrast=1.0),
 "LensChar Density +100": lambda im: lch.apply_density(im, 100),
}
files = sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-08-04 Minatomirai/_DSF52*.JPG")))[:3] + \
        sorted(glob.glob(os.path.expanduser("~/Prototype/ShadeWave/photos/2026-02-21 Ochiai Miu Select/*.jpg")))[:2]
print("files", [os.path.basename(f) for f in files])
names = list(tools)
G = {n: [] for n in names}; L = {n: [] for n in names}
for f in files:
    im = load(f); rc0,y0 = rc(im)
    m = (rc0>0.03)&(y0>0.01)&(y0<0.9)
    for n,fn in tools.items():
        o = np.asarray(fn(im),dtype=np.float32); rc1,y1 = rc(o)
        G[n].append(np.log2((rc1[m]+1e-6)/(rc0[m]+1e-6))); L[n].append(np.log2(np.maximum(y1[m],1e-6)/y0[m]))
for n in names:
    g = np.concatenate(G[n]); l=np.concatenate(L[n])
    print(f"{n:24s} chroma gain median x{2**np.median(g):.2f} (p10 x{2**np.percentile(g,10):.2f}, p90 x{2**np.percentile(g,90):.2f}); luminance median {np.median(l):+.3f} EV")
print("pairwise correlation of per-pixel log chroma gain:")
print(" "*24 + " ".join(f"{i:>5d}" for i in range(len(names))))
for i,a in enumerate(names):
    ga = np.concatenate(G[a])
    print(f"{i} {a:22s}" + " ".join(f"{np.corrcoef(ga,np.concatenate(G[b]))[0,1]:5.2f}" for b in names))
