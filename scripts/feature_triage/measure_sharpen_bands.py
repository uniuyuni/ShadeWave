import sys
sys.path.insert(0, '.')
import numpy as np, cv2
from effect_backends import local_contrast_reference as lc
from cores import capture_sharpening as cs, lens_character as lch
from cores import exposure_fusion_debevec as ef

# exposure fusion: shadow posterization
ramp = np.geomspace(1e-4, 0.02, 4096).astype(np.float32)
im = np.repeat(np.tile(ramp,(16,1))[...,None],3,axis=2).copy()
hdr,_ = ef.exposure_fusion_debevec(im)
o = hdr[8,:,1]
print("fusion shadows 1e-4..0.02 (7.6 EV span): distinct outputs", len(np.unique(np.round(o,7))), "of 4096; largest step EV",
      float(np.max(np.abs(np.diff(np.log2(np.maximum(np.unique(o),1e-9)))))))

W,H = 4096, 768
x = np.arange(W, dtype=np.float32)
def sine_img(period, amp_ev=0.1):
    ly = amp_ev*np.sin(2*np.pi*x/period)
    y = (0.18*np.exp2(ly)).astype(np.float32)
    return np.ascontiguousarray(np.repeat(np.tile(y,(H,1))[...,None],3,axis=2))
def amp(img):
    y = img[H//2, 512:W-512] @ np.array([0.2126,0.7152,0.0722],np.float32)
    ly = np.log2(np.maximum(y,1e-9)); ly = ly-ly.mean()
    return float(np.sqrt(2)*ly.std())
try:
    from cores import core
    usm = lambda im: core.unsharp_mask(im, 1.5, 1.5)
except Exception as e:
    print("core import failed", e); usm=None
tools = {
 "CaptureSharp 40(default)": lambda im: cs.capture_sharpen_reference(im, cs.slider_to_amount(40)),
 "CaptureSharp 100": lambda im: cs.capture_sharpen_reference(im, cs.slider_to_amount(100)),
 "Unsharp 100/sigma50": usm,
 "Texture +100": lambda im: lc.apply_texture(im, 0.5, 4096),
 "LensChar Rendering +100": lambda im: lch.apply_rendering(im, 100),
 "MicroContrast +100": lambda im: lc.apply_microcontrast(im, 0.5, 4096),
 "Clarity +100": lambda im: lc.apply_clarity(im, 1.0, 4096),
}
periods = [2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512]
print("period_px," + ",".join(str(p) for p in periods))
for name,f in tools.items():
    if f is None: continue
    row=[]
    for p in periods:
        im = sine_img(p); a0=amp(im); a1=amp(np.asarray(f(im),dtype=np.float32))
        row.append(a1/a0)
    print(name+","+",".join(f"{g:.2f}" for g in row))
