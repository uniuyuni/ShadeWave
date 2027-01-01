import sys, time
sys.path.insert(0, '.')
import numpy as np, cv2
t=time.time()
from effect_backends import subpixel_shift_reference as ss
rng = np.random.default_rng(0)
img = rng.random((128,128,3)).astype(np.float32)
a = ss.create_enhanced_image(img)
k = np.array([1,2,1],np.float32)/4
b = cv2.sepFilter2D(img, -1, k, k, borderType=cv2.BORDER_REPLICATE)
print("subpixel vs 3x3 binomial blur: max abs diff", float(np.abs(a-b).max()))
# high-frequency attenuation at Nyquist and half Nyquist
x = np.arange(256)
for period in (2,3,4,8):
    s = (0.5+0.25*np.cos(2*np.pi*x/period)).astype(np.float32)
    im = np.repeat(np.tile(s,(64,1))[...,None],3,axis=2)
    o = ss.create_enhanced_image(np.ascontiguousarray(im))
    amp_in = im[32,16:240,0].std(); amp_out=o[32,16:240,0].std()
    print(f"  period {period}px: contrast kept {amp_out/amp_in*100:.0f}%")

from cores import exposure_fusion_debevec as ef
# linear ramp 0..4 (HDR)
ramp = np.linspace(0, 4, 4096, dtype=np.float32)
im = np.repeat(np.tile(ramp,(16,1))[...,None],3,axis=2).copy()
hdr,_ = ef.exposure_fusion_debevec(im)
o = hdr[8,:,1]
print("exposure fusion on linear ramp 0..4:")
for v in (0.001,0.005,0.02,0.18,0.5,1.0,2.0,3.9):
    i = int(v/4*4095)
    print(f"  in {ramp[i]:.4f} -> out {o[i]:.4f} (ratio {o[i]/max(ramp[i],1e-9):.3f})")
print("  distinct output levels:", len(np.unique(np.round(o,6))), "of 4096 inputs; max out", float(o.max()))
# shadows: distinct levels below 0.01
m = ramp<0.01
print("  inputs below 0.01:", int(m.sum()), "distinct outputs:", len(np.unique(np.round(o[m],7))))
