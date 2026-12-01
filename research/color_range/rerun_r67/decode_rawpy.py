"""Re-create the R56/R62 2048px decodes with rawpy (LibRaw) using the same settings as deps/decode.py:
16-bit, sRGB output primaries, linear gamma, no auto-bright, LibRaw default WB/demosaic."""
import sys
from pathlib import Path
import numpy as np, rawpy
from PIL import Image, ImageCms
from scipy.ndimage import zoom, gaussian_filter
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
groups = {'r56': ['_IMG2338.DNG', 'IMGP2139.PEF', 'IMGP2166.PEF'],
          'r62': ['IMGP1241.PEF', 'IMGP1239.PEF', 'IMGP1322.PEF', 'IMGP1508.PEF', 'IMGP1620.PEF']}
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
for g, names in groups.items():
    for name in names:
        if not (src / name).exists():
            print('missing', name); continue
        with rawpy.imread(str(src / name)) as r:
            a = r.postprocess(output_bps=16, output_color=rawpy.ColorSpace.sRGB, no_auto_bright=True, gamma=(1, 1))
        print(name, a.shape, flush=True)
        scale = 2048 / max(a.shape[:2]); x = a.astype(np.float32) / 65535; del a
        x = zoom(gaussian_filter(x, (.5 / scale, .5 / scale, 0)), (scale, scale, 1), order=1)
        out = dst / g; np.save(out / (Path(name).stem + '.npy'), x)
        v = np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)
        Image.fromarray(np.uint8(np.rint(np.clip(v, 0, 1) * 255))).save(out / (Path(name).stem + '.jpg'), quality=96, icc_profile=icc)
