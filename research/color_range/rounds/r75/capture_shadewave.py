"""R75 stage (c): run ShadeWave's own pipeline headless and capture the RGB that enters the existing HLS block.

usage (from the ShadeWave repo root, in its pixi env; reads the app code, changes nothing):
    PYTHONDONTWRITEBYTECODE=1 pixi run python <this file> <out dir> <raw> [<raw> ...]
Writes <out dir>/<stem>_c.npy: linear ProPhoto float32, long edge 1024 (same downscale as r68 pure.decode_raw).
Same load/export path as scripts/compare_decode_process.py render_final (default params, app auto exposure,
no saved .pmck edits). The image is captured at lv2['rgb2hls2'].make_diff, i.e. after WB, exposure, contrast,
tone, curves, dehaze, clarity, CLAHE etc. with their defaults, and before HLS/vibrance/saturation and later effects.
gpu_device is set to "cpu" so no Metal work is started.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter as gf, zoom

ROOT = Path.cwd()
for p in (ROOT, ROOT / 'tests', ROOT / 'scripts'):
    sys.path.insert(0, str(p))


def downscale(x, long_edge=1024):
    s = long_edge / max(x.shape[:2])
    return zoom(gf(x, (.5 / s, .5 / s, 0)), (s, s, 1), order=1).astype(np.float32)


def capture(path):
    import config
    import effects
    import params
    import pipeline
    from cores.mask2 import Mask2HeadlessPipeline
    from enums import ImageFidelity
    from imageset import ImageSet
    from compare_decode_process import _install_config, read_exif

    exif = read_exif(path)
    _install_config('pv1')  # app default (config.py; config.json does not override it)
    config._config['gpu_device'] = 'cpu'
    param = {}
    imgset = ImageSet()
    _, _, _, param = imgset._load_raw_process(None, str(path), dict(exif), param)
    if imgset.img is None:
        raise RuntimeError(f'load failed: {path}')
    params.apply_original_geometry_if_missing(param, imgset.img)
    me = Mask2HeadlessPipeline()
    me.set_texture_size(imgset.img.shape[1], imgset.img.shape[0])
    me.set_primary_param(param, params.get_disp_info(param))
    me.set_ref_image(imgset.img, imgset.img)
    param['_source_file_path'] = str(path)
    param['image_fidelity'] = ImageFidelity.FULL.value
    fx = effects.create_effects()
    got = {}
    eff = fx[2]['rgb2hls2']
    orig = eff.make_diff

    def grab(rgb, p, efconfig):
        got.setdefault('rgb', np.array(rgb, dtype=np.float32, copy=True))
        return orig(rgb, p, efconfig)

    eff.make_diff = grab
    pipeline.export_pipeline(imgset.img, fx, param, me)
    del imgset; gc.collect()
    if 'rgb' not in got:
        raise RuntimeError('rgb2hls2 was not reached')
    return got['rgb'], dict(auto_exposure=float(param.get('auto_exposure', 0)))


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    info = {}
    for f in sys.argv[2:]:
        rgb, meta = capture(Path(f))
        x = downscale(rgb[..., :3])
        np.save(out / f'{Path(f).stem}_c.npy', x)
        meta.update(shape_full=list(rgb.shape), min=float(x.min()), max=float(x.max()), median=float(np.median(x)))
        info[Path(f).stem] = meta
        print(Path(f).stem, meta, flush=True)
    (out / 'capture_c.json').write_text(json.dumps(info, indent=1))
