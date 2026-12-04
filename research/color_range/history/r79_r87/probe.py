import sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/ShadeWave')
src = Path('/home/user/ShadeWave/research/color_range/history/r76/wb_consistency.py').read_text()
src = src.replace("OUT.mkdir(parents=True, exist_ok=True)", "").replace("D = Path('/Users/uniuyuni/ResearchData/ShadeWave')", "D = Path('/mnt/user-data/uploads/ShadeWave')")
mod = types.ModuleType('w'); mod.__file__ = '/home/user/ShadeWave/research/color_range/history/r76/wb_consistency.py'
exec(compile(src[:src.index('def exp_A')] + src[src.index('# ---------------------------------------------------------------- B: real'):src.index('def exp_B')], 'w', 'exec'), mod.__dict__)
from research.color_common import oklab as cc
key = sys.argv[1]; x = mod.decode_camwb(mod.RAWD / mod.RAW[key]); h, w = x.shape[:2]; px = mod.eyedropper(key, h, w)
q = cc.prophoto_to_oklab(x)
def show(name, X, Y):
    p = q[Y-3:Y+4, X-3:X+4].reshape(-1, 3); m = np.median(p, 0)
    print(f'{name} ({X},{Y}) L {m[0]:.3f} C {np.hypot(m[1], m[2]):.4f} hue {np.degrees(np.arctan2(m[2], m[1])) % 360:.1f}')
show('seed', *px)
for a in sys.argv[2:]:
    X, Y = map(int, a.split(',')); show('pt', X, Y)
