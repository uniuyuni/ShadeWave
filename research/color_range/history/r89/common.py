"""R89 shared pipeline: decided range (spot_full L.25 + colour-guided filter r8/1e-3), exposure-type lightness,
R67 'endpoints' mixing layer (port of simulator/engine.js mixing()), radial sRGB display. Python port of engine.js."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter as uf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.color_common import oklab as cc  # noqa: E402
from research.color_range.history.r70 import range_methods as RM  # noqa: E402

D = Path('/Users/uniuyuni/ResearchData/ShadeWave')
RAWD, OUT = D / 'inputs', D / 'runs/r89'
CACHE = OUT / '_cache'
RAW = {'yellow': '_DSF9281.RAF', 'IMGP2139': 'IMGP2139.PEF', 'IMGP1322': 'IMGP1322.PEF', 'glass': '_DSF9353.RAF'}
YP = np.array([0.2880402, 0.7118741, 0.0000857])
P2S = np.array([[2.0343995094299316, -0.7274498343467712, -0.3067905902862549],
                [-0.22880785167217255, 1.2317016124725342, -0.0029167779721319675],
                [-0.008567693643271923, -0.1532498449087143, 1.161577582359314]])
WS = np.array([0.2126390058715104, 0.715168678767756, 0.0721923153607337])
smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))


def load(key):
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f'{key}.npy'
    if f.exists(): return np.load(f)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r76'))
    import importlib.util as iu
    spec = iu.spec_from_file_location('wb', Path(__file__).resolve().parents[1] / 'r76/wb_consistency.py')
    wb = iu.module_from_spec(spec); spec.loader.exec_module(wb)
    x = wb.decode_camwb(RAWD / RAW[key]).astype(np.float64)
    p99 = float(np.percentile(x @ YP, 99))
    if p99 > 10: x = x * (1.5 / p99)
    h, w = x.shape[:2]; px = wb.eyedropper(key, h, w)
    np.save(f, x); np.save(CACHE / f'{key}_px.npy', np.array(px))
    return x


def eyedropper(key): return tuple(int(v) for v in np.load(CACHE / f'{key}_px.npy'))


def box(z, r): return uf(z, 2 * r + 1, mode='reflect')


def guided_multi(G, P, r, eps):
    """Colour guided filter: guide G (h,w,3), inputs P (h,w,k) filtered independently with the same guide."""
    mG = np.stack([box(G[..., i], r) for i in range(3)], -1)
    V = np.empty(G.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            V[..., i, j] = V[..., j, i] = box(G[..., i] * G[..., j], r) - mG[..., i] * mG[..., j]
    V += eps * np.eye(3); Vi = np.linalg.inv(V)
    out = np.empty(P.shape)
    for k in range(P.shape[-1]):
        p = P[..., k]; mp = box(p, r)
        cov = np.stack([box(G[..., i] * p, r) - mG[..., i] * mp for i in range(3)], -1)
        a = np.einsum('...ij,...j->...i', Vi, cov); b = mp - (a * mG).sum(-1)
        out[..., k] = (np.stack([box(a[..., i], r) for i in range(3)], -1) * G).sum(-1) + box(b, r)
    return out


def rng(x, px):
    """Decided range: raw spot_full (L weight .25, weak-tail cut, normalised) -> colour-guided filter (L,2a,2b; r8, 1e-3)."""
    q = cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64)
    m0 = RM.spot_full(q.astype(np.float32), px, l_weight=.25).astype(np.float64)
    return np.clip(guided_multi(q * np.array([1, 2, 2]), m0[..., None], 8, 1e-3)[..., 0], 0, 1), q


def T(x, stops=1.6, knee=.7):
    """Exposure-type lightness (engine.js applyPointACM, light=1): ratio gain with soft shoulder on ProPhoto Y."""
    g = 2 ** stops; Y0 = np.maximum(x @ YP, 1e-6)
    sh = lambda v: np.where(v > knee, knee + (1 - knee) * np.tanh((v - knee) / (1 - knee)), v)
    return x * ((Y0 + sh(Y0 * g) - sh(Y0)) / Y0)[..., None]


def gblur(z, s):  # engine.js gblur: three boxes
    k = max(3, 2 * round(np.sqrt(s * s + 1) * .5) + 1)
    for _ in range(3): z = uf(z, k, mode='reflect')
    return z


def mixing(x, m, sigma=12):
    """Port of engine.js mixing() (R67 endpoints layer). Returns F (h,w,3), a, gate."""
    wF, wB = smooth((m - .72) / .23), smooth((.18 - m) / .15)
    def field(wt):
        den, den3 = gblur(wt, sigma), gblur(wt, 3 * sigma); out = np.empty(x.shape)
        for c in range(3):
            v = x[..., c] * wt; a, a3 = gblur(v, sigma), gblur(v, 3 * sigma)
            out[..., c] = (a + .002 * (a3 / (den3 + 1e-9))) / (den + .002)
        return out, den3
    F, dF3 = field(wF); B, dB3 = field(wB)
    d, e = F - B, x - B; dd = (d * d).sum(-1)
    a = np.clip((e * d).sum(-1) / (dd + 1e-8), 0, 1)
    res = np.sqrt(((e - a[..., None] * d) ** 2).sum(-1)); sep = np.sqrt(dd)
    scale = .5 * (np.abs(F[..., 1]) + np.abs(B[..., 1])) + .05
    conf = np.exp(-.5 * (res / (.035 * scale / .18 + .15 * sep)) ** 2) * smooth(sep / (.12 * scale / .18)) \
        * smooth(dF3 / .02) * smooth(dB3 / .02)
    gate = conf * smooth((1 - m) / .15) * smooth(a / .06)
    return F, gblur(a, 2.5), gblur(gate, 2.5)


def apply_current(x, m): return x + m[..., None] * (T(x) - x)


def apply_endpoints(x, m):
    F, a, g = mixing(x, m); d = m[..., None] * (T(x) - x)
    return x + d + g[..., None] * (a[..., None] * (T(F) - F) - d)


def display(y):
    """ProPhoto linear -> linear sRGB -> R67 radial (Y kept, chroma scaled into gamut) -> sRGB 8-bit."""
    s = y @ P2S.T; Y = s @ WS; d = s - Y[..., None]
    lo, hi = np.maximum(Y, 1e-30), np.maximum(1 - Y, 1e-30)
    rr = np.maximum((-d).max(-1) / lo, d.max(-1) / hi)
    sc = np.where(rr > 0, np.minimum(rr, 1) / np.where(rr > 0, rr, 1), 1)
    o = Y[..., None] + sc[..., None] * d
    o = np.where((Y >= 1)[..., None], 1, np.where((Y <= 0)[..., None], 0, o))
    o = np.clip(o, 0, 1); v = np.where(o <= .0031308, 12.92 * o, 1.055 * o ** (1 / 2.4) - .055)
    return np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)


def L_of(y): return cc.prophoto_to_oklab(y.astype(np.float32))[..., 0].astype(np.float64)
