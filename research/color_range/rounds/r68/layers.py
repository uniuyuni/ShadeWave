"""R68: R67 rewritten as four explicit layers (research only, not used by the application).

The arithmetic is R67's (recovered run67.py / run63.py / deps), unchanged; only the structure is new:

  layer 1  range       : spot -> membership m, stabilised memberships, operation displacement d
  layer 2  mixing      : F, alpha, gate and the evidence terms (hg, tg, local)
  layer 3  allocation  : how much of the endpoint edit each mixed pixel receives (combine)
  layer 4  output      : white handling (base) and display mapping (radial, render)

Cross-layer signals are named explicitly:
  * ``white_strength``  (layer 4 -> layer 1): R64+ widen the selection where the edited colour nears white
  * ``base``            (layer 4 used before layer 2/3)
  * ``target via radial(Fe)`` (layer 4 inside layer 3)
These are what make ACM / mixing / output hard to separate; see ../LAYERS.md.

Working space is R67's: linear sRGB from an 8-bit JPEG, long edge 1024. Not ProPhoto, not HDR.
"""
from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter as gf, grey_closing
from skimage.transform import resize

R67 = Path(__file__).resolve().parents[3] / "archive/chat-archive/color-structure/recovered-2026-11-30/ShadeWave_ColorCouncil_R67"
sys.path.insert(0, str(R67 / "deps"))
from experiment import W, endpoints, render  # noqa: E402  (R67 deps, unchanged)
from gamut_reference import N, lab, rgb  # noqa: E402
from output_mapping import radial  # noqa: E402
from selection import coordinates, seed, smooth  # noqa: E402

cv2.setNumThreads(1)

# Spots and inputs exactly as run63.py `files` (yellow uses fixed seeds, red/glass relative spots).
SPOTS = {'_IMG2338': (316, 194), 'IMGP2139': (367, 261), 'IMGP2166': (353, 200),
         'IMGP1241': (350, 90), 'IMGP1239': (220, 332), 'IMGP1322': (340, 245),
         'IMGP1508': (220, 180), 'IMGP1620': (333, 238), 'yellow': None, 'red': None, 'glass': None}
PATHS = {**{n: f'r56/{n}.jpg' for n in ('_IMG2338', 'IMGP2139', 'IMGP2166')},
         **{n: f'r62/{n}.jpg' for n in ('IMGP1241', 'IMGP1239', 'IMGP1322', 'IMGP1508', 'IMGP1620')},
         'yellow': '_DSF9281(1).jpg', 'red': 'IMGP1299.JPG', 'glass': '_DSF9353(1).JPG'}


def lch(q):
    return np.stack((q[..., 0], np.hypot(q[..., 1], q[..., 2]), np.degrees(np.arctan2(q[..., 2], q[..., 1])) % 360), -1)


def load(root: Path, name: str):
    """R67 input: ICC -> sRGB, thumbnail to 1024, decode sRGB to linear float32."""
    im = Image.open(root / PATHS[name])
    im = (ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),
                                    ImageCms.createProfile('sRGB'), outputMode='RGB')
          if im.info.get('icc_profile') else im.convert('RGB'))
    im.thumbnail((1024, 1024))
    v = np.asarray(im, np.float32) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)

# ============================================================== layer 1: range


@dataclass
class Range:
    q: np.ndarray       # OKLab of x
    m: np.ndarray       # direct membership (not alpha)
    ms: np.ndarray      # membership on the bilateral guide
    ml: np.ndarray      # stabilised membership (R63 AL)
    d: np.ndarray       # operation displacement per pixel for the unit edit (L + .08), linear RGB
    gain: float         # operation strength (R57-R67: 3)
    crop: tuple


def layer1_range(x, name, gain=3.0, to_lab=None, from_lab=None, spot=None) -> Range:
    """to_lab/from_lab default to R67's linear-sRGB OKLab; R68 pure passes ProPhoto ones."""
    to_lab = to_lab or (lambda v: lab(v, N)); from_lab = from_lab or (lambda v: rgb(v, N))
    h, w = x.shape[:2]
    user_spot = spot is not None
    spot = spot if user_spot else SPOTS.get(name)  # (x, y) on a 640-px-wide scale
    low = lch(to_lab(resize(x, (214, 320, 3), anti_aliasing=True, preserve_range=True)))
    if name == 'yellow' and not user_spot:  # R63 fixed seeds; a given spot overrides them
        _, s = seed(low, 271, 117); a, _ = seed(low, 265, 143); crop = (450, 50, 850, 350)
    else:
        if spot is None:
            fx, fy = {'red': (.51, .45), 'glass': (.69, .42)}[name]; spot = (fx * 640, fy * h / w * 640)
        sx, sy = spot
        a, s = seed(low, round(sx / 640 * 320), round(sy / 640 * w / h * 214))
        cx = int(np.clip(sx * w / 640 - 160, 0, max(w - 320, 0))); cy = int(np.clip(sy * w / 640 - 120, 0, max(h - 240, 0)))
        crop = (cx, cy, min(cx + 320, w), min(cy + 240, h))
    if not np.isfinite(s).all():
        s = np.array([.06, .035, 12])
    q = to_lab(x).astype(np.float32)
    d = (from_lab(q + np.array([.08, 0, 0], np.float32)) - x).astype(np.float32)

    def mask(z):
        p = lch(z); c = coordinates(p, a, s)
        return (np.exp(-.5 * (c[..., 1] ** 2 + c[..., 2] ** 2)) * smooth((p[..., 1] - .005) / .025)).astype(np.float32)
    m = mask(q); guide = cv2.bilateralFilter(q, 5, .035, 1.25); ms = mask(guide)
    ag = ms * smooth(ms / .65)
    var = np.maximum(gf(np.sum(q * q, axis=-1), 1) - np.sum(gf(q, (1, 1, 0)) ** 2, axis=-1), 0)
    g = 1 - smooth((np.sqrt(var) - .012) / .038)
    num = ag.copy(); den = np.ones_like(ag)
    for rr in [1, 2]:
        for dy, dx in [(0, rr), (0, -rr), (rr, 0), (-rr, 0), (rr, rr), (-rr, rr), (rr, -rr), (-rr, -rr)]:
            p = np.roll(guide, (dy, dx), (0, 1))
            wt = np.exp(-np.sum((p - guide) ** 2, axis=-1) / (2 * .025 ** 2) - (dx * dx + dy * dy) / (2 * 1.5 ** 2)).astype(np.float32)
            if dy > 0: wt[:dy] = 0
            elif dy < 0: wt[dy:] = 0
            if dx > 0: wt[:, :dx] = 0
            elif dx < 0: wt[:, dx:] = 0
            num += wt * np.roll(ag, (dy, dx), (0, 1)); den += wt
    ml = ag + g * (num / den - ag)
    return Range(q, m, ms, ml, d, gain, crop)

# ============================================================== layer 4: output (used early by R64+)


def white_strength(x, r: Range):
    """Layer 4 -> layer 1 signal: where the predicted edited core reaches display white."""
    fullY = ((x + r.gain * r.d) @ W).astype(np.float32)
    bright = gf(smooth((fullY - .90) / .25) * smooth((r.m - .72) / .23), 12)
    support = gf(smooth((r.m - .72) / .23), 12)
    return (bright / (support + .001)) * smooth(support / .10)


def make_base(x, r: Range):
    """Layer 4 white extension around pixels whose edited luminance reaches 1 (R47 lineage)."""
    y = (x @ W).astype(np.float32)
    g4 = np.hypot(*np.gradient(gf(y, 2))); g24 = np.hypot(*np.gradient(gf(y, 12)))
    radius = gf(np.clip(36 / (np.maximum(g4 / (g24 + 1e-5), 1) ** 1.5), 2.5, 36), 2)

    def base(weight):
        t = x + r.gain * weight[..., None] * r.d; yy = (t @ W).astype(np.float32); white = yy >= 1
        if not white.any():
            return t
        dist = distance_transform_edt(~white); P = np.minimum(yy, 1); mu = lambda v: gf(v, 6)
        mY = mu(y); mP = mu(P)
        slope = np.maximum(0, (mu(y * P) - mY * mP) / (mu(y * y) - mY * mY + .0004))
        pred = mu(slope) * y + mu(mP - slope * mY)
        near = (1 - smooth(dist / np.maximum(radius, 1))) * smooth(weight / .35)
        extra = (.65 * np.maximum(1 - yy, 0) * near + .75 * np.clip(pred - P, -.15, .15) * near) * (~white)
        return (t + extra[..., None]).astype(np.float32)
    return base


def rad(v):
    """Layer 4 display mapping (radial, Y and RGB direction preserving), in 96-row chunks like R67."""
    return np.concatenate([radial(v[i:i + 96], W).astype(np.float32) for i in range(0, v.shape[0], 96)])


def to_display(v):
    return np.concatenate([render(v[i:i + 96]) for i in range(0, v.shape[0], 96)])

# ============================================================== layer 2: mixing estimate


@dataclass
class Mixing:
    F: np.ndarray
    alpha: np.ndarray
    gate: np.ndarray   # endpoint confidence x distance x membership window
    hg: np.ndarray     # closed-hole guard
    tg: np.ndarray     # local dark-detail guard
    local: np.ndarray  # both endpoints present nearby


def layer2_mixing(x, r: Range, sigma=24) -> Mixing:
    F, alpha, gate = endpoints(x, r.m, sigma)   # raises ValueError when no endpoint seeds
    core = r.m > .8
    dist = distance_transform_edt(~core)
    gate = gate * smooth((.85 - r.m) / .35) * smooth(r.m / .04) * (1 - smooth(dist / 64))
    c = r.m > .35
    hg = 1 - gf((binary_fill_holes(c) & ~c).astype(np.float32), .75)
    L = r.q[..., 0]
    tg = 1 - smooth((np.maximum(grey_closing(L, size=(7, 7)) - L, 0) - .015) / .065)
    f = gf(smooth((r.m - .72) / .23), 6); b = gf(smooth((.18 - r.m) / .15), 6)
    local = smooth(f / .15) * smooth(b / .15)
    return Mixing(F, alpha, gate, hg, tg, local)

# ============================================================== layer 3: allocation


def layer3_combine(x, r: Range, mx: Mixing, B, relax):
    """Mixed pixels move toward x + alpha (radial(Fe) - F); the rest keep the direct result B."""
    Fe = mx.F + r.gain * (rgb(lab(mx.F, N) + np.array([.08, 0, 0]), N) - mx.F)
    target = x + mx.alpha[..., None] * (rad(Fe) - mx.F)          # layer 4 inside layer 3
    sat = smooth(((Fe @ W) - .90) / .25)
    Hb = rad(B); res = target - Hb
    gate2 = mx.gate * mx.hg * mx.tg * (mx.local + (1 - mx.local) * sat * relax)
    gate2 *= ~((Hb >= 1).all(-1))
    return Hb + gate2[..., None] * res

# ============================================================== R67 candidates from the layers


def r67_candidates(x, name):
    """Returns (dict tag -> work-space image, endpoint_success, Range). Same arithmetic as run67.run."""
    r = layer1_range(x, name)
    strength = white_strength(x, r)
    base = make_base(x, r)
    direct = lambda wgt: x + r.gain * wgt[..., None] * r.d
    R = r.ml + strength * (r.ms - r.ml)
    H, G, S = base(r.ml), base(R), direct(R)
    out = {'AL': direct(r.ml), 'H_boundary': H, 'S_relax': S, 'G_work': G}
    try:
        mx = layer2_mixing(x, r)
        evidence = mx.gate * mx.hg * mx.tg * mx.local
        supportmix = gf(evidence, 3)
        out.update(AM=layer3_combine(x, r, mx, G, 1), AP=layer3_combine(x, r, mx, H, 1),
                   AQ=layer3_combine(x, r, mx, S, 1), AR=layer3_combine(x, r, mx, direct(r.ml), 1),
                   AS=layer3_combine(x, r, mx, base(r.ml + strength * supportmix * (r.ms - r.ml)), 1),
                   AT=layer3_combine(x, r, mx, base(r.ml + strength * smooth(supportmix / .25) * (r.ms - r.ml)), 1))
        ok = True
    except ValueError:
        out.update(AM=G, AP=H, AQ=S, AR=direct(r.ml), AS=H, AT=H)
        ok = False
    return out, ok, r, strength
