"""Color Harmony computation, ported from the agreed Lab v8 prototype (research only).

Source of truth: research/chat-archive/color-harmony/prototypes/shadewave_color_harmony_lab_v8.html
(functions analyze, params, localField, correctionLab, lookLab, gamut, pixel, makeClusters).
This module is not imported by the application.

Two working bases:
* ``SRGB_V8``  : linear sRGB with v8's own OKLab coefficients and SDR handling (L clamp and
  6-step chroma bisection into the unit cube). Used to check this port against v8 numerically.
* ``PROPHOTO`` : scene-linear ProPhoto D50 via research/color_common. ``clip=False`` by default,
  so there is no intermediate L clamp, no SDR gamut and no 8-bit step (output gamut is a
  separate stage, as the integration spec requires).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from research.color_common import oklab as cc

# ----------------------------------------------------------------------------- bases

_V8_LMS = np.array([[.4122214708, .5363325363, .0514459929],
                    [.2119034982, .6806995451, .1073969566],
                    [.0883024619, .2817188376, .6299787005]])
_V8_M2 = cc.OKLAB_M2
_V8_M2I = np.array([[1, .3963377774, .2158037573],
                    [1, -.1055613458, -.0638541728],
                    [1, -.0894841775, -1.291485548]])
_V8_RGB = np.array([[4.0767416621, -3.3077115913, .2309699292],
                    [-1.2684380046, 2.6097574011, -.3413193965],
                    [-.0041960863, -.7034186147, 1.707614701]])


@dataclass(frozen=True)
class Basis:
    name: str
    clip: bool  # v8 SDR behaviour: clamp L to [0,1] and bisect chroma into [0,1]^3

    def lab(self, x):
        if self.name == "srgb_v8":
            return np.cbrt(np.asarray(x, np.float64) @ _V8_LMS.T) @ _V8_M2.T
        return cc.prophoto_to_oklab(x).astype(np.float64)

    def rgb(self, q):
        if self.name == "srgb_v8":
            return (np.asarray(q, np.float64) @ _V8_M2I.T) ** 3 @ _V8_RGB.T
        return cc.oklab_to_prophoto(q).astype(np.float64)


SRGB_V8 = Basis("srgb_v8", clip=True)
PROPHOTO = Basis("prophoto", clip=False)
PROPHOTO_SDR = Basis("prophoto", clip=True)

# ----------------------------------------------------------------------------- state

LOOKS = {  # (name, c, r[deg], w, k, split)
    "neutral": dict(name="自然", c=1, r=0, w=0, k=1, split=0),
    "clear": dict(name="澄んだ色", c=1.16, r=0, w=-.013, k=1.04, split=0),
    "warm": dict(name="暖かな光", c=1.06, r=-3, w=.026, k=1.02, split=0),
    "soft": dict(name="柔らかな色", c=.82, r=0, w=.009, k=.92, split=0),
    "contrast": dict(name="暖色と寒色", c=1.12, r=0, w=0, k=1.04, split=.033),
}
CORRECTION_CARDS = [(0, "自動補正なし"), (35, "光を残す"), (65, "自然"), (100, "中立寄り")]
STEP = .0006  # OKLab units per state unit for dx/dy/ldx/ldy


@dataclass
class State:
    strength: float = 65
    look: str = "neutral"
    lookAmt: float = 70
    rot: float = 0
    chroma: float = 100
    dx: float = 0
    dy: float = 0
    ldx: float = 0
    ldy: float = 0
    cedits: dict = field(default_factory=dict)  # cluster index -> {a,b,da,db}
    ledits: dict = field(default_factory=dict)

    def copy(self):
        return copy.deepcopy(self)


@dataclass
class Estimate:
    g: tuple = (1.0, 1.0, 1.0)
    n: float = 0.0
    desc: str = "未解析"


def initial_state(est: Estimate) -> State:
    s = State()
    if est.n < .025:
        s.strength = 0
    return s


def is_identity(state: State) -> bool:
    """True when the state requests no colour change; callers then skip processing (exact no-op).

    v8 itself always runs its SDR clamp/gamut, so this is a research-contract addition.
    """
    lk = LOOKS[state.look]
    neutral_look = (lk["c"] == 1 and lk["r"] == 0 and lk["w"] == 0 and lk["k"] == 1
                    and lk["split"] == 0) or state.lookAmt == 0
    return (state.strength == 0 and neutral_look and state.rot == 0 and state.chroma == 100
            and state.dx == state.dy == state.ldx == state.ldy == 0
            and not state.cedits and not state.ledits)

# ----------------------------------------------------------------------------- analysis


def _flat(x):
    return np.asarray(x).reshape(-1, 3)


def analyze(x) -> Estimate:
    """Grey-candidate gains (v8 analyze). ``x`` is linear RGB of the working basis."""
    p = _flat(x)[::7].astype(np.float64)
    mx, mn = p.max(1), p.min(1)
    ok = (mx >= .045) & (mx <= .9)
    total = int(ok.sum())
    sat = (mx - mn) / (mx + .001)
    sel = ok & (sat <= .40)
    t = (1 - sat[sel] / .40) ** 2
    w = float(t.sum())
    s = (p[sel] * t[:, None]).sum(0)
    mean = s.sum() / 3
    gains = np.clip(mean / np.maximum(s, .001), .65, 1.55) if w > 1 else np.ones(3)
    names = ["赤", "緑", "青"]
    if w < 1:
        desc = "無彩色候補が不足"
    elif gains.max() - gains.min() < .035:
        desc = "大きな偏りは検出されません"
    else:
        desc = names[int(np.argmin(gains))] + "方向の偏りの可能性"
    return Estimate(tuple(float(g) for g in gains), (int(sel.sum()) / total) if total else 0.0, desc)


def make_clusters(x, basis: Basis = SRGB_V8):
    """Representative colours for the map (v8 makeClusters): top-12 OKLab bins, mean linear RGB."""
    p = _flat(x)[::19].astype(np.float64)
    q = basis.lab(p)
    keys = np.stack([np.floor(q[:, 0] / .16), np.floor(q[:, 1] / .055), np.floor(q[:, 2] / .055)], 1)
    bins = {}
    for k, v in zip(map(tuple, keys.astype(np.int64)), p):
        a = bins.setdefault(k, [0.0, 0.0, 0.0, 0])
        a[0] += v[0]; a[1] += v[1]; a[2] += v[2]; a[3] += 1
    top = sorted(bins.values(), key=lambda a: -a[3])[:12]  # stable, like Array.sort
    return [dict(v=np.array(a[:3]) / a[3], n=a[3]) for a in top]

# ----------------------------------------------------------------------------- pixel maths


@dataclass
class Params:
    base: bool
    gain: np.ndarray
    ch: float
    cs: float
    sn: float
    warm: float
    split: float
    k: float
    dx: float
    dy: float
    ldx: float
    ldy: float
    ce: list
    le: list


def params(s: State, est: Estimate, base: bool) -> Params:
    t = s.strength / 100
    lk = LOOKS["neutral"] if base else LOOKS[s.look]
    m = 0 if base else s.lookAmt / 100
    angle = (lk["r"] * m + (0 if base else s.rot)) * np.pi / 180
    return Params(base=base, gain=np.array(est.g, np.float64) ** t,
                  ch=(1 + (lk["c"] - 1) * m) * (1 if base else s.chroma / 100),
                  cs=float(np.cos(angle)), sn=float(np.sin(angle)), warm=lk["w"] * m,
                  split=lk["split"] * m, k=1 + (lk["k"] - 1) * m,
                  dx=s.dx * STEP, dy=s.dy * STEP, ldx=s.ldx * STEP, ldy=s.ldy * STEP,
                  ce=[s.cedits[i] for i in sorted(s.cedits)], le=[s.ledits[i] for i in sorted(s.ledits)])


def local_field(a, b, edits):
    """Compact (1-t)^2 displacement field in ab, normalised by max(1, sum w)."""
    if not edits:
        return a, b
    da = np.zeros_like(a); db = np.zeros_like(a); sw = np.zeros_like(a)
    for e in edits:
        t = ((a - e["a"]) ** 2 + (b - e["b"]) ** 2) / (.065 * .065)
        w = np.where(t < 1, (1 - t) ** 2, 0.0)
        da += w * e["da"]; db += w * e["db"]; sw += w
    d = np.maximum(1, sw)
    return a + da / d, b + db / d


def gamut(q, basis: Basis):
    """v8 gamut: keep in-cube colours, else bisect chroma 6 times at fixed L and hue."""
    c = basis.rgb(q)
    if not basis.clip:
        return c
    inside = lambda v: np.all((v >= 0) & (v <= 1), -1)
    bad = ~inside(c)
    if not bad.any():
        return c
    qb = q[bad]
    lo = np.zeros(len(qb)); hi = np.ones(len(qb))
    for _ in range(6):
        t = (lo + hi) / 2
        ok = inside(basis.rgb(np.stack([qb[:, 0], qb[:, 1] * t, qb[:, 2] * t], -1)))
        lo = np.where(ok, t, lo); hi = np.where(ok, hi, t)
    c = c.copy()
    c[bad] = basis.rgb(np.stack([qb[:, 0], qb[:, 1] * lo, qb[:, 2] * lo], -1))
    return c


def correction_lab(x, p: Params, basis: Basis):
    q = basis.lab(np.asarray(x, np.float64) * p.gain)
    a, b = local_field(q[..., 1] + p.dx, q[..., 2] + p.dy, p.ce)
    L = np.clip(q[..., 0], 0, 1) if basis.clip else q[..., 0]
    return np.stack([L, a, b], -1)


def look_lab(q, p: Params, basis: Basis):
    L, a, z = q[..., 0], q[..., 1], q[..., 2]
    C = np.hypot(a, z)
    aa = (a * p.cs - z * p.sn) * p.ch
    bb = (a * p.sn + z * p.cs) * p.ch
    mask = np.clip(C / .045, 0, 1)
    bb = bb + p.warm * mask + p.split * np.clip((L - .5) * 2, -1, 1) * mask
    aa = aa + p.warm * .28 * mask + p.ldx
    bb = bb + p.ldy
    aa, bb = local_field(aa, bb, p.le)
    L2 = .5 + (L - .5) * p.k
    if basis.clip:
        L2 = np.clip(L2, 0, 1)
    return np.stack([L2, aa, bb], -1)


def pixel(x, p: Params, basis: Basis = SRGB_V8):
    """v8 pixel(): Correction, then (unless base) Look. Returns linear RGB of the basis."""
    v = gamut(correction_lab(x, p, basis), basis)
    if p.base:
        return v
    return gamut(look_lab(basis.lab(v), p, basis), basis)


def render(x, state: State, est: Estimate, *, base: bool = False, basis: Basis = PROPHOTO,
           enabled: bool = True):
    """Whole image. OFF or identity state returns ``x`` itself (bit-exact no-op).

    Non-finite pixels are passed through unchanged.
    """
    if not enabled or is_identity(state):
        return x
    x = np.asarray(x)
    ok = np.isfinite(x).all(-1)
    y = pixel(np.where(ok[..., None], x, 0), params(state, est, base), basis)
    return np.where(ok[..., None], y.astype(x.dtype, copy=False), x)

# ----------------------------------------------------------------------------- colour map


def map_points(clusters, state: State, est: Estimate, basis: Basis = SRGB_V8):
    """Per representative colour: OKLab before / after Correction / after Look (v8 drawGeometry)."""
    p0, p1 = params(state, est, True), params(state, est, False)
    out = []
    for t in clusters:
        v0 = np.asarray(t["v"], np.float64)
        vs = [v0, pixel(v0, p0, basis), pixel(v0, p1, basis)]
        out.append(dict(v=vs, q=[basis.lab(v) for v in vs], n=t["n"]))
    return out


@dataclass
class MapGeometry:
    cx: float
    cy: float
    R: float
    scale: float
    points: list


def map_geometry(points, width: float, height: float, zoom: float = 1.0) -> MapGeometry:
    """extent = 1.5 * max(.075, max source chroma); screen = (cx + a*scale, cy - b*scale)."""
    R = width / 2 - 78
    extent = max([.075] + [float(np.hypot(t["q"][0][1], t["q"][0][2])) for t in points]) * 1.5
    return MapGeometry(width / 2, height / 2, R, R / extent * zoom, points)


def nearest(g: MapGeometry, x, y, stage):
    j = 1 if stage == "correct" else 2
    maxn = max(t["n"] for t in g.points)
    best, dmin = -1, np.inf
    for i, t in enumerate(g.points):
        q = t["q"][j]
        d = float(np.hypot(x - g.cx - q[1] * g.scale, y - g.cy + q[2] * g.scale))
        if d < max(16, 7 + 12 * np.sqrt(t["n"] / maxn)) and d < dmin:
            best, dmin = i, d
    return best


class MapController:
    """Direct manipulation on the colour map (v8 pointer handlers), without any UI toolkit.

    begin() snapshots the state for Undo, update() rewrites the state from the drag start,
    end() commits, cancel() restores the snapshot. History is capped at 40 entries.
    """
    UNDO_KEYS = ("dx", "dy", "ldx", "ldy", "rot", "chroma", "cedits", "ledits")

    def __init__(self, state: State, est: Estimate, clusters, basis: Basis = SRGB_V8):
        self.state, self.est, self.clusters, self.basis = state, est, clusters, basis
        self.history: list[State] = []
        self.drag = None

    def begin(self, g: MapGeometry, x, y, stage, tool="auto"):
        if stage == "correct" and tool in ("rotate", "scale"):
            tool = "auto"
        r = float(np.hypot(x - g.cx, y - g.cy))
        if r > g.R + 25:
            return None
        k, i = tool, -1
        if k == "auto":
            i = nearest(g, x, y, stage)
            k = "point" if i >= 0 else ("rotate" if stage == "look" and r > g.R - 13 else "move")
        if k == "scale" and r < 15:
            return None
        initial = self.state.copy()
        self.history.append(initial)
        if len(self.history) > 40:
            self.history.pop(0)
        d = dict(x=x, y=y, g=g, k=k, i=i, st=stage, initial=initial,
                 angle=float(np.arctan2(g.cy - y, x - g.cx)), radius=r)
        if k == "point":
            key = "cedits" if stage == "correct" else "ledits"
            p = params(self.state, self.est, stage == "correct")
            v = np.asarray(self.clusters[i]["v"], np.float64)
            if stage == "correct":
                p.ce = []
                q = correction_lab(v, p, self.basis)
            else:
                p.le = []
                q = look_lab(self.basis.lab(gamut(correction_lab(v, p, self.basis), self.basis)), p, self.basis)
            ex = getattr(self.state, key).get(i, {})
            d["anchor"] = dict(a=float(q[1]), b=float(q[2]), da=ex.get("da", 0), db=ex.get("db", 0))
        self.drag = d
        return k

    def update(self, x, y):
        d = self.drag
        if d is None:
            return
        da, db = (x - d["x"]) / d["g"].scale, (d["y"] - y) / d["g"].scale
        o, s = d["initial"], self.state
        if d["k"] == "move":
            a, b = ("dx", "dy") if d["st"] == "correct" else ("ldx", "ldy")
            setattr(s, a, float(np.clip(getattr(o, a) + da / STEP, -200, 200)))
            setattr(s, b, float(np.clip(getattr(o, b) + db / STEP, -200, 200)))
        elif d["k"] == "rotate":
            delta = np.arctan2(d["g"].cy - y, x - d["g"].cx) - d["angle"]
            delta = np.arctan2(np.sin(delta), np.cos(delta))
            s.rot = float(np.clip(o.rot + delta * 180 / np.pi, -180, 180))
        elif d["k"] == "scale":
            s.chroma = float(np.clip(o.chroma * np.hypot(x - d["g"].cx, y - d["g"].cy) / d["radius"], 20, 220))
        else:
            key = "cedits" if d["st"] == "correct" else "ledits"
            a = d["anchor"]
            getattr(s, key)[d["i"]] = dict(a=a["a"], b=a["b"], da=float(np.clip(a["da"] + da, -.15, .15)),
                                           db=float(np.clip(a["db"] + db, -.15, .15)))

    def end(self):
        """Pointer-up: keep the result as one history step."""
        self.drag = None

    def cancel(self):
        """Esc / image switch / focus loss: restore the snapshot and drop its history entry."""
        if self.drag is None:
            return
        self.state.__dict__.update(copy.deepcopy(self.drag["initial"].__dict__))
        self.history.pop()
        self.drag = None

    def undo(self):
        if self.history:
            h = self.history.pop()
            for k in self.UNDO_KEYS:
                setattr(self.state, k, copy.deepcopy(getattr(h, k)))

    def reset_stage(self, stage):
        self.history.append(self.state.copy())
        if stage == "correct":
            self.state.dx = self.state.dy = 0; self.state.cedits = {}
        else:
            self.state.ldx = self.state.ldy = self.state.rot = 0
            self.state.chroma = 100; self.state.ledits = {}
