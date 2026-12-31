"""ボケ質の処理の入口。計算の流れは bokeh_character_reference などの CPU 版をそのまま使い、重い部品だけを Metal で計算する。

Metal が使えないときや失敗したときは CPU で計算する。環境変数は本体のほかのバックエンドと同じ形:
PLATYPUS_BOKEH_CHARACTER_BACKEND=reference で CPU、PLATYPUS_BOKEH_CHARACTER_METAL_STRICT=1 で失敗を例外にする。
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import cv2
import numpy as np

from . import ball_rings, bokeh_character_reference as reference, fine_lines
from .bokeh_character_reference import _APOD_SIGMA, _FAR, _level, apodized_disc

try:
    from . import _bokeh_character_metal as _metal_backend
except Exception:                      # ビルドしていない、または macOS 以外
    _metal_backend = None


# ---- 1 次元の重みの表。どれも (点の位置, 重み) を出力 1 点ごとに並べる

def _down_table(n, m):
    """cv2.resize の INTER_AREA と同じ縮小。"""
    s = n / m
    a = np.arange(m)[:, None] * s
    at = np.floor(a).astype(np.int64) + np.arange(int(np.ceil(s)) + 1)
    wt = np.maximum(np.minimum(at + 1, np.minimum(a + s, n)) - np.maximum(at, a), 0.0)
    return np.minimum(at, n - 1), wt / wt.sum(1, keepdims=True)


def _up_table(n, m):
    """cv2.resize の INTER_LINEAR と同じ拡大。"""
    x = np.clip((np.arange(m) + 0.5) * n / m - 0.5, 0, n - 1)
    i = np.minimum(x.astype(np.int64), max(n - 2, 0))
    return np.stack([i, np.minimum(i + 1, n - 1)], 1), np.stack([1 - (x - i), x - i], 1)


def _gauss_table(n, sigma):
    """cv2.GaussianBlur と同じぼかし。端は折り返す。"""
    k = cv2.getGaussianKernel(int(np.rint(sigma * 8 + 1)) | 1, sigma).ravel()
    at = np.arange(n)[:, None] + np.arange(len(k)) - len(k) // 2
    p = max(2 * n - 2, 1)
    at = np.abs(at) % p
    return np.minimum(at, p - at), np.broadcast_to(k, at.shape)


def _points(kernel):
    """2 次元の核の点の (dx, dy) と重み。float32 の和に効かないほど小さい重みは省く。"""
    y, x = np.nonzero(kernel > 1e-8 * kernel.max())
    at = np.stack([x - kernel.shape[1] // 2, y - kernel.shape[0] // 2], 1)
    return np.ascontiguousarray(at, np.int32), np.ascontiguousarray(kernel[y, x], np.float32)


def _f32(a, shape=None):
    return np.ascontiguousarray(a if shape is None else np.broadcast_to(a, shape), np.float32)


class _Steps:
    """Metal に渡す計算の並び。並べた順に実行されるので、途中の画像の置き場所は使い回す。"""

    def __init__(self):
        self.steps, self.spare = [], {}

    def scratch(self, use, shape):
        key = (use, *shape)
        if key not in self.spare:
            self.spare[key] = np.empty(shape, np.float32)
        return self.spare[key]

    def add(self, name, arrays, constants, shape):
        self.steps.append((name, arrays, [float(c) for c in constants] or [0.0], int(shape[1]), int(shape[0])))

    def level(self, width, L, out):
        """_level と同じ段の番号の画像と、段の数。out には素通しのぶんを入れる。"""
        t = np.empty(L.shape, np.float32)
        self.add("level", [_f32(width, L.shape), L, t, out], (1 / np.log(np.sqrt(2.0)),), L.shape)
        return t, int(np.ceil(float(_level(np.max(width)))))

    def separable(self, a, ty, tx, out):
        """a (H, W, C) に、縦 ty と横 tx の表を順にかける。"""
        h, w, c = a.shape
        ty, tx = ((np.ascontiguousarray(i, np.int32), np.ascontiguousarray(v, np.float32)) for i, v in (ty, tx))
        mid = self.scratch("mid", (h, len(tx[0]), c))
        self.add("along_x", [a, mid, *tx], (w, c, tx[0].shape[1]), mid.shape)
        self.add("along_y", [mid, out, *ty], (mid.shape[1], c, ty[0].shape[1]), out.shape)
        return out

    def down(self, a, f):
        """1/f に縮小する。"""
        h, w, c = a.shape
        m, n = max(1, round(h / f)), max(1, round(w / f))
        return self.separable(a, _down_table(h, m), _down_table(w, n), self.scratch("small", (m, n, c)))

    def up(self, a, out):
        return self.separable(a, _up_table(a.shape[0], out.shape[0]), _up_table(a.shape[1], out.shape[1]), out)

    def convolve(self, a, kernel, out):
        at, wt = _points(kernel)
        self.add("convolve%d" % a.shape[2], [a, out, at, wt], (len(wt), kernel.shape[0] // 2), a.shape)

    def run(self):
        _metal_backend.run(self.steps)
        self.steps = []


# ---- CPU の部品 (bokeh_character_reference.CPU) と同じ引数と結果

def _smooth_by(L, w, sigmas):
    shape, L, w = L.shape, _f32(L), _f32(w)
    go = _Steps()
    out = [np.empty(shape, np.float32) for _ in sigmas]
    ts, last = zip(*(go.level(s, L, o) for s, o in zip(sigmas, out)))
    pair, blur = (np.empty((*shape, 2), np.float32) for _ in range(2))
    go.add("smooth_pack", [L, w, pair], (), shape)
    for k in range(1, max(last) + 1):
        s = 2.0 ** ((k - 1) / 2)
        f = 1 << max(0, int(np.log2(s / 2.0)))
        if f == 1 or min(shape) < 8 * f:
            go.separable(pair, _gauss_table(shape[0], s), _gauss_table(shape[1], s), blur)
        else:
            a = go.down(pair, f)
            s = np.sqrt((s / f) ** 2 - 0.25)
            go.up(go.separable(a, _gauss_table(a.shape[0], s), _gauss_table(a.shape[1], s), go.scratch("blur", a.shape)), blur)
        for t, o in zip(ts, out):
            go.add("smooth_add", [blur, L, t, o], (k,), shape)
    go.run()
    return out


def _local_bounds(L, w, reach):
    shape, L, w = L.shape, _f32(L), _f32(w)
    go = _Steps()
    lo = np.empty(shape, np.float32)
    t, last = go.level(reach, L, lo)
    hi = np.empty(shape, np.float32)
    go.level(reach, L, hi)
    pair, wide = (np.empty((*shape, 2), np.float32) for _ in range(2))
    go.add("bounds_pack", [L, w, pair], (_FAR,), shape)
    for k in range(1, last + 1):
        rad = 2.0 ** ((k - 1) / 2)
        f = 1 << max(0, int(np.log2(rad / 3.0))) if rad >= 3 else 1
        n = 2 * int(np.ceil(rad / f)) + 1
        at, _ = _points(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
        a = pair if f == 1 else go.down(pair, f)
        b = wide if f == 1 else go.scratch("blur", a.shape)
        go.add("morph", [a, b, at], (0, len(at)), a.shape)
        if f > 1:
            go.up(b, wide)
        go.add("bounds_add", [wide, L, t, lo, hi], (k,), shape)
    go.run()
    return lo, hi


def _layers(I, lost, w, t, config, receive=None, depth=None):
    if depth is not None:              # shortcut: 深度つきは CPU で計算する。深度を使うと決めたら layer_add に足す
        return reference._layers(I, lost, w, t, config, receive, depth)
    shape, c = I.shape[:2], 4 if lost is None else 7
    I, w, t = _f32(I), _f32(w, shape), _f32(t, shape)
    lost = I if lost is None else _f32(lost)       # 4 チャンネルのときは読まない
    R, accept, reach = (_f32(a, shape) for a in ((1.0, 1.0, 1.0) if receive is None else receive))
    a, b = (np.empty((*shape, c), np.float32) for _ in range(2))
    total = np.zeros((*shape, c), np.float32)
    go = _Steps()
    for k in range(int(np.ceil(float(t.max()))) + 1):
        go.add("layer_pack", [I, lost, w, t, a], (k, c), shape)
        radius = config.ratio ** (k - 1)
        if k > 0:
            f = 1 << max(0, int(np.log2(max(radius / config.layer_px, 1.0))))
            q = a if f == 1 else go.down(a, f)
            o = b if f == 1 else go.scratch("blur", q.shape)
            go.convolve(q, apodized_disc(radius if f == 1 else np.sqrt((radius / f) ** 2 - 0.25 / _APOD_SIGMA ** 2)), o)
            if f > 1:
                go.up(o, b)
        go.add("layer_add", [b if k else a, accept, R, reach, total], (k, c, radius), shape)
        go.run()
    return total[..., :3], total[..., 3], total[..., 4:] if c == 7 else np.float32(0.0)


def _search_lines(u, step, scale, cfg):
    shape, u, step = u.shape, _f32(u)[..., None], _f32(step)
    a = np.empty((*shape, 1), np.float32)
    q, thin, wide = (np.empty((*shape, 2), np.float32) for _ in range(3))
    found = np.zeros((*shape, 4), np.float32)
    square, _ = _points(np.ones((3, 3), np.uint8))
    go = _Steps()
    for i in range(cfg.turns):
        s, c, k = fine_lines._kernel(i, scale, cfg)
        go.convolve(u, k, a)
        go.add("line_sides", [a, q, thin], (s, c, *fine_lines._sides(scale, cfg), *cfg.sharp), shape)
        go.add("morph", [q, wide, square], (1, len(square)), shape)
        go.add("line_keep", [q, thin, wide, step, found], (s, c, i, cfg.contrast[0]), shape)
        if i % 4 == 3:                 # 画面の表示を長く止めないよう、区切って渡す
            go.run()
    go.run()
    return found[..., 0].copy(), found[..., 1].copy(), found[..., 2].astype(np.uint8), found[..., 3] > 0


METAL = SimpleNamespace(smooth_by=_smooth_by, local_bounds=_local_bounds, layers=_layers, search_lines=_search_lines)


def native_enabled():
    """Metal で計算するかどうか。"""
    if os.environ.get("PLATYPUS_BOKEH_CHARACTER_BACKEND", "").strip().lower() in {"reference", "python", "off", "0", "false", "no"}:
        return False
    return _metal_backend is not None and _metal_backend.metal_available()


def _with_metal(f):
    def call(*args, **kw):
        if native_enabled():
            try:
                return f(*args, ops=METAL, **kw)
            except Exception:
                if os.environ.get("PLATYPUS_BOKEH_CHARACTER_METAL_STRICT", "0").strip().lower() in {"1", "true", "yes", "on"}:
                    raise
        return f(*args, **kw)
    call.__name__, call.__doc__ = f.__name__, f.__doc__
    return call


harden_bokeh = _with_metal(reference.harden_bokeh)
soften_bokeh = _with_metal(reference.soften_bokeh)
attenuate_rings = _with_metal(reference.attenuate_rings)
soften_behind_lines = _with_metal(fine_lines.soften_behind_lines)
flatten_ball_rings = _with_metal(ball_rings.flatten_ball_rings)
