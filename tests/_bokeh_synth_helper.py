"""真値つきの合成画像: 全面合焦の層を、層ごとのボケ半径でディスク PSF にかけて奥から順に重ねる。

前乗算アルファごと畳み込むので、前景のボケが背景に透ける縁も物理どおりになる (リニア光)。
"""
from dataclasses import dataclass

import cv2
import numpy as np

from effect_backends.bokeh_character_reference import apodized_disc


@dataclass
class Layer:
    radius: float          # ボケ半径 [出力 px]
    depth: float           # 正規化逆深度 (近=1、遠=0)
    shape: str = "full"    # "full" | "disc" | "left" | "bottom"
    texture: str = "shapes"   # "shapes" 大きい図形 | "foliage" ボケ径より小さい葉と点光源 (玉ボケになる)
    ring: float = 0.0      # 円の外側 15% を何倍ぶん明るくするか (縁の強いボケ・二線ボケ)
    extra: float = 0.0     # 追加で掛ける、縁のなだらかな円の半径 [出力 px] (柔らかくする処理の真値)


@dataclass
class Scene:
    image: np.ndarray      # (H, W, 3) float32 リニア
    radius: np.ndarray     # (H, W) その画素で最も手前の層のボケ半径 [px]
    depth: np.ndarray      # (H, W) 正規化逆深度
    interior: np.ndarray   # (H, W) bool 層の境界から離れた画素


def disc_kernel(radius, aa=8, ring=0.0):
    """面積被覆で縁を滑らかにしたディスク。radius=0 は恒等。ring は外側 15% を明るくする割合。"""
    if radius <= 0:
        return np.ones((1, 1), np.float32)
    n = int(np.ceil(radius)) + 1
    t = (np.arange((2 * n + 1) * aa) + 0.5) / aa - n - 0.5
    d2 = t[:, None] ** 2 + t[None, :] ** 2
    fine = (d2 <= radius * radius) * (1.0 + ring * (d2 > (0.85 * radius) ** 2)).astype(np.float32)
    k = fine.reshape(2 * n + 1, aa, 2 * n + 1, aa).mean((1, 3))
    return k / k.sum()


def blur_disc(img, radius, ring=0.0):
    # 大きいカーネルでは filter2D が内部で DFT に切り替わる
    return cv2.filter2D(img, -1, disc_kernel(radius, ring=ring), borderType=cv2.BORDER_REFLECT_101)


def _texture(rng, h, w, unit):
    """段差エッジ (多角形・文字・線) と弱い濃淡をもつ、全面合焦の絵。unit は図形の大きさの基準 [px]。"""
    img = np.full((h, w, 3), rng.uniform(0.08, 0.3, 3), np.float32)
    for _ in range(int(2.5 * h * w / unit ** 2)):
        c = rng.uniform((0, 0), (w, h))
        ang = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 7)))
        pts = c + unit * rng.uniform(0.3, 1.2) * np.stack([np.cos(ang), np.sin(ang)], 1)
        col = np.exp(rng.uniform(np.log(0.02), np.log(0.9))) * rng.uniform(0.6, 1.0, 3)
        cv2.fillPoly(img, [pts.astype(np.int32)], col.tolist())
    for _ in range(int(0.3 * h * w / unit ** 2)):
        p = rng.uniform((0, 0), (w, h)).astype(int)
        cv2.line(img, p.tolist(), (p + rng.uniform(-2, 2, 2) * unit).astype(int).tolist(),
                 (rng.uniform(0.02, 0.8, 3)).tolist(), int(max(1, unit * 0.04)))
    low = cv2.resize(rng.normal(0, 1, (12, 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return img * np.exp(0.15 * low)[..., None]


def _foliage(rng, h, w, unit):
    """木漏れ日の葉: 小さな葉の重なりと、葉の間から見える点光源。ボケ径より小さい構造だけでできている。"""
    img = np.full((h, w, 3), 0.04, np.float32)
    big = cv2.resize(rng.normal(0, 1, (9, 13)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(4 * h * w / unit ** 2)):
        c = rng.uniform((0, 0), (w, h))
        axes = unit * rng.uniform(0.2, 0.6) * np.array([1.0, rng.uniform(0.3, 0.7)])
        col = np.exp(rng.uniform(np.log(0.02), np.log(0.3))) * np.array([0.8, 1.0, 0.3])
        cv2.ellipse(img, (c.tolist(), (2 * axes).tolist(), float(rng.uniform(0, 180))), col.tolist(), -1)
    img *= np.exp(0.5 * big)[..., None]
    for _ in range(int(0.15 * h * w / unit ** 2)):
        p = rng.uniform((0, 0), (w, h)).astype(int)
        v = float(np.exp(rng.uniform(np.log(2), np.log(40))))
        cv2.circle(img, p.tolist(), max(1, int(unit * 0.06)), (v, v, 0.9 * v), -1)
    return img


def _alpha(shape, h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if shape == "full":
        return np.ones((h, w), np.float32)
    if shape == "disc":
        return (((xx - w * 0.5) ** 2 + (yy - h * 0.55) ** 2) < (0.3 * h) ** 2).astype(np.float32)
    wave = 0.03 * w * np.sin(np.linspace(0, 9, h if shape == "left" else w) + rng.uniform(0, 6))
    if shape == "left":
        return (xx < 0.25 * w + wave[:, None]).astype(np.float32)
    if shape == "bottom":
        return (yy > 0.75 * h + wave[None, :]).astype(np.float32)
    raise ValueError(shape)


def render(layers, size=(1024, 1536), seed=0, noise=0.002, ss=2, camera_sigma=0.45, unit=None):
    """layers は奥から手前の順。noise は輝度 1.0 での標準偏差で、ショットノイズ + 読み出しノイズにする。"""
    rng = np.random.default_rng(seed)
    H, W = size
    h, w = H * ss, W * ss
    out = np.zeros((h, w, 3), np.float32)
    radius = np.zeros((h, w), np.float32)
    depth = np.zeros((h, w), np.float32)
    near_edge = np.zeros((h, w), np.uint8)
    for lay in layers:
        a = _alpha(lay.shape, h, w, rng)
        if lay.texture == "foliage":
            tex = _foliage(rng, h, w, ss * 24.0)
        else:
            # ボケが大きい層ほど大きい図形にする。図形がボケ径より小さいと、孤立した段差がどこにも残らない
            tex = _texture(rng, h, w, ss * (unit or max(60.0, 6.0 * lay.radius)))
        rs = lay.radius * ss
        col, alpha = blur_disc(tex * a[..., None], rs, lay.ring), blur_disc(a, rs, lay.ring)
        if lay.extra > 0:
            col, alpha = (cv2.filter2D(q, -1, apodized_disc(lay.extra * ss), borderType=cv2.BORDER_REFLECT_101)
                          for q in (col, alpha))
        out = out * (1 - alpha[..., None]) + col
        front = alpha > 0.5
        radius[front], depth[front] = lay.radius, lay.depth
        if lay.shape != "full":
            k = 2 * int(rs + 4 * ss) + 1
            near_edge |= cv2.morphologyEx(front.astype(np.uint8), cv2.MORPH_GRADIENT,
                                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    out = cv2.GaussianBlur(out, (0, 0), camera_sigma * ss)

    def area(x):
        return cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)

    img = area(out)
    img = img + rng.normal(0, 1, img.shape).astype(np.float32) * noise * np.sqrt(np.maximum(img, 0) + 0.02)
    return Scene(img.astype(np.float32), radius[ss // 2::ss, ss // 2::ss], depth[ss // 2::ss, ss // 2::ss],
                 area(near_edge.astype(np.float32)) == 0)


def fake_depth_pro(scene, shift=3, noise=0.01, seed=0):
    """Depth Pro に似せた深度: 境界が数 px ずれ、少しなまり、正規化のアフィン変換がかかっている。"""
    rng = np.random.default_rng(seed)
    d = np.roll(scene.depth, shift, axis=1)
    d[:, :shift] = scene.depth[:, :1]
    d = cv2.GaussianBlur(d, (0, 0), 2.0)
    low = cv2.resize(rng.normal(0, noise, (9, 13)).astype(np.float32), d.shape[::-1], interpolation=cv2.INTER_CUBIC)
    return np.clip(d + low, 0, 1).astype(np.float32)


def score(scene, m):
    """高信頼の測定点での誤差 (設計書の合格の目安) と、全画素の誤差。"""
    H, W = scene.radius.shape
    s = m.samples
    f = max(H, W) / max(m.r_norm.shape)
    x = np.clip(((s[:, 0] + 0.5) * f).astype(int), 0, W - 1)
    y = np.clip(((s[:, 1] + 0.5) * f).astype(int), 0, H - 1)
    ok = (s[:, 3] > 0.5) & scene.interior[y, x]
    r, t = s[ok, 2] * max(H, W), scene.radius[y[ok], x[ok]]
    est = m.radius_px((H, W))
    out = {}
    for v in np.unique(scene.radius):
        q, reg = t == v, (scene.radius == v) & scene.interior
        e = est[reg]
        med = float(np.median(r[q])) if q.any() else np.nan
        err = np.abs(r[q] - v) if q.any() else np.array([np.nan])
        d = v if v > 0 else 1.0
        out[float(v)] = (int(q.sum()), med, float(np.median(err)) / d, float(np.median(e)),
                         float(np.median(np.abs(e - v))) / d)
    a, b = est < 2.0, scene.radius < 2.0
    iou = float((a & b).sum() / max((a | b).sum(), 1)) if b.any() else np.nan
    return out, iou
