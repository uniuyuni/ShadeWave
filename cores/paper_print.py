"""紙プリント (PaperPrintEffect) の処理本体。docs/painted-look-design.md の「C. PaperPrintEffect」の実装。

入力は作業空間 (線形 ProPhoto、HDR・負値あり) の画像。出力段の肩 (highlight_shoulder) を通した表示値 d を
紙の反射率 p に写し、出力段で肩を通すとちょうど p になる線形光へ戻して返す (紙の白が灰色にならない)。
紙の凹凸は 40mm 四方の周期的な高さマップ (ミップマップ付き) を元画像の座標に固定して引くので、
ズーム・切り出し・書き出しでも同じ位置に同じ模様が載る。Kivy 非依存。
"""
import math

import cv2
import numpy as np

from cores import highlight_shoulder
from cores import hue_clip
from cores.color_harmony import _SRGB_TO_PROPHOTO

# 紙の凹凸のタイル: 40mm 四方を 2048px。最も細かい段が 0.0195mm/px。
TILE_MM = 40.0
TILE_PX = 2048
TILE_MIN_PX = 8
_TILE_PX_PER_MM = TILE_PX / TILE_MM

# 白インク (黒い紙の下地) の縮めとぼかし (mm)。0.5px 未満は省略する
UNDERBASE_CHOKE_MM = 0.05
UNDERBASE_BLUR_MM = 0.035
UNDERBASE_SURFACE = 0.008   # 表面反射。インクを重ねても黒い紙より暗くなりきらない

# 光源: u = Light/70。u <= 1 (Light 0..70) は仰角 = 90° - 80°·u。70 を超えたら 10° より低くし、
# 陰影の強さ (cot 仰角) が u に比例するようにする (Light 100 で約 7°)。方位は左上 135° 固定
LIGHT_ELEVATION_RANGE_DEG = 80.0
LIGHT_SCALE = 0.7              # UI の Light 70 が以前の 100 (仰角 10°)。70〜100 はさらに強い斜光
SHADE_RANGE = (0.3, 1.7)

# 取り込み
UNEVEN_LIGHT_MAX = 0.06        # 照明ムラ (u = 1 (Light 70) で光源と反対側が 6% 暗い。u に比例)
FLARE_BASE = 0.01              # フレア = (FLARE_BASE + FLARE_LIGHT·u) × blur(p)
FLARE_LIGHT = 0.03
FLARE_SIGMA_MM = 15.0

# 埃: Dust 100 の 1cm² あたりの数。繊維は点の 1/6
DUST_SPECKS_PER_CM2 = 2.5
DUST_FIBER_RATIO = 1.0 / 6.0
DUST_SPECK_RADIUS_MM = 0.06
DUST_FIBER_LENGTH_MM = (0.5, 3.0)
DUST_FIBER_WOBBLE_MM = 0.15
DUST_STRENGTH = 0.55
DUST_SEED = 99
DUST_GAUSS_MAX_RADIUS_PX = 2.0   # これ未満の点は円ではなくガウスの点で描く


def _lab_to_lin_prophoto(L, a, b):
    """D65 の L*a*b* -> 線形 ProPhoto の反射率 (float32 の 3 要素)。"""
    lab = np.array([[[L, a, b]]], np.float32)
    srgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0, 0].astype(np.float64)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return (_SRGB_TO_PROPHOTO @ lin).astype(np.float32)


# W: 紙の色 (線形 ProPhoto の反射率)、dmax: 透明インクの最大濃度、bleed: インクの滲み (µm)、
# tex: 凹凸の種類、slope: Light 100 での凹凸の傾きの大きさ、tooth: 紙の歯、mottle: 紙の色のむら。
# slope・tooth・mottle は docs/paper-print-calibrate.py で C-4b の知覚の目標 (40cm・中間灰色) に合わせた値。
PAPERS = {
    'Glossy':     dict(W=_lab_to_lin_prophoto(96.5, 0.0, -2.0), dmax=2.5, bleed=15, tex='fine',
                       slope=0.00226, tooth=0.00044, mottle=0.0),
    'Luster':     dict(W=_lab_to_lin_prophoto(96.0, 0.0, -1.5), dmax=2.3, bleed=20, tex='pearl',
                       slope=0.00304, tooth=0.00091, mottle=0.0),
    'Matte':      dict(W=_lab_to_lin_prophoto(95.5, 0.0, 1.5), dmax=1.7, bleed=50, tex='fine',
                       slope=0.00841, tooth=0.00111, mottle=0.0),
    'Cotton Rag': dict(W=_lab_to_lin_prophoto(95.0, 0.3, 3.0), dmax=1.65, bleed=60, tex='fiber',
                       slope=0.01351, tooth=0.00229, mottle=0.00057),
    'Watercolor': dict(W=_lab_to_lin_prophoto(95.0, 0.3, 3.5), dmax=1.45, bleed=80, tex='coldpress',
                       slope=0.008, tooth=0.00254, mottle=0.0),
    'Canvas':     dict(W=_lab_to_lin_prophoto(94.0, 0.5, 4.0), dmax=1.8, bleed=50, tex='weave',
                       slope=0.01215, tooth=0.00506, mottle=0.0),
    'Cream':      dict(W=_lab_to_lin_prophoto(93.0, 1.0, 10.0), dmax=1.6, bleed=50, tex='fine',
                       slope=0.00852, tooth=0.00115, mottle=0.0),
    'Kraft':      dict(W=_lab_to_lin_prophoto(68.0, 7.0, 25.0), dmax=1.3, bleed=120, tex='fiber_coarse',
                       slope=0.00805, tooth=0.00238, mottle=0.00178),
    # 黒い紙に白インクの下地 + カラー (UV プリンタ)。下地は暗い所ほど薄く、輪郭の内側へ少し縮める
    'Black':      dict(W=_lab_to_lin_prophoto(22.0, 0.0, 0.0), base=_lab_to_lin_prophoto(92.0, 0.0, 0.0), dmax=2.0,
                       underbase=True, bleed=30, tex='fine', slope=0.00418, tooth=0.0006, mottle=0.0),
}
PAPER_NAMES = tuple(PAPERS)

# ---------------------------------------------------------------------------
# 紙の凹凸のタイル

_TILE_CACHE = {}
_LUMA_PROPHOTO = np.asarray(highlight_shoulder.LUMA_PROPHOTO, np.float64)


def _freq_grid(n):
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    return fx, fy


def _gauss_response(fx, fy, sx, sy, cos_t=1.0, sin_t=0.0):
    """ガウスぼかし (σx, σy を角度 θ だけ回したもの) の周波数応答。"""
    fu = fx * cos_t + fy * sin_t
    fv = -fx * sin_t + fy * cos_t
    return np.exp(-2.0 * math.pi ** 2 * ((sx * fu) ** 2 + (sy * fv) ** 2))


def _normalize(a):
    a = a - a.mean()
    return (a / (a.std() + 1e-6)).astype(np.float32)


def _band_noise(n, sigma_px, rng):
    """大きさ sigma_px の帯域だけを持つ周期的なノイズ (ぼかし 2 段 σ と 3σ の差)。標準偏差 1。"""
    if sigma_px < 0.35:
        return np.zeros((n, n), np.float32)
    s = max(sigma_px, 0.5)
    fx, fy = _freq_grid(n)
    spec = np.fft.rfft2(rng.standard_normal((n, n)))
    spec *= _gauss_response(fx, fy, s, s) - _gauss_response(fx, fy, 3.0 * s, 3.0 * s)
    return _normalize(np.fft.irfft2(spec, s=(n, n)))


def _aniso_noise(n, len_px, wid_px, angle_deg, rng):
    """長さ len_px・幅 wid_px の楕円を angle_deg だけ回した向きの繊維状ノイズ (周期的)。標準偏差 1。"""
    sl = max(len_px, 0.5)
    sw = max(wid_px, 0.5)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    fx, fy = _freq_grid(n)
    spec = np.fft.rfft2(rng.standard_normal((n, n)))
    spec *= _gauss_response(fx, fy, sl, sw, c, s) - _gauss_response(fx, fy, 3.0 * sl, 3.0 * sw, c, s)
    return _normalize(np.fft.irfft2(spec, s=(n, n)))


# 凹凸の種類ごとの固定 seed
_TEX_SEED = {'fine': 7, 'pearl': 11, 'fiber': 13, 'fiber_coarse': 17, 'coldpress': 19, 'weave': 23}


def _height_map(kind, n=TILE_PX):
    """紙の凹凸 (周期的、標準偏差 1)。大きさは mm で決める。"""
    rng = np.random.default_rng(_TEX_SEED[kind])
    px = lambda mm: mm * _TILE_PX_PER_MM
    if kind == 'fine':
        hm = _band_noise(n, px(0.04), rng) + 0.5 * _band_noise(n, px(0.15), rng)
    elif kind == 'pearl':           # 梨地 (オレンジピール)
        hm = _band_noise(n, px(0.12), rng) + 0.3 * _band_noise(n, px(0.04), rng)
    elif kind in ('fiber', 'fiber_coarse'):
        kk = 1.0 if kind == 'fiber' else 2.0
        hm = 0.6 * _band_noise(n, px(0.10 * kk), rng)
        for ang in rng.uniform(0, 180, 10):        # 短い繊維がいろいろな向きに (決まった向きの線にしない)
            hm += 0.15 * _aniso_noise(n, px(0.3 * kk), px(0.02 * kk), float(ang), rng)
    elif kind == 'coldpress':       # 水彩紙 (中目): 丸い大きなこぶ
        nz = _band_noise(n, px(0.25), rng) + 0.5 * _band_noise(n, px(0.6), rng) + 0.25 * _band_noise(n, px(0.08), rng)
        hm = np.sign(nz) * np.abs(nz) ** 0.7
    elif kind == 'weave':           # キャンバスの平織り。タイルに 44 本入る周期 (40/44mm ≈ 0.909mm)
        cycles = 44
        idx = np.arange(n, dtype=np.float32)
        jx = _band_noise(n, px(1.5), rng) * px(0.08)
        jy = _band_noise(n, px(1.5), rng) * px(0.08)
        w = 2.0 * np.pi * cycles / n
        hm = np.sin(w * (idx[None, :] + jx)) * np.sin(w * (idx[:, None] + jy)) + 0.25 * _band_noise(n, px(0.06), rng)
    else:
        raise KeyError(kind)
    return _normalize(hm)


def _build_tile(kind):
    """高さ h と傾き (gx, gy) の 3ch ミップマップ (2048 -> 8)。傾きは最も細かい段の標準偏差で割った値。"""
    h = _height_map(kind)
    # 周期境界を np.roll でつなぐ中央差分 (np.gradient と同じ画素単位)
    gx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
    gy = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0))
    gx /= gx.std() + 1e-6
    gy /= gy.std() + 1e-6
    level = np.ascontiguousarray(np.dstack([h, gx, gy]), dtype=np.float32)
    levels = [level]
    while levels[-1].shape[0] > TILE_MIN_PX:
        n = levels[-1].shape[0] // 2
        levels.append(np.ascontiguousarray(cv2.resize(levels[-1], (n, n), interpolation=cv2.INTER_AREA)))
    mean_pos = float(np.clip(0.7 * h, 0.0, 1.0).mean())    # 紙の歯で凸部から減るインクの平均 (定数)
    return levels, mean_pos


def get_tile(kind):
    """(ミップマップ, 凸部の平均) をキャッシュから返す。初回だけ生成する。"""
    tile = _TILE_CACHE.get(kind)
    if tile is None:
        tile = _build_tile(kind)
        _TILE_CACHE[kind] = tile
    return tile


def sample_tile(kind, h, w, coords, mm_per_orig_px):
    """現在の画像の各画素の (h, gx, gy) を元画像座標に固定して引く。戻り値は (h, w, 3) float32。"""
    levels, _ = get_tile(kind)
    ox, oy, k, _orig_long = coords
    footprint = k * mm_per_orig_px * _TILE_PX_PER_MM          # 出力 1 画素が最も細かい段の何画素か
    level = 0 if footprint <= 1.0 else int(math.floor(math.log2(footprint)))
    level = min(max(level, 0), len(levels) - 1)
    src = levels[level]
    n = src.shape[0]
    to_tile = mm_per_orig_px / TILE_MM * n
    u = np.mod((ox + np.arange(w, dtype=np.float64) * k) * to_tile - 0.5, n).astype(np.float32)
    v = np.mod((oy + np.arange(h, dtype=np.float64) * k) * to_tile - 0.5, n).astype(np.float32)
    map_x = np.ascontiguousarray(np.broadcast_to(u[None, :], (h, w)))
    map_y = np.ascontiguousarray(np.broadcast_to(v[:, None], (h, w)))
    return cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


# ---------------------------------------------------------------------------
# 描画

_HUE_CLIP_MATRIX = None


def _prophoto_to_xyz_d65():
    global _HUE_CLIP_MATRIX
    if _HUE_CLIP_MATRIX is None:
        from effect_backends import colour_functions_reference as ref
        cs = ref.RGB_COLOURSPACES['ProPhoto RGB']
        _HUE_CLIP_MATRIX = hue_clip.adapt_rgb_to_xyz_to_d65(cs.RGB_to_XYZ_matrix, cs.whitepoint)
    return _HUE_CLIP_MATRIX


def _display_value(rgb, scene_referred):
    """① 出力段の肩を通した表示値 d (線形 ProPhoto、[0, 1])。新しい float32 配列。"""
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    d = highlight_shoulder.apply_highlight_shoulder_from_config(rgb, 'ProPhoto RGB', scene_referred)
    d = np.fmax(d, 0.0)          # 負値と NaN は 0 (新しい配列になる)
    np.minimum(d, 1.0e6, out=d)  # inf は大きな有限値へ (色相保存クリップは inf を触らない)
    d = hue_clip.hue_preserving_clip_linear(d, _prophoto_to_xyz_d65(), inplace=True)
    return np.minimum(d, 1.0, out=d)


def _blur_far(img, sigma_px):
    """大きなぼかし。縮小してぼかして戻す。"""
    h, w = img.shape[:2]
    s = min(1.0, 8.0 / max(sigma_px, 1e-6))
    sw, sh = max(2, int(round(w * s))), max(2, int(round(h * s)))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma_px * sw / w)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _add_gauss_speck(mask, x, y, r, a):
    """半径 r (px) が小さい点を、サブピクセル位置のガウスの点として mask に最大合成で足す。

    円を cv2.circle で描くと小さな点は十字になり、拡大率で形が変わる。σ = max(r, 0.5)、
    r が 0.5 未満のときは面積 (濃さの合計) が r の 2 乗に比例して保たれるよう、ピークを (r/σ)² 倍する。
    """
    sigma = max(r, 0.5)
    peak = a * min(1.0, (r / sigma) ** 2)
    reach = int(math.ceil(3.0 * sigma)) + 1
    h, w = mask.shape
    x0, x1 = max(int(math.floor(x)) - reach, 0), min(int(math.floor(x)) + reach + 1, w)
    y0, y1 = max(int(math.floor(y)) - reach, 0), min(int(math.floor(y)) + reach + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    gx = np.exp(-0.5 * ((np.arange(x0, x1) - x) / sigma) ** 2)
    gy = np.exp(-0.5 * ((np.arange(y0, y1) - y) / sigma) ** 2)
    patch = mask[y0:y1, x0:x1]
    np.maximum(patch, (peak * np.outer(gy, gx)).astype(np.float32), out=patch)


def _dust_mask(h, w, coords, crop_rect, dust, mm_per_orig_px):
    """埃の濃さ (0..1)。位置は crop 矩形の正規化座標で固定、見えている範囲だけ描く。"""
    ox, oy, k, _ = coords
    x1, y1, x2, y2 = (float(v) for v in crop_rect)
    area_cm2 = (x2 - x1) * (y2 - y1) * mm_per_orig_px ** 2 / 100.0
    n_specks = int(round(DUST_SPECKS_PER_CM2 * dust / 100.0 * area_cm2))
    n_fibers = int(round(n_specks * DUST_FIBER_RATIO))
    mask = np.zeros((h, w), np.float32)
    if n_specks <= 0:
        return mask
    px_mm = k * mm_per_orig_px               # 現在の画素の大きさ (mm)
    rng = np.random.default_rng(DUST_SEED)
    shift = 4
    one = 1 << shift

    def to_px(u, v):
        return (x1 + u * (x2 - x1) - ox) / k, (y1 + v * (y2 - y1) - oy) / k

    # 点
    cx, cy = to_px(rng.random(n_specks), rng.random(n_specks))
    r_px = rng.exponential(DUST_SPECK_RADIUS_MM, n_specks) / px_mm
    amp = rng.uniform(0.4, 1.0, n_specks)
    vis = (cx > -8 - r_px) & (cx < w + 8 + r_px) & (cy > -8 - r_px) & (cy < h + 8 + r_px)
    for x, y, r, a in zip(cx[vis], cy[vis], r_px[vis], amp[vis]):
        if r < DUST_GAUSS_MAX_RADIUS_PX:
            _add_gauss_speck(mask, x, y, r, a)
            continue
        cv2.circle(mask, (int(round(x * one)), int(round(y * one))), int(round(r * one)),
                   float(a), -1, cv2.LINE_AA, shift)
    # 繊維
    fx, fy = to_px(rng.random(n_fibers), rng.random(n_fibers))
    length = rng.uniform(*DUST_FIBER_LENGTH_MM, n_fibers) / px_mm
    ang = rng.uniform(0, np.pi, n_fibers)
    famp = rng.uniform(0.4, 0.9, n_fibers) * min(1.0, 0.1 / px_mm)   # 細い線は画素より細いので薄くする
    reach = length * 0.5 + 8
    vis = (fx > -reach) & (fx < w + reach) & (fy > -reach) & (fy < h + reach)
    tt = np.linspace(-0.5, 0.5, 12)
    wobble = DUST_FIBER_WOBBLE_MM / px_mm
    for x, y, ln, an, a in zip(fx[vis], fy[vis], length[vis], ang[vis], famp[vis]):
        pts = np.stack([x + np.cos(an) * ln * tt, y + np.sin(an) * ln * tt + np.sin(tt * 6) * wobble], axis=1)
        cv2.polylines(mask, [np.round(pts * one).astype(np.int32)], False, float(a), 1, cv2.LINE_AA, shift)
    return mask


def paper_spec(paper):
    """紙の名前または設定 dict を設定 dict にする。'Off' / None は None。"""
    if paper is None or (isinstance(paper, str) and paper == 'Off'):
        return None
    return PAPERS[paper] if isinstance(paper, str) else paper


def render_paper_print(rgb, paper, print_cm, light, tone, dust, coords, crop_rect, scene_referred, flare=1.0):
    """線形 ProPhoto の rgb を紙にプリントして取り込んだ結果 (線形 ProPhoto、float32、C-contiguous) を返す。

    paper: 紙の名前 (PAPERS のキー) または PAPERS の値と同じ形の dict。'Off' は None を返す。
    print_cm: プリントの長辺 (cm)。light / tone / dust: UI の値 (0..100)。
    coords = (ox, oy, k, orig_long): 現在の画像の画素 (i, j) の元画像座標が (ox + j*k, oy + i*k)、orig_long は元画像の長辺 px。
    crop_rect: 元画像の画素での (x1, y1, x2, y2)。照明ムラと埃の範囲に使う。
    flare: フレアの倍率 (1 が通常、テストで 0 にできる)。
    """
    spec = paper_spec(paper)
    if spec is None:
        return None
    h, w = rgb.shape[:2]
    ox, oy, k, orig_long = (float(v) for v in coords)
    coords = (ox, oy, k, orig_long)
    mm_orig = float(print_cm) * 10.0 / orig_long          # 元画像 1 画素の紙の上の大きさ (mm)
    px_mm = k * mm_orig                                   # 現在の画素の大きさ (mm)
    # u = Light/70。70 以下は以前の Light = u と同じ。70 を超えた分は u > 1
    lt = min(max(float(light), 0.0), 100.0) / 100.0 / LIGHT_SCALE
    t = min(max(float(tone), 0.0), 100.0) / 100.0

    # ① 表示値 d
    d = _display_value(rgb, scene_referred)

    # ② インクの滲み
    sigma = spec['bleed'] / 1000.0 / px_mm
    if sigma >= 0.3:
        d = cv2.GaussianBlur(d, (0, 0), sigma)

    # ③④ 紙のレンジと紙の歯
    tex = sample_tile(spec['tex'], h, w, coords, mm_orig)
    hh, gx, gy = tex[..., 0], tex[..., 1], tex[..., 2]
    mean_pos = get_tile(spec['tex'])[1]
    tooth = spec['tooth'] * t
    mottle = spec['mottle'] * t
    c = 1.0 - d
    c *= (1.0 - tooth * np.clip(0.7 * hh, -1.0, 1.0))[..., None]
    np.clip(c, 0.0, 1.0, out=c)
    d2 = 1.0 - c
    bt = t * 10.0 ** (-spec['dmax'])
    m = tooth * mean_pos
    b = max((bt - m) / (1.0 - m), 1.0e-4 * t)
    eff = lambda col: 1.0 + t * (np.asarray(col, np.float32) - 1.0)     # Paper Tone: 1.0 (紙なし) <-> 紙の色
    if spec.get('underbase'):
        y_in = d @ _LUMA_PROPHOTO.astype(np.float32)
        base = np.clip(1.2 * np.sqrt(np.maximum(y_in, 0.0)), 0.0, 1.0).astype(np.float32)
        choke = UNDERBASE_CHOKE_MM / px_mm
        if choke >= 0.5:
            r = int(round(choke))
            base = cv2.erode(base, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        blur = UNDERBASE_BLUR_MM / px_mm
        if blur >= 0.5:
            base = cv2.GaussianBlur(base, (0, 0), blur)
        w_black, w_base = eff(spec['W']), eff(spec['base'])
        sub = w_black * (1.0 - base[..., None]) + w_base * base[..., None]
        surface = UNDERBASE_SURFACE * t
        p = sub * (b + (1.0 - b) * d2) + surface
        white = w_base + surface
    else:
        w_paper = eff(spec['W'])
        wm = w_paper * (1.0 + mottle * hh[..., None]) if mottle else w_paper
        p = wm * (b + (1.0 - b) * d2)
        white = w_paper
    p = np.asarray(p, np.float32)

    # ⑤ 照明
    if lt <= 1.0:
        el = math.radians(90.0 - LIGHT_ELEVATION_RANGE_DEG * lt)
        lx_lz = -math.cos(el) * math.cos(math.pi / 4) / math.sin(el)
        ly_lz = -math.cos(el) * math.sin(math.pi / 4) / math.sin(el)
    else:
        # 陰影の強さ (cot 仰角) を u に比例させる (u = 1 の仰角 10° の cot × u)
        el1 = math.radians(90.0 - LIGHT_ELEVATION_RANGE_DEG)
        lx_lz = -math.cos(el1) * math.cos(math.pi / 4) / math.sin(el1) * lt
        ly_lz = -math.cos(el1) * math.sin(math.pi / 4) / math.sin(el1) * lt
    amp = spec['slope'] * 0.7
    sx, sy = gx * amp, gy * amp
    shade = (1.0 - sx * lx_lz - sy * ly_lz) / np.sqrt(1.0 + sx * sx + sy * sy)
    np.clip(shade, SHADE_RANGE[0], SHADE_RANGE[1], out=shade)
    p *= shade[..., None]

    # ⑥ 取り込み: 照明ムラ (crop 矩形の左上 0 -> 右下 1)
    x1, y1, x2, y2 = (float(v) for v in crop_rect)
    tx = ((ox + np.arange(w, dtype=np.float64) * k) - x1) / max(x2 - x1, 1.0)
    ty = ((oy + np.arange(h, dtype=np.float64) * k) - y1) / max(y2 - y1, 1.0)
    uneven = 1.0 - UNEVEN_LIGHT_MAX * lt * 0.5 * (tx[None, :] + ty[:, None])
    p *= uneven.astype(np.float32)[..., None]
    # フレア (紙の上で σ = 15mm)。光の再配分なので、周りより暗い所が浮き、明るい所は沈む (全体の明るさは変わらない)。
    # 単に足すと紙の白が 1〜4% 紙の白を超え、白い所の凹凸が最後の「紙の白を超えない」クリップで潰れる
    flare_gain = float(flare) * (FLARE_BASE + FLARE_LIGHT * lt)
    if flare_gain > 0.0:
        veil = _blur_far(p, FLARE_SIGMA_MM / px_mm)
        veil -= p
        veil *= flare_gain
        p += veil
    # 埃
    if dust > 0:
        dm = _dust_mask(h, w, coords, crop_rect, float(dust), mm_orig)
        p *= (1.0 - DUST_STRENGTH * dm)[..., None]
    # 紙は発光しない: 紙の白 (Paper Tone を含む) を超えない
    np.minimum(p, np.asarray(white, np.float32), out=p)
    np.maximum(p, 0.0, out=p)

    # ⑦ 出力段の肩を通すと p になる線形光へ
    out = highlight_shoulder.apply_inverse_highlight_shoulder_from_config(p, 'ProPhoto RGB', scene_referred)
    return np.ascontiguousarray(out, dtype=np.float32)
