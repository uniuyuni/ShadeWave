"""ボケ質の処理の CPU 正解実装。Kivy 非依存の純関数。

硬くする: ボケの大きさに合わせた幅で輪郭を強める。失われた細部は戻らないので、できるのは縁の傾きを立てること。
輝度の対数だけを動かして RGB には倍率で戻すため、色は変わらない。

柔らかくする: ボケの大きさに比例した、縁のなだらかな円 (アポダイズドディスク) を足してぼかす。明るい点が周囲へ
広がる散乱型で、ボケ半径ごとの層に分けて計算する。

輪を弱める: ボケの縁の明るい輪、二線ボケ、年輪を、ボケの大きさより細い稜線と谷として取り出してならす。玉の検出は要らない。
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from cores.defocus_map import LUMA, noise_sigma

_WORKERS = 4                   # 同時に計算する数。増やすと、そのぶんメモリを使う
_LUMA_FLOOR = 1e-4             # これ以下の輝度は対数が不安定なので変えない (本体の local_contrast と同じ)
_FAR = 1e3                     # 最大・最小から除く画素に入れる値 [EV]


@dataclass(frozen=True)
class HardenConfig:
    kappa: float = 0.7         # 輪郭とみなす幅の上限 σ / ボケ半径
    kappa_fine: float = 0.08   # 下限。ボケの中にこれより細かい像は無いので、ノイズとして強調から外す
    alpha: float = 10.0        # amount=1 での強調量。amount の 3 乗に比例させ、輪郭の幅がほぼ均等に狭まるようにする
    reach: float = 0.7         # はみ出しを止める最大・最小を見る広さ / ボケ半径
    smooth: float = 0.15       # 変化量をならす幅 σ / ボケ半径
    gate: tuple = (1.0, 3.0)   # 効かせ始めるボケ半径 [元画像 px]。下限以下の画素は入力と完全に同じ
    noise_core: float = 2.0    # ノイズの標準偏差の何倍までの差を無視するか


@dataclass(frozen=True)
class SoftenConfig:
    strength: float = 1.0      # amount=1 で足すボケの標準偏差 / 元のボケ半径
    ratio: float = 1.35        # 隣り合う層の半径の比
    layer_px: float = 6.0      # 層の半径がこの 2 倍を超えたら、縮小して畳み込む [px]
    gate: tuple = (1.0, 3.0)   # 効かせ始めるボケ半径 [元画像 px]。下限以下の画素は、前ボケがかからない限り入力と同じ
    near_focus: tuple = (3.0, 8.0)     # この範囲より鋭い画素には、ずっと大きいボケからの光を混ぜない [元画像 px]
    depth_gap: tuple = (0.03, 0.1)     # 受ける画素がこれより手前なら、奥の層からの光を混ぜない [正規化逆深度]
    white: float = 1.0         # 白飛びとみなす輝度
    boost: float = 4.0         # 白飛びした光源を、畳み込む間だけ何倍ぶん明るくするか
    grain: float = 3.0         # 戻す粒状感の上限 [ノイズの標準偏差の倍数]
    grain_px: float = 2.0      # 粒とみなす細かさの上限 σ [元画像 px]


@dataclass(frozen=True)
class RingConfig:
    width: float = 0.25        # 輪とみなす稜線・谷の太さの半分 / ボケ半径
    ridge: float = 1.0         # amount=1 で稜線を削る割合
    valley: float = 0.6        # amount=1 で谷を埋める割合
    fine: float = 0.05         # これより細かい変化は粒状感として残す σ / ボケ半径
    smooth: float = 0.03       # 稜線と谷をならす幅 σ / ボケ半径
    share: float = 0.5         # 削った光を戻す広さ σ / ボケ半径
    gate: tuple = (4.0, 8.0)   # 効かせ始めるボケ半径 [元画像 px]。小さいボケでは輪と模様を区別できない
    noise_core: float = 4.0    # ノイズの標準偏差の何倍までの稜線・谷を無視するか


HARDEN = HardenConfig()
SOFTEN = SoftenConfig()
RINGS = RingConfig()


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _level(s, ratio=np.sqrt(2.0)):
    """幅 s [px] → 段の番号。0 は素通し、1 以上は幅 ratio^(段−1)。1 px 未満は分散で素通しへつなぐ。"""
    return np.where(s < 1.0, s * s, 1.0 + np.log(np.maximum(s, 1.0)) / np.log(ratio)).astype(np.float32)


def _in_order(f, ks):
    """f(k) を分担して計算し、ks の順に返す。足す順が変わらないので、結果は 1 つずつ計算したときと同じ。

    待たせる結果は _WORKERS 個までにして、メモリを抑える。
    """
    with ThreadPoolExecutor(_WORKERS) as pool:
        for i in range(0, len(ks), _WORKERS):
            yield from pool.map(f, ks[i:i + _WORKERS])


def _by_rows(f, *arrays, rows=64):
    """画素ごとの計算 f を、画像の細い帯に分けて分担する。結果は一度に計算したときと同じ。

    途中の画像が帯の大きさで済むので、大きな写真でメモリの確保に時間を取られない。2 次元以上の配列だけを分け、ほか (数や None) はそのまま渡す。
    f は配列か配列の組を返す。渡した配列へ書き込むときは None を返す。
    """
    h = next(a.shape[0] for a in arrays if np.ndim(a) > 1)
    cut = lambda i: [a[i:i + rows] if np.ndim(a) > 1 else a for a in arrays]
    first = f(*cut(0))
    one = isinstance(first, np.ndarray)
    first = (first,) if one else first or ()
    out = [np.empty((h, *a.shape[1:]), a.dtype) for a in first]

    def fill(i, got=None):
        got = f(*cut(i)) if got is None else got
        for o, a in zip(out, (got,) if isinstance(got, np.ndarray) else got or ()):
            o[i:i + rows] = a

    fill(0, first)
    with ThreadPoolExecutor(_WORKERS) as pool:
        list(pool.map(fill, range(rows, h, rows)))
    return out[0] if one else out


def _down(a, f):
    h, w = a.shape
    return cv2.resize(a, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)


def _gauss(a, sigma):
    """ガウスぼかし。幅が広いときは縮小して行う (縮小と拡大で加わるぼけのぶんを引く)。"""
    f = 1 << max(0, int(np.log2(sigma / 2.0)))
    if f == 1 or min(a.shape) < 8 * f:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    s = np.sqrt((sigma / f) ** 2 - 0.25)
    return cv2.resize(cv2.GaussianBlur(_down(a, f), (0, 0), s), a.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _smooth_by(L, w, sigmas):
    """画素ごとの幅のガウスぼかしを、√2 刻みの段の補間で求める。sigmas の数だけ返す。

    重み w で正規化するので、ピントの合った被写体 (w=0) の明るさは、隣のボケへ混ざらない。
    """
    ts = [_level(s) for s in sigmas]
    out = [np.maximum(1.0 - t, 0.0) * L for t in ts]

    def band(k):
        s = 2.0 ** ((k - 1) / 2)
        den = _gauss(w, s)
        b = np.where(den > 1e-4, _gauss(L * w, s) / np.maximum(den, 1e-4), L)
        return [np.maximum(1.0 - np.abs(t - k), 0.0) * b for t in ts]

    for bands in _in_order(band, range(1, int(np.ceil(max(float(t.max()) for t in ts))) + 1)):
        for o, b in zip(out, bands):
            o += b
    return out


def _local_bounds(L, w, reach):
    """画素ごとの広さでの最小と最大。w=0 の画素は見ない。"""
    t = _level(reach)
    lo, hi = (np.maximum(1.0 - t, 0.0) * L for _ in range(2))
    near = w > 0

    def band(k):
        rad = 2.0 ** ((k - 1) / 2)
        f = 1 << max(0, int(np.log2(rad / 3.0))) if rad >= 3 else 1
        n = 2 * int(np.ceil(rad / f)) + 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        q = np.maximum(1.0 - np.abs(t - k), 0.0)
        out = []
        for op, far in ((cv2.erode, _FAR), (cv2.dilate, -_FAR)):
            a = np.where(near, L, np.float32(far))
            if f > 1:
                a = cv2.resize(op(_down(a, f), kern), L.shape[::-1], interpolation=cv2.INTER_LINEAR)
            else:
                a = op(a, kern)
            # 除いた画素の値が補間で混ざったら、動かさない側 (いまの値) に倒す
            out.append(q * (np.minimum(a, L) if far > 0 else np.maximum(a, L)))
        return out

    for a, b in _in_order(band, range(1, int(np.ceil(float(t.max()))) + 1)):
        lo += a
        hi += b
    return lo, hi


def ball_mask(shape, balls):
    """玉ボケの範囲の画像 (0〜1)。balls は DefocusMap.balls_px(shape)。縁の外側 15% でなだらかに 0 になる。"""
    w = np.zeros(shape[:2], np.float32)
    for x, y, r, c in balls:
        x0, y0 = max(int(x - 1.2 * r), 0), max(int(y - 1.2 * r), 0)
        box = np.s_[y0:max(int(y + 1.2 * r) + 2, 0), x0:max(int(x + 1.2 * r) + 2, 0)]
        yy, xx = np.ogrid[y0:y0 + w[box].shape[0], x0:x0 + w[box].shape[1]]
        w[box] = np.maximum(w[box], c * (1.0 - _smoothstep(1.0, 1.15, np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r)))
    return w


def harden_bokeh(img, radius, amount, scale=1.0, config=HARDEN, ball=None, ball_amount=None, ops=None):
    """ボケの輪郭を立てる。入力は変えずに新しい画像を返す。

    img     (H, W, 3) float32 リニア
    radius  img と同じ大きさの、元画像 px 単位のボケ半径 (DefocusMap.radius_px)
    amount  0〜1
    scale   img の px / 元画像の px。プレビューでも同じ見た目になるよう、幅はこの倍率で決める
    ball, ball_amount  玉ボケの範囲 (ball_mask) と、そこでの強さ。渡さなければ全体が amount になる
    ops     重い計算の部品 (下の CPU と同じ形)。Metal で動かすときに bokeh_character_adapter が渡す
    """
    ops = ops or CPU
    if ball is None or ball_amount is None:
        ball, ball_amount = np.float32(0.0), amount
    gate = _smoothstep(*config.gate, radius).astype(np.float32)
    if max(amount, ball_amount) <= 0 or not gate.any():
        return img.copy()
    Y = np.nan_to_num(img[..., :3] @ np.array(LUMA, np.float32))
    L = np.log2(np.maximum(Y, _LUMA_FLOOR)).astype(np.float32)
    r = (radius * scale).astype(np.float32)
    fine, wide = ops.smooth_by(L, gate, (config.kappa_fine * r, config.kappa * r))
    D = fine - wide
    # ぼかしたあとに残るノイズ [EV]
    s = config.kappa_fine * r
    nz = noise_sigma(Y) / (np.maximum(Y, _LUMA_FLOOR) * np.float32(np.log(2))) / np.sqrt(1.0 + 4.0 * np.pi * s * s)
    D = np.sign(D) * np.maximum(np.abs(D) - config.noise_core * nz, 0.0)

    lo, hi = ops.local_bounds(fine, gate, config.reach * r)
    room = np.where(D > 0, hi - fine, fine - lo)

    def change(a):
        d = config.alpha * a ** 3 * gate * D
        d = np.sign(d) * room * np.tanh(np.abs(d) / np.maximum(room, 1e-6))
        # 止めた境目がノイズで揺れると、輪郭がギザついて絵の具のように見える。変化量だけをならし、はみ出しをもう一度止める
        return np.clip(ops.smooth_by(d, gate, (config.smooth * r,))[0], lo - fine, hi - fine)

    delta = change(amount) if amount > 0 else np.zeros_like(L)
    if ball_amount != amount:
        delta += ball * ((change(ball_amount) if ball_amount > 0 else 0.0) - delta)
    delta[(gate == 0) | (Y <= _LUMA_FLOOR)] = 0.0
    out = img.copy()
    on = delta != 0
    out[on, :3] = img[on, :3] * np.exp2(delta[on])[:, None].astype(np.float32)
    return out


# ---- 柔らかくする ---------------------------------------------------------------

_APOD_SIGMA = 1.0 / np.sqrt(6.0)       # 重み 1−ρ² の円の標準偏差 / 半径


def apodized_disc(radius, aa=8):
    """縁へ向けて 1−ρ² で薄くなる円。和は 1。"""
    n = int(np.ceil(radius))
    t = (np.arange((2 * n + 1) * aa) + 0.5) / aa - n - 0.5
    fine = np.maximum(1.0 - (t[:, None] ** 2 + t[None, :] ** 2) / (radius * radius), 0).astype(np.float32)
    k = fine.reshape(2 * n + 1, aa, 2 * n + 1, aa).mean((1, 3))
    return k / k.sum()


def _scatter(a, radius, layer_px):
    """(H, W, C) を半径 radius の円でぼかす。大きい円は縮小して計算する。"""
    f = 1 << max(0, int(np.log2(max(radius / layer_px, 1.0))))
    if f == 1:
        return cv2.filter2D(a, -1, apodized_disc(radius), borderType=cv2.BORDER_REFLECT_101)
    h, w = a.shape[:2]
    k = apodized_disc(np.sqrt((radius / f) ** 2 - 0.25 / _APOD_SIGMA ** 2))
    out = []
    for i in range(0, a.shape[2], 4):              # cv2.resize は 4 チャンネルまで
        q = cv2.resize(a[..., i:i + 4], (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
        q = cv2.filter2D(q, -1, k, borderType=cv2.BORDER_REFLECT_101)
        out.append(cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR))
    return np.dstack(out)


def _luma(img):
    return img[..., :3] @ np.array(LUMA, np.float32)


def _grain_sigma(Y):
    """ならしたあとに残る粒状感の強さ。現像した写真の粒は隣の画素とつながっていて、白色雑音の想定より多く残る。"""
    half = 2.0 * noise_sigma(cv2.resize(Y, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    return np.maximum(noise_sigma(Y), cv2.resize(half, Y.shape[::-1], interpolation=cv2.INTER_LINEAR))


def attenuate_rings(img, radius, amount, scale=1.0, config=RINGS, ball=None, ball_amount=None, ops=None):
    """ボケの縁の明るい輪・二線ボケ・年輪を弱める。入力は変えずに新しい画像を返す。引数は harden_bokeh と同じ。"""
    ops = ops or CPU
    if ball is None or ball_amount is None:
        ball, ball_amount = np.float32(0.0), amount
    gate = _by_rows(lambda q: _smoothstep(*config.gate, q).astype(np.float32), radius)
    if max(amount, ball_amount) <= 0 or not gate.any():
        return img.copy()
    r = (radius * scale).astype(np.float32)
    Y = np.nan_to_num(_luma(img))
    w = np.maximum(gate, 1e-3)
    s, reach = config.fine * r, config.width * r
    f = ops.smooth_by(Y, w, (s,))[0]
    lo, hi = ops.local_bounds(f, gate, reach)
    core = _by_rows(lambda n, s: config.noise_core * n / np.sqrt(1.0 + 4.0 * np.pi * s * s), _grain_sigma(Y), s)     # ぼかしたあとに残るノイズ


    def lines(gate, f, core, low, high):
        ridge = config.ridge * gate * np.maximum(f - low - core, 0.0)
        valley = config.valley * gate * np.maximum(high - f - core, 0.0)
        return ridge - valley

    cut = _by_rows(lines, gate, f, core, ops.local_bounds(lo, gate, reach)[1], ops.local_bounds(hi, gate, reach)[0])
    cut = ops.smooth_by(cut, w, (config.smooth * r,))[0]
    flat = np.maximum(f - cut, 0.0)
    # 削った光は、近くの明るさに比例して戻す。一様に戻すと、玉の外側に暈が出る
    back, near = (ops.smooth_by(a, w, (config.share * r,))[0] for a in (cut, flat))
    out = img.copy()

    def apply(out, img, gate, f, flat, back, near, ball):
        gain = flat * (1.0 + back / np.maximum(near, _LUMA_FLOOR)) / np.maximum(f, _LUMA_FLOOR)
        gain = 1.0 + (amount + (ball_amount - amount) * ball) * (np.maximum(gain, 0.0) - 1.0)
        on = (gate > 0) & (f > _LUMA_FLOOR)
        out[on, :3] = img[on, :3] * gain[on][:, None].astype(np.float32)

    _by_rows(apply, out, img, gate, f, flat, back, near, ball)
    return out


def _small_lights(I, r, cfg, ops):
    """白飛びした、ボケ半径より小さい光 (玉ボケ) の、失われた明るさの見込み。空などの広い白は含めない。

    広い白まで明るくすると、柔らかくした縁が白の側へ押し出され、色のついた帯になって見える。
    """
    Y = _luma(I)
    lit = _by_rows(lambda Y: _smoothstep(0.8 * cfg.white, cfg.white, Y).astype(np.float32), Y)
    if cfg.boost <= 0 or not lit.any():
        return None
    # ボケの円より少し広い範囲で縮め、縁まで確実に覆うよう広めに広げ直すと、広い面だけが残る
    every, reach = np.ones_like(lit), 1.3 * r
    wide = ops.local_bounds(ops.local_bounds(lit, every, reach)[0], every, 1.5 * reach)[1]
    return _by_rows(lambda I, lit, wide: I * (cfg.boost * np.maximum(lit - wide, 0.0) ** 2)[..., None], I, lit, wide)


def _grain(rgb, w, sigma, cap, ops):
    """ボケの中には無いはずの細かい変化 (= 粒状感)。cap は (色ごとの) 上限の画像。"""
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = _by_rows(lambda a, b, m: np.clip(a - b, -m, m), rgb[..., c], ops.smooth_by(rgb[..., c], w, (sigma,))[0], cap[c])
    return out


def _layers(I, lost, w, t, config, receive=None, depth=None):
    """重み w の光源を、層の番号 t に合わせた大きさの円で広げて足す。戻り値は 色×重み、重み、失われた明るさ×重み の和。

    receive は (足すボケの半径 R, 大きいボケを受け入れる割合 accept, 受ける側の重み reach)。渡さなければ、どの画素もそのまま受ける。
    """
    def layer(k):
        m = np.maximum(1.0 - np.abs(t - k), 0.0) * w
        if not m.any():
            return None
        a = np.dstack([I * m[..., None], m] + ([] if depth is None else [depth * m])
                      + ([] if lost is None else [lost * m[..., None]]))
        if k == 0:
            return a
        a = _scatter(a, config.ratio ** (k - 1), config.layer_px)
        if receive is not None:
            R, accept, reach = receive
            v = np.maximum(accept, 1.0 - _smoothstep(1.5, 3.0, config.ratio ** (k - 1) / np.maximum(R, 0.5)))
            if depth is not None:
                v = v * (1.0 - _smoothstep(*config.depth_gap, depth - a[..., 4] / np.maximum(a[..., 3], 1e-6)))
            a *= (v * reach).astype(np.float32)[..., None]
        return a

    num, den, extra = np.zeros_like(I), np.zeros(I.shape[:2], np.float32), np.zeros_like(I)
    for a in _in_order(layer, range(int(np.ceil(float(t.max()))) + 1)):
        if a is not None:
            num += a[..., :3]
            den += a[..., 3]
            if lost is not None:
                extra += a[..., -3:]
    return num, den, extra


# 重い計算の部品。search_lines は fine_lines._search_lines を使う
CPU = SimpleNamespace(smooth_by=_smooth_by, local_bounds=_local_bounds, layers=_layers, search_lines=None)


def soften_bokeh(img, radius, amount, p_front=None, depth=None, scale=1.0, config=SOFTEN,
                 ball=None, ball_amount=None, ops=None):
    """ボケを柔らかくする。入力は変えずに新しい画像を返す。

    img      (H, W, 3) float32 リニア
    radius   img と同じ大きさの、元画像 px 単位のボケ半径 (DefocusMap.radius_px)
    amount   0〜1
    p_front  前ボケである確率 (DefocusMap.p_front)。渡すと、前ボケがピントの合った部分の上へ広がる
    depth    正規化逆深度 (近=1、遠=0)。渡すと、奥のボケが手前の物へにじまない
    scale    img の px / 元画像の px
    ball, ball_amount  玉ボケの範囲 (ball_mask) と、そこでの強さ。渡さなければ全体が amount になる
    ops     重い計算の部品 (下の CPU と同じ形)。Metal で動かすときに bokeh_character_adapter が渡す
    """
    ops = ops or CPU
    if ball is None or ball_amount is None:
        ball, ball_amount = np.float32(0.0), amount
    gate = _by_rows(lambda q: _smoothstep(*config.gate, q).astype(np.float32), radius)
    if max(amount, ball_amount) <= 0 or not gate.any():
        return img.copy()
    I = _by_rows(lambda a: np.nan_to_num(a).astype(np.float32), img[..., :3])
    r = (radius * scale).astype(np.float32)
    lost = _small_lights(I, r, config, ops)
    # 合焦部と接する画素は、その色がすでに混ざっている。光源としては使わず、出力も元に近づける
    rim = cv2.GaussianBlur((gate == 0).astype(np.float32), (0, 0), 1.0)
    # 玉をその他より弱くするときは、周りから広がった光が玉に重なって玉まで柔らかくなるのを抑える
    weaker = 1.0 - min(ball_amount / max(amount, 1e-6), 1.0)

    def sources(gate, r, radius, rim, ball, p_front):
        unit = (gate * config.strength / _APOD_SIGMA * r).astype(np.float32)
        front = np.zeros_like(unit) if p_front is None else p_front * (gate > 0)
        back = gate * (1.0 - front) * (1.0 - _smoothstep(0.02, 0.2, rim))
        accept = _smoothstep(*config.near_focus, radius).astype(np.float32)
        got = [unit * (amount + (ball_amount - amount) * ball), accept]
        # (奥の光源の重み、前ボケの重み、層の番号、受ける側の重み)。玉とその他は、それぞれの強さで広げる
        if ball_amount == amount:
            return *got, back, front, _level(unit * amount, config.ratio)
        other = 1.0 - ball
        return (*got, back * other, front * other, _level(unit * amount, config.ratio), 1.0 - ball * weaker,
                back * ball, front * ball, _level(unit * ball_amount, config.ratio))

    R, accept, *rest = _by_rows(sources, gate, r, radius, rim, ball, p_front)
    parts = [(*rest[:3], rest[3] if len(rest) > 3 else 1.0)] + ([(*rest[4:], 1.0)] if len(rest) > 3 else [])
    num = den = extra = None
    fnum, fden = 0.0, 0.0
    for back, front, t, reach in parts:
        # 失われた明るさは、広げる光にだけ足す。広げない画素 (強さ 0 の側など) に足すと、柔らかくせずに明るくなるだけになる
        spread = None if lost is None else _by_rows(lambda lost, t: lost * np.minimum(t, 1.0)[..., None], lost, t)
        n, d, e = ops.layers(I, spread, back, t, config, (R, accept, reach), depth)
        num, den, extra = (n, d, e) if num is None else (num + n, den + d, extra + e)
        if p_front is not None:
            n, d, e = ops.layers(I, spread, front, t, config)
            fnum, fden, extra = fnum + n, fden + d, extra + e

    def compose(I, num, den, extra, fnum, fden, gate, rim):
        # 届いた光の重みで割る。ピントの合った物の裏に隠れて足りないぶんを、見えている側の光で補うことになる
        has = (den > 1e-4) & (gate > 0)
        O = np.where(has[..., None], num / np.maximum(den, 1e-4)[..., None], I)
        O += (I - O) * np.minimum(2.0 * rim, 1.0)[..., None]
        if p_front is not None:
            O = O * (1.0 - np.minimum(fden, 1.0)[..., None]) + fnum
        if lost is None:
            return O
        # 足した光は白に近づくほど抑え、白を超えさせない
        Y, E = _luma(O), _luma(extra)
        room = np.maximum(config.white - Y, 0.0)
        k = (Y + E * room / np.maximum(E + room, 1e-9)) / np.maximum(Y + E, 1e-9)
        return np.where((E > 1e-6)[..., None], (O + extra) * k[..., None], O).astype(np.float32)

    O = _by_rows(compose, I, num, den, extra, fnum, fden, gate, rim)
    del num, den, extra, lost
    # ぼかすとボケの部分だけ粒状感が消えて浮くので、元の粒状感に戻す
    # 広く取ると、残った玉の輪まで粒とみなして戻してしまう
    w, sigma = _by_rows(lambda gate, r: (np.maximum(gate, 1e-3), np.clip(0.15 * r, 1.0, max(config.grain_px * scale, 1.0)) * (gate > 0)), gate, r)
    cap = [config.grain * n for n in _in_order(lambda c: noise_sigma(I[..., c]), range(3))]
    grain, left = _grain(I, w, sigma, cap, ops), _grain(O, w, sigma, cap, ops)
    out = img.copy()

    def finish(out, O, grain, left, gate, fden):
        on = (gate > 0) | (fden >= 1e-4)
        out[on, :3] = O[on] + (grain[on] - left[on])

    _by_rows(finish, out, O, grain, left, gate, fden)
    return out
