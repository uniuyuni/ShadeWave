"""ボケた背景の前にある細い線 (髪、まつげ、小枝) を守りながら、ボケを柔らかくする。CPU の正解実装。

ボケ半径のマップは細い線まで分けられず、線を背景と同じボケとみなす。そのまま柔らかくすると線が消える。
そこで線を取り分け、線を抜いた背景だけを柔らかくしてから、元の線を足し戻す。
結果は必ず「元の値」と「背景だけを柔らかくした値」の間に収めるので、線を見誤っても、元の模様が少し残るだけですむ。
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from effect_backends.bokeh_character_reference import CPU, _by_rows, _grain_sigma, _luma, _smoothstep, soften_bokeh


@dataclass(frozen=True)
class LineConfig:
    turns: int = 16                # 調べる向きの数
    along: float = 3.5             # 線に沿ってならす幅 σ [元画像 px]
    sharp_px: float = 2.0          # 線の細さを見る位置 [元画像 px]
    sharp: tuple = (0.32, 0.45)    # そこでの差 / side での差。ボケた模様の筋は幅が広く、すぐ隣とは差が出ない
    side: tuple = (3.0, 5.0)       # 線の両側で比べる位置 [元画像 px]。この幅より太い物は線とみなさない
    reach: float = 0.8             # まっすぐ続いているかを見る距離 / ボケ半径。玉の縁は玉の半径で曲がるので外れる
    reach_px: tuple = (6.0, 40.0)  # その距離の範囲 [元画像 px]
    contrast: tuple = (0.02, 0.05) # 両側との明るさの差 / まわりの明るさ。0〜1 に写す範囲
    snr: tuple = (3.0, 6.0)        # 粒状感に対する差の倍数
    focus: float = 3.0             # ピントの合った所とみなすボケ半径 [元画像 px]
    focus_px: int = 15             # ピントの合った所の最小の幅 [元画像 px]
    body_px: float = 80.0          # 被写体とみなす最小の広さ (1 辺) [元画像 px]
    near: tuple = (5.0, 7.0)       # 被写体からの距離 / ボケ半径。これより遠い線は守らない
    rim_share: float = 0.4         # 線のうち玉の縁に沿う割合がこれを超えたら、玉の縁とみなす
    shade: float = 1.5             # すぐ隣の逆の線がこの倍数より強ければ、その線の影とみなす
    opaque: tuple = (0.1, 0.3)     # 背景との差 / 背景。背景が透けない線とみなす範囲
    length: float = 2.0            # 被写体に触れていない線の最小の長さ / ボケ半径
    gap_px: int = 11               # 髪と髪、髪と被写体のすき間がこれ以下なら、間もピントが合っているとみなす [元画像 px]
    dense: tuple = (0.3, 0.55)     # 線の占める割合。髪の束とみなし、マップのボケ半径を 0 に近づける範囲
    dense_px: float = 8.0          # その割合を見る広さ σ [元画像 px]


LINES = LineConfig()
_WORKERS = 4                   # 同時に計算する数。増やすと、そのぶんメモリを使う


def _shift(a, dx, dy, xx, yy):
    return cv2.remap(a, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _on_rims(best_turn, balls, turns):
    """見つけた線のうち、玉の縁に沿ったもの。"""
    out = np.zeros(best_turn.shape, bool)
    for x, y, r in np.asarray(balls, np.float64)[:, :3]:
        y0, x0 = max(int(y - 1.6 * r), 0), max(int(x - 1.6 * r), 0)
        box = np.s_[y0:max(int(y + 1.6 * r) + 2, 0), x0:max(int(x + 1.6 * r) + 2, 0)]
        t = best_turn[box] * (np.pi / turns)
        yy, xx = np.mgrid[y0:y0 + t.shape[0], x0:x0 + t.shape[1]]
        d = np.hypot(xx - x, yy - y)
        radial = np.abs((xx - x) * np.cos(t) + (yy - y) * np.sin(t)) / np.maximum(d, 1e-6)
        out[box] |= (d > 0.6 * r) & (d < 1.5 * r) & (radial < 0.4)
    return out


def _kernel(i, scale, cfg):
    """i 番目の向きの (sinθ, cosθ, 線に沿ってならす核)。"""
    along, across = max(cfg.along * scale, 1.0), max(scale, 0.6)
    g = np.arange(-int(np.ceil(3.5 * along)), int(np.ceil(3.5 * along)) + 1, dtype=np.float32)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    c, s = np.cos(i * np.pi / cfg.turns), np.sin(i * np.pi / cfg.turns)
    k = np.exp(-(gx * c + gy * s) ** 2 / (2 * along ** 2) - (gy * c - gx * s) ** 2 / (2 * across ** 2))
    return s, c, k / k.sum()


def _sides(scale, cfg):
    return [max(v * scale, 1.5) for v in (cfg.sharp_px, *cfg.side)]


def _search_lines(u, step, scale, cfg):
    """向きごとに細い線を探し、(線の強さ, 細い線の強さ, 向きの番号, 暗い線か) を返す。u はまわりで割った明るさ、step は前後を見る距離 [px]。"""
    yy, xx = np.mgrid[:u.shape[0], :u.shape[1]].astype(np.float32)

    def search(turns):
        best, fine, turn, dark = np.zeros_like(u), np.zeros_like(u), np.zeros(u.shape, np.uint8), np.zeros(u.shape, bool)
        for i in turns:
            s, c, k = _kernel(i, scale, cfg)
            a = cv2.filter2D(u, -1, k)
            sides = [(a - _shift(a, -w * s, w * c, xx, yy), a - _shift(a, w * s, -w * c, xx, yy))
                     for w in _sides(scale, cfg)]
            for sign in (1, -1):                       # 明るい線と暗い線。段差は片側しか差が出ないので外れる
                by, *q = (np.minimum(sign * p, sign * n) for p, n in sides)
                q = np.maximum(np.maximum(*q), 0).astype(np.float32)
                thin = _smoothstep(*cfg.sharp, by / np.maximum(q, 1e-6))
                wide = cv2.dilate(q, np.ones((3, 3), np.uint8))
                # 差が contrast の下限に届かない画素は、あとで必ず 0 になるので調べない
                on = np.flatnonzero(q > cfg.contrast[0])
                at = np.resize(on, (len(on) // 1024 + 1, 1024)) if len(on) else on.reshape(0, 1024)
                b2, b1, f1, f2 = (_shift(wide, m * step.ravel()[at] * c, m * step.ravel()[at] * s, xx.ravel()[at], yy.ravel()[at])
                                  if len(on) else at for m in (-2, -1, 1, 2))
                # 前後どちらか、または両側へ、同じ線がまっすぐ続いている所だけ残す
                go = np.maximum(np.minimum(b1, f1), np.maximum(np.minimum(f1, f2), np.minimum(b1, b2)))
                keep = np.zeros_like(q)
                keep.ravel()[on] = np.minimum(q.ravel()[on], go.ravel()[:len(on)])
                q = keep
                new = q > best
                turn[new], dark[new] = i, sign < 0
                best = np.maximum(best, q)
                fine = np.maximum(fine, q * thin).astype(np.float32)
        return best, fine, turn, dark

    # 向きは互いに独立なので分担する。同じ強さなら先の向きを採るので、分け方で結果は変わらない
    with ThreadPoolExecutor(_WORKERS) as pool:
        (best, fine, turn, dark), *rest = pool.map(search, np.array_split(np.arange(cfg.turns), _WORKERS))
    for b, f, t, d in rest:
        new = b > best
        best[new], turn[new], dark[new] = b[new], t[new], d[new]
        fine = np.maximum(fine, f)
    return best, fine, turn, dark


def line_mask(img, radius, scale=1.0, balls=None, config=LINES, ops=CPU):
    """ピントの合った物につながる細い線 (0〜1) と、その両脇の影も含めたもの。引数は soften_bokeh と同じ。balls は x, y, r [img の px]。"""
    cfg = config
    odd = lambda v: 2 * int(v * scale / 2) + 1
    core = radius < cfg.focus
    # 背景の中の小さな明るい玉もピントが合って見えることがある。幅と広さのある物だけを被写体とみなす
    solid = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((odd(cfg.focus_px),) * 2, np.uint8))
    _, part, box, _ = cv2.connectedComponentsWithStats(solid)
    big = box[:, cv2.CC_STAT_AREA] > (cfg.body_px * scale) ** 2
    big[0] = False
    solid = big[part].astype(np.uint8)
    if not solid.any() or core.all():
        return (np.zeros(radius.shape, np.float32),) * 2
    Y = np.nan_to_num(_luma(img)).astype(np.float32)
    low = np.maximum(cv2.GaussianBlur(Y, (0, 0), max(6 * scale, 1.0)), 1e-4)
    u, step = _by_rows(lambda Y, low, radius: ((Y / low).astype(np.float32), np.clip(cfg.reach * radius, *cfg.reach_px) * scale), Y, low, radius)
    best, fine, turn, dark = (ops.search_lines or _search_lines)(u, step, scale, cfg)
    # 細さは線の中心でしか測れないので、中心の値を線の幅まで広げる
    best = np.minimum(best, cv2.dilate(fine, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(7),) * 2)))
    # 明るい線のすぐ両脇は暗い線に見える (逆も同じ)。すぐ隣にずっと強い逆の線があれば、弱い方は影とみなす
    k = 2 * int(np.ceil(1.4 * cfg.side[1] * scale)) + 1
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    light, deep = (cv2.dilate(a, around) for a in _by_rows(
        lambda dark, best: (np.where(dark, 0, best).astype(np.float32), np.where(dark, best, 0).astype(np.float32)), dark, best))

    def clear(best, dark, light, deep, grain, low):
        noise = 0.35 * grain / low
        return (_smoothstep(*cfg.contrast, best) * _smoothstep(*cfg.snr, best / np.maximum(noise, 1e-6)),
                np.where(dark, light, deep) > cfg.shade * best)

    line, shade = _by_rows(clear, best, dark, light, deep, _grain_sigma(Y), low)
    if balls is not None and len(balls):
        # 玉の縁とその外側に沿った弧を、線 1 本ごとに外す。髪が玉の縁と重なる所だけ途切れないように、画素ごとには外さない
        rim = _on_rims(turn, balls, cfg.turns)
        for tone in (dark, ~dark):
            on = (line > 0.3) & tone
            _, part = cv2.connectedComponents(on.astype(np.uint8))
            share = np.bincount(part[on & rim], minlength=part.max() + 1) / np.maximum(np.bincount(part[on], minlength=part.max() + 1), 1)
            line = np.where(tone & (share[part] > cfg.rim_share), 0, line)
    n = odd(5)
    link = cv2.dilate((line > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))) | core
    _, part = cv2.connectedComponents(link.astype(np.uint8))
    joined = np.bincount(part[solid > 0], minlength=part.max() + 1) > 0
    joined[0] = False
    line = line * joined[part]
    # 玉と玉のすき間も細い線に見えるが、短くて途切れている。被写体に触れない短い線は守らない
    for tone in (dark, ~dark):
        _, part, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(((line > 0.3) & tone).astype(np.uint8), np.ones((3, 3), np.uint8)))
        touch = np.bincount(part[cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0], minlength=len(box)) > 0
        size = np.hypot(box[:, cv2.CC_STAT_WIDTH], box[:, cv2.CC_STAT_HEIGHT])
        long = size[part] > cfg.length * radius * scale
        line = np.where(tone & (part > 0) & ~touch[part] & ~long, 0, line)
    far = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5) / scale

    def last(line, shade, far, radius):
        near = 1 - _smoothstep(*cfg.near, far / np.maximum(radius, cfg.focus))
        line = (line * near * _smoothstep(2.0, 6.0, radius)).astype(np.float32)
        return np.where(shade, 0, line).astype(np.float32), line

    return tuple(_by_rows(last, line, shade, far, radius))


def _behind(img, line, scale):
    """線をまわりの色で埋めた画像。"""
    n = 2 * int(2.5 * scale) + 1
    grown = cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    grown = np.clip(cv2.GaussianBlur(grown, (0, 0), max(scale, 0.6)), 0, 1)
    w = (1 - grown) ** 2 + 1e-4
    lit = _by_rows(lambda img, w: img * w[..., None], img, w)
    fill, done = np.zeros_like(img), np.zeros_like(line)

    def add(fill, done, den, blur):
        share = np.minimum(den / 0.3, 1) * (1 - done)
        fill += (share / den)[..., None] * blur
        done += share

    for sigma in (3 * scale, 8 * scale, 20 * scale):
        den = cv2.GaussianBlur(w, (0, 0), sigma)
        _by_rows(add, fill, done, den, cv2.GaussianBlur(lit, (0, 0), sigma))
    return _by_rows(lambda img, grown, fill, done: (img + grown[..., None] * (fill + (1 - done)[..., None] * img - img)).astype(np.float32),
                    img, grown, fill, done)


def soften_behind_lines(img, radius, amount, scale=1.0, balls=None, config=LINES, ops=CPU, **kw):
    """細い線を守って soften_bokeh をかける。入力は変えずに新しい画像を返す。balls は x, y, r [img の px]。ほかは soften_bokeh と同じ。"""
    return behind_lines(img, radius, lambda back, radius: soften_bokeh(back, radius, amount, scale=scale, ops=ops, **kw), scale, balls, config, ops)


def behind_lines(img, radius, effect, scale=1.0, balls=None, config=LINES, ops=CPU):
    """細い線を取り分け、背景だけに effect(画像, ボケ半径) をかけてから、線を戻す。入力は変えずに新しい画像を返す。"""
    line, every = line_mask(img, radius, scale, balls, config, ops)
    if not line.any():
        return effect(img, radius)
    # 髪の束では、線の間もピントが合っている
    full = cv2.GaussianBlur(every, (0, 0), config.dense_px * scale)
    k = 2 * int(config.gap_px * scale / 2) + 1
    shut = cv2.morphologyEx(((radius < config.focus) | (line > 0.3)).astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # 離れた細い髪どうしの間は背景なので、幅のある所だけにする
    k = 2 * int(config.focus_px * scale / 2) + 1
    shut = cv2.morphologyEx(shut, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    shut = cv2.GaussianBlur((shut > 0).astype(np.float32), (0, 0), max(scale, 0.6)) * _smoothstep(0.02, 0.1, full)      # 線のある所だけ
    radius = _by_rows(lambda radius, full, shut: (radius * (1 - np.maximum(_smoothstep(*config.dense, full), np.clip(2 * shut - 1, 0, 1)))).astype(np.float32),
                      radius, full, shut)
    rgb = _by_rows(lambda a: np.nan_to_num(a).astype(np.float32), img[..., :3])
    back = _behind(rgb, line, scale)
    soft = effect(back, radius)[..., :3]
    # 差を足すだけだと、背景が髪と同じ明るさになった所で髪が消える。はっきりした線は、元の色のまま上に重ねる
    diff = _by_rows(lambda rgb, back: np.abs(rgb - back).max(2), rgb, back)
    n = 2 * int(2.5 * scale) + 1
    peak = cv2.dilate(diff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    out = img.copy()

    def lay(out, soft, rgb, back, diff, peak):
        held = np.clip(soft + (rgb - back), np.minimum(rgb, soft), np.maximum(rgb, soft))
        cover = diff / np.maximum(peak, 1e-6) * _smoothstep(*config.opaque, peak / np.maximum(back.max(2), 1e-4))
        held += cover[..., None] * (rgb - held)
        out[..., :3] = np.where(back == rgb, soft, held)      # 線の無い所は足し引きせず、丸め誤差も出さない

    _by_rows(lay, out, soft, rgb, back, diff, peak)
    return out
