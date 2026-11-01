"""水彩画調・強め (Watercolor) の試作コード。docs/painted-look-design.md の「W. 水彩画調」の参照用。

Winslow Homer『The Blue Boat』(1892) の方向: ぼかさずに情報を捨てる。平らな色の面 + 硬く揺れる縁 + 紙の白、
縁に溜まる顔料と紙の粒、2 層の重ね塗り、長い線と細部は後から小筆で描き足す、水面は横の筆跡とかすれ。
試作 (2026-11-01、scratchpad の wc20〜wc27) の最終形を 1 つにまとめたもの。

製品のコードではない。表示用 sRGB (0..1) で書いてあり、HDR・元画像座標へのノイズ固定・ズーム一致・速度は考えていない。
ノイズは画像ごとの乱数 (seed 固定) で、大きさは長辺 600 を 1 単位とする s 倍で決めている。

使い方 (pixi 環境、リポジトリのルートで):
    pixi run python docs/watercolor-prototype.py 入力画像 出力画像 [深度.npy] [水面マスク.png] [描き足し量 0..1.5]
深度は Depth Pro の正規化 (近=1 / 遠=0)。無ければ空の判定と遠景の面の塗り分けをしない。
水面マスクは白 = 水面の画像 (試作では手で囲んだ)。無ければ水面の筆跡を入れない。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cores.color_harmony as CH  # noqa: E402
import cores.painterly as PP  # noqa: E402

P2S = np.linalg.inv(CH._SRGB_TO_PROPHOTO).astype(np.float32)
PAPER = np.array([0.975, 0.965, 0.94], np.float32)

def smooth01(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def noise(h, w, sigma, seed):
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6)


def density(c, d):
    """顔料の濃さ d で色を変える (Bousseau: d>1 で濃く、d<1 で薄く。白い紙は白のまま)。"""
    d = d[..., None]
    return np.clip(c * (1 - (1 - c) * (d - 1)), 0, 1)


def to_pp(v):
    lin = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    return (lin @ CH._SRGB_TO_PROPHOTO.T).astype(np.float32)


def to_disp(img):
    v = img @ P2S.T
    return np.clip(np.where(v <= .0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 0), 1 / 2.4) - .055), 0, 1).astype(np.float32)


def specks_off(ab, s):
    k = max(3, int(round(2.5 * s)) | 1)
    med = cv2.medianBlur((ab * 255).astype(np.uint8), k).astype(np.float32) / 255
    lap = np.abs(ab - cv2.GaussianBlur(ab, (0, 0), 1.2 * s)).max(axis=2, keepdims=True)
    m = smooth01((lap - 0.05) / 0.08); return ab * (1 - m) + med * m


def far_map(depth, h, w, s, near=0.5, far=0.03):
    """深度 (近=1 / 遠=0、逆数の正規化) から、遠いほど 1 になる地図。距離 ∝ 1/d の対数で段々に。"""
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    z = np.log(1.0 / np.maximum(d, 1e-3))
    f = smooth01((z - np.log(1 / near)) / (np.log(1 / far) - np.log(1 / near)))
    return cv2.GaussianBlur(f.astype(np.float32), (0, 0), 2 * s)


def flat_shapes(disp, sr, sp, abstraction=100):
    h, w = disp.shape[:2]
    s = max(h, w) / 600.0
    whole = (w / 2, h / 2, 10 * max(h, w))
    ab = specks_off(to_disp(PP.render_painterly(to_pp(disp), abstraction, 0, 66, focus_px=whole)), s)
    sc = 960 / max(h, w)
    small = cv2.resize((ab * 255).astype(np.uint8), (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    flat = cv2.pyrMeanShiftFiltering(small, sp, sr, maxLevel=1)
    return cv2.resize(flat, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def warp_v(img, s, seed, calm, amp=0.9, sigma=12.0):
    """warp と同じ揺らぎ。ただし calm (0..1) の所は揺らさない。"""
    h, w = img.shape[:2]
    a = (1 - calm)
    dx = (noise(h, w, sigma * s, seed) * amp * s + noise(h, w, 1.2 * s, seed + 2) * 0.7 * s) * a
    dy = (noise(h, w, sigma * s, seed + 1) * amp * s + noise(h, w, 1.2 * s, seed + 3) * 0.7 * s) * a
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def paint_shapes2(flat, s, seed, white, chroma, calm, water=None):
    h, w = flat.shape[:2]
    f = warp_v(flat, s, seed, calm)
    if water is not None:
        # 水面: 色を横に引き伸ばす (映り込みが横の筆跡になる)
        hb = cv2.blur(f, (int(30 * s) | 1, 1))
        f = f * (1 - 0.7 * water[..., None]) + hb * 0.7 * water[..., None]
    f = cv2.medianBlur((f * 255).astype(np.uint8), max(3, int(1.5 * s) | 1)).astype(np.float32) / 255
    soft = cv2.GaussianBlur(f, (0, 0), 2.5 * s)
    lost = smooth01((noise(h, w, 10 * s, seed + 7) - 0.3) / 0.6) * 0.8 * (1 - calm)
    f = f * (1 - lost[..., None]) + soft * lost[..., None]
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab); L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    pw = smooth01((L - white) / 5)
    out = cv2.cvtColor(np.dstack([L, A * chroma, B * chroma]).astype(np.float32), cv2.COLOR_Lab2RGB)
    return out * (1 - pw[..., None]) + PAPER * pw[..., None]


def pigment2(out, s, seed, sky, rim=0.6, gran=0.12, wash=0.05):
    """pigment と同じ。ただし面の中のゆるい濃淡を半分にし、空では粒と濃淡をさらに抑える (広い平らな面のマダラ対策)。
    暗い色ほど粒が強くなるのも上限を設ける (濃い青空がざらつきすぎない)。"""
    h, w = out.shape[:2]
    L = cv2.cvtColor(out, cv2.COLOR_RGB2Lab)[..., 0]
    bl = cv2.GaussianBlur(L, (0, 0), 2.0 * s)
    edge_dark = np.clip((bl - L) / 8.0, 0, 1)
    g = noise(h, w, 0.7 * s, seed + 20) * 0.6 + noise(h, w, 2.0 * s, seed + 21) * 0.4
    dark = np.minimum(1 - L / 100.0, 0.45)
    calm = 1 - 0.7 * sky
    d = 1 + rim * edge_dark + gran * g * dark * (1 - 0.5 * sky) + wash * calm * noise(h, w, 30 * s, seed + 22)
    return density(out, d)


def line_maps(disp, s):
    """細い線 (暗い線 / 明るい線) と、まっすぐな縁の強さ。元の写真から求める。"""
    L = cv2.cvtColor(disp.astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * s) | 1,) * 2)
    dark = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)       # 周りより暗い細い線 (マスト・索具)
    bright = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, k)       # 周りより明るい細い線 (白い手すり)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2 * s); jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2 * s); jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2 * s)
    tr = jxx + jyy; coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-3)
    strong = np.clip(np.sqrt(tr) / 25.0, 0, 1)
    straight = np.clip((coh - 0.5) / 0.3, 0, 1) * strong     # まっすぐで強い縁 (ビルの輪郭・水平線)
    dl = long_lines(np.clip((dark - 10) / 14, 0, 1) * np.clip(coh * 1.5, 0, 1), s)
    bl = long_lines(np.clip((bright - 10) / 14, 0, 1) * np.clip(coh * 1.5, 0, 1), s)
    return dl, bl, straight


def long_lines(m, s, length=14.0, angles=24):
    """長くまっすぐな線だけ残す (窓の格子・石畳の目地のような短い線は捨てる)。
    いろいろな向きの細長い構造要素で opening し、その最大を取る。半分の解像度で計算する。"""
    h, w = m.shape
    sm = cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    n = max(5, int(length * s / 2) | 1)
    smd = cv2.dilate(sm, np.ones((3, 3), np.uint8))       # 角度のずれで細い線が切れないよう太らせる
    best = np.zeros_like(sm)
    for i in range(angles):
        th = np.pi * i / angles
        k = np.zeros((n, n), np.uint8); c = n // 2
        dx, dy = np.cos(th) * c, np.sin(th) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        best = np.maximum(best, cv2.morphologyEx(smd, cv2.MORPH_OPEN, k))
    best = cv2.resize(best, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.minimum(m, cv2.dilate(best, np.ones((3, 3), np.uint8)))


def handdraw(alpha, color, s, seed, bow=0.9, tremor=0.3, breaks=0.06, press_scale=8.0):
    """写真の線を手で引いた線にする (wc26 と同じ。途切れを減らし、筆圧のむらの大きさを選べるように)。"""
    h, w = alpha.shape
    dx = noise(h, w, 25 * s, seed) * bow * s + noise(h, w, 6 * s, seed + 2) * tremor * s
    dy = noise(h, w, 25 * s, seed + 1) * bow * s + noise(h, w, 6 * s, seed + 3) * tremor * s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx + dx, yy + dy
    a = cv2.remap(alpha.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    c = None if color is None else cv2.remap(color.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    press = noise(h, w, press_scale * s, seed + 4)
    fat = cv2.dilate(a, np.ones((3, 3), np.uint8))
    a = np.where(press > 0.6, fat, np.where(press < -0.6, a * 0.75, a))
    if breaks > 0:
        gap = smooth01((noise(h, w, 7 * s, seed + 5) - (1.9 - 4 * breaks)) / 0.25)
        a = a * (1 - gap)
    return a, c


def add_details(out, disp, s, seed, sky, amount, hand=False, rel=False):
    """塗りの後で小筆で描き足す細部: 窓・人・手すり・索具・小さな影など、周りより暗い小さな形を
    下の塗りと同じ色味のまま濃くして、縁のくっきりした筆跡で置く。明るい小さな形は紙の白で抜く。
    写真の細部をそのまま戻すのではなく、しきい値で「描いた / 描かない」を決めて筆跡にする。空には描かない。"""
    h, w = out.shape[:2]
    L = cv2.cvtColor(disp.astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0]
    ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(2 * s) | 1),) * 2)
    km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(5 * s) | 1,) * 2)
    # rel: 明るい地 (白い船体・明るいビル) では細部のコントラストが小さいので、しきい値を下げて拾う
    t0 = 5 - 2.5 * smooth01((cv2.GaussianBlur(L, (0, 0), 4 * s) - 60) / 25) if rel else 5
    dk = np.maximum(np.clip((cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, ks) - t0) / 10, 0, 1),
                    0.8 * np.clip((cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, km) - 8) / 14, 0, 1))
    br = np.clip((cv2.morphologyEx(L, cv2.MORPH_TOPHAT, ks) - 8) / 12, 0, 1)
    dk = cv2.medianBlur((dk * 255).astype(np.uint8), 3).astype(np.float32) / 255     # 1 画素の粒は捨てる
    br = cv2.medianBlur((br * 255).astype(np.uint8), 3).astype(np.float32) / 255
    # 「描く / 描かない」を決めて縁をくっきり (筆で置いた形)。しきい値は amount で下げる (多いほどたくさん描く)
    th = 0.70 - 0.45 * min(amount, 1.5) / 1.5
    keep = smooth01((noise(h, w, 1.5 * s, seed + 60) + 0.9) / 0.6)                   # 描き手が省く筆 (2 割ほど、筆 1 本ずつの大きさ)
    # 細長い線 (ロープ・手すり) は点線にしない: 向きのそろった所では省かない
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2 * s); jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2 * s); jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2 * s)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-3)
    keep = np.maximum(keep, smooth01((coh - 0.55) / 0.2))
    a_dk = smooth01((dk - th) / 0.15) * keep * (1 - sky)
    # 明るい細部は暗い地の上だけ (暗い船体の窓など)。明るい地の上の明るい点 (索具の隙間の空) は抜かない
    local = cv2.GaussianBlur(L, (0, 0), 4 * s)
    # 葉の茂り (緑) の中の明るい点は抜かない (雪のような白い粒になる)
    green = smooth01((-cv2.cvtColor(disp.astype(np.float32), cv2.COLOR_RGB2Lab)[..., 1] - 3) / 6)
    a_br = smooth01((br - th - 0.1) / 0.15) * keep * (1 - sky) * 0.7 * smooth01((55 - local) / 15) * (1 - green)
    # 色: 下の塗りの色を濃くしたもの (同じ色味で一段暗く) と元の色の中間
    src = cv2.GaussianBlur(disp.astype(np.float32), (0, 0), 0.5 * s)
    col = 0.5 * density(out, np.full((h, w), 1.7, np.float32)) + 0.5 * density(src, np.full((h, w), 1.2, np.float32))
    if hand:
        a_dk, col = handdraw(a_dk, col, s, seed + 90, bow=0.5, tremor=0.3, breaks=0.0, press_scale=2.0)
        a_br, _ = handdraw(a_br, None, s, seed + 95, bow=0.5, tremor=0.3, breaks=0.0, press_scale=2.0)
    a = np.clip(a_dk * min(amount, 1.0) * 1.0, 0, 1)[..., None]
    out = out * (1 - a) + col * a
    b = np.clip(a_br * min(amount, 1.0), 0, 1)[..., None]
    return out * (1 - b) + PAPER * b


def hstreak(h, w, s, seed, length=25.0):
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), sigmaX=length * s, sigmaY=0.8 * s)
    return n / (n.std() + 1e-6)


def watercolor(disp, depth=None, water=None, detail=1.0, sr=28, sp=14, white=88, chroma=1.15, seed=60):
    """disp: 表示用 sRGB (0..1)。depth: 近=1 / 遠=0 (任意の解像度) か None。water: 0..1 の水面の地図か None。
    detail: 小筆の描き足しの量 (0.5 控えめ / 1.0 / 1.5 たくさん)。"""
    h, w = disp.shape[:2]
    s = max(h, w) / 600.0
    flat = flat_shapes(disp, sr, sp)
    sky = np.zeros((h, w), np.float32)
    if depth is not None:
        # 遠景の建物は面 (日の当たる側面 / 影の側面) で塗り分ける: 抽象化を弱め、色の差の小さい面も分ける。
        # 空は除く。遠いほど (far) この細かい面を使う
        fine = flat_shapes(disp, 12, 10, abstraction=45)
        dd = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        fm = far_map(depth, h, w, s) * smooth01((dd - 0.02) / 0.015)
        fm = cv2.GaussianBlur(fm.astype(np.float32), (0, 0), 3 * s)[..., None]
        flat = flat * (1 - fm) + fine * fm
        # 空 = 深度がほぼ 0 の所。粒・ムラを抑え、描き足しをしない
        sky = cv2.GaussianBlur(smooth01((0.03 - dd) / 0.02).astype(np.float32), (0, 0), 3 * s)
    # 長い線とまっすぐな縁の所は、面の縁を揺らさない
    dl, bl, straight = line_maps(disp, s)
    lines = np.maximum(dl, bl)
    calm = np.clip(cv2.dilate(np.maximum(lines, straight), np.ones((int(3 * s) | 1,) * 2, np.uint8)), 0, 1)
    calm = cv2.GaussianBlur(calm, (0, 0), 1.5 * s)
    wm = None if water is None else cv2.resize(water.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    # 2 層の重ね塗り: 薄い下塗り (別の揺らぎ) の上に、濃い分だけを上塗りする
    lift = lambda c: 1 - (1 - c) * 0.5  # noqa: E731
    T = paint_shapes2(flat, s, seed, white, chroma, calm, wm)
    T2 = paint_shapes2(flat, s, seed + 100, white, chroma, calm, wm)
    T = lift(T2) * np.clip(T / np.maximum(lift(T), 1e-3), 0, 1.0)
    out = pigment2(T, s, seed, sky)
    # 長い線を手描きの筆で描き戻す: 暗い線は元の色を少し濃くして、明るい線は紙の白で残す
    src = cv2.GaussianBlur(disp.astype(np.float32), (0, 0), 0.6 * s)
    src_lab = cv2.cvtColor(src, cv2.COLOR_RGB2Lab)
    src_lab[..., 1:] *= chroma
    line_col = density(cv2.cvtColor(src_lab, cv2.COLOR_Lab2RGB), np.full((h, w), 1.25, np.float32))
    wob = 0.75 + 0.25 * smooth01((noise(h, w, 6 * s, seed + 30) + 1) / 2)          # 筆圧のむら
    ad = np.clip(dl * 1.3, 0, 1); ab_ = np.clip(bl * 1.3, 0, 1)
    ad, line_col = handdraw(ad, line_col, s, seed + 70)
    ab_, _ = handdraw(ab_, None, s, seed + 80)
    ad = (ad * wob)[..., None]; ab_ = (ab_ * wob)[..., None]
    out = out * (1 - ad) + line_col * ad
    out = out * (1 - ab_ * 0.8) + PAPER * ab_ * 0.8
    if detail > 0:
        out = add_details(out, disp, s, seed, sky, detail, hand=True, rel=True)
    if wm is not None:
        # 水面: 横の筆跡の濃淡と、かすれ筆 (まばらな横の帯の中で、紙の凹凸の山だけ白く残る)
        n1 = hstreak(h, w, s, seed + 40); n2 = hstreak(h, w, s, seed + 41, 12.0)
        n = 0.7 * n1 + 0.3 * n2
        out = density(out, 1 + wm * (0.18 * n + 0.25 * smooth01((-n - 0.8) / 0.6)))
        band = hstreak(h, w, s, seed + 42, 40.0) * 0.6 + hstreak(h, w, s, seed + 43, 15.0) * 0.4
        band = smooth01((band - 1.2) / 0.4)
        grain = noise(h, w, 0.8 * s, seed + 44) * 0.7 + noise(h, w, 2.5 * s, seed + 45) * 0.3
        gap = (band * smooth01((grain - 0.1) / 0.5) * 0.75 * wm)[..., None]
        out = out * (1 - gap) + PAPER * gap
    return np.clip(out * np.array([0.98, 0.97, 0.945], np.float32), 0, 1)


if __name__ == "__main__":
    src = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    depth = np.load(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    water = None
    if len(sys.argv) > 4 and sys.argv[4] != "-":
        water = cv2.imread(sys.argv[4], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    detail = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    out = watercolor(src, depth, water, detail)
    cv2.imwrite(sys.argv[2], cv2.cvtColor((out * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
