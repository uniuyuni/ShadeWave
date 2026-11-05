"""紙プリント (PaperPrintEffect) の試作コード。docs/painted-look-design.md の「C. 紙プリント・スキャン」の参照用。

試作 (2026-11-05、段階 0) で紙の値と見え方を決めたもの。表示基準の線形 sRGB (0..1) で書いてあり、
製品の HDR・肩の往復・座標固定・タイルとミップマップは考えていない。

使い方 (pixi 環境):
    pixi run python docs/paper-print-prototype.py 入力画像 出力画像 紙の名前 [Light 0..100] [長辺 cm]


紙 8 種 + 黒い紙の白下地印刷。透明インク (白系・クリーム・クラフト) は p = W ⊙ (b + (1-b) d)、
黒い紙は白インクの下地を敷いてから透明インク。紙の凹凸は mm 単位で決め、出力の画素に合わせて
細かすぎる成分は弱める (製品ではタイル + ミップマップ)。
"""
import numpy as np, cv2

def lab_to_lin(L, a, b):
    lab = np.array([[[L, a, b]]], np.float32)
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0, 0]          # sRGB (ガンマ込み)
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4).astype(np.float32)

def lin_L(y):
    y = np.asarray(y, np.float64)
    return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# W: 紙の色 (線形の反射率)、dmax: 透明インクの最大濃度、bleed: インクの滲み (µm)、
# tex: 凹凸の種類、slope: Light 100 での凹凸の傾きの大きさ、tooth: 紙の歯、mottle: 紙の色のむら。
# tooth・mottle・slope は知覚の目標 (calibrate.py: 40cm・中間灰色で、コントラスト感度から求めた見え方の境目の何倍か) に合わせた値
PAPERS = {
    'Glossy':     dict(W=lab_to_lin(96.5, 0.0, -2.0), dmax=2.5, bleed=15, tex='fine', slope=0.0019, tooth=0.0),
    'Luster':     dict(W=lab_to_lin(96.0, 0.0, -1.5), dmax=2.3, bleed=20, tex='pearl', slope=0.0027, tooth=0.0009),
    'Matte':      dict(W=lab_to_lin(95.5, 0.0, 1.5), dmax=1.7, bleed=50, tex='fine', slope=0.0064, tooth=0.0012),
    'Cotton Rag': dict(W=lab_to_lin(95.0, 0.3, 3.0), dmax=1.65, bleed=60, tex='fiber', slope=0.0057, tooth=0.002, mottle=0.0005),
    'Watercolor': dict(W=lab_to_lin(95.0, 0.3, 3.5), dmax=1.45, bleed=80, tex='coldpress', slope=0.0075, tooth=0.0025),
    'Canvas':     dict(W=lab_to_lin(94.0, 0.5, 4.0), dmax=1.8, bleed=50, tex='weave', slope=0.0115, tooth=0.0051),
    'Cream':      dict(W=lab_to_lin(93.0, 1.0, 10.0), dmax=1.6, bleed=50, tex='fine', slope=0.0065, tooth=0.0012),
    'Kraft':      dict(W=lab_to_lin(68.0, 7.0, 25.0), dmax=1.3, bleed=120, tex='fiber_coarse', slope=0.0062, tooth=0.0024, mottle=0.0018),
    # 黒い紙に白インクの下地 + カラー (UV プリンタ)。下地は暗い所ほど薄く、輪郭の内側へ少し縮める
    'Black (UV white base)': dict(W=lab_to_lin(22.0, 0.0, 0.0), base=lab_to_lin(92.0, 0.0, 0.0), dmax=2.0,
                                  underbase=True, bleed=30, tex='fine', slope=0.0033, tooth=0.0),
}

def band_noise(h, w, scale_px, rng):
    """大きさ scale_px (ぼかしの σ) のノイズ。画素より細かい成分は平均されて弱まる (ミップマップの代わり)。"""
    if scale_px < 0.35:
        return np.zeros((h, w), np.float32)
    # 帯域を限ったノイズ (ぼかし 2 段の差): 紙の模様には決まった大きさがあり、それよりずっと大きなむらは無い。
    # ぼかしただけのノイズは大きなむらも含み、縮小表示でも模様が残ってしまう
    r = rng.standard_normal((h, w)).astype(np.float32)
    s1 = max(scale_px, 0.5)
    n = cv2.GaussianBlur(r, (0, 0), s1) - cv2.GaussianBlur(r, (0, 0), s1 * 3.0)
    n /= n.std() + 1e-6
    return n * min(1.0, (scale_px / 0.8) ** 2)

def aniso_noise(h, w, len_px, wid_px, angle, rng):
    big = int(max(h, w) * 1.5)
    n = rng.standard_normal((big, big)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=max(len_px, 0.5), sigmaY=max(wid_px, 0.5)) \
        - cv2.GaussianBlur(n, (0, 0), sigmaX=max(len_px, 0.5) * 3.0, sigmaY=max(wid_px, 0.5) * 3.0)
    M = cv2.getRotationMatrix2D((big / 2, big / 2), angle, 1.0)
    n = cv2.warpAffine(n, M, (big, big))[(big - h) // 2:(big - h) // 2 + h, (big - w) // 2:(big - w) // 2 + w]
    n /= n.std() + 1e-6
    return n * min(1.0, (wid_px / 0.8) ** 2)

def height_map(kind, h, w, mm_per_px, seed=7):
    """紙の凹凸 (標準偏差 1 にそろえる)。大きさは mm で決める。"""
    rng = np.random.default_rng(seed)
    px = lambda mm: mm / mm_per_px
    if kind == 'fine':
        hm = band_noise(h, w, px(0.04), rng) + 0.5 * band_noise(h, w, px(0.15), rng)
    elif kind == 'pearl':           # 梨地 (オレンジピール)
        hm = band_noise(h, w, px(0.12), rng) + 0.3 * band_noise(h, w, px(0.04), rng)
    elif kind in ('fiber', 'fiber_coarse'):
        k = 1.0 if kind == 'fiber' else 2.0
        hm = 0.6 * band_noise(h, w, px(0.10 * k), rng)
        for ang in rng.uniform(0, 180, 10):        # 短い繊維がいろいろな向きに (決まった向きの線にしない)
            hm += 0.15 * aniso_noise(h, w, px(0.3 * k), px(0.02 * k), float(ang), rng)
    elif kind == 'coldpress':       # 水彩紙 (中目): 丸い大きなこぶ
        n = band_noise(h, w, px(0.25), rng) + 0.5 * band_noise(h, w, px(0.6), rng) + 0.25 * band_noise(h, w, px(0.08), rng)
        hm = np.sign(n) * np.abs(n) ** 0.7
    elif kind == 'weave':           # キャンバスの平織り (糸 1 本 0.45mm)
        P = px(0.9)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        jx = band_noise(h, w, px(1.5), rng) * px(0.08); jy = band_noise(h, w, px(1.5), rng) * px(0.08)
        hm = np.sin(2 * np.pi * (xx + jx) / P) * np.sin(2 * np.pi * (yy + jy) / P) + 0.25 * band_noise(h, w, px(0.06), rng)
        if P < 2.0:
            hm *= (P / 2.0) ** 2
    elif kind == 'tooth':           # パステル紙 (ミ・タント) の目
        n = band_noise(h, w, px(0.10), rng) + 0.4 * band_noise(h, w, px(0.3), rng)
        hm = np.sign(n) * np.abs(n) ** 0.6
    else:
        hm = np.zeros((h, w), np.float32)
    return (hm / (hm.std() + 1e-6)).astype(np.float32)

def smooth01(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def print_on_paper(d, name, light=0.0, print_cm=30.0, dust=0.0, mm_per_px=None, seed=7):
    """d: 表示基準の線形 sRGB (0..1)。戻り値は紙の反射率 (線形)。"""
    P = PAPERS[name]
    h, w = d.shape[:2]
    if mm_per_px is None:
        mm_per_px = print_cm * 10.0 / max(h, w)
    d = np.clip(d, 0, 1).astype(np.float32)
    # ② インクの滲み
    sig = P['bleed'] / 1000.0 / mm_per_px
    if sig >= 0.3:
        d = cv2.GaussianBlur(d, (0, 0), sig)
    hm = height_map(P['tex'], h, w, mm_per_px, seed)
    if P.get('mottle'):
        Wm = P['W'] * (1 + P['mottle'] * hm[..., None])
    else:
        Wm = P['W']
    if P.get('opaque'):
        # 不透明な画材: 明るい所ほど画材を厚く。画材は紙の凸部に乗り、谷に紙の黒が残る (中間の量ほど目立つ)
        a = d.copy()
        a = np.clip(a + P['tooth'] * 0.5 * hm[..., None] * 4 * a * (1 - a), 0, 1)
        p = P['W'] * (1 - a) + P['pigment'] * a
    elif P.get('underbase'):
        # 白インクの下地: 量は明るさに比例 (暗い所ほど薄い)、輪郭の内側へ少し縮める (choke)
        Y = (d * LUMA).sum(axis=2)
        base = cv2.erode(np.clip(Y ** 0.5 * 1.2, 0, 1), np.ones((3, 3), np.uint8))
        base = cv2.GaussianBlur(base, (0, 0), 0.7)
        sub = P['W'] * (1 - base[..., None]) + P['base'] * base[..., None]
        b = 10 ** (-P['dmax'])
        p = sub * (b + (1 - b) * d) + 0.008
    else:
        # ④ 紙の歯: 凸部でインクが乗りにくい
        c = 1 - d
        c = np.clip(c * (1 - P['tooth'] * np.clip(0.7 * hm, -1, 1)[..., None]), 0, 1)   # 平均は変えない (濃度の実測値を保つ)
        d2 = 1 - c
        # ③ 紙のレンジ
        bt = 10 ** (-P['dmax'])
        m = P['tooth'] * float(np.clip(0.7 * hm, 0, 1).mean())     # 黒で凸部から減るインクの平均
        b = max((bt - m) / (1 - m), 1e-4)
        p = Wm * (b + (1 - b) * d2)
    # ⑤ 照明: 仰角 = 90° - 80°·L、左上から
    el = np.radians(90 - 80 * light); az = np.radians(135)
    l = np.array([-np.cos(el) * np.cos(np.pi / 4), -np.cos(el) * np.sin(np.pi / 4), np.sin(el)])
    gy, gx = np.gradient(hm)
    # 傾きの大きさは紙ごとの slope (Light 100 で効く大きさの目安) に合わせる
    sx, sy = gx * P['slope'] / (np.std(gx) + 1e-6) * 0.7, gy * P['slope'] / (np.std(gy) + 1e-6) * 0.7
    n = np.dstack([-sx, -sy, np.ones_like(sx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    shade = (n @ l) / l[2]
    shade = np.clip(shade, 0.3, 1.7)
    p = p * shade[..., None]
    # ⑥ 取り込み: 照明ムラ (光源側が明るい) とフレア
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xx / w) + (yy / h)) / 2                                     # 左上 0 → 右下 1
    p = p * (1 - 0.06 * light * t)[..., None]
    flare = 0.01 + 0.03 * light
    sm = cv2.resize(p, (64, max(1, int(64 * h / w))), interpolation=cv2.INTER_AREA)   # 大きなぼかしは縮小してから
    sm = cv2.GaussianBlur(sm, (0, 0), 64 / 8)
    p = p + flare * cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    if dust > 0:
        rng = np.random.default_rng(99)
        dm = np.zeros((h, w), np.float32)
        nspeck = int(dust * 0.0006 * h * w / 100)
        for _ in range(nspeck):
            x, y = rng.integers(0, w), rng.integers(0, h)
            r = max(0.6, rng.exponential(0.06) / mm_per_px)
            cv2.circle(dm, (int(x), int(y)), int(round(r)), float(rng.uniform(0.4, 1.0)), -1, cv2.LINE_AA)
        for _ in range(nspeck // 6):
            x, y = rng.integers(0, w), rng.integers(0, h)
            L = rng.uniform(0.5, 3.0) / mm_per_px; ang = rng.uniform(0, np.pi)
            pts = np.array([[x + np.cos(ang) * L * t_, y + np.sin(ang) * L * t_ + np.sin(t_ * 6) * 2] for t_ in np.linspace(-.5, .5, 12)], np.int32)
            cv2.polylines(dm, [pts], False, float(rng.uniform(0.4, 0.9)), 1, cv2.LINE_AA)
        p = p * (1 - 0.55 * dm[..., None])
    return np.clip(p, 0, 1)

def to_srgb8(lin):
    v = np.where(lin <= .0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - .055)
    return (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)

# 知覚での見え方の尺度 (紙の模様の強さを合わせるのに使った)。
# Barten (1999) のコントラスト感度で、模様が「見えるか見えないかの境目」の何倍かを測る。
# 評価距離 40cm (ISO/IEC 13660)、紙の白の輝度 140 cd/m² (500 lx 程度の室内)。
def barten_csf(u, L=140.0, X0=10.0):
    """Barten (1999) のコントラスト感度。u: cycles/degree、L: 輝度 cd/m²、X0: 見ている面の大きさ (度)。"""
    u = np.asarray(u, np.float64)
    k, T, Xmax, Nmax, eta, p, phi0, u0 = 3.0, 0.1, 12.0, 15.0, 0.03, 1.2e6, 3e-8, 7.0
    sigma0, Cab = 0.5 / 60.0, 0.08 / 60.0                      # 度、度/mm
    d = 5.0 - 3.0 * np.tanh(0.4 * np.log10(L * X0 ** 2 / 40.0 ** 2))   # 瞳孔の径 mm
    sigma = np.sqrt(sigma0 ** 2 + (Cab * d) ** 2)
    E = np.pi * d ** 2 / 4.0 * L * (1 - (d / 9.7) ** 2 + (d / 12.4) ** 4)   # 網膜照度 Td
    Mopt = np.exp(-2 * np.pi ** 2 * sigma ** 2 * u ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = (2.0 / T) * (1 / X0 ** 2 + 1 / Xmax ** 2 + u ** 2 / Nmax ** 2) * \
                (1 / (eta * p * E) + phi0 / (1 - np.exp(-(u / u0) ** 2)))
        S = Mopt / k / np.sqrt(denom)
    return np.nan_to_num(S)


def visibility(Y, mm_per_px, view_mm=400.0, L_white=140.0):
    """Y: 線形の反射率の画像 (平らな面の一部)。模様の見えやすさ (閾値の何倍か) を返す。"""
    Y = np.asarray(Y, np.float64)
    m = Y.mean()
    c = Y / m - 1.0
    c = c - c.mean()
    h, w = c.shape
    fy = np.fft.fftfreq(h, d=mm_per_px)                      # cycles/mm
    fx = np.fft.fftfreq(w, d=mm_per_px)
    f = np.hypot(*np.meshgrid(fx, fy))
    deg_per_mm = np.degrees(np.arctan(1.0 / view_mm))
    u = f / deg_per_mm                                        # cycles/degree
    size_deg = max(h, w) * mm_per_px * deg_per_mm
    S = barten_csf(u, L=L_white * m, X0=max(size_deg, 2.0))
    cf = np.real(np.fft.ifft2(np.fft.fft2(c) * S))
    return float(np.sqrt(2.0) * cf.std())



# 目標 (正面光, 斜光): 40cm・中間灰色 (反射率 18%) で、見え方の境目の何倍か。
# 紙ごとの値は公表された知覚の実測が見つからなかったので、見え方の分類 (見えない / 近づくと見える / はっきり見える) から決めた。
VISIBILITY_TARGET = {
    'Glossy': (0.3, 0.7), 'Luster': (1.0, 3.0), 'Matte': (0.7, 2.5), 'Cotton Rag': (2.0, 6.0),
    'Watercolor': (4.0, 15.0), 'Canvas': (4.0, 12.0), 'Cream': (0.7, 2.5), 'Kraft': (3.0, 6.0),
    'Black (UV white base)': (0.3, 1.0),
}


if __name__ == "__main__":
    import sys
    src = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lin = np.where(src <= .04045, src / 12.92, ((src + .055) / 1.055) ** 2.4).astype(np.float32)
    light = float(sys.argv[4]) / 100.0 if len(sys.argv) > 4 else 0.0
    cm = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
    out = print_on_paper(lin, sys.argv[3], light, print_cm=cm)
    cv2.imwrite(sys.argv[2], cv2.cvtColor(to_srgb8(out), cv2.COLOR_RGB2BGR))
