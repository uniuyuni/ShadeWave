"""倍率色収差の新しい推定 (LCA2) の参照実装 (Python)。

設計書 docs/chroma-correction-v2-design.md §2。製品ではまだ使わない。libraw_enhanced (C++) に同じ推定を作るときの
手本と、結果の照合 (同じ入力で同じずれになるか) に使う。

流れ:
  1. estimate_cells: 画像を一定の大きさのセルに分け、セルごとに R (B) が G に対してどれだけずれているかを測る。
     比べるのは各チャネルの「log の勾配の大きさ」。log なので色の濃さ (チャネル間の明るさの比) が消え、
     勾配の大きさなので R と G で明暗の向きが逆の輪郭 (赤い物と緑の背景など) でも合う。
     位相相関で大まかに求めて、Lucas-Kanade で詰める。
  2. fit_model: セルのずれに、画像中心を中心とする放射方向の奇数次の多項式 s(r) = a1 r + a3 r^3 (r は対角の半分で割った距離) を
     外れ値に強く当てはめる。チャネルごとの小さな平行移動 (tx, ty) も一緒に当てはめる。モデルで取りきれない分は、
     粗い格子の局所補正 (±LOCAL_LIMIT px まで) で補う。当てはめに失敗したら補正しない (ずれ 0)。
  補正の効果が小さい (外側のセルのずれの減りが R・B とも MIN_USEFUL_REDUCTION 未満) ときも補正しない (skipped)。
  3. dense_shift / apply: 画素ごとのずれと、それを使った R・B の補正。G は触らない。値は丸めない (HDR を保つ)。

ずれ d の向き: R(p + d) ≈ G(p) (libraw_enhanced の LateralCaField と同じ)。補正後の R(p) = 入力の R(p + d(p))。
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# セルごとの測定
# ---------------------------------------------------------------------------

CELL_SIZE = 128                 # セルの一辺 (px)
MIN_VALID_FRACTION = 0.5        # 有効画素 (飽和・再構築していない) がこの割合に満たないセルは使わない
TEXTURE_MIN = 0.05              # G の log 勾配の 90 パーセンタイルがこれ未満のセル (模様が無い) は使わない
GRAD_BLUR_SIGMA = 0.8           # log の前処理のぼかし (px)。ノイズを抑える
LOG_EPS_RATIO = 0.02            # log の底上げ = G の中央値 × この値 (暗部のノイズで log が暴れないように)
LOG_EPS_MIN = 1e-5
PHASE_MAX_SHIFT = 8.0           # 位相相関の結果がこれ (px) を超えたら、そのセルは使わない
LK_ITERATIONS = 6
LK_STEP_STOP = 0.002            # 更新量がこれ (px) 未満になったら止める
LK_MIN_EIGEN_RATIO = 1e-6       # 勾配行列の小さい固有値 / トレース がこれ未満 (一方向の輪郭しかない) なら詰めない
# 重み (位相相関の強さ × 模様の強さ) が、使えるセルの中央値のこの割合に満たないセルは使わない。
# そういうセルの測定はほぼノイズで (実写で数 px 暴れる)、近くに良いセルが無い局所補正の節点を引っ張ってしまう
MIN_WEIGHT_RATIO = 0.05


@dataclass
class CellShifts:
    """セルごとの測定結果。配列はどれも長さ n_cells。w は 0 なら「そのセルのそのチャネルは使えない」。"""
    x: np.ndarray       # セル中心 x (px)
    y: np.ndarray
    dx_r: np.ndarray    # R のずれ (px)。R(p + d) ≈ G(p)
    dy_r: np.ndarray
    w_r: np.ndarray     # 重み = 位相相関の強さ × 模様の強さ
    dx_b: np.ndarray
    dy_b: np.ndarray
    w_b: np.ndarray
    cell: int = CELL_SIZE

    def channel(self, name):
        """name は "r" か "b"。(dx, dy, w) を返す。

        非有限の値と、重みが使えるセルの中央値の MIN_WEIGHT_RATIO 倍未満のセルは w = 0 にして返す。
        """
        dx, dy, w = (getattr(self, f"{k}_{name}") for k in ("dx", "dy", "w"))
        bad = ~(np.isfinite(dx) & np.isfinite(dy) & np.isfinite(w))
        w = np.where(bad, 0.0, np.clip(w, 0.0, None))
        if (w > 0).any():
            w = np.where(w < MIN_WEIGHT_RATIO * np.median(w[w > 0]), 0.0, w)
        return np.where(bad, 0.0, dx), np.where(bad, 0.0, dy), w

    def n_usable(self):
        return {k: int((self.channel(k)[2] > 0).sum()) for k in ("r", "b")}


def make_valid_mask(highlight_mask, shape):
    """推定に使ってよい画素の mask (True = 使う) を返す。

    highlight_mask > 0.5 (飽和・再構築した画素) を 3px 太らせた所は使わない。None なら全画素が有効。
    """
    h, w = shape[:2]
    if highlight_mask is None:
        return np.ones((h, w), bool)
    m = np.asarray(highlight_mask)
    if m.shape[:2] != (h, w):
        raise ValueError(f"highlight_mask の大きさ {m.shape[:2]} が画像 {(h, w)} と違う")
    clip = (m > 0.5).astype(np.uint8)
    clip = cv2.dilate(clip, np.ones((7, 7), np.uint8))   # 3px 太らせる
    return clip == 0


def _grad_log(channel, eps):
    log = np.log(np.maximum(channel, 0) + eps).astype(np.float32)
    log = cv2.GaussianBlur(log, (0, 0), GRAD_BLUR_SIGMA)
    gx = cv2.Sobel(log, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _lk_refine(g_ref, g_tgt, x0, y0, dx, dy, cell):
    """位相相関の結果を出発点に、勾配の大きさの面どうしで Lucas-Kanade を数回回して詰める。(dx, dy, 成功) を返す。"""
    ref = g_ref[y0:y0 + cell, x0:x0 + cell]
    gx = cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3) / 8
    a = np.array([[float((gx * gx).sum()), float((gx * gy).sum())],
                  [float((gx * gy).sum()), float((gy * gy).sum())]])
    if np.linalg.det(a) <= 1e-9 or np.linalg.eigvalsh(a)[0] < LK_MIN_EIGEN_RATIO * np.trace(a):
        return dx, dy, False
    xs, ys = np.meshgrid(np.arange(x0, x0 + cell, dtype=np.float32), np.arange(y0, y0 + cell, dtype=np.float32))
    for _ in range(LK_ITERATIONS):
        warped = cv2.remap(g_tgt, (xs + dx).astype(np.float32), (ys + dy).astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        err = warped - ref
        step = np.linalg.solve(a, -np.array([float((gx * err).sum()), float((gy * err).sum())]))
        dx, dy = float(dx + step[0]), float(dy + step[1])
        if abs(dx) > PHASE_MAX_SHIFT or abs(dy) > PHASE_MAX_SHIFT:
            return dx, dy, False
        if abs(step[0]) < LK_STEP_STOP and abs(step[1]) < LK_STEP_STOP:
            break
    return float(dx), float(dy), True


def estimate_cells(signal, valid=None, cell=CELL_SIZE):
    """signal (H, W, 3 のカメラ RGB、倍率色収差の補正前) からセルごとのずれを測る。valid は make_valid_mask の結果。"""
    h, w = signal.shape[:2]
    if valid is None:
        valid = np.ones((h, w), bool)
    eps = max(float(np.percentile(signal[..., 1], 50)) * LOG_EPS_RATIO, LOG_EPS_MIN)
    grads = [_grad_log(signal[..., i], eps) for i in range(3)]
    for g in grads:
        g[~valid] = 0
    window = cv2.createHanningWindow((cell, cell), cv2.CV_32F)

    rows = []
    for y0 in range(0, h - cell + 1, cell):
        for x0 in range(0, w - cell + 1, cell):
            sl = (slice(y0, y0 + cell), slice(x0, x0 + cell))
            g_ref = grads[1][sl]
            texture = float(np.percentile(g_ref, 90))
            if valid[sl].mean() < MIN_VALID_FRACTION or texture < TEXTURE_MIN:
                continue
            row = [x0 + cell / 2, y0 + cell / 2]
            for k in (0, 2):
                (sx, sy), response = cv2.phaseCorrelate(g_ref * window, grads[k][sl] * window)
                ok = abs(sx) < PHASE_MAX_SHIFT and abs(sy) < PHASE_MAX_SHIFT
                if ok:
                    sx, sy, ok = _lk_refine(grads[1], grads[k], x0, y0, sx, sy, cell)
                row += [sx, sy, response * min(texture, 1.0) if ok else 0.0]
            rows.append(row)
    a = np.array(rows, np.float64).reshape(-1, 8)
    return CellShifts(x=a[:, 0], y=a[:, 1], dx_r=a[:, 2], dy_r=a[:, 3], w_r=a[:, 4],
                      dx_b=a[:, 5], dy_b=a[:, 6], w_b=a[:, 7], cell=cell)


def residual_misalignment(cells, width, height, rn_min=0.5):
    """外側 (rn > rn_min) のセルの、ずれの大きさの重み付き中央値 (px) を R・B で返す。補正の前後で測り直して比べる指標。

    セルごとに自由に合わせる方式に有利に出る (誤った補正でもセルの中の輪郭は合ってしまう) ので、切り抜きと合わせて見る。
    """
    hd = np.hypot(width / 2, height / 2)
    rn = np.hypot(cells.x - width / 2, cells.y - height / 2) / hd
    out = {}
    for name in ("r", "b"):
        dx, dy, w = cells.channel(name)
        sel = (rn > rn_min) & (w > 0)
        out[name] = float(_weighted_median(np.hypot(dx[sel], dy[sel]), w[sel])) if sel.any() else float("nan")
    return out["r"], out["b"]


# ---------------------------------------------------------------------------
# モデルの当てはめ
# ---------------------------------------------------------------------------

MIN_CELLS = 24                  # R・B それぞれ、使えるセルがこれ未満なら当てはめない (失敗)
MAX_ROBUST_RESIDUAL = 0.5       # 当てはめ後の頑健な残差 (px) がこれを超えたら失敗。放射モデルで説明できていない
# 補正の効果が小さいときは補正しない (失敗ではなく skipped)。補正は R・B を双線形補間で動かすので、わずかに甘くなる。
# 測れる改善 (外側のセルのずれの中央値の減り) が推定のノイズ (色収差なしの合成画像で最大 約 0.023px) の 2 倍程度
# より小さいなら、動かさないほうがよい。R・B のどちらかが基準以上に良くなるなら、両方を補正する
MIN_USEFUL_REDUCTION = 0.05     # px
OUTER_RN_MIN = 0.5              # 効果を測る外側のセル (residual_misalignment と同じ)
MAX_EDGE_SHIFT = 4.0            # 画像の端 (四隅と各辺の中点) のずれがこれ (px) を超えたら失敗
HUBER_K = 1.5                   # Huber の折れ点 = 頑健な尺度 × この値
SCALE_FLOOR = 0.03              # 頑健な尺度の下限 (px)。ほぼ完全に合うときに重みが暴れないように
IRLS_ITERATIONS = 12            # 当てはめの反復回数

# 局所補正の格子 (長辺側 12 x 短辺側 8)
LOCAL_GRID_LONG = 12
LOCAL_GRID_SHORT = 8
LOCAL_LIMIT = 0.5               # 各節点のずれの成分の上限 (px)
LOCAL_SIGMA_NODES = 1.0         # 節点まわりのガウス重みの σ (節点の間隔)
# 節点の値 = 重み付き平均 × 総重み / (総重み + LOCAL_SHRINK)。重みは中央値が 1 になるよう正規化済みなので、
# 「典型的なセル 2 枚ぶんの残差 0 の情報」で 0 に引き寄せる。セルが多い所ほど縮みは小さい
LOCAL_SHRINK = 2.0
LOCAL_MIN_SUPPORT = 1.0         # 総重みがこれ未満の節点は 0 (信頼できるセルが近くに無い)
LOCAL_IRLS_ITERATIONS = 3

_RAYLEIGH_MEDIAN = 1.1774       # 2 成分ガウスのベクトルの大きさの中央値 / σ


@dataclass
class LcaModel:
    """倍率色収差のモデル。ずれ = 放射方向の多項式 + 平行移動 + 局所補正。ずれの向きは R(p + d) ≈ G(p)。"""
    width: int
    height: int
    coef_r: tuple = (0.0, 0.0)       # (a1, a3) px。s(r) = a1 r + a3 r^3、r = 画像中心からの距離 / 対角の半分
    coef_b: tuple = (0.0, 0.0)
    shift_r: tuple = (0.0, 0.0)      # チャネルごとの平行移動 (tx, ty) px。G との間の一様な位置ずれ (デモザイク・センサー由来など)
    shift_b: tuple = (0.0, 0.0)
    grid_r: np.ndarray = None        # (gh, gw, 2) 局所補正 (dx, dy)。節点は ((i+0.5) W/gw, (j+0.5) H/gh)
    grid_b: np.ndarray = None
    status: str = "ok"               # "ok" / "skipped: 理由" (効果が小さいので補正しない) / "failed: 理由" (当てはめ失敗)
    n_cells: int = 0                 # 当てはめに使ったセルの数 (R・B の少ないほう)
    robust_residual: float = float("nan")    # 当てはめ後の頑健な残差 (px、成分あたりの σ。R・B の大きいほう)
    tangential_residual: float = float("nan")   # 光学中心まわりの接線方向の頑健な大きさ (px。R・B の大きいほう)。小さいほど物理的
    edge_shift: tuple = (0.0, 0.0)   # r = 1 での放射方向のずれ (px)。(R, B)
    diagnostics: dict = field(default_factory=dict)   # before / after: 外側のセルのずれの中央値 (R, B) の補正前後

    @property
    def ok(self):
        return self.status == "ok"


def _grid_shape(width, height):
    return (LOCAL_GRID_SHORT, LOCAL_GRID_LONG) if width >= height else (LOCAL_GRID_LONG, LOCAL_GRID_SHORT)


def _zero_grid(width, height):
    gh, gw = _grid_shape(width, height)
    return np.zeros((gh, gw, 2), np.float32)


def _zero_model(width, height, status, **info):
    """ずれ 0 のモデル (failed / skipped 共通)。info の診断値はそのまま残す。"""
    return LcaModel(width, height, grid_r=_zero_grid(width, height), grid_b=_zero_grid(width, height),
                    status=status, **info)


def _failed(width, height, reason, **info):
    return _zero_model(width, height, f"failed: {reason}", **info)


def _weighted_median(values, weights):
    if len(values) == 0:
        return float("nan")
    idx = np.argsort(values)
    cw = np.cumsum(weights[idx])
    return float(values[idx][min(np.searchsorted(cw, cw[-1] / 2), len(values) - 1)])


@dataclass
class _ChannelData:
    px: np.ndarray    # 画像中心からの位置 (px)
    py: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    w: np.ndarray     # 中央値が 1 になるよう正規化した重み (> 0 のセルだけ)


def _channel_data(cells, name, width, height):
    dx, dy, w = cells.channel(name)
    use = w > 0
    return _ChannelData(cells.x[use] - width / 2, cells.y[use] - height / 2, dx[use], dy[use],
                        w[use] / np.median(w[use]) if use.any() else w[use])


def _fit_odd(d, hd, iterations=IRLS_ITERATIONS):
    """(a1, a3, tx, ty) を Huber の IRLS で当てはめる (4 つとも線形)。中心は画像中心に固定。

    ずれのベクトル (dx, dy) 全体を、d(p) = (a1 + a3 rn^2) (p - c0) / hd + (tx, ty) に当てる。
    光学中心を動かす自由度は持たない (動かすと a1 が小さいとき、一様な平行移動を中心の大移動で吸ってしまい決まらない)。
    (param, 残差の大きさ, 尺度) を返す。
    """
    qx, qy = d.px / hd, d.py / hd
    rn2 = qx * qx + qy * qy
    one, zero = np.ones_like(qx), np.zeros_like(qx)
    bx = np.stack([qx, rn2 * qx, one, zero], 1)    # dx の基底
    by = np.stack([qy, rn2 * qy, zero, one], 1)    # dy の基底
    h = np.ones_like(d.w)
    param = np.zeros(4)
    for _ in range(iterations):
        wh = d.w * h
        m = (bx * wh[:, None]).T @ bx + (by * wh[:, None]).T @ by
        rhs = (bx * wh[:, None]).T @ d.dx + (by * wh[:, None]).T @ d.dy
        param = np.linalg.solve(m + 1e-12 * np.eye(4), rhs)
        mag = np.hypot(d.dx - bx @ param, d.dy - by @ param)
        s = max(1.4826 * _weighted_median(mag, d.w) / _RAYLEIGH_MEDIAN, SCALE_FLOOR)
        h = np.minimum(1.0, HUBER_K * s / np.maximum(mag, 1e-9))
    return param, mag, s


def _model_shift(coef, shift, hd, width, height, x, y):
    """位置 (x, y) (画素の縁が整数の座標系) でのモデル (放射 + 平行移動) のずれ (dx, dy)。中心でも特異にならない形で書いてある。"""
    qx = (x - width / 2) / hd
    qy = (y - height / 2) / hd
    k = coef[0] + coef[1] * (qx * qx + qy * qy)
    return k * qx + shift[0], k * qy + shift[1]


def _fit_local_grid(d, coef, shift, hd, scale, width, height):
    gh, gw = _grid_shape(width, height)
    mx, my = _model_shift(coef, shift, hd, width, height, d.px + width / 2, d.py + height / 2)
    rx, ry = d.dx - mx, d.dy - my
    node_x = (np.arange(gw) + 0.5) * width / gw
    node_y = (np.arange(gh) + 0.5) * height / gh
    sig_x, sig_y = LOCAL_SIGMA_NODES * width / gw, LOCAL_SIGMA_NODES * height / gh
    ax, ay = d.px + width / 2, d.py + height / 2
    # (gh, gw, n) のガウス重み。セル数は高々 数千、節点は 96 なので、そのまま持ってよい
    g = np.exp(-0.5 * (((node_x[None, :, None] - ax[None, None, :]) / sig_x) ** 2
                       + ((node_y[:, None, None] - ay[None, None, :]) / sig_y) ** 2))
    base = g * d.w[None, None, :]
    h = np.ones_like(base)
    out = np.zeros((gh, gw, 2))
    mag = np.hypot(rx, ry)
    for _ in range(LOCAL_IRLS_ITERATIONS):
        wt = base * h
        tot = wt.sum(-1)
        vx = (wt * rx).sum(-1) / np.maximum(tot, 1e-12)
        vy = (wt * ry).sum(-1) / np.maximum(tot, 1e-12)
        out[..., 0], out[..., 1] = vx, vy
        dev = np.hypot(rx[None, None, :] - vx[..., None], ry[None, None, :] - vy[..., None])
        h = np.minimum(1.0, HUBER_K * scale / np.maximum(dev, 1e-9))
    tot = (base * h).sum(-1)
    out *= (tot / (tot + LOCAL_SHRINK))[..., None]
    out[base.sum(-1) < LOCAL_MIN_SUPPORT] = 0.0
    return np.clip(out, -LOCAL_LIMIT, LOCAL_LIMIT).astype(np.float32)


def _edge_points(width, height):
    """画像の四隅と各辺の中点。"""
    xs, ys = (0.0, width / 2, float(width)), (0.0, height / 2, float(height))
    return [(x, y) for x in xs for y in ys if (x, y) != (width / 2, height / 2)]


def fit_model(cells, width, height):
    """セルのずれから LcaModel を作る。失敗したら status = "failed: 理由" で、ずれ 0 のモデルを返す。"""
    n = cells.n_usable()
    n_min = min(n.values())
    if n_min < MIN_CELLS:
        return _failed(width, height, f"使えるセルが少ない (R {n['r']}, B {n['b']}, 必要 {MIN_CELLS})", n_cells=n_min)
    hd = float(np.hypot(width / 2, height / 2))
    data = [_channel_data(cells, k, width, height) for k in ("r", "b")]

    fits = [_fit_odd(d, hd) for d in data]
    coefs = [tuple(float(v) for v in f[0][:2]) for f in fits]
    shifts = [tuple(float(v) for v in f[0][2:]) for f in fits]
    robust = max(f[2] for f in fits)

    # 診断: 画像中心まわりの接線方向の大きさ (観測のずれから)。本物の倍率色収差なら放射方向だけに出るので小さいはず
    tan_res = []
    for d in data:
        r = np.maximum(np.hypot(d.px, d.py), 1e-6)
        tan_res.append(1.4826 * _weighted_median(np.abs(-d.dx * d.py / r + d.dy * d.px / r), d.w))
    info = dict(n_cells=n_min, coef_r=coefs[0], coef_b=coefs[1], shift_r=shifts[0], shift_b=shifts[1],
                robust_residual=float(robust), tangential_residual=float(max(tan_res)),
                edge_shift=(coefs[0][0] + coefs[0][1], coefs[1][0] + coefs[1][1]))
    if robust > MAX_ROBUST_RESIDUAL:
        return _failed(width, height, f"当てはめの残差が大きい ({robust:.2f}px > {MAX_ROBUST_RESIDUAL}px)", **info)
    edge_max = 0.0
    for c, t in zip(coefs, shifts):
        for ex, ey in _edge_points(width, height):
            sx, sy = _model_shift(c, t, hd, width, height, ex, ey)
            edge_max = max(edge_max, float(np.hypot(sx, sy)))
    if edge_max > MAX_EDGE_SHIFT:
        return _failed(width, height, f"画像の端のずれが大きい ({edge_max:.1f}px > {MAX_EDGE_SHIFT}px)", **info)

    grids = [_fit_local_grid(d, c, t, hd, f[2], width, height) for d, c, t, f in zip(data, coefs, shifts, fits)]
    model = LcaModel(width, height, grid_r=grids[0], grid_b=grids[1], status="ok", **info)

    # 補正の効果を、外側のセルで「補正前のずれの中央値 → モデルを引いた後の中央値」として測る
    before, after = [], []
    for d, name in zip(data, ("r", "b")):
        x, y = d.px + width / 2, d.py + height / 2
        outer = np.hypot(d.px, d.py) / hd > OUTER_RN_MIN
        mx = shift_at(model, x, y)
        mdx, mdy = (mx[0], mx[1]) if name == "r" else (mx[2], mx[3])
        if outer.any():
            before.append(_weighted_median(np.hypot(d.dx, d.dy)[outer], d.w[outer]))
            after.append(_weighted_median(np.hypot(d.dx - mdx, d.dy - mdy)[outer], d.w[outer]))
        else:
            before.append(float("nan"))
            after.append(float("nan"))
    reduction = [0.0 if not np.isfinite(b - a) else b - a for b, a in zip(before, after)]
    diag = {"edge_max": edge_max, "scale": [float(f[2]) for f in fits], "before": before, "after": after,
            "reduction": reduction}
    if all(r < MIN_USEFUL_REDUCTION for r in reduction):
        text = f"R {before[0]:.2f}→{after[0]:.2f}, B {before[1]:.2f}→{after[1]:.2f}"
        return _zero_model(width, height, f"skipped: 補正の効果が小さい ({text})", diagnostics=diag, **info)
    model.diagnostics = diag
    return model


# ---------------------------------------------------------------------------
# ずれの評価と適用
# ---------------------------------------------------------------------------

def _bilinear_grid(grid, x, y, width, height):
    """節点 ((i+0.5) W/gw, (j+0.5) H/gh) の格子を、位置 (x, y) で双線形補間する。外側は端の値。"""
    gh, gw = grid.shape[:2]
    fx = np.clip(x * gw / width - 0.5, 0, gw - 1)
    fy = np.clip(y * gh / height - 0.5, 0, gh - 1)
    x0, y0 = np.minimum(fx.astype(int), gw - 2), np.minimum(fy.astype(int), gh - 2)
    tx, ty = (fx - x0)[..., None], (fy - y0)[..., None]
    top = grid[y0, x0] * (1 - tx) + grid[y0, x0 + 1] * tx
    bottom = grid[y0 + 1, x0] * (1 - tx) + grid[y0 + 1, x0 + 1] * tx
    return top * (1 - ty) + bottom * ty


def shift_at(model, x, y):
    """位置 (x, y) の配列でのずれ (dx_r, dy_r, dx_b, dy_b)。model が失敗なら 0。"""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if not model.ok:
        z = np.zeros_like(x)
        return z, z.copy(), z.copy(), z.copy()
    hd = float(np.hypot(model.width / 2, model.height / 2))
    out = []
    for coef, shift, grid in ((model.coef_r, model.shift_r, model.grid_r), (model.coef_b, model.shift_b, model.grid_b)):
        rx, ry = _model_shift(coef, shift, hd, model.width, model.height, x, y)
        g = _bilinear_grid(grid.astype(np.float64), x, y, model.width, model.height)
        out += [rx + g[..., 0], ry + g[..., 1]]
    return tuple(out)


def dense_shift(model, width, height):
    """画素ごとのずれ (dx_r, dy_r, dx_b, dy_b) の float32 の地図。画素 (i, j) の中心は座標 (i + 0.5, j + 0.5)。"""
    if (width, height) != (model.width, model.height):
        raise ValueError("model を作った画像の大きさと違う")
    maps = [np.zeros((height, width), np.float32) for _ in range(4)]
    if not model.ok:
        return tuple(maps)
    xs = np.arange(width, dtype=np.float64) + 0.5   # 画素の中心 (縁が整数の座標系)
    for y0 in range(0, height, 512):   # 大きな画像でも一時メモリが膨らまないよう行ごとにまとめて計算する
        y1 = min(y0 + 512, height)
        xx, yy = np.meshgrid(xs, np.arange(y0, y1, dtype=np.float64) + 0.5)
        for m, v in zip(maps, shift_at(model, xx, yy)):
            m[y0:y1] = v
    return tuple(maps)


def apply(image, model):
    """R と B を双線形補間でずらして返す (float32)。G はそのまま。値は丸めない。"""
    h, w = image.shape[:2]
    out = np.array(image, np.float32, copy=True)
    if not model.ok:
        return out
    dx_r, dy_r, dx_b, dy_b = dense_shift(model, w, h)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for ch, dx, dy in ((0, dx_r, dy_r), (2, dx_b, dy_b)):
        out[..., ch] = cv2.remap(np.ascontiguousarray(image[..., ch], np.float32), xs + dx, ys + dy,
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def to_lateral_ca_field(model, width, height, map_w, map_h):
    """libraw_enhanced の LateralCaField と同じ並びの辞書にする。セル中心は ((i + 0.5) W / map_w, (j + 0.5) H / map_h)。

    配列は (map_h, map_w) の float32。clamp_shift は C++ 側の上限に当たる値 (ここでは MAX_EDGE_SHIFT)。
    """
    xs = (np.arange(map_w) + 0.5) * width / map_w
    ys = (np.arange(map_h) + 0.5) * height / map_h
    xx, yy = np.meshgrid(xs, ys)
    dx_r, dy_r, dx_b, dy_b = (a.astype(np.float32) for a in shift_at(model, xx, yy))
    return {"width": int(width), "height": int(height), "map_w": int(map_w), "map_h": int(map_h),
            "clamp_shift": float(MAX_EDGE_SHIFT), "dx_r": dx_r, "dy_r": dy_r, "dx_b": dx_b, "dy_b": dy_b}
