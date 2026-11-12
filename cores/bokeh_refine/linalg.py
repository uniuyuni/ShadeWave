"""小さな最小二乗・非線形当てはめ（特異・非有限でも例外を出さない）。"""
import numpy as np


def safe_solve(M, v):
    """小さい正規方程式の解。特異・非有限でも例外を出さず、最小二乗解（最小ノルム）へ戻す。"""
    try:
        c = np.linalg.solve(M, v)
        if np.all(np.isfinite(c)):
            return c
    except np.linalg.LinAlgError:
        pass
    M = np.nan_to_num(M)
    v = np.nan_to_num(v)
    try:
        return np.linalg.lstsq(M, v, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.zeros(M.shape[1], dtype=np.float64)


def solve_small(A, y, w=None):
    """列数の少ない（3 列程度）最小二乗を正規方程式で解く。"""
    if w is not None:
        Aw = A * w[:, None]
        M = Aw.T @ A
        v = Aw.T @ y
    else:
        M = A.T @ A
        v = A.T @ y
    M = M + (1e-12 * float(np.trace(M)) + 1e-300) * np.eye(M.shape[0])
    return safe_solve(M, v)


def wls_normal(A, y, sw):
    """重み付き最小二乗（列を正規化した正規方程式）。ほぼ階数落ちのときは SVD へ戻す。"""
    Aw = A * sw[:, None]
    yw = y * sw
    sc = np.sqrt((Aw * Aw).mean(axis=0)) + 1e-30
    An = Aw / sc
    M = An.T @ An
    M[np.diag_indices_from(M)] += 1e-10 * float(np.trace(M)) / M.shape[0]
    try:
        c = safe_solve(M, An.T @ yw) / sc
        if np.all(np.isfinite(c)):
            return c
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(Aw, yw, rcond=None)[0]


def huber_lstsq(A, y, w0, iters=3):
    """相対誤差で重み付けした Huber IRLS。戻り値 coef。"""
    w = w0.astype(np.float64)
    coef = None
    for _ in range(iters):
        coef = wls_normal(A, y, np.sqrt(w))
        pred = A @ coef
        scale_ref = max(float(np.median(np.abs(pred))), 1e-9)
        den = np.maximum(np.abs(pred), 0.1 * scale_ref)
        res = (y - pred) / den
        s = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-4
        hub = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(res), 1e-12))
        w = w0 * hub / den ** 2
    return coef


def plane_fit(xs, ys, vals, cx, cy, R):
    """外側リングの背景平面（ロバスト）。係数 (a, bx, by) を返す。"""
    if vals.size < 12:
        return np.array([float(np.median(vals)) if vals.size else 0.0, 0.0, 0.0])
    if vals.size > 20000:
        s = vals.size // 20000 + 1
        xs, ys, vals = xs[::s], ys[::s], vals[::s]
    u, v = (xs - cx) / R, (ys - cy) / R
    A = np.stack([np.ones_like(u), u, v], 1).astype(np.float64)
    coef = np.array([float(np.median(vals)), 0.0, 0.0])
    y = vals.astype(np.float64)
    for _ in range(4):
        res = y - A @ coef
        s = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-9
        w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(res), 1e-12))
        coef = solve_small(A, y, w)
    return coef


def lm_fit(resid, x, lo, hi, iters=8):
    """2 パラメータ用の小さな Levenberg-Marquardt（有限差分ヤコビアン、箱型の制約）。"""
    r = resid(x)
    cost = float(r @ r)
    lam = 1e-3
    steps = np.array([0.02, 0.02])
    for _ in range(iters):
        J = np.empty((r.size, 2))
        for j in range(2):
            h = steps[j] * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] = min(x[j] + h, hi[j]) if x[j] + h <= hi[j] else x[j] - h
            sign = 1.0 if xp[j] > x[j] else -1.0
            J[:, j] = (resid(xp) - r) / (sign * abs(xp[j] - x[j]))
        g = J.T @ r
        H = J.T @ J
        moved = False
        for _try in range(6):
            try:
                dx = -safe_solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-12)), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = np.clip(x + dx, lo, hi)
            rn = resid(xn)
            cn = float(rn @ rn)
            if cn < cost:
                done = np.abs(xn - x).max() < 4e-3 or (cost - cn) < 1e-7 * max(cost, 1e-30)
                x, r, cost = xn, rn, cn
                lam = max(lam / 5, 1e-9)
                moved = True
                if done:
                    return x
                break
            lam *= 10
        if not moved:
            break
    return x
