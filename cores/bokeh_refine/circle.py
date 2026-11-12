"""円の当てはめ（RANSAC + 代数的 / 幾何的な最小二乗）と円どうしの重なり面積。"""
import math

import numpy as np

from .linalg import solve_small


def circle_from_3(p):
    """p: (m, 3, 2)。バッチで 3 点を通る円 (ux, uy, R) を返す。"""
    ax, ay = p[:, 0, 0], p[:, 0, 1]
    bx, by = p[:, 1, 0], p[:, 1, 1]
    cx, cy = p[:, 2, 0], p[:, 2, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    R = np.hypot(ax - ux, ay - uy)
    return ux, uy, R, np.abs(d) > 1e-6


def kasa(pts):
    """代数的な円フィット（重心まわりで解く）。(cx, cy, R)"""
    mx, my = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    x, y = pts[:, 0] - mx, pts[:, 1] - my
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    a, c, k = solve_small(A, x * x + y * y)
    return a + mx, c + my, math.sqrt(max(k + a * a + c * c, 1e-12))


def geom_refine(pts, c0):
    """Kasa の結果を幾何的な最小二乗（Gauss-Newton）で磨く。"""
    cx, cy, R = c0
    for _ in range(4):
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        dist = np.hypot(dx, dy)
        dist = np.maximum(dist, 1e-9)
        res = dist - R
        J = np.stack([-dx / dist, -dy / dist, -np.ones_like(dist)], 1)
        try:
            step = solve_small(J, -res)
        except np.linalg.LinAlgError:
            break
        cx, cy, R = cx + step[0], cy + step[1], R + step[2]
        if np.abs(step).max() < 1e-4:
            break
    return cx, cy, R


def ransac_circle(pts, r_hint, tol, rng, c_hint=None, n_iter=120, r_range=(0.5, 1.7)):
    """pts: (n, 2)。戻り値 (cx, cy, R, inlier_mask) または None。"""
    n = len(pts)
    if n < 12:
        return None
    idx = rng.integers(0, n, size=(n_iter, 3))
    tri = pts[idx]
    ux, uy, R, ok = circle_from_3(tri)
    ok &= np.isfinite(R) & (R > r_range[0] * r_hint) & (R < r_range[1] * r_hint)
    if c_hint is not None:
        ok &= np.hypot(ux - c_hint[0], uy - c_hint[1]) < 0.6 * r_hint
    if not ok.any():
        return None
    ux, uy, R = ux[ok], uy[ok], R[ok]
    res = np.abs(np.hypot(pts[None, :, 0] - ux[:, None], pts[None, :, 1] - uy[:, None]) - R[:, None])
    inl = res < tol
    score = inl.sum(1) - 1e-3 * np.minimum(res, tol).sum(1) / tol
    b = int(np.argmax(score))
    mask = inl[b]
    c = (ux[b], uy[b], R[b])
    for _ in range(3):
        if mask.sum() < 6:
            return None
        c = kasa(pts[mask])
        c = geom_refine(pts[mask], c)
        dist = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        mask = np.abs(dist - c[2]) < tol
    if mask.sum() < 6:
        return None
    c = geom_refine(pts[mask], c)
    dist = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    mask = np.abs(dist - c[2]) < tol
    return c[0], c[1], c[2], mask


def circle_overlap_area(r1, r2, d):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = math.acos(np.clip((d * d + r1 * r1 - r2 * r2) / (2 * d * r1), -1, 1))
    a2 = math.acos(np.clip((d * d + r2 * r2 - r1 * r1) / (2 * d * r2), -1, 1))
    return r1 * r1 * (a1 - math.sin(2 * a1) / 2) + r2 * r2 * (a2 - math.sin(2 * a2) / 2)
