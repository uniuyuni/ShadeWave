"""段階 G: 縁の計測（玉ボケごとの縁の比・縁の幅、画像全体の縁の大域フィット）と、解析の要約。"""
import math

import numpy as np
from scipy.optimize import nnls

from .model import radial_cols

EDGE_1090 = 2.0 * 1.2815515655446004   # erf 縁の 10-90% 幅 = 2.563 sigma


def rim_ratio_from_coef(coef, r_new=1.0, r_old=1.0):
    """縁の比（0.85-0.95 の平均 / 0-0.3 の平均）。coef は G チャンネルの動径多項式の係数（rho = r / r_old の関数）。
    縁の半径を r_old から r_new へ求め直したときは、新しい縁を基準にした位置 (0..1) を旧 rho へ読み替えて評価する。"""
    t = np.linspace(0.0, 1.0, 101)
    rho = t * r_new / r_old
    prad = sum(coef[k] * col for k, col in enumerate(radial_cols(rho)))
    a = (t >= 0.85) & (t <= 0.95)
    b = t <= 0.3
    den = float(prad[b].mean())
    return float(prad[a].mean() / den) if abs(den) > 1e-9 else float("nan")


def global_rim(ana):
    """受理された玉ボケの縁の比（後ボケ / 前ボケの中央値）と、縁の幅の大域フィット 幅^2 = (k r)^2 + c^2 を ana に書く。"""
    acc = [d for d in ana.discs if d.accepted and np.isfinite(d.edge_width)]
    if not acc:
        return
    back = [d.rim_ratio for d in acc if d.sign > 0 and np.isfinite(d.rim_ratio)]
    front = [d.rim_ratio for d in acc if d.sign < 0 and np.isfinite(d.rim_ratio)]
    if back:
        ana.rim_ratio_back = float(np.median(back))
    if front:
        ana.rim_ratio_front = float(np.median(front))
    if len(acc) >= 2:
        r = np.array([d.radius for d in acc])
        w2 = np.array([d.edge_width for d in acc]) ** 2
        A = np.stack([r * r, np.ones_like(r)], 1)
        sol, _ = nnls(A, w2)
        ana.rim_fit = (float(math.sqrt(sol[0])), float(math.sqrt(sol[1])))


def summary_text(analysis):
    if analysis is None:
        return ""
    n = len(analysis.accepted)
    if n == 0:
        return "0 discs"

    def fmt(v):
        return "-" if not np.isfinite(v) else f"{v:.2f}"
    rim = f"rim {fmt(analysis.rim_ratio_back)} / {fmt(analysis.rim_ratio_front)}"
    return f"{n} discs (back {analysis.n_back} / front {analysis.n_front}), {rim}"
