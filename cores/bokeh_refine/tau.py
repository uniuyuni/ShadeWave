"""段階 E の後半: 描き直し用データ（除去するテクスチャ tau・縁の重み edge_weight・モデル K）を玉ボケごとに作る。

render() はこのデータだけを使い、delta = -強さ x 信頼度 x K x tau x edge_weight を入力へ加える。
"""
import cv2
import numpy as np

from .common import smoothstep
from .measure import EDGE_1090, rim_ratio_from_coef
from .model import edge_distance, edge_profile, profile_fit
from .template import GRID, N_RBIN, rot180


def edge_taper(d, ramp):
    """縁からの距離 d [px] での補正の重み。支持域の外（d <= 0）は 0。ramp かけて 0 -> 1。"""
    return smoothstep(d / ramp)


def tau_maps(d, fit, T):
    """除去するテクスチャ tau（チャンネル別、相対）。同心円成分（d.rres）+ テンプレート（beta x 符号）。T が None なら同心円成分だけ。"""
    ccx, ccy = fit["center_box"]
    ht, wt = fit["rr"].shape
    gy, gx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    tau = np.zeros((3, ht, wt), np.float32)
    centers = (np.arange(N_RBIN) + 0.5) / N_RBIN
    Tz = None if T is None else np.nan_to_num(T).astype(np.float32)
    for c in range(3):
        Rc = fit["radii"][c] + fit.get("shift", 0.0)
        u = (gx - ccx) / Rc
        v = (gy - ccy) / Rc
        rho = np.hypot(u, v)
        acc = np.interp(rho, centers, d.rres).astype(np.float32)
        if Tz is not None:
            # 模様は瞳の内側だけで定義される。縁の外へは縁の値を半径方向に保持する
            hold = np.maximum(rho, 1.0)
            mx = ((d.sign * u / hold + 1.0) * (GRID - 1) / 2.0).astype(np.float32)
            my = ((d.sign * v / hold + 1.0) * (GRID - 1) / 2.0).astype(np.float32)
            tv = cv2.remap(Tz, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            acc = acc + np.float32(d.beta * d.sign) * tv
        tau[c] = acc
    return tau


def predicted_texture(d, T):
    """テンプレートで説明できるテクスチャ（後ボケ: t = beta T / 前ボケ: t(u) = -beta T(-u)）。NaN は 0。T が None なら 0。"""
    if T is None:
        return np.zeros_like(d.t_grid)
    pred = d.beta * (T if d.sign > 0 else -rot180(T))
    return np.where(np.isfinite(pred), pred, 0.0)


def refine_edge(d, fit, T, f):
    """年輪を除いた G のプロファイルで縁 (R, sigma) を求め直し、K と縁の計測値を更新する。"""
    tau = tau_maps(d, fit, T)
    rr, pm = fit["rr"], fit["pm"]
    Rg, sg = fit["radii"][1], fit["sigmas"][1]
    Dg = fit["D"][1] / (1.0 + np.float32(f) * np.clip(tau[1], -0.5, 0.5))
    R0 = fit["R_geom"]
    res = profile_fit(rr[pm], Dg[pm], Rg, sg, (Rg - 0.05 * Rg - 1.5, Rg + 0.05 * Rg + 1.5),
                      (0.25, min(8.0, 0.35 * R0)), fit["hmax"])
    if res is None:
        return
    Rn, sn = res
    dR, ratio = Rn - Rg, sn / sg
    new_radii = [rc + dR for rc in fit["radii"]]
    new_sigmas = [sc * ratio for sc in fit["sigmas"]]
    for c in range(3):
        fit["K"][c] = fit["P"][c] * edge_profile(rr, new_radii[c], new_sigmas[c])
    # テクスチャ用の半径(R_c + shift)は変えない
    fit["shift"] = fit.get("shift", 0.0) - dR
    fit["radii"], fit["sigmas"] = new_radii, new_sigmas
    d.radii, d.sigmas = tuple(new_radii), tuple(new_sigmas)
    d.rim_ratio = rim_ratio_from_coef(fit["coefs"][1], Rn, Rg)
    d.edge_width = EDGE_1090 * new_sigmas[1]


def build_correction(d, fit, T, cfg):
    """除去するテクスチャ tau（チャンネル別）と edge_weight を作り、d に書く。edge_weight = 縁のテーパー x 白飛びフェザー x 重なり除外。"""
    tau = tau_maps(d, fit, T)
    ew = edge_taper(edge_distance(fit), cfg.render.edge_ramp).astype(np.float32)
    clip_box = fit["clip_box"]
    others = fit["others"]
    ew[others] = 0.0                                    # 重なり・非有限
    if clip_box.any():
        dist = cv2.distanceTransform((~clip_box).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ew *= smoothstep((dist - 2.5) / 2.0).astype(np.float32)
    if others.any():
        dist_o = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
        ew *= smoothstep((dist_o - 1.0) / 2.0).astype(np.float32)
    d.k_smooth = fit["K"]
    d.tau = tau
    d.edge_weight = ew
    d.support = fit["mask_box_arr"]
    d.roi = fit["box_img"]
