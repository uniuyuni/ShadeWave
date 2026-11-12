"""デバッグ出力: 検出オーバーレイ PNG・テンプレート PNG・玉ボケごとの JSON。環境変数 PLATYPUS_BOKEH_REFINE_DEBUG_DIR で有効にする。"""
import json
import os

import cv2
import numpy as np

from .measure import summary_text

DEBUG_DIR_ENV = "PLATYPUS_BOKEH_REFINE_DEBUG_DIR"


def maybe_dump_debug(img, ana):
    out_dir = os.environ.get(DEBUG_DIR_ENV)
    if not out_dir:
        return
    try:
        dump_debug(img, ana, out_dir)
    except Exception:
        pass


def _finite_or_none(v):
    return None if not np.isfinite(v) else v


def dump_debug(img, ana, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    H, W = img.shape[:2]
    scale = min(1.0, 2000.0 / max(H, W))
    small = cv2.resize(np.clip(img[..., :3], 0.0, 1.0), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vis = (np.power(small, 1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
    for d in ana.discs:
        if d.accepted:
            col = (0, 255, 0) if d.sign > 0 else (255, 0, 255)
            th = 1 + int(round(3 * min(d.weight, 1.0)))
        else:
            col, th = (128, 128, 128), 1
        cv2.circle(vis, (int(round(d.cx * scale)), int(round(d.cy * scale))),
                   max(1, int(round(d.radius * scale))), col, th)
    cv2.imwrite(os.path.join(out_dir, "bokeh_overlay.png"), vis)
    if ana.template is not None:
        T = np.nan_to_num(ana.template)
        m = max(float(np.abs(T).max()), 1e-6)
        timg = ((T / m * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, "bokeh_template.png"), cv2.resize(timg, (512, 512), interpolation=cv2.INTER_NEAREST))
    rows = []
    for d in ana.discs:
        rows.append({
            "cx": d.cx, "cy": d.cy, "radius": d.radius, "accepted": d.accepted, "reasons": d.reasons,
            "sign": d.sign, "beta": d.beta, "weight": d.weight, "visibility": d.visibility,
            "rim_ratio": _finite_or_none(d.rim_ratio), "edge_width": _finite_or_none(d.edge_width),
            "corr_template": d.corr_template, "corr_concentric": d.corr_concentric,
            "detail_std": d.detail_std, "clipped_frac": d.clipped_frac, "overlap_frac": d.overlap_frac,
            "vis_eff": d.vis_eff,
        })
    with open(os.path.join(out_dir, "bokeh_discs.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary_text(ana), "rim_fit": ana.rim_fit, "timings": ana.timings, "discs": rows}, f,
                  ensure_ascii=False, indent=1)
