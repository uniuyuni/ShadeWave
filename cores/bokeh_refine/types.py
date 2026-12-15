"""玉ボケ補正のデータ構造。"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BokehDisc:
    """検出した玉ボケ（円の当てはめの結果と、幾何だけで決まる対象外の理由）。"""
    cx: float
    cy: float
    radius: float
    reasons: list = field(default_factory=list)
    visibility: float = 0.0
    vis_eff: float = 0.0                  # 見えない弧のうち隣の玉ボケの内側にあるぶんを足した可視率
    contrast: float = 0.0
    clipped_frac: float = 0.0
    overlap_frac: float = 0.0


@dataclass(eq=False)
class DiscGeometry:
    """段階 B の結果: 円の当てはめと、縁・支持域の測定値（円は画像座標）。"""
    cx: float
    cy: float
    R: float
    visibility: float                     # 縁が見えている放射線の割合
    ray_inlier: np.ndarray                # (n_rays,) 円に乗った放射線
    contrast: float                       # 内側 - 外側リングの中央値（log）
    mask: np.ndarray                      # 支持域（bool、mask_box の範囲）
    mask_box: tuple                       # (y0, y1, x0, x1)
    circular: bool                        # 支持域がほぼ円（IoU >= 0.985）
    clip_frac: float                      # 支持域内の白飛び率
    low_vis: bool                         # 縁の可視率が min_visibility 未満
    inner_pts: tuple                      # 内部の平坦さの判定用の標本 (x, y, 値)
    vis_eff: float = 0.0                  # 見えない弧のうち隣の円の内側にあるぶんを足した可視率
