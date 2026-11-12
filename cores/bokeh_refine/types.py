"""玉ボケ補正のデータ構造。"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BokehDisc:
    cx: float
    cy: float
    radius: float
    accepted: bool = False
    reasons: list = field(default_factory=list)
    sign: int = 1                  # +1 後ボケ / -1 前ボケ
    beta: float = 0.0
    weight: float = 0.0
    visibility: float = 0.0
    contrast: float = 0.0
    clipped_frac: float = 0.0
    overlap_frac: float = 0.0
    rim_ratio: float = float("nan")
    edge_width: float = float("nan")      # 10-90% 幅 [px]
    corr_template: float = 0.0
    corr_concentric: float = 0.0
    detail_std: float = 0.0
    conc_std: float = 0.0
    vis_eff: float = 0.0                  # 見えない弧のうち隣の玉ボケの内側にあるぶんを足した可視率
    radii: tuple = (0.0, 0.0, 0.0)        # チャンネル別の半径
    tex_shift: float = 0.0                # テクスチャ用半径の縁からのずれ [px]（テンプレートとの位置合わせ）
    sigmas: tuple = (0.0, 0.0, 0.0)       # チャンネル別の縁の幅（erf sigma）
    roi: tuple = None                     # (y0, y1, x0, x1)
    support: np.ndarray = None            # ROI 内の支持域マスク(bool)
    k_smooth: np.ndarray = None           # (3, h, w) 滑らかな玉ボケモデル
    tau: np.ndarray = None                # (3, h, w) 除去するテクスチャ（相対）
    edge_weight: np.ndarray = None        # (h, w) 縁のテーパー x 白飛びフェザー x 重なり除外
    t_grid: np.ndarray = field(default=None, repr=False)   # (GRID, GRID) 正規化座標の残差テクスチャ t（テンプレートの入力）
    rres: np.ndarray = field(default=None, repr=False)     # テンプレートで説明できない同心円成分（縮小済み）
    fit: dict = field(default=None, repr=False)            # 滑らかなモデルの当てはめ結果（内部用。analyze の最後で手放す）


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


@dataclass
class BokehAnalysis:
    shape: tuple
    discs: list = field(default_factory=list)
    template: np.ndarray = None           # (GRID, GRID) 正規化座標のテンプレート T。無ければ None
    clip_levels: list = None
    rim_fit: tuple = None                 # 縁の幅の大域フィット (k, c): 幅^2 = (k r)^2 + c^2 [10-90%, px]
    rim_ratio_back: float = float("nan")
    rim_ratio_front: float = float("nan")
    n_candidates: int = 0
    timings: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return [d for d in self.discs if d.accepted]

    @property
    def active(self):
        """描き直しの対象（受理され、重みがあり、補正データを持つ玉ボケ）。"""
        return [d for d in self.discs if d.accepted and d.weight > 0 and d.k_smooth is not None]

    @property
    def n_back(self):
        return sum(1 for d in self.accepted if d.sign > 0)

    @property
    def n_front(self):
        return sum(1 for d in self.accepted if d.sign < 0)
