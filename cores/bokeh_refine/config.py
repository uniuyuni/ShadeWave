"""玉ボケ補正の調整値（BokehConfig）。

段階ごとの frozen dataclass にまとめる。どの段階の関数も、引数の config から値を読む（モジュール定数やグローバル状態は持たない）。
調整・実験は `dataclasses.replace` で差し替える:

    cfg = replace(DEFAULT_CONFIG, template=replace(DEFAULT_CONFIG.template, leave_one_out=False))
    analyze(img, config=cfg)

frozen なのでハッシュ可能で、解析のキャッシュのキーにそのまま使える。
複数の段階が参照する値は、持ち主の段階に置く（半径・コントラストの下限は detect、縁の可視率・重なり・白飛び率の上限は geometry）。
配列の形を決める構造定数（テンプレートのグリッド GRID、同心円ビン数 N_RBIN、多項式の項数 N_POLY）は調整値ではないので config には置かない（template.py / model.py）。
"""
from dataclasses import dataclass, field


class BokehConfigError(Exception):
    """設定の誤り（未知のテンプレートの種類など）。縮退した入力で出る数値エラーとは別物なので、解析は握りつぶさずに伝える。"""


@dataclass(frozen=True)
class DetectConfig:
    """段階 A: 候補の検出・入力の前処理。"""
    min_radius: float = 8.0               # これ未満の玉ボケは対象外 [px]
    min_contrast: float = 0.25            # 局所コントラスト（log）の下限
    max_candidates: int = 3000
    l_floor: float = 1e-4                 # log 輝度の下限（暗部ノイズで log が暴れないように）
    eps_max: float = 0.02                 # log のオフセット eps（ノイズ標準偏差の 2 倍）の上限
    min_clip_level: float = 0.3           # これ未満のスパイクは飽和ではない（飽和は WB 後でも 0.3 を下回らない）
    clip_rel: float = 0.9                 # 飽和レベルのこの倍以上を白飛びとみなす


@dataclass(frozen=True)
class GeometryConfig:
    """段階 B: 円の当てはめ・縁の可視率・重なり。"""
    n_rays: int = 180                     # 縁を探す放射線の本数
    tol1_rel: float = 0.02                # 円の当てはめの許容誤差（半径に対する割合）。絞り羽根の多角形（9 枚で半径の約 6%）に合わせて広げる余地
    tol2_rel: float = 0.01
    min_visibility: float = 0.6           # 縁の可視率の下限（未満は「見えない弧」の候補になり、隣の円で説明できなければ落とす）
    hidden_min_visibility: float = 0.35   # 縁の可視率がこれ未満の候補は円として扱わない
    neighbor_evidence: float = 0.5        # 環の明るい部分（上位 10%）と暗い部分（下位 25%）の差が、玉ボケのコントラスト（log）のこの割合以上なら隣に光がある
    plateau_max: float = 0.8              # 低可視率の候補の内部の平坦さ (p90 - p10) / 中央値 の上限（文字・模様の塊を玉ボケとみなさない）
    hidden_gap: float = 2.0               # 円の間のすき間がこの値 [px] 未満なら隣とみなす（中心距離 < r_i + r_j + 2）
    hidden_margin: float = 1.5            # 見えない弧の点が隣の円の内側とみなす余裕 [px]
    hidden_max_overlap: float = 0.80      # 自分の面積のこれを超える割合が隣の円に含まれるなら、その隣は「縁を隠している」とはみなさない
    overlap_max: float = 0.15             # 支持域の重なりがこれを超える玉ボケは対象外
    clip_frac_max: float = 0.5            # 白飛び率がこれ以上の玉ボケは対象外
    max_rejected_records: int = 400       # デバッグ表示用に残す、幾何の途中で落ちた候補の上限
    rng_seed: int = 20261018              # RANSAC の乱数の種（結果を再現可能にする）


@dataclass(frozen=True)
class ModelConfig:
    """段階 C: 滑らかな玉ボケモデルの当てはめ。"""
    fit_max_pixels: int = 6000            # 当てはめに使う画素数の上限（滑らかなので間引いてよい）


@dataclass(frozen=True)
class TemplateConfig:
    """段階 D: 模様（年輪・もやもや）のテンプレート。kind でテンプレートの作り方を選ぶ（template.TEMPLATE_MODELS）。"""
    kind: str = "global_loo"              # "global_loo" = 画像全体で 1 枚の頑健なテンプレート + leave-one-out
    min_discs: int = 3                    # これ未満の玉ボケ数ではテンプレートを作らない
    max_discs: int = 64                   # テンプレートの推定に使う玉ボケの上限（有効セルが多い順）
    blur_sigma: float = 0.8               # もやもや成分の平滑化の sigma [セル]
    leave_one_out: bool = True            # 玉ボケごとに、その玉ボケ自身を除いたテンプレートで補正する（自分の背景ディテールの混入を防ぐ）
    reg_rounds: tuple = ((1.0, 13),)      # 位置合わせの探索（範囲の倍率, 探索点数）の繰り返し


@dataclass(frozen=True)
class ConfidenceConfig:
    """段階 E: 信頼度の重みと安全ゲート。"""
    full_conf_radius: float = 16.0        # 半径が min_radius -> この値で信頼度を線形に 0 -> 1
    min_valid_frac: float = 0.3           # テクスチャを測れたセルの割合の下限
    outlier_t: float = 0.3                # 残差テクスチャの絶対値がこれを超えるセルを外れ値とする
    outlier_frac_max: float = 0.05        # 外れ値のセルの割合がこれを超える玉ボケは対象外
    detail_std_max: float = 0.15          # 残差テクスチャの std がこれを超えたら本物のディテール
    conc_std_max: float = 0.10            # テンプレートなしのとき、同心円成分の std の上限
    beta_outlier: float = 2.5             # beta が基準（信頼度 x 半径 x コントラストで重み付けした中央値）のこの倍を超える玉ボケは対象外
    rim_ratio_range: tuple = (0.4, 2.5)   # 縁の比がこの範囲外（輪の形の物体は中心が暗く負や巨大な値になる）の玉ボケは対象外


@dataclass(frozen=True)
class RenderConfig:
    """段階 F: 描き直し用データ（縁のテーパー）。"""
    edge_ramp: float = 1.0                # 縁（d = 0）から内側へ、補正を 0 -> 1 に立ち上げる幅 [px]


@dataclass(frozen=True)
class BokehConfig:
    detect: DetectConfig = field(default_factory=DetectConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


DEFAULT_CONFIG = BokehConfig()
