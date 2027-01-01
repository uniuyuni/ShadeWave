"""玉ボケ補正（年輪ボケ・まだら模様の除去、採用構成 v23b）の閾値と採用値。ここ以外に閾値を置かない。

すべて frozen dataclass（ハッシュ可能なので、解析のキャッシュのキーにそのまま使える）。値を変えるときは dataclasses.replace で写しを作る:

    cfg = replace(DEFAULT_CONFIG, protect=replace(DEFAULT_CONFIG.protect, ...))
    analyze(img, config=cfg)

detect・geometry は候補の検出と円の当てはめ（detect.py・geometry.py）、ほかは v23b の各段（overlap・flatten・gates・ring・arcband・protect）。
"""
from dataclasses import dataclass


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
class FlatParams:
    """段階 1（flatten.stage1 / add_independent）。旧 flat2.FP2・flat3.FP3・flat7.FP3 の採用値。"""
    # 外形と背景
    bg_gap: float = 8.0
    bg_w: float = 6.0
    nt: int = 180
    out_a0: tuple = (0.75, 1.3)       # 外形の当てはめの許容
    out_m1: float = 0.6
    out_m2: float = 0.4
    out_rms: float = 0.12
    rim_max: float = 1.8              # 縁/内部がこれを超える = 縁だけ明るく内部が暗い（丸い字形・リング）
    arc_min: float = 0.40             # 重なった玉ボケ: 外形の弧の支持率（方位平均）の下限
    shade_strength: float = 1.0       # 残す傾き（口径食の片寄り）の割合
    # 偏心中心（核の位置）
    pip_k: tuple = (0.60, 0.107)      # 初期値（画像内の孤立玉ボケが 8 個以上あれば自己校正する）
    search_r: float = 0.22            # 玉ボケごとの c_e 探索範囲（予測位置まわり, R に対する割合）
    wide_r: float = 0.55              # 校正用の広域探索範囲
    wide_trust: float = 0.25
    ring_pen: float = 0.15
    ring_min_R: float = 12.0          # これより小さい玉ボケは年輪を解像できないのでモデル化しない
    ring_min_expl: float = 0.12       # 動径波が相対変動の分散のこれ未満しか説明しないなら Ring は使わない
    pip_zone: float = 0.30
    pip_rad: float = 4.5
    pip_sg: float = 0.7
    pip_k_sig: float = 6.0
    # 補正量
    rim_strength: float = 1.0         # 0 = 縁の明るさは入力のまま, 1 = 内部と同じ明るさまで均す
    rim_in: tuple = (0.50, 0.72)
    sg_t: float = 1.2                 # 残差補正の帯域 [px]
    fade_px: float = 2.0
    lp_sigma: float = 5.0             # 重なった玉ボケの残差補正で残す低周波の尺度 [px]
    loose_taper: float = 0.3          # 重なった玉ボケ: 補正の台の端から内側へ R*この割合かけてなめらかに 0 に落とす
    fmax: float = 0.7
    # ディテール保護
    prot_k: float = 4.5
    prot_cap: float = 9.0
    prot_frac: float = 0.012
    prot_sigma: float = 1.2
    prot_dilate: int = 1
    prot_min_area: int = 30
    max_prot_frac: float = 0.30
    # 外す判定
    trms_max: float = 0.19
    gate_iter: int = 3                # 仕上げの門（入力に無い円形の縁）の繰り返し
    refine_passes: int = 2            # 他の玉ボケのモデルを引いた再解析の回数
    # lenient（add_independent）だけ: 輪型でも通す条件と、trms の緩め
    trms_res: float = 0.12            # 説明されない残りの大きさの上限（T16 の字形は 0.14-0.16）
    trms_expl: float = 0.45           # 説明できる補正（年輪・縁）の大きさの上限（安全弁）
    rim_w_min: float = 4.5
    rim_max_hi: float = 4.0
    rim_big_R: float = 18.0           # 大きい玉ボケ（R>=18）は edge_w 1.4 から許す（T16 の字形は R<=16.5）
    rim_edge_min: float = 2.0
    rim_arc_min: float = 0.55
    edge_gain_max: float = 1.03       # add_independent: 補正後の縁の量 / 補正前 がこれを超えたら、その玉は補正しない（良い補正は 1 未満、乱れの出た玉は 1.12〜1.64）


@dataclass(frozen=True)
class OverlapConfig:
    """重なった玉ボケの再検出（overlap.find_overlapped）。"""
    pk_thr: float = 0.08
    min_support: float = 0.40
    rscale: tuple = (0.78, 1.30)
    min_seeds: int = 8
    seed_radius: float = 800.0


@dataclass(frozen=True)
class WeakConfig:
    """弱い玉ボケの追加検出（overlap.detect_weak）と、その補正の弧の門（add_independent）。"""
    pk_thr: float = 0.04
    min_sup: float = 0.5
    min_rel: float = 0.08
    rad_tol: float = 0.15
    arc_min: float = 0.25


@dataclass(frozen=True)
class EvidenceGate:
    """evidence.prep_ball4 の門。既定は弱い玉ボケの門（旧 FP4 の既定）。"""
    arc_min: float = 0.40
    cons_min: float = 0.5
    srough_max: float = 0.22
    rim_max: float = 1.8


@dataclass(frozen=True)
class VetoConfig:
    """段階 1 の取り消し（gates.veto_balls）。"""
    coh_min: float = 0.30
    rough_min: float = 0.055
    cons_min: float = 0.5
    sr_max: float = 0.22
    revert_scale: float = 1.25        # 取り消した玉ボケの円内（半径 R x これ）を入力に戻す
    evidence: EvidenceGate = EvidenceGate(arc_min=0.0, cons_min=0.0, srough_max=99.0, rim_max=99.0)     # 証拠の値を取るだけ（門は上の値で判定）


@dataclass(frozen=True)
class Stage1Gate:
    """段階 1 の門（評議会 3）。0164 の誤りは hp >= 0.031、人物の誤りは z < 5 か hp > 0.015 で、救済 0 個（同じデータで決めた閾値）。"""
    z_sup: float = 5.0
    cz_min: int = 8
    hp_max: float = 0.035
    iso_z: float = 5.0
    iso_hp: float = 0.015
    iso_min_R: float = 12.0           # 救済する半径の下限 [px]。丸い文字 (e・o など、半径 8〜11) が孤立した玉として通っていた。これより小さい玉は年輪も見分けられない (FlatParams.ring_min_R)


@dataclass(frozen=True)
class RingDetect:
    """輪型玉ボケの検出（ring.ring_detect）。"""
    pk_min: float = 0.40
    arc_min: float = 0.60
    sr_max: float = 0.25
    rough_max: float = 0.062
    coh_max: float = 0.45
    abs_min: float = 0.011
    rlo: float = 15.0
    rhi: float = 24.0
    inner_ratio: float = 1.5          # 半径がこの倍以上の玉と中心が同じ (その玉の半径 * inner_dist 以内) 輪は、その玉の中の年輪とみなして候補から外す
    inner_dist: float = 0.15


@dataclass(frozen=True)
class RingGate:
    """案 A の門: (z >= z_hi かつ c_med <= c_hi) または (ctx >= ctx_min かつ z >= z_lo かつ c_med <= c_lo)。"""
    z_hi: float = 5.0
    c_hi: float = 0.02
    ctx_min: int = 3
    z_lo: float = 2.4
    c_lo: float = 0.3


@dataclass(frozen=True)
class TextureConfig:
    """輪型玉ボケの偏心した年輪（ring.ball_texture、旧 flat4.FP4 の採用値）。"""
    hp2d: float = 0.12                # 年輪抽出前の 2D 高域通過（σ = hp2d * R、下限 2.5 px）
    search_r: float = 0.22
    wide_r: float = 0.55
    wide_trust: float = 0.25
    ring_pen: float = 0.15
    min_expl: float = 0.12
    ring_min_R: float = 12.0
    pip_rad: float = 4.5
    cen_iter: int = 3
    cen_clip: float = 1.5


@dataclass(frozen=True)
class RingCorrect:
    """輪型玉ボケの補正（ring.ring_correct、評議会 2 の hpS）。"""
    L_floor: float = 0.10             # 年輪の振幅の基準の下限（内部レベルに対する割合）
    clip_k: float = 0.12              # 年輪の補正の上限（内部レベルに対する割合）
    trms_max: float = 0.25
    arc_px: float = 6.0               # 極座標で方位方向に平滑化する弧の長さ [px]
    iso_r1: float = 1.3               # 等張回帰の範囲 [R]
    soft_px: float = 2.0              # 目標を動径方向にぼかす幅 [px]
    hp_sig: float = 4.0               # 入力の同心高域の尺度 [px]
    sup0: float = 1.0                 # 支えの端 [R]
    sup_w: float = 0.2
    gate_k: float = 0.30              # 方位ごとの門: 縁の外側が内部より明るい方位は補正しない
    gate_w: float = 0.12
    gate_arc: float = 5.0
    gate_r0: float = 0.85             # 門を掛ける半径の始まり [R]
    d_arc_bins: float = 5.0           # 補正を方位方向に平滑化する幅 [ビン]
    gain_s1: float = 0.75
    gain_max: float = 1.5
    ecc_max: float = 0.25
    pip_sig: float = 2.0
    pip_rel: float = 0.004
    pip_rmin: float = 3.0
    pip_vm_s: float = 1.05
    pip_apply_s: float = 1.05
    halo_k: float = 2.2
    dome_s0: float = 0.55             # 光量補償の配り先（ドーム）
    dome_r: float = 1.02
    alphas: tuple = (1.0, 0.75, 0.5, 0.25)
    val_min: float = 0.98             # 尾根・谷がこの割合まで減らなければ補正しない
    texture: TextureConfig = TextureConfig()


@dataclass(frozen=True)
class ArcbandConfig:
    w: float = 7.0
    sg: float = 3.5
    hmax: float = 1.5


@dataclass(frozen=True)
class EdgeConfig:
    """玉の外に補正を残さない（pipeline._restore_outside）。外形（明るさが半分になる所）から外への距離 [px]。"""
    edge0: float = -0.25              # ここまでは補正をそのまま残す
    edge1: float = 0.75               # ここから先は入力のまま。1.0 では合成の玉 (T6) の外に 1e-4 の変化が残る
    rim_slack: float = 2.0            # 縁の補正だけは、見つけた輪の円に沿って、外形からさらにここまで外を許す


@dataclass(frozen=True)
class ProtectLines:
    """筋の保護 opus 案（細い直線）。"""
    nth: int = 24
    sv: float = 1.0
    su: float = 12.0
    su_loc: float = 2.0
    t_loc: float = 2.0
    t_hi: float = 3.0
    t_lo: float = 2.0
    r_in: float = 0.95
    r_out: float = 1.15
    ext: float = 0.2
    minlen: float = 1.0
    rad_cos: float = 0.35
    tan_r: float = 1.5
    tan_vote: float = 0.5
    su_v: float = 6.0
    fine_min: float = 0.2             # 筋とする成分のうち、細い線 (ProtectStrands) でもある画素の割合の下限
    nc_sig: float = 2.0
    dil: int = 1


@dataclass(frozen=True)
class ProtectStrands:
    """筋の保護 fable 案（弧・小枝・髪に覆われた玉）。"""
    sgs: tuple = (0.8, 1.2)
    sg_c: float = 2.5
    thin: float = 0.7
    t_lo: float = 0.010
    nth: int = 24
    dth: float = 15.0
    Lk: float = 2.4
    Lmin: int = 31
    Lmax: int = 61
    kap: float = 1 / 3.5
    wk: int = 3
    cov: float = 0.60
    dil: int = 1
    sg_m: float = 1.0
    veil_f: float = 0.20
    veil_sg: float = 0.3
    sg_fill: tuple = (2.0, 4.0, 8.0, 16.0)


@dataclass(frozen=True)
class ProtectConfig:
    lines: ProtectLines = ProtectLines()
    strands: ProtectStrands = ProtectStrands()


@dataclass(frozen=True)
class BokehConfig:
    detect: DetectConfig = DetectConfig()
    geometry: GeometryConfig = GeometryConfig()
    flat: FlatParams = FlatParams()
    overlap: OverlapConfig = OverlapConfig()
    weak: WeakConfig = WeakConfig()
    weak_gate: EvidenceGate = EvidenceGate()
    veto: VetoConfig = VetoConfig()
    stage1: Stage1Gate = Stage1Gate()
    ring_detect: RingDetect = RingDetect()
    ring_gate: RingGate = RingGate()
    ring: RingCorrect = RingCorrect()
    arcband: ArcbandConfig = ArcbandConfig()
    edge: EdgeConfig = EdgeConfig()
    protect: ProtectConfig = ProtectConfig()


DEFAULT_CONFIG = BokehConfig()
