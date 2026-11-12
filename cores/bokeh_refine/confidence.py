"""段階 E: 玉ボケごとの信頼度（重み）と、補正してよいかの安全ゲート。

ゲートは 2 段。
  (1) gate_fit: 滑らかなモデルの当てはめ直後。縁の比が非現実的・テクスチャを測れたセルが少ない・本物のディテールがある・外れ値が多い玉ボケを落とす。
  (2) weigh_discs: テンプレートを当てはめた後。ゲインが基準を大きく超える玉ボケ（丸い物体）・テンプレートに合わない玉ボケを落とし、
      残りに信頼度 = 縁の可視率 x 白飛びしていない割合 x 半径 x 相関 を付ける。
"""
import numpy as np

from . import tau as tau_stage
from .common import robust_std, smoothstep
from .measure import EDGE_1090, rim_ratio_from_coef
from .template import grid_from_fit, grid_source, make_template_model, n_grid_cells, radial_profile, shrink_profile


def disc_confidence(d, have_template, cfg):
    """信頼度 = 縁の可視率 x 白飛びしていない割合 x 半径 x 相関。各要素は [0, 1] に飽和させる。戻り値 (信頼度, 相関の項)。"""
    r_min = cfg.detect.min_radius
    f_vis = float(smoothstep((max(d.visibility, d.vis_eff) - cfg.geometry.min_visibility) / 0.1))
    f_clip = float(np.clip((cfg.geometry.clip_frac_max - d.clipped_frac) / 0.35, 0.0, 1.0))
    f_r = float(np.clip((d.radius - r_min) / (cfg.confidence.full_conf_radius - r_min), 0.0, 1.0))
    if have_template:
        c = max(d.corr_template, d.corr_concentric)
        f_corr = float(smoothstep((c - 0.15) / 0.35))
    else:
        f_corr = 1.0
    return f_vis * f_clip * f_r * f_corr, f_corr


def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.median(v))
    return float(v[int(np.searchsorted(cw, 0.5 * cw[-1]))])


def beta_reference(discs, cfg):
    """ゲイン beta の基準（信頼度 x 半径 x コントラストで重み付けした中央値）。"""
    ws = np.array([max(disc_confidence(d, True, cfg)[0], 0.0) * d.radius * max(d.contrast, 0.0) for d in discs])
    bs = np.array([d.beta for d in discs])
    return max(weighted_median(bs, ws), 1e-3)


# ------------------------------------------------------------------ (1) 当てはめ直後のゲート
def gate_fit(d, fit, reason, cfg):
    """滑らかなモデルの当てはめ結果 fit を d に反映し、ゲートを通れば d.accepted = True にする。fit が None なら reason を記録するだけ。"""
    cc = cfg.confidence
    if fit is None:
        d.reasons.append(reason)
        return
    d.fit = fit
    d.radii = tuple(fit["radii"])
    d.sigmas = tuple(fit["sigmas"])
    d.roi = fit["box_img"]
    # 縁の計測（輝度でなく G を代表にする）
    d.rim_ratio = rim_ratio_from_coef(fit["coefs"][1])
    d.edge_width = EDGE_1090 * fit["sigmas"][1]
    if not (cc.rim_ratio_range[0] <= d.rim_ratio <= cc.rim_ratio_range[1]):
        # 縁の比が非現実的（輪の形の物体は中心が暗く、負や巨大な値になる）
        d.reasons.append("rim_implausible")
        return
    # テクスチャのグリッド化（チャンネル平均）
    fit["gsrc"] = [grid_source(fit["t"][c], fit["v"][c], fit["radii"][c]) for c in range(3)]
    fit["shift"] = 0.0
    tg = grid_from_fit(fit)
    d.t_grid = tg
    d.detail_std = robust_std(tg)
    valid_frac = float(np.isfinite(tg).sum()) / float(n_grid_cells())
    if valid_frac < cc.min_valid_frac:
        d.reasons.append("few_valid")
        return
    # 一部だけ大きくずれている（検出されなかった隣の玉ボケの重なり、前景の物体など）。
    # 中央値ベースの std には出ないので、外れ値の割合で見る
    contaminated = float(np.nanmean(np.abs(tg) > cc.outlier_t)) > cc.outlier_frac_max
    if d.detail_std > cc.detail_std_max:
        d.reasons.append("detail")
        return
    if contaminated:
        d.reasons.append("contaminated")
        return
    d.accepted = True


# ------------------------------------------------------------------ (2) テンプレート後のゲートと重み
def _fit_template_model(discs, cfg):
    model = make_template_model(cfg.template)
    model.fit(discs)
    return model


def _reject_beta_outliers(discs, cfg):
    """ゲインの整合性: レンズの模様の濃さは玉ボケの大きさにほとんど依存しない（設計書 1 章）ので、
    信頼できる大きな玉ボケの beta の中央値を基準にし、それを大きく超えるものは玉ボケではない丸い物体（文字の丸など）。
    戻り値は外した玉ボケのリスト（無ければ空）。"""
    ref = beta_reference(discs, cfg)
    bad = [d for d in discs if d.beta > cfg.confidence.beta_outlier * ref]
    for d in bad:
        d.accepted = False
        d.reasons.append("beta_outlier")
    return bad


def _score_disc(d, Td, have_template, cfg):
    """信頼度 d.weight、テンプレートで説明できない同心円成分 d.rres、同心円成分の std を求める。戻り値は相関の項（縁の磨き直しで使う）。"""
    tg = d.t_grid
    resid = np.where(np.isfinite(tg), tg - tau_stage.predicted_texture(d, Td), np.nan)
    rp, rse = radial_profile(resid)
    d.rres = shrink_profile(rp, rse)
    prof = radial_profile(tg)[0]
    d.conc_std = float(np.sqrt(np.nanmean(np.nan_to_num(prof) ** 2)))
    w, f_corr = disc_confidence(d, have_template, cfg)
    if have_template and f_corr <= 0.0:
        # テンプレートにまったく合わない丸い物体（文字の丸など）は玉ボケではない
        d.accepted = False
        d.reasons.append("no_template_match")
        w = 0.0
    if not have_template and d.conc_std > cfg.confidence.conc_std_max:
        w = 0.0
        d.reasons.append("conc_std")
    d.weight = float(w)
    return f_corr


def weigh_discs(ana, cfg):
    """段階 D/E: テンプレートを作り（前後・ゲイン beta・位置合わせ）、安全ゲートと信頼度を決め、描き直し用データを作る。"""
    acc = [d for d in ana.discs if d.accepted]
    if not acc:
        return
    model = _fit_template_model(acc, cfg)
    fitted = list(acc)
    ana.template = model.template
    # ゲインが基準を大きく超える玉ボケを除いて、テンプレートを作り直す（1 回）
    for attempt in range(2):
        if model.template is None:
            break
        if not _reject_beta_outliers(acc, cfg):
            break
        acc = [d for d in acc if d.accepted]
        if not acc:
            ana.template = None
            return
        if attempt == 0:
            model = _fit_template_model(acc, cfg)
            fitted = list(acc)
            ana.template = model.template
    index = {id(d): i for i, d in enumerate(fitted)}
    have_template = model.template is not None
    for d in acc:
        fit = d.fit
        d.tex_shift = float(fit.get("shift", 0.0))
        Td = model.template_for(index[id(d)])
        f_corr = _score_disc(d, Td, have_template, cfg)
        if d.weight > 0.0:
            # 年輪が縁のにじみの形を歪めているので、年輪を除いたプロファイルで (R, sigma) を求め直す
            tau_stage.refine_edge(d, fit, Td, f_corr)
        tau_stage.build_correction(d, fit, Td, cfg)
