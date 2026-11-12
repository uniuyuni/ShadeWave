"""解析の全体像（段階 A-E, G の順に呼ぶだけ）と、キャッシュ付きの便利関数。"""
import time
from contextlib import contextmanager

import numpy as np

from . import cache, debug, detect, geometry
from .common import DEGENERATE_ERRORS
from .confidence import gate_fit, weigh_discs
from .config import DEFAULT_CONFIG
from .measure import global_rim, summary_text
from .model import fit_disc_model
from .render import render
from .types import BokehAnalysis


@contextmanager
def _stage(timings, name):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - t0


def _fit_models(img, geoms, discs, clip_levels, cfg):
    """段階 C: 幾何だけで落ちなかった玉ボケごとに滑らかなモデルを当てはめ、ゲート（confidence.gate_fit）にかける。"""
    neigh_all = [(g.cx, g.cy, g.R) for g in geoms]
    for i, (d, g) in enumerate(zip(discs, geoms)):
        if d.reasons:
            continue
        neighbors = [neigh_all[j] for j in range(len(geoms)) if j != i]
        fit, reason = fit_disc_model(img, g, neighbors, clip_levels, cfg)
        gate_fit(d, fit, reason, cfg)


def _weigh(ana, cfg):
    """段階 D/E。実画像では縮退した入力が現れるので、テンプレートが作れなければ補正は諦める。"""
    try:
        weigh_discs(ana, cfg)
    except DEGENERATE_ERRORS:
        ana.template = None
        for d in ana.discs:
            if d.accepted and d.k_smooth is None:
                d.accepted = False
                d.reasons.append("template_error")


def analyze(img, clip_levels=None, config=None):
    """画像全体を解析して BokehAnalysis を返す（段階 A-E, G）。config は BokehConfig（無ければ DEFAULT_CONFIG）。"""
    cfg = DEFAULT_CONFIG if config is None else config
    t_all = time.perf_counter()
    timings = {}
    img = np.asarray(img)
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    H, W = img.shape[:2]
    ana = BokehAnalysis(shape=(H, W))
    if img.ndim != 3 or img.shape[2] < 3 or min(H, W) < 48:
        return ana
    clip_levels = detect.resolve_clip_levels(img, clip_levels, cfg)
    ana.clip_levels = clip_levels

    with _stage(timings, "detect"):                                     # A. 候補の検出
        Y = detect.luma(img)
        eps = detect.log_eps(detect.noise_y(img), cfg)
        cands = detect.detect_candidates(Y, eps, cfg)
        ana.n_candidates = len(cands)
    with _stage(timings, "geometry"):                                   # B. 幾何
        geoms, rejected = geometry.find_geometries(Y, img, clip_levels, eps, cands, cfg)
        discs = geometry.build_discs(geoms, cfg)
        ana.discs = discs + rejected
    with _stage(timings, "fit"):                                        # C. 滑らかなモデル + 当てはめ直後のゲート
        _fit_models(img, geoms, discs, clip_levels, cfg)
    with _stage(timings, "template"):                                   # D/E. テンプレート・前後・信頼度
        _weigh(ana, cfg)
    for d in ana.discs:
        d.fit = None                                                    # 大きな中間配列を手放す
    global_rim(ana)                                                     # G. 縁の大域計測
    timings["total"] = time.perf_counter() - t_all
    ana.timings = timings
    return ana


def get_analysis(img, clip_levels=None, config=None):
    """1 件キャッシュ付きの解析。戻り値 (解析, キャッシュに当たったか)。キーは画像の指紋・白飛びレベル・設定。"""
    cfg = DEFAULT_CONFIG if config is None else config
    key = cache.cache_key(img, clip_levels, cfg)
    ana = cache.cache_get(key)
    if ana is not None:
        return ana, True
    ana = analyze(img, clip_levels, cfg)
    cache.cache_put(key, ana)
    debug.maybe_dump_debug(img, ana)
    return ana, False


def refine_bokeh(img, texture_strength=100.0, clip_levels=None, return_analysis=False, config=None):
    """解析（キャッシュ）+ 描き直し。受理された玉ボケが無ければ入力のコピーを返す。"""
    ana, _ = get_analysis(img, clip_levels, config)
    out = render(img, ana, texture_strength)
    if return_analysis:
        return out, ana
    return out


def cached_summary():
    """このプロセスのキャッシュにある解析の要約（無ければ空文字）。"""
    ana = cache.cached_analysis()
    return summary_text(ana) if ana is not None else ""
